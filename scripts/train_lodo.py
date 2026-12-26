#!/usr/bin/env python3
"""Train leave-one-domain-out (LODO) Geo-LUPI-CAVER rankers and Calibrated LARC controllers."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evicon.cache import PrefixCacheStore
from evicon.caver import (
    CAVERConfig,
    build_teacher_targets,
    compute_ranker_scaler,
    fit_ranker,
    load_ranker,
    margin_gated_order,
    score_ranker_ensemble,
)
from evicon.evaluation import evaluate_dataset, score_answer
from evicon.features import within_pool_zscore
from evicon.inference import EviConPolicy
from evicon.larc import (
    CalibratedLARC,
    LARCConfig,
    build_larc_state_31d,
    fit_calibrated_larc_oof,
    fit_larc_controller,
)
from evicon.online import OnlineConfig
from evicon.parsing import expand_references, extract_answer, refusal_reason
from scripts._data import (
    CachedPrefixLookup,
    default_cache_hashes,
    load_embeddings,
    load_jsonl,
    load_yaml,
    record_to_data_row,
    resolve_pool_geometry,
    save_json,
)


def _match_flags(pred_text: str, refs: Sequence[str], is_sufficient: bool, *, official: bool = False) -> bool:
    ans = extract_answer(pred_text, fallback_to_raw=True)
    if official and not is_sufficient:
        from evicon.parsing import REFUSALS

        return bool(score_answer(ans, REFUSALS)[0] > 0.5)
    if refusal_reason(ans, {"pred": pred_text}):
        return False
    return bool(score_answer(ans, refs)[0] > 0.5)


def prepare_examples(
    records: Sequence[Mapping[str, Any]],
    reader: CachedPrefixLookup,
    embeddings: Mapping[str, np.ndarray] | None,
    image_root: Path | None,
    desc_cache: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for rec in records:
        qid = str(rec["qid"])
        data_row = record_to_data_row(rec)
        sim, aff, desc, q_cues, feats_40, novelty, orth = resolve_pool_geometry(
            rec, embeddings, image_root=image_root, desc_cache=desc_cache
        )
        k = len(sim)
        refs = expand_references(rec["answer"])
        factual_refs = expand_references(rec.get("factual_answer", rec["answer"]))
        is_suff = bool(rec["is_sufficient"])

        raw_preds = []
        factual_matches = []
        official_matches = []
        for depth in range(1, k + 1):
            call = reader.generate_prefix(qid, str(rec["query"]), tuple(range(depth)), data_row["image"][:depth])
            pred = {"qid": qid, "pred": call["raw_output"], "imgs": data_row["image"][:depth], "execution_status": call.get("status", "success")}
            raw_preds.append(pred)
            factual_matches.append(_match_flags(call["raw_output"], factual_refs, is_suff, official=False))
            official_matches.append(_match_flags(call["raw_output"], refs, is_suff, official=True))

        state_feats = []
        feature_names = None
        for d_idx in range(k - 1):
            prev = raw_preds[d_idx - 1] if d_idx > 0 else None
            vec, names, _ = build_larc_state_31d(
                data_row, raw_preds[d_idx], depth=d_idx + 1, pool_size=k, previous_pred=prev
            )
            feature_names = names
            state_feats.append(vec)

        pages = rec["pages"]
        prepared.append(
            {
                "qid": qid,
                "domain": str(rec["domain"]),
                "doc_id": str(rec.get("doc_id", qid)),
                "is_sufficient": is_suff,
                "record": rec,
                "data_row": data_row,
                "similarity": sim,
                "affinity": aff,
                "descriptors": desc,
                "query_cues": q_cues,
                "features_40": feats_40,
                "novelty": novelty,
                "orth": orth,
                "retrieval_scores": [float(p.get("score", 0.0)) for p in pages],
                "is_gold": [bool(p.get("is_gold", False)) for p in pages],
                "support_mask": [bool(p.get("support_mask", rec["domain"] != "SlideVQA")) for p in pages],
                "full_output_text": raw_preds[-1]["pred"],
                "raw_preds": raw_preds,
                "factual_matches": factual_matches,
                "official_matches": official_matches,
                "state_features": state_feats,
                "feature_names": feature_names,
            }
        )
    return prepared


def _score_examples(
    examples: Sequence[Mapping[str, Any]],
    rankers: Sequence[tuple[Any, Any, Any]],
    controller: CalibratedLARC,
    reader: CachedPrefixLookup,
    *,
    delta: float,
    mode: str = "static",
    online_cfg: OnlineConfig | None = None,
) -> tuple[float, float, float]:
    policy = EviConPolicy(
        rankers=rankers,
        controller=controller,
        delta=delta,
        online_cfg=online_cfg,
        mode=mode,
    )
    by_dom_preds: dict[str, dict[str, dict[str, Any]]] = {}
    by_dom_refs: dict[str, dict[str, dict[str, Any]]] = {}
    vtoks: list[float] = []
    calls: list[float] = []

    for ex in examples:
        res = policy.run(
            qid=ex["qid"],
            data_row=ex["data_row"],
            similarity=ex["similarity"],
            affinity=ex["affinity"],
            page_descriptors=ex["descriptors"],
            query_cues=ex["query_cues"],
            reader=reader,
        )
        dom = ex["domain"]
        by_dom_preds.setdefault(dom, {})[ex["qid"]] = res.prediction
        by_dom_refs.setdefault(dom, {})[ex["qid"]] = {
            "qid": ex["qid"],
            "answer": ex["record"].get("factual_answer", ex["record"]["answer"]),
            "is_sufficient": ex["is_sufficient"],
        }
        vtoks.append(float(res.cold_visual_tokens or 0))
        calls.append(float(res.logical_calls))

    macro_acc = float(
        np.mean([evaluate_dataset(by_dom_preds[d], by_dom_refs[d], d)["factual"]["acc"] for d in sorted(by_dom_preds)])
    )
    return macro_acc, float(np.mean(vtoks)), float(np.mean(calls))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-jsonl", required=True, help="JSONL with train/val/test pools.")
    parser.add_argument("--cache-db", required=True, help="SQLite prefix cache produced by build_prefix_cache.py.")
    parser.add_argument("--embeddings-npz", default=None, help="Optional VisRAG-Ret embeddings NPZ.")
    parser.add_argument("--image-root", default=None, help="Base directory for relative image paths.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--folds", nargs="+", default=None, help="Holdout domains (defaults to all present).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    seeds = [int(s) for s in (args.seeds or cfg.get("seeds", [17, 29, 42, 71, 101]))]
    caver_cfg = CAVERConfig(
        epochs=int(cfg["caver"]["epochs"]),
        lr=float(cfg["caver"]["lr"]),
        hidden_dim=int(cfg["caver"]["hidden_dim"]),
        dropout=float(cfg["caver"]["dropout"]),
        weight_decay_grid=tuple(float(x) for x in cfg["caver"]["weight_decay_grid"]),
        delta_grid=tuple(float(x) for x in cfg["caver"]["delta_grid"]),
    )
    larc_cfg = LARCConfig(
        actor_epochs=int(cfg["larc"]["actor_epochs"]),
        value_epochs=int(cfg["larc"]["value_epochs"]),
        lr=float(cfg["larc"]["lr"]),
        weight_decay=float(cfg["larc"]["weight_decay"]),
        hidden_dim=int(cfg["larc"]["hidden_dim"]),
        dropout=float(cfg["larc"]["dropout"]),
        oof_folds=int(cfg["larc"]["oof_folds"]),
        abstain_margin=float(cfg["larc"]["abstain_margin"]),
        abstain_guard=bool(cfg["larc"]["abstain_guard"]),
    )

    records = load_jsonl(args.dataset_jsonl)
    embeddings = load_embeddings(args.embeddings_npz) if args.embeddings_npz else None
    image_root = Path(args.image_root) if args.image_root else None
    model_id, pre_h, dec_h, r_seed = default_cache_hashes(cfg)
    store = PrefixCacheStore(args.cache_db, read_only=True)
    reader = CachedPrefixLookup(
        store, records, model_id=model_id, preprocess_hash=pre_h, decode_hash=dec_h, seed=r_seed
    )

    domains = sorted({str(r["domain"]) for r in records})
    folds = list(args.folds or domains)
    desc_cache: dict[str, dict[str, float]] = {}

    bundle: dict[str, Any] = {"seeds": seeds, "folds": {}, "config": cfg}
    selection_summary: dict[str, Any] = {}

    for holdout in folds:
        train_recs = [r for r in records if r["domain"] != holdout and r.get("split", "train") == "train"]
        val_recs = [r for r in records if r["domain"] != holdout and r.get("split", "train") == "val"]
        if not train_recs or not val_recs:
            raise ValueError(f"Fold {holdout!r} needs separate source train and val records.")

        train_ex = prepare_examples(train_recs, reader, embeddings, image_root, desc_cache)
        val_ex = prepare_examples(val_recs, reader, embeddings, image_root, desc_cache)
        feats_train = np.stack([e["features_40"] for e in train_ex], axis=0)
        scaler = compute_ranker_scaler(feats_train)

        # Stationary uncalibrated anchor for CAVER trajectory proxy supervision.
        anchor_payload = fit_larc_controller(train_ex, seed=seeds[0], cfg=larc_cfg, domain_balance="pooled")
        anchor_ctrl = CalibratedLARC(anchor_payload, abstain_margin=larc_cfg.abstain_margin, abstain_guard=larc_cfg.abstain_guard)
        anchor_outputs = []
        for ex in train_ex:
            act, probs, _, _ = anchor_ctrl.predict_step(ex["data_row"], ex["raw_preds"][0], depth=1, pool_size=len(ex["similarity"]))
            if act == "ANSWER":
                src, anc_f, anc_o = "top1", ex["factual_matches"][0], ex["official_matches"][0]
            elif act == "ABSTAIN":
                src, anc_f, anc_o = "abstain", False, (not ex["is_sufficient"])
            else:
                src, anc_f, anc_o = "topk", ex["factual_matches"][-1], ex["official_matches"][-1]
            anchor_outputs.append(
                {
                    "source": src,
                    "anchor_correct_factual": anc_f,
                    "anchor_correct_official": anc_o,
                    "step1_probs": probs,
                }
            )

        teachers = build_teacher_targets(train_ex, anchor_outputs, cfg=caver_cfg)
        controllers = {
            s: fit_calibrated_larc_oof(train_ex, seed=s, cfg=larc_cfg, domain_balance="pooled")
            for s in seeds
        }
        geo_models: dict[str, dict[int, dict[str, Any]]] = {}
        for t_name, wd in product(("PSA", "Recov", "Mix"), caver_cfg.weight_decay_grid):
            u, w, keep = teachers[t_name]
            label = f"{t_name}/{wd}"
            geo_models[label] = {}
            for s in seeds:
                _, payload = fit_ranker(
                    feats_train, u, w, keep, seed=s, weight_decay=wd, scaler=scaler, cfg=caver_cfg
                )
                geo_models[label][s] = payload

        # Source-validation selection over Geo recipes.
        best_key: tuple[float, float, float] | None = None
        best_recipe: dict[str, Any] = {}
        ref_ctrl = CalibratedLARC(controllers[seeds[0]], abstain_margin=larc_cfg.abstain_margin, abstain_guard=larc_cfg.abstain_guard)
        for label, seed_map in geo_models.items():
            for ens_mode, delta in product(("individual", "seed-mean"), caver_cfg.delta_grid):
                chosen = seeds if ens_mode == "seed-mean" else [seeds[0]]
                rankers = [load_ranker(seed_map[s]) for s in chosen]
                acc, vtok, call_n = _score_examples(val_ex, rankers, ref_ctrl, reader, delta=delta, mode="static")
                key = (-acc, vtok, call_n)
                if best_key is None or key < best_key:
                    best_key = key
                    best_recipe = {
                        "ranker": label,
                        "seed_mode": ens_mode,
                        "delta": delta,
                        "val_macro_acc_f": acc,
                        "val_vtok": vtok,
                        "val_calls": call_n,
                    }

        # Optional Online suffix hyperparameter selection.
        best_rankers = [
            load_ranker(geo_models[best_recipe["ranker"]][s])
            for s in (seeds if best_recipe["seed_mode"] == "seed-mean" else [seeds[0]])
        ]
        online_cfg_map = cfg.get("online", {})
        # Static is not an Online candidate. Even a zero feedback weight can reorder the suffix.
        best_on_key = None
        best_online = {"alpha1": 0.0, "beta": 0.0, "alpha2": 0.0, "delta_suf": 0.0}
        for a1, b, a2, d_suf in product(
            online_cfg_map.get("alpha1_grid", [0.0]),
            online_cfg_map.get("beta_grid", [0.0]),
            online_cfg_map.get("alpha2_grid", [0.0]),
            online_cfg_map.get("delta_suf_grid", [0.0]),
        ):
            ocfg = OnlineConfig(alpha1=float(a1), beta=float(b), alpha2=float(a2), delta_suf=float(d_suf))
            acc, vtok, call_n = _score_examples(
                val_ex, best_rankers, ref_ctrl, reader, delta=best_recipe["delta"], mode="online", online_cfg=ocfg
            )
            key = (-acc, vtok, call_n)
            if best_on_key is None or key < best_on_key:
                best_on_key = key
                best_online = {"alpha1": float(a1), "beta": float(b), "alpha2": float(a2), "delta_suf": float(d_suf)}

        bundle["folds"][holdout] = {
            "scaler_mean": scaler[0],
            "scaler_std": scaler[1],
            "geo_rankers": geo_models,
            "controllers": controllers,
            "recipe": best_recipe,
            "online_recipe": best_online,
        }
        selection_summary[holdout] = {"geo": best_recipe, "online": best_online}
        print(f"LODO fold {holdout}: selected {best_recipe['ranker']} ({best_recipe['seed_mode']}, delta={best_recipe['delta']})")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, str(out_dir / "lodo_bundle.pt"))
    save_json(out_dir / "lodo_selection.json", selection_summary)
    print(f"Saved LODO bundle to {out_dir / 'lodo_bundle.pt'}")


if __name__ == "__main__":
    main()
