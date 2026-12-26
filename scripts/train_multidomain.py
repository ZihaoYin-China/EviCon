#!/usr/bin/env python3
"""Train Per-Domain, Pooled, and MacroBalanced multi-domain EviCon policies."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evicon.cache import PrefixCacheStore
from evicon.caver import CAVERConfig, build_teacher_targets, compute_ranker_scaler, fit_ranker, load_ranker
from evicon.larc import CalibratedLARC, LARCConfig, fit_calibrated_larc_oof, fit_larc_controller
from evicon.online import OnlineConfig
from scripts._data import (
    CachedPrefixLookup,
    default_cache_hashes,
    load_embeddings,
    load_jsonl,
    load_yaml,
    save_json,
)
from scripts.train_lodo import _score_examples, prepare_examples


def _fit_single_regime(
    regime: str,
    train_ex: list[dict[str, Any]],
    val_ex: list[dict[str, Any]],
    reader: CachedPrefixLookup,
    seeds: list[int],
    caver_cfg: CAVERConfig,
    larc_cfg: LARCConfig,
) -> dict[str, Any]:
    balance_mode = "macro" if regime == "macro_balanced" else ("pooled" if regime == "pooled" else "single")
    feats_train = np.stack([e["features_40"] for e in train_ex], axis=0)
    dom_ids = [e["domain"] for e in train_ex]
    scaler = compute_ranker_scaler(feats_train)

    # Fit an uncalibrated anchor controller first to produce offline CAVER trajectory metadata.
    anchor_payload = fit_larc_controller(
        train_ex, seed=seeds[0], cfg=larc_cfg, domain_balance=balance_mode
    )
    anchor_ctrl = CalibratedLARC(
        anchor_payload, abstain_margin=larc_cfg.abstain_margin, abstain_guard=larc_cfg.abstain_guard
    )
    anchor_outputs = []
    for ex in train_ex:
        act, probs, _, _ = anchor_ctrl.predict_step(
            ex["data_row"], ex["raw_preds"][0], depth=1, pool_size=len(ex["similarity"])
        )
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

    # Train all teacher x weight-decay combinations, then calibrate controllers per seed.
    teachers = build_teacher_targets(train_ex, anchor_outputs, cfg=caver_cfg)
    controllers = {
        s: fit_calibrated_larc_oof(train_ex, seed=s, cfg=larc_cfg, domain_balance=balance_mode)
        for s in seeds
    }

    geo_models: dict[str, dict[int, dict[str, Any]]] = {}
    for t_name, wd in product(("PSA", "Recov", "Mix"), caver_cfg.weight_decay_grid):
        u, w, keep = teachers[t_name]
        label = f"{t_name}/{wd}"
        geo_models[label] = {}
        for s in seeds:
            _, payload = fit_ranker(
                feats_train,
                u,
                w,
                keep,
                seed=s,
                weight_decay=wd,
                domain_ids=dom_ids,
                domain_balance=balance_mode,
                scaler=scaler,
                cfg=caver_cfg,
            )
            geo_models[label][s] = payload

    # Select the best ranker recipe on validation accuracy (tie-break by visual tokens and calls).
    ref_ctrl = CalibratedLARC(
        controllers[seeds[0]], abstain_margin=larc_cfg.abstain_margin, abstain_guard=larc_cfg.abstain_guard
    )
    best_key = None
    best_recipe: dict[str, Any] = {}
    for label, seed_map in geo_models.items():
        for ens_mode, delta in product(("individual", "seed-mean"), caver_cfg.delta_grid):
            chosen = seeds if ens_mode == "seed-mean" else [seeds[0]]
            rankers = [load_ranker(seed_map[s]) for s in chosen]
            acc, vtok, call_n = _score_examples(
                val_ex, rankers, ref_ctrl, reader, delta=delta, mode="static", online_cfg=OnlineConfig()
            )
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

    return {
        "regime": regime,
        "domain_balance": balance_mode,
        "scaler_mean": scaler[0],
        "scaler_std": scaler[1],
        "geo_rankers": geo_models,
        "controllers": controllers,
        "recipe": best_recipe,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-jsonl", required=True)
    parser.add_argument("--cache-db", required=True)
    parser.add_argument("--embeddings-npz", default=None)
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--regime", choices=("per_domain", "pooled", "macro_balanced", "all"), default="all")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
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

    desc_cache: dict[str, dict[str, float]] = {}
    train_recs = [r for r in records if r.get("split", "train") == "train"]
    val_recs = [r for r in records if r.get("split", "train") == "val"]
    if not train_recs or not val_recs:
        raise ValueError("Multi-domain training needs separate train and val records.")
    train_all = prepare_examples(train_recs, reader, embeddings, image_root, desc_cache)
    val_all = prepare_examples(val_recs, reader, embeddings, image_root, desc_cache)

    regimes = ["per_domain", "pooled", "macro_balanced"] if args.regime == "all" else [args.regime]
    bundle: dict[str, Any] = {"seeds": seeds, "regimes": {}}
    summary: dict[str, Any] = {}

    for regime in regimes:
        if regime == "per_domain":
            by_dom = {}
            for dom in sorted({e["domain"] for e in train_all}):
                t_dom = [e for e in train_all if e["domain"] == dom]
                v_dom = [e for e in val_all if e["domain"] == dom]
                if not v_dom:
                    raise ValueError(f"Missing validation records for domain {dom!r}.")
                by_dom[dom] = _fit_single_regime(regime, t_dom, v_dom, reader, seeds, caver_cfg, larc_cfg)
            bundle["regimes"][regime] = by_dom
            summary[regime] = {d: v["recipe"] for d, v in by_dom.items()}
        else:
            fitted = _fit_single_regime(regime, train_all, val_all, reader, seeds, caver_cfg, larc_cfg)
            bundle["regimes"][regime] = fitted
            summary[regime] = fitted["recipe"]
        print(f"Finished multi-domain regime: {regime}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, str(out_dir / "multidomain_bundle.pt"))
    save_json(out_dir / "multidomain_selection.json", summary)
    print(f"Saved multi-domain bundle to {out_dir / 'multidomain_bundle.pt'}")


if __name__ == "__main__":
    main()
