#!/usr/bin/env python3
"""Evaluate EviCon (Static/Online), ordering ablations, rule baselines, and paired statistics."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evicon.cache import PrefixCacheStore
from evicon.caver import load_ranker
from evicon.evaluation import evaluate_dataset, score_ai2d, score_chartqa
from evicon.features import stable_desc_order
from evicon.inference import EviConPolicy, run_rule_jump, run_rule_seq
from evicon.larc import CalibratedLARC
from evicon.online import OnlineConfig
from evicon.stats import holm_step_down, paired_comparison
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-jsonl", required=True)
    parser.add_argument("--cache-db", required=True)
    parser.add_argument("--bundle-pt", required=True, help="Trained lodo_bundle.pt from train_lodo.py.")
    parser.add_argument("--embeddings-npz", default=None)
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--split", default="test", help="Record split label to evaluate.")
    parser.add_argument("--schedule", choices=("plus_one", "sparse", "one_shot"), default="plus_one")
    parser.add_argument("--mode", choices=("all", "static", "online", "chartqa", "ai2d"), default="all")
    return parser.parse_args()


def _make_fixed_policy(controller: CalibratedLARC, order_mode: str) -> Any:
    """Wrap a LARC controller without reranking for Raw/ReSort + LARC runs."""
    class _FixedPolicy:
        def run(self, *, qid, data_row, similarity, affinity, page_descriptors, query_cues, reader, schedule):
            del affinity, page_descriptors, query_cues
            k = len(similarity)
            order = tuple(range(k)) if order_mode == "raw" else stable_desc_order(similarity)
            from evicon.inference import make_checkpoints, _ordered_row, _call_metrics, InferenceResult
            from evicon.parsing import make_abstention_prediction

            page_paths = list(data_row["image"])
            query = str(data_row["query"])
            calls = []
            prev = None
            first_pred = None
            first_action = None
            for depth in make_checkpoints(k, schedule=schedule):
                prefix = order[:depth]
                paths = [page_paths[i] for i in prefix]
                rec = reader.generate_prefix(qid, query, prefix, paths)
                calls.append(dict(rec))
                curr = {"qid": qid, "pred": rec["raw_output"], "imgs": paths, "execution_status": rec.get("status", "success")}
                if first_pred is None:
                    first_pred = curr
                if depth == k:
                    curr["source"] = "topk"
                    vtok, ms = _call_metrics(calls)
                    return InferenceResult(qid, order_mode, order, order, curr, "topk", depth, first_action, False, len(calls), vtok, ms, tuple(calls), first_pred)
                action, _, _, _ = controller.predict_step(_ordered_row(data_row, order), curr, depth=depth, pool_size=k, previous_pred=prev)
                if depth == 1:
                    first_action = action
                if action == "ANSWER":
                    src = "top1" if depth == 1 else "intermediate"
                    curr["source"] = src
                    vtok, ms = _call_metrics(calls)
                    return InferenceResult(qid, order_mode, order, order, curr, src, depth, first_action, False, len(calls), vtok, ms, tuple(calls), first_pred)
                if action == "ABSTAIN":
                    abst = make_abstention_prediction(qid, curr)
                    vtok, ms = _call_metrics(calls)
                    return InferenceResult(qid, order_mode, order, order, abst, "abstain", depth, first_action, False, len(calls), vtok, ms, tuple(calls), first_pred)
                prev = curr
            raise RuntimeError("Unreachable")

    return _FixedPolicy()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    records = load_jsonl(args.dataset_jsonl)
    eval_recs = [r for r in records if r.get("split", "test") == args.split] or records
    embeddings = load_embeddings(args.embeddings_npz) if args.embeddings_npz else None
    image_root = Path(args.image_root) if args.image_root else None
    model_id, pre_h, dec_h, r_seed = default_cache_hashes(cfg)
    store = PrefixCacheStore(args.cache_db, read_only=True)
    reader = CachedPrefixLookup(
        store, eval_recs, model_id=model_id, preprocess_hash=pre_h, decode_hash=dec_h, seed=r_seed
    )

    bundle = torch.load(args.bundle_pt, map_location="cpu", weights_only=True)
    seeds = [int(s) for s in bundle["seeds"]]
    desc_cache: dict[str, dict[str, float]] = {}

    # Single-page zero-shot OOD scoring path for ChartQA and AI2D.
    if args.mode in {"chartqa", "ai2d"}:
        correct = []
        vtoks = []
        for rec in eval_recs:
            data_row = record_to_data_row(rec)
            call = reader.generate_prefix(str(rec["qid"]), str(rec["query"]), (0,), data_row["image"][:1])
            pred = {"qid": str(rec["qid"]), "pred": call["raw_output"], "execution_status": call.get("status", "success")}
            if args.mode == "chartqa":
                ok = score_chartqa(pred, rec["answer"] if isinstance(rec["answer"], list) else [rec["answer"]])
            else:
                ok = score_ai2d(pred, str(rec["answer"]), rec["options"])
            correct.append(float(ok))
            vtoks.append(float(call.get("visual_tokens") or 0))
        payload = {"mode": args.mode, "count": len(eval_recs), "accuracy": float(np.mean(correct)), "mean_vtok": float(np.mean(vtoks))}
        save_json(args.output_json, payload)
        print(f"Evaluated {args.mode}: accuracy={100.0 * payload['accuracy']:.2f}% over {len(eval_recs)} questions")
        return

    methods = ["Rule-Seq", "Rule-Jump", "Raw + LARC", "ReSort + LARC"]
    if args.mode in {"all", "static"}:
        methods.append("EviCon (Static)")
    if args.mode in {"all", "online"}:
        methods.append("EviCon (Online)")

    per_method_rows: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}
    metrics_by_method: dict[str, dict[str, Any]] = {}

    for method in methods:
        seed_macro_acc: list[float] = []
        seed_vtok: list[float] = []
        seed_calls: list[float] = []
        for seed in seeds:
            by_dom_preds: dict[str, dict[str, dict[str, Any]]] = {}
            by_dom_refs: dict[str, dict[str, dict[str, Any]]] = {}
            vtoks = []
            calls = []
            for rec in eval_recs:
                dom = str(rec["domain"])
                qid = str(rec["qid"])
                doc_id = str(rec.get("doc_id", qid))
                data_row = record_to_data_row(rec)
                sim, aff, desc, q_cues, _, _, _ = resolve_pool_geometry(
                    rec, embeddings, image_root=image_root, desc_cache=desc_cache
                )
                fold_data = bundle["folds"].get(dom) or next(iter(bundle["folds"].values()))
                ctrl = CalibratedLARC(
                    fold_data["controllers"][seed],
                    abstain_margin=float(cfg["control"]["abstain_margin"]),
                    abstain_guard=bool(cfg["control"]["abstain_guard"]),
                )
                if method == "Rule-Seq":
                    res = run_rule_seq(qid, data_row, tuple(range(len(sim))), reader)
                elif method == "Rule-Jump":
                    res = run_rule_jump(qid, data_row, tuple(range(len(sim))), reader)
                elif method == "Raw + LARC":
                    res = _make_fixed_policy(ctrl, "raw").run(
                        qid=qid, data_row=data_row, similarity=sim, affinity=aff,
                        page_descriptors=desc, query_cues=q_cues, reader=reader, schedule=args.schedule,
                    )
                elif method == "ReSort + LARC":
                    res = _make_fixed_policy(ctrl, "resort").run(
                        qid=qid, data_row=data_row, similarity=sim, affinity=aff,
                        page_descriptors=desc, query_cues=q_cues, reader=reader, schedule=args.schedule,
                    )
                else:
                    recipe = fold_data["recipe"]
                    chosen = seeds if recipe["seed_mode"] == "seed-mean" else [seed]
                    rankers = [load_ranker(fold_data["geo_rankers"][recipe["ranker"]][s]) for s in chosen]
                    o_cfg = OnlineConfig(**fold_data["online_recipe"]) if method == "EviCon (Online)" else OnlineConfig()
                    mode_name = "online" if method == "EviCon (Online)" else "static"
                    pol = EviConPolicy(
                        rankers=rankers, controller=ctrl, delta=float(recipe["delta"]), online_cfg=o_cfg, mode=mode_name
                    )
                    res = pol.run(
                        qid=qid, data_row=data_row, similarity=sim, affinity=aff,
                        page_descriptors=desc, query_cues=q_cues, reader=reader, schedule=args.schedule,
                    )

                by_dom_preds.setdefault(dom, {})[qid] = res.prediction
                by_dom_refs.setdefault(dom, {})[qid] = {
                    "qid": qid,
                    "answer": rec["answer"],
                    "is_sufficient": bool(rec["is_sufficient"]),
                }
                vtoks.append(float(res.cold_visual_tokens or 0))
                calls.append(float(res.logical_calls))

            dom_accs = []
            for dom in sorted(by_dom_preds):
                report, rows = evaluate_dataset(by_dom_preds[dom], by_dom_refs[dom], dom, return_rows=True)
                dom_accs.append(report["factual"]["acc"])
                for r in rows:
                    per_method_rows[method].append(
                        {
                            "seed": seed,
                            "domain": dom,
                            "qid": r["qid"],
                            "doc_id": next(str(x.get("doc_id", x["qid"])) for x in eval_recs if str(x["qid"]) == r["qid"]),
                            "acc_f": float(r["factual"][0]),
                            "strict_f1": float(r["strict"][2]),
                        }
                    )
            seed_macro_acc.append(float(np.mean(dom_accs)))
            seed_vtok.append(float(np.mean(vtoks)))
            seed_calls.append(float(np.mean(calls)))

        metrics_by_method[method] = {
            "macro_acc_f_mean": float(np.mean(seed_macro_acc)),
            "macro_acc_f_sd": float(np.std(seed_macro_acc, ddof=1)) if len(seed_macro_acc) > 1 else 0.0,
            "mean_vtok": float(np.mean(seed_vtok)),
            "mean_calls": float(np.mean(seed_calls)),
        }

    domains = sorted({str(r["domain"]) for r in eval_recs})
    paired: dict[str, Any] = {}
    # Apply Holm-Bonferroni correction across the paired baseline family.
    if "EviCon (Online)" in per_method_rows:
        raw_pvals = {}
        for base in ("Rule-Seq", "Rule-Jump", "Raw + LARC"):
            if base in per_method_rows:
                comp = paired_comparison(
                    per_method_rows["EviCon (Online)"],
                    per_method_rows[base],
                    metric_fn=lambda r: r["acc_f"],
                    domains=domains,
                    seeds=seeds,
                    region="Macro",
                    bootstrap_draws=int(cfg["stats"]["bootstrap_draws"]),
                    sign_flip_draws=int(cfg["stats"]["sign_flip_draws"]),
                )
                paired[f"EviCon (Online) vs {base}"] = comp
                raw_pvals[base] = comp["sign_flip_p"]
        if raw_pvals:
            adj = holm_step_down(raw_pvals)
            for base, p_h in adj.items():
                paired[f"EviCon (Online) vs {base}"]["sign_flip_holm_p"] = p_h

    output = {"split": args.split, "count": len(eval_recs), "metrics": metrics_by_method, "paired_macro_acc_f": paired}
    save_json(args.output_json, output)
    print(f"Saved evaluation report to {args.output_json}")


if __name__ == "__main__":
    main()
