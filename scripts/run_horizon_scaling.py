#!/usr/bin/env python3
"""Evaluate horizon scaling across K in {3, 5, 10, 20} and unit-step vs sparse checkpoints."""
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
from evicon.evaluation import evaluate_dataset
from evicon.inference import EviConPolicy, make_checkpoints, run_rule_seq
from evicon.larc import CalibratedLARC
from evicon.online import OnlineConfig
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
    parser.add_argument("--bundle-pt", required=True)
    parser.add_argument("--embeddings-npz", default=None)
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--budgets", nargs="+", type=int, default=[3, 5, 10, 20])
    parser.add_argument("--schedules", nargs="+", choices=("plus_one", "sparse", "one_shot"), default=["plus_one", "sparse", "one_shot"])
    parser.add_argument("--mode", choices=("static", "online"), default="static")
    parser.add_argument("--seed", type=int, default=None, help="Controller seed (defaults to 42 if present, else first seed in bundle).")
    parser.add_argument("--fold", default=None, help="Holdout fold key in bundle_pt (defaults to first fold).")
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def _truncate_record(rec: dict[str, Any], k: int) -> dict[str, Any]:
    out = dict(rec)
    out["pages"] = list(rec["pages"])[:k]
    if "similarity" in rec:
        out["similarity"] = list(rec["similarity"])[:k]
    if "affinity" in rec:
        out["affinity"] = [row[:k] for row in rec["affinity"][:k]]
    return out


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    records = load_jsonl(args.dataset_jsonl)
    embeddings = load_embeddings(args.embeddings_npz) if args.embeddings_npz else None
    image_root = Path(args.image_root) if args.image_root else None
    model_id, pre_h, dec_h, r_seed = default_cache_hashes(cfg)
    store = PrefixCacheStore(args.cache_db, read_only=True)
    reader = CachedPrefixLookup(
        store, records, model_id=model_id, preprocess_hash=pre_h, decode_hash=dec_h, seed=r_seed
    )

    bundle = torch.load(args.bundle_pt, map_location="cpu", weights_only=True)
    seed = args.seed if args.seed is not None else (42 if 42 in bundle["seeds"] else int(bundle["seeds"][0]))
    fold_key = args.fold or next(iter(bundle["folds"]))
    fold_data = bundle["folds"][fold_key]
    recipe = fold_data["recipe"]
    chosen_seeds = bundle["seeds"] if recipe["seed_mode"] == "seed-mean" else [seed]
    rankers = [load_ranker(fold_data["geo_rankers"][recipe["ranker"]][s]) for s in chosen_seeds]
    ctrl = CalibratedLARC(
        fold_data["controllers"][seed],
        abstain_margin=float(cfg["control"]["abstain_margin"]),
        abstain_guard=bool(cfg["control"]["abstain_guard"]),
    )
    online_cfg = OnlineConfig(**fold_data["online_recipe"]) if args.mode == "online" else OnlineConfig()
    policy = EviConPolicy(
        rankers=rankers,
        controller=ctrl,
        delta=float(recipe["delta"]),
        online_cfg=online_cfg,
        mode=args.mode,
    )

    results: list[dict[str, Any]] = []
    desc_cache: dict[str, dict[str, float]] = {}

    # Truncate each candidate pool to budget K while keeping prefix order intact.
    for k in args.budgets:
        eligible = [_truncate_record(r, k) for r in records if len(r["pages"]) >= k]
        if not eligible:
            continue
        for sched in args.schedules:
            preds: dict[str, dict[str, Any]] = {}
            refs: dict[str, dict[str, Any]] = {}
            vtoks: list[float] = []
            depths: list[int] = []
            calls: list[int] = []
            for rec in eligible:
                qid = str(rec["qid"])
                data_row = record_to_data_row(rec)
                sim, aff, desc, q_cues, _, _, _ = resolve_pool_geometry(
                    rec, embeddings, image_root=image_root, desc_cache=desc_cache
                )
                res = policy.run(
                    qid=qid,
                    data_row=data_row,
                    similarity=sim,
                    affinity=aff,
                    page_descriptors=desc,
                    query_cues=q_cues,
                    reader=reader,
                    schedule=sched,
                )
                preds[qid] = res.prediction
                refs[qid] = {"qid": qid, "answer": rec["answer"], "is_sufficient": bool(rec["is_sufficient"])}
                vtoks.append(float(res.cold_visual_tokens or 0))
                depths.append(res.depth)
                calls.append(res.logical_calls)

            # Use the holdout domain label so evaluation selects matching metrics (e.g., ANLS).
            dom_label = str(eligible[0]["domain"])
            ev = evaluate_dataset(preds, refs, dom_label)
            results.append(
                {
                    "budget_k": k,
                    "schedule": sched,
                    "checkpoints": list(make_checkpoints(k, sched)),
                    "mode": args.mode,
                    "count": len(eligible),
                    "acc_f": ev["factual"]["acc"],
                    "em": ev["factual"]["em"],
                    "tok_f1": ev["factual"]["f1"],
                    "mean_vtok": float(np.mean(vtoks)),
                    "mean_calls": float(np.mean(calls)),
                    "mean_depth": float(np.mean(depths)),
                    "max_depth_rate": float(np.mean([d == k for d in depths])),
                }
            )

    save_json(args.output_json, {"fold": fold_key, "seed": seed, "rows": results})
    print(f"Saved horizon scaling report ({len(results)} configs) to {args.output_json}")


if __name__ == "__main__":
    main()
