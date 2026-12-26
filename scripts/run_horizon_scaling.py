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
from evicon.inference import EviConPolicy, make_checkpoints
from evicon.larc import CalibratedLARC
from evicon.online import OnlineConfig
from evicon.reader import FrozenVLMReader
from scripts._data import (
    CachedPrefixLookup,
    default_cache_hashes,
    load_embeddings,
    load_jsonl,
    load_yaml,
    reader_config,
    record_to_data_row,
    resolve_pool_geometry,
    save_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-jsonl", required=True)
    parser.add_argument("--cache-db", required=True)
    parser.add_argument("--cache-max-k", type=int, help="Match the cache builder's --max-k (default: largest eligible budget).")
    parser.add_argument("--reader-model", help="Optional GPU reader to cache unseen ordered prefixes. Omit for read-only CPU replay.")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--bundle-pt", required=True)
    parser.add_argument("--embeddings-npz", default=None)
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--budgets", nargs="+", type=int, default=[3, 5, 10, 20])
    parser.add_argument("--schedules", nargs="+", choices=("plus_one", "sparse", "one_shot"), default=["plus_one", "sparse", "one_shot"])
    parser.add_argument("--mode", choices=("static", "online"), default="static")
    parser.add_argument("--seed", type=int, default=None, help="Controller seed (defaults to 42 if present, else first seed in bundle).")
    parser.add_argument("--fold", default=None, help="Holdout fold key in bundle_pt (required for bundles with multiple folds).")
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
    if not records:
        raise ValueError("Empty dataset")
    largest_pool = max(len(r["pages"]) for r in records)
    eligible_budgets = [k for k in args.budgets if k <= largest_pool]
    if not eligible_budgets or min(args.budgets) < 1:
        raise ValueError("Provide positive budgets with at least one eligible pool.")
    max_k = args.cache_max_k if args.cache_max_k is not None else max(eligible_budgets)
    if max_k < max(eligible_budgets):
        raise ValueError("--cache-max-k cannot be smaller than the largest eligible budget.")
    settings = reader_config(cfg, max_k=max_k)
    model_id, pre_h, dec_h, r_seed = default_cache_hashes(cfg, max_k=max_k)
    store = PrefixCacheStore(args.cache_db, read_only=not args.reader_model)
    fill_reader = None
    if args.reader_model:
        fill_reader = FrozenVLMReader(
            args.reader_model, settings,
            cache=store, local_files_only=args.local_files_only,
        )
    reader = CachedPrefixLookup(
        store, records, model_id=model_id, preprocess_hash=pre_h, decode_hash=dec_h,
        seed=r_seed, fill_reader=fill_reader, image_root=image_root,
    )

    bundle = torch.load(args.bundle_pt, map_location="cpu", weights_only=True)
    seed = args.seed if args.seed is not None else (42 if 42 in bundle["seeds"] else int(bundle["seeds"][0]))
    if not args.fold and len(bundle["folds"]) != 1:
        raise ValueError("Multiple folds in this bundle. Select the transfer policy with --fold.")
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
            vtoks: list[float | None] = []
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
                refs[qid] = {"qid": qid, "answer": rec.get("factual_answer", rec["answer"]), "is_sufficient": bool(rec["is_sufficient"])}
                vtoks.append(res.cold_visual_tokens)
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
                    "mean_vtok": float(np.mean(vtoks)) if None not in vtoks else None,
                    "mean_calls": float(np.mean(calls)),
                    "mean_depth": float(np.mean(depths)),
                    "max_depth_rate": float(np.mean([d == k for d in depths])),
                }
            )

    save_json(args.output_json, {
        "fold": fold_key, "seed": seed, "cache_max_k": max_k, "max_pixels": settings.max_pixels,
        "rows": results,
    })
    print(f"Saved horizon scaling report ({len(results)} configs) to {args.output_json}")


if __name__ == "__main__":
    main()
