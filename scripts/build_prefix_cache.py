#!/usr/bin/env python3
"""Encode candidate pools with frozen VisRAG-Ret and populate the prefix cache."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evicon.cache import PrefixCacheStore
from evicon.reader import FrozenVLMReader, ReaderConfig, VisRAGRetriever
from scripts._data import load_jsonl, load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-jsonl", required=True, help="Input dataset JSONL file.")
    parser.add_argument("--image-root", default=None, help="Base directory for relative image paths.")
    parser.add_argument("--cache-db", required=True, help="Output SQLite prefix cache path.")
    parser.add_argument("--embeddings-npz", default=None, help="Optional output NPZ path for VisRAG-Ret vectors.")
    parser.add_argument("--retriever-model", default=None, help="Path or HF ID for frozen VisRAG-Ret.")
    parser.add_argument("--reader-model", required=True, help="Path or HF ID for frozen VLM reader.")
    parser.add_argument("--backend", choices=("vllm", "transformers"), default="vllm")
    parser.add_argument("--max-k", type=int, default=3, help="Maximum candidate prefix depth to cache.")
    parser.add_argument("--max-pixels", type=int, default=None, help="Override max visual pixels per page.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def _resolve_path(raw: str, image_root: Path | None) -> str:
    p = Path(raw)
    return str(p if p.is_absolute() or image_root is None else (image_root / p))


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    rc = cfg.get("reader", {})
    image_root = Path(args.image_root) if args.image_root else None
    records = load_jsonl(args.dataset_jsonl)

    # Optionally encode queries and deduplicated page images with frozen VisRAG-Ret.
    if args.retriever_model and args.embeddings_npz:
        retriever = VisRAGRetriever(args.retriever_model, local_files_only=args.local_files_only)
        q_vecs = retriever.encode_queries([r["query"] for r in records], batch_size=args.batch_size)
        arrays: dict[str, np.ndarray] = {}
        for rec, vec in zip(records, q_vecs):
            arrays[f"q:{rec['qid']}"] = vec

        unique_pages: dict[str, str] = {}
        for rec in records:
            for page in rec["pages"][: args.max_k]:
                unique_pages.setdefault(str(page["sha256"]), _resolve_path(page["path"], image_root))
        page_hashes = list(unique_pages)
        page_paths = [unique_pages[h] for h in page_hashes]
        p_vecs = retriever.encode_pages(page_paths, batch_size=max(1, args.batch_size // 2))
        for h, vec in zip(page_hashes, p_vecs):
            arrays[f"p:{h}"] = vec

        out_npz = Path(args.embeddings_npz)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(out_npz), **arrays)
        print(f"Saved {len(records)} query and {len(page_hashes)} page embeddings to {out_npz}")

    # Lower max pixel cap for K >= 20 so long-budget prefixes stay within max_model_len.
    default_max_px = rc.get("max_pixels_k20", 903168) if args.max_k >= 20 else rc.get("max_pixels_k10", 2408448)
    reader_cfg = ReaderConfig(
        model_name=str(rc.get("model_name", "EVisRAG-7B")),
        backend=args.backend,
        dtype=str(rc.get("dtype", "bfloat16")),
        temperature=float(rc.get("temperature", 0.0)),
        repetition_penalty=float(rc.get("repetition_penalty", 1.05)),
        max_tokens=int(rc.get("max_tokens", 1024)),
        max_model_len=int(rc.get("max_model_len", 12288)),
        min_pixels=int(rc.get("min_pixels", 4 * 28 * 28)),
        max_pixels=int(args.max_pixels if args.max_pixels is not None else default_max_px),
        enable_prefix_caching=bool(rc.get("enable_prefix_caching", True)),
        max_num_seqs=int(rc.get("max_num_seqs", 16)),
        limit_images=max(3, args.max_k),
        seed=int(rc.get("seed", 42)),
    )
    store = PrefixCacheStore(args.cache_db)
    reader = FrozenVLMReader(
        args.reader_model,
        reader_cfg,
        cache=store,
        local_files_only=args.local_files_only,
    )

    # Build all cumulative prefixes 1..K in input order for offline cache replay.
    requests = []
    for rec in records:
        pages = rec["pages"][: args.max_k]
        for depth in range(1, len(pages) + 1):
            prefix = pages[:depth]
            requests.append(
                {
                    "qid": rec["qid"],
                    "query": rec["query"],
                    "page_paths": [_resolve_path(p["path"], image_root) for p in prefix],
                    "page_hashes": [str(p["sha256"]) for p in prefix],
                }
            )

    for start in range(0, len(requests), args.batch_size):
        reader.generate_batch(requests[start : start + args.batch_size], use_cache=True)
    print(f"Prefix cache ready at {args.cache_db} ({store.count()} entries)")


if __name__ == "__main__":
    main()
