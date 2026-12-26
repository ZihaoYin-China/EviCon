#!/usr/bin/env python3
"""Encode candidate pools with frozen VisRAG-Ret and populate the prefix cache."""
from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import islice, permutations
from pathlib import Path
import sys
from typing import Iterator

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evicon.cache import PrefixCacheStore
from evicon.reader import FrozenVLMReader, VisRAGRetriever
from scripts._data import load_jsonl, load_yaml, reader_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-jsonl", required=True, help="Input dataset JSONL file.")
    parser.add_argument("--image-root", default=None, help="Base directory for relative image paths.")
    parser.add_argument("--cache-db", required=True, help="Output SQLite prefix cache path.")
    parser.add_argument("--embeddings-npz", default=None, help="Optional output NPZ path for VisRAG-Ret vectors.")
    parser.add_argument("--retriever-model", default=None, help="Path or HF ID for frozen VisRAG-Ret.")
    parser.add_argument("--reader-model", required=True, help="Path or HF ID for frozen VLM reader.")
    parser.add_argument("--backend", choices=("vllm", "transformers"), help="Override reader.backend. Match it in the replay YAML.")
    parser.add_argument("--max-k", type=int, default=3, help="Maximum candidate prefix depth to cache.")
    parser.add_argument("--max-pixels", type=int, default=None, help="Override the per-page pixel cap. Match it in the replay YAML.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def _resolve_path(raw: str, image_root: Path | None) -> str:
    p = Path(raw)
    return str(p if p.is_absolute() or image_root is None else (image_root / p))


def prefix_orders(k: int) -> Iterator[tuple[int, ...]]:
    """Cover every possible ordering for small pools without enumerating long pools."""
    for depth in range(1, k + 1):
        if k <= 3:
            yield from permutations(range(k), depth)
        else:
            yield tuple(range(depth))


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    reader_cfg = reader_config(cfg, max_k=args.max_k)
    if args.backend is not None:
        reader_cfg = replace(reader_cfg, backend=args.backend)
    if args.max_pixels is not None:
        reader_cfg = replace(reader_cfg, max_pixels=args.max_pixels)
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if bool(args.embeddings_npz) != bool(args.retriever_model):
        raise ValueError("Supply --retriever-model and --embeddings-npz together.")
    image_root = Path(args.image_root) if args.image_root else None
    records = load_jsonl(args.dataset_jsonl)
    if len({str(r["qid"]) for r in records}) != len(records):
        raise ValueError("Each record needs a unique qid across all domains and splits.")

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
        del retriever

    store = PrefixCacheStore(args.cache_db)
    reader = FrozenVLMReader(
        args.reader_model,
        reader_cfg,
        cache=store,
        local_files_only=args.local_files_only,
    )

    def requests():
        for rec in records:
            pages = rec["pages"][: args.max_k]
            for indices in prefix_orders(len(pages)):
                prefix = [pages[i] for i in indices]
                yield {
                    "qid": rec["qid"],
                    "query": rec["query"],
                    "page_paths": [_resolve_path(p["path"], image_root) for p in prefix],
                    "page_hashes": [str(p["sha256"]) for p in prefix],
                }

    pending = requests()
    while batch := list(islice(pending, args.batch_size)):
        reader.generate_batch(batch, use_cache=True)
    print(f"Prefix cache ready at {args.cache_db} ({store.count()} entries)")


if __name__ == "__main__":
    main()
