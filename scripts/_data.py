"""Shared dataset, embedding, and prefix-cache loading helpers for EviCon CLI scripts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from evicon.cache import PrefixCacheStore, canonical_json, compute_prefix_cache_key, sha256_text
from evicon.features import (
    PAGE_DESCRIPTOR_NAMES,
    build_geo_features_40d,
    extract_image_descriptors,
    extract_query_cues,
)
from evicon.prompts import build_visual_rag_prompt


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return dict(yaml.safe_load(handle) or {})


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def load_embeddings(npz_path: str | Path) -> dict[str, np.ndarray]:
    """Load precomputed unit embeddings keyed by q:<qid> and p:<page_sha256>."""
    data = np.load(str(npz_path), allow_pickle=False)
    return {key: np.asarray(data[key], dtype=np.float64) for key in data.files}


def resolve_pool_geometry(
    record: Mapping[str, Any],
    embeddings: Mapping[str, np.ndarray] | None = None,
    *,
    image_root: Path | None = None,
    desc_cache: dict[str, dict[str, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]], dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Build similarity, affinity, descriptors, query cues, and 40-D features for one pool."""
    qid = str(record["qid"])
    pages = list(record["pages"])
    k = len(pages)
    page_hashes = [str(p["sha256"]) for p in pages]

    if "similarity" in record and "affinity" in record:
        similarity = np.asarray(record["similarity"], dtype=np.float64)
        affinity = np.asarray(record["affinity"], dtype=np.float64)
    elif embeddings is not None:
        q_vec = embeddings[f"q:{qid}"]
        q_vec = q_vec / max(1e-12, float(np.linalg.norm(q_vec)))
        p_mat = np.stack([embeddings[f"p:{h}"] for h in page_hashes], axis=0)
        p_mat = p_mat / np.maximum(1e-12, np.linalg.norm(p_mat, axis=1, keepdims=True))
        similarity = p_mat @ q_vec
        affinity = np.clip(p_mat @ p_mat.T, -1.0, 1.0)
        np.fill_diagonal(affinity, 1.0)
    else:
        scores = np.asarray([float(p.get("score", 0.0)) for p in pages], dtype=np.float64)
        similarity = scores
        affinity = np.eye(k, dtype=np.float64)

    descriptors: list[dict[str, float]] = []
    for p in pages:
        if "descriptors" in p and all(name in p["descriptors"] for name in PAGE_DESCRIPTOR_NAMES):
            descriptors.append({k_name: float(v) for k_name, v in p["descriptors"].items()})
            continue
        sha = str(p["sha256"])
        if desc_cache is not None and sha in desc_cache:
            descriptors.append(desc_cache[sha])
            continue
        rel = Path(p["path"])
        full = rel if rel.is_absolute() or image_root is None else (image_root / rel)
        desc = extract_image_descriptors(full)
        if desc_cache is not None:
            desc_cache[sha] = desc
        descriptors.append(desc)

    query_cues = extract_query_cues(str(record["query"]))
    feats_40, novelty, orth = build_geo_features_40d(similarity, affinity, descriptors, query_cues)
    return similarity, affinity, descriptors, query_cues, feats_40, novelty, orth


def record_to_data_row(record: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a JSONL dataset record into the label-blind input dictionary."""
    pages = list(record["pages"])
    return {
        "qid": str(record["qid"]),
        "query": str(record["query"]),
        "image": [str(p["path"]) for p in pages],
        "retrieval": [
            {"image": str(p["path"]), "score": float(p.get("score", 0.0)), "rank": idx + 1}
            for idx, p in enumerate(pages)
        ],
    }


class CachedPrefixLookup:
    """Read-only prefix lookup adapter backed by PrefixCacheStore."""

    def __init__(
        self,
        store: PrefixCacheStore,
        records: Sequence[Mapping[str, Any]],
        *,
        model_id: str,
        preprocess_hash: str,
        decode_hash: str,
        seed: int = 42,
    ) -> None:
        self.store = store
        self.model_id = model_id
        self.preprocess_hash = preprocess_hash
        self.decode_hash = decode_hash
        self.seed = seed
        self._by_qid = {str(r["qid"]): r for r in records}
        self._memo: dict[tuple[str, tuple[int, ...]], dict[str, Any]] = {}

    def _cache_key(self, qid: str, prefix_indices: tuple[int, ...]) -> str:
        rec = self._by_qid[qid]
        query = str(rec["query"])
        pages = rec["pages"]
        hashes = [str(pages[i]["sha256"]) for i in prefix_indices]
        prompt_text = build_visual_rag_prompt(query)
        return compute_prefix_cache_key(
            model_id=self.model_id,
            prompt_sha256=sha256_text(prompt_text),
            question_hash=sha256_text(query),
            ordered_page_hashes=hashes,
            preprocess_hash=self.preprocess_hash,
            decode_hash=self.decode_hash,
            seed=self.seed,
        )

    def generate_prefix(
        self,
        qid: str,
        query: str,
        page_indices: Sequence[int],
        page_paths: Sequence[str],
    ) -> dict[str, Any]:
        del query, page_paths
        idx_tuple = tuple(int(i) for i in page_indices)
        memo_key = (str(qid), idx_tuple)
        if memo_key in self._memo:
            return self._memo[memo_key]
        key = self._cache_key(str(qid), idx_tuple)
        hit = self.store.get(key)
        if hit is None:
            raise KeyError(f"Missing cached prefix for qid={qid}, indices={idx_tuple}, key={key}")
        self._memo[memo_key] = hit
        return hit


def default_cache_hashes(config: Mapping[str, Any]) -> tuple[str, str, str, int]:
    """Return (model_id, preprocess_hash, decode_hash, seed) from YAML config."""
    rc = config.get("reader", {})
    model_id = str(rc.get("model_name", "EVisRAG-7B"))
    min_px = int(rc.get("min_pixels", 4 * 28 * 28))
    max_px = int(rc.get("max_pixels_k10", 3072 * 28 * 28))
    preprocess_hash = sha256_text(canonical_json({"min_pixels": min_px, "max_pixels": max_px}))
    decode_hash = sha256_text(
        canonical_json(
            {
                "backend": str(rc.get("backend", "vllm")),
                "dtype": str(rc.get("dtype", "bfloat16")),
                "temperature": float(rc.get("temperature", 0.0)),
                "repetition_penalty": float(rc.get("repetition_penalty", 1.05)),
                "max_tokens": int(rc.get("max_tokens", 1024)),
                "max_model_len": int(rc.get("max_model_len", 12288)),
                "enable_prefix_caching": bool(rc.get("enable_prefix_caching", True)),
                "seed": int(rc.get("seed", 42)),
            }
        )
    )
    seed = int(rc.get("seed", 42))
    return model_id, preprocess_hash, decode_hash, seed
