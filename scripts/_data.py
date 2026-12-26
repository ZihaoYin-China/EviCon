"""Shared dataset, embedding, and prefix-cache loading helpers for EviCon CLI scripts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from evicon.cache import PrefixCacheStore, sha256_text
from evicon.features import (
    PAGE_DESCRIPTOR_NAMES,
    build_geo_features_40d,
    extract_image_descriptors,
    extract_query_cues,
)
from evicon.reader import FrozenVLMReader, ReaderConfig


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
    """Replay ordered prefixes. Only an explicitly provided reader can fill misses."""

    def __init__(
        self,
        store: PrefixCacheStore,
        records: Sequence[Mapping[str, Any]],
        *,
        model_id: str,
        preprocess_hash: str,
        decode_hash: str,
        seed: int = 42,
        fill_reader: FrozenVLMReader | None = None,
        image_root: Path | None = None,
    ) -> None:
        self.store = store
        self.model_id = model_id
        self.preprocess_hash = preprocess_hash
        self.decode_hash = decode_hash
        self.seed = seed
        self.fill_reader = fill_reader
        self.image_root = image_root
        if fill_reader is not None:
            if store.read_only or fill_reader.cache is not store:
                raise ValueError("The live reader must use the same writable cache.")
            if (fill_reader.cfg.model_name, fill_reader.preprocess_hash,
                fill_reader.decode_hash, fill_reader.cfg.seed) != (model_id, preprocess_hash, decode_hash, seed):
                raise ValueError("Reader settings do not match the replay configuration.")
        self._by_qid = {str(r["qid"]): r for r in records}
        if len(self._by_qid) != len(records):
            raise ValueError("Each record needs a unique qid across all domains and splits.")
        self._memo: dict[tuple[str, tuple[int, ...]], dict[str, Any]] = {}

    def generate_prefix(
        self,
        qid: str,
        query: str,
        page_indices: Sequence[int],
        page_paths: Sequence[str],
    ) -> dict[str, Any]:
        del page_paths
        rec = self._by_qid[str(qid)]
        if query != rec["query"]:
            raise ValueError(f"Query text does not match qid={qid}")
        idx_tuple = tuple(int(i) for i in page_indices)
        memo_key = (str(qid), idx_tuple)
        if memo_key in self._memo:
            return self._memo[memo_key]
        pages = [rec["pages"][i] for i in idx_tuple]
        hashes = [str(p["sha256"]) for p in pages]
        hit = self.store.get_for_replay(
            model_id=self.model_id, question_hash=sha256_text(query), ordered_page_hashes=hashes,
            preprocess_hash=self.preprocess_hash, decode_hash=self.decode_hash, seed=self.seed,
        )
        if hit is None and self.fill_reader is not None:
            root = self.image_root or Path(".")
            paths = [str(root / p["path"]) for p in pages]
            hit = self.fill_reader.generate_prefix(qid, query, idx_tuple, paths, page_hashes=hashes)
        if hit is None:
            raise KeyError(
                f"Missing cached prefix for qid={qid}, indices={idx_tuple}. "
                "Check the cache, reader configuration and pixel cap. For long pools, "
                "run run_horizon_scaling.py with --reader-model to fill missing prefixes."
            )
        self._memo[memo_key] = hit
        return hit


def reader_config(config: Mapping[str, Any], *, max_k: int = 3) -> ReaderConfig:
    """Use the same reader settings for cache construction and replay."""
    if max_k < 1:
        raise ValueError("max_k must be positive")
    rc = config.get("reader", {})
    max_px = rc.get("max_pixels_k20", 903168) if max_k >= 20 else rc.get("max_pixels_k10", 2408448)
    return ReaderConfig(
        model_name=str(rc.get("model_name", "EVisRAG-7B")),
        backend=str(rc.get("backend", "vllm")),
        dtype=str(rc.get("dtype", "bfloat16")),
        temperature=float(rc.get("temperature", 0.0)),
        repetition_penalty=float(rc.get("repetition_penalty", 1.05)),
        max_tokens=int(rc.get("max_tokens", 1024)),
        max_model_len=int(rc.get("max_model_len", 12288)),
        min_pixels=int(rc.get("min_pixels", 4 * 28 * 28)),
        max_pixels=int(max_px),
        enable_prefix_caching=bool(rc.get("enable_prefix_caching", True)),
        max_num_seqs=int(rc.get("max_num_seqs", 16)),
        limit_images=max(3, max_k),
        seed=int(rc.get("seed", 42)),
    )


def default_cache_hashes(config: Mapping[str, Any], *, max_k: int = 3) -> tuple[str, str, str, int]:
    """Derive replay hashes without loading the model or processor."""
    rc = reader_config(config, max_k=max_k)
    reader = FrozenVLMReader(rc.model_name, rc)
    return rc.model_name, reader.preprocess_hash, reader.decode_hash, rc.seed
