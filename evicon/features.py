"""Zero-preread 29-D base descriptors and 40-D Gram-geometry features for Geo-LUPI-CAVER."""
from __future__ import annotations

from collections import Counter
import io
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageFilter

MIN_VISUAL_PIXELS = 4 * 28 * 28
MAX_VISUAL_PIXELS = 3072 * 28 * 28

QUERY_CUE_NAMES: tuple[str, ...] = (
    "query_length_words",
    "query_length_chars",
    "query_number_count",
    "query_word_entropy",
    "query_yesno",
    "query_what",
    "query_which",
    "query_how",
    "query_when",
    "query_where",
    "query_who",
    "query_why",
    "query_has_choice",
)

PAGE_DESCRIPTOR_NAMES: tuple[str, ...] = (
    "est_visual_tokens",
    "aspect_ratio",
    "grayscale_entropy",
    "edge_density",
)

BASE_FEATURE_NAMES_29D: tuple[str, ...] = (
    "visrag_zscore",
    "visrag_softmax_prob",
    "visrag_gap_to_top1",
    "visrag_gap_to_next",
    "visrag_pool_entropy",
    "visrag_rank_norm",
    "orig_rank_norm",
    "max_cos_to_higher_rank",
    "mean_cos_to_pool",
    "min_cos_to_pool",
    "marginal_novelty",
    "sim_to_top1_page",
    "rel_visual_tokens",
    "rel_aspect_ratio",
    "rel_grayscale_entropy",
    "rel_edge_density",
    *QUERY_CUE_NAMES,
)

GEOMETRY_FEATURE_NAMES_11D: tuple[str, ...] = (
    "mmr_0.3_z",
    "mmr_0.5_z",
    "mmr_0.7_z",
    "pairwise_candidate_cos_std",
    "pairwise_pool_cos_std",
    "top_visrag_orthogonal_query_cos",
    "norm_residual_from_top1_z",
    "pool_centroid_cos_z",
    "query_centroid_gap_z",
    "sharp_softmax_prob_T10",
    "sharp_softmax_entropy_T10",
)

GEO_FEATURE_NAMES_40D: tuple[str, ...] = (
    *BASE_FEATURE_NAMES_29D,
    *GEOMETRY_FEATURE_NAMES_11D,
)

_YESNO_STARTERS = frozenset(
    {"are", "is", "was", "were", "do", "did", "does", "can", "could", "has", "have", "will"}
)
_WH_WORDS = ("what", "which", "how", "when", "where", "who", "why")


def stable_desc_order(scores: Sequence[float] | np.ndarray) -> tuple[int, ...]:
    """Return indices sorted by descending score, breaking ties by original slot index."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0 or not np.isfinite(arr).all():
        raise ValueError("Expected nonempty finite 1-D score vector")
    return tuple(np.argsort(-arr, kind="stable").tolist())


def within_pool_zscore(values: np.ndarray) -> np.ndarray:
    """Population standardization within one candidate pool (zero-variance -> 0)."""
    arr = np.asarray(values, dtype=np.float64)
    centered = arr - arr.mean(axis=0)
    scale = arr.std(axis=0)
    return np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 1e-12)


def _shannon_entropy(probs: Sequence[float] | np.ndarray) -> float:
    return float(-sum(float(p) * math.log(float(p)) for p in probs if float(p) > 0.0))


def estimate_visual_tokens(
    height: int,
    width: int,
    *,
    min_pixels: int = MIN_VISUAL_PIXELS,
    max_pixels: int = MAX_VISUAL_PIXELS,
) -> int:
    """Estimate Qwen-VL visual tokens after smart resize (2x2 merge of 14px patches)."""
    # Round to the 28 px merged-patch stride (14 px patch, 2x2 merge) and clamp pixel area.
    factor = 28
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image dimensions: {(height, width)}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"Unsupported extreme aspect ratio: {(height, width)}")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return (h_bar * w_bar) // (factor * factor)


def extract_image_descriptors(source: Image.Image | bytes | str | Path) -> dict[str, float]:
    """Compute grayscale and aspect-ratio descriptors for a page image."""
    def _from_pil(img: Image.Image) -> dict[str, float]:
        width, height = img.size
        gray = img.convert("L")
        small = gray.copy()
        small.thumbnail((256, 256))
        arr = np.asarray(small, dtype=np.float64)
        hist = np.asarray(small.histogram(), dtype=np.float64) / arr.size
        edges = np.asarray(small.filter(ImageFilter.FIND_EDGES), dtype=np.float64)
        return {
            "img_width": float(width),
            "img_height": float(height),
            "aspect_ratio": float(width) / max(1.0, float(height)),
            "est_visual_tokens": float(estimate_visual_tokens(height, width)),
            "grayscale_mean": float(arr.mean() / 255.0),
            "grayscale_std": float(arr.std() / 255.0),
            "grayscale_entropy": _shannon_entropy(hist),
            "edge_density": float(edges.mean() / 255.0),
        }

    if isinstance(source, Image.Image):
        return _from_pil(source)
    if isinstance(source, (bytes, bytearray)):
        with Image.open(io.BytesIO(source)) as img:
            return _from_pil(img)
    with Image.open(Path(source)) as img:
        return _from_pil(img)


def extract_query_cues(query: str) -> dict[str, float]:
    """Extract the 13 lexical query indicators used by Geo-LUPI-CAVER."""
    q = str(query).casefold()
    words = re.findall(r"[a-z0-9]+", q)
    counts = Counter(words)
    first = words[0] if words else ""
    total = max(1, len(words))
    cues: dict[str, float] = {
        "query_length_words": float(len(words)),
        "query_length_chars": float(len(query)),
        "query_number_count": float(len(re.findall(r"\d+(?:[.,]\d+)?", q))),
        "query_word_entropy": _shannon_entropy([c / total for c in counts.values()]),
        "query_yesno": float(first in _YESNO_STARTERS),
    }
    for wh in _WH_WORDS:
        cues[f"query_{wh}"] = float(first == wh)
    cues["query_has_choice"] = float("choices:" in q or bool(re.search(r"\([a-e]\)", q)))
    return cues


def orthogonal_alignment(
    similarity: np.ndarray,
    affinity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute residual alignment matrix O_{q,i,j} and residual norms ||b_{ij}||_2 from unit embeddings.

    Uses the Gram-matrix identity:
      b_{ij} = p_i - A_{ij} p_j
      ||b_{ij}||_2 = sqrt(max(0, 1 - A_{ij}^2))
      <u_q, b_{ij}> = s_i - A_{ij} s_j
    """
    s = np.asarray(similarity, dtype=np.float64)
    a = np.clip(np.asarray(affinity, dtype=np.float64), -1.0, 1.0)
    k = len(s)
    if s.shape != (k,) or a.shape != (k, k):
        raise ValueError(f"Mismatched similarity {s.shape} and affinity {a.shape} shapes")
    residual_norm = np.sqrt(np.maximum(0.0, 1.0 - a * a))
    # Guard against collinear or identical page embeddings where ||b_{ij}|| -> 0.
    residual_dot = s[:, None] - a * s[None, :]
    orth = np.divide(residual_dot, residual_norm, out=np.zeros_like(a), where=residual_norm > 1e-12)
    return orth, residual_norm


def build_base_features_29d(
    similarity: Sequence[float] | np.ndarray,
    affinity: np.ndarray,
    page_descriptors: Sequence[Mapping[str, float]],
    query_cues: Mapping[str, float],
) -> np.ndarray:
    """Build the K-agnostic 29-D base feature matrix of shape (K, 29)."""
    s = np.asarray(similarity, dtype=np.float64)
    a = np.clip(np.asarray(affinity, dtype=np.float64), -1.0, 1.0).copy()
    k = len(s)
    if k < 1 or s.shape != (k,) or a.shape != (k, k) or len(page_descriptors) != k:
        raise ValueError("Inconsistent pool shapes for 29-D feature construction")
    np.fill_diagonal(a, 1.0)

    ordering = stable_desc_order(s)
    ranks = np.empty(k, dtype=np.int64)
    for r, idx in enumerate(ordering):
        ranks[idx] = r

    z = within_pool_zscore(s)
    exp_z = np.exp(z - z.max())
    probs = exp_z / exp_z.sum()
    ent = _shannon_entropy(probs)
    gap_top = z.max() - z
    gap_next = np.zeros(k, dtype=np.float64)
    order_arr = np.asarray(ordering, dtype=np.int64)
    if k > 1:
        gap_next[order_arr[:-1]] = z[order_arr[:-1]] - z[order_arr[1:]]

    # Pairwise redundancy features relative to strictly higher-ranked pages.
    max_higher = np.zeros(k, dtype=np.float64)
    mean_peer = np.ones(k, dtype=np.float64)
    min_peer = np.ones(k, dtype=np.float64)
    sim_to_top1 = np.ones(k, dtype=np.float64)
    for r, idx in enumerate(ordering):
        if r > 0:
            max_higher[idx] = float(a[idx, order_arr[:r]].max())
            sim_to_top1[idx] = float(a[idx, order_arr[0]])
        if k > 1:
            others = np.delete(a[idx], idx)
            mean_peer[idx] = float(others.mean())
            min_peer[idx] = float(others.min())

    denom = float(max(1, k - 1))
    cos_rank_norm = ranks.astype(np.float64) / denom
    orig_rank_norm = np.arange(k, dtype=np.float64) / denom
    marginal_novelty = 1.0 - max_higher

    raw_page = np.asarray(
        [[float(desc[name]) for name in PAGE_DESCRIPTOR_NAMES] for desc in page_descriptors],
        dtype=np.float64,
    )
    rel_page = within_pool_zscore(raw_page)
    # Broadcast query-level cues across every candidate slot in the pool.
    q_vec = np.asarray([float(query_cues[name]) for name in QUERY_CUE_NAMES], dtype=np.float64)
    q_mat = np.broadcast_to(q_vec[None, :], (k, len(QUERY_CUE_NAMES)))

    matrix = np.column_stack(
        [
            z,
            probs,
            gap_top,
            gap_next,
            np.full(k, ent, dtype=np.float64),
            cos_rank_norm,
            orig_rank_norm,
            max_higher,
            mean_peer,
            min_peer,
            marginal_novelty,
            sim_to_top1,
            rel_page,
            q_mat,
        ]
    ).astype(np.float32)

    if matrix.shape != (k, 29) or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid 29-D feature matrix: shape={matrix.shape}")
    return matrix


def build_geo_features_40d(
    similarity: Sequence[float] | np.ndarray,
    affinity: np.ndarray,
    page_descriptors: Sequence[Mapping[str, float]],
    query_cues: Mapping[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the K-agnostic 40-D Geo-LUPI-CAVER features, novelty, and orthogonal matrices.

    Returns (features_40d, novelty_matrix, orth_matrix) where:
      - features_40d has shape (K, 40) (float32).
      - novelty_matrix is 1 - A of shape (K, K) (float64).
      - orth_matrix is O_{q,i,j} of shape (K, K) (float64).
    """
    s = np.asarray(similarity, dtype=np.float64)
    a = np.clip(np.asarray(affinity, dtype=np.float64), -1.0, 1.0).copy()
    k = len(s)
    if k < 2 or s.shape != (k,) or a.shape != (k, k):
        raise ValueError(f"40-D geometry requires K >= 2, got K={k}")
    if not (np.isfinite(s).all() and np.isfinite(a).all()):
        raise ValueError("Non-finite similarity or affinity inputs")
    np.fill_diagonal(a, 1.0)

    base_29 = build_base_features_29d(s, a, page_descriptors, query_cues)
    ordering = stable_desc_order(s)
    ranks = np.empty(k, dtype=np.int64)
    for r, idx in enumerate(ordering):
        ranks[idx] = r
    top = ordering[0]

    # MMR penalty against strictly higher-ranked pages in descending similarity order.
    higher = ranks[:, None] > ranks[None, :]
    redundancy = np.where(higher, a, -np.inf).max(axis=1)
    redundancy[ranks == 0] = 0.0
    mmr = s[:, None] - redundancy[:, None] * np.asarray([0.3, 0.5, 0.7], dtype=np.float64)

    orth, residual_norm = orthogonal_alignment(s, a)
    others = a[~np.eye(k, dtype=bool)].reshape(k, k - 1)
    cand_std = others.std(axis=1)
    pool_std = np.full(k, a[np.triu_indices(k, 1)].std(), dtype=np.float64)

    # Pool centroid norm directly from the Gram matrix: ||mean(p_i)|| = sqrt(sum(A)) / K.
    centroid_len = math.sqrt(max(0.0, float(a.sum()))) / k
    centroid_cos = a.mean(axis=1) / centroid_len if centroid_len > 1e-12 else np.zeros(k, dtype=np.float64)
    q_centroid = float(s.mean()) / centroid_len if centroid_len > 1e-12 else 0.0
    query_centroid_gap = s - q_centroid

    z_block = within_pool_zscore(
        np.column_stack([mmr, residual_norm[:, top], centroid_cos, query_centroid_gap])
    )
    # Sharp temperature-10 softmax captures top-end probability concentration.
    sharp = np.exp(10.0 * (s - s.max()))
    sharp_prob = sharp / sharp.sum()
    sharp_ent = _shannon_entropy(sharp_prob)

    features = np.column_stack(
        [
            base_29,
            z_block[:, :3],
            cand_std,
            pool_std,
            orth[:, top],
            z_block[:, 3:],
            sharp_prob,
            np.full(k, sharp_ent, dtype=np.float64),
        ]
    ).astype(np.float32)

    if features.shape != (k, 40) or not np.isfinite(features).all():
        raise ValueError(f"Invalid 40-D feature matrix: shape={features.shape}")
    return features, 1.0 - a, orth


def build_geo_features_from_embeddings(
    query_vec: np.ndarray,
    page_vecs: np.ndarray,
    page_descriptors: Sequence[Mapping[str, float]],
    query_cues: Mapping[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute similarity, Gram affinity, and 40-D features directly from embeddings."""
    q = np.asarray(query_vec, dtype=np.float64)
    p = np.asarray(page_vecs, dtype=np.float64)
    q = q / max(1e-12, float(np.linalg.norm(q)))
    p_norms = np.maximum(1e-12, np.linalg.norm(p, axis=1, keepdims=True))
    p = p / p_norms
    similarity = p @ q
    affinity = np.clip(p @ p.T, -1.0, 1.0)
    np.fill_diagonal(affinity, 1.0)
    feats_40, novelty, orth = build_geo_features_40d(similarity, affinity, page_descriptors, query_cues)
    return feats_40, novelty, orth, similarity, affinity
