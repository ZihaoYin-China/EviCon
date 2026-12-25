"""Controller-Aware Value Estimation and Reranking (CAVER) and Geo-LUPI-CAVER."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .features import stable_desc_order, within_pool_zscore
from .parsing import evidence_index_stats, prediction_features


@dataclass(frozen=True)
class CAVERConfig:
    """Hyperparameters for CAVER utility targets and RankNet training."""

    support_evidence_weight: float = 0.45
    no_relevant_penalty: float = 0.20
    retrieval_score_weight: float = 0.05
    repair_gain: float = 2.0
    base_failure_gain: float = 1.0
    controller_uncertainty_gain: float = 0.5
    keep_correct_top1_reward: float = 1.0
    distractor_penalty: float = 1.0
    move_cost: float = 0.02
    false_evidence_penalty: float = 0.8
    keep_original_unanswerable_reward: float = 0.4
    no_relevant_preserve_reward: float = 0.2
    insufficient_pair_weight: float = 0.0
    distractor_pair_weight: float = 2.0
    repair_pair_weight: float = 3.0
    easy_pair_weight: float = 0.5
    hard_pair_weight: float = 0.25
    pair_weight_floor: float = 1e-4
    pair_gap_eps: float = 1e-8
    hidden_dim: int = 32
    dropout: float = 0.05
    lr: float = 0.01
    epochs: int = 300
    weight_decay_grid: tuple[float, ...] = field(default=(0.001, 0.01, 0.05))
    delta_grid: tuple[float, ...] = field(default=(0.0, 0.05, 0.10, 0.20))
    preread_risk_margin: float = 0.10


class GeoRanker(nn.Module):
    """Two-layer MLP ranker (1,345 parameters for 40-D inputs with hidden_dim=32)."""

    def __init__(self, input_dim: int = 40, hidden_dim: int = 32, dropout: float = 0.05) -> None:
        super().__init__()
        if hidden_dim <= 0:
            self.net: nn.Module = nn.Linear(input_dim, 1)
        else:
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def compute_slot_support(
    retrieval_score: float,
    is_gold: bool,
    mask: bool,
    ev_pos: float,
    ev_neg: float,
    cfg: CAVERConfig | None = None,
) -> float:
    """Compute immediate slot support S_{q,i}."""
    c = cfg or CAVERConfig()
    gated_gold = 1.0 if (mask and is_gold) else 0.0
    return (
        gated_gold
        + c.support_evidence_weight * float(ev_pos)
        - c.no_relevant_penalty * float(ev_neg)
        + c.retrieval_score_weight * float(retrieval_score)
    )


def compute_proxy_utility(
    *,
    is_sufficient: bool,
    slot_idx: int,
    support: float,
    ev_neg: float,
    c1: bool,
    c_full: bool,
    c_anchor: bool,
    xi_uncertain: bool,
    cfg: CAVERConfig | None = None,
) -> float:
    """Compute sufficiency-conditioned proxy utility U_{q,i}."""
    c = cfg or CAVERConfig()
    is_leader = slot_idx == 0
    # Insufficient pool: favor keeping slot 0 and penalize spurious supporting evidence.
    if not is_sufficient:
        util = c.keep_original_unanswerable_reward if is_leader else 0.0
        util -= c.false_evidence_penalty * max(0.0, support)
        util += c.no_relevant_preserve_reward * float(ev_neg)
        return util

    # Sufficient pool: boost repair pages, penalize distractors, and charge a small move cost.
    repair_case = (not c1) and c_full
    distractor_case = c1 and (not c_full)
    base_failed = not c_anchor

    util = support
    if repair_case:
        util += c.repair_gain * support
    if base_failed and (c1 or c_full):
        util += c.base_failure_gain * support
    if xi_uncertain:
        util += c.controller_uncertainty_gain * support
    if is_leader and c1:
        util += c.keep_correct_top1_reward
    if distractor_case and not is_leader:
        util -= c.distractor_penalty * (1.0 + max(0.0, support))
    if not is_leader:
        util -= c.move_cost
    return util


def compute_query_priority_weight(
    *,
    is_sufficient: bool,
    c1: bool,
    c_full: bool,
    c_anchor: bool,
    cfg: CAVERConfig | None = None,
) -> float:
    """Compute query-level priority weight w_q."""
    c = cfg or CAVERConfig()
    # Priority order: insufficient (0) -> distractor -> repair/base failure -> easy -> hard.
    if not is_sufficient:
        return c.insufficient_pair_weight
    if c1 and not c_full:
        return c.distractor_pair_weight
    if (not c1) and c_full:
        return c.repair_pair_weight
    if (not c_anchor) and (c1 or c_full):
        return c.repair_pair_weight
    if c1 and c_full:
        return c.easy_pair_weight
    return c.hard_pair_weight


def _anchor_uncertainty_flag(anchor_meta: Mapping[str, Any]) -> bool:
    source = str(anchor_meta.get("source", ""))
    probs = anchor_meta.get("step1_probs") or {}
    p_ans = float(probs.get("ANSWER", 0.0))
    p_exp = float(probs.get("EXPAND", 0.0))
    return source in {"topk", "abstain"} or p_exp >= p_ans


def build_teacher_targets(
    examples: Sequence[Mapping[str, Any]],
    anchor_outputs: Sequence[Mapping[str, Any]],
    *,
    cfg: CAVERConfig | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build (utility, query_weight, keep_mask) for teachers PSA, Recov, and Mix.

    Each element of examples provides:
      - is_sufficient (bool)
      - retrieval_scores (length K)
      - is_gold (length K bools)
      - support_mask (length K bools; False on SlideVQA)
      - full_output_text (str; full-pool reader response for evidence tags)
      - factual_matches (length K bools; matches on factual references)
      - official_matches (optional length K bools; matches under refusal-aware target)
    Each element of anchor_outputs provides:
      - source ("top1", "top2", "topk", or "abstain")
      - anchor_correct_factual (bool)
      - anchor_correct_official (optional bool)
      - step1_probs (dict with ANSWER, EXPAND, ABSTAIN)
    """
    c = cfg or CAVERConfig()
    n = len(examples)
    if n == 0 or len(anchor_outputs) != n:
        raise ValueError("Nonempty matched examples and anchor_outputs required")
    k = len(examples[0]["retrieval_scores"])

    psa_u = np.zeros((n, k), dtype=np.float32)
    psa_w = np.zeros(n, dtype=np.float32)
    rec_u = np.zeros((n, k), dtype=np.float32)
    rec_w = np.zeros(n, dtype=np.float32)
    rec_keep = np.zeros(n, dtype=bool)

    for idx, (ex, anc) in enumerate(zip(examples, anchor_outputs)):
        suff = bool(ex["is_sufficient"])
        scores = ex["retrieval_scores"]
        golds = ex["is_gold"]
        masks = ex["support_mask"]
        ev_map = evidence_index_stats(str(ex.get("full_output_text", "")), k)

        fact_m = [bool(x) for x in ex["factual_matches"]]
        off_m = [bool(x) for x in ex.get("official_matches", fact_m)]
        rec_keep[idx] = any(fact_m)

        c1_fact, ck_fact = fact_m[0], fact_m[-1]
        c_anc_fact = bool(anc["anchor_correct_factual"])
        c1_off, ck_off = off_m[0], off_m[-1]
        c_anc_off = bool(anc.get("anchor_correct_official", c_anc_fact))
        xi = _anchor_uncertainty_flag(anc)

        psa_w[idx] = compute_query_priority_weight(
            is_sufficient=suff, c1=c1_off, c_full=ck_off, c_anchor=c_anc_off, cfg=c
        )
        rec_w[idx] = compute_query_priority_weight(
            is_sufficient=suff, c1=c1_fact, c_full=ck_fact, c_anchor=c_anc_fact, cfg=c
        )

        # PSA uses evidence tags only on all pools; Recov adds gold/support mask on recoverable pools.
        for slot in range(k):
            ev = ev_map.get(slot + 1, {"ev_relevant": 0, "ev_no_relevant": 0})
            s_psa = compute_slot_support(scores[slot], False, False, ev["ev_relevant"], ev["ev_no_relevant"], c)
            s_rec = compute_slot_support(
                scores[slot], bool(golds[slot]), bool(masks[slot]), ev["ev_relevant"], ev["ev_no_relevant"], c
            )
            psa_u[idx, slot] = compute_proxy_utility(
                is_sufficient=suff,
                slot_idx=slot,
                support=s_psa,
                ev_neg=ev["ev_no_relevant"],
                c1=c1_off,
                c_full=ck_off,
                c_anchor=c_anc_off,
                xi_uncertain=xi,
                cfg=c,
            )
            rec_u[idx, slot] = compute_proxy_utility(
                is_sufficient=suff,
                slot_idx=slot,
                support=s_rec,
                ev_neg=ev["ev_no_relevant"],
                c1=c1_fact,
                c_full=ck_fact,
                c_anchor=c_anc_fact,
                xi_uncertain=xi,
                cfg=c,
            )

    psa_keep = np.ones(n, dtype=bool)
    mix_u = 0.5 * (psa_u + rec_u)
    mix_w = 0.5 * (psa_w + rec_w)
    return {
        "PSA": (psa_u, psa_w, psa_keep),
        "Recov": (rec_u, rec_w, rec_keep),
        "Mix": (mix_u, mix_w, rec_keep.copy()),
    }


def compute_ranker_scaler(features: np.ndarray | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute column-wise standardization statistics across all training candidates."""
    t = torch.as_tensor(features, dtype=torch.float32)
    flat = t.reshape(-1, t.shape[-1])
    mean = flat.mean(dim=0)
    std = flat.std(dim=0).clamp_min(1e-6)
    return mean, std


def normalize_domain_weights(
    raw_weights: torch.Tensor,
    domain_ids: Sequence[str] | None,
    mode: str = "pooled",
) -> torch.Tensor:
    """Normalize sample weights across domains (pooled or equal per-domain share)."""
    w = raw_weights.detach().clone().to(dtype=torch.float64)
    if w.ndim != 1 or len(w) == 0:
        raise ValueError("Expected nonempty 1-D weight vector")
    if mode in {"pooled", "single"} or domain_ids is None:
        total = float(w.sum().item())
        if total <= 0.0:
            raise ValueError("Zero total weight")
        return w / total
    if mode != "macro":
        raise ValueError(f"Unknown domain balance mode: {mode!r}")
    if len(domain_ids) != len(w):
        raise ValueError("domain_ids length must match weights")
    # Equalize post-mask weights across active domains (1/M_+ each) for shared training.
    present = sorted(set(domain_ids))
    out = torch.zeros_like(w)
    for dom in present:
        mask = torch.tensor([d == dom for d in domain_ids], dtype=torch.bool)
        sub_sum = float(w[mask].sum().item())
        if sub_sum <= 0.0:
            raise ValueError(f"Zero post-mask weight in domain {dom!r}")
        out[mask] = (1.0 / len(present)) * (w[mask] / sub_sum)
    return out


def fit_ranker(
    features: np.ndarray | torch.Tensor,
    utility: np.ndarray,
    query_weights: np.ndarray,
    keep_mask: np.ndarray,
    *,
    seed: int = 42,
    weight_decay: float = 0.01,
    domain_ids: Sequence[str] | None = None,
    domain_balance: str = "pooled",
    scaler: tuple[torch.Tensor, torch.Tensor] | None = None,
    cfg: CAVERConfig | None = None,
) -> tuple[GeoRanker, dict[str, Any]]:
    """Train a RankNet MLP from pairwise offline utility preferences."""
    c = cfg or CAVERConfig()
    x_raw = torch.as_tensor(features, dtype=torch.float32)
    n, k, dim = x_raw.shape
    mean, std = scaler if scaler is not None else compute_ranker_scaler(x_raw)
    x = (x_raw - mean) / std

    # Build upper-triangle pairs (i < j) and drop flat or masked queries before RankNet loss.
    left_idx = [i for i in range(k) for j in range(i + 1, k)]
    right_idx = [j for i in range(k) for j in range(i + 1, k)]
    target = torch.as_tensor(utility, dtype=torch.float32)
    gap = target[:, left_idx] - target[:, right_idx]
    keep_t = torch.as_tensor(keep_mask, dtype=torch.bool)[:, None].expand_as(gap)
    usable = keep_t & (gap.abs() > c.pair_gap_eps)
    if not bool(usable.any()):
        raise ValueError("Empty pairwise preference set after filtering")

    pair_w = (torch.as_tensor(query_weights, dtype=torch.float32)[:, None].expand_as(gap) * gap.abs()).clamp_min(
        c.pair_weight_floor
    )
    pair_doms: list[str] | None = None
    if domain_ids is not None:
        usable_list = usable.tolist()
        pair_doms = [dom for dom, row in zip(domain_ids, usable_list) for ok in row if ok]

    w_norm = normalize_domain_weights(pair_w[usable], pair_doms, mode=domain_balance).to(dtype=torch.float32)
    sign = gap[usable].sign()
    x_left = x[:, left_idx][usable]
    x_right = x[:, right_idx][usable]

    torch.manual_seed(seed)
    model = GeoRanker(dim, hidden_dim=c.hidden_dim, dropout=c.dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c.lr, weight_decay=weight_decay)
    model.train()
    final_loss = 0.0
    for _ in range(c.epochs):
        optimizer.zero_grad(set_to_none=True)
        diff = model(x_left) - model(x_right)
        loss = (F.softplus(-sign * diff) * w_norm).sum()
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach())
    model.eval()
    if not math.isfinite(final_loss):
        raise RuntimeError("Non-finite CAVER RankNet training loss")

    payload = {
        "state_dict": model.state_dict(),
        "mean": mean.clone(),
        "std": std.clone(),
        "dimension": dim,
        "hidden_dim": c.hidden_dim,
        "dropout": c.dropout,
        "seed": seed,
        "weight_decay": weight_decay,
        "epochs": c.epochs,
        "lr": c.lr,
        "pairs": int(usable.sum().item()),
        "pair_qids": int(usable.any(dim=1).sum().item()),
        "domain_balance": domain_balance,
        "final_loss": final_loss,
    }
    return model, payload


def load_ranker(payload: Mapping[str, Any]) -> tuple[GeoRanker, torch.Tensor, torch.Tensor]:
    """Restore a GeoRanker and its feature scaler from a checkpoint dict."""
    model = GeoRanker(
        input_dim=int(payload["dimension"]),
        hidden_dim=int(payload.get("hidden_dim", 32)),
        dropout=float(payload.get("dropout", 0.05)),
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    mean = torch.as_tensor(payload["mean"], dtype=torch.float32)
    std = torch.as_tensor(payload["std"], dtype=torch.float32).clamp_min(1e-6)
    return model, mean, std


def score_ranker_ensemble(
    rankers: Sequence[tuple[GeoRanker, torch.Tensor, torch.Tensor]],
    features: np.ndarray,
) -> np.ndarray:
    """Average within-pool standardized scores across ensemble members."""
    if not rankers:
        raise ValueError("Empty ranker ensemble")
    member_scores: list[np.ndarray] = []
    x_raw = torch.as_tensor(features, dtype=torch.float32)
    with torch.inference_mode():
        for model, mean, std in rankers:
            dim = mean.shape[0]
            # Standardize within each pool so rankers on different scales combine evenly.
            raw = model((x_raw[..., :dim] - mean) / std).double().numpy()
            if raw.ndim == 1:
                member_scores.append(within_pool_zscore(raw))
            else:
                member_scores.append(np.stack([within_pool_zscore(row) for row in raw]))
    return np.mean(member_scores, axis=0)


def margin_gated_order(scores: Sequence[float] | np.ndarray, delta: float) -> tuple[int, ...]:
    """Promote proposed permutation iff its leader exceeds slot 0 by at least delta."""
    arr = np.asarray(scores, dtype=np.float64)
    order = stable_desc_order(arr)
    if order[0] == 0 or float(arr[order[0]] - arr[0]) < float(delta):
        return tuple(range(len(arr)))
    return order


def _stable_float(text: str) -> float:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16 ** 12)


def _preread_query_cues(query: str) -> dict[str, float]:
    q = str(query).lower()
    tokens = re.findall(r"[a-z0-9]+", q)
    nums = re.findall(r"\d+(?:\.\d+)?", q)
    return {
        "query_len_log": math.log1p(len(tokens)),
        "query_num_count": float(len(nums)),
        "query_has_choice": float("choices:" in q or bool(re.search(r"\([a-e]\)", q))),
        "query_yesno": float(q.startswith(("is ", "are ", "was ", "were ", "do ", "does ", "did ", "can ", "will "))),
        "query_what": float(q.startswith("what ")),
        "query_which": float(q.startswith("which ")),
        "query_how": float(q.startswith("how ")),
    }


def _preread_pred_features(pred_row: Mapping[str, Any] | None, data_row: Mapping[str, Any], prefix: str) -> dict[str, float]:
    if pred_row is None:
        return {
            f"{prefix}_pred_valid": 0.0,
            f"{prefix}_pred_insufficient": 0.0,
            f"{prefix}_pred_relevant": 0.0,
            f"{prefix}_pred_no_relevant": 0.0,
            f"{prefix}_pred_support_margin": 0.0,
            f"{prefix}_pred_answer_words": 0.0,
        }
    pf = prediction_features(pred_row, data_row, max_answer_words=12)
    return {
        f"{prefix}_pred_valid": float(pf["valid_answer"]),
        f"{prefix}_pred_insufficient": float(pf["explicit_insufficient"]),
        f"{prefix}_pred_relevant": float(pf["relevant_lines"]),
        f"{prefix}_pred_no_relevant": float(pf["no_relevant_lines"]),
        f"{prefix}_pred_support_margin": float(pf["support_margin"]),
        f"{prefix}_pred_answer_words": float(pf["answer_words"]),
    }


def build_preread_features_48d(
    data_row: Mapping[str, Any],
    page_descriptors: Sequence[Mapping[str, float]],
    first_pred: Mapping[str, Any] | None,
    full_pred: Mapping[str, Any] | None,
    anchor_meta: Mapping[str, Any],
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Build the 48-D pre-reading reference feature matrix for a K-page pool."""
    retrieval = data_row.get("retrieval", [])
    n = len(retrieval)
    scores = [float(item.get("score", 0.0)) for item in retrieval]
    top_score = scores[0] if scores else 0.0
    ev_map = evidence_index_stats(str(full_pred.get("pred", "")) if full_pred else "", n)
    q_cues = _preread_query_cues(str(data_row.get("query", "")))
    top1_pf = _preread_pred_features(first_pred, data_row, "top1")
    topk_pf = _preread_pred_features(full_pred, data_row, "topk")
    probs = anchor_meta.get("step1_probs") or {}
    source = str(anchor_meta.get("source", "topk"))
    anchor_feats = {
        "larc_gate_answer": float(probs.get("ANSWER", 0.0)),
        "larc_gate_expand": float(probs.get("EXPAND", 0.0)),
        "larc_gate_abstain": float(probs.get("ABSTAIN", 0.0)),
        "larc_selector_top1": 0.0,
        "larc_selector_topk": 1.0 if source == "topk" else 0.0,
        "larc_selector_abstain": 0.0,
        "larc_source_top1": float(source == "top1"),
        "larc_source_topk": float(source == "topk"),
        "larc_source_abstain": float(source == "abstain"),
    }

    rows: list[list[float]] = []
    names: tuple[str, ...] | None = None
    for idx, cand in enumerate(retrieval):
        score = scores[idx]
        prev_score = scores[idx - 1] if idx > 0 else top_score
        next_score = scores[idx + 1] if idx + 1 < n else 0.0
        desc = page_descriptors[idx]
        w = float(desc.get("img_width", 1.0))
        h = float(desc.get("img_height", 1.0))
        values: dict[str, float] = {
            "rank_norm": idx / max(1, n - 1),
            "rank_inv": 1.0 / (idx + 1),
            "retrieval_score": score,
            "score_gap_top": top_score - score,
            "score_gap_prev": prev_score - score,
            "score_gap_next": score - next_score,
            "is_original_top1": float(idx == 0),
            "is_original_top2": float(idx == 1),
            "is_original_top3": float(idx == 2),
            "stable_noise": _stable_float(f"{data_row.get('qid', '')}|{cand.get('image', idx)}"),
            "img_width_log": math.log1p(w),
            "img_height_log": math.log1p(h),
            "img_area_log": math.log1p(w * h),
            "img_aspect": float(desc.get("aspect_ratio", w / max(1.0, h))),
            "img_entropy": float(desc.get("grayscale_entropy", 0.0)) / math.log(256.0),
            "img_contrast": float(desc.get("grayscale_std", 0.0)),
            "img_edge_density": float(desc.get("edge_density", 0.0)),
            **q_cues,
            **ev_map[idx + 1],
            **anchor_feats,
            **top1_pf,
            **topk_pf,
        }
        cur_names = tuple(sorted(values))
        if names is None:
            names = cur_names
        rows.append([values[name] for name in names])
    assert names is not None
    return np.asarray(rows, dtype=np.float32), names


def preread_risk_gated_order(
    data_row: Mapping[str, Any],
    scores: Sequence[float] | np.ndarray,
    first_pred: Mapping[str, Any],
    full_pred: Mapping[str, Any],
    anchor_meta: Mapping[str, Any],
    *,
    margin: float = 0.10,
    allow_evidence_override: bool = True,
) -> tuple[int, ...]:
    """Accept a 48-D pre-reading order only when leader margin and reader signals agree."""
    arr = np.asarray(scores, dtype=np.float64)
    order = stable_desc_order(arr)
    if order[0] == 0 or float(arr[order[0]] - arr[0]) < float(margin):
        return tuple(range(len(arr)))
    source = str(anchor_meta.get("source", ""))
    pf1 = prediction_features(first_pred, data_row, max_answer_words=12)
    ev_full = evidence_index_stats(str(full_pred.get("pred", "")), len(arr))
    non_top1_rel = any(ev_full[i + 1]["ev_relevant"] for i in range(1, len(arr)))
    if (
        source in {"topk", "abstain"}
        or pf1["explicit_insufficient"]
        or not pf1["valid_answer"]
        or (allow_evidence_override and non_top1_rel)
    ):
        return order
    return tuple(range(len(arr)))
