"""Calibrated Learned Answerability-Aware Retrieval Control (Calibrated LARC)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import random
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
import torch
from torch import nn

from .caver import normalize_domain_weights
from .parsing import answers_agree, prediction_features

ACTION_LABELS: tuple[str, ...] = ("ANSWER", "EXPAND", "ABSTAIN")
ORACLE_TIE_ORDER: tuple[str, ...] = ("ANSWER", "ABSTAIN", "EXPAND")
ACTION_TO_ID: dict[str, int] = {name: i for i, name in enumerate(ACTION_LABELS)}


@dataclass(frozen=True)
class LARCConfig:
    """Hyperparameters for LARC training, NormFix, and OOF temperature scaling."""

    input_dim: int = 31
    hidden_dim: int = 32
    dropout: float = 0.05
    lr: float = 0.01
    weight_decay: float = 0.001
    actor_epochs: int = 300
    value_epochs: int = 200
    awr_expectile: float = 0.7
    awr_temperature: float = 0.25
    awr_max_weight: float = 20.0
    awr_min_advantage: float = 0.0
    expand_cost: float = 0.02
    true_abstain_reward: float = 1.0
    false_abstain_penalty: float = 1.0
    normfix_zero_std_thresh: float = 1e-3
    normfix_min_std: float = 0.05
    oof_folds: int = 5
    temp_bounds: tuple[float, float] = (0.02, 500.0)
    abstain_margin: float = 0.05
    abstain_guard: bool = True
    max_answer_words: int = 12


class ExpectileValueBaseline(nn.Module):
    """Training-only 31-D upper-expectile value baseline (1,057 parameters, discarded at deploy)."""

    def __init__(self, input_dim: int = 31, hidden_dim: int = 32, dropout: float = 0.05) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class LARCActor(nn.Module):
    """Deployed 31-D pre-terminal policy network (1,123 parameters, H=32)."""

    def __init__(
        self,
        input_dim: int = 31,
        hidden_dim: int = 32,
        num_actions: int = 3,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_larc_state_31d(
    data_row: Mapping[str, Any],
    current_pred: Mapping[str, Any],
    *,
    depth: int,
    pool_size: int = 3,
    previous_pred: Mapping[str, Any] | None = None,
    max_answer_words: int = 12,
) -> tuple[list[float], tuple[str, ...], dict[str, Any]]:
    """Build the 31-D state vector (22 current + 9 history coordinates).

    Caps state_stage_depth and state_remaining_steps at 2 so three-page
    policies stay bounded for K > 3.
    """
    curr = prediction_features(current_pred, data_row, max_answer_words=max_answer_words)
    prev = (
        prediction_features(previous_pred, data_row, max_answer_words=max_answer_words)
        if previous_pred is not None
        else None
    )
    query = str(data_row.get("query", "")).lower()
    has_choices = int("choices:" in query or any(f"({ch})" in query for ch in "abcde"))
    yesno_like = int(
        query.startswith(("is ", "are ", "does ", "do ", "did ", "was ", "were ", "can ", "will "))
    )
    retrieval = data_row.get("retrieval", [])
    scores = [float(item.get("score", 0.0)) for item in retrieval]
    s1 = scores[0] if scores else 0.0
    s2 = scores[1] if len(scores) > 1 else 0.0
    s3 = scores[2] if len(scores) > 2 else 0.0

    values: dict[str, float] = {
        "top1_valid": float(curr["valid_answer"]),
        "top1_answer_empty": float(not bool(curr["normalized_answer"])),
        "top1_insufficient": float(curr["explicit_insufficient"]),
        "top1_answer_words": float(curr["answer_words"]),
        "top1_closed_form": float(curr["closed_form"]),
        "top1_raw_text_nonempty": float(curr["raw_text_nonempty"]),
        "top1_weak_evidence": float(curr["weak_evidence"]),
        "top1_repairable_answer": float(curr["repairable_answer"]),
        "top1_evidence_lines": float(curr["evidence_lines"]),
        "top1_relevant": float(curr["relevant_lines"]),
        "top1_no_relevant": float(curr["no_relevant_lines"]),
        "top1_support_margin": float(curr["support_margin"]),
        "num_retrieved": float(len(retrieval)),
        "top1_score": s1,
        "top2_score": s2,
        "top3_score": s3,
        "top1_top2_margin": s1 - s2,
        "top2_top3_margin": s2 - s3,
        "query_has_choices": float(has_choices),
        "query_yesno_like": float(yesno_like),
        "state_stage_depth": float(min(depth, 2)),
        "state_remaining_steps": float(min(2, max(0, pool_size - depth))),
        "state_has_previous": float(prev is not None),
        "state_answer_agree_previous": float(prev is not None and answers_agree(prev, curr)),
        "state_delta_valid": float(int(curr["valid_answer"]) - int(prev["valid_answer"])) if prev else 0.0,
        "state_delta_relevant": float(curr["relevant_lines"] - prev["relevant_lines"]) if prev else 0.0,
        "state_delta_no_relevant": float(curr["no_relevant_lines"] - prev["no_relevant_lines"]) if prev else 0.0,
        "state_delta_support_margin": float(curr["support_margin"] - prev["support_margin"]) if prev else 0.0,
        "state_delta_evidence_lines": float(curr["evidence_lines"] - prev["evidence_lines"]) if prev else 0.0,
        "state_recovers_refusal": float(prev is not None and prev["explicit_insufficient"] and curr["valid_answer"]),
        "state_introduces_refusal": float(prev is not None and prev["valid_answer"] and curr["explicit_insufficient"]),
    }
    # Sorted keys lock feature ordering to match saved checkpoints; depth/steps cap at 2 for K > 3.
    names = tuple(sorted(values))
    assert len(names) == 31, f"Expected 31 LARC state features, got {len(names)}"
    return [values[n] for n in names], names, curr


def compute_policy_q_values(
    matches: Sequence[float],
    is_sufficient: bool,
    *,
    cost: float = 0.02,
    true_abstain: float = 1.0,
    false_abstain: float = 1.0,
) -> list[dict[str, float]]:
    """Backward-induction Q-values under static pool sufficiency s_q."""
    depth_k = len(matches)
    if depth_k < 1:
        raise ValueError("Empty trajectory matches")
    # Backward induction from t = K - 1 under static pool sufficiency.
    abstain_val = -false_abstain if is_sufficient else true_abstain
    rev_q: list[dict[str, float]] = []
    for t in range(depth_k - 1, -1, -1):
        ans_val = float(matches[t]) if is_sufficient else 0.0
        q_map: dict[str, float] = {"ANSWER": ans_val, "ABSTAIN": abstain_val}
        if rev_q:
            q_map["EXPAND"] = max(rev_q[-1].values()) - cost
        rev_q.append(q_map)
    rev_q.reverse()
    return rev_q


def compute_recoverability_oracle(
    factual_matches: Sequence[int | float],
    *,
    cost: float = 0.02,
    true_abstain: float = 1.0,
    false_abstain: float = 1.0,
) -> tuple[list[dict[str, float]], list[tuple[str, ...]]]:
    """Suffix-recoverability oracle Q-values and tie-preserving optimal action sets."""
    depth_k = len(factual_matches)
    if depth_k < 1:
        raise ValueError("Empty factual_matches")
    rev_q: list[dict[str, float]] = []
    rev_opt: list[tuple[str, ...]] = []
    # Track suffix recoverability backward; break exact ties via ANSWER > ABSTAIN > EXPAND.
    future = False
    for t in range(depth_k - 1, -1, -1):
        curr = float(factual_matches[t])
        future = future or bool(curr)
        q_map: dict[str, float] = {
            "ANSWER": curr,
            "ABSTAIN": -false_abstain if future else true_abstain,
        }
        if rev_q:
            q_map["EXPAND"] = max(rev_q[-1].values()) - cost
        best = max(q_map.values())
        opts = tuple(
            a for a in ORACLE_TIE_ORDER if a in q_map and math.isclose(q_map[a], best, abs_tol=1e-12)
        )
        rev_q.append(q_map)
        rev_opt.append(opts)
    rev_q.reverse()
    rev_opt.reverse()
    return rev_q, rev_opt


def normfix_stats(
    xs: Sequence[Sequence[float]] | np.ndarray | torch.Tensor,
    *,
    zero_std_thresh: float = 1e-3,
    min_std: float = 0.05,
    use_normfix: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute feature mean, guarded std scale, and raw std."""
    t = torch.as_tensor(xs, dtype=torch.float32)
    mu = t.mean(dim=0)
    raw_std = t.std(dim=0)
    # Reset near-constant columns (std < 1e-3) to unit scale to avoid blowing up test outliers.
    if use_normfix:
        scale = torch.where(raw_std < zero_std_thresh, torch.ones_like(raw_std), raw_std.clamp_min(min_std))
    else:
        scale = raw_std.clamp_min(1e-6)
    return mu, scale, raw_std


def apply_normfix(
    xs: Sequence[Sequence[float]] | np.ndarray | torch.Tensor,
    mean: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Standardize features with precomputed mean and guarded scale."""
    return (torch.as_tensor(xs, dtype=torch.float32) - mean) / scale


def prediction_supports_abstention(parsed_support: Mapping[str, Any]) -> bool:
    """Return True if the reader output carries evidence supporting abstention."""
    explicit = bool(parsed_support.get("explicit_insufficient"))
    invalid_and_weak = (not bool(parsed_support.get("valid_answer"))) and bool(parsed_support.get("weak_evidence"))
    no_relevant_only = (
        int(parsed_support.get("relevant_lines", 0)) == 0
        and int(parsed_support.get("no_relevant_lines", 0)) > 0
    )
    return explicit or invalid_and_weak or no_relevant_only


def apply_evidence_guard(
    probs: Mapping[str, float],
    parsed_support: Mapping[str, Any],
    *,
    abstain_margin: float = 0.05,
    use_guard: bool = True,
) -> tuple[str, dict[str, Any] | None]:
    """Select action mode and enforce the post-calibration abstention evidence guard."""
    action = max(ACTION_LABELS, key=lambda name: float(probs[name]))
    if action != "ABSTAIN":
        return action, None
    p_abs = float(probs["ABSTAIN"])
    p_other = max(float(probs["ANSWER"]), float(probs["EXPAND"]))
    margin_ok = p_abs >= p_other + float(abstain_margin)
    guard_ok = (not use_guard) or prediction_supports_abstention(parsed_support)
    if margin_ok and guard_ok:
        return "ABSTAIN", None
    # Fall back to ANSWER only when the answer is valid and supported; otherwise EXPAND.
    fallback = (
        "ANSWER"
        if (parsed_support.get("valid_answer") and not parsed_support.get("weak_evidence"))
        else "EXPAND"
    )
    return fallback, {
        "from": "ABSTAIN",
        "to": fallback,
        "margin_ok": margin_ok,
        "guard_ok": guard_ok,
    }


def _awr_weighted_actions(
    action_values: Mapping[str, float],
    baseline: float,
    cfg: LARCConfig,
) -> list[tuple[str, float]]:
    temp = max(cfg.awr_temperature, 1e-6)
    weighted: list[tuple[str, float]] = []
    for action in ACTION_LABELS:
        if action not in action_values:
            continue
        adv = float(action_values[action]) - float(baseline)
        if adv > cfg.awr_min_advantage:
            weighted.append((action, min(math.exp(adv / temp), cfg.awr_max_weight)))
    if not weighted:
        best = max(action_values, key=lambda a: action_values[a])
        weighted.append((best, 1.0))
    return weighted


def fit_larc_controller(
    examples: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    cfg: LARCConfig | None = None,
    domain_balance: str = "pooled",
    use_normfix: bool = True,
    target_mode: str = "pool_sufficiency",
) -> dict[str, Any]:
    """Fit upper-expectile value baseline and AWR LARC actor.

    Each item in examples provides:
      - qid (str)
      - domain (str)
      - is_sufficient (bool)
      - state_features: sequence of K-1 pre-terminal 31-D state vectors
      - feature_names (optional tuple of 31 names)
      - factual_matches: length K bools/ints on factual references
      - official_matches (optional): length K bools/ints under refusal-aware scoring
    The training-only value baseline is discarded from the returned deployment payload.
    """
    c = cfg or LARCConfig()
    if len(examples) < 2:
        raise ValueError("At least two training examples are required for LARC fitting")

    states: list[list[float]] = []
    q_dicts: list[dict[str, float]] = []
    state_doms: list[str] = []
    oracle_counts: Counter[str] = Counter()
    feature_names: tuple[str, ...] | None = None

    for ex in examples:
        if feature_names is None and "feature_names" in ex:
            feature_names = tuple(ex["feature_names"])
        suff = bool(ex["is_sufficient"])
        fact_m = [float(bool(v)) for v in ex["factual_matches"]]
        off_m = [float(bool(v)) for v in ex.get("official_matches", fact_m)]
        if target_mode == "pool_sufficiency":
            matches = off_m if suff else fact_m
            q_seq = compute_policy_q_values(
                matches,
                suff,
                cost=c.expand_cost,
                true_abstain=c.true_abstain_reward,
                false_abstain=c.false_abstain_penalty,
            )
        elif target_mode == "recoverability":
            q_seq, _ = compute_recoverability_oracle(
                fact_m,
                cost=c.expand_cost,
                true_abstain=c.true_abstain_reward,
                false_abstain=c.false_abstain_penalty,
            )
        else:
            raise ValueError(f"Unknown target_mode: {target_mode!r}")

        feats = ex["state_features"]
        dom = str(ex.get("domain", "default"))
        for depth_idx in range(len(feats)):
            states.append(list(feats[depth_idx]))
            q_dicts.append(q_seq[depth_idx])
            state_doms.append(dom)
            best_act = max(q_seq[depth_idx], key=lambda a: q_seq[depth_idx][a])
            oracle_counts[f"d{depth_idx + 1}_{best_act}"] += 1

    # Fit expectile value baseline V(s) for advantage estimation.
    torch.manual_seed(seed)
    random.seed(seed)
    mu_v, std_v, _ = normfix_stats(
        states,
        zero_std_thresh=c.normfix_zero_std_thresh,
        min_std=c.normfix_min_std,
        use_normfix=use_normfix,
    )
    x_v = apply_normfix(states, mu_v, std_v)
    q_mat = torch.tensor(
        [[float(q[a]) for a in ACTION_LABELS] for q in q_dicts], dtype=torch.float32
    )
    state_w = normalize_domain_weights(
        torch.ones(len(states)), state_doms, mode=domain_balance
    ).to(dtype=torch.float32)

    val_net = ExpectileValueBaseline(x_v.shape[1], c.hidden_dim, c.dropout)
    val_opt = torch.optim.AdamW(val_net.parameters(), lr=c.lr, weight_decay=c.weight_decay)
    val_net.train()
    for _ in range(c.value_epochs):
        val_opt.zero_grad(set_to_none=True)
        preds = val_net(x_v).unsqueeze(1)
        res = q_mat - preds
        ew = torch.where(res >= 0, c.awr_expectile, 1.0 - c.awr_expectile)
        per_state = (ew * res.square()).mean(dim=1)
        v_loss = (per_state * state_w).sum()
        v_loss.backward()
        val_opt.step()
    val_net.eval()
    with torch.inference_mode():
        baselines = val_net(x_v).tolist()

    # Collect positive-advantage transitions for AWR.
    actor_xs: list[list[float]] = []
    actor_ys: list[int] = []
    actor_ws: list[float] = []
    actor_doms: list[str] = []
    target_counts: Counter[str] = Counter()
    for feat, q_map, b_val, dom in zip(states, q_dicts, baselines, state_doms):
        for act, wt in _awr_weighted_actions(q_map, b_val, c):
            actor_xs.append(feat)
            actor_ys.append(ACTION_TO_ID[act])
            actor_ws.append(wt)
            actor_doms.append(dom)
            target_counts[act] += 1

    # Fit AWR policy actor with its own NormFix scaler.
    torch.manual_seed(seed)
    random.seed(seed)
    mu_a, std_a, raw_std_a = normfix_stats(
        actor_xs,
        zero_std_thresh=c.normfix_zero_std_thresh,
        min_std=c.normfix_min_std,
        use_normfix=use_normfix,
    )
    x_a = apply_normfix(actor_xs, mu_a, std_a)
    y_a = torch.tensor(actor_ys, dtype=torch.long)
    w_a = normalize_domain_weights(
        torch.tensor(actor_ws, dtype=torch.float64), actor_doms, mode=domain_balance
    ).to(dtype=torch.float32)

    actor = LARCActor(x_a.shape[1], c.hidden_dim, len(ACTION_LABELS), c.dropout)
    opt = torch.optim.AdamW(actor.parameters(), lr=c.lr, weight_decay=c.weight_decay)
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    actor.train()
    final_loss = 0.0
    for _ in range(c.actor_epochs):
        opt.zero_grad(set_to_none=True)
        loss = (loss_fn(actor(x_a), y_a) * w_a).sum()
        loss.backward()
        opt.step()
        final_loss = float(loss.detach())
    actor.eval()

    if not math.isfinite(final_loss):
        raise RuntimeError("Non-finite LARC actor training loss")

    return {
        "state_dict": actor.state_dict(),
        "mean": mu_a.tolist(),
        "std": std_a.tolist(),
        "raw_std": raw_std_a.tolist(),
        "input_dim": int(x_a.shape[1]),
        "hidden_dim": c.hidden_dim,
        "dropout": c.dropout,
        "classes": list(ACTION_LABELS),
        "feature_names": list(feature_names) if feature_names is not None else [],
        "seed": seed,
        "domain_balance": domain_balance,
        "use_normfix": use_normfix,
        "target_mode": target_mode,
        "target_counts": dict(target_counts),
        "oracle_counts": dict(oracle_counts),
        "near_zero_scales_replaced": int((raw_std_a < c.normfix_zero_std_thresh).sum().item()) if use_normfix else 0,
        "final_loss": final_loss,
        "temperature_by_depth": {"1": 1.0, "2": 1.0},
    }


def _weighted_nll(logits: np.ndarray, targets: np.ndarray, weights: np.ndarray) -> float:
    return float(-np.sum(weights[:, None] * targets * log_softmax(logits, axis=1)) / weights.sum())


def fit_per_depth_temperatures(
    oof_logits: np.ndarray,
    oof_targets: np.ndarray,
    oof_weights: np.ndarray,
    oof_depths: np.ndarray,
    *,
    bounds: tuple[float, float] = (0.02, 500.0),
) -> dict[str, float]:
    """Fit per-depth temperatures (tau_1, tau_2) by minimizing weighted NLL."""
    z = np.asarray(oof_logits, dtype=np.float64)
    y = np.asarray(oof_targets, dtype=np.float64)
    w = np.asarray(oof_weights, dtype=np.float64)
    d = np.asarray(oof_depths, dtype=np.int64)
    log_bounds = (math.log(bounds[0]), math.log(bounds[1]))
    temps: dict[str, float] = {}
    for depth in (1, 2):
        mask = d == depth
        if not mask.any():
            temps[str(depth)] = 1.0
            continue
        res = minimize_scalar(
            lambda log_t, zd=z[mask], yd=y[mask], wd=w[mask]: _weighted_nll(zd / math.exp(log_t), yd, wd),
            bounds=log_bounds,
            method="bounded",
            options={"xatol": 1e-10},
        )
        if not (res.success and math.isfinite(res.fun)):
            raise RuntimeError(f"Temperature scaling failed at depth {depth}")
        temps[str(depth)] = float(math.exp(res.x))
    return temps


def make_document_grouped_folds(
    examples: Sequence[Mapping[str, Any]],
    num_folds: int = 5,
    *,
    stratify_by_domain: bool = True,
) -> list[set[str]]:
    """Partition query IDs into num_folds primary-document-disjoint folds."""
    groups: dict[tuple[str, str], list[str]] = {}
    for ex in examples:
        dom = str(ex.get("domain", "default")) if stratify_by_domain else "all"
        doc = str(ex.get("doc_id", ex["qid"]))
        groups.setdefault((dom, doc), []).append(str(ex["qid"]))

    folds: list[set[str]] = [set() for _ in range(num_folds)]
    by_dom: dict[str, list[list[str]]] = {}
    for (dom, _doc), qids in sorted(groups.items()):
        by_dom.setdefault(dom, []).append(sorted(qids))

    for dom in sorted(by_dom):
        dom_folds: list[set[str]] = [set() for _ in range(num_folds)]
        for qids in sorted(by_dom[dom], key=lambda g: (-len(g), g[0])):
            smallest = min(dom_folds, key=len)
            smallest.update(qids)
        for k in range(num_folds):
            folds[k].update(dom_folds[k])
    return [f for f in folds if f]


def fit_calibrated_larc_oof(
    examples: Sequence[Mapping[str, Any]],
    *,
    seed: int = 42,
    cfg: LARCConfig | None = None,
    domain_balance: str = "pooled",
    use_normfix: bool = True,
) -> dict[str, Any]:
    """Fit full LARC actor plus 5-fold document-grouped OOF per-depth temperatures."""
    c = cfg or LARCConfig()
    payload = fit_larc_controller(
        examples,
        seed=seed,
        cfg=c,
        domain_balance=domain_balance,
        use_normfix=use_normfix,
        target_mode="pool_sufficiency",
    )
    folds = make_document_grouped_folds(
        examples, num_folds=c.oof_folds, stratify_by_domain=(domain_balance == "macro")
    )
    dom_counts = Counter(str(ex.get("domain", "default")) for ex in examples)
    n_total = len(examples)

    logits_list: list[list[float]] = []
    targets_list: list[list[float]] = []
    weights_list: list[float] = []
    depths_list: list[int] = []

    # Document-grouped OOF folds prevent same-document leakage into temperature fitting.
    for held_ids in folds:
        fit_subset = [ex for ex in examples if str(ex["qid"]) not in held_ids]
        held_subset = [ex for ex in examples if str(ex["qid"]) in held_ids]
        if len(fit_subset) < 2 or not held_subset:
            continue
        inner = fit_larc_controller(
            fit_subset,
            seed=seed,
            cfg=c,
            domain_balance=domain_balance,
            use_normfix=use_normfix,
            target_mode="pool_sufficiency",
        )
        inner_model = LARCActor(inner["input_dim"], inner["hidden_dim"], len(ACTION_LABELS), inner["dropout"])
        inner_model.load_state_dict(inner["state_dict"], strict=True)
        inner_model.eval()
        mu = torch.tensor(inner["mean"], dtype=torch.float32)
        scale = torch.tensor(inner["std"], dtype=torch.float32)

        with torch.inference_mode():
            for ex in held_subset:
                dom = str(ex.get("domain", "default"))
                q_weight = (
                    (n_total / len(dom_counts)) / dom_counts[dom]
                    if domain_balance == "macro"
                    else 1.0
                )
                _, opt_sets = compute_recoverability_oracle(
                    ex["factual_matches"],
                    cost=c.expand_cost,
                    true_abstain=c.true_abstain_reward,
                    false_abstain=c.false_abstain_penalty,
                )
                feats = ex["state_features"]
                per_depth_w = q_weight / max(1, len(feats))
                for d_idx, state_vec in enumerate(feats[:2]):
                    x = apply_normfix([state_vec], mu, scale)
                    z = inner_model(x)[0].double().tolist()
                    opts = opt_sets[d_idx]
                    target = [float(a in opts) / len(opts) for a in ACTION_LABELS]
                    logits_list.append(z)
                    targets_list.append(target)
                    weights_list.append(per_depth_w)
                    depths_list.append(d_idx + 1)

    if logits_list:
        temps = fit_per_depth_temperatures(
            np.asarray(logits_list),
            np.asarray(targets_list),
            np.asarray(weights_list),
            np.asarray(depths_list),
            bounds=c.temp_bounds,
        )
    else:
        temps = {"1": 1.0, "2": 1.0}
    payload["temperature_by_depth"] = temps
    return payload


class CalibratedLARC:
    """Calibrated pre-terminal controller with abstention evidence guard."""

    def __init__(
        self,
        payload: Mapping[str, Any],
        *,
        abstain_margin: float = 0.05,
        abstain_guard: bool = True,
        max_answer_words: int = 12,
    ) -> None:
        self.model = LARCActor(
            input_dim=int(payload.get("input_dim", 31)),
            hidden_dim=int(payload.get("hidden_dim", 32)),
            num_actions=len(ACTION_LABELS),
            dropout=float(payload.get("dropout", 0.05)),
        )
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.model.eval()
        self.mean = torch.as_tensor(payload["mean"], dtype=torch.float32)
        self.scale = torch.as_tensor(payload["std"], dtype=torch.float32).clamp_min(1e-6)
        self.feature_names = tuple(payload.get("feature_names", ()))
        self.temperatures = {str(k): float(v) for k, v in payload["temperature_by_depth"].items()}
        self.abstain_margin = float(abstain_margin)
        self.abstain_guard = bool(abstain_guard)
        self.max_answer_words = int(max_answer_words)

    def predict_step(
        self,
        data_row: Mapping[str, Any],
        current_pred: Mapping[str, Any],
        *,
        depth: int,
        pool_size: int = 3,
        previous_pred: Mapping[str, Any] | None = None,
    ) -> tuple[str, dict[str, float], float, dict[str, Any]]:
        """Evaluate one pre-terminal checkpoint and return (action, probs, logit_margin, support)."""
        vec, names, support = build_larc_state_31d(
            data_row,
            current_pred,
            depth=depth,
            pool_size=pool_size,
            previous_pred=previous_pred,
            max_answer_words=self.max_answer_words,
        )
        if self.feature_names and names != self.feature_names:
            raise ValueError("LARC runtime feature schema disagrees with checkpoint")
        z = apply_normfix([vec], self.mean, self.scale)
        # Clamp depth to 2 so policies calibrated on 3-page pools run unchanged on K > 3.
        temp = self.temperatures[str(min(depth, 2))]
        with torch.inference_mode():
            logits = self.model(z)[0].double() / temp
            probs_vec = torch.softmax(logits, dim=0).tolist()
            ordered = logits.sort().values
            margin = float(ordered[-1] - ordered[-2])
        probs = dict(zip(ACTION_LABELS, probs_vec))
        action, _ = apply_evidence_guard(
            probs,
            support,
            abstain_margin=self.abstain_margin,
            use_guard=self.abstain_guard,
        )
        return action, probs, margin, support
