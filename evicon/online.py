"""First-read uncertainty feedback and one-time causal unread-suffix refinement."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .parsing import extract_answer, normalize_text, refusal_reason


@dataclass(frozen=True)
class OnlineConfig:
    """Parameters for one-time unread-suffix refinement."""

    alpha1: float = 0.0
    beta: float = 0.0
    alpha2: float = 0.0
    delta_suf: float = 0.0


def compute_first_read_feedback(
    pred_row: Mapping[str, Any],
    probs: Mapping[str, float],
    logit_margin: float,
    *,
    completion_tokens: int | None = None,
) -> float:
    """Compute bounded scalar uncertainty feedback F_{q,1} in (0, 1].

    Averages four signals from the observed depth-1 response: expansion need
    (2/3) * (1 - p(ANSWER)), predictive dispersion 0.5 * (H_1 / log(3) + exp(-margin)),
    an empty-or-refusal indicator, and brevity 1 / (1 + L_1 / 64).
    """
    raw_text = str(pred_row.get("pred", ""))
    answer = extract_answer(raw_text, fallback_to_raw=True)
    is_refusal = bool(refusal_reason(answer, pred_row))
    is_empty = not bool(normalize_text(answer))
    length = completion_tokens if completion_tokens is not None else len(raw_text.split())
    length = max(0, int(length))

    # Equal average of four [0, 1] uncertainty signals: need, dispersion, refusal/empty, brevity.
    p_ans = float(probs.get("ANSWER", 0.0))
    need = (2.0 / 3.0) * (1.0 - p_ans)
    entropy = -sum(float(p) * math.log(max(1e-12, float(p))) for p in probs.values()) / math.log(3.0)
    dispersion = 0.5 * (entropy + math.exp(-max(0.0, float(logit_margin))))
    brevity = 1.0 / (1.0 + length / 64.0)
    score = 0.25 * (need + dispersion + float(is_refusal or is_empty) + brevity)
    return float(min(1.0, max(1e-12, score)))


def refine_unread_suffix(
    order: Sequence[int],
    base_scores: Sequence[float] | np.ndarray,
    novelty_matrix: np.ndarray,
    orth_matrix: np.ndarray,
    feedback: float,
    cfg: OnlineConfig,
) -> tuple[int, ...]:
    """Reorder unread suffix slots once after depth-1 expansion.

    Keeps order[0] fixed for prefix-cache reuse and applies greedy hysteresis
    across unread slots: the best remaining candidate replaces the incumbent
    only when its utility lead strictly exceeds cfg.delta_suf.
    """
    if len(order) < 3:
        return tuple(order)
    first, *remaining = list(order)
    scores = np.asarray(base_scores, dtype=np.float64)
    novelty = np.asarray(novelty_matrix, dtype=np.float64)
    orth = np.asarray(orth_matrix, dtype=np.float64)
    fb = float(feedback)
    if not (0.0 <= fb <= 1.0):
        raise ValueError(f"Expected feedback in [0, 1], got {fb}")

    utility = scores + (cfg.alpha1 + cfg.beta * fb) * novelty[:, first] + cfg.alpha2 * orth[:, first]
    if not np.isfinite(utility).all():
        raise ValueError("Non-finite suffix refinement utility scores")

    # Keep slot 0 pinned for KV prefix reuse; swap only when utility lead exceeds delta_suf.
    suffix: list[int] = []
    while remaining:
        incumbent = remaining[0]
        winner = max(remaining, key=lambda idx: float(utility[idx]))
        if float(utility[winner] - utility[incumbent]) <= cfg.delta_suf:
            winner = incumbent
        suffix.append(winner)
        remaining.remove(winner)
    return (first, *suffix)
