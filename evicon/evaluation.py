"""Evaluation metrics for Visual RAG benchmarks and calibration diagnostics."""
from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Mapping, Sequence

from .parsing import (
    REFUSALS,
    expand_references,
    extract_answer,
    normalize_text,
    refusal_reason,
)

ANLS_DOMAINS: frozenset[str] = frozenset({"InfoVQA", "MP-DocVQA"})
_LABELS = ("acc", "em", "f1")


def score_answer(
    answer: str,
    refs: Sequence[str],
    *,
    keep_articles: bool = False,
) -> tuple[float, float, float]:
    """Compute best-reference (token-containment accuracy, exact match, token F1)."""
    pred_norm = normalize_text(answer, keep_articles=keep_articles)
    pred_tokens = Counter(pred_norm.split())
    pred_len = sum(pred_tokens.values())
    best = [0.0, 0.0, 0.0]
    for ref in refs:
        gold_norm = normalize_text(ref, keep_articles=keep_articles)
        gold_tokens = Counter(gold_norm.split())
        common = sum((pred_tokens & gold_tokens).values())
        if not common:
            continue
        precision = common / pred_len
        recall = common / sum(gold_tokens.values())
        vals = (
            float(gold_tokens.keys() <= pred_tokens.keys()),
            float(gold_norm == pred_norm),
            2.0 * precision * recall / (precision + recall + 1e-7),
        )
        best = [max(a, b) for a, b in zip(best, vals)]
    return (best[0], best[1], best[2])


def anls_score(prediction: str, refs: Sequence[str]) -> float:
    """Compute ANLS with a 0.5 normalized edit-distance cutoff (case-insensitive)."""
    def _prep(text: str) -> str:
        return " ".join(str(text).lower().split())

    def _edit(a: str, b: str) -> int:
        if len(a) < len(b):
            a, b = b, a
        prev = list(range(len(b) + 1))
        for i, ch_a in enumerate(a, start=1):
            curr = [i]
            for j, ch_b in enumerate(b, start=1):
                curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (ch_a != ch_b)))
            prev = curr
        return prev[-1]

    pred = _prep(prediction)
    best = 0.0
    for ref in refs:
        gold = _prep(ref)
        width = max(len(pred), len(gold))
        if width:
            dist = _edit(pred, gold)
            if 2 * dist < width:
                best = max(best, 1.0 - dist / width)
    return best


def _as_map(records: Mapping[str, Any] | Sequence[Mapping[str, Any]], label: str) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    iterator = records.items() if isinstance(records, Mapping) else ((None, x) for x in records)
    for key, item in iterator:
        if not isinstance(item, Mapping) or "qid" not in item:
            raise ValueError(f"{label} row missing 'qid'")
        qid = str(item["qid"])
        if not qid:
            raise ValueError(f"{label} row has empty 'qid'")
        if key is not None and str(key) != qid:
            raise ValueError(f"{label} key {key!r} disagrees with qid {qid!r}")
        if qid in result:
            raise ValueError(f"{label} duplicates qid {qid!r}")
        result[qid] = item
    return result


def compute_aurc(risks_or_scores: Sequence[float], errors: Sequence[float], *, higher_is_risk: bool = True) -> float:
    """Compute area under the risk-coverage curve with tie-averaged ordering."""
    if len(risks_or_scores) != len(errors) or not errors:
        raise ValueError("Nonempty equal-length risk scores and errors are required")
    sign = 1.0 if higher_is_risk else -1.0
    groups: dict[float, list[float]] = {}
    for score, err in zip(risks_or_scores, errors):
        if not (math.isfinite(score) and math.isfinite(err)):
            raise ValueError("Non-finite risk score or error")
        groups.setdefault(sign * float(score), []).append(float(err))
    running_n = 0
    running_err = 0.0
    curve: list[float] = []
    # Average risk across tied score groups so AURC does not depend on input order.
    for key in sorted(groups):
        grp = groups[key]
        grp_err = math.fsum(grp)
        for i in range(1, len(grp) + 1):
            curve.append((running_err + i * grp_err / len(grp)) / (running_n + i))
        running_n += len(grp)
        running_err += grp_err
    return math.fsum(curve) / len(errors)


def evaluate_dataset(
    predictions: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    references: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    benchmark: str,
    *,
    return_rows: bool = False,
) -> dict[str, Any] | tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate predictions on one benchmark cohort.

    Reports:
      - factual (Acc-F, EM, Tok-F1): refusals, empty answers, and failures score zero.
      - refusal_credited: sufficient pools score factual references; insufficient pools
        credit standard refusals.
      - strict (article-preserving Tok-Acc, EM, Strict F1).
      - anls (ANLS_2 on InfoVQA and MP-DocVQA).
      - coverage, selective_risk, and aurc (when scalar risk_score or
        confidence_score is supplied).
    """
    pred = _as_map(predictions, "predictions")
    ref = _as_map(references, "references")
    missing = ref.keys() - pred.keys()
    extra = pred.keys() - ref.keys()
    if missing or extra:
        raise ValueError(f"QID mismatch: missing={len(missing)}, extra={len(extra)}")
    if not ref:
        raise ValueError("Empty evaluation cohort")

    details: list[dict[str, Any]] = []
    for qid, reference in ref.items():
        p = pred[qid]
        if type(reference.get("is_sufficient")) is not bool:
            raise ValueError(f"Missing or non-bool is_sufficient for qid={qid}")
        sufficient = reference["is_sufficient"]
        answers = expand_references(reference["answer"])
        raw = p.get("pred")
        extracted = extract_answer(raw, fallback_to_raw=True)
        reason = refusal_reason(extracted, p)
        invalid = (
            not isinstance(raw, str)
            or not normalize_text(extracted)
            or p.get("execution_status", "success") != "success"
        )
        # Factual scores refusals as zero; refusal_credited credits standard refusals on insufficient pools.
        factual = (0.0, 0.0, 0.0) if (reason or invalid) else score_answer(extracted, answers)
        credited = score_answer(extracted, answers if sufficient else REFUSALS)
        strict = score_answer(extracted, answers, keep_articles=True)
        details.append(
            {
                "qid": qid,
                "sufficient": sufficient,
                "answer": extracted,
                "refusal_reason": reason,
                "invalid": invalid,
                "factual": factual,
                "refusal_credited": credited,
                "strict": strict,
                "anls": anls_score(extracted, answers) if benchmark in ANLS_DOMAINS else None,
            }
        )

    def _mean_group(block: str, subset: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        if not subset:
            return {label: 0.0 for label in _LABELS}
        return {
            label: math.fsum(row[block][i] for row in subset) / len(subset)
            for i, label in enumerate(_LABELS)
        }

    suf_rows = [r for r in details if r["sufficient"]]
    ins_rows = [r for r in details if not r["sufficient"]]
    answered = [r for r in details if r["refusal_reason"] is None]

    aurc: float | None = None
    aurc_field: str | None = None
    for field, higher_is_risk in (("risk_score", True), ("confidence_score", False)):
        values = [pred[r["qid"]].get(field) for r in details]
        if (
            all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
            and len(set(values)) >= 2
            and not set(values) <= {0, 1}
        ):
            aurc = compute_aurc(
                [float(v) for v in values],
                [1.0 - r["factual"][0] for r in details],
                higher_is_risk=higher_is_risk,
            )
            aurc_field = field
            break

    report: dict[str, Any] = {
        "benchmark": benchmark,
        "count": len(details),
        "sufficient_count": len(suf_rows),
        "insufficient_count": len(ins_rows),
        "factual": _mean_group("factual", details),
        "factual_sufficient": _mean_group("factual", suf_rows),
        "refusal_credited": _mean_group("refusal_credited", details),
        "strict": _mean_group("strict", details),
        "anls": (
            math.fsum(r["anls"] for r in details) / len(details)
            if benchmark in ANLS_DOMAINS
            else None
        ),
        "coverage": len(answered) / len(details),
        "selective_risk": 1.0 - _mean_group("factual", answered)["acc"] if answered else None,
        "aurc": aurc,
        "aurc_field": aurc_field,
        "refusal_counts": dict(Counter(r["refusal_reason"] for r in details if r["refusal_reason"])),
        "invalid_count": sum(r["invalid"] for r in details),
    }
    return (report, details) if return_rows else report


def _to_pix2struct_float(value: str) -> float | None:
    try:
        return float(value.rstrip("%")) / 100.0 if value.endswith("%") else float(value)
    except ValueError:
        return None


def chartqa_relaxed_correctness(reference: str, prediction: str) -> bool:
    """Pix2Struct relaxed accuracy (5% numeric tolerance, case-insensitive string match)."""
    gold = _to_pix2struct_float(reference)
    answer = _to_pix2struct_float(prediction)
    if answer is not None and gold:
        return abs(answer - gold) / abs(gold) <= 0.05
    return prediction.lower() == reference.lower()


def score_chartqa(prediction: Mapping[str, Any], references: Sequence[str]) -> bool:
    """Score one ChartQA prediction with relaxed accuracy (Rel-Acc)."""
    if prediction.get("execution_status", "success") != "success":
        return False
    raw = prediction.get("pred")
    if not isinstance(raw, str):
        return False
    extracted = extract_answer(raw, fallback_to_raw=True)
    if not extracted.strip():
        return False
    return any(chartqa_relaxed_correctness(ref, extracted) for ref in references)


def _normalize_option_text(text: str) -> str:
    return " ".join(text.casefold().split())


def score_ai2d(prediction: Mapping[str, Any], stored_answer: str, options: Sequence[str]) -> bool:
    """Score one AI2D multiple-choice prediction against a zero-based stored option index."""
    if not re.fullmatch(r"[0-9]+", str(stored_answer)):
        raise ValueError(f"Expected zero-based integer index for stored_answer, got {stored_answer!r}")
    gold_idx = int(stored_answer)
    if not 0 <= gold_idx < len(options):
        raise ValueError(f"Stored answer index {gold_idx} out of range for {len(options)} options")
    if prediction.get("execution_status", "success") != "success":
        return False
    raw = prediction.get("pred")
    if not isinstance(raw, str):
        return False
    # Reject malformed or duplicated <answer> tags before parsing option identifiers.
    opened = len(re.findall(r"<answer>", raw, re.IGNORECASE))
    closed = len(re.findall(r"</answer>", raw, re.IGNORECASE))
    if opened or closed:
        if opened != 1 or closed != 1 or not re.search(r"<answer>.*?</answer>", raw, re.IGNORECASE | re.DOTALL):
            return False
    text = extract_answer(raw, fallback_to_raw=True).strip()
    if not text:
        return False

    def _text_indices(val: str) -> list[int]:
        target = _normalize_option_text(val)
        return [i for i, opt in enumerate(options) if _normalize_option_text(opt) == target]

    def _as_index(token: str) -> int | None:
        idx = int(token) if re.fullmatch(r"[0-9]+", token) else ord(token.upper()) - ord("A")
        return idx if 0 <= idx < len(options) else None

    if (tagged := re.fullmatch(r"(?:index=([0-9]+)|letter=([A-Za-z])); text=(.+)", text, re.DOTALL)):
        idx = _as_index(tagged.group(1) or tagged.group(2))
        return idx is not None and _text_indices(tagged.group(3)) == [idx] and idx == gold_idx
    if (letter := re.fullmatch(r"([A-Za-z])\.(?:[ \t]+(.+))?", text, re.DOTALL)):
        idx = _as_index(letter.group(1))
        if idx is None:
            return False
        if letter.group(2) is not None and _text_indices(letter.group(2)) != [idx]:
            return False
        return idx == gold_idx
    if text.startswith("text="):
        candidates = _text_indices(text[5:])
    elif re.fullmatch(r"[0-9]+|[A-Za-z]", text):
        idx = _as_index(text)
        candidates = sorted(set(_text_indices(text) + ([idx] if idx is not None else [])))
    else:
        candidates = _text_indices(text)
    return candidates == [gold_idx]


def compute_calibration_metrics(
    states: Sequence[Mapping[str, Any]],
    *,
    actions: Sequence[str] = ("ANSWER", "EXPAND", "ABSTAIN"),
    num_bins: int = 10,
    saturation_threshold: float = 0.999999,
) -> dict[str, Any]:
    """Compute executed-action ECE, Brier score, NLL, action accuracy, macro F1, and saturations.

    Each element of states must contain:
      - probs: mapping from action label to probability.
      - action: executed action label.
      - oracle: tuple/set of optimal oracle action labels (ties share mass equally).
    """
    if not states:
        return {
            "n": 0,
            "ece": None,
            "brier": None,
            "nll": None,
            "action_acc": None,
            "action_macro_f1": None,
            "saturation_count": 0,
            "saturation_rate": None,
        }
    buckets: list[list[tuple[float, float]]] = [[] for _ in range(num_bins)]
    briers: list[float] = []
    nlls: list[float] = []
    correct_flags: list[float] = []
    sat_count = 0
    gold_cnt: Counter[str] = Counter()
    pred_cnt: Counter[str] = Counter()
    diag_cnt: Counter[str] = Counter()
    for st in states:
        probs = st["probs"]
        act = st["action"]
        ora = tuple(st["oracle"])
        conf = float(probs[act])
        ok = float(act in ora)
        correct_flags.append(ok)
        buckets[min(int(conf * num_bins), num_bins - 1)].append((conf, ok))
        if max(float(probs[a]) for a in actions) >= saturation_threshold:
            sat_count += 1
        target = {a: (1.0 / len(ora) if a in ora else 0.0) for a in actions}
        briers.append(math.fsum((float(probs[a]) - target[a]) ** 2 for a in actions))
        nlls.append(-math.fsum(target[a] * math.log(max(1e-12, float(probs[a]))) for a in actions))
        target_act = ora[0]
        gold_cnt[target_act] += 1
        pred_cnt[act] += 1
        if act == target_act:
            diag_cnt[act] += 1

    ece_num = 0.0
    for bucket in buckets:
        if bucket:
            avg_conf = math.fsum(c for c, _ in bucket) / len(bucket)
            avg_acc = math.fsum(a for _, a in bucket) / len(bucket)
            ece_num += len(bucket) * abs(avg_conf - avg_acc)

    macro_f1 = math.fsum(
        2.0 * diag_cnt[a] / (gold_cnt[a] + pred_cnt[a]) if (gold_cnt[a] + pred_cnt[a]) else 0.0
        for a in actions
    ) / len(actions)

    n = len(states)
    return {
        "n": n,
        "ece": ece_num / n,
        "brier": math.fsum(briers) / n,
        "nll": math.fsum(nlls) / n,
        "action_acc": math.fsum(correct_flags) / n,
        "action_macro_f1": macro_f1,
        "saturation_count": sat_count,
        "saturation_rate": sat_count / n,
    }
