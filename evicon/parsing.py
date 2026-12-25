"""Structured VLM output parsing, normalization, and feature extraction."""
from __future__ import annotations

import ast
import math
import re
import string
from typing import Any, Mapping, Sequence

REFUSALS: tuple[str, ...] = (
    "no relevant information",
    "insufficient to answer",
    "insufficient to answer the question",
)

INSUFFICIENT_MARKERS: tuple[str, ...] = (
    "insufficient to answer",
    "not enough information",
    "cannot answer",
    "can't answer",
    "no relevant information",
    "unknown",
)

REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:i |we )?(?:cannot|can'?t|can not|am unable to|are unable to|unable to) "
        r"(?:answer|determine)(?: .*)?$"
    ),
    re.compile(r"^(?:not enough|insufficient) information(?: .*)?$"),
)

CLOSED_FORM_ANSWERS: frozenset[str] = frozenset(
    {"yes", "no", "true", "false", "a", "b", "c", "d", "e"}
)

_ARTICLE_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_CLOSE_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_OPEN_ANSWER_RE = re.compile(r"<answer>(.*)", re.IGNORECASE | re.DOTALL)
_INDEXED_LINE_RE = re.compile(r"^\[(?:\d+|[ivxlcdm]+)\]\s*:", re.IGNORECASE)
_SLOT_BLOCK_RE = re.compile(r"\[(\d+)\]\s*:\s*(.*?)(?=\n\s*\[\d+\]\s*:|$)", re.DOTALL)
_SLOT_LINE_RE = re.compile(r"^\[(\d+)\]\s*:\s*(.*)$")


def extract_tag(text: str, tag: str) -> str:
    """Extract content inside <tag>...</tag>, falling back to first line after open tag."""
    if not isinstance(text, str):
        return ""
    closed = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.IGNORECASE | re.DOTALL)
    if closed:
        return closed.group(1).strip()
    opened = re.search(rf"<{tag}>(.*)", text, re.IGNORECASE | re.DOTALL)
    if opened:
        remainder = opened.group(1).strip()
        return remainder.splitlines()[0].strip() if remainder else ""
    return ""


def extract_answer(raw: Any, *, fallback_to_raw: bool = True) -> str:
    """Extract tagged answer string from a raw VLM response.

    Uses the first closed <answer>...</answer> span if present, otherwise
    the first nonempty line after an unclosed <answer> tag. When untagged,
    returns raw for evaluation (fallback_to_raw=True) or "" for controller
    state parsing (fallback_to_raw=False).
    """
    if not isinstance(raw, str):
        return ""
    closed = _CLOSE_ANSWER_RE.search(raw)
    if closed:
        return closed.group(1).strip()
    opened = _OPEN_ANSWER_RE.search(raw)
    if opened:
        remainder = opened.group(1).strip()
        return remainder.splitlines()[0].strip() if remainder else ""
    return raw if fallback_to_raw else ""


def normalize_text(text: Any, *, keep_articles: bool = False) -> str:
    """Lowercase, remove punctuation, optionally remove English articles, and collapse spaces."""
    cooked = str(text).lower().translate(_PUNCT_TABLE)
    if not keep_articles:
        cooked = _ARTICLE_RE.sub(" ", cooked)
    return " ".join(cooked.split())


def expand_references(answers: str | Sequence[Any]) -> list[str]:
    """Expand string, list, or stringified-list benchmark reference answers."""
    if isinstance(answers, str):
        answers = [answers]
    if not isinstance(answers, (list, tuple)) or not answers:
        raise ValueError("Missing reference answers")
    output: list[str] = []
    for answer in answers:
        if isinstance(answer, str):
            stripped = answer.strip()
            # Some benchmark exports store multiple references as a stringified Python list.
            if stripped.startswith("[") and stripped.endswith("]"):
                try:
                    parsed = ast.literal_eval(stripped)
                except (ValueError, SyntaxError):
                    parsed = None
                if isinstance(parsed, (list, tuple)):
                    output.extend(str(item) for item in parsed)
                    continue
        output.append(str(answer))
    if not output:
        raise ValueError("Reference expansion yielded zero answers")
    return output


def refusal_reason(answer: str, prediction: Mapping[str, Any]) -> str | None:
    """Identify whether a prediction constitutes an abstention or explicit refusal."""
    source = prediction.get("source")
    if source is None:
        meta = prediction.get("evicon")
        if isinstance(meta, Mapping):
            source = meta.get("source")
    if source in {"abstain", "topk_abstain"}:
        return "structured_final_abstain"
    if normalize_text(answer) in REFUSALS:
        return "canonical_refusal"
    words = " ".join(str(answer).lower().split())
    if any(pattern.fullmatch(words) for pattern in REFUSAL_PATTERNS):
        return "registered_explicit_refusal"
    return None


def answer_is_valid(answer: str, max_answer_words: int = 12) -> bool:
    """Return True if answer is nonempty, non-refusal, and within max_answer_words."""
    normalized = normalize_text(answer)
    if not normalized:
        return False
    if any(marker in normalized for marker in INSUFFICIENT_MARKERS):
        return False
    if len(normalized.split()) > max_answer_words:
        return False
    return True


def evidence_line_stats(pred_text: str) -> dict[str, int]:
    """Count total, positive indexed, and negative evidence lines inside <evidence>."""
    evidence = extract_tag(pred_text or "", "evidence")
    if not evidence:
        return {"evidence_lines": 0, "relevant_lines": 0, "no_relevant_lines": 0}
    lines = [line.strip() for line in evidence.splitlines() if line.strip()]
    relevant = 0
    no_relevant = 0
    for line in lines:
        low = normalize_text(line)
        if "no relevant information" in low or "no relevant" in low:
            no_relevant += 1
        elif _INDEXED_LINE_RE.match(line):
            relevant += 1
    return {
        "evidence_lines": len(lines),
        "relevant_lines": relevant,
        "no_relevant_lines": no_relevant,
    }


def evidence_index_stats(pred_text: str, num_pages: int) -> dict[int, dict[str, float]]:
    """Extract per-page citation cues (1-based index) from <evidence> lines."""
    stats = {
        idx: {"ev_relevant": 0, "ev_no_relevant": 0, "ev_len_log": 0.0}
        for idx in range(1, num_pages + 1)
    }
    evidence = extract_tag(pred_text or "", "evidence")
    if not evidence:
        return stats
    for line in evidence.splitlines():
        line = line.strip()
        if not line:
            continue
        match = _SLOT_LINE_RE.match(line)
        if not match:
            continue
        idx = int(match.group(1))
        if idx not in stats:
            continue
        low = normalize_text(match.group(2))
        stats[idx]["ev_no_relevant"] = int("no relevant" in low)
        stats[idx]["ev_relevant"] = int("no relevant" not in low and bool(low))
        stats[idx]["ev_len_log"] = math.log1p(len(low.split()))
    return stats


def evidence_image_support(pred_text: str, max_images: int = 3) -> dict[str, set[int]]:
    """Parse sets of relevant, no-relevant, and mentioned page indices."""
    sections = re.findall(r"<evidence>(.*?)</evidence>", str(pred_text or ""), re.IGNORECASE | re.DOTALL)
    evidence = "\n".join(sections) if sections else str(pred_text or "")
    relevant: set[int] = set()
    no_relevant: set[int] = set()
    mentioned: set[int] = set()
    for match in _SLOT_BLOCK_RE.finditer(evidence):
        idx = int(match.group(1))
        if idx < 1 or idx > max_images:
            continue
        content = " ".join(match.group(2).lower().split())
        mentioned.add(idx)
        negative = any(
            phrase in content
            for phrase in (
                "no relevant",
                "not relevant",
                "irrelevant",
                "unrelated",
                "does not provide",
                "doesn't provide",
                "does not contain",
                "no information",
                "not provide information",
                "cannot answer",
            )
        )
        positive = any(
            phrase in content
            for phrase in (
                "relevant",
                "contains",
                "shows",
                "provides",
                "states",
                "indicates",
                "according",
                "answer",
                "evidence",
                "can be found",
            )
        )
        # Negative cues take precedence if both positive and negative phrases appear in one block.
        if negative:
            no_relevant.add(idx)
        elif content.strip() and positive:
            relevant.add(idx)
    return {"relevant": relevant, "no_relevant": no_relevant, "mentioned": mentioned}


def prediction_features(
    pred_row: Mapping[str, Any] | None,
    data_row: Mapping[str, Any],
    max_answer_words: int = 12,
) -> dict[str, Any]:
    """Extract the 12 parsed output descriptors plus retrieval leader scores."""
    pred_text = "" if pred_row is None else str(pred_row.get("pred", ""))
    answer = extract_answer(pred_text, fallback_to_raw=False)
    ev = evidence_line_stats(pred_text)
    retrieval = data_row.get("retrieval", [])
    scores = [float(item.get("score", 0.0)) for item in retrieval]
    top1_score = scores[0] if scores else 0.0
    top2_score = scores[1] if len(scores) > 1 else 0.0
    normalized = normalize_text(answer)
    valid = answer_is_valid(answer, max_answer_words)
    weak = ev["relevant_lines"] == 0
    raw_nonempty = bool(normalize_text(pred_text))
    explicit_insufficient = any(marker in normalized for marker in INSUFFICIENT_MARKERS)
    return {
        "answer": answer,
        "normalized_answer": normalized,
        "answer_words": len(normalized.split()),
        "closed_form": int(normalized in CLOSED_FORM_ANSWERS),
        "valid_answer": valid,
        "weak_evidence": weak,
        "raw_text_nonempty": raw_nonempty,
        "explicit_insufficient": explicit_insufficient,
        "repairable_answer": (not raw_nonempty) or explicit_insufficient,
        "support_margin": ev["relevant_lines"] - ev["no_relevant_lines"],
        "top1_score": top1_score,
        "top1_margin": top1_score - top2_score,
        **ev,
    }


def answers_agree(left_features: Mapping[str, Any], right_features: Mapping[str, Any]) -> bool:
    """Return True if both parsed answers are nonempty and match after normalization."""
    left = str(left_features.get("normalized_answer", ""))
    right = str(right_features.get("normalized_answer", ""))
    return bool(left) and left == right


def make_abstention_prediction(qid: str, base_row: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build a standard refusal prediction dict."""
    imgs = [] if base_row is None else list(base_row.get("imgs", []))
    return {
        "qid": qid,
        "pred": "<answer>insufficient to answer</answer>",
        "imgs": imgs,
        "formattag": "evidence",
        "source": "abstain",
        "execution_status": "success",
    }
