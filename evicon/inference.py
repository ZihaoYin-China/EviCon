"""Sequential inference for EviCon, rule baselines, and KV-miss accounting."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .caver import GeoRanker, margin_gated_order, score_ranker_ensemble
from .features import build_geo_features_40d
from .larc import CalibratedLARC
from .online import OnlineConfig, compute_first_read_feedback, refine_unread_suffix
from .parsing import answers_agree, make_abstention_prediction, prediction_features


@dataclass(frozen=True)
class InferenceResult:
    """Complete execution trace for one Visual RAG question."""

    qid: str
    mode: str
    initial_order: tuple[int, ...]
    final_order: tuple[int, ...]
    prediction: dict[str, Any]
    source: str
    depth: int
    first_action: str | None
    swapped_suffix: bool
    logical_calls: int
    cold_visual_tokens: int | None
    batch_generation_ms: float | None
    call_records: tuple[dict[str, Any], ...]
    first_prediction: dict[str, Any] | None = None
    first_correct_candidate: bool | None = None


def make_checkpoints(budget_k: int, schedule: str = "plus_one") -> tuple[int, ...]:
    """Return ordered acquisition checkpoints ending at budget_k."""
    if budget_k < 1:
        raise ValueError(f"budget_k must be >= 1, got {budget_k}")
    if schedule == "plus_one":
        return tuple(range(1, budget_k + 1))
    if schedule == "sparse":
        base = (1, 2, 4, 8)
        return tuple(d for d in base if d < budget_k) + (budget_k,)
    if schedule == "one_shot":
        return (budget_k,)
    raise ValueError(f"Unknown checkpoint schedule: {schedule!r}")


def _ordered_row(data_row: Mapping[str, Any], order: Sequence[int]) -> dict[str, Any]:
    imgs = list(data_row.get("image", []))
    retr = list(data_row.get("retrieval", []))
    return {
        **data_row,
        "image": [imgs[i] for i in order] if imgs else [],
        "retrieval": [retr[i] for i in order] if retr else [],
    }


def _call_metrics(call_records: Sequence[Mapping[str, Any]]) -> tuple[int | None, float | None]:
    vtoks = [r.get("visual_tokens") for r in call_records]
    cold_vtok = int(sum(vtoks)) if all(v is not None for v in vtoks) else None
    times = []
    for r in call_records:
        ms = r.get("generation_wall_ms")
        bs = r.get("batch_size") or 1
        if ms is None or bs <= 0:
            times.append(None)
        else:
            times.append(float(ms) / float(bs))
    gen_ms = float(sum(times)) if all(t is not None for t in times) else None
    return cold_vtok, gen_ms


class EviConPolicy:
    """Sequential policy combining Geo-LUPI-CAVER, Calibrated LARC, and optional Online refinement."""

    def __init__(
        self,
        *,
        rankers: Sequence[tuple[GeoRanker, Any, Any]],
        controller: CalibratedLARC,
        delta: float = 0.0,
        online_cfg: OnlineConfig | None = None,
        mode: str = "online",
    ) -> None:
        if mode not in {"static", "online"}:
            raise ValueError(f"mode must be 'static' or 'online', got {mode!r}")
        self.rankers = list(rankers)
        self.controller = controller
        self.delta = float(delta)
        self.online_cfg = online_cfg or OnlineConfig()
        self.mode = mode

    def run(
        self,
        *,
        qid: str,
        data_row: Mapping[str, Any],
        similarity: np.ndarray,
        affinity: np.ndarray,
        page_descriptors: Sequence[Mapping[str, float]],
        query_cues: Mapping[str, float],
        reader: Any,
        schedule: str = "plus_one",
    ) -> InferenceResult:
        """Execute EviCon sequential inference on one candidate pool."""
        k = len(similarity)
        page_paths = list(data_row.get("image", [str(i) for i in range(k)]))
        query = str(data_row["query"])

        # Single-page pool: run reader directly.
        if k == 1:
            rec = reader.generate_prefix(qid, query, (0,), (page_paths[0],))
            pred = {
                "qid": qid,
                "pred": rec["raw_output"],
                "imgs": [page_paths[0]],
                "formattag": "evidence",
                "source": "native_single",
                "execution_status": rec.get("status", "success"),
            }
            cold_vtok, gen_ms = _call_metrics([rec])
            return InferenceResult(
                qid=qid,
                mode=self.mode,
                initial_order=(0,),
                final_order=(0,),
                prediction=pred,
                source="native_single",
                depth=1,
                first_action=None,
                swapped_suffix=False,
                logical_calls=1,
                cold_visual_tokens=cold_vtok,
                batch_generation_ms=gen_ms,
                call_records=(dict(rec),),
                first_prediction=pred,
            )

        # Zero-preread initial page ordering.
        feats_40, novelty, orth = build_geo_features_40d(similarity, affinity, page_descriptors, query_cues)
        base_scores = score_ranker_ensemble(self.rankers, feats_40)
        pi0 = margin_gated_order(base_scores, self.delta)
        active_order = pi0

        checkpoints = make_checkpoints(k, schedule=schedule)
        call_records: list[dict[str, Any]] = []
        prev_pred: dict[str, Any] | None = None
        first_pred: dict[str, Any] | None = None
        first_action: str | None = None
        swapped = False

        for depth in checkpoints:
            prefix_idx = active_order[:depth]
            prefix_paths = [page_paths[i] for i in prefix_idx]
            rec = reader.generate_prefix(qid, query, prefix_idx, prefix_paths)
            call_records.append(dict(rec))
            curr_pred = {
                "qid": qid,
                "pred": rec["raw_output"],
                "imgs": prefix_paths,
                "formattag": "evidence",
                "execution_status": rec.get("status", "success"),
            }
            if first_pred is None:
                first_pred = curr_pred

            # Terminal step or failed call: return directly.
            if rec.get("status", "success") != "success":
                curr_pred["source"] = str(rec.get("status", "error"))
                cold_vtok, gen_ms = _call_metrics(call_records)
                return InferenceResult(
                    qid=qid,
                    mode=self.mode,
                    initial_order=pi0,
                    final_order=active_order,
                    prediction=curr_pred,
                    source=curr_pred["source"],
                    depth=depth,
                    first_action=first_action,
                    swapped_suffix=swapped,
                    logical_calls=len(call_records),
                    cold_visual_tokens=cold_vtok,
                    batch_generation_ms=gen_ms,
                    call_records=tuple(call_records),
                    first_prediction=first_pred,
                )

            if depth == k:
                curr_pred["source"] = "topk"
                cold_vtok, gen_ms = _call_metrics(call_records)
                return InferenceResult(
                    qid=qid,
                    mode=self.mode,
                    initial_order=pi0,
                    final_order=active_order,
                    prediction=curr_pred,
                    source="topk",
                    depth=depth,
                    first_action=first_action,
                    swapped_suffix=swapped,
                    logical_calls=len(call_records),
                    cold_visual_tokens=cold_vtok,
                    batch_generation_ms=gen_ms,
                    call_records=tuple(call_records),
                    first_prediction=first_pred,
                )

            # Pre-terminal controller decision.
            ordered_data = _ordered_row(data_row, active_order)
            action, probs, logit_margin, _support = self.controller.predict_step(
                ordered_data,
                curr_pred,
                depth=depth,
                pool_size=k,
                previous_pred=prev_pred,
            )
            if depth == 1:
                first_action = action

            if action == "ANSWER":
                src = "top1" if depth == 1 else "intermediate"
                curr_pred["source"] = src
                cold_vtok, gen_ms = _call_metrics(call_records)
                return InferenceResult(
                    qid=qid,
                    mode=self.mode,
                    initial_order=pi0,
                    final_order=active_order,
                    prediction=curr_pred,
                    source=src,
                    depth=depth,
                    first_action=first_action,
                    swapped_suffix=swapped,
                    logical_calls=len(call_records),
                    cold_visual_tokens=cold_vtok,
                    batch_generation_ms=gen_ms,
                    call_records=tuple(call_records),
                    first_prediction=first_pred,
                )

            if action == "ABSTAIN":
                abst = make_abstention_prediction(qid, curr_pred)
                cold_vtok, gen_ms = _call_metrics(call_records)
                return InferenceResult(
                    qid=qid,
                    mode=self.mode,
                    initial_order=pi0,
                    final_order=active_order,
                    prediction=abst,
                    source="abstain",
                    depth=depth,
                    first_action=first_action,
                    swapped_suffix=swapped,
                    logical_calls=len(call_records),
                    cold_visual_tokens=cold_vtok,
                    batch_generation_ms=gen_ms,
                    call_records=tuple(call_records),
                    first_prediction=first_pred,
                )

            # Optional one-time suffix reorder after depth-1 expansion.
            if depth == 1 and self.mode == "online" and k >= 3:
                fb = compute_first_read_feedback(
                    curr_pred,
                    probs,
                    logit_margin,
                    completion_tokens=rec.get("completion_tokens"),
                )
                refined = refine_unread_suffix(
                    active_order, base_scores, novelty, orth, fb, self.online_cfg
                )
                swapped = refined != active_order
                active_order = refined

            prev_pred = curr_pred

        raise RuntimeError("Checkpoint schedule did not reach terminal budget")


def run_rule_seq(
    qid: str,
    data_row: Mapping[str, Any],
    order: Sequence[int],
    reader: Any,
    *,
    extended: bool = False,
    max_answer_words: int = 12,
    min_score: float = 0.0,
    min_margin: float = 0.0,
) -> InferenceResult:
    """Sequential rule baseline: Rule-Seq (default) or Rule-Seq* (extended=True)."""
    k = len(order)
    page_paths = list(data_row.get("image", [str(i) for i in range(k)]))
    query = str(data_row["query"])
    ordered_data = _ordered_row(data_row, order)
    calls: list[dict[str, Any]] = []
    first_pred: dict[str, Any] | None = None

    for depth in range(1, k + 1):
        prefix_idx = tuple(order[:depth])
        prefix_paths = [page_paths[i] for i in prefix_idx]
        rec = reader.generate_prefix(qid, query, prefix_idx, prefix_paths)
        calls.append(dict(rec))
        pred = {
            "qid": qid,
            "pred": rec["raw_output"],
            "imgs": prefix_paths,
            "formattag": "evidence",
            "execution_status": rec.get("status", "success"),
        }
        if first_pred is None:
            first_pred = pred
        feats = prediction_features(pred, ordered_data, max_answer_words=max_answer_words)
        stop = (
            feats["valid_answer"]
            and feats["top1_score"] >= min_score
            and feats["top1_margin"] >= min_margin
            if extended
            else not feats["explicit_insufficient"] and bool(feats["normalized_answer"])
        )
        if stop or depth == k:
            src = "rule_stop" if (stop and depth < k) else "topk"
            pred["source"] = src
            cold_vtok, gen_ms = _call_metrics(calls)
            return InferenceResult(
                qid=qid,
                mode="rule_seq_star" if extended else "rule_seq",
                initial_order=tuple(order),
                final_order=tuple(order),
                prediction=pred,
                source=src,
                depth=depth,
                first_action="ANSWER" if (stop and depth == 1) else "EXPAND",
                swapped_suffix=False,
                logical_calls=len(calls),
                cold_visual_tokens=cold_vtok,
                batch_generation_ms=gen_ms,
                call_records=tuple(calls),
                first_prediction=first_pred,
            )
    raise RuntimeError("Unreachable")


def run_rule_jump(
    qid: str,
    data_row: Mapping[str, Any],
    order: Sequence[int],
    reader: Any,
    *,
    max_answer_words: int = 12,
) -> InferenceResult:
    """Endpoint verifier rule baseline comparing depth-1 and full-pool prefixes."""
    k = len(order)
    page_paths = list(data_row.get("image", [str(i) for i in range(k)]))
    query = str(data_row["query"])
    ordered_data = _ordered_row(data_row, order)

    rec1 = reader.generate_prefix(qid, query, (order[0],), [page_paths[order[0]]])
    p1 = {"qid": qid, "pred": rec1["raw_output"], "imgs": [page_paths[order[0]]], "formattag": "evidence", "execution_status": rec1.get("status", "success")}
    # Single-page pools exit immediately without issuing a second endpoint read.
    if k == 1:
        p1["source"] = "top1"
        cold_vtok, gen_ms = _call_metrics([rec1])
        return InferenceResult(qid, "rule_jump", tuple(order), tuple(order), p1, "top1", 1, None, False, 1, cold_vtok, gen_ms, (dict(rec1),), p1)

    reck = reader.generate_prefix(qid, query, tuple(order), [page_paths[i] for i in order])
    pk = {"qid": qid, "pred": reck["raw_output"], "imgs": [page_paths[i] for i in order], "formattag": "evidence", "execution_status": reck.get("status", "success")}

    f1 = prediction_features(p1, ordered_data, max_answer_words=max_answer_words)
    fk = prediction_features(pk, ordered_data, max_answer_words=max_answer_words)

    # Compare depth-1 vs full-pool predictions for agreement and evidence gain.
    if answers_agree(f1, fk) or (f1["explicit_insufficient"] and fk["explicit_insufficient"]):
        chosen, src = pk, "topk"
    elif f1["explicit_insufficient"] and fk["valid_answer"]:
        if fk["relevant_lines"] >= 1 and fk["support_margin"] >= 0:
            chosen, src = pk, "topk"
        else:
            chosen, src = p1, "top1"
    elif f1["valid_answer"] and fk["explicit_insufficient"]:
        chosen, src = (pk, "topk") if fk["no_relevant_lines"] > fk["relevant_lines"] else (p1, "top1")
    elif f1["valid_answer"] and fk["valid_answer"]:
        chosen, src = (p1, "top1") if (fk["relevant_lines"] - f1["relevant_lines"] < 1) else (pk, "topk")
    elif fk["valid_answer"]:
        chosen, src = pk, "topk"
    elif f1["valid_answer"]:
        chosen, src = p1, "top1"
    else:
        chosen, src = pk, "topk"

    chosen = dict(chosen)
    chosen["source"] = src
    cold_vtok, gen_ms = _call_metrics([rec1, reck])
    return InferenceResult(
        qid=qid,
        mode="rule_jump",
        initial_order=tuple(order),
        final_order=tuple(order),
        prediction=chosen,
        source=src,
        depth=1 if src == "top1" else k,
        first_action="EXPAND",
        swapped_suffix=False,
        logical_calls=2,
        cold_visual_tokens=cold_vtok,
        batch_generation_ms=gen_ms,
        call_records=(dict(rec1), dict(reck)),
        first_prediction=p1,
    )


def simulate_kv_miss_visual_tokens(
    call_token_sequences: Sequence[tuple[Sequence[int], Sequence[tuple[int, int]]]],
    *,
    block_size: int = 16,
) -> int:
    """Simulate uncached visual tokens across a question's prefix calls (16-token blocks, no eviction).

    Each item in call_token_sequences is (token_ids, visual_spans) where
    visual_spans lists (start, end) index ranges of visual tokens inside token_ids.
    """
    previous: list[np.ndarray] = []
    total_miss = 0
    for token_ids, spans in call_token_sequences:
        curr = np.asarray(token_ids, dtype=np.int64)
        best_cached = 0
        for prev in previous:
            width = min(len(curr), len(prev))
            diff = np.flatnonzero(curr[:width] != prev[:width])
            shared = int(diff[0]) if diff.size else width
            # Align shared prefix to full KV blocks, keeping at least one token for generation.
            aligned = (min(shared, max(0, len(curr) - 1)) // block_size) * block_size
            if aligned > best_cached:
                best_cached = aligned
        previous.append(curr)
        total_miss += sum(end - max(start, min(end, best_cached)) for start, end in spans)
    return int(total_miss)
