"""Primary-document cluster bootstrap, sign-flip tests, and Holm correction."""
from __future__ import annotations

from collections import defaultdict
from itertools import product
import math
from statistics import fmean, stdev
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import binomtest

BOOTSTRAP_SEED = 271828
BOOTSTRAP_DRAWS = 10_000
SIGN_FLIP_SEED = 314159
SIGN_FLIP_DRAWS = 20_000


def document_bootstrap_ci(
    clusters: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    num_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> list[float]:
    """Compute within-domain primary-document cluster bootstrap percentile CI.

    Each element in clusters is (doc_sums, doc_counts) for one domain.
    Resamples whole documents with replacement inside each domain, divides by
    each draw's question count, and averages equally across domains.
    """
    if not clusters:
        raise ValueError("clusters must be nonempty")
    rng = np.random.default_rng(seed)
    estimates = np.zeros(num_draws, dtype=np.float64)
    for sums, counts in clusters:
        sums_arr = np.asarray(sums, dtype=np.float64)
        counts_arr = np.asarray(counts, dtype=np.float64)
        if sums_arr.ndim != 1 or sums_arr.shape != counts_arr.shape or not len(sums_arr):
            raise ValueError("Invalid cluster array shapes")
        # Chunk into 128-draw blocks to cap temporary memory; resample whole documents per domain.
        for start in range(0, num_draws, 128):
            end = min(start + 128, num_draws)
            idx = rng.integers(0, len(sums_arr), size=(end - start, len(sums_arr)))
            estimates[start:end] += sums_arr[idx].sum(axis=1) / counts_arr[idx].sum(axis=1)
    estimates /= len(clusters)
    return [float(x) for x in np.quantile(estimates, [alpha / 2.0, 1.0 - alpha / 2.0])]


def document_sign_flip_test(
    clusters: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    num_draws: int = SIGN_FLIP_DRAWS,
    seed: int = SIGN_FLIP_SEED,
) -> dict[str, Any]:
    """Two-sided primary-document sign-flip test with exact or add-one Monte Carlo p-value."""
    if not clusters:
        raise ValueError("clusters must be nonempty")
    scaled = np.concatenate(
        [
            np.asarray(sums, dtype=np.float64) / (np.asarray(counts, dtype=np.float64).sum() * len(clusters))
            for sums, counts in clusters
        ]
    )
    observed = abs(math.fsum(scaled.tolist()))
    tol = 1e-12
    # Use exact enumeration when 2^N fits in the draw budget, else add-one Monte Carlo.
    if 2 ** len(scaled) <= num_draws:
        patterns = 2 ** len(scaled)
        extreme = sum(
            abs(math.fsum((scaled * np.asarray(signs, dtype=np.float64)).tolist())) >= observed - tol
            for signs in product((-1.0, 1.0), repeat=len(scaled))
        )
        return {"p": extreme / patterns, "mode": "exact", "patterns": patterns, "extreme": extreme}

    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, num_draws, 128):
        n = min(128, num_draws - start)
        signs = rng.integers(0, 2, size=(n, len(scaled))) * 2 - 1
        extreme += int(np.sum(np.abs(signs @ scaled) >= observed - tol))
    return {
        "p": (extreme + 1) / (num_draws + 1),
        "mode": "monte_carlo_add_one",
        "patterns": num_draws,
        "extreme": extreme,
    }


def holm_step_down(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Compute monotone Holm-Bonferroni step-down adjusted p-values."""
    ordered = sorted(pvalues.items(), key=lambda item: (item[1], item[0]))
    running = 0.0
    m = len(ordered)
    adjusted: dict[str, float] = {}
    for rank, (label, pval) in enumerate(ordered):
        running = min(1.0, max(running, (m - rank) * float(pval)))
        adjusted[label] = running
    return adjusted


def paired_comparison(
    arm_rows: Iterable[Mapping[str, Any]],
    baseline_rows: Iterable[Mapping[str, Any]],
    *,
    metric_fn: Callable[[Mapping[str, Any]], float],
    domains: Sequence[str],
    seeds: Sequence[int],
    region: str = "Macro",
    is_binary: bool = True,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    sign_flip_draws: int = SIGN_FLIP_DRAWS,
) -> dict[str, Any]:
    """Compare two policies paired by (seed, domain, qid, doc_id).

    Averages paired per-question differences across seeds before primary-document
    bootstrap resampling and two-sided document sign-flip testing.
    """
    def _index(rows: Iterable[Mapping[str, Any]]) -> dict[tuple[int, str, str, str], Mapping[str, Any]]:
        out: dict[tuple[int, str, str, str], Mapping[str, Any]] = {}
        for row in rows:
            key = (int(row["seed"]), str(row["domain"]), str(row["qid"]), str(row["doc_id"]))
            if key in out:
                raise ValueError(f"Duplicate paired key: {key}")
            out[key] = row
        return out

    a_map = _index(arm_rows)
    b_map = _index(baseline_rows)
    if a_map.keys() != b_map.keys():
        raise ValueError("Mismatched paired keys between arm and baseline")

    eligible = tuple(domains) if region in ("Macro", "Pooled") else (region,)
    qids_by_domain: dict[str, dict[str, str]] = {d: {} for d in eligible}
    for seed, dom, qid, doc_id in a_map:
        if dom in qids_by_domain and seed == seeds[0]:
            qids_by_domain[dom][qid] = doc_id
    total_qids = sum(len(v) for v in qids_by_domain.values())
    if total_qids == 0:
        raise ValueError(f"No questions found for region={region!r}")

    weighting = {
        d: (len(qids_by_domain[d]) / total_qids if region == "Pooled" else 1.0 / len(eligible))
        for d in eligible
    }

    clusters: list[tuple[np.ndarray, np.ndarray]] = []
    seed_effects: dict[int, float] = {int(s): 0.0 for s in seeds}
    mcnemar_by_seed: dict[int, float | None] = {}
    wins_total: dict[int, int] = {int(s): 0 for s in seeds}
    losses_total: dict[int, int] = {int(s): 0 for s in seeds}

    for dom in eligible:
        doc_diffs: dict[str, list[float]] = defaultdict(list)
        dom_qids = sorted(qids_by_domain[dom])
        dom_seed_vals: dict[int, list[float]] = {int(s): [] for s in seeds}
        for qid in dom_qids:
            doc_id = qids_by_domain[dom][qid]
            diffs_across_seeds: list[float] = []
            for seed in seeds:
                key = (int(seed), dom, qid, doc_id)
                diff = float(metric_fn(a_map[key])) - float(metric_fn(b_map[key]))
                diffs_across_seeds.append(diff)
                dom_seed_vals[int(seed)].append(diff)
                if diff > 1e-12:
                    wins_total[int(seed)] += 1
                elif diff < -1e-12:
                    losses_total[int(seed)] += 1
            # Average paired diffs across seeds per question before clustering by document.
            doc_diffs[doc_id].append(fmean(diffs_across_seeds))
        for seed in seeds:
            seed_effects[int(seed)] += weighting[dom] * fmean(dom_seed_vals[int(seed)])
        sums = np.asarray([math.fsum(doc_diffs[d]) for d in sorted(doc_diffs)], dtype=np.float64)
        counts = np.asarray([len(doc_diffs[d]) for d in sorted(doc_diffs)], dtype=np.float64)
        clusters.append((sums * (len(eligible) * weighting[dom]), counts))

    for seed in seeds:
        s = int(seed)
        if is_binary:
            n_disc = wins_total[s] + losses_total[s]
            mcnemar_by_seed[s] = float(binomtest(wins_total[s], n_disc, 0.5).pvalue) if n_disc else 1.0
        else:
            mcnemar_by_seed[s] = None

    effects_pp = [100.0 * seed_effects[int(s)] for s in seeds]
    ci_low, ci_high = document_bootstrap_ci(clusters, num_draws=bootstrap_draws)
    flip = document_sign_flip_test(clusters, num_draws=sign_flip_draws)

    return {
        "region": region,
        "qid_count": total_qids,
        "document_clusters": sum(len(c[0]) for c in clusters),
        "effect_mean_pp": fmean(effects_pp),
        "effect_sd_pp": stdev(effects_pp) if len(effects_pp) > 1 else 0.0,
        "bootstrap_ci95_low_pp": 100.0 * ci_low,
        "bootstrap_ci95_high_pp": 100.0 * ci_high,
        "sign_flip_p": flip["p"],
        "sign_flip_mode": flip["mode"],
        "sign_flip_patterns": flip["patterns"],
        "mcnemar_p_by_seed": mcnemar_by_seed,
        "per_seed_effect_pp": {int(s): 100.0 * seed_effects[int(s)] for s in seeds},
    }
