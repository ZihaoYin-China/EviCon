"""Synthetic CPU unit and CLI tests for EviCon."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evicon import (
    ACTION_LABELS,
    BASE_FEATURE_NAMES_29D,
    GEO_FEATURE_NAMES_40D,
    CalibratedLARC,
    CallableReader,
    CAVERConfig,
    EviConPolicy,
    ExpectileValueBaseline,
    GeoRanker,
    LARCActor,
    LARCConfig,
    OnlineConfig,
    PrefixCacheStore,
    anls_score,
    apply_evidence_guard,
    apply_normfix,
    build_geo_features_40d,
    build_larc_state_31d,
    build_preread_features_48d,
    build_teacher_targets,
    build_visual_rag_prompt,
    compute_aurc,
    compute_calibration_metrics,
    compute_first_read_feedback,
    compute_policy_q_values,
    compute_prefix_cache_key,
    compute_proxy_utility,
    compute_query_priority_weight,
    compute_recoverability_oracle,
    compute_slot_support,
    document_bootstrap_ci,
    document_sign_flip_test,
    evaluate_dataset,
    extract_answer,
    extract_query_cues,
    fit_calibrated_larc_oof,
    fit_larc_controller,
    fit_per_depth_temperatures,
    fit_ranker,
    holm_step_down,
    make_checkpoints,
    margin_gated_order,
    normfix_stats,
    orthogonal_alignment,
    paired_comparison,
    preread_risk_gated_order,
    refine_unread_suffix,
    run_rule_jump,
    run_rule_seq,
    score_ai2d,
    score_answer,
    score_chartqa,
    score_ranker_ensemble,
    simulate_kv_miss_visual_tokens,
)
from evicon.cache import canonical_json, sha256_text
from evicon.caver import normalize_domain_weights


def _synthetic_descriptors(k: int) -> list[dict[str, float]]:
    return [
        {
            "img_width": 800.0 + 50.0 * i,
            "img_height": 1000.0 + 20.0 * i,
            "est_visual_tokens": 500.0 + 30.0 * i,
            "aspect_ratio": (800.0 + 50.0 * i) / (1000.0 + 20.0 * i),
            "grayscale_mean": 0.5 + 0.02 * i,
            "grayscale_std": 0.2 + 0.01 * i,
            "grayscale_entropy": 4.0 + 0.1 * i,
            "edge_density": 0.1 + 0.01 * i,
        }
        for i in range(k)
    ]


class TestEviConCore(unittest.TestCase):
    def test_parameter_counts_match_paper(self) -> None:
        ranker = GeoRanker(input_dim=40, hidden_dim=32)
        actor = LARCActor(input_dim=31, hidden_dim=32, num_actions=3)
        baseline = ExpectileValueBaseline(input_dim=31, hidden_dim=32)
        n_ranker = sum(p.numel() for p in ranker.parameters())
        n_actor = sum(p.numel() for p in actor.parameters())
        n_base = sum(p.numel() for p in baseline.parameters())
        self.assertEqual(n_ranker, 1345)
        self.assertEqual(n_actor, 1123)
        self.assertEqual(n_base, 1057)
        self.assertEqual(n_ranker + n_actor, 2468)
        self.assertEqual(5 * n_ranker + n_actor, 7848)

    def test_geo_features_and_gram_equivalence_across_k(self) -> None:
        self.assertEqual(len(BASE_FEATURE_NAMES_29D), 29)
        self.assertEqual(len(GEO_FEATURE_NAMES_40D), 40)
        rng = np.random.default_rng(7)
        q_cues = extract_query_cues("What was the 2023 revenue in billion?")
        for k in (3, 5, 10, 20):
            vecs = rng.normal(size=(k + 1, 64))
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
            q, pages = vecs[0], vecs[1:]
            sim = pages @ q
            aff = np.clip(pages @ pages.T, -1.0, 1.0)
            np.fill_diagonal(aff, 1.0)

            residual = pages[:, None, :] - aff[..., None] * pages[None, :, :]
            norm = np.linalg.norm(residual, axis=-1)
            direct_orth = np.divide(residual @ q, norm, out=np.zeros_like(aff), where=norm > 1e-12)
            gram_orth, gram_norm = orthogonal_alignment(sim, aff)
            np.testing.assert_allclose(gram_orth, direct_orth, atol=1e-6)
            np.testing.assert_allclose(gram_norm, norm, atol=1e-6)

            feats, nov, orth = build_geo_features_40d(sim, aff, _synthetic_descriptors(k), q_cues)
            self.assertEqual(feats.shape, (k, 40))
            self.assertEqual(nov.shape, (k, k))
            self.assertEqual(orth.shape, (k, k))
            self.assertTrue(np.isfinite(feats).all())
            np.testing.assert_allclose(feats[:, 34], direct_orth[:, int(np.argmax(sim))], atol=1e-5)

        # Identical pages should stay finite.
        feats_deg, _, _ = build_geo_features_40d(np.ones(5), np.ones((5, 5)), _synthetic_descriptors(5), q_cues)
        self.assertTrue(np.isfinite(feats_deg).all())

    def test_larc_state_31d_and_capping(self) -> None:
        data_row = {
            "qid": "q1",
            "query": "Is revenue higher in 2023?",
            "retrieval": [{"score": 0.9}, {"score": 0.7}, {"score": 0.5}, {"score": 0.3}],
        }
        p1 = {"pred": "<evidence>\n[1]: Revenue rose.\n</evidence>\n<answer>yes</answer>"}
        p2 = {"pred": "<evidence>\n[1]: Revenue rose.\n[2]: no relevant information\n</evidence>\n<answer>yes</answer>"}
        v1, names1, sup1 = build_larc_state_31d(data_row, p1, depth=1, pool_size=20)
        v2, names2, _ = build_larc_state_31d(data_row, p2, depth=7, pool_size=20, previous_pred=p1)
        self.assertEqual(len(v1), 31)
        self.assertEqual(names1, names2)
        self.assertTrue(sup1["valid_answer"])
        self.assertEqual(v1[names1.index("state_stage_depth")], 1.0)
        self.assertEqual(v1[names1.index("state_remaining_steps")], 2.0)
        self.assertEqual(v2[names2.index("state_stage_depth")], 2.0)
        self.assertEqual(v2[names2.index("state_remaining_steps")], 2.0)
        self.assertEqual(v2[names2.index("state_answer_agree_previous")], 1.0)
        self.assertEqual(v2[names2.index("state_delta_no_relevant")], 1.0)

    def test_normfix_prevents_tiny_std_explosion(self) -> None:
        xs = np.zeros((20, 3), dtype=np.float32)
        xs[0, 0] = 0.001  # std < 1e-3 -> 1.0
        xs[:, 1] = np.linspace(0.0, 0.04, 20)  # std < 0.05 -> 0.05
        xs[:, 2] = np.linspace(0.0, 1.0, 20)
        mu, guarded, _ = normfix_stats(xs, use_normfix=True)
        _, raw, _ = normfix_stats(xs, use_normfix=False)
        z_guard = apply_normfix([[1.0, 1.0, 1.0]], mu, guarded)
        z_raw = apply_normfix([[1.0, 1.0, 1.0]], mu, raw)
        self.assertLess(float(z_guard[0, 0].abs()), float(z_raw[0, 0].abs()))
        self.assertLessEqual(float(z_guard[0, 1].abs()), 20.5)

    def test_caver_equations_and_teachers(self) -> None:
        cfg = CAVERConfig()
        sup = compute_slot_support(0.8, True, True, 1.0, 0.0, cfg)
        self.assertAlmostEqual(sup, 1.0 + 0.45 + 0.04, places=6)
        u_rep = compute_proxy_utility(
            is_sufficient=True, slot_idx=1, support=sup, ev_neg=0.0,
            c1=False, c_full=True, c_anchor=False, xi_uncertain=True, cfg=cfg,
        )
        self.assertGreater(u_rep, sup)
        self.assertEqual(compute_query_priority_weight(is_sufficient=False, c1=False, c_full=False, c_anchor=False), 0.0)
        self.assertEqual(compute_query_priority_weight(is_sufficient=True, c1=True, c_full=False, c_anchor=True), 2.0)
        self.assertEqual(compute_query_priority_weight(is_sufficient=True, c1=False, c_full=True, c_anchor=True), 3.0)
        self.assertEqual(compute_query_priority_weight(is_sufficient=True, c1=True, c_full=True, c_anchor=True), 0.5)
        self.assertEqual(compute_query_priority_weight(is_sufficient=True, c1=False, c_full=False, c_anchor=False), 0.25)

        examples = [
            {
                "is_sufficient": True,
                "retrieval_scores": [1.0, 0.9, 0.8],
                "is_gold": [False, True, False],
                "support_mask": [True, True, True],
                "full_output_text": "<evidence>\n[2]: answer here\n</evidence>",
                "factual_matches": [False, True, True],
            },
            {
                "is_sufficient": False,
                "retrieval_scores": [1.0, 0.9, 0.8],
                "is_gold": [False, False, False],
                "support_mask": [True, True, True],
                "full_output_text": "<evidence>\n[1]: no relevant information\n</evidence>",
                "factual_matches": [False, False, False],
            },
        ]
        anchors = [
            {"source": "topk", "anchor_correct_factual": True, "step1_probs": {"ANSWER": 0.2, "EXPAND": 0.7, "ABSTAIN": 0.1}},
            {"source": "abstain", "anchor_correct_factual": False, "step1_probs": {"ANSWER": 0.1, "EXPAND": 0.2, "ABSTAIN": 0.7}},
        ]
        teachers = build_teacher_targets(examples, anchors, cfg=cfg)
        self.assertEqual(set(teachers), {"PSA", "Recov", "Mix"})
        self.assertTrue(bool(teachers["PSA"][2].all()))
        self.assertEqual(teachers["Recov"][2].tolist(), [True, False])

    def test_macro_balanced_weights_exact_one_third(self) -> None:
        raw = torch.ones(100, dtype=torch.float64)
        doms = ["InfoVQA"] * 60 + ["MP-DocVQA"] * 10 + ["SlideVQA"] * 30
        w_macro = normalize_domain_weights(raw, doms, mode="macro")
        w_pool = normalize_domain_weights(raw, doms, mode="pooled")
        self.assertAlmostEqual(float(w_macro.sum()), 1.0, places=9)
        for dom in ("InfoVQA", "MP-DocVQA", "SlideVQA"):
            mask = torch.tensor([d == dom for d in doms])
            self.assertAlmostEqual(float(w_macro[mask].sum()), 1.0 / 3.0, places=9)
        self.assertAlmostEqual(float(w_pool[:60].sum()), 0.60, places=9)

    def test_bellman_oracle_calibration_and_guard(self) -> None:
        q_pol = compute_policy_q_values([1.0, 1.0, 0.0], is_sufficient=True)
        _, opt_rec = compute_recoverability_oracle([1, 0, 0])
        self.assertEqual(q_pol[0]["ANSWER"], 1.0)
        self.assertEqual(q_pol[0]["ABSTAIN"], -1.0)
        self.assertEqual(opt_rec[0], ("ANSWER",))
        self.assertEqual(opt_rec[1], ("ABSTAIN",))

        rng = np.random.default_rng(42)
        logits = rng.normal(scale=4.0, size=(60, 3))
        targets = np.eye(3)[rng.integers(0, 3, size=60)]
        temps = fit_per_depth_temperatures(logits, targets, np.ones(60), np.array([1] * 30 + [2] * 30))
        self.assertTrue(0.02 <= temps["1"] <= 500.0)
        self.assertTrue(0.02 <= temps["2"] <= 500.0)

        act_block, info = apply_evidence_guard(
            {"ANSWER": 0.44, "EXPAND": 0.08, "ABSTAIN": 0.48},
            {"valid_answer": True, "weak_evidence": False, "explicit_insufficient": False, "relevant_lines": 1, "no_relevant_lines": 0},
            abstain_margin=0.05,
        )
        self.assertEqual(act_block, "ANSWER")
        self.assertIsNotNone(info)

        act_ok, info_ok = apply_evidence_guard(
            {"ANSWER": 0.1, "EXPAND": 0.2, "ABSTAIN": 0.7},
            {"valid_answer": False, "weak_evidence": True, "explicit_insufficient": True, "relevant_lines": 0, "no_relevant_lines": 1},
            abstain_margin=0.05,
        )
        self.assertEqual(act_ok, "ABSTAIN")
        self.assertIsNone(info_ok)

    def test_online_feedback_and_suffix_refinement(self) -> None:
        fb = compute_first_read_feedback(
            {"pred": "<answer>insufficient to answer</answer>"},
            {"ANSWER": 0.1, "EXPAND": 0.6, "ABSTAIN": 0.3},
            logit_margin=0.4,
            completion_tokens=16,
        )
        self.assertGreater(fb, 0.0)
        self.assertLessEqual(fb, 1.0)
        novelty = np.array([[0.0, 0.1, 0.9], [0.1, 0.0, 0.8], [0.9, 0.8, 0.0]])
        orth = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 0.4], [0.5, 0.4, 0.0]])
        refined = refine_unread_suffix(
            (0, 1, 2), np.array([0.5, 0.1, 0.1]), novelty, orth, fb, OnlineConfig(alpha1=0.25, beta=0.75, alpha2=0.25, delta_suf=0.05)
        )
        self.assertEqual(refined, (0, 2, 1))

        order20 = list(range(20))
        rng = np.random.default_rng(11)
        nov20 = rng.uniform(0, 1, size=(20, 20))
        orth20 = rng.uniform(-0.5, 0.5, size=(20, 20))
        ref20 = refine_unread_suffix(order20, rng.normal(size=20), nov20, orth20, 0.5, OnlineConfig(0.2, 0.5, 0.1, 0.05))
        self.assertEqual(ref20[0], 0)
        self.assertEqual(sorted(ref20), list(range(20)))

    def test_algorithm1_checkpoints_rules_and_kv_miss(self) -> None:
        self.assertEqual(make_checkpoints(20, "sparse"), (1, 2, 4, 8, 20))
        self.assertEqual(make_checkpoints(3, "plus_one"), (1, 2, 3))
        self.assertEqual(make_checkpoints(5, "one_shot"), (5,))

        def _fake_fn(qid: str, idx: tuple[int, ...]) -> dict[str, object]:
            del qid
            if len(idx) == 1:
                return {"raw_output": "<evidence>\n[1]: no relevant information\n</evidence>\n<answer>insufficient to answer</answer>", "visual_tokens": 100, "completion_tokens": 12}
            return {"raw_output": "<evidence>\n[2]: 35.8%\n</evidence>\n<answer>35.8%</answer>", "visual_tokens": 100 * len(idx), "completion_tokens": 8}

        reader = CallableReader(_fake_fn)
        data_row = {"qid": "q1", "query": "What percentage?", "image": ["a.png", "b.png", "c.png"], "retrieval": [{"score": 1.0}, {"score": 0.9}, {"score": 0.8}]}
        r_seq = run_rule_seq("q1", data_row, (0, 1, 2), reader)
        r_jmp = run_rule_jump("q1", data_row, (0, 1, 2), reader)
        self.assertEqual(r_seq.depth, 2)
        self.assertEqual(r_jmp.depth, 3)

        miss = simulate_kv_miss_visual_tokens(
            [
                ([1, 2, 3, 4] * 10, [(4, 20)]),
                ([1, 2, 3, 4] * 10 + [9, 9] * 8, [(4, 20), (40, 52)]),
            ],
            block_size=16,
        )
        # Second call hits first 32 tokens and misses 40..52 (12 visual tokens).
        self.assertEqual(miss, 16 + 12)

        # K=1 bypass.
        rng = np.random.default_rng(1)
        x_train = rng.normal(size=(8, 3, 40)).astype(np.float32)
        u_train = rng.normal(size=(8, 3)).astype(np.float32)
        r_model, r_pay = fit_ranker(x_train, u_train, np.ones(8, dtype=np.float32), np.ones(8, dtype=bool), cfg=CAVERConfig(epochs=5))
        l_ex = [
            {
                "qid": f"t{i}",
                "domain": "InfoVQA",
                "doc_id": f"d{i}",
                "is_sufficient": i % 2 == 0,
                "state_features": [rng.normal(size=31).tolist(), rng.normal(size=31).tolist()],
                "factual_matches": [i % 2 == 0, True, True],
            }
            for i in range(6)
        ]
        l_pay = fit_larc_controller(l_ex, cfg=LARCConfig(actor_epochs=5, value_epochs=5))
        pol = EviConPolicy(
            rankers=[(r_model, r_pay["mean"], r_pay["std"])],
            controller=CalibratedLARC(l_pay),
            mode="online",
        )
        single = pol.run(
            qid="q_single",
            data_row={"qid": "q_single", "query": "What?", "image": ["only.png"], "retrieval": [{"score": 1.0}]},
            similarity=np.array([1.0]),
            affinity=np.array([[1.0]]),
            page_descriptors=_synthetic_descriptors(1),
            query_cues=extract_query_cues("What?"),
            reader=reader,
        )
        self.assertEqual(single.source, "native_single")
        self.assertEqual(single.logical_calls, 1)

        # 48-D pre-reading helpers.
        f48, names48 = build_preread_features_48d(
            data_row, _synthetic_descriptors(3),
            {"pred": "<answer>insufficient to answer</answer>"},
            {"pred": "<evidence>\n[2]: found 35.8%\n</evidence>\n<answer>35.8%</answer>"},
            {"source": "topk", "step1_probs": {"ANSWER": 0.2, "EXPAND": 0.7, "ABSTAIN": 0.1}},
        )
        self.assertEqual(f48.shape, (3, 48))
        self.assertEqual(len(names48), 48)
        self.assertEqual(
            preread_risk_gated_order(
                data_row, [0.1, 0.9, 0.2],
                {"pred": "<answer>insufficient to answer</answer>"},
                {"pred": "<evidence>\n[2]: found\n</evidence>\n<answer>35.8%</answer>"},
                {"source": "topk"},
            ),
            (1, 2, 0),
        )

    def test_evaluation_metrics_and_stats(self) -> None:
        acc, em, f1 = score_answer("The answer is 42", ["42"])
        self.assertEqual((acc, em), (1.0, 0.0))
        self.assertAlmostEqual(f1, 0.5, places=6)
        self.assertAlmostEqual(anls_score("hello world", ["hello world"]), 1.0)
        self.assertEqual(anls_score("completely wrong", ["hello world"]), 0.0)
        self.assertTrue(score_chartqa({"pred": "<answer>102</answer>", "execution_status": "success"}, ["100"]))
        self.assertFalse(score_chartqa({"pred": "<answer>120</answer>", "execution_status": "success"}, ["100"]))
        self.assertTrue(score_ai2d({"pred": "<answer>B</answer>", "execution_status": "success"}, "1", ["cat", "dog", "bird"]))

        ev = evaluate_dataset(
            [{"qid": "1", "pred": "<answer>42</answer>", "risk_score": 0.1},
             {"qid": "2", "pred": "<answer>insufficient to answer</answer>", "risk_score": 0.9}],
            [{"qid": "1", "answer": ["42"], "is_sufficient": True},
             {"qid": "2", "answer": ["foo"], "is_sufficient": False}],
            "InfoVQA",
        )
        self.assertAlmostEqual(ev["factual"]["acc"], 0.5)
        self.assertAlmostEqual(ev["refusal_credited"]["acc"], 1.0)
        self.assertEqual(ev["aurc"], compute_aurc([0.1, 0.9], [0.0, 1.0]))

        cal = compute_calibration_metrics(
            [
                {"probs": {"ANSWER": 0.8, "EXPAND": 0.1, "ABSTAIN": 0.1}, "action": "ANSWER", "oracle": ("ANSWER",)},
                {"probs": {"ANSWER": 0.2, "EXPAND": 0.7, "ABSTAIN": 0.1}, "action": "EXPAND", "oracle": ("ANSWER",)},
            ]
        )
        self.assertAlmostEqual(cal["ece"], 0.45)

        adj = holm_step_down({"a": 0.02, "b": 0.03, "c": 0.5})
        self.assertAlmostEqual(adj["a"], 0.06)
        self.assertAlmostEqual(adj["b"], 0.06)
        self.assertAlmostEqual(adj["c"], 0.5)

        ci = document_bootstrap_ci([(np.array([1.0, 0.0, 1.0]), np.array([1.0, 1.0, 1.0]))], num_draws=500)
        self.assertLessEqual(ci[0], ci[1])
        sf = document_sign_flip_test([(np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0, 1.0]))], num_draws=100)
        self.assertEqual(sf["mode"], "exact")

        rows_a = [{"seed": 17, "domain": "InfoVQA", "qid": f"q{i}", "doc_id": f"d{i//2}", "y": 1.0} for i in range(6)]
        rows_b = [{"seed": 17, "domain": "InfoVQA", "qid": f"q{i}", "doc_id": f"d{i//2}", "y": 0.0} for i in range(6)]
        comp = paired_comparison(rows_a, rows_b, metric_fn=lambda r: r["y"], domains=["InfoVQA"], seeds=[17], bootstrap_draws=200, sign_flip_draws=200)
        self.assertAlmostEqual(comp["effect_mean_pp"], 100.0)

    def test_cli_end_to_end_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg_path = tmp / "smoke.yaml"
            cfg_path.write_text(
                "\n".join(
                    [
                        "seeds: [17, 29]",
                        "reader_seed: 42",
                        "control: {expand_cost: 0.02, abstain_margin: 0.05, abstain_guard: true}",
                        "caver: {epochs: 5, lr: 0.01, hidden_dim: 32, dropout: 0.05, weight_decay_grid: [0.01], delta_grid: [0.0, 0.1]}",
                        "larc: {actor_epochs: 5, value_epochs: 5, lr: 0.01, weight_decay: 0.001, hidden_dim: 32, dropout: 0.05, oof_folds: 2, abstain_margin: 0.05, abstain_guard: true}",
                        "online: {alpha1_grid: [0.0], beta_grid: [0.0, 0.25], alpha2_grid: [0.0], delta_suf_grid: [0.0]}",
                        "reader: {model_name: EVisRAG-7B, backend: vllm, dtype: bfloat16, temperature: 0.0, repetition_penalty: 1.05, max_tokens: 1024, max_model_len: 12288, min_pixels: 3136, max_pixels_k10: 2408448, enable_prefix_caching: true, seed: 42}",
                        "stats: {bootstrap_draws: 100, sign_flip_draws: 100}",
                    ]
                ),
                encoding="utf-8",
            )
            cache_db = tmp / "cache.sqlite"
            store = PrefixCacheStore(cache_db)
            pre_h = sha256_text(canonical_json({"min_pixels": 3136, "max_pixels": 2408448}))
            dec_h = sha256_text(
                canonical_json(
                    {
                        "backend": "vllm",
                        "dtype": "bfloat16",
                        "temperature": 0.0,
                        "repetition_penalty": 1.05,
                        "max_tokens": 1024,
                        "max_model_len": 12288,
                        "enable_prefix_caching": True,
                        "seed": 42,
                    }
                )
            )
            jsonl_path = tmp / "data.jsonl"
            rng = np.random.default_rng(123)
            records = []
            cache_rows = []
            domains = ("InfoVQA", "MP-DocVQA", "SlideVQA")
            for dom in domains:
                for split in ("train", "val", "test"):
                    for i in range(4):
                        qid = f"{dom}_{split}_{i}"
                        query = f"What value is shown in {qid}?"
                        pages = []
                        hashes = []
                        for p_i in range(3):
                            h = sha256_text(f"{qid}_p{p_i}")
                            hashes.append(h)
                            pages.append(
                                {
                                    "path": f"{qid}_p{p_i}.png",
                                    "sha256": h,
                                    "score": 1.0 - 0.1 * p_i,
                                    "is_gold": p_i == 1,
                                    "support_mask": dom != "SlideVQA",
                                    "descriptors": _synthetic_descriptors(3)[p_i],
                                }
                            )
                        vecs = rng.normal(size=(4, 16))
                        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
                        sim = (vecs[1:] @ vecs[0]).tolist()
                        aff = np.clip(vecs[1:] @ vecs[1:].T, -1.0, 1.0)
                        np.fill_diagonal(aff, 1.0)
                        rec = {
                            "qid": qid,
                            "domain": dom,
                            "doc_id": f"{dom}_{split}_doc{i // 2}",
                            "split": split,
                            "query": query,
                            "answer": ["42"],
                            "is_sufficient": i != 3,
                            "pages": pages,
                            "similarity": sim,
                            "affinity": aff.tolist(),
                        }
                        records.append(rec)
                        prompt_h = sha256_text(build_visual_rag_prompt(query))
                        q_h = sha256_text(query)
                        # Populate 3-page prefixes for replay.
                        from itertools import permutations

                        for order in permutations((0, 1, 2)):
                            for d in (1, 2, 3):
                                ph = [hashes[idx] for idx in order[:d]]
                                key = compute_prefix_cache_key(
                                    model_id="EVisRAG-7B",
                                    prompt_sha256=prompt_h,
                                    question_hash=q_h,
                                    ordered_page_hashes=ph,
                                    preprocess_hash=pre_h,
                                    decode_hash=dec_h,
                                    seed=42,
                                )
                                ans = "42" if (1 in order[:d] and i != 3) else "insufficient to answer"
                                ev_line = f"[1]: {'value 42' if ans == '42' else 'no relevant information'}"
                                cache_rows.append(
                                    {
                                        "cache_key": key,
                                        "model_id": "EVisRAG-7B",
                                        "prompt_sha256": prompt_h,
                                        "question_hash": q_h,
                                        "ordered_page_hashes": ph,
                                        "preprocess_hash": pre_h,
                                        "decode_hash": dec_h,
                                        "seed": 42,
                                        "raw_output": f"<evidence>\n{ev_line}\n</evidence>\n<answer>{ans}</answer>",
                                        "visual_tokens": 200 * d,
                                        "prompt_tokens": 300 * d,
                                        "completion_tokens": 10,
                                        "batch_size": 1,
                                        "generation_wall_ms": 50.0 * d,
                                        "finish_reason": "stop",
                                        "status": "success",
                                    }
                                )
            store.put_many(cache_rows)
            jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

            env_cmd = [sys.executable, "-B"]
            subprocess.run(
                env_cmd + [str(ROOT / "scripts/train_lodo.py"), "--dataset-jsonl", str(jsonl_path), "--cache-db", str(cache_db), "--config", str(cfg_path), "--output-dir", str(tmp / "lodo")],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                env_cmd + [str(ROOT / "scripts/train_multidomain.py"), "--dataset-jsonl", str(jsonl_path), "--cache-db", str(cache_db), "--config", str(cfg_path), "--output-dir", str(tmp / "md"), "--regime", "all"],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                env_cmd + [str(ROOT / "scripts/evaluate_evicon.py"), "--dataset-jsonl", str(jsonl_path), "--cache-db", str(cache_db), "--bundle-pt", str(tmp / "lodo/lodo_bundle.pt"), "--config", str(cfg_path), "--output-json", str(tmp / "eval.json")],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                env_cmd + [str(ROOT / "scripts/run_horizon_scaling.py"), "--dataset-jsonl", str(jsonl_path), "--cache-db", str(cache_db), "--bundle-pt", str(tmp / "lodo/lodo_bundle.pt"), "--config", str(cfg_path), "--budgets", "3", "--schedules", "plus_one", "sparse", "one_shot", "--output-json", str(tmp / "horizon.json"), "--fold", "SlideVQA"],
                check=True,
                capture_output=True,
                text=True,
            )
            ev_data = json.loads((tmp / "eval.json").read_text(encoding="utf-8"))
            self.assertEqual(ev_data["count"], 12)
            self.assertIn("EviCon (Static)", ev_data["metrics"])
            self.assertIn("EviCon (Online)", ev_data["metrics"])


if __name__ == "__main__":
    unittest.main()
