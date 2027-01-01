"""Unit & integration tests for Phase 4 (`search/`):
  1. Bayesian particle importance weights (Pointer Belief, ChoiceFactor cold-start limit,
     significant action likelihood, OpponentRationalityTracker, edge stability).
  2. Unified Checkpoint loading contract (`load_models_from_checkpoint` & `load_agent_from_checkpoint`).
  3. Four-tier Anytime scheduling (L0 / L1 + ArgmaxVal* / L2 / L3 + dynamic upgrade) and
     zero-Transformer-inside-tree invariant.
  4. Hard timeout redline stress test (`hard_timeout_s=0.25`) on `doudizhu_54` & `mahjong_136`.
  5. Information-set node merging by `(infoset_key, seat)` + `action_signatures` (no peeking).
  6. End-to-end duplicate-deal `EvalArena` on 3 diverse canonical games + 2 unseen `eval_holdout`
     Fuzzer rules (`ISMCTSAgent` vs `RandomLegalAgent`).
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from fuzzer.pool import CanonicalRuleLibrary
from fuzzer.vm_bridge import FUSED_FLAG_ALL, VectorizedUniGameEnv
from model import UniCardLMOutput, build_fast_leaf_head, build_unicard_lm
from search import (
    AnytimeISMCTSSearcher,
    ArenaConfig,
    EvalArena,
    ISMCTSAgent,
    InfoSetNode,
    OpponentRationalityTracker,
    PolicyOnlyAgent,
    RandomLegalAgent,
    SearchBudgetConfig,
    compute_world_importance_weights,
    load_agent_from_checkpoint,
    load_models_from_checkpoint,
)


def _find_state_with_legal_condition(
    rule,
    predicate,
    *,
    seed: int = 42,
    max_steps: int = 300,
):
    """Advances a deterministic single-slot VM until `predicate(num_legal, views)` is True."""
    env = VectorizedUniGameEnv(
        rule,
        batch_size=1,
        seed=seed,
        max_seq_len=1024,
        max_actions=256,
    )
    env.encode_all(flags=FUSED_FLAG_ALL)
    views = env.torch_views()
    rng = np.random.default_rng(seed)
    for _ in range(max_steps):
        nl = int(views["num_legal"].view(torch.int16).to(torch.long)[0].item())
        if predicate(nl, views):
            return env, views
        mask = views["legal_mask"][0].numpy()
        legal = np.flatnonzero(mask > 0)
        act = int(legal[rng.integers(0, len(legal))]) if legal.size > 0 else 0
        env.step_and_encode([act], auto_reset=True, flags=FUSED_FLAG_ALL)
    return env, views


class TestBayesianWeights(unittest.TestCase):
    def test_cold_start_degenerates_to_inverse_choice_factor(self) -> None:
        cfs = np.array([2.0, 4.0, 8.0, 16.0], dtype=np.float64)
        # Mode A: eps_override=1.0 with arbitrary fast_action_probs
        res_eps1 = compute_world_importance_weights(
            4,
            choice_factors=cfs,
            fast_action_probs=np.array([0.9, 0.1, 0.5, 0.2]),
            eps_override=1.0,
        )
        expected = (1.0 / cfs) / np.sum(1.0 / cfs)
        np.testing.assert_allclose(res_eps1.weights, expected, atol=1e-9)
        self.assertTrue(1.0 <= res_eps1.ess <= 4.0)
        self.assertGreater(res_eps1.entropy, 0.0)

        # Mode B: omitting fast_action_probs also degenerates cleanly to 1 / ChoiceFactor
        res_no_pi = compute_world_importance_weights(4, choice_factors=cfs)
        np.testing.assert_allclose(res_no_pi.weights, expected, atol=1e-9)

    def test_significant_action_likelihood_downweights_implausible_worlds(self) -> None:
        tracker = OpponentRationalityTracker(default_eps=0.08)
        history = [
            {
                "seat": 1,
                "pi_fast": [0.85, 0.40, 0.01, 0.001],
                "choice_factor": [10.0, 10.0, 10.0, 10.0],
            },
            {
                "seat": 2,
                "pi_fast": [0.70, 0.50, 0.02, 0.001],
                "choice_factor": [6.0, 6.0, 6.0, 6.0],
            },
        ]
        res = compute_world_importance_weights(
            4,
            action_history=history,
            rationality_tracker=tracker,
        )
        self.assertAlmostEqual(float(res.weights.sum()), 1.0, places=9)
        self.assertGreater(res.weights[0], res.weights[1])
        self.assertGreater(res.weights[1], res.weights[2])
        self.assertGreater(res.weights[2], res.weights[3])
        self.assertGreater(res.weights[0] / res.weights[3], 50.0)

    def test_pointer_belief_matching_and_graceful_fallback(self) -> None:
        # 2 active containers (0, 1), 2 active card types (0, 1)
        belief = np.zeros((13, 128), dtype=np.float64)
        belief[0, 0] = 3.8
        belief[1, 0] = 0.2
        belief[0, 1] = 0.2
        belief[1, 1] = 3.8

        worlds = np.zeros((3, 13, 128), dtype=np.float64)
        # World 0 matches belief closely
        worlds[0, 0, 0] = 4.0
        worlds[0, 1, 1] = 4.0
        # World 1 is mixed
        worlds[1, 0, 0] = 2.0
        worlds[1, 1, 0] = 2.0
        worlds[1, 0, 1] = 2.0
        worlds[1, 1, 1] = 2.0
        # World 2 is inverted
        worlds[2, 1, 0] = 4.0
        worlds[2, 0, 1] = 4.0

        res = compute_world_importance_weights(3, belief_probs=belief, world_hidden_counts=worlds)
        self.assertGreater(res.weights[0], res.weights[1])
        self.assertGreater(res.weights[1], res.weights[2])

        # Graceful uniform fallback when belief or world counts are None / all zeros
        res_fallback = compute_world_importance_weights(
            3, belief_probs=np.zeros((13, 128)), world_hidden_counts=worlds
        )
        np.testing.assert_allclose(res_fallback.weights, np.full(3, 1.0 / 3.0), atol=1e-9)
        self.assertAlmostEqual(res_fallback.ess, 3.0, places=6)

    def test_rationality_tracker_online_updates_and_bounds(self) -> None:
        tracker = OpponentRationalityTracker(default_eps=0.08, min_eps=0.05, max_eps=0.35)
        self.assertAlmostEqual(tracker.get_eps(1), 0.08)

        # Surprising actions push eps upward toward 0.35
        e_high = tracker.get_eps(1)
        for _ in range(10):
            e_high = tracker.update(1, action_prob=0.001, choice_factor=20)
        self.assertGreater(e_high, 0.20)
        self.assertLessEqual(e_high, 0.35)

        # Expected actions pull eps downward toward 0.05
        e_low = tracker.get_eps(2)
        for _ in range(10):
            e_low = tracker.update(2, action_prob=0.95, choice_factor=20)
        self.assertLess(e_low, 0.08)
        self.assertGreaterEqual(e_low, 0.05)

    def test_numerical_stability_extreme_inputs(self) -> None:
        res = compute_world_importance_weights(
            5,
            action_history=[
                {
                    "seat": 0,
                    "pi_fast": [float("nan"), -5.0, 0.0, float("inf"), 0.0],
                    "choice_factor": [0.0, -1.0, float("nan"), 1e9, 1.0],
                    "eps": 0.0,
                }
            ],
        )
        self.assertTrue(np.all(np.isfinite(res.weights)))
        self.assertAlmostEqual(float(res.weights.sum()), 1.0, places=9)
        self.assertTrue(1.0 <= res.ess <= 5.0)


class TestCheckpointContract(unittest.TestCase):
    def test_preset_and_checkpoint_roundtrip(self) -> None:
        model0, fl0, meta0 = load_models_from_checkpoint(None, device="cpu", preset="tiny")
        self.assertEqual(meta0["source"], "preset")
        self.assertEqual(meta0["preset"], "tiny")

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "test_ckpt.pt"
            torch.save(
                {
                    "model_config": model0.config.to_dict(),
                    "fast_leaf_config": fl0.config.to_dict(),
                    "model_state_dict": model0.state_dict(),
                    "fast_leaf_state_dict": fl0.state_dict(),
                    "step": 123,
                },
                ckpt_path,
            )

            model1, fl1, meta1 = load_models_from_checkpoint(ckpt_path, device="cpu")
            self.assertEqual(meta1["source"], "checkpoint")
            self.assertEqual(meta1["step"], 123)

            for k, v in model0.state_dict().items():
                self.assertTrue(torch.equal(v, model1.state_dict()[k]))
            for k, v in fl0.state_dict().items():
                self.assertTrue(torch.equal(v, fl1.state_dict()[k]))

            # Convenience agent factory
            a_rand, _ = load_agent_from_checkpoint(None, agent_type="random", seed=7)
            a_pol, _ = load_agent_from_checkpoint(ckpt_path, agent_type="policy_only", device="cpu")
            a_mcts, _ = load_agent_from_checkpoint(ckpt_path, agent_type="ismcts", device="cpu")
            self.assertIsInstance(a_rand, RandomLegalAgent)
            self.assertIsInstance(a_pol, PolicyOnlyAgent)
            self.assertIsInstance(a_mcts, ISMCTSAgent)


class TestAnytimeISMCTS(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.canon = CanonicalRuleLibrary()
        cls.model = build_unicard_lm("tiny").eval()
        cls.fast_leaf = build_fast_leaf_head(cls.model).eval()

    def test_l0_forced_move_under_5ms(self) -> None:
        # Search across canonical games for a natural forced-move state (`num_legal == 1`)
        found_env = None
        found_views = None
        for gname in ("mahjong_136", "doudizhu_54", "texas_holdem_nlh_52", "guandan_108"):
            env, views = _find_state_with_legal_condition(
                self.canon.get(gname), lambda nl, _v: nl == 1, seed=101, max_steps=250
            )
            nl = int(views["num_legal"].view(torch.int16).to(torch.long)[0].item())
            if nl == 1:
                found_env, found_views = env, views
                break

        self.assertIsNotNone(found_env, "Expected to encounter a num_legal==1 forced state")
        searcher = AnytimeISMCTSSearcher(self.model, self.fast_leaf)
        act, diag = searcher.search(found_env, 0, found_views)
        self.assertEqual(diag.level, "L0")
        self.assertEqual(diag.simulations, 0)
        self.assertEqual(diag.num_worlds, 0)
        self.assertLess(diag.elapsed_s, 0.005)
        self.assertGreater(int(found_views["legal_mask"][0, act].item()), 0)

    def test_l1_argmax_val_star_and_l2_l3_tiers_and_zero_transformer_in_tree(self) -> None:
        rule = self.canon.get("doudizhu_54")
        env, views = _find_state_with_legal_condition(
            rule, lambda nl, _v: nl >= 4, seed=42, max_steps=50
        )
        legal = np.flatnonzero(views["legal_mask"][0].numpy() > 0)
        self.assertGreaterEqual(legal.size, 4)

        # ---- Test L1 + ArgmaxVal* prior-threshold protection ----
        # Wrap model to emit a sharp top1 prior (0.96) on legal[1], and a huge bogus Q on legal[3]
        # whose prior (0.01) is below `l1_argmax_val_star_threshold=0.05`.
        # ArgmaxVal* must reject legal[3] and pick legal[1].
        class _SharpPriorWrapper(torch.nn.Module):
            def __init__(self, base, target_legal):
                super().__init__()
                self.base = base
                self.target_legal = target_legal

            def infer_root(self, batch, **kwargs):
                out = self.base.infer_root(batch, **kwargs)
                k = out.top_indices.shape[1]
                a_cap = out.full_policy_probs.shape[1]
                top_idx = torch.zeros((1, k), dtype=torch.long)
                top_valid = torch.zeros((1, k), dtype=torch.bool)
                s2_probs = torch.zeros((1, k), dtype=torch.float32)
                s2_q = torch.zeros((1, k), dtype=torch.float32)
                full_p = torch.zeros((1, a_cap), dtype=torch.float32)

                priors = [0.02, 0.96, 0.01, 0.01]
                qs = [0.5, 0.8, 0.1, 999.0]  # legal[3] has hallucinatory Q=999 but prior 0.01 < 0.05
                for i in range(4):
                    a_i = int(self.target_legal[i])
                    top_idx[0, i] = a_i
                    top_valid[0, i] = True
                    s2_probs[0, i] = priors[i]
                    s2_q[0, i] = qs[i]
                    full_p[0, a_i] = priors[i]

                return UniCardLMOutput(
                    hidden=out.hidden,
                    z_root=out.z_root,
                    belief_probs=out.belief_probs,
                    value_logits=out.value_logits,
                    value_probs=out.value_probs,
                    seat_utilities=out.seat_utilities,
                    top_indices=top_idx,
                    top_valid_mask=top_valid,
                    stage2_logits=torch.log(s2_probs.clamp(min=1e-9)),
                    stage2_probs=s2_probs,
                    stage2_q_values=s2_q,
                    full_policy_probs=full_p,
                    legal_mask=out.legal_mask,
                )

        wrapped = _SharpPriorWrapper(self.model, legal)
        l1_searcher = AnytimeISMCTSSearcher(
            wrapped,
            self.fast_leaf,
            budget_config=SearchBudgetConfig(
                l1_prior_threshold=0.94,
                l1_argmax_val_star_threshold=0.05,
                high_stake_threshold=500.0,
            ),
        )
        act_l1, diag_l1 = l1_searcher.search(env, 0, views)
        self.assertEqual(diag_l1.level, "L1")
        self.assertEqual(diag_l1.simulations, 0)
        self.assertEqual(act_l1, int(legal[1]), "ArgmaxVal* must filter low-prior Q hallucinations")

        # ---- Test L2 + Zero Transformer inside tree ----
        call_counts = {"lm": 0, "leaf": 0}
        orig_infer = self.model.infer_root
        orig_leaf_ev = self.fast_leaf.expected_value

        def _counted_infer(*args, **kwargs):
            call_counts["lm"] += 1
            return orig_infer(*args, **kwargs)

        def _counted_leaf(*args, **kwargs):
            call_counts["leaf"] += 1
            return orig_leaf_ev(*args, **kwargs)

        self.model.infer_root = _counted_infer
        self.fast_leaf.expected_value = _counted_leaf
        try:
            l2_cfg = SearchBudgetConfig(
                w_l2=8,
                w_l3=16,
                l2_budget_s=0.08,
                l3_budget_s=0.08,  # equal to l2 so dynamic upgrade stays L2 for this check
                hard_timeout_s=0.5,
                l2_max_sims=128,
                high_stake_threshold=500.0,
                force_search=True,
            )
            l2_searcher = AnytimeISMCTSSearcher(self.model, self.fast_leaf, budget_config=l2_cfg)
            act_l2, diag_l2 = l2_searcher.search(env, 0, views, is_unseen_rule=False)
            self.assertEqual(diag_l2.level, "L2")
            self.assertEqual(diag_l2.num_worlds, 8)
            self.assertGreater(diag_l2.simulations, 0)
            self.assertGreater(diag_l2.num_infoset_nodes, 1)
            self.assertEqual(call_counts["lm"], 1, "UniCardLM must ONLY be called once at root!")
            self.assertGreater(call_counts["leaf"], 0, "FastLeafHead must evaluate leaves in tree!")
            self.assertGreater(int(views["legal_mask"][0, act_l2].item()), 0)

            # ---- Test L3 via unseen rule flag ----
            call_counts["lm"] = 0
            call_counts["leaf"] = 0
            l3_cfg = SearchBudgetConfig(
                w_l2=8,
                w_l3=16,
                l2_budget_s=0.06,
                l3_budget_s=0.12,
                hard_timeout_s=0.5,
                l2_max_sims=64,
                l3_max_sims=192,
                force_search=True,
            )
            l3_searcher = AnytimeISMCTSSearcher(self.model, self.fast_leaf, budget_config=l3_cfg)
            act_l3, diag_l3 = l3_searcher.search(env, 0, views, is_unseen_rule=True)
            self.assertEqual(diag_l3.level, "L3")
            self.assertEqual(diag_l3.num_worlds, 16)
            self.assertEqual(call_counts["lm"], 1)
            self.assertGreater(diag_l3.simulations, 0)
            self.assertGreater(int(views["legal_mask"][0, act_l3].item()), 0)

            # ---- Test L2 -> L3 dynamic upgrade when |Q1 - Q2| < l3_q_gap_threshold ----
            up_cfg = SearchBudgetConfig(
                w_l2=8,
                w_l3=16,
                l2_budget_s=0.04,
                l3_budget_s=0.12,
                hard_timeout_s=0.5,
                l2_max_sims=32,
                l3_max_sims=160,
                l3_q_gap_threshold=2.0,  # guarantee trigger on close Q values
                high_stake_threshold=500.0,
                force_search=True,
            )
            up_searcher = AnytimeISMCTSSearcher(self.model, self.fast_leaf, budget_config=up_cfg)
            act_up, diag_up = up_searcher.search(env, 0, views, is_unseen_rule=False)
            self.assertEqual(diag_up.level, "L3")
            self.assertTrue(diag_up.upgraded_to_l3)
            self.assertGreater(int(views["legal_mask"][0, act_up].item()), 0)
        finally:
            self.model.infer_root = orig_infer
            self.fast_leaf.expected_value = orig_leaf_ev

    def test_hard_timeout_redline_stress(self) -> None:
        hard_timeout = 0.25
        cfg = SearchBudgetConfig(
            w_l2=16,
            w_l3=32,
            l2_budget_s=hard_timeout,
            l3_budget_s=hard_timeout,
            hard_timeout_s=hard_timeout,
            l2_max_sims=50000,
            l3_max_sims=50000,
            force_search=True,
            seed=777,
        )
        searcher = AnytimeISMCTSSearcher(self.model, self.fast_leaf, budget_config=cfg)

        for gname in ("doudizhu_54", "mahjong_136"):
            env = VectorizedUniGameEnv(
                self.canon.get(gname),
                batch_size=1,
                seed=123,
                max_seq_len=1024,
                max_actions=256,
            )
            env.encode_all(flags=FUSED_FLAG_ALL)
            views = env.torch_views()

            for step_i in range(5):
                act, diag = searcher.search(env, 0, views)
                self.assertGreater(
                    int(views["legal_mask"][0, act].item()),
                    0,
                    msg=f"{gname} step {step_i} returned illegal action {act}",
                )
                # Strict wall-clock bound (allowing tiny OS/root-forward jitter margin)
                self.assertLessEqual(
                    diag.elapsed_s,
                    hard_timeout + 0.05,
                    msg=f"{gname} step {step_i} exceeded hard timeout: {diag.elapsed_s:.4f}s",
                )
                env.step_and_encode([act], auto_reset=True, flags=FUSED_FLAG_ALL)

    def test_infoset_merging_by_key_and_signature_no_peeking(self) -> None:
        # 1. Direct unit verification of InfoSetNode signature merging across shifted action indices
        node = InfoSetNode((99999, 0))
        rng = np.random.default_rng(0)
        # World A sees action_sig=1001 at slot 0, action_sig=1002 at slot 1
        idx_a, sig_a = node.select_puct([0, 1], [1001, 1002], c_puct=1.5, rng=rng)
        self.assertIn(sig_a, (1001, 1002))
        st_a = node.ensure_action(1001)
        st_a.visits += 10.0
        st_a.value_sum += 8.0  # Q = +0.8
        st_b = node.ensure_action(1002)
        st_b.visits += 10.0
        st_b.value_sum -= 5.0  # Q = -0.5

        # World B has action_sig=1001 moved to slot 7, action_sig=1002 at slot 2
        idx_b, sig_b = node.select_puct([2, 7], [1002, 1001], c_puct=0.2, rng=rng)
        self.assertEqual(sig_b, 1001)
        self.assertEqual(idx_b, 7, "Must select by action_signature, not raw slot index")

        # 2. Live VM verification: determinized worlds with distinct hidden hands share the exact
        # same root `(infoset_key, observer_seat)` and produce finite FastLeaf deltas.
        rule = self.canon.get("doudizhu_54")
        env, views = _find_state_with_legal_condition(
            rule, lambda nl, _v: nl >= 3, seed=55, max_steps=40
        )
        obs_seat = int(views["current_seat"][0].item())
        root_key = int(views["infoset_keys"].numpy()[0])
        root_ugst = env.save_slot(0)

        worlds = env.clone_determinize(0, 16, observer_seat=obs_seat, seed=999)
        worlds.encode_all(flags=FUSED_FLAG_ALL)
        w_views = worlds.torch_views()

        # All 16 worlds MUST share identical root infoset_key (zero opponent-card leakage)
        w_keys = set(int(x) for x in w_views["infoset_keys"].numpy().tolist())
        self.assertEqual(w_keys, {root_key})

        # Confirm determinized worlds actually have diverse hidden allocations
        bt = w_views["belief_targets"].numpy()
        unique_worlds = {bt[i].tobytes() for i in range(16)}
        self.assertGreater(len(unique_worlds), 1, "Determinized worlds should sample diverse hidden hands")

        # Confirm extract_leaf_deltas + FastLeafHead synergy
        deltas = worlds.extract_leaf_deltas(observer_seat=obs_seat, root_ugst_bytes_or_slot=root_ugst)
        self.assertEqual(tuple(deltas.shape), (16, 64))
        self.assertTrue(bool(torch.isfinite(deltas).all().item()))
        with torch.no_grad():
            ev = self.fast_leaf.expected_value(None, deltas)
        self.assertEqual(tuple(ev.shape), (16,))
        self.assertTrue(bool(torch.isfinite(ev).all().item()))


class TestEvalArenaEndToEnd(unittest.TestCase):
    def test_duplicate_deal_canonical_and_unseen_holdout_fuzzer(self) -> None:
        model, fast_leaf, _ = load_models_from_checkpoint(None, device="cpu", preset="tiny")
        budget = SearchBudgetConfig(
            w_l2=8,
            w_l3=12,
            l2_budget_s=0.05,
            l3_budget_s=0.08,
            hard_timeout_s=0.40,
            l2_max_sims=48,
            l3_max_sims=72,
            seed=2027,
        )
        hero = ISMCTSAgent(model, fast_leaf, budget_config=budget, name="ismcts_tiny")
        opp = RandomLegalAgent(seed=99, name="random")

        arena = EvalArena(
            config=ArenaConfig(
                episodes_per_rule=1,
                duplicate_deals=True,
                max_steps_per_episode=300,
                hard_timeout_s=0.40,
                enforce_hard_timeout=True,
                base_seed=20270101,
            )
        )
        report = arena.evaluate(
            hero,
            opp,
            canonical_games=["doudizhu_54", "mahjong_136", "texas_holdem_nlh_52"],
            holdout_fuzzer_count=2,
            holdout_seed=20270501,
        )

        ov = report["overall"]
        self.assertEqual(ov["num_rules"], 5)
        self.assertEqual(ov["illegal_decisions"], 0)
        self.assertEqual(ov["legal_action_rate"], 1.0)
        self.assertEqual(ov["zero_sum_failures"], 0)
        self.assertTrue(ov["hard_timeout_passed"])
        self.assertLessEqual(ov["latency_s"]["max"], 0.40)

        # Verify both canonical and unseen holdout sections exist and ran duplicate seats
        self.assertIsNotNone(report["canonical_games"])
        self.assertIsNotNone(report["holdout_fuzzer"])
        self.assertEqual(report["canonical_games"]["num_rules"], 3)
        self.assertEqual(report["holdout_fuzzer"]["num_rules"], 2)
        # Holdout unseen rules must engage L3 (or L0 when forced single legal action)
        hf_levels = report["holdout_fuzzer"]["level_counts"]
        self.assertGreater(hf_levels["L3"] + hf_levels["L0"], 0)
        self.assertEqual(hf_levels["L2"], 0, "Unseen holdout rules should bypass L2 into L3")


if __name__ == "__main__":
    unittest.main()
