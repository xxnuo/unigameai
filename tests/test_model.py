"""Comprehensive unit & VM-integration tests for `model/` (`UniCardLM` & `FastLeafHead`)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
VM_PY_DIR = REPO_ROOT / "vm" / "python"
VM_GAMES_DIR = REPO_ROOT / "vm" / "games"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(VM_PY_DIR) not in sys.path:
    sys.path.insert(0, str(VM_PY_DIR))

from model import (
    ACTION_TOKEN_STRIDE,
    BELIEF_NUM_CONTAINERS,
    FAST_LEAF_FEATURE_DIM,
    MAX_SEATS,
    MAX_TYPES,
    NUM_VALUE_BUCKETS,
    SYMLOG_51_CENTERS,
    VOCAB_SIZE,
    FastLeafConfig,
    FastLeafHead,
    KVCache,
    RotaryEmbedding,
    UniCardLM,
    UniCardLMConfig,
    UniCardLMOutput,
    UtilitySpec,
    build_fast_leaf_head,
    build_unicard_lm,
    compute_expected_seat_utilities,
    count_parameters,
    log_domain_sinkhorn,
    safe_to_long,
)
from unigame_vm import (
    FUSED_FLAG_ALL,
    CompiledGameRule,
    MultiRuleVectorizedEnv,
    UniGameLib,
    VectorizedUniGameEnv,
)


def _grad_norm(modules: list[nn.Module] | nn.Module) -> float:
    mods = [modules] if isinstance(modules, nn.Module) else modules
    sq = 0.0
    for m in mods:
        for p in m.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), "Non-finite gradient detected"
                sq += float(p.grad.detach().pow(2).sum().item())
    return math.sqrt(sq)


class TestModelPresetsAndConfig(unittest.TestCase):
    def test_all_presets_and_parameter_budgets(self) -> None:
        expected_ranges = {
            "tiny": (1_000_000, 1_500_000),
            "small": (5_000_000, 8_000_000),
            "base": (15_000_000, 30_000_000),
            "large": (25_000_000, 30_000_000),
        }
        for name, (lo, hi) in expected_ranges.items():
            cfg = UniCardLMConfig.from_preset(name)
            model = build_unicard_lm(cfg)
            n_lm = count_parameters(model)
            self.assertGreaterEqual(
                n_lm, lo, f"Preset {name} param count {n_lm:,} below {lo:,}"
            )
            self.assertLessEqual(
                n_lm, hi, f"Preset {name} param count {n_lm:,} above {hi:,}"
            )
            self.assertEqual(n_lm, model.num_parameters())

            leaf = build_fast_leaf_head(model)
            n_leaf = count_parameters(leaf)
            self.assertLess(
                n_leaf,
                400_000,
                f"FastLeafHead for preset {name} has {n_leaf:,} params >= 400,000",
            )

            # Config dict & YAML round-trip
            cfg_dict_rt = UniCardLMConfig.from_dict(cfg.to_dict())
            self.assertEqual(cfg_dict_rt, cfg)
            cfg_yaml_rt = UniCardLMConfig.from_yaml(cfg.to_yaml())
            self.assertEqual(cfg_yaml_rt, cfg)

            leaf_cfg = leaf.config
            self.assertEqual(FastLeafConfig.from_dict(leaf_cfg.to_dict()), leaf_cfg)
            self.assertEqual(FastLeafConfig.from_yaml(leaf_cfg.to_yaml()), leaf_cfg)

    def test_rope_dynamic_extension_beyond_4096(self) -> None:
        rope = RotaryEmbedding(head_dim=32, max_seq_len=64)
        cos, sin = rope.get_cos_sin(16, pos_offset=4100, device=torch.device("cpu"), dtype=torch.float32)
        self.assertEqual(cos.shape, (1, 1, 16, 32))
        self.assertEqual(sin.shape, (1, 1, 16, 32))
        self.assertTrue(torch.isfinite(cos).all() and torch.isfinite(sin).all())
        self.assertGreaterEqual(rope._cached_len, 4116)


class TestKVCacheEquivalence(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1234)
        self.model = build_unicard_lm("tiny")
        self.model.eval()

    @torch.no_grad()
    def test_uniform_prefix_suffix_kv_cache_equivalence(self) -> None:
        b, p_len, s_len = 3, 37, 29
        full_tokens = torch.randint(0, VOCAB_SIZE, (b, p_len + s_len), dtype=torch.uint16)

        full_h, _ = self.model.forward_backbone(full_tokens)

        # Two-step: prefix + suffix
        prefix_cache = self.model.encode_prefix_cache(full_tokens[:, :p_len])
        self.assertEqual(prefix_cache.seq_len, p_len)
        self.assertEqual(prefix_cache.batch_size, b)
        self.assertEqual(prefix_cache.num_layers, self.model.config.n_layers)

        suf_h, full_cache = self.model.forward_step_with_cache(
            full_tokens[:, p_len:], prefix_cache, return_cache=True
        )
        assert full_cache is not None
        self.assertEqual(full_cache.seq_len, p_len + s_len)

        diff = (full_h[:, p_len:, :] - suf_h).abs().max().item()
        self.assertLess(diff, 1e-4, f"KV-Cache split max abs diff {diff} >= 1e-4")

        # Multi-step: prefix + chunk1 + chunk2 + 1-token decode
        c1 = 15
        c2 = s_len - c1 - 1
        h1, cache1 = self.model.forward_step_with_cache(
            full_tokens[:, p_len : p_len + c1], prefix_cache.clone(), return_cache=True
        )
        assert cache1 is not None
        h2, cache2 = self.model.forward_step_with_cache(
            full_tokens[:, p_len + c1 : p_len + c1 + c2], cache1, return_cache=True
        )
        assert cache2 is not None
        h3, _ = self.model.forward_step_with_cache(
            full_tokens[:, -1:], cache2, return_cache=False
        )
        reconstructed = torch.cat([h1, h2, h3], dim=1)
        multi_diff = (full_h[:, p_len:, :] - reconstructed).abs().max().item()
        self.assertLess(multi_diff, 1e-4, f"Multi-step KV-Cache max abs diff {multi_diff} >= 1e-4")

    @torch.no_grad()
    def test_ragged_prefix_suffix_kv_cache_equivalence(self) -> None:
        prefix_lens = [18, 25, 31]
        suffix_lens = [12, 7, 19]
        b = len(prefix_lens)
        max_p = max(prefix_lens)
        max_s = max(suffix_lens)
        max_total = max(p + s for p, s in zip(prefix_lens, suffix_lens))

        full_tokens = torch.zeros((b, max_total), dtype=torch.uint16)
        prefix_tokens = torch.zeros((b, max_p), dtype=torch.uint16)
        suffix_tokens = torch.zeros((b, max_s), dtype=torch.uint16)
        for i, (pl, sl) in enumerate(zip(prefix_lens, suffix_lens)):
            seq = torch.randint(1, VOCAB_SIZE, (pl + sl,), dtype=torch.int64).to(torch.uint16)
            full_tokens[i, : pl + sl] = seq
            prefix_tokens[i, :pl] = seq[:pl]
            suffix_tokens[i, :sl] = seq[pl : pl + sl]

        total_lens = torch.tensor([p + s for p, s in zip(prefix_lens, suffix_lens)], dtype=torch.uint16)
        p_lens_t = torch.tensor(prefix_lens, dtype=torch.uint16)
        s_lens_t = torch.tensor(suffix_lens, dtype=torch.uint16)

        full_h, _ = self.model.forward_backbone(full_tokens, obs_lens=total_lens)
        p_cache = self.model.encode_prefix_cache(prefix_tokens, prefix_lens=p_lens_t)
        suf_h, _ = self.model.forward_backbone(suffix_tokens, obs_lens=s_lens_t, kv_cache=p_cache)

        max_err = 0.0
        for i, (pl, sl) in enumerate(zip(prefix_lens, suffix_lens)):
            err = (full_h[i, pl : pl + sl, :] - suf_h[i, :sl, :]).abs().max().item()
            max_err = max(max_err, err)
        self.assertLess(max_err, 1e-4, f"Ragged KV-Cache max abs diff {max_err} >= 1e-4")

    @torch.no_grad()
    def test_kv_cache_slice_and_expand_helpers(self) -> None:
        toks = torch.randint(0, VOCAB_SIZE, (2, 20), dtype=torch.long)
        cache = self.model.encode_prefix_cache(toks)
        sliced = cache.slice(0, 12)
        self.assertEqual(sliced.seq_len, 12)
        one = sliced.slice_batch(0)
        self.assertEqual(one.batch_size, 1)
        expanded = one.expand_batch(4)
        self.assertEqual(expanded.batch_size, 4)
        self.assertEqual(expanded.seq_len, 12)


class TestSinkhornStability(unittest.TestCase):
    def test_sinkhorn_edge_cases_and_extreme_logits(self) -> None:
        torch.manual_seed(7)
        b, m, c = 4, BELIEF_NUM_CONTAINERS, MAX_TYPES
        # Extreme raw logits (+/- 100) to stress-test softcap=2.0
        logits = (torch.randn(b, m, c) * 50.0).requires_grad_(True)

        row_caps = torch.zeros((b, m), dtype=torch.uint16)
        col_caps = torch.zeros((b, c), dtype=torch.uint8)

        # Sample 0: 216-card-like large hidden pool (4 containers x 54 cards = 216)
        row_caps[0, 1:5] = 54
        col_caps[0, :54] = 4

        # Sample 1: Completely empty unseen pool (all zeros)
        # row_caps[1] == 0, col_caps[1] == 0

        # Sample 2: Sparse single hidden container (1 container x 9 blind cards)
        row_caps[2, 11] = 9
        col_caps[2, :9] = 1

        # Sample 3: Asymmetric capacities (3 containers: 17, 17, 3 -> 37 cards)
        row_caps[3, 1] = 17
        row_caps[3, 2] = 17
        row_caps[3, 10] = 3
        col_caps[3, :37] = 1

        probs, log_probs, row_err, col_err = log_domain_sinkhorn(
            logits, row_caps, col_caps, num_iters=5, softcap=2.0
        )

        self.assertTrue(torch.isfinite(probs).all())
        self.assertTrue(torch.isfinite(log_probs).all())
        self.assertLess(row_err, 1e-2, f"Sinkhorn row_err {row_err} >= 1e-2")
        self.assertLess(col_err, 1e-2, f"Sinkhorn col_err {col_err} >= 1e-2")

        # Sample 1 (empty unseen pool) must be strictly 0
        self.assertEqual(float(probs[1].abs().max().item()), 0.0)
        # Zero-capacity rows & columns must be strictly 0
        self.assertEqual(float(probs[0, 0, :].abs().max().item()), 0.0)
        self.assertEqual(float(probs[0, :, 54:].abs().max().item()), 0.0)

        # Backward must be finite and non-zero
        loss = (probs * probs).sum()
        loss.backward()
        assert logits.grad is not None
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.abs().sum().item()), 0.0)
        # Empty pool sample must have exact 0 gradient
        self.assertEqual(float(logits.grad[1].abs().max().item()), 0.0)


class TestUtilitySpecsAndFastLeaf(unittest.TestCase):
    def _make_one_hot_logits(self, bucket_indices: list[list[int]], strength: float = 40.0) -> torch.Tensor:
        b = len(bucket_indices)
        logits = torch.full((b, MAX_SEATS, NUM_VALUE_BUCKETS), -strength, dtype=torch.float32)
        for bi, row in enumerate(bucket_indices):
            for si, b_idx in enumerate(row):
                logits[bi, si, b_idx] = strength
        return logits

    def test_three_utility_modes_and_zero_sum_centering(self) -> None:
        # Bucket indices in SYMLOG_51_CENTERS:
        # 25 -> 0.0, 29 -> +4.0, 21 -> -4.0, 39 -> +128.0, 11 -> -128.0
        idx_zero = SYMLOG_51_CENTERS.index(0.0)
        idx_p128 = SYMLOG_51_CENTERS.index(128.0)
        idx_m128 = SYMLOG_51_CENTERS.index(-128.0)

        # Batch of 2 games: 3-seat and 4-seat
        rule_num_seats = torch.tensor([3, 4], dtype=torch.uint8)
        unit_stakes = torch.tensor([1.0, 2.0], dtype=torch.float32)

        # Seat 0 has 50/50 distribution on {-128, +128} (linear mean = 0, high variance)
        logits = torch.full((2, MAX_SEATS, NUM_VALUE_BUCKETS), -40.0, dtype=torch.float32)
        logits[:, 0, idx_m128] = 0.0
        logits[:, 0, idx_p128] = 0.0
        logits[:, 1:, idx_zero] = 0.0

        # 1. Linear mode: all seats have expected 0 -> zero-sum centered = 0
        u_lin = compute_expected_seat_utilities(
            logits,
            unit_stakes=unit_stakes,
            rule_num_seats=rule_num_seats,
            utility_spec=UtilitySpec(mode="linear"),
        )
        self.assertLess(float(u_lin.abs().max().item()), 1e-4)

        # 2. Bankruptcy cap mode (Jensen inequality test):
        # Seat 0 has stack=20, cap=60 -> -128 clamped to -20, +128 clamped to +60 -> raw E[U_0] = +20!
        stacks = torch.full((2, MAX_SEATS), 20.0, dtype=torch.float32)
        u_bcap_raw = compute_expected_seat_utilities(
            logits,
            unit_stakes=unit_stakes,
            rule_num_seats=rule_num_seats,
            utility_spec=UtilitySpec(mode="bankruptcy_cap", cap=60.0, zero_sum_center=False),
            stacks=stacks,
        )
        self.assertAlmostEqual(float(u_bcap_raw[0, 0].item()), 20.0, places=3)
        self.assertAlmostEqual(float(u_bcap_raw[1, 0].item()), 20.0, places=3)

        u_bcap = compute_expected_seat_utilities(
            logits,
            unit_stakes=unit_stakes,
            rule_num_seats=rule_num_seats,
            utility_spec=UtilitySpec(mode="bankruptcy_cap", cap=60.0, zero_sum_center=True),
            stacks=stacks,
        )
        # Valid seats sum to 0, padded seats strictly 0
        self.assertLess(abs(float(u_bcap[0, :3].sum().item())), 1e-4)
        self.assertLess(abs(float(u_bcap[1, :4].sum().item())), 1e-4)
        self.assertEqual(float(u_bcap[0, 3:].abs().max().item()), 0.0)
        self.assertEqual(float(u_bcap[1, 4:].abs().max().item()), 0.0)
        self.assertGreater(float(u_bcap[0, 0].item()), 0.0)

        # 3. Rank-step mode: seat 0 leads strongly in stack, seat 3 trails -> strictly ordered utilities
        logits_flat = self._make_one_hot_logits([[idx_zero] * 4, [idx_zero] * 4])
        tourney_stacks = torch.tensor(
            [
                [500.0, 300.0, 100.0, 0.0] + [0.0] * 6,
                [400.0, 250.0, 200.0, 50.0] + [0.0] * 6,
            ],
            dtype=torch.float32,
        )
        spec_rank = UtilitySpec(
            mode="rank_step",
            rank_weights=(1.0, 0.25, -0.35, -0.90),
            zero_sum_center=True,
        )
        u_rank = compute_expected_seat_utilities(
            logits_flat,
            unit_stakes=1.0,
            rule_num_seats=rule_num_seats,
            utility_spec=spec_rank,
            stacks=tourney_stacks,
        )
        # Strictly descending utility by stack rank
        self.assertGreater(float(u_rank[0, 0]), float(u_rank[0, 1]))
        self.assertGreater(float(u_rank[0, 1]), float(u_rank[0, 2]))
        self.assertGreater(float(u_rank[1, 0]), float(u_rank[1, 1]))
        self.assertGreater(float(u_rank[1, 1]), float(u_rank[1, 2]))
        self.assertGreater(float(u_rank[1, 2]), float(u_rank[1, 3]))
        # Zero-sum & padded seats == 0
        self.assertLess(abs(float(u_rank[0, :3].sum().item())), 1e-4)
        self.assertLess(abs(float(u_rank[1, :4].sum().item())), 1e-4)
        self.assertEqual(float(u_rank[0, 3:].abs().max().item()), 0.0)
        self.assertEqual(float(u_rank[1, 4:].abs().max().item()), 0.0)

    def test_fast_leaf_modes_and_z_root_broadcast(self) -> None:
        cfg = UniCardLMConfig.from_preset("base")
        leaf = build_fast_leaf_head(cfg)
        self.assertLess(leaf.num_parameters(), 400_000)

        feats = torch.randn(16, FAST_LEAF_FEATURE_DIM)
        z_batch = torch.randn(16, cfg.d_model)
        z_single = torch.randn(1, cfg.d_model)

        out_b = leaf(z_batch, feats)
        out_s = leaf(z_single, feats)
        out_none = leaf(None, feats)
        self.assertEqual(out_b.shape, (16, NUM_VALUE_BUCKETS))
        self.assertEqual(out_s.shape, (16, NUM_VALUE_BUCKETS))
        self.assertEqual(out_none.shape, (16, NUM_VALUE_BUCKETS))
        self.assertTrue(torch.isfinite(out_b).all())
        self.assertTrue(torch.isfinite(out_s).all())
        self.assertTrue(torch.isfinite(out_none).all())

        for mode in ("linear", "bankruptcy_cap", "rank_step"):
            spec = UtilitySpec(mode=mode, cap=50.0 if mode == "bankruptcy_cap" else None)
            val = leaf.expected_value(
                z_single,
                feats,
                unit_stakes=2.0,
                utility_spec=spec,
                stacks=torch.full((16, 4), 100.0),
            )
            self.assertEqual(val.shape, (16,))
            self.assertTrue(torch.isfinite(val).all())


class TestArgmaxValStarAndZeroGameID(unittest.TestCase):
    def test_argmax_val_star_prior_threshold_and_legality(self) -> None:
        # 2 batch items, A=8 total actions, K=4 top actions
        # Row 0:
        #   top_idx = [3, 5, 1, 7]
        #   legal:    [T, T, T, F]
        #   probs:    [0.60, 0.39, 0.01, 0.00]
        #   q_vals:   [1.0,  2.5,  500.0, 9999.0]
        #   -> greedy picks 3; argmax_val_star(0.05) MUST filter 1 (p=0.01) & 7 (illegal) and pick 5!
        # Row 1:
        #   All legal actions have p < 0.90 (e.g. [0.40, 0.35, 0.25, 0.0]) -> threshold=0.90 fallback
        #   MUST safely pick highest-prior legal action (idx 2, p=0.40), NOT hallucinated low-prior idx 6!
        legal_mask = torch.zeros((2, 8), dtype=torch.bool)
        legal_mask[0, [1, 3, 5]] = True
        legal_mask[1, [2, 4, 6]] = True

        top_indices = torch.tensor([[3, 5, 1, 7], [2, 4, 6, 0]], dtype=torch.long)
        top_valid = torch.tensor([[True, True, True, False], [True, True, True, False]])

        probs = torch.tensor(
            [[0.60, 0.39, 0.01, 0.0], [0.40, 0.35, 0.25, 0.0]], dtype=torch.float32
        )
        logits = torch.log(probs.clamp(min=1e-9)).masked_fill(~top_valid, -1e9)
        q_vals = torch.tensor(
            [[1.0, 2.5, 500.0, 9999.0], [0.2, 0.5, 100.0, 9999.0]], dtype=torch.float32
        )

        dummy_h = torch.zeros((2, 4, 16))
        outputs = UniCardLMOutput(
            hidden=dummy_h,
            z_root=dummy_h[:, -1, :],
            top_indices=top_indices,
            top_valid_mask=top_valid,
            stage2_logits=logits,
            stage2_probs=probs,
            stage2_q_values=q_vals,
            legal_mask=legal_mask,
        )

        act_greedy = UniCardLM.select_action(outputs, mode="greedy")
        self.assertEqual(act_greedy.tolist(), [3, 2])

        act_star = UniCardLM.select_action(outputs, mode="argmax_val_star", prior_threshold=0.05)
        self.assertEqual(act_star.tolist(), [5, 6])

        # High threshold fallback: row 1 has no action >= 0.90 -> falls back to highest-prior legal (2)
        act_star_hi = UniCardLM.select_action(outputs, mode="argmax_val_star", prior_threshold=0.90)
        self.assertEqual(act_star_hi.tolist(), [3, 2])

        # Repeated sampling must be 100% legal
        gen = torch.Generator().manual_seed(99)
        for _ in range(50):
            sampled = UniCardLM.select_action(outputs, mode="sample", temperature=1.0, generator=gen)
            for bi in range(2):
                self.assertTrue(bool(legal_mask[bi, int(sampled[bi].item())].item()))


class TestRealVMIntegration(unittest.TestCase):
    CANONICAL_GAMES = (
        "doudizhu_54",
        "mahjong_136",
        "texas_holdem_nlh_52",
        "gouji_216",
    )

    @classmethod
    def setUpClass(cls) -> None:
        cls.bridge = UniGameLib()
        cls.rules: dict[str, CompiledGameRule] = {}
        for g in cls.CANONICAL_GAMES:
            path = VM_GAMES_DIR / f"{g}.ts"
            r_ts = CompiledGameRule(path, bridge=cls.bridge)
            ugbc = r_ts.to_ugbc(strip_debug=True)
            cls.rules[g] = CompiledGameRule(ugbc, virtual_name=f"{g}.ugbc", bridge=cls.bridge)

    def test_multirule_forward_backward_zero_game_id_and_sinkhorn(self) -> None:
        torch.manual_seed(2027)
        env = MultiRuleVectorizedEnv(
            [self.rules[g] for g in self.CANONICAL_GAMES],
            weights=[1.0, 1.0, 1.0, 1.0],
            batch_size=16,
            seed=20270101,
            max_seq_len=1024,
            max_actions=256,
            permute_symmetry=True,
        )
        env.encode_all(flags=FUSED_FLAG_ALL)
        # Advance 4 steps so history NTP tokens are non-empty across games
        for step_i in range(4):
            acts = [
                (step_i + i) % max(1, int(env.num_legal_buf[i])) for i in range(env.batch_size)
            ]
            env.step_and_encode(acts, auto_reset=True, flags=FUSED_FLAG_ALL)

        views = env.torch_views()

        model = build_unicard_lm("tiny")
        leaf = build_fast_leaf_head(model)
        model.train()
        leaf.train()

        # Verify Zero Game-ID invariance: mutating or deleting rule_indices must produce bit-identical output
        with torch.no_grad():
            model.eval()
            out_a = model(views)
            mutated_views = dict(views)
            mutated_views["rule_indices"] = torch.full_like(views["rule_indices"], 999)
            out_b = model(mutated_views)
            del mutated_views["rule_indices"]
            out_c = model(mutated_views)
            self.assertEqual(float((out_a.z_root - out_b.z_root).abs().max().item()), 0.0)
            self.assertEqual(float((out_a.z_root - out_c.z_root).abs().max().item()), 0.0)
            self.assertEqual(
                float((out_a.stage2_logits - out_c.stage2_logits).abs().max().item()), 0.0
            )
            model.train()

        # Full forward + 4-head + FastLeafHead backward pass
        out = model(views)
        assert out.ntp_logits is not None
        assert out.belief_probs is not None and out.belief_log_probs is not None
        assert out.value_logits is not None and out.seat_utilities is not None
        assert out.stage2_logits is not None and out.stage2_q_values is not None
        assert out.full_policy_probs is not None and out.top_indices is not None

        # Sinkhorn marginal errors < 1e-2
        self.assertLess(out.belief_max_row_err, 1e-2)
        self.assertLess(out.belief_max_col_err, 1e-2)

        # Full policy probabilities strictly 0 on illegal actions and sum to 1
        illegal = views["legal_mask"] == 0
        self.assertEqual(float(out.full_policy_probs[illegal].abs().max().item()), 0.0)
        self.assertLess(float((out.full_policy_probs.sum(dim=-1) - 1.0).abs().max().item()), 1e-4)

        # Select actions under all 3 modes -> 100% legal
        for mode in ("greedy", "sample", "argmax_val_star"):
            chosen = UniCardLM.select_action(out, mode=mode, prior_threshold=0.05)
            chosen_ok = views["legal_mask"].gather(1, chosen.unsqueeze(1)).squeeze(1)
            self.assertTrue(bool((chosen_ok > 0).all().item()), f"Illegal action selected in {mode}")

        # Build joint loss exercising all 4 heads + FastLeafHead
        obs_lens = safe_to_long(views["obs_lens"])
        cur_s = out.ntp_logits.shape[1]
        obs_long = safe_to_long(views["obs_tokens"][:, :cur_s])
        tgt_pos = torch.arange(1, cur_s, dtype=torch.long).unsqueeze(0)
        ntp_mask = tgt_pos < obs_lens.unsqueeze(1)
        loss_ntp = F.cross_entropy(out.ntp_logits[:, :-1, :][ntp_mask], obs_long[:, 1:][ntp_mask])

        y_bel = views["belief_targets"].to(torch.float32)
        c_bel = views["unseen_counts"].to(torch.float32)
        log_cond = (out.belief_log_probs - torch.log(c_bel.clamp(min=1.0)).unsqueeze(1)).clamp(
            min=-30.0, max=0.0
        )
        active_y = y_bel > 0.0
        loss_belief = -(y_bel[active_y] * log_cond[active_y]).sum() / y_bel.sum().clamp(min=1.0)

        zero_bucket = torch.full((16, MAX_SEATS), 25, dtype=torch.long)
        seat_mask = torch.arange(MAX_SEATS).unsqueeze(0) < views["rule_num_seats"].to(torch.long).unsqueeze(1)
        loss_value = F.cross_entropy(out.value_logits[seat_mask], zero_bucket[seat_mask])

        valid_pol = out.top_valid_mask
        assert valid_pol is not None
        loss_policy = (
            -(out.stage2_log_probs[valid_pol].mean())
            + 0.1 * out.stage2_q_values[valid_pol].pow(2).mean()
        )

        leaf_logits = leaf(out.z_root.detach(), views["leaf_features"])
        teacher_probs = F.softmax(out.value_logits[:, 0, :].detach(), dim=-1)
        loss_leaf = F.kl_div(F.log_softmax(leaf_logits, dim=-1), teacher_probs, reduction="batchmean")

        total_loss = loss_ntp + loss_belief + loss_value + loss_policy + loss_leaf
        self.assertTrue(torch.isfinite(total_loss).all())

        model.zero_grad(set_to_none=True)
        leaf.zero_grad(set_to_none=True)
        total_loss.backward()

        # Verify every head receives positive finite gradient
        self.assertGreater(_grad_norm(model.token_embed), 0.0)
        self.assertGreater(
            _grad_norm([model.belief_anchor_proj, model.belief_card_proj]), 0.0
        )
        self.assertGreater(_grad_norm(model.value_head), 0.0)
        self.assertGreater(
            _grad_norm([model.policy_s1_query, model.policy_s1_key]), 0.0
        )
        self.assertGreater(
            _grad_norm([model.policy_s2_act_proj, model.policy_s2_cross_attn, model.policy_s2_logit_head, model.policy_s2_q_head]),
            0.0,
        )
        self.assertGreater(_grad_norm(leaf), 0.0)

    def test_per_game_sinkhorn_and_kv_cache_and_base_model_forward(self) -> None:
        torch.manual_seed(42)
        tiny = build_unicard_lm("tiny").eval()
        base = build_unicard_lm("base").eval()

        for g in self.CANONICAL_GAMES:
            env = VectorizedUniGameEnv(
                self.rules[g],
                batch_size=8,
                seed=777,
                max_seq_len=1024,
                max_actions=256,
                permute_symmetry=True,
            )
            env.encode_all(flags=FUSED_FLAG_ALL)
            for s_i in range(3):
                acts = [
                    (s_i + i) % max(1, int(env.num_legal_buf[i])) for i in range(env.batch_size)
                ]
                env.step_and_encode(acts, auto_reset=True, flags=FUSED_FLAG_ALL)

            views = env.torch_views()

            # Verify tiny infer_root + Sinkhorn per game (including 216-card gouji_216)
            t0 = time.perf_counter()
            out_tiny = tiny.infer_root(views)
            _dt_tiny = time.perf_counter() - t0
            self.assertLess(out_tiny.belief_max_row_err, 1e-2, f"{g} Sinkhorn row_err too high")
            self.assertLess(out_tiny.belief_max_col_err, 1e-2, f"{g} Sinkhorn col_err too high")
            self.assertTrue(torch.isfinite(out_tiny.z_root).all())
            self.assertTrue(torch.isfinite(out_tiny.seat_utilities).all())

            # Verify KV-Cache equivalence on real VM Static Prefix + Dynamic Suffix!
            p_lens = safe_to_long(views["prefix_lens"])
            o_lens = safe_to_long(views["obs_lens"])
            s_lens = (o_lens - p_lens).clamp(min=1)
            max_p = int(p_lens.max().item())
            max_s = int(s_lens.max().item())
            max_o = int(o_lens.max().item())

            prefix_toks = torch.zeros((8, max_p), dtype=torch.uint16)
            suffix_toks = torch.zeros((8, max_s), dtype=torch.uint16)
            for i in range(8):
                pl = int(p_lens[i].item())
                ol = int(o_lens[i].item())
                sl = ol - pl
                prefix_toks[i, :pl] = views["obs_tokens"][i, :pl]
                suffix_toks[i, :sl] = views["obs_tokens"][i, pl:ol]

            with torch.no_grad():
                full_h, _ = tiny.forward_backbone(views["obs_tokens"][:, :max_o], obs_lens=o_lens)
                p_cache = tiny.encode_prefix_cache(prefix_toks, prefix_lens=p_lens)
                suf_h, _ = tiny.forward_backbone(suffix_toks, obs_lens=s_lens, kv_cache=p_cache)
                max_kv_diff = 0.0
                for i in range(8):
                    pl = int(p_lens[i].item())
                    ol = int(o_lens[i].item())
                    sl = ol - pl
                    err = (full_h[i, pl:ol, :] - suf_h[i, :sl, :]).abs().max().item()
                    max_kv_diff = max(max_kv_diff, err)
                self.assertLess(
                    max_kv_diff, 1e-4, f"{g} real VM KV-Cache diff {max_kv_diff} >= 1e-4"
                )

            # Verify production base (~21M) model infer_root on real VM batch (batch=2 for fast CPU test)
            mini_batch = {k: v[:2] for k, v in views.items()}
            root_state = base.extract_root_state(mini_batch)
            self.assertEqual(root_state["z_root"].shape, (2, base.config.d_model))
            self.assertLess(root_state["belief_max_row_err"], 1e-2)
            self.assertLess(root_state["belief_max_col_err"], 1e-2)
            self.assertTrue(torch.isfinite(root_state["seat_utilities"]).all())

    def test_gradient_checkpointing_equivalence_and_fp16_safety(self) -> None:
        torch.manual_seed(123)
        m_plain = build_unicard_lm("tiny", gradient_checkpointing=False).train()
        m_ckpt = build_unicard_lm("tiny", gradient_checkpointing=True).train()
        m_ckpt.load_state_dict(m_plain.state_dict())

        env = VectorizedUniGameEnv(
            self.rules["doudizhu_54"],
            batch_size=4,
            seed=555,
            max_seq_len=256,
            max_actions=64,
            permute_symmetry=True,
        )
        env.encode_all(flags=FUSED_FLAG_ALL)
        views = env.torch_views()

        out_p = m_plain(views)
        out_c = m_ckpt(views)
        self.assertLess(float((out_p.z_root - out_c.z_root).abs().max().item()), 1e-5)

        loss_p = out_p.z_root.pow(2).mean() + out_p.value_logits.pow(2).mean()
        loss_c = out_c.z_root.pow(2).mean() + out_c.value_logits.pow(2).mean()
        loss_p.backward()
        loss_c.backward()
        max_gdiff = max(
            float((p1.grad - p2.grad).abs().max().item())
            for p1, p2 in zip(m_plain.parameters(), m_ckpt.parameters())
            if p1.grad is not None and p2.grad is not None
        )
        self.assertLess(max_gdiff, 1e-4)

        # Verify float16 policy path never overflows c10::Half on masked_fill / full_like
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dev.type == "cuda":
            m_half = build_unicard_lm("tiny").to(dev).eval()
            views_dev = {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in views.items()}
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                out_fp16 = m_half(views_dev)
            self.assertTrue(torch.isfinite(out_fp16.stage2_probs).all())
            self.assertTrue(torch.isfinite(out_fp16.value_logits).all())


if __name__ == "__main__":
    unittest.main()
