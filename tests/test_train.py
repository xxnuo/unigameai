"""Comprehensive unit & end-to-end tests for the `train/` R-NaD training stack."""

from __future__ import annotations

import math
from pathlib import Path
import random
import tempfile
import unittest

import torch

from fuzzer.pool import CanonicalRuleLibrary
from fuzzer.vm_bridge import FUSED_FLAG_ALL, MultiRuleVectorizedEnv, REPO_ROOT
from model.config import (
    ACTION_TOKEN_STRIDE,
    BELIEF_NUM_CONTAINERS,
    FAST_LEAF_FEATURE_DIM,
    MAX_SEATS,
    MAX_TYPES,
    SYMLOG_51_CENTERS,
    FastLeafConfig,
    UniCardLMConfig,
)
from model.fast_leaf import FastLeafHead
from model.unicard_lm import UniCardLM
from train.config import TrainConfig, resolve_amp_dtype, resolve_device
from train.league import ALL_ROLES, ROLE_MAIN, OpponentLeague
from train.losses import (
    compute_belief_loss,
    compute_fast_leaf_distill_loss,
    compute_history_ntp_loss,
    compute_rnad_reward_transform,
    compute_rnad_step_losses,
    compute_scalar_twohot_value_loss,
    compute_terminal_event_ntp_loss,
    compute_twohot_value_loss,
    compute_vtrace_targets_and_advantages,
    project_scalar_to_twohot,
)
from train.offline_replay import OfflineReplayDataset, TrajectoryRecorder
from train.trainer import CHECKPOINT_FORMAT_VERSION, UniCardTrainer
from train.trajectory import (
    TERM_NONE,
    TERM_NORMAL,
    TERM_TRUNCATED_MAX_STEPS,
    EpisodeTrajectoryBuffer,
    TrainingSamplePool,
    TransitionRecord,
    collate_transitions,
)


def _make_dummy_record(
    *,
    obs_len: int = 24,
    num_legal: int = 6,
    current_seat: int = 0,
    num_seats: int = 3,
    unit_stake: float = 10.0,
    chosen_action: int = 1,
    behavior_log_prob: float = -1.2,
    policy_log_prob: float = -1.0,
    reg_log_prob: float = -1.5,
    seat_expected_values_rel: list[float] | None = None,
    is_learner: bool = True,
) -> TransitionRecord:
    obs = torch.randint(10, 600, (obs_len,), dtype=torch.int16).view(torch.uint16)
    seat_anc = torch.full((MAX_SEATS,), -1, dtype=torch.int16)
    for s in range(num_seats):
        seat_anc[s] = min(obs_len - 1, 2 + s)
    zone_anc = torch.tensor([min(obs_len - 1, 6), -1, -1], dtype=torch.int16)

    hid_cap = torch.zeros((BELIEF_NUM_CONTAINERS,), dtype=torch.int16)
    hid_cap[1] = 2
    hid_cap[10] = 2
    unseen = torch.zeros((MAX_TYPES,), dtype=torch.uint8)
    unseen[0] = 2
    unseen[1] = 2
    bel_tgt = torch.zeros((BELIEF_NUM_CONTAINERS, MAX_TYPES), dtype=torch.uint8)
    bel_tgt[1, 0] = 2
    bel_tgt[10, 1] = 2

    act_tok = torch.randint(1, 500, (num_legal, ACTION_TOKEN_STRIDE), dtype=torch.int16).view(
        torch.uint16
    )
    act_lens = torch.full((num_legal,), 4, dtype=torch.uint8)
    macro = torch.arange(num_legal, dtype=torch.uint8)
    dkey = torch.arange(num_legal, dtype=torch.int16)
    legal = torch.ones((num_legal,), dtype=torch.uint8)

    v_rel = torch.zeros((MAX_SEATS,), dtype=torch.float32)
    if seat_expected_values_rel is not None:
        for i, val in enumerate(seat_expected_values_rel[:MAX_SEATS]):
            v_rel[i] = float(val)

    return TransitionRecord(
        obs_tokens=obs,
        obs_len=obs_len,
        decision_len=min(obs_len, 10),
        history_ntp_start=4,
        history_ntp_end=obs_len - 2,
        seat_anchor_pos=seat_anc,
        hidden_zone_anchor_pos=zone_anc,
        hidden_capacities=hid_cap.view(torch.uint16),
        unseen_counts=unseen,
        belief_targets=bel_tgt,
        leaf_features=torch.randn((FAST_LEAF_FEATURE_DIM,), dtype=torch.float32),
        action_macro_buckets=macro,
        action_declared_keys=dkey,
        action_tokens=act_tok,
        action_token_lens=act_lens,
        legal_mask=legal,
        num_legal=num_legal,
        current_seat=current_seat,
        rule_num_seats=num_seats,
        unit_stake=unit_stake,
        chosen_action=chosen_action,
        behavior_log_prob=behavior_log_prob,
        policy_log_prob=policy_log_prob,
        reg_log_prob=reg_log_prob,
        seat_expected_values_rel=v_rel,
        is_learner=is_learner,
    )


class TestTrainConfigs(unittest.TestCase):
    """Test 1: YAML loading, validation, preset sizing, and CLI --override parsing."""

    def test_three_shipped_yaml_configs_load_and_validate(self) -> None:
        cfg_dir = REPO_ROOT / "configs"
        expected = [
            ("train_dev_cpu.yaml", "tiny", 32, 512),
            ("train_single_gpu_20m.yaml", "base", 128, 2048),
            ("train_multi_gpu_30m.yaml", "large", 128, 2048),
        ]
        for fname, preset, bsz, seq_len in expected:
            cfg = TrainConfig.from_yaml(cfg_dir / fname)
            self.assertEqual(cfg.model.preset, preset)
            self.assertEqual(cfg.env.batch_size, bsz)
            self.assertEqual(cfg.env.max_seq_len, seq_len)

            lm_cfg = cfg.build_model_config()
            fl_cfg = cfg.build_fast_leaf_config(lm_cfg)
            self.assertEqual(lm_cfg.max_seq_len, seq_len)
            self.assertEqual(fl_cfg.d_model, lm_cfg.d_model)

        # Verify base & large presets stay strictly inside 15M..30M and FastLeaf < 0.4M
        base_cfg = TrainConfig.from_yaml(cfg_dir / "train_single_gpu_20m.yaml")
        base_lm = UniCardLM(base_cfg.build_model_config())
        base_fl = FastLeafHead(base_cfg.build_fast_leaf_config(base_lm.config))
        self.assertGreaterEqual(base_lm.num_parameters(), 15_000_000)
        self.assertLessEqual(base_lm.num_parameters(), 30_000_000)
        self.assertLess(base_fl.num_parameters(), 400_000)

        large_cfg = TrainConfig.from_yaml(cfg_dir / "train_multi_gpu_30m.yaml")
        large_lm = UniCardLM(large_cfg.build_model_config())
        large_fl = FastLeafHead(large_cfg.build_fast_leaf_config(large_lm.config))
        self.assertGreaterEqual(large_lm.num_parameters(), 25_000_000)
        self.assertLessEqual(large_lm.num_parameters(), 30_000_000)
        self.assertLess(large_fl.num_parameters(), 400_000)

    def test_cli_nested_overrides_and_roundtrip(self) -> None:
        cfg = TrainConfig.from_yaml(
            REPO_ROOT / "configs" / "train_dev_cpu.yaml",
            overrides=[
                "optim.lr=5e-4",
                "optim.total_steps=12",
                "league.enabled=false",
                "env.canonical_games=[doudizhu_54,mahjong_136]",
                "model.overrides.dropout=0.05",
                "checkpoint.resume_path=null",
            ],
        )
        self.assertAlmostEqual(cfg.optim.lr, 5e-4)
        self.assertEqual(cfg.optim.total_steps, 12)
        self.assertFalse(cfg.league.enabled)
        self.assertEqual(cfg.env.canonical_games, ["doudizhu_54", "mahjong_136"])
        self.assertAlmostEqual(cfg.model.overrides["dropout"], 0.05)
        self.assertIsNone(cfg.checkpoint.resume_path)

        # Round-trip via YAML text
        reloaded = TrainConfig.from_yaml(cfg.to_yaml())
        self.assertEqual(reloaded.to_dict(), cfg.to_dict())

        # Device & AMP resolution on CPU
        dev = resolve_device("cpu")
        self.assertEqual(dev.type, "cpu")
        self.assertIsNone(resolve_amp_dtype("bf16", dev))


class TestRNaDLossesAndVTrace(unittest.TestCase):
    """Test 2: R-NaD reward transform, V-trace recursion, Two-Hot projection, and free-rider masking."""

    def test_twohot_projection_exact_reconstruction(self) -> None:
        centers = torch.tensor(SYMLOG_51_CENTERS, dtype=torch.float32)
        scalars = torch.tensor([-5000.0, -17.5, -1.0, 0.0, 2.5, 35.0, 999.0], dtype=torch.float32)
        stakes = torch.tensor([10.0, 5.0, 1.0, 10.0, 2.0, 10.0, 1.0], dtype=torch.float32)
        lo, hi, w = project_scalar_to_twohot(scalars, unit_stakes=stakes)
        recon = (1.0 - w) * centers[lo] + w * centers[hi]
        expected = (scalars / stakes).clamp(-16384.0, 16384.0)
        self.assertLess(float((recon - expected).abs().max().item()), 1e-4)

        logits = torch.zeros((7, 51), dtype=torch.float32, requires_grad=True)
        loss = compute_scalar_twohot_value_loss(logits, scalars, unit_stakes=stakes)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(float(logits.grad.abs().sum().item()), 0.0)

    def test_rnad_reward_transform_and_vtrace_numeric_exactness(self) -> None:
        rewards = torch.tensor([0.0, 0.0, 10.0], dtype=torch.float32)
        log_pi = torch.tensor([-1.0, -0.5, -0.2], dtype=torch.float32)
        log_reg = torch.tensor([-1.5, -0.5, -0.7], dtype=torch.float32)
        eta = 0.2
        r_tilde = compute_rnad_reward_transform(rewards, log_pi, log_reg, eta=eta)
        # Expected: [0 - 0.2*0.5, 0 - 0, 10 - 0.2*0.5] = [-0.1, 0.0, 9.9]
        expected_rt = torch.tensor([-0.1, 0.0, 9.9], dtype=torch.float32)
        self.assertLess(float((r_tilde - expected_rt).abs().max().item()), 1e-6)

        # On-policy (log_pi == log_mu) with gamma=1.0, bootstrap=0.0 => v_t == sum_{k>=t} r_tilde_k
        values = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        v_t, adv, rhos = compute_vtrace_targets_and_advantages(
            r_tilde, values, bootstrap_value=0.0, log_pi=log_pi, log_mu=log_pi, gamma=1.0
        )
        expected_v = torch.tensor([9.8, 9.9, 9.9], dtype=torch.float32)
        self.assertLess(float((v_t - expected_v).abs().max().item()), 1e-5)
        self.assertLess(float((rhos - 1.0).abs().max().item()), 1e-6)
        # Advantage A_t = r_tilde_t + v_{t+1} - V_t = v_t - V_t when on-policy
        self.assertLess(float((adv - (expected_v - values)).abs().max().item()), 1e-5)

        # Off-policy clipping check: rho_bar = 1.0 clips exp(log_pi - log_mu) > 1
        log_mu_off = log_pi - 3.0
        _, _, rhos_off = compute_vtrace_targets_and_advantages(
            r_tilde, values, bootstrap_value=0.0, log_pi=log_pi, log_mu=log_mu_off, rho_bar=1.0
        )
        self.assertLessEqual(float(rhos_off.max().item()), 1.0 + 1e-6)

    def test_learner_mask_blocks_opponent_policy_gradient_and_zero_edges(self) -> None:
        cfg = UniCardLMConfig.from_preset("tiny", max_seq_len=64, policy_top_k=8)
        model = UniCardLM(cfg)
        fast_leaf = FastLeafHead(FastLeafConfig.from_lm_config(cfg))

        recs = [
            _make_dummy_record(is_learner=False, chosen_action=2),
            _make_dummy_record(is_learner=False, chosen_action=3),
        ]
        batch = collate_transitions(recs)
        out = model(batch, compute_ntp=True, compute_belief=True, compute_value=True, compute_policy=True)

        # With is_learner_mask all False, policy loss must be strictly zero (no opponent pollution)
        res = compute_rnad_step_losses(
            out,
            chosen_actions=batch["chosen_actions"],
            behavior_log_probs=batch["behavior_log_probs"],
            reg_action_log_probs=batch["reg_log_probs"],
            advantages=torch.tensor([5.0, -5.0]),
            value_targets_rel=batch["value_targets_rel"],
            rule_num_seats=batch["rule_num_seats"],
            unit_stakes=batch["unit_stakes"],
            is_learner_mask=batch["is_learner_mask"],
        )
        self.assertEqual(float(res["loss_policy"].item()), 0.0)
        self.assertEqual(float(res["active_learner_steps"]), 0.0)

        # Verify empty belief & zero NTP windows produce zero loss without NaN
        loss_ntp_zero, _ = compute_history_ntp_loss(
            out.ntp_logits,
            batch["obs_tokens"],
            torch.full((2,), 10, dtype=torch.long),
            torch.full((2,), 10, dtype=torch.long),
        )
        self.assertEqual(float(loss_ntp_zero.item()), 0.0)
        loss_term_zero, _ = compute_terminal_event_ntp_loss(
            model,
            out.z_root,
            batch["last_event_tokens"],
            torch.zeros((2,), dtype=torch.long),
            torch.zeros((2,), dtype=torch.long),
        )
        self.assertEqual(float(loss_term_zero.item()), 0.0)
        loss_bel_zero, _ = compute_belief_loss(
            out.belief_probs,
            out.belief_log_probs,
            torch.zeros_like(batch["belief_targets"]),
            torch.zeros_like(batch["hidden_capacities"]),
            torch.zeros_like(batch["unseen_counts"]),
        )
        self.assertEqual(float(loss_bel_zero.item()), 0.0)

        # FastLeaf distillation produces finite positive KL and gradients
        loss_leaf, _ = compute_fast_leaf_distill_loss(
            fast_leaf, out.z_root, batch["leaf_features"], out.value_logits[:, 0, :]
        )
        self.assertTrue(torch.isfinite(loss_leaf))
        loss_leaf.backward()
        self.assertGreater(
            sum(float(p.grad.abs().sum().item()) for p in fast_leaf.parameters() if p.grad is not None),
            0.0,
        )

    def test_symlog_zero_mean_advantage_prevents_multiplayer_negative_bias_collapse(self) -> None:
        torch.manual_seed(7)
        cfg = UniCardLMConfig.from_preset("tiny", max_seq_len=64, policy_top_k=8)
        model = UniCardLM(cfg)
        # 4-player skewed payoff: 1 winner (+4000), 3 losers (-1333)
        recs = [
            _make_dummy_record(is_learner=True, chosen_action=i, reg_log_prob=-8.0)
            for i in range(4)
        ]
        batch = collate_transitions(recs)
        out = model(batch, compute_ntp=False, compute_belief=False, compute_value=True, compute_policy=True)
        skewed_adv = torch.tensor([4000.0, -1333.0, -1333.0, -1334.0], dtype=torch.float32)
        res = compute_rnad_step_losses(
            out,
            chosen_actions=batch["chosen_actions"],
            behavior_log_probs=batch["behavior_log_probs"],
            reg_action_log_probs=batch["reg_log_probs"],
            advantages=skewed_adv,
            value_targets_rel=batch["value_targets_rel"],
            rule_num_seats=batch["rule_num_seats"],
            unit_stakes=batch["unit_stakes"],
            is_learner_mask=batch["is_learner_mask"],
        )
        self.assertTrue(torch.isfinite(res["loss_policy"]))
        self.assertGreaterEqual(float(res["kl_to_reg"]), 0.0)
        # Policy loss must stay bounded and never explode negatively despite extreme reg_lp gap
        self.assertGreater(float(res["loss_policy"].item()), -10.0)
        self.assertLess(float(res["loss_policy"].item()), 50.0)


class TestTrajectoryBackfill(unittest.TestCase):
    """Test 3: Normal terminal rotation backfill + TERM_TRUNCATED_MAX_STEPS bootstrap."""

    def test_normal_terminal_and_truncated_bootstrap(self) -> None:
        buf = EpisodeTrajectoryBuffer(capacity=128)

        # 3-seat episode: seat 0 -> seat 1 -> seat 2 -> seat 0
        # Test normal terminal with abs rewards [+20, -10, -10]
        ep_records = [
            _make_dummy_record(current_seat=0, num_seats=3, seat_expected_values_rel=[1.0, -0.5, -0.5]),
            _make_dummy_record(current_seat=1, num_seats=3, seat_expected_values_rel=[-0.5, -0.5, 1.0]),
            _make_dummy_record(current_seat=2, num_seats=3, seat_expected_values_rel=[-0.5, 1.0, -0.5]),
            _make_dummy_record(current_seat=0, num_seats=3, seat_expected_values_rel=[2.0, -1.0, -1.0]),
        ]
        # Same policy/reg/behavior log_prob so r_tilde == r_raw
        for r in ep_records:
            r.policy_log_prob = -1.0
            r.behavior_log_prob = -1.0
            r.reg_log_prob = -1.0

        abs_rewards = torch.zeros((MAX_SEATS,), dtype=torch.float32)
        abs_rewards[0] = 20.0
        abs_rewards[1] = -10.0
        abs_rewards[2] = -10.0
        vm_lo, vm_hi, vm_w = project_scalar_to_twohot(abs_rewards, unit_stakes=10.0)
        ev_toks = torch.tensor([700, 128, 129, 701], dtype=torch.int16).view(torch.uint16)

        finished = buf._finalize_episode(
            ep_records,
            term_flag=TERM_NORMAL,
            abs_terminal_rewards=abs_rewards,
            vm_lo_abs=vm_lo.to(torch.uint8),
            vm_hi_abs=vm_hi.to(torch.uint8),
            vm_w_abs=vm_w,
            last_event_tokens=ev_toks,
            last_event_len=4,
            gamma=1.0,
            eta=0.2,
            rho_bar=1.0,
            c_bar=1.0,
        )
        # Step 1 observer is abs seat 1 -> rel 0 = seat 1 (-10), rel 1 = seat 2 (-10), rel 2 = seat 0 (+20)
        self.assertAlmostEqual(float(finished[1].value_targets_rel[0].item()), -10.0, places=4)
        self.assertAlmostEqual(float(finished[1].value_targets_rel[1].item()), -10.0, places=4)
        self.assertAlmostEqual(float(finished[1].value_targets_rel[2].item()), 20.0, places=4)
        self.assertTrue(finished[1].has_vm_twohot)
        # Final step carries lossless terminal event
        self.assertEqual(finished[-1].terminal_flag, TERM_NORMAL)
        self.assertEqual(finished[-1].last_event_len, 4)

        # Now test TERM_TRUNCATED_MAX_STEPS (2): must bootstrap from final step's predicted values, NOT 0!
        trunc_records = [
            _make_dummy_record(current_seat=0, num_seats=3, seat_expected_values_rel=[1.0, -0.5, -0.5]),
            # Final step observer is seat 1, predicting rel=[+6.0 (seat1), -2.0 (seat2), -4.0 (seat0)]
            _make_dummy_record(current_seat=1, num_seats=3, seat_expected_values_rel=[6.0, -2.0, -4.0]),
        ]
        for r in trunc_records:
            r.policy_log_prob = -1.0
            r.behavior_log_prob = -1.0
            r.reg_log_prob = -1.0

        trunc_fin = buf._finalize_episode(
            trunc_records,
            term_flag=TERM_TRUNCATED_MAX_STEPS,
            abs_terminal_rewards=torch.zeros((MAX_SEATS,), dtype=torch.float32),
            vm_lo_abs=torch.full((MAX_SEATS,), 25, dtype=torch.uint8),
            vm_hi_abs=torch.full((MAX_SEATS,), 25, dtype=torch.uint8),
            vm_w_abs=torch.zeros((MAX_SEATS,), dtype=torch.float32),
            last_event_tokens=ev_toks,
            last_event_len=4,
            gamma=1.0,
            eta=0.2,
            rho_bar=1.0,
            c_bar=1.0,
        )
        # Step 0 observer is abs seat 0 -> bootstrapped values rotated from final step:
        # abs_seat 0 = -4.0, abs_seat 1 = +6.0, abs_seat 2 = -2.0
        self.assertAlmostEqual(float(trunc_fin[0].value_targets_rel[0].item()), -4.0, places=4)
        self.assertAlmostEqual(float(trunc_fin[0].value_targets_rel[1].item()), 6.0, places=4)
        self.assertAlmostEqual(float(trunc_fin[0].value_targets_rel[2].item()), -2.0, places=4)
        self.assertFalse(trunc_fin[0].has_vm_twohot)
        self.assertEqual(trunc_fin[-1].terminal_flag, TERM_TRUNCATED_MAX_STEPS)


class TestOfflineReplay(unittest.TestCase):
    """Test 4: Offline record -> load -> sample round-trip and empty-directory graceful fallback."""

    def test_empty_directory_graceful_degradation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_missing = OfflineReplayDataset(Path(tmp) / "does_not_exist")
            self.assertTrue(ds_missing.is_empty)
            self.assertEqual(len(ds_missing), 0)
            self.assertIsNone(ds_missing.sample_batch(4))

            empty_dir = Path(tmp) / "empty"
            empty_dir.mkdir()
            ds_empty = OfflineReplayDataset(empty_dir)
            self.assertTrue(ds_empty.is_empty)
            self.assertEqual(len(ds_empty), 0)

    def test_record_load_and_sample_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "offline_shards"
            recs = [_make_dummy_record(obs_len=20 + i, num_legal=4 + (i % 5)) for i in range(15)]
            with TrajectoryRecorder(out_dir, shard_size=6) as rec:
                rec.add(recs)
            self.assertTrue((out_dir / "index.jsonl").is_file())
            self.assertEqual(len(list(out_dir.glob("shard_*.pt"))), 3)

            ds = OfflineReplayDataset(out_dir, max_cached_samples=100, seed=7)
            self.assertFalse(ds.is_empty)
            self.assertEqual(len(ds), 15)
            batch = ds.sample_batch(8, rng=random.Random(11))
            self.assertIsNotNone(batch)
            assert batch is not None
            self.assertEqual(batch["obs_tokens"].shape[0], 8)
            self.assertNotIn("rule_indices", batch)


class TestOpponentLeague(unittest.TestCase):
    """Test 5: OpponentLeague reg_model sync, snapshots, role routing, and legal sampling."""

    def test_league_sync_snapshots_and_batched_acting(self) -> None:
        lm_cfg = UniCardLMConfig.from_preset("tiny", max_seq_len=256, policy_top_k=12)
        model = UniCardLM(lm_cfg)
        league = OpponentLeague(model, seed=123)
        self.assertEqual(league.reg_sync_count, 1)

        # Mutate main model, verify reg_model stays frozen until sync_reg_model()
        with torch.no_grad():
            model.token_embed.weight.add_(0.5)
        diff_before = float(
            (model.token_embed.weight - league.reg_model.token_embed.weight).abs().max().item()
        )
        self.assertGreater(diff_before, 0.1)

        league.add_snapshot(model, step=10)
        self.assertEqual(len(league.snapshots), 1)
        league.sync_reg_model(model)
        diff_after = float(
            (model.token_embed.weight - league.reg_model.token_embed.weight).abs().max().item()
        )
        self.assertLess(diff_after, 1e-6)

        # Run against real VM batch across multiple games
        lib = CanonicalRuleLibrary()
        rules = [lib.get("doudizhu_54"), lib.get("texas_holdem_nlh_52")]
        env = MultiRuleVectorizedEnv(rules, batch_size=12, seed=99, max_seq_len=256, max_actions=128)
        env.encode_all(flags=FUSED_FLAG_ALL)
        views = env.torch_views()

        act_out = league.act_batch(0, views, model, top_k=12)
        chosen = act_out["chosen_actions"]
        legal_mask = views["legal_mask"] > 0
        self.assertTrue(bool(legal_mask.gather(1, chosen.unsqueeze(1)).all().item()))
        self.assertEqual(act_out["is_learner_mask"].shape, (12,))
        self.assertTrue(torch.isfinite(act_out["behavior_log_probs"]).all())
        self.assertTrue(torch.isfinite(act_out["policy_log_probs"]).all())
        self.assertTrue(torch.isfinite(act_out["reg_log_probs"]).all())

        # Serialize and restore league state
        sd = league.state_dict()
        league2 = OpponentLeague(model, seed=123)
        league2.load_state_dict(sd)
        self.assertEqual(len(league2.snapshots), 1)
        self.assertEqual(league2.reg_sync_count, league.reg_sync_count)


class TestTrainerEndToEnd(unittest.TestCase):
    """Test 6: End-to-end preflight, real training with Fuzzer hot-swap, checkpoint & resume."""

    def test_preflight_record_train_and_resume_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            offline_dir = tmp_path / "offline"
            run_dir = tmp_path / "run"

            base_overrides = [
                "env.batch_size=8",
                "env.max_seq_len=384",
                "env.max_actions=128",
                "env.canonical_games=[doudizhu_54,texas_holdem_nlh_52,doudizhu_2p_46]",
                "env.fuzzer_pool_size=2",
                "env.fuzzer_ratio=0.40",
                "env.fuzzer_swap_interval=3",
                "env.fuzzer_corpus_dir=null",
                "rnad.reg_sync_interval=3",
                "league.snapshot_interval=3",
                "optim.prefill_steps=8",
                "optim.minibatch_size=8",
                "optim.replay_capacity=512",
                "optim.total_steps=6",
                f"offline.dir={offline_dir}",
                "offline.pretrain_steps=2",
                "offline.mix_ratio=0.25",
                f"checkpoint.out_dir={run_dir}",
                "checkpoint.save_interval=3",
                "checkpoint.log_interval=2",
            ]

            # 1. Preflight check (with empty offline dir -> graceful fallback)
            cfg_pre = TrainConfig.from_yaml(
                REPO_ROOT / "configs" / "train_dev_cpu.yaml",
                overrides=base_overrides,
            )
            pre_trainer = UniCardTrainer(cfg_pre)
            self.assertEqual(pre_trainer.effective_offline_mix_ratio, 0.0)
            report = pre_trainer.run_preflight(steps=3)
            self.assertEqual(report["status"], "PASS", f"Preflight failed: {report}")
            self.assertTrue(report["checks"]["all_losses_finite"])
            self.assertTrue(report["checks"]["all_five_heads_grad_positive"])
            self.assertTrue(report["checks"]["sinkhorn_under_1e2"])
            self.assertTrue(report["checks"]["fuzzer_hot_swap_ok"])
            self.assertLess(report["max_sinkhorn_row_err"], 1e-2)
            self.assertLess(report["max_sinkhorn_col_err"], 1e-2)

            # 2. Record small offline replay dataset
            rec_summary = pre_trainer.record_offline_dataset(offline_dir, steps=16, shard_size=64)
            self.assertGreater(rec_summary["written_transitions"], 0)
            self.assertTrue((offline_dir / "index.jsonl").is_file())

            # 3. Train for 6 steps (2 offline pretrain + 4 online R-NaD with live upsert_rule)
            cfg_train = TrainConfig.from_yaml(
                REPO_ROOT / "configs" / "train_dev_cpu.yaml",
                overrides=base_overrides,
            )
            trainer = UniCardTrainer(cfg_train)
            self.assertAlmostEqual(trainer.effective_offline_mix_ratio, 0.25)
            summary = trainer.train(verbose=False)
            self.assertEqual(summary["global_step"], 6)
            self.assertEqual(summary["offline_steps_done"], 2)
            self.assertEqual(summary["online_steps_done"], 4)
            self.assertGreaterEqual(summary["fuzzer_swaps_total"], 1)
            self.assertLess(summary["max_sinkhorn_row_err"], 1e-2)
            self.assertLess(summary["max_sinkhorn_col_err"], 1e-2)
            for head_name, seen_cnt in summary["head_grad_seen"].items():
                self.assertGreater(seen_cnt, 0, f"Head {head_name} had no positive gradients")

            # Verify unified Checkpoint schema contract
            latest_ckpt_path = run_dir / "latest.pt"
            self.assertTrue(latest_ckpt_path.is_file())
            ckpt = torch.load(latest_ckpt_path, map_location="cpu", weights_only=False)
            expected_keys = {
                "format_version",
                "step",
                "model_config",
                "fast_leaf_config",
                "model_state_dict",
                "fast_leaf_state_dict",
                "reg_model_state_dict",
                "optimizer_state_dict",
                "scheduler_state_dict",
                "scaler_state_dict",
                "league_state",
                "train_config",
                "rng_state",
            }
            self.assertTrue(expected_keys.issubset(set(ckpt.keys())))
            self.assertEqual(ckpt["format_version"], CHECKPOINT_FORMAT_VERSION)
            self.assertEqual(ckpt["step"], 6)

            # Verify metrics logs exist
            self.assertTrue((run_dir / "metrics.jsonl").is_file())
            self.assertTrue((run_dir / "metrics.csv").is_file())

            # 4. Resume from step 6 -> continue seamlessly to step 9
            resume_overrides = base_overrides + [
                "optim.total_steps=9",
                f"checkpoint.resume_path={latest_ckpt_path}",
            ]
            cfg_res = TrainConfig.from_yaml(
                REPO_ROOT / "configs" / "train_dev_cpu.yaml",
                overrides=resume_overrides,
            )
            resumed = UniCardTrainer(cfg_res)
            self.assertEqual(resumed.global_step, 6)
            # Weights match exactly upon resume
            w_diff = float(
                (resumed.raw_model.token_embed.weight - trainer.raw_model.token_embed.weight)
                .abs()
                .max()
                .item()
            )
            self.assertEqual(w_diff, 0.0)

            res_summary = resumed.train(verbose=False)
            self.assertEqual(res_summary["global_step"], 9)
            self.assertEqual(res_summary["offline_steps_done"], 0)
            self.assertEqual(res_summary["online_steps_done"], 3)
            self.assertTrue(math.isfinite(res_summary["last_loss"]))


if __name__ == "__main__":
    unittest.main()
