"""End-to-end integration tests for Phase C external teacher training, demo recording, and eval arena."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.fast_leaf import FastLeafHead
from model.unicard_lm import UniCardLM
from scripts.eval_vs_teachers import evaluate_against_teachers
from teachers.generate_demos import EXPERT_BEHAVIOR_LOG_PROB, generate_teacher_demos
from train.config import TrainConfig
from train.league import ALL_ROLES, ROLE_TEACHER, OpponentLeague
from train.offline_replay import OfflineReplayDataset
from train.trainer import UniCardTrainer
from train.trajectory import TERM_NONE, collate_transitions


class TestTeacherIntegration(unittest.TestCase):
    """Verifies ROLE_TEACHER league integration, demo recording, eval arena, and 8GB YAML config."""

    def test_zero_teacher_prob_backward_compatible_lazy_init(self) -> None:
        cfg = TrainConfig.from_yaml(REPO_ROOT / "configs" / "train_dev_cpu.yaml")
        self.assertEqual(cfg.league.teacher_prob, 0.0)
        self.assertEqual(cfg.league.teacher_device, "cpu")
        self.assertIn(ROLE_TEACHER, ALL_ROLES)

        lm = UniCardLM(cfg.build_model_config())
        league = OpponentLeague(lm, cfg.league, seed=42)
        self.assertIsNone(league.teacher_registry)

    def test_trainer_with_role_teacher_and_zero_game_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_teacher"
            overrides = [
                "env.batch_size=8",
                "env.max_seq_len=384",
                "env.max_actions=128",
                "env.canonical_games=[doudizhu_54,guandan_108,texas_holdem_nlh_52]",
                "env.fuzzer_pool_size=2",
                "env.fuzzer_ratio=0.30",
                "env.fuzzer_swap_interval=2",
                "env.fuzzer_corpus_dir=null",
                "league.main_self_play_prob=0.25",
                "league.past_snapshot_prob=0.10",
                "league.teacher_prob=0.50",
                "league.risk_perturbed_prob=0.10",
                "league.random_prob=0.05",
                "league.teacher_device=cpu",
                "optim.prefill_steps=6",
                "optim.minibatch_size=8",
                "optim.replay_capacity=512",
                "optim.total_steps=4",
                f"checkpoint.out_dir={run_dir}",
                "checkpoint.save_interval=4",
                "checkpoint.log_interval=2",
            ]
            cfg = TrainConfig.from_yaml(
                REPO_ROOT / "configs" / "train_dev_cpu.yaml",
                overrides=overrides,
            )
            trainer = UniCardTrainer(cfg)
            self.assertIsNotNone(trainer.league.teacher_registry)

            summary = trainer.train(verbose=False)
            self.assertEqual(summary["global_step"], 4)
            self.assertTrue(math.isfinite(summary["last_loss"]))
            self.assertGreater(
                summary["league_role_counts"].get(ROLE_TEACHER, 0),
                0,
                f"ROLE_TEACHER never triggered: {summary['league_role_counts']}",
            )
            self.assertTrue(
                bool(summary["teachers_loaded"]),
                "teachers_loaded summary should be populated when teacher_prob > 0",
            )
            for head_name, seen_cnt in summary["head_grad_seen"].items():
                self.assertGreater(seen_cnt, 0, f"Head {head_name} had no positive gradients")

            # Strict Zero Game-ID check on TransitionRecord & collated minibatch
            sample_recs = trainer.sample_pool.sample_records(min(8, len(trainer.sample_pool)))
            if sample_recs:
                for rec in sample_recs:
                    d = rec.to_tensor_dict()
                    self.assertNotIn("rule_indices", d)
                    self.assertNotIn("rule_name", d)
                    self.assertNotIn("game_id", d)
                collated = collate_transitions(sample_recs)
                self.assertNotIn("rule_indices", collated)
                self.assertNotIn("rule_name", collated)
                self.assertNotIn("game_id", collated)

    def test_generate_demos_and_offline_replay_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            demo_dir = Path(tmp) / "demos"
            run_dir = Path(tmp) / "run_offline_mix"

            demo_summary = generate_teacher_demos(
                demo_dir,
                rules=["doudizhu_54", "guandan_108"],
                episodes_per_rule=2,
                device="cpu",
                seed=20270102,
                shard_size=64,
                batch_size=2,
                max_seq_len=512,
                max_actions=128,
                verbose=False,
            )
            self.assertGreaterEqual(demo_summary["total_episodes"], 4)
            self.assertGreater(demo_summary["total_transitions"], 0)
            self.assertGreater(demo_summary["shards_written"], 0)
            self.assertTrue((demo_dir / "index.jsonl").is_file())

            # Verify Zero Game-ID in raw .pt shards on disk
            shard_files = sorted(demo_dir.glob("shard_*.pt"))
            self.assertGreater(len(shard_files), 0)
            raw_shard = torch.load(shard_files[0], map_location="cpu", weights_only=False)
            self.assertGreater(len(raw_shard["records"]), 0)
            for item in raw_shard["records"][:5]:
                self.assertNotIn("rule_indices", item)
                self.assertNotIn("rule_name", item)
                self.assertNotIn("game_id", item)

            # Verify OfflineReplayDataset seamlessly loads the recorded shards
            ds = OfflineReplayDataset(demo_dir, max_cached_samples=4096, seed=7)
            self.assertFalse(ds.is_empty)
            self.assertEqual(len(ds), demo_summary["total_transitions"])
            for r in ds.records[:10]:
                self.assertFalse(r.is_learner)
                self.assertTrue(r.is_expert_demo)
                self.assertAlmostEqual(r.behavior_log_prob, EXPERT_BEHAVIOR_LOG_PROB, places=5)
                self.assertAlmostEqual(r.policy_log_prob, EXPERT_BEHAVIOR_LOG_PROB, places=5)
                self.assertAlmostEqual(r.reg_log_prob, EXPERT_BEHAVIOR_LOG_PROB, places=5)
            self.assertTrue(any(r.terminal_flag != TERM_NONE for r in ds.records))
            self.assertTrue(any(r.has_vm_twohot for r in ds.records))

            # Train with Stage-1 offline pretrain + Stage-2 50% offline demo mixing
            cfg = TrainConfig.from_yaml(
                REPO_ROOT / "configs" / "train_dev_cpu.yaml",
                overrides=[
                    "env.batch_size=4",
                    "env.max_seq_len=512",
                    "env.max_actions=128",
                    "env.canonical_games=[doudizhu_54,guandan_108]",
                    "env.fuzzer_pool_size=0",
                    "env.fuzzer_ratio=0.0",
                    "optim.prefill_steps=4",
                    "optim.minibatch_size=8",
                    "optim.replay_capacity=256",
                    "optim.total_steps=3",
                    f"offline.dir={demo_dir}",
                    "offline.pretrain_steps=2",
                    "offline.mix_ratio=0.50",
                    f"checkpoint.out_dir={run_dir}",
                    "checkpoint.save_interval=0",
                ],
            )
            trainer = UniCardTrainer(cfg)
            self.assertAlmostEqual(trainer.effective_offline_mix_ratio, 0.50)
            tr_summary = trainer.train(verbose=False)
            self.assertEqual(tr_summary["offline_steps_done"], 2)
            self.assertEqual(tr_summary["online_steps_done"], 1)
            self.assertTrue(math.isfinite(tr_summary["last_loss"]))

    def test_eval_vs_teachers_report_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "eval_teachers.json"
            report = evaluate_against_teachers(
                agent_type="policy",
                checkpoint=None,
                preset="tiny",
                rules=["doudizhu_54", "guandan_108"],
                episodes=1,
                duplicate_deals=False,
                device="cpu",
                teacher_device="cpu",
                seed=20270501,
                max_seq_len=512,
                max_actions=128,
                out_path=out_json,
                verbose=False,
            )
            self.assertTrue(out_json.is_file())
            reloaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(reloaded["per_rule"]), 2)
            by_rule = {r["name"]: r for r in reloaded["per_rule"]}
            self.assertEqual(by_rule["doudizhu_54"]["opponent_teacher"], "douzero_resnet")
            self.assertEqual(by_rule["guandan_108"]["opponent_teacher"], "danlm_v1")
            self.assertEqual(reloaded["overall"]["legal_action_rate"], 1.0)
            self.assertGreaterEqual(reloaded["overall"]["win_rate"], 0.0)
            self.assertLessEqual(reloaded["overall"]["win_rate"], 1.0)
            self.assertEqual(report["overall"]["episodes"], 2)

    def test_rtx5060_8gb_20m_teachers_config_validates(self) -> None:
        cfg_path = REPO_ROOT / "configs" / "train_rtx5060_8gb_20m_teachers.yaml"
        self.assertTrue(cfg_path.is_file())
        cfg = TrainConfig.from_yaml(cfg_path)

        self.assertEqual(cfg.model.preset, "base")
        self.assertTrue(cfg.model.overrides.get("gradient_checkpointing"))
        self.assertTrue(cfg.optim.compile_blocks)
        self.assertEqual(cfg.optim.amp, "bf16")

        self.assertEqual(cfg.env.canonical_games, "all")
        self.assertAlmostEqual(cfg.env.fuzzer_ratio, 0.30)
        self.assertEqual(cfg.env.fuzzer_pool_size, 64)
        self.assertEqual(cfg.env.fuzzer_swap_interval, 120)
        self.assertEqual(cfg.env.batch_size, 128)
        self.assertEqual(cfg.env.max_seq_len, 1024)

        self.assertAlmostEqual(cfg.league.main_self_play_prob, 0.35)
        self.assertAlmostEqual(cfg.league.past_snapshot_prob, 0.25)
        self.assertAlmostEqual(cfg.league.teacher_prob, 0.25)
        self.assertAlmostEqual(cfg.league.risk_perturbed_prob, 0.10)
        self.assertAlmostEqual(cfg.league.random_prob, 0.05)
        self.assertEqual(cfg.league.teacher_device, "cpu")

        self.assertEqual(cfg.offline.dir, ".tmp/scratch/teacher_demos_17g")
        self.assertAlmostEqual(cfg.offline.mix_ratio, 0.15)
        self.assertEqual(cfg.offline.pretrain_steps, 100)
        self.assertAlmostEqual(cfg.env.fuzzer_ratio, 0.30)
        self.assertAlmostEqual(cfg.losses.expert_bc_coef, 0.35)

        self.assertAlmostEqual(cfg.rnad.policy_loss_coef, 1.5)
        self.assertEqual(cfg.rnad.reg_sync_interval, 300)
        self.assertAlmostEqual(cfg.rnad.entropy_coef, 0.02)

        lm_cfg = cfg.build_model_config()
        fl_cfg = cfg.build_fast_leaf_config(lm_cfg)
        lm = UniCardLM(lm_cfg)
        fl = FastLeafHead(fl_cfg)
        self.assertGreaterEqual(lm.num_parameters(), 20_000_000)
        self.assertLessEqual(lm.num_parameters(), 25_000_000)
        self.assertLess(fl.num_parameters(), 400_000)

    def test_expert_bc_loss_separates_from_rnad_and_pulls_out_of_topk(self) -> None:
        from model.unicard_lm import UniCardLMOutput
        from train.losses import compute_rnad_step_losses

        b, a, k, s = 4, 24, 4, 10
        # Chosen action `19` is intentionally outside Stage-2 Top-K `[0, 1, 2, 3]`
        s1_logits = torch.zeros((b, a), dtype=torch.float32, requires_grad=True)
        s2_logits = torch.zeros((b, k), dtype=torch.float32, requires_grad=True)
        val_logits = torch.zeros((b, s, 51), dtype=torch.float32, requires_grad=True)
        top_idx = torch.arange(k, dtype=torch.long).unsqueeze(0).expand(b, k)
        top_valid = torch.ones((b, k), dtype=torch.bool)

        out = UniCardLMOutput(
            hidden=torch.zeros((b, 2, 8), dtype=torch.float32),
            z_root=torch.zeros((b, 8), dtype=torch.float32),
            value_logits=val_logits,
            stage1_logits=s1_logits,
            stage2_logits=s2_logits,
            top_indices=top_idx,
            top_valid_mask=top_valid,
        )
        chosen = torch.tensor([19, 2, 19, 1], dtype=torch.long)
        res = compute_rnad_step_losses(
            out,
            chosen_actions=chosen,
            behavior_log_probs=torch.full((b,), -0.05),
            reg_action_log_probs=torch.full((b,), -0.05),
            advantages=torch.tensor([-100.0, -50.0, 20.0, -10.0]),
            value_targets_rel=torch.zeros((b, s)),
            rule_num_seats=torch.full((b,), 3, dtype=torch.long),
            unit_stakes=torch.ones((b,)),
            is_learner_mask=torch.zeros((b,), dtype=torch.bool),
            is_expert_demo_mask=torch.ones((b,), dtype=torch.bool),
            expert_bc_coef=0.6,
            expert_bc_label_smoothing=0.03,
        )
        self.assertGreater(float(res["loss_bc"].item()), 0.0)
        self.assertAlmostEqual(float(res["kl_to_reg"]), 0.0)
        self.assertAlmostEqual(float(res["expert_fraction"]), 1.0)
        self.assertAlmostEqual(float(res["learner_fraction"]), 0.0)
        res["loss_rnad"].backward()
        assert s1_logits.grad is not None and s2_logits.grad is not None
        # Gradient on out-of-Top-K expert action 19 must be strictly negative (increases logit)
        self.assertLess(float(s1_logits.grad[0, 19].item()), 0.0)
        # Gradient on in-Top-K expert action 2 must also be strictly negative
        self.assertLess(float(s2_logits.grad[1, 2].item()), 0.0)

    def test_dedicated_teacher_guard_protects_fuzzer_and_unrelated_rules(self) -> None:
        from teachers.registry import ExternalTeacherRegistry

        reg = ExternalTeacherRegistry(device="cpu", enable_neural_teachers=False)
        for matched in (
            "doudizhu_54",
            "doudizhu_huanle_54",
            "guandan_108",
            "mahjong_136",
            "mahjong_sichuan_108",
            "tractor_108",
            "texas_holdem_nlh_52",
        ):
            self.assertTrue(reg.has_dedicated_teacher(matched), matched)
            self.assertIsNotNone(reg.get_teacher_for_rule(matched, allow_fallback=False))
        for unmatched in (
            "fuzzer_shedding_0001",
            "0003_betting_showdown_19bfe456753dc380",
            "gomoku_9x9",
            "blackjack_52",
            "uno_108",
            "",
        ):
            self.assertFalse(reg.has_dedicated_teacher(unmatched), unmatched)
            self.assertIsNone(reg.get_teacher_for_rule(unmatched, allow_fallback=False))


if __name__ == "__main__":
    unittest.main()
