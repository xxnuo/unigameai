"""End-to-end cross-module integration tests for the full UniGameAI training stack:

    fuzzer (train + disjoint eval_holdout)
      -> model (UniCardLM + FastLeafHead)
      -> train (preflight -> offline record -> R-NaD train -> latest.pt -> resume)
      -> search (load_agent_from_checkpoint("latest.pt", "ismcts")
                 -> EvalArena on canonical games + unseen eval_holdout Fuzzer rules)

Also validates all production YAML configs (`train_dev_cpu.yaml`, `train_single_gpu_20m.yaml`,
`train_multi_gpu_30m.yaml`) for schema integrity, exact model parameter budgets, and memory estimates.
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import torch

from fuzzer.generators import FAMILIES, SPLIT_EVAL_HOLDOUT, SPLIT_TRAIN
from fuzzer.pool import FuzzerCorpus, RulePoolManager
from fuzzer.vm_bridge import get_vm_lib
from model.fast_leaf import FastLeafHead
from model.unicard_lm import UniCardLM
from search.agents import load_agent_from_checkpoint
from search.arena import ArenaConfig, EvalArena
from search.is_mcts import SearchBudgetConfig
from train.config import TrainConfig
from train.trainer import UniCardTrainer, estimate_memory_budget_mb

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"


class TestEndToEndTrainingPipeline(unittest.TestCase):
    """Cross-module contract tests spanning `fuzzer -> model -> train -> search`."""

    def test_fuzzer_train_resume_and_search_eval_contract(self) -> None:
        """Verifies real checkpoint handoff from `UniCardTrainer` into `search.EvalArena`
        across both canonical games and unseen `eval_holdout` Fuzzer synthetic rules."""
        bridge = get_vm_lib()
        pool_mgr = RulePoolManager(bridge=bridge)

        with tempfile.TemporaryDirectory(prefix="unigame_e2e_") as tmp_dir:
            root = Path(tmp_dir)
            train_corpus_dir = root / "fuzzer_train"
            eval_corpus_dir = root / "fuzzer_eval_holdout"
            offline_dir = root / "offline_replay"
            ckpt_dir = root / "checkpoints"

            # 1. Generate strictly disjoint train & eval_holdout Fuzzer corpora covering all 4 families
            train_corpus = pool_mgr.generate_corpus(
                count=4,
                split=SPLIT_TRAIN,
                base_seed=20270101,
                balanced=True,
                probe_episodes=8,
                max_actions_cap=4096,
            )
            train_corpus.save(train_corpus_dir)

            eval_corpus = pool_mgr.generate_corpus(
                count=4,
                split=SPLIT_EVAL_HOLDOUT,
                base_seed=20270501,
                balanced=True,
                exclude_checksums=train_corpus.checksums(),
                probe_episodes=8,
                max_actions_cap=4096,
            )
            eval_corpus.save(eval_corpus_dir)

            self.assertEqual(set(train_corpus.summary()["family_distribution"]), set(FAMILIES))
            self.assertEqual(set(eval_corpus.summary()["family_distribution"]), set(FAMILIES))
            self.assertTrue(train_corpus.checksums().isdisjoint(eval_corpus.checksums()))

            # Reload from `.ugbc v2` disk archive to verify round-trip serialization
            reloaded_eval = FuzzerCorpus.load(eval_corpus_dir, bridge=bridge)
            self.assertEqual(len(reloaded_eval.entries), 4)
            self.assertTrue(train_corpus.checksums().isdisjoint(reloaded_eval.checksums()))

            # 2. Configure compact CPU training run using canonical + train Fuzzer corpus
            cfg = TrainConfig.from_yaml(
                CONFIGS_DIR / "train_dev_cpu.yaml",
                overrides=[
                    "env.batch_size=8",
                    "env.max_seq_len=384",
                    "env.max_actions=96",
                    f"env.fuzzer_corpus_dir={train_corpus_dir}",
                    "env.fuzzer_pool_size=4",
                    "env.fuzzer_swap_interval=3",
                    "env.canonical_games=doudizhu_54,texas_holdem_nlh_52,mahjong_136",
                    f"offline.dir={offline_dir}",
                    "offline.pretrain_steps=2",
                    "offline.mix_ratio=0.10",
                    f"checkpoint.out_dir={ckpt_dir}",
                    "checkpoint.save_interval=6",
                    "checkpoint.log_interval=2",
                    "optim.prefill_steps=8",
                    "optim.minibatch_size=8",
                    "optim.warmup_steps=2",
                    "optim.total_steps=6",
                    "rnad.reg_sync_interval=3",
                    "league.snapshot_interval=3",
                ],
            )

            # 2a. Record offline replay shards
            rec_trainer = UniCardTrainer(cfg)
            rec_summary = rec_trainer.record_offline_dataset(offline_dir, steps=16, shard_size=64)
            self.assertGreater(rec_summary["written_transitions"], 0)
            self.assertGreaterEqual(rec_summary["shards_written"], 1)

            # 2b. Preflight gate check
            pre_trainer = UniCardTrainer(cfg)
            pre_report = pre_trainer.run_preflight(steps=2, verify_canonical=False)
            self.assertEqual(pre_report["status"], "PASS", f"Preflight failed: {pre_report}")
            self.assertTrue(pre_report["checks"]["all_five_heads_grad_positive"])
            self.assertTrue(pre_report["checks"]["sinkhorn_under_1e2"])

            # 2c. Train (Stage-1 offline pretrain + Stage-2 online R-NaD + League + Fuzzer swap)
            trainer = UniCardTrainer(cfg)
            train_summary = trainer.train(max_steps=6, verbose=False)
            self.assertEqual(train_summary["global_step"], 6)
            self.assertEqual(train_summary["offline_steps_done"], 2)
            self.assertEqual(train_summary["online_steps_done"], 4)
            self.assertTrue(math.isfinite(train_summary["last_loss"]))
            self.assertLess(train_summary["max_sinkhorn_row_err"], 1e-2)
            self.assertLess(train_summary["max_sinkhorn_col_err"], 1e-2)
            self.assertGreaterEqual(train_summary["fuzzer_swaps_total"], 1)

            latest_ckpt = ckpt_dir / "latest.pt"
            self.assertTrue(latest_ckpt.is_file())
            self.assertTrue((ckpt_dir / "metrics.jsonl").is_file())
            self.assertTrue((ckpt_dir / "metrics.csv").is_file())

            # 3. Verify seamless checkpoint resume from `latest.pt`
            resume_cfg = cfg.apply_overrides([f"checkpoint.resume_path={latest_ckpt}"])
            resumed_trainer = UniCardTrainer(resume_cfg)
            self.assertEqual(resumed_trainer.global_step, 6)
            resumed_summary = resumed_trainer.train(max_steps=9, verbose=False)
            self.assertEqual(resumed_summary["global_step"], 9)
            self.assertEqual(resumed_summary["offline_steps_done"], 0)
            self.assertEqual(resumed_summary["online_steps_done"], 3)

            ckpt_payload = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
            self.assertEqual(int(ckpt_payload["step"]), 9)

            # 4. Load real trained checkpoint directly into `search.load_agent_from_checkpoint`
            budget = SearchBudgetConfig(
                w_l2=4,
                w_l3=8,
                l2_budget_s=0.08,
                l3_budget_s=0.15,
                hard_timeout_s=1.0,
                l2_max_sims=32,
                l3_max_sims=64,
                seed=20270101,
            )
            hero, hero_meta = load_agent_from_checkpoint(
                latest_ckpt,
                agent_type="ismcts",
                device="cpu",
                budget_config=budget,
                seed=20270101,
                name="ismcts_trained",
            )
            self.assertEqual(hero_meta["source"], "checkpoint")
            self.assertEqual(hero_meta["step"], 9)
            self.assertTrue(hero_meta["has_fast_leaf_weights"])

            opponent, _ = load_agent_from_checkpoint(
                None,
                agent_type="random",
                seed=20270199,
                name="random_opp",
            )

            # 5. Evaluate on canonical games + unseen eval_holdout Fuzzer rules via EvalArena
            holdout_subset = FuzzerCorpus(
                split=reloaded_eval.split,
                base_seed=reloaded_eval.base_seed,
                entries=reloaded_eval.entries[:2],
                stats=reloaded_eval.stats,
            )
            arena = EvalArena(
                config=ArenaConfig(
                    episodes_per_rule=1,
                    duplicate_deals=True,
                    max_steps_per_episode=160,
                    max_seq_len=512,
                    max_actions=128,
                    base_seed=20270101,
                    hard_timeout_s=budget.hard_timeout_s,
                    enforce_hard_timeout=True,
                )
            )
            report = arena.evaluate(
                hero,
                opponent,
                canonical_games=("doudizhu_54", "texas_holdem_nlh_52"),
                holdout_corpus=holdout_subset,
            )

            ov = report["overall"]
            self.assertEqual(ov["num_rules"], 4)
            self.assertGreater(ov["episodes"], 0)
            self.assertEqual(ov["legal_action_rate"], 1.0)
            self.assertEqual(ov["illegal_decisions"], 0)
            self.assertEqual(ov["zero_sum_failures"], 0)
            self.assertLessEqual(ov["max_zero_sum_error"], 1e-2)
            self.assertTrue(ov["hard_timeout_passed"])
            self.assertLessEqual(ov["latency_s"]["max"], budget.hard_timeout_s)

            # Unseen eval_holdout rules must trigger L3 automatically (never L1 or L2)
            hf = report["holdout_fuzzer"]
            self.assertIsNotNone(hf)
            self.assertEqual(hf["num_rules"], 2)
            self.assertEqual(hf["legal_action_rate"], 1.0)
            self.assertEqual(hf["zero_sum_failures"], 0)
            self.assertGreater(hf["level_counts"]["L3"], 0)
            self.assertEqual(hf["level_counts"]["L1"], 0)
            self.assertEqual(hf["level_counts"]["L2"], 0)

    def test_production_yaml_configs_and_model_specs(self) -> None:
        """Validates all three YAML configs (`dev_cpu`, `single_gpu_20m`, `multi_gpu_30m`),
        exact parameter counts, `< 0.22M FastLeafHead`, and memory budget estimates."""
        expectations = [
            ("train_dev_cpu.yaml", "tiny", 1_000_000, 1_500_000, "none", "cpu"),
            ("train_rtx5060_8gb_20m.yaml", "base", 21_000_000, 21_500_000, "bf16", "auto"),
            ("train_single_gpu_20m.yaml", "base", 21_000_000, 21_500_000, "bf16", "auto"),
            ("train_multi_gpu_30m.yaml", "large", 27_500_000, 28_500_000, "bf16", "auto"),
        ]

        for filename, expected_preset, min_p, max_p, expected_amp, expected_dev in expectations:
            with self.subTest(config=filename):
                cfg = TrainConfig.from_yaml(CONFIGS_DIR / filename)
                self.assertEqual(cfg.model.preset, expected_preset)
                self.assertEqual(cfg.optim.amp, expected_amp)
                self.assertEqual(cfg.optim.device, expected_dev)
                self.assertTrue(cfg.env.permute_symmetry)
                self.assertTrue(0.30 <= cfg.env.fuzzer_ratio <= 0.50)
                self.assertAlmostEqual(cfg.offline.mix_ratio, 0.10, places=4)

                lm_cfg = cfg.build_model_config()
                fl_cfg = cfg.build_fast_leaf_config(lm_cfg)
                lm = UniCardLM(lm_cfg)
                fl = FastLeafHead(fl_cfg)

                n_lm = lm.num_parameters()
                n_fl = fl.num_parameters()
                self.assertGreaterEqual(n_lm, min_p)
                self.assertLessEqual(n_lm, max_p)
                self.assertLess(n_fl, 220_000)

                if expected_preset in ("base", "large"):
                    self.assertTrue(15_000_000 <= n_lm <= 30_000_000)

                amp_dtype = torch.bfloat16 if expected_amp == "bf16" else None
                mem = estimate_memory_budget_mb(lm, fl, cfg, amp_dtype)
                self.assertGreater(mem["estimated_total_mb"], 0.0)
                self.assertTrue(math.isfinite(mem["estimated_total_mb"]))


if __name__ == "__main__":
    unittest.main()
