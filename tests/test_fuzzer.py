"""Unit & integration tests for Phase 1 (`fuzzer/` multi-paradigm procedural rule generator & pool)."""

from __future__ import annotations

import math
from pathlib import Path
import random
import tempfile
import unittest

from fuzzer.cli import main as cli_main
from fuzzer.generators import (
    FAMILIES,
    FAMILY_BETTING_SHOWDOWN,
    FAMILY_PARTITION_DRAW,
    FAMILY_SHEDDING,
    FAMILY_TRICK_TAKING,
    SPLIT_EVAL_HOLDOUT,
    SPLIT_TRAIN,
    derive_seed,
    synthesize_for_split,
    synthesize_rule_spec,
)
from fuzzer.pool import (
    CanonicalRuleLibrary,
    FuzzerCorpus,
    LiveFuzzerFeeder,
    RulePoolManager,
)
from fuzzer.vm_bridge import (
    FUSED_FLAG_ALL,
    REPO_ROOT,
    MultiRuleVectorizedEnv,
    VectorizedUniGameEnv,
    canonical_game_names,
    compile_rule_spec,
    get_vm_lib,
)

SCRATCH_DIR = REPO_ROOT / ".tmp" / "scratch"
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)


class TestFuzzerGeneratorsAndPool(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bridge = get_vm_lib()
        cls.manager = RulePoolManager(bridge=cls.bridge)

    def test_canonical_17_library_and_cache(self) -> None:
        names = canonical_game_names()
        self.assertEqual(len(names), 17, f"Expected 17 canonical games, got {names}")
        for huanle_name in (
            "doudizhu_huanle_54",
            "doudizhu_noshuffle_54",
            "doudizhu_laizi_54",
        ):
            self.assertIn(huanle_name, names)
        with tempfile.TemporaryDirectory(dir=SCRATCH_DIR) as tmp:
            lib = CanonicalRuleLibrary(cache_dir=tmp, bridge=self.bridge)
            entries = lib.entries(verify=True)
            self.assertEqual(len(entries), 17)
            self.assertEqual(len({e.checksum64 for e in entries}), 17)
            entry_names = {e.name for e in entries}
            for huanle_name in (
                "doudizhu_huanle_54",
                "doudizhu_noshuffle_54",
                "doudizhu_laizi_54",
            ):
                self.assertIn(huanle_name, entry_names)
            # Reload from disk cache and verify exact checksums match
            lib2 = CanonicalRuleLibrary(cache_dir=tmp, bridge=self.bridge)
            entries2 = lib2.entries(verify=False)
            self.assertEqual([e.checksum64 for e in entries], [e.checksum64 for e in entries2])

    def test_four_families_independent_fuzz_safe_and_zero_sum_rollout(self) -> None:
        samples_per_family = 6
        for fam in FAMILIES:
            admitted = 0
            rng = random.Random(derive_seed(SPLIT_TRAIN, 20270555, FAMILIES.index(fam) * 1000))
            for idx in range(samples_per_family):
                got_fam, spec = synthesize_rule_spec(rng, family=fam)
                self.assertEqual(got_fam, fam)
                rule = compile_rule_spec(
                    spec,
                    virtual_name=f"test_{fam}_{idx}.json",
                    bridge=self.bridge,
                )
                ok = rule.verify_fuzz_safe(probe_episodes=8, max_actions_cap=4096)
                self.assertTrue(
                    ok,
                    f"Family '{fam}' sample {idx} ({spec['title']}) failed verify_fuzz_safe",
                )
                admitted += 1

                # Multi-step VectorizedUniGameEnv rollout checking conservation, legality & zero-sum rewards
                env = VectorizedUniGameEnv(
                    rule,
                    batch_size=4,
                    seed=100 + idx,
                    max_seq_len=1024,
                    max_actions=256,
                )
                env.encode_all(flags=FUSED_FLAG_ALL)
                n_seats = rule.num_seats
                for st_i in range(40):
                    acts = [
                        (st_i * 7 + slot) % max(1, int(env.num_legal_buf[slot]))
                        for slot in range(env.batch_size)
                    ]
                    env.step_and_encode(acts, auto_reset=True, flags=FUSED_FLAG_ALL)
                    for slot in range(env.batch_size):
                        self.assertGreaterEqual(int(env.num_legal_buf[slot]), 1)
                        if int(env.dones_buf[slot]) != 0:
                            base = slot * 10
                            seat_rewards = [float(env.rewards_buf[base + s]) for s in range(n_seats)]
                            for r in seat_rewards:
                                self.assertTrue(math.isfinite(r))
                            # Strict zero-sum check:
                            # - For shedding / trick_taking / betting_showdown, pot is always awarded on
                            #   terminal (or truncated -> 0), so sum(seat_rewards) == 0.0.
                            # - For partition_draw, empty-wall draw with no tenpai leaves ante*num_seats in pot.
                            r_sum = sum(seat_rewards)
                            if fam == FAMILY_PARTITION_DRAW and spec["money"].get("ante_to_pot", False):
                                pot_carry = float(int(spec["money"]["ante"]) * n_seats)
                                self.assertTrue(
                                    abs(r_sum) < 1e-2 or abs(r_sum + pot_carry) < 1e-2,
                                    msg=f"{fam} sample {idx} unexpected terminal sum {r_sum} (rewards={seat_rewards})",
                                )
                            else:
                                self.assertAlmostEqual(
                                    r_sum,
                                    0.0,
                                    places=2,
                                    msg=f"{fam} sample {idx} non-zero-sum terminal rewards: {seat_rewards}",
                                )
            self.assertEqual(admitted, samples_per_family)

    def test_family_card_and_seat_bounds(self) -> None:
        bounds = {
            FAMILY_SHEDDING: ((2, 6), (24, 120)),
            FAMILY_TRICK_TAKING: ((2, 6), (32, 108)),
            FAMILY_PARTITION_DRAW: ((2, 4), (36, 136)),
            FAMILY_BETTING_SHOWDOWN: ((2, 6), (21, 52)),
        }
        for fam, ((min_s, max_s), (min_c, max_c)) in bounds.items():
            for idx in range(12):
                _, spec = synthesize_for_split(SPLIT_TRAIN, idx, base_seed=999, family=fam)
                n_seats = int(spec["num_seats"])
                n_cards = sum(int(c["count"]) for c in spec["cards"])
                self.assertGreaterEqual(n_seats, min_s, f"{fam} seats too small")
                self.assertLessEqual(n_seats, max_s, f"{fam} seats too large")
                self.assertGreaterEqual(n_cards, min_c, f"{fam} cards too few: {n_cards}")
                self.assertLessEqual(n_cards, max_c, f"{fam} cards too many: {n_cards}")

    def test_split_isolation_and_zero_checksum_overlap(self) -> None:
        # Even with identical base_seed, train and eval_holdout must derive disjoint seeds & checksums
        self.assertNotEqual(
            derive_seed(SPLIT_TRAIN, 12345, 0),
            derive_seed(SPLIT_EVAL_HOLDOUT, 12345, 0),
        )
        # Deterministic replay check
        f1, s1 = synthesize_for_split(SPLIT_TRAIN, 3, base_seed=777, family=FAMILY_SHEDDING)
        f2, s2 = synthesize_for_split(SPLIT_TRAIN, 3, base_seed=777, family=FAMILY_SHEDDING)
        self.assertEqual(f1, f2)
        self.assertEqual(s1, s2)

        mgr = RulePoolManager(bridge=self.bridge)
        train_corpus = mgr.generate_corpus(
            12, split=SPLIT_TRAIN, base_seed=20270101, probe_episodes=8
        )
        eval_corpus = mgr.generate_corpus(
            8, split=SPLIT_EVAL_HOLDOUT, base_seed=20270101, probe_episodes=8
        )
        canon_cks = mgr.canonical.checksums()
        train_cks = train_corpus.checksums()
        eval_cks = eval_corpus.checksums()

        self.assertEqual(len(train_cks), 12)
        self.assertEqual(len(eval_cks), 8)
        self.assertTrue(train_cks.isdisjoint(eval_cks))
        self.assertTrue(train_cks.isdisjoint(canon_cks))
        self.assertTrue(eval_cks.isdisjoint(canon_cks))
        # Balanced coverage across all 4 families
        self.assertEqual(set(train_corpus.summary()["family_distribution"].keys()), set(FAMILIES))
        self.assertEqual(set(eval_corpus.summary()["family_distribution"].keys()), set(FAMILIES))

    def test_ugbc_v2_save_and_reload_consistency(self) -> None:
        mgr = RulePoolManager(bridge=self.bridge)
        corpus = mgr.generate_corpus(8, split=SPLIT_TRAIN, base_seed=20270202, probe_episodes=8)
        with tempfile.TemporaryDirectory(dir=SCRATCH_DIR) as tmp:
            manifest_path = corpus.save(tmp)
            self.assertTrue(manifest_path.is_file())
            ugbc_files = list(Path(tmp).glob("*.ugbc"))
            self.assertEqual(len(ugbc_files), 8)

            reloaded = FuzzerCorpus.load(tmp, bridge=self.bridge, verify=True)
            self.assertEqual(len(reloaded), len(corpus))
            self.assertEqual(reloaded.split, corpus.split)
            for orig, rel in zip(corpus.entries, reloaded.entries):
                self.assertEqual(orig.checksum64, rel.checksum64)
                self.assertEqual(orig.family, rel.family)
                self.assertEqual(orig.num_seats, rel.num_seats)
                self.assertEqual(orig.num_types, rel.num_types)
                self.assertEqual(orig.total_cards, rel.total_cards)
                self.assertEqual(orig.compiled.rule_probe, rel.compiled.rule_probe)

    def test_live_fuzzer_feeder_hot_swap_with_multirule_env(self) -> None:
        mgr = RulePoolManager(bridge=self.bridge)
        init_corpus = mgr.generate_corpus(4, split=SPLIT_TRAIN, base_seed=20270303, probe_episodes=8)
        rules, weights, _ = mgr.build_training_mix(
            canonical_names=["doudizhu_54", "texas_holdem_nlh_52"],
            fuzzer_corpus=init_corpus,
            fuzzer_ratio=0.5,
        )
        env = MultiRuleVectorizedEnv(
            rules,
            weights,
            batch_size=12,
            seed=2027,
            max_seq_len=1024,
            max_actions=256,
        )
        env.encode_all(flags=FUSED_FLAG_ALL)

        exclude = mgr.canonical.checksums() | init_corpus.checksums()
        with LiveFuzzerFeeder(
            base_seed=20270888,
            exclude_checksums=exclude,
            buffer_size=4,
            bridge=self.bridge,
        ) as feeder:
            # Step, hot-swap existing fuzzer slot, step, append new fuzzer slot, step!
            for step in range(30):
                acts = [
                    (step + i) % max(1, int(env.num_legal_buf[i]))
                    for i in range(env.batch_size)
                ]
                env.step_and_encode(acts, auto_reset=True, flags=FUSED_FLAG_ALL)
                if step == 10:
                    swapped_entry = feeder.swap_once(env, pool_idx=2, weight=weights[2], timeout=2.0)
                    self.assertNotIn(swapped_entry.checksum64, exclude)
                    self.assertEqual(env.rules[2].checksum64, swapped_entry.checksum64)
                elif step == 20:
                    appended_entry = feeder.swap_once(env, pool_idx=env.num_rules, weight=0.1, timeout=2.0)
                    self.assertNotIn(appended_entry.checksum64, exclude)
                    self.assertEqual(env.rules[-1].checksum64, appended_entry.checksum64)
            st = feeder.stats()
            self.assertGreaterEqual(st["generated"], 2)
            self.assertGreaterEqual(st["admitted"], 2)
            self.assertEqual(st["swapped"], 2)

    def test_cli_generate_and_inspect(self) -> None:
        with tempfile.TemporaryDirectory(dir=SCRATCH_DIR) as tmp:
            out_dir = Path(tmp) / "cli_corpus"
            rc_gen = cli_main(
                [
                    "generate",
                    "--count",
                    "8",
                    "--split",
                    "train",
                    "--out",
                    str(out_dir),
                    "--seed",
                    "20270404",
                ]
            )
            self.assertEqual(rc_gen, 0)
            rc_ins = cli_main(["inspect", "--dir", str(out_dir), "--steps", "8", "--batch-size", "8"])
            self.assertEqual(rc_ins, 0)


if __name__ == "__main__":
    unittest.main()
