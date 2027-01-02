"""Comprehensive unit & strength tests for external multi-model teachers (`teachers/`)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
import sys
import time
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
VM_PY_DIR = REPO_ROOT / "vm" / "python"
if str(VM_PY_DIR) not in sys.path:
    sys.path.insert(0, str(VM_PY_DIR))

import unigame_vm as vm

from teachers import (
    ClimbingTrickExpert,
    DanLMTeacher,
    DouZeroResNetTeacher,
    DoudizhuHeuristicPro,
    ExternalTeacher,
    ExternalTeacherRegistry,
    HoldemEquityExpert,
    MahjongShantenExpert,
    clear_prefix_cache,
    decode_slot_observation,
    extract_legal_indices,
)

GAMES_DIR = REPO_ROOT / "vm" / "games"


def _play_symmetric_match(
    rule_name: str,
    teacher: ExternalTeacher,
    *,
    num_games: int = 24,
    seed: int = 2027,
    permute_symmetry: bool = True,
    max_steps_per_game: int = 400,
    team_seats_fn=None,
) -> dict[str, float]:
    """Runs symmetric seat-rotated episodes of `teacher` vs uniform random legal opponent.

    For 2v2 team games (`guandan_108`, `tractor_108`), `team_seats_fn` assigns teacher to a team
    of 2 alternating seats (`{0, 2}` vs `{1, 3}`) rotated every episode so both sides are balanced.
    For 3p/4p individual/pivot games, teacher rotates across every seat index evenly.
    """
    rule = vm.CompiledGameRule(GAMES_DIR / f"{rule_name}.ts")
    n_seats = rule.num_seats
    env = vm.VectorizedUniGameEnv(
        rule,
        batch_size=1,
        seed=seed,
        max_seq_len=2048,
        max_actions=256,
        permute_symmetry=permute_symmetry,
    )
    rng = random.Random(seed)

    total_reward = 0.0
    wins = 0
    draws = 0
    losses = 0
    teacher_steps = 0
    teacher_time_s = 0.0

    for g in range(num_games):
        env.reset(seed=seed + g * 1009)
        env.encode_all()
        views = env.torch_views()

        if team_seats_fn is not None:
            teacher_seats = set(team_seats_fn(g, n_seats))
        else:
            teacher_seats = {g % n_seats}

        for _ in range(max_steps_per_game):
            cur = int(views["current_seat"][0])
            legal_ids = extract_legal_indices(views, 0)
            if cur in teacher_seats:
                t0 = time.perf_counter()
                act = teacher.select_action(views, 0, rule_name=rule_name)
                teacher_time_s += time.perf_counter() - t0
                teacher_steps += 1
                assert act in legal_ids, f"Illegal action {act} not in {legal_ids} for {rule_name}"
            else:
                act = rng.choice(legal_ids)

            env.step_and_encode([act], auto_reset=False)
            views = env.torch_views()
            if int(views["dones"][0]) != 0:
                rews = [float(views["rewards"][0, s]) for s in range(n_seats)]
                mean_t_rew = sum(rews[s] for s in teacher_seats) / len(teacher_seats)
                total_reward += mean_t_rew
                if mean_t_rew > 1e-6:
                    wins += 1
                elif mean_t_rew < -1e-6:
                    losses += 1
                else:
                    draws += 1
                break

    played = max(1, wins + draws + losses)
    return {
        "played": float(played),
        "wins": float(wins),
        "draws": float(draws),
        "losses": float(losses),
        "win_rate": wins / played,
        "non_loss_rate": (wins + 0.5 * draws) / played,
        "mean_reward": total_reward / played,
        "avg_ms_per_step": (teacher_time_s * 1000.0) / max(1, teacher_steps),
        "teacher_steps": float(teacher_steps),
    }


class TestObsDecoder(unittest.TestCase):
    """Verifies lossless CARD_DEF & observation decoding under both permute_symmetry=True and False."""

    DECODER_RULES = (
        "doudizhu_54",
        "mahjong_136",
        "texas_holdem_nlh_52",
        "guandan_108",
        "tractor_108",
    )

    def test_lossless_card_def_and_conservation_both_symmetry_modes(self) -> None:
        clear_prefix_cache()
        for rname in self.DECODER_RULES:
            rule = vm.CompiledGameRule(GAMES_DIR / f"{rname}.ts")
            decoded_by_mode = {}
            for perm in (False, True):
                env = vm.VectorizedUniGameEnv(
                    rule,
                    batch_size=2,
                    seed=123,
                    max_seq_len=2048,
                    max_actions=256,
                    permute_symmetry=perm,
                )
                env.encode_all()
                views = env.torch_views()
                dec = decode_slot_observation(views, 0)
                decoded_by_mode[perm] = dec

                # Exact card table & deck conservation
                self.assertEqual(dec.num_seats, rule.num_seats, rname)
                self.assertEqual(len(dec.tok_to_card), rule.num_types, rname)
                self.assertEqual(sum(ci.count for ci in dec.tok_to_card.values()), rule.total_cards, rname)

                # Hand conservation
                self.assertEqual(dec.self_hand_total, dec.seat_hand_counts[0], rname)
                self.assertGreater(dec.self_hand_total, 0, rname)

                # Legal actions exact count & card info resolution
                num_legal = int(views["num_legal"][0])
                self.assertEqual(len(dec.legal_actions), num_legal, rname)
                for a in dec.legal_actions:
                    self.assertEqual(sum(cnt for _, cnt in a.card_pairs), a.total_cards, rname)
                    self.assertEqual(sum(cnt for _, _, _, cnt in a.cards_info), a.total_cards, rname)

            # Compare invariant `(rank, coords, score, count)` multiset across permute_symmetry=False vs True!
            sig_false = Counter(
                (ci.rank, ci.coords, ci.score, ci.count)
                for ci in decoded_by_mode[False].tok_to_card.values()
            )
            sig_true = Counter(
                (ci.rank, ci.coords, ci.score, ci.count)
                for ci in decoded_by_mode[True].tok_to_card.values()
            )
            self.assertEqual(sig_false, sig_true, f"CARD_DEF invariant mismatch on {rname}")

            # Verify same seed produces identical hand rank multiset under both symmetry modes!
            hand_ranks_false = Counter()
            for ctok, cnt in decoded_by_mode[False].self_hand.items():
                hand_ranks_false[decoded_by_mode[False].tok_to_card[ctok].rank] += cnt
            hand_ranks_true = Counter()
            for ctok, cnt in decoded_by_mode[True].self_hand.items():
                hand_ranks_true[decoded_by_mode[True].tok_to_card[ctok].rank] += cnt
            self.assertEqual(hand_ranks_false, hand_ranks_true, f"Hand rank multiset mismatch on {rname}")

    def test_decoder_speed_with_prefix_cache(self) -> None:
        rule = vm.CompiledGameRule(GAMES_DIR / "doudizhu_54.ts")
        env = vm.VectorizedUniGameEnv(
            rule, batch_size=1, seed=99, max_seq_len=2048, max_actions=256, permute_symmetry=True
        )
        env.encode_all()
        views = env.torch_views()
        # Warm cache
        _ = decode_slot_observation(views, 0)
        n_iters = 200
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = decode_slot_observation(views, 0)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
        self.assertLess(avg_ms, 2.0, f"decode_slot_observation too slow: {avg_ms:.3f}ms")


class TestTeachersLegalityAndFallbacks(unittest.TestCase):
    """Tests 100% legality across all classic games, registry routing, and weight-missing fallbacks."""

    def test_all_games_100pct_legal_both_symmetry_modes(self) -> None:
        registry = ExternalTeacherRegistry(device="cpu")
        all_game_files = sorted(GAMES_DIR.glob("*.ts"))
        self.assertGreaterEqual(len(all_game_files), 14)

        for gf in all_game_files:
            rname = gf.stem
            rule = vm.CompiledGameRule(gf)
            for perm in (False, True):
                env = vm.VectorizedUniGameEnv(
                    rule,
                    batch_size=1,
                    seed=31415,
                    max_seq_len=2048,
                    max_actions=256,
                    permute_symmetry=perm,
                )
                env.encode_all()
                views = env.torch_views()
                for _ in range(25):
                    legal_ids = extract_legal_indices(views, 0)
                    act = registry.select_action(rname, views, 0)
                    self.assertIn(
                        act,
                        legal_ids,
                        f"Illegal action {act} on {rname} (perm={perm}) from {registry.get_teacher_for_rule(rname).name}",
                    )
                    env.step_and_encode([act], auto_reset=True)
                    views = env.torch_views()

    def test_douzero_and_danlm_missing_weights_graceful_fallback(self) -> None:
        dz_no_w = DouZeroResNetTeacher(repo_dir="/nonexistent/douzero_dir_xyz")
        self.assertFalse(dz_no_w.is_weights_loaded)

        dlm_no_w = DanLMTeacher(ckpt_path="/nonexistent/danlm_ckpt_xyz.pt")
        self.assertFalse(dlm_no_w.is_weights_loaded)

        # Must run cleanly with 100% legal moves on doudizhu_54 and guandan_108
        for rname, teacher in (("doudizhu_54", dz_no_w), ("guandan_108", dlm_no_w)):
            rule = vm.CompiledGameRule(GAMES_DIR / f"{rname}.ts")
            env = vm.VectorizedUniGameEnv(
                rule, batch_size=1, seed=77, max_seq_len=2048, max_actions=256, permute_symmetry=True
            )
            env.encode_all()
            views = env.torch_views()
            for _ in range(30):
                legal_ids = extract_legal_indices(views, 0)
                act = teacher.select_action(views, 0, rule_name=rname)
                self.assertIn(act, legal_ids)
                env.step_and_encode([act], auto_reset=True)
                views = env.torch_views()

    def test_registry_enable_disable_and_summary(self) -> None:
        reg = ExternalTeacherRegistry(enable_neural_teachers=False)
        self.assertIsInstance(reg.get_teacher_for_rule("doudizhu_54"), DoudizhuHeuristicPro)
        self.assertIsInstance(reg.get_teacher_for_rule("mahjong_136"), MahjongShantenExpert)
        self.assertIsInstance(reg.get_teacher_for_rule("texas_holdem_nlh_52"), HoldemEquityExpert)
        self.assertIsInstance(reg.get_teacher_for_rule("tractor_108"), ClimbingTrickExpert)
        self.assertIn("ExternalTeacherRegistry", reg.summary())


class TestTeachersRealStrengthVsRandom(unittest.TestCase):
    """Symmetric seat-swapped strength benchmarks vs RandomLegalAgent under permute_symmetry=True."""

    def test_doudizhu_heuristic_pro_crushes_random(self) -> None:
        teacher = DoudizhuHeuristicPro()
        stats = _play_symmetric_match("doudizhu_54", teacher, num_games=36, seed=101, permute_symmetry=True)
        print(
            f"\n[Benchmark] DoudizhuHeuristicPro vs Random (doudizhu_54, perm=True): "
            f"win={stats['win_rate']:.1%}, mean_rew={stats['mean_reward']:+.1f}, "
            f"avg_ms={stats['avg_ms_per_step']:.3f}ms"
        )
        self.assertGreater(stats["mean_reward"], 0.0)
        self.assertGreater(stats["win_rate"], 0.50)

    def test_douzero_resnet_crushes_random(self) -> None:
        teacher = DouZeroResNetTeacher(device="cpu")
        stats = _play_symmetric_match("doudizhu_54", teacher, num_games=24, seed=202, permute_symmetry=True)
        print(
            f"\n[Benchmark] DouZeroResNetTeacher (loaded={teacher.is_weights_loaded}) vs Random "
            f"(doudizhu_54, perm=True): win={stats['win_rate']:.1%}, mean_rew={stats['mean_reward']:+.1f}, "
            f"avg_ms={stats['avg_ms_per_step']:.3f}ms"
        )
        self.assertGreater(stats["mean_reward"], 0.0)
        self.assertGreater(stats["win_rate"], 0.55)

    def test_mahjong_shanten_expert_crushes_random(self) -> None:
        teacher = MahjongShantenExpert()
        stats = _play_symmetric_match("mahjong_136", teacher, num_games=24, seed=303, permute_symmetry=True)
        print(
            f"\n[Benchmark] MahjongShantenExpert vs Random (mahjong_136, perm=True): "
            f"win={stats['win_rate']:.1%}, non_loss={stats['non_loss_rate']:.1%}, "
            f"mean_rew={stats['mean_reward']:+.1f}, avg_ms={stats['avg_ms_per_step']:.3f}ms"
        )
        self.assertGreater(stats["mean_reward"], 0.0)
        self.assertGreater(stats["non_loss_rate"], 0.55)

    def test_holdem_equity_expert_crushes_random(self) -> None:
        teacher = HoldemEquityExpert()
        stats = _play_symmetric_match("texas_holdem_nlh_52", teacher, num_games=60, seed=404, permute_symmetry=True)
        print(
            f"\n[Benchmark] HoldemEquityExpert vs Random (texas_holdem_nlh_52, perm=True): "
            f"win={stats['win_rate']:.1%}, mean_rew={stats['mean_reward']:+.1f}, "
            f"avg_ms={stats['avg_ms_per_step']:.3f}ms"
        )
        self.assertGreater(stats["mean_reward"], 0.0)

    def test_danlm_guandan_crushes_random(self) -> None:
        teacher = DanLMTeacher(device="cpu")
        stats = _play_symmetric_match(
            "guandan_108",
            teacher,
            num_games=16,
            seed=505,
            permute_symmetry=True,
            team_seats_fn=lambda g, n: (0, 2) if g % 2 == 0 else (1, 3),
        )
        print(
            f"\n[Benchmark] DanLMTeacher (loaded={teacher.is_weights_loaded}) vs Random "
            f"(guandan_108, perm=True): win={stats['win_rate']:.1%}, mean_rew={stats['mean_reward']:+.2f}, "
            f"avg_ms={stats['avg_ms_per_step']:.3f}ms"
        )
        self.assertGreater(stats["mean_reward"], 0.0)
        self.assertGreater(stats["win_rate"], 0.65)

    def test_climbing_trick_expert_tractor_beats_random(self) -> None:
        teacher = ClimbingTrickExpert()
        stats = _play_symmetric_match(
            "tractor_108",
            teacher,
            num_games=16,
            seed=606,
            permute_symmetry=True,
            team_seats_fn=lambda g, n: (0, 2) if g % 2 == 0 else (1, 3),
        )
        print(
            f"\n[Benchmark] ClimbingTrickExpert vs Random (tractor_108, perm=True): "
            f"win={stats['win_rate']:.1%}, mean_rew={stats['mean_reward']:+.2f}, "
            f"avg_ms={stats['avg_ms_per_step']:.3f}ms"
        )
        self.assertGreater(stats["mean_reward"], 0.0)


if __name__ == "__main__":
    unittest.main()
