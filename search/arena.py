"""Cross-game & Zero-Shot Holdout-Fuzzer duplicate-deal evaluation arena.

Features:
  - Evaluates any `BaseAgent` pair (`hero` vs `opponent`) across:
      1. Canonical 14-game subset or full set (`CanonicalRuleLibrary`), and
      2. Unseen `eval_holdout` Fuzzer synthetic rules (`RulePoolManager`, strictly disjoint
         from `train` split and canonical checksums, evaluated with `is_unseen_rule=True`).
  - Duplicate Deal / Seat-Swapped protocol: plays each `deal_seed` across all `N` seats
    (`hero_seat = 0..N-1`) to eliminate deal-luck variance.
  - Real-time invariant checks:
      * 100% legal action enforcement (`legal_mask[0, action_idx] > 0`),
      * Zero-sum / ante-conserving ledger verification on terminal episodes,
      * L0 / L1 / L2 / L3 tier trigger breakdown,
      * Hero decision latency `P50 / P95 / Max` and strict `Max <= hard_timeout_s` verification.

Strictly Zero Game-ID: rule names are used only to load evaluation suites and bucket reports;
they are never passed to agents or neural networks.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Optional

import numpy as np
import torch

from fuzzer.generators import SPLIT_EVAL_HOLDOUT
from fuzzer.pool import CanonicalRuleLibrary, FuzzerCorpus, RuleEntry, RulePoolManager
from fuzzer.vm_bridge import (
    FUSED_FLAG_ALL,
    TERM_NORMAL,
    TERM_TRUNCATED_MAX_STEPS,
    VectorizedUniGameEnv,
)
from search.agents import BaseAgent, ISMCTSAgent


@dataclass
class ArenaConfig:
    """Configuration for `EvalArena`."""

    episodes_per_rule: int = 2
    duplicate_deals: bool = True
    max_steps_per_episode: int = 512
    max_seq_len: int = 1024
    max_actions: int = 256
    permute_symmetry: bool = True
    base_seed: int = 20270101
    hard_timeout_s: Optional[float] = None
    enforce_hard_timeout: bool = True
    zero_sum_tol: float = 1e-2


@dataclass
class _RuleAccumulator:
    name: str
    category: str  # "canonical" or "holdout_fuzzer"
    family: str
    checksum64: int
    num_seats: int
    is_unseen_rule: bool
    deals: int = 0
    episodes: int = 0
    normal_terminals: int = 0
    truncated_episodes: int = 0
    hero_wins: float = 0.0
    hero_norm_returns: list[float] = field(default_factory=list)
    hero_raw_returns: list[float] = field(default_factory=list)
    deal_mean_norm_returns: list[float] = field(default_factory=list)
    hero_latencies_s: list[float] = field(default_factory=list)
    hero_simulations: list[int] = field(default_factory=list)
    hero_ess: list[float] = field(default_factory=list)
    level_counts: Counter[str] = field(default_factory=Counter)
    total_decisions: int = 0
    hero_decisions: int = 0
    illegal_decisions: int = 0
    timed_out_decisions: int = 0
    max_zero_sum_error: float = 0.0
    zero_sum_failures: int = 0

    def to_summary(self) -> dict[str, Any]:
        lat = np.asarray(self.hero_latencies_s, dtype=np.float64)
        if lat.size > 0:
            p50 = float(np.percentile(lat, 50))
            p95 = float(np.percentile(lat, 95))
            l_max = float(np.max(lat))
            l_mean = float(np.mean(lat))
        else:
            p50 = p95 = l_max = l_mean = 0.0

        ep_denom = max(self.episodes, 1)
        dec_denom = max(self.total_decisions, 1)
        levels = {k: int(self.level_counts.get(k, 0)) for k in ("L0", "L1", "L2", "L3")}
        hero_dec_denom = max(self.hero_decisions, 1)
        level_rates = {k: round(v / hero_dec_denom, 4) for k, v in levels.items()}

        return {
            "name": self.name,
            "category": self.category,
            "family": self.family,
            "checksum64_hex": f"{self.checksum64:016x}",
            "num_seats": self.num_seats,
            "is_unseen_rule": self.is_unseen_rule,
            "deals": self.deals,
            "episodes": self.episodes,
            "normal_terminals": self.normal_terminals,
            "truncated_episodes": self.truncated_episodes,
            "win_rate": round(self.hero_wins / ep_denom, 4),
            "mean_normalized_return": (
                round(float(np.mean(self.hero_norm_returns)), 4)
                if self.hero_norm_returns
                else 0.0
            ),
            "deal_paired_mean_return": (
                round(float(np.mean(self.deal_mean_norm_returns)), 4)
                if self.deal_mean_norm_returns
                else 0.0
            ),
            "mean_raw_return": (
                round(float(np.mean(self.hero_raw_returns)), 4)
                if self.hero_raw_returns
                else 0.0
            ),
            "total_decisions": self.total_decisions,
            "hero_decisions": self.hero_decisions,
            "illegal_decisions": self.illegal_decisions,
            "legal_action_rate": round(1.0 - (self.illegal_decisions / dec_denom), 6),
            "timed_out_decisions": self.timed_out_decisions,
            "max_zero_sum_error": round(self.max_zero_sum_error, 6),
            "zero_sum_failures": self.zero_sum_failures,
            "level_counts": levels,
            "level_rates": level_rates,
            "mean_simulations": (
                round(float(np.mean(self.hero_simulations)), 2)
                if self.hero_simulations
                else 0.0
            ),
            "mean_ess": (
                round(float(np.mean(self.hero_ess)), 3)
                if self.hero_ess
                else 0.0
            ),
            "latency_s": {
                "mean": round(l_mean, 6),
                "p50": round(p50, 6),
                "p95": round(p95, 6),
                "max": round(l_max, 6),
            },
        }


def _aggregate_group(accs: Sequence[_RuleAccumulator], hard_timeout_s: Optional[float]) -> dict[str, Any]:
    all_lat: list[float] = []
    all_norm_ret: list[float] = []
    all_raw_ret: list[float] = []
    all_sims: list[int] = []
    level_counts: Counter[str] = Counter()
    total_ep = 0
    total_deals = 0
    total_wins = 0.0
    total_normal = 0
    total_trunc = 0
    total_dec = 0
    hero_dec = 0
    illegal_dec = 0
    timed_out_dec = 0
    max_zs_err = 0.0
    zs_fail = 0

    for a in accs:
        all_lat.extend(a.hero_latencies_s)
        all_norm_ret.extend(a.hero_norm_returns)
        all_raw_ret.extend(a.hero_raw_returns)
        all_sims.extend(a.hero_simulations)
        level_counts.update(a.level_counts)
        total_ep += a.episodes
        total_deals += a.deals
        total_wins += a.hero_wins
        total_normal += a.normal_terminals
        total_trunc += a.truncated_episodes
        total_dec += a.total_decisions
        hero_dec += a.hero_decisions
        illegal_dec += a.illegal_decisions
        timed_out_dec += a.timed_out_decisions
        max_zs_err = max(max_zs_err, a.max_zero_sum_error)
        zs_fail += a.zero_sum_failures

    lat = np.asarray(all_lat, dtype=np.float64)
    if lat.size > 0:
        p50 = float(np.percentile(lat, 50))
        p95 = float(np.percentile(lat, 95))
        l_max = float(np.max(lat))
        l_mean = float(np.mean(lat))
    else:
        p50 = p95 = l_max = l_mean = 0.0

    levels = {k: int(level_counts.get(k, 0)) for k in ("L0", "L1", "L2", "L3")}
    h_denom = max(hero_dec, 1)
    level_rates = {k: round(v / h_denom, 4) for k, v in levels.items()}
    timeout_ok = True if hard_timeout_s is None else (l_max <= float(hard_timeout_s))

    return {
        "num_rules": len(accs),
        "deals": total_deals,
        "episodes": total_ep,
        "normal_terminals": total_normal,
        "truncated_episodes": total_trunc,
        "win_rate": round(total_wins / max(total_ep, 1), 4),
        "mean_normalized_return": (
            round(float(np.mean(all_norm_ret)), 4) if all_norm_ret else 0.0
        ),
        "mean_raw_return": (
            round(float(np.mean(all_raw_ret)), 4) if all_raw_ret else 0.0
        ),
        "total_decisions": total_dec,
        "hero_decisions": hero_dec,
        "illegal_decisions": illegal_dec,
        "legal_action_rate": round(1.0 - (illegal_dec / max(total_dec, 1)), 6),
        "timed_out_decisions": timed_out_dec,
        "max_zero_sum_error": round(max_zs_err, 6),
        "zero_sum_failures": zs_fail,
        "level_counts": levels,
        "level_rates": level_rates,
        "mean_simulations": (
            round(float(np.mean(all_sims)), 2) if all_sims else 0.0
        ),
        "latency_s": {
            "mean": round(l_mean, 6),
            "p50": round(p50, 6),
            "p95": round(p95, 6),
            "max": round(l_max, 6),
        },
        "hard_timeout_s": hard_timeout_s,
        "hard_timeout_passed": bool(timeout_ok),
    }


class EvalArena:
    """Duplicate-deal cross-game & Zero-Shot Holdout-Fuzzer evaluation harness."""

    def __init__(
        self,
        *,
        config: Optional[ArenaConfig] = None,
        pool_manager: Optional[RulePoolManager] = None,
    ) -> None:
        self.config = config if config is not None else ArenaConfig()
        self.pool_manager = pool_manager if pool_manager is not None else RulePoolManager()
        self.canonical: CanonicalRuleLibrary = self.pool_manager.canonical

    def _infer_hard_timeout(self, hero: BaseAgent) -> Optional[float]:
        if self.config.hard_timeout_s is not None:
            return float(self.config.hard_timeout_s)
        if isinstance(hero, ISMCTSAgent):
            return float(hero.budget_config.hard_timeout_s)
        return None

    def _play_single_episode(
        self,
        entry: RuleEntry,
        hero: BaseAgent,
        opponent: BaseAgent,
        *,
        hero_seat: int,
        deal_seed: int,
        is_unseen_rule: bool,
        acc: _RuleAccumulator,
    ) -> tuple[float, float, float]:
        """Plays one complete episode and returns `(hero_norm_return, hero_raw_return, win_score)`."""
        cfg = self.config
        env = VectorizedUniGameEnv(
            entry.compiled,
            batch_size=1,
            seed=deal_seed,
            max_seq_len=cfg.max_seq_len,
            max_actions=cfg.max_actions,
            permute_symmetry=cfg.permute_symmetry,
        )
        env.encode_all(flags=FUSED_FLAG_ALL)
        views = env.torch_views()

        hero.reset()
        opponent.reset()

        act_tensor = torch.zeros((1,), dtype=torch.uint16)
        done = False
        term_flag = 0
        final_rewards = np.zeros((entry.num_seats,), dtype=np.float64)
        unit_stake = 1.0

        for _step in range(cfg.max_steps_per_episode):
            cur_seat = int(views["current_seat"][0].item())
            is_hero_turn = (cur_seat == hero_seat)
            actor = hero if is_hero_turn else opponent

            t0 = time.perf_counter()
            chosen, diag = actor.select_action(
                env,
                0,
                views,
                is_unseen_rule=is_unseen_rule,
            )
            wall_s = time.perf_counter() - t0

            # Strict legality invariant check
            acc.total_decisions += 1
            mask_row = views["legal_mask"][0]
            is_legal = (
                0 <= int(chosen) < mask_row.shape[0]
                and int(mask_row[int(chosen)].item()) > 0
            )
            if not is_legal:
                acc.illegal_decisions += 1
                raise AssertionError(
                    f"Illegal action {chosen} returned by {actor.name} on rule {entry.name} "
                    f"(seat={cur_seat}, num_legal={int(views['num_legal'][0].item())})"
                )

            if is_hero_turn:
                acc.hero_decisions += 1
                elapsed = diag.elapsed_s if diag is not None else wall_s
                acc.hero_latencies_s.append(float(elapsed))
                if diag is not None:
                    acc.level_counts[diag.level] += 1
                    if diag.simulations > 0:
                        acc.hero_simulations.append(int(diag.simulations))
                    if diag.ess > 0.0:
                        acc.hero_ess.append(float(diag.ess))
                    if diag.timed_out:
                        acc.timed_out_decisions += 1

            act_tensor[0] = int(chosen)
            env.step_and_encode(act_tensor, auto_reset=False, flags=FUSED_FLAG_ALL)

            if int(views["dones"][0].item()) != 0:
                done = True
                term_flag = int(views["terminal_flags"][0].item())
                n_s = max(1, min(int(views["rule_num_seats"][0].item()), entry.num_seats))
                final_rewards = views["rewards"][0, :n_s].detach().cpu().numpy().astype(np.float64)
                us = float(views["unit_stakes"][0].item())
                unit_stake = us if (np.isfinite(us) and us > 0.0) else 1.0
                break

        acc.episodes += 1
        if done and term_flag == TERM_NORMAL:
            acc.normal_terminals += 1
            r_sum = float(np.sum(final_rewards))
            n_s = final_rewards.shape[0]
            # Strict VM zero-sum / ante-pot conservation check:
            # Either sum(rewards) == 0, or sum(rewards) + N * ante == 0 (unclaimed ante/table fee).
            zs_err = min(abs(r_sum), abs(r_sum + float(n_s) * unit_stake))
            acc.max_zero_sum_error = max(acc.max_zero_sum_error, zs_err)
            if zs_err > cfg.zero_sum_tol:
                acc.zero_sum_failures += 1
        else:
            acc.truncated_episodes += 1

        hero_raw = float(final_rewards[hero_seat]) if hero_seat < final_rewards.shape[0] else 0.0
        mean_all = float(np.mean(final_rewards)) if final_rewards.size > 0 else 0.0
        hero_norm = (hero_raw - mean_all) / max(unit_stake, 1.0)

        opp_vals = [
            float(final_rewards[i])
            for i in range(final_rewards.shape[0])
            if i != hero_seat
        ]
        opp_mean = float(np.mean(opp_vals)) if opp_vals else 0.0
        if hero_raw > opp_mean + 1e-6:
            win_score = 1.0
        elif hero_raw < opp_mean - 1e-6:
            win_score = 0.0
        else:
            win_score = 0.5

        acc.hero_wins += win_score
        acc.hero_norm_returns.append(hero_norm)
        acc.hero_raw_returns.append(hero_raw)
        return hero_norm, hero_raw, win_score

    def evaluate_rule(
        self,
        entry: RuleEntry,
        hero: BaseAgent,
        opponent: BaseAgent,
        *,
        category: str,
        is_unseen_rule: bool,
        seed_offset: int = 0,
    ) -> _RuleAccumulator:
        """Evaluates `hero` vs `opponent` on a single rule with optional duplicate deals."""
        cfg = self.config
        acc = _RuleAccumulator(
            name=entry.name,
            category=category,
            family=entry.family,
            checksum64=entry.checksum64,
            num_seats=entry.num_seats,
            is_unseen_rule=is_unseen_rule,
        )

        for deal_idx in range(max(1, int(cfg.episodes_per_rule))):
            deal_seed = (
                (
                    int(cfg.base_seed)
                    + (entry.checksum64 & 0xFFFF_FFFF)
                    + seed_offset * 10007
                    + deal_idx * 9973
                )
                & 0xFFFF_FFFF_FFFF_FFFF
            )
            acc.deals += 1
            seats = (
                list(range(entry.num_seats))
                if cfg.duplicate_deals
                else [deal_idx % entry.num_seats]
            )
            deal_returns: list[float] = []
            for h_seat in seats:
                h_norm, _, _ = self._play_single_episode(
                    entry,
                    hero,
                    opponent,
                    hero_seat=h_seat,
                    deal_seed=deal_seed,
                    is_unseen_rule=is_unseen_rule,
                    acc=acc,
                )
                deal_returns.append(h_norm)
            if deal_returns:
                acc.deal_mean_norm_returns.append(float(np.mean(deal_returns)))

        return acc

    def evaluate(
        self,
        hero: BaseAgent,
        opponent: BaseAgent,
        *,
        canonical_games: Optional[Sequence[str]] = None,
        holdout_fuzzer_count: int = 0,
        holdout_corpus: Optional[FuzzerCorpus] = None,
        holdout_seed: int = 20270501,
        holdout_exclude_checksums: Optional[set[int]] = None,
    ) -> dict[str, Any]:
        """Runs full cross-game + Zero-Shot Holdout-Fuzzer evaluation and returns a JSON-safe report."""
        t0 = time.perf_counter()

        canon_entries: list[RuleEntry] = []
        if canonical_games is not None:
            for g in canonical_games:
                canon_entries.append(self.canonical.get_entry(g))

        holdout_entries: list[RuleEntry] = []
        if holdout_corpus is not None:
            holdout_entries = list(holdout_corpus.entries)
        elif int(holdout_fuzzer_count) > 0:
            corpus = self.pool_manager.generate_corpus(
                int(holdout_fuzzer_count),
                split=SPLIT_EVAL_HOLDOUT,
                base_seed=int(holdout_seed),
                exclude_checksums=holdout_exclude_checksums,
            )
            holdout_entries = list(corpus.entries)

        if not canon_entries and not holdout_entries:
            raise ValueError(
                "EvalArena.evaluate requires at least one canonical game or holdout Fuzzer rule"
            )

        canon_accs: list[_RuleAccumulator] = []
        for idx, entry in enumerate(canon_entries):
            canon_accs.append(
                self.evaluate_rule(
                    entry,
                    hero,
                    opponent,
                    category="canonical",
                    is_unseen_rule=False,
                    seed_offset=idx,
                )
            )

        holdout_accs: list[_RuleAccumulator] = []
        for idx, entry in enumerate(holdout_entries):
            holdout_accs.append(
                self.evaluate_rule(
                    entry,
                    hero,
                    opponent,
                    category="holdout_fuzzer",
                    is_unseen_rule=True,
                    seed_offset=1000 + idx,
                )
            )

        all_accs = canon_accs + holdout_accs
        hard_timeout_s = self._infer_hard_timeout(hero)
        overall = _aggregate_group(all_accs, hard_timeout_s)
        canon_summary = _aggregate_group(canon_accs, hard_timeout_s) if canon_accs else None
        holdout_summary = _aggregate_group(holdout_accs, hard_timeout_s) if holdout_accs else None

        report: dict[str, Any] = {
            "hero_agent": hero.name,
            "opponent_agent": opponent.name,
            "duplicate_deals": self.config.duplicate_deals,
            "episodes_per_rule": self.config.episodes_per_rule,
            "wall_elapsed_s": round(time.perf_counter() - t0, 4),
            "overall": overall,
            "canonical_games": canon_summary,
            "holdout_fuzzer": holdout_summary,
            "per_rule": [a.to_summary() for a in all_accs],
        }

        if self.config.enforce_hard_timeout and hard_timeout_s is not None:
            max_lat = float(overall["latency_s"]["max"])
            if max_lat > hard_timeout_s:
                raise AssertionError(
                    f"Hard timeout violated during evaluation: max_latency={max_lat:.4f}s "
                    f"> hard_timeout_s={hard_timeout_s:.4f}s"
                )

        return report

    @staticmethod
    def save_report(report: dict[str, Any], out_path: str | Path) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return p


__all__ = [
    "ArenaConfig",
    "EvalArena",
]
