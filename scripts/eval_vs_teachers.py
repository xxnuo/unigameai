#!/usr/bin/env python3
"""Golden Benchmark Arena CLI: Duplicate-Deal Evaluation of `UniCardLM` vs External Teachers.

Pairs `UniCardLM` (`PolicyOnly` or `Anytime IS-MCTS`) against external benchmark opponents via
`EvalArena`'s symmetric Duplicate Deal (seat-swapped) harness:
  - 5 Doudizhu variants (`doudizhu_54`, `doudizhu_huanle_54`, `doudizhu_noshuffle_54`,
    `doudizhu_laizi_54`, `doudizhu_2p_46`) -> `DouZeroResNetTeacher`
  - `guandan_108` -> `DanLMTeacher`
  - `mahjong_136`, `mahjong_sichuan_108` -> `MahjongShantenExpert`
  - `texas_holdem_nlh_52` -> `HoldemEquityExpert`
  - `tractor_108` -> `ClimbingTrickExpert`

Strictly Zero Game-ID for Hero: rule names are used ONLY to select the external teacher opponent
and bucket report rows; Hero receives only anonymous `VectorizedUniGameEnv` observation tensors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fuzzer.vm_bridge import VectorizedUniGameEnv
from search.agents import BaseAgent, load_agent_from_checkpoint
from search.arena import ArenaConfig, EvalArena, _aggregate_group
from search.is_mcts import SearchBudgetConfig, SearchDiagnostics
from teachers.base import ExternalTeacher
from teachers.registry import ExternalTeacherRegistry

DEFAULT_BENCHMARK_RULES: tuple[str, ...] = (
    "doudizhu_54",
    "doudizhu_huanle_54",
    "doudizhu_noshuffle_54",
    "doudizhu_laizi_54",
    "doudizhu_2p_46",
    "guandan_108",
    "mahjong_136",
    "mahjong_sichuan_108",
    "texas_holdem_nlh_52",
    "tractor_108",
)


class TeacherAgentAdapter(BaseAgent):
    """Lightweight adapter exposing any `ExternalTeacher` as a `search.agents.BaseAgent`."""

    def __init__(
        self,
        teacher: ExternalTeacher,
        *,
        rule_name: str,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(name=name or teacher.name)
        self.teacher = teacher
        self.rule_name = str(rule_name)

    def select_action(
        self,
        env: VectorizedUniGameEnv,
        slot_idx: int,
        batch_view: Mapping[str, Any],
        *,
        is_unseen_rule: bool = False,
    ) -> tuple[int, Optional[SearchDiagnostics]]:
        t0 = time.perf_counter()
        s = int(slot_idx)
        chosen = int(self.teacher.select_action(batch_view, s, rule_name=self.rule_name))
        elapsed = time.perf_counter() - t0
        num_legal = int(batch_view["num_legal"][s]) if "num_legal" in batch_view else 1
        cur_seat = int(batch_view["current_seat"][s]) if "current_seat" in batch_view else 0
        diag = SearchDiagnostics(
            level="L0" if num_legal <= 1 else "L1",
            elapsed_s=elapsed,
            simulations=0,
            num_worlds=0,
            ess=0.0,
            num_infoset_nodes=0,
            top1_prior=1.0,
            q_gap=0.0,
            chosen_action=chosen,
            num_legal=num_legal,
            observer_seat=cur_seat,
        )
        return chosen, diag


def _resolve_rules(rules: str | Sequence[str], arena: EvalArena) -> list[str]:
    if isinstance(rules, str):
        raw = rules.strip()
        if raw.lower() == "all":
            return [e.name for e in arena.canonical.entries()]
        return [r.strip() for r in raw.split(",") if r.strip()]
    out = [str(r).strip() for r in rules if str(r).strip()]
    if len(out) == 1 and out[0].lower() == "all":
        return [e.name for e in arena.canonical.entries()]
    return out


def format_benchmark_table(report: Mapping[str, Any]) -> str:
    """Formats a human-readable ASCII scoreboard for `evaluate_against_teachers` output."""
    header = (
        f"{'Rule':22s} | {'Opponent':20s} | {'Weights':10s} | {'Eps':4s} | "
        f"{'Hero WR':7s} | {'NormRet':9s} | {'P50(ms)':8s} | {'Max(ms)':8s} | {'Legal':7s}"
    )
    sep = "-" * len(header)
    lines = [
        f"=== UniGameAI Golden Benchmark vs External Teachers (hero={report['hero_agent']}) ===",
        sep,
        header,
        sep,
    ]
    for row in report["per_rule"]:
        w_tag = (
            "NEURAL"
            if row["opponent_is_neural"] and row["opponent_weights_loaded"]
            else ("FALLBACK" if row["opponent_is_neural"] else "EXPERT")
        )
        lat = row["latency_s"]
        lines.append(
            f"{row['name']:22s} | {row['opponent_teacher']:20s} | {w_tag:10s} | "
            f"{row['episodes']:4d} | {row['win_rate']*100:6.1f}% | "
            f"{row['mean_normalized_return']:+9.3f} | {lat['p50']*1000:8.2f} | "
            f"{lat['max']*1000:8.2f} | {row['legal_action_rate']*100:6.2f}%"
        )
    ov = report["overall"]
    ov_lat = ov["latency_s"]
    lines.append(sep)
    lines.append(
        f"{'OVERALL':22s} | {'mixed_teachers':20s} | {'-':10s} | "
        f"{ov['episodes']:4d} | {ov['win_rate']*100:6.1f}% | "
        f"{ov['mean_normalized_return']:+9.3f} | {ov_lat['p50']*1000:8.2f} | "
        f"{ov_lat['max']*1000:8.2f} | {ov['legal_action_rate']*100:6.2f}%"
    )
    lines.append(sep)
    return "\n".join(lines)


def evaluate_against_teachers(
    *,
    agent_type: str = "policy",
    checkpoint: Optional[str | Path] = None,
    preset: str = "tiny",
    rules: str | Sequence[str] = DEFAULT_BENCHMARK_RULES,
    episodes: int = 2,
    duplicate_deals: bool = True,
    device: str = "auto",
    teacher_device: str = "cpu",
    douzero_dir: Optional[str] = None,
    danlm_ckpt: Optional[str] = None,
    seed: int = 20270501,
    hard_timeout_s: float = 1.5,
    max_seq_len: int = 1024,
    max_actions: int = 256,
    permute_symmetry: bool = True,
    out_path: Optional[str | Path] = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Runs duplicate-deal benchmark of `hero` against `ExternalTeacherRegistry` opponents."""
    t0 = time.perf_counter()

    kind = agent_type.strip().lower()
    budget = (
        SearchBudgetConfig(
            hard_timeout_s=float(hard_timeout_s),
            l2_budget_s=min(0.25, float(hard_timeout_s) * 0.25),
            l3_budget_s=min(0.45, float(hard_timeout_s) * 0.45),
            w_l2=16,
            w_l3=32,
            l2_max_sims=256,
            l3_max_sims=512,
        )
        if kind in ("ismcts", "is_mcts", "search")
        else None
    )

    hero, hero_meta = load_agent_from_checkpoint(
        checkpoint,
        agent_type=kind,
        device=device,
        preset=preset,
        budget_config=budget,
        seed=seed,
    )

    registry = ExternalTeacherRegistry(
        device=teacher_device,
        douzero_repo_dir=douzero_dir,
        danlm_ckpt_path=danlm_ckpt,
    )
    if verbose:
        print(registry.summary())

    eff_timeout = float(hard_timeout_s) if budget is not None else None
    arena = EvalArena(
        config=ArenaConfig(
            episodes_per_rule=max(1, int(episodes)),
            duplicate_deals=bool(duplicate_deals),
            max_seq_len=int(max_seq_len),
            max_actions=int(max_actions),
            permute_symmetry=bool(permute_symmetry),
            base_seed=int(seed),
            hard_timeout_s=eff_timeout,
            enforce_hard_timeout=(budget is not None),
        )
    )
    rule_names = _resolve_rules(rules, arena)
    if not rule_names:
        raise ValueError("No benchmark rules specified")

    accs = []
    per_rule_rows: list[dict[str, Any]] = []
    for idx, rname in enumerate(rule_names):
        entry = arena.canonical.get_entry(rname)
        teacher = registry.get_teacher_for_rule(rname)
        opp_agent = TeacherAgentAdapter(teacher, rule_name=rname)
        acc = arena.evaluate_rule(
            entry,
            hero,
            opp_agent,
            category="canonical",
            is_unseen_rule=False,
            seed_offset=idx,
        )
        accs.append(acc)
        row = acc.to_summary()
        row["opponent_teacher"] = teacher.name
        row["opponent_is_neural"] = bool(teacher.is_neural)
        row["opponent_weights_loaded"] = bool(teacher.is_weights_loaded)
        per_rule_rows.append(row)

    overall = _aggregate_group(accs, eff_timeout)
    report: dict[str, Any] = {
        "hero_agent": hero.name,
        "hero_meta": hero_meta,
        "duplicate_deals": bool(duplicate_deals),
        "episodes_per_rule": max(1, int(episodes)),
        "permute_symmetry": bool(permute_symmetry),
        "wall_elapsed_s": round(time.perf_counter() - t0, 4),
        "teachers": registry.describe()["teachers"],
        "overall": overall,
        "per_rule": per_rule_rows,
    }

    if out_path is not None:
        EvalArena.save_report(report, out_path)

    if verbose:
        print(format_benchmark_table(report))
        if out_path is not None:
            print(f"[eval_vs_teachers] Saved JSON report -> {out_path}")

    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Golden Benchmark Arena: evaluate UniCardLM (policy|ismcts) vs external teachers"
    )
    ap.add_argument(
        "--agent",
        choices=("policy", "ismcts", "random"),
        default="policy",
        help="Hero agent type",
    )
    ap.add_argument(
        "--checkpoint",
        default=None,
        help="Path to UniCardLM .pt checkpoint (if omitted, initializes from --preset)",
    )
    ap.add_argument(
        "--preset",
        default="tiny",
        help="Model preset used only when --checkpoint is omitted",
    )
    ap.add_argument(
        "--rules",
        default=",".join(DEFAULT_BENCHMARK_RULES),
        help="Comma-separated canonical rule names or 'all'",
    )
    ap.add_argument(
        "--episodes",
        type=int,
        default=2,
        help="Duplicate deals per rule (each deal plays all N seat rotations)",
    )
    ap.add_argument(
        "--no-duplicate-deals",
        action="store_true",
        help="Disable full seat rotation per deal (1 episode per deal)",
    )
    ap.add_argument("--device", default="auto", help="Hero inference device (cuda|cpu|auto)")
    ap.add_argument("--teacher-device", default="cpu", help="External teacher device (cpu|cuda)")
    ap.add_argument("--douzero-dir", default=None, help="Optional DouZero weights repo dir")
    ap.add_argument("--danlm-ckpt", default=None, help="Optional DanLM checkpoint path")
    ap.add_argument("--seed", type=int, default=20270501, help="Base duplicate-deal seed")
    ap.add_argument("--hard-timeout-s", type=float, default=1.5, help="IS-MCTS hard timeout (s)")
    ap.add_argument("--max-seq-len", type=int, default=1024, help="VM max_seq_len")
    ap.add_argument("--max-actions", type=int, default=256, help="VM max_actions")
    ap.add_argument("--out", default=None, help="Optional output JSON report path")
    ap.add_argument("--quiet", action="store_true", help="Suppress stdout tables")
    args = ap.parse_args(argv)

    evaluate_against_teachers(
        agent_type=args.agent,
        checkpoint=args.checkpoint,
        preset=args.preset,
        rules=args.rules,
        episodes=args.episodes,
        duplicate_deals=not args.no_duplicate_deals,
        device=args.device,
        teacher_device=args.teacher_device,
        douzero_dir=args.douzero_dir,
        danlm_ckpt=args.danlm_ckpt,
        seed=args.seed,
        hard_timeout_s=args.hard_timeout_s,
        max_seq_len=args.max_seq_len,
        max_actions=args.max_actions,
        out_path=args.out,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
