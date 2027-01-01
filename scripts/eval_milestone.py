#!/usr/bin/env python3
"""Unified milestone evaluation helper comparing a trained UniCardLM checkpoint against:
  1. RandomLegalAgent (PolicyOnly, 5 canonical + 8 Holdout Fuzzer = 13 rules, 94 duplicate-deal eps)
  2. RandomLegalAgent (Anytime IS-MCTS, 13 rules, 47 duplicate-deal eps)
  3. Baseline Step-0 Checkpoint (Head-to-Head PolicyOnly, 13 rules, 94 duplicate-deal eps)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fuzzer.pool import FuzzerCorpus
from search.agents import RandomLegalAgent, load_agent_from_checkpoint
from search.arena import ArenaConfig, EvalArena
from search.is_mcts import SearchBudgetConfig

DEFAULT_CANONICAL = [
    "doudizhu_54",
    "mahjong_136",
    "texas_holdem_nlh_52",
    "guandan_108",
    "tractor_108",
]


def _fmt_summary(label: str, rep: dict) -> str:
    ov = rep["overall"]
    cn = rep["canonical_games"]
    hf = rep["holdout_fuzzer"]
    return (
        f"[{label:22s}] "
        f"ALL wr={ov['win_rate']:.3f} ret={ov['mean_normalized_return']:+8.2f} "
        f"p50={ov['latency_s']['p50']*1000:5.1f}ms max={ov['latency_s']['max']*1000:6.1f}ms | "
        f"CANON(5) wr={cn['win_rate']:.3f} ret={cn['mean_normalized_return']:+8.2f} "
        f"L1={cn['level_rates']['L1']*100:4.1f}% | "
        f"HOLDOUT(8) wr={hf['win_rate']:.3f} ret={hf['mean_normalized_return']:+8.2f} | "
        f"legal={ov['legal_action_rate']:.4f}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Run standardized 3-suite milestone evaluation")
    ap.add_argument("--checkpoint", required=True, help="Trained checkpoint path (.pt)")
    ap.add_argument("--step0-checkpoint", required=True, help="Baseline Step-0 checkpoint (.pt)")
    ap.add_argument("--holdout-dir", required=True, help="Disjoint eval_holdout Fuzzer corpus dir")
    ap.add_argument("--out-dir", required=True, help="Output directory for JSON reports")
    ap.add_argument("--tag", required=True, help="Milestone tag (e.g. 01000, 02500, 10000)")
    ap.add_argument("--device", default="cuda", help="Inference device (cuda/cpu/auto)")
    ap.add_argument("--seed", type=int, default=20270501, help="Base duplicate-deal seed")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    holdout = FuzzerCorpus.load(args.holdout_dir)
    rand_opp = RandomLegalAgent(seed=args.seed + 77)

    # 1. PolicyOnly vs Random
    hero_pol, _ = load_agent_from_checkpoint(args.checkpoint, agent_type="policy", device=args.device)
    arena_pol = EvalArena(config=ArenaConfig(episodes_per_rule=2, base_seed=args.seed))
    rep_pol = arena_pol.evaluate(
        hero_pol, rand_opp, canonical_games=DEFAULT_CANONICAL, holdout_corpus=holdout
    )
    (out_dir / f"stage_{args.tag}_policy_vs_random.json").write_text(
        json.dumps(rep_pol, indent=2), encoding="utf-8"
    )

    # 2. Anytime IS-MCTS vs Random
    budget = SearchBudgetConfig(
        hard_timeout_s=1.5,
        l2_budget_s=0.25,
        l3_budget_s=0.45,
        w_l2=16,
        w_l3=32,
        l2_max_sims=256,
        l3_max_sims=512,
    )
    hero_mcts, _ = load_agent_from_checkpoint(
        args.checkpoint, agent_type="ismcts", device=args.device, budget_config=budget
    )
    arena_mcts = EvalArena(
        config=ArenaConfig(episodes_per_rule=1, base_seed=args.seed, hard_timeout_s=1.5)
    )
    rep_mcts = arena_mcts.evaluate(
        hero_mcts, rand_opp, canonical_games=DEFAULT_CANONICAL, holdout_corpus=holdout
    )
    (out_dir / f"stage_{args.tag}_ismcts_vs_random.json").write_text(
        json.dumps(rep_mcts, indent=2), encoding="utf-8"
    )

    # 3. Head-to-Head PolicyOnly vs Step-0 PolicyOnly
    opp_s0, _ = load_agent_from_checkpoint(
        args.step0_checkpoint, agent_type="policy", device=args.device
    )
    rep_h2h = arena_pol.evaluate(
        hero_pol, opp_s0, canonical_games=DEFAULT_CANONICAL, holdout_corpus=holdout
    )
    (out_dir / f"stage_{args.tag}_vs_step0_h2h.json").write_text(
        json.dumps(rep_h2h, indent=2), encoding="utf-8"
    )

    lines = [
        f"=== Milestone {args.tag} Standardized 13-Rule Evaluation ===",
        _fmt_summary(f"s{args.tag} Policy vs Rand", rep_pol),
        _fmt_summary(f"s{args.tag} ISMCTS vs Rand", rep_mcts),
        _fmt_summary(f"s{args.tag} vs Step-0 H2H", rep_h2h),
    ]
    summary_text = "\n".join(lines)
    print(summary_text)
    with (out_dir / "milestone_scoreboard.txt").open("a", encoding="utf-8") as fh:
        fh.write(summary_text + "\n\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
