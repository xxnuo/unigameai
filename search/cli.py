"""Command-line interface for `search/` evaluation and search throughput benchmarking.

Subcommands:
  - `eval`: Cross-game + Zero-Shot `eval_holdout` Fuzzer duplicate-deal evaluation.
  - `bench-search`: Single-step Anytime IS-MCTS latency & simulation throughput benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Optional

import numpy as np
import yaml

from fuzzer.pool import CanonicalRuleLibrary, FuzzerCorpus
from fuzzer.vm_bridge import FUSED_FLAG_ALL, VectorizedUniGameEnv, canonical_game_names
from search.agents import load_agent_from_checkpoint, load_models_from_checkpoint
from search.arena import ArenaConfig, EvalArena
from search.is_mcts import AnytimeISMCTSSearcher, SearchBudgetConfig

DEFAULT_EVAL_GAMES = ("doudizhu_54", "mahjong_136", "texas_holdem_nlh_52")


def _parse_games_arg(raw: str) -> list[str]:
    text = raw.strip()
    if not text or text.lower() == "none":
        return []
    if text.lower() == "all":
        return canonical_game_names()
    return [g.strip() for g in text.split(",") if g.strip()]


def _extract_preset_from_config(config_path: Optional[str], fallback: str) -> str:
    if not config_path:
        return fallback
    p = Path(config_path)
    if not p.is_file():
        return fallback
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        model_sec = data.get("model")
        if isinstance(model_sec, dict) and model_sec.get("preset"):
            return str(model_sec["preset"])
        if data.get("preset"):
            return str(data["preset"])
    return fallback


def _build_budget_from_args(args: argparse.Namespace) -> SearchBudgetConfig:
    hard_timeout = float(args.hard_timeout)
    l2_budget = (
        float(args.l2_budget)
        if args.l2_budget is not None
        else min(1.5, max(0.05, 0.35 * hard_timeout))
    )
    l3_budget = (
        float(args.l3_budget)
        if args.l3_budget is not None
        else min(5.0, max(l2_budget, 0.75 * hard_timeout))
    )
    return SearchBudgetConfig(
        w_l2=int(args.w_l2),
        w_l3=int(args.w_l3),
        l2_budget_s=l2_budget,
        l3_budget_s=l3_budget,
        hard_timeout_s=hard_timeout,
        l2_max_sims=int(args.l2_max_sims),
        l3_max_sims=int(args.l3_max_sims),
        force_search=bool(args.force_search),
        seed=int(args.seed),
    )


def _cmd_eval(args: argparse.Namespace) -> int:
    preset = _extract_preset_from_config(args.config, args.preset)
    budget = _build_budget_from_args(args)

    hero, hero_meta = load_agent_from_checkpoint(
        args.checkpoint,
        agent_type=args.agent,
        device=args.device,
        preset=preset,
        budget_config=budget,
        seed=int(args.seed),
        name=args.agent,
    )
    opponent, opp_meta = load_agent_from_checkpoint(
        args.opponent_checkpoint if args.opponent != "random" else None,
        agent_type=args.opponent,
        device=args.device,
        preset=preset,
        budget_config=budget,
        seed=int(args.seed) + 17,
        name=args.opponent,
    )

    games = _parse_games_arg(args.games)
    holdout_corpus = (
        FuzzerCorpus.load(args.holdout_dir) if args.holdout_dir else None
    )
    arena_cfg = ArenaConfig(
        episodes_per_rule=int(args.episodes),
        duplicate_deals=not bool(args.no_duplicate_deals),
        max_steps_per_episode=int(args.max_steps),
        base_seed=int(args.seed),
        hard_timeout_s=float(args.hard_timeout),
        enforce_hard_timeout=not bool(args.no_enforce_timeout),
    )
    arena = EvalArena(config=arena_cfg)
    report = arena.evaluate(
        hero,
        opponent,
        canonical_games=games,
        holdout_fuzzer_count=int(args.holdout_fuzzer),
        holdout_corpus=holdout_corpus,
        holdout_seed=int(args.holdout_seed),
    )
    report["hero_meta"] = hero_meta
    report["opponent_meta"] = opp_meta
    report["budget_config"] = {
        "hard_timeout_s": budget.hard_timeout_s,
        "l2_budget_s": budget.l2_budget_s,
        "l3_budget_s": budget.l3_budget_s,
        "w_l2": budget.w_l2,
        "w_l3": budget.w_l3,
        "force_search": budget.force_search,
    }

    if args.out:
        out_path = EvalArena.save_report(report, args.out)
        print(f"Saved evaluation report to {out_path}")

    ov = report["overall"]
    lat = ov["latency_s"]
    print(
        f"[Eval] hero={hero.name} vs opp={opponent.name} | "
        f"rules={ov['num_rules']} episodes={ov['episodes']} | "
        f"win_rate={ov['win_rate']:.3f} norm_ret={ov['mean_normalized_return']:+.3f} | "
        f"legal={ov['legal_action_rate']:.4f} max_zs_err={ov['max_zero_sum_error']:.4f} | "
        f"levels={ov['level_counts']} | "
        f"latency P50={lat['p50']*1000:.1f}ms P95={lat['p95']*1000:.1f}ms "
        f"Max={lat['max']*1000:.1f}ms (budget<={budget.hard_timeout_s*1000:.0f}ms)"
    )
    if report["holdout_fuzzer"] is not None:
        hf = report["holdout_fuzzer"]
        print(
            f"[Zero-Shot Holdout] rules={hf['num_rules']} episodes={hf['episodes']} | "
            f"win_rate={hf['win_rate']:.3f} norm_ret={hf['mean_normalized_return']:+.3f} | "
            f"levels={hf['level_counts']}"
        )
    return 0


def _cmd_bench_search(args: argparse.Namespace) -> int:
    preset = _extract_preset_from_config(args.config, args.preset)
    budget = _build_budget_from_args(args)
    model, fast_leaf, meta = load_models_from_checkpoint(
        args.checkpoint,
        device=args.device,
        preset=preset,
        eval_mode=True,
    )
    searcher = AnytimeISMCTSSearcher(model, fast_leaf, budget_config=budget)
    canon = CanonicalRuleLibrary()
    games = _parse_games_arg(args.games) or list(DEFAULT_EVAL_GAMES)

    results: list[dict[str, Any]] = []
    all_lat: list[float] = []
    all_sims: list[int] = []
    t0 = time.perf_counter()

    for g_idx, g_name in enumerate(games):
        rule = canon.get(g_name)
        env = VectorizedUniGameEnv(
            rule,
            batch_size=1,
            seed=int(args.seed) + g_idx * 97,
            max_seq_len=1024,
            max_actions=256,
        )
        env.encode_all(flags=FUSED_FLAG_ALL)
        views = env.torch_views()

        step_records: list[dict[str, Any]] = []
        for step_i in range(int(args.steps)):
            act_idx, diag = searcher.search(
                env,
                slot_idx=0,
                batch_view=views,
                is_unseen_rule=bool(args.unseen),
            )
            step_records.append(diag.to_dict())
            all_lat.append(diag.elapsed_s)
            all_sims.append(diag.simulations)
            env.step_and_encode([act_idx], auto_reset=True, flags=FUSED_FLAG_ALL)

        g_lats = [r["elapsed_s"] for r in step_records]
        g_sims = [r["simulations"] for r in step_records]
        total_t = sum(g_lats)
        total_s = sum(g_sims)
        results.append(
            {
                "game": g_name,
                "steps": len(step_records),
                "total_simulations": total_s,
                "sims_per_sec": round(total_s / max(total_t, 1e-6), 1),
                "latency_s": {
                    "p50": round(float(np.percentile(g_lats, 50)), 6),
                    "p95": round(float(np.percentile(g_lats, 95)), 6),
                    "max": round(float(np.max(g_lats)), 6),
                },
                "records": step_records,
            }
        )

    report: dict[str, Any] = {
        "model_meta": meta,
        "budget_config": {
            "hard_timeout_s": budget.hard_timeout_s,
            "l2_budget_s": budget.l2_budget_s,
            "l3_budget_s": budget.l3_budget_s,
            "w_l2": budget.w_l2,
            "w_l3": budget.w_l3,
            "force_search": budget.force_search,
        },
        "wall_elapsed_s": round(time.perf_counter() - t0, 4),
        "overall": {
            "steps": len(all_lat),
            "total_simulations": sum(all_sims),
            "mean_simulations": round(float(np.mean(all_sims)), 2) if all_sims else 0.0,
            "latency_s": {
                "p50": round(float(np.percentile(all_lat, 50)), 6) if all_lat else 0.0,
                "p95": round(float(np.percentile(all_lat, 95)), 6) if all_lat else 0.0,
                "max": round(float(np.max(all_lat)), 6) if all_lat else 0.0,
            },
            "hard_timeout_passed": (
                (max(all_lat) <= budget.hard_timeout_s) if all_lat else True
            ),
        },
        "per_game": results,
    }

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved bench-search report to {p}")

    ov = report["overall"]
    lat = ov["latency_s"]
    print(
        f"[Bench-Search] steps={ov['steps']} total_sims={ov['total_simulations']} "
        f"mean_sims={ov['mean_simulations']:.1f} | "
        f"P50={lat['p50']*1000:.1f}ms P95={lat['p95']*1000:.1f}ms Max={lat['max']*1000:.1f}ms "
        f"(pass={ov['hard_timeout_passed']})"
    )
    return 0


def _add_shared_budget_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=str, default=None, help="Optional YAML config for defaults")
    p.add_argument("--checkpoint", type=str, default=None, help="Optional .pt checkpoint path")
    p.add_argument("--preset", type=str, default="tiny", help="Model preset when no checkpoint")
    p.add_argument("--device", type=str, default="auto", help="Device: auto|cpu|cuda")
    p.add_argument("--hard-timeout", type=float, default=7.5, help="Hard timeout in seconds")
    p.add_argument("--l2-budget", type=float, default=None, help="L2 soft budget in seconds")
    p.add_argument("--l3-budget", type=float, default=None, help="L3 soft budget in seconds")
    p.add_argument("--w-l2", type=int, default=32, help="Determinized worlds for L2")
    p.add_argument("--w-l3", type=int, default=64, help="Determinized worlds for L3")
    p.add_argument("--l2-max-sims", type=int, default=4000, help="Max simulations for L2")
    p.add_argument("--l3-max-sims", type=int, default=15000, help="Max simulations for L3")
    p.add_argument("--force-search", action="store_true", help="Disable L1 shortcut")
    p.add_argument("--seed", type=int, default=20270101, help="Base RNG seed")
    p.add_argument("--out", type=str, default=None, help="Optional output JSON report path")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m search.cli",
        description="UniGameAI 0~9s Anytime Bayesian IS-MCTS Evaluator & Benchmarker",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Cross-game & Zero-Shot Holdout-Fuzzer evaluation")
    _add_shared_budget_args(p_eval)
    p_eval.add_argument(
        "--agent",
        type=str,
        default="ismcts",
        choices=("ismcts", "policy", "policy_only", "random"),
        help="Hero agent type",
    )
    p_eval.add_argument(
        "--opponent",
        type=str,
        default="random",
        choices=("random", "policy", "policy_only", "ismcts"),
        help="Opponent agent type",
    )
    p_eval.add_argument(
        "--opponent-checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint for non-random opponent",
    )
    p_eval.add_argument(
        "--games",
        type=str,
        default=",".join(DEFAULT_EVAL_GAMES),
        help="Comma-separated canonical game names, 'all', or 'none'",
    )
    p_eval.add_argument(
        "--holdout-fuzzer",
        type=int,
        default=2,
        help="Number of unseen eval_holdout Fuzzer rules to synthesize and evaluate",
    )
    p_eval.add_argument(
        "--holdout-dir",
        type=str,
        default=None,
        help="Optional pre-generated eval_holdout FuzzerCorpus directory",
    )
    p_eval.add_argument(
        "--holdout-seed",
        type=int,
        default=20270501,
        help="Seed for eval_holdout Fuzzer rule generation",
    )
    p_eval.add_argument(
        "--episodes",
        type=int,
        default=2,
        help="Number of deals per rule (each deal swaps across all N seats by default)",
    )
    p_eval.add_argument(
        "--no-duplicate-deals",
        action="store_true",
        help="Disable duplicate-deal seat swapping",
    )
    p_eval.add_argument(
        "--max-steps",
        type=int,
        default=512,
        help="Max decision steps per episode",
    )
    p_eval.add_argument(
        "--no-enforce-timeout",
        action="store_true",
        help="Do not raise AssertionError if max decision latency exceeds hard-timeout",
    )
    p_eval.set_defaults(func=_cmd_eval)

    p_bench = sub.add_parser("bench-search", help="Benchmark Anytime IS-MCTS latency & throughput")
    _add_shared_budget_args(p_bench)
    p_bench.add_argument(
        "--games",
        type=str,
        default=",".join(DEFAULT_EVAL_GAMES),
        help="Comma-separated canonical game names",
    )
    p_bench.add_argument(
        "--steps",
        type=int,
        default=5,
        help="Number of search decisions per game",
    )
    p_bench.add_argument(
        "--unseen",
        action="store_true",
        help="Run benchmark with is_unseen_rule=True (L3 mode)",
    )
    p_bench.set_defaults(func=_cmd_bench_search)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
