"""High-throughput anonymous external-teacher demonstration recorder (`permute_symmetry=True`).

Runs self-play of the strongest external teacher (`DouZero-ResNet`, `DanLM_v1`,
`MahjongShantenExpert`, `HoldemEquityExpert`, `ClimbingTrickExpert`) per rule inside
`VectorizedUniGameEnv(..., permute_symmetry=True)`, backfills exact terminal payoffs,
Two-Hot value buckets, and lossless terminal winning-move events via `EpisodeTrajectoryBuffer`,
and writes strictly Zero Game-ID `.pt` shards + `index.jsonl` directly consumable by
`OfflineReplayDataset` (for Stage-1 supervised warm-up and Stage-2 offline replay mixing).

Example:
    uv run python -m teachers.generate_demos \\
        --out .tmp/scratch/teacher_demos_17g \\
        --episodes-per-rule 20 \\
        --rules doudizhu_54,doudizhu_huanle_54,doudizhu_noshuffle_54,doudizhu_laizi_54,doudizhu_2p_46,guandan_108,mahjong_136,mahjong_sichuan_108,texas_holdem_nlh_52,tractor_108 \\
        --device cpu --seed 20270102 --shard-size 512
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Optional, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fuzzer.pool import CanonicalRuleLibrary
from fuzzer.vm_bridge import FUSED_FLAG_ALL, VectorizedUniGameEnv
from model.config import MAX_SEATS
from teachers.registry import ExternalTeacherRegistry
from train.offline_replay import TrajectoryRecorder
from train.trajectory import EpisodeTrajectoryBuffer, TransitionRecord

# Default demonstration rules: strictly teachers proven stronger than baseline self-play
# (5 Huanle Doudizhu variants via DouZero-ResNet, Guandan via DanLM_v1, 2 Mahjong via Shanten
# expert, Tractor via ClimbingTrick expert). `texas_holdem_nlh_52` is omitted by default because
# trained UniCardLM already beats `HoldemEquityExpert` 100%, though `--rules` can still include it.
DEFAULT_DEMO_RULES: tuple[str, ...] = (
    "doudizhu_54",
    "doudizhu_huanle_54",
    "doudizhu_noshuffle_54",
    "doudizhu_laizi_54",
    "doudizhu_2p_46",
    "guandan_108",
    "mahjong_136",
    "mahjong_sichuan_108",
    "tractor_108",
)

EXPERT_BEHAVIOR_LOG_PROB: float = -0.1


def _resolve_rule_list(rules: str | Sequence[str], canonical: CanonicalRuleLibrary) -> list[str]:
    if isinstance(rules, str):
        raw = rules.strip()
        if raw.lower() == "all":
            return [e.name for e in canonical.entries()]
        return [r.strip() for r in raw.split(",") if r.strip()]
    out = [str(r).strip() for r in rules if str(r).strip()]
    if len(out) == 1 and out[0].lower() == "all":
        return [e.name for e in canonical.entries()]
    return out


def _collect_rule_chunk(
    *,
    rule_name: str,
    compiled_rule: Any,
    teacher: Any,
    target_episodes: int,
    batch_size: int,
    seed: int,
    max_seq_len: int,
    max_actions: int,
    max_steps_per_episode: int,
) -> tuple[list[TransitionRecord], int, int]:
    """Plays `target_episodes` full-seat teacher self-play episodes under `permute_symmetry=True`."""
    b = max(1, min(int(batch_size), int(target_episodes)))
    env = VectorizedUniGameEnv(
        compiled_rule,
        batch_size=b,
        seed=seed,
        max_seq_len=max_seq_len,
        max_actions=max_actions,
        permute_symmetry=True,
    )
    env.encode_all(flags=FUSED_FLAG_ALL)
    views = env.torch_views()

    traj = EpisodeTrajectoryBuffer(
        capacity=max(4096, target_episodes * 256),
        max_episode_steps=max_steps_per_episode,
    )

    chosen_t = torch.zeros((b,), dtype=torch.long)
    lp_t = torch.full((b,), EXPERT_BEHAVIOR_LOG_PROB, dtype=torch.float32)
    zero_v_t = torch.zeros((b, MAX_SEATS), dtype=torch.float32)
    learner_t = torch.zeros((b,), dtype=torch.bool)
    expert_t = torch.ones((b,), dtype=torch.bool)

    collected_records: list[TransitionRecord] = []
    rounds_upper = max(1, (target_episodes + b - 1) // b) + 3
    max_total_steps = max(16, int(max_steps_per_episode) * rounds_upper)

    for _step in range(max_total_steps):
        for slot in range(b):
            chosen_t[slot] = int(teacher.select_action(views, slot, rule_name=rule_name))

        traj.record_step(
            0,
            views,
            chosen_actions=chosen_t,
            behavior_log_probs=lp_t,
            policy_log_probs=lp_t,
            reg_log_probs=lp_t,
            seat_expected_values_rel=zero_v_t,
            is_learner_mask=learner_t,
            is_expert_demo_mask=expert_t,
        )

        env.step_and_encode(
            chosen_t.to(torch.uint16),
            auto_reset=True,
            flags=FUSED_FLAG_ALL,
        )
        views = env.torch_views()
        harvested = traj.on_step_feedback(
            0,
            views,
            gamma=1.0,
            eta=0.0,
            rho_bar=1.0,
            c_bar=1.0,
        )
        if harvested:
            collected_records.extend(harvested)

        total_done = traj.completed_normal_episodes + traj.completed_truncated_episodes
        if total_done >= target_episodes:
            break

    return (
        collected_records,
        int(traj.completed_normal_episodes),
        int(traj.completed_truncated_episodes),
    )


def generate_teacher_demos(
    out_dir: str | Path,
    *,
    rules: str | Sequence[str] = DEFAULT_DEMO_RULES,
    episodes_per_rule: int = 10,
    device: str = "cpu",
    seed: int = 20270102,
    shard_size: int = 512,
    batch_size: int = 16,
    max_seq_len: int = 1024,
    max_actions: int = 256,
    max_steps_per_episode: int = 512,
    douzero_dir: Optional[str] = None,
    danlm_ckpt: Optional[str] = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Generates balanced, shuffled, Zero Game-ID teacher demonstration shards on disk."""
    t0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    canonical = CanonicalRuleLibrary()
    rule_names = _resolve_rule_list(rules, canonical)
    if not rule_names:
        raise ValueError("No rules specified for demonstration generation")
    if episodes_per_rule < 1:
        raise ValueError(f"episodes_per_rule must be >= 1, got {episodes_per_rule}")

    registry = ExternalTeacherRegistry(
        device=device,
        douzero_repo_dir=douzero_dir,
        danlm_ckpt_path=danlm_ckpt,
    )
    if verbose:
        print(registry.summary())

    entries = {r: canonical.get_entry(r) for r in rule_names}
    remaining = {r: int(episodes_per_rule) for r in rule_names}
    per_rule_stats: dict[str, dict[str, Any]] = {}
    for r in rule_names:
        teacher = registry.get_teacher_for_rule(r)
        per_rule_stats[r] = {
            "teacher": teacher.name,
            "is_neural": bool(teacher.is_neural),
            "is_weights_loaded": bool(teacher.is_weights_loaded),
            "episodes": 0,
            "normal_episodes": 0,
            "truncated_episodes": 0,
            "transitions": 0,
        }

    # Round-robin chunking ensures every `.pt` shard contains a balanced shuffle across all rules
    # so `OfflineReplayDataset(..., max_cached_samples=...)` always sees all games evenly.
    round_chunk_eps = max(1, min(int(batch_size), 32))
    rng = random.Random(int(seed))
    round_idx = 0

    with TrajectoryRecorder(out_path, shard_size=shard_size) as recorder:
        while any(v > 0 for v in remaining.values()):
            round_records: list[TransitionRecord] = []
            for r_idx, rname in enumerate(rule_names):
                rem = remaining[rname]
                if rem <= 0:
                    continue
                chunk_target = min(rem, round_chunk_eps)
                entry = entries[rname]
                teacher = registry.get_teacher_for_rule(rname)
                chunk_seed = (
                    (int(seed) + r_idx * 100003 + round_idx * 9973) & 0xFFFF_FFFF_FFFF_FFFF
                )
                recs, n_norm, n_trunc = _collect_rule_chunk(
                    rule_name=rname,
                    compiled_rule=entry.compiled,
                    teacher=teacher,
                    target_episodes=chunk_target,
                    batch_size=batch_size,
                    seed=chunk_seed,
                    max_seq_len=max_seq_len,
                    max_actions=max_actions,
                    max_steps_per_episode=max_steps_per_episode,
                )
                done_eps = n_norm + n_trunc
                remaining[rname] = max(0, rem - max(1, done_eps))
                st = per_rule_stats[rname]
                st["episodes"] += done_eps
                st["normal_episodes"] += n_norm
                st["truncated_episodes"] += n_trunc
                st["transitions"] += len(recs)
                round_records.extend(recs)

            if round_records:
                rng.shuffle(round_records)
                recorder.add(round_records)
            round_idx += 1

        total_written = recorder.total_written
        shards_written = recorder.shards_written

    # Close flushed remaining buffer; capture final totals
    total_written = recorder.total_written
    shards_written = recorder.shards_written
    elapsed = time.perf_counter() - t0

    summary: dict[str, Any] = {
        "out_dir": str(out_path),
        "permute_symmetry": True,
        "rules": rule_names,
        "episodes_per_rule_target": int(episodes_per_rule),
        "total_episodes": sum(s["episodes"] for s in per_rule_stats.values()),
        "total_transitions": int(total_written),
        "shards_written": int(shards_written),
        "elapsed_sec": round(elapsed, 3),
        "transitions_per_sec": round(float(total_written) / max(elapsed, 1e-6), 1),
        "per_rule": per_rule_stats,
    }

    if verbose:
        print(
            f"[generate_demos] Wrote {total_written} anonymous permute_symmetry=True transitions "
            f"across {shards_written} shards to {out_path} in {elapsed:.2f}s "
            f"({summary['transitions_per_sec']:.1f} trans/s)"
        )
        for rname, st in per_rule_stats.items():
            tag = "NEURAL" if st["is_weights_loaded"] else ("FALLBACK" if st["is_neural"] else "EXPERT")
            print(
                f"  - {rname:22s} | teacher={st['teacher']:20s} [{tag:8s}] | "
                f"eps={st['episodes']:4d} (norm={st['normal_episodes']}, trunc={st['truncated_episodes']}) | "
                f"trans={st['transitions']:6d}"
            )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Record anonymous (permute_symmetry=True, Zero Game-ID) external-teacher demos"
    )
    ap.add_argument("--out", required=True, help="Output directory for .pt shards + index.jsonl")
    ap.add_argument(
        "--episodes-per-rule",
        type=int,
        default=10,
        help="Target completed episodes to record per rule",
    )
    ap.add_argument(
        "--rules",
        default=",".join(DEFAULT_DEMO_RULES),
        help="Comma-separated rule names or 'all'",
    )
    ap.add_argument("--device", default="cpu", help="Device for neural teachers (cpu/cuda)")
    ap.add_argument("--seed", type=int, default=20270102, help="Base RNG seed")
    ap.add_argument("--shard-size", type=int, default=512, help="Transitions per .pt shard")
    ap.add_argument("--batch-size", type=int, default=16, help="Vectorized VM batch size per rule")
    ap.add_argument("--max-seq-len", type=int, default=1024, help="VM max_seq_len")
    ap.add_argument("--max-actions", type=int, default=256, help="VM max_actions")
    ap.add_argument("--max-steps-per-episode", type=int, default=512, help="Episode step cap")
    ap.add_argument("--douzero-dir", default=None, help="Optional DouZero weights repo directory")
    ap.add_argument("--danlm-ckpt", default=None, help="Optional DanLM checkpoint path")
    ap.add_argument("--summary-json", default=None, help="Optional path to write JSON summary")
    ap.add_argument("--quiet", action="store_true", help="Suppress stdout progress")
    args = ap.parse_args(argv)

    summary = generate_teacher_demos(
        args.out,
        rules=args.rules,
        episodes_per_rule=args.episodes_per_rule,
        device=args.device,
        seed=args.seed,
        shard_size=args.shard_size,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        max_actions=args.max_actions,
        max_steps_per_episode=args.max_steps_per_episode,
        douzero_dir=args.douzero_dir,
        danlm_ckpt=args.danlm_ckpt,
        verbose=not args.quiet,
    )
    if args.summary_json:
        p = Path(args.summary_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
