"""Command-line interface for UniGameAI procedural rule corpus generation & inspection.

Usage:
  uv run python -m fuzzer.cli generate --count 24 --split train --out .tmp/scratch/fuzzer_train_24
  uv run python -m fuzzer.cli inspect --dir .tmp/scratch/fuzzer_train_24
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Optional

from fuzzer.generators import FAMILIES, SPLIT_TRAIN, VALID_SPLITS
from fuzzer.pool import FuzzerCorpus, RulePoolManager
from fuzzer.vm_bridge import FUSED_FLAG_ALL, MultiRuleVectorizedEnv, get_vm_lib


def _parse_families(raw: str) -> tuple[str, ...]:
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() == "all":
        return FAMILIES
    parts = tuple(p.strip() for p in cleaned.split(",") if p.strip())
    for p in parts:
        if p not in FAMILIES:
            raise argparse.ArgumentTypeError(
                f"Unknown family '{p}'; valid choices: all or comma-separated subset of {FAMILIES}"
            )
    return parts


def _cmd_generate(args: argparse.Namespace) -> int:
    families = _parse_families(args.families)
    manager = RulePoolManager(bridge=get_vm_lib())

    extra_exclude: set[int] = set()
    for ex_dir in args.exclude_dir or []:
        ex_path = Path(ex_dir)
        manifest_path = ex_path / "manifest.json"
        if manifest_path.is_file():
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            for rec in data.get("rules", []):
                extra_exclude.add(int(rec["checksum64"]))

    corpus = manager.generate_corpus(
        count=int(args.count),
        split=args.split,
        base_seed=int(args.seed),
        families=families,
        probe_episodes=int(args.probe_episodes),
        max_actions_cap=int(args.max_actions_cap),
        exclude_checksums=extra_exclude,
        balanced=not args.unbalanced,
    )
    manifest_path = corpus.save(args.out)
    summary = corpus.summary()
    st = summary["stats"]

    print(f"[fuzzer.cli generate] split={summary['split']} count={summary['count']} out={args.out}")
    print(f"  manifest:           {manifest_path}")
    print(f"  families:           {summary['family_distribution']}")
    print(f"  seats:              {summary['seat_distribution']}")
    print(f"  total_cards:        {summary['total_cards']}")
    print(
        f"  admission:          admitted={st['admitted']} / attempted={st['attempted']} "
        f"(pass_rate={st['pass_rate'] * 100:.1f}%, "
        f"rej_compile={st['rejected_compile']}, rej_fuzz={st['rejected_fuzz_safe']}, "
        f"rej_dup={st['rejected_duplicate']}, rej_forbid={st['rejected_forbidden']})"
    )
    print(
        f"  ugbc_v2_bytes:      {summary['total_ugbc_bytes']} bytes "
        f"({summary['total_ugbc_bytes'] / 1024.0:.1f} KiB)"
    )
    print(f"  elapsed:            {st['elapsed_sec']:.3f}s")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    corpus = FuzzerCorpus.load(
        args.dir,
        bridge=get_vm_lib(),
        verify=bool(args.verify_fuzz_safe),
        probe_episodes=int(args.probe_episodes),
        max_actions_cap=int(args.max_actions_cap),
    )
    load_sec = time.perf_counter() - t0
    summary = corpus.summary()

    # Run a short real MultiRuleVectorizedEnv rollout to verify live zero-copy tensor contract
    rules = corpus.compiled_rules()
    batch_size = max(1, min(int(args.batch_size), max(len(rules), 8)))
    env = MultiRuleVectorizedEnv(
        rules,
        batch_size=batch_size,
        seed=int(args.seed),
        max_seq_len=1024,
        max_actions=256,
    )
    t_roll = time.perf_counter()
    env.encode_all(flags=FUSED_FLAG_ALL)
    total_dones = 0
    steps = max(1, int(args.steps))
    for st_i in range(steps):
        acts = [
            (st_i + i) % max(1, int(env.num_legal_buf[i]))
            for i in range(env.batch_size)
        ]
        env.step_and_encode(acts, auto_reset=True, flags=FUSED_FLAG_ALL)
        for i in range(env.batch_size):
            if int(env.dones_buf[i]) != 0:
                total_dones += 1
            if int(env.num_legal_buf[i]) <= 0:
                raise RuntimeError(f"Slot {i} reached 0 legal actions during inspect rollout")
    roll_sec = time.perf_counter() - t_roll

    print(f"[fuzzer.cli inspect] dir={args.dir} split={summary['split']} count={summary['count']}")
    print(f"  unique_checksums:   {summary['unique_checksums']}/{summary['count']}")
    print(f"  families:           {summary['family_distribution']}")
    print(f"  seats:              {summary['seat_distribution']}")
    print(f"  total_cards:        {summary['total_cards']}")
    print(f"  ugbc_v2_bytes:      {summary['total_ugbc_bytes']} bytes (reload={load_sec:.3f}s)")
    print(
        f"  env_smoke:          OK (batch={batch_size}, steps={steps}, "
        f"episodes_finished={total_dones}, elapsed={roll_sec:.3f}s)"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m fuzzer.cli",
        description="UniGameAI multi-paradigm procedural rule fuzzer CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate, verify, and save a .ugbc v2 rule corpus.")
    p_gen.add_argument("--count", type=int, default=24, help="Number of verified rules to generate.")
    p_gen.add_argument("--split", choices=VALID_SPLITS, default=SPLIT_TRAIN, help="Seed namespace split.")
    p_gen.add_argument("--out", type=str, required=True, help="Output directory for manifest.json + .ugbc files.")
    p_gen.add_argument("--seed", type=int, default=20270101, help="Base deterministic seed.")
    p_gen.add_argument(
        "--families",
        type=str,
        default="all",
        help=f"Comma-separated subset of {','.join(FAMILIES)} or 'all'.",
    )
    p_gen.add_argument("--probe-episodes", type=int, default=8, help="verify_fuzz_safe rollout episodes.")
    p_gen.add_argument("--max-actions-cap", type=int, default=4096, help="verify_fuzz_safe legal action cap.")
    p_gen.add_argument(
        "--exclude-dir",
        action="append",
        default=[],
        help="Optional saved corpus directory whose checksum64 set must be excluded.",
    )
    p_gen.add_argument("--unbalanced", action="store_true", help="Disable per-family quota balancing.")
    p_gen.set_defaults(func=_cmd_generate)

    p_ins = sub.add_parser("inspect", help="Inspect and smoke-test a saved .ugbc v2 rule corpus.")
    p_ins.add_argument("--dir", type=str, required=True, help="Directory containing manifest.json + .ugbc files.")
    p_ins.add_argument("--steps", type=int, default=16, help="Number of MultiRuleVectorizedEnv smoke steps.")
    p_ins.add_argument("--batch-size", type=int, default=16, help="MultiRuleVectorizedEnv batch size.")
    p_ins.add_argument("--seed", type=int, default=42, help="Rollout RNG seed.")
    p_ins.add_argument("--verify-fuzz-safe", action="store_true", help="Re-run verify_fuzz_safe on every loaded rule.")
    p_ins.add_argument("--probe-episodes", type=int, default=8)
    p_ins.add_argument("--max-actions-cap", type=int, default=4096)
    p_ins.set_defaults(func=_cmd_inspect)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
