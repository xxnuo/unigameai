"""Command-line entry point for UniGameAI production training stack.

Subcommands:
  - `preflight`: Validate VM, rules, Fuzzer admission, memory budget, 5-head grads, Sinkhorn < 1e-2.
  - `record`: Collect Zero Game-ID offline replay shards (`.pt` + `index.jsonl`).
  - `train`: Run Stage-1 offline pretrain + Stage-2 online R-NaD + League + dynamic Fuzzer training.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from train.config import TrainConfig
from train.trainer import UniCardTrainer, cleanup_distributed


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML TrainConfig file (e.g., configs/train_dev_cpu.yaml)",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Override nested config field via key.subkey=val (repeatable)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m train.cli",
        description="UniGameAI R-NaD production training stack CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("preflight", help="Run pre-training environment, model & grad check")
    _add_common_args(p_pre)
    p_pre.add_argument("--steps", type=int, default=4, help="Number of smoke forward+backward steps")
    p_pre.add_argument(
        "--verify-canonical",
        action="store_true",
        help="Also run verify_fuzz_safe on every canonical game",
    )

    p_rec = sub.add_parser("record", help="Record Zero Game-ID offline replay trajectory shards")
    _add_common_args(p_rec)
    p_rec.add_argument("--out", type=str, required=True, help="Output directory for shards")
    p_rec.add_argument("--steps", type=int, default=32, help="Number of async env steps to collect")
    p_rec.add_argument("--shard-size", type=int, default=256, help="Transitions per .pt shard")

    p_trn = sub.add_parser("train", help="Run production R-NaD + League + Fuzzer training")
    _add_common_args(p_trn)
    p_trn.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    p_trn.add_argument(
        "--init-weights",
        type=str,
        default=None,
        help="Warm-start model/FastLeaf/reg weights from a checkpoint with a fresh LR schedule",
    )
    p_trn.add_argument("--max-steps", type=int, default=None, help="Optional step cap override")
    p_trn.add_argument("--quiet", action="store_true", help="Suppress periodic console summaries")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = TrainConfig.from_yaml(args.config, overrides=args.override)
    if args.command == "train" and args.resume:
        cfg = cfg.apply_overrides([f"checkpoint.resume_path={args.resume}"])

    try:
        trainer = UniCardTrainer(cfg)
        if args.command == "preflight":
            report = trainer.run_preflight(
                steps=args.steps,
                verify_canonical=bool(args.verify_canonical),
            )
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0 if report["status"] == "PASS" else 1

        if args.command == "record":
            summary = trainer.record_offline_dataset(
                args.out,
                steps=args.steps,
                shard_size=args.shard_size,
            )
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0

        if args.command == "train":
            if getattr(args, "init_weights", None) and not args.resume:
                trainer.load_weights_only(args.init_weights)
            summary = trainer.train(
                max_steps=args.max_steps,
                verbose=not bool(args.quiet),
            )
            if trainer.is_main_process:
                print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0

        parser.error(f"Unknown command: {args.command}")
        return 2
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    sys.exit(main())
