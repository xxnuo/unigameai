"""Production `UniCardTrainer` orchestrating R-NaD + 4-term joint loss + OpponentLeague
+ live Fuzzer `upsert_rule` hot-swapping + offline replay mixing + AMP/DDP + Checkpoint/Resume.

Strictly Zero Game-ID: `rule_indices` from VM batches are used exclusively for telemetry bucket
logging and never passed to `UniCardLM` or `FastLeafHead`.
"""

from __future__ import annotations

from collections import Counter
import contextlib
import csv
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Mapping, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from fuzzer.pool import (
    CanonicalRuleLibrary,
    FuzzerCorpus,
    LiveFuzzerFeeder,
    RuleEntry,
    RulePoolManager,
)
from fuzzer.vm_bridge import (
    FUSED_FLAG_ALL,
    AsyncDoubleBufferedEnv,
    MultiRuleVectorizedEnv,
    get_vm_lib,
)
from model.config import safe_to_long
from model.fast_leaf import FastLeafHead
from model.unicard_lm import UniCardLM
from train.config import TrainConfig, resolve_amp_dtype, resolve_device
from train.league import ROLE_TEACHER, OpponentLeague
from train.losses import (
    compute_belief_loss,
    compute_fast_leaf_distill_loss,
    compute_history_ntp_loss,
    compute_rnad_step_losses,
    compute_terminal_event_ntp_loss,
)
from train.offline_replay import OfflineReplayDataset, TrajectoryRecorder
from train.trajectory import (
    EpisodeTrajectoryBuffer,
    TrainingSamplePool,
    TransitionRecord,
    collate_transitions,
)

CHECKPOINT_FORMAT_VERSION: int = 1

_CSV_FIELDS: tuple[str, ...] = (
    "step",
    "phase",
    "lr",
    "loss_total",
    "loss_rnad",
    "loss_policy",
    "loss_value",
    "loss_ntp",
    "loss_belief",
    "loss_leaf",
    "entropy",
    "kl_to_reg",
    "mean_rho",
    "learner_fraction",
    "sinkhorn_row_err",
    "sinkhorn_col_err",
    "grad_norm",
    "replay_size",
    "normal_episodes",
    "truncated_episodes",
    "fuzzer_swaps",
    "env_steps_per_sec",
    "step_time_ms",
)


def setup_distributed(device_spec: str = "auto") -> dict[str, Any]:
    """Detects `torchrun` environment variables and initializes `torch.distributed` when needed."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    device = resolve_device(device_spec, local_rank=local_rank)
    is_distributed = world_size > 1
    if is_distributed and not dist.is_initialized():
        backend = "nccl" if device.type == "cuda" else "gloo"
        if device.type == "cuda":
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend, init_method="env://")

    return {
        "is_distributed": is_distributed,
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "device": device,
        "is_main_process": rank == 0,
    }


def cleanup_distributed() -> None:
    """Safely destroys the active `torch.distributed` process group if initialized."""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _module_grad_norm(modules: list[nn.Module | Optional[nn.Parameter]]) -> float:
    sq = 0.0
    for item in modules:
        if item is None:
            continue
        if isinstance(item, nn.Parameter):
            if item.grad is not None:
                g = item.grad.detach().float()
                sq += float(g.pow(2).sum().item())
        else:
            for p in item.parameters():
                if p.grad is not None:
                    g = p.grad.detach().float()
                    sq += float(g.pow(2).sum().item())
    return math.sqrt(sq)


def _build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
    lr: float,
    min_lr: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    min_ratio = max(0.0, min(1.0, float(min_lr) / max(float(lr), 1e-12)))
    warm = max(0, int(warmup_steps))
    total = max(1, int(total_steps))

    def lr_lambda(step: int) -> float:
        if warm > 0 and step < warm:
            return max(1e-3, float(step + 1) / float(warm))
        if total <= warm:
            return 1.0
        progress = min(1.0, max(0.0, float(step - warm) / float(max(1, total - warm))))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def estimate_memory_budget_mb(
    model: UniCardLM,
    fast_leaf: FastLeafHead,
    cfg: TrainConfig,
    amp_dtype: Optional[torch.dtype],
) -> dict[str, float]:
    """Estimates parameter, optimizer, league-eval, and activation memory footprint in MiB."""
    n_main = model.num_parameters()
    n_leaf = fast_leaf.num_parameters()
    n_total = n_main + n_leaf

    # Weights (FP32 master) + Grads (FP32) + AdamW m/v (2x FP32) = 16 bytes/param
    optim_state_mb = (n_total * 16.0) / (1024.0 ** 2)
    # Frozen reg_model + optional single snapshot eval model (2 bytes in AMP or 4 bytes in FP32)
    eval_bytes = 2.0 if amp_dtype is not None else 4.0
    league_eval_mb = (n_main * 2.0 * eval_bytes) / (1024.0 ** 2)
    # Rough transformer activation footprint for minibatch_size x max_seq_len x d_model x n_layers
    mb_sz = cfg.optim.minibatch_size
    act_elem = mb_sz * cfg.env.max_seq_len * model.config.d_model * model.config.n_layers * 8.0
    act_mb = (act_elem * eval_bytes) / (1024.0 ** 2)
    total_mb = optim_state_mb + league_eval_mb + act_mb
    return {
        "model_params": float(n_main),
        "fast_leaf_params": float(n_leaf),
        "optim_and_weights_mb": round(optim_state_mb, 2),
        "league_eval_mb": round(league_eval_mb, 2),
        "estimated_activations_mb": round(act_mb, 2),
        "estimated_total_mb": round(total_mb, 2),
    }


class UniCardTrainer:
    """End-to-end multi-stage R-NaD + 4-term joint loss trainer for `UniCardLM` + `FastLeafHead`."""

    def __init__(
        self,
        config: TrainConfig,
        *,
        dist_info: Optional[dict[str, Any]] = None,
    ) -> None:
        self.config = config
        self.dist_info = dist_info or setup_distributed(config.optim.device)
        self.rank: int = int(self.dist_info["rank"])
        self.local_rank: int = int(self.dist_info["local_rank"])
        self.world_size: int = int(self.dist_info["world_size"])
        self.is_distributed: bool = bool(self.dist_info["is_distributed"])
        self.is_main_process: bool = bool(self.dist_info["is_main_process"])
        self.device: torch.device = self.dist_info["device"]
        self.amp_dtype: Optional[torch.dtype] = resolve_amp_dtype(config.optim.amp, self.device)
        self.use_amp: bool = self.amp_dtype is not None and self.device.type == "cuda"
        self.use_fp16_scaler: bool = self.use_amp and self.amp_dtype == torch.float16

        # Optional thread tuning for CPU or hybrid hosts
        if config.env.rayon_threads is not None:
            os.environ["RAYON_NUM_THREADS"] = str(max(1, int(config.env.rayon_threads)))
        if config.env.torch_threads is not None:
            torch.set_num_threads(max(1, int(config.env.torch_threads)))

        # Per-rank deterministic seeding
        self.seed = int(config.env.seed) + self.rank * 10007
        self._rng = random.Random(self.seed)
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
            torch.set_float32_matmul_precision("high")

        # Build models (`UniCardLM` + `<0.4M FastLeafHead`)
        self.lm_config = config.build_model_config()
        self.leaf_config = config.build_fast_leaf_config(self.lm_config)
        self.raw_model = UniCardLM(self.lm_config).to(self.device)
        self.raw_fast_leaf = FastLeafHead(self.leaf_config).to(self.device)

        if self.is_distributed:
            ddp_kwargs: dict[str, Any] = {}
            if self.device.type == "cuda":
                ddp_kwargs["device_ids"] = [self.local_rank]
                ddp_kwargs["output_device"] = self.local_rank
            self.model: nn.Module = DDP(self.raw_model, find_unused_parameters=True, **ddp_kwargs)
            self.fast_leaf: nn.Module = DDP(self.raw_fast_leaf, **ddp_kwargs)
        else:
            self.model = self.raw_model
            self.fast_leaf = self.raw_fast_leaf

        # Optimizer (fused CUDA AdamW when available), cosine warmup scheduler, and optional FP16 GradScaler
        self._all_params = list(self.raw_model.parameters()) + list(self.raw_fast_leaf.parameters())
        adamw_kwargs: dict[str, Any] = {
            "lr": config.optim.lr,
            "betas": config.optim.betas,
            "weight_decay": config.optim.weight_decay,
        }
        if self.device.type == "cuda":
            adamw_kwargs["fused"] = True
        self.optimizer = torch.optim.AdamW(self._all_params, **adamw_kwargs)
        self.scheduler = _build_cosine_warmup_scheduler(
            self.optimizer,
            warmup_steps=config.optim.warmup_steps,
            total_steps=config.optim.total_steps + config.offline.pretrain_steps,
            lr=config.optim.lr,
            min_lr=config.optim.min_lr,
        )
        self.scaler: Optional[torch.amp.GradScaler] = (
            torch.amp.GradScaler("cuda", enabled=True) if self.use_fp16_scaler else None
        )

        # OpponentLeague (manages R-NaD `reg_model` + CPU snapshots + opponent routing)
        self.league = OpponentLeague(
            self.raw_model,
            config.league,
            device=self.device,
            seed=self.seed + 31,
        )

        # Optional in-place Triton block compilation on CUDA (preserves exact state_dict keys)
        if config.optim.compile_blocks and self.device.type == "cuda":
            for blk in self.raw_model.blocks:
                blk.compile(dynamic=True)
            for blk in self.league.reg_model.blocks:
                blk.compile(dynamic=True)

        # Replay pool & trajectory buffer
        self.sample_pool = TrainingSamplePool(capacity=config.optim.replay_capacity)
        self.trajectory = EpisodeTrajectoryBuffer(
            pool=self.sample_pool,
            capacity=config.optim.replay_capacity,
        )

        # Offline replay dataset (gracefully degrades to empty / mix_ratio=0.0 if missing)
        self.offline_dataset = OfflineReplayDataset(
            config.offline.dir,
            max_cached_samples=config.offline.max_cached_samples,
            seed=self.seed + 97,
        )
        self.effective_offline_mix_ratio: float = (
            float(config.offline.mix_ratio) if not self.offline_dataset.is_empty else 0.0
        )

        # Output directory & telemetry tracking
        self.out_dir = Path(config.checkpoint.out_dir)
        if self.is_main_process:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_jsonl_path = self.out_dir / "metrics.jsonl"
        self.metrics_csv_path = self.out_dir / "metrics.csv"

        self.global_step: int = 0
        self.best_loss: float = float("inf")
        self.fuzzer_swaps_total: int = 0
        self.total_env_steps: int = 0
        self._rule_bucket_hits: Counter[int] = Counter()
        self._active_pool_entries: list[RuleEntry] = []
        self._saved_step_ckpts: list[Path] = []
        self._csv_header_written: bool = self.metrics_csv_path.is_file()

        if config.checkpoint.resume_path:
            self.resume(config.checkpoint.resume_path)

    # ------------------------------------------------------------------
    # Rule Pool & Environment Construction
    # ------------------------------------------------------------------

    def _build_rule_pool(
        self,
        *,
        verify_canonical: bool = False,
    ) -> dict[str, Any]:
        """Builds the canonical + Fuzzer rule mix and returns pool metadata."""
        bridge = get_vm_lib()
        pool_mgr = RulePoolManager(bridge=bridge)
        env_cfg = self.config.env

        if env_cfg.canonical_games == "all":
            canon_names: Optional[list[str]] = None
        elif isinstance(env_cfg.canonical_games, str):
            canon_names = [s.strip() for s in env_cfg.canonical_games.split(",") if s.strip()]
        else:
            canon_names = list(env_cfg.canonical_games)

        if canon_names is None:
            canon_entries = pool_mgr.canonical.entries(verify=verify_canonical)
        else:
            canon_entries = [
                pool_mgr.canonical.get_entry(name, verify=verify_canonical) for name in canon_names
            ]

        fuzzer_corpus: Optional[FuzzerCorpus] = None
        if env_cfg.fuzzer_pool_size > 0 and env_cfg.fuzzer_ratio > 0.0:
            corpus_dir = Path(env_cfg.fuzzer_corpus_dir) if env_cfg.fuzzer_corpus_dir else None
            if corpus_dir is not None and self.is_distributed:
                if self.is_main_process and not (corpus_dir / "manifest.json").is_file():
                    generated = pool_mgr.generate_corpus(
                        env_cfg.fuzzer_pool_size,
                        split="train",
                        base_seed=self.seed + 503,
                        probe_episodes=env_cfg.fuzzer_probe_episodes,
                        max_actions_cap=env_cfg.fuzzer_max_actions_cap,
                    )
                    generated.save(corpus_dir)
                if dist.is_available() and dist.is_initialized():
                    dist.barrier()

            if corpus_dir is not None and (corpus_dir / "manifest.json").is_file():
                fuzzer_corpus = FuzzerCorpus.load(
                    corpus_dir,
                    bridge=bridge,
                    verify=verify_canonical,
                    probe_episodes=env_cfg.fuzzer_probe_episodes,
                    max_actions_cap=env_cfg.fuzzer_max_actions_cap,
                )
                pool_mgr.register_checksums(fuzzer_corpus.split, fuzzer_corpus.checksums())
                # Trim or top-up if requested pool size differs
                if len(fuzzer_corpus.entries) > env_cfg.fuzzer_pool_size:
                    fuzzer_corpus = FuzzerCorpus(
                        split=fuzzer_corpus.split,
                        base_seed=fuzzer_corpus.base_seed,
                        entries=fuzzer_corpus.entries[: env_cfg.fuzzer_pool_size],
                        stats=fuzzer_corpus.stats,
                    )
            else:
                fuzzer_corpus = pool_mgr.generate_corpus(
                    env_cfg.fuzzer_pool_size,
                    split="train",
                    base_seed=self.seed + 503,
                    probe_episodes=env_cfg.fuzzer_probe_episodes,
                    max_actions_cap=env_cfg.fuzzer_max_actions_cap,
                )
                if corpus_dir is not None and self.is_main_process:
                    fuzzer_corpus.save(corpus_dir)

        rules, weights, entries = pool_mgr.build_training_mix(
            canonical_names=[e.name for e in canon_entries] if canon_names is not None else None,
            fuzzer_corpus=fuzzer_corpus,
            fuzzer_ratio=env_cfg.fuzzer_ratio,
        )

        num_canon = len(canon_entries)
        fuzzer_slot_indices = list(range(num_canon, len(entries)))
        fuzzer_slot_weight = (
            weights[fuzzer_slot_indices[0]] if fuzzer_slot_indices else 0.0
        )

        forbidden_cks = pool_mgr.forbidden_checksums_for("train")
        if fuzzer_corpus is not None:
            forbidden_cks.update(fuzzer_corpus.checksums())

        # Track active pool entries purely for external teacher routing (NEVER enters model/trajectories)
        self._active_pool_entries = list(entries)

        return {
            "bridge": bridge,
            "pool_mgr": pool_mgr,
            "rules": rules,
            "weights": weights,
            "entries": entries,
            "num_canonical": num_canon,
            "fuzzer_slot_indices": fuzzer_slot_indices,
            "fuzzer_slot_weight": fuzzer_slot_weight,
            "exclude_checksums": forbidden_cks,
        }

    def _create_async_env(self, pool_info: Mapping[str, Any]) -> AsyncDoubleBufferedEnv:
        env_cfg = self.config.env
        multi_env = MultiRuleVectorizedEnv(
            pool_info["rules"],
            weights=pool_info["weights"],
            batch_size=env_cfg.batch_size,
            seed=self.seed,
            max_seq_len=env_cfg.max_seq_len,
            max_actions=env_cfg.max_actions,
            permute_symmetry=env_cfg.permute_symmetry,
            resample_rule_on_reset=True,
        )
        return AsyncDoubleBufferedEnv(
            multi_env,
            split_sub_batches=env_cfg.split_sub_batches,
            device=self.device,
            auto_reset=True,
            flags=FUSED_FLAG_ALL,
            seed=self.seed,
        )

    # ------------------------------------------------------------------
    # Unified Checkpoint Save / Resume (Shared Contract with `search/`)
    # ------------------------------------------------------------------

    def _capture_rng_state(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "python_random": random.getstate(),
            "trainer_rng": self._rng.getstate(),
            "torch_cpu": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            try:
                state["torch_cuda"] = torch.cuda.get_rng_state_all()
            except Exception:
                pass
        return state

    def _restore_rng_state(self, state: Mapping[str, Any]) -> None:
        if "python_random" in state and state["python_random"] is not None:
            try:
                random.setstate(state["python_random"])
            except Exception:
                pass
        if "trainer_rng" in state and state["trainer_rng"] is not None:
            try:
                self._rng.setstate(state["trainer_rng"])
            except Exception:
                pass
        if "torch_cpu" in state and state["torch_cpu"] is not None:
            try:
                t_cpu = state["torch_cpu"]
                if isinstance(t_cpu, torch.Tensor):
                    torch.set_rng_state(t_cpu.cpu())
            except Exception:
                pass
        if "torch_cuda" in state and state["torch_cuda"] is not None and torch.cuda.is_available():
            try:
                torch.cuda.set_rng_state_all(state["torch_cuda"])
            except Exception:
                pass

    def build_checkpoint_dict(self) -> dict[str, Any]:
        """Builds the unified checkpoint payload shared with `search/`."""
        return {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "step": int(self.global_step),
            "model_config": self.raw_model.config.to_dict(),
            "fast_leaf_config": self.raw_fast_leaf.config.to_dict(),
            "model_state_dict": {
                k: v.detach().cpu() for k, v in self.raw_model.state_dict().items()
            },
            "fast_leaf_state_dict": {
                k: v.detach().cpu() for k, v in self.raw_fast_leaf.state_dict().items()
            },
            "reg_model_state_dict": {
                k: v.detach().cpu() for k, v in self.league.reg_model.state_dict().items()
            },
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.state_dict() if self.scheduler is not None else None
            ),
            "scaler_state_dict": (
                self.scaler.state_dict() if self.scaler is not None else None
            ),
            "league_state": self.league.state_dict(),
            "train_config": self.config.to_dict(),
            "rng_state": self._capture_rng_state(),
        }

    def save_checkpoint(
        self,
        *,
        tag: Optional[str] = None,
        is_best: bool = False,
    ) -> Optional[Path]:
        """Atomically writes `step_XXXXXXX.pt`, updates `latest.pt`, and enforces `keep_last_k`."""
        if not self.is_main_process:
            return None
        self.out_dir.mkdir(parents=True, exist_ok=True)
        payload = self.build_checkpoint_dict()

        fname = f"{tag}.pt" if tag else f"step_{self.global_step:07d}.pt"
        ckpt_path = self.out_dir / fname
        tmp_path = self.out_dir / f".{fname}.tmp"
        torch.save(payload, tmp_path)
        tmp_path.replace(ckpt_path)

        latest_tmp = self.out_dir / ".latest.pt.tmp"
        torch.save(payload, latest_tmp)
        latest_tmp.replace(self.out_dir / "latest.pt")

        if is_best:
            best_tmp = self.out_dir / ".best.pt.tmp"
            torch.save(payload, best_tmp)
            best_tmp.replace(self.out_dir / "best.pt")

        if tag is None:
            self._saved_step_ckpts.append(ckpt_path)
            keep_k = max(1, int(self.config.checkpoint.keep_last_k))
            while len(self._saved_step_ckpts) > keep_k:
                old = self._saved_step_ckpts.pop(0)
                if old.is_file() and old != ckpt_path:
                    try:
                        old.unlink()
                    except OSError:
                        pass
        return ckpt_path

    def resume(self, checkpoint_path: str | Path) -> int:
        """Restores full training state from a unified checkpoint file and returns resumed `step`."""
        p = Path(checkpoint_path)
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {p}")
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        fmt_ver = int(ckpt.get("format_version", 0))
        if fmt_ver != CHECKPOINT_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported checkpoint format_version={fmt_ver}; expected {CHECKPOINT_FORMAT_VERSION}"
            )

        self.raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.raw_fast_leaf.load_state_dict(ckpt["fast_leaf_state_dict"], strict=True)
        if "reg_model_state_dict" in ckpt and ckpt["reg_model_state_dict"] is not None:
            self.league.reg_model.load_state_dict(ckpt["reg_model_state_dict"], strict=True)
            self.league.reg_model.eval()
        if "optimizer_state_dict" in ckpt and ckpt["optimizer_state_dict"] is not None:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if (
            self.scheduler is not None
            and "scheduler_state_dict" in ckpt
            and ckpt["scheduler_state_dict"] is not None
        ):
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if (
            self.scaler is not None
            and "scaler_state_dict" in ckpt
            and ckpt["scaler_state_dict"] is not None
        ):
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        if "league_state" in ckpt and isinstance(ckpt["league_state"], Mapping):
            self.league.load_state_dict(ckpt["league_state"])
        if "rng_state" in ckpt and isinstance(ckpt["rng_state"], Mapping):
            self._restore_rng_state(ckpt["rng_state"])

        self.global_step = int(ckpt.get("step", 0))
        return self.global_step

    def load_weights_only(self, checkpoint_path: str | Path) -> int:
        """Warm-starts `UniCardLM`, `FastLeafHead`, and `reg_model` weights from a checkpoint
        while keeping a fresh optimizer, LR schedule, and `global_step = 0`."""
        p = Path(checkpoint_path)
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {p}")
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        self.raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if "fast_leaf_state_dict" in ckpt and ckpt["fast_leaf_state_dict"] is not None:
            self.raw_fast_leaf.load_state_dict(ckpt["fast_leaf_state_dict"], strict=True)
        self.league.sync_reg_model(self.raw_model)
        self.league.add_snapshot(self.raw_model, step=0)
        return int(ckpt.get("step", 0))

    # ------------------------------------------------------------------
    # Single Training Micro-Batch Forward & Four-Term Joint Loss
    # ------------------------------------------------------------------

    def _compute_batch_losses(
        self,
        train_batch: Mapping[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Runs `UniCardLM` + `FastLeafHead` and computes the four-term joint loss (`docs/02` §4.1).

        Notice: `train_batch` contains strictly Zero Game-ID tensors.
        """
        cfg = self.config
        with torch.amp.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            out = self.model(
                train_batch,
                compute_ntp=True,
                compute_belief=True,
                compute_value=True,
                compute_policy=True,
                top_k=cfg.losses.top_k,
            )

            # 1. NTP loss (history stream + lossless terminal winning-move event)
            assert out.ntp_logits is not None
            loss_hist_ntp, hist_m = compute_history_ntp_loss(
                out.ntp_logits,
                train_batch["obs_tokens"],
                train_batch["history_ntp_starts"],
                train_batch["history_ntp_ends"],
            )
            loss_term_ntp, term_m = compute_terminal_event_ntp_loss(
                self.raw_model,
                out.z_root,
                train_batch["last_event_tokens"],
                train_batch["last_event_lens"],
                train_batch["terminal_flags"],
            )
            loss_ntp = (
                cfg.losses.lambda_ntp * loss_hist_ntp
                + cfg.losses.lambda_terminal_ntp * loss_term_ntp
            )

            # 2. Pointer Belief + Sinkhorn loss
            assert out.belief_probs is not None and out.belief_log_probs is not None
            loss_belief_raw, bel_m = compute_belief_loss(
                out.belief_probs,
                out.belief_log_probs,
                train_batch["belief_targets"],
                train_batch["hidden_capacities"],
                train_batch["unseen_counts"],
            )
            loss_belief = cfg.losses.lambda_belief * loss_belief_raw

            # 3. R-NaD Policy (NeuRD + entropy + Stage-1 aux + Stage-2 Q) + 51-bucket Value
            rnad_res = compute_rnad_step_losses(
                out,
                chosen_actions=train_batch["chosen_actions"],
                behavior_log_probs=train_batch["behavior_log_probs"],
                reg_action_log_probs=train_batch["reg_log_probs"],
                advantages=train_batch["advantages"],
                value_targets_rel=train_batch["value_targets_rel"],
                rule_num_seats=train_batch["rule_num_seats"],
                unit_stakes=train_batch["unit_stakes"],
                is_learner_mask=train_batch["is_learner_mask"],
                vm_target_lo=train_batch.get("value_bucket_lo"),
                vm_target_hi=train_batch.get("value_bucket_hi"),
                vm_target_hi_weight=train_batch.get("value_bucket_hi_weight"),
                has_vm_twohot=train_batch.get("has_vm_twohot"),
                is_expert_demo_mask=train_batch.get("is_expert_demo_mask"),
                eta=cfg.rnad.eta,
                vtrace_rho_bar=cfg.rnad.vtrace_rho_bar,
                neurd_clip=cfg.rnad.neurd_clip,
                entropy_coef=cfg.rnad.entropy_coef,
                stage1_aux_coef=cfg.losses.stage1_aux_coef,
                expert_bc_coef=cfg.losses.expert_bc_coef,
                expert_bc_label_smoothing=cfg.losses.expert_bc_label_smoothing,
                value_loss_coef=cfg.rnad.value_loss_coef,
                policy_loss_coef=cfg.rnad.policy_loss_coef,
                q_value_loss_coef=cfg.rnad.q_value_loss_coef,
                vm_terminal_value_mix=cfg.rnad.vm_terminal_value_mix,
            )
            loss_rnad = rnad_res["loss_rnad"]

            # 4. FastLeafHead KL distillation from backbone `SELF` 51-bucket value logits
            assert out.value_logits is not None
            loss_leaf_raw, leaf_m = compute_fast_leaf_distill_loss(
                self.fast_leaf,
                out.z_root,
                train_batch["leaf_features"],
                out.value_logits[:, 0, :],
            )
            loss_leaf = cfg.losses.lambda_leaf * loss_leaf_raw

            loss_total = loss_rnad + loss_ntp + loss_belief + loss_leaf

        metrics = {
            "loss_total": float(loss_total.detach().item()),
            "loss_rnad": float(loss_rnad.detach().item()),
            "loss_policy": float(rnad_res["loss_policy"].detach().item()),
            "loss_bc": float(rnad_res["loss_bc"].detach().item()),
            "loss_value": float(rnad_res["loss_value"].detach().item()),
            "loss_ntp": float(loss_ntp.detach().item()),
            "loss_belief": float(loss_belief.detach().item()),
            "loss_leaf": float(loss_leaf.detach().item()),
            "entropy": float(rnad_res["entropy"]),
            "kl_to_reg": float(rnad_res["kl_to_reg"]),
            "mean_rho": float(rnad_res["mean_rho"]),
            "learner_fraction": float(rnad_res["learner_fraction"]),
            "expert_fraction": float(rnad_res["expert_fraction"]),
            "sinkhorn_row_err": max(
                float(out.belief_max_row_err), float(bel_m["belief_max_row_err"])
            ),
            "sinkhorn_col_err": max(
                float(out.belief_max_col_err), float(bel_m["belief_max_col_err"])
            ),
            "ntp_history_tokens": float(hist_m["ntp_history_tokens"]),
            "ntp_terminal_tokens": float(term_m["ntp_terminal_tokens"]),
            "belief_kl": float(bel_m["belief_kl"]),
            "leaf_distill_kl": float(leaf_m["leaf_distill_kl"]),
        }
        return loss_total, metrics

    def _compute_per_head_grad_norms(self) -> dict[str, float]:
        m = self.raw_model
        ntp_mods: list[nn.Module | Optional[nn.Parameter]] = (
            [m.ntp_bias, m.token_embed] if m.config.tie_word_embeddings else [m.ntp_proj]
        )
        return {
            "ntp": _module_grad_norm(ntp_mods),
            "belief": _module_grad_norm([m.belief_anchor_proj, m.belief_card_proj]),
            "value": _module_grad_norm([m.value_head]),
            "policy": _module_grad_norm(
                [m.policy_s1_query, m.policy_s2_act_proj, m.policy_s2_logit_head, m.policy_s2_q_head]
            ),
            "leaf_distill": _module_grad_norm([self.raw_fast_leaf]),
        }

    def _optimizer_step_from_batches(
        self,
        micro_batches: list[dict[str, torch.Tensor]],
        *,
        collect_head_grads: bool = False,
    ) -> dict[str, Any]:
        """Executes gradient accumulation, finite-value guard, grad clipping, and AdamW step."""
        self.model.train()
        self.fast_leaf.train()
        self.optimizer.zero_grad(set_to_none=True)

        n_micro = max(1, len(micro_batches))
        accum_metrics: dict[str, float] = {}
        max_row_err = 0.0
        max_col_err = 0.0

        for mb_idx, mb in enumerate(micro_batches):
            use_no_sync = self.is_distributed and mb_idx < n_micro - 1
            with contextlib.ExitStack() as sync_stack:
                if use_no_sync:
                    if hasattr(self.model, "no_sync"):
                        sync_stack.enter_context(self.model.no_sync())
                    if hasattr(self.fast_leaf, "no_sync"):
                        sync_stack.enter_context(self.fast_leaf.no_sync())
                loss_total, m = self._compute_batch_losses(mb)
                if not bool(torch.isfinite(loss_total).all().item()):
                    raise FloatingPointError(
                        f"Non-finite loss detected at step {self.global_step}: {m}"
                    )
                scaled_loss = loss_total / float(n_micro)
                if self.scaler is not None:
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

            for k, v in m.items():
                if k == "sinkhorn_row_err":
                    max_row_err = max(max_row_err, v)
                elif k == "sinkhorn_col_err":
                    max_col_err = max(max_col_err, v)
                else:
                    accum_metrics[k] = accum_metrics.get(k, 0.0) + v / float(n_micro)

        accum_metrics["sinkhorn_row_err"] = max_row_err
        accum_metrics["sinkhorn_col_err"] = max_col_err

        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)

        head_grads = self._compute_per_head_grad_norms() if collect_head_grads else {}
        grad_norm_t = torch.nn.utils.clip_grad_norm_(
            self._all_params, max_norm=float(self.config.optim.grad_clip_norm)
        )
        grad_norm = float(grad_norm_t.item())
        if not math.isfinite(grad_norm):
            raise FloatingPointError(
                f"Non-finite grad_norm={grad_norm} at step {self.global_step}"
            )

        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        self.scheduler.step()
        self.global_step += 1

        accum_metrics["grad_norm"] = grad_norm
        accum_metrics["lr"] = float(self.optimizer.param_groups[0]["lr"])
        if collect_head_grads:
            accum_metrics["head_grads"] = head_grads  # type: ignore[assignment]
        return accum_metrics

    def _sample_mixed_minibatch(
        self,
        *,
        offline_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Samples a training minibatch blending online replay and optional offline replay."""
        mb_size = int(self.config.optim.minibatch_size)
        if offline_only:
            recs = self.offline_dataset.sample_records(mb_size, rng=self._rng)
            if not recs:
                raise RuntimeError("Requested offline_only minibatch from empty OfflineReplayDataset")
            return collate_transitions(recs, device=self.device)

        n_off = 0
        if self.effective_offline_mix_ratio > 0.0 and not self.offline_dataset.is_empty:
            n_off = min(mb_size, max(1, int(round(mb_size * self.effective_offline_mix_ratio))))
        n_on = mb_size - n_off

        chosen_recs: list[TransitionRecord] = []
        if n_off > 0:
            chosen_recs.extend(self.offline_dataset.sample_records(n_off, rng=self._rng))
        if n_on > 0:
            if len(self.sample_pool) > 0:
                chosen_recs.extend(self.sample_pool.sample_records(n_on, rng=self._rng))
            else:
                # Fallback if pool is still warming up: borrow in-flight records (bootstrap value=0)
                inflight_recs: list[TransitionRecord] = []
                for _, (_, ep_recs) in self.trajectory._inflight.items():
                    inflight_recs.extend(ep_recs)
                if inflight_recs:
                    chosen_recs.extend(
                        [self._rng.choice(inflight_recs) for _ in range(n_on)]
                    )
                elif not self.offline_dataset.is_empty:
                    chosen_recs.extend(self.offline_dataset.sample_records(n_on, rng=self._rng))

        if not chosen_recs:
            raise RuntimeError(
                "No training transitions available in online pool, inflight buffer, or offline dataset"
            )
        return collate_transitions(chosen_recs, device=self.device)

    def _log_step_metrics(self, row: dict[str, Any]) -> None:
        if not self.is_main_process:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with self.metrics_jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        write_header = not self._csv_header_written or not self.metrics_csv_path.is_file()
        with self.metrics_csv_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=_CSV_FIELDS, extrasaction="ignore")
            if write_header:
                writer.writeheader()
                self._csv_header_written = True
            writer.writerow(row)

    def _active_rule_names(self) -> Optional[list[str]]:
        if not self._active_pool_entries:
            return None
        return [e.name for e in self._active_pool_entries]

    def _teachers_loaded_summary(self) -> dict[str, Any]:
        reg = self.league.teacher_registry
        if reg is None:
            return {}
        desc = reg.describe()
        return {
            tname: {
                "is_neural": bool(info["is_neural"]),
                "is_weights_loaded": bool(info["is_weights_loaded"]),
            }
            for tname, info in desc.get("teachers", {}).items()
        }

    def _collect_one_env_step(
        self,
        aenv: AsyncDoubleBufferedEnv,
        batch: Mapping[str, torch.Tensor],
        *,
        is_first_step: bool = False,
    ) -> tuple[dict[str, torch.Tensor], list[TransitionRecord]]:
        """Executes one environment step through `OpponentLeague` + `EpisodeTrajectoryBuffer`."""
        bank_idx = int(aenv.active_bank_idx or 0)
        harvested: list[TransitionRecord] = []
        if not is_first_step:
            harvested = self.trajectory.on_step_feedback(
                bank_idx,
                batch,
                gamma=self.config.rnad.gamma,
                eta=self.config.rnad.eta,
                rho_bar=self.config.rnad.vtrace_rho_bar,
                c_bar=self.config.rnad.vtrace_c_bar,
            )

        # Telemetry-only rule bucket counter (NEVER fed to model)
        if "rule_indices" in batch:
            r_idxs = safe_to_long(batch["rule_indices"].detach().cpu()).tolist()
            self._rule_bucket_hits.update(r_idxs)

        act_out = self.league.act_batch(
            bank_idx,
            batch,
            self.raw_model,
            top_k=self.config.losses.top_k,
            amp_dtype=self.amp_dtype,
            rule_names_by_idx=self._active_rule_names(),
        )
        self.trajectory.record_step(
            bank_idx,
            batch,
            chosen_actions=act_out["chosen_actions"],
            behavior_log_probs=act_out["behavior_log_probs"],
            policy_log_probs=act_out["policy_log_probs"],
            reg_log_probs=act_out["reg_log_probs"],
            seat_expected_values_rel=act_out["seat_expected_values_rel"],
            is_learner_mask=act_out["is_learner_mask"],
            is_expert_demo_mask=act_out.get("is_expert_demo_mask"),
        )

        acts_u16 = act_out["chosen_actions"].detach().cpu().to(torch.uint16)
        self.total_env_steps += int(acts_u16.numel())
        next_batch = aenv.step_async(acts_u16)
        return next_batch, harvested

    # ------------------------------------------------------------------
    # Public Workflows: Preflight, Record, Train
    # ------------------------------------------------------------------

    def run_preflight(
        self,
        *,
        steps: int = 4,
        verify_canonical: bool = False,
    ) -> dict[str, Any]:
        """Validates VM cdylib, rules, Fuzzer admission, memory estimate, 0 NaN/Inf,
        all-5-head positive gradients, Sinkhorn error < 1e-2, and mid-run `upsert_rule`."""
        t0 = time.perf_counter()
        pool_info = self._build_rule_pool(verify_canonical=verify_canonical)
        mem_est = estimate_memory_budget_mb(
            self.raw_model, self.raw_fast_leaf, self.config, self.amp_dtype
        )

        head_grad_max = {
            "ntp": 0.0,
            "belief": 0.0,
            "value": 0.0,
            "policy": 0.0,
            "leaf_distill": 0.0,
        }
        max_row_err = 0.0
        max_col_err = 0.0
        hot_swapped = False
        step_losses: list[float] = []

        feeder: Optional[LiveFuzzerFeeder] = None
        if pool_info["fuzzer_slot_indices"]:
            feeder = LiveFuzzerFeeder(
                base_seed=self.seed + 9001,
                probe_episodes=self.config.env.fuzzer_probe_episodes,
                max_actions_cap=self.config.env.fuzzer_max_actions_cap,
                exclude_checksums=pool_info["exclude_checksums"],
                buffer_size=2,
                bridge=pool_info["bridge"],
            )

        with self._create_async_env(pool_info) as aenv:
            batch = aenv.reset_async(seed=self.seed)
            n_pre = max(4, min(16, int(self.config.optim.prefill_steps)))
            for i in range(n_pre):
                batch, _ = self._collect_one_env_step(aenv, batch, is_first_step=(i == 0))

            for st in range(max(1, int(steps))):
                batch, _ = self._collect_one_env_step(aenv, batch, is_first_step=False)
                if st == max(1, int(steps)) // 2 and feeder is not None and not hot_swapped:
                    slot_idx = pool_info["fuzzer_slot_indices"][0]
                    new_entry = feeder.swap_once(
                        aenv, slot_idx, weight=pool_info["fuzzer_slot_weight"], timeout=0.0
                    )
                    if 0 <= slot_idx < len(self._active_pool_entries):
                        self._active_pool_entries[slot_idx] = new_entry
                    hot_swapped = True

                mb = self._sample_mixed_minibatch(offline_only=False)
                m = self._optimizer_step_from_batches([mb], collect_head_grads=True)
                step_losses.append(float(m["loss_total"]))
                max_row_err = max(max_row_err, float(m["sinkhorn_row_err"]))
                max_col_err = max(max_col_err, float(m["sinkhorn_col_err"]))
                for hk, hv in m["head_grads"].items():
                    head_grad_max[hk] = max(head_grad_max[hk], float(hv))

        checks = {
            "vm_loaded": True,
            "num_rules_pool": len(pool_info["rules"]),
            "num_canonical": pool_info["num_canonical"],
            "num_fuzzer": len(pool_info["fuzzer_slot_indices"]),
            "fast_leaf_under_400k": self.raw_fast_leaf.num_parameters() < 400_000,
            "all_losses_finite": all(math.isfinite(x) for x in step_losses),
            "all_five_heads_grad_positive": all(v > 0.0 for v in head_grad_max.values()),
            "sinkhorn_under_1e2": max_row_err < 1e-2 and max_col_err < 1e-2,
            "fuzzer_hot_swap_ok": hot_swapped or (len(pool_info["fuzzer_slot_indices"]) == 0),
        }
        passed = all(
            bool(checks[k])
            for k in (
                "vm_loaded",
                "fast_leaf_under_400k",
                "all_losses_finite",
                "all_five_heads_grad_positive",
                "sinkhorn_under_1e2",
                "fuzzer_hot_swap_ok",
            )
        )
        return {
            "status": "PASS" if passed else "FAIL",
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "device": str(self.device),
            "amp_dtype": str(self.amp_dtype) if self.amp_dtype is not None else "fp32",
            "model_preset": self.config.model.preset,
            "memory_estimate": mem_est,
            "offline_dataset": self.offline_dataset.summary(),
            "teachers_loaded": self._teachers_loaded_summary(),
            "league_role_counts": dict(self.league.role_step_counts),
            "checks": checks,
            "head_grad_max": {k: round(v, 6) for k, v in head_grad_max.items()},
            "max_sinkhorn_row_err": max_row_err,
            "max_sinkhorn_col_err": max_col_err,
            "step_losses": [round(x, 4) for x in step_losses],
            "completed_episodes": {
                "normal": self.trajectory.completed_normal_episodes,
                "truncated": self.trajectory.completed_truncated_episodes,
                "pool_size": len(self.sample_pool),
            },
        }

    def record_offline_dataset(
        self,
        out_dir: str | Path,
        *,
        steps: int = 32,
        shard_size: int = 256,
    ) -> dict[str, Any]:
        """Collects completed Zero Game-ID episodes into `.pt` shards + `index.jsonl`."""
        t0 = time.perf_counter()
        pool_info = self._build_rule_pool(verify_canonical=False)
        with TrajectoryRecorder(out_dir, shard_size=shard_size) as rec:
            with self._create_async_env(pool_info) as aenv:
                batch = aenv.reset_async(seed=self.seed)
                for i in range(max(1, int(steps))):
                    batch, harvested = self._collect_one_env_step(
                        aenv, batch, is_first_step=(i == 0)
                    )
                    if harvested:
                        rec.add(harvested)
        written = rec.total_written
        shards = rec.shards_written
        return {
            "out_dir": str(Path(out_dir)),
            "env_steps": int(steps),
            "written_transitions": int(written),
            "shards_written": int(shards),
            "normal_episodes": self.trajectory.completed_normal_episodes,
            "truncated_episodes": self.trajectory.completed_truncated_episodes,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    def train(
        self,
        *,
        max_steps: Optional[int] = None,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Runs Stage-1 optional offline pretraining + Stage-2 online R-NaD multi-rule training."""
        cfg = self.config
        target_total_steps = int(max_steps) if max_steps is not None else int(cfg.optim.total_steps)
        t_run_start = time.perf_counter()

        # --- Stage 1: Optional Offline Cold-Start Pretraining ---
        offline_steps_done = 0
        if (
            cfg.offline.pretrain_steps > 0
            and not self.offline_dataset.is_empty
            and self.global_step == 0
        ):
            for _ in range(int(cfg.offline.pretrain_steps)):
                t_st = time.perf_counter()
                mbs = [
                    self._sample_mixed_minibatch(offline_only=True)
                    for _ in range(cfg.optim.grad_accum_steps)
                ]
                m = self._optimizer_step_from_batches(mbs, collect_head_grads=False)
                offline_steps_done += 1
                if self.global_step % cfg.checkpoint.log_interval == 0 or offline_steps_done == cfg.offline.pretrain_steps:
                    row = {
                        "step": self.global_step,
                        "phase": "offline_pretrain",
                        **m,
                        "replay_size": len(self.sample_pool),
                        "normal_episodes": self.trajectory.completed_normal_episodes,
                        "truncated_episodes": self.trajectory.completed_truncated_episodes,
                        "fuzzer_swaps": self.fuzzer_swaps_total,
                        "env_steps_per_sec": 0.0,
                        "step_time_ms": round((time.perf_counter() - t_st) * 1000.0, 2),
                    }
                    self._log_step_metrics(row)
            # Align R-NaD reference policy after offline warm-up
            self.league.sync_reg_model(self.raw_model)

        # --- Stage 2: Online R-NaD + OpponentLeague + Dynamic Fuzzer Hot-Swap ---
        if verbose and self.is_main_process and self.league.teacher_registry is not None:
            print(self.league.teacher_registry.summary())

        pool_info = self._build_rule_pool(verify_canonical=False)
        fuzzer_slots: list[int] = pool_info["fuzzer_slot_indices"]
        fuzzer_weight: float = float(pool_info["fuzzer_slot_weight"])
        next_swap_slot_cursor = 0

        feeder: Optional[LiveFuzzerFeeder] = None
        if cfg.env.fuzzer_swap_interval > 0 and fuzzer_slots:
            feeder = LiveFuzzerFeeder(
                base_seed=self.seed + 19001,
                probe_episodes=cfg.env.fuzzer_probe_episodes,
                max_actions_cap=cfg.env.fuzzer_max_actions_cap,
                exclude_checksums=pool_info["exclude_checksums"],
                buffer_size=4,
                bridge=pool_info["bridge"],
            )
            feeder.start()

        online_steps_done = 0
        max_row_err = 0.0
        max_col_err = 0.0
        head_grad_seen = {
            "ntp": 0,
            "belief": 0,
            "value": 0,
            "policy": 0,
            "leaf_distill": 0,
        }
        loss_history: list[float] = []
        last_ckpt_path: Optional[Path] = None

        try:
            with self._create_async_env(pool_info) as aenv:
                batch = aenv.reset_async(seed=self.seed)

                # No-grad prefill so initial updates already include terminal value & NTP targets
                for pre_i in range(int(cfg.optim.prefill_steps)):
                    batch, _ = self._collect_one_env_step(
                        aenv, batch, is_first_step=(pre_i == 0)
                    )

                is_first_online = cfg.optim.prefill_steps == 0
                while self.global_step < target_total_steps:
                    t_st = time.perf_counter()
                    env_steps_before = self.total_env_steps

                    # Rollout + overlap last submit_actions_async with learner forward/backward
                    n_roll = int(cfg.optim.rollout_steps_per_update)
                    for r_i in range(n_roll - 1):
                        batch, _ = self._collect_one_env_step(
                            aenv, batch, is_first_step=is_first_online
                        )
                        is_first_online = False

                    # Final rollout step overlapped with optimizer step
                    bank_idx = int(aenv.active_bank_idx or 0)
                    if not is_first_online:
                        self.trajectory.on_step_feedback(
                            bank_idx,
                            batch,
                            gamma=cfg.rnad.gamma,
                            eta=cfg.rnad.eta,
                            rho_bar=cfg.rnad.vtrace_rho_bar,
                            c_bar=cfg.rnad.vtrace_c_bar,
                        )
                    is_first_online = False

                    if "rule_indices" in batch:
                        self._rule_bucket_hits.update(
                            safe_to_long(batch["rule_indices"].detach().cpu()).tolist()
                        )

                    act_out = self.league.act_batch(
                        bank_idx,
                        batch,
                        self.raw_model,
                        top_k=cfg.losses.top_k,
                        amp_dtype=self.amp_dtype,
                        rule_names_by_idx=self._active_rule_names(),
                    )
                    self.trajectory.record_step(
                        bank_idx,
                        batch,
                        chosen_actions=act_out["chosen_actions"],
                        behavior_log_probs=act_out["behavior_log_probs"],
                        policy_log_probs=act_out["policy_log_probs"],
                        reg_log_probs=act_out["reg_log_probs"],
                        seat_expected_values_rel=act_out["seat_expected_values_rel"],
                        is_learner_mask=act_out["is_learner_mask"],
                        is_expert_demo_mask=act_out.get("is_expert_demo_mask"),
                    )
                    acts_u16 = act_out["chosen_actions"].detach().cpu().to(torch.uint16)
                    self.total_env_steps += int(acts_u16.numel())
                    aenv.submit_actions_async(acts_u16)

                    # Learner update runs concurrently while background VM worker executes step_and_encode
                    mbs = [
                        self._sample_mixed_minibatch(offline_only=False)
                        for _ in range(cfg.optim.grad_accum_steps)
                    ]
                    check_grads = (online_steps_done < 3) or (
                        (self.global_step + 1) % cfg.checkpoint.log_interval == 0
                    )
                    m = self._optimizer_step_from_batches(mbs, collect_head_grads=check_grads)
                    online_steps_done += 1

                    # Receive next ready batch from background worker
                    batch = aenv.recv_next_batch()

                    loss_val = float(m["loss_total"])
                    loss_history.append(loss_val)
                    max_row_err = max(max_row_err, float(m["sinkhorn_row_err"]))
                    max_col_err = max(max_col_err, float(m["sinkhorn_col_err"]))
                    if check_grads and "head_grads" in m:
                        for hk, hv in m["head_grads"].items():
                            if float(hv) > 0.0:
                                head_grad_seen[hk] += 1

                    # Periodic R-NaD reference policy sync
                    if self.global_step % cfg.rnad.reg_sync_interval == 0:
                        self.league.sync_reg_model(self.raw_model)

                    # Periodic League historical snapshot
                    if cfg.league.enabled and self.global_step % cfg.league.snapshot_interval == 0:
                        self.league.add_snapshot(self.raw_model, self.global_step)

                    # Periodic live Fuzzer hot-swap via `upsert_rule()`
                    if (
                        feeder is not None
                        and cfg.env.fuzzer_swap_interval > 0
                        and self.global_step % cfg.env.fuzzer_swap_interval == 0
                    ):
                        target_slot = fuzzer_slots[next_swap_slot_cursor % len(fuzzer_slots)]
                        next_swap_slot_cursor += 1
                        new_entry = feeder.swap_once(
                            aenv, target_slot, weight=fuzzer_weight, timeout=0.0
                        )
                        if 0 <= target_slot < len(self._active_pool_entries):
                            self._active_pool_entries[target_slot] = new_entry
                        self.fuzzer_swaps_total += 1

                    # Periodic Checkpoint save
                    is_best = loss_val < self.best_loss
                    if is_best:
                        self.best_loss = loss_val
                    if (
                        cfg.checkpoint.save_interval > 0
                        and self.global_step % cfg.checkpoint.save_interval == 0
                    ):
                        last_ckpt_path = self.save_checkpoint(is_best=is_best)

                    dt = max(1e-6, time.perf_counter() - t_st)
                    env_sps = float(self.total_env_steps - env_steps_before) / dt

                    if (
                        self.global_step % cfg.checkpoint.log_interval == 0
                        or self.global_step == target_total_steps
                    ):
                        row = {
                            "step": self.global_step,
                            "phase": "online_rnad",
                            **{k: v for k, v in m.items() if k != "head_grads"},
                            "replay_size": len(self.sample_pool),
                            "normal_episodes": self.trajectory.completed_normal_episodes,
                            "truncated_episodes": self.trajectory.completed_truncated_episodes,
                            "fuzzer_swaps": self.fuzzer_swaps_total,
                            "teacher_steps": int(self.league.role_step_counts.get(ROLE_TEACHER, 0)),
                            "env_steps_per_sec": round(env_sps, 1),
                            "step_time_ms": round(dt * 1000.0, 2),
                        }
                        self._log_step_metrics(row)
                        if verbose and self.is_main_process:
                            teacher_suffix = (
                                f" teacher={row['teacher_steps']}"
                                if self.league.teacher_registry is not None
                                else ""
                            )
                            print(
                                f"[step {self.global_step:6d}/{target_total_steps}] "
                                f"loss={row['loss_total']:.4f} "
                                f"(rnad={row['loss_rnad']:.4f} ntp={row['loss_ntp']:.4f} "
                                f"bel={row['loss_belief']:.4f} leaf={row['loss_leaf']:.4f}) "
                                f"ent={row['entropy']:.3f} kl={row['kl_to_reg']:.3f} "
                                f"sinkhorn=({row['sinkhorn_row_err']:.2e},{row['sinkhorn_col_err']:.2e}) "
                                f"ep={row['normal_episodes']}/{row['truncated_episodes']} "
                                f"swaps={self.fuzzer_swaps_total}{teacher_suffix} "
                                f"sps={row['env_steps_per_sec']:.0f}"
                            )
        finally:
            if feeder is not None:
                feeder.stop()

        # Final checkpoint save at end of training
        if cfg.checkpoint.save_interval > 0 or last_ckpt_path is None:
            last_ckpt_path = self.save_checkpoint(is_best=(bool(loss_history) and loss_history[-1] <= self.best_loss))

        elapsed = time.perf_counter() - t_run_start
        return {
            "global_step": self.global_step,
            "offline_steps_done": offline_steps_done,
            "online_steps_done": online_steps_done,
            "elapsed_sec": round(elapsed, 3),
            "total_env_steps": self.total_env_steps,
            "env_steps_per_sec": round(self.total_env_steps / max(elapsed, 1e-6), 1),
            "last_loss": loss_history[-1] if loss_history else 0.0,
            "best_loss": self.best_loss if math.isfinite(self.best_loss) else 0.0,
            "max_sinkhorn_row_err": max_row_err,
            "max_sinkhorn_col_err": max_col_err,
            "head_grad_seen": head_grad_seen,
            "fuzzer_swaps_total": self.fuzzer_swaps_total,
            "reg_sync_count": self.league.reg_sync_count,
            "league_snapshots": len(self.league.snapshots),
            "league_role_counts": dict(self.league.role_step_counts),
            "teachers_loaded": self._teachers_loaded_summary(),
            "normal_episodes": self.trajectory.completed_normal_episodes,
            "truncated_episodes": self.trajectory.completed_truncated_episodes,
            "unique_rule_slots_seen": len(self._rule_bucket_hits),
            "last_checkpoint": str(last_ckpt_path) if last_ckpt_path is not None else None,
            "metrics_jsonl": str(self.metrics_jsonl_path),
            "metrics_csv": str(self.metrics_csv_path),
        }


__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "setup_distributed",
    "estimate_memory_budget_mb",
    "UniCardTrainer",
]
