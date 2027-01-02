"""Structured YAML/CLI training configuration for `UniCardLM` + `FastLeafHead` R-NaD training.

Strictly Zero Game-ID: `env.canonical_games` and Fuzzer pool settings control only the VM rule
pool; no game names or rule indices are ever exposed to neural network inputs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch
import yaml

from model.config import FastLeafConfig, UniCardLMConfig

VALID_AMP_MODES: tuple[str, ...] = ("auto", "bf16", "fp16", "none")
VALID_DEVICES: tuple[str, ...] = ("auto", "cuda", "cpu")


@dataclass
class ModelTrainConfig:
    """Architecture preset and optional overrides for `UniCardLM` and `FastLeafHead`."""

    preset: str = "base"
    overrides: dict[str, Any] = field(default_factory=dict)
    fast_leaf: dict[str, Any] = field(default_factory=dict)


@dataclass
class EnvTrainConfig:
    """Vectorized multi-rule VM environment and live Fuzzer hot-swap configuration."""

    batch_size: int = 64
    max_seq_len: int = 1024
    max_actions: int = 256
    split_sub_batches: bool = True
    permute_symmetry: bool = True
    fuzzer_ratio: float = 0.40
    fuzzer_pool_size: int = 16
    fuzzer_swap_interval: int = 100
    fuzzer_corpus_dir: Optional[str] = None
    canonical_games: str | list[str] = "all"
    seed: int = 20270101
    torch_threads: Optional[int] = None
    rayon_threads: Optional[int] = None
    fuzzer_probe_episodes: int = 8
    fuzzer_max_actions_cap: int = 4096

    def __post_init__(self) -> None:
        if self.batch_size < 2:
            raise ValueError(f"env.batch_size must be >= 2, got {self.batch_size}")
        if self.split_sub_batches and self.batch_size % 2 != 0:
            raise ValueError(
                f"env.batch_size ({self.batch_size}) must be even when split_sub_batches=True"
            )
        if not (0.0 <= float(self.fuzzer_ratio) <= 1.0):
            raise ValueError(f"env.fuzzer_ratio must be in [0, 1], got {self.fuzzer_ratio}")
        if self.fuzzer_pool_size < 0:
            raise ValueError(f"env.fuzzer_pool_size must be >= 0, got {self.fuzzer_pool_size}")
        if self.fuzzer_swap_interval < 0:
            raise ValueError(
                f"env.fuzzer_swap_interval must be >= 0, got {self.fuzzer_swap_interval}"
            )
        if self.max_seq_len < 64:
            raise ValueError(f"env.max_seq_len must be >= 64, got {self.max_seq_len}")
        if self.max_actions < 4:
            raise ValueError(f"env.max_actions must be >= 4, got {self.max_actions}")


@dataclass
class RNaDConfig:
    """Regularized Nash Dynamics (R-NaD) + V-trace + NeuRD hyperparameters."""

    eta: float = 0.2
    gamma: float = 1.0
    vtrace_rho_bar: float = 1.0
    vtrace_c_bar: float = 1.0
    neurd_clip: float = 2.0
    entropy_coef: float = 0.01
    reg_sync_interval: int = 200
    value_loss_coef: float = 1.0
    policy_loss_coef: float = 1.0
    q_value_loss_coef: float = 0.25
    vm_terminal_value_mix: float = 0.5

    def __post_init__(self) -> None:
        if self.eta < 0.0:
            raise ValueError(f"rnad.eta must be >= 0, got {self.eta}")
        if not (0.0 < float(self.gamma) <= 1.0):
            raise ValueError(f"rnad.gamma must be in (0, 1], got {self.gamma}")
        if self.vtrace_rho_bar <= 0.0 or self.vtrace_c_bar <= 0.0:
            raise ValueError("rnad.vtrace_rho_bar and vtrace_c_bar must be > 0")
        if self.neurd_clip <= 0.0:
            raise ValueError(f"rnad.neurd_clip must be > 0, got {self.neurd_clip}")
        if self.reg_sync_interval < 1:
            raise ValueError(f"rnad.reg_sync_interval must be >= 1, got {self.reg_sync_interval}")
        if not (0.0 <= float(self.vm_terminal_value_mix) <= 1.0):
            raise ValueError(
                f"rnad.vm_terminal_value_mix must be in [0, 1], got {self.vm_terminal_value_mix}"
            )


@dataclass
class LossConfig:
    """Four-term joint loss weights (`docs/02` §4.1) and Stage-1/2 policy alignment."""

    lambda_ntp: float = 1.0
    lambda_terminal_ntp: float = 0.5
    lambda_belief: float = 1.0
    lambda_leaf: float = 0.5
    stage1_aux_coef: float = 0.2
    expert_bc_coef: float = 0.5
    expert_bc_label_smoothing: float = 0.03
    top_k: int = 16

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError(f"losses.top_k must be >= 1, got {self.top_k}")
        if self.expert_bc_coef < 0.0:
            raise ValueError(f"losses.expert_bc_coef must be >= 0, got {self.expert_bc_coef}")
        if not (0.0 <= float(self.expert_bc_label_smoothing) < 0.5):
            raise ValueError(
                "losses.expert_bc_label_smoothing must be in [0, 0.5), "
                f"got {self.expert_bc_label_smoothing}"
            )


@dataclass
class LeagueConfig:
    """Heterogeneous opponent league configuration for multiplayer anti-collusion training."""

    enabled: bool = True
    max_snapshots: int = 8
    snapshot_interval: int = 250
    main_self_play_prob: float = 0.50
    past_snapshot_prob: float = 0.25
    risk_perturbed_prob: float = 0.15
    random_prob: float = 0.10
    teacher_prob: float = 0.0
    risk_temp_low: float = 0.65
    risk_temp_high: float = 1.45
    teacher_device: str = "cpu"
    teacher_douzero_dir: Optional[str] = None
    teacher_danlm_ckpt: Optional[str] = None

    def __post_init__(self) -> None:
        probs = (
            self.main_self_play_prob,
            self.past_snapshot_prob,
            self.risk_perturbed_prob,
            self.random_prob,
            self.teacher_prob,
        )
        if any(float(p) < 0.0 for p in probs):
            raise ValueError(f"All league probabilities must be >= 0, got {probs}")
        total = sum(float(p) for p in probs)
        if total <= 0.0:
            raise ValueError("Sum of league opponent probabilities must be > 0")
        if self.max_snapshots < 0:
            raise ValueError(f"league.max_snapshots must be >= 0, got {self.max_snapshots}")
        if self.snapshot_interval < 1:
            raise ValueError(f"league.snapshot_interval must be >= 1, got {self.snapshot_interval}")
        self.teacher_device = str(self.teacher_device).strip().lower() or "cpu"


@dataclass
class OfflineConfig:
    """Offline/human trajectory replay mixing & Stage-1 supervised cold-start warm-up."""

    dir: Optional[str] = None
    mix_ratio: float = 0.10
    pretrain_steps: int = 0
    max_cached_samples: int = 8192

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.mix_ratio) <= 1.0):
            raise ValueError(f"offline.mix_ratio must be in [0, 1], got {self.mix_ratio}")
        if self.pretrain_steps < 0:
            raise ValueError(f"offline.pretrain_steps must be >= 0, got {self.pretrain_steps}")


@dataclass
class OptimConfig:
    """Optimizer, LR schedule, AMP, device, rollout, and replay minibatch settings."""

    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 1e-2
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_steps: int = 100
    total_steps: int = 1000
    grad_clip_norm: float = 1.0
    grad_accum_steps: int = 1
    amp: str = "auto"
    device: str = "auto"
    prefill_steps: int = 16
    rollout_steps_per_update: int = 1
    replay_capacity: int = 4096
    minibatch_size: int = 32
    compile_blocks: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.betas, (list, tuple)):
            if len(self.betas) != 2:
                raise ValueError(f"optim.betas must have length 2, got {self.betas}")
            self.betas = (float(self.betas[0]), float(self.betas[1]))
        else:
            raise ValueError(f"optim.betas must be a 2-tuple, got {type(self.betas)}")
        self.amp = str(self.amp).lower()
        self.device = str(self.device).lower()
        if self.amp not in VALID_AMP_MODES:
            raise ValueError(f"optim.amp={self.amp!r} must be one of {VALID_AMP_MODES}")
        if self.device not in VALID_DEVICES:
            raise ValueError(f"optim.device={self.device!r} must be one of {VALID_DEVICES}")
        self.lr = float(self.lr)
        self.min_lr = float(self.min_lr)
        self.weight_decay = float(self.weight_decay)
        self.grad_clip_norm = float(self.grad_clip_norm)
        if self.lr <= 0.0 or self.min_lr < 0.0:
            raise ValueError(f"Invalid lr={self.lr}, min_lr={self.min_lr}")
        if self.total_steps < 1:
            raise ValueError(f"optim.total_steps must be >= 1, got {self.total_steps}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"optim.grad_accum_steps must be >= 1, got {self.grad_accum_steps}")
        if self.prefill_steps < 0:
            raise ValueError(f"optim.prefill_steps must be >= 0, got {self.prefill_steps}")
        if self.rollout_steps_per_update < 1:
            raise ValueError(
                f"optim.rollout_steps_per_update must be >= 1, got {self.rollout_steps_per_update}"
            )
        if self.replay_capacity < 1 or self.minibatch_size < 1:
            raise ValueError("optim.replay_capacity and minibatch_size must be >= 1")


@dataclass
class CheckpointConfig:
    """Checkpoint cadence, logging frequency, retention, and resume path."""

    out_dir: str = ".tmp/scratch/train_run"
    save_interval: int = 200
    log_interval: int = 10
    keep_last_k: int = 3
    resume_path: Optional[str] = None

    def __post_init__(self) -> None:
        if self.save_interval < 0:
            raise ValueError(f"checkpoint.save_interval must be >= 0, got {self.save_interval}")
        if self.log_interval < 1:
            raise ValueError(f"checkpoint.log_interval must be >= 1, got {self.log_interval}")
        if self.keep_last_k < 1:
            raise ValueError(f"checkpoint.keep_last_k must be >= 1, got {self.keep_last_k}")


def _deep_merge(base: dict[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in patch.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge(dict(out[k]), v)
        else:
            out[k] = v
    return out


def _parse_override_value(raw: str) -> Any:
    text = raw.strip()
    if text == "":
        return ""
    try:
        parsed = yaml.safe_load(text)
    except Exception:
        return text
    # PyYAML 1.1 treats scientific notation without a decimal point (e.g. "5e-4") as str
    if isinstance(parsed, str) and ("e" in parsed.lower()):
        try:
            return float(parsed)
        except ValueError:
            pass
    return parsed


def _apply_dotted_key(target: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = [p.strip() for p in dotted_key.split(".") if p.strip()]
    if not parts:
        raise ValueError(f"Empty override key: {dotted_key!r}")
    cur: dict[str, Any] = target
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def _construct_section(cls: type, data: Mapping[str, Any]) -> Any:
    valid_names = {f.name for f in fields(cls)}
    unknown = set(data.keys()) - valid_names
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**dict(data))


@dataclass
class TrainConfig:
    """Top-level production training configuration for UniGameAI R-NaD training stack."""

    model: ModelTrainConfig = field(default_factory=ModelTrainConfig)
    env: EnvTrainConfig = field(default_factory=EnvTrainConfig)
    rnad: RNaDConfig = field(default_factory=RNaDConfig)
    losses: LossConfig = field(default_factory=LossConfig)
    league: LeagueConfig = field(default_factory=LeagueConfig)
    offline: OfflineConfig = field(default_factory=OfflineConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)

    def build_model_config(self) -> UniCardLMConfig:
        """Builds `UniCardLMConfig` from preset + overrides, syncing `max_seq_len` and `policy_top_k`."""
        overrides = dict(self.model.overrides)
        overrides.setdefault("max_seq_len", self.env.max_seq_len)
        overrides.setdefault("policy_top_k", self.losses.top_k)
        return UniCardLMConfig.from_preset(self.model.preset, **overrides)

    def build_fast_leaf_config(
        self, lm_config: Optional[UniCardLMConfig] = None
    ) -> FastLeafConfig:
        """Builds `FastLeafConfig` aligned with `lm_config` and optional `model.fast_leaf` overrides."""
        cfg = lm_config if lm_config is not None else self.build_model_config()
        return FastLeafConfig.from_lm_config(cfg, **dict(self.model.fast_leaf))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Convert tuple fields to lists for clean YAML serialization
        d["optim"]["betas"] = list(self.optim.betas)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrainConfig":
        defaults = cls().to_dict()
        merged = _deep_merge(defaults, data)
        valid_sections = {f.name for f in fields(cls)}
        unknown = set(merged.keys()) - valid_sections
        if unknown:
            raise ValueError(f"Unknown top-level TrainConfig sections: {sorted(unknown)}")
        return cls(
            model=_construct_section(ModelTrainConfig, merged["model"]),
            env=_construct_section(EnvTrainConfig, merged["env"]),
            rnad=_construct_section(RNaDConfig, merged["rnad"]),
            losses=_construct_section(LossConfig, merged["losses"]),
            league=_construct_section(LeagueConfig, merged["league"]),
            offline=_construct_section(OfflineConfig, merged["offline"]),
            optim=_construct_section(OptimConfig, merged["optim"]),
            checkpoint=_construct_section(CheckpointConfig, merged["checkpoint"]),
        )

    def apply_overrides(self, overrides: Sequence[str]) -> "TrainConfig":
        """Returns a new validated `TrainConfig` with CLI `key.subkey=val` overrides applied."""
        if not overrides:
            return self
        data = self.to_dict()
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"Invalid override {item!r}; expected 'key.subkey=val'")
            k, raw_v = item.split("=", 1)
            _apply_dotted_key(data, k.strip(), _parse_override_value(raw_v))
        return TrainConfig.from_dict(data)

    def to_yaml(self, path: Optional[str | Path] = None) -> str:
        text = yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)
        if path is not None:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_yaml(
        cls,
        path_or_text: str | Path,
        *,
        overrides: Optional[Sequence[str]] = None,
    ) -> "TrainConfig":
        p = Path(path_or_text)
        if isinstance(path_or_text, Path) or (
            "\n" not in str(path_or_text) and p.is_file()
        ):
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        else:
            raw = yaml.safe_load(str(path_or_text))
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            raise ValueError("TrainConfig YAML must deserialize to a mapping")
        cfg = cls.from_dict(raw)
        if overrides:
            cfg = cfg.apply_overrides(overrides)
        return cfg


def resolve_device(device_spec: str, local_rank: int = 0) -> torch.device:
    """Resolves `'auto' | 'cuda' | 'cpu'` into a concrete `torch.device`."""
    spec = str(device_spec).lower()
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested device='cuda', but torch.cuda.is_available() is False")
        return torch.device("cuda", local_rank)
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda", local_rank)
        return torch.device("cpu")
    raise ValueError(f"Unsupported device spec: {device_spec!r}")


def resolve_amp_dtype(amp_spec: str, device: torch.device) -> Optional[torch.dtype]:
    """Resolves AMP autocast dtype (`bfloat16`, `float16`, or `None` for FP32)."""
    spec = str(amp_spec).lower()
    if device.type != "cuda" or spec == "none":
        return None
    if spec == "bf16":
        return torch.bfloat16
    if spec == "fp16":
        return torch.float16
    if spec == "auto":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    raise ValueError(f"Unsupported amp spec: {amp_spec!r}")


__all__ = [
    "VALID_AMP_MODES",
    "VALID_DEVICES",
    "ModelTrainConfig",
    "EnvTrainConfig",
    "RNaDConfig",
    "LossConfig",
    "LeagueConfig",
    "OfflineConfig",
    "OptimConfig",
    "CheckpointConfig",
    "TrainConfig",
    "resolve_device",
    "resolve_amp_dtype",
]
