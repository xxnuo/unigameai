"""Configuration dataclasses, vocabulary/VM constants, and dynamic inference-time UtilitySpec
for production `UniCardLM` (15M~30M) and `FastLeafHead` (<0.4M).

Strictly Zero Game-ID: no game names, rule indices, or fixed player counts are encoded here.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import torch
import torch.nn.functional as F
import yaml

# Canonical `unigame-vm v1.4.0` tensor contract constants (mirrored here so `model/` has zero
# import-time dependency on compiled `libunigame_vm.so`).
VOCAB_SIZE: int = 1024
MAX_TYPES: int = 128
MAX_SEATS: int = 10
ACTION_TOKEN_STRIDE: int = 40
BELIEF_NUM_CONTAINERS: int = 13
FAST_LEAF_FEATURE_DIM: int = 64
NUM_VALUE_BUCKETS: int = 51

SYMLOG_51_CENTERS: tuple[float, ...] = (
    -16384.0, -8192.0, -4096.0, -2048.0, -1536.0, -1024.0, -768.0, -512.0, -384.0, -256.0, -192.0,
    -128.0, -96.0, -64.0, -48.0, -32.0, -24.0, -16.0, -12.0, -8.0, -6.0, -4.0, -3.0, -2.0, -1.0,
    0.0,
    1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0,
    256.0, 384.0, 512.0, 768.0, 1024.0, 1536.0, 2048.0, 4096.0, 8192.0, 16384.0,
)

VALID_UTILITY_MODES: tuple[str, ...] = ("linear", "bankruptcy_cap", "rank_step")


def safe_to_long(t: torch.Tensor) -> torch.Tensor:
    """Safely converts a tensor (including CPU `torch.uint16`) to `torch.long` without invoking
    unsupported PyTorch 2.7 CPU `uint16` kernels."""
    if t.dtype == torch.uint16:
        return t.view(torch.int16).to(torch.long) & 0xFFFF
    return t.to(torch.long)


def safe_to_float(t: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Safely converts a tensor (including CPU `torch.uint16`) to floating point."""
    if t.dtype == torch.uint16:
        return (t.view(torch.int16).to(torch.int32) & 0xFFFF).to(dtype)
    return t.to(dtype)


@dataclass
class UtilitySpec:
    """Inference-time dynamic utility transformation applied to the 51-bucket outcome distribution
    (zero-retraining switching across cash games, capped-bankruptcy tables, and tournaments).

    Modes:
      - ``"linear"``: Standard linear cash utility ``U(delta) = delta``.
      - ``"bankruptcy_cap"``: Clamps loss at ``-stack`` (bankruptcy floor) and optionally clamps
        win at ``cap`` and/or ``stack`` (e.g., Happy-Beans / 欢乐豆 capped tables).
      - ``"rank_step"``: Non-linear tournament rank-step utility computed from projected post-hand
        stack ordering against opponents and mapped onto descending rank weights.
    """

    mode: str = "linear"
    cap: Optional[float] = None
    cap_win_by_stack: bool = False
    rank_weights: Optional[tuple[float, ...]] = None
    zero_sum_center: bool = True

    def __post_init__(self) -> None:
        if self.mode not in VALID_UTILITY_MODES:
            raise ValueError(
                f"Invalid UtilitySpec.mode={self.mode!r}; expected one of {VALID_UTILITY_MODES}"
            )
        if self.cap is not None and float(self.cap) <= 0.0:
            raise ValueError(f"UtilitySpec.cap must be > 0 when set, got {self.cap}")
        if self.rank_weights is not None:
            self.rank_weights = tuple(float(w) for w in self.rank_weights)
            if len(self.rank_weights) < 2:
                raise ValueError("UtilitySpec.rank_weights must have length >= 2 when provided")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.rank_weights is not None:
            d["rank_weights"] = list(self.rank_weights)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "UtilitySpec":
        kwargs = dict(data)
        if kwargs.get("rank_weights") is not None:
            kwargs["rank_weights"] = tuple(float(w) for w in kwargs["rank_weights"])
        return cls(**kwargs)


def _build_rank_weights_for_n(
    n_seats: int,
    custom_weights: Optional[tuple[float, ...]],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Produces a length-`n_seats` descending non-linear tournament payout vector."""
    n = max(2, int(n_seats))
    if custom_weights is not None:
        src = torch.tensor(custom_weights, device=device, dtype=dtype)
        if src.numel() == n:
            return src
        # Size-invariant linear interpolation when a multi-rule batch has varying seat counts
        grid = torch.linspace(0.0, float(src.numel() - 1), steps=n, device=device, dtype=dtype)
        lo = grid.floor().to(torch.long)
        hi = grid.ceil().to(torch.long)
        frac = grid - lo.to(dtype)
        return src[lo] * (1.0 - frac) + src[hi] * frac

    # Default top-heavy non-linear tournament step curve (e.g. N=4 -> [+1.0, +0.16, -0.42, -0.74])
    ranks = torch.arange(n, device=device, dtype=dtype)
    raw = torch.pow(1.0 - ranks / float(n - 1), 1.8)
    centered = raw - raw.mean()
    scale = centered[0].abs().clamp(min=1e-6)
    return centered / scale


def compute_expected_seat_utilities(
    value_logits: torch.Tensor,
    unit_stakes: float | torch.Tensor = 1.0,
    rule_num_seats: Optional[torch.Tensor] = None,
    utility_spec: Optional[UtilitySpec] = None,
    stacks: Optional[torch.Tensor] = None,
    symlog_centers: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Computes exact expected seat utilities from 51-bucket distributional value logits.

    Supports both multi-seat `[B, S, 51]` (`UniCardLM`) and single-seat `[B, 51]` (`FastLeafHead`).
    Applies the non-linear `UtilitySpec` inside the expectation (overcoming Jensen's inequality
    bias) and performs zero-sum centering across valid seats (`seat < rule_num_seats`) when `S > 1`.
    """
    spec = utility_spec if utility_spec is not None else UtilitySpec(mode="linear")
    squeeze_seat = False
    if value_logits.ndim == 2:
        value_logits = value_logits.unsqueeze(1)
        squeeze_seat = True
    if value_logits.ndim != 3:
        raise ValueError(
            f"Expected value_logits of shape [B, S, 51] or [B, 51], got {tuple(value_logits.shape)}"
        )

    b, s, num_b = value_logits.shape
    device = value_logits.device
    calc_dtype = torch.float32

    if symlog_centers is None:
        centers = torch.tensor(SYMLOG_51_CENTERS, device=device, dtype=calc_dtype)
    else:
        centers = symlog_centers.to(device=device, dtype=calc_dtype)
    if centers.numel() != num_b:
        raise ValueError(f"Expected {centers.numel()} value buckets, got {num_b}")

    probs = F.softmax(value_logits.to(calc_dtype), dim=-1)  # [B, S, 51]

    if isinstance(unit_stakes, torch.Tensor):
        stakes = safe_to_float(unit_stakes, calc_dtype).to(device).reshape(-1)
        if stakes.numel() == 1 and b > 1:
            stakes = stakes.expand(b)
        stakes = stakes.clamp(min=1e-6)
    else:
        stakes = torch.full((b,), max(float(unit_stakes), 1e-6), device=device, dtype=calc_dtype)

    deltas = centers.view(1, 1, num_b) * stakes.view(b, 1, 1)  # [B, 1 or S, 51]
    deltas = deltas.expand(b, s, num_b)

    if rule_num_seats is not None:
        n_seats = safe_to_long(rule_num_seats).to(device).reshape(-1)
        if n_seats.numel() == 1 and b > 1:
            n_seats = n_seats.expand(b)
        seat_idx = torch.arange(s, device=device, dtype=torch.long).unsqueeze(0)
        valid_seats = seat_idx < n_seats.unsqueeze(1).clamp(min=1, max=s)
    else:
        n_seats = torch.full((b,), s, device=device, dtype=torch.long)
        valid_seats = torch.ones((b, s), device=device, dtype=torch.bool)

    if spec.mode == "linear":
        expected = (probs * deltas).sum(dim=-1)  # [B, S]
    elif spec.mode == "bankruptcy_cap":
        if stacks is not None:
            st = stacks.to(device=device, dtype=calc_dtype)
            if st.ndim == 1:
                st = st.unsqueeze(1).expand(b, s)
            elif st.shape[1] < s:
                pad = torch.zeros((b, s - st.shape[1]), device=device, dtype=calc_dtype)
                st = torch.cat([st, pad], dim=1)
            else:
                st = st[:, :s]
            st = st.clamp(min=0.0)
        else:
            default_stack = float(spec.cap) if spec.cap is not None else 100.0
            st = torch.full((b, s), default_stack, device=device, dtype=calc_dtype) * (
                1.0 if spec.cap is not None else stakes.view(b, 1)
            )

        min_delta = -st.unsqueeze(-1)  # bankruptcy floor: stack + delta >= 0
        if spec.cap is not None and spec.cap_win_by_stack:
            max_delta = torch.minimum(
                st, torch.full_like(st, float(spec.cap))
            ).unsqueeze(-1)
        elif spec.cap is not None:
            max_delta = torch.full((b, s, 1), float(spec.cap), device=device, dtype=calc_dtype)
        elif spec.cap_win_by_stack:
            max_delta = st.unsqueeze(-1)
        else:
            max_delta = torch.full((b, s, 1), float("inf"), device=device, dtype=calc_dtype)

        clamped_deltas = torch.minimum(torch.maximum(deltas, min_delta), max_delta)
        expected = (probs * clamped_deltas).sum(dim=-1)  # [B, S]
    elif spec.mode == "rank_step":
        if squeeze_seat:
            # Single-seat (FastLeafHead) rank-step expectation
            if stacks is not None and stacks.ndim == 2 and stacks.shape[1] >= 2:
                st_all = stacks.to(device=device, dtype=calc_dtype)
                n_total = st_all.shape[1]
                self_st = st_all[:, 0:1]  # [B, 1]
                opp_st = st_all[:, 1:]  # [B, N-1]
                cand_self = self_st.unsqueeze(-1) + deltas  # [B, 1, 51]
                opp_exp = opp_st.unsqueeze(-1)  # [B, N-1, 1]
                above = (opp_exp > cand_self).to(calc_dtype).sum(dim=1)  # [B, 51]
                ties = (opp_exp == cand_self).to(calc_dtype).sum(dim=1)  # [B, 51]
                rank_pos = (above + 0.5 * ties).clamp(0.0, float(n_total - 1))  # [B, 51]
                w_vec = _build_rank_weights_for_n(n_total, spec.rank_weights, device, calc_dtype)
                lo = rank_pos.floor().to(torch.long)
                hi = rank_pos.ceil().to(torch.long)
                frac = rank_pos - lo.to(calc_dtype)
                bucket_u = w_vec[lo] * (1.0 - frac) + w_vec[hi] * frac  # [B, 51]
                expected = (probs[:, 0, :] * bucket_u).sum(dim=-1, keepdim=True)
            else:
                # Monotonic rank-weight projection over normalized outcome buckets
                w_vec = _build_rank_weights_for_n(4, spec.rank_weights, device, calc_dtype)
                # Map symlog bucket index 0..50 (losing -> winning) to rank N-1 -> 0
                rank_grid = torch.linspace(
                    float(w_vec.numel() - 1), 0.0, steps=num_b, device=device, dtype=calc_dtype
                )
                lo = rank_grid.floor().to(torch.long)
                hi = rank_grid.ceil().to(torch.long)
                frac = rank_grid - lo.to(calc_dtype)
                bucket_u = w_vec[lo] * (1.0 - frac) + w_vec[hi] * frac
                expected = (probs * bucket_u.view(1, 1, num_b)).sum(dim=-1)
        else:
            # Multi-seat exact discrete rank expectation per seat over the 51-bucket distribution
            if stacks is not None:
                st = stacks.to(device=device, dtype=calc_dtype)
                if st.ndim == 1:
                    st = st.unsqueeze(1).expand(b, s)
                elif st.shape[1] < s:
                    pad = torch.zeros((b, s - st.shape[1]), device=device, dtype=calc_dtype)
                    st = torch.cat([st, pad], dim=1)
                else:
                    st = st[:, :s]
            else:
                st = torch.zeros((b, s), device=device, dtype=calc_dtype)

            linear_exp_delta = (probs * deltas).sum(dim=-1)  # [B, S]
            opp_final = st + linear_exp_delta  # [B, S]
            cand_final = st.unsqueeze(-1) + deltas  # [B, S, 51]

            # Pairwise compare seat i's bucket outcome against all valid other seats j != i
            # cand_final: [B, S, 1, 51], opp_final: [B, 1, S, 1]
            eye = torch.eye(s, device=device, dtype=torch.bool).unsqueeze(0)  # [1, S, S]
            other_valid = valid_seats.unsqueeze(1) & (~eye)  # [B, S, S]

            diff = opp_final.unsqueeze(1).unsqueeze(-1) - cand_final.unsqueeze(2)  # [B, S, S, 51]
            above = ((diff > 0.0) & other_valid.unsqueeze(-1)).to(calc_dtype).sum(dim=2)  # [B, S, 51]
            ties = ((diff == 0.0) & other_valid.unsqueeze(-1)).to(calc_dtype).sum(dim=2)  # [B, S, 51]
            rank_pos = above + 0.5 * ties  # [B, S, 51]

            expected = torch.zeros((b, s), device=device, dtype=calc_dtype)
            # Group by unique seat count in the batch for exact size-invariant rank weight lookup
            unique_ns = torch.unique(n_seats.clamp(min=2, max=s)).tolist()
            for n_val in unique_ns:
                n_int = int(n_val)
                row_mask = n_seats.clamp(min=2, max=s) == n_int
                w_vec = _build_rank_weights_for_n(n_int, spec.rank_weights, device, calc_dtype)
                r_sub = rank_pos[row_mask].clamp(0.0, float(n_int - 1))
                lo = r_sub.floor().to(torch.long)
                hi = r_sub.ceil().to(torch.long)
                frac = r_sub - lo.to(calc_dtype)
                bucket_u = w_vec[lo] * (1.0 - frac) + w_vec[hi] * frac
                expected[row_mask] = (probs[row_mask] * bucket_u).sum(dim=-1)
    else:
        raise ValueError(f"Unsupported UtilitySpec.mode={spec.mode!r}")

    if squeeze_seat:
        return expected.squeeze(1).to(value_logits.dtype)

    valid_f = valid_seats.to(calc_dtype)
    expected = expected * valid_f
    if spec.zero_sum_center and s > 1:
        denom = valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_u = expected.sum(dim=1, keepdim=True) / denom
        expected = (expected - mean_u) * valid_f

    return expected.to(value_logits.dtype)


# Built-in architecture presets calibrated for:
#   - tiny:  ~1.2M  (CPU fast dev & CI smoke)
#   - small: ~6.2M  (lightweight single-GPU validation)
#   - base:  ~21.1M (default production training, strictly in 15M..30M)
#   - large: ~27.6M (high-compute ceiling, strictly in 25M..30M)
_UNICARD_PRESETS: dict[str, dict[str, Any]] = {
    "tiny": {
        "d_model": 128,
        "n_layers": 4,
        "n_heads": 4,
        "ffn_hidden_dim": 384,
    },
    "small": {
        "d_model": 256,
        "n_layers": 6,
        "n_heads": 8,
        "ffn_hidden_dim": 768,
    },
    "base": {
        "d_model": 384,
        "n_layers": 8,
        "n_heads": 8,
        "ffn_hidden_dim": 1536,
    },
    "large": {
        "d_model": 512,
        "n_layers": 7,
        "n_heads": 8,
        "ffn_hidden_dim": 1536,
    },
}


@dataclass
class UniCardLMConfig:
    """Configuration for the size-invariant causal world model `UniCardLM`."""

    vocab_size: int = VOCAB_SIZE
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 8
    ffn_hidden_dim: int = 1536
    max_seq_len: int = 2048
    rope_max_seq_len: int = 4096
    rope_theta: float = 10000.0
    dropout: float = 0.0
    norm_eps: float = 1e-6
    tie_word_embeddings: bool = True

    # Four size-invariant heads
    num_value_buckets: int = NUM_VALUE_BUCKETS
    value_hidden_dim: Optional[int] = None
    policy_top_k: int = 16
    policy_macro_vocab: int = 256
    policy_stage1_weight: float = 0.35
    action_token_stride: int = ACTION_TOKEN_STRIDE
    belief_num_containers: int = BELIEF_NUM_CONTAINERS
    belief_num_card_types: int = MAX_TYPES
    sinkhorn_iters: int = 5
    sinkhorn_softcap: float = 2.0
    sinkhorn_eps: float = 1e-8
    gradient_checkpointing: bool = False
    preset_name: Optional[str] = "base"

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
        if self.vocab_size < MAX_TYPES:
            raise ValueError(f"vocab_size ({self.vocab_size}) must be >= {MAX_TYPES}")
        if self.value_hidden_dim is None:
            self.value_hidden_dim = self.d_model

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> "UniCardLMConfig":
        key = name.strip().lower()
        if key not in _UNICARD_PRESETS:
            raise ValueError(
                f"Unknown UniCardLM preset {name!r}; expected one of {tuple(_UNICARD_PRESETS)}"
            )
        params = dict(_UNICARD_PRESETS[key])
        params["preset_name"] = key
        params.update(overrides)
        return cls(**params)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "UniCardLMConfig":
        raw = dict(data)
        preset = raw.get("preset_name") or raw.get("preset")
        if preset is not None and "d_model" not in raw:
            raw.pop("preset", None)
            raw.pop("preset_name", None)
            return cls.from_preset(str(preset), **raw)
        raw.pop("preset", None)
        return cls(**raw)

    def to_yaml(self, path: Optional[str | Path] = None) -> str:
        text = yaml.safe_dump(self.to_dict(), sort_keys=False)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_yaml(cls, path_or_text: str | Path) -> "UniCardLMConfig":
        p = Path(path_or_text)
        if isinstance(path_or_text, Path) or (
            "\n" not in str(path_or_text) and p.is_file()
        ):
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
        else:
            data = yaml.safe_load(str(path_or_text))
        if not isinstance(data, Mapping):
            raise ValueError("YAML content must deserialize into a mapping")
        return cls.from_dict(data)


@dataclass
class FastLeafConfig:
    """Configuration for the `< 0.4M` 2-layer residual MLP `FastLeafHead` used inside IS-MCTS."""

    d_model: int = 384
    leaf_feature_dim: int = FAST_LEAF_FEATURE_DIM
    z_bottleneck_dim: int = 96
    feat_hidden_dim: int = 96
    hidden_dim: int = 192
    num_res_blocks: int = 2
    num_value_buckets: int = NUM_VALUE_BUCKETS
    norm_eps: float = 1e-6
    dropout: float = 0.0

    @classmethod
    def from_lm_config(cls, lm_config: UniCardLMConfig, **overrides: Any) -> "FastLeafConfig":
        params: dict[str, Any] = {
            "d_model": lm_config.d_model,
            "num_value_buckets": lm_config.num_value_buckets,
        }
        params.update(overrides)
        return cls(**params)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FastLeafConfig":
        return cls(**dict(data))

    def to_yaml(self, path: Optional[str | Path] = None) -> str:
        text = yaml.safe_dump(self.to_dict(), sort_keys=False)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_yaml(cls, path_or_text: str | Path) -> "FastLeafConfig":
        p = Path(path_or_text)
        if isinstance(path_or_text, Path) or (
            "\n" not in str(path_or_text) and p.is_file()
        ):
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
        else:
            data = yaml.safe_load(str(path_or_text))
        if not isinstance(data, Mapping):
            raise ValueError("YAML content must deserialize into a mapping")
        return cls.from_dict(data)
