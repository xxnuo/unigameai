"""Public exports for `model/` — production `UniCardLM` (15M~30M) & `FastLeafHead` (<0.4M)."""

from __future__ import annotations

from typing import Any, Optional

import torch.nn as nn

from .config import (
    ACTION_TOKEN_STRIDE,
    BELIEF_NUM_CONTAINERS,
    FAST_LEAF_FEATURE_DIM,
    MAX_SEATS,
    MAX_TYPES,
    NUM_VALUE_BUCKETS,
    SYMLOG_51_CENTERS,
    VOCAB_SIZE,
    FastLeafConfig,
    UniCardLMConfig,
    UtilitySpec,
    compute_expected_seat_utilities,
    safe_to_float,
    safe_to_long,
)
from .fast_leaf import FastLeafHead
from .layers import (
    CausalSelfAttention,
    KVCache,
    RMSNorm,
    RotaryEmbedding,
    SwiGLU,
    TransformerBlock,
    apply_rotary_pos_emb,
)
from .sinkhorn import log_domain_sinkhorn
from .unicard_lm import UniCardLM, UniCardLMOutput


def count_parameters(module: nn.Module, *, trainable_only: bool = False) -> int:
    """Returns total (or trainable-only) scalar parameter count of a PyTorch module."""
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())


def build_unicard_lm(
    preset_or_config: str | UniCardLMConfig = "base",
    **overrides: Any,
) -> UniCardLM:
    """Factory creating `UniCardLM` from a preset name (`tiny`/`small`/`base`/`large`) or config."""
    if isinstance(preset_or_config, str):
        cfg = UniCardLMConfig.from_preset(preset_or_config, **overrides)
    else:
        if overrides:
            merged = preset_or_config.to_dict()
            merged.update(overrides)
            cfg = UniCardLMConfig.from_dict(merged)
        else:
            cfg = preset_or_config
    return UniCardLM(cfg)


def build_fast_leaf_head(
    lm_or_config: Optional[UniCardLM | UniCardLMConfig | FastLeafConfig] = None,
    **overrides: Any,
) -> FastLeafHead:
    """Factory creating `FastLeafHead` aligned with a `UniCardLM` or `UniCardLMConfig`."""
    if isinstance(lm_or_config, UniCardLM):
        cfg = FastLeafConfig.from_lm_config(lm_or_config.config, **overrides)
    elif isinstance(lm_or_config, UniCardLMConfig):
        cfg = FastLeafConfig.from_lm_config(lm_or_config, **overrides)
    elif isinstance(lm_or_config, FastLeafConfig):
        if overrides:
            merged = lm_or_config.to_dict()
            merged.update(overrides)
            cfg = FastLeafConfig.from_dict(merged)
        else:
            cfg = lm_or_config
    else:
        cfg = FastLeafConfig(**overrides)
    return FastLeafHead(cfg)


__all__ = [
    "ACTION_TOKEN_STRIDE",
    "BELIEF_NUM_CONTAINERS",
    "FAST_LEAF_FEATURE_DIM",
    "MAX_SEATS",
    "MAX_TYPES",
    "NUM_VALUE_BUCKETS",
    "SYMLOG_51_CENTERS",
    "VOCAB_SIZE",
    "CausalSelfAttention",
    "FastLeafConfig",
    "FastLeafHead",
    "KVCache",
    "RMSNorm",
    "RotaryEmbedding",
    "SwiGLU",
    "TransformerBlock",
    "UniCardLM",
    "UniCardLMConfig",
    "UniCardLMOutput",
    "UtilitySpec",
    "apply_rotary_pos_emb",
    "build_fast_leaf_head",
    "build_unicard_lm",
    "compute_expected_seat_utilities",
    "count_parameters",
    "log_domain_sinkhorn",
    "safe_to_float",
    "safe_to_long",
]
