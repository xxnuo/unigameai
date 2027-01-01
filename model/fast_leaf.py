"""Ultra-lightweight `< 0.4M` parameter `FastLeafHead` (2-layer Pre-RMSNorm Residual MLP)
for high-throughput IS-MCTS leaf evaluation.

Evaluates thousands of determinized VM leaves per second by fusing:
  - `z_root [B, d_model]` (compressed via compact linear bottleneck; optional / `None`-safe), and
  - `leaf_features [B, 64]` (observer summary + relative-root deltas from `extract_leaf_deltas`).

Outputs the 51-bucket `SELF` distributional value logits aligned with `UniCardLM`'s value head,
and supports zero-retraining inference-time `UtilitySpec` switching.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    SYMLOG_51_CENTERS,
    FastLeafConfig,
    UtilitySpec,
    compute_expected_seat_utilities,
)
from .layers import RMSNorm


class _ResMLPBlock(nn.Module):
    """Pre-RMSNorm residual MLP block (`hidden -> hidden -> hidden`)."""

    def __init__(self, hidden_dim: int, *, norm_eps: float = 1e-6, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = RMSNorm(hidden_dim, eps=norm_eps)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm(x)))
        if self.dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout, training=True)
        h = self.fc2(h)
        if self.dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout, training=True)
        return x + h


class FastLeafHead(nn.Module):
    """`< 0.4M` parameter residual MLP leaf evaluator distilled from `UniCardLM`."""

    def __init__(self, config: Optional[FastLeafConfig] = None, **kwargs) -> None:
        super().__init__()
        if config is None:
            config = FastLeafConfig(**kwargs)
        elif kwargs:
            merged = config.to_dict()
            merged.update(kwargs)
            config = FastLeafConfig.from_dict(merged)
        self.config = config

        self.z_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.z_proj = nn.Linear(config.d_model, config.z_bottleneck_dim)

        self.feat_proj = nn.Linear(config.leaf_feature_dim, config.feat_hidden_dim)
        self.feat_norm = RMSNorm(config.feat_hidden_dim, eps=config.norm_eps)

        fused_dim = config.z_bottleneck_dim + config.feat_hidden_dim
        if fused_dim != config.hidden_dim:
            self.fuse_proj: nn.Module = nn.Linear(fused_dim, config.hidden_dim)
        else:
            self.fuse_proj = nn.Identity()

        self.in_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.blocks = nn.ModuleList(
            [
                _ResMLPBlock(
                    config.hidden_dim,
                    norm_eps=config.norm_eps,
                    dropout=config.dropout,
                )
                for _ in range(config.num_res_blocks)
            ]
        )
        self.out_norm = RMSNorm(config.hidden_dim, eps=config.norm_eps)
        self.out_head = nn.Linear(config.hidden_dim, config.num_value_buckets)

        self.register_buffer(
            "symlog_centers",
            torch.tensor(SYMLOG_51_CENTERS, dtype=torch.float32),
            persistent=False,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Small non-zero spread on output head so distillation KL starts well-conditioned
        nn.init.normal_(self.out_head.weight, mean=0.0, std=0.05)

    def num_parameters(self, *, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        z_root: Optional[torch.Tensor],
        leaf_features: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluates leaf value bucket logits `[B, 51]`.

        Args:
            z_root: Root latent `[B, d_model]` or `[1, d_model]` (broadcast across `B`),
                or `None` for feature-only mode (auto zero-padded).
            leaf_features: `[B, 64]` float leaf summary & relative-root delta tensor.
        """
        if leaf_features.ndim != 2:
            raise ValueError(
                f"Expected leaf_features [B, {self.config.leaf_feature_dim}], "
                f"got {tuple(leaf_features.shape)}"
            )
        b = leaf_features.shape[0]
        feat_h = F.silu(self.feat_norm(self.feat_proj(leaf_features)))

        if z_root is None:
            z_h = torch.zeros(
                (b, self.config.z_bottleneck_dim),
                device=feat_h.device,
                dtype=feat_h.dtype,
            )
        else:
            if z_root.ndim == 1:
                z_root = z_root.unsqueeze(0)
            if z_root.shape[0] == 1 and b > 1:
                z_root = z_root.expand(b, -1)
            elif z_root.shape[0] != b:
                raise ValueError(
                    f"z_root batch size ({z_root.shape[0]}) incompatible with "
                    f"leaf_features batch size ({b})"
                )
            z_h = F.silu(self.z_proj(self.z_norm(z_root.to(dtype=feat_h.dtype))))

        h = self.in_norm(self.fuse_proj(torch.cat([z_h, feat_h], dim=-1)))
        for block in self.blocks:
            h = block(h)
        return self.out_head(self.out_norm(h))

    def expected_value(
        self,
        z_root: Optional[torch.Tensor],
        leaf_features: torch.Tensor,
        *,
        unit_stakes: float | torch.Tensor = 1.0,
        utility_spec: Optional[UtilitySpec] = None,
        stacks: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes scalar expected `SELF` leaf utility `[B]` under the requested `UtilitySpec`."""
        logits = self.forward(z_root, leaf_features)
        return compute_expected_seat_utilities(
            logits,
            unit_stakes=unit_stakes,
            utility_spec=utility_spec,
            stacks=stacks,
            symlog_centers=self.symlog_centers,
        )
