"""Core Transformer building blocks for `UniCardLM`:
  - `RMSNorm` (FP32-stabilized for AMP BF16/FP16)
  - `RotaryEmbedding` (RoPE with dynamic extension to >= 4096 and scalar/batched `pos_offset`)
  - `SwiGLU`
  - `KVCache` (with `clone`, `slice`, `slice_batch`, `expand_batch`, `detach`, `to`)
  - `CausalSelfAttention` (SDPA + exact offset causal masking with KV-Cache & ragged padding)
  - `TransformerBlock` (Pre-RMSNorm + RoPE Causal Attention + Pre-RMSNorm + SwiGLU)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computed in FP32 for AMP stability."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) supporting dynamic cache extension and arbitrary
    scalar or per-batch `pos_offset` for KV-Cache incremental decoding."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 4096,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RotaryEmbedding requires even head_dim, got {head_dim}")
        self.head_dim = int(head_dim)
        self.theta = float(theta)
        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_len: int = 0
        self.register_buffer("_cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("_sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max(16, int(max_seq_len)))

    def _build_cache(self, seq_len: int) -> None:
        device = self.inv_freq.device
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.float())  # [L, Dh/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [L, Dh]
        self._cos_cached = emb.cos()
        self._sin_cached = emb.sin()
        self._cached_len = seq_len

    def get_cos_sin(
        self,
        seq_len: int,
        pos_offset: int | torch.Tensor = 0,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(pos_offset, torch.Tensor):
            off = pos_offset.to(device=device, dtype=torch.long).reshape(-1)
            max_pos = int(off.max().item()) + seq_len if off.numel() > 0 else seq_len
            if max_pos > self._cached_len:
                self._build_cache(max(max_pos, self._cached_len * 2))
            if self._cos_cached.device != device:
                self._cos_cached = self._cos_cached.to(device)
                self._sin_cached = self._sin_cached.to(device)
            pos = off.unsqueeze(1) + torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
            # [B, 1, L, Dh]
            cos = self._cos_cached[pos].unsqueeze(1).to(dtype)
            sin = self._sin_cached[pos].unsqueeze(1).to(dtype)
            return cos, sin

        off_int = int(pos_offset)
        end_pos = off_int + seq_len
        if end_pos > self._cached_len:
            self._build_cache(max(end_pos, self._cached_len * 2))
        if self._cos_cached.device != device:
            self._cos_cached = self._cos_cached.to(device)
            self._sin_cached = self._sin_cached.to(device)
        cos = self._cos_cached[off_int:end_pos].view(1, 1, seq_len, self.head_dim).to(dtype)
        sin = self._sin_cached[off_int:end_pos].view(1, 1, seq_len, self.head_dim).to(dtype)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies RoPE rotation to `q` and `k` of shape `[B, H, L, Dh]`."""
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class SwiGLU(nn.Module):
    """Fused SwiGLU feed-forward network (`down(silu(gate) * up)`)."""

    def __init__(self, d_model: int, ffn_hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.ffn_hidden_dim = int(ffn_hidden_dim)
        self.gate_up = nn.Linear(self.d_model, 2 * self.ffn_hidden_dim, bias=False)
        self.down = nn.Linear(self.ffn_hidden_dim, self.d_model, bias=False)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        if self.dropout > 0.0 and self.training:
            hidden = F.dropout(hidden, p=self.dropout, training=True)
        return self.down(hidden)


@dataclass
class KVCache:
    """Layer-indexed KV-Cache for reusing static prefix states across incremental turns,
    Stage-2 candidate refinement, or IS-MCTS branching."""

    keys: list[torch.Tensor]
    values: list[torch.Tensor]
    valid_mask: Optional[torch.Tensor] = None  # [B, past_len] bool (True = valid, False = pad)

    @property
    def num_layers(self) -> int:
        return len(self.keys)

    @property
    def seq_len(self) -> int:
        return int(self.keys[0].shape[2]) if self.keys else 0

    @property
    def batch_size(self) -> int:
        return int(self.keys[0].shape[0]) if self.keys else 0

    @property
    def device(self) -> torch.device:
        return self.keys[0].device

    @property
    def dtype(self) -> torch.dtype:
        return self.keys[0].dtype

    def clone(self) -> "KVCache":
        return KVCache(
            keys=[k.clone() for k in self.keys],
            values=[v.clone() for v in self.values],
            valid_mask=self.valid_mask.clone() if self.valid_mask is not None else None,
        )

    def detach(self) -> "KVCache":
        return KVCache(
            keys=[k.detach() for k in self.keys],
            values=[v.detach() for v in self.values],
            valid_mask=self.valid_mask.detach() if self.valid_mask is not None else None,
        )

    def slice(self, start: int = 0, end: Optional[int] = None) -> "KVCache":
        return KVCache(
            keys=[k[:, :, start:end, :].contiguous() for k in self.keys],
            values=[v[:, :, start:end, :].contiguous() for v in self.values],
            valid_mask=(
                self.valid_mask[:, start:end].contiguous()
                if self.valid_mask is not None
                else None
            ),
        )

    def slice_batch(self, indices: int | slice | torch.Tensor | list[int]) -> "KVCache":
        if isinstance(indices, int):
            sel = slice(indices, indices + 1)
        else:
            sel = indices
        return KVCache(
            keys=[k[sel].contiguous() for k in self.keys],
            values=[v[sel].contiguous() for v in self.values],
            valid_mask=(
                self.valid_mask[sel].contiguous() if self.valid_mask is not None else None
            ),
        )

    def expand_batch(self, repeat: int) -> "KVCache":
        """Expands/repeats batch dimension by `repeat` (zero-copy expand when `batch_size == 1`,
        else `repeat_interleave`)."""
        r = int(repeat)
        if r <= 0:
            raise ValueError(f"repeat must be >= 1, got {r}")
        if self.batch_size == 1:
            return KVCache(
                keys=[k.expand(r, -1, -1, -1).contiguous() for k in self.keys],
                values=[v.expand(r, -1, -1, -1).contiguous() for v in self.values],
                valid_mask=(
                    self.valid_mask.expand(r, -1).contiguous()
                    if self.valid_mask is not None
                    else None
                ),
            )
        return KVCache(
            keys=[k.repeat_interleave(r, dim=0) for k in self.keys],
            values=[v.repeat_interleave(r, dim=0) for v in self.values],
            valid_mask=(
                self.valid_mask.repeat_interleave(r, dim=0)
                if self.valid_mask is not None
                else None
            ),
        )

    def to(
        self,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "KVCache":
        return KVCache(
            keys=[k.to(device=device, dtype=dtype) for k in self.keys],
            values=[v.to(device=device, dtype=dtype) for v in self.values],
            valid_mask=(
                self.valid_mask.to(device=device) if self.valid_mask is not None else None
            ),
        )


def _build_incremental_causal_mask(
    q_len: int,
    past_len: int,
    *,
    device: torch.device,
    past_valid_mask: Optional[torch.Tensor],
    padding_mask: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Constructs a boolean SDPA mask `[B or 1, 1, q_len, past_len + q_len]` (`True` = attend).

    Returns `None` only when fast `is_causal=True` (for `past_len == 0`) or unmasked single-step
    attention (for `q_len == 1` with no padding) is exact.
    """
    has_past_pad = past_valid_mask is not None
    has_cur_pad = padding_mask is not None

    if past_len == 0 and not has_cur_pad:
        return None
    if q_len == 1 and not has_past_pad and not has_cur_pad:
        return None

    total_len = past_len + q_len
    q_idx = torch.arange(q_len, device=device, dtype=torch.long).unsqueeze(1)  # [q_len, 1]
    k_idx = torch.arange(total_len, device=device, dtype=torch.long).unsqueeze(0)  # [1, total]
    causal = k_idx <= (past_len + q_idx)  # [q_len, total_len]

    if not has_past_pad and not has_cur_pad:
        return causal.view(1, 1, q_len, total_len)

    # Combine key validity mask `[B, total_len]`
    b = (
        past_valid_mask.shape[0]
        if past_valid_mask is not None
        else padding_mask.shape[0]  # type: ignore[union-attr]
    )
    if past_len > 0:
        p_valid = (
            past_valid_mask.to(device=device, dtype=torch.bool)
            if past_valid_mask is not None
            else torch.ones((b, past_len), device=device, dtype=torch.bool)
        )
        c_valid = (
            padding_mask.to(device=device, dtype=torch.bool)
            if padding_mask is not None
            else torch.ones((b, q_len), device=device, dtype=torch.bool)
        )
        key_valid = torch.cat([p_valid, c_valid], dim=1)  # [B, total_len]
    else:
        key_valid = padding_mask.to(device=device, dtype=torch.bool)  # type: ignore[union-attr]

    # `[B, 1, q_len, total_len]`
    mask = causal.view(1, 1, q_len, total_len) & key_valid.view(b, 1, 1, total_len)

    # Guarantee every query row (even padded query tokens) has at least its own diagonal key
    # unmasked so SDPA softmax never encounters an all-False row (prevents NaN gradients).
    diag_k = torch.arange(past_len, total_len, device=device, dtype=torch.long)
    diag_q = torch.arange(q_len, device=device, dtype=torch.long)
    mask[:, :, diag_q, diag_k] = True
    return mask


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE, SDPA acceleration, and exact KV-Cache support."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)

        self.qkv_proj = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        *,
        padding_mask: Optional[torch.Tensor] = None,
        kv_past: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        past_valid_mask: Optional[torch.Tensor] = None,
        pos_offset: int | torch.Tensor = 0,
        attn_mask: Optional[torch.Tensor] = None,
        return_kv: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        b, q_len, d = x.shape
        qkv = self.qkv_proj(x).view(b, q_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, q_len, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = rope.get_cos_sin(q_len, pos_offset, device=x.device, dtype=q.dtype)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        past_len = 0
        if kv_past is not None:
            k_past, v_past = kv_past
            past_len = int(k_past.shape[2])
            k = torch.cat([k_past, k], dim=2)
            v = torch.cat([v_past, v], dim=2)

        new_kv = (k, v) if return_kv else None

        drop_p = self.dropout if self.training else 0.0
        if attn_mask is not None:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False
            )
        elif past_len == 0 and padding_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
        elif q_len == 1 and past_valid_mask is None and padding_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=False)
        else:
            built_mask = _build_incremental_causal_mask(
                q_len,
                past_len,
                device=x.device,
                past_valid_mask=past_valid_mask,
                padding_mask=padding_mask,
            )
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=built_mask, dropout_p=drop_p, is_causal=False
            )

        out = out.transpose(1, 2).contiguous().view(b, q_len, d)
        out = self.o_proj(out)
        if self.dropout > 0.0 and self.training:
            out = F.dropout(out, p=self.dropout, training=True)
        return out, new_kv


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Causal Transformer block with RoPE Attention + SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_hidden_dim: int,
        *,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model, eps=norm_eps)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = RMSNorm(d_model, eps=norm_eps)
        self.ffn = SwiGLU(d_model, ffn_hidden_dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        *,
        padding_mask: Optional[torch.Tensor] = None,
        kv_past: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        past_valid_mask: Optional[torch.Tensor] = None,
        pos_offset: int | torch.Tensor = 0,
        attn_mask: Optional[torch.Tensor] = None,
        return_kv: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, new_kv = self.attn(
            self.norm1(x),
            rope,
            padding_mask=padding_mask,
            kv_past=kv_past,
            past_valid_mask=past_valid_mask,
            pos_offset=pos_offset,
            attn_mask=attn_mask,
            return_kv=return_kv,
        )
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, new_kv
