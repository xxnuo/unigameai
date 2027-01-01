"""Production size-invariant causal world model `UniCardLM` (15M~30M default `base` preset).

Architectural invariants:
  - Strictly Zero Game-ID: never reads game names, `rule_indices`, or fixed player-count priors.
  - Closed integer vocabulary `|V| = 1024` with RoPE + Pre-RMSNorm + SwiGLU causal backbone.
  - Full incremental Prefix KV-Cache API (`encode_prefix_cache`, `forward_backbone`,
    `forward_step_with_cache`) numerically equivalent to single-pass full-sequence inference.
  - Four size-invariant output heads 100% aligned with `unigame-vm v1.4.0` 38-view tensors:
      1. NTP Head (`[B, S, 1024]`)
      2. Pointer Belief Head (13 anchors x 128 card types -> log-domain Sinkhorn-Knopp)
      3. Per-Seat 51-Bucket Distributional Value Head (+ zero-retraining `UtilitySpec`)
      4. Two-Stage Hierarchical Policy Head (Stage-1 coarse Top-K -> Stage-2 `[B, K, 40]`
         token encoder + decision-frame cross-attention + `stage2_q_values` + `ArgmaxVal*`)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .config import (
    ACTION_TOKEN_STRIDE,
    MAX_SEATS,
    SYMLOG_51_CENTERS,
    UniCardLMConfig,
    UtilitySpec,
    compute_expected_seat_utilities,
    safe_to_float,
    safe_to_long,
)
from .layers import (
    KVCache,
    RMSNorm,
    RotaryEmbedding,
    TransformerBlock,
    _build_incremental_causal_mask,
)
from .sinkhorn import log_domain_sinkhorn


@dataclass
class UniCardLMOutput:
    """Structured forward output of `UniCardLM`."""

    hidden: torch.Tensor
    z_root: torch.Tensor
    kv_cache: Optional[KVCache] = None

    # Head 1: Next-Token Prediction
    ntp_logits: Optional[torch.Tensor] = None

    # Head 2: Pointer Belief + Sinkhorn
    belief_probs: Optional[torch.Tensor] = None
    belief_log_probs: Optional[torch.Tensor] = None
    belief_max_row_err: float = 0.0
    belief_max_col_err: float = 0.0

    # Head 3: Per-Seat 51-Bucket Distributional Value
    value_logits: Optional[torch.Tensor] = None
    value_probs: Optional[torch.Tensor] = None
    seat_utilities: Optional[torch.Tensor] = None

    # Head 4: Two-Stage Hierarchical Policy
    stage1_logits: Optional[torch.Tensor] = None
    top_indices: Optional[torch.Tensor] = None
    top_valid_mask: Optional[torch.Tensor] = None
    stage2_logits: Optional[torch.Tensor] = None
    stage2_probs: Optional[torch.Tensor] = None
    stage2_log_probs: Optional[torch.Tensor] = None
    stage2_q_values: Optional[torch.Tensor] = None
    full_policy_probs: Optional[torch.Tensor] = None
    full_policy_log_probs: Optional[torch.Tensor] = None
    legal_mask: Optional[torch.Tensor] = None


class _Stage2CrossAttention(nn.Module):
    """Multi-head cross-attention letting Top-K candidate actions attend directly to the
    decision-frame hidden states."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.kv_proj = nn.Linear(self.d_model, 2 * self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(
        self,
        queries: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Args:
            queries: `[B, K, D]` candidate action representations.
            context: `[B, S, D]` backbone hidden states.
            context_mask: Optional `[B, S]` bool (`True` = valid context key).
        """
        b, k_len, d = queries.shape
        s_len = context.shape[1]

        q = self.q_proj(queries).view(b, k_len, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(context).view(b, s_len, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask: Optional[torch.Tensor] = None
        if context_mask is not None:
            # Ensure every batch row has at least one valid context key to avoid NaN softmax
            safe_mask = context_mask.to(device=queries.device, dtype=torch.bool)
            empty_rows = ~safe_mask.any(dim=1)
            if bool(empty_rows.any().item()):
                safe_mask = safe_mask.clone()
                safe_mask[empty_rows, 0] = True
            attn_mask = safe_mask.view(b, 1, 1, s_len).expand(b, 1, k_len, s_len)

        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False
        )
        out = out.transpose(1, 2).contiguous().view(b, k_len, d)
        return self.o_proj(out)


class UniCardLM(nn.Module):
    """Size-invariant causal world model & policy/value/belief network for `unigame-vm`."""

    def __init__(self, config: Optional[UniCardLMConfig] = None) -> None:
        super().__init__()
        self.config = config if config is not None else UniCardLMConfig.from_preset("base")
        c = self.config
        d = c.d_model

        # Token embedding & RoPE
        self.token_embed = nn.Embedding(c.vocab_size, d)
        self.rope = RotaryEmbedding(
            head_dim=c.head_dim,
            max_seq_len=max(c.rope_max_seq_len, c.max_seq_len),
            theta=c.rope_theta,
        )

        # Causal Transformer backbone
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d,
                    n_heads=c.n_heads,
                    ffn_hidden_dim=c.ffn_hidden_dim,
                    dropout=c.dropout,
                    norm_eps=c.norm_eps,
                )
                for _ in range(c.n_layers)
            ]
        )
        self.final_norm = RMSNorm(d, eps=c.norm_eps)

        # Head 1: Next-Token Prediction (weight-tied or independent projection over |V|=1024)
        if c.tie_word_embeddings:
            self.ntp_proj: Optional[nn.Linear] = None
            self.ntp_bias: Optional[nn.Parameter] = nn.Parameter(torch.zeros(c.vocab_size))
        else:
            self.ntp_proj = nn.Linear(d, c.vocab_size, bias=True)
            self.ntp_bias = None

        # Head 2: Pointer Belief Head (13 container anchors x 128 card types -> Sinkhorn)
        self.belief_anchor_norm = RMSNorm(d, eps=c.norm_eps)
        self.belief_anchor_proj = nn.Linear(d, d, bias=False)
        self.belief_card_norm = RMSNorm(d, eps=c.norm_eps)
        self.belief_card_proj = nn.Linear(d, d, bias=False)

        # Head 3: Shared Per-Seat 51-Bucket Distributional Value Head
        val_h = int(c.value_hidden_dim or d)
        self.value_head = nn.Sequential(
            RMSNorm(d, eps=c.norm_eps),
            nn.Linear(d, val_h),
            nn.SiLU(),
            nn.Linear(val_h, c.num_value_buckets),
        )

        # Head 4: Two-Stage Hierarchical Policy Head
        # Stage 1 (Coarse): macro_bucket x declared_key scored against z_root
        self.policy_macro_embed = nn.Embedding(c.policy_macro_vocab, d)
        self.policy_key_proj = nn.Linear(2, d)
        self.policy_s1_query = nn.Linear(d, d, bias=False)
        self.policy_s1_key = nn.Linear(d, d, bias=False)

        # Stage 2 (Fine): Top-K [B, K, 40] masked action encoder + decision-frame cross-attention
        self.policy_act_pos_embed = nn.Embedding(c.action_token_stride, d)
        self.policy_act_pool_attn = nn.Linear(d, 1)
        self.policy_s2_act_proj = nn.Linear(d, d, bias=False)
        self.policy_s2_q_norm = RMSNorm(d, eps=c.norm_eps)
        self.policy_s2_ctx_norm = RMSNorm(d, eps=c.norm_eps)
        self.policy_s2_cross_attn = _Stage2CrossAttention(d, c.n_heads, dropout=c.dropout)
        self.policy_s2_z_proj = nn.Linear(d, d, bias=False)
        self.policy_s2_out_norm = RMSNorm(d, eps=c.norm_eps)
        self.policy_s2_logit_head = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, 1),
        )
        self.policy_s2_q_head = nn.Sequential(
            nn.Linear(d, max(32, d // 2)),
            nn.SiLU(),
            nn.Linear(max(32, d // 2), 1),
        )

        # Non-persistent constant buffers
        self.register_buffer(
            "card_ids",
            torch.arange(c.belief_num_card_types, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "action_stride_ids",
            torch.arange(c.action_token_stride, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "symlog_centers",
            torch.tensor(SYMLOG_51_CENTERS, dtype=torch.float32),
            persistent=False,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        residual_std = std / math.sqrt(2.0 * max(1, self.config.n_layers))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=std)
        # Scale residual output projections for stable deep-layer variance
        for blk in self.blocks:
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(blk.ffn.down.weight, mean=0.0, std=residual_std)

    def num_parameters(self, *, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    # ------------------------------------------------------------------
    # Backbone & Incremental KV-Cache API
    # ------------------------------------------------------------------

    def forward_backbone(
        self,
        obs_tokens: torch.Tensor,
        obs_lens: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        return_cache: bool = False,
        pos_offset: Optional[int | torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[KVCache]]:
        """Runs the RoPE Causal Transformer backbone over `obs_tokens [B, L]`.

        Supports both full-sequence forward (`kv_cache=None`) and incremental decoding
        (`kv_cache` from `encode_prefix_cache` or a prior step), preserving exact numerical
        equivalence even with ragged per-sample lengths.
        """
        tok_long = safe_to_long(obs_tokens)
        if tok_long.ndim != 2:
            raise ValueError(f"Expected obs_tokens [B, L], got shape {tuple(tok_long.shape)}")
        b, q_len = tok_long.shape
        device = tok_long.device

        # Build current-segment validity mask if lengths are provided and ragged
        cur_valid_mask: Optional[torch.Tensor] = None
        if obs_lens is not None:
            lens_long = safe_to_long(obs_lens).to(device).reshape(-1)
            if lens_long.shape[0] != b:
                raise ValueError(f"obs_lens length {lens_long.shape[0]} != batch size {b}")
            if bool((lens_long < q_len).any().item()):
                pos_grid = torch.arange(q_len, device=device, dtype=torch.long).unsqueeze(0)
                cur_valid_mask = pos_grid < lens_long.unsqueeze(1)

        past_len = 0
        past_valid_mask: Optional[torch.Tensor] = None
        if kv_cache is not None:
            if kv_cache.num_layers != len(self.blocks):
                raise ValueError(
                    f"kv_cache has {kv_cache.num_layers} layers, expected {len(self.blocks)}"
                )
            past_len = kv_cache.seq_len
            past_valid_mask = kv_cache.valid_mask
            if pos_offset is None:
                if past_valid_mask is not None:
                    pos_offset = past_valid_mask.sum(dim=-1).to(torch.long)
                else:
                    pos_offset = past_len
        elif pos_offset is None:
            pos_offset = 0

        # Precompute shared attention mask once across all layers when needed.
        # Note: when `kv_cache is None` and sequences are right-padded (`cur_valid_mask` is a
        # prefix of True followed by False), causal attention for every valid query `i < L_b` only
        # sees valid keys `j <= i < L_b`, so fast `is_causal=True` is mathematically identical!
        shared_attn_mask: Optional[torch.Tensor] = None
        if past_len > 0:
            shared_attn_mask = _build_incremental_causal_mask(
                q_len,
                past_len,
                device=device,
                past_valid_mask=past_valid_mask,
                padding_mask=cur_valid_mask,
            )

        x = self.token_embed(tok_long)
        if self.config.dropout > 0.0 and self.training:
            x = F.dropout(x, p=self.config.dropout, training=True)

        use_ckpt = (
            bool(self.config.gradient_checkpointing)
            and self.training
            and kv_cache is None
            and not return_cache
            and torch.is_grad_enabled()
        )
        new_keys: list[torch.Tensor] = []
        new_values: list[torch.Tensor] = []
        for idx, block in enumerate(self.blocks):
            layer_past = (kv_cache.keys[idx], kv_cache.values[idx]) if kv_cache is not None else None
            if use_ckpt:
                def _ckpt_fn(
                    h_in: torch.Tensor,
                    _blk: TransformerBlock = block,
                ) -> torch.Tensor:
                    h_out, _ = _blk(
                        h_in,
                        self.rope,
                        padding_mask=None,
                        kv_past=None,
                        past_valid_mask=None,
                        pos_offset=pos_offset,
                        attn_mask=shared_attn_mask,
                        return_kv=False,
                    )
                    return h_out

                x = grad_checkpoint(_ckpt_fn, x, use_reentrant=False)
                new_kv = None
            else:
                x, new_kv = block(
                    x,
                    self.rope,
                    padding_mask=cur_valid_mask if past_len > 0 else None,
                    kv_past=layer_past,
                    past_valid_mask=past_valid_mask,
                    pos_offset=pos_offset,
                    attn_mask=shared_attn_mask,
                    return_kv=return_cache,
                )
            if return_cache and new_kv is not None:
                new_keys.append(new_kv[0])
                new_values.append(new_kv[1])

        hidden = self.final_norm(x)

        out_cache: Optional[KVCache] = None
        if return_cache:
            if past_valid_mask is not None or cur_valid_mask is not None:
                if past_len > 0:
                    p_m = (
                        past_valid_mask.to(device=device, dtype=torch.bool)
                        if past_valid_mask is not None
                        else torch.ones((b, past_len), device=device, dtype=torch.bool)
                    )
                    c_m = (
                        cur_valid_mask
                        if cur_valid_mask is not None
                        else torch.ones((b, q_len), device=device, dtype=torch.bool)
                    )
                    comb_valid: Optional[torch.Tensor] = torch.cat([p_m, c_m], dim=1)
                else:
                    comb_valid = cur_valid_mask
            else:
                comb_valid = None
            out_cache = KVCache(keys=new_keys, values=new_values, valid_mask=comb_valid)

        return hidden, out_cache

    def encode_prefix_cache(
        self,
        prefix_tokens: torch.Tensor,
        prefix_lens: Optional[torch.Tensor] = None,
    ) -> KVCache:
        """Encodes the immutable static rule prefix once at game start and returns its `KVCache`."""
        _, kv_cache = self.forward_backbone(
            prefix_tokens,
            obs_lens=prefix_lens,
            kv_cache=None,
            return_cache=True,
        )
        assert kv_cache is not None
        return kv_cache

    def forward_step_with_cache(
        self,
        suffix_tokens: torch.Tensor,
        kv_cache: KVCache,
        suffix_lens: Optional[torch.Tensor] = None,
        *,
        return_cache: bool = True,
        pos_offset: Optional[int | torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[KVCache]]:
        """Incremental forward pass appending `suffix_tokens` onto an existing `KVCache`."""
        return self.forward_backbone(
            suffix_tokens,
            obs_lens=suffix_lens,
            kv_cache=kv_cache,
            return_cache=return_cache,
            pos_offset=pos_offset,
        )

    # ------------------------------------------------------------------
    # Head 1: Next-Token Prediction
    # ------------------------------------------------------------------

    def compute_ntp_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Projects hidden states `[..., D]` to vocabulary logits `[..., 1024]`."""
        if self.config.tie_word_embeddings:
            return F.linear(hidden, self.token_embed.weight, self.ntp_bias)
        assert self.ntp_proj is not None
        return self.ntp_proj(hidden)

    # ------------------------------------------------------------------
    # Anchor Gathering & Head 2: Pointer Belief + Sinkhorn
    # ------------------------------------------------------------------

    def gather_anchors(
        self,
        hidden: torch.Tensor,
        seat_anchor_pos: torch.Tensor,
        hidden_zone_anchor_pos: torch.Tensor,
        *,
        pos_shift: int | torch.Tensor = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gathers the 13 container anchors (`[0..9]` seats + `[10..12]` hidden zones) from
        `hidden [B, S, D]` -> `(anchor_h [B, 13, D], anchor_valid [B, 13])`."""
        s = hidden.shape[1]
        seat_pos = safe_to_long(seat_anchor_pos).to(hidden.device)
        zone_pos = safe_to_long(hidden_zone_anchor_pos).to(hidden.device)
        all_pos = torch.cat([seat_pos, zone_pos], dim=1)  # [B, 13]

        if isinstance(pos_shift, torch.Tensor):
            shifted = all_pos - pos_shift.to(device=hidden.device, dtype=torch.long).view(-1, 1)
        elif int(pos_shift) != 0:
            shifted = all_pos - int(pos_shift)
        else:
            shifted = all_pos

        valid = (all_pos >= 0) & (shifted >= 0) & (shifted < s)
        clamped = shifted.clamp(0, max(0, s - 1)).unsqueeze(-1).expand(-1, -1, self.config.d_model)
        anc_h = hidden.gather(1, clamped)
        anc_h = anc_h * valid.unsqueeze(-1).to(hidden.dtype)
        return anc_h, valid

    def compute_belief(
        self,
        anc_h: torch.Tensor,
        hidden_capacities: torch.Tensor,
        unseen_counts: torch.Tensor,
        *,
        num_iters: Optional[int] = None,
        softcap: Optional[float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, float, float]:
        """Computes 13-container x 128-card-type Pointer Belief probabilities via log-domain
        Sinkhorn-Knopp. Returns `(probs, log_probs, max_row_err, max_col_err)`."""
        k_anc = self.belief_anchor_proj(self.belief_anchor_norm(anc_h))  # [B, 13, D]
        q_cards = self.belief_card_proj(
            self.belief_card_norm(self.token_embed(self.card_ids))
        )  # [128, D]
        scale = 1.0 / math.sqrt(self.config.d_model)
        raw_logits = torch.einsum("bmd,cd->bmc", k_anc, q_cards) * scale

        iters = self.config.sinkhorn_iters if num_iters is None else int(num_iters)
        cap = self.config.sinkhorn_softcap if softcap is None else softcap
        return log_domain_sinkhorn(
            raw_logits,
            hidden_capacities,
            unseen_counts,
            num_iters=iters,
            softcap=cap,
            eps=self.config.sinkhorn_eps,
        )

    # ------------------------------------------------------------------
    # Head 3: Distributional Value & Dynamic UtilitySpec
    # ------------------------------------------------------------------

    def compute_value_logits(self, seat_h: torch.Tensor) -> torch.Tensor:
        """Projects per-seat anchor vectors `[B, 10, D]` to 51-bucket logits `[B, 10, 51]`."""
        return self.value_head(seat_h)

    def expected_seat_utilities(
        self,
        value_logits: torch.Tensor,
        unit_stakes: float | torch.Tensor = 1.0,
        rule_num_seats: Optional[torch.Tensor] = None,
        utility_spec: Optional[UtilitySpec] = None,
        stacks: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes zero-sum centered expected seat utilities `[B, 10]` under any `UtilitySpec`."""
        return compute_expected_seat_utilities(
            value_logits,
            unit_stakes=unit_stakes,
            rule_num_seats=rule_num_seats,
            utility_spec=utility_spec,
            stacks=stacks,
            symlog_centers=self.symlog_centers,
        )

    # ------------------------------------------------------------------
    # Head 4: Two-Stage Hierarchical Policy Head & ArgmaxVal*
    # ------------------------------------------------------------------

    def compute_policy(
        self,
        z_root: torch.Tensor,
        hidden: torch.Tensor,
        action_macro_buckets: torch.Tensor,
        action_declared_keys: torch.Tensor,
        action_tokens: torch.Tensor,
        action_token_lens: torch.Tensor,
        legal_mask: torch.Tensor,
        *,
        obs_lens: Optional[torch.Tensor] = None,
        decision_lens: Optional[torch.Tensor] = None,
        top_k: Optional[int] = None,
    ) -> dict[str, torch.Tensor]:
        """Runs Stage-1 coarse Top-K screening and Stage-2 candidate refinement with
        `action_tokens` encoding + decision-frame cross-attention."""
        b, a_cap = legal_mask.shape
        device = z_root.device
        dtype = z_root.dtype
        k = min(int(top_k or self.config.policy_top_k), a_cap)

        legal_bool = legal_mask.to(device=device) > 0  # [B, A]

        # Stage 1: coarse scoring over all legal actions via (macro_bucket, declared_key)
        macro_ids = safe_to_long(action_macro_buckets).to(device).clamp(
            0, self.config.policy_macro_vocab - 1
        )
        m_emb = self.policy_macro_embed(macro_ids)  # [B, A, D]

        dk_f = safe_to_float(action_declared_keys, dtype).to(device)
        dk_feats = torch.stack([dk_f * (1.0 / 64.0), (dk_f >= 0.0).to(dtype)], dim=-1)  # [B, A, 2]
        coarse_h = self.policy_s1_key(m_emb + self.policy_key_proj(dk_feats))  # [B, A, D]
        s1_q = self.policy_s1_query(z_root)  # [B, D]
        s1_raw = torch.einsum("bd,bad->ba", s1_q, coarse_h) * (1.0 / math.sqrt(self.config.d_model))

        neg_fill_scalar = -1e4 if s1_raw.dtype == torch.float16 else -1e9
        neg_inf_val = torch.tensor(neg_fill_scalar, device=device, dtype=s1_raw.dtype)
        stage1_logits = torch.where(legal_bool, s1_raw, neg_inf_val)

        top_s1, top_indices = torch.topk(stage1_logits, k=k, dim=-1)  # [B, K]
        top_valid_mask = legal_bool.gather(1, top_indices)  # [B, K]

        # Stage 2: zero-copy uint16->int16->long gather of Top-K [B, K, 40] action tokens
        stride = action_tokens.shape[2]
        gather_idx = top_indices.unsqueeze(-1).expand(-1, -1, stride)
        if action_tokens.dtype == torch.uint16:
            top_toks = (
                action_tokens.view(torch.int16).to(device).gather(1, gather_idx).to(torch.long)
                & 0xFFFF
            )
        else:
            top_toks = action_tokens.to(device=device, dtype=torch.long).gather(1, gather_idx)
        top_toks = top_toks.clamp(0, self.config.vocab_size - 1)

        top_lens = safe_to_long(action_token_lens).to(device).gather(1, top_indices)  # [B, K]
        safe_lens = top_lens.clamp(min=1)
        stride_pos = self.action_stride_ids[:stride].to(device)
        tok_mask = stride_pos.view(1, 1, stride) < safe_lens.unsqueeze(-1)  # [B, K, stride]

        act_tok_h = self.token_embed(top_toks) + self.policy_act_pos_embed(stride_pos).view(
            1, 1, stride, -1
        )
        # Masked attention pooling + length-normalized mean pooling (FP32 softmax for FP16 safety)
        pool_scores = self.policy_act_pool_attn(act_tok_h).squeeze(-1).float()  # [B, K, stride]
        pool_scores = pool_scores.masked_fill(~tok_mask, -1e9)
        pool_w = F.softmax(pool_scores, dim=-1).to(dtype)
        attn_pooled = (act_tok_h * pool_w.unsqueeze(-1)).sum(dim=2)  # [B, K, D]

        tok_mask_f = tok_mask.to(dtype)
        mean_pooled = (act_tok_h * tok_mask_f.unsqueeze(-1)).sum(dim=2) / safe_lens.unsqueeze(
            -1
        ).to(dtype)
        cand_h = self.policy_s2_act_proj(attn_pooled + mean_pooled)  # [B, K, D]

        # Build decision-frame context mask over `hidden [B, S, D]`
        s_len = hidden.shape[1]
        ctx_mask: Optional[torch.Tensor] = None
        if obs_lens is not None or decision_lens is not None:
            pos = torch.arange(s_len, device=device, dtype=torch.long).unsqueeze(0)  # [1, S]
            if obs_lens is not None:
                o_lens = safe_to_long(obs_lens).to(device).reshape(-1).clamp(min=1, max=s_len)
            else:
                o_lens = torch.full((b,), s_len, device=device, dtype=torch.long)
            if decision_lens is not None:
                d_lens = safe_to_long(decision_lens).to(device).reshape(-1).clamp(min=1)
                ctx_start = (o_lens - d_lens).clamp(min=0)
            else:
                ctx_start = torch.zeros((b,), device=device, dtype=torch.long)
            ctx_mask = (pos >= ctx_start.unsqueeze(1)) & (pos < o_lens.unsqueeze(1))

        cross_out = self.policy_s2_cross_attn(
            self.policy_s2_q_norm(cand_h),
            self.policy_s2_ctx_norm(hidden),
            context_mask=ctx_mask,
        )
        cand_h = cand_h + cross_out + self.policy_s2_z_proj(z_root).unsqueeze(1)
        cand_normed = self.policy_s2_out_norm(cand_h)

        s2_delta = self.policy_s2_logit_head(cand_normed).squeeze(-1)  # [B, K]
        combined_raw = self.config.policy_stage1_weight * top_s1 + s2_delta
        stage2_logits = torch.where(top_valid_mask, combined_raw, neg_inf_val)

        # Compute numerically stable Stage-2 log_probs / probs over valid candidates
        s2_lp_fp32 = F.log_softmax(stage2_logits.float(), dim=-1)
        lp_neg_fill = -1e4 if dtype == torch.float16 else -1e9
        stage2_log_probs = torch.where(
            top_valid_mask,
            s2_lp_fp32,
            torch.full_like(s2_lp_fp32, lp_neg_fill),
        ).to(dtype)
        s2_p_fp32 = torch.where(top_valid_mask, s2_lp_fp32.exp(), torch.zeros_like(s2_lp_fp32))
        s2_p_fp32 = s2_p_fp32 / s2_p_fp32.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        stage2_probs = s2_p_fp32.to(dtype)

        stage2_q_values = self.policy_s2_q_head(cand_normed).squeeze(-1) * top_valid_mask.to(dtype)

        # Scatter back into original [B, A] action space (strictly 0 on illegal actions)
        full_policy_probs = torch.zeros((b, a_cap), device=device, dtype=stage2_probs.dtype)
        full_policy_probs.scatter_(1, top_indices, stage2_probs)

        full_policy_log_probs = torch.full(
            (b, a_cap), lp_neg_fill, device=device, dtype=stage2_log_probs.dtype
        )
        full_policy_log_probs.scatter_(1, top_indices, stage2_log_probs)

        return {
            "stage1_logits": stage1_logits,
            "top_indices": top_indices,
            "top_valid_mask": top_valid_mask,
            "stage2_logits": stage2_logits,
            "stage2_probs": stage2_probs,
            "stage2_log_probs": stage2_log_probs,
            "stage2_q_values": stage2_q_values,
            "full_policy_probs": full_policy_probs,
            "full_policy_log_probs": full_policy_log_probs,
            "legal_mask": legal_bool,
        }

    @staticmethod
    def select_action(
        outputs: UniCardLMOutput,
        *,
        mode: str = "sample",
        temperature: float = 1.0,
        prior_threshold: float = 0.05,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Selects a guaranteed-legal action index `[B]` from `UniCardLMOutput`.

        Modes:
          - ``"sample"``: Temperature-scaled categorical sampling over legal Top-K actions.
          - ``"greedy"``: Argmax over legal Stage-2 policy logits.
          - ``"argmax_val_star"``: GO-MCTS Eq. 3 prior-threshold protection — takes argmax of
            ``stage2_q_values`` strictly within ``{a legal : p_legal(a) >= prior_threshold}``,
            falling back to the highest-prior legal action if no action reaches the threshold.
        """
        if (
            outputs.top_indices is None
            or outputs.top_valid_mask is None
            or outputs.stage2_logits is None
        ):
            raise ValueError("select_action requires policy outputs (compute_policy=True)")

        top_idx = outputs.top_indices  # [B, K]
        valid = outputs.top_valid_mask.to(torch.bool)
        if outputs.legal_mask is not None:
            valid = valid & outputs.legal_mask.to(torch.bool).gather(1, top_idx)

        logits = outputs.stage2_logits.float()
        neg_inf = torch.tensor(float("-inf"), device=logits.device, dtype=torch.float32)

        if mode == "greedy":
            masked_logits = torch.where(valid, logits, neg_inf)
            local_idx = masked_logits.argmax(dim=-1)
        elif mode == "sample":
            temp = max(float(temperature), 1e-6)
            clean_logits = torch.nan_to_num(logits, nan=0.0, posinf=50.0, neginf=-50.0)
            scaled = torch.where(valid, clean_logits / temp, torch.full_like(clean_logits, -1e9))
            probs = F.softmax(scaled, dim=-1) * valid.float()
            probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
            row_sum = probs.sum(dim=-1, keepdim=True)
            # Safe fallback guaranteed to have sum == 1.0 even if `valid` is all-False on a row
            has_any_valid = valid.any(dim=-1, keepdim=True)
            unif = valid.float() / valid.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
            zero_row_fb = torch.zeros_like(unif)
            zero_row_fb[:, 0] = 1.0
            safe_fallback = torch.where(has_any_valid, unif, zero_row_fb)
            probs = torch.where(row_sum > 1e-12, probs / row_sum.clamp(min=1e-12), safe_fallback)
            probs = torch.where(probs.sum(dim=-1, keepdim=True) > 1e-12, probs, zero_row_fb)
            local_idx = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
        elif mode == "argmax_val_star":
            if outputs.stage2_q_values is None:
                raise ValueError("argmax_val_star requires outputs.stage2_q_values")
            # Normalized legal prior over Top-K
            if outputs.stage2_probs is not None:
                p_legal = outputs.stage2_probs.float() * valid.float()
            else:
                p_legal = F.softmax(
                    torch.where(valid, logits, torch.full_like(logits, -1e9)), dim=-1
                ) * valid.float()
            p_legal = p_legal / p_legal.sum(dim=-1, keepdim=True).clamp(min=1e-12)

            eligible = valid & (p_legal >= float(prior_threshold))
            has_eligible = eligible.any(dim=-1, keepdim=True)

            # Fallback for rows where no single action reaches `prior_threshold`: pick highest-prior legal
            best_prior = torch.where(valid, p_legal, torch.full_like(p_legal, -1.0)).argmax(
                dim=-1, keepdim=True
            )
            fallback_mask = torch.zeros_like(eligible).scatter_(1, best_prior, True)
            final_mask = torch.where(has_eligible, eligible, fallback_mask)

            q_vals = outputs.stage2_q_values.float()
            masked_q = torch.where(final_mask, q_vals, neg_inf)
            local_idx = masked_q.argmax(dim=-1)
        else:
            raise ValueError(
                f"Unknown select_action mode={mode!r}; expected 'sample', 'greedy', or 'argmax_val_star'"
            )

        chosen = top_idx.gather(1, local_idx.unsqueeze(-1)).squeeze(-1)

        # Ultimate invariant guard: guarantee chosen action is legal in `outputs.legal_mask`
        if outputs.legal_mask is not None:
            legal_full = outputs.legal_mask.to(torch.bool)
            chosen_ok = legal_full.gather(1, chosen.unsqueeze(-1)).squeeze(-1)
            if not bool(chosen_ok.all().item()):
                first_legal = legal_full.to(torch.int64).argmax(dim=-1)
                chosen = torch.where(chosen_ok, chosen, first_legal)
        return chosen

    # ------------------------------------------------------------------
    # Unified Forward & Low-Overhead Search Root Entry Points
    # ------------------------------------------------------------------

    def forward(
        self,
        batch: Mapping[str, Any],
        *,
        compute_ntp: bool = True,
        compute_belief: bool = True,
        compute_value: bool = True,
        compute_policy: bool = True,
        top_k: Optional[int] = None,
        utility_spec: Optional[UtilitySpec] = None,
        stacks: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        return_cache: bool = False,
        slice_to_max_len: bool = True,
    ) -> UniCardLMOutput:
        """Unified forward pass consuming a `unigame-vm v1.4.0` tensor dict (zero Game-ID).

        Note: `rule_indices` or any game identifier in `batch` is strictly ignored.
        """
        obs_tokens = batch["obs_tokens"]
        obs_lens = batch.get("obs_lens")
        device = self.token_embed.weight.device

        if obs_tokens.device != device:
            obs_tokens = obs_tokens.to(device)

        obs_lens_long: Optional[torch.Tensor] = None
        if obs_lens is not None:
            obs_lens_long = safe_to_long(obs_lens).to(device).reshape(-1)
            if slice_to_max_len and kv_cache is None:
                cur_s = max(1, int(obs_lens_long.max().item()))
                if cur_s < obs_tokens.shape[1]:
                    obs_tokens = obs_tokens[:, :cur_s]

        hidden, new_cache = self.forward_backbone(
            obs_tokens,
            obs_lens=obs_lens_long,
            kv_cache=kv_cache,
            return_cache=return_cache,
        )
        b, s_len, d = hidden.shape

        # Root latent vector `z_root`: hidden state at last valid token `obs_lens - 1`
        if obs_lens_long is not None:
            last_idx = (obs_lens_long - 1).clamp(0, s_len - 1)
            z_root = hidden.gather(1, last_idx.view(b, 1, 1).expand(b, 1, d)).squeeze(1)
        else:
            z_root = hidden[:, -1, :]

        out = UniCardLMOutput(hidden=hidden, z_root=z_root, kv_cache=new_cache)

        # Head 1: NTP
        if compute_ntp:
            out.ntp_logits = self.compute_ntp_logits(hidden)

        # Shared anchor gathering for Belief & Value heads
        anc_h: Optional[torch.Tensor] = None
        if (compute_belief or compute_value) and (
            "seat_anchor_pos" in batch and "hidden_zone_anchor_pos" in batch
        ):
            pos_shift: int | torch.Tensor = 0
            if kv_cache is not None:
                pos_shift = (
                    kv_cache.valid_mask.sum(dim=-1).to(torch.long)
                    if kv_cache.valid_mask is not None
                    else kv_cache.seq_len
                )
            anc_h, _ = self.gather_anchors(
                hidden,
                batch["seat_anchor_pos"],
                batch["hidden_zone_anchor_pos"],
                pos_shift=pos_shift,
            )

        # Head 2: Pointer Belief + Sinkhorn
        if compute_belief:
            if anc_h is None:
                raise KeyError(
                    "compute_belief=True requires 'seat_anchor_pos' and 'hidden_zone_anchor_pos'"
                )
            b_probs, b_log_probs, row_err, col_err = self.compute_belief(
                anc_h,
                batch["hidden_capacities"],
                batch["unseen_counts"],
            )
            out.belief_probs = b_probs
            out.belief_log_probs = b_log_probs
            out.belief_max_row_err = row_err
            out.belief_max_col_err = col_err

        # Head 3: Per-Seat 51-Bucket Distributional Value
        if compute_value:
            if anc_h is not None:
                seat_h = anc_h[:, :MAX_SEATS, :]
            elif "seat_anchor_pos" in batch:
                dummy_zone = torch.full((b, 3), -1, device=device, dtype=torch.long)
                anc_tmp, _ = self.gather_anchors(hidden, batch["seat_anchor_pos"], dummy_zone)
                seat_h = anc_tmp[:, :MAX_SEATS, :]
            else:
                raise KeyError("compute_value=True requires 'seat_anchor_pos'")

            val_logits = self.compute_value_logits(seat_h)
            out.value_logits = val_logits
            out.value_probs = F.softmax(val_logits.float(), dim=-1).to(val_logits.dtype)

            unit_stakes = batch.get("unit_stakes", 1.0)
            rule_num_seats = batch.get("rule_num_seats")
            out.seat_utilities = self.expected_seat_utilities(
                val_logits,
                unit_stakes=unit_stakes,
                rule_num_seats=rule_num_seats,
                utility_spec=utility_spec,
                stacks=stacks,
            )

        # Head 4: Two-Stage Hierarchical Policy
        if compute_policy:
            pol = self.compute_policy(
                z_root,
                hidden,
                batch["action_macro_buckets"],
                batch["action_declared_keys"],
                batch["action_tokens"],
                batch["action_token_lens"],
                batch["legal_mask"],
                obs_lens=obs_lens_long,
                decision_lens=batch.get("decision_lens"),
                top_k=top_k,
            )
            out.stage1_logits = pol["stage1_logits"]
            out.top_indices = pol["top_indices"]
            out.top_valid_mask = pol["top_valid_mask"]
            out.stage2_logits = pol["stage2_logits"]
            out.stage2_probs = pol["stage2_probs"]
            out.stage2_log_probs = pol["stage2_log_probs"]
            out.stage2_q_values = pol["stage2_q_values"]
            out.full_policy_probs = pol["full_policy_probs"]
            out.full_policy_log_probs = pol["full_policy_log_probs"]
            out.legal_mask = pol["legal_mask"]

        return out

    @torch.no_grad()
    def infer_root(
        self,
        batch: Mapping[str, Any],
        *,
        top_k: Optional[int] = None,
        utility_spec: Optional[UtilitySpec] = None,
        stacks: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        return_cache: bool = False,
    ) -> UniCardLMOutput:
        """Low-overhead inference entry point for IS-MCTS root evaluation (skips NTP head)."""
        return self.forward(
            batch,
            compute_ntp=False,
            compute_belief=True,
            compute_value=True,
            compute_policy=True,
            top_k=top_k,
            utility_spec=utility_spec,
            stacks=stacks,
            kv_cache=kv_cache,
            return_cache=return_cache,
        )

    @torch.no_grad()
    def extract_root_state(
        self,
        batch: Mapping[str, Any],
        *,
        top_k: Optional[int] = None,
        utility_spec: Optional[UtilitySpec] = None,
        stacks: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        """Convenience wrapper returning root search tensors (`z_root`, `belief_probs`,
        `seat_value_probs`, `seat_utilities`, `stage1_top_indices`, `stage2_policy_probs`,
        `stage2_action_values`, `full_policy_probs`)."""
        out = self.infer_root(
            batch,
            top_k=top_k,
            utility_spec=utility_spec,
            stacks=stacks,
        )
        return {
            "z_root": out.z_root,
            "belief_probs": out.belief_probs,
            "belief_log_probs": out.belief_log_probs,
            "belief_max_row_err": out.belief_max_row_err,
            "belief_max_col_err": out.belief_max_col_err,
            "seat_value_logits": out.value_logits,
            "seat_value_probs": out.value_probs,
            "seat_utilities": out.seat_utilities,
            "stage1_top_indices": out.top_indices,
            "top_valid_mask": out.top_valid_mask,
            "stage2_policy_probs": out.stage2_probs,
            "stage2_action_values": out.stage2_q_values,
            "full_policy_probs": out.full_policy_probs,
            "outputs": out,
        }
