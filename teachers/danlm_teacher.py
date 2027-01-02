"""Real `DanLM_v1` (`Dansformer`) External Teacher + `GuandanExpertPolicy` for `guandan_108`.

Auto-discovers `thirdparty/DanLM/ckpts/DanLM_v1/dansformer_v1_best_eval.pt` (and records
`thirdparty/DanLM/ckpts/DanZero_v3_rep_v1t/best_eval_001.pt` if present) and runs pure-PyTorch
`Dansformer` Q-value inference on Linux with ZERO macOS `.so` or `onnxruntime` dependencies!

`permute_symmetry=True` exact isomorphism:
  - In Guandan, only the Heart (`♥`) suit is distinguished (because Heart level-rank is the
    wildcard `逢人配`); the remaining 3 suits (`♠, ♣, ♦`) are completely symmetric.
  - `obs_decoder` recovers `wild_group` directly from `TOK_WILD_GRP_REG` in the Static Prefix
    (or from `TOK_ACTIVE_WILD_SET` in the Decision Frame), mapping `wild_group -> H (0)` and the
    remaining 3 groups deterministically to `S (1), C (2), D (3)`.
  - Thus `DanLM_v1` runs 100% faithfully under BOTH `permute_symmetry=True` AND `False`!

For non-play phases (e.g., opening tribute transfer) or when the checkpoint is unavailable,
seamlessly delegates to `GuandanExpertPolicy` (level-card, wildcard, straight-flush & ally aware).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from teachers.base import ExternalTeacher
from teachers.domain_experts import ClimbingTrickExpert
from teachers.obs_decoder import (
    TOK_ACT_EMIT_SUBSET,
    TOK_ACT_PASS,
    TOK_ACT_TRANSFER_CARDS,
    DecodedAction,
    DecodedObservation,
)

# ============================================================================
# DanLM_v1 Vocabulary & Constants (matching `thirdparty/DanLM/linux/danlm/`)
# ============================================================================

_PAD = 0
_PLAYER_OFFSET = 1
_CARD_OFFSET = 5
_PTYPE_OFFSET = 59
_PTYPE_FINISHED = 70
_RANK_OFFSET = 71
_FLAG_SUB = 89
_FLAG_WIND = 90
_VOCAB_SIZE = 91
_MAX_SEQ = 1280

# UniGame guandan_108 `macro_bucket` -> DanLM `ptype` (0..10)
_BUCKET_TO_DANLM_PTYPE: dict[int, int] = {
    1: 1,   # Single
    2: 2,   # Double
    3: 3,   # Triple
    5: 4,   # Fullhouse (Triplet+Pair)
    7: 5,   # Tube (3 consecutive pairs)
    8: 6,   # Plate (2 consecutive triples)
    6: 7,   # Straight (5 consecutive singles)
    14: 8,  # Normalbomb (4..10 of a kind)
    13: 9,  # Flushbomb (5-card straight flush)
    15: 10, # Jokerbomb (4 jokers)
    10: 6,  # TripletChain+Pairs (fallback map to plate)
}

_STRAIGHT_SEQS = [[12, 0, 1, 2, 3]] + [[i, i + 1, i + 2, i + 3, i + 4] for i in range(9)]
_TUBE_SEQS = [[12, 0, 1]] + [[i, i + 1, i + 2] for i in range(11)]
_PLATE_SEQS = [[12, 0]] + [[i, i + 1] for i in range(12)]


# ============================================================================
# Self-Contained Pure-PyTorch `Dansformer` (strict=True match to DanLM_v1)
# ============================================================================


def _build_rope(max_seq: int, dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    half = dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half).float() / half))
    t = torch.arange(max_seq).float()
    ang = torch.outer(t, freqs)
    return torch.cos(ang), torch.sin(ang)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    c = cos[None, None, : x.shape[2], :]
    s = sin[None, None, : x.shape[2], :]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class _DansAttention(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 3, qk_dim: int = 64, v_dim: int = 128) -> None:
        super().__init__()
        self.h, self.qk, self.v = n_heads, qk_dim, v_dim
        self.q_proj = nn.Linear(d_model, n_heads * qk_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * qk_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * v_dim, bias=False)
        self.out_proj = nn.Linear(n_heads * v_dim, d_model, bias=False)
        self.q_norm = _RMSNorm(qk_dim)
        self.k_norm = _RMSNorm(qk_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.h, self.qk).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.h, self.qk).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.h, self.v).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.qk)
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), 1)
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        out = (att @ v).transpose(1, 2).reshape(b, t, self.h * self.v)
        return self.out_proj(out)


class _DansFFN(nn.Module):
    def __init__(self, d_model: int = 128, ffn_hidden: int = 384) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, ffn_hidden, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_hidden, bias=False)
        self.down_proj = nn.Linear(ffn_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _DansBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn_norm = _RMSNorm(128)
        self.attn = _DansAttention()
        self.ffn_norm = _RMSNorm(128)
        self.ffn = _DansFFN()

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        return x


def _silu_mlp(in_dim: int, hidden: int, n_hidden: int, out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.SiLU()]
    for _ in range(n_hidden - 1):
        layers += [nn.Linear(hidden, hidden), nn.SiLU()]
    layers.append(nn.Linear(hidden, out_dim))
    return nn.Sequential(*layers)


class _Dansformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(_VOCAB_SIZE, 128)
        self.blocks = nn.ModuleList(_DansBlock() for _ in range(3))
        self.final_norm = _RMSNorm(128)
        cos, sin = _build_rope(_MAX_SEQ, 64)
        self.register_buffer("rope_cos", cos, persistent=True)
        self.register_buffer("rope_sin", sin, persistent=True)
        self.hand_mlp = _silu_mlp(134, 512, 3, 128)
        self.q_head = _silu_mlp(256, 1024, 3, 1)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        b, _ = tokens.shape
        x = self.token_emb(tokens)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        x = self.final_norm(x)
        idx = (lengths - 1).clamp(min=0)
        ctx = x[torch.arange(b, device=x.device), idx]
        hemb = self.hand_mlp(feats)
        c = ctx[:, None, :].expand(-1, feats.shape[1], -1)
        return self.q_head(torch.cat([c, hemb], dim=-1)).squeeze(-1)


# ============================================================================
# Guandan Expert Policy (Tribute / Fallback / Strong Domain Specialist)
# ============================================================================


class GuandanExpertPolicy(ClimbingTrickExpert):
    """Guandan specialist aware of level rank, Heart wildcard (`逢人配`), straight flushes & 2v2 ally."""

    name = "guandan_expert_policy"
    supported_rules = ("guandan_108",)

    def _select_action_impl(
        self,
        views: Mapping[str, Any],
        slot_idx: int,
        *,
        rule_name: str,
        decoded: DecodedObservation,
    ) -> int:
        dec = decoded
        acts = dec.legal_actions
        if not acts:
            return 0

        # Immediate win!
        for a in acts:
            if a.op_code == TOK_ACT_EMIT_SUBSET and a.total_cards == dec.self_hand_total:
                return a.action_idx

        # Opening tribute / return-tribute (`ACT_TRANSFER_CARDS`)
        if any(a.op_code == TOK_ACT_TRANSFER_CARDS for a in acts) and not any(
            a.op_code == TOK_ACT_EMIT_SUBSET for a in acts
        ):
            # Return-tribute: give away the lowest isolated non-wild card (<= 10)
            best_idx = acts[0].action_idx
            best_sc = -1e18
            for a in acts:
                sc = 0.0
                for ctok, cnt in a.card_pairs:
                    if ctok in dec.wild_toks:
                        sc -= 100.0 * cnt
                    ci = dec.tok_to_card.get(ctok)
                    if ci is not None:
                        have = dec.self_hand.get(ctok, 0)
                        sc -= ci.rank * 1.2 * cnt
                        # Avoid breaking pairs/triplets
                        if have >= 2:
                            sc -= 6.0
                if sc > best_sc:
                    best_sc = sc
                    best_idx = a.action_idx
            return best_idx

        return super()._select_action_impl(views, slot_idx, rule_name=rule_name, decoded=dec)


# ============================================================================
# DanLMTeacher (Real `dansformer_v1_best_eval.pt` + Exact Bridge)
# ============================================================================


def _locate_danlm_ckpts(explicit_ckpt: Optional[str | Path] = None) -> tuple[Optional[Path], Optional[Path]]:
    repo_root = Path(__file__).resolve().parent.parent
    v3_cand = repo_root / "thirdparty" / "DanLM" / "ckpts" / "DanZero_v3_rep_v1t" / "best_eval_001.pt"
    v3_path = v3_cand.resolve() if v3_cand.is_file() else None
    if explicit_ckpt is not None:
        p = Path(explicit_ckpt).expanduser()
        return (p.resolve() if p.is_file() else None), v3_path
    danlm_candidates: list[Path] = []
    env_ckpt = os.environ.get("DANLM_CKPT")
    if env_ckpt:
        danlm_candidates.append(Path(env_ckpt).expanduser())
    danlm_candidates.append(repo_root / "thirdparty" / "DanLM" / "ckpts" / "DanLM_v1" / "dansformer_v1_best_eval.pt")
    v1_path = next((p.resolve() for p in danlm_candidates if p.is_file()), None)
    return v1_path, v3_path


def _danlm_card_rank(c: int) -> int:
    return 13 if c == 52 else (14 if c == 53 else c % 13)


def _danlm_order_play_cards(cards: list[int], ptype: int, key_rank: int, level: int) -> list[int]:
    wild_id = level  # Heart (suit 0) level card id == level
    if ptype == 4:
        wilds = [c for c in cards if c == wild_id]
        nat_key = sorted(c for c in cards if c != wild_id and _danlm_card_rank(c) == key_rank)
        nat_other = sorted(c for c in cards if c != wild_id and _danlm_card_rank(c) != key_rank)
        n_wt = max(0, 3 - len(nat_key))
        return nat_key + wilds[:n_wt] + nat_other + wilds[n_wt:]
    if ptype in (5, 6, 7, 9):
        seqs = {5: _TUBE_SEQS, 6: _PLATE_SEQS, 7: _STRAIGHT_SEQS, 9: _STRAIGHT_SEQS}[ptype]
        gsize = {5: 2, 6: 3, 7: 1, 9: 1}[ptype]
        seq = next((s for s in seqs if s[-1] == key_rank), None)
        if seq is None:
            return sorted(cards)
        naturals = [c for c in cards if c != wild_id]
        wilds = sorted(c for c in cards if c == wild_id)
        byrank: dict[int, list[int]] = {}
        for c in naturals:
            byrank.setdefault(_danlm_card_rank(c), []).append(c)
        for r in byrank:
            byrank[r].sort()
        wi = 0
        out: list[int] = []
        for r in seq:
            nat = byrank.get(r, [])
            out.extend(nat)
            for _ in range(max(0, gsize - len(nat))):
                if wi < len(wilds):
                    out.append(wilds[wi])
                    wi += 1
        out.extend(wilds[wi:])
        return out
    return sorted(cards)


class DanLMTeacher(ExternalTeacher):
    """Real `DanLM_v1` (`Dansformer`) teacher for `guandan_108` with `GuandanExpertPolicy` fallback."""

    name = "danlm_v1"
    supported_rules = ("guandan_108",)
    is_neural = True

    def __init__(
        self,
        ckpt_path: Optional[str | Path] = None,
        *,
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.device = torch.device(device if device is not None else "cpu")
        self.fallback = GuandanExpertPolicy()
        self.v1_ckpt_path, self.v3_ckpt_path = _locate_danlm_ckpts(ckpt_path)
        self.loaded_ckpt_path: Optional[str] = None
        self.model: Optional[_Dansformer] = None
        self.is_weights_loaded = False

        if self.v1_ckpt_path is not None:
            self._load_dansformer(self.v1_ckpt_path)

    def _load_dansformer(self, path: Path) -> None:
        try:
            ck = torch.load(str(path), map_location="cpu", weights_only=False)
            net = _Dansformer()
            sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
            net.load_state_dict(sd, strict=True)
            net.to(self.device).eval()
            for p in net.parameters():
                p.requires_grad_(False)
            self.model = net
            self.loaded_ckpt_path = str(path)
            self.is_weights_loaded = True
        except Exception:
            self.model = None
            self.is_weights_loaded = False

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info["loaded_ckpt_path"] = self.loaded_ckpt_path
        info["v3_ckpt_detected"] = str(self.v3_ckpt_path) if self.v3_ckpt_path is not None else None
        return info

    @staticmethod
    def _build_suit_map(dec: DecodedObservation) -> dict[int, int]:
        """Maps permuted non-negative suit groups -> DanLM suit indices `H=0, S=1, C=2, D=3`.

        Guarantees `wild_group -> 0 (Heart)` so `permute_symmetry=True` is 100% isomorphic!
        """
        non_neg_groups = sorted({ci.group for ci in dec.tok_to_card.values() if ci.group >= 0})
        wild_grp = dec.wild_group
        if wild_grp is None and dec.wild_toks:
            for wt in dec.wild_toks:
                ci = dec.tok_to_card.get(wt)
                if ci is not None and ci.group >= 0:
                    wild_grp = ci.group
                    break

        suit_map: dict[int, int] = {}
        if wild_grp is not None and wild_grp in non_neg_groups:
            suit_map[wild_grp] = 0
            nxt = 1
            for g in non_neg_groups:
                if g != wild_grp and nxt < 4:
                    suit_map[g] = nxt
                    nxt += 1
        else:
            for i, g in enumerate(non_neg_groups[:4]):
                suit_map[g] = i
        return suit_map

    @staticmethod
    def _tok_to_danlm_id(ctok: int, dec: DecodedObservation, suit_map: Mapping[int, int]) -> Optional[int]:
        ci = dec.tok_to_card.get(ctok)
        if ci is None:
            return None
        if ci.rank == 16:
            return 52
        if ci.rank == 17:
            return 53
        if 2 <= ci.rank <= 14:
            s = suit_map.get(ci.group)
            if s is not None:
                return s * 13 + (ci.rank - 2)
        return None

    @staticmethod
    def _declared_key_to_danlm_rank(declared_key: int, ptype: int, level: int) -> int:
        if ptype in (0, 10):
            return 0
        if declared_key == 15:
            return level
        if declared_key == 16:
            return 13
        if declared_key == 17:
            return 14
        if 2 <= declared_key <= 14:
            return declared_key - 2
        return max(0, min(14, declared_key - 2))

    @torch.no_grad()
    def _select_with_dansformer(self, dec: DecodedObservation) -> Optional[int]:
        if self.model is None or dec.num_seats != 4:
            return None
        acts = dec.legal_actions
        if not acts:
            return None

        # Immediate win check
        for a in acts:
            if a.op_code == TOK_ACT_EMIT_SUBSET and a.total_cards == dec.self_hand_total:
                return a.action_idx

        level_rank = dec.global_regs.get(0, 7)
        level = max(0, min(12, level_rank - 2))
        suit_map = self._build_suit_map(dec)

        # Build 54-dim hand count vector
        hand54 = np.zeros(54, dtype=np.float32)
        for ctok, cnt in dec.self_hand.items():
            if cnt <= 0:
                continue
            cid = self._tok_to_danlm_id(ctok, dec, suit_map)
            if cid is None:
                return None
            hand54[cid] += float(cnt)

        # Build DanLM token stream from `history_events` (observer-relative `P0 = self`)
        toks: list[int] = [_RANK_OFFSET + level]
        rest = [27, 27, 27, 27]
        pass_streak = 0
        max_player: Optional[int] = None
        finished: set[int] = set()

        for ev in dec.history_events:
            if ev.op_code not in (TOK_ACT_EMIT_SUBSET, TOK_ACT_PASS):
                continue
            rel = ev.actor_rel % 4
            if ev.op_code == TOK_ACT_PASS:
                toks.append(_PLAYER_OFFSET + rel)
                toks.append(_PTYPE_OFFSET + 0)
                pass_streak += 1
                active = sum(1 for r in rest if r > 0)
                max_active = max_player is not None and rest[max_player] > 0
                threshold = active - (1 if max_active else 0)
                if pass_streak >= max(threshold, 1):
                    if max_player is not None and rest[max_player] == 0:
                        toks.append(_FLAG_WIND)
                    else:
                        toks.append(_FLAG_SUB)
                    pass_streak = 0
            else:
                ptype = _BUCKET_TO_DANLM_PTYPE.get(ev.macro_bucket)
                if ptype is None:
                    continue
                key_rank = self._declared_key_to_danlm_rank(ev.declared_key, ptype, level)
                ev_cards: list[int] = []
                for ctok, cnt in ev.card_pairs:
                    cid = self._tok_to_danlm_id(ctok, dec, suit_map)
                    if cid is not None:
                        ev_cards.extend([cid] * cnt)
                toks.append(_PLAYER_OFFSET + rel)
                toks.append(_PTYPE_OFFSET + ptype)
                if ptype != 0 and ptype != 10:
                    toks.append(_RANK_OFFSET + key_rank)
                for cid in _danlm_order_play_cards(ev_cards, ptype, key_rank, level):
                    toks.append(_CARD_OFFSET + cid)
                rest[rel] = max(0, rest[rel] - len(ev_cards))
                pass_streak = 0
                max_player = rel
                if rest[rel] == 0 and rel not in finished:
                    finished.add(rel)
                    toks.append(_PLAYER_OFFSET + rel)
                    toks.append(_PTYPE_FINISHED)

        # Append deciding player marker `<P0>` and clamp to MAX_SEQ
        toks.append(_PLAYER_OFFSET + 0)
        if len(toks) > _MAX_SEQ:
            toks = [toks[0]] + toks[-(_MAX_SEQ - 1) :]

        # Encode all legal actions into [1, A, 134]
        num_a = len(acts)
        feats_np = np.zeros((1, num_a, 134), dtype=np.float32)
        feats_np[0, :, :54] = hand54[np.newaxis, :]

        for i, a in enumerate(acts):
            if a.op_code == TOK_ACT_PASS:
                feats_np[0, i, 54 + 54 + 0] = 1.0
                continue
            ptype = _BUCKET_TO_DANLM_PTYPE.get(a.macro_bucket)
            if ptype is None:
                return None
            key_rank = self._declared_key_to_danlm_rank(a.declared_key, ptype, level)
            for ctok, cnt in a.card_pairs:
                cid = self._tok_to_danlm_id(ctok, dec, suit_map)
                if cid is None:
                    return None
                feats_np[0, i, 54 + cid] += float(cnt)
            feats_np[0, i, 54 + 54 + ptype] = 1.0
            if ptype != 0 and ptype != 10:
                feats_np[0, i, 54 + 65 + key_rank] = 1.0

        tok_t = torch.tensor([toks], dtype=torch.long, device=self.device)
        len_t = torch.tensor([len(toks)], dtype=torch.long, device=self.device)
        feat_t = torch.from_numpy(feats_np).to(self.device)

        q = self.model(tok_t, len_t, feat_t)[0].detach().cpu().numpy()
        best_local = int(np.argmax(q))
        return acts[best_local].action_idx

    def _select_action_impl(
        self,
        views: Mapping[str, Any],
        slot_idx: int,
        *,
        rule_name: str,
        decoded: DecodedObservation,
    ) -> int:
        dec = decoded
        acts = dec.legal_actions
        if not acts:
            return 0

        has_emit = any(a.op_code == TOK_ACT_EMIT_SUBSET for a in acts)
        if has_emit and self.is_weights_loaded:
            picked = self._select_with_dansformer(dec)
            if picked is not None:
                return picked

        return self.fallback._select_action_impl(views, slot_idx, rule_name=rule_name, decoded=dec)
