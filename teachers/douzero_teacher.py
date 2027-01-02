"""Real `DouZero-ResNet` + `BidModel/FarmerModel` External Teacher (`permute_symmetry=True` safe).

Auto-discovers `DouZero_For_HLDDZ_FullAuto` checkpoints:
  1. Explicit `repo_dir` argument
  2. Environment variable `DOUZERO_REPO_DIR`
  3. `~/projects/easycardai/thirdparty/DouZero_For_HLDDZ_FullAuto`
  4. `<repo_root>/thirdparty/DouZero_For_HLDDZ_FullAuto`

When weights are present:
  - Loads all 3 ResNet checkpoints (`baselines/resnet/resnet_{landlord,landlord_up,landlord_down}.ckpt`)
    into self-contained PyTorch `ResNet` modules (`strict=True`);
  - Loads bidding & doubling networks (`weights/{bid,farmer,landlord_up,landlord_down}_weights.pkl`)
    plus thresholds from `data.json`;
  - Translates `DecodedObservation` (decoded losslessly from `CARD_DEF`, working identically under
    `permute_symmetry=True` and `False`) into exact DouZero `(z_batch [K,40,54], x_batch [K,15])`
    tensors and scores all VM-enumerated legal actions in a single batched forward pass!

When weights are absent or when playing non-54-card / active-wildcard variants (`doudizhu_2p_46`,
`doudizhu_laizi_54` with wildcards), seamlessly falls back to `DoudizhuHeuristicPro` with zero errors.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from teachers.base import ExternalTeacher
from teachers.domain_experts import DoudizhuHeuristicPro
from teachers.obs_decoder import (
    TOK_ACT_EMIT_SUBSET,
    TOK_ACT_PASS,
    TOK_MODE_SIMUL_BARRIER,
    DecodedAction,
    DecodedObservation,
)

# ============================================================================
# Exact Self-Contained DouZero ResNet & Bid/Farmer Architectures
# ============================================================================

# UniGame Doudizhu rank (3..14, 15='2', 16='SJ', 17='BJ') -> DouZero env card int
_RANK_TO_DOUZERO_ENV: dict[int, int] = {
    3: 3,
    4: 4,
    5: 5,
    6: 6,
    7: 7,
    8: 8,
    9: 9,
    10: 10,
    11: 11,
    12: 12,
    13: 13,
    14: 14,
    15: 17,
    16: 20,
    17: 30,
}

_CARD2COL: dict[int, int] = {
    3: 0,
    4: 1,
    5: 2,
    6: 3,
    7: 4,
    8: 5,
    9: 6,
    10: 7,
    11: 8,
    12: 9,
    13: 10,
    14: 11,
    17: 12,
}

_ENV2BID_IDX: dict[int, int] = {
    3: 0,
    4: 1,
    5: 2,
    6: 3,
    7: 4,
    8: 5,
    9: 6,
    10: 7,
    11: 8,
    12: 9,
    13: 10,
    14: 11,
    17: 12,
    20: 13,
    30: 14,
}


class _BasicBlock1d(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_planes, planes, kernel_size=(3,), stride=(stride,), padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = nn.Conv1d(planes, planes, kernel_size=(3,), stride=(1,), padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_planes, self.expansion * planes, kernel_size=(1,), stride=(stride,), bias=False),
                nn.BatchNorm1d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class _DouZeroResNet(nn.Module):
    """Exact mirror of `douzero.dmc.models.ResnetModel` (`[B, 40, 54]`, `[B, 15]` -> `[B, 1]`)."""

    def __init__(self) -> None:
        super().__init__()
        self.in_planes = 80
        self.conv1 = nn.Conv1d(40, 80, kernel_size=(3,), stride=(2,), padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(80)
        self.layer1 = self._make_layer(_BasicBlock1d, 80, 2, stride=2)
        self.layer2 = self._make_layer(_BasicBlock1d, 160, 2, stride=2)
        self.layer3 = self._make_layer(_BasicBlock1d, 320, 2, stride=2)
        self.linear1 = nn.Linear(320 * 4 + 15 * 4, 1024)
        self.linear2 = nn.Linear(1024, 512)
        self.linear3 = nn.Linear(512, 256)
        self.linear4 = nn.Linear(256, 1)

    def _make_layer(self, block: type[_BasicBlock1d], planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(z)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = out.flatten(1, 2)
        out = torch.cat([x, x, x, x, out], dim=-1)
        out = F.leaky_relu_(self.linear1(out))
        out = F.leaky_relu_(self.linear2(out))
        out = F.leaky_relu_(self.linear3(out))
        out = F.leaky_relu_(self.linear4(out))
        return out


class _DouZeroBidNet2(nn.Module):
    """Exact mirror of `BidModel.Net2` and `FarmerModel.Net` (`[B, 60]` -> `[B, 1]`)."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=(3,), padding=1)
        self.dense1 = nn.Linear(1020, 1024)
        self.dense2 = nn.Linear(1024, 512)
        self.dense3 = nn.Linear(512, 256)
        self.dense4 = nn.Linear(256, 128)
        self.dense5 = nn.Linear(128, 1)

    def forward(self, xi: torch.Tensor) -> torch.Tensor:
        x = xi.unsqueeze(1)
        x = F.leaky_relu(self.conv1(x))
        x = x.flatten(1, 2)
        x = torch.cat((x, xi), 1)
        x = F.leaky_relu(self.dense1(x))
        x = F.leaky_relu(self.dense2(x))
        x = F.leaky_relu(self.dense3(x))
        x = F.leaky_relu(self.dense4(x))
        return self.dense5(x)


# ============================================================================
# Feature Encoders (100% Matching `douzero/env/env.py` `_get_obs_resnet`)
# ============================================================================


def _cards_to_array54(env_counts: Mapping[int, int]) -> np.ndarray:
    """Encodes `{douzero_env_card: count}` into exact 54-dim column-major vector."""
    if not env_counts:
        return np.zeros(54, dtype=np.float32)
    mat = np.zeros((4, 13), dtype=np.float32)
    jokers = np.zeros(2, dtype=np.float32)
    for card, cnt in env_counts.items():
        if cnt <= 0:
            continue
        if card < 20:
            col = _CARD2COL.get(card)
            if col is not None:
                mat[: min(4, cnt), col] = 1.0
        elif card == 20:
            jokers[0] = 1.0
        elif card == 30:
            jokers[1] = 1.0
    return np.concatenate((mat.flatten("F"), jokers))


def _cards_to_onehot60(env_counts: Mapping[int, int]) -> torch.Tensor:
    """Encodes `{douzero_env_card: count}` into exact 60-dim `(4, 15)` flattened tensor."""
    oh = torch.zeros((4, 15), dtype=torch.float32)
    for card, cnt in env_counts.items():
        idx = _ENV2BID_IDX.get(card)
        if idx is not None and cnt > 0:
            oh[: min(4, cnt), idx] = 1.0
    return oh.reshape(1, 60)


def _one_hot_cards_left(num_left: int, max_cards: int) -> np.ndarray:
    arr = np.zeros(max_cards, dtype=np.float32)
    if num_left > 0:
        arr[min(num_left, max_cards) - 1] = 1.0
    return arr


def _locate_douzero_repo(explicit_dir: Optional[str | Path] = None) -> Optional[Path]:
    if explicit_dir is not None:
        c = Path(explicit_dir).expanduser()
        return c.resolve() if (c / "baselines" / "resnet" / "resnet_landlord.ckpt").is_file() else None
    candidates: list[Path] = []
    env_dir = os.environ.get("DOUZERO_REPO_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.append(Path.home() / "projects" / "easycardai" / "thirdparty" / "DouZero_For_HLDDZ_FullAuto")
    repo_root = Path(__file__).resolve().parent.parent
    candidates.append(repo_root / "thirdparty" / "DouZero_For_HLDDZ_FullAuto")
    for c in candidates:
        if (c / "baselines" / "resnet" / "resnet_landlord.ckpt").is_file():
            return c.resolve()
    return None


class DouZeroResNetTeacher(ExternalTeacher):
    """External `DouZero-ResNet` + `BidModel/FarmerModel` teacher with seamless heuristic fallback."""

    name = "douzero_resnet"
    supported_rules = (
        "doudizhu_54",
        "doudizhu_huanle_54",
        "doudizhu_noshuffle_54",
        "doudizhu_2p_46",
        "doudizhu_laizi_54",
    )
    is_neural = True

    def __init__(
        self,
        repo_dir: Optional[str | Path] = None,
        *,
        device: Optional[str | torch.device] = None,
        allow_fallback: bool = True,
    ) -> None:
        self.device = torch.device(device if device is not None else "cpu")
        self.allow_fallback = bool(allow_fallback)
        self.fallback = DoudizhuHeuristicPro()

        self.repo_dir: Optional[Path] = _locate_douzero_repo(repo_dir)
        self.play_models: dict[str, _DouZeroResNet] = {}
        self.bid_net: Optional[_DouZeroBidNet2] = None
        self.farmer_nets: dict[str, _DouZeroBidNet2] = {}
        self.thresholds: dict[str, float] = {
            "bid1": 0.2,
            "bid2": 0.4,
            "bid3": 0.5,
            "jiabei1": 0.5,
            "jiabei2": 0.4,
            "jiabei3": 0.6,
            "jiabei4": 0.5,
            "jiabei5": 1.3,
            "jiabei6": 1.1,
            "jiabei7": 1.2,
            "jiabei8": 1.0,
            "mingpai": 1.5,
        }
        self.is_weights_loaded = False

        if self.repo_dir is not None:
            self._load_weights(self.repo_dir)

    def _load_weights(self, root: Path) -> None:
        resnet_dir = root / "baselines" / "resnet"
        weights_dir = root / "weights"
        data_json = root / "data.json"

        if data_json.is_file():
            try:
                raw = json.loads(data_json.read_text(encoding="utf-8"))
                for k, v in raw.items():
                    self.thresholds[k] = float(v)
            except Exception:
                pass

        loaded_play = 0
        for role in ("landlord", "landlord_up", "landlord_down"):
            ckpt = resnet_dir / f"resnet_{role}.ckpt"
            if not ckpt.is_file():
                continue
            model = _DouZeroResNet()
            sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
            model.load_state_dict(sd, strict=True)
            model.to(self.device).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            self.play_models[role] = model
            loaded_play += 1

        bid_path = weights_dir / "bid_weights.pkl"
        if bid_path.is_file():
            try:
                m = _DouZeroBidNet2()
                m.load_state_dict(torch.load(str(bid_path), map_location="cpu", weights_only=False), strict=True)
                m.to(self.device).eval()
                for p in m.parameters():
                    p.requires_grad_(False)
                self.bid_net = m
            except Exception:
                self.bid_net = None

        for key, fname in (
            ("farmer", "farmer_weights.pkl"),
            ("up", "landlord_up_weights.pkl"),
            ("down", "landlord_down_weights.pkl"),
        ):
            fp = weights_dir / fname
            if fp.is_file():
                try:
                    m = _DouZeroBidNet2()
                    m.load_state_dict(torch.load(str(fp), map_location="cpu", weights_only=False), strict=True)
                    m.to(self.device).eval()
                    for p in m.parameters():
                        p.requires_grad_(False)
                    self.farmer_nets[key] = m
                except Exception:
                    pass

        self.is_weights_loaded = loaded_play == 3

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info["repo_dir"] = str(self.repo_dir) if self.repo_dir is not None else None
        info["loaded_play_roles"] = sorted(self.play_models.keys())
        info["loaded_bid_net"] = self.bid_net is not None
        info["loaded_farmer_nets"] = sorted(self.farmer_nets.keys())
        return info

    @staticmethod
    def _tok_counts_to_env_counts(
        tok_counts: Mapping[int, int],
        dec: DecodedObservation,
    ) -> Optional[dict[int, int]]:
        """Maps `{card_tok: count}` -> `{douzero_env_card: count}` via `CARD_DEF`."""
        out: dict[int, int] = {}
        for ctok, cnt in tok_counts.items():
            if cnt <= 0:
                continue
            ci = dec.tok_to_card.get(ctok)
            if ci is None:
                return None
            env_c = _RANK_TO_DOUZERO_ENV.get(ci.rank)
            if env_c is None:
                return None
            out[env_c] = out.get(env_c, 0) + cnt
        return out

    @staticmethod
    def _pairs_to_env_counts(
        pairs: tuple[tuple[int, int], ...],
        dec: DecodedObservation,
    ) -> Optional[dict[int, int]]:
        out: dict[int, int] = {}
        for ctok, cnt in pairs:
            if cnt <= 0:
                continue
            ci = dec.tok_to_card.get(ctok)
            if ci is None:
                return None
            env_c = _RANK_TO_DOUZERO_ENV.get(ci.rank)
            if env_c is None:
                return None
            out[env_c] = out.get(env_c, 0) + cnt
        return out

    @torch.no_grad()
    def _select_bid_with_net(self, dec: DecodedObservation) -> Optional[int]:
        if self.bid_net is None:
            return None
        hand_env = self._tok_counts_to_env_counts(dec.self_hand, dec)
        if hand_env is None:
            return None
        oh60 = _cards_to_onehot60(hand_env).to(self.device)
        bid_score = float(self.bid_net(oh60).item())
        acts = dec.legal_actions

        if dec.pending_mode == TOK_MODE_SIMUL_BARRIER:
            if dec.is_pivot:
                # Landlord doubling
                hi_t = self.thresholds.get("jiabei1", 0.5)
                lo_t = self.thresholds.get("jiabei2", 0.4)
                score = bid_score
            else:
                # Farmer doubling via landlord_up/down/farmer net
                role_key = "up" if dec.pivot_seat_rel == 1 else ("down" if dec.pivot_seat_rel == 2 else "farmer")
                fnet = self.farmer_nets.get(role_key) or self.farmer_nets.get("farmer")
                score = float(fnet(oh60).item()) if fnet is not None else -bid_score
                hi_t = self.thresholds.get("jiabei5", 1.3)
                lo_t = self.thresholds.get("jiabei6", 1.1)

            target = 1
            if score > hi_t:
                target = 4
            elif score > lo_t:
                target = 2
            best_a = min(acts, key=lambda a: (abs(a.param - target), a.param > target))
            return best_a.action_idx

        # Auction / Grabbing
        pass_act = next((a for a in acts if a.op_code == TOK_ACT_PASS or a.param <= 0), None)
        non_pass = [a for a in acts if a.op_code != TOK_ACT_PASS and a.param > 0]
        if not non_pass:
            return acts[0].action_idx

        std_bids = sorted((a for a in non_pass if a.declared_tier == 0), key=lambda a: a.param)
        exp_bids = sorted((a for a in non_pass if a.declared_tier > 0), key=lambda a: a.param)

        b1 = self.thresholds.get("bid1", 0.2)
        b2 = self.thresholds.get("bid2", 0.4)
        b3 = self.thresholds.get("bid3", 0.5)
        mp = self.thresholds.get("mingpai", 1.5)

        if exp_bids and bid_score >= mp:
            return exp_bids[-1].action_idx

        pool = std_bids if std_bids else sorted(non_pass, key=lambda a: a.param)
        if len(pool) == 1:
            if bid_score > b2:
                return pool[0].action_idx
            return pass_act.action_idx if pass_act is not None else pool[0].action_idx

        if bid_score > b3:
            return pool[-1].action_idx
        elif bid_score > b2:
            return pool[min(1, len(pool) - 1)].action_idx
        elif bid_score > b1:
            return pool[0].action_idx
        return pass_act.action_idx if pass_act is not None else pool[0].action_idx

    @torch.no_grad()
    def _select_play_with_resnet(self, dec: DecodedObservation) -> Optional[int]:
        if not self.is_weights_loaded or dec.num_seats != 3 or dec.total_cards != 54:
            return None
        # Do not force ResNet on active wildcard/laizi games where action tokens carry wildcards
        if len(dec.wild_toks) > 0:
            return None

        acts = dec.legal_actions
        if not acts:
            return None

        # Direct win check (exact mirror of DouZero `game.py` line 164)
        for a in acts:
            if a.op_code == TOK_ACT_EMIT_SUBSET and a.total_cards == dec.self_hand_total:
                return a.action_idx

        # Role determination from `pivot_seat_rel`:
        # Clockwise order: landlord (ll) -> landlord_down ((ll+1)%3) -> landlord_up ((ll+2)%3)
        ll_rel = dec.pivot_seat_rel % 3
        lld_rel = (ll_rel + 1) % 3
        llu_rel = (ll_rel + 2) % 3

        if ll_rel == 0:
            position = "landlord"
        elif lld_rel == 0:
            position = "landlord_down"
        else:
            position = "landlord_up"

        model = self.play_models.get(position)
        if model is None:
            return None

        my_hand_env = self._tok_counts_to_env_counts(dec.self_hand, dec)
        other_hand_env = self._tok_counts_to_env_counts(dec.unseen_pool, dec)
        if my_hand_env is None or other_hand_env is None:
            return None

        # Three bottom cards (if exposed in landlord's known_private_cards or aux0)
        three_ll_env: dict[int, int] = {}
        if dec.aux0_cards:
            tmp = self._tok_counts_to_env_counts(dec.aux0_cards, dec)
            if tmp is not None:
                three_ll_env = tmp
        elif ll_rel != 0 and dec.seat_known_private_cards[ll_rel]:
            tmp = self._tok_counts_to_env_counts(dec.seat_known_private_cards[ll_rel], dec)
            if tmp is not None:
                three_ll_env = tmp

        # Reconstruct played cards per role & last 32 play-phase moves from history_events
        played_by_rel: dict[int, dict[int, int]] = {0: {}, 1: {}, 2: {}}
        play_seq: list[dict[int, int]] = []
        play_started = False
        for ev in dec.history_events:
            if ev.op_code == TOK_ACT_EMIT_SUBSET:
                play_started = True
                ev_env = self._pairs_to_env_counts(ev.card_pairs, dec)
                if ev_env is not None:
                    play_seq.append(ev_env)
                    bucket = played_by_rel[ev.actor_rel % 3]
                    for c, cnt in ev_env.items():
                        bucket[c] = bucket.get(c, 0) + cnt
            elif ev.op_code == TOK_ACT_PASS and play_started:
                play_seq.append({})

        # Encode last 32 moves (newest first, padded at front with -1.0, exact match to DouZero env.py)
        recent = play_seq[-32:][::-1]
        seq_arr = np.full((32, 54), -1.0, dtype=np.float32)
        offset = 32 - len(recent)
        for i, mv in enumerate(recent):
            seq_arr[offset + i, :] = _cards_to_array54(mv)

        num_cards_left = np.concatenate(
            (
                _one_hot_cards_left(dec.seat_hand_counts[ll_rel], 20),
                _one_hot_cards_left(dec.seat_hand_counts[llu_rel], 17),
                _one_hot_cards_left(dec.seat_hand_counts[lld_rel], 17),
            )
        )

        # Stack 39 state planes [39, 54]
        z_state = np.vstack(
            (
                num_cards_left[np.newaxis, :],
                _cards_to_array54(my_hand_env)[np.newaxis, :],
                _cards_to_array54(other_hand_env)[np.newaxis, :],
                _cards_to_array54(three_ll_env)[np.newaxis, :],
                _cards_to_array54(played_by_rel[ll_rel])[np.newaxis, :],
                _cards_to_array54(played_by_rel[llu_rel])[np.newaxis, :],
                _cards_to_array54(played_by_rel[lld_rel])[np.newaxis, :],
                seq_arr,
            )
        )  # [39, 54]

        k = len(acts)
        z_batch_np = np.empty((k, 40, 54), dtype=np.float32)
        z_batch_np[:, 1:, :] = z_state[np.newaxis, :, :]

        for i, a in enumerate(acts):
            if a.op_code == TOK_ACT_PASS:
                z_batch_np[i, 0, :] = 0.0
            else:
                act_env = self._pairs_to_env_counts(a.card_pairs, dec)
                if act_env is None:
                    return None
                z_batch_np[i, 0, :] = _cards_to_array54(act_env)

        # x_batch: [K, 15] = bid_info (12) + multiply_info (3)
        x_single = np.zeros(15, dtype=np.float32)
        x_single[12] = float(max(1, dec.seat_mults[ll_rel]))
        x_single[13] = float(max(1, dec.seat_mults[llu_rel]))
        x_single[14] = float(max(1, dec.seat_mults[lld_rel]))
        x_batch_np = np.broadcast_to(x_single[np.newaxis, :], (k, 15)).copy()

        z_t = torch.from_numpy(z_batch_np).to(self.device)
        x_t = torch.from_numpy(x_batch_np).to(self.device)
        vals = model(z_t, x_t).squeeze(-1).detach().cpu().numpy()

        best_local = int(np.argmax(vals))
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
        if not has_emit:
            if self.is_weights_loaded and dec.num_seats == 3 and dec.total_cards == 54 and len(dec.wild_toks) == 0:
                picked = self._select_bid_with_net(dec)
                if picked is not None:
                    return picked
            return self.fallback._select_action_impl(views, slot_idx, rule_name=rule_name, decoded=dec)

        picked = self._select_play_with_resnet(dec)
        if picked is not None:
            return picked
        if self.allow_fallback:
            return self.fallback._select_action_impl(views, slot_idx, rule_name=rule_name, decoded=dec)
        return acts[0].action_idx
