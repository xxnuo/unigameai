"""Compact per-episode trajectory manager and ring replay pool with R-NaD / V-trace backfill.

Key design guarantees:
  - Strictly Zero Game-ID: never stores `rule_indices` or game names in transitions.
  - Memory-efficient compact storage: slices `obs_tokens` to actual `obs_len` and action tensors
    to actual `num_legal` (typically 20x~50x smaller than padded VM buffers).
  - Exact absolute-to-relative seat alignment: VM `rewards` & `value_bucket_*` are indexed by
    absolute seat `0..num_seats-1`, while `seat_anchor_pos` & `UniCardLM.value_logits` are indexed
    by observer-relative seat `rel = 0..num_seats-1` (`abs_s = (current_seat + rel) % num_seats`).
    All backfilled targets are rotated into each step's observer-relative frame.
  - Proper truncation handling: `TERM_TRUNCATED_MAX_STEPS (2)` bootstraps from the final step's
    predicted `seat_expected_values_rel` (rotated to absolute seats) and never mislabels as 0.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import random
from typing import Any, Mapping, Optional, Sequence

import torch

from model.config import (
    ACTION_TOKEN_STRIDE,
    BELIEF_NUM_CONTAINERS,
    FAST_LEAF_FEATURE_DIM,
    MAX_SEATS,
    MAX_TYPES,
    safe_to_float,
    safe_to_long,
)
from train.losses import (
    compute_rnad_reward_transform,
    compute_vtrace_targets_and_advantages,
)

TERM_NONE: int = 0
TERM_NORMAL: int = 1
TERM_TRUNCATED_MAX_STEPS: int = 2


def _u64_to_int_list(t: torch.Tensor) -> list[int]:
    """Safely extracts Python ints from a CPU `torch.uint64` or integer tensor."""
    if t.dtype == torch.uint64:
        return [int(x) & 0xFFFFFFFFFFFFFFFF for x in t.view(torch.int64).tolist()]
    return [int(x) for x in t.tolist()]


def _rotate_abs_to_rel_1d(
    abs_vec: torch.Tensor,
    observer_seat: int,
    num_seats: int,
) -> torch.Tensor:
    """Rotates an absolute-seat vector `[MAX_SEATS]` into observer-relative `[MAX_SEATS]`."""
    out = torch.zeros_like(abs_vec)
    n = max(1, min(int(num_seats), MAX_SEATS))
    obs = int(observer_seat) % n
    for rel in range(n):
        abs_s = (obs + rel) % n
        out[rel] = abs_vec[abs_s]
    return out


def _rotate_rel_to_abs_1d(
    rel_vec: torch.Tensor,
    observer_seat: int,
    num_seats: int,
) -> torch.Tensor:
    """Rotates an observer-relative vector `[MAX_SEATS]` back into absolute-seat `[MAX_SEATS]`."""
    out = torch.zeros_like(rel_vec)
    n = max(1, min(int(num_seats), MAX_SEATS))
    obs = int(observer_seat) % n
    for rel in range(n):
        abs_s = (obs + rel) % n
        out[abs_s] = rel_vec[rel]
    return out


@dataclass
class TransitionRecord:
    """Compact single-step transition stored on CPU (strictly Zero Game-ID)."""

    # Observation & NTP bounds (sliced to actual `obs_len`)
    obs_tokens: torch.Tensor  # uint16 [L]
    obs_len: int
    decision_len: int
    history_ntp_start: int
    history_ntp_end: int

    # Belief & Value anchors
    seat_anchor_pos: torch.Tensor  # int16 [10]
    hidden_zone_anchor_pos: torch.Tensor  # int16 [3]
    hidden_capacities: torch.Tensor  # uint16 [13]
    unseen_counts: torch.Tensor  # uint8 [128]
    belief_targets: torch.Tensor  # uint8 [13, 128]
    leaf_features: torch.Tensor  # float32 [64]

    # Compact legal actions (sliced to actual `action_slice_len`)
    action_macro_buckets: torch.Tensor  # uint8 [A_i]
    action_declared_keys: torch.Tensor  # int16 [A_i]
    action_tokens: torch.Tensor  # uint16 [A_i, 40]
    action_token_lens: torch.Tensor  # uint8 [A_i]
    legal_mask: torch.Tensor  # uint8 [A_i]
    num_legal: int

    # Acting metadata & R-NaD statistics
    current_seat: int
    rule_num_seats: int
    unit_stake: float
    chosen_action: int
    behavior_log_prob: float
    policy_log_prob: float
    reg_log_prob: float
    seat_expected_values_rel: torch.Tensor  # float32 [10]
    is_learner: bool
    is_expert_demo: bool = False

    # Backfilled targets (populated once episode finishes or truncates)
    value_targets_rel: torch.Tensor = field(
        default_factory=lambda: torch.zeros((MAX_SEATS,), dtype=torch.float32)
    )
    advantage: float = 0.0
    terminal_flag: int = TERM_NONE
    last_event_tokens: torch.Tensor = field(
        default_factory=lambda: torch.empty((0,), dtype=torch.uint16)
    )
    last_event_len: int = 0
    vm_value_bucket_lo: torch.Tensor = field(
        default_factory=lambda: torch.full((MAX_SEATS,), 25, dtype=torch.uint8)
    )
    vm_value_bucket_hi: torch.Tensor = field(
        default_factory=lambda: torch.full((MAX_SEATS,), 25, dtype=torch.uint8)
    )
    vm_value_bucket_hi_weight: torch.Tensor = field(
        default_factory=lambda: torch.zeros((MAX_SEATS,), dtype=torch.float32)
    )
    has_vm_twohot: bool = False

    def to_tensor_dict(self) -> dict[str, Any]:
        """Serializes this record to a plain tensor/scalar dictionary (Zero Game-ID)."""
        return {
            "obs_tokens": self.obs_tokens.cpu(),
            "obs_len": int(self.obs_len),
            "decision_len": int(self.decision_len),
            "history_ntp_start": int(self.history_ntp_start),
            "history_ntp_end": int(self.history_ntp_end),
            "seat_anchor_pos": self.seat_anchor_pos.cpu(),
            "hidden_zone_anchor_pos": self.hidden_zone_anchor_pos.cpu(),
            "hidden_capacities": self.hidden_capacities.cpu(),
            "unseen_counts": self.unseen_counts.cpu(),
            "belief_targets": self.belief_targets.cpu(),
            "leaf_features": self.leaf_features.cpu(),
            "action_macro_buckets": self.action_macro_buckets.cpu(),
            "action_declared_keys": self.action_declared_keys.cpu(),
            "action_tokens": self.action_tokens.cpu(),
            "action_token_lens": self.action_token_lens.cpu(),
            "legal_mask": self.legal_mask.cpu(),
            "num_legal": int(self.num_legal),
            "current_seat": int(self.current_seat),
            "rule_num_seats": int(self.rule_num_seats),
            "unit_stake": float(self.unit_stake),
            "chosen_action": int(self.chosen_action),
            "behavior_log_prob": float(self.behavior_log_prob),
            "policy_log_prob": float(self.policy_log_prob),
            "reg_log_prob": float(self.reg_log_prob),
            "seat_expected_values_rel": self.seat_expected_values_rel.cpu(),
            "is_learner": bool(self.is_learner),
            "is_expert_demo": bool(self.is_expert_demo),
            "value_targets_rel": self.value_targets_rel.cpu(),
            "advantage": float(self.advantage),
            "terminal_flag": int(self.terminal_flag),
            "last_event_tokens": self.last_event_tokens.cpu(),
            "last_event_len": int(self.last_event_len),
            "vm_value_bucket_lo": self.vm_value_bucket_lo.cpu(),
            "vm_value_bucket_hi": self.vm_value_bucket_hi.cpu(),
            "vm_value_bucket_hi_weight": self.vm_value_bucket_hi_weight.cpu(),
            "has_vm_twohot": bool(self.has_vm_twohot),
        }

    @classmethod
    def from_tensor_dict(cls, data: Mapping[str, Any]) -> "TransitionRecord":
        return cls(
            obs_tokens=data["obs_tokens"],
            obs_len=int(data["obs_len"]),
            decision_len=int(data["decision_len"]),
            history_ntp_start=int(data["history_ntp_start"]),
            history_ntp_end=int(data["history_ntp_end"]),
            seat_anchor_pos=data["seat_anchor_pos"],
            hidden_zone_anchor_pos=data["hidden_zone_anchor_pos"],
            hidden_capacities=data["hidden_capacities"],
            unseen_counts=data["unseen_counts"],
            belief_targets=data["belief_targets"],
            leaf_features=data["leaf_features"],
            action_macro_buckets=data["action_macro_buckets"],
            action_declared_keys=data["action_declared_keys"],
            action_tokens=data["action_tokens"],
            action_token_lens=data["action_token_lens"],
            legal_mask=data["legal_mask"],
            num_legal=int(data["num_legal"]),
            current_seat=int(data["current_seat"]),
            rule_num_seats=int(data["rule_num_seats"]),
            unit_stake=float(data["unit_stake"]),
            chosen_action=int(data["chosen_action"]),
            behavior_log_prob=float(data["behavior_log_prob"]),
            policy_log_prob=float(data["policy_log_prob"]),
            reg_log_prob=float(data["reg_log_prob"]),
            seat_expected_values_rel=data["seat_expected_values_rel"],
            is_learner=bool(data["is_learner"]),
            is_expert_demo=bool(data.get("is_expert_demo", False)),
            value_targets_rel=data["value_targets_rel"],
            advantage=float(data["advantage"]),
            terminal_flag=int(data["terminal_flag"]),
            last_event_tokens=data["last_event_tokens"],
            last_event_len=int(data["last_event_len"]),
            vm_value_bucket_lo=data["vm_value_bucket_lo"],
            vm_value_bucket_hi=data["vm_value_bucket_hi"],
            vm_value_bucket_hi_weight=data["vm_value_bucket_hi_weight"],
            has_vm_twohot=bool(data["has_vm_twohot"]),
        )


def collate_transitions(
    records: Sequence[TransitionRecord],
    *,
    device: Optional[torch.device] = None,
) -> dict[str, torch.Tensor]:
    """Pads and collates a list of compact `TransitionRecord`s into a model-ready tensor dict."""
    if not records:
        raise ValueError("collate_transitions requires at least one TransitionRecord")

    b = len(records)
    max_obs = max(2, max(r.obs_len for r in records))
    max_act = max(1, max(int(r.legal_mask.shape[0]) for r in records))
    max_ev = max(1, max(int(r.last_event_len) for r in records))
    stride = int(records[0].action_tokens.shape[-1]) if records[0].action_tokens.ndim == 2 else ACTION_TOKEN_STRIDE

    obs_tokens = torch.zeros((b, max_obs), dtype=torch.int16)
    obs_lens = torch.zeros((b,), dtype=torch.long)
    decision_lens = torch.zeros((b,), dtype=torch.long)
    history_ntp_starts = torch.zeros((b,), dtype=torch.long)
    history_ntp_ends = torch.zeros((b,), dtype=torch.long)

    seat_anchor_pos = torch.full((b, MAX_SEATS), -1, dtype=torch.int16)
    hidden_zone_anchor_pos = torch.full((b, 3), -1, dtype=torch.int16)
    hidden_capacities = torch.zeros((b, BELIEF_NUM_CONTAINERS), dtype=torch.long)
    unseen_counts = torch.zeros((b, MAX_TYPES), dtype=torch.uint8)
    belief_targets = torch.zeros((b, BELIEF_NUM_CONTAINERS, MAX_TYPES), dtype=torch.uint8)
    leaf_features = torch.zeros((b, FAST_LEAF_FEATURE_DIM), dtype=torch.float32)

    action_macro_buckets = torch.zeros((b, max_act), dtype=torch.uint8)
    action_declared_keys = torch.zeros((b, max_act), dtype=torch.int16)
    action_tokens = torch.zeros((b, max_act, stride), dtype=torch.int16)
    action_token_lens = torch.zeros((b, max_act), dtype=torch.uint8)
    legal_mask = torch.zeros((b, max_act), dtype=torch.uint8)
    num_legal = torch.zeros((b,), dtype=torch.long)

    current_seat = torch.zeros((b,), dtype=torch.long)
    rule_num_seats = torch.zeros((b,), dtype=torch.long)
    unit_stakes = torch.ones((b,), dtype=torch.float32)
    chosen_actions = torch.zeros((b,), dtype=torch.long)
    behavior_log_probs = torch.zeros((b,), dtype=torch.float32)
    policy_log_probs = torch.zeros((b,), dtype=torch.float32)
    reg_log_probs = torch.zeros((b,), dtype=torch.float32)
    is_learner_mask = torch.zeros((b,), dtype=torch.bool)
    is_expert_demo_mask = torch.zeros((b,), dtype=torch.bool)

    value_targets_rel = torch.zeros((b, MAX_SEATS), dtype=torch.float32)
    advantages = torch.zeros((b,), dtype=torch.float32)
    terminal_flags = torch.zeros((b,), dtype=torch.uint8)
    last_event_tokens = torch.zeros((b, max_ev), dtype=torch.int16)
    last_event_lens = torch.zeros((b,), dtype=torch.uint8)
    vm_value_bucket_lo = torch.full((b, MAX_SEATS), 25, dtype=torch.uint8)
    vm_value_bucket_hi = torch.full((b, MAX_SEATS), 25, dtype=torch.uint8)
    vm_value_bucket_hi_weight = torch.zeros((b, MAX_SEATS), dtype=torch.float32)
    has_vm_twohot = torch.zeros((b,), dtype=torch.bool)

    for i, r in enumerate(records):
        ol = min(max_obs, r.obs_len, int(r.obs_tokens.shape[0]))
        if r.obs_tokens.dtype == torch.uint16:
            obs_tokens[i, :ol] = r.obs_tokens[:ol].view(torch.int16)
        else:
            obs_tokens[i, :ol] = r.obs_tokens[:ol].to(torch.int16)
        obs_lens[i] = ol
        decision_lens[i] = r.decision_len
        history_ntp_starts[i] = r.history_ntp_start
        history_ntp_ends[i] = min(ol, r.history_ntp_end)

        seat_anchor_pos[i] = r.seat_anchor_pos
        hidden_zone_anchor_pos[i] = r.hidden_zone_anchor_pos
        hidden_capacities[i] = safe_to_long(r.hidden_capacities)
        unseen_counts[i] = r.unseen_counts
        belief_targets[i] = r.belief_targets
        leaf_features[i] = r.leaf_features

        al = int(r.legal_mask.shape[0])
        action_macro_buckets[i, :al] = r.action_macro_buckets[:al]
        action_declared_keys[i, :al] = r.action_declared_keys[:al]
        if r.action_tokens.dtype == torch.uint16:
            action_tokens[i, :al, :] = r.action_tokens[:al, :].view(torch.int16)
        else:
            action_tokens[i, :al, :] = r.action_tokens[:al, :].to(torch.int16)
        action_token_lens[i, :al] = r.action_token_lens[:al]
        legal_mask[i, :al] = r.legal_mask[:al]
        num_legal[i] = r.num_legal

        current_seat[i] = r.current_seat
        rule_num_seats[i] = r.rule_num_seats
        unit_stakes[i] = max(1e-6, float(r.unit_stake))
        chosen_actions[i] = r.chosen_action
        behavior_log_probs[i] = r.behavior_log_prob
        policy_log_probs[i] = r.policy_log_prob
        reg_log_probs[i] = r.reg_log_prob
        is_learner_mask[i] = r.is_learner
        is_expert_demo_mask[i] = r.is_expert_demo

        value_targets_rel[i] = r.value_targets_rel
        advantages[i] = r.advantage
        terminal_flags[i] = r.terminal_flag
        ev_l = min(max_ev, r.last_event_len, int(r.last_event_tokens.shape[0]))
        if ev_l > 0:
            if r.last_event_tokens.dtype == torch.uint16:
                last_event_tokens[i, :ev_l] = r.last_event_tokens[:ev_l].view(torch.int16)
            else:
                last_event_tokens[i, :ev_l] = r.last_event_tokens[:ev_l].to(torch.int16)
            last_event_lens[i] = ev_l
        vm_value_bucket_lo[i] = r.vm_value_bucket_lo
        vm_value_bucket_hi[i] = r.vm_value_bucket_hi
        vm_value_bucket_hi_weight[i] = r.vm_value_bucket_hi_weight
        has_vm_twohot[i] = r.has_vm_twohot

    # Convert stored int16 bit-patterns to exact non-negative long tokens (uint16-safe on CPU & CUDA)
    batch: dict[str, torch.Tensor] = {
        "obs_tokens": obs_tokens.to(torch.long) & 0xFFFF,
        "obs_lens": obs_lens,
        "decision_lens": decision_lens,
        "history_ntp_starts": history_ntp_starts,
        "history_ntp_ends": history_ntp_ends,
        "seat_anchor_pos": seat_anchor_pos,
        "hidden_zone_anchor_pos": hidden_zone_anchor_pos,
        "hidden_capacities": hidden_capacities,
        "unseen_counts": unseen_counts,
        "belief_targets": belief_targets,
        "leaf_features": leaf_features,
        "action_macro_buckets": action_macro_buckets,
        "action_declared_keys": action_declared_keys,
        "action_tokens": action_tokens.to(torch.long) & 0xFFFF,
        "action_token_lens": action_token_lens,
        "legal_mask": legal_mask,
        "num_legal": num_legal,
        "current_seat": current_seat,
        "rule_num_seats": rule_num_seats,
        "unit_stakes": unit_stakes,
        "chosen_actions": chosen_actions,
        "behavior_log_probs": behavior_log_probs,
        "policy_log_probs": policy_log_probs,
        "reg_log_probs": reg_log_probs,
        "is_learner_mask": is_learner_mask,
        "is_expert_demo_mask": is_expert_demo_mask,
        "value_targets_rel": value_targets_rel,
        "advantages": advantages,
        "terminal_flags": terminal_flags,
        "last_event_tokens": last_event_tokens.to(torch.long) & 0xFFFF,
        "last_event_lens": last_event_lens,
        "value_bucket_lo": vm_value_bucket_lo,
        "value_bucket_hi": vm_value_bucket_hi,
        "value_bucket_hi_weight": vm_value_bucket_hi_weight,
        "has_vm_twohot": has_vm_twohot,
    }

    if device is not None:
        non_blocking = device.type == "cuda"
        batch = {k: v.to(device=device, non_blocking=non_blocking) for k, v in batch.items()}
    return batch


class TrainingSamplePool:
    """Bounded ring buffer of completed `TransitionRecord`s supporting minibatch sampling."""

    def __init__(self, capacity: int = 4096) -> None:
        self.capacity = max(1, int(capacity))
        self._buf: deque[TransitionRecord] = deque(maxlen=self.capacity)
        self.total_added: int = 0

    def __len__(self) -> int:
        return len(self._buf)

    def append(self, rec: TransitionRecord) -> None:
        self._buf.append(rec)
        self.total_added += 1

    def extend(self, records: Sequence[TransitionRecord]) -> None:
        for r in records:
            self._buf.append(r)
        self.total_added += len(records)

    def clear(self) -> None:
        self._buf.clear()

    def sample_records(
        self,
        batch_size: int,
        rng: Optional[random.Random] = None,
    ) -> list[TransitionRecord]:
        n = len(self._buf)
        if n == 0:
            return []
        k = max(1, int(batch_size))
        r = rng if rng is not None else random
        if n >= k:
            indices = r.sample(range(n), k)
        else:
            indices = [r.randrange(n) for _ in range(k)]
        return [self._buf[idx] for idx in indices]

    def sample_batch(
        self,
        batch_size: int,
        *,
        rng: Optional[random.Random] = None,
        device: Optional[torch.device] = None,
    ) -> Optional[dict[str, torch.Tensor]]:
        recs = self.sample_records(batch_size, rng=rng)
        if not recs:
            return None
        return collate_transitions(recs, device=device)


class EpisodeTrajectoryBuffer:
    """Tracks in-flight episodes by `(bank_idx, slot_idx, episode_id)` and backfills R-NaD / V-trace
    per-seat targets on `TERM_NORMAL (1)` or bootstrap targets on `TERM_TRUNCATED_MAX_STEPS (2)`."""

    def __init__(
        self,
        pool: Optional[TrainingSamplePool] = None,
        *,
        capacity: int = 4096,
        max_episode_steps: int = 512,
    ) -> None:
        self.pool = pool if pool is not None else TrainingSamplePool(capacity=capacity)
        self.max_episode_steps = max(1, int(max_episode_steps))
        # (bank_idx, slot_idx) -> (episode_id, list[TransitionRecord])
        self._inflight: dict[tuple[int, int], tuple[int, list[TransitionRecord]]] = {}
        self.completed_normal_episodes: int = 0
        self.completed_truncated_episodes: int = 0
        self.backfilled_transitions: int = 0

    def num_inflight(self) -> int:
        return len(self._inflight)

    def clear_inflight(self) -> None:
        self._inflight.clear()

    def record_step(
        self,
        bank_idx: int,
        batch: Mapping[str, torch.Tensor],
        *,
        chosen_actions: torch.Tensor,
        behavior_log_probs: torch.Tensor,
        policy_log_probs: torch.Tensor,
        reg_log_probs: torch.Tensor,
        seat_expected_values_rel: torch.Tensor,
        is_learner_mask: torch.Tensor,
        is_expert_demo_mask: Optional[torch.Tensor] = None,
    ) -> None:
        """Captures compact CPU copies of the current decision step into in-flight episode queues."""
        ep_ids = _u64_to_int_list(batch["episode_ids"].detach().cpu())
        b = len(ep_ids)

        obs_lens_cpu = safe_to_long(batch["obs_lens"].detach().cpu())
        cur_max_obs = max(1, int(obs_lens_cpu.max().item()))
        obs_toks_cpu = batch["obs_tokens"][:, :cur_max_obs].detach().cpu()

        dec_lens_cpu = safe_to_long(batch["decision_lens"].detach().cpu())
        ntp_starts_cpu = safe_to_long(batch["history_ntp_starts"].detach().cpu())
        ntp_ends_cpu = safe_to_long(batch["history_ntp_ends"].detach().cpu())

        seat_anc_cpu = batch["seat_anchor_pos"].detach().cpu()
        zone_anc_cpu = batch["hidden_zone_anchor_pos"].detach().cpu()
        hid_cap_cpu = batch["hidden_capacities"].detach().cpu()
        unseen_cpu = batch["unseen_counts"].detach().cpu()
        bel_tgt_cpu = batch["belief_targets"].detach().cpu()
        leaf_cpu = batch["leaf_features"].detach().cpu()

        num_legal_cpu = safe_to_long(batch["num_legal"].detach().cpu())
        chosen_cpu = safe_to_long(chosen_actions.detach().cpu())
        max_act_needed = max(
            1,
            int(torch.maximum(num_legal_cpu, chosen_cpu + 1).max().item()),
        )
        max_act_cap = int(batch["legal_mask"].shape[1])
        max_act_needed = min(max_act_needed, max_act_cap)

        macro_cpu = batch["action_macro_buckets"][:, :max_act_needed].detach().cpu()
        dkey_cpu = batch["action_declared_keys"][:, :max_act_needed].detach().cpu()
        act_tok_cpu = batch["action_tokens"][:, :max_act_needed, :].detach().cpu()
        act_len_cpu = batch["action_token_lens"][:, :max_act_needed].detach().cpu()
        legal_cpu = batch["legal_mask"][:, :max_act_needed].detach().cpu()

        cur_seat_cpu = safe_to_long(batch["current_seat"].detach().cpu())
        rns_cpu = safe_to_long(batch["rule_num_seats"].detach().cpu())
        stakes_cpu = safe_to_float(batch["unit_stakes"].detach().cpu(), torch.float32)

        mu_lp_cpu = behavior_log_probs.detach().cpu().float()
        pi_lp_cpu = policy_log_probs.detach().cpu().float()
        reg_lp_cpu = reg_log_probs.detach().cpu().float()
        v_rel_cpu = seat_expected_values_rel.detach().cpu().float()
        learner_cpu = is_learner_mask.detach().cpu().to(torch.bool)
        expert_cpu = (
            is_expert_demo_mask.detach().cpu().to(torch.bool)
            if is_expert_demo_mask is not None
            else torch.zeros((b,), dtype=torch.bool)
        )

        for i in range(b):
            ep_id = ep_ids[i]
            key = (int(bank_idx), i)
            prev = self._inflight.get(key)
            if prev is None or prev[0] != ep_id:
                ep_list: list[TransitionRecord] = []
                self._inflight[key] = (ep_id, ep_list)
            else:
                ep_list = prev[1]

            ol = max(1, int(obs_lens_cpu[i].item()))
            nl = max(1, int(num_legal_cpu[i].item()))
            c_act = int(chosen_cpu[i].item())
            a_slice = min(max_act_needed, max(nl, c_act + 1))

            rec = TransitionRecord(
                obs_tokens=obs_toks_cpu[i, :ol].clone(),
                obs_len=ol,
                decision_len=int(dec_lens_cpu[i].item()),
                history_ntp_start=int(ntp_starts_cpu[i].item()),
                history_ntp_end=int(ntp_ends_cpu[i].item()),
                seat_anchor_pos=seat_anc_cpu[i].clone(),
                hidden_zone_anchor_pos=zone_anc_cpu[i].clone(),
                hidden_capacities=hid_cap_cpu[i].clone(),
                unseen_counts=unseen_cpu[i].clone(),
                belief_targets=bel_tgt_cpu[i].clone(),
                leaf_features=leaf_cpu[i].clone(),
                action_macro_buckets=macro_cpu[i, :a_slice].clone(),
                action_declared_keys=dkey_cpu[i, :a_slice].clone(),
                action_tokens=act_tok_cpu[i, :a_slice, :].clone(),
                action_token_lens=act_len_cpu[i, :a_slice].clone(),
                legal_mask=legal_cpu[i, :a_slice].clone(),
                num_legal=nl,
                current_seat=int(cur_seat_cpu[i].item()),
                rule_num_seats=int(rns_cpu[i].item()),
                unit_stake=max(1.0, float(stakes_cpu[i].item())),
                chosen_action=c_act,
                behavior_log_prob=float(mu_lp_cpu[i].item()),
                policy_log_prob=float(pi_lp_cpu[i].item()),
                reg_log_prob=float(reg_lp_cpu[i].item()),
                seat_expected_values_rel=v_rel_cpu[i].clone(),
                is_learner=bool(learner_cpu[i].item()),
                is_expert_demo=bool(expert_cpu[i].item()),
            )
            ep_list.append(rec)
            if len(ep_list) > self.max_episode_steps:
                # Keep the most recent window bounded on pathological long episodes
                del ep_list[: len(ep_list) - self.max_episode_steps]

    def _finalize_episode(
        self,
        records: list[TransitionRecord],
        *,
        term_flag: int,
        abs_terminal_rewards: torch.Tensor,
        vm_lo_abs: Optional[torch.Tensor],
        vm_hi_abs: Optional[torch.Tensor],
        vm_w_abs: Optional[torch.Tensor],
        last_event_tokens: torch.Tensor,
        last_event_len: int,
        gamma: float,
        eta: float,
        rho_bar: float,
        c_bar: float,
    ) -> list[TransitionRecord]:
        """Backfills per-seat R-NaD / V-trace targets and advantages for one completed episode."""
        if not records:
            return []

        n_seats = max(1, min(records[-1].rule_num_seats, MAX_SEATS))
        is_truncated = term_flag == TERM_TRUNCATED_MAX_STEPS

        if is_truncated:
            # Bootstrap from final step's predicted seat values rotated back into absolute seats
            last_tr = records[-1]
            abs_final = _rotate_rel_to_abs_1d(
                last_tr.seat_expected_values_rel,
                observer_seat=last_tr.current_seat,
                num_seats=n_seats,
            )
        else:
            abs_final = abs_terminal_rewards.float().clone()

        # Per-seat backward V-trace over each seat's own alternating action subsequence
        # `seat_next_v[t, s]` tracks seat `s`'s V-trace return target at or after step `t`.
        t_total = len(records)
        per_step_abs_targets = abs_final.unsqueeze(0).repeat(t_total, 1)  # [T, 10]

        for s in range(n_seats):
            seat_steps = [idx for idx, tr in enumerate(records) if tr.current_seat == s]
            if not seat_steps:
                continue

            m = len(seat_steps)
            r_raw = torch.zeros((m,), dtype=torch.float32)
            v_est = torch.zeros((m,), dtype=torch.float32)
            log_pi = torch.zeros((m,), dtype=torch.float32)
            log_mu = torch.zeros((m,), dtype=torch.float32)
            log_reg = torch.zeros((m,), dtype=torch.float32)

            for k_idx, t_idx in enumerate(seat_steps):
                tr = records[t_idx]
                v_est[k_idx] = float(tr.seat_expected_values_rel[0].item())
                log_pi[k_idx] = tr.policy_log_prob
                log_mu[k_idx] = tr.behavior_log_prob
                log_reg[k_idx] = tr.reg_log_prob

            if is_truncated:
                boot_val = float(abs_final[s].item())
            else:
                r_raw[-1] = float(abs_final[s].item())
                boot_val = 0.0

            # R-NaD reward transform scaled by unit_stake so KL penalty matches payoff scale
            unit_stake_s = max(1.0, float(records[seat_steps[-1]].unit_stake))
            r_tilde = compute_rnad_reward_transform(
                r_raw, log_pi, log_reg, eta=float(eta) * unit_stake_s
            )
            v_targets_s, advs_s, _ = compute_vtrace_targets_and_advantages(
                r_tilde,
                v_est,
                bootstrap_value=boot_val,
                log_pi=log_pi,
                log_mu=log_mu,
                gamma=gamma,
                rho_bar=rho_bar,
                c_bar=c_bar,
            )

            # Assign seat `s` advantages and fill seat `s` targets across all episode steps
            for k_idx, t_idx in enumerate(seat_steps):
                records[t_idx].advantage = float(advs_s[k_idx].item())

            # Step `t` sees the next V-trace value target for seat `s` (or terminal/bootstrap after last move)
            ptr = 0
            for t_idx in range(t_total):
                while ptr < m and seat_steps[ptr] < t_idx:
                    ptr += 1
                if ptr < m:
                    per_step_abs_targets[t_idx, s] = v_targets_s[ptr]
                else:
                    per_step_abs_targets[t_idx, s] = abs_final[s]

        # Rotate absolute targets & VM exact Two-Hot buckets into each step's observer-relative frame
        for t_idx, tr in enumerate(records):
            tr.value_targets_rel = _rotate_abs_to_rel_1d(
                per_step_abs_targets[t_idx],
                observer_seat=tr.current_seat,
                num_seats=n_seats,
            )
            if (
                not is_truncated
                and vm_lo_abs is not None
                and vm_hi_abs is not None
                and vm_w_abs is not None
            ):
                tr.vm_value_bucket_lo = _rotate_abs_to_rel_1d(
                    vm_lo_abs, observer_seat=tr.current_seat, num_seats=n_seats
                )
                tr.vm_value_bucket_hi = _rotate_abs_to_rel_1d(
                    vm_hi_abs, observer_seat=tr.current_seat, num_seats=n_seats
                )
                tr.vm_value_bucket_hi_weight = _rotate_abs_to_rel_1d(
                    vm_w_abs, observer_seat=tr.current_seat, num_seats=n_seats
                )
                tr.has_vm_twohot = True
            else:
                tr.has_vm_twohot = False

        # Attach lossless terminal winning-move event to the episode's final step
        final_tr = records[-1]
        final_tr.terminal_flag = int(term_flag)
        if last_event_len > 0:
            final_tr.last_event_tokens = last_event_tokens[:last_event_len].clone()
            final_tr.last_event_len = int(last_event_len)

        return records

    def on_step_feedback(
        self,
        bank_idx: int,
        batch: Mapping[str, torch.Tensor],
        *,
        gamma: float = 1.0,
        eta: float = 0.2,
        rho_bar: float = 1.0,
        c_bar: float = 1.0,
    ) -> list[TransitionRecord]:
        """Harvests finished/truncated episodes from `batch['terminal_flags']` and pushes backfilled
        transitions into `self.pool`. Returns the newly finalized list of transitions."""
        tf_cpu = safe_to_long(batch["terminal_flags"].detach().cpu())
        if not bool((tf_cpu != TERM_NONE).any().item()):
            return []

        acted_eps = _u64_to_int_list(batch["acted_episode_ids"].detach().cpu())
        rew_cpu = batch["rewards"].detach().cpu().float()
        lo_cpu = batch["value_bucket_lo"].detach().cpu()
        hi_cpu = batch["value_bucket_hi"].detach().cpu()
        w_cpu = batch["value_bucket_hi_weight"].detach().cpu().float()
        ev_lens_cpu = safe_to_long(batch["last_event_lens"].detach().cpu())
        ev_toks_cpu = batch["last_event_tokens"].detach().cpu()

        harvested: list[TransitionRecord] = []
        for i in range(len(acted_eps)):
            tflag = int(tf_cpu[i].item())
            if tflag == TERM_NONE:
                continue
            ep_done = acted_eps[i]
            key = (int(bank_idx), i)
            entry = self._inflight.pop(key, None)
            if entry is None or entry[0] != ep_done or not entry[1]:
                continue

            ev_l = int(ev_lens_cpu[i].item())
            finished = self._finalize_episode(
                entry[1],
                term_flag=tflag,
                abs_terminal_rewards=rew_cpu[i],
                vm_lo_abs=lo_cpu[i],
                vm_hi_abs=hi_cpu[i],
                vm_w_abs=w_cpu[i],
                last_event_tokens=ev_toks_cpu[i],
                last_event_len=ev_l,
                gamma=gamma,
                eta=eta,
                rho_bar=rho_bar,
                c_bar=c_bar,
            )
            if finished:
                self.pool.extend(finished)
                harvested.extend(finished)
                self.backfilled_transitions += len(finished)
                if tflag == TERM_TRUNCATED_MAX_STEPS:
                    self.completed_truncated_episodes += 1
                else:
                    self.completed_normal_episodes += 1

        return harvested


__all__ = [
    "TERM_NONE",
    "TERM_NORMAL",
    "TERM_TRUNCATED_MAX_STEPS",
    "TransitionRecord",
    "TrainingSamplePool",
    "EpisodeTrajectoryBuffer",
    "collate_transitions",
]
