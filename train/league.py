"""Heterogeneous Opponent League + R-NaD reference policy (`reg_model`) management.

Prevents multiplayer clone-collusion collapse (`docs/02` §4.2) by pairing the main learner against
four opponent types:
  - ``"main"``: Main learner self-play (all seats or designated learner seat)
  - ``"past"``: Historical snapshots stored compactly as CPU `state_dict`s
  - ``"risk_perturbed"``: Main/snapshot policy perturbed by temperature & dynamic `UtilitySpec`
    (bankruptcy-averse conservative vs. high-temperature aggressive)
  - ``"random"``: Uniform random legal action policy

Strictly Zero Game-ID: opponent routing uses only `(bank_idx, slot_idx, episode_id, current_seat,
rule_num_seats)` and never passes any game identifier into neural networks.
"""

from __future__ import annotations

from collections import deque
import copy
import math
import random
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from model.config import UtilitySpec, safe_to_long
from model.unicard_lm import UniCardLM, UniCardLMOutput
from train.config import LeagueConfig

if TYPE_CHECKING:
    from teachers.registry import ExternalTeacherRegistry

ROLE_MAIN: str = "main"
ROLE_PAST: str = "past"
ROLE_RISK: str = "risk_perturbed"
ROLE_RANDOM: str = "random"
ROLE_TEACHER: str = "teacher"
ALL_ROLES: tuple[str, ...] = (ROLE_MAIN, ROLE_PAST, ROLE_RISK, ROLE_RANDOM, ROLE_TEACHER)

_TEACHER_VIEW_KEYS: tuple[str, ...] = (
    "obs_tokens",
    "obs_lens",
    "prefix_lens",
    "history_lens",
    "current_seat",
    "action_tokens",
    "action_token_lens",
    "legal_mask",
    "num_legal",
)


def _u64_to_int_list(t: torch.Tensor) -> list[int]:
    if t.dtype == torch.uint64:
        return [int(x) & 0xFFFFFFFFFFFFFFFF for x in t.view(torch.int64).tolist()]
    return [int(x) for x in t.tolist()]


def _slice_batch_indices(
    batch: Mapping[str, torch.Tensor],
    indices: list[int],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Extracts a compact sub-batch for indices `indices` (safe for CPU `uint16` tensors)."""
    idx_t = torch.tensor(indices, dtype=torch.long)
    out: dict[str, torch.Tensor] = {}
    keys_needed = (
        "obs_tokens",
        "obs_lens",
        "decision_lens",
        "seat_anchor_pos",
        "hidden_zone_anchor_pos",
        "action_macro_buckets",
        "action_declared_keys",
        "action_tokens",
        "action_token_lens",
        "legal_mask",
        "num_legal",
        "rule_num_seats",
        "unit_stakes",
    )
    for k in keys_needed:
        if k not in batch:
            continue
        t = batch[k]
        idx_dev = idx_t.to(t.device)
        if t.dtype == torch.uint16:
            sub = (t.view(torch.int16).index_select(0, idx_dev).to(torch.long) & 0xFFFF)
        else:
            sub = t.index_select(0, idx_dev)
        out[k] = sub.to(device)
    return out


def _slice_teacher_cpu_views(
    batch: Mapping[str, torch.Tensor],
    indices: list[int],
) -> dict[str, np.ndarray]:
    """Extracts compact CPU NumPy views for ONLY the requested `ROLE_TEACHER` rows.

    Minimizes D2H copy overhead on CUDA by slicing `obs_tokens` to `max(obs_lens)` and
    action tensors to `max(num_legal)` across the selected rows only.
    """
    idx_cpu = torch.tensor(indices, dtype=torch.long)
    out: dict[str, np.ndarray] = {}

    obs_lens_t = batch["obs_lens"]
    idx_ol = idx_cpu.to(obs_lens_t.device)
    if obs_lens_t.dtype == torch.uint16:
        ol_sub = (obs_lens_t.view(torch.int16).index_select(0, idx_ol).detach().cpu().to(torch.long) & 0xFFFF)
    else:
        ol_sub = obs_lens_t.index_select(0, idx_ol).detach().cpu().to(torch.long)
    max_ol = max(1, int(ol_sub.max().item())) if ol_sub.numel() > 0 else 1

    num_legal_t = batch["num_legal"]
    idx_nl = idx_cpu.to(num_legal_t.device)
    if num_legal_t.dtype == torch.uint16:
        nl_sub = (num_legal_t.view(torch.int16).index_select(0, idx_nl).detach().cpu().to(torch.long) & 0xFFFF)
    else:
        nl_sub = num_legal_t.index_select(0, idx_nl).detach().cpu().to(torch.long)
    max_nl = max(1, int(nl_sub.max().item())) if nl_sub.numel() > 0 else 1

    out["obs_lens"] = ol_sub.numpy()
    out["num_legal"] = nl_sub.numpy()

    for k in _TEACHER_VIEW_KEYS:
        if k in ("obs_lens", "num_legal") or k not in batch:
            continue
        t = batch[k]
        idx_dev = idx_cpu.to(t.device)
        if k == "obs_tokens":
            t = t[:, : min(int(t.shape[1]), max_ol)]
        elif k in ("action_tokens", "action_token_lens", "legal_mask"):
            t = t[:, : min(int(t.shape[1]), max_nl)]
        if t.dtype == torch.uint16:
            sub_i16 = t.view(torch.int16).index_select(0, idx_dev).detach().cpu().contiguous()
            out[k] = sub_i16.numpy().view(np.uint16)
        else:
            out[k] = t.index_select(0, idx_dev).detach().cpu().contiguous().numpy()
    return out


class OpponentLeague:
    """Manages R-NaD `reg_model`, CPU snapshot pool, per-episode seat roles, and batched acting."""

    def __init__(
        self,
        main_model: UniCardLM,
        config: Optional[LeagueConfig] = None,
        *,
        device: Optional[torch.device] = None,
        seed: int = 20270101,
        teacher_registry: Optional["ExternalTeacherRegistry"] = None,
    ) -> None:
        raw_main: UniCardLM = main_model.module if hasattr(main_model, "module") else main_model
        self.config = config if config is not None else LeagueConfig()
        self.device = (
            device if device is not None else next(raw_main.parameters()).device
        )
        self._rng = random.Random(int(seed))

        # Lazily initialize external multi-model teacher registry ONLY when `teacher_prob > 0`
        self.teacher_registry: Optional["ExternalTeacherRegistry"] = teacher_registry
        if (
            self.teacher_registry is None
            and self.config.enabled
            and float(self.config.teacher_prob) > 0.0
        ):
            from teachers.registry import ExternalTeacherRegistry

            self.teacher_registry = ExternalTeacherRegistry(
                device=self.config.teacher_device,
                douzero_repo_dir=self.config.teacher_douzero_dir,
                danlm_ckpt_path=self.config.teacher_danlm_ckpt,
            )

        # R-NaD outer-loop reference policy `reg_model` (frozen eval copy)
        self.reg_sync_count: int = 0
        self.snapshot_count: int = 0
        self.reg_model = UniCardLM(copy.deepcopy(raw_main.config)).to(self.device)
        self.sync_reg_model(raw_main)
        self.reg_model.eval()
        for p in self.reg_model.parameters():
            p.requires_grad_(False)

        # Reusable eval-only model shell for past snapshot inference (keeps GPU footprint minimal)
        self._snapshot_eval_model: Optional[UniCardLM] = None
        self._loaded_snapshot_idx: int = -1

        # CPU state_dict snapshots: each item is {"step": int, "state_dict": dict[str, Tensor]}
        self.snapshots: deque[dict[str, Any]] = deque(
            maxlen=max(1, self.config.max_snapshots) if self.config.max_snapshots > 0 else 1
        )

        # Active episode seat-role map: (bank_idx, slot_idx) -> (episode_id, list[str], snapshot_idx, risk_mode)
        self._slot_roles: dict[tuple[int, int], tuple[int, list[str], int, str]] = {}

        # Role encounter counters for telemetry
        self.role_step_counts: dict[str, int] = {r: 0 for r in ALL_ROLES}

    def sync_reg_model(self, main_model: UniCardLM) -> None:
        """Synchronizes R-NaD regularization target `reg_model` from `main_model`."""
        raw_main: UniCardLM = main_model.module if hasattr(main_model, "module") else main_model
        with torch.no_grad():
            self.reg_model.load_state_dict(raw_main.state_dict(), strict=True)
        self.reg_model.eval()
        self.reg_sync_count += 1

    def add_snapshot(self, main_model: UniCardLM, step: int) -> None:
        """Stores a compact BF16 CPU copy of `main_model.state_dict()` into the historical pool."""
        if self.config.max_snapshots <= 0:
            return
        raw_main: UniCardLM = main_model.module if hasattr(main_model, "module") else main_model
        cpu_sd = {
            k: (
                v.detach().cpu().to(torch.bfloat16)
                if v.is_floating_point()
                else v.detach().cpu().clone()
            )
            for k, v in raw_main.state_dict().items()
        }
        self.snapshots.append({"step": int(step), "state_dict": cpu_sd})
        self.snapshot_count += 1
        self._loaded_snapshot_idx = -1

    def _sample_opponent_role(self) -> str:
        c = self.config
        teacher_w = float(c.teacher_prob) if self.teacher_registry is not None else 0.0
        weights = [
            float(c.main_self_play_prob),
            float(c.past_snapshot_prob),
            float(c.risk_perturbed_prob),
            float(c.random_prob),
            teacher_w,
        ]
        total = sum(weights)
        if total <= 0.0:
            return ROLE_MAIN
        r = self._rng.random() * total
        acc = 0.0
        for role, w in zip(ALL_ROLES, weights):
            acc += w
            if r <= acc:
                return role
        return ROLE_MAIN

    def _ensure_slot_assignment(
        self,
        bank_idx: int,
        slot_idx: int,
        episode_id: int,
        num_seats: int,
    ) -> tuple[list[str], int, str]:
        """Assigns seat roles once per episode for `(bank_idx, slot_idx)`."""
        key = (int(bank_idx), int(slot_idx))
        prev = self._slot_roles.get(key)
        n = max(1, int(num_seats))
        if prev is not None and prev[0] == episode_id and len(prev[1]) == n:
            return prev[1], prev[2], prev[3]

        if not self.config.enabled:
            roles = [ROLE_MAIN] * n
            snap_idx = -1
            risk_mode = "conservative"
        else:
            # First decide whether this episode is pure main self-play or mixed league match
            opp_role = self._sample_opponent_role()
            if opp_role == ROLE_MAIN or n == 1:
                roles = [ROLE_MAIN] * n
            else:
                learner_seat = self._rng.randrange(n)
                roles = [opp_role] * n
                roles[learner_seat] = ROLE_MAIN
            snap_idx = self._rng.randrange(len(self.snapshots)) if len(self.snapshots) > 0 else -1
            risk_mode = "conservative" if self._rng.random() < 0.5 else "aggressive"

        self._slot_roles[key] = (episode_id, roles, snap_idx, risk_mode)
        return roles, snap_idx, risk_mode

    def _get_snapshot_model(self, snap_idx: int) -> UniCardLM:
        if self._snapshot_eval_model is None:
            self._snapshot_eval_model = UniCardLM(copy.deepcopy(self.reg_model.config)).to(
                self.device
            )
            self._snapshot_eval_model.eval()
            for p in self._snapshot_eval_model.parameters():
                p.requires_grad_(False)
        if snap_idx != self._loaded_snapshot_idx and 0 <= snap_idx < len(self.snapshots):
            sd = self.snapshots[snap_idx]["state_dict"]
            self._snapshot_eval_model.load_state_dict(sd, strict=True)
            self._snapshot_eval_model.eval()
            self._loaded_snapshot_idx = snap_idx
        return self._snapshot_eval_model

    @staticmethod
    def _gather_action_log_prob(
        out: UniCardLMOutput,
        chosen_actions: torch.Tensor,
        num_legal: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluates `log pi(chosen_action | s)` from `UniCardLMOutput` with safe fallback."""
        assert out.top_indices is not None and out.stage2_log_probs is not None
        device = out.top_indices.device
        acts = safe_to_long(chosen_actions).to(device)
        top_idx = out.top_indices
        valid = (
            out.top_valid_mask.to(device=device, dtype=torch.bool)
            if out.top_valid_mask is not None
            else torch.ones_like(top_idx, dtype=torch.bool)
        )
        match = (top_idx == acts.unsqueeze(1)) & valid
        in_top = match.any(dim=1)
        pos = match.to(torch.long).argmax(dim=1)
        top_lp = out.stage2_log_probs.float().gather(1, pos.unsqueeze(1)).squeeze(1)

        if bool(in_top.all().item()):
            return top_lp

        # Fallback if opponent picked an action outside main/reg's Top-K: use Stage-1 log-prob
        if out.stage1_logits is not None:
            s1_lp = F.log_softmax(out.stage1_logits.float(), dim=-1)
            a_cap = s1_lp.shape[1]
            safe_acts = acts.clamp(0, a_cap - 1)
            fb_lp = s1_lp.gather(1, safe_acts.unsqueeze(1)).squeeze(1)
        else:
            nl = safe_to_long(num_legal).to(device).clamp(min=1).float()
            fb_lp = -torch.log(nl)
        return torch.where(in_top, top_lp, fb_lp.clamp(min=-20.0))

    @staticmethod
    def _sample_from_stage2_logits(
        top_indices: torch.Tensor,
        top_valid_mask: torch.Tensor,
        stage2_logits: torch.Tensor,
        legal_mask: torch.Tensor,
        *,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Samples a guaranteed-legal action `[B]` and its exact behavior `log_prob [B]`."""
        device = stage2_logits.device
        valid = top_valid_mask.to(device=device, dtype=torch.bool)
        temp = max(float(temperature), 1e-4)
        clean_logits = torch.nan_to_num(
            stage2_logits.float(), nan=0.0, posinf=50.0, neginf=-50.0
        )
        scaled = torch.where(
            valid, clean_logits / temp, torch.full_like(clean_logits, -1e9)
        )
        log_probs = F.log_softmax(scaled, dim=-1)
        probs = torch.where(valid, log_probs.exp(), torch.zeros_like(log_probs))
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
        row_sum = probs.sum(dim=-1, keepdim=True)

        # Build a strictly valid non-zero fallback distribution (never all-zero, never NaN)
        has_any_valid = valid.any(dim=-1, keepdim=True)
        valid_f = valid.float()
        unif = valid_f / valid_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        zero_row_fb = torch.zeros_like(unif)
        zero_row_fb[:, 0] = 1.0
        safe_fallback = torch.where(has_any_valid, unif, zero_row_fb)

        probs = torch.where(row_sum > 1e-12, probs / row_sum.clamp(min=1e-12), safe_fallback)
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
        probs = torch.where(probs.sum(dim=-1, keepdim=True) > 1e-12, probs, zero_row_fb)

        local_idx = torch.multinomial(probs, num_samples=1).squeeze(-1)
        chosen = top_indices.gather(1, local_idx.unsqueeze(-1)).squeeze(-1)
        chosen_lp = log_probs.gather(1, local_idx.unsqueeze(-1)).squeeze(-1)

        # Ultimate legality guard
        legal_bool = legal_mask.to(device=device) > 0
        ok = legal_bool.gather(1, chosen.unsqueeze(-1)).squeeze(-1)
        if not bool(ok.all().item()):
            first_legal = legal_bool.to(torch.long).argmax(dim=-1)
            chosen = torch.where(ok, chosen, first_legal)
            nl = legal_bool.float().sum(dim=-1).clamp(min=1.0)
            chosen_lp = torch.where(ok, chosen_lp, -torch.log(nl))
        return chosen, chosen_lp

    @torch.no_grad()
    def act_batch(
        self,
        bank_idx: int,
        batch: Mapping[str, torch.Tensor],
        main_model: UniCardLM,
        *,
        top_k: int = 16,
        amp_dtype: Optional[torch.dtype] = None,
        rule_names_by_idx: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        """Selects guaranteed-legal actions for all slots under league roles and evaluates
        `(chosen_actions, behavior_log_probs, policy_log_probs, reg_log_probs,
        seat_expected_values_rel, is_learner_mask)`."""
        raw_main: UniCardLM = main_model.module if hasattr(main_model, "module") else main_model
        was_training = raw_main.training
        raw_main.eval()

        ep_ids = _u64_to_int_list(batch["episode_ids"].detach().cpu())
        cur_seats = safe_to_long(batch["current_seat"].detach().cpu()).tolist()
        rns_list = safe_to_long(batch["rule_num_seats"].detach().cpu()).tolist()
        b = len(ep_ids)

        slot_roles: list[str] = []
        slot_snap_idx: list[int] = []
        slot_risk_mode: list[str] = []
        is_learner_list: list[bool] = []

        for i in range(b):
            roles, snap_idx, risk_mode = self._ensure_slot_assignment(
                bank_idx, i, ep_ids[i], rns_list[i]
            )
            cur_s = cur_seats[i] % max(1, len(roles))
            role = roles[cur_s]
            slot_roles.append(role)
            slot_snap_idx.append(snap_idx)
            slot_risk_mode.append(risk_mode)
            is_learner_list.append(role == ROLE_MAIN)

        is_learner_mask = torch.tensor(is_learner_list, device=self.device, dtype=torch.bool)

        # Trim `obs_tokens` to this batch's actual max valid length (padded to multiple of 64 for
        # TensorCore & torch.compile shape reuse) so early/mid-game rollouts skip wasted tail compute.
        fwd_batch: Mapping[str, torch.Tensor] = batch
        if "obs_tokens" in batch and "obs_lens" in batch:
            seq_cap = int(batch["obs_tokens"].shape[1])
            max_ol = int(safe_to_long(batch["obs_lens"].detach().cpu()).max().item()) if b > 0 else 1
            trimmed_len = min(seq_cap, max(64, ((max(1, max_ol) + 63) // 64) * 64))
            if trimmed_len < seq_cap:
                fwd_batch = dict(batch)
                fwd_batch["obs_tokens"] = batch["obs_tokens"][:, :trimmed_len]

        # Forward main_model & reg_model (skip NTP and Belief during rollout for high throughput)
        use_amp = amp_dtype is not None and self.device.type == "cuda"
        with torch.amp.autocast(
            device_type=self.device.type, dtype=amp_dtype, enabled=use_amp
        ):
            main_out = raw_main.forward(
                fwd_batch,
                compute_ntp=False,
                compute_belief=False,
                compute_value=True,
                compute_policy=True,
                top_k=top_k,
            )
            reg_out = self.reg_model.forward(
                fwd_batch,
                compute_ntp=False,
                compute_belief=False,
                compute_value=False,
                compute_policy=True,
                top_k=top_k,
            )

        assert main_out.top_indices is not None
        assert main_out.top_valid_mask is not None
        assert main_out.stage2_logits is not None
        assert main_out.seat_utilities is not None

        legal_mask = batch["legal_mask"].to(self.device)
        num_legal = safe_to_long(batch["num_legal"]).to(self.device)

        # Default: sample from main policy for all rows, then override non-main league rows
        chosen_actions, behavior_log_probs = self._sample_from_stage2_logits(
            main_out.top_indices,
            main_out.top_valid_mask,
            main_out.stage2_logits,
            legal_mask,
            temperature=1.0,
        )

        # 1. ROLE_RANDOM rows
        random_rows = [i for i, r in enumerate(slot_roles) if r == ROLE_RANDOM]
        if random_rows:
            for idx in random_rows:
                lm_row = (legal_mask[idx] > 0)
                legal_ids = torch.nonzero(lm_row, as_tuple=False).squeeze(-1)
                if legal_ids.numel() == 0:
                    chosen_actions[idx] = 0
                    behavior_log_probs[idx] = 0.0
                else:
                    pick = int(self._rng.randrange(int(legal_ids.numel())))
                    chosen_actions[idx] = legal_ids[pick]
                    behavior_log_probs[idx] = -math.log(float(legal_ids.numel()))

        # 2. ROLE_RISK rows (temperature + Q/Utility risk perturbation)
        risk_cons_rows = [
            i for i, (r, m) in enumerate(zip(slot_roles, slot_risk_mode))
            if r == ROLE_RISK and m == "conservative"
        ]
        risk_aggr_rows = [
            i for i, (r, m) in enumerate(zip(slot_roles, slot_risk_mode))
            if r == ROLE_RISK and m != "conservative"
        ]
        for rows, temp, q_bias in (
            (risk_cons_rows, self.config.risk_temp_low, 0.35),
            (risk_aggr_rows, self.config.risk_temp_high, -0.25),
        ):
            if not rows:
                continue
            r_idx = torch.tensor(rows, device=self.device, dtype=torch.long)
            # Perturb policy logits with Q-value / bankruptcy-sensitivity bias
            pert_logits = main_out.stage2_logits.index_select(0, r_idx).float()
            if main_out.stage2_q_values is not None:
                q_sub = main_out.stage2_q_values.index_select(0, r_idx).float()
                pert_logits = pert_logits + float(q_bias) * torch.tanh(q_sub)
            c_sub, lp_sub = self._sample_from_stage2_logits(
                main_out.top_indices.index_select(0, r_idx),
                main_out.top_valid_mask.index_select(0, r_idx),
                pert_logits,
                legal_mask.index_select(0, r_idx),
                temperature=temp,
            )
            chosen_actions.index_copy_(0, r_idx, c_sub)
            behavior_log_probs.index_copy_(0, r_idx, lp_sub)

        # 3. ROLE_PAST rows (grouped by snapshot index for efficient batched eval)
        past_groups: dict[int, list[int]] = {}
        for i, r in enumerate(slot_roles):
            if r == ROLE_PAST:
                s_idx = slot_snap_idx[i]
                if len(self.snapshots) == 0 or s_idx < 0 or s_idx >= len(self.snapshots):
                    past_groups.setdefault(-1, []).append(i)
                else:
                    past_groups.setdefault(s_idx, []).append(i)

        for s_idx, rows in past_groups.items():
            r_idx = torch.tensor(rows, device=self.device, dtype=torch.long)
            if s_idx == -1:
                # Before first snapshot is recorded, fall back gracefully to `reg_model`
                assert reg_out.top_indices is not None
                assert reg_out.top_valid_mask is not None
                assert reg_out.stage2_logits is not None
                c_sub, lp_sub = self._sample_from_stage2_logits(
                    reg_out.top_indices.index_select(0, r_idx),
                    reg_out.top_valid_mask.index_select(0, r_idx),
                    reg_out.stage2_logits.index_select(0, r_idx),
                    legal_mask.index_select(0, r_idx),
                    temperature=1.0,
                )
            else:
                snap_model = self._get_snapshot_model(s_idx)
                sub_batch = _slice_batch_indices(fwd_batch, rows, self.device)
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=amp_dtype, enabled=use_amp
                ):
                    snap_out = snap_model.forward(
                        sub_batch,
                        compute_ntp=False,
                        compute_belief=False,
                        compute_value=False,
                        compute_policy=True,
                        top_k=top_k,
                    )
                assert snap_out.top_indices is not None
                assert snap_out.top_valid_mask is not None
                assert snap_out.stage2_logits is not None
                c_sub, lp_sub = self._sample_from_stage2_logits(
                    snap_out.top_indices,
                    snap_out.top_valid_mask,
                    snap_out.stage2_logits,
                    sub_batch["legal_mask"],
                    temperature=1.0,
                )
            chosen_actions.index_copy_(0, r_idx, c_sub)
            behavior_log_probs.index_copy_(0, r_idx, lp_sub)

        # 4. ROLE_TEACHER rows (strictly external routing; `rule_names_by_idx` NEVER enters
        #    UniCardLM, FastLeafHead, or TransitionRecord). Zero overhead when teacher_rows is empty.
        is_expert_demo_mask = torch.zeros((b,), device=self.device, dtype=torch.bool)
        teacher_rows = [i for i, r in enumerate(slot_roles) if r == ROLE_TEACHER]
        if teacher_rows and self.teacher_registry is not None:
            has_required_views = all(k in batch for k in _TEACHER_VIEW_KEYS)
            if has_required_views:
                rule_idxs_cpu: Optional[list[int]] = None
                if "rule_indices" in batch:
                    ri_t = batch["rule_indices"]
                    idx_ri = torch.tensor(teacher_rows, dtype=torch.long, device=ri_t.device)
                    if ri_t.dtype == torch.uint16:
                        ri_sub = (
                            ri_t.view(torch.int16)
                            .index_select(0, idx_ri)
                            .detach()
                            .cpu()
                            .to(torch.long)
                            & 0xFFFF
                        )
                    else:
                        ri_sub = ri_t.index_select(0, idx_ri).detach().cpu().to(torch.long)
                    rule_idxs_cpu = ri_sub.tolist()

                teacher_views = _slice_teacher_cpu_views(batch, teacher_rows)
                max_a_cap = int(legal_mask.shape[1])
                for local_i, row_idx in enumerate(teacher_rows):
                    rname = ""
                    if rule_idxs_cpu is not None and rule_names_by_idx is not None:
                        r_id = int(rule_idxs_cpu[local_i])
                        if 0 <= r_id < len(rule_names_by_idx):
                            rname = str(rule_names_by_idx[r_id])
                    # CRITICAL: Only invoke external teachers on rules with a dedicated strong
                    # teacher! Never feed procedural Fuzzer rules or unrelated canonical games
                    # (gomoku/uno/blackjack/etc.) to a mismatched climbing heuristic; fall back
                    # cleanly to `ROLE_MAIN` self-play so Fuzzer & unrelated games stay uncorrupted.
                    if not self.teacher_registry.has_dedicated_teacher(rname):
                        is_learner_mask[row_idx] = True
                        slot_roles[row_idx] = ROLE_MAIN
                        continue
                    try:
                        teacher = self.teacher_registry.get_teacher_for_rule(
                            rname, allow_fallback=False
                        )
                        if teacher is None:
                            is_learner_mask[row_idx] = True
                            slot_roles[row_idx] = ROLE_MAIN
                            continue
                        act_id = int(
                            teacher.select_action(teacher_views, local_i, rule_name=rname)
                        )
                        if (
                            0 <= act_id < max_a_cap
                            and int(legal_mask[row_idx, act_id].item()) > 0
                        ):
                            chosen_actions[row_idx] = act_id
                            behavior_log_probs[row_idx] = -0.1
                            # Only enable online BC supervision from teachers proven stronger than
                            # the baseline (neural DouZero/DanLM & MahjongShanten/ClimbingTrick on
                            # their matched rules); keep `holdem_equity_expert` as sparring-only.
                            if teacher.name != "holdem_equity_expert":
                                is_expert_demo_mask[row_idx] = True
                    except Exception:
                        # Graceful fallback: preserve main_model's guaranteed-legal sampled action
                        is_learner_mask[row_idx] = True
                        slot_roles[row_idx] = ROLE_MAIN

        # Count effective per-role steps AFTER dedicated-teacher fallback adjustments
        for eff_role in slot_roles:
            self.role_step_counts[eff_role] = self.role_step_counts.get(eff_role, 0) + 1

        # Evaluate exact main policy & reg policy log-probs on the chosen actions
        policy_log_probs = self._gather_action_log_prob(main_out, chosen_actions, num_legal)
        reg_log_probs = self._gather_action_log_prob(reg_out, chosen_actions, num_legal)

        if was_training:
            raw_main.train()

        return {
            "chosen_actions": chosen_actions,
            "behavior_log_probs": behavior_log_probs,
            "policy_log_probs": policy_log_probs,
            "reg_log_probs": reg_log_probs,
            "seat_expected_values_rel": main_out.seat_utilities.float(),
            "is_learner_mask": is_learner_mask,
            "is_expert_demo_mask": is_expert_demo_mask,
            "slot_roles": slot_roles,
        }

    def state_dict(self) -> dict[str, Any]:
        """Serializes league metadata and CPU snapshot pool for unified checkpoints."""
        return {
            "reg_sync_count": int(self.reg_sync_count),
            "snapshot_count": int(self.snapshot_count),
            "role_step_counts": dict(self.role_step_counts),
            "snapshots": [
                {"step": int(s["step"]), "state_dict": s["state_dict"]}
                for s in self.snapshots
            ],
            "rng_state": self._rng.getstate(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restores league metadata and CPU snapshot pool from checkpoint `league_state`."""
        self.reg_sync_count = int(state.get("reg_sync_count", 0))
        self.snapshot_count = int(state.get("snapshot_count", 0))
        self.role_step_counts = {
            r: int(state.get("role_step_counts", {}).get(r, 0)) for r in ALL_ROLES
        }
        self.snapshots.clear()
        for item in state.get("snapshots", []):
            self.snapshots.append(
                {"step": int(item["step"]), "state_dict": item["state_dict"]}
            )
        self._loaded_snapshot_idx = -1
        if "rng_state" in state and state["rng_state"] is not None:
            try:
                self._rng.setstate(state["rng_state"])
            except Exception:
                pass


__all__ = [
    "ROLE_MAIN",
    "ROLE_PAST",
    "ROLE_RISK",
    "ROLE_RANDOM",
    "ROLE_TEACHER",
    "ALL_ROLES",
    "OpponentLeague",
]
