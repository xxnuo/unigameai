"""Four-term joint loss functions (`docs/02` §4.1) + Regularized Nash Dynamics (R-NaD) + V-trace + NeuRD.

Implements:
  1. `compute_history_ntp_loss` & `compute_terminal_event_ntp_loss` (Head 1: NTP + lossless terminal move)
  2. `compute_belief_loss` (Head 2: log-domain Sinkhorn multi-copy NLL & KL + marginal errors)
  3. `project_scalar_to_twohot`, `compute_twohot_value_loss`, `compute_scalar_twohot_value_loss` (Head 3)
  4. `compute_rnad_reward_transform`, `compute_vtrace_targets_and_advantages`, `compute_rnad_step_losses`
     (R-NaD regularized reward transform, clipped V-trace, NeuRD policy gradient strictly masked to
     `is_learner_mask`, legal entropy regularization, Stage-1 auxiliary alignment, Stage-2 Q regression,
     and 51-bucket distributional value loss)
  5. `compute_fast_leaf_distill_loss` (KL distillation from backbone `SELF` 51-bucket head to `FastLeafHead`)

All numerically sensitive log/softmax/V-trace/Two-Hot calculations execute in FP32 so BF16/FP16 AMP
runs remain completely free of NaN/Inf even on zero-mask edge cases.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import (
    MAX_SEATS,
    NUM_VALUE_BUCKETS,
    SYMLOG_51_CENTERS,
    safe_to_float,
    safe_to_long,
)
from model.fast_leaf import FastLeafHead
from model.unicard_lm import UniCardLM, UniCardLMOutput

TERM_NONE: int = 0


def compute_history_ntp_loss(
    ntp_logits: torch.Tensor,
    obs_tokens: torch.Tensor,
    ntp_starts: torch.Tensor,
    ntp_ends: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Masked causal Next-Token Prediction loss strictly inside `[ntp_starts, ntp_ends)`.

    Handles CPU `uint16` `obs_tokens` / bounds safely via `safe_to_long` and returns a zero-gradient
    graph-connected tensor when no valid history tokens exist in the batch.
    """
    device = ntp_logits.device
    b, s, v = ntp_logits.shape
    if s < 2:
        return ntp_logits.sum() * 0.0, {"ntp_history_tokens": 0.0, "ntp_history_loss": 0.0}

    toks = safe_to_long(obs_tokens).to(device)
    if toks.shape[1] > s:
        toks = toks[:, :s]
    elif toks.shape[1] < s:
        ntp_logits = ntp_logits[:, : toks.shape[1], :]
        s = toks.shape[1]
        if s < 2:
            return ntp_logits.sum() * 0.0, {"ntp_history_tokens": 0.0, "ntp_history_loss": 0.0}

    starts = safe_to_long(ntp_starts).to(device).reshape(b, 1).clamp(min=1)
    ends = safe_to_long(ntp_ends).to(device).reshape(b, 1).clamp(max=s)

    target_pos = torch.arange(1, s, device=device, dtype=torch.long).unsqueeze(0)  # [1, S-1]
    mask = (target_pos >= starts) & (target_pos < ends)  # [B, S-1]
    count = int(mask.sum().item())
    if count == 0:
        return ntp_logits.sum() * 0.0, {"ntp_history_tokens": 0.0, "ntp_history_loss": 0.0}

    pred = ntp_logits[:, :-1, :][mask].float()
    tgt = toks[:, 1:][mask].clamp(0, v - 1)
    loss = F.cross_entropy(pred, tgt)
    return loss, {
        "ntp_history_tokens": float(count),
        "ntp_history_loss": float(loss.detach().item()),
    }


def compute_terminal_event_ntp_loss(
    model: UniCardLM,
    z_root: torch.Tensor,
    last_event_tokens: torch.Tensor,
    last_event_lens: torch.Tensor,
    terminal_flags: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Autoregressive NTP loss over lossless terminal winning-move `last_event_tokens`.

    Supervises both:
      - First terminal event token predicted from `z_root` (handles `last_event_lens == 1`), and
      - Autoregressive continuation tokens `1..len-1` via `model.forward_backbone` when `len >= 2`.
    """
    device = z_root.device
    raw_model: UniCardLM = model.module if hasattr(model, "module") else model

    tflags = safe_to_long(terminal_flags).to(device).reshape(-1)
    ev_lens_all = safe_to_long(last_event_lens).to(device).reshape(-1)
    term_mask = (tflags != TERM_NONE) & (ev_lens_all >= 1)
    n_term = int(term_mask.sum().item())
    if n_term == 0:
        return z_root.sum() * 0.0, {"ntp_terminal_tokens": 0.0, "ntp_terminal_loss": 0.0}

    ev_lens = ev_lens_all[term_mask]
    max_ev = max(1, int(ev_lens.max().item()))
    # Safe uint16 -> long BEFORE boolean indexing on CPU
    ev_toks_all = safe_to_long(last_event_tokens).to(device)
    ev_toks = ev_toks_all[term_mask, :max_ev].clamp(0, raw_model.config.vocab_size - 1)

    total_ce_sum = z_root.sum() * 0.0
    total_tokens = 0

    # Token 0 predicted from z_root (valid for every terminal event with len >= 1)
    first_logits = raw_model.compute_ntp_logits(z_root[term_mask]).float()  # [N_t, V]
    total_ce_sum = total_ce_sum + F.cross_entropy(first_logits, ev_toks[:, 0], reduction="sum")
    total_tokens += n_term

    # Tokens 1..len-1 predicted autoregressively through backbone
    if max_ev >= 2:
        ev_hidden, _ = raw_model.forward_backbone(ev_toks, obs_lens=ev_lens)
        ev_logits = raw_model.compute_ntp_logits(ev_hidden[:, :-1, :]).float()
        tgt_pos = torch.arange(1, max_ev, device=device, dtype=torch.long).unsqueeze(0)
        valid = tgt_pos < ev_lens.unsqueeze(1)
        n_cont = int(valid.sum().item())
        if n_cont > 0:
            total_ce_sum = total_ce_sum + F.cross_entropy(
                ev_logits[valid], ev_toks[:, 1:][valid], reduction="sum"
            )
            total_tokens += n_cont

    loss = total_ce_sum / float(max(1, total_tokens))
    return loss, {
        "ntp_terminal_tokens": float(total_tokens),
        "ntp_terminal_loss": float(loss.detach().item()),
    }


def compute_belief_loss(
    belief_probs: torch.Tensor,
    belief_log_probs: torch.Tensor,
    belief_targets: torch.Tensor,
    hidden_capacities: torch.Tensor,
    unseen_counts: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Log-domain multi-copy cross-entropy & KL divergence for Pointer Belief + Sinkhorn.

    Automatically masks empty hidden containers (`hidden_capacities == 0`) and exhausted card types
    (`unseen_counts == 0`). Guaranteed zero NaN on empty-belief batches.
    """
    device = belief_log_probs.device
    y = safe_to_float(belief_targets, torch.float32).to(device)  # [B, 13, 128]
    r = safe_to_float(hidden_capacities, torch.float32).to(device)  # [B, 13]
    c = safe_to_float(unseen_counts, torch.float32).to(device)  # [B, 128]
    p = belief_probs.float()
    log_p = belief_log_probs.float()

    with torch.no_grad():
        max_row_err = float((p.sum(dim=2) - r).abs().max().item()) if p.numel() > 0 else 0.0
        max_col_err = float((p.sum(dim=1) - c).abs().max().item()) if p.numel() > 0 else 0.0

    valid_cells = (r > 0.0).unsqueeze(2) & (c > 0.0).unsqueeze(1)
    active_y = (y > 0.0) & valid_cells
    total_y = float(y[active_y].sum().item()) if bool(active_y.any().item()) else 0.0
    if total_y <= 0.0:
        return belief_log_probs.sum() * 0.0, {
            "belief_nll": 0.0,
            "belief_kl": 0.0,
            "belief_total_cards": 0.0,
            "belief_max_row_err": max_row_err,
            "belief_max_col_err": max_col_err,
        }

    # Conditional assignment distribution per card copy: q(container m | card c) = P[m, c] / unseen[c]
    log_c = torch.log(c.clamp(min=1.0)).unsqueeze(1)  # [B, 1, 128]
    log_q = (log_p - log_c).clamp(min=-30.0, max=0.0)
    y_act = y[active_y]
    nll = -(y_act * log_q[active_y]).sum() / total_y

    with torch.no_grad():
        c_exp = c.unsqueeze(1).expand_as(y)[active_y].clamp(min=1.0)
        true_cond = (y_act / c_exp).clamp(min=1e-12, max=1.0)
        entropy_y = -(y_act * torch.log(true_cond)).sum() / total_y
        kl = float(max(0.0, float(nll.detach().item()) - float(entropy_y.item())))

    return nll, {
        "belief_nll": float(nll.detach().item()),
        "belief_kl": kl,
        "belief_total_cards": total_y,
        "belief_max_row_err": max_row_err,
        "belief_max_col_err": max_col_err,
    }


def project_scalar_to_twohot(
    scalar_targets: torch.Tensor,
    unit_stakes: float | torch.Tensor = 1.0,
    symlog_centers: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Projects arbitrary scalar payoffs onto the 51-bucket `SYMLOG_51_CENTERS` Two-Hot basis.

    Satisfies `(1 - hi_weight) * C[lo] + hi_weight * C[hi] == clamp(scalar / unit_stakes, -16384, 16384)`.
    """
    device = scalar_targets.device
    targets_f = scalar_targets.to(dtype=torch.float32)

    if symlog_centers is None:
        centers = torch.tensor(SYMLOG_51_CENTERS, device=device, dtype=torch.float32)
    else:
        centers = symlog_centers.to(device=device, dtype=torch.float32)
    num_b = centers.numel()

    if isinstance(unit_stakes, torch.Tensor):
        stakes = safe_to_float(unit_stakes, torch.float32).to(device).clamp(min=1e-6)
        while stakes.ndim < targets_f.ndim:
            stakes = stakes.unsqueeze(-1)
    else:
        stakes = max(float(unit_stakes), 1e-6)

    norm_x = (targets_f / stakes).clamp(min=float(centers[0].item()), max=float(centers[-1].item()))
    flat_x = norm_x.reshape(-1).contiguous()

    hi = torch.searchsorted(centers, flat_x, right=False).clamp(0, num_b - 1)
    lo = (hi - 1).clamp(min=0)
    # Exact center hits set lo == hi with hi_weight = 0
    exact_hit = centers[hi] == flat_x
    lo = torch.where(exact_hit, hi, lo)

    c_lo = centers[lo]
    c_hi = centers[hi]
    denom = (c_hi - c_lo).clamp(min=1e-12)
    hi_w = torch.where(hi > lo, (flat_x - c_lo) / denom, torch.zeros_like(flat_x)).clamp(0.0, 1.0)

    out_shape = targets_f.shape
    return lo.view(out_shape), hi.view(out_shape), hi_w.view(out_shape)


def compute_twohot_value_loss(
    value_logits: torch.Tensor,
    seat_mask: Optional[torch.Tensor],
    target_lo: torch.Tensor,
    target_hi: torch.Tensor,
    target_hi_weight: torch.Tensor,
) -> torch.Tensor:
    """Two-Hot distributional cross-entropy on `[B, S, 51]` or `[B, 51]`.

    `seat_mask` may be:
      - `None` (all entries active),
      - a boolean/numeric mask matching `value_logits.shape[:-1]`, or
      - a 1-D integer tensor `rule_num_seats [B]` when `value_logits` is 3-D `[B, S, 51]`.
    """
    device = value_logits.device
    log_probs = F.log_softmax(value_logits.float(), dim=-1)
    num_b = log_probs.shape[-1]

    lo = safe_to_long(target_lo).to(device).clamp(0, num_b - 1)
    hi = safe_to_long(target_hi).to(device).clamp(0, num_b - 1)
    hi_w = safe_to_float(target_hi_weight, torch.float32).to(device).clamp(0.0, 1.0)

    lo_lp = log_probs.gather(-1, lo.unsqueeze(-1)).squeeze(-1)
    hi_lp = log_probs.gather(-1, hi.unsqueeze(-1)).squeeze(-1)
    ce = -((1.0 - hi_w) * lo_lp + hi_w * hi_lp)

    if seat_mask is None:
        if ce.numel() == 0:
            return value_logits.sum() * 0.0
        return ce.mean()

    if value_logits.ndim == 3 and seat_mask.ndim == 1 and seat_mask.dtype != torch.bool:
        s = value_logits.shape[1]
        rns = safe_to_long(seat_mask).to(device).reshape(-1, 1)
        seat_idx = torch.arange(s, device=device, dtype=torch.long).unsqueeze(0)
        mask = seat_idx < rns.clamp(min=0, max=s)
    else:
        mask = seat_mask.to(device=device, dtype=torch.bool)

    if not bool(mask.any().item()):
        return value_logits.sum() * 0.0
    return ce[mask].mean()


def compute_scalar_twohot_value_loss(
    value_logits_self: torch.Tensor,
    scalar_targets: torch.Tensor,
    unit_stakes: float | torch.Tensor = 1.0,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Projects scalar returns onto 51-bucket Two-Hot targets and computes cross-entropy."""
    lo, hi, hi_w = project_scalar_to_twohot(scalar_targets, unit_stakes=unit_stakes)
    return compute_twohot_value_loss(value_logits_self, mask, lo, hi, hi_w)


def compute_rnad_reward_transform(
    rewards: torch.Tensor,
    log_pi: torch.Tensor,
    log_pi_reg: torch.Tensor,
    eta: float = 0.2,
) -> torch.Tensor:
    """R-NaD reward transformation (Perolat et al., Science 2022):
        `r_tilde_t = r_t - eta * (log pi_theta(a_t | s_t) - log pi_reg(a_t | s_t))`
    """
    r_f = rewards.float()
    kl_term = (log_pi.float() - log_pi_reg.float()).clamp(-20.0, 20.0)
    return r_f - float(eta) * kl_term


def compute_vtrace_targets_and_advantages(
    rewards_tilde: torch.Tensor,
    values: torch.Tensor,
    bootstrap_value: float | torch.Tensor,
    log_pi: torch.Tensor,
    log_mu: torch.Tensor,
    *,
    gamma: float = 1.0,
    rho_bar: float = 1.0,
    c_bar: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes clipped V-trace return targets and advantages along a single-seat trajectory `[T]`.

    Implements:
      - `rho_t = min(rho_bar, exp(log_pi_t - log_mu_t))`
      - `c_t   = min(c_bar,   exp(log_pi_t - log_mu_t))`
      - `delta_t = rho_t * (r_tilde_t + gamma * V_{t+1} - V_t)`
      - `v_t = V_t + delta_t + gamma * c_t * (v_{t+1} - V_{t+1})`
      - `A_t = r_tilde_t + gamma * v_{t+1} - V_t`
    """
    t_len = rewards_tilde.shape[0]
    device = rewards_tilde.device
    if t_len == 0:
        empty = torch.empty((0,), device=device, dtype=torch.float32)
        return empty, empty, empty

    r_f = rewards_tilde.float()
    v_f = values.float()
    log_ratio = (log_pi.float() - log_mu.float()).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    rhos = torch.clamp(ratio, max=float(rho_bar))
    cs = torch.clamp(ratio, max=float(c_bar))

    if isinstance(bootstrap_value, torch.Tensor):
        v_boot = bootstrap_value.to(device=device, dtype=torch.float32).reshape(())
    else:
        v_boot = torch.tensor(float(bootstrap_value), device=device, dtype=torch.float32)

    v_targets = torch.zeros((t_len,), device=device, dtype=torch.float32)
    advantages = torch.zeros((t_len,), device=device, dtype=torch.float32)

    v_next_target = v_boot
    v_next_est = v_boot
    g = float(gamma)
    for t in range(t_len - 1, -1, -1):
        delta = rhos[t] * (r_f[t] + g * v_next_est - v_f[t])
        v_t = v_f[t] + delta + g * cs[t] * (v_next_target - v_next_est)
        adv_t = r_f[t] + g * v_next_target - v_f[t]
        v_targets[t] = v_t
        advantages[t] = adv_t
        v_next_target = v_t
        v_next_est = v_f[t]

    return v_targets, advantages, rhos


def compute_rnad_step_losses(
    outputs: UniCardLMOutput,
    *,
    chosen_actions: torch.Tensor,
    behavior_log_probs: torch.Tensor,
    reg_action_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    value_targets_rel: torch.Tensor,
    rule_num_seats: torch.Tensor,
    unit_stakes: torch.Tensor,
    is_learner_mask: torch.Tensor,
    vm_target_lo: Optional[torch.Tensor] = None,
    vm_target_hi: Optional[torch.Tensor] = None,
    vm_target_hi_weight: Optional[torch.Tensor] = None,
    has_vm_twohot: Optional[torch.Tensor] = None,
    is_expert_demo_mask: Optional[torch.Tensor] = None,
    eta: float = 0.2,
    vtrace_rho_bar: float = 1.0,
    neurd_clip: float = 2.0,
    entropy_coef: float = 0.01,
    stage1_aux_coef: float = 0.2,
    expert_bc_coef: float = 0.5,
    expert_bc_label_smoothing: float = 0.03,
    value_loss_coef: float = 1.0,
    policy_loss_coef: float = 1.0,
    q_value_loss_coef: float = 0.25,
    vm_terminal_value_mix: float = 0.5,
) -> dict[str, Any]:
    """Computes full R-NaD policy + NeuRD + Stage-1 aux + Stage-2 Q + 51-bucket value losses.

    Key invariants:
      - Policy gradients (NeuRD + entropy + Stage-1 aux) are computed **strictly** where
        `is_learner_mask == True`, preventing league opponent actions and teammate free-riding
        noise from corrupting the learner policy.
      - Distributional 51-bucket value loss supervises all valid relative seats (`< rule_num_seats`),
        blending R-NaD backfilled per-seat targets with exact VM terminal Two-Hot targets when
        available.
    """
    if outputs.value_logits is None or outputs.stage2_logits is None or outputs.top_indices is None:
        raise ValueError("compute_rnad_step_losses requires policy and value outputs from UniCardLM")

    device = outputs.value_logits.device
    b = outputs.value_logits.shape[0]
    zero_val = outputs.value_logits.sum() * 0.0
    zero_pol = outputs.stage2_logits.sum() * 0.0

    # --- 1. Per-seat 51-bucket distributional value loss ---
    rns = safe_to_long(rule_num_seats).to(device).reshape(b)
    stakes = safe_to_float(unit_stakes, torch.float32).to(device).reshape(b).clamp(min=1e-6)
    v_tgt = value_targets_rel.to(device=device, dtype=torch.float32)

    rnad_lo, rnad_hi, rnad_w = project_scalar_to_twohot(v_tgt, unit_stakes=stakes)
    loss_val_rnad = compute_twohot_value_loss(
        outputs.value_logits, rns, rnad_lo, rnad_hi, rnad_w
    )

    if (
        vm_target_lo is not None
        and vm_target_hi is not None
        and vm_target_hi_weight is not None
        and has_vm_twohot is not None
        and float(vm_terminal_value_mix) > 0.0
    ):
        has_vm = has_vm_twohot.to(device=device, dtype=torch.bool).reshape(b)
        if bool(has_vm.any().item()):
            seat_idx = torch.arange(MAX_SEATS, device=device, dtype=torch.long).unsqueeze(0)
            vm_seat_mask = (seat_idx < rns.unsqueeze(1)) & has_vm.unsqueeze(1)
            loss_val_vm = compute_twohot_value_loss(
                outputs.value_logits,
                vm_seat_mask,
                vm_target_lo,
                vm_target_hi,
                vm_target_hi_weight,
            )
            mix = float(vm_terminal_value_mix)
            loss_value = (1.0 - mix) * loss_val_rnad + mix * loss_val_vm
        else:
            loss_value = loss_val_rnad
    else:
        loss_value = loss_val_rnad

    # --- 2. R-NaD + NeuRD policy loss (STRICTLY masked to `is_learner_mask == True`) ---
    learner_mask = is_learner_mask.to(device=device, dtype=torch.bool).reshape(b)
    acts = safe_to_long(chosen_actions).to(device).reshape(b)
    mu_lp = behavior_log_probs.to(device=device, dtype=torch.float32).reshape(b)
    reg_lp = reg_action_log_probs.to(device=device, dtype=torch.float32).reshape(b)
    adv_in = advantages.to(device=device, dtype=torch.float32).reshape(b)

    top_idx = outputs.top_indices  # [B, K]
    top_valid = (
        outputs.top_valid_mask.to(device=device, dtype=torch.bool)
        if outputs.top_valid_mask is not None
        else torch.ones_like(top_idx, dtype=torch.bool)
    )
    s2_logits = outputs.stage2_logits.float()  # [B, K]
    s2_log_probs = F.log_softmax(
        torch.where(top_valid, s2_logits, torch.full_like(s2_logits, -1e9)), dim=-1
    )
    s2_probs = torch.where(top_valid, s2_log_probs.exp(), torch.zeros_like(s2_log_probs))
    s2_probs = s2_probs / s2_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    # Locate chosen action inside Stage-2 Top-K candidates
    match = (top_idx == acts.unsqueeze(1)) & top_valid  # [B, K]
    in_topk = match.any(dim=1)
    active_pol = learner_mask & in_topk

    n_learner = int(learner_mask.sum().item())
    n_active_pol = int(active_pol.sum().item())

    loss_policy = zero_pol
    loss_stage1_aux = zero_pol
    loss_q_head = zero_pol
    mean_entropy = 0.0
    mean_kl_reg = 0.0
    mean_rho = 1.0

    if n_active_pol > 0:
        local_pos = match.to(torch.long).argmax(dim=1)  # [B]
        pi_logp = s2_log_probs.gather(1, local_pos.unsqueeze(1)).squeeze(1)  # [B]

        # Clipped V-trace importance weight rho_t = min(rho_bar, pi(a|s) / mu(a|s))
        with torch.no_grad():
            log_ratio = (pi_logp.detach() - mu_lp).clamp(-10.0, 10.0)
            rho = torch.clamp(torch.exp(log_ratio), max=float(vtrace_rho_bar))

            # `adv_in` already incorporates the per-seat R-NaD reward transform from trajectory backfill.
            # Apply scale-invariant `symlog` compression across heterogeneous 1..4000 payoff games,
            # then zero-mean / unit-std normalize across active learner steps so multiplayer N>=3
            # skewed payoff distributions never create a systematic negative-bias collapse when clipped.
            norm_adv = adv_in / stakes.clamp(min=1.0)
            sym_adv = torch.sign(norm_adv) * torch.log1p(norm_adv.abs())
            if n_active_pol > 1:
                act_sym = sym_adv[active_pol]
                adv_mean = act_sym.mean()
                adv_std = act_sym.std(unbiased=False).clamp(min=1e-4)
                std_adv = (sym_adv - adv_mean) / adv_std
            else:
                std_adv = sym_adv
            clipped_adv = std_adv.clamp(-float(neurd_clip), float(neurd_clip))

            # Bounded non-negative quadratic log-ratio divergence `0.5 * (log pi - log pi_reg)^2 >= 0`
            # (second-order exact Taylor approximation of KL(pi || pi_reg) without exp(+10) outliers)
            log_diff_det = (pi_logp.detach() - reg_lp).clamp(-10.0, 10.0)
            kl_quad = 0.5 * log_diff_det.pow(2)

            mean_rho = float(rho[active_pol].mean().item())
            mean_kl_reg = float(kl_quad[active_pol].mean().item())

        # Strictly non-negative, bounded-gradient Huber/Smooth-L1 tether toward `reg_model`
        kl_tether = F.smooth_l1_loss(
            pi_logp[active_pol], reg_lp[active_pol].detach(), beta=1.0
        )
        loss_kl_reg = 0.1 * float(eta) * kl_tether

        # NeuRD-style zero-mean thresholded logit update + exact log-policy gradient:
        # Center valid Stage-2 logits per state so updates are shift-invariant, and apply
        # clipped advantage weighted by rho_t on the chosen legal action.
        valid_f = top_valid.float()
        n_valid = valid_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        valid_mean_logit = (
            torch.where(top_valid, s2_logits, torch.zeros_like(s2_logits)).sum(dim=-1, keepdim=True)
            / n_valid
        )
        centered_logits = torch.where(
            top_valid, s2_logits - valid_mean_logit, torch.zeros_like(s2_logits)
        )
        chosen_centered_logit = centered_logits.gather(1, local_pos.unsqueeze(1)).squeeze(1)

        # NeuRD threshold gate: prevent pushing an already-saturated logit further past ±beta
        beta_thresh = 2.0 * float(neurd_clip)
        with torch.no_grad():
            allow_step = ~(
                ((chosen_centered_logit.detach() > beta_thresh) & (clipped_adv > 0.0))
                | ((chosen_centered_logit.detach() < -beta_thresh) & (clipped_adv < 0.0))
            )
            eff_weight = rho * clipped_adv * allow_step.float()

        # Blend exact log_prob PG and NeuRD logit surrogate so Stage-2 softmax & Stage-1 logits stay sharp
        pg_per_sample = -eff_weight * pi_logp
        loss_pg = pg_per_sample[active_pol].mean()

        # Entropy bonus over legal Top-K actions
        safe_lp = torch.where(top_valid, s2_log_probs, torch.zeros_like(s2_log_probs))
        ent_per_sample = -(s2_probs * safe_lp).sum(dim=-1)
        mean_entropy = float(ent_per_sample[active_pol].mean().item())
        loss_ent = -float(entropy_coef) * ent_per_sample[active_pol].mean()

        # Stage-2 Q-value regression (trains `policy_s2_q_head` for ArgmaxVal*)
        if outputs.stage2_q_values is not None and float(q_value_loss_coef) > 0.0:
            q_pred = outputs.stage2_q_values.float().gather(1, local_pos.unsqueeze(1)).squeeze(1)
            q_tgt = torch.sign(v_tgt[:, 0] / stakes) * torch.log1p(
                (v_tgt[:, 0] / stakes).abs()
            )
            loss_q_head = F.smooth_l1_loss(q_pred[active_pol], q_tgt[active_pol].detach())

        # Stage-1 auxiliary alignment: align coarse Stage-1 distribution with refined Stage-2 probs
        if outputs.stage1_logits is not None and float(stage1_aux_coef) > 0.0:
            s1_l = outputs.stage1_logits.float()  # [B, A]
            s1_log_probs = F.log_softmax(s1_l, dim=-1)
            # Gather Stage-1 log-probs at Top-K indices and minimize cross-entropy against detached Stage-2 probs
            s1_top_lp = s1_log_probs.gather(1, top_idx)
            safe_s1_lp = torch.where(top_valid, s1_top_lp, torch.zeros_like(s1_top_lp))
            s1_ce = -(s2_probs.detach() * safe_s1_lp).sum(dim=-1)
            loss_stage1_aux = s1_ce[active_pol].mean()

        loss_policy = (
            loss_pg
            + loss_ent
            + loss_kl_reg
            + float(stage1_aux_coef) * loss_stage1_aux
            + float(q_value_loss_coef) * loss_q_head
        )
    elif n_learner > 0 and outputs.stage1_logits is not None:
        # Fallback when chosen_action fell outside current Top-K: pull Stage-1 toward chosen action
        s1_l = outputs.stage1_logits.float()
        a_cap = s1_l.shape[1]
        in_range = learner_mask & (acts >= 0) & (acts < a_cap)
        if bool(in_range.any().item()):
            s1_lp = F.log_softmax(s1_l[in_range], dim=-1)
            loss_stage1_aux = -s1_lp.gather(1, acts[in_range].unsqueeze(1)).mean()
            loss_policy = float(stage1_aux_coef) * loss_stage1_aux

    # --- 3. AlphaStar-style Supervised Expert Behavior Cloning (`is_expert_demo_mask`) ---
    # Strictly separated from R-NaD PG / KL tether: losing-side experts in expert-vs-expert demos
    # still play master-level moves, so we NEVER apply negative RL advantage or fake reg_lp KL to
    # them. Instead, full-action Stage-1 CE pulls out-of-Top-K expert moves directly into Top-K,
    # and Stage-2 CE sharpens exact selection among Top-K candidates.
    loss_bc = zero_pol
    n_expert = 0
    if is_expert_demo_mask is not None and float(expert_bc_coef) > 0.0:
        expert_mask = (
            is_expert_demo_mask.to(device=device, dtype=torch.bool).reshape(b) & (~learner_mask)
        )
        n_expert = int(expert_mask.sum().item())
        if n_expert > 0:
            eps = float(expert_bc_label_smoothing)
            bc_terms: list[torch.Tensor] = []

            if outputs.stage1_logits is not None:
                s1_l = outputs.stage1_logits.float()  # [B, A]
                a_cap = s1_l.shape[1]
                exp_s1 = expert_mask & (acts >= 0) & (acts < a_cap)
                if bool(exp_s1.any().item()):
                    s1_sub = s1_l[exp_s1]
                    acts_sub = acts[exp_s1]
                    legal_s1 = s1_sub > -1e3
                    # Ensure target action itself is never masked out
                    legal_s1 = legal_s1.scatter(1, acts_sub.unsqueeze(1), True)
                    s1_safe = torch.where(legal_s1, s1_sub, torch.full_like(s1_sub, -1e9))
                    s1_logp = F.log_softmax(s1_safe, dim=-1)
                    nll_s1 = -s1_logp.gather(1, acts_sub.unsqueeze(1)).squeeze(1)
                    if eps > 0.0:
                        n_leg = legal_s1.float().sum(dim=-1).clamp(min=1.0)
                        smooth_s1 = -(
                            torch.where(legal_s1, s1_logp, torch.zeros_like(s1_logp)).sum(dim=-1)
                            / n_leg
                        )
                        bc_terms.append(((1.0 - eps) * nll_s1 + eps * smooth_s1).mean())
                    else:
                        bc_terms.append(nll_s1.mean())

            exp_s2 = expert_mask & in_topk
            if bool(exp_s2.any().item()):
                s2_lp_sub = s2_log_probs[exp_s2]
                s2_val_sub = top_valid[exp_s2]
                s2_pos_sub = match[exp_s2].to(torch.long).argmax(dim=1)
                nll_s2 = -s2_lp_sub.gather(1, s2_pos_sub.unsqueeze(1)).squeeze(1)
                if eps > 0.0:
                    n_val = s2_val_sub.float().sum(dim=-1).clamp(min=1.0)
                    smooth_s2 = -(
                        torch.where(s2_val_sub, s2_lp_sub, torch.zeros_like(s2_lp_sub)).sum(dim=-1)
                        / n_val
                    )
                    bc_terms.append(((1.0 - eps) * nll_s2 + eps * smooth_s2).mean())
                else:
                    bc_terms.append(nll_s2.mean())

                # Also supervise Stage-2 Q head on expert moves so ArgmaxVal* & IS-MCTS stay aligned
                if outputs.stage2_q_values is not None and float(q_value_loss_coef) > 0.0:
                    q_exp_pred = (
                        outputs.stage2_q_values.float()[exp_s2]
                        .gather(1, s2_pos_sub.unsqueeze(1))
                        .squeeze(1)
                    )
                    q_exp_tgt = torch.sign(v_tgt[exp_s2, 0] / stakes[exp_s2]) * torch.log1p(
                        (v_tgt[exp_s2, 0] / stakes[exp_s2]).abs()
                    )
                    loss_q_exp = F.smooth_l1_loss(q_exp_pred, q_exp_tgt.detach())
                    loss_q_head = (
                        loss_q_exp if n_active_pol == 0 else 0.5 * (loss_q_head + loss_q_exp)
                    )
                    loss_policy = loss_policy + float(q_value_loss_coef) * loss_q_exp

            if bc_terms:
                loss_bc = sum(bc_terms) / float(len(bc_terms))
                loss_policy = loss_policy + float(expert_bc_coef) * loss_bc

    loss_rnad = float(policy_loss_coef) * loss_policy + float(value_loss_coef) * loss_value

    return {
        "loss_rnad": loss_rnad,
        "loss_policy": loss_policy,
        "loss_bc": loss_bc,
        "loss_value": loss_value,
        "loss_stage1_aux": loss_stage1_aux,
        "loss_q_head": loss_q_head,
        "entropy": mean_entropy,
        "kl_to_reg": mean_kl_reg,
        "mean_rho": mean_rho,
        "learner_fraction": float(n_learner) / float(max(1, b)),
        "expert_fraction": float(n_expert) / float(max(1, b)),
        "active_learner_steps": float(n_active_pol),
    }


def compute_fast_leaf_distill_loss(
    fast_leaf: FastLeafHead | nn.Module,
    z_root: Optional[torch.Tensor],
    leaf_features: torch.Tensor,
    teacher_self_value_logits: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """KL distillation from backbone `SELF` 51-bucket value distribution to `< 0.4M FastLeafHead`.

    Detaches `z_root` and `teacher_self_value_logits` so leaf distillation never interferes with
    main-backbone R-NaD gradients.
    """
    z_det = z_root.detach() if z_root is not None else None
    student_logits = fast_leaf(z_det, leaf_features.to(dtype=next(fast_leaf.parameters()).dtype))
    teacher_probs = F.softmax(teacher_self_value_logits.detach().float(), dim=-1)
    student_log_probs = F.log_softmax(student_logits.float(), dim=-1)
    loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
    return loss, {"leaf_distill_kl": float(loss.detach().item())}


__all__ = [
    "compute_history_ntp_loss",
    "compute_terminal_event_ntp_loss",
    "compute_belief_loss",
    "project_scalar_to_twohot",
    "compute_twohot_value_loss",
    "compute_scalar_twohot_value_loss",
    "compute_rnad_reward_transform",
    "compute_vtrace_targets_and_advantages",
    "compute_rnad_step_losses",
    "compute_fast_leaf_distill_loss",
]
