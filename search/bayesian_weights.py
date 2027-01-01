"""Bayesian particle importance weighting with adaptive opponent rationality smoothing.

Implements `docs/02_unicardlm_and_search_spec.md` §3.2:
  1. Pointer Belief marginal log-likelihood matching sampled hidden-card worlds against the
     model's predicted Sinkhorn belief matrix `B(c, z_m)` (gracefully falling back to a uniform
     prior when unavailable or zero).
  2. Significant historical action likelihood + Schofield & Thielscher (2016) ChoiceFactor
     unbiased correction with per-opponent irrationality temperature `eps_j in [0.05, 0.35]`:
         omega(w) propto prod_{(j, a_tau)} ((1 - eps_j) * pi_fast(a_tau | s_j(w, tau))
                                           + eps_j / |A_legal(w, tau)|)
  3. Cold-start limit (`eps_j -> 1.0` or no `pi_fast`) naturally degenerates to unbiased
     `1 / ChoiceFactor` particle filtering, with strict numerical stability (zero NaN / zero collapse).

Strictly Zero Game-ID: never inspects game names or rule indices.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Optional

import numpy as np
import torch


def _to_numpy_f64(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        if x.dtype == torch.uint16:
            return (x.detach().cpu().view(torch.int16).to(torch.int32) & 0xFFFF).numpy().astype(
                np.float64, copy=False
            )
        return x.detach().cpu().to(torch.float64).numpy()
    return np.asarray(x, dtype=np.float64)


def _broadcast_world_vec(val: Any, num_worlds: int, *, fill: float) -> np.ndarray:
    if val is None:
        return np.full((num_worlds,), float(fill), dtype=np.float64)
    arr = _to_numpy_f64(val)
    if arr.ndim == 0:
        return np.full((num_worlds,), float(arr.item()), dtype=np.float64)
    flat = arr.reshape(-1)
    if flat.size == 1:
        return np.full((num_worlds,), float(flat[0]), dtype=np.float64)
    if flat.size != num_worlds:
        raise ValueError(f"Expected vector of length {num_worlds} or 1, got shape {arr.shape}")
    return flat.astype(np.float64, copy=True)


class OpponentRationalityTracker:
    """Maintains per-opponent irrationality smoothing temperatures `eps_j in [0.05, 0.35]`.

    Smoothly adapts online using observed action surprise:
      - Opponents who repeatedly play surprising / low-probability actions relative to uniform
        `1 / K` drift upward toward `max_eps` (more robust against erratic or bluff-heavy play).
      - Opponents whose moves closely match policy expectations drift downward toward `min_eps`.
    """

    def __init__(
        self,
        *,
        default_eps: float = 0.08,
        min_eps: float = 0.05,
        max_eps: float = 0.35,
        ema_alpha: float = 0.25,
    ) -> None:
        if not (0.0 < min_eps <= max_eps <= 1.0):
            raise ValueError(
                f"Expected 0 < min_eps <= max_eps <= 1, got min_eps={min_eps}, max_eps={max_eps}"
            )
        self.min_eps = float(min_eps)
        self.max_eps = float(max_eps)
        self.default_eps = float(min(max(default_eps, self.min_eps), self.max_eps))
        self.ema_alpha = float(min(max(ema_alpha, 0.01), 1.0))
        self._eps_by_seat: dict[int, float] = {}
        self._obs_counts: dict[int, int] = {}

    def get_eps(self, seat: int) -> float:
        return float(self._eps_by_seat.get(int(seat), self.default_eps))

    def observation_count(self, seat: int) -> int:
        return int(self._obs_counts.get(int(seat), 0))

    def update(self, seat: int, action_prob: float, choice_factor: int) -> float:
        """Updates and returns `eps_seat` given the observed move's predicted probability and `K`."""
        s = int(seat)
        cur = self.get_eps(s)
        k = int(choice_factor)
        if k <= 1:
            self._eps_by_seat[s] = cur
            return cur

        p = float(action_prob)
        if not math.isfinite(p):
            p = 1.0 / float(k)
        p = min(max(p, 1e-6), 1.0)

        # Normalized surprise relative to uniform random `1 / K`:
        #   p == 1.0   -> nll_ratio = 0.0 (fully expected -> drift toward min_eps)
        #   p == 1/K   -> nll_ratio = 1.0 (random-like    -> mid-high eps)
        #   p << 1/K   -> nll_ratio >= 2  (very surprising -> drift toward max_eps)
        denom = max(math.log(float(k)), 1e-6)
        nll_ratio = -math.log(p) / denom
        surprise = min(max(0.5 * nll_ratio, 0.0), 1.0)
        target_eps = self.min_eps + surprise * (self.max_eps - self.min_eps)

        updated = (1.0 - self.ema_alpha) * cur + self.ema_alpha * target_eps
        updated = min(max(updated, self.min_eps), self.max_eps)
        self._eps_by_seat[s] = updated
        self._obs_counts[s] = self._obs_counts.get(s, 0) + 1
        return updated

    def reset(self) -> None:
        self._eps_by_seat.clear()
        self._obs_counts.clear()

    def as_dict(self) -> dict[int, float]:
        return dict(self._eps_by_seat)


@dataclass
class WorldWeightResult:
    """Normalized particle importance weights and effective sample size diagnostics."""

    weights: np.ndarray
    log_weights: np.ndarray
    belief_log_lik: np.ndarray
    choice_factor_log_lik: np.ndarray
    ess: float
    entropy: float
    normalized_entropy: float
    num_worlds: int

    def as_torch(
        self,
        *,
        device: Optional[str | torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return torch.as_tensor(self.weights, dtype=dtype, device=device)


def _compute_pointer_belief_log_lik(
    num_worlds: int,
    belief_probs: Optional[torch.Tensor | np.ndarray],
    world_hidden_counts: Optional[torch.Tensor | np.ndarray],
    *,
    smooth_mix: float = 1e-3,
    eps_floor: float = 1e-12,
) -> np.ndarray:
    """Computes multinomial marginal log-likelihood of each determinized world's hidden card
    allocation against the `Pointer Belief` matrix `B(z_m, c)`."""
    zeros = np.zeros((num_worlds,), dtype=np.float64)
    if belief_probs is None or world_hidden_counts is None:
        return zeros

    bp = _to_numpy_f64(belief_probs)
    if bp.ndim == 3:
        if bp.shape[0] != 1:
            raise ValueError(f"Expected belief_probs [M, C] or [1, M, C], got {bp.shape}")
        bp = bp[0]
    if bp.ndim != 2:
        return zeros

    wh = _to_numpy_f64(world_hidden_counts)
    if wh.ndim == 2 and num_worlds == 1:
        wh = wh[None, :, :]
    if wh.ndim != 3 or wh.shape[0] != num_worlds or wh.shape[1:] != bp.shape:
        return zeros

    bp = np.nan_to_num(bp, nan=0.0, posinf=0.0, neginf=0.0)
    bp = np.clip(bp, 0.0, None)
    wh = np.nan_to_num(wh, nan=0.0, posinf=0.0, neginf=0.0)
    wh = np.clip(wh, 0.0, None)

    total_pred = float(bp.sum())
    total_world = float(wh.sum())
    if total_pred <= 1e-9 or total_world <= 1e-9:
        return zeros

    # Conditional probability P(container m | card type c) with gentle capacity-proportional floor
    # so a single zero entry never causes catastrophic -inf / NaN collapse.
    row_sums = bp.sum(axis=1, keepdims=True)  # [M, 1]
    cap_prior = row_sums / max(float(row_sums.sum()), 1e-12)
    col_sums = bp.sum(axis=0, keepdims=True)  # [1, C]
    valid_cols = col_sums > 1e-9
    safe_col = np.where(valid_cols, col_sums, 1.0)
    raw_cond = np.where(valid_cols, bp / safe_col, cap_prior)

    mix = min(max(float(smooth_mix), 0.0), 0.25)
    cond_p = (1.0 - mix) * raw_cond + mix * cap_prior
    # Re-normalize columns to valid simplex distributions
    cond_col = cond_p.sum(axis=0, keepdims=True)
    cond_p = np.where(cond_col > 1e-12, cond_p / np.maximum(cond_col, 1e-12), 1.0 / bp.shape[0])

    log_cond = np.log(np.clip(cond_p, eps_floor, 1.0))  # [M, C]
    return np.einsum("wmc,mc->w", wh, log_cond, optimize=True)


def compute_world_importance_weights(
    num_worlds: int,
    *,
    belief_probs: Optional[torch.Tensor | np.ndarray] = None,
    world_hidden_counts: Optional[torch.Tensor | np.ndarray] = None,
    action_history: Optional[Sequence[Mapping[str, Any]]] = None,
    choice_factors: Optional[torch.Tensor | np.ndarray | Sequence[float]] = None,
    fast_action_probs: Optional[torch.Tensor | np.ndarray] = None,
    actor_seats: Optional[Sequence[int]] = None,
    rationality_tracker: Optional[OpponentRationalityTracker] = None,
    default_eps: float = 0.08,
    eps_override: Optional[float] = None,
    belief_weight: float = 1.0,
    temperature: float = 1.0,
    smooth_mix: float = 1e-3,
    eps_floor: float = 1e-12,
) -> WorldWeightResult:
    """Computes normalized Bayesian importance weights over `W` determinized worlds.

    Combines:
      1. Pointer Belief marginal log-likelihood (`belief_probs` vs `world_hidden_counts`),
      2. Significant action likelihood + ChoiceFactor unbiased correction across `action_history`
         and/or batched `(choice_factors, fast_action_probs)`.

    Cold-start guarantee:
      - Setting `eps_override=1.0` (or omitting `fast_action_probs` when passing `choice_factors`)
        reduces the action term exactly to `prod(1 / ChoiceFactor(w, tau))`.
    """
    w_count = int(num_worlds)
    if w_count <= 0:
        raise ValueError(f"num_worlds must be >= 1, got {w_count}")

    belief_ll = _compute_pointer_belief_log_lik(
        w_count,
        belief_probs,
        world_hidden_counts,
        smooth_mix=smooth_mix,
        eps_floor=eps_floor,
    )
    cf_ll = np.zeros((w_count,), dtype=np.float64)

    def _resolve_eps(seat: int, explicit_eps: Optional[float], has_pi: bool) -> float:
        if explicit_eps is not None:
            e = float(explicit_eps)
            return min(max(e if math.isfinite(e) else default_eps, 0.0), 1.0)
        if eps_override is not None:
            e = float(eps_override)
            return min(max(e if math.isfinite(e) else default_eps, 0.0), 1.0)
        if not has_pi:
            # Cold-start without fast policy automatically degenerates to 1 / ChoiceFactor
            return 1.0
        if rationality_tracker is not None:
            return rationality_tracker.get_eps(seat)
        return min(max(float(default_eps), 0.0), 1.0)

    def _accumulate_step(
        cf_vec: np.ndarray,
        pi_vec: Optional[np.ndarray],
        seat: int,
        explicit_eps: Optional[float] = None,
        step_weight: float = 1.0,
    ) -> None:
        cf_clean = np.nan_to_num(cf_vec, nan=1.0, posinf=1e6, neginf=1.0)
        cf_clean = np.clip(cf_clean, 1.0, None)
        has_pi = pi_vec is not None
        eps_j = _resolve_eps(seat, explicit_eps, has_pi)
        if has_pi:
            pi_clean = np.nan_to_num(pi_vec, nan=0.0, posinf=1.0, neginf=0.0)
            pi_clean = np.clip(pi_clean, 0.0, 1.0)
            lik = (1.0 - eps_j) * pi_clean + (eps_j / cf_clean)
        else:
            lik = eps_j / cf_clean
        w_mult = float(step_weight) if math.isfinite(float(step_weight)) else 1.0
        cf_ll[:] += w_mult * np.log(np.clip(lik, eps_floor, 1.0))

    # Mode 1: structured significant history list
    if action_history:
        for idx, rec in enumerate(action_history):
            seat = int(rec.get("seat", idx))
            cf_raw = rec.get("choice_factor", rec.get("choice_factors", 1.0))
            cf_vec = _broadcast_world_vec(cf_raw, w_count, fill=1.0)
            pi_raw = rec.get("pi_fast", rec.get("action_prob", None))
            pi_vec = _broadcast_world_vec(pi_raw, w_count, fill=0.0) if pi_raw is not None else None
            explicit_eps = rec.get("eps", None)
            step_w = float(rec.get("weight", 1.0))
            _accumulate_step(cf_vec, pi_vec, seat, explicit_eps=explicit_eps, step_weight=step_w)

    # Mode 2: array/tensor `(choice_factors, fast_action_probs)` of shape `[W]` or `[W, T]`
    if choice_factors is not None:
        cf_arr = _to_numpy_f64(choice_factors)
        if cf_arr.ndim == 0:
            cf_arr = np.full((w_count, 1), float(cf_arr.item()), dtype=np.float64)
        elif cf_arr.ndim == 1:
            if cf_arr.shape[0] != w_count:
                raise ValueError(
                    f"choice_factors length {cf_arr.shape[0]} != num_worlds {w_count}"
                )
            cf_arr = cf_arr[:, None]
        elif cf_arr.ndim == 2:
            if cf_arr.shape[0] != w_count:
                raise ValueError(
                    f"choice_factors batch {cf_arr.shape[0]} != num_worlds {w_count}"
                )
        else:
            raise ValueError(f"Expected choice_factors of ndim <= 2, got shape {cf_arr.shape}")

        t_steps = cf_arr.shape[1]
        pi_arr: Optional[np.ndarray] = None
        if fast_action_probs is not None:
            pi_arr = _to_numpy_f64(fast_action_probs)
            if pi_arr.ndim == 1:
                if pi_arr.shape[0] != w_count:
                    raise ValueError(
                        f"fast_action_probs length {pi_arr.shape[0]} != num_worlds {w_count}"
                    )
                pi_arr = pi_arr[:, None]
            elif pi_arr.ndim != 2 or pi_arr.shape != (w_count, t_steps):
                raise ValueError(
                    f"fast_action_probs shape {pi_arr.shape} incompatible with {(w_count, t_steps)}"
                )

        for t in range(t_steps):
            seat = int(actor_seats[t]) if (actor_seats is not None and t < len(actor_seats)) else t
            _accumulate_step(
                cf_arr[:, t],
                pi_arr[:, t] if pi_arr is not None else None,
                seat,
            )

    temp = max(float(temperature), 1e-6) if math.isfinite(float(temperature)) else 1.0
    bw = float(belief_weight) if math.isfinite(float(belief_weight)) else 1.0
    raw_log_w = (bw * belief_ll + cf_ll) / temp

    # Numerically bulletproof normalization: never emits NaN/Inf or all-zero weights
    if not np.all(np.isfinite(raw_log_w)):
        finite_mask = np.isfinite(raw_log_w)
        if np.any(finite_mask):
            min_f = float(np.min(raw_log_w[finite_mask]))
            raw_log_w = np.where(finite_mask, raw_log_w, min_f - 50.0)
        else:
            raw_log_w = np.zeros((w_count,), dtype=np.float64)

    max_lw = float(np.max(raw_log_w))
    shifted = np.clip(raw_log_w - max_lw, -700.0, 0.0)
    unnorm = np.exp(shifted)
    total = float(unnorm.sum())
    if not math.isfinite(total) or total <= 0.0:
        weights = np.full((w_count,), 1.0 / float(w_count), dtype=np.float64)
        log_weights = np.full((w_count,), -math.log(float(w_count)), dtype=np.float64)
    else:
        weights = unnorm / total
        log_weights = shifted - math.log(total)

    sum_sq = float(np.sum(weights * weights))
    ess = float(1.0 / max(sum_sq, 1e-30))
    ess = min(max(ess, 1.0), float(w_count))

    safe_w = np.clip(weights, 1e-30, 1.0)
    entropy = float(-np.sum(weights * np.log(safe_w)))
    entropy = max(0.0, entropy)
    norm_entropy = (entropy / math.log(float(w_count))) if w_count > 1 else 0.0

    return WorldWeightResult(
        weights=weights,
        log_weights=log_weights,
        belief_log_lik=belief_ll,
        choice_factor_log_lik=cf_ll,
        ess=ess,
        entropy=entropy,
        normalized_entropy=min(max(norm_entropy, 0.0), 1.0),
        num_worlds=w_count,
    )


__all__ = [
    "OpponentRationalityTracker",
    "WorldWeightResult",
    "compute_world_importance_weights",
]
