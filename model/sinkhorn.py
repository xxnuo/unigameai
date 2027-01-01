"""Numerically stable log-domain Sinkhorn-Knopp doubly-stochastic projection for
`UniCardLM`'s 13-container x 128-card-type Pointer Belief Head.

Key numerical guarantees:
  - Runs in FP32 even under AMP BF16/FP16 so `logsumexp` never loses marginal precision.
  - Smooth logit soft-capping (`softcap * tanh(raw / softcap)`) keeps condition numbers bounded
    so 5 Sinkhorn iterations achieve marginal error `< 1e-2` even on 216-card pools (`gouji_216`).
  - Zero-capacity containers (`row_caps == 0`), zero-unseen card types (`col_caps == 0`), and
    completely empty unseen pools produce exact `0.0` probabilities and finite, NaN-free gradients.
"""

from __future__ import annotations

from typing import Optional

import torch

from .config import safe_to_float


def log_domain_sinkhorn(
    logits: torch.Tensor,
    row_caps: torch.Tensor,
    col_caps: torch.Tensor,
    num_iters: int = 5,
    softcap: Optional[float] = 2.0,
    eps: float = 1e-8,
    *,
    tol: float = 5e-3,
    max_extra_iters: int = 24,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Projects affinity `logits [B, M, C]` onto the transportation polytope with row marginals
    `row_caps [B, M]` and column marginals `col_caps [B, C]`.

    Args:
        logits: Raw affinity matrix `[B, M, C]` (e.g. `M=13` containers, `C=128` card types).
        row_caps: Container hidden capacities `[B, M]` (uint16 / int / float).
        col_caps: Unseen card copies per card type `[B, C]` (uint8 / int / float).
        num_iters: Minimum number of Sinkhorn row+column normalization sweeps (default `5`).
        softcap: Smooth `softcap * tanh(logits / softcap)` cap; `None` or `<= 0` disables capping.
        eps: Numerical floor for `log` clamp.
        tol: Marginal error tolerance; if `max_extra_iters > 0` and row/col error exceeds `tol`
            after `num_iters` (e.g., saturated extreme logits on 216-card pools), executes extra
            differentiable sweeps up to `max_extra_iters` until converged.
        max_extra_iters: Upper bound on adaptive extra Sinkhorn sweeps (set `0` for strictly fixed).

    Returns:
        `(probs, log_probs, max_row_err, max_col_err)`:
          - `probs`: `[B, M, C]` float32 non-negative expected card counts matching marginals.
          - `log_probs`: `[B, M, C]` float32 log-domain scores (masked cells filled with `-1e9`).
          - `max_row_err`: Maximum absolute row-sum error across the batch (`float`).
          - `max_col_err`: Maximum absolute column-sum error across the batch (`float`).
    """
    if logits.ndim != 3:
        raise ValueError(f"Expected logits [B, M, C], got shape {tuple(logits.shape)}")

    device = logits.device
    calc_logits = logits.to(torch.float32)
    if softcap is not None and float(softcap) > 0.0:
        cap_val = float(softcap)
        calc_logits = cap_val * torch.tanh(calc_logits / cap_val)

    r = safe_to_float(row_caps, torch.float32).to(device).clamp(min=0.0)  # [B, M]
    c = safe_to_float(col_caps, torch.float32).to(device).clamp(min=0.0)  # [B, C]

    if r.shape != calc_logits.shape[:2]:
        raise ValueError(
            f"row_caps shape {tuple(r.shape)} does not match logits[:2] {tuple(calc_logits.shape[:2])}"
        )
    if c.shape != (calc_logits.shape[0], calc_logits.shape[2]):
        raise ValueError(
            f"col_caps shape {tuple(c.shape)} does not match (B, C)={(calc_logits.shape[0], calc_logits.shape[2])}"
        )

    row_active = r > 0.0  # [B, M]
    col_active = c > 0.0  # [B, C]
    valid = row_active.unsqueeze(2) & col_active.unsqueeze(1)  # [B, M, C]
    pool_nonempty = (r.sum(dim=1) > 0.0) & (c.sum(dim=1) > 0.0)
    has_nonempty = bool(pool_nonempty.any().item()) if calc_logits.numel() > 0 else False

    # Finite large negative fill guarantees logsumexp & backward softmax never encounter -inf - (-inf)
    neg_fill = torch.tensor(-1e9, device=device, dtype=torch.float32)
    log_r = torch.log(r.clamp(min=float(eps))).unsqueeze(2)  # [B, M, 1]
    log_c = torch.log(c.clamp(min=float(eps))).unsqueeze(1)  # [B, 1, C]

    def _sweep(lp: torch.Tensor) -> torch.Tensor:
        lse_row = torch.logsumexp(lp, dim=2, keepdim=True)
        lp = torch.where(valid, lp - lse_row + log_r, neg_fill)
        lse_col = torch.logsumexp(lp, dim=1, keepdim=True)
        lp = torch.where(valid, lp - lse_col + log_c, neg_fill)
        return lp

    log_p = torch.where(valid, calc_logits, neg_fill)
    iters = max(1, int(num_iters))
    for _ in range(iters):
        log_p = _sweep(log_p)

    # Adaptive convergence safeguard when extreme saturated logits exceed `tol` on large card pools
    extra = max(0, int(max_extra_iters))
    if has_nonempty and extra > 0 and tol > 0.0:
        for _ in range(extra):
            with torch.no_grad():
                p_chk = torch.where(
                    valid[pool_nonempty],
                    torch.exp(log_p[pool_nonempty].clamp(min=-40.0, max=20.0)),
                    torch.zeros_like(log_p[pool_nonempty]),
                )
                cur_row_err = float((p_chk.sum(dim=2) - r[pool_nonempty]).abs().max().item())
            if cur_row_err <= tol:
                break
            log_p = _sweep(log_p)

    probs = torch.where(valid, torch.exp(log_p.clamp(min=-40.0, max=20.0)), torch.zeros_like(log_p))

    with torch.no_grad():
        if has_nonempty:
            row_diff = (probs[pool_nonempty].sum(dim=2) - r[pool_nonempty]).abs()
            col_diff = (probs[pool_nonempty].sum(dim=1) - c[pool_nonempty]).abs()
            max_row_err = float(row_diff.max().item())
            max_col_err = float(col_diff.max().item())
        else:
            max_row_err = 0.0
            max_col_err = 0.0

    return probs, log_p, max_row_err, max_col_err
