"""0~9s Anytime Belief-Guided Information-Set MCTS (`AnytimeISMCTSSearcher`).

Implements `docs/02_unicardlm_and_search_spec.md` §3:
  - Four-tier Anytime scheduling (L0 / L1 / L2 / L3) with strict wall-clock hard timeout:
      * L0 (`num_legal <= 1`): `< 5 ms`, returns sole legal action directly.
      * L1 (`top1_prior >= 0.94`, low stakes, not unseen rule): single root `UniCardLM` + `ArgmaxVal*`.
      * L2 (standard branching): `W_l2=32` determinized worlds, `l2_budget_s` (default `1.5s`).
      * L3 (high stakes / close `|Q1 - Q2| < 0.08` / `is_unseen_rule=True`): `W_l3=64` worlds,
        `l3_budget_s` (default `5.0s`), hard timeout `hard_timeout_s` (default `7.5s`).
  - Zero Transformer calls inside the search tree:
      * Root executes `UniCardLM.infer_root(...)` ONCE to produce `z_root`, `belief_probs`,
        `seat_utilities`, Top-K legal priors, and initial action Q-values.
      * Determinization forks `W` hidden-card worlds via `env.clone_determinize(...)` honoring
        `Belief-SG` hard deductions and observer `known_mask`.
      * Tree nodes merge strictly by `(infoset_key, current_seat)` and index statistics by
        deterministic 64-bit `action_signatures` (preventing strategy fusion and opponent card peeking).
      * Leaves are batch-evaluated via `worlds_env.extract_leaf_deltas(..., root_ugst)` +
        `<0.4M` `FastLeafHead(z_root, leaf_deltas)` under any runtime `UtilitySpec`, backed up with
        Bayesian importance weights `omega(w)`.

Strictly Zero Game-ID: never inspects game names or `rule_indices`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
import time
from typing import Any, Optional

import numpy as np
import torch

from fuzzer.vm_bridge import (
    FUSED_FLAG_BELIEF,
    FUSED_FLAG_META,
    VectorizedUniGameEnv,
)
from model import FastLeafHead, UniCardLM, UniCardLMOutput, UtilitySpec, safe_to_long
from search.bayesian_weights import (
    OpponentRationalityTracker,
    WorldWeightResult,
    compute_world_importance_weights,
)

# Root-only keys sliced from `batch_view` for `UniCardLM.infer_root` (strictly Zero Game-ID:
# `rule_indices` is intentionally excluded).
_ROOT_MODEL_KEYS: tuple[str, ...] = (
    "obs_tokens",
    "obs_lens",
    "decision_lens",
    "seat_anchor_pos",
    "hidden_zone_anchor_pos",
    "hidden_capacities",
    "unseen_counts",
    "action_macro_buckets",
    "action_declared_keys",
    "action_tokens",
    "action_token_lens",
    "legal_mask",
    "rule_num_seats",
    "unit_stakes",
)


@dataclass
class SearchBudgetConfig:
    """Anytime L0/L1/L2/L3 budget & PUCT hyperparameters."""

    l1_prior_threshold: float = 0.94
    l1_argmax_val_star_threshold: float = 0.05
    high_stake_threshold: float = 100.0
    l3_q_gap_threshold: float = 0.08
    w_l2: int = 32
    w_l3: int = 64
    l2_budget_s: float = 1.5
    l3_budget_s: float = 5.0
    hard_timeout_s: float = 7.5
    l2_max_sims: int = 4000
    l3_max_sims: int = 15000
    max_tree_depth: int = 12
    c_puct: float = 1.5
    belief_weight: float = 1.0
    default_eps: float = 0.08
    force_search: bool = False
    seed: int = 20270101

    def __post_init__(self) -> None:
        self.w_l2 = max(1, int(self.w_l2))
        self.w_l3 = max(self.w_l2, int(self.w_l3))
        self.hard_timeout_s = max(0.01, float(self.hard_timeout_s))
        self.l2_budget_s = max(0.005, min(float(self.l2_budget_s), self.hard_timeout_s))
        self.l3_budget_s = max(self.l2_budget_s, min(float(self.l3_budget_s), self.hard_timeout_s))
        self.l2_max_sims = max(1, int(self.l2_max_sims))
        self.l3_max_sims = max(self.l2_max_sims, int(self.l3_max_sims))
        self.max_tree_depth = max(1, int(self.max_tree_depth))
        self.c_puct = max(0.0, float(self.c_puct))


@dataclass
class SearchDiagnostics:
    """Structured per-decision telemetry emitted by `AnytimeISMCTSSearcher` and agents."""

    level: str
    elapsed_s: float
    simulations: int
    num_worlds: int
    ess: float
    num_infoset_nodes: int
    top1_prior: float
    q_gap: float
    top_candidates: list[dict[str, Any]] = field(default_factory=list)
    timed_out: bool = False
    upgraded_to_l3: bool = False
    chosen_action: int = 0
    num_legal: int = 0
    observer_seat: int = 0
    root_forward_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "elapsed_s": round(self.elapsed_s, 6),
            "simulations": self.simulations,
            "num_worlds": self.num_worlds,
            "ess": round(self.ess, 4),
            "num_infoset_nodes": self.num_infoset_nodes,
            "top1_prior": round(self.top1_prior, 6),
            "q_gap": round(self.q_gap, 6),
            "top_candidates": self.top_candidates,
            "timed_out": self.timed_out,
            "upgraded_to_l3": self.upgraded_to_l3,
            "chosen_action": self.chosen_action,
            "num_legal": self.num_legal,
            "observer_seat": self.observer_seat,
            "root_forward_s": round(self.root_forward_s, 6),
        }


class ActionStats:
    """Per-action statistics inside an information-set node, keyed by 64-bit `action_signature`."""

    __slots__ = ("prior", "visits", "value_sum", "avail_visits")

    def __init__(self, prior: float = 0.0) -> None:
        self.prior: float = float(prior)
        self.visits: float = 0.0
        self.value_sum: float = 0.0
        self.avail_visits: float = 0.0

    @property
    def q_value(self) -> float:
        return (self.value_sum / self.visits) if self.visits > 1e-12 else 0.0


class InfoSetNode:
    """Information-set tree node keyed strictly by `(infoset_key, current_seat)`.

    All actions are indexed by deterministic 64-bit `action_signatures` (never transient slot
    indices), allowing safe statistical merging across determinized worlds with varying legal sets.
    """

    __slots__ = ("key", "seat", "actions", "total_visits", "expanded")

    def __init__(self, key: tuple[int, int]) -> None:
        self.key: tuple[int, int] = key
        self.seat: int = int(key[1])
        self.actions: dict[int, ActionStats] = {}
        self.total_visits: float = 0.0
        self.expanded: bool = False

    def ensure_action(self, sig: int, prior: float = 0.0) -> ActionStats:
        stats = self.actions.get(sig)
        if stats is None:
            stats = ActionStats(prior=prior)
            self.actions[sig] = stats
        elif prior > 0.0 and stats.prior <= 0.0:
            stats.prior = float(prior)
        return stats

    def select_puct(
        self,
        legal_indices: list[int],
        legal_sigs: list[int],
        *,
        c_puct: float,
        rng: np.random.Generator,
    ) -> tuple[int, int]:
        """Selects `(local_action_idx, action_sig)` using availability-aware PUCT over the
        current world's legal action set."""
        n_legal = len(legal_indices)
        if n_legal == 1:
            sig0 = legal_sigs[0]
            st0 = self.ensure_action(sig0, prior=1.0)
            st0.avail_visits += 1.0
            return legal_indices[0], sig0

        # Ensure every legal signature has a stats slot and compute local normalized prior
        stats_list: list[ActionStats] = []
        prior_sum = 0.0
        avail_visit_sum = 0.0
        default_p = 1.0 / float(n_legal)
        for sig in legal_sigs:
            st = self.ensure_action(sig, prior=0.0)
            st.avail_visits += 1.0
            stats_list.append(st)
            if st.prior > 0.0:
                prior_sum += st.prior
            avail_visit_sum += st.visits

        sqrt_total = math.sqrt(avail_visit_sum + 1.0)
        best_score = -1e30
        best_pos = 0
        # Small deterministic jitter breaks exact ties cleanly without biasing visited nodes
        for i in range(n_legal):
            st = stats_list[i]
            p = (st.prior / prior_sum) if prior_sum > 1e-12 else default_p
            q = st.q_value
            u = c_puct * p * sqrt_total / (1.0 + st.visits)
            score = q + u + float(rng.uniform(0.0, 1e-7))
            if score > best_score:
                best_score = score
                best_pos = i
        return legal_indices[best_pos], legal_sigs[best_pos]


_TOK_SEAT_ANCHOR = 759
_TOK_REL_ALLY = 765


def _extract_ally_seats(
    views: Mapping[str, Any],
    slot_idx: int,
    observer_seat: int,
    num_seats: int,
) -> set[int]:
    """Reads publicly known allies directly from VM decision-frame `[TOK_SEAT_ANCHOR, REL_SEAT,
    REL_COALITION]` tokens (strictly Zero Game-ID & respects hidden-identity masks)."""
    allies: set[int] = {int(observer_seat)}
    if "obs_tokens" not in views or "seat_anchor_pos" not in views:
        return allies
    obs_row = views["obs_tokens"][slot_idx]
    anc_row = views["seat_anchor_pos"][slot_idx]
    seq_len = int(obs_row.shape[0])
    n = min(int(num_seats), int(anc_row.shape[0]))
    obs_i16 = obs_row.view(torch.int16) if obs_row.dtype == torch.uint16 else obs_row
    for rel in range(1, n):
        pos = int(anc_row[rel].item())
        if pos >= 0 and pos + 2 < seq_len:
            anchor_tok = int(obs_i16[pos].item()) & 0xFFFF
            rel_tok = int(obs_i16[pos + 2].item()) & 0xFFFF
            if anchor_tok == _TOK_SEAT_ANCHOR and rel_tok == _TOK_REL_ALLY:
                allies.add((int(observer_seat) + rel) % int(num_seats))
    return allies


def _extract_legal_actions(
    legal_mask_row: torch.Tensor,
    num_legal_val: int,
    action_sigs_row: Optional[torch.Tensor] = None,
) -> tuple[list[int], list[int]]:
    """Extracts `(legal_indices, legal_sigs)` for a single batch row safely (CPU uint16/uint64 safe)."""
    mask_np = legal_mask_row.detach().cpu().numpy()
    nz = np.flatnonzero(mask_np > 0)
    if nz.size == 0:
        limit = max(1, int(num_legal_val))
        legal_indices = list(range(min(limit, mask_np.shape[0])))
    else:
        legal_indices = [int(i) for i in nz.tolist()]

    if action_sigs_row is not None:
        sigs_np = action_sigs_row.detach().cpu().numpy()
        legal_sigs = [int(sigs_np[i]) for i in legal_indices]
    else:
        legal_sigs = list(legal_indices)
    return legal_indices, legal_sigs


def _slice_single_root_batch(
    batch_view: Mapping[str, Any],
    slot_idx: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Slices `slot_idx` into a `[1, ...]` batch dict on `device`, excluding Game-ID keys."""
    out: dict[str, torch.Tensor] = {}
    s = int(slot_idx)
    for k in _ROOT_MODEL_KEYS:
        if k not in batch_view:
            continue
        t = batch_view[k]
        if not isinstance(t, torch.Tensor):
            t = torch.as_tensor(t)
        sliced = t[s : s + 1]
        if k == "unit_stakes":
            # Before first step_and_encode, `unit_stakes` buffer may be 0.0 -> guard to >= 1.0
            val = float(sliced.float().item())
            if not math.isfinite(val) or val <= 0.0:
                sliced = torch.ones((1,), dtype=torch.float32)
        if sliced.device != device:
            if sliced.dtype == torch.uint16 and device.type == "cpu":
                sliced = sliced.clone()
            else:
                sliced = sliced.to(device)
        out[k] = sliced
    return out


def _safe_u64_item(t: torch.Tensor, idx: int) -> int:
    return int(t.detach().cpu().numpy()[idx])


def _safe_int_item(t: torch.Tensor, idx: int) -> int:
    if t.dtype == torch.uint16:
        return int(safe_to_long(t[idx : idx + 1]).item())
    return int(t[idx].item())


def _scale_value(raw_val: float, value_scale: float) -> float:
    """Squashes raw utility into `[-1, 1]` via smooth `tanh` so PUCT exploration stays calibrated
    across games with wildly different stake scales (`1.0` vs `100.0`)."""
    if not math.isfinite(raw_val):
        return 0.0
    denom = max(float(value_scale), 1.0)
    return math.tanh(raw_val / denom)


def _apply_terminal_utility(
    rewards_row: np.ndarray,
    num_seats: int,
    unit_stake: float,
    utility_spec: Optional[UtilitySpec],
) -> np.ndarray:
    """Maps terminal raw `rewards_row[:num_seats]` through `utility_spec` and returns per-seat
    utilities centered for zero-sum comparability."""
    n = max(1, min(int(num_seats), rewards_row.shape[0]))
    r = np.nan_to_num(rewards_row[:n].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    spec = utility_spec if utility_spec is not None else UtilitySpec(mode="linear")

    if spec.mode == "bankruptcy_cap":
        cap = float(spec.cap) if spec.cap is not None else float(100.0 * max(unit_stake, 1.0))
        u = np.clip(r, -cap, cap)
    elif spec.mode == "rank_step":
        # Rank seats by terminal net delta (higher reward -> better rank 0)
        order = np.argsort(-r, kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        for rank_i, seat_i in enumerate(order):
            ranks[seat_i] = float(rank_i)
        if spec.rank_weights is not None and len(spec.rank_weights) == n:
            w_vec = np.asarray(spec.rank_weights, dtype=np.float64)
        else:
            idx = np.arange(n, dtype=np.float64)
            raw = np.power(1.0 - idx / max(float(n - 1), 1.0), 1.8)
            centered = raw - raw.mean()
            w_vec = centered / max(abs(float(centered[0])), 1e-6)
        u = w_vec[ranks.astype(np.int64)] * max(unit_stake, 1.0)
    else:
        u = r

    if spec.zero_sum_center and n > 1:
        u = u - float(np.mean(u))
    return u


class AnytimeISMCTSSearcher:
    """0~9s Anytime Belief-Guided Information-Set MCTS Searcher."""

    def __init__(
        self,
        model: UniCardLM,
        fast_leaf: FastLeafHead,
        *,
        budget_config: Optional[SearchBudgetConfig] = None,
        utility_spec: Optional[UtilitySpec] = None,
        rationality_tracker: Optional[OpponentRationalityTracker] = None,
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.model = model
        self.fast_leaf = fast_leaf
        self.config = budget_config if budget_config is not None else SearchBudgetConfig()
        self.utility_spec = utility_spec if utility_spec is not None else UtilitySpec(mode="linear")
        self.rationality_tracker = (
            rationality_tracker
            if rationality_tracker is not None
            else OpponentRationalityTracker(default_eps=self.config.default_eps)
        )
        if device is None:
            self.device = next(model.parameters()).device
        else:
            self.device = torch.device(device)
        self._rng = np.random.default_rng(self.config.seed)
        self._search_counter = 0

    def reset_tracker(self) -> None:
        """Resets per-opponent rationality estimates between independent matches."""
        self.rationality_tracker.reset()

    def _select_root_from_prior(
        self,
        root_out: UniCardLMOutput,
        legal_indices: list[int],
    ) -> int:
        chosen_t = UniCardLM.select_action(
            root_out,
            mode="argmax_val_star",
            prior_threshold=self.config.l1_argmax_val_star_threshold,
        )
        chosen = int(chosen_t[0].item())
        if chosen in legal_indices:
            return chosen
        return legal_indices[0]

    def _build_root_prior_and_q_maps(
        self,
        root_out: UniCardLMOutput,
        legal_indices: list[int],
        legal_sigs: list[int],
    ) -> tuple[dict[int, float], dict[int, float], float, float]:
        """Maps root `UniCardLM` Stage-2 probabilities and Q-values onto `action_signatures`."""
        sig_to_prior: dict[int, float] = {}
        sig_to_q: dict[int, float] = {}

        idx_to_sig = {idx: sig for idx, sig in zip(legal_indices, legal_sigs)}
        if root_out.full_policy_probs is not None:
            full_p = root_out.full_policy_probs[0].detach().cpu().float().numpy()
            for idx, sig in zip(legal_indices, legal_sigs):
                p = float(full_p[idx]) if idx < full_p.shape[0] else 0.0
                if not math.isfinite(p) or p < 0.0:
                    p = 0.0
                sig_to_prior[sig] = sig_to_prior.get(sig, 0.0) + p

        if root_out.top_indices is not None and root_out.stage2_q_values is not None:
            top_idx = root_out.top_indices[0].detach().cpu().numpy()
            top_q = root_out.stage2_q_values[0].detach().cpu().float().numpy()
            top_valid = (
                root_out.top_valid_mask[0].detach().cpu().numpy()
                if root_out.top_valid_mask is not None
                else np.ones_like(top_idx, dtype=bool)
            )
            for pos in range(top_idx.shape[0]):
                if not bool(top_valid[pos]):
                    continue
                a_idx = int(top_idx[pos])
                if a_idx in idx_to_sig:
                    sig = idx_to_sig[a_idx]
                    qv = float(top_q[pos])
                    if math.isfinite(qv):
                        sig_to_q[sig] = qv

        # Normalize priors strictly across the legal set
        p_sum = sum(sig_to_prior.values())
        if p_sum <= 1e-12:
            unif = 1.0 / float(max(len(legal_sigs), 1))
            sig_to_prior = {sig: unif for sig in legal_sigs}
        else:
            sig_to_prior = {sig: val / p_sum for sig, val in sig_to_prior.items()}

        top1_prior = max(sig_to_prior.values()) if sig_to_prior else 1.0

        # Compute prior Q-gap between top-2 probability actions if available
        if len(legal_sigs) >= 2 and len(sig_to_q) >= 2:
            sorted_q = sorted(sig_to_q.values(), reverse=True)
            q_gap = abs(sorted_q[0] - sorted_q[1])
        else:
            q_gap = 1.0

        return sig_to_prior, sig_to_q, float(top1_prior), float(q_gap)

    def _init_worlds(
        self,
        env: VectorizedUniGameEnv,
        slot_idx: int,
        num_worlds: int,
        observer_seat: int,
        belief_probs: Optional[torch.Tensor],
        action_history: Optional[Sequence[Mapping[str, Any]]],
    ) -> tuple[
        VectorizedUniGameEnv,
        list[bytes],
        WorldWeightResult,
        list[tuple[list[int], list[int]]],
    ]:
        """Forks `W` determinized worlds, caches their initial UGST snapshots & root legal sets,
        and computes Bayesian importance weights."""
        self._search_counter += 1
        w_seed = (
            (int(self.config.seed) * 0x9E37_79B9_7F4A_7C15 + self._search_counter * 1000003)
            & 0xFFFF_FFFF_FFFF_FFFF
        )
        worlds_env = env.clone_determinize(
            src_slot=slot_idx,
            num_particles=num_worlds,
            observer_seat=observer_seat,
            seed=w_seed,
        )
        worlds_env.encode_all(flags=FUSED_FLAG_META | FUSED_FLAG_BELIEF)
        w_views = worlds_env.torch_views()

        snapshots = [worlds_env.save_slot(w) for w in range(num_worlds)]

        # Cache per-world root legal actions so each wave skips redundant root re-encoding
        root_legals: list[tuple[list[int], list[int]]] = []
        lm_t = w_views["legal_mask"]
        nl_t = w_views["num_legal"]
        sig_t = w_views["action_signatures"]
        for w in range(num_worlds):
            root_legals.append(_extract_legal_actions(lm_t[w], _safe_int_item(nl_t, w), sig_t[w]))

        # Scale Pointer Belief weight gently on very large unseen decks to prevent ESS collapse
        w_belief_targets = w_views["belief_targets"]
        mean_unseen = float(w_belief_targets.float().sum().item()) / float(max(num_worlds, 1))
        eff_belief_w = self.config.belief_weight
        if mean_unseen > 12.0:
            eff_belief_w = self.config.belief_weight * (12.0 / mean_unseen)

        w_cf = w_views["choice_factors"]
        weight_res = compute_world_importance_weights(
            num_worlds,
            belief_probs=belief_probs,
            world_hidden_counts=w_belief_targets,
            action_history=action_history,
            choice_factors=w_cf if not action_history else None,
            rationality_tracker=self.rationality_tracker,
            default_eps=self.config.default_eps,
            belief_weight=eff_belief_w,
        )
        return worlds_env, snapshots, weight_res, root_legals

    def _run_search_waves(
        self,
        *,
        worlds_env: VectorizedUniGameEnv,
        snapshots: list[bytes],
        weight_res: WorldWeightResult,
        root_legals: list[tuple[list[int], list[int]]],
        root_node: InfoSetNode,
        infoset_table: dict[tuple[int, int], InfoSetNode],
        root_ugst: bytes,
        z_root: torch.Tensor,
        observer_seat: int,
        ally_seats: set[int],
        num_seats: int,
        unit_stake: float,
        soft_deadline: float,
        hard_deadline: float,
        max_sims: int,
        sims_done: int,
        first_wave_ready: bool,
    ) -> tuple[int, bool, bool]:
        """Executes batched wave IS-MCTS iterations across all `W` worlds until `soft_deadline`,
        `hard_deadline`, or `max_sims` is reached."""
        w_count = worlds_env.batch_size
        w_views = worlds_env.torch_views()
        c_puct = self.config.c_puct
        max_depth = self.config.max_tree_depth
        value_scale = max(unit_stake * 4.0, 4.0)
        weight_scales = weight_res.weights * float(w_count)  # mean == 1.0

        # Pre-allocate reusable action buffer for zero-copy step_and_encode
        act_buf = torch.zeros((w_count,), dtype=torch.uint16)
        timed_out = False
        needs_reset = not first_wave_ready

        while sims_done < max_sims:
            now = time.perf_counter()
            if now >= hard_deadline:
                timed_out = True
                break
            if now >= soft_deadline:
                break

            if needs_reset:
                for w in range(w_count):
                    worlds_env.load_slot(w, snapshots[w])
                if time.perf_counter() >= hard_deadline:
                    timed_out = True
                    break
            needs_reset = True

            # Per-world wave bookkeeping (with wave virtual visits to diversify parallel worlds)
            active = [True] * w_count
            need_leaf_eval = [False] * w_count
            term_utils: list[Optional[np.ndarray]] = [None] * w_count
            paths: list[list[tuple[InfoSetNode, int, int]]] = [[] for _ in range(w_count)]
            vloss_applied: list[tuple[InfoSetNode, ActionStats]] = []

            # ---- Depth 0: root node selection across all W worlds ----
            for w in range(w_count):
                l_idx, l_sigs = root_legals[w]
                chosen_idx, chosen_sig = root_node.select_puct(
                    l_idx, l_sigs, c_puct=c_puct, rng=self._rng
                )
                act_buf[w] = chosen_idx
                paths[w].append((root_node, chosen_sig, observer_seat))
                st_vl = root_node.ensure_action(chosen_sig)
                st_vl.visits += 1.0
                root_node.total_visits += 1.0
                vloss_applied.append((root_node, st_vl))

            worlds_env.step_and_encode(act_buf, auto_reset=False, flags=FUSED_FLAG_META)

            dones_np = w_views["dones"].numpy()
            rewards_np = w_views["rewards"].numpy()
            for w in range(w_count):
                if int(dones_np[w]) != 0:
                    term_utils[w] = _apply_terminal_utility(
                        rewards_np[w], num_seats, unit_stake, self.utility_spec
                    )
                    active[w] = False

            # ---- Depth 1 .. max_depth: tree selection & first-unseen-infoset expansion ----
            for _depth in range(1, max_depth):
                if not any(active):
                    break
                if time.perf_counter() >= hard_deadline:
                    timed_out = True
                    for w in range(w_count):
                        if active[w]:
                            need_leaf_eval[w] = True
                            active[w] = False
                    break

                infoset_np = w_views["infoset_keys"].numpy()
                seat_np = w_views["current_seat"].numpy()
                lm_t = w_views["legal_mask"]
                nl_t = w_views["num_legal"]
                sig_t = w_views["action_signatures"]

                any_step = False
                for w in range(w_count):
                    if not active[w]:
                        act_buf[w] = 0
                        continue
                    cur_seat = int(seat_np[w])
                    node_key = (int(infoset_np[w]), cur_seat)
                    node = infoset_table.get(node_key)
                    if node is None:
                        # Standard MCTS expansion: register new infoset node and evaluate leaf
                        new_node = InfoSetNode(node_key)
                        new_node.expanded = True
                        l_idx, l_sigs = _extract_legal_actions(
                            lm_t[w], _safe_int_item(nl_t, w), sig_t[w]
                        )
                        unif_p = 1.0 / float(max(len(l_sigs), 1))
                        for s in l_sigs:
                            new_node.ensure_action(s, prior=unif_p)
                        infoset_table[node_key] = new_node
                        need_leaf_eval[w] = True
                        active[w] = False
                        act_buf[w] = 0
                    else:
                        l_idx, l_sigs = _extract_legal_actions(
                            lm_t[w], _safe_int_item(nl_t, w), sig_t[w]
                        )
                        chosen_idx, chosen_sig = node.select_puct(
                            l_idx, l_sigs, c_puct=c_puct, rng=self._rng
                        )
                        act_buf[w] = chosen_idx
                        paths[w].append((node, chosen_sig, cur_seat))
                        st_vl = node.ensure_action(chosen_sig)
                        st_vl.visits += 1.0
                        node.total_visits += 1.0
                        vloss_applied.append((node, st_vl))
                        any_step = True

                if not any_step:
                    break

                worlds_env.step_and_encode(act_buf, auto_reset=False, flags=FUSED_FLAG_META)
                dones_np = w_views["dones"].numpy()
                rewards_np = w_views["rewards"].numpy()
                for w in range(w_count):
                    if active[w] and int(dones_np[w]) != 0:
                        term_utils[w] = _apply_terminal_utility(
                            rewards_np[w], num_seats, unit_stake, self.utility_spec
                        )
                        active[w] = False

            # Any worlds still active at `max_depth` become leaf evaluations
            for w in range(w_count):
                if active[w]:
                    need_leaf_eval[w] = True
                    active[w] = False

            # ---- Batched FastLeafHead evaluation (zero Transformer calls inside tree!) ----
            # If the hard deadline has already expired mid-wave, skip tail leaf NN eval so we never
            # overshoot `hard_timeout_s` under heavy host CPU contention; completed terminal paths
            # in this wave are still backed up.
            leaf_self_vals: Optional[np.ndarray] = None
            if not timed_out and time.perf_counter() < hard_deadline and any(need_leaf_eval):
                leaf_deltas = worlds_env.extract_leaf_deltas(
                    observer_seat=observer_seat,
                    root_ugst_bytes_or_slot=root_ugst,
                )
                with torch.no_grad():
                    deltas_dev = (
                        leaf_deltas.to(self.device, non_blocking=False)
                        if leaf_deltas.device != self.device
                        else leaf_deltas
                    )
                    ev = self.fast_leaf.expected_value(
                        z_root,
                        deltas_dev,
                        unit_stakes=unit_stake,
                        utility_spec=self.utility_spec,
                    )
                    leaf_self_vals = ev.detach().cpu().float().numpy()

            # ---- Undo wave virtual visits before real Bayesian-weighted backup ----
            for v_node, v_st in vloss_applied:
                v_st.visits = max(0.0, v_st.visits - 1.0)
                v_node.total_visits = max(0.0, v_node.total_visits - 1.0)

            # ---- Bayesian-weighted backup along each world's infoset trajectory ----
            # Ally seats (from VM `TOK_REL_ALLY` coalition tokens) share `+v_self`; foes receive `-v_self / num_foes`.
            foe_denom = float(max(num_seats - len(ally_seats), 1))
            for w in range(w_count):
                w_scale = float(weight_scales[w])
                if w_scale <= 0.0:
                    continue
                t_u = term_utils[w]
                if t_u is not None:
                    for node, sig, actor_seat in paths[w]:
                        raw_u = float(t_u[actor_seat]) if actor_seat < t_u.shape[0] else 0.0
                        v = _scale_value(raw_u, value_scale)
                        st = node.ensure_action(sig)
                        st.visits += w_scale
                        st.value_sum += w_scale * v
                        node.total_visits += w_scale
                elif leaf_self_vals is not None:
                    raw_self = float(leaf_self_vals[w])
                    v_self = _scale_value(raw_self, value_scale)
                    v_opp = -v_self / foe_denom
                    for node, sig, actor_seat in paths[w]:
                        v = v_self if actor_seat in ally_seats else v_opp
                        st = node.ensure_action(sig)
                        st.visits += w_scale
                        st.value_sum += w_scale * v
                        node.total_visits += w_scale

            sims_done += w_count
            if timed_out:
                break

        return sims_done, timed_out, needs_reset

    @staticmethod
    def _rank_root_candidates(
        root_node: InfoSetNode,
        legal_indices: list[int],
        legal_sigs: list[int],
        sig_to_prior: Mapping[int, float],
    ) -> tuple[int, float, list[dict[str, Any]]]:
        """Ranks root legal actions by regularized visit counts & Q-values, returning
        `(best_action_idx, q_gap, top3_candidates)`."""
        cands: list[dict[str, Any]] = []
        for a_idx, sig in zip(legal_indices, legal_sigs):
            st = root_node.actions.get(sig)
            visits = float(st.visits) if st is not None else 0.0
            q_val = float(st.q_value) if st is not None else 0.0
            prior = float(sig_to_prior.get(sig, 0.0))
            cands.append(
                {
                    "action_idx": int(a_idx),
                    "action_sig": int(sig),
                    "visits": round(visits, 4),
                    "q_value": round(q_val, 6),
                    "prior": round(prior, 6),
                    "_score": (visits, q_val, prior),
                }
            )
        cands.sort(key=lambda d: d["_score"], reverse=True)
        best_idx = int(cands[0]["action_idx"]) if cands else int(legal_indices[0])

        if len(cands) >= 2:
            q_gap = abs(float(cands[0]["q_value"]) - float(cands[1]["q_value"]))
        else:
            q_gap = 1.0

        top3 = [
            {k: v for k, v in item.items() if k != "_score"}
            for item in cands[:3]
        ]
        return best_idx, float(q_gap), top3

    def search(
        self,
        env: VectorizedUniGameEnv,
        slot_idx: int = 0,
        batch_view: Optional[Mapping[str, Any]] = None,
        *,
        is_unseen_rule: bool = False,
        force_l3: bool = False,
        action_history: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> tuple[int, SearchDiagnostics]:
        """Runs Anytime L0/L1/L2/L3 IS-MCTS search and returns `(legal_action_idx, diagnostics)`."""
        t_start = time.perf_counter()
        cfg = self.config
        safety_margin = min(0.035, 0.12 * cfg.hard_timeout_s)
        hard_deadline = t_start + max(0.005, cfg.hard_timeout_s - safety_margin)

        views = batch_view if batch_view is not None else env.torch_views()
        s = int(slot_idx)
        observer_seat = _safe_int_item(views["current_seat"], s)
        num_legal = _safe_int_item(views["num_legal"], s)
        num_seats = max(2, _safe_int_item(views["rule_num_seats"], s))
        legal_indices, legal_sigs = _extract_legal_actions(
            views["legal_mask"][s],
            num_legal,
            views.get("action_signatures")[s] if "action_signatures" in views else None,
        )

        # ---- Tier L0: Forced single legal action (< 5ms, zero NN / zero cloning) ----
        if len(legal_indices) <= 1:
            chosen = legal_indices[0]
            elapsed = time.perf_counter() - t_start
            return chosen, SearchDiagnostics(
                level="L0",
                elapsed_s=elapsed,
                simulations=0,
                num_worlds=0,
                ess=0.0,
                num_infoset_nodes=0,
                top1_prior=1.0,
                q_gap=1.0,
                top_candidates=[
                    {
                        "action_idx": chosen,
                        "action_sig": legal_sigs[0],
                        "visits": 1.0,
                        "q_value": 0.0,
                        "prior": 1.0,
                    }
                ],
                timed_out=False,
                upgraded_to_l3=False,
                chosen_action=chosen,
                num_legal=len(legal_indices),
                observer_seat=observer_seat,
                root_forward_s=0.0,
            )

        # ---- Root single forward pass through UniCardLM (ONLY Transformer call!) ----
        t_root0 = time.perf_counter()
        single_batch = _slice_single_root_batch(views, s, self.device)
        unit_stake = float(single_batch["unit_stakes"][0].item()) if "unit_stakes" in single_batch else 1.0
        with torch.no_grad():
            root_out = self.model.infer_root(single_batch, utility_spec=self.utility_spec)
        root_forward_s = time.perf_counter() - t_root0

        z_root = root_out.z_root.detach()
        belief_probs = root_out.belief_probs.detach() if root_out.belief_probs is not None else None
        sig_to_prior, sig_to_q, top1_prior, prior_q_gap = self._build_root_prior_and_q_maps(
            root_out, legal_indices, legal_sigs
        )

        # ---- Tier L1: High-confidence intuitive move via ArgmaxVal* ----
        high_stake = unit_stake > cfg.high_stake_threshold
        can_l1 = (
            (not cfg.force_search)
            and (not is_unseen_rule)
            and (not force_l3)
            and (not high_stake)
            and (top1_prior >= cfg.l1_prior_threshold)
        )
        if can_l1 or time.perf_counter() >= hard_deadline:
            chosen = self._select_root_from_prior(root_out, legal_indices)
            elapsed = time.perf_counter() - t_start
            ranked_prior = sorted(
                [
                    {
                        "action_idx": a_idx,
                        "action_sig": sig,
                        "visits": 0.0,
                        "q_value": round(sig_to_q.get(sig, 0.0), 6),
                        "prior": round(sig_to_prior.get(sig, 0.0), 6),
                    }
                    for a_idx, sig in zip(legal_indices, legal_sigs)
                ],
                key=lambda d: d["prior"],
                reverse=True,
            )[:3]
            return chosen, SearchDiagnostics(
                level="L1",
                elapsed_s=elapsed,
                simulations=0,
                num_worlds=0,
                ess=0.0,
                num_infoset_nodes=1,
                top1_prior=top1_prior,
                q_gap=prior_q_gap,
                top_candidates=ranked_prior,
                timed_out=(not can_l1),
                upgraded_to_l3=False,
                chosen_action=chosen,
                num_legal=len(legal_indices),
                observer_seat=observer_seat,
                root_forward_s=root_forward_s,
            )

        # ---- Tier L2 / L3: Determinized Information-Set MCTS with FastLeafHead ----
        start_as_l3 = bool(is_unseen_rule or force_l3 or high_stake)
        level = "L3" if start_as_l3 else "L2"
        upgraded_to_l3 = False

        ally_seats = _extract_ally_seats(views, s, observer_seat, num_seats)
        root_infoset_key = (
            _safe_u64_item(views["infoset_keys"], s) if "infoset_keys" in views else 0
        )
        root_node = InfoSetNode((root_infoset_key, observer_seat))
        root_node.expanded = True
        for sig in legal_sigs:
            p_sig = sig_to_prior.get(sig, 0.0)
            st_r = root_node.ensure_action(sig, prior=p_sig)
            if sig in sig_to_q and p_sig > 0.0:
                # Lightweight Bayesian prior pseudo-count anchoring search to backbone Q-head
                init_v = 2.0 * p_sig
                st_r.visits += init_v
                st_r.value_sum += init_v * math.tanh(sig_to_q[sig])
                root_node.total_visits += init_v
        infoset_table: dict[tuple[int, int], InfoSetNode] = {root_node.key: root_node}

        root_ugst = env.save_slot(s)

        num_worlds = cfg.w_l3 if start_as_l3 else cfg.w_l2
        soft_budget = cfg.l3_budget_s if start_as_l3 else cfg.l2_budget_s
        max_sims = cfg.l3_max_sims if start_as_l3 else cfg.l2_max_sims
        soft_deadline = min(t_start + soft_budget, hard_deadline)

        worlds_env, snapshots, weight_res, root_legals = self._init_worlds(
            env,
            s,
            num_worlds,
            observer_seat,
            belief_probs,
            action_history,
        )

        sims_done, timed_out, _ = self._run_search_waves(
            worlds_env=worlds_env,
            snapshots=snapshots,
            weight_res=weight_res,
            root_legals=root_legals,
            root_node=root_node,
            infoset_table=infoset_table,
            root_ugst=root_ugst,
            z_root=z_root,
            observer_seat=observer_seat,
            ally_seats=ally_seats,
            num_seats=num_seats,
            unit_stake=unit_stake,
            soft_deadline=soft_deadline,
            hard_deadline=hard_deadline,
            max_sims=max_sims,
            sims_done=0,
            first_wave_ready=True,
        )

        best_idx, q_gap, top3 = self._rank_root_candidates(
            root_node, legal_indices, legal_sigs, sig_to_prior
        )

        # Dynamic L2 -> L3 upgrade when top-2 Q-values are dangerously close (`|Q1 - Q2| < 0.08`)
        if (
            level == "L2"
            and (not timed_out)
            and sims_done > 0
            and len(legal_indices) >= 2
            and q_gap < cfg.l3_q_gap_threshold
            and (hard_deadline - time.perf_counter()) > 0.02
            and cfg.l3_budget_s > cfg.l2_budget_s
        ):
            level = "L3"
            upgraded_to_l3 = True
            l3_deadline = min(t_start + cfg.l3_budget_s, hard_deadline)
            if cfg.w_l3 > num_worlds and (l3_deadline - time.perf_counter()) > 0.03:
                num_worlds = cfg.w_l3
                worlds_env, snapshots, weight_res, root_legals = self._init_worlds(
                    env,
                    s,
                    num_worlds,
                    observer_seat,
                    belief_probs,
                    action_history,
                )
                first_ready = True
            else:
                first_ready = False

            sims_done, timed_out, _ = self._run_search_waves(
                worlds_env=worlds_env,
                snapshots=snapshots,
                weight_res=weight_res,
                root_legals=root_legals,
                root_node=root_node,
                infoset_table=infoset_table,
                root_ugst=root_ugst,
                z_root=z_root,
                observer_seat=observer_seat,
                ally_seats=ally_seats,
                num_seats=num_seats,
                unit_stake=unit_stake,
                soft_deadline=l3_deadline,
                hard_deadline=hard_deadline,
                max_sims=cfg.l3_max_sims,
                sims_done=sims_done,
                first_wave_ready=first_ready,
            )
            best_idx, q_gap, top3 = self._rank_root_candidates(
                root_node, legal_indices, legal_sigs, sig_to_prior
            )

        # Fallback to root ArgmaxVal* if hard timeout prevented any simulation wave from finishing
        if sims_done == 0:
            best_idx = self._select_root_from_prior(root_out, legal_indices)
        elif best_idx not in legal_indices:
            best_idx = legal_indices[0]

        elapsed = time.perf_counter() - t_start
        return best_idx, SearchDiagnostics(
            level=level,
            elapsed_s=elapsed,
            simulations=sims_done,
            num_worlds=num_worlds,
            ess=weight_res.ess,
            num_infoset_nodes=len(infoset_table),
            top1_prior=top1_prior,
            q_gap=q_gap,
            top_candidates=top3,
            timed_out=timed_out,
            upgraded_to_l3=upgraded_to_l3,
            chosen_action=best_idx,
            num_legal=len(legal_indices),
            observer_seat=observer_seat,
            root_forward_s=root_forward_s,
        )


__all__ = [
    "ActionStats",
    "AnytimeISMCTSSearcher",
    "InfoSetNode",
    "SearchBudgetConfig",
    "SearchDiagnostics",
]
