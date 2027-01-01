"""Unified Agent protocol, standard agents, and unified Checkpoint loader for `search/`.

Provides:
  - `load_models_from_checkpoint(path=None, *, device="auto", preset="tiny", eval_mode=True)`:
    Loads `(UniCardLM, FastLeafHead, meta)` from a `train/` `.pt` checkpoint dict:
      `{"model_config": dict, "fast_leaf_config": dict,
        "model_state_dict": state_dict, "fast_leaf_state_dict": state_dict, ...}`
    or constructs fresh models directly from `preset` (`"tiny"|"small"|"base"|"large"`) when
    `path is None`.
  - `BaseAgent` protocol + 3 concrete implementations:
      1. `RandomLegalAgent`
      2. `PolicyOnlyAgent` (`UniCardLM` + `ArgmaxVal*`)
      3. `ISMCTSAgent` (full `AnytimeISMCTSSearcher`)
  - `load_agent_from_checkpoint(...)` convenience factory.

Strictly Zero Game-ID: never branches on game names or rule indices.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
import time
from typing import Any, Optional

import numpy as np
import torch

from fuzzer.vm_bridge import VectorizedUniGameEnv
from model import (
    FastLeafConfig,
    FastLeafHead,
    UniCardLM,
    UniCardLMConfig,
    UtilitySpec,
    build_fast_leaf_head,
    build_unicard_lm,
)
from search.is_mcts import (
    AnytimeISMCTSSearcher,
    SearchBudgetConfig,
    SearchDiagnostics,
    _extract_legal_actions,
    _safe_int_item,
    _slice_single_root_batch,
)


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolves `"auto"` to CUDA when available and CPU otherwise."""
    if isinstance(device, torch.device):
        return device
    if str(device).strip().lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested CUDA device '{dev}', but torch.cuda.is_available() is False."
        )
    return dev


def load_models_from_checkpoint(
    path: Optional[str | Path] = None,
    *,
    device: str | torch.device = "auto",
    preset: str = "tiny",
    eval_mode: bool = True,
) -> tuple[UniCardLM, FastLeafHead, dict[str, Any]]:
    """Loads `(UniCardLM, FastLeafHead, meta)` from a `train/` `.pt` checkpoint or constructs
    models directly from `preset` when `path` is `None`.

    Checkpoint schema contract:
        {
            "model_config": dict,
            "fast_leaf_config": dict,
            "model_state_dict": state_dict,
            "fast_leaf_state_dict": state_dict,
            ...
        }
    """
    dev = resolve_device(device)

    if path is None:
        model = build_unicard_lm(preset)
        fast_leaf = build_fast_leaf_head(model)
        meta: dict[str, Any] = {
            "source": "preset",
            "preset": preset,
            "checkpoint_path": None,
            "step": 0,
            "device": str(dev),
        }
    else:
        ckpt_path = Path(path).expanduser().resolve()
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping):
            raise ValueError(
                f"Expected checkpoint payload to be a dict/mapping, got {type(payload).__name__}"
            )

        raw_lm_cfg = payload.get("model_config") or payload.get("lm_config")
        if isinstance(raw_lm_cfg, UniCardLMConfig):
            lm_cfg = raw_lm_cfg
        elif isinstance(raw_lm_cfg, Mapping):
            lm_cfg = UniCardLMConfig.from_dict(raw_lm_cfg)
        else:
            lm_cfg = UniCardLMConfig.from_preset(preset)

        raw_fl_cfg = payload.get("fast_leaf_config")
        if isinstance(raw_fl_cfg, FastLeafConfig):
            fl_cfg = raw_fl_cfg
        elif isinstance(raw_fl_cfg, Mapping):
            fl_cfg = FastLeafConfig.from_dict(raw_fl_cfg)
        else:
            fl_cfg = FastLeafConfig.from_lm_config(lm_cfg)

        model = UniCardLM(lm_cfg)
        fast_leaf = FastLeafHead(fl_cfg)

        lm_sd = payload.get("model_state_dict") or payload.get("model")
        if lm_sd is None:
            raise KeyError(
                f"Checkpoint {ckpt_path} missing 'model_state_dict' key; "
                f"available keys: {sorted(payload.keys())}"
            )
        model.load_state_dict(lm_sd, strict=True)

        fl_sd = payload.get("fast_leaf_state_dict") or payload.get("fast_leaf")
        if fl_sd is not None:
            fast_leaf.load_state_dict(fl_sd, strict=True)

        meta = {
            "source": "checkpoint",
            "preset": lm_cfg.preset_name,
            "checkpoint_path": str(ckpt_path),
            "step": int(payload.get("step", 0)),
            "device": str(dev),
            "has_fast_leaf_weights": fl_sd is not None,
        }

    model = model.to(dev)
    fast_leaf = fast_leaf.to(dev)
    if eval_mode:
        model.eval()
        fast_leaf.eval()
    return model, fast_leaf, meta


class BaseAgent(ABC):
    """Unified decision agent interface shared by `EvalArena` and external inference."""

    def __init__(self, name: str) -> None:
        self.name = str(name)

    @abstractmethod
    def select_action(
        self,
        env: VectorizedUniGameEnv,
        slot_idx: int,
        batch_view: Mapping[str, Any],
        *,
        is_unseen_rule: bool = False,
    ) -> tuple[int, Optional[SearchDiagnostics]]:
        """Selects a guaranteed-legal action index for `slot_idx`."""

    def reset(self) -> None:
        """Optional hook invoked before each new match/episode."""


class RandomLegalAgent(BaseAgent):
    """Uniform random baseline strictly sampling over `legal_mask[slot_idx]`."""

    def __init__(self, *, seed: int = 42, name: str = "random") -> None:
        super().__init__(name=name)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

    def select_action(
        self,
        env: VectorizedUniGameEnv,
        slot_idx: int,
        batch_view: Mapping[str, Any],
        *,
        is_unseen_rule: bool = False,
    ) -> tuple[int, Optional[SearchDiagnostics]]:
        t0 = time.perf_counter()
        s = int(slot_idx)
        num_legal = _safe_int_item(batch_view["num_legal"], s)
        observer_seat = _safe_int_item(batch_view["current_seat"], s)
        legal_indices, legal_sigs = _extract_legal_actions(
            batch_view["legal_mask"][s],
            num_legal,
            batch_view.get("action_signatures")[s] if "action_signatures" in batch_view else None,
        )
        pick_pos = 0 if len(legal_indices) <= 1 else int(self._rng.integers(0, len(legal_indices)))
        chosen = legal_indices[pick_pos]
        elapsed = time.perf_counter() - t0
        level = "L0" if len(legal_indices) <= 1 else "L1"
        return chosen, SearchDiagnostics(
            level=level,
            elapsed_s=elapsed,
            simulations=0,
            num_worlds=0,
            ess=0.0,
            num_infoset_nodes=0,
            top1_prior=1.0 / float(max(len(legal_indices), 1)),
            q_gap=0.0,
            top_candidates=[
                {
                    "action_idx": chosen,
                    "action_sig": legal_sigs[pick_pos],
                    "visits": 0.0,
                    "q_value": 0.0,
                    "prior": round(1.0 / float(max(len(legal_indices), 1)), 6),
                }
            ],
            chosen_action=chosen,
            num_legal=len(legal_indices),
            observer_seat=observer_seat,
        )


class PolicyOnlyAgent(BaseAgent):
    """Pure `UniCardLM` + `ArgmaxVal*` agent (single root forward, zero tree search)."""

    def __init__(
        self,
        model: UniCardLM,
        *,
        device: Optional[str | torch.device] = None,
        mode: str = "argmax_val_star",
        prior_threshold: float = 0.05,
        temperature: float = 1.0,
        utility_spec: Optional[UtilitySpec] = None,
        name: str = "policy_only",
    ) -> None:
        super().__init__(name=name)
        self.model = model
        self.device = resolve_device(device) if device is not None else next(model.parameters()).device
        self.mode = str(mode)
        self.prior_threshold = float(prior_threshold)
        self.temperature = float(temperature)
        self.utility_spec = utility_spec if utility_spec is not None else UtilitySpec(mode="linear")

    def select_action(
        self,
        env: VectorizedUniGameEnv,
        slot_idx: int,
        batch_view: Mapping[str, Any],
        *,
        is_unseen_rule: bool = False,
    ) -> tuple[int, Optional[SearchDiagnostics]]:
        t0 = time.perf_counter()
        s = int(slot_idx)
        num_legal = _safe_int_item(batch_view["num_legal"], s)
        observer_seat = _safe_int_item(batch_view["current_seat"], s)
        legal_indices, legal_sigs = _extract_legal_actions(
            batch_view["legal_mask"][s],
            num_legal,
            batch_view.get("action_signatures")[s] if "action_signatures" in batch_view else None,
        )
        if len(legal_indices) <= 1:
            chosen = legal_indices[0]
            return chosen, SearchDiagnostics(
                level="L0",
                elapsed_s=time.perf_counter() - t0,
                simulations=0,
                num_worlds=0,
                ess=0.0,
                num_infoset_nodes=0,
                top1_prior=1.0,
                q_gap=1.0,
                chosen_action=chosen,
                num_legal=len(legal_indices),
                observer_seat=observer_seat,
            )

        t_fwd0 = time.perf_counter()
        single_batch = _slice_single_root_batch(batch_view, s, self.device)
        with torch.no_grad():
            out = self.model.infer_root(single_batch, utility_spec=self.utility_spec)
            chosen_t = UniCardLM.select_action(
                out,
                mode=self.mode,
                temperature=self.temperature,
                prior_threshold=self.prior_threshold,
            )
        fwd_s = time.perf_counter() - t_fwd0
        chosen = int(chosen_t[0].item())
        if chosen not in legal_indices:
            chosen = legal_indices[0]

        top1_prior = 1.0 / float(len(legal_indices))
        if out.full_policy_probs is not None:
            fp = out.full_policy_probs[0].detach().cpu().float().numpy()
            legal_p = [float(fp[i]) for i in legal_indices if i < fp.shape[0]]
            if legal_p:
                top1_prior = max(legal_p)

        return chosen, SearchDiagnostics(
            level="L1",
            elapsed_s=time.perf_counter() - t0,
            simulations=0,
            num_worlds=0,
            ess=0.0,
            num_infoset_nodes=1,
            top1_prior=top1_prior,
            q_gap=0.0,
            chosen_action=chosen,
            num_legal=len(legal_indices),
            observer_seat=observer_seat,
            root_forward_s=fwd_s,
        )


class ISMCTSAgent(BaseAgent):
    """Full 0~9s Anytime Belief-Guided Information-Set MCTS agent."""

    def __init__(
        self,
        model: UniCardLM,
        fast_leaf: FastLeafHead,
        *,
        budget_config: Optional[SearchBudgetConfig] = None,
        utility_spec: Optional[UtilitySpec] = None,
        device: Optional[str | torch.device] = None,
        name: str = "ismcts",
    ) -> None:
        super().__init__(name=name)
        self.searcher = AnytimeISMCTSSearcher(
            model,
            fast_leaf,
            budget_config=budget_config,
            utility_spec=utility_spec,
            device=device,
        )

    @property
    def budget_config(self) -> SearchBudgetConfig:
        return self.searcher.config

    def reset(self) -> None:
        self.searcher.reset_tracker()

    def select_action(
        self,
        env: VectorizedUniGameEnv,
        slot_idx: int,
        batch_view: Mapping[str, Any],
        *,
        is_unseen_rule: bool = False,
    ) -> tuple[int, Optional[SearchDiagnostics]]:
        return self.searcher.search(
            env,
            slot_idx=slot_idx,
            batch_view=batch_view,
            is_unseen_rule=is_unseen_rule,
        )


def load_agent_from_checkpoint(
    path: Optional[str | Path] = None,
    *,
    agent_type: str = "ismcts",
    device: str | torch.device = "auto",
    preset: str = "tiny",
    budget_config: Optional[SearchBudgetConfig] = None,
    utility_spec: Optional[UtilitySpec] = None,
    seed: int = 42,
    name: Optional[str] = None,
    policy_mode: str = "argmax_val_star",
    prior_threshold: float = 0.05,
) -> tuple[BaseAgent, dict[str, Any]]:
    """Convenience factory returning `(agent, load_meta)`."""
    kind = agent_type.strip().lower()
    if kind in ("random", "random_legal"):
        agent: BaseAgent = RandomLegalAgent(seed=seed, name=name or "random")
        return agent, {"agent_type": "random", "source": "random", "checkpoint_path": None}

    model, fast_leaf, meta = load_models_from_checkpoint(
        path,
        device=device,
        preset=preset,
        eval_mode=True,
    )
    meta["agent_type"] = kind
    if kind in ("policy", "policy_only"):
        agent = PolicyOnlyAgent(
            model,
            device=resolve_device(device),
            mode=policy_mode,
            prior_threshold=prior_threshold,
            utility_spec=utility_spec,
            name=name or "policy_only",
        )
        return agent, meta
    if kind in ("ismcts", "is_mcts", "search"):
        agent = ISMCTSAgent(
            model,
            fast_leaf,
            budget_config=budget_config,
            utility_spec=utility_spec,
            device=resolve_device(device),
            name=name or "ismcts",
        )
        return agent, meta
    raise ValueError(
        f"Unknown agent_type={agent_type!r}; expected 'random', 'policy_only', or 'ismcts'"
    )


__all__ = [
    "BaseAgent",
    "ISMCTSAgent",
    "PolicyOnlyAgent",
    "RandomLegalAgent",
    "load_agent_from_checkpoint",
    "load_models_from_checkpoint",
    "resolve_device",
]
