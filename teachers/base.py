"""Abstract base class and airtight legality guard for external black-box teachers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from teachers.obs_decoder import DecodedObservation, decode_slot_observation


@dataclass(frozen=True, slots=True)
class TeacherAction:
    action_idx: int
    score: float = 0.0
    source: str = ""


def extract_legal_indices(views: Mapping[str, Any], slot_idx: int) -> list[int]:
    """Returns all valid action indices for `slot_idx` from `legal_mask` / `num_legal`."""
    lm = views["legal_mask"][slot_idx]
    if hasattr(lm, "detach"):
        lm_np = lm.detach().cpu().numpy()
    else:
        lm_np = np.asarray(lm)
    nz = np.flatnonzero(lm_np > 0)
    if nz.size > 0:
        return [int(x) for x in nz.tolist()]
    nl = int(views["num_legal"][slot_idx]) if "num_legal" in views else 1
    return list(range(max(1, nl)))


class ExternalTeacher(ABC):
    """Base interface for all external neural & domain-expert teachers.

    Guarantees 100% legal action output via built-in legality verification & safe fallback.
    """

    name: str = "external_teacher"
    supported_rules: tuple[str, ...] = ()
    is_neural: bool = False
    is_weights_loaded: bool = False

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "supported_rules": list(self.supported_rules),
            "is_neural": bool(self.is_neural),
            "is_weights_loaded": bool(self.is_weights_loaded),
        }

    @abstractmethod
    def _select_action_impl(
        self,
        views: Mapping[str, Any],
        slot_idx: int,
        *,
        rule_name: str,
        decoded: DecodedObservation,
    ) -> int:
        """Subclass decision logic returning a legal action index."""

    def select_action(
        self,
        views: Mapping[str, Any],
        slot_idx: int,
        *,
        rule_name: str = "",
        decoded: Optional[DecodedObservation] = None,
    ) -> int:
        """Selects a guaranteed-legal action index for `slot_idx`."""
        legal_ids = extract_legal_indices(views, slot_idx)
        if not legal_ids:
            return 0
        if len(legal_ids) == 1:
            return legal_ids[0]

        legal_set = set(legal_ids)
        try:
            dec = decoded if decoded is not None else decode_slot_observation(views, slot_idx)
            if not dec.legal_actions:
                return legal_ids[0]
            if len(dec.legal_actions) == 1:
                idx = int(dec.legal_actions[0].action_idx)
                return idx if idx in legal_set else legal_ids[0]
            chosen = int(self._select_action_impl(views, slot_idx, rule_name=rule_name, decoded=dec))
            if chosen in legal_set:
                return chosen
        except Exception:
            pass
        return legal_ids[0]

    def select_action_batch(
        self,
        views: Mapping[str, Any],
        slot_indices: Sequence[int],
        *,
        rule_names: Sequence[str] | str = "",
    ) -> list[int]:
        """Batch wrapper calling `select_action` for each requested slot index."""
        out: list[int] = []
        is_str = isinstance(rule_names, str)
        for i, slot_idx in enumerate(slot_indices):
            rname = rule_names if is_str else (rule_names[i] if i < len(rule_names) else "")
            out.append(self.select_action(views, int(slot_idx), rule_name=rname))
        return out
