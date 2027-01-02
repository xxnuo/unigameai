"""External Teacher Registry & Rule Router (strictly isolated from `UniCardLM`).

Auto-discovers available external neural weights (`DouZero-ResNet`, `DanLM_v1`) and pairs them
with fast domain experts (`DoudizhuHeuristicPro`, `MahjongShantenExpert`, `HoldemEquityExpert`,
`ClimbingTrickExpert`), providing a clean single entry point for league sparring, demo recording,
and benchmark evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import torch

from teachers.base import ExternalTeacher
from teachers.danlm_teacher import DanLMTeacher
from teachers.domain_experts import (
    ClimbingTrickExpert,
    DoudizhuHeuristicPro,
    HoldemEquityExpert,
    MahjongShantenExpert,
)
from teachers.douzero_teacher import DouZeroResNetTeacher
from teachers.obs_decoder import DecodedObservation, decode_slot_observation

_DOUDIZHU_RULES = (
    "doudizhu_54",
    "doudizhu_huanle_54",
    "doudizhu_noshuffle_54",
    "doudizhu_2p_46",
    "doudizhu_laizi_54",
)
_MAHJONG_RULES = ("mahjong_136", "mahjong_sichuan_108")
_HOLDEM_RULES = ("texas_holdem_nlh_52",)
_GUANDAN_RULES = ("guandan_108",)
_CLIMBING_TRICK_RULES = ("tractor_108", "gouji_216", "baohuang_216")


def _normalize_rule_name(rule_name: str) -> str:
    s = str(rule_name).strip()
    if s.endswith(".ts"):
        s = s[:-3]
    elif s.endswith(".ugbc"):
        s = s[:-5]
    return Path(s).name if ("/" in s or "\\" in s) else s


class ExternalTeacherRegistry:
    """Routes external `rule_name` -> strongest available external teacher.

    NOTE: `rule_name` is ONLY consumed here inside the external teacher layer and is NEVER passed
    into `UniCardLM` tensors or training trajectories (preserving Zero Game-ID architecture).
    """

    def __init__(
        self,
        *,
        device: Optional[str | torch.device] = None,
        douzero_repo_dir: Optional[str | Path] = None,
        danlm_ckpt_path: Optional[str | Path] = None,
        enable_neural_teachers: bool = True,
        enabled_teachers: Optional[Iterable[str]] = None,
        disabled_teachers: Optional[Iterable[str]] = None,
    ) -> None:
        self.device = torch.device(device if device is not None else "cpu")
        self._enabled_set = set(enabled_teachers) if enabled_teachers is not None else None
        self._disabled_set = set(disabled_teachers) if disabled_teachers is not None else set()

        # Domain experts (always cheap to instantiate)
        self.ddz_heuristic = DoudizhuHeuristicPro()
        self.mahjong_expert = MahjongShantenExpert()
        self.holdem_expert = HoldemEquityExpert()
        self.climbing_expert = ClimbingTrickExpert()

        # Neural external teachers (auto-discover weights; zero-crash fallback if absent)
        if enable_neural_teachers and self._is_teacher_allowed("douzero_resnet"):
            self.douzero_teacher: Optional[DouZeroResNetTeacher] = DouZeroResNetTeacher(
                repo_dir=douzero_repo_dir, device=self.device
            )
        else:
            self.douzero_teacher = None

        if enable_neural_teachers and self._is_teacher_allowed("danlm_v1"):
            self.danlm_teacher: Optional[DanLMTeacher] = DanLMTeacher(
                ckpt_path=danlm_ckpt_path, device=self.device
            )
        else:
            self.danlm_teacher = None

        # Rule -> primary teacher mapping
        self._rule_map: dict[str, ExternalTeacher] = {}
        self._build_rule_map()

    def _is_teacher_allowed(self, name: str) -> bool:
        if name in self._disabled_set:
            return False
        if self._enabled_set is not None and name not in self._enabled_set:
            return False
        return True

    def _build_rule_map(self) -> None:
        self._rule_map.clear()

        # Doudizhu family
        ddz_primary: ExternalTeacher = self.climbing_expert
        if self.douzero_teacher is not None and self._is_teacher_allowed(self.douzero_teacher.name):
            ddz_primary = self.douzero_teacher
        elif self._is_teacher_allowed(self.ddz_heuristic.name):
            ddz_primary = self.ddz_heuristic
        for r in _DOUDIZHU_RULES:
            self._rule_map[r] = ddz_primary

        # Guandan
        gd_primary: ExternalTeacher = self.climbing_expert
        if self.danlm_teacher is not None and self._is_teacher_allowed(self.danlm_teacher.name):
            gd_primary = self.danlm_teacher
        for r in _GUANDAN_RULES:
            self._rule_map[r] = gd_primary

        # Mahjong
        if self._is_teacher_allowed(self.mahjong_expert.name):
            for r in _MAHJONG_RULES:
                self._rule_map[r] = self.mahjong_expert

        # Holdem
        if self._is_teacher_allowed(self.holdem_expert.name):
            for r in _HOLDEM_RULES:
                self._rule_map[r] = self.holdem_expert

        # Climbing / Trick-taking
        for r in _CLIMBING_TRICK_RULES:
            self._rule_map[r] = self.climbing_expert

    def register_rule(self, rule_name: str, teacher: ExternalTeacher) -> None:
        self._rule_map[_normalize_rule_name(rule_name)] = teacher

    def has_dedicated_teacher(self, rule_name: str) -> bool:
        """Returns True iff `rule_name` has an explicitly registered strong domain/neural teacher.

        Unregistered games (e.g. procedural Fuzzer variants, gomoku, blackjack, UNO) MUST NOT
        silently receive a mismatched heuristic fallback during RL sparring or BC supervision.
        """
        key = _normalize_rule_name(rule_name)
        if not key:
            return False
        if key in self._rule_map:
            return True
        if any(tag in key for tag in ("doudizhu", "guandan", "mahjong", "holdem", "poker_nlh")):
            return True
        return False

    def get_teacher_for_rule(
        self, rule_name: str, *, allow_fallback: bool = True
    ) -> Optional[ExternalTeacher]:
        key = _normalize_rule_name(rule_name)
        teacher = self._rule_map.get(key)
        if teacher is not None:
            return teacher
        # Prefix / substring heuristics for variant rule names of known families
        if "doudizhu" in key:
            return self._rule_map.get("doudizhu_54", self.ddz_heuristic)
        if "guandan" in key:
            return self._rule_map.get("guandan_108", self.climbing_expert)
        if "mahjong" in key:
            return self._rule_map.get("mahjong_136", self.mahjong_expert)
        if "holdem" in key or "poker_nlh" in key:
            return self._rule_map.get("texas_holdem_nlh_52", self.holdem_expert)
        return self.climbing_expert if allow_fallback else None

    def select_action(
        self,
        rule_name: str,
        views: Mapping[str, Any],
        slot_idx: int,
        *,
        decoded: Optional[DecodedObservation] = None,
    ) -> int:
        teacher = self.get_teacher_for_rule(rule_name)
        return teacher.select_action(views, slot_idx, rule_name=_normalize_rule_name(rule_name), decoded=decoded)

    def select_action_batch(
        self,
        rule_names: Sequence[str] | str,
        views: Mapping[str, Any],
        slot_indices: Sequence[int],
    ) -> list[int]:
        is_str = isinstance(rule_names, str)
        out: list[int] = []
        for i, slot_idx in enumerate(slot_indices):
            rname = rule_names if is_str else (rule_names[i] if i < len(rule_names) else "")
            out.append(self.select_action(rname, views, int(slot_idx)))
        return out

    def describe(self) -> dict[str, Any]:
        teachers: list[ExternalTeacher] = [
            self.ddz_heuristic,
            self.mahjong_expert,
            self.holdem_expert,
            self.climbing_expert,
        ]
        if self.douzero_teacher is not None:
            teachers.insert(0, self.douzero_teacher)
        if self.danlm_teacher is not None:
            teachers.insert(1, self.danlm_teacher)
        return {
            "teachers": {t.name: t.describe() for t in teachers},
            "routes": {r: t.name for r, t in sorted(self._rule_map.items())},
        }

    def summary(self) -> str:
        lines = ["ExternalTeacherRegistry status:"]
        desc = self.describe()
        for tname, info in desc["teachers"].items():
            kind = (
                "NEURAL(loaded)"
                if info["is_neural"] and info["is_weights_loaded"]
                else ("NEURAL(fallback)" if info["is_neural"] else "EXPERT")
            )
            lines.append(f"  - {tname}: {kind} -> rules={info['supported_rules']}")
        return "\n".join(lines)
