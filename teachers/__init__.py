"""External Multi-Model Teacher Library (`teachers/`).

Provides lossless `permute_symmetry=True`-safe observation decoding and external expert/neural
teachers (`DouZeroResNetTeacher`, `DanLMTeacher`, `DoudizhuHeuristicPro`, `MahjongShantenExpert`,
`HoldemEquityExpert`, `ClimbingTrickExpert`, and `ExternalTeacherRegistry`).
"""

from teachers.base import ExternalTeacher, TeacherAction, extract_legal_indices
from teachers.danlm_teacher import DanLMTeacher, GuandanExpertPolicy
from teachers.domain_experts import (
    ClimbingTrickExpert,
    DoudizhuHeuristicPro,
    HoldemEquityExpert,
    MahjongShantenExpert,
)
from teachers.douzero_teacher import DouZeroResNetTeacher
from teachers.obs_decoder import (
    CardInfo,
    DecodedAction,
    DecodedEvent,
    DecodedObservation,
    StaticPrefixInfo,
    clear_prefix_cache,
    decode_slot_observation,
)
from teachers.registry import ExternalTeacherRegistry

__all__ = [
    "CardInfo",
    "ClimbingTrickExpert",
    "DanLMTeacher",
    "DecodedAction",
    "DecodedEvent",
    "DecodedObservation",
    "DouZeroResNetTeacher",
    "DoudizhuHeuristicPro",
    "ExternalTeacher",
    "ExternalTeacherRegistry",
    "GuandanExpertPolicy",
    "HoldemEquityExpert",
    "MahjongShantenExpert",
    "StaticPrefixInfo",
    "TeacherAction",
    "clear_prefix_cache",
    "decode_slot_observation",
    "extract_legal_indices",
]
