"""Unified lightweight bridge to `vm/python/unigame_vm.py` and repository rule assets.

Shared by `fuzzer`, `model`, `train`, and `search` so every package locates the VM cdylib,
14 canonical `.ts` games, and `.ugbc v2` cache directory without duplicating `sys.path` hacks.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
from typing import Any, Optional

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
VM_DIR: Path = REPO_ROOT / "vm"
VM_PYTHON_DIR: Path = VM_DIR / "python"
GAMES_DIR: Path = VM_DIR / "games"
DEFAULT_UGBC_CACHE_DIR: Path = REPO_ROOT / ".tmp" / "scratch" / "ugbc_cache"

if str(VM_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(VM_PYTHON_DIR))

import unigame_vm as _unigame_vm  # noqa: E402
from unigame_vm import (  # noqa: E402
    ACTION_TOKEN_STRIDE,
    BELIEF_NUM_CONTAINERS,
    FAST_LEAF_FEATURE_DIM,
    FUSED_FLAG_ALL,
    FUSED_FLAG_BELIEF,
    FUSED_FLAG_LEAF,
    FUSED_FLAG_META,
    MAX_SEATS,
    MAX_TYPES,
    NUM_VALUE_BUCKETS,
    SYMLOG_51_CENTERS,
    TERM_NONE,
    TERM_NORMAL,
    TERM_TRUNCATED_MAX_STEPS,
    TOK_BLK_HALT,
    TOK_EOS_ACTION,
    TOK_EVT_STEP,
    TOK_HIDDEN_ZONE_ANCHOR,
    TOK_INT_POS_BASE,
    TOK_MODE_TERMINAL,
    TOK_SEAT_ANCHOR,
    TOK_SEAT_KNOWN_PRIVATE_CARDS,
    TOK_SEAT_PUBLIC_CARDS,
    VOCAB_SIZE,
    AsyncDoubleBufferedEnv,
    CompiledGameRule,
    MultiRuleVectorizedEnv,
    UniGameLib,
    VectorizedUniGameEnv,
)

_LIB_LOCK = threading.Lock()
_DEFAULT_LIB: Optional[UniGameLib] = None


def import_unigame_vm():
    """Returns the imported `unigame_vm` module."""
    return _unigame_vm


def get_vm_lib(lib_path: Optional[str | Path] = None) -> UniGameLib:
    """Returns a process-wide cached `UniGameLib` for the default path, or loads an explicit path."""
    if lib_path is not None:
        return UniGameLib(lib_path)
    global _DEFAULT_LIB
    with _LIB_LOCK:
        if _DEFAULT_LIB is None:
            _DEFAULT_LIB = UniGameLib()
        return _DEFAULT_LIB


def list_canonical_game_paths() -> list[Path]:
    """Returns sorted paths to all canonical `.ts` game rules in `vm/games/`."""
    return sorted(GAMES_DIR.glob("*.ts"))


def canonical_game_names() -> list[str]:
    """Returns sorted canonical game stems (e.g., `doudizhu_54`, `mahjong_136`, ...)."""
    return [p.stem for p in list_canonical_game_paths()]


def compile_rule_spec(
    spec: dict[str, Any] | str,
    *,
    virtual_name: str = "fuzzer_rule.json",
    bridge: Optional[UniGameLib] = None,
) -> CompiledGameRule:
    """Compiles a Raw IR JSON `RuleSpec` dict or JSON string directly into a `CompiledGameRule`."""
    payload = spec if isinstance(spec, str) else json.dumps(spec, separators=(",", ":"))
    return CompiledGameRule(payload, virtual_name=virtual_name, bridge=bridge or get_vm_lib())


def load_ugbc_bytes(
    raw: bytes | bytearray,
    *,
    virtual_name: str = "rule.ugbc",
    bridge: Optional[UniGameLib] = None,
) -> CompiledGameRule:
    """Loads compiled `.ugbc` binary bytecode directly into a `CompiledGameRule`."""
    return CompiledGameRule(bytes(raw), virtual_name=virtual_name, bridge=bridge or get_vm_lib())


__all__ = [
    "REPO_ROOT",
    "VM_DIR",
    "VM_PYTHON_DIR",
    "GAMES_DIR",
    "DEFAULT_UGBC_CACHE_DIR",
    "import_unigame_vm",
    "get_vm_lib",
    "list_canonical_game_paths",
    "canonical_game_names",
    "compile_rule_spec",
    "load_ugbc_bytes",
    "UniGameLib",
    "CompiledGameRule",
    "VectorizedUniGameEnv",
    "MultiRuleVectorizedEnv",
    "AsyncDoubleBufferedEnv",
    "VOCAB_SIZE",
    "MAX_TYPES",
    "MAX_SEATS",
    "ACTION_TOKEN_STRIDE",
    "BELIEF_NUM_CONTAINERS",
    "FAST_LEAF_FEATURE_DIM",
    "NUM_VALUE_BUCKETS",
    "SYMLOG_51_CENTERS",
    "TERM_NONE",
    "TERM_NORMAL",
    "TERM_TRUNCATED_MAX_STEPS",
    "FUSED_FLAG_META",
    "FUSED_FLAG_BELIEF",
    "FUSED_FLAG_LEAF",
    "FUSED_FLAG_ALL",
    "TOK_INT_POS_BASE",
    "TOK_EVT_STEP",
    "TOK_EOS_ACTION",
    "TOK_BLK_HALT",
    "TOK_MODE_TERMINAL",
    "TOK_SEAT_ANCHOR",
    "TOK_SEAT_PUBLIC_CARDS",
    "TOK_HIDDEN_ZONE_ANCHOR",
    "TOK_SEAT_KNOWN_PRIVATE_CARDS",
]
