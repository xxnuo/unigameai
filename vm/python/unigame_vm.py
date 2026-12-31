#!/usr/bin/env python3
"""Zero-Copy C-ABI Batch Tensor Bridge for `unigame-vm` (`|V| = 1024`, Phase 2A fused & multi-rule engine).

Directly shares contiguous `ctypes` / `NumPy` / `PyTorch` (`torch.frombuffer`) memory
with `libunigame_vm` (`rayon` multi-core parallel execution, `.ugbc` zero-JS binary bytecode,
`UGST` state snapshots, per-seat incremental FOSG tokenization, fused single-barrier
`encode_all` / `step_and_encode`, and heterogeneous `MultiRuleVectorizedEnv` mixing):
  - `obs_tokens`:              `uint16  [B, max_seq_len]` in `0..1024`
  - `obs_lens`:                `uint16  [B]`
  - `prefix_lens`:             `uint16  [B]` (Static Prefix KV-Cache & L_NTP boundary)
  - `history_lens`:            `uint16  [B]` (Event history section length)
  - `decision_lens`:           `uint16  [B]` (Current Decision Frame span)
  - `history_ntp_starts`:      `uint16  [B]` (Exact index of first `TOK_EVT_STEP`, skipping truncation header)
  - `history_ntp_ends`:        `uint16  [B]` (`== prefix_lens + history_lens`, end of L_NTP history span)
  - `seat_anchor_pos`:         `int16   [B, 10]` (`[TOK_SEAT_ANCHOR]` gather offsets, `-1` if unused)
  - `hidden_zone_anchor_pos`:  `int16   [B, 3]` (`[TOK_HIDDEN_ZONE_ANCHOR]` offsets for Source/Aux0/Aux1)
  - `action_tokens`:           `uint16  [B, max_actions, 40]` in `0..1024` (zero-truncation up to 14 pairs)
  - `action_token_lens`:       `uint8   [B, max_actions]` (`<= 39`, exact non-pad token length per action)
  - `legal_mask`:              `uint8   [B, max_actions]` (`1` = legal, `0` = pad)
  - `num_legal`:               `uint16  [B]`
  - `choice_factors`:          `uint16  [B]` (unclamped branching factor K_t)
  - `action_macro_buckets`:    `uint8   [B, max_actions]` (Stage-1 macro family bucket)
  - `action_declared_keys`:    `int16   [B, max_actions]` (Stage-2 primary rank / option key)
  - `action_signatures`:       `uint64  [B, max_actions]` (deterministic 64-bit action hash)
  - `infoset_keys`:            `uint64  [B]` (zero-cheat FOSG 64-bit information-set hash)
  - `belief_targets`:          `uint8   [B, 13, 128]` (Sinkhorn L_Belief hidden count matrix)
  - `hidden_capacities`:       `uint16  [B, 13]` (Sinkhorn container capacities, 100% identical to anchors)
  - `unseen_counts`:           `uint8   [B, 128]` (Sinkhorn unseen copies per card token)
  - `leaf_features`:           `float32 [B, 64]` (`< 0.5M` Fast Leaf Head state & relative-root delta features)
  - `current_seat`:            `uint8   [B]`
  - `rule_indices`:            `uint16  [B]` (active rule slot index in `rule_pool`)
  - `rule_num_seats`:          `uint8   [B]` (active rule seat count `2..=10`)
  - `episode_ids`:             `uint64  [B]` (active trajectory ID of encoded observation)
  - `acted_episode_ids`:       `uint64  [B]` (trajectory ID of the step just executed before auto_reset)
  - `prev_actors`:             `uint8   [B]` (acting seat of the step just executed)
  - `terminal_flags`:          `uint8   [B]` (`0=TERM_NONE, 1=TERM_NORMAL, 2=TERM_TRUNCATED_MAX_STEPS`)
  - `last_event_tokens`:       `uint16  [B, 40]` (lossless NTP event tokens of executed move even across auto_reset)
  - `last_event_lens`:         `uint8   [B]`
  - `rewards`:                 `float32 [B, 10]` (idempotent zero-sum terminal `net_delta`)
  - `value_bucket_lo`:         `uint8   [B, 10]` (51-bucket symlog Two-Hot lower bucket index)
  - `value_bucket_hi`:         `uint8   [B, 10]` (51-bucket symlog Two-Hot upper bucket index)
  - `value_bucket_hi_weight`:  `float32 [B, 10]` (51-bucket symlog Two-Hot upper interpolation weight)
  - `unit_stakes`:             `float32 [B]` (`rule.spec.money.ante.max(1)` normalization denominator)
  - `dones`:                   `uint8   [B]`
  - `winning_group`:           `int8    [B]`
"""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
from ctypes import (
    POINTER,
    Structure,
    c_bool,
    c_float,
    c_int8,
    c_int16,
    c_int32,
    c_size_t,
    c_uint8,
    c_uint16,
    c_uint32,
    c_uint64,
    c_void_p,
)
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Optional

VOCAB_SIZE = 1024
MAX_TYPES = 128
MAX_SEATS = 10
ACTION_TOKEN_STRIDE = 40
BELIEF_NUM_CONTAINERS = 13
FAST_LEAF_FEATURE_DIM = 64
NUM_VALUE_BUCKETS = 51

SYMLOG_51_CENTERS: tuple[float, ...] = (
    -16384.0, -8192.0, -4096.0, -2048.0, -1536.0, -1024.0, -768.0, -512.0, -384.0, -256.0, -192.0,
    -128.0, -96.0, -64.0, -48.0, -32.0, -24.0, -16.0, -12.0, -8.0, -6.0, -4.0, -3.0, -2.0, -1.0,
    0.0,
    1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0,
    256.0, 384.0, 512.0, 768.0, 1024.0, 1536.0, 2048.0, 4096.0, 8192.0, 16384.0,
)

TERM_NONE = 0
TERM_NORMAL = 1
TERM_TRUNCATED_MAX_STEPS = 2

FUSED_FLAG_META = 1
FUSED_FLAG_BELIEF = 2
FUSED_FLAG_LEAF = 4
FUSED_FLAG_ALL = FUSED_FLAG_META | FUSED_FLAG_BELIEF | FUSED_FLAG_LEAF

TOK_INT_POS_BASE = 128
TOK_EVT_STEP = 650
TOK_EOS_ACTION = 654
TOK_BLK_HALT = 710
TOK_MODE_TERMINAL = 747
TOK_SEAT_ANCHOR = 759
TOK_SEAT_PUBLIC_CARDS = 760
TOK_HIDDEN_ZONE_ANCHOR = 762
TOK_SEAT_KNOWN_PRIVATE_CARDS = 818


class FusedEncodePtrs(Structure):
    """`#[repr(C)]` mirror of Rust `unigame_vm::ffi::FusedEncodePtrs`."""

    _fields_ = [
        ("out_obs_tokens", POINTER(c_uint16)),
        ("out_obs_lens", POINTER(c_uint16)),
        ("out_action_tokens", POINTER(c_uint16)),
        ("out_action_token_lens", POINTER(c_uint8)),
        ("out_legal_mask", POINTER(c_uint8)),
        ("out_num_legal", POINTER(c_uint16)),
        ("out_current_seat", POINTER(c_uint8)),
        ("out_episode_ids", POINTER(c_uint64)),
        ("out_rule_indices", POINTER(c_uint16)),
        ("out_rule_num_seats", POINTER(c_uint8)),
        ("out_prefix_lens", POINTER(c_uint16)),
        ("out_history_lens", POINTER(c_uint16)),
        ("out_decision_lens", POINTER(c_uint16)),
        ("out_history_ntp_starts", POINTER(c_uint16)),
        ("out_history_ntp_ends", POINTER(c_uint16)),
        ("out_seat_anchor_pos", POINTER(c_int16)),
        ("out_hidden_zone_anchor_pos", POINTER(c_int16)),
        ("out_action_macro_buckets", POINTER(c_uint8)),
        ("out_action_declared_keys", POINTER(c_int16)),
        ("out_action_signatures", POINTER(c_uint64)),
        ("out_infoset_keys", POINTER(c_uint64)),
        ("out_choice_factors", POINTER(c_uint16)),
        ("out_belief_targets", POINTER(c_uint8)),
        ("out_hidden_capacities", POINTER(c_uint16)),
        ("out_unseen_counts", POINTER(c_uint8)),
        ("out_leaf_features", POINTER(c_float)),
    ]


class FusedStepPtrs(Structure):
    """`#[repr(C)]` mirror of Rust `unigame_vm::ffi::FusedStepPtrs`."""

    _fields_ = [
        ("out_rewards", POINTER(c_float)),
        ("out_dones", POINTER(c_uint8)),
        ("out_winning_group", POINTER(c_int8)),
        ("out_episode_ids", POINTER(c_uint64)),
        ("out_prev_actors", POINTER(c_uint8)),
        ("out_terminal_flags", POINTER(c_uint8)),
        ("out_last_event_tokens", POINTER(c_uint16)),
        ("out_last_event_lens", POINTER(c_uint8)),
        ("out_value_bucket_lo", POINTER(c_uint8)),
        ("out_value_bucket_hi", POINTER(c_uint8)),
        ("out_value_bucket_hi_weight", POINTER(c_float)),
        ("out_unit_stakes", POINTER(c_float)),
    ]


def _locate_cdylib(explicit_path: Optional[str | Path] = None) -> Path:
    if explicit_path is not None:
        p = Path(explicit_path).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"libunigame_vm not found at {p}")

    vm_dir = Path(__file__).resolve().parent.parent
    ext = ".dylib" if sys.platform == "darwin" else (".dll" if os.name == "nt" else ".so")
    prefix = "" if os.name == "nt" else "lib"
    lib_name = f"{prefix}unigame_vm{ext}"

    candidates = [
        vm_dir / "target" / "release" / lib_name,
        vm_dir / "target" / "debug" / lib_name,
    ]
    cargo_target_env = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target_env:
        candidates.insert(0, Path(cargo_target_env) / "release" / lib_name)

    cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "targets"
    if cargo_home.is_dir():
        for sub in sorted(cargo_home.glob("unigame-vm-*/release/" + lib_name)):
            candidates.insert(0, sub)

    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Could not locate {lib_name}; run `cargo build --release --lib` first.")


def _precompile_ts_via_cli(ts_path: Path) -> bytes:
    """Compiles a `.ts` rule into `.ugbc` bytes via `unigame-vm compile-ugbc` when `libunigame_vm`
    is built in lean zero-JS production mode (`--no-default-features`)."""
    vm_dir = Path(__file__).resolve().parent.parent
    repo_root = vm_dir.parent
    cache_dir = repo_root / ".tmp" / "scratch" / "ugbc_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ugbc_path = cache_dir / f"{ts_path.stem}.ugbc"

    ts_mtime = ts_path.stat().st_mtime
    if not ugbc_path.is_file() or ugbc_path.stat().st_mtime < ts_mtime:
        exe_name = "unigame-vm.exe" if os.name == "nt" else "unigame-vm"
        cli_candidates = [
            vm_dir / "target" / "release" / exe_name,
            vm_dir / "target" / "debug" / exe_name,
        ]
        cargo_target_env = os.environ.get("CARGO_TARGET_DIR")
        if cargo_target_env:
            cli_candidates.insert(0, Path(cargo_target_env) / "release" / exe_name)
        cli_bin = next((c for c in cli_candidates if c.is_file()), None)
        if cli_bin is None:
            raise RuntimeError(
                f"Lean zero-JS libunigame_vm cannot compile {ts_path.name} directly and CLI binary "
                f"`unigame-vm` was not found to precompile `.ugbc`."
            )
        subprocess.run(
            [str(cli_bin), "compile-ugbc", str(ts_path), "--out", str(cache_dir)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=30,
        )
    return ugbc_path.read_bytes()


class UniGameLib:
    def __init__(self, lib_path: Optional[str | Path] = None) -> None:
        self.path = _locate_cdylib(lib_path)
        lib = ctypes.CDLL(str(self.path))

        lib.unigame_rule_compile_file.argtypes = [POINTER(c_uint8), c_size_t, POINTER(c_uint8), c_size_t]
        lib.unigame_rule_compile_file.restype = c_void_p

        lib.unigame_rule_compile_source.argtypes = [
            POINTER(c_uint8), c_size_t, POINTER(c_uint8), c_size_t, POINTER(c_uint8), c_size_t
        ]
        lib.unigame_rule_compile_source.restype = c_void_p

        lib.unigame_rule_load_bytes.argtypes = [
            POINTER(c_uint8), c_size_t, POINTER(c_uint8), c_size_t, POINTER(c_uint8), c_size_t
        ]
        lib.unigame_rule_load_bytes.restype = c_void_p

        lib.unigame_rule_to_ugbc.argtypes = [
            c_void_p, c_bool, POINTER(c_uint8), c_size_t, POINTER(c_uint8), c_size_t
        ]
        lib.unigame_rule_to_ugbc.restype = c_size_t

        lib.unigame_rule_num_seats.argtypes = [c_void_p]
        lib.unigame_rule_num_seats.restype = c_uint8

        lib.unigame_rule_num_types.argtypes = [c_void_p]
        lib.unigame_rule_num_types.restype = c_uint16

        lib.unigame_rule_total_cards.argtypes = [c_void_p]
        lib.unigame_rule_total_cards.restype = c_uint16

        lib.unigame_rule_checksum64.argtypes = [c_void_p]
        lib.unigame_rule_checksum64.restype = c_uint64

        lib.unigame_rule_probe.argtypes = [c_void_p, POINTER(c_float)]
        lib.unigame_rule_probe.restype = None

        lib.unigame_rule_free.argtypes = [c_void_p]
        lib.unigame_rule_free.restype = None

        lib.unigame_batch_create.argtypes = [c_void_p, c_size_t, c_uint64, c_size_t, c_size_t, c_bool]
        lib.unigame_batch_create.restype = c_void_p

        lib.unigame_multibatch_create.argtypes = [
            POINTER(c_void_p),
            POINTER(c_float),
            c_uint32,
            c_uint32,
            c_uint64,
            c_uint8,
            c_uint8,
        ]
        lib.unigame_multibatch_create.restype = c_void_p

        lib.unigame_batch_configure_caps.argtypes = [c_void_p, c_size_t, c_size_t]
        lib.unigame_batch_configure_caps.restype = c_int32

        lib.unigame_multibatch_upsert_rule.argtypes = [c_void_p, c_uint32, c_void_p, c_float]
        lib.unigame_multibatch_upsert_rule.restype = c_int32

        lib.unigame_batch_get_rule_info.argtypes = [c_void_p, POINTER(c_uint16), POINTER(c_uint8)]
        lib.unigame_batch_get_rule_info.restype = c_int32

        lib.unigame_batch_encode_all.argtypes = [c_void_p, POINTER(FusedEncodePtrs), c_uint32]
        lib.unigame_batch_encode_all.restype = c_int32

        lib.unigame_batch_step_and_encode.argtypes = [
            c_void_p,
            POINTER(c_uint16),
            c_uint8,
            POINTER(FusedStepPtrs),
            POINTER(FusedEncodePtrs),
            c_uint32,
        ]
        lib.unigame_batch_step_and_encode.restype = c_int32

        lib.unigame_batch_reset.argtypes = [c_void_p, c_uint64]
        lib.unigame_batch_reset.restype = None

        lib.unigame_batch_get_episode_ids.argtypes = [c_void_p, POINTER(c_uint64)]
        lib.unigame_batch_get_episode_ids.restype = None

        lib.unigame_batch_encode.argtypes = [
            c_void_p,
            POINTER(c_uint16),
            POINTER(c_uint16),
            POINTER(c_uint16),
            POINTER(c_uint8),
            POINTER(c_uint8),
            POINTER(c_uint16),
            POINTER(c_uint8),
        ]
        lib.unigame_batch_encode.restype = None

        lib.unigame_batch_encode_metadata.argtypes = [
            c_void_p,
            POINTER(c_uint16),
            POINTER(c_uint16),
            POINTER(c_uint16),
            POINTER(c_uint16),
            POINTER(c_uint16),
            POINTER(c_int16),
            POINTER(c_int16),
            POINTER(c_uint8),
            POINTER(c_int16),
            POINTER(c_uint64),
            POINTER(c_uint64),
            POINTER(c_uint16),
        ]
        lib.unigame_batch_encode_metadata.restype = None

        lib.unigame_batch_encode_belief_targets.argtypes = [
            c_void_p,
            POINTER(c_uint8),
            POINTER(c_uint16),
            POINTER(c_uint8),
        ]
        lib.unigame_batch_encode_belief_targets.restype = None

        lib.unigame_batch_encode_leaf_features.argtypes = [
            c_void_p,
            POINTER(c_float),
        ]
        lib.unigame_batch_encode_leaf_features.restype = None

        lib.unigame_batch_extract_leaf_deltas.argtypes = [
            c_void_p,
            c_int8,
            c_void_p,
            c_size_t,
            POINTER(c_uint8),
            c_size_t,
            POINTER(c_float),
            POINTER(c_uint8),
            c_size_t,
        ]
        lib.unigame_batch_extract_leaf_deltas.restype = c_bool

        lib.unigame_batch_save_slot.argtypes = [c_void_p, c_size_t, POINTER(c_uint8), c_size_t]
        lib.unigame_batch_save_slot.restype = c_size_t

        lib.unigame_batch_load_slot.argtypes = [
            c_void_p, c_size_t, POINTER(c_uint8), c_size_t, POINTER(c_uint8), c_size_t
        ]
        lib.unigame_batch_load_slot.restype = c_bool

        lib.unigame_batch_step.argtypes = [
            c_void_p,
            POINTER(c_uint16),
            c_bool,
            POINTER(c_float),
            POINTER(c_uint8),
            POINTER(c_int8),
            POINTER(c_uint64),
            POINTER(c_uint8),
            POINTER(c_uint8),
            POINTER(c_uint16),
            POINTER(c_uint8),
            POINTER(c_uint8),
            POINTER(c_uint8),
            POINTER(c_float),
            POINTER(c_float),
        ]
        lib.unigame_batch_step.restype = None

        lib.unigame_batch_clone_determinize.argtypes = [c_void_p, c_size_t, c_size_t, c_int8, c_uint64]
        lib.unigame_batch_clone_determinize.restype = c_void_p

        lib.unigame_batch_rollout.argtypes = [
            c_void_p,
            c_uint32,
            c_uint64,
            POINTER(c_float),
            POINTER(c_uint32),
            POINTER(c_int8),
        ]
        lib.unigame_batch_rollout.restype = None

        lib.unigame_batch_free.argtypes = [c_void_p]
        lib.unigame_batch_free.restype = None
        self.lib = lib


class CompiledGameRule:
    def __init__(
        self,
        path_or_source: str | Path | bytes | bytearray,
        *,
        virtual_name: Optional[str] = None,
        bridge: Optional[UniGameLib] = None,
    ) -> None:
        self.bridge = bridge or UniGameLib()
        err_buf = (c_uint8 * 2048)()
        if isinstance(path_or_source, (bytes, bytearray)):
            raw_b = bytes(path_or_source)
            nam_b = (virtual_name or "inline.ugbc").encode("utf-8")
            b_arr = (c_uint8 * len(raw_b)).from_buffer_copy(raw_b)
            n_arr = (c_uint8 * len(nam_b)).from_buffer_copy(nam_b)
            ptr = self.bridge.lib.unigame_rule_load_bytes(
                b_arr, len(raw_b), n_arr, len(nam_b), err_buf, len(err_buf)
            )
        elif virtual_name is None and Path(path_or_source).is_file():
            file_path = Path(path_or_source).resolve()
            raw = str(file_path).encode("utf-8")
            arr = (c_uint8 * len(raw)).from_buffer_copy(raw)
            ptr = self.bridge.lib.unigame_rule_compile_file(arr, len(raw), err_buf, len(err_buf))
            if not ptr:
                msg = bytes(err_buf).split(b"\x00", 1)[0].decode("utf-8", errors="replace")
                if "ts-frontend" in msg and file_path.suffix == ".ts":
                    ugbc_bytes = _precompile_ts_via_cli(file_path)
                    nam_b = f"{file_path.stem}.ugbc".encode("utf-8")
                    b_arr = (c_uint8 * len(ugbc_bytes)).from_buffer_copy(ugbc_bytes)
                    n_arr = (c_uint8 * len(nam_b)).from_buffer_copy(nam_b)
                    err_buf = (c_uint8 * 2048)()
                    ptr = self.bridge.lib.unigame_rule_load_bytes(
                        b_arr, len(ugbc_bytes), n_arr, len(nam_b), err_buf, len(err_buf)
                    )
        else:
            src_b = str(path_or_source).encode("utf-8")
            nam_b = (virtual_name or "inline_rule.ts").encode("utf-8")
            s_arr = (c_uint8 * len(src_b)).from_buffer_copy(src_b)
            n_arr = (c_uint8 * len(nam_b)).from_buffer_copy(nam_b)
            ptr = self.bridge.lib.unigame_rule_compile_source(
                s_arr, len(src_b), n_arr, len(nam_b), err_buf, len(err_buf)
            )
        if not ptr:
            msg = bytes(err_buf).split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            raise ValueError(f"UniGame rule compilation failed: {msg}")
        self._ptr = c_void_p(ptr)
        self.num_seats = int(self.bridge.lib.unigame_rule_num_seats(self._ptr))
        self.num_types = int(self.bridge.lib.unigame_rule_num_types(self._ptr))
        self.total_cards = int(self.bridge.lib.unigame_rule_total_cards(self._ptr))
        self.checksum64 = int(self.bridge.lib.unigame_rule_checksum64(self._ptr))
        probe_buf = (c_float * 16)()
        self.bridge.lib.unigame_rule_probe(self._ptr, probe_buf)
        self.rule_probe = tuple(float(x) for x in probe_buf)

    def to_ugbc(self, *, strip_debug: bool = True) -> bytes:
        """Serializes this compiled rule into a self-contained `.ugbc` binary bytecode image."""
        err_buf = (c_uint8 * 1024)()
        null_ptr = POINTER(c_uint8)()
        needed = int(
            self.bridge.lib.unigame_rule_to_ugbc(
                self._ptr, bool(strip_debug), null_ptr, 0, err_buf, len(err_buf)
            )
        )
        if needed == 0:
            msg = bytes(err_buf).split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            raise RuntimeError(f"unigame_rule_to_ugbc failed: {msg}")
        out = (c_uint8 * needed)()
        written = int(
            self.bridge.lib.unigame_rule_to_ugbc(
                self._ptr, bool(strip_debug), out, needed, err_buf, len(err_buf)
            )
        )
        assert written == needed
        return bytes(out)

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr and ptr.value:
            self.bridge.lib.unigame_rule_free(ptr)
            self._ptr = c_void_p(0)


class VectorizedUniGameEnv:
    """Contiguous zero-copy vectorized environment for PyTorch / NumPy training & external search."""

    def __init__(
        self,
        rule: CompiledGameRule,
        batch_size: int = 64,
        *,
        seed: int = 42,
        max_seq_len: int = 1024,
        max_actions: int = 256,
        permute_symmetry: bool = True,
        _existing_ptr: Optional[c_void_p] = None,
        _rules_keepalive: Optional[list[CompiledGameRule]] = None,
    ) -> None:
        self.rule = rule
        self.rules: list[CompiledGameRule] = (
            list(_rules_keepalive) if _rules_keepalive is not None else [rule]
        )
        self.bridge = rule.bridge
        self.batch_size = max(1, int(batch_size))
        self.max_seq_len = max(64, int(max_seq_len))
        self.max_actions = max(2, int(max_actions))
        self.permute_symmetry = bool(permute_symmetry)

        if _existing_ptr is not None:
            self._ptr = _existing_ptr
        else:
            ptr = self.bridge.lib.unigame_batch_create(
                rule._ptr,
                self.batch_size,
                int(seed) & 0xFFFF_FFFF_FFFF_FFFF,
                self.max_seq_len,
                self.max_actions,
                self.permute_symmetry,
            )
            if not ptr:
                raise RuntimeError("unigame_batch_create returned null")
            self._ptr = c_void_p(ptr)

        self._init_zero_copy_buffers()

    def _init_zero_copy_buffers(self) -> None:
        b, l, a = self.batch_size, self.max_seq_len, self.max_actions
        self.obs_tokens_buf = (c_uint16 * (b * l))()
        self.obs_lens_buf = (c_uint16 * b)()
        self.prefix_lens_buf = (c_uint16 * b)()
        self.history_lens_buf = (c_uint16 * b)()
        self.decision_lens_buf = (c_uint16 * b)()
        self.history_ntp_starts_buf = (c_uint16 * b)()
        self.history_ntp_ends_buf = (c_uint16 * b)()
        self.seat_anchor_pos_buf = (c_int16 * (b * MAX_SEATS))()
        self.hidden_zone_anchor_pos_buf = (c_int16 * (b * 3))()

        self.action_tokens_buf = (c_uint16 * (b * a * ACTION_TOKEN_STRIDE))()
        self.action_token_lens_buf = (c_uint8 * (b * a))()
        self.legal_mask_buf = (c_uint8 * (b * a))()
        self.num_legal_buf = (c_uint16 * b)()
        self.choice_factors_buf = (c_uint16 * b)()
        self.action_macro_buckets_buf = (c_uint8 * (b * a))()
        self.action_declared_keys_buf = (c_int16 * (b * a))()
        self.action_signatures_buf = (c_uint64 * (b * a))()
        self.infoset_keys_buf = (c_uint64 * b)()

        self.belief_targets_buf = (c_uint8 * (b * BELIEF_NUM_CONTAINERS * MAX_TYPES))()
        self.hidden_capacities_buf = (c_uint16 * (b * BELIEF_NUM_CONTAINERS))()
        self.unseen_counts_buf = (c_uint8 * (b * MAX_TYPES))()
        self.leaf_features_buf = (c_float * (b * FAST_LEAF_FEATURE_DIM))()

        self.current_seat_buf = (c_uint8 * b)()
        self.rule_indices_buf = (c_uint16 * b)()
        self.rule_num_seats_buf = (c_uint8 * b)()
        self.action_indices_buf = (c_uint16 * b)()
        self.episode_ids_buf = (c_uint64 * b)()
        self.acted_episode_ids_buf = (c_uint64 * b)()
        self.prev_actors_buf = (c_uint8 * b)()
        self.terminal_flags_buf = (c_uint8 * b)()
        self.last_event_tokens_buf = (c_uint16 * (b * ACTION_TOKEN_STRIDE))()
        self.last_event_lens_buf = (c_uint8 * b)()

        self.rewards_buf = (c_float * (b * MAX_SEATS))()
        self.value_bucket_lo_buf = (c_uint8 * (b * MAX_SEATS))()
        self.value_bucket_hi_buf = (c_uint8 * (b * MAX_SEATS))()
        self.value_bucket_hi_weight_buf = (c_float * (b * MAX_SEATS))()
        self.unit_stakes_buf = (c_float * b)()
        self.dones_buf = (c_uint8 * b)()
        self.rollout_steps_buf = (c_uint32 * b)()
        self.winning_group_buf = (c_int8 * b)()

        self._fused_enc_ptrs = FusedEncodePtrs(
            out_obs_tokens=self.obs_tokens_buf,
            out_obs_lens=self.obs_lens_buf,
            out_action_tokens=self.action_tokens_buf,
            out_action_token_lens=self.action_token_lens_buf,
            out_legal_mask=self.legal_mask_buf,
            out_num_legal=self.num_legal_buf,
            out_current_seat=self.current_seat_buf,
            out_episode_ids=self.episode_ids_buf,
            out_rule_indices=self.rule_indices_buf,
            out_rule_num_seats=self.rule_num_seats_buf,
            out_prefix_lens=self.prefix_lens_buf,
            out_history_lens=self.history_lens_buf,
            out_decision_lens=self.decision_lens_buf,
            out_history_ntp_starts=self.history_ntp_starts_buf,
            out_history_ntp_ends=self.history_ntp_ends_buf,
            out_seat_anchor_pos=self.seat_anchor_pos_buf,
            out_hidden_zone_anchor_pos=self.hidden_zone_anchor_pos_buf,
            out_action_macro_buckets=self.action_macro_buckets_buf,
            out_action_declared_keys=self.action_declared_keys_buf,
            out_action_signatures=self.action_signatures_buf,
            out_infoset_keys=self.infoset_keys_buf,
            out_choice_factors=self.choice_factors_buf,
            out_belief_targets=self.belief_targets_buf,
            out_hidden_capacities=self.hidden_capacities_buf,
            out_unseen_counts=self.unseen_counts_buf,
            out_leaf_features=self.leaf_features_buf,
        )
        self._fused_step_ptrs = FusedStepPtrs(
            out_rewards=self.rewards_buf,
            out_dones=self.dones_buf,
            out_winning_group=self.winning_group_buf,
            out_episode_ids=self.acted_episode_ids_buf,
            out_prev_actors=self.prev_actors_buf,
            out_terminal_flags=self.terminal_flags_buf,
            out_last_event_tokens=self.last_event_tokens_buf,
            out_last_event_lens=self.last_event_lens_buf,
            out_value_bucket_lo=self.value_bucket_lo_buf,
            out_value_bucket_hi=self.value_bucket_hi_buf,
            out_value_bucket_hi_weight=self.value_bucket_hi_weight_buf,
            out_unit_stakes=self.unit_stakes_buf,
        )

        self.bridge.lib.unigame_batch_get_episode_ids(self._ptr, self.episode_ids_buf)
        self.bridge.lib.unigame_batch_get_rule_info(
            self._ptr, self.rule_indices_buf, self.rule_num_seats_buf
        )

    @property
    def actions_truncated(self) -> tuple[bool, ...]:
        """Per-slot flag indicating `choice_factors[i] > num_legal[i]` (stratified cap sampling active)."""
        return tuple(
            int(self.choice_factors_buf[i]) > int(self.num_legal_buf[i])
            for i in range(self.batch_size)
        )

    @property
    def rule_indices(self) -> tuple[int, ...]:
        """Active `rule_pool` index (`0..num_rules`) for each of the `B` slots."""
        return tuple(int(self.rule_indices_buf[i]) for i in range(self.batch_size))

    @property
    def rule_num_seats(self) -> tuple[int, ...]:
        """Active game `num_seats` (`2..=10`) for each of the `B` slots."""
        return tuple(int(self.rule_num_seats_buf[i]) for i in range(self.batch_size))

    def refresh_rule_info(self) -> None:
        rc = int(
            self.bridge.lib.unigame_batch_get_rule_info(
                self._ptr, self.rule_indices_buf, self.rule_num_seats_buf
            )
        )
        if rc != 0:
            raise RuntimeError(f"unigame_batch_get_rule_info failed with status {rc}")

    def reset(self, seed: int = 42) -> None:
        self.bridge.lib.unigame_batch_reset(self._ptr, int(seed) & 0xFFFF_FFFF_FFFF_FFFF)
        self.bridge.lib.unigame_batch_get_episode_ids(self._ptr, self.episode_ids_buf)
        self.refresh_rule_info()

    def encode_all(self, *, flags: int = FUSED_FLAG_ALL) -> None:
        """Single-C-ABI + single-Rayon-barrier fused encoding pass."""
        rc = int(
            self.bridge.lib.unigame_batch_encode_all(
                self._ptr, ctypes.byref(self._fused_enc_ptrs), int(flags) & 0xFFFF_FFFF
            )
        )
        if rc != 0:
            raise RuntimeError(f"unigame_batch_encode_all failed with status {rc}")

    def _prepare_action_ptr(self, action_indices: Optional[Any]):
        """Resolves `action_indices` (`None` / `torch.Tensor` / `np.ndarray` / `Sequence[int]`) to a
        `POINTER(c_uint16)` and an optional temporary keepalive object."""
        if action_indices is None:
            return ctypes.cast(self.action_indices_buf, POINTER(c_uint16)), None

        # Fast zero-copy path for PyTorch Tensor
        data_ptr_fn = getattr(action_indices, "data_ptr", None)
        if callable(data_ptr_fn) and hasattr(action_indices, "dtype") and hasattr(action_indices, "device"):
            import torch

            t = action_indices
            if t.numel() < self.batch_size:
                raise ValueError(f"action_indices tensor has {t.numel()} elements, expected >= {self.batch_size}")
            if t.device.type != "cpu" or t.dtype != torch.uint16 or not t.is_contiguous():
                t = t.to(device="cpu", dtype=torch.uint16).contiguous()
            return ctypes.cast(int(t.data_ptr()), POINTER(c_uint16)), t

        # Fast zero-copy path for NumPy ndarray
        ctypes_attr = getattr(action_indices, "ctypes", None)
        dtype_attr = getattr(action_indices, "dtype", None)
        if ctypes_attr is not None and dtype_attr is not None:
            import numpy as np

            arr = action_indices
            if arr.size < self.batch_size:
                raise ValueError(f"action_indices array has {arr.size} elements, expected >= {self.batch_size}")
            if arr.dtype != np.uint16 or not arr.flags["C_CONTIGUOUS"]:
                arr = np.ascontiguousarray(arr, dtype=np.uint16)
            return arr.ctypes.data_as(POINTER(c_uint16)), arr

        for i in range(self.batch_size):
            self.action_indices_buf[i] = int(action_indices[i])
        return ctypes.cast(self.action_indices_buf, POINTER(c_uint16)), None

    def step_and_encode(
        self,
        action_indices: Optional[Any] = None,
        *,
        auto_reset: bool = True,
        flags: int = FUSED_FLAG_ALL,
    ) -> None:
        """Golden hot-path training call: steps all `B` episodes and immediately encodes next-step
        observations, actions, metadata, Sinkhorn belief, and Fast Leaf features in a SINGLE C-ABI
        crossing and a SINGLE Rayon thread-pool barrier while `VmState` remains L1D-hot."""
        act_ptr, _keepalive = self._prepare_action_ptr(action_indices)
        rc = int(
            self.bridge.lib.unigame_batch_step_and_encode(
                self._ptr,
                act_ptr,
                1 if auto_reset else 0,
                ctypes.byref(self._fused_step_ptrs),
                ctypes.byref(self._fused_enc_ptrs),
                int(flags) & 0xFFFF_FFFF,
            )
        )
        if rc != 0:
            raise RuntimeError(f"unigame_batch_step_and_encode failed with status {rc}")

    def encode(self, *, with_metadata: bool = False) -> None:
        self.bridge.lib.unigame_batch_get_episode_ids(self._ptr, self.episode_ids_buf)
        self.bridge.lib.unigame_batch_get_rule_info(
            self._ptr, self.rule_indices_buf, self.rule_num_seats_buf
        )
        self.bridge.lib.unigame_batch_encode(
            self._ptr,
            self.obs_tokens_buf,
            self.obs_lens_buf,
            self.action_tokens_buf,
            self.action_token_lens_buf,
            self.legal_mask_buf,
            self.num_legal_buf,
            self.current_seat_buf,
        )
        if with_metadata:
            self.encode_metadata()

    def encode_metadata(self) -> None:
        """Populates NTP segment spans, anchor gather offsets, macro buckets, and InfoSetKey hashes."""
        self.bridge.lib.unigame_batch_encode_metadata(
            self._ptr,
            self.prefix_lens_buf,
            self.history_lens_buf,
            self.decision_lens_buf,
            self.history_ntp_starts_buf,
            self.history_ntp_ends_buf,
            self.seat_anchor_pos_buf,
            self.hidden_zone_anchor_pos_buf,
            self.action_macro_buckets_buf,
            self.action_declared_keys_buf,
            self.action_signatures_buf,
            self.infoset_keys_buf,
            self.choice_factors_buf,
        )

    def encode_belief_targets(self) -> None:
        """Populates omniscient Sinkhorn `L_Belief` targets (`[B, 13, 128]`) for training supervision."""
        self.bridge.lib.unigame_batch_encode_belief_targets(
            self._ptr,
            self.belief_targets_buf,
            self.hidden_capacities_buf,
            self.unseen_counts_buf,
        )

    def encode_leaf_features(self) -> None:
        """Populates observer-projected 64-dim `f32` `Fast Leaf Head` state delta features."""
        self.bridge.lib.unigame_batch_encode_leaf_features(self._ptr, self.leaf_features_buf)

    def extract_leaf_deltas(
        self,
        observer_seat: int = -1,
        root_ugst_bytes_or_slot: Optional[
            bytes | bytearray | int | tuple["VectorizedUniGameEnv", int]
        ] = None,
    ):
        """Computes 64-dim `Fast Leaf Head` features (`[0..32]` observer summary + `[32..64]` relative
        deltas vs `root_ugst_bytes_or_slot`) across all `B` slots into `self.leaf_features_buf`.
        """
        err_buf = (c_uint8 * 1024)()
        null_u8 = POINTER(c_uint8)()
        root_env_ptr = c_void_p(0)
        root_slot = 0
        ugst_arr = null_u8
        ugst_len = 0

        if isinstance(root_ugst_bytes_or_slot, (bytes, bytearray)):
            raw = bytes(root_ugst_bytes_or_slot)
            ugst_len = len(raw)
            buf = (c_uint8 * ugst_len).from_buffer_copy(raw)
            ugst_arr = ctypes.cast(buf, POINTER(c_uint8))
        elif isinstance(root_ugst_bytes_or_slot, int):
            root_env_ptr = self._ptr
            root_slot = max(0, int(root_ugst_bytes_or_slot))
        elif isinstance(root_ugst_bytes_or_slot, tuple) and len(root_ugst_bytes_or_slot) == 2:
            other_env, slot_i = root_ugst_bytes_or_slot
            root_env_ptr = other_env._ptr
            root_slot = max(0, int(slot_i))
        elif root_ugst_bytes_or_slot is not None:
            raise TypeError(
                "root_ugst_bytes_or_slot must be UGST bytes, slot int, (env, slot) tuple, or None"
            )

        ok = bool(
            self.bridge.lib.unigame_batch_extract_leaf_deltas(
                self._ptr,
                int(observer_seat),
                root_env_ptr,
                root_slot,
                ugst_arr,
                ugst_len,
                self.leaf_features_buf,
                err_buf,
                len(err_buf),
            )
        )
        if not ok:
            msg = bytes(err_buf).split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            raise ValueError(f"extract_leaf_deltas failed: {msg}")

        try:
            import torch

            return torch.frombuffer(self.leaf_features_buf, dtype=torch.float32).view(
                self.batch_size, FAST_LEAF_FEATURE_DIM
            )
        except ImportError:
            return self.leaf_features_buf

    def encode_training_batch(self) -> None:
        """One-call zero-copy full training pass via fused single-barrier `encode_all(FUSED_FLAG_ALL)`."""
        self.encode_all(flags=FUSED_FLAG_ALL)

    def save_slot(self, slot_idx: int = 0) -> bytes:
        """Exports a conservation-checked `UGST` binary snapshot of `slot_idx`."""
        null_ptr = POINTER(c_uint8)()
        needed = int(self.bridge.lib.unigame_batch_save_slot(self._ptr, int(slot_idx), null_ptr, 0))
        if needed == 0:
            raise RuntimeError("unigame_batch_save_slot returned 0")
        out = (c_uint8 * needed)()
        written = int(self.bridge.lib.unigame_batch_save_slot(self._ptr, int(slot_idx), out, needed))
        assert written == needed
        return bytes(out)

    def load_slot(self, slot_idx: int, snapshot_bytes: bytes | bytearray) -> None:
        """Restores `slot_idx` from a `UGST` binary snapshot."""
        raw = bytes(snapshot_bytes)
        arr = (c_uint8 * len(raw)).from_buffer_copy(raw)
        err_buf = (c_uint8 * 1024)()
        ok = bool(
            self.bridge.lib.unigame_batch_load_slot(
                self._ptr, int(slot_idx), arr, len(raw), err_buf, len(err_buf)
            )
        )
        if not ok:
            msg = bytes(err_buf).split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            raise ValueError(f"UGST load_slot failed: {msg}")
        self.refresh_rule_info()

    def step(self, action_indices: Optional[Any] = None, *, auto_reset: bool = True) -> None:
        act_ptr, _keepalive = self._prepare_action_ptr(action_indices)
        self.bridge.lib.unigame_batch_step(
            self._ptr,
            act_ptr,
            bool(auto_reset),
            self.rewards_buf,
            self.dones_buf,
            self.winning_group_buf,
            self.episode_ids_buf,
            self.prev_actors_buf,
            self.terminal_flags_buf,
            self.last_event_tokens_buf,
            self.last_event_lens_buf,
            self.value_bucket_lo_buf,
            self.value_bucket_hi_buf,
            self.value_bucket_hi_weight_buf,
            self.unit_stakes_buf,
        )
        ctypes.memmove(
            self.acted_episode_ids_buf,
            self.episode_ids_buf,
            ctypes.sizeof(self.episode_ids_buf),
        )

    def clone_determinize(
        self,
        src_slot: int = 0,
        num_particles: int = 32,
        *,
        observer_seat: int = 0,
        seed: int = 12345,
    ) -> "VectorizedUniGameEnv":
        """Forks `num_particles` determinized worlds consistent with `observer_seat` (`-1` = exact clone)."""
        p = max(1, int(num_particles))
        clamped_slot = max(0, min(int(src_slot), self.batch_size - 1))
        ptr = self.bridge.lib.unigame_batch_clone_determinize(
            self._ptr,
            clamped_slot,
            p,
            int(observer_seat),
            int(seed) & 0xFFFF_FFFF_FFFF_FFFF,
        )
        if not ptr:
            raise RuntimeError("unigame_batch_clone_determinize returned null")
        r_idx = int(self.rule_indices_buf[clamped_slot])
        slot_rule = self.rules[r_idx] if 0 <= r_idx < len(self.rules) else self.rule
        return VectorizedUniGameEnv(
            slot_rule,
            batch_size=p,
            max_seq_len=self.max_seq_len,
            max_actions=self.max_actions,
            permute_symmetry=self.permute_symmetry,
            _existing_ptr=c_void_p(ptr),
        )

    def rollout(self, *, max_steps: int = 0, seed: int = 98765) -> None:
        """Runs parallel C-speed random rollouts across all `B` particles into `rewards_buf`."""
        self.bridge.lib.unigame_batch_rollout(
            self._ptr,
            max(0, int(max_steps)),
            int(seed) & 0xFFFF_FFFF_FFFF_FFFF,
            self.rewards_buf,
            self.rollout_steps_buf,
            self.winning_group_buf,
        )

    def torch_views(self):
        """Returns zero-copy `torch.Tensor` views over all pinned ctypes buffers."""
        import torch

        b, l, a = self.batch_size, self.max_seq_len, self.max_actions
        return {
            "obs_tokens": torch.frombuffer(self.obs_tokens_buf, dtype=torch.uint16).view(b, l),
            "obs_lens": torch.frombuffer(self.obs_lens_buf, dtype=torch.uint16).view(b),
            "prefix_lens": torch.frombuffer(self.prefix_lens_buf, dtype=torch.uint16).view(b),
            "history_lens": torch.frombuffer(self.history_lens_buf, dtype=torch.uint16).view(b),
            "decision_lens": torch.frombuffer(self.decision_lens_buf, dtype=torch.uint16).view(b),
            "history_ntp_starts": torch.frombuffer(self.history_ntp_starts_buf, dtype=torch.uint16).view(b),
            "history_ntp_ends": torch.frombuffer(self.history_ntp_ends_buf, dtype=torch.uint16).view(b),
            "seat_anchor_pos": torch.frombuffer(self.seat_anchor_pos_buf, dtype=torch.int16).view(b, MAX_SEATS),
            "hidden_zone_anchor_pos": torch.frombuffer(self.hidden_zone_anchor_pos_buf, dtype=torch.int16).view(b, 3),
            "action_tokens": torch.frombuffer(self.action_tokens_buf, dtype=torch.uint16).view(
                b, a, ACTION_TOKEN_STRIDE
            ),
            "action_token_lens": torch.frombuffer(self.action_token_lens_buf, dtype=torch.uint8).view(b, a),
            "legal_mask": torch.frombuffer(self.legal_mask_buf, dtype=torch.uint8).view(b, a),
            "num_legal": torch.frombuffer(self.num_legal_buf, dtype=torch.uint16).view(b),
            "choice_factors": torch.frombuffer(self.choice_factors_buf, dtype=torch.uint16).view(b),
            "action_macro_buckets": torch.frombuffer(self.action_macro_buckets_buf, dtype=torch.uint8).view(b, a),
            "action_declared_keys": torch.frombuffer(self.action_declared_keys_buf, dtype=torch.int16).view(b, a),
            "action_signatures": torch.frombuffer(self.action_signatures_buf, dtype=torch.uint64).view(b, a),
            "infoset_keys": torch.frombuffer(self.infoset_keys_buf, dtype=torch.uint64).view(b),
            "belief_targets": torch.frombuffer(self.belief_targets_buf, dtype=torch.uint8).view(
                b, BELIEF_NUM_CONTAINERS, MAX_TYPES
            ),
            "hidden_capacities": torch.frombuffer(self.hidden_capacities_buf, dtype=torch.uint16).view(
                b, BELIEF_NUM_CONTAINERS
            ),
            "unseen_counts": torch.frombuffer(self.unseen_counts_buf, dtype=torch.uint8).view(b, MAX_TYPES),
            "leaf_features": torch.frombuffer(self.leaf_features_buf, dtype=torch.float32).view(
                b, FAST_LEAF_FEATURE_DIM
            ),
            "current_seat": torch.frombuffer(self.current_seat_buf, dtype=torch.uint8).view(b),
            "rule_indices": torch.frombuffer(self.rule_indices_buf, dtype=torch.uint16).view(b),
            "rule_num_seats": torch.frombuffer(self.rule_num_seats_buf, dtype=torch.uint8).view(b),
            "episode_ids": torch.frombuffer(self.episode_ids_buf, dtype=torch.uint64).view(b),
            "acted_episode_ids": torch.frombuffer(self.acted_episode_ids_buf, dtype=torch.uint64).view(b),
            "prev_actors": torch.frombuffer(self.prev_actors_buf, dtype=torch.uint8).view(b),
            "terminal_flags": torch.frombuffer(self.terminal_flags_buf, dtype=torch.uint8).view(b),
            "last_event_tokens": torch.frombuffer(self.last_event_tokens_buf, dtype=torch.uint16).view(
                b, ACTION_TOKEN_STRIDE
            ),
            "last_event_lens": torch.frombuffer(self.last_event_lens_buf, dtype=torch.uint8).view(b),
            "rewards": torch.frombuffer(self.rewards_buf, dtype=torch.float32).view(b, MAX_SEATS),
            "value_bucket_lo": torch.frombuffer(self.value_bucket_lo_buf, dtype=torch.uint8).view(
                b, MAX_SEATS
            ),
            "value_bucket_hi": torch.frombuffer(self.value_bucket_hi_buf, dtype=torch.uint8).view(
                b, MAX_SEATS
            ),
            "value_bucket_hi_weight": torch.frombuffer(
                self.value_bucket_hi_weight_buf, dtype=torch.float32
            ).view(b, MAX_SEATS),
            "unit_stakes": torch.frombuffer(self.unit_stakes_buf, dtype=torch.float32).view(b),
            "dones": torch.frombuffer(self.dones_buf, dtype=torch.uint8).view(b),
            "winning_group": torch.frombuffer(self.winning_group_buf, dtype=torch.int8).view(b),
        }

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr and ptr.value:
            self.bridge.lib.unigame_batch_free(ptr)
            self._ptr = c_void_p(0)


class MultiRuleVectorizedEnv(VectorizedUniGameEnv):
    """Heterogeneous single-Batch multi-rule & hot-swappable Fuzzer environment sharing
    100% of `VectorizedUniGameEnv`'s zero-copy contiguous tensor layout."""

    def __init__(
        self,
        rules: Sequence[CompiledGameRule],
        weights: Optional[Sequence[float]] = None,
        batch_size: int = 64,
        *,
        seed: int = 42,
        max_seq_len: int = 1024,
        max_actions: int = 256,
        permute_symmetry: bool = True,
        resample_rule_on_reset: bool = True,
    ) -> None:
        rule_list = list(rules)
        if not rule_list:
            raise ValueError("MultiRuleVectorizedEnv requires at least 1 CompiledGameRule")
        n = len(rule_list)
        if weights is None:
            w_list = [1.0] * n
        else:
            w_list = [float(w) for w in weights]
            if len(w_list) != n:
                raise ValueError(f"len(weights)={len(w_list)} does not match len(rules)={n}")

        bridge = rule_list[0].bridge
        b = max(1, int(batch_size))
        l = max(64, int(max_seq_len))
        a = max(2, int(max_actions))

        rule_ptrs = (c_void_p * n)(*(r._ptr for r in rule_list))
        weight_arr = (c_float * n)(*w_list)
        ptr = bridge.lib.unigame_multibatch_create(
            rule_ptrs,
            weight_arr,
            n,
            b,
            int(seed) & 0xFFFF_FFFF_FFFF_FFFF,
            1 if permute_symmetry else 0,
            1 if resample_rule_on_reset else 0,
        )
        if not ptr:
            raise ValueError("unigame_multibatch_create failed (invalid rules or non-positive weights)")
        env_ptr = c_void_p(ptr)
        if l != 1024 or a != 256:
            rc = int(bridge.lib.unigame_batch_configure_caps(env_ptr, l, a))
            if rc != 0:
                bridge.lib.unigame_batch_free(env_ptr)
                raise RuntimeError(f"unigame_batch_configure_caps failed with status {rc}")

        self.weights = w_list
        self.resample_rule_on_reset = bool(resample_rule_on_reset)
        super().__init__(
            rule_list[0],
            batch_size=b,
            seed=seed,
            max_seq_len=l,
            max_actions=a,
            permute_symmetry=permute_symmetry,
            _existing_ptr=env_ptr,
            _rules_keepalive=rule_list,
        )

    @property
    def num_rules(self) -> int:
        return len(self.rules)

    def upsert_rule(self, pool_idx: int, rule: CompiledGameRule, weight: float = 1.0) -> None:
        """Hot-swaps an existing rule slot (`0 <= pool_idx < num_rules`) or appends a new Fuzzer rule
        (`pool_idx == num_rules`) and re-normalizes sampling weights without rebuilding buffers."""
        idx = int(pool_idx)
        w = float(weight)
        if idx < 0:
            raise ValueError(f"pool_idx must be >= 0, got {idx}")
        rc = int(self.bridge.lib.unigame_multibatch_upsert_rule(self._ptr, idx, rule._ptr, w))
        if rc != 0:
            raise ValueError(
                f"unigame_multibatch_upsert_rule(pool_idx={idx}, weight={w}) failed with status {rc}"
            )
        if idx == len(self.rules):
            self.rules.append(rule)
            self.weights.append(w)
        else:
            self.rules[idx] = rule
            self.weights[idx] = w
            if idx == 0:
                self.rule = rule


def _assert_slot_invariants(env: VectorizedUniGameEnv, slot_i: int, num_seats: int) -> None:
    olen = int(env.obs_lens_buf[slot_i])
    plen = int(env.prefix_lens_buf[slot_i])
    hlen = int(env.history_lens_buf[slot_i])
    dlen = int(env.decision_lens_buf[slot_i])
    ntp_s = int(env.history_ntp_starts_buf[slot_i])
    ntp_e = int(env.history_ntp_ends_buf[slot_i])
    assert 16 <= olen <= env.max_seq_len
    assert plen + hlen + dlen == olen, f"Segment sum {plen}+{hlen}+{dlen} != {olen}"
    assert ntp_s <= ntp_e == plen + hlen
    row_off = slot_i * env.max_seq_len
    if ntp_s < ntp_e:
        assert int(env.obs_tokens_buf[row_off + ntp_s]) == TOK_EVT_STEP

    nleg = int(env.num_legal_buf[slot_i])
    assert nleg >= 1 and int(env.choice_factors_buf[slot_i]) >= nleg

    for k in range(nleg):
        alen = int(env.action_token_lens_buf[slot_i * env.max_actions + k])
        assert 4 <= alen <= ACTION_TOKEN_STRIDE
        abase = (slot_i * env.max_actions + k) * ACTION_TOKEN_STRIDE
        assert int(env.action_tokens_buf[abase + alen - 1]) == TOK_EOS_ACTION

    cap_base = slot_i * BELIEF_NUM_CONTAINERS
    for r in range(num_seats):
        apos = int(env.seat_anchor_pos_buf[slot_i * MAX_SEATS + r])
        assert 0 <= apos and apos + 4 < olen
        assert int(env.obs_tokens_buf[row_off + apos]) == TOK_SEAT_ANCHOR
        emitted_cap = int(env.obs_tokens_buf[row_off + apos + 4]) - TOK_INT_POS_BASE
        assert emitted_cap == int(env.hidden_capacities_buf[cap_base + r])

    for r in range(num_seats, MAX_SEATS):
        assert int(env.seat_anchor_pos_buf[slot_i * MAX_SEATS + r]) == -1

    for z in range(3):
        zpos = int(env.hidden_zone_anchor_pos_buf[slot_i * 3 + z])
        gt_zcap = int(env.hidden_capacities_buf[cap_base + MAX_SEATS + z])
        if gt_zcap > 0:
            assert 0 <= zpos and zpos + 2 < olen
            assert int(env.obs_tokens_buf[row_off + zpos]) == TOK_HIDDEN_ZONE_ANCHOR
            z_emitted = int(env.obs_tokens_buf[row_off + zpos + 2]) - TOK_INT_POS_BASE
            assert z_emitted == gt_zcap
        else:
            assert zpos == -1

    mat_base = slot_i * BELIEF_NUM_CONTAINERS * MAX_TYPES
    uns_base = slot_i * MAX_TYPES
    col_acc = [0] * MAX_TYPES
    for m in range(BELIEF_NUM_CONTAINERS):
        row_sum = 0
        for c in range(MAX_TYPES):
            v = int(env.belief_targets_buf[mat_base + m * MAX_TYPES + c])
            row_sum += v
            col_acc[c] += v
        assert row_sum == int(env.hidden_capacities_buf[cap_base + m])
    for c in range(MAX_TYPES):
        assert col_acc[c] == int(env.unseen_counts_buf[uns_base + c])

    lf_base = slot_i * FAST_LEAF_FEATURE_DIM
    for f_idx in range(FAST_LEAF_FEATURE_DIM):
        assert math.isfinite(float(env.leaf_features_buf[lf_base + f_idx]))


def _run_self_test() -> None:
    vm_dir = Path(__file__).resolve().parent.parent
    bridge = UniGameLib()
    assert len(SYMLOG_51_CENTERS) == NUM_VALUE_BUCKETS == 51
    assert SYMLOG_51_CENTERS[25] == 0.0
    assert ACTION_TOKEN_STRIDE == 40

    games = sorted((vm_dir / "games").glob("*.ts"))
    assert len(games) == 14, f"Expected 14 games, found {len(games)}"
    compiled_rules: list[CompiledGameRule] = []

    for gpath in games:
        rule_ts = CompiledGameRule(gpath, bridge=bridge)
        ugbc_blob = rule_ts.to_ugbc(strip_debug=True)
        assert ugbc_blob[:4] == b"UGBC", "Missing UGBC magic header"
        # Reload exclusively from stripped zero-string `.ugbc` binary image!
        rule = CompiledGameRule(ugbc_blob, virtual_name=f"{gpath.stem}.ugbc", bridge=bridge)
        assert rule.checksum64 == rule_ts.checksum64 and rule.checksum64 != 0
        assert rule.num_seats == rule_ts.num_seats and rule.total_cards == rule_ts.total_cards
        compiled_rules.append(rule)

        env = VectorizedUniGameEnv(rule, batch_size=8, seed=20261223, max_seq_len=1024)
        env_split = VectorizedUniGameEnv(rule, batch_size=8, seed=20261223, max_seq_len=1024)
        assert env.max_actions == 256
        expected_eps = [0] * env.batch_size

        env.encode_all(flags=FUSED_FLAG_ALL)
        env_split.encode(with_metadata=True)
        env_split.encode_belief_targets()
        env_split.encode_leaf_features()
        assert bytes(env.obs_tokens_buf) == bytes(env_split.obs_tokens_buf)
        assert bytes(env.action_tokens_buf) == bytes(env_split.action_tokens_buf)
        assert bytes(env.belief_targets_buf) == bytes(env_split.belief_targets_buf)

        for step_i in range(24):
            for i in range(env.batch_size):
                assert int(env.episode_ids_buf[i]) == expected_eps[i]
                _assert_slot_invariants(env, i, rule.num_seats)
                nleg = int(env.num_legal_buf[i])
                env.action_indices_buf[i] = (step_i + i) % nleg
                env_split.action_indices_buf[i] = (step_i + i) % nleg

            acting_seats = [int(env.current_seat_buf[i]) for i in range(env.batch_size)]
            for tok in env.obs_tokens_buf:
                assert 0 <= tok < VOCAB_SIZE
            for tok in env.action_tokens_buf:
                assert 0 <= tok < VOCAB_SIZE

            # Execute single-barrier fused `step_and_encode` vs legacy 5-call split sequence
            env.step_and_encode(auto_reset=True, flags=FUSED_FLAG_ALL)
            env_split.step(auto_reset=True)
            env_split.encode(with_metadata=True)
            env_split.encode_belief_targets()
            env_split.encode_leaf_features()

            assert bytes(env.obs_tokens_buf) == bytes(env_split.obs_tokens_buf)
            assert bytes(env.action_tokens_buf) == bytes(env_split.action_tokens_buf)
            assert bytes(env.belief_targets_buf) == bytes(env_split.belief_targets_buf)
            assert bytes(env.rewards_buf) == bytes(env_split.rewards_buf)
            assert bytes(env.acted_episode_ids_buf) == bytes(env_split.acted_episode_ids_buf)
            assert bytes(env.episode_ids_buf) == bytes(env_split.episode_ids_buf)

            for i in range(env.batch_size):
                assert int(env.prev_actors_buf[i]) == acting_seats[i]
                assert int(env.acted_episode_ids_buf[i]) == expected_eps[i]
                ev_len = int(env.last_event_lens_buf[i])
                assert 4 <= ev_len <= ACTION_TOKEN_STRIDE
                assert int(env.last_event_tokens_buf[i * ACTION_TOKEN_STRIDE]) == TOK_EVT_STEP
                tflag = int(env.terminal_flags_buf[i])
                if tflag != TERM_NONE:
                    assert int(env.dones_buf[i]) == 1
                    ust = float(env.unit_stakes_buf[i])
                    assert ust >= 1.0
                    for s in range(rule.num_seats):
                        rew = float(env.rewards_buf[i * MAX_SEATS + s])
                        lo = int(env.value_bucket_lo_buf[i * MAX_SEATS + s])
                        hi = int(env.value_bucket_hi_buf[i * MAX_SEATS + s])
                        w = float(env.value_bucket_hi_weight_buf[i * MAX_SEATS + s])
                        recon = (1.0 - w) * SYMLOG_51_CENTERS[lo] + w * SYMLOG_51_CENTERS[hi]
                        target_norm = max(-16384.0, min(16384.0, rew / ust))
                        assert abs(recon - target_norm) < 1e-3
                    expected_eps[i] += 1
                assert int(env.episode_ids_buf[i]) == expected_eps[i]

        # Verify zero-cheat InfoSetKey & `extract_leaf_deltas` invariance across determinized worlds + UGST
        obs_s = int(env.current_seat_buf[0])
        root_ikey = int(env.infoset_keys_buf[0])
        snap_bytes = env.save_slot(0)
        assert snap_bytes[:4] == b"UGST"

        # Same-state `extract_leaf_deltas` -> trailing 32 delta dims strictly 0.0!
        env.extract_leaf_deltas(obs_s, 0)
        for d_idx in range(32, 64):
            assert float(env.leaf_features_buf[d_idx]) == 0.0

        particles = env.clone_determinize(0, 12, observer_seat=obs_s, seed=20261224)
        particles.encode(with_metadata=True)
        particles.extract_leaf_deltas(obs_s, snap_bytes)
        base_leaf = [float(particles.leaf_features_buf[d]) for d in range(FAST_LEAF_FEATURE_DIM)]
        assert all(v == 0.0 for v in base_leaf[32:])
        for k in range(particles.batch_size):
            assert int(particles.current_seat_buf[k]) == obs_s
            assert int(particles.num_legal_buf[k]) >= 1
            assert int(particles.infoset_keys_buf[k]) == root_ikey
            row_k = [
                float(particles.leaf_features_buf[k * FAST_LEAF_FEATURE_DIM + d])
                for d in range(FAST_LEAF_FEATURE_DIM)
            ]
            assert row_k == base_leaf
        particles.rollout(max_steps=0, seed=20261225)

        # Step slot 0 away, then restore UGST snapshot and confirm InfoSetKey matches root_ikey
        env.step([0] * env.batch_size, auto_reset=True)
        env.load_slot(0, snap_bytes)
        env.encode_all(flags=FUSED_FLAG_ALL)
        assert int(env.infoset_keys_buf[0]) == root_ikey

    # Heterogeneous 14-game single-Batch `MultiRuleVectorizedEnv` + Fuzzer hot-swap `upsert_rule` test
    multi_env = MultiRuleVectorizedEnv(
        compiled_rules,
        batch_size=64,
        seed=20261231,
        max_seq_len=1024,
        max_actions=128,
        permute_symmetry=True,
        resample_rule_on_reset=True,
    )
    multi_env.encode_all(flags=FUSED_FLAG_ALL)
    init_rules_seen = set(multi_env.rule_indices)
    assert init_rules_seen == set(range(14)), f"Expected all 14 rules in B=64, got {init_rules_seen}"

    seen_appended_slot_14 = False
    for step_m in range(120):
        if step_m == 40:
            # Hot-swap slot 0 and append synthetic/Fuzzer slot 14 with boosted weight
            multi_env.upsert_rule(0, compiled_rules[3], weight=2.0)
            multi_env.upsert_rule(14, compiled_rules[7], weight=8.0)
            assert multi_env.num_rules == 15

        acts = [
            (step_m * 5 + i) % max(1, int(multi_env.num_legal_buf[i]))
            for i in range(multi_env.batch_size)
        ]
        multi_env.step_and_encode(acts, auto_reset=True, flags=FUSED_FLAG_ALL)

        for i in range(multi_env.batch_size):
            r_idx = int(multi_env.rule_indices_buf[i])
            if r_idx == 14:
                seen_appended_slot_14 = True
            n_seats = int(multi_env.rule_num_seats_buf[i])
            assert 2 <= n_seats <= MAX_SEATS
            _assert_slot_invariants(multi_env, i, n_seats)

    assert seen_appended_slot_14, "Dynamically appended rule slot 14 was never sampled on auto_reset"

    print(
        f"[PYTHON_ZERO_COPY_BRIDGE_OK] Verified all {len(games)} games (.ugbc round-trip, STRIDE=40 zero-truncation, "
        f"fused step_and_encode bit-exactness, 14-rule MultiRuleVectorizedEnv + Fuzzer upsert_rule, "
        f"exact NTP/Sinkhorn anchors, 51-bucket Two-Hot payoffs, extract_leaf_deltas, InfoSetKey & UGST) "
        f"against {bridge.path.name}"
    )


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _run_self_test()
