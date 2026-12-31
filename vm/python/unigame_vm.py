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
import queue
import subprocess
import sys
import threading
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

        lib.unigame_rule_verify_fuzz_safe.argtypes = [c_void_p, c_uint32, c_size_t]
        lib.unigame_rule_verify_fuzz_safe.restype = c_int32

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

    def verify_fuzz_safe(self, probe_episodes: int = 8, max_actions_cap: int = 4096) -> bool:
        """Verifies static bytecode safety and runs `probe_episodes` micro-sandbox admission rollouts
        enforcing `legal_actions <= max_actions_cap`, zero non-yielding infinite loops, particle
        conservation, and zero-sum `MoneyLedger` accounting."""
        if int(probe_episodes) <= 0 or int(max_actions_cap) <= 0:
            return False
        rc = int(
            self.bridge.lib.unigame_rule_verify_fuzz_safe(
                self._ptr, int(probe_episodes), int(max_actions_cap)
            )
        )
        return rc == 0

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr and ptr.value:
            self.bridge.lib.unigame_rule_free(ptr)
            self._ptr = c_void_p(0)


def _resolve_action_indices_ptr(
    action_indices: Optional[Any],
    batch_size: int,
    fallback_buf: Any,
):
    """Resolves `action_indices` (`None` / `torch.Tensor` / `np.ndarray` / `c_uint16 * N` /
    `Sequence[int]`) to `(POINTER(c_uint16), keepalive)` with zero Python loops on Tensor/NumPy."""
    if action_indices is None:
        return ctypes.cast(fallback_buf, POINTER(c_uint16)), None

    # Fast zero-copy path for PyTorch Tensor
    data_ptr_fn = getattr(action_indices, "data_ptr", None)
    if callable(data_ptr_fn) and hasattr(action_indices, "dtype") and hasattr(action_indices, "device"):
        import torch

        t = action_indices
        if t.numel() < batch_size:
            raise ValueError(f"action_indices tensor has {t.numel()} elements, expected >= {batch_size}")
        if t.device.type != "cpu" or t.dtype != torch.uint16 or not t.is_contiguous():
            t = t.detach().to(device="cpu", dtype=torch.uint16).contiguous()
        return ctypes.cast(int(t.data_ptr()), POINTER(c_uint16)), t

    # Fast zero-copy path for NumPy ndarray
    ctypes_attr = getattr(action_indices, "ctypes", None)
    dtype_attr = getattr(action_indices, "dtype", None)
    if ctypes_attr is not None and dtype_attr is not None:
        import numpy as np

        arr = action_indices
        if arr.size < batch_size:
            raise ValueError(f"action_indices array has {arr.size} elements, expected >= {batch_size}")
        if arr.dtype != np.uint16 or not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr, dtype=np.uint16)
        return arr.ctypes.data_as(POINTER(c_uint16)), arr

    # Fast zero-copy path for ctypes c_uint16 array
    if isinstance(action_indices, ctypes.Array) and action_indices._type_ is c_uint16:
        if len(action_indices) < batch_size:
            raise ValueError(
                f"action_indices ctypes array has {len(action_indices)} elements, expected >= {batch_size}"
            )
        return ctypes.cast(action_indices, POINTER(c_uint16)), action_indices

    if len(action_indices) < batch_size:
        raise ValueError(
            f"action_indices sequence has {len(action_indices)} elements, expected >= {batch_size}"
        )
    for i in range(batch_size):
        fallback_buf[i] = int(action_indices[i])
    return ctypes.cast(fallback_buf, POINTER(c_uint16)), None


def _copy_actions_into_u16_tensor(action_indices: Any, dst_u16_tensor: Any) -> None:
    """Vectorized copy of `action_indices` into a pre-allocated contiguous CPU `torch.uint16 [B]`
    tensor for thread-safe async handoff (zero Python loops for Tensor / NumPy inputs)."""
    import torch

    b = int(dst_u16_tensor.numel())
    data_ptr_fn = getattr(action_indices, "data_ptr", None)
    if callable(data_ptr_fn) and hasattr(action_indices, "dtype") and hasattr(action_indices, "device"):
        t = action_indices.detach().reshape(-1)
        if t.numel() < b:
            raise ValueError(f"action_indices tensor has {t.numel()} elements, expected >= {b}")
        if t.numel() > b:
            t = t[:b]
        if t.device.type != "cpu" or t.dtype != torch.uint16:
            dst_u16_tensor.copy_(t.to(device="cpu", dtype=torch.uint16))
        else:
            dst_u16_tensor.copy_(t)
        return

    ctypes_attr = getattr(action_indices, "ctypes", None)
    dtype_attr = getattr(action_indices, "dtype", None)
    if ctypes_attr is not None and dtype_attr is not None:
        import numpy as np

        arr = np.asarray(action_indices).reshape(-1)
        if arr.size < b:
            raise ValueError(f"action_indices array has {arr.size} elements, expected >= {b}")
        arr = np.ascontiguousarray(arr[:b], dtype=np.uint16)
        dst_u16_tensor.copy_(torch.from_numpy(arr))
        return

    if len(action_indices) < b:
        raise ValueError(f"action_indices sequence has {len(action_indices)} elements, expected >= {b}")
    src = torch.tensor([int(action_indices[i]) for i in range(b)], dtype=torch.uint16)
    dst_u16_tensor.copy_(src)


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
        self.seed = int(seed) & 0xFFFF_FFFF_FFFF_FFFF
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

    def _encode_all_into(self, enc_ptrs: FusedEncodePtrs, *, flags: int = FUSED_FLAG_ALL) -> None:
        """Single-C-ABI + single-Rayon-barrier fused encoding directly into caller-owned `enc_ptrs`."""
        rc = int(
            self.bridge.lib.unigame_batch_encode_all(
                self._ptr, ctypes.byref(enc_ptrs), int(flags) & 0xFFFF_FFFF
            )
        )
        if rc != 0:
            raise RuntimeError(f"unigame_batch_encode_all failed with status {rc}")

    def encode_all(self, *, flags: int = FUSED_FLAG_ALL) -> None:
        """Single-C-ABI + single-Rayon-barrier fused encoding pass."""
        self._encode_all_into(self._fused_enc_ptrs, flags=flags)

    def _prepare_action_ptr(self, action_indices: Optional[Any]):
        """Resolves `action_indices` (`None` / `torch.Tensor` / `np.ndarray` / `Sequence[int]`) to a
        `POINTER(c_uint16)` and an optional temporary keepalive object."""
        return _resolve_action_indices_ptr(action_indices, self.batch_size, self.action_indices_buf)

    def _step_and_encode_ptr_into(
        self,
        act_ptr: Any,
        *,
        auto_reset: bool,
        step_ptrs: FusedStepPtrs,
        enc_ptrs: FusedEncodePtrs,
        flags: int = FUSED_FLAG_ALL,
    ) -> None:
        rc = int(
            self.bridge.lib.unigame_batch_step_and_encode(
                self._ptr,
                act_ptr,
                1 if auto_reset else 0,
                ctypes.byref(step_ptrs),
                ctypes.byref(enc_ptrs),
                int(flags) & 0xFFFF_FFFF,
            )
        )
        if rc != 0:
            raise RuntimeError(f"unigame_batch_step_and_encode failed with status {rc}")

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
        self._step_and_encode_ptr_into(
            act_ptr,
            auto_reset=auto_reset,
            step_ptrs=self._fused_step_ptrs,
            enc_ptrs=self._fused_enc_ptrs,
            flags=flags,
        )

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

    def verify_fuzz_safe(self, probe_episodes: int = 8, max_actions_cap: int = 4096) -> bool:
        """Verifies static bytecode safety and runs `probe_episodes` micro-sandbox admission rollouts
        enforcing `legal_actions <= max_actions_cap`, zero non-yielding infinite loops, particle
        conservation, and zero-sum `MoneyLedger` accounting."""
        if int(probe_episodes) <= 0 or int(max_actions_cap) <= 0:
            return False
        rc = int(
            self.bridge.lib.unigame_rule_verify_fuzz_safe(
                self._ptr, int(probe_episodes), int(max_actions_cap)
            )
        )
        return rc == 0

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


_BASE_ENCODE_KEYS: tuple[str, ...] = (
    "obs_tokens",
    "obs_lens",
    "action_tokens",
    "action_token_lens",
    "legal_mask",
    "num_legal",
    "current_seat",
    "episode_ids",
    "rule_indices",
    "rule_num_seats",
)
_META_ENCODE_KEYS: tuple[str, ...] = (
    "prefix_lens",
    "history_lens",
    "decision_lens",
    "history_ntp_starts",
    "history_ntp_ends",
    "seat_anchor_pos",
    "hidden_zone_anchor_pos",
    "action_macro_buckets",
    "action_declared_keys",
    "action_signatures",
    "infoset_keys",
    "choice_factors",
)
_BELIEF_ENCODE_KEYS: tuple[str, ...] = (
    "belief_targets",
    "hidden_capacities",
    "unseen_counts",
)
_LEAF_ENCODE_KEYS: tuple[str, ...] = ("leaf_features",)
_STEP_KEYS: tuple[str, ...] = (
    "rewards",
    "dones",
    "winning_group",
    "acted_episode_ids",
    "prev_actors",
    "terminal_flags",
    "last_event_tokens",
    "last_event_lens",
    "value_bucket_lo",
    "value_bucket_hi",
    "value_bucket_hi_weight",
    "unit_stakes",
)
_DUAL_SEED_XOR = 0x9E37_79B9_7F4A_7C15


def _bank_h2d_keys(flags: int, *, include_step: bool) -> tuple[str, ...]:
    keys: list[str] = list(_BASE_ENCODE_KEYS)
    if flags & FUSED_FLAG_META:
        keys.extend(_META_ENCODE_KEYS)
    if flags & FUSED_FLAG_BELIEF:
        keys.extend(_BELIEF_ENCODE_KEYS)
    if flags & FUSED_FLAG_LEAF:
        keys.extend(_LEAF_ENCODE_KEYS)
    if include_step:
        keys.extend(_STEP_KEYS)
    return tuple(keys)


def _resolve_torch_device_and_pin(
    device: str | Any = "auto",
    pin_memory: Optional[bool] = None,
):
    """Resolves `(torch.device, effective_pin_memory)` with safe CPU fallback when CUDA is unavailable."""
    import torch

    cuda_ok = bool(torch.cuda.is_available())
    if isinstance(device, str) and device.strip().lower() == "auto":
        dev = torch.device("cuda" if cuda_ok else "cpu")
    else:
        dev = torch.device(device)

    if dev.type == "cuda" and not cuda_ok:
        raise RuntimeError(
            f"Requested CUDA device '{dev}', but torch.cuda.is_available() is False. "
            f"Use device='auto' or device='cpu' on CPU-only machines."
        )

    want_pin = (dev.type == "cuda") if pin_memory is None else bool(pin_memory)
    eff_pin = bool(want_pin and cuda_ok)
    return dev, eff_pin


class _TensorBufferBank:
    """Self-contained zero-copy host (optionally CUDA page-locked) + optional GPU mirror buffer bank.

    Every host tensor's raw `.data_ptr()` is bound directly into `FusedEncodePtrs` / `FusedStepPtrs`
    so `libunigame_vm` writes directly into contiguous CPU or CUDA pinned memory with zero intermediate
    copies. Rust's 4-way `RowWatermarkRing` tracks each bank's distinct buffer addresses automatically.
    """

    def __init__(
        self,
        batch_size: int,
        max_seq_len: int,
        max_actions: int,
        *,
        device: Any,
        pin_memory: bool,
    ) -> None:
        import torch

        b, l, a = int(batch_size), int(max_seq_len), int(max_actions)
        self.batch_size = b
        self.max_seq_len = l
        self.max_actions = a
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.pin_memory = bool(pin_memory)

        def _alloc(shape: tuple[int, ...], dtype: Any):
            return torch.zeros(shape, dtype=dtype, pin_memory=self.pin_memory)

        specs: tuple[tuple[str, tuple[int, ...], Any], ...] = (
            ("obs_tokens", (b, l), torch.uint16),
            ("obs_lens", (b,), torch.uint16),
            ("action_tokens", (b, a, ACTION_TOKEN_STRIDE), torch.uint16),
            ("action_token_lens", (b, a), torch.uint8),
            ("legal_mask", (b, a), torch.uint8),
            ("num_legal", (b,), torch.uint16),
            ("current_seat", (b,), torch.uint8),
            ("episode_ids", (b,), torch.uint64),
            ("rule_indices", (b,), torch.uint16),
            ("rule_num_seats", (b,), torch.uint8),
            ("prefix_lens", (b,), torch.uint16),
            ("history_lens", (b,), torch.uint16),
            ("decision_lens", (b,), torch.uint16),
            ("history_ntp_starts", (b,), torch.uint16),
            ("history_ntp_ends", (b,), torch.uint16),
            ("seat_anchor_pos", (b, MAX_SEATS), torch.int16),
            ("hidden_zone_anchor_pos", (b, 3), torch.int16),
            ("action_macro_buckets", (b, a), torch.uint8),
            ("action_declared_keys", (b, a), torch.int16),
            ("action_signatures", (b, a), torch.uint64),
            ("infoset_keys", (b,), torch.uint64),
            ("choice_factors", (b,), torch.uint16),
            ("belief_targets", (b, BELIEF_NUM_CONTAINERS, MAX_TYPES), torch.uint8),
            ("hidden_capacities", (b, BELIEF_NUM_CONTAINERS), torch.uint16),
            ("unseen_counts", (b, MAX_TYPES), torch.uint8),
            ("leaf_features", (b, FAST_LEAF_FEATURE_DIM), torch.float32),
            ("rewards", (b, MAX_SEATS), torch.float32),
            ("dones", (b,), torch.uint8),
            ("winning_group", (b,), torch.int8),
            ("acted_episode_ids", (b,), torch.uint64),
            ("prev_actors", (b,), torch.uint8),
            ("terminal_flags", (b,), torch.uint8),
            ("last_event_tokens", (b, ACTION_TOKEN_STRIDE), torch.uint16),
            ("last_event_lens", (b,), torch.uint8),
            ("value_bucket_lo", (b, MAX_SEATS), torch.uint8),
            ("value_bucket_hi", (b, MAX_SEATS), torch.uint8),
            ("value_bucket_hi_weight", (b, MAX_SEATS), torch.float32),
            ("unit_stakes", (b,), torch.float32),
        )

        self.host_tensors: dict[str, Any] = {name: _alloc(shape, dt) for name, shape, dt in specs}
        self.action_buf = torch.zeros((b,), dtype=torch.uint16)
        self.action_c_ptr = ctypes.cast(int(self.action_buf.data_ptr()), POINTER(c_uint16))

        def _ptr(name: str, c_type: Any):
            t = self.host_tensors[name]
            return ctypes.cast(int(t.data_ptr()), POINTER(c_type))

        self.enc_ptrs = FusedEncodePtrs(
            out_obs_tokens=_ptr("obs_tokens", c_uint16),
            out_obs_lens=_ptr("obs_lens", c_uint16),
            out_action_tokens=_ptr("action_tokens", c_uint16),
            out_action_token_lens=_ptr("action_token_lens", c_uint8),
            out_legal_mask=_ptr("legal_mask", c_uint8),
            out_num_legal=_ptr("num_legal", c_uint16),
            out_current_seat=_ptr("current_seat", c_uint8),
            out_episode_ids=_ptr("episode_ids", c_uint64),
            out_rule_indices=_ptr("rule_indices", c_uint16),
            out_rule_num_seats=_ptr("rule_num_seats", c_uint8),
            out_prefix_lens=_ptr("prefix_lens", c_uint16),
            out_history_lens=_ptr("history_lens", c_uint16),
            out_decision_lens=_ptr("decision_lens", c_uint16),
            out_history_ntp_starts=_ptr("history_ntp_starts", c_uint16),
            out_history_ntp_ends=_ptr("history_ntp_ends", c_uint16),
            out_seat_anchor_pos=_ptr("seat_anchor_pos", c_int16),
            out_hidden_zone_anchor_pos=_ptr("hidden_zone_anchor_pos", c_int16),
            out_action_macro_buckets=_ptr("action_macro_buckets", c_uint8),
            out_action_declared_keys=_ptr("action_declared_keys", c_int16),
            out_action_signatures=_ptr("action_signatures", c_uint64),
            out_infoset_keys=_ptr("infoset_keys", c_uint64),
            out_choice_factors=_ptr("choice_factors", c_uint16),
            out_belief_targets=_ptr("belief_targets", c_uint8),
            out_hidden_capacities=_ptr("hidden_capacities", c_uint16),
            out_unseen_counts=_ptr("unseen_counts", c_uint8),
            out_leaf_features=_ptr("leaf_features", c_float),
        )
        self.step_ptrs = FusedStepPtrs(
            out_rewards=_ptr("rewards", c_float),
            out_dones=_ptr("dones", c_uint8),
            out_winning_group=_ptr("winning_group", c_int8),
            out_episode_ids=_ptr("acted_episode_ids", c_uint64),
            out_prev_actors=_ptr("prev_actors", c_uint8),
            out_terminal_flags=_ptr("terminal_flags", c_uint8),
            out_last_event_tokens=_ptr("last_event_tokens", c_uint16),
            out_last_event_lens=_ptr("last_event_lens", c_uint8),
            out_value_bucket_lo=_ptr("value_bucket_lo", c_uint8),
            out_value_bucket_hi=_ptr("value_bucket_hi", c_uint8),
            out_value_bucket_hi_weight=_ptr("value_bucket_hi_weight", c_float),
            out_unit_stakes=_ptr("unit_stakes", c_float),
        )

        self._h2d_pending = False
        self._consumer_recorded = False
        if self.is_cuda:
            self.device_tensors = {
                name: torch.zeros(shape, dtype=dt, device=self.device)
                for name, shape, dt in specs
            }
            self.h2d_ready_event = torch.cuda.Event()
            self.consumer_done_event = torch.cuda.Event()
        else:
            self.device_tensors = self.host_tensors
            self.h2d_ready_event = None
            self.consumer_done_event = None

    def zero_step_host_tensors(self) -> None:
        for k in _STEP_KEYS:
            self.host_tensors[k].zero_()

    def wait_host_writable(self) -> None:
        """Ensures any previous async H2D DMA reading from `host_tensors` has completed before Rust
        overwrites this bank."""
        if self.is_cuda and self._h2d_pending and self.h2d_ready_event is not None:
            self.h2d_ready_event.synchronize()
            self._h2d_pending = False

    def enqueue_h2d(self, h2d_stream: Any, keys: tuple[str, ...]) -> None:
        """Issues non-blocking H2D DMA copies on dedicated CUDA stream and records `h2d_ready_event`."""
        if not self.is_cuda or h2d_stream is None:
            return
        import torch

        with torch.cuda.device(self.device), torch.cuda.stream(h2d_stream):
            if self._consumer_recorded and self.consumer_done_event is not None:
                h2d_stream.wait_event(self.consumer_done_event)
            for k in keys:
                self.device_tensors[k].copy_(self.host_tensors[k], non_blocking=True)
            if self.h2d_ready_event is not None:
                self.h2d_ready_event.record(h2d_stream)
                self._h2d_pending = True

    def wait_device_ready(self) -> None:
        """GPU-side stream dependency (zero CPU stall) ensuring current CUDA stream waits for H2D DMA."""
        if not self.is_cuda or self.h2d_ready_event is None:
            return
        import torch

        torch.cuda.current_stream(self.device).wait_event(self.h2d_ready_event)

    def mark_consumer_done(self) -> None:
        """Records consumer-stream completion event before handing this bank back to background H2D."""
        if not self.is_cuda or self.consumer_done_event is None:
            return
        import torch

        self.consumer_done_event.record(torch.cuda.current_stream(self.device))
        self._consumer_recorded = True


class AsyncDoubleBufferedEnv:
    """Ping-Pong pinned-memory asynchronous double-buffered collector for PyTorch CPU & CUDA training.

    Supports two zero-race operating modes through one unified API (`reset_async`,
    `submit_actions_async`, `recv_next_batch`, `step_async`, `with ... as aenv:`):

    1. **Dual Sub-Batch True Overlap Mode** (`split_sub_batches=True` or explicit `(env_a, env_b)`):
       Splits `B` episodes into two independent sub-environments (`env_0` <-> `Bank[0]`,
       `env_1` <-> `Bank[1]`). While the main thread executes PyTorch Forward+Backward on `Bank[0]`,
       the background worker (with GIL released inside Rust/Rayon + dedicated CUDA H2D stream)
       concurrently executes `step_and_encode` + async H2D DMA on `Bank[1]`, achieving near-100%
       overlap and <10% main-thread VM wait overhead.
    2. **Single-Env Dual-Bank Mode** (`split_sub_batches=False` with a single env):
       Alternates `Bank[0]` and `Bank[1]` on the same `env._ptr` (leveraging Rust's 4-way
       `RowWatermarkRing`). Once actions are submitted after forward pass, the background worker
       steps `env` into the idle bank while the main thread finishes backward/optimizer/logging on
       the current bank without any data overwrite or clone.
    """

    def __init__(
        self,
        env_or_pair: VectorizedUniGameEnv | tuple[VectorizedUniGameEnv, VectorizedUniGameEnv],
        *,
        split_sub_batches: bool = False,
        device: str | Any = "auto",
        pin_memory: Optional[bool] = None,
        auto_reset: bool = True,
        flags: int = FUSED_FLAG_ALL,
        seed: Optional[int] = None,
    ) -> None:
        self.device, self.pin_memory = _resolve_torch_device_and_pin(device, pin_memory)
        self.auto_reset = bool(auto_reset)
        self.flags = int(flags) & 0xFFFF_FFFF
        self._owns_envs = False

        if isinstance(env_or_pair, tuple):
            if len(env_or_pair) != 2:
                raise ValueError("env_or_pair tuple must contain exactly 2 environments (env_a, env_b)")
            env_a, env_b = env_or_pair
            if not isinstance(env_a, VectorizedUniGameEnv) or not isinstance(env_b, VectorizedUniGameEnv):
                raise TypeError("Both elements of env_or_pair must be VectorizedUniGameEnv instances")
            if (
                env_a.batch_size != env_b.batch_size
                or env_a.max_seq_len != env_b.max_seq_len
                or env_a.max_actions != env_b.max_actions
            ):
                raise ValueError(
                    "Dual environments must share identical (batch_size, max_seq_len, max_actions)"
                )
            self.mode = "dual"
            self._envs: list[VectorizedUniGameEnv] = [env_a, env_b]
            self.seed = int(env_a.seed if seed is None else seed) & 0xFFFF_FFFF_FFFF_FFFF
        elif isinstance(env_or_pair, VectorizedUniGameEnv):
            base_env = env_or_pair
            self.seed = int(base_env.seed if seed is None else seed) & 0xFFFF_FFFF_FFFF_FFFF
            if split_sub_batches:
                if base_env.batch_size < 2 or (base_env.batch_size % 2) != 0:
                    raise ValueError(
                        f"split_sub_batches=True requires an even batch_size >= 2, got {base_env.batch_size}"
                    )
                sub_b = base_env.batch_size // 2
                s0 = self.seed
                s1 = (self.seed ^ _DUAL_SEED_XOR) & 0xFFFF_FFFF_FFFF_FFFF
                if isinstance(base_env, MultiRuleVectorizedEnv):
                    env_a = MultiRuleVectorizedEnv(
                        base_env.rules,
                        base_env.weights,
                        batch_size=sub_b,
                        seed=s0,
                        max_seq_len=base_env.max_seq_len,
                        max_actions=base_env.max_actions,
                        permute_symmetry=base_env.permute_symmetry,
                        resample_rule_on_reset=base_env.resample_rule_on_reset,
                    )
                    env_b = MultiRuleVectorizedEnv(
                        base_env.rules,
                        base_env.weights,
                        batch_size=sub_b,
                        seed=s1,
                        max_seq_len=base_env.max_seq_len,
                        max_actions=base_env.max_actions,
                        permute_symmetry=base_env.permute_symmetry,
                        resample_rule_on_reset=base_env.resample_rule_on_reset,
                    )
                else:
                    env_a = VectorizedUniGameEnv(
                        base_env.rule,
                        batch_size=sub_b,
                        seed=s0,
                        max_seq_len=base_env.max_seq_len,
                        max_actions=base_env.max_actions,
                        permute_symmetry=base_env.permute_symmetry,
                    )
                    env_b = VectorizedUniGameEnv(
                        base_env.rule,
                        batch_size=sub_b,
                        seed=s1,
                        max_seq_len=base_env.max_seq_len,
                        max_actions=base_env.max_actions,
                        permute_symmetry=base_env.permute_symmetry,
                    )
                self.mode = "dual"
                self._envs = [env_a, env_b]
                self._owns_envs = True
            else:
                self.mode = "single"
                self._envs = [base_env]
        else:
            raise TypeError(
                "env_or_pair must be a VectorizedUniGameEnv, MultiRuleVectorizedEnv, or a 2-tuple of them"
            )

        ref = self._envs[0]
        self.batch_size = ref.batch_size
        self.total_batch_size = ref.batch_size * len(self._envs)
        self.max_seq_len = ref.max_seq_len
        self.max_actions = ref.max_actions

        self._banks: tuple[_TensorBufferBank, _TensorBufferBank] = (
            _TensorBufferBank(
                self.batch_size,
                self.max_seq_len,
                self.max_actions,
                device=self.device,
                pin_memory=self.pin_memory,
            ),
            _TensorBufferBank(
                self.batch_size,
                self.max_seq_len,
                self.max_actions,
                device=self.device,
                pin_memory=self.pin_memory,
            ),
        )

        if self.device.type == "cuda":
            import torch

            self._h2d_stream: Any = torch.cuda.Stream(device=self.device)
        else:
            self._h2d_stream = None

        self._ready_events: tuple[threading.Event, threading.Event] = (
            threading.Event(),
            threading.Event(),
        )
        self._cmd_q: queue.Queue[tuple[Any, ...]] = queue.Queue()
        self._worker_exc: Optional[BaseException] = None
        self._closed = False

        self._active_bank: Optional[int] = None
        self._next_recv_bank: Optional[int] = None
        self._submitted_for_active = False

        self._worker = threading.Thread(
            target=self._worker_loop,
            name=f"unigame-async-{self.mode}",
            daemon=True,
        )
        self._worker.start()

    @property
    def active_bank_idx(self) -> Optional[int]:
        """Currently checked-out bank index (`0` or `1`), or `None` before `reset_async()`."""
        return self._active_bank

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def envs(self) -> tuple[VectorizedUniGameEnv, ...]:
        return tuple(self._envs)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("AsyncDoubleBufferedEnv is already closed")

    def _check_worker_health(self) -> None:
        if self._worker_exc is not None:
            exc = self._worker_exc
            raise RuntimeError(f"AsyncDoubleBufferedEnv worker failed: {exc}") from exc

    def _drain_worker(self) -> None:
        self._check_worker_health()
        done_ev = threading.Event()
        self._cmd_q.put(("drain", done_ev))
        done_ev.wait()
        self._check_worker_health()

    def _worker_loop(self) -> None:
        while True:
            item = self._cmd_q.get()
            op = item[0]
            if op == "stop":
                return
            try:
                if op == "drain":
                    item[1].set()
                elif op == "reset_encode":
                    _, bank_idx, env_idx, seed_val, flags_val = item
                    bank = self._banks[bank_idx]
                    env = self._envs[env_idx]
                    bank.wait_host_writable()
                    env.bridge.lib.unigame_batch_reset(env._ptr, int(seed_val) & 0xFFFF_FFFF_FFFF_FFFF)
                    bank.zero_step_host_tensors()
                    env._encode_all_into(bank.enc_ptrs, flags=flags_val)
                    bank.enqueue_h2d(self._h2d_stream, _bank_h2d_keys(flags_val, include_step=True))
                    self._ready_events[bank_idx].set()
                elif op == "step_encode":
                    _, bank_idx, env_idx, act_ptr, _keepalive, auto_reset_val, flags_val = item
                    bank = self._banks[bank_idx]
                    env = self._envs[env_idx]
                    bank.wait_host_writable()
                    env._step_and_encode_ptr_into(
                        act_ptr,
                        auto_reset=auto_reset_val,
                        step_ptrs=bank.step_ptrs,
                        enc_ptrs=bank.enc_ptrs,
                        flags=flags_val,
                    )
                    bank.enqueue_h2d(self._h2d_stream, _bank_h2d_keys(flags_val, include_step=True))
                    self._ready_events[bank_idx].set()
                elif op == "upsert_rule":
                    _, pool_idx, rule, weight, done_ev = item
                    for env in self._envs:
                        if not isinstance(env, MultiRuleVectorizedEnv):
                            raise TypeError(
                                "upsert_rule() is only supported when wrapping MultiRuleVectorizedEnv"
                            )
                        env.upsert_rule(pool_idx, rule, weight=weight)
                    done_ev.set()
                else:
                    raise RuntimeError(f"Unknown async worker op: {op!r}")
            except BaseException as exc:  # noqa: BLE001
                self._worker_exc = exc
                self._ready_events[0].set()
                self._ready_events[1].set()
                if op in ("drain", "upsert_rule") and len(item) >= 2:
                    maybe_ev = item[-1]
                    if isinstance(maybe_ev, threading.Event):
                        maybe_ev.set()
                return

    def reset_async(
        self,
        seed: Optional[int | tuple[int, int]] = None,
        *,
        flags: Optional[int] = None,
    ) -> dict[str, Any]:
        """Resets underlying environment(s), primes Bank[0] (and Bank[1] concurrently in dual mode),
        and returns Bank[0]'s ready TensorDict on `self.device`."""
        self._check_open()
        self._drain_worker()

        eff_flags = self.flags if flags is None else (int(flags) & 0xFFFF_FFFF)
        if seed is None:
            s0 = self.seed
            s1 = (self.seed ^ _DUAL_SEED_XOR) & 0xFFFF_FFFF_FFFF_FFFF
        elif isinstance(seed, tuple):
            if len(seed) != 2:
                raise ValueError("seed tuple must have length 2: (seed_0, seed_1)")
            s0 = int(seed[0]) & 0xFFFF_FFFF_FFFF_FFFF
            s1 = int(seed[1]) & 0xFFFF_FFFF_FFFF_FFFF
        else:
            s0 = int(seed) & 0xFFFF_FFFF_FFFF_FFFF
            s1 = (s0 ^ _DUAL_SEED_XOR) & 0xFFFF_FFFF_FFFF_FFFF

        self._ready_events[0].clear()
        self._ready_events[1].clear()
        self._cmd_q.put(("reset_encode", 0, 0, s0, eff_flags))
        if self.mode == "dual":
            self._cmd_q.put(("reset_encode", 1, 1, s1, eff_flags))

        self._ready_events[0].wait()
        self._check_worker_health()
        self._banks[0].wait_device_ready()

        self._active_bank = 0
        self._next_recv_bank = 1 if self.mode == "dual" else None
        self._submitted_for_active = False
        return self._banks[0].device_tensors

    def submit_actions_async(
        self,
        actions: Any,
        *,
        auto_reset: Optional[bool] = None,
        flags: Optional[int] = None,
    ) -> None:
        """Non-blocking handoff of `actions` for the currently active bank to the background worker.

        - In `dual` mode: schedules `env[cur].step_and_encode(actions) -> Bank[cur]` while `Bank[1-cur]`
          is already prepared (or finishing) in the background for `recv_next_batch()`.
        - In `single` mode: schedules `env[0].step_and_encode(actions) -> Bank[1-cur]` while `Bank[cur]`
          remains untouched and readable for backward/optimizer/logging until `recv_next_batch()`.
        """
        self._check_open()
        self._check_worker_health()
        if self._active_bank is None:
            raise RuntimeError("reset_async() must be called before submit_actions_async()")
        if self._submitted_for_active:
            raise RuntimeError("Actions already submitted for active bank; call recv_next_batch() first")

        eff_auto_reset = self.auto_reset if auto_reset is None else bool(auto_reset)
        eff_flags = self.flags if flags is None else (int(flags) & 0xFFFF_FFFF)
        cur = self._active_bank

        if self.mode == "dual":
            target_bank_idx = cur
            target_env_idx = cur
            bank = self._banks[target_bank_idx]
            _copy_actions_into_u16_tensor(actions, bank.action_buf)
            bank.mark_consumer_done()
            self._ready_events[target_bank_idx].clear()
            self._cmd_q.put(
                (
                    "step_encode",
                    target_bank_idx,
                    target_env_idx,
                    bank.action_c_ptr,
                    bank.action_buf,
                    eff_auto_reset,
                    eff_flags,
                )
            )
            self._next_recv_bank = 1 - cur
        else:
            target_bank_idx = 1 - cur
            bank = self._banks[target_bank_idx]
            _copy_actions_into_u16_tensor(actions, bank.action_buf)
            self._ready_events[target_bank_idx].clear()
            self._cmd_q.put(
                (
                    "step_encode",
                    target_bank_idx,
                    0,
                    bank.action_c_ptr,
                    bank.action_buf,
                    eff_auto_reset,
                    eff_flags,
                )
            )
            self._next_recv_bank = target_bank_idx

        self._submitted_for_active = True

    def recv_next_batch(self) -> dict[str, Any]:
        """Receives the next ready TensorDict on `self.device` (near-zero wait in dual overlap mode)."""
        self._check_open()
        self._check_worker_health()
        if self._active_bank is None or not self._submitted_for_active or self._next_recv_bank is None:
            raise RuntimeError("submit_actions_async() must be called before recv_next_batch()")

        prev = self._active_bank
        nxt = self._next_recv_bank
        if self.mode == "single":
            self._banks[prev].mark_consumer_done()

        self._ready_events[nxt].wait()
        self._check_worker_health()
        self._banks[nxt].wait_device_ready()

        self._active_bank = nxt
        self._next_recv_bank = (1 - nxt) if self.mode == "dual" else None
        self._submitted_for_active = False
        return self._banks[nxt].device_tensors

    def step_async(
        self,
        actions: Any,
        *,
        auto_reset: Optional[bool] = None,
        flags: Optional[int] = None,
    ) -> dict[str, Any]:
        """Convenience wrapper performing `submit_actions_async(actions)` + `recv_next_batch()`."""
        self.submit_actions_async(actions, auto_reset=auto_reset, flags=flags)
        return self.recv_next_batch()

    def upsert_rule(self, pool_idx: int, rule: CompiledGameRule, weight: float = 1.0) -> None:
        """Thread-safe Fuzzer rule hot-swap executed serialized on the background worker thread."""
        self._check_open()
        self._check_worker_health()
        done_ev = threading.Event()
        self._cmd_q.put(("upsert_rule", int(pool_idx), rule, float(weight), done_ev))
        done_ev.wait()
        self._check_worker_health()

    def close(self) -> None:
        """Stops background worker cleanly, synchronizes any pending CUDA H2D stream, and frees owned envs."""
        if getattr(self, "_closed", True):
            return
        self._closed = True
        worker = getattr(self, "_worker", None)
        if worker is not None and worker.is_alive():
            self._cmd_q.put(("stop", None))
            worker.join(timeout=10.0)
        if getattr(self, "_h2d_stream", None) is not None:
            try:
                self._h2d_stream.synchronize()
            except Exception:  # noqa: BLE001
                pass
            self._h2d_stream = None
        if getattr(self, "_owns_envs", False):
            self._envs.clear()

    def __enter__(self) -> "AsyncDoubleBufferedEnv":
        self._check_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass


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
    assert int(bridge.lib.unigame_rule_verify_fuzz_safe(c_void_p(0), 8, 4096)) == -1
    compiled_rules: list[CompiledGameRule] = []

    for gpath in games:
        rule_ts = CompiledGameRule(gpath, bridge=bridge)
        assert rule_ts.verify_fuzz_safe(probe_episodes=8, max_actions_cap=4096), (
            f"Canonical game {gpath.name} failed verify_fuzz_safe"
        )
        ugbc_blob = rule_ts.to_ugbc(strip_debug=True)
        assert ugbc_blob[:4] == b"UGBC", "Missing UGBC magic header"
        # Reload exclusively from stripped zero-string `.ugbc` binary image!
        rule = CompiledGameRule(ugbc_blob, virtual_name=f"{gpath.stem}.ugbc", bridge=bridge)
        assert rule.checksum64 == rule_ts.checksum64 and rule.checksum64 != 0
        assert rule.verify_fuzz_safe(probe_episodes=8, max_actions_cap=4096)
        assert not rule.verify_fuzz_safe(probe_episodes=0, max_actions_cap=4096)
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

    # Phase 2B Self-Test Suite: zero-copy action paths + AsyncDoubleBufferedEnv (single/dual/CUDA-path/errors)
    import torch

    # 1. Zero-copy action input paths (torch uint16, int64, non-contiguous slice, numpy, sequence, bounds)
    act_env_a = VectorizedUniGameEnv(compiled_rules[4], batch_size=8, seed=20261231, max_seq_len=512, max_actions=128)
    act_env_b = VectorizedUniGameEnv(compiled_rules[4], batch_size=8, seed=20261231, max_seq_len=512, max_actions=128)
    act_env_a.encode_all(flags=FUSED_FLAG_ALL)
    act_env_b.encode_all(flags=FUSED_FLAG_ALL)

    views_a = act_env_a.torch_views()
    raw_u16 = (torch.arange(8, dtype=torch.int64) % views_a["num_legal"].to(torch.int64).clamp(min=1)).to(torch.uint16)
    ptr_u16, keep_u16 = act_env_a._prepare_action_ptr(raw_u16)
    assert ctypes.cast(ptr_u16, c_void_p).value == int(raw_u16.data_ptr()), "CPU contiguous uint16 must be zero-copy"
    assert keep_u16 is raw_u16

    act_env_a.step_and_encode(raw_u16, auto_reset=True)
    act_env_b.step_and_encode(raw_u16.to(torch.int64), auto_reset=True)
    assert bytes(act_env_a.obs_tokens_buf) == bytes(act_env_b.obs_tokens_buf)

    # Non-contiguous tensor slice, NumPy uint16/int64 zero-copy & list validation
    non_contig = torch.zeros(16, dtype=torch.uint16)[::2]
    act_env_a.step_and_encode(non_contig, auto_reset=True)
    act_env_b.step_and_encode([0] * 8, auto_reset=True)
    assert bytes(act_env_a.obs_tokens_buf) == bytes(act_env_b.obs_tokens_buf)

    import numpy as np

    np_u16 = np.zeros(8, dtype=np.uint16)
    ptr_np, keep_np = act_env_a._prepare_action_ptr(np_u16)
    assert ctypes.cast(ptr_np, c_void_p).value == int(np_u16.ctypes.data), "Contiguous np.uint16 must be zero-copy"
    assert keep_np is np_u16
    act_env_a.step_and_encode(np_u16, auto_reset=True)
    act_env_b.step_and_encode(np.zeros(8, dtype=np.int64), auto_reset=True)
    assert bytes(act_env_a.obs_tokens_buf) == bytes(act_env_b.obs_tokens_buf)

    for bad_input in (torch.zeros(7, dtype=torch.uint16), np.zeros(7, dtype=np.uint16), [0] * 7):
        try:
            act_env_a.step_and_encode(bad_input)
            raise AssertionError("Expected ValueError for undersized action_indices")
        except ValueError:
            pass

    # 2. AsyncDoubleBufferedEnv: Single-Env Dual-Bank mode (bit-exact vs sync + bank isolation)
    sync_ref = VectorizedUniGameEnv(compiled_rules[5], batch_size=8, seed=777, max_seq_len=512, max_actions=128)
    async_base = VectorizedUniGameEnv(compiled_rules[5], batch_size=8, seed=777, max_seq_len=512, max_actions=128)
    sync_ref.reset(seed=777)
    sync_ref.encode_all(flags=FUSED_FLAG_ALL)
    sync_views = sync_ref.torch_views()

    with AsyncDoubleBufferedEnv(
        async_base,
        split_sub_batches=False,
        device="auto",
        pin_memory=True,  # safely degrades to False on CPU-only machine
    ) as aenv_single:
        assert aenv_single.mode == "single"
        assert aenv_single.pin_memory == bool(torch.cuda.is_available())
        batch = aenv_single.reset_async(seed=777)
        assert aenv_single.active_bank_idx == 0
        assert torch.equal(batch["obs_tokens"].cpu(), sync_views["obs_tokens"])
        assert torch.equal(batch["action_tokens"].cpu(), sync_views["action_tokens"])

        for st_i in range(20):
            nl = batch["num_legal"].cpu().to(torch.int64).clamp(min=1)
            acts_t = (torch.arange(8, dtype=torch.int64) + st_i) % nl
            obs_snapshot_before = batch["obs_tokens"].cpu().clone()

            # Submit actions for Bank[cur]; worker writes Bank[1-cur] while Bank[cur] stays intact!
            aenv_single.submit_actions_async(acts_t)
            sync_ref.step_and_encode(acts_t, auto_reset=True, flags=FUSED_FLAG_ALL)
            assert torch.equal(batch["obs_tokens"].cpu(), obs_snapshot_before), "Active bank mutated mid-step!"

            batch = aenv_single.recv_next_batch()
            assert aenv_single.active_bank_idx == ((st_i + 1) % 2)
            assert torch.equal(batch["obs_tokens"].cpu(), sync_views["obs_tokens"])
            assert torch.equal(batch["rewards"].cpu(), sync_views["rewards"])
            assert torch.equal(batch["acted_episode_ids"].cpu(), sync_views["acted_episode_ids"])
            assert torch.equal(batch["episode_ids"].cpu(), sync_views["episode_ids"])
            assert torch.equal(batch["belief_targets"].cpu(), sync_views["belief_targets"])
    assert aenv_single.closed

    # 3. AsyncDoubleBufferedEnv: Dual Sub-Batch Overlap mode (`split_sub_batches=True`) on 14-rule MultiRule
    seed0 = 20261231
    seed1 = (seed0 ^ _DUAL_SEED_XOR) & 0xFFFF_FFFF_FFFF_FFFF
    ref_half_0 = MultiRuleVectorizedEnv(
        compiled_rules, batch_size=16, seed=seed0, max_seq_len=512, max_actions=128, resample_rule_on_reset=True
    )
    ref_half_1 = MultiRuleVectorizedEnv(
        compiled_rules, batch_size=16, seed=seed1, max_seq_len=512, max_actions=128, resample_rule_on_reset=True
    )
    ref_half_0.encode_all(flags=FUSED_FLAG_ALL)
    ref_half_1.encode_all(flags=FUSED_FLAG_ALL)
    ref_halves = (ref_half_0, ref_half_1)
    ref_views = (ref_half_0.torch_views(), ref_half_1.torch_views())

    multi_proto = MultiRuleVectorizedEnv(
        compiled_rules, batch_size=32, seed=seed0, max_seq_len=512, max_actions=128, resample_rule_on_reset=True
    )
    with AsyncDoubleBufferedEnv(multi_proto, split_sub_batches=True, device="auto") as aenv_dual:
        assert aenv_dual.mode == "dual"
        assert aenv_dual.batch_size == 16 and aenv_dual.total_batch_size == 32
        batch = aenv_dual.reset_async(seed=seed0)
        assert aenv_dual.active_bank_idx == 0

        for step_d in range(30):
            cur_bank = aenv_dual.active_bank_idx
            assert cur_bank == (step_d % 2)
            assert torch.equal(batch["obs_tokens"].cpu(), ref_views[cur_bank]["obs_tokens"])
            assert torch.equal(batch["rule_indices"].cpu(), ref_views[cur_bank]["rule_indices"])
            assert torch.equal(batch["belief_targets"].cpu(), ref_views[cur_bank]["belief_targets"])
            assert torch.equal(batch["rewards"].cpu(), ref_views[cur_bank]["rewards"])

            if step_d == 10:
                aenv_dual.upsert_rule(14, compiled_rules[2], weight=4.0)
                ref_half_0.upsert_rule(14, compiled_rules[2], weight=4.0)
                ref_half_1.upsert_rule(14, compiled_rules[2], weight=4.0)

            nl = batch["num_legal"].cpu().to(torch.int64).clamp(min=1)
            acts_d = ((torch.arange(16, dtype=torch.int64) * 3 + step_d) % nl).to(torch.uint16)
            ref_halves[cur_bank].step_and_encode(acts_d, auto_reset=True, flags=FUSED_FLAG_ALL)
            batch = aenv_dual.step_async(acts_d)
    assert aenv_dual.closed
    aenv_dual.close()  # idempotent close

    # 4. AsyncDoubleBufferedEnv: Explicit (env_a, env_b) pair + worker exception propagation without deadlock
    pair_a = VectorizedUniGameEnv(compiled_rules[0], batch_size=4, seed=11, max_seq_len=256, max_actions=64)
    pair_b = VectorizedUniGameEnv(compiled_rules[0], batch_size=4, seed=22, max_seq_len=256, max_actions=64)
    with AsyncDoubleBufferedEnv((pair_a, pair_b), device="cpu", pin_memory=False) as aenv_pair:
        assert aenv_pair.mode == "dual"
        b0 = aenv_pair.reset_async(seed=(11, 22))
        assert b0["obs_tokens"].shape == (4, 256)
        b1 = aenv_pair.step_async([0, 0, 0, 0])
        assert aenv_pair.active_bank_idx == 1
        assert b1["obs_tokens"].shape == (4, 256)
        try:
            aenv_pair.upsert_rule(0, compiled_rules[1], weight=1.0)
            raise AssertionError("Expected RuntimeError wrapping TypeError from worker thread")
        except RuntimeError as exc:
            assert "MultiRuleVectorizedEnv" in str(exc)

    # 5. Verify CUDA device/pin resolution & H2D key coverage logic
    dev_auto, pin_auto = _resolve_torch_device_and_pin("auto", None)
    assert dev_auto.type == ("cuda" if torch.cuda.is_available() else "cpu")
    assert pin_auto == bool(torch.cuda.is_available())
    if not torch.cuda.is_available():
        dev_cpu, pin_cpu = _resolve_torch_device_and_pin("cpu", True)
        assert dev_cpu.type == "cpu" and pin_cpu is False
        try:
            _resolve_torch_device_and_pin("cuda", True)
            raise AssertionError("Expected RuntimeError when forcing CUDA on CPU-only machine")
        except RuntimeError:
            pass
    assert len(_bank_h2d_keys(FUSED_FLAG_ALL, include_step=True)) == 38
    assert len(_bank_h2d_keys(0, include_step=False)) == len(_BASE_ENCODE_KEYS)

    # 6. Phase 3A Fuzzer admission gate & shared-history 64-particle `clone_determinize` self-tests
    #    - `doudizhu_54` opening hand has > 40 legal moves -> must be rejected if `max_actions_cap=4`!
    ddz_rule = next(r for g, r in zip(games, compiled_rules) if g.stem == "doudizhu_54")
    assert not ddz_rule.verify_fuzz_safe(probe_episodes=4, max_actions_cap=4), (
        "verify_fuzz_safe must reject rule exceeding max_actions_cap"
    )
    det_base = VectorizedUniGameEnv(ddz_rule, batch_size=2, seed=20261231, max_seq_len=1024, max_actions=128)
    det_base.encode_all(flags=FUSED_FLAG_ALL)
    for _ in range(6):
        pick0 = min(1, max(0, int(det_base.num_legal_buf[0]) - 1))
        det_base.step_and_encode([pick0, 0], auto_reset=True, flags=FUSED_FLAG_ALL)
    obs_actor = int(det_base.current_seat_buf[0])
    root_ik64 = int(det_base.infoset_keys_buf[0])
    det64 = det_base.clone_determinize(0, 64, observer_seat=obs_actor, seed=998877)
    det64.encode_all(flags=FUSED_FLAG_ALL)
    base_hist_len = int(det_base.history_lens_buf[0])
    assert base_hist_len > 1
    for p_i in range(64):
        assert int(det64.infoset_keys_buf[p_i]) == root_ik64
        assert int(det64.history_lens_buf[p_i]) == base_hist_len
        _assert_slot_invariants(det64, p_i, ddz_rule.num_seats)
    det64.step_and_encode([0] * 64, auto_reset=True, flags=FUSED_FLAG_ALL)
    for p_i in range(64):
        _assert_slot_invariants(det64, p_i, ddz_rule.num_seats)

    print(
        f"[PYTHON_ZERO_COPY_BRIDGE_OK] Verified all {len(games)} games (.ugbc round-trip, STRIDE=40 zero-truncation, "
        f"fused step_and_encode bit-exactness, zero-copy tensor actions, 14-rule MultiRuleVectorizedEnv + Fuzzer upsert_rule, "
        f"AsyncDoubleBufferedEnv single/dual/CUDA-path, exact NTP/Sinkhorn anchors, 51-bucket Two-Hot payoffs, "
        f"extract_leaf_deltas, InfoSetKey & UGST) against {bridge.path.name}"
    )


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _run_self_test()
