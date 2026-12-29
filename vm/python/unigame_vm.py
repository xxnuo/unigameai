#!/usr/bin/env python3
"""Zero-Copy C-ABI Batch Tensor Bridge for `unigame-vm v1.3.0` (`|V| = 1024`).

Directly shares contiguous `ctypes` / `NumPy` / `PyTorch` (`torch.frombuffer`) memory
with `libunigame_vm` (`rayon` multi-core parallel execution, `.ugbc` zero-JS binary bytecode,
`UGST` state snapshots, FOSG tokenization, and `UniCardLM` + `Fast Leaf Head` training hooks):
  - `obs_tokens`:             `uint16  [B, max_seq_len]` in `0..1024`
  - `obs_lens`:               `uint16  [B]`
  - `prefix_lens`:            `uint16  [B]` (Static Prefix KV-Cache & L_NTP boundary)
  - `history_lens`:           `uint16  [B]` (Event history L_NTP span)
  - `decision_lens`:          `uint16  [B]` (Current Decision Frame span)
  - `seat_anchor_pos`:        `int16   [B, 10]` (`[TOK_SEAT_ANCHOR]` gather offsets, `-1` if unused)
  - `hidden_zone_anchor_pos`: `int16   [B, 3]` (`[TOK_HIDDEN_ZONE_ANCHOR]` offsets for Source/Aux0/Aux1)
  - `action_tokens`:          `uint16  [B, max_actions, 16]` in `0..1024`
  - `legal_mask`:             `uint8   [B, max_actions]` (`1` = legal, `0` = pad)
  - `num_legal`:              `uint16  [B]`
  - `choice_factors`:         `uint16  [B]` (unclamped branching factor K_t)
  - `action_macro_buckets`:   `uint8   [B, max_actions]` (Stage-1 macro family bucket)
  - `action_declared_keys`:   `int16   [B, max_actions]` (Stage-2 primary rank / option key)
  - `action_signatures`:      `uint64  [B, max_actions]` (deterministic 64-bit action hash)
  - `infoset_keys`:           `uint64  [B]` (zero-cheat FOSG 64-bit information-set hash)
  - `belief_targets`:         `uint8   [B, 13, 128]` (Sinkhorn L_Belief hidden count matrix)
  - `hidden_capacities`:      `uint16  [B, 13]` (Sinkhorn container capacities)
  - `unseen_counts`:          `uint8   [B, 128]` (Sinkhorn unseen copies per card token)
  - `leaf_features`:          `float32 [B, 64]` (`< 0.5M` Fast Leaf Head state delta features)
  - `current_seat`:           `uint8   [B]`
  - `rewards`:                `float32 [B, 10]` (zero-sum terminal `net_delta`)
  - `dones`:                  `uint8   [B]`
  - `winning_group`:          `int8    [B]`
"""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
from ctypes import (
    POINTER,
    c_bool,
    c_float,
    c_int8,
    c_int16,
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
import sys
from typing import Optional

VOCAB_SIZE = 1024
MAX_TYPES = 128
MAX_SEATS = 10
ACTION_TOKEN_STRIDE = 16
BELIEF_NUM_CONTAINERS = 13
FAST_LEAF_FEATURE_DIM = 64

TOK_SEAT_ANCHOR = 759
TOK_HIDDEN_ZONE_ANCHOR = 762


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

        lib.unigame_batch_reset.argtypes = [c_void_p, c_uint64]
        lib.unigame_batch_reset.restype = None

        lib.unigame_batch_encode.argtypes = [
            c_void_p,
            POINTER(c_uint16),
            POINTER(c_uint16),
            POINTER(c_uint16),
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
            raw = str(Path(path_or_source).resolve()).encode("utf-8")
            arr = (c_uint8 * len(raw)).from_buffer_copy(raw)
            ptr = self.bridge.lib.unigame_rule_compile_file(arr, len(raw), err_buf, len(err_buf))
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
        max_actions: int = 128,
        permute_symmetry: bool = True,
        _existing_ptr: Optional[c_void_p] = None,
    ) -> None:
        self.rule = rule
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

        b, l, a = self.batch_size, self.max_seq_len, self.max_actions
        self.obs_tokens_buf = (c_uint16 * (b * l))()
        self.obs_lens_buf = (c_uint16 * b)()
        self.prefix_lens_buf = (c_uint16 * b)()
        self.history_lens_buf = (c_uint16 * b)()
        self.decision_lens_buf = (c_uint16 * b)()
        self.seat_anchor_pos_buf = (c_int16 * (b * MAX_SEATS))()
        self.hidden_zone_anchor_pos_buf = (c_int16 * (b * 3))()

        self.action_tokens_buf = (c_uint16 * (b * a * ACTION_TOKEN_STRIDE))()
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
        self.action_indices_buf = (c_uint16 * b)()
        self.rewards_buf = (c_float * (b * MAX_SEATS))()
        self.dones_buf = (c_uint8 * b)()
        self.rollout_steps_buf = (c_uint32 * b)()
        self.winning_group_buf = (c_int8 * b)()

    def reset(self, seed: int = 42) -> None:
        self.bridge.lib.unigame_batch_reset(self._ptr, int(seed) & 0xFFFF_FFFF_FFFF_FFFF)

    def encode(self, *, with_metadata: bool = False) -> None:
        self.bridge.lib.unigame_batch_encode(
            self._ptr,
            self.obs_tokens_buf,
            self.obs_lens_buf,
            self.action_tokens_buf,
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

    def encode_training_batch(self) -> None:
        """One-call zero-copy full training pass: tokens + NTP/anchor metadata + Sinkhorn belief + Fast Leaf features."""
        self.encode(with_metadata=True)
        self.encode_belief_targets()
        self.encode_leaf_features()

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

    def step(self, action_indices: Optional[Sequence[int]] = None, *, auto_reset: bool = True) -> None:
        if action_indices is not None:
            for i in range(self.batch_size):
                self.action_indices_buf[i] = int(action_indices[i])
        self.bridge.lib.unigame_batch_step(
            self._ptr,
            self.action_indices_buf,
            bool(auto_reset),
            self.rewards_buf,
            self.dones_buf,
            self.winning_group_buf,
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
        ptr = self.bridge.lib.unigame_batch_clone_determinize(
            self._ptr,
            int(src_slot),
            p,
            int(observer_seat),
            int(seed) & 0xFFFF_FFFF_FFFF_FFFF,
        )
        if not ptr:
            raise RuntimeError("unigame_batch_clone_determinize returned null")
        return VectorizedUniGameEnv(
            self.rule,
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
            "seat_anchor_pos": torch.frombuffer(self.seat_anchor_pos_buf, dtype=torch.int16).view(b, MAX_SEATS),
            "hidden_zone_anchor_pos": torch.frombuffer(self.hidden_zone_anchor_pos_buf, dtype=torch.int16).view(b, 3),
            "action_tokens": torch.frombuffer(self.action_tokens_buf, dtype=torch.uint16).view(b, a, ACTION_TOKEN_STRIDE),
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
            "rewards": torch.frombuffer(self.rewards_buf, dtype=torch.float32).view(b, MAX_SEATS),
            "dones": torch.frombuffer(self.dones_buf, dtype=torch.uint8).view(b),
            "winning_group": torch.frombuffer(self.winning_group_buf, dtype=torch.int8).view(b),
        }

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr and ptr.value:
            self.bridge.lib.unigame_batch_free(ptr)
            self._ptr = c_void_p(0)


def _run_self_test() -> None:
    vm_dir = Path(__file__).resolve().parent.parent
    bridge = UniGameLib()
    games = sorted((vm_dir / "games").glob("*.ts"))
    assert len(games) == 14, f"Expected 14 games, found {len(games)}"
    for gpath in games:
        rule_ts = CompiledGameRule(gpath, bridge=bridge)
        ugbc_blob = rule_ts.to_ugbc(strip_debug=True)
        assert ugbc_blob[:4] == b"UGBC", "Missing UGBC magic header"
        # Reload exclusively from stripped zero-string `.ugbc` binary image!
        rule = CompiledGameRule(ugbc_blob, virtual_name=f"{gpath.stem}.ugbc", bridge=bridge)
        assert rule.checksum64 == rule_ts.checksum64 and rule.checksum64 != 0
        assert rule.num_seats == rule_ts.num_seats and rule.total_cards == rule_ts.total_cards

        env = VectorizedUniGameEnv(rule, batch_size=8, seed=20261223, max_seq_len=1024, max_actions=64)
        for step_i in range(20):
            env.encode_training_batch()
            for i in range(env.batch_size):
                olen = int(env.obs_lens_buf[i])
                plen = int(env.prefix_lens_buf[i])
                hlen = int(env.history_lens_buf[i])
                dlen = int(env.decision_lens_buf[i])
                assert 16 <= olen <= env.max_seq_len
                assert plen + hlen + dlen == olen, f"Segment sum {plen}+{hlen}+{dlen} != {olen}"
                nleg = int(env.num_legal_buf[i])
                assert nleg >= 1 and int(env.choice_factors_buf[i]) >= nleg

                # Verify seat & hidden-zone anchor offsets point to exact anchor tokens in `obs_tokens_buf`
                row_off = i * env.max_seq_len
                for r in range(rule.num_seats):
                    apos = int(env.seat_anchor_pos_buf[i * MAX_SEATS + r])
                    assert 0 <= apos < olen
                    assert int(env.obs_tokens_buf[row_off + apos]) == TOK_SEAT_ANCHOR
                for z in range(3):
                    zpos = int(env.hidden_zone_anchor_pos_buf[i * 3 + z])
                    if zpos >= 0:
                        assert zpos < olen
                        assert int(env.obs_tokens_buf[row_off + zpos]) == TOK_HIDDEN_ZONE_ANCHOR

                # Verify Sinkhorn marginal conservation on `belief_targets [B, 13, 128]`
                mat_base = i * BELIEF_NUM_CONTAINERS * MAX_TYPES
                cap_base = i * BELIEF_NUM_CONTAINERS
                uns_base = i * MAX_TYPES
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

                # Verify Fast Leaf Head 64-dim features are finite
                lf_base = i * FAST_LEAF_FEATURE_DIM
                for f_idx in range(FAST_LEAF_FEATURE_DIM):
                    assert math.isfinite(float(env.leaf_features_buf[lf_base + f_idx]))

                env.action_indices_buf[i] = (step_i + i) % nleg
            for tok in env.obs_tokens_buf:
                assert 0 <= tok < VOCAB_SIZE
            for tok in env.action_tokens_buf:
                assert 0 <= tok < VOCAB_SIZE
            env.step(auto_reset=True)

        # Verify zero-cheat InfoSetKey invariance across determinized worlds + UGST slot checkpointing
        env.encode(with_metadata=True)
        obs_s = int(env.current_seat_buf[0])
        root_ikey = int(env.infoset_keys_buf[0])
        snap_bytes = env.save_slot(0)
        assert snap_bytes[:4] == b"UGST"

        particles = env.clone_determinize(0, 12, observer_seat=obs_s, seed=20261224)
        particles.encode(with_metadata=True)
        for k in range(particles.batch_size):
            assert int(particles.current_seat_buf[k]) == obs_s
            assert int(particles.num_legal_buf[k]) >= 1
            assert int(particles.infoset_keys_buf[k]) == root_ikey
        particles.rollout(max_steps=0, seed=20261225)

        # Step slot 0 away, then restore UGST snapshot and confirm InfoSetKey matches root_ikey
        env.step([0] * env.batch_size, auto_reset=True)
        env.load_slot(0, snap_bytes)
        env.encode(with_metadata=True)
        assert int(env.infoset_keys_buf[0]) == root_ikey

    print(
        f"[PYTHON_ZERO_COPY_BRIDGE_OK] Verified all {len(games)} games (.ugbc round-trip, NTP/Anchor gather, "
        f"Sinkhorn Belief marginals, 64-dim Fast Leaf features, InfoSetKey & UGST checkpoint) against {bridge.path.name}"
    )


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _run_self_test()
