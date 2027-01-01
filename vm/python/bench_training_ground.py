#!/usr/bin/env python3
"""Policy-driven training-ground benchmark & data-integrity suite for `unigame-vm` (Phase 2).

Measures:
  1. Single-rule legacy `encode_training_batch + step` AND Phase 2 fused `step_and_encode`
     throughput on 4 representative games (`doudizhu_54`, `mahjong_136`, `gouji_216`,
     `texas_holdem_nlh_52`).
  2. 14-game round-robin baseline vs Phase 2 single-Batch heterogeneous `MultiRuleVectorizedEnv`
     fused `step_and_encode` throughput.
  3. End-to-end throughput with PyTorch Dummy policies (`RAYON_NUM_THREADS=8`, `torch.set_num_threads(8)`):
     - Legacy `MinimalDummyPolicy` sync comparison;
     - Phase 2 `Stage12DummyPolicy` (Stage-1 coarse Top-16 + Stage-2 `[B, 16, 40]` fine scoring):
       Sync `step_and_encode` vs `AsyncDoubleBufferedEnv(split_sub_batches=True)` dual sub-batch
       overlap pipeline, measuring end-to-end `env_steps/s` and main-thread VM wait share (< 10%).
  4. Full 14-game data-integrity audit on both per-rule fused `step_and_encode` and heterogeneous
     `MultiRuleVectorizedEnv`:
     - Action token truncation rate (0.00%);
     - Sinkhorn anchor capacity & matrix conservation mismatch rate (0.00%).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
VM_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import torch
import torch.nn as nn

from unigame_vm import (
    ACTION_TOKEN_STRIDE,
    BELIEF_NUM_CONTAINERS,
    FAST_LEAF_FEATURE_DIM,
    FUSED_FLAG_ALL,
    MAX_SEATS,
    MAX_TYPES,
    TOK_EOS_ACTION,
    TOK_EVT_STEP,
    TOK_HIDDEN_ZONE_ANCHOR,
    TOK_INT_POS_BASE,
    TOK_SEAT_ANCHOR,
    VOCAB_SIZE,
    AsyncDoubleBufferedEnv,
    CompiledGameRule,
    MultiRuleVectorizedEnv,
    UniGameLib,
    VectorizedUniGameEnv,
)

TYPICAL_RULES = [
    "doudizhu_54",
    "mahjong_136",
    "gouji_216",
    "texas_holdem_nlh_52",
]


class MinimalDummyPolicy(nn.Module):
    """Lightweight PyTorch dummy policy consuming zero-copy `obs_tokens`, `action_tokens`, and `leaf_features`."""

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.obs_proj = nn.Sequential(
            nn.Linear(d_model + FAST_LEAF_FEATURE_DIM, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.act_proj = nn.Linear(d_model, d_model, bias=False)

    @torch.no_grad()
    def forward(
        self,
        obs_tokens: torch.Tensor,
        obs_lens: torch.Tensor,
        action_tokens: torch.Tensor,
        legal_mask: torch.Tensor,
        leaf_features: torch.Tensor,
    ) -> torch.Tensor:
        # Pool last 64 tokens of each active sequence + leaf summary -> state vector [B, D]
        b, seq_cap = obs_tokens.shape
        obs_lens_l = obs_lens.to(torch.long)
        max_len = int(obs_lens_l.max().item()) if b > 0 else 1
        tail_w = min(64, max(1, max_len))
        # Gather trailing window aligned to each row's active end
        starts = (obs_lens_l - tail_w).clamp(min=0)
        offs = torch.arange(tail_w, dtype=torch.long)
        idx = (starts.unsqueeze(1) + offs.unsqueeze(0)).clamp(max=seq_cap - 1)
        tail_toks = obs_tokens.view(torch.int16).gather(1, idx).to(torch.long)
        obs_h = self.tok_emb(tail_toks).mean(dim=1)
        state_h = self.obs_proj(torch.cat([obs_h, leaf_features], dim=-1))

        # Score each candidate action by mean token embedding dot state_h
        act_h = self.tok_emb(action_tokens.to(torch.long)).mean(dim=2)  # [B, A, D]
        logits = torch.einsum("bd,bad->ba", state_h, self.act_proj(act_h))
        logits = logits.masked_fill(legal_mask == 0, -1e9)
        return logits.argmax(dim=-1)


class Stage12DummyPolicy(nn.Module):
    """Realistic UniCardLM-shaped two-stage policy:
    - Stage 1: coarse scores all `A` actions via `action_macro_buckets` + `action_declared_keys` -> Top-16;
    - Stage 2: gathers `[B, 16, 40]` zero-truncation `action_tokens`, length-masked pools across the
      40-token stride, scores Top-16 candidates, and returns contiguous `uint16 [B]` action indices.
    """

    def __init__(self, d_model: int = 128, top_k: int = 16) -> None:
        super().__init__()
        self.top_k = int(top_k)
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.obs_proj = nn.Sequential(
            nn.Linear(d_model + FAST_LEAF_FEATURE_DIM, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.macro_emb = nn.Embedding(256, d_model)
        self.stage1_key_proj = nn.Linear(1, d_model)
        self.stage1_head = nn.Linear(d_model, d_model, bias=False)
        self.stage2_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=False),
        )
        self.register_buffer("stride_arange", torch.arange(ACTION_TOKEN_STRIDE, dtype=torch.long))
        self.register_buffer("tail_arange", torch.arange(64, dtype=torch.long))

    @torch.no_grad()
    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        obs_tokens = batch["obs_tokens"]
        obs_lens = batch["obs_lens"]
        leaf_features = batch["leaf_features"]
        macro_buckets = batch["action_macro_buckets"]
        declared_keys = batch["action_declared_keys"]
        action_tokens = batch["action_tokens"]
        action_token_lens = batch["action_token_lens"]
        legal_mask = batch["legal_mask"]

        b, seq_cap = obs_tokens.shape
        a_cap = action_tokens.shape[1]
        k = min(self.top_k, a_cap)

        # State summary from trailing 64 observation tokens + 64-dim leaf features
        obs_lens_l = obs_lens.to(torch.long)
        tail_w = min(64, max(1, int(obs_lens_l.max().item()) if b > 0 else 1))
        starts = (obs_lens_l - tail_w).clamp(min=0)
        idx = (starts.unsqueeze(1) + self.tail_arange[:tail_w].unsqueeze(0)).clamp(max=seq_cap - 1)
        tail_toks = obs_tokens.view(torch.int16).gather(1, idx).to(torch.long)
        obs_h = self.tok_emb(tail_toks).mean(dim=1)
        state_h = self.obs_proj(torch.cat([obs_h, leaf_features], dim=-1))  # [B, D]

        # Stage 1: coarse score over all [B, A] legal actions -> Top-K (K=16)
        m_h = self.macro_emb(macro_buckets.to(torch.long))
        key_feat = declared_keys.to(torch.float32).unsqueeze(-1) * (1.0 / 64.0)
        coarse_h = m_h + self.stage1_key_proj(key_feat)  # [B, A, D]
        stage1_logits = torch.einsum("bd,bad->ba", self.stage1_head(state_h), coarse_h)
        stage1_logits = stage1_logits.masked_fill(legal_mask == 0, -1e9)
        top_vals, top_idx = torch.topk(stage1_logits, k=k, dim=-1)  # [B, K]

        # Stage 2: gather [B, K, 40] zero-truncation action tokens & length-masked pool
        # Note: `VOCAB_SIZE = 1024 < 32768`, so zero-copy `.view(torch.int16)` enables native `gather` on CPU/CUDA.
        gather_tok_idx = top_idx.unsqueeze(-1).expand(-1, -1, ACTION_TOKEN_STRIDE)
        top_toks = action_tokens.view(torch.int16).gather(1, gather_tok_idx).to(torch.long)  # [B, K, 40]
        top_lens = action_token_lens.gather(1, top_idx).to(torch.long).clamp(min=1)  # [B, K]
        top_legal = legal_mask.gather(1, top_idx)  # [B, K]

        tok_mask = (self.stride_arange.view(1, 1, -1) < top_lens.unsqueeze(-1)).to(torch.float32)
        emb_k = self.tok_emb(top_toks) * tok_mask.unsqueeze(-1)  # [B, K, 40, D]
        fine_h = emb_k.sum(dim=2) / top_lens.unsqueeze(-1).to(torch.float32)  # [B, K, D]
        stage2_logits = torch.einsum("bd,bkd->bk", state_h, self.stage2_proj(fine_h))
        stage2_logits = stage2_logits.masked_fill(top_legal == 0, -1e9)
        best_local = stage2_logits.argmax(dim=-1, keepdim=True)  # [B, 1]
        chosen = top_idx.gather(1, best_local).squeeze(1)  # [B]
        return chosen.to(torch.uint16)


def load_all_ugbc_rules(bridge: UniGameLib) -> dict[str, CompiledGameRule]:
    games_dir = VM_DIR / "games"
    rules: dict[str, CompiledGameRule] = {}
    for gpath in sorted(games_dir.glob("*.ts")):
        ts_rule = CompiledGameRule(gpath, bridge=bridge)
        ugbc = ts_rule.to_ugbc(strip_debug=True)
        rules[gpath.stem] = CompiledGameRule(ugbc, virtual_name=f"{gpath.stem}.ugbc", bridge=bridge)
    return rules


def bench_single_rule_vm(
    rule: CompiledGameRule,
    *,
    batch_size: int,
    max_seq_len: int,
    max_actions: int,
    warmup_steps: int,
    measure_steps: int,
) -> dict[str, Any]:
    env = VectorizedUniGameEnv(
        rule,
        batch_size=batch_size,
        seed=20261231,
        max_seq_len=max_seq_len,
        max_actions=max_actions,
        permute_symmetry=True,
    )
    actions = [0] * batch_size

    def _pick(step_i: int) -> None:
        nl_buf = env.num_legal_buf
        for i in range(batch_size):
            nl = int(nl_buf[i])
            actions[i] = ((step_i * 7 + i) % nl) if nl > 0 else 0

    for w in range(warmup_steps):
        env.encode_training_batch()
        _pick(w)
        env.step(actions, auto_reset=True)

    enc_s = 0.0
    step_s = 0.0
    t_total0 = time.perf_counter()
    for s in range(measure_steps):
        t0 = time.perf_counter()
        env.encode_training_batch()
        t1 = time.perf_counter()
        _pick(warmup_steps + s)
        t2 = time.perf_counter()
        env.step(actions, auto_reset=True)
        t3 = time.perf_counter()
        enc_s += t1 - t0
        step_s += t3 - t2
    total_s = time.perf_counter() - t_total0
    total_env_steps = measure_steps * batch_size
    return {
        "batch_size": batch_size,
        "measured_batch_steps": measure_steps,
        "total_env_steps": total_env_steps,
        "elapsed_s": total_s,
        "env_steps_per_sec": total_env_steps / max(total_s, 1e-9),
        "batch_steps_per_sec": measure_steps / max(total_s, 1e-9),
        "ms_per_batch_step": (total_s * 1000.0) / measure_steps,
        "encode_ms_per_batch": (enc_s * 1000.0) / measure_steps,
        "step_ms_per_batch": (step_s * 1000.0) / measure_steps,
    }


def bench_single_rule_fused_vm(
    rule: CompiledGameRule,
    *,
    batch_size: int,
    max_seq_len: int,
    max_actions: int,
    warmup_steps: int,
    measure_steps: int,
) -> dict[str, Any]:
    """Benchmarks Phase 2 single-barrier fused `step_and_encode` with zero-copy CPU `torch.uint16` actions."""
    env = VectorizedUniGameEnv(
        rule,
        batch_size=batch_size,
        seed=20261231,
        max_seq_len=max_seq_len,
        max_actions=max_actions,
        permute_symmetry=True,
    )
    views = env.torch_views()
    nl_t = views["num_legal"]
    slot_ids = torch.arange(batch_size, dtype=torch.int32)
    env.encode_all(flags=FUSED_FLAG_ALL)

    for w in range(warmup_steps):
        act_u16 = ((slot_ids + (w * 7)) % nl_t.to(torch.int32).clamp(min=1)).to(torch.uint16)
        env.step_and_encode(act_u16, auto_reset=True, flags=FUSED_FLAG_ALL)

    ffi_s = 0.0
    t_total0 = time.perf_counter()
    for s in range(measure_steps):
        act_u16 = ((slot_ids + ((warmup_steps + s) * 7)) % nl_t.to(torch.int32).clamp(min=1)).to(torch.uint16)
        t0 = time.perf_counter()
        env.step_and_encode(act_u16, auto_reset=True, flags=FUSED_FLAG_ALL)
        ffi_s += time.perf_counter() - t0
    total_s = time.perf_counter() - t_total0
    total_env_steps = measure_steps * batch_size
    return {
        "batch_size": batch_size,
        "measured_batch_steps": measure_steps,
        "total_env_steps": total_env_steps,
        "elapsed_s": total_s,
        "env_steps_per_sec": total_env_steps / max(total_s, 1e-9),
        "pure_fused_ffi_env_steps_per_sec": total_env_steps / max(ffi_s, 1e-9),
        "ms_per_batch_step": (total_s * 1000.0) / measure_steps,
        "pure_fused_ffi_ms_per_batch": (ffi_s * 1000.0) / measure_steps,
    }


def bench_multi_rule_fused_14(
    rules: dict[str, CompiledGameRule],
    *,
    batch_size: int,
    max_seq_len: int,
    max_actions: int,
    warmup_steps: int,
    measure_steps: int,
) -> dict[str, Any]:
    """Benchmarks Phase 2 single-Batch heterogeneous 14-rule `MultiRuleVectorizedEnv` fused `step_and_encode`."""
    rule_list = [rule for _, rule in sorted(rules.items())]
    env = MultiRuleVectorizedEnv(
        rule_list,
        batch_size=batch_size,
        seed=20261231,
        max_seq_len=max_seq_len,
        max_actions=max_actions,
        permute_symmetry=True,
        resample_rule_on_reset=True,
    )
    views = env.torch_views()
    nl_t = views["num_legal"]
    slot_ids = torch.arange(batch_size, dtype=torch.int32)
    env.encode_all(flags=FUSED_FLAG_ALL)

    for w in range(warmup_steps):
        act_u16 = ((slot_ids + (w * 13)) % nl_t.to(torch.int32).clamp(min=1)).to(torch.uint16)
        env.step_and_encode(act_u16, auto_reset=True, flags=FUSED_FLAG_ALL)

    ffi_s = 0.0
    t_total0 = time.perf_counter()
    for s in range(measure_steps):
        act_u16 = ((slot_ids + ((warmup_steps + s) * 13)) % nl_t.to(torch.int32).clamp(min=1)).to(torch.uint16)
        t0 = time.perf_counter()
        env.step_and_encode(act_u16, auto_reset=True, flags=FUSED_FLAG_ALL)
        ffi_s += time.perf_counter() - t0
    total_s = time.perf_counter() - t_total0
    total_env_steps = measure_steps * batch_size
    return {
        "num_rules": len(rule_list),
        "batch_size": batch_size,
        "measured_batch_steps": measure_steps,
        "total_env_steps": total_env_steps,
        "elapsed_s": total_s,
        "env_steps_per_sec": total_env_steps / max(total_s, 1e-9),
        "pure_fused_ffi_env_steps_per_sec": total_env_steps / max(ffi_s, 1e-9),
        "ms_per_batch_step": (total_s * 1000.0) / measure_steps,
        "pure_fused_ffi_ms_per_batch": (ffi_s * 1000.0) / measure_steps,
    }


def _bench_stage12_sync_vs_async_one(
    env: VectorizedUniGameEnv,
    model: Stage12DummyPolicy,
    *,
    warmup_full_batches: int,
    measure_full_batches: int,
    device: str = "auto",
) -> dict[str, Any]:
    """Compares synchronous `step_and_encode` vs `AsyncDoubleBufferedEnv(split_sub_batches=True)`
    on an equal total `env_steps = measure_full_batches * env.batch_size` budget."""
    full_b = env.batch_size
    total_env_steps = measure_full_batches * full_b

    # 1. Sync fused path (on CUDA, includes synchronous H2D transfer before model forward)
    model_dev = next(model.parameters()).device
    sync_use_cuda = model_dev.type == "cuda"
    _SYNC_MODEL_KEYS = (
        "obs_tokens",
        "obs_lens",
        "leaf_features",
        "action_macro_buckets",
        "action_declared_keys",
        "action_tokens",
        "action_token_lens",
        "legal_mask",
    )

    def _to_sync_batch(cpu_views: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if not sync_use_cuda:
            return cpu_views
        return {k: cpu_views[k].to(model_dev, non_blocking=False) for k in _SYNC_MODEL_KEYS}

    env.reset(seed=20261231)
    env.encode_all(flags=FUSED_FLAG_ALL)
    views = env.torch_views()
    for _ in range(warmup_full_batches):
        acts = model(_to_sync_batch(views))
        env.step_and_encode(acts, auto_reset=True, flags=FUSED_FLAG_ALL)
    if sync_use_cuda:
        torch.cuda.synchronize()

    sync_vm_s = 0.0
    sync_model_s = 0.0
    t_sync0 = time.perf_counter()
    for _ in range(measure_full_batches):
        t0 = time.perf_counter()
        dev_views = _to_sync_batch(views)
        acts = model(dev_views)
        if sync_use_cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        env.step_and_encode(acts, auto_reset=True, flags=FUSED_FLAG_ALL)
        t2 = time.perf_counter()
        sync_model_s += t1 - t0
        sync_vm_s += t2 - t1
    sync_total_s = time.perf_counter() - t_sync0

    # 2. Async dual sub-batch overlap path (each sub-step processes B/2 -> 2x sub-steps == equal env_steps)
    with AsyncDoubleBufferedEnv(
        env,
        split_sub_batches=True,
        device=device,
        auto_reset=True,
        flags=FUSED_FLAG_ALL,
        seed=20261231,
    ) as aenv:
        dev_str = str(aenv.device)
        eff_pin = bool(aenv.pin_memory)
        use_cuda = aenv.device.type == "cuda"
        model.to(aenv.device)
        try:
            batch = aenv.reset_async(seed=20261231)
            for _ in range(warmup_full_batches * 2):
                acts = model(batch)
                batch = aenv.step_async(acts)
            if use_cuda:
                torch.cuda.synchronize()

            async_vm_wait_s = 0.0
            async_model_s = 0.0
            t_async0 = time.perf_counter()
            for _ in range(measure_full_batches * 2):
                t0 = time.perf_counter()
                acts = model(batch)
                if use_cuda:
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                aenv.submit_actions_async(acts)
                batch = aenv.recv_next_batch()
                t2 = time.perf_counter()
                async_model_s += t1 - t0
                async_vm_wait_s += t2 - t1
            async_total_s = time.perf_counter() - t_async0
        finally:
            model.to(model_dev)

    sync_sps = total_env_steps / max(sync_total_s, 1e-9)
    async_sps = total_env_steps / max(async_total_s, 1e-9)
    return {
        "batch_size": full_b,
        "sub_batch_size": full_b // 2,
        "total_env_steps": total_env_steps,
        "device": dev_str,
        "pin_memory": eff_pin,
        "sync_e2e_env_steps_per_sec": sync_sps,
        "sync_ms_per_full_batch": (sync_total_s * 1000.0) / measure_full_batches,
        "sync_vm_ms_per_full_batch": (sync_vm_s * 1000.0) / measure_full_batches,
        "sync_model_ms_per_full_batch": (sync_model_s * 1000.0) / measure_full_batches,
        "sync_vm_wait_pct": (sync_vm_s / max(sync_total_s, 1e-9)) * 100.0,
        "async_e2e_env_steps_per_sec": async_sps,
        "async_ms_per_full_batch": (async_total_s * 1000.0) / measure_full_batches,
        "async_vm_wait_ms_per_full_batch": (async_vm_wait_s * 1000.0) / measure_full_batches,
        "async_model_ms_per_full_batch": (async_model_s * 1000.0) / measure_full_batches,
        "async_vm_wait_pct": (async_vm_wait_s / max(async_total_s, 1e-9)) * 100.0,
        "async_vs_sync_speedup": async_sps / max(sync_sps, 1e-9),
    }


def bench_async_double_buffered_e2e(
    rules: dict[str, CompiledGameRule],
    *,
    batch_size: int,
    max_seq_len: int,
    max_actions: int,
    warmup_steps: int,
    measure_steps: int,
) -> dict[str, Any]:
    torch.manual_seed(20261231)
    model = Stage12DummyPolicy(d_model=128, top_k=16)
    model.eval()
    if torch.cuda.is_available():
        model = model.to("cuda")

    rule_list = [rule for _, rule in sorted(rules.items())]
    multi_env = MultiRuleVectorizedEnv(
        rule_list,
        batch_size=batch_size,
        seed=20261231,
        max_seq_len=max_seq_len,
        max_actions=max_actions,
        permute_symmetry=True,
        resample_rule_on_reset=True,
    )
    multi_14_res = _bench_stage12_sync_vs_async_one(
        multi_env,
        model,
        warmup_full_batches=warmup_steps,
        measure_full_batches=measure_steps,
    )

    per_rule: dict[str, Any] = {}
    for key in TYPICAL_RULES:
        env = VectorizedUniGameEnv(
            rules[key],
            batch_size=batch_size,
            seed=20261231,
            max_seq_len=max_seq_len,
            max_actions=max_actions,
            permute_symmetry=True,
        )
        per_rule[key] = _bench_stage12_sync_vs_async_one(
            env,
            model,
            warmup_full_batches=warmup_steps,
            measure_full_batches=measure_steps,
        )

    mean_sync_sps = sum(v["sync_e2e_env_steps_per_sec"] for v in per_rule.values()) / len(per_rule)
    mean_async_sps = sum(v["async_e2e_env_steps_per_sec"] for v in per_rule.values()) / len(per_rule)
    mean_sync_wait = sum(v["sync_vm_wait_pct"] for v in per_rule.values()) / len(per_rule)
    mean_async_wait = sum(v["async_vm_wait_pct"] for v in per_rule.values()) / len(per_rule)

    return {
        "policy": "Stage12DummyPolicy(d_model=128, top_k=16, stride=40)",
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_num_threads": int(torch.get_num_threads()),
        "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS", "default"),
        "multi_rule_14": multi_14_res,
        "typical_4_mean_sync_env_steps_per_sec": mean_sync_sps,
        "typical_4_mean_async_env_steps_per_sec": mean_async_sps,
        "typical_4_mean_sync_vm_wait_pct": mean_sync_wait,
        "typical_4_mean_async_vm_wait_pct": mean_async_wait,
        "typical_4_mean_async_vs_sync_speedup": mean_async_sps / max(mean_sync_sps, 1e-9),
        "per_rule": per_rule,
    }


def bench_round_robin_14(
    rules: dict[str, CompiledGameRule],
    *,
    batch_size: int,
    max_seq_len: int,
    max_actions: int,
    rounds: int,
) -> dict[str, Any]:
    envs = [
        VectorizedUniGameEnv(
            rule,
            batch_size=batch_size,
            seed=20261231 + idx,
            max_seq_len=max_seq_len,
            max_actions=max_actions,
            permute_symmetry=True,
        )
        for idx, (_, rule) in enumerate(sorted(rules.items()))
    ]
    actions = [0] * batch_size

    # Warmup 1 pass over all 14 games
    for env in envs:
        env.encode_training_batch()
        for i in range(batch_size):
            nl = int(env.num_legal_buf[i])
            actions[i] = i % nl if nl > 0 else 0
        env.step(actions, auto_reset=True)

    t0 = time.perf_counter()
    batch_steps = 0
    for r in range(rounds):
        for env in envs:
            env.encode_training_batch()
            for i in range(batch_size):
                nl = int(env.num_legal_buf[i])
                actions[i] = ((r * 13 + i) % nl) if nl > 0 else 0
            env.step(actions, auto_reset=True)
            batch_steps += 1
    elapsed_s = time.perf_counter() - t0
    total_env_steps = batch_steps * batch_size
    return {
        "num_rules": len(envs),
        "batch_size": batch_size,
        "rounds": rounds,
        "batch_steps": batch_steps,
        "total_env_steps": total_env_steps,
        "elapsed_s": elapsed_s,
        "env_steps_per_sec": total_env_steps / max(elapsed_s, 1e-9),
        "ms_per_batch_step": (elapsed_s * 1000.0) / batch_steps,
    }


def bench_e2e_pytorch_dummy(
    rules: dict[str, CompiledGameRule],
    *,
    batch_size: int,
    max_seq_len: int,
    max_actions: int,
    warmup_steps: int,
    measure_steps: int,
) -> dict[str, Any]:
    torch.manual_seed(20261231)
    model = MinimalDummyPolicy(d_model=128)
    model.eval()

    per_rule: dict[str, Any] = {}
    for key in TYPICAL_RULES:
        env = VectorizedUniGameEnv(
            rules[key],
            batch_size=batch_size,
            seed=20261231,
            max_seq_len=max_seq_len,
            max_actions=max_actions,
            permute_symmetry=True,
        )
        views = env.torch_views()

        for _ in range(warmup_steps):
            env.encode_training_batch()
            act_t = model(
                views["obs_tokens"],
                views["obs_lens"],
                views["action_tokens"],
                views["legal_mask"],
                views["leaf_features"],
            )
            env.step(act_t.tolist(), auto_reset=True)

        vm_s = 0.0
        model_s = 0.0
        t_start = time.perf_counter()
        for _ in range(measure_steps):
            t0 = time.perf_counter()
            env.encode_training_batch()
            t1 = time.perf_counter()
            act_t = model(
                views["obs_tokens"],
                views["obs_lens"],
                views["action_tokens"],
                views["legal_mask"],
                views["leaf_features"],
            )
            act_list = act_t.tolist()
            t2 = time.perf_counter()
            env.step(act_list, auto_reset=True)
            t3 = time.perf_counter()
            vm_s += (t1 - t0) + (t3 - t2)
            model_s += t2 - t1
        total_s = time.perf_counter() - t_start
        total_env_steps = measure_steps * batch_size
        per_rule[key] = {
            "e2e_env_steps_per_sec": total_env_steps / max(total_s, 1e-9),
            "ms_per_batch_step": (total_s * 1000.0) / measure_steps,
            "vm_ms_per_batch": (vm_s * 1000.0) / measure_steps,
            "model_ms_per_batch": (model_s * 1000.0) / measure_steps,
            "vm_time_share_pct": (vm_s / max(total_s, 1e-9)) * 100.0,
        }

    mean_e2e = sum(v["e2e_env_steps_per_sec"] for v in per_rule.values()) / len(per_rule)
    mean_vm_share = sum(v["vm_time_share_pct"] for v in per_rule.values()) / len(per_rule)
    return {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_num_threads": int(torch.get_num_threads()),
        "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS", "default"),
        "mean_e2e_env_steps_per_sec": mean_e2e,
        "mean_vm_time_share_pct": mean_vm_share,
        "per_rule": per_rule,
    }


def audit_data_defects_all_14(
    rules: dict[str, CompiledGameRule],
    *,
    batch_size: int = 16,
    steps_per_game: int = 40,
    max_seq_len: int = 1024,
    max_actions: int = 128,
) -> dict[str, Any]:
    per_rule: dict[str, Any] = {}

    agg_legal_actions = 0
    agg_truncated_actions = 0
    agg_states = 0
    agg_states_with_action_trunc = 0
    agg_states_with_cap_trunc = 0

    agg_hz_checks = 0
    agg_hz_mismatches = 0
    agg_opp_seat_checks = 0
    agg_opp_seat_mismatches = 0
    agg_states_with_hz_mismatch = 0
    agg_states_with_any_anchor_mismatch = 0

    for key, rule in sorted(rules.items()):
        env = VectorizedUniGameEnv(
            rule,
            batch_size=batch_size,
            seed=20261231,
            max_seq_len=max_seq_len,
            max_actions=max_actions,
            permute_symmetry=True,
        )
        views = env.torch_views()
        num_seats = rule.num_seats

        total_legal_actions = 0
        truncated_actions = 0
        states = 0
        states_with_action_trunc = 0
        states_with_cap_trunc = 0

        hz_checks = 0
        hz_mismatches = 0
        opp_seat_checks = 0
        opp_seat_mismatches = 0
        states_with_hz_mismatch = 0
        states_with_any_anchor_mismatch = 0

        actions = [0] * batch_size
        env.encode_all(flags=FUSED_FLAG_ALL)
        for step_i in range(steps_per_game):
            obs_t = views["obs_tokens"]
            obs_lens = views["obs_lens"]
            act_t = views["action_tokens"]
            act_lens = views["action_token_lens"]
            num_leg = views["num_legal"]
            cf = views["choice_factors"]
            seat_anc = views["seat_anchor_pos"]
            hz_anc = views["hidden_zone_anchor_pos"]
            belief_mat = views["belief_targets"]
            hid_caps = views["hidden_capacities"]

            # Row sums of belief_targets [B, 13]
            belief_row_sums = belief_mat.to(torch.int32).sum(dim=2)

            for i in range(batch_size):
                states += 1
                nl = int(num_leg[i].item())
                cf_i = int(cf[i].item())
                if cf_i > nl:
                    states_with_cap_trunc += 1

                # 1. Action token truncation: verify `action_token_lens` bounds AND `act_t[i, k, alen - 1] == TOK_EOS_ACTION`
                if nl > 0:
                    trunc_n = 0
                    for k in range(nl):
                        alen = int(act_lens[i, k].item())
                        if alen < 4 or alen > ACTION_TOKEN_STRIDE or int(act_t[i, k, alen - 1].item()) != TOK_EOS_ACTION:
                            trunc_n += 1
                    total_legal_actions += nl
                    truncated_actions += trunc_n
                    if trunc_n > 0:
                        states_with_action_trunc += 1

                # 2. Sinkhorn anchor capacity mismatch:
                # 2a) Hidden non-seat zones z in {0: Source, 1: Aux0, 2: Aux1/other} -> container 10 + z
                olen = int(obs_lens[i].item())
                state_hz_bad = False
                state_opp_bad = False
                for z in range(3):
                    hz_checks += 1
                    m_idx = MAX_SEATS + z
                    gt_cap = int(belief_row_sums[i, m_idx].item())
                    assert gt_cap == int(hid_caps[i, m_idx].item())
                    zpos = int(hz_anc[i, z].item())
                    if zpos < 0:
                        # Anchor omitted in decision frame (must only happen when gt_cap == 0)
                        if gt_cap > 0:
                            hz_mismatches += 1
                            state_hz_bad = True
                    else:
                        # Anchor emitted: [TOK_HIDDEN_ZONE_ANCHOR, INT(z), INT(anchor_cap)]
                        if gt_cap == 0 or zpos + 2 >= olen or int(obs_t[i, zpos].item()) != TOK_HIDDEN_ZONE_ANCHOR:
                            hz_mismatches += 1
                            state_hz_bad = True
                        else:
                            anchor_cap = int(obs_t[i, zpos + 2].item()) - TOK_INT_POS_BASE
                            if anchor_cap != gt_cap:
                                hz_mismatches += 1
                                state_hz_bad = True

                # 2b) Seat anchors rel in 0..num_seats-1:
                # Decision frame writes [TOK_SEAT_ANCHOR, REL_SEAT, REL_COALITION, INT(hand_total), INT(hidden_cap_rel), ...]
                for rel in range(num_seats):
                    if rel > 0:
                        opp_seat_checks += 1
                    gt_cap = int(belief_row_sums[i, rel].item())
                    assert gt_cap == int(hid_caps[i, rel].item())
                    spos = int(seat_anc[i, rel].item())
                    if spos < 0 or spos + 4 >= olen or int(obs_t[i, spos].item()) != TOK_SEAT_ANCHOR:
                        if rel > 0:
                            opp_seat_mismatches += 1
                        state_opp_bad = True
                    else:
                        emitted_hidden_cap = int(obs_t[i, spos + 4].item()) - TOK_INT_POS_BASE
                        if emitted_hidden_cap != gt_cap:
                            if rel > 0:
                                opp_seat_mismatches += 1
                            state_opp_bad = True

                if state_hz_bad:
                    states_with_hz_mismatch += 1
                if state_hz_bad or state_opp_bad:
                    states_with_any_anchor_mismatch += 1

                actions[i] = ((step_i * 11 + i) % nl) if nl > 0 else 0

            env.step_and_encode(actions, auto_reset=True, flags=FUSED_FLAG_ALL)

        per_rule[key] = {
            "states_audited": states,
            "total_legal_actions": total_legal_actions,
            "truncated_actions": truncated_actions,
            "action_truncation_rate": truncated_actions / max(total_legal_actions, 1),
            "states_with_action_trunc_rate": states_with_action_trunc / max(states, 1),
            "states_with_cap_trunc_rate": states_with_cap_trunc / max(states, 1),
            "hz_anchor_mismatch_rate": hz_mismatches / max(hz_checks, 1),
            "opp_seat_anchor_mismatch_rate": opp_seat_mismatches / max(opp_seat_checks, 1),
            "states_with_hz_mismatch_rate": states_with_hz_mismatch / max(states, 1),
            "states_with_any_anchor_mismatch_rate": states_with_any_anchor_mismatch / max(states, 1),
        }

        agg_legal_actions += total_legal_actions
        agg_truncated_actions += truncated_actions
        agg_states += states
        agg_states_with_action_trunc += states_with_action_trunc
        agg_states_with_cap_trunc += states_with_cap_trunc
        agg_hz_checks += hz_checks
        agg_hz_mismatches += hz_mismatches
        agg_opp_seat_checks += opp_seat_checks
        agg_opp_seat_mismatches += opp_seat_mismatches
        agg_states_with_hz_mismatch += states_with_hz_mismatch
        agg_states_with_any_anchor_mismatch += states_with_any_anchor_mismatch

    return {
        "action_token_stride": ACTION_TOKEN_STRIDE,
        "tok_eos_action": TOK_EOS_ACTION,
        "total_states_audited": agg_states,
        "total_legal_actions_audited": agg_legal_actions,
        "overall_action_truncation_rate": agg_truncated_actions / max(agg_legal_actions, 1),
        "overall_states_with_action_trunc_rate": agg_states_with_action_trunc / max(agg_states, 1),
        "overall_states_with_cap_trunc_rate": agg_states_with_cap_trunc / max(agg_states, 1),
        "overall_hz_anchor_mismatch_rate": agg_hz_mismatches / max(agg_hz_checks, 1),
        "overall_opp_seat_anchor_mismatch_rate": agg_opp_seat_mismatches / max(agg_opp_seat_checks, 1),
        "overall_states_with_hz_mismatch_rate": agg_states_with_hz_mismatch / max(agg_states, 1),
        "overall_states_with_any_anchor_mismatch_rate": agg_states_with_any_anchor_mismatch / max(agg_states, 1),
        "per_rule": per_rule,
    }


def audit_multi_rule_fused_14(
    rules: dict[str, CompiledGameRule],
    *,
    batch_size: int = 64,
    steps: int = 100,
    max_seq_len: int = 1024,
    max_actions: int = 256,
) -> dict[str, Any]:
    """Audits heterogeneous 14-rule `MultiRuleVectorizedEnv` under fused `step_and_encode`."""
    rule_list = [rule for _, rule in sorted(rules.items())]
    env = MultiRuleVectorizedEnv(
        rule_list,
        batch_size=batch_size,
        seed=20261231,
        max_seq_len=max_seq_len,
        max_actions=max_actions,
        permute_symmetry=True,
        resample_rule_on_reset=True,
    )
    views = env.torch_views()
    env.encode_all(flags=FUSED_FLAG_ALL)

    states = 0
    total_legal_actions = 0
    truncated_actions = 0
    hz_checks = 0
    hz_mismatches = 0
    seat_checks = 0
    seat_mismatches = 0
    sinkhorn_col_mismatches = 0
    ntp_mismatches = 0
    rules_seen: set[int] = set()

    slot_ids = torch.arange(batch_size, dtype=torch.int32)
    for step_i in range(steps):
        obs_t = views["obs_tokens"]
        obs_lens = views["obs_lens"]
        ntp_s = views["history_ntp_starts"]
        ntp_e = views["history_ntp_ends"]
        act_t = views["action_tokens"]
        act_lens = views["action_token_lens"]
        num_leg = views["num_legal"]
        seat_anc = views["seat_anchor_pos"]
        hz_anc = views["hidden_zone_anchor_pos"]
        belief_mat = views["belief_targets"]
        hid_caps = views["hidden_capacities"]
        unseen = views["unseen_counts"]
        r_idx = views["rule_indices"]
        r_seats = views["rule_num_seats"]

        belief_row_sums = belief_mat.to(torch.int32).sum(dim=2)
        belief_col_sums = belief_mat.to(torch.int32).sum(dim=1)
        if not torch.equal(belief_col_sums, unseen.to(torch.int32)):
            sinkhorn_col_mismatches += int((belief_col_sums != unseen.to(torch.int32)).any(dim=1).sum().item())

        for i in range(batch_size):
            states += 1
            rules_seen.add(int(r_idx[i].item()))
            n_seats = int(r_seats[i].item())
            olen = int(obs_lens[i].item())
            ns = int(ntp_s[i].item())
            ne = int(ntp_e[i].item())
            if ns < ne and int(obs_t[i, ns].item()) != TOK_EVT_STEP:
                ntp_mismatches += 1

            nl = int(num_leg[i].item())
            if nl > 0:
                total_legal_actions += nl
                for k in range(nl):
                    alen = int(act_lens[i, k].item())
                    if alen < 4 or alen > ACTION_TOKEN_STRIDE or int(act_t[i, k, alen - 1].item()) != TOK_EOS_ACTION:
                        truncated_actions += 1

            for z in range(3):
                hz_checks += 1
                m_idx = MAX_SEATS + z
                gt_cap = int(belief_row_sums[i, m_idx].item())
                zpos = int(hz_anc[i, z].item())
                if gt_cap != int(hid_caps[i, m_idx].item()):
                    hz_mismatches += 1
                elif zpos < 0:
                    if gt_cap > 0:
                        hz_mismatches += 1
                else:
                    if gt_cap == 0 or zpos + 2 >= olen or int(obs_t[i, zpos].item()) != TOK_HIDDEN_ZONE_ANCHOR:
                        hz_mismatches += 1
                    elif int(obs_t[i, zpos + 2].item()) - TOK_INT_POS_BASE != gt_cap:
                        hz_mismatches += 1

            for rel in range(n_seats):
                seat_checks += 1
                gt_cap = int(belief_row_sums[i, rel].item())
                spos = int(seat_anc[i, rel].item())
                if gt_cap != int(hid_caps[i, rel].item()):
                    seat_mismatches += 1
                elif spos < 0 or spos + 4 >= olen or int(obs_t[i, spos].item()) != TOK_SEAT_ANCHOR:
                    seat_mismatches += 1
                elif int(obs_t[i, spos + 4].item()) - TOK_INT_POS_BASE != gt_cap:
                    seat_mismatches += 1

        acts_u16 = ((slot_ids + (step_i * 11)) % num_leg.to(torch.int32).clamp(min=1)).to(torch.uint16)
        env.step_and_encode(acts_u16, auto_reset=True, flags=FUSED_FLAG_ALL)

    return {
        "batch_size": batch_size,
        "steps": steps,
        "states_audited": states,
        "unique_rules_seen": len(rules_seen),
        "total_legal_actions_audited": total_legal_actions,
        "action_truncation_rate": truncated_actions / max(total_legal_actions, 1),
        "hz_anchor_mismatch_rate": hz_mismatches / max(hz_checks, 1),
        "seat_anchor_mismatch_rate": seat_mismatches / max(seat_checks, 1),
        "sinkhorn_col_conservation_mismatch_rate": sinkhorn_col_mismatches / max(states, 1),
        "ntp_start_mismatch_rate": ntp_mismatches / max(states, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="UniGame-VM real training-ground benchmark & integrity audit")
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="Optional path to write JSON benchmark report (omitted -> print summary only)",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--max-actions", type=int, default=256)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measure-steps", type=int, default=80)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.torch_threads))
    bridge = UniGameLib()
    rules = load_all_ugbc_rules(bridge)

    single_rule_vm: dict[str, Any] = {}
    single_rule_fused: dict[str, Any] = {}
    for key in TYPICAL_RULES:
        single_rule_vm[key] = bench_single_rule_vm(
            rules[key],
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            max_actions=args.max_actions,
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
        )
        single_rule_fused[key] = bench_single_rule_fused_vm(
            rules[key],
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            max_actions=args.max_actions,
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
        )

    round_robin_14 = bench_round_robin_14(
        rules,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        max_actions=args.max_actions,
        rounds=4,
    )

    multi_rule_fused_14 = bench_multi_rule_fused_14(
        rules,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        max_actions=args.max_actions,
        warmup_steps=args.warmup_steps,
        measure_steps=max(args.measure_steps, 100),
    )
    multi_rule_fused_14["speedup_vs_round_robin_14"] = (
        multi_rule_fused_14["env_steps_per_sec"] / max(round_robin_14["env_steps_per_sec"], 1e-9)
    )

    e2e_pytorch = bench_e2e_pytorch_dummy(
        rules,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        max_actions=args.max_actions,
        warmup_steps=3,
        measure_steps=20,
    )

    async_double_buffered_e2e = bench_async_double_buffered_e2e(
        rules,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        max_actions=args.max_actions,
        warmup_steps=5,
        measure_steps=30,
    )

    data_defect_audit = audit_data_defects_all_14(
        rules,
        batch_size=16,
        steps_per_game=40,
        max_seq_len=args.max_seq_len,
        max_actions=args.max_actions,
    )

    multi_rule_integrity = audit_multi_rule_fused_14(
        rules,
        batch_size=args.batch_size,
        steps=100,
        max_seq_len=args.max_seq_len,
        max_actions=args.max_actions,
    )

    report = {
        "meta": {
            "lib_path": str(bridge.path),
            "batch_size": args.batch_size,
            "max_seq_len": args.max_seq_len,
            "max_actions": args.max_actions,
            "action_token_stride": ACTION_TOKEN_STRIDE,
            "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS", "default"),
            "torch_num_threads": int(torch.get_num_threads()),
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "single_rule_vm_throughput": single_rule_vm,
        "single_rule_fused_throughput": single_rule_fused,
        "round_robin_14_throughput": round_robin_14,
        "multi_rule_fused_14_throughput": multi_rule_fused_14,
        "e2e_pytorch_dummy": e2e_pytorch,
        "async_double_buffered_e2e": async_double_buffered_e2e,
        "data_defect_audit_14_games": data_defect_audit,
        "multi_rule_data_integrity_audit": multi_rule_integrity,
    }

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[BENCH_TRAINING_GROUND] Wrote v1.4.0 report to {out_path}")
    else:
        print("[BENCH_TRAINING_GROUND] Summary (stdout only; pass --out <path> to save JSON)")
    for k in TYPICAL_RULES:
        vf = single_rule_fused[k]
        vl = single_rule_vm[k]
        print(
            f"  Fused VM {k:20s}: {vf['env_steps_per_sec']:10.1f} env_steps/s "
            f"(pure_ffi={vf['pure_fused_ffi_env_steps_per_sec']:10.1f}, split={vl['env_steps_per_sec']:10.1f})"
        )
    print(
        f"  MultiRule 14 fused (B={args.batch_size:2d}): {multi_rule_fused_14['env_steps_per_sec']:10.1f} env_steps/s "
        f"(pure_ffi={multi_rule_fused_14['pure_fused_ffi_env_steps_per_sec']:10.1f}, "
        f"round_robin={round_robin_14['env_steps_per_sec']:10.1f})"
    )
    m_async = async_double_buffered_e2e["multi_rule_14"]
    print(
        f"  Stage12 MultiRule E2E  : sync={m_async['sync_e2e_env_steps_per_sec']:9.1f} (VM wait={m_async['sync_vm_wait_pct']:.2f}%) "
        f"| async={m_async['async_e2e_env_steps_per_sec']:9.1f} (VM wait={m_async['async_vm_wait_pct']:.2f}%) "
        f"| speedup={m_async['async_vs_sync_speedup']:.2f}x"
    )
    print(
        f"  Stage12 Typical-4 mean : sync={async_double_buffered_e2e['typical_4_mean_sync_env_steps_per_sec']:9.1f} "
        f"(VM wait={async_double_buffered_e2e['typical_4_mean_sync_vm_wait_pct']:.2f}%) "
        f"| async={async_double_buffered_e2e['typical_4_mean_async_env_steps_per_sec']:9.1f} "
        f"(VM wait={async_double_buffered_e2e['typical_4_mean_async_vm_wait_pct']:.2f}%)"
    )
    print(
        f"  Integrity (14 per-rule): action_trunc={data_defect_audit['overall_action_truncation_rate']*100:.2f}% "
        f"| hz_mismatch={data_defect_audit['overall_hz_anchor_mismatch_rate']*100:.2f}% "
        f"| opp_seat_mismatch={data_defect_audit['overall_opp_seat_anchor_mismatch_rate']*100:.2f}%"
    )
    print(
        f"  Integrity (MultiRule14): action_trunc={multi_rule_integrity['action_truncation_rate']*100:.2f}% "
        f"| hz_mismatch={multi_rule_integrity['hz_anchor_mismatch_rate']*100:.2f}% "
        f"| seat_mismatch={multi_rule_integrity['seat_anchor_mismatch_rate']*100:.2f}% "
        f"| sinkhorn_col={multi_rule_integrity['sinkhorn_col_conservation_mismatch_rate']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
