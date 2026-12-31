#!/usr/bin/env python3
"""Policy-driven training-ground benchmark & data-integrity baseline suite for `unigame-vm`.

Measures:
  1. Single-rule `encode_training_batch + step` throughput on 4 representative games
     (`doudizhu_54`, `mahjong_136`, `gouji_216`, `texas_holdem_nlh_52`) at
     `B=64, max_seq_len=1024, max_actions=128`.
  2. 14-game round-robin batch throughput (independent per-rule `VectorizedUniGameEnv` instances).
  3. End-to-end throughput with a minimal PyTorch Dummy policy forward pass
     (`RAYON_NUM_THREADS=8`, `torch.set_num_threads(8)`) and VM wall-time share.
  4. Empirical data-correctness baseline across all 14 games at current `ACTION_TOKEN_STRIDE`:
     - Action token truncation rate (legal actions missing `TOK_EOS_ACTION = 654`);
     - Legal action cap truncation rate (`choice_factors > num_legal`);
     - Sinkhorn anchor capacity mismatch rate (decision-frame `TOK_HIDDEN_ZONE_ANCHOR` and
       opponent `TOK_SEAT_ANCHOR` capacities vs ground-truth `belief_targets` row sums / `hidden_capacities`).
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
    MAX_SEATS,
    MAX_TYPES,
    TOK_EOS_ACTION,
    TOK_HIDDEN_ZONE_ANCHOR,
    TOK_INT_POS_BASE,
    TOK_SEAT_ANCHOR,
    VOCAB_SIZE,
    CompiledGameRule,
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
        tail_toks = obs_tokens.to(torch.long).gather(1, idx)
        obs_h = self.tok_emb(tail_toks).mean(dim=1)
        state_h = self.obs_proj(torch.cat([obs_h, leaf_features], dim=-1))

        # Score each candidate action by mean token embedding dot state_h
        act_h = self.tok_emb(action_tokens.to(torch.long)).mean(dim=2)  # [B, A, D]
        logits = torch.einsum("bd,bad->ba", state_h, self.act_proj(act_h))
        logits = logits.masked_fill(legal_mask == 0, -1e9)
        return logits.argmax(dim=-1)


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
        for step_i in range(steps_per_game):
            env.encode_training_batch()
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

            env.step(actions, auto_reset=True)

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


def main() -> None:
    parser = argparse.ArgumentParser(description="UniGame-VM real training-ground benchmark & baseline audit")
    parser.add_argument("--out", type=str, required=True, help="Path to write JSON benchmark report")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--max-actions", type=int, default=256)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measure-steps", type=int, default=40)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.torch_threads))
    bridge = UniGameLib()
    rules = load_all_ugbc_rules(bridge)

    single_rule_vm: dict[str, Any] = {}
    for key in TYPICAL_RULES:
        single_rule_vm[key] = bench_single_rule_vm(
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

    e2e_pytorch = bench_e2e_pytorch_dummy(
        rules,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        max_actions=args.max_actions,
        warmup_steps=3,
        measure_steps=20,
    )

    data_defect_audit = audit_data_defects_all_14(
        rules,
        batch_size=16,
        steps_per_game=40,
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
        },
        "single_rule_vm_throughput": single_rule_vm,
        "round_robin_14_throughput": round_robin_14,
        "e2e_pytorch_dummy": e2e_pytorch,
        "data_defect_audit_14_games": data_defect_audit,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[BENCH_TRAINING_GROUND] Wrote baseline report to {out_path}")
    for k, v in single_rule_vm.items():
        print(
            f"  VM {k:22s}: {v['env_steps_per_sec']:10.1f} env_steps/s "
            f"(enc={v['encode_ms_per_batch']:.2f}ms, step={v['step_ms_per_batch']:.2f}ms)"
        )
    print(
        f"  VM 14-game round-robin : {round_robin_14['env_steps_per_sec']:10.1f} env_steps/s "
        f"({round_robin_14['ms_per_batch_step']:.2f}ms/batch)"
    )
    print(
        f"  E2E PyTorch Dummy mean : {e2e_pytorch['mean_e2e_env_steps_per_sec']:10.1f} env_steps/s "
        f"(VM share={e2e_pytorch['mean_vm_time_share_pct']:.1f}%)"
    )
    print(
        f"  Defect Audit (14 games): action_trunc={data_defect_audit['overall_action_truncation_rate']*100:.2f}% "
        f"| hz_anchor_mismatch={data_defect_audit['overall_hz_anchor_mismatch_rate']*100:.2f}% "
        f"| opp_seat_mismatch={data_defect_audit['overall_opp_seat_anchor_mismatch_rate']*100:.2f}% "
        f"| states_any_anchor_mismatch={data_defect_audit['overall_states_with_any_anchor_mismatch_rate']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
