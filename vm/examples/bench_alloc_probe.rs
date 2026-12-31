//! Hot-path heap allocation & throughput probe for `BatchEnv` / `MultiRuleBatchEnv`.
//!
//! Installs a lightweight `GlobalAlloc` atomic counter around `std::alloc::System`, warms up
//! `BatchEnv` (`B=64, max_seq_len=1024, max_actions=128`) for 20 steps, then measures exact
//! steady-state per-step heap allocation counts, reallocations, bytes, and throughput across 100
//! consecutive training steps (including `auto_reset` episode rollovers) on both:
//!   1. Legacy split 5-call path (`encode_into + metadata + belief + leaf + step_into`), and
//!   2. Phase 2A fused single-barrier path (`step_and_encode_raw(..., FUSED_FLAG_ALL)`),
//! plus a 14-game heterogeneous `MultiRuleBatchEnv` fused benchmark, emitting JSON to stdout.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use serde::Serialize;

use unigame_vm::ffi::{
    BatchEnv, FusedEncodePtrs, FusedStepPtrs, MultiRuleBatchEnv, ACTION_TOKEN_STRIDE,
    FUSED_FLAG_ALL,
};
use unigame_vm::ir::{MAX_SEATS, MAX_TYPES};
use unigame_vm::tokenizer::{BELIEF_NUM_CONTAINERS, FAST_LEAF_FEATURE_DIM};
use unigame_vm::ts_frontend::{compile_ts_file, locate_workspace_root};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
static REALLOC_CALLS: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        }
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        }
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
        }
        System.realloc(ptr, layout, new_size)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[derive(Clone, Serialize)]
struct RuleAllocReport {
    rule_key: String,
    mode: String,
    batch_size: usize,
    max_seq_len: usize,
    max_actions: usize,
    warmup_steps: usize,
    measured_steps: usize,
    total_alloc_calls: u64,
    total_realloc_calls: u64,
    total_alloc_bytes: u64,
    allocs_per_batch_step: f64,
    bytes_per_batch_step: f64,
    allocs_per_env_step: f64,
    bytes_per_env_step: f64,
    elapsed_ms: f64,
    env_steps_per_sec: f64,
}

#[derive(Serialize)]
struct ProbeSummary {
    version: String,
    action_token_stride: usize,
    batch_size: usize,
    max_seq_len: usize,
    max_actions: usize,
    warmup_steps: usize,
    measured_steps: usize,
    pure_vm_1t_total_alloc_calls_all_rules: u64,
    pure_vm_1t_total_realloc_calls_all_rules: u64,
    fused_total_realloc_calls_all_rules: u64,
    fused_mean_allocs_per_batch_step: f64,
    fused_mean_bytes_per_batch_step: f64,
    fused_mean_allocs_per_env_step: f64,
    fused_mean_env_steps_per_sec: f64,
    split_mean_allocs_per_batch_step: f64,
    split_mean_bytes_per_batch_step: f64,
    split_mean_allocs_per_env_step: f64,
    split_mean_env_steps_per_sec: f64,
    fused_vs_split_speedup: f64,
    per_rule_1t_pure_vm: Vec<RuleAllocReport>,
    per_rule_fused: Vec<RuleAllocReport>,
    per_rule_split: Vec<RuleAllocReport>,
    multi_rule_14_fused: RuleAllocReport,
}

fn measure_env_probe(
    label: &str,
    mut env: BatchEnv,
    fused: bool,
    warmup_steps: usize,
    measured_steps: usize,
) -> RuleAllocReport {
    let batch_size = env.batch_size();
    let max_seq_len = env.max_seq_len();
    let max_actions = env.max_actions();

    let mut obs_tokens = vec![0u16; batch_size * max_seq_len];
    let mut obs_lens = vec![0u16; batch_size];
    let mut action_tokens = vec![0u16; batch_size * max_actions * ACTION_TOKEN_STRIDE];
    let mut action_token_lens = vec![0u8; batch_size * max_actions];
    let mut legal_mask = vec![0u8; batch_size * max_actions];
    let mut num_legal = vec![0u16; batch_size];
    let mut current_seat = vec![0u8; batch_size];
    let mut obs_episode_ids = vec![0u64; batch_size];
    let mut rule_indices = vec![0u16; batch_size];
    let mut rule_num_seats = vec![0u8; batch_size];

    let mut prefix_lens = vec![0u16; batch_size];
    let mut history_lens = vec![0u16; batch_size];
    let mut decision_lens = vec![0u16; batch_size];
    let mut history_ntp_starts = vec![0u16; batch_size];
    let mut history_ntp_ends = vec![0u16; batch_size];
    let mut seat_anchor_pos = vec![0i16; batch_size * MAX_SEATS];
    let mut hidden_zone_anchor_pos = vec![0i16; batch_size * 3];
    let mut action_macro_buckets = vec![0u8; batch_size * max_actions];
    let mut action_declared_keys = vec![0i16; batch_size * max_actions];
    let mut action_signatures = vec![0u64; batch_size * max_actions];
    let mut infoset_keys = vec![0u64; batch_size];
    let mut choice_factors = vec![0u16; batch_size];

    let mut belief_targets = vec![0u8; batch_size * BELIEF_NUM_CONTAINERS * MAX_TYPES];
    let mut hidden_capacities = vec![0u16; batch_size * BELIEF_NUM_CONTAINERS];
    let mut unseen_counts = vec![0u8; batch_size * MAX_TYPES];
    let mut leaf_features = vec![0.0f32; batch_size * FAST_LEAF_FEATURE_DIM];

    let mut actions = vec![0u16; batch_size];
    let mut rewards = vec![0.0f32; batch_size * MAX_SEATS];
    let mut dones = vec![0u8; batch_size];
    let mut winning_group = vec![0i8; batch_size];
    let mut acted_episode_ids = vec![0u64; batch_size];
    let mut prev_actors = vec![0u8; batch_size];
    let mut terminal_flags = vec![0u8; batch_size];
    let mut last_event_tokens = vec![0u16; batch_size * ACTION_TOKEN_STRIDE];
    let mut last_event_lens = vec![0u8; batch_size];
    let mut value_bucket_lo = vec![0u8; batch_size * MAX_SEATS];
    let mut value_bucket_hi = vec![0u8; batch_size * MAX_SEATS];
    let mut value_bucket_hi_weight = vec![0.0f32; batch_size * MAX_SEATS];
    let mut unit_stakes = vec![0.0f32; batch_size];

    let enc_ptrs = FusedEncodePtrs {
        out_obs_tokens: obs_tokens.as_mut_ptr(),
        out_obs_lens: obs_lens.as_mut_ptr(),
        out_action_tokens: action_tokens.as_mut_ptr(),
        out_action_token_lens: action_token_lens.as_mut_ptr(),
        out_legal_mask: legal_mask.as_mut_ptr(),
        out_num_legal: num_legal.as_mut_ptr(),
        out_current_seat: current_seat.as_mut_ptr(),
        out_episode_ids: obs_episode_ids.as_mut_ptr(),
        out_rule_indices: rule_indices.as_mut_ptr(),
        out_rule_num_seats: rule_num_seats.as_mut_ptr(),
        out_prefix_lens: prefix_lens.as_mut_ptr(),
        out_history_lens: history_lens.as_mut_ptr(),
        out_decision_lens: decision_lens.as_mut_ptr(),
        out_history_ntp_starts: history_ntp_starts.as_mut_ptr(),
        out_history_ntp_ends: history_ntp_ends.as_mut_ptr(),
        out_seat_anchor_pos: seat_anchor_pos.as_mut_ptr(),
        out_hidden_zone_anchor_pos: hidden_zone_anchor_pos.as_mut_ptr(),
        out_action_macro_buckets: action_macro_buckets.as_mut_ptr(),
        out_action_declared_keys: action_declared_keys.as_mut_ptr(),
        out_action_signatures: action_signatures.as_mut_ptr(),
        out_infoset_keys: infoset_keys.as_mut_ptr(),
        out_choice_factors: choice_factors.as_mut_ptr(),
        out_belief_targets: belief_targets.as_mut_ptr(),
        out_hidden_capacities: hidden_capacities.as_mut_ptr(),
        out_unseen_counts: unseen_counts.as_mut_ptr(),
        out_leaf_features: leaf_features.as_mut_ptr(),
    };
    let step_ptrs = FusedStepPtrs {
        out_rewards: rewards.as_mut_ptr(),
        out_dones: dones.as_mut_ptr(),
        out_winning_group: winning_group.as_mut_ptr(),
        out_episode_ids: acted_episode_ids.as_mut_ptr(),
        out_prev_actors: prev_actors.as_mut_ptr(),
        out_terminal_flags: terminal_flags.as_mut_ptr(),
        out_last_event_tokens: last_event_tokens.as_mut_ptr(),
        out_last_event_lens: last_event_lens.as_mut_ptr(),
        out_value_bucket_lo: value_bucket_lo.as_mut_ptr(),
        out_value_bucket_hi: value_bucket_hi.as_mut_ptr(),
        out_value_bucket_hi_weight: value_bucket_hi_weight.as_mut_ptr(),
        out_unit_stakes: unit_stakes.as_mut_ptr(),
    };

    if fused {
        unsafe {
            env.encode_all_raw(&enc_ptrs, FUSED_FLAG_ALL);
        }
    }

    let mut run_one_step = |step_idx: usize| {
        if fused {
            for i in 0..batch_size {
                let nl = (num_legal[i] as usize).max(1);
                actions[i] = ((step_idx.wrapping_mul(7) + i) % nl) as u16;
            }
            unsafe {
                env.step_and_encode_raw(
                    &actions,
                    true,
                    Some(&step_ptrs),
                    Some(&enc_ptrs),
                    FUSED_FLAG_ALL,
                );
            }
        } else {
            env.encode_into(
                &mut obs_tokens,
                &mut obs_lens,
                &mut action_tokens,
                &mut action_token_lens,
                &mut legal_mask,
                &mut num_legal,
                &mut current_seat,
            );
            env.encode_metadata_into(
                &mut prefix_lens,
                &mut history_lens,
                &mut decision_lens,
                &mut history_ntp_starts,
                &mut history_ntp_ends,
                &mut seat_anchor_pos,
                &mut hidden_zone_anchor_pos,
                &mut action_macro_buckets,
                &mut action_declared_keys,
                &mut action_signatures,
                &mut infoset_keys,
                &mut choice_factors,
            );
            env.encode_belief_targets_into(
                &mut belief_targets,
                &mut hidden_capacities,
                &mut unseen_counts,
            );
            env.encode_leaf_features_into(&mut leaf_features);
            for i in 0..batch_size {
                let nl = (num_legal[i] as usize).max(1);
                actions[i] = ((step_idx.wrapping_mul(7) + i) % nl) as u16;
            }
            env.step_into(
                &actions,
                true,
                &mut rewards,
                &mut dones,
                &mut winning_group,
                &mut acted_episode_ids,
                &mut prev_actors,
                &mut terminal_flags,
                &mut last_event_tokens,
                &mut last_event_lens,
                &mut value_bucket_lo,
                &mut value_bucket_hi,
                &mut value_bucket_hi_weight,
                &mut unit_stakes,
            );
        }
    };

    for w in 0..warmup_steps {
        run_one_step(w);
    }

    ALLOC_CALLS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    REALLOC_CALLS.store(0, Ordering::SeqCst);
    let t0 = Instant::now();
    TRACKING.store(true, Ordering::SeqCst);
    for s in 0..measured_steps {
        run_one_step(warmup_steps + s);
    }
    TRACKING.store(false, Ordering::SeqCst);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let total_alloc_calls = ALLOC_CALLS.load(Ordering::SeqCst);
    let total_realloc_calls = REALLOC_CALLS.load(Ordering::SeqCst);
    let total_alloc_bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    let m = measured_steps as f64;
    let total_env_steps = (measured_steps * batch_size) as f64;

    RuleAllocReport {
        rule_key: label.to_string(),
        mode: if fused {
            "fused_step_and_encode".to_string()
        } else {
            "split_legacy".to_string()
        },
        batch_size,
        max_seq_len,
        max_actions,
        warmup_steps,
        measured_steps,
        total_alloc_calls,
        total_realloc_calls,
        total_alloc_bytes,
        allocs_per_batch_step: (total_alloc_calls as f64) / m,
        bytes_per_batch_step: (total_alloc_bytes as f64) / m,
        allocs_per_env_step: (total_alloc_calls as f64) / total_env_steps,
        bytes_per_env_step: (total_alloc_bytes as f64) / total_env_steps,
        elapsed_ms,
        env_steps_per_sec: total_env_steps / (elapsed_ms / 1000.0).max(1e-9),
    }
}

fn main() {
    let batch_size = 64usize;
    let max_seq_len = 1024usize;
    let max_actions = 128usize;
    let warmup_steps = 20usize;
    let measured_steps = 100usize;

    let ws = locate_workspace_root(None);
    let rules = [
        "doudizhu_54",
        "mahjong_136",
        "gouji_216",
        "texas_holdem_nlh_52",
    ];
    let compiled_4: Vec<(&str, Arc<_>)> = rules
        .iter()
        .map(|&k| {
            let p = ws.join("games").join(format!("{}.ts", k));
            let c = compile_ts_file(&p)
                .unwrap_or_else(|e| panic!("failed to compile {}: {}", p.display(), e));
            (k, Arc::new(c))
        })
        .collect();

    // 1-Thread Rayon pool measurement isolating pure VM hot-path allocations from multi-thread
    // crossbeam-epoch work-stealing collector bag recycling (`1,520 B` per ~128 steals).
    let pool_1t = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("build 1T rayon pool");
    let per_rule_1t_pure_vm: Vec<RuleAllocReport> = pool_1t.install(|| {
        compiled_4
            .iter()
            .map(|(k, r)| {
                let env = BatchEnv::new(
                    Arc::clone(r),
                    batch_size,
                    20261231,
                    max_seq_len,
                    max_actions,
                    true,
                );
                let mut rep = measure_env_probe(k, env, true, warmup_steps, measured_steps);
                rep.mode = "fused_1t_pure_vm".to_string();
                rep
            })
            .collect()
    });

    let per_rule_split: Vec<RuleAllocReport> = compiled_4
        .iter()
        .map(|(k, r)| {
            let env = BatchEnv::new(
                Arc::clone(r),
                batch_size,
                20261231,
                max_seq_len,
                max_actions,
                true,
            );
            measure_env_probe(k, env, false, warmup_steps, measured_steps)
        })
        .collect();

    let per_rule_fused: Vec<RuleAllocReport> = compiled_4
        .iter()
        .map(|(k, r)| {
            let env = BatchEnv::new(
                Arc::clone(r),
                batch_size,
                20261231,
                max_seq_len,
                max_actions,
                true,
            );
            measure_env_probe(k, env, true, warmup_steps, measured_steps)
        })
        .collect();

    // Also probe 14-rule heterogeneous MultiRuleBatchEnv with resample_rule_on_reset=true
    let mut game_paths: Vec<_> = std::fs::read_dir(ws.join("games"))
        .expect("read games dir")
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("ts"))
        .collect();
    game_paths.sort();
    let all_14: Vec<Arc<_>> = game_paths
        .iter()
        .map(|p| Arc::new(compile_ts_file(p).expect("compile game")))
        .collect();
    let weights_14 = vec![1.0f32; all_14.len()];
    let multi_env = MultiRuleBatchEnv::new_multi(
        all_14,
        weights_14,
        batch_size,
        20261231,
        max_seq_len,
        max_actions,
        true,
        true,
    )
    .expect("create MultiRuleBatchEnv");
    let multi_rule_14_fused = measure_env_probe(
        "all_14_games_multirule",
        multi_env,
        true,
        warmup_steps,
        measured_steps,
    );

    let n = per_rule_fused.len() as f64;
    let fused_mean_tps = per_rule_fused
        .iter()
        .map(|r| r.env_steps_per_sec)
        .sum::<f64>()
        / n;
    let split_mean_tps = per_rule_split
        .iter()
        .map(|r| r.env_steps_per_sec)
        .sum::<f64>()
        / n;

    let summary = ProbeSummary {
        version: env!("CARGO_PKG_VERSION").to_string(),
        action_token_stride: ACTION_TOKEN_STRIDE,
        batch_size,
        max_seq_len,
        max_actions,
        warmup_steps,
        measured_steps,
        pure_vm_1t_total_alloc_calls_all_rules: per_rule_1t_pure_vm
            .iter()
            .map(|r| r.total_alloc_calls)
            .sum(),
        pure_vm_1t_total_realloc_calls_all_rules: per_rule_1t_pure_vm
            .iter()
            .map(|r| r.total_realloc_calls)
            .sum(),
        fused_total_realloc_calls_all_rules: per_rule_fused
            .iter()
            .map(|r| r.total_realloc_calls)
            .sum(),
        fused_mean_allocs_per_batch_step: per_rule_fused
            .iter()
            .map(|r| r.allocs_per_batch_step)
            .sum::<f64>()
            / n,
        fused_mean_bytes_per_batch_step: per_rule_fused
            .iter()
            .map(|r| r.bytes_per_batch_step)
            .sum::<f64>()
            / n,
        fused_mean_allocs_per_env_step: per_rule_fused
            .iter()
            .map(|r| r.allocs_per_env_step)
            .sum::<f64>()
            / n,
        fused_mean_env_steps_per_sec: fused_mean_tps,
        split_mean_allocs_per_batch_step: per_rule_split
            .iter()
            .map(|r| r.allocs_per_batch_step)
            .sum::<f64>()
            / n,
        split_mean_bytes_per_batch_step: per_rule_split
            .iter()
            .map(|r| r.bytes_per_batch_step)
            .sum::<f64>()
            / n,
        split_mean_allocs_per_env_step: per_rule_split
            .iter()
            .map(|r| r.allocs_per_env_step)
            .sum::<f64>()
            / n,
        split_mean_env_steps_per_sec: split_mean_tps,
        fused_vs_split_speedup: fused_mean_tps / split_mean_tps.max(1e-9),
        per_rule_1t_pure_vm,
        per_rule_fused,
        per_rule_split,
        multi_rule_14_fused,
    };

    println!(
        "{}",
        serde_json::to_string_pretty(&summary).expect("serialize probe summary")
    );
}
