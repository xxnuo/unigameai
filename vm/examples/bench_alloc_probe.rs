//! Hot-path heap allocation probe for `BatchEnv` training loop.
//!
//! Installs a lightweight `GlobalAlloc` atomic counter around `std::alloc::System`, warms up
//! `BatchEnv` (`B=64, max_seq_len=1024, max_actions=128`) for 10 steps, then measures exact
//! per-step heap allocation counts and bytes across 100 consecutive training steps
//! (`encode_into + encode_metadata_into + encode_belief_targets_into + encode_leaf_features_into + step_into`),
//! emitting machine-readable JSON to stdout.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use serde::Serialize;

use unigame_vm::ffi::{BatchEnv, ACTION_TOKEN_STRIDE};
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

#[derive(Serialize)]
struct RuleAllocReport {
    rule_key: String,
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
    mean_allocs_per_batch_step: f64,
    mean_bytes_per_batch_step: f64,
    mean_allocs_per_env_step: f64,
    mean_bytes_per_env_step: f64,
    per_rule: Vec<RuleAllocReport>,
}

fn run_rule_probe(
    rule_key: &str,
    batch_size: usize,
    max_seq_len: usize,
    max_actions: usize,
    warmup_steps: usize,
    measured_steps: usize,
) -> RuleAllocReport {
    let ws = locate_workspace_root(None);
    let rule_path = ws.join("games").join(format!("{}.ts", rule_key));
    let compiled = compile_ts_file(&rule_path)
        .unwrap_or_else(|e| panic!("failed to compile {}: {}", rule_path.display(), e));
    let mut env = BatchEnv::new(
        Arc::new(compiled),
        batch_size,
        20261231,
        max_seq_len,
        max_actions,
        true,
    );

    let mut obs_tokens = vec![0u16; batch_size * max_seq_len];
    let mut obs_lens = vec![0u16; batch_size];
    let mut action_tokens = vec![0u16; batch_size * max_actions * ACTION_TOKEN_STRIDE];
    let mut action_token_lens = vec![0u8; batch_size * max_actions];
    let mut legal_mask = vec![0u8; batch_size * max_actions];
    let mut num_legal = vec![0u16; batch_size];
    let mut current_seat = vec![0u8; batch_size];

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
    let mut episode_ids = vec![0u64; batch_size];
    let mut prev_actors = vec![0u8; batch_size];
    let mut terminal_flags = vec![0u8; batch_size];
    let mut last_event_tokens = vec![0u16; batch_size * ACTION_TOKEN_STRIDE];
    let mut last_event_lens = vec![0u8; batch_size];
    let mut value_bucket_lo = vec![0u8; batch_size * MAX_SEATS];
    let mut value_bucket_hi = vec![0u8; batch_size * MAX_SEATS];
    let mut value_bucket_hi_weight = vec![0.0f32; batch_size * MAX_SEATS];
    let mut unit_stakes = vec![0.0f32; batch_size];

    let mut run_one_step = |step_idx: usize| {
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
            &mut episode_ids,
            &mut prev_actors,
            &mut terminal_flags,
            &mut last_event_tokens,
            &mut last_event_lens,
            &mut value_bucket_lo,
            &mut value_bucket_hi,
            &mut value_bucket_hi_weight,
            &mut unit_stakes,
        );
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
        rule_key: rule_key.to_string(),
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
    let warmup_steps = 10usize;
    let measured_steps = 100usize;

    let rules = [
        "doudizhu_54",
        "mahjong_136",
        "gouji_216",
        "texas_holdem_nlh_52",
    ];
    let per_rule: Vec<RuleAllocReport> = rules
        .iter()
        .map(|k| {
            run_rule_probe(
                k,
                batch_size,
                max_seq_len,
                max_actions,
                warmup_steps,
                measured_steps,
            )
        })
        .collect();

    let n = per_rule.len() as f64;
    let summary = ProbeSummary {
        version: env!("CARGO_PKG_VERSION").to_string(),
        action_token_stride: ACTION_TOKEN_STRIDE,
        batch_size,
        max_seq_len,
        max_actions,
        warmup_steps,
        measured_steps,
        mean_allocs_per_batch_step: per_rule
            .iter()
            .map(|r| r.allocs_per_batch_step)
            .sum::<f64>()
            / n,
        mean_bytes_per_batch_step: per_rule
            .iter()
            .map(|r| r.bytes_per_batch_step)
            .sum::<f64>()
            / n,
        mean_allocs_per_env_step: per_rule
            .iter()
            .map(|r| r.allocs_per_env_step)
            .sum::<f64>()
            / n,
        mean_bytes_per_env_step: per_rule
            .iter()
            .map(|r| r.bytes_per_env_step)
            .sum::<f64>()
            / n,
        per_rule,
    };

    println!(
        "{}",
        serde_json::to_string_pretty(&summary).expect("serialize probe summary")
    );
}
