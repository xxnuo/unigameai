//! Zero-Copy C-ABI & Batch Tensor Rollout Bridge (`libunigame_vm` `cdylib` + Rust `BatchEnv`).
//!
//! Packs `|V| = 1024` closed-vocabulary observation token sequences, segment lengths,
//! Transformer hidden-state anchor indices, candidate action descriptors, hierarchical macro
//! buckets, deterministic 64-bit `InfoSetKey` / `ActionSignature` metadata, omniscient Sinkhorn
//! belief supervision matrices, 64-dim `Fast Leaf Head` state vectors, `UGST` binary state
//! snapshots, heterogeneous multi-rule schedules, and zero-sum payoffs directly into caller-owned
//! contiguous buffers across `B` parallel episodes via `rayon` with ZERO steady-state heap
//! allocations and ZERO domain priors.

use std::path::Path;
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

use crate::bytecode::{decode_state_bytes, encode_state_bytes, encode_ugbc_bytes};
use crate::compiler::{CompiledBlockKind, CompiledRule, BLOCK_HALT};
use crate::ir::{KeeperMicroOp, MAX_SEATS, MAX_TYPES};
use crate::machine::{legal_actions, new_episode, step_fast};
use crate::simd_ops::FastRng;
use crate::snapshot::{action_signature, compute_infoset_key, resample_hidden_for_observer};
use crate::state::{ActionOp, PendingMode, VmAction, VmState};
use crate::tokenizer::{
    encode_action_tokens_into, encode_belief_ground_truth, encode_decision_frame_and_belief_into,
    encode_fast_leaf_features, encode_fast_leaf_features_delta, encode_history_step_into,
    encode_nonneg_int, encode_static_prefix_into, encode_value_symlog51_twohot,
    DecisionFrameAnchors, SymmetryPermuter, TokenHistoryStep, BELIEF_NUM_CONTAINERS,
    FAST_LEAF_FEATURE_DIM, MAX_ACTION_TOKENS, TOK_HISTORY_TRUNCATED, TOK_SEC_HISTORY,
};
use crate::ts_frontend::{compile_rule_bytes, compile_rule_source, compile_ts_file};

pub const ACTION_TOKEN_STRIDE: usize = MAX_ACTION_TOKENS;

/// Step did not transition into a new terminal state on this tick.
pub const TERM_NONE: u8 = 0;
/// Episode reached normal termination (`SetTerminal` or `BLOCK_HALT`) on this tick.
pub const TERM_NORMAL: u8 = 1;
/// Episode was force-terminated on this tick due to hitting `max_steps_guard`.
pub const TERM_TRUNCATED_MAX_STEPS: u8 = 2;

/// Fused encoding bit-flag: populate segment lengths, NTP bounds, anchor gather indices,
/// action macro buckets / declared keys / signatures, `InfoSetKey`, and `choice_factors`.
pub const FUSED_FLAG_META: u32 = 1;
/// Fused encoding bit-flag: populate `belief_targets [B, 13, 128]`, `hidden_capacities [B, 13]`,
/// and `unseen_counts [B, 128]` inside the same `instances` pass as the decision frame.
pub const FUSED_FLAG_BELIEF: u32 = 2;
/// Fused encoding bit-flag: populate observer-projected 64-dim `leaf_features [B, 64]`.
pub const FUSED_FLAG_LEAF: u32 = 4;
/// Convenience mask enabling `META | BELIEF | LEAF` in a single fused call.
pub const FUSED_FLAG_ALL: u32 = FUSED_FLAG_META | FUSED_FLAG_BELIEF | FUSED_FLAG_LEAF;

const DEFAULT_MULTIBATCH_MAX_SEQ_LEN: usize = 1024;
const DEFAULT_MULTIBATCH_MAX_ACTIONS: usize = 256;
const TRACKED_BUF_SLOTS: usize = 4;

/// C-ABI output pointer descriptor for fused single-barrier `unigame_batch_encode_all` and
/// `unigame_batch_step_and_encode`. Any null pointer or disabled `FUSED_FLAG_*` group is safely skipped.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FusedEncodePtrs {
    pub out_obs_tokens: *mut u16,
    pub out_obs_lens: *mut u16,
    pub out_action_tokens: *mut u16,
    pub out_action_token_lens: *mut u8,
    pub out_legal_mask: *mut u8,
    pub out_num_legal: *mut u16,
    pub out_current_seat: *mut u8,
    pub out_episode_ids: *mut u64,
    pub out_rule_indices: *mut u16,
    pub out_rule_num_seats: *mut u8,

    // FUSED_FLAG_META (bit 0 = 1)
    pub out_prefix_lens: *mut u16,
    pub out_history_lens: *mut u16,
    pub out_decision_lens: *mut u16,
    pub out_history_ntp_starts: *mut u16,
    pub out_history_ntp_ends: *mut u16,
    pub out_seat_anchor_pos: *mut i16,
    pub out_hidden_zone_anchor_pos: *mut i16,
    pub out_action_macro_buckets: *mut u8,
    pub out_action_declared_keys: *mut i16,
    pub out_action_signatures: *mut u64,
    pub out_infoset_keys: *mut u64,
    pub out_choice_factors: *mut u16,

    // FUSED_FLAG_BELIEF (bit 1 = 2)
    pub out_belief_targets: *mut u8,
    pub out_hidden_capacities: *mut u16,
    pub out_unseen_counts: *mut u8,

    // FUSED_FLAG_LEAF (bit 2 = 4)
    pub out_leaf_features: *mut f32,
}

impl Default for FusedEncodePtrs {
    fn default() -> Self {
        Self {
            out_obs_tokens: ptr::null_mut(),
            out_obs_lens: ptr::null_mut(),
            out_action_tokens: ptr::null_mut(),
            out_action_token_lens: ptr::null_mut(),
            out_legal_mask: ptr::null_mut(),
            out_num_legal: ptr::null_mut(),
            out_current_seat: ptr::null_mut(),
            out_episode_ids: ptr::null_mut(),
            out_rule_indices: ptr::null_mut(),
            out_rule_num_seats: ptr::null_mut(),
            out_prefix_lens: ptr::null_mut(),
            out_history_lens: ptr::null_mut(),
            out_decision_lens: ptr::null_mut(),
            out_history_ntp_starts: ptr::null_mut(),
            out_history_ntp_ends: ptr::null_mut(),
            out_seat_anchor_pos: ptr::null_mut(),
            out_hidden_zone_anchor_pos: ptr::null_mut(),
            out_action_macro_buckets: ptr::null_mut(),
            out_action_declared_keys: ptr::null_mut(),
            out_action_signatures: ptr::null_mut(),
            out_infoset_keys: ptr::null_mut(),
            out_choice_factors: ptr::null_mut(),
            out_belief_targets: ptr::null_mut(),
            out_hidden_capacities: ptr::null_mut(),
            out_unseen_counts: ptr::null_mut(),
            out_leaf_features: ptr::null_mut(),
        }
    }
}

/// C-ABI output pointer descriptor for the step-transition outputs of `unigame_batch_step_and_encode`.
/// Any null field is safely skipped.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FusedStepPtrs {
    pub out_rewards: *mut f32,
    pub out_dones: *mut u8,
    pub out_winning_group: *mut i8,
    pub out_episode_ids: *mut u64,
    pub out_prev_actors: *mut u8,
    pub out_terminal_flags: *mut u8,
    pub out_last_event_tokens: *mut u16,
    pub out_last_event_lens: *mut u8,
    pub out_value_bucket_lo: *mut u8,
    pub out_value_bucket_hi: *mut u8,
    pub out_value_bucket_hi_weight: *mut f32,
    pub out_unit_stakes: *mut f32,
}

impl Default for FusedStepPtrs {
    fn default() -> Self {
        Self {
            out_rewards: ptr::null_mut(),
            out_dones: ptr::null_mut(),
            out_winning_group: ptr::null_mut(),
            out_episode_ids: ptr::null_mut(),
            out_prev_actors: ptr::null_mut(),
            out_terminal_flags: ptr::null_mut(),
            out_last_event_tokens: ptr::null_mut(),
            out_last_event_lens: ptr::null_mut(),
            out_value_bucket_lo: ptr::null_mut(),
            out_value_bucket_hi: ptr::null_mut(),
            out_value_bucket_hi_weight: ptr::null_mut(),
            out_unit_stakes: ptr::null_mut(),
        }
    }
}

#[derive(Clone, Copy)]
struct SendEncodePtrs(FusedEncodePtrs);
// SAFETY: Disjoint per-slot row slices `[i * stride .. (i + 1) * stride]` are accessed exclusively
// by Rayon worker handling slot `i`.
unsafe impl Send for SendEncodePtrs {}
unsafe impl Sync for SendEncodePtrs {}

#[derive(Clone, Copy)]
struct SendStepPtrs(FusedStepPtrs);
// SAFETY: Disjoint per-slot row slices `[i * stride .. (i + 1) * stride]` are accessed exclusively
// by Rayon worker handling slot `i`.
unsafe impl Send for SendStepPtrs {}
unsafe impl Sync for SendStepPtrs {}

/// Selects up to `max_actions` legal action indices from `legal` into `out_indices` (sorted ascending):
/// - Identity `0..legal.len()` when `legal.len() <= max_actions`;
/// - Stratified `macro_bucket` sampling when `legal.len() > max_actions`:
///   1. 100% preserves `ActionOp::Pass`, `ActionOp::DeclarePartition`, and `ActionOp::ExposeTuple`;
///   2. For every non-empty `macro_bucket`, preserves earliest min-`declared_key` (head),
///      latest max-`declared_key` (tail), and highest-`declared_tier` representative actions;
///   3. Distributes remaining quota across buckets by log-count weight with deterministic
///      equidistant sub-interval sampling seeded by `mix_seed` (zero index collisions).
pub fn select_stratified_legal_actions(
    legal: &[VmAction],
    max_actions: usize,
    mix_seed: u64,
    out_indices: &mut Vec<u16>,
) {
    out_indices.clear();
    if max_actions == 0 || legal.is_empty() {
        return;
    }
    let total = legal.len().min(u16::MAX as usize);
    if total <= max_actions {
        out_indices.reserve(total);
        for idx in 0..total {
            out_indices.push(idx as u16);
        }
        return;
    }

    out_indices.reserve(max_actions);
    let mut stack_bits = [0u64; 128];
    let mut heap_bits: Vec<u64> = if total > 8192 {
        vec![0u64; total.div_ceil(64)]
    } else {
        Vec::new()
    };

    let is_chosen = |idx: usize, sbits: &[u64; 128], hbits: &[u64]| -> bool {
        let w = idx >> 6;
        let b = 1u64 << (idx & 63);
        if hbits.is_empty() {
            (sbits[w] & b) != 0
        } else {
            (hbits[w] & b) != 0
        }
    };

    let try_pick = |idx: usize,
                    sbits: &mut [u64; 128],
                    hbits: &mut [u64],
                    out: &mut Vec<u16>|
     -> bool {
        if out.len() >= max_actions {
            return false;
        }
        let w = idx >> 6;
        let b = 1u64 << (idx & 63);
        let already = if hbits.is_empty() {
            (sbits[w] & b) != 0
        } else {
            (hbits[w] & b) != 0
        };
        if !already {
            if hbits.is_empty() {
                sbits[w] |= b;
            } else {
                hbits[w] |= b;
            }
            out.push(idx as u16);
            true
        } else {
            false
        }
    };

    // 1. 100% guarantee Pass -> DeclarePartition -> ExposeTuple
    for target_op in [
        ActionOp::Pass,
        ActionOp::DeclarePartition,
        ActionOp::ExposeTuple,
    ] {
        for (idx, act) in legal[..total].iter().enumerate() {
            if act.op == target_op {
                try_pick(idx, &mut stack_bits, &mut heap_bits, out_indices);
                if out_indices.len() >= max_actions {
                    out_indices.sort_unstable();
                    return;
                }
            }
        }
    }

    // 2. Per-`macro_bucket` extremal representatives (earliest min_key, latest max_key, highest tier)
    let mut has_bucket = [false; 256];
    let mut active_buckets = [0u8; 256];
    let mut n_buckets = 0usize;
    let mut min_key_val = [i16::MAX; 256];
    let mut min_key_idx = [0u16; 256];
    let mut max_key_val = [i16::MIN; 256];
    let mut max_key_idx = [0u16; 256];
    let mut max_tier_val = [0u8; 256];
    let mut max_tier_idx = [0u16; 256];

    for (idx, act) in legal[..total].iter().enumerate() {
        if is_chosen(idx, &stack_bits, &heap_bits) {
            continue;
        }
        let b = act.macro_bucket as usize;
        if !has_bucket[b] {
            has_bucket[b] = true;
            active_buckets[n_buckets] = act.macro_bucket;
            n_buckets += 1;
            min_key_val[b] = act.declared_key;
            min_key_idx[b] = idx as u16;
            max_key_val[b] = act.declared_key;
            max_key_idx[b] = idx as u16;
            max_tier_val[b] = act.declared_tier;
            max_tier_idx[b] = idx as u16;
        } else {
            if act.declared_key < min_key_val[b] {
                min_key_val[b] = act.declared_key;
                min_key_idx[b] = idx as u16;
            }
            if act.declared_key >= max_key_val[b] {
                max_key_val[b] = act.declared_key;
                max_key_idx[b] = idx as u16;
            }
            if act.declared_tier > max_tier_val[b] {
                max_tier_val[b] = act.declared_tier;
                max_tier_idx[b] = idx as u16;
            }
        }
    }
    active_buckets[..n_buckets].sort_unstable();

    for &b_u8 in &active_buckets[..n_buckets] {
        try_pick(
            min_key_idx[b_u8 as usize] as usize,
            &mut stack_bits,
            &mut heap_bits,
            out_indices,
        );
    }
    for &b_u8 in &active_buckets[..n_buckets] {
        try_pick(
            max_key_idx[b_u8 as usize] as usize,
            &mut stack_bits,
            &mut heap_bits,
            out_indices,
        );
    }
    for &b_u8 in &active_buckets[..n_buckets] {
        try_pick(
            max_tier_idx[b_u8 as usize] as usize,
            &mut stack_bits,
            &mut heap_bits,
            out_indices,
        );
    }

    if out_indices.len() >= max_actions {
        out_indices.sort_unstable();
        return;
    }

    // 3. Log-proportional quota allocation + single-pass equidistant sampling over remaining pool
    let mut rem_per_bucket = [0u16; 256];
    let mut total_unselected = 0usize;
    for (idx, act) in legal[..total].iter().enumerate() {
        if !is_chosen(idx, &stack_bits, &heap_bits) {
            let b = act.macro_bucket as usize;
            rem_per_bucket[b] = rem_per_bucket[b].saturating_add(1);
            total_unselected += 1;
        }
    }

    let target_rem = (max_actions - out_indices.len()).min(total_unselected);
    if target_rem > 0 {
        let mut weights = [0.0f64; 256];
        let mut w_sum = 0.0f64;
        for &b_u8 in &active_buckets[..n_buckets] {
            let b = b_u8 as usize;
            let rc = rem_per_bucket[b];
            if rc > 0 {
                let w = ((rc as f64) + 1.0).ln();
                weights[b] = w;
                w_sum += w;
            }
        }

        let mut quota = [0u16; 256];
        let mut allocated = 0usize;
        if w_sum > 0.0 {
            for &b_u8 in &active_buckets[..n_buckets] {
                let b = b_u8 as usize;
                let rc = rem_per_bucket[b];
                if rc > 0 {
                    let q = (((target_rem as f64) * weights[b] / w_sum).floor() as usize)
                        .min(rc as usize);
                    quota[b] = q as u16;
                    allocated += q;
                }
            }
        }
        while allocated < target_rem {
            let mut best_b: Option<usize> = None;
            let mut best_frac = f64::NEG_INFINITY;
            let mut best_slack = 0u16;
            for &b_u8 in &active_buckets[..n_buckets] {
                let b = b_u8 as usize;
                if quota[b] < rem_per_bucket[b] {
                    let ideal = if w_sum > 0.0 {
                        (target_rem as f64) * weights[b] / w_sum
                    } else {
                        0.0
                    };
                    let frac = ideal - (quota[b] as f64);
                    let slack = rem_per_bucket[b] - quota[b];
                    if best_b.is_none()
                        || frac > best_frac + 1e-12
                        || ((frac - best_frac).abs() <= 1e-12 && slack > best_slack)
                    {
                        best_b = Some(b);
                        best_frac = frac;
                        best_slack = slack;
                    }
                }
            }
            if let Some(b) = best_b {
                quota[b] += 1;
                allocated += 1;
            } else {
                break;
            }
        }

        let target_rank = |b: usize, k: usize, q: usize, m: usize| -> usize {
            let lo = (k * m) / q;
            let hi = ((k + 1) * m) / q;
            let span = (hi - lo).max(1);
            let phase = ((mix_seed
                .wrapping_add((b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .wrapping_mul(0xBF58_476D_1CE4_E5B9))
                >> 20) as usize;
            lo + ((phase.wrapping_add(k)) % span)
        };

        let mut seen_rank = [0u16; 256];
        let mut next_k = [0u16; 256];
        for (idx, act) in legal[..total].iter().enumerate() {
            if is_chosen(idx, &stack_bits, &heap_bits) {
                continue;
            }
            let b = act.macro_bucket as usize;
            let q = quota[b] as usize;
            if q > 0 {
                let k = next_k[b] as usize;
                let m = rem_per_bucket[b] as usize;
                if k < q && (seen_rank[b] as usize) == target_rank(b, k, q, m) {
                    try_pick(idx, &mut stack_bits, &mut heap_bits, out_indices);
                    next_k[b] += 1;
                }
                seen_rank[b] += 1;
            }
        }
    }

    out_indices.sort_unstable();
}

/// Tracks per-destination-buffer high-water marks (up to 4 alternating buffer banks, seamlessly
/// covering single-buffer and ping-pong double-buffered callers) so tail zeroing only touches
/// shrunk ranges `[cur_len..prev_len]` while first-seen buffers are cleanly zero-initialized.
#[derive(Clone, Copy, Default)]
struct RowWatermarkRing {
    keys: [usize; TRACKED_BUF_SLOTS],
    lens: [u16; TRACKED_BUF_SLOTS],
    evict_cursor: u8,
}

impl RowWatermarkRing {
    #[inline(always)]
    fn update_and_clear_end(&mut self, buf_key: usize, cur_len: usize, full_cap: usize) -> usize {
        if buf_key != 0 {
            for k in 0..TRACKED_BUF_SLOTS {
                if self.keys[k] == buf_key {
                    let prev = (self.lens[k] as usize).min(full_cap);
                    self.lens[k] = cur_len.min(u16::MAX as usize) as u16;
                    return prev;
                }
            }
            let slot = (self.evict_cursor as usize) & (TRACKED_BUF_SLOTS - 1);
            self.evict_cursor = self.evict_cursor.wrapping_add(1);
            self.keys[slot] = buf_key;
            self.lens[slot] = cur_len.min(u16::MAX as usize) as u16;
        }
        full_cap
    }

    #[inline(always)]
    fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Per-observer-seat lazy incremental history token cache (`O(1)` amortized per step,
/// strictly preserving observer-relative `rel_seat` and FOSG `cards_known_mask` / `option_known_mask`).
struct SeatHistoryCache {
    tok_buf: Vec<u16>,
    spans: Vec<(u32, u16)>,
    encoded_up_to: u32,
    redeal_gen: u8,
}

impl SeatHistoryCache {
    fn with_prealloc(tok_cap: usize, span_cap: usize, redeal_gen: u8) -> Self {
        Self {
            tok_buf: Vec::with_capacity(tok_cap),
            spans: Vec::with_capacity(span_cap),
            encoded_up_to: 0,
            redeal_gen,
        }
    }

    #[inline(always)]
    fn clear(&mut self, redeal_gen: u8) {
        self.tok_buf.clear();
        self.spans.clear();
        self.encoded_up_to = 0;
        self.redeal_gen = redeal_gen;
    }

    #[inline]
    fn ensure_capacity(&mut self, tok_cap: usize, span_cap: usize) {
        if self.tok_buf.capacity() < tok_cap {
            self.tok_buf.reserve(tok_cap - self.tok_buf.len());
        }
        if self.spans.capacity() < span_cap {
            self.spans.reserve(span_cap - self.spans.len());
        }
    }
}

#[inline]
fn empty_shared_history() -> Arc<[TokenHistoryStep]> {
    static EMPTY: OnceLock<Arc<[TokenHistoryStep]>> = OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| Arc::from(&[][..])))
}

struct EnvSlot {
    rule_idx: u16,
    cur_rule: Arc<CompiledRule>,
    state: VmState,
    shared_history: Arc<[TokenHistoryStep]>,
    local_history: Vec<TokenHistoryStep>,
    legal_cache: Vec<VmAction>,
    selected_action_indices: Vec<u16>,
    perm: SymmetryPermuter,
    shared_static_prefix: Option<Arc<[u16]>>,
    static_prefix: Vec<u16>,
    decision_buf: Vec<u16>,
    anchors_cache: DecisionFrameAnchors,
    seat_hist_caches: Vec<SeatHistoryCache>,
    prev_obs_len: u16,
    prev_n_leg: u16,
    obs_watermarks: RowWatermarkRing,
    act_watermarks: RowWatermarkRing,
    meta_watermarks: RowWatermarkRing,
    last_prefix_len: u16,
    last_history_len: u16,
    last_decision_len: u16,
    last_decision_start: u16,
    last_history_ntp_start: u16,
    last_history_ntp_end: u16,
    last_decision_valid: bool,
    episode_id: u64,
    prev_actor: u8,
    terminal_emitted: bool,
    last_event_tokens: [u16; ACTION_TOKEN_STRIDE],
    last_event_len: u8,
}

impl EnvSlot {
    #[inline]
    fn action_sample_seed(st: &VmState, num_legal: usize) -> u64 {
        let mut h = (st.step_count as u64)
            | ((st.block_pc as u64) << 16)
            | ((st.current_seat as u64) << 24)
            | ((st.redeal_count as u64) << 32)
            | ((num_legal as u64) << 40);
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^ (h >> 31)
    }

    fn new_seeded(
        rule_idx: u16,
        rule: Arc<CompiledRule>,
        seed: u64,
        max_actions: usize,
        permute_symmetry: bool,
        prealloc_seats: usize,
        prealloc_steps: usize,
    ) -> Self {
        let st = new_episode(&rule, seed);
        let perm = SymmetryPermuter::from_seed(&rule, seed, permute_symmetry);
        let mut static_prefix = Vec::with_capacity(8192);
        encode_static_prefix_into(&rule, &perm, &mut static_prefix);

        let mut legal_cache = Vec::with_capacity(2048);
        let mut selected_action_indices = Vec::with_capacity(max_actions.max(256));
        if !st.is_terminal() {
            legal_actions(&rule, &st, &mut legal_cache);
            let sseed = Self::action_sample_seed(&st, legal_cache.len());
            select_stratified_legal_actions(
                &legal_cache,
                max_actions,
                sseed,
                &mut selected_action_indices,
            );
        }

        let hist_cap = prealloc_steps.clamp(256, 2048) + 8;
        let tok_cap = (hist_cap * 16).clamp(8192, 16384);
        let active_seats = prealloc_seats
            .max(rule.spec.num_seats as usize)
            .min(MAX_SEATS);
        let mut seat_hist_caches = Vec::with_capacity(MAX_SEATS);
        for s in 0..MAX_SEATS {
            if s < active_seats {
                seat_hist_caches.push(SeatHistoryCache::with_prealloc(
                    tok_cap,
                    hist_cap,
                    st.redeal_count,
                ));
            } else {
                seat_hist_caches.push(SeatHistoryCache::with_prealloc(0, 0, st.redeal_count));
            }
        }

        let init_actor = st.current_seat;
        Self {
            rule_idx,
            cur_rule: rule,
            state: st,
            shared_history: empty_shared_history(),
            local_history: Vec::with_capacity(hist_cap),
            legal_cache,
            selected_action_indices,
            perm,
            shared_static_prefix: None,
            static_prefix,
            decision_buf: Vec::with_capacity(2048),
            anchors_cache: DecisionFrameAnchors::default(),
            seat_hist_caches,
            prev_obs_len: 0,
            prev_n_leg: 0,
            obs_watermarks: RowWatermarkRing::default(),
            act_watermarks: RowWatermarkRing::default(),
            meta_watermarks: RowWatermarkRing::default(),
            last_prefix_len: 0,
            last_history_len: 0,
            last_decision_len: 0,
            last_decision_start: 0,
            last_history_ntp_start: 0,
            last_history_ntp_end: 0,
            last_decision_valid: false,
            episode_id: 0,
            prev_actor: init_actor,
            terminal_emitted: false,
            last_event_tokens: [0u16; ACTION_TOKEN_STRIDE],
            last_event_len: 0,
        }
    }

    #[inline(always)]
    fn static_prefix_slice(&self) -> &[u16] {
        match &self.shared_static_prefix {
            Some(arc) => arc.as_ref(),
            None => self.static_prefix.as_slice(),
        }
    }

    #[inline(always)]
    fn total_history_len(&self) -> usize {
        self.shared_history.len() + self.local_history.len()
    }

    #[cfg(all(test, feature = "ts-frontend"))]
    #[inline(always)]
    fn history_slices_from(&self, start_ev: usize) -> (&[TokenHistoryStep], &[TokenHistoryStep]) {
        let sh_len = self.shared_history.len();
        if start_ev < sh_len {
            (&self.shared_history[start_ev..], self.local_history.as_slice())
        } else {
            let loc_off = (start_ev - sh_len).min(self.local_history.len());
            (&[], &self.local_history[loc_off..])
        }
    }

    fn freeze_shared_history(&self) -> Arc<[TokenHistoryStep]> {
        let total = self.total_history_len();
        if total == 0 {
            return empty_shared_history();
        }
        if self.local_history.is_empty() {
            return Arc::clone(&self.shared_history);
        }
        if self.shared_history.is_empty() {
            return Arc::from(self.local_history.as_slice());
        }
        let mut combined = Vec::with_capacity(total);
        combined.extend_from_slice(&self.shared_history);
        combined.extend_from_slice(&self.local_history);
        Arc::from(combined)
    }

    fn freeze_shared_static_prefix(&self) -> Arc<[u16]> {
        match &self.shared_static_prefix {
            Some(arc) => Arc::clone(arc),
            None => Arc::from(self.static_prefix.as_slice()),
        }
    }

    #[inline]
    fn clear_history_caches(&mut self) {
        let gen = self.state.redeal_count;
        for c in &mut self.seat_hist_caches {
            c.clear(gen);
        }
    }

    fn ensure_rule_capacities(&mut self, num_seats: usize, max_steps: usize) {
        let hist_cap = max_steps.clamp(256, 2048) + 8;
        if self.local_history.capacity() < hist_cap {
            self.local_history.reserve(hist_cap - self.local_history.len());
        }
        let tok_cap = (hist_cap * 12).clamp(2048, 8192);
        let limit = num_seats.min(MAX_SEATS);
        for c in &mut self.seat_hist_caches[..limit] {
            c.ensure_capacity(tok_cap, hist_cap);
        }
    }

    fn reset_with_rule(
        &mut self,
        rule_idx: u16,
        rule: Arc<CompiledRule>,
        seed: u64,
        max_actions: usize,
        permute_symmetry: bool,
    ) {
        self.rule_idx = rule_idx;
        self.cur_rule = rule;
        self.state = new_episode(&self.cur_rule, seed);
        if !self.shared_history.is_empty() {
            self.shared_history = empty_shared_history();
        }
        self.local_history.clear();
        self.clear_history_caches();
        self.perm = SymmetryPermuter::from_seed(&self.cur_rule, seed, permute_symmetry);
        self.shared_static_prefix = None;
        encode_static_prefix_into(&self.cur_rule, &self.perm, &mut self.static_prefix);
        self.refresh_legal_actions(max_actions);
        self.prev_actor = self.state.current_seat;
        self.terminal_emitted = false;
        self.last_decision_valid = false;
    }

    #[inline]
    fn refresh_legal_actions(&mut self, max_actions: usize) {
        self.legal_cache.clear();
        self.selected_action_indices.clear();
        if !self.state.is_terminal() {
            legal_actions(&self.cur_rule, &self.state, &mut self.legal_cache);
            let sseed = Self::action_sample_seed(&self.state, self.legal_cache.len());
            select_stratified_legal_actions(
                &self.legal_cache,
                max_actions,
                sseed,
                &mut self.selected_action_indices,
            );
        }
    }

    fn encode_obs_and_belief(
        &mut self,
        seq_cap: usize,
        obs_row_opt: Option<&mut [u16]>,
        belief_out: Option<(&mut [u8], &mut [u16], &mut [u8])>,
    ) -> u16 {
        let actor = self.state.current_seat;
        let n_seats = self.state.num_seats;
        let obs_seat = Some(actor);
        encode_decision_frame_and_belief_into(
            &self.cur_rule,
            &self.state,
            obs_seat,
            &self.perm,
            &mut self.decision_buf,
            &mut self.anchors_cache,
            belief_out,
        );
        let p_len = self.static_prefix_slice().len();
        let d_len = self.decision_buf.len();

        // Update observer seat's lazy incremental history cache across `shared_history` + `local_history`
        let cur_gen = self.state.redeal_count;
        let total_hist = self.total_history_len();
        let (hist_a, hist_b) = {
            let sh_len = self.shared_history.len();
            let cache_pre = &mut self.seat_hist_caches[(actor as usize).min(MAX_SEATS - 1)];
            if cache_pre.redeal_gen != cur_gen || (cache_pre.encoded_up_to as usize) > total_hist {
                cache_pre.clear(cur_gen);
            }
            let start_ev = cache_pre.encoded_up_to as usize;
            if start_ev < sh_len {
                (&self.shared_history[start_ev..], self.local_history.as_slice())
            } else {
                let loc_off = (start_ev - sh_len).min(self.local_history.len());
                (&[][..], &self.local_history[loc_off..])
            }
        };
        let cache_idx = (actor as usize).min(MAX_SEATS - 1);
        if !hist_a.is_empty() || !hist_b.is_empty() {
            let cache = &mut self.seat_hist_caches[cache_idx];
            let mut ev_buf = [0u16; MAX_ACTION_TOKENS];
            for ev in hist_a.iter().chain(hist_b.iter()) {
                if ev.redeal_gen == cur_gen {
                    let tok_start = cache.tok_buf.len();
                    let elen =
                        encode_history_step_into(ev, obs_seat, n_seats, &self.perm, &mut ev_buf)
                            as usize;
                    cache.tok_buf.extend_from_slice(&ev_buf[..elen]);
                    cache.spans.push((tok_start as u32, elen as u16));
                }
            }
            cache.encoded_up_to = total_hist as u32;
        }
        let pref_slice: &[u16] = match &self.shared_static_prefix {
            Some(arc) => arc.as_ref(),
            None => self.static_prefix.as_slice(),
        };
        let cache = &self.seat_hist_caches[cache_idx];

        let raw_hist: usize = 1 + cache.tok_buf.len();
        let mut cursor = 0usize;

        if let Some(obs_row) = obs_row_opt {
            if p_len + d_len + 2 >= seq_cap {
                let take_p = p_len.min(seq_cap.saturating_sub(d_len));
                obs_row[..take_p].copy_from_slice(&pref_slice[..take_p]);
                cursor += take_p;
                let d_start = cursor;
                let take_d = d_len.min(seq_cap - cursor);
                obs_row[cursor..cursor + take_d].copy_from_slice(&self.decision_buf[..take_d]);
                cursor += take_d;
                self.last_prefix_len = take_p as u16;
                self.last_history_len = 0;
                self.last_decision_start = d_start as u16;
                self.last_history_ntp_start = d_start as u16;
                self.last_history_ntp_end = d_start as u16;
                self.last_decision_len = take_d as u16;
            } else if p_len + raw_hist + d_len <= seq_cap {
                obs_row[..p_len].copy_from_slice(pref_slice);
                cursor += p_len;
                obs_row[cursor] = TOK_SEC_HISTORY;
                cursor += 1;
                let ntp_start = cursor;
                let h_tok_len = cache.tok_buf.len();
                obs_row[cursor..cursor + h_tok_len].copy_from_slice(&cache.tok_buf);
                cursor += h_tok_len;
                let d_start = cursor;
                obs_row[cursor..cursor + d_len].copy_from_slice(&self.decision_buf);
                cursor += d_len;
                self.last_prefix_len = p_len as u16;
                self.last_history_len = (1 + h_tok_len) as u16;
                self.last_decision_start = d_start as u16;
                self.last_history_ntp_start = ntp_start as u16;
                self.last_history_ntp_end = d_start as u16;
                self.last_decision_len = d_len as u16;
            } else {
                let budget = seq_cap - p_len - d_len;
                obs_row[..p_len].copy_from_slice(pref_slice);
                cursor += p_len;
                let h_start = cursor;
                let mut ntp_start_opt: Option<usize> = None;
                if budget >= 3 {
                    let avail_tail = budget - 3;
                    let mut used = 0usize;
                    let mut start_idx = cache.spans.len();
                    for i in (0..cache.spans.len()).rev() {
                        let clen = cache.spans[i].1 as usize;
                        if used + clen > avail_tail {
                            break;
                        }
                        used += clen;
                        start_idx = i;
                    }
                    obs_row[cursor] = TOK_SEC_HISTORY;
                    obs_row[cursor + 1] = TOK_HISTORY_TRUNCATED;
                    obs_row[cursor + 2] = encode_nonneg_int(start_idx.min(384) as u16);
                    cursor += 3;
                    if start_idx < cache.spans.len() {
                        ntp_start_opt = Some(cursor);
                        let off = cache.spans[start_idx].0 as usize;
                        let tail_slice = &cache.tok_buf[off..];
                        obs_row[cursor..cursor + tail_slice.len()].copy_from_slice(tail_slice);
                        cursor += tail_slice.len();
                    }
                } else if budget >= 1 {
                    obs_row[cursor] = TOK_SEC_HISTORY;
                    cursor += 1;
                }
                let h_len = cursor - h_start;
                let d_start = cursor;
                let ntp_start = ntp_start_opt.unwrap_or(d_start);
                obs_row[cursor..cursor + d_len].copy_from_slice(&self.decision_buf);
                cursor += d_len;
                self.last_prefix_len = p_len as u16;
                self.last_history_len = h_len as u16;
                self.last_decision_start = d_start as u16;
                self.last_history_ntp_start = ntp_start as u16;
                self.last_history_ntp_end = d_start as u16;
                self.last_decision_len = d_len as u16;
            }

            let row_key = obs_row.as_ptr() as usize;
            let clear_end = self.obs_watermarks.update_and_clear_end(row_key, cursor, seq_cap);
            if cursor < clear_end {
                obs_row[cursor..clear_end].fill(0);
            }
            self.prev_obs_len = cursor as u16;
        } else if p_len + d_len + 2 >= seq_cap {
            let take_p = p_len.min(seq_cap.saturating_sub(d_len));
            cursor = take_p;
            let d_start = cursor;
            let take_d = d_len.min(seq_cap - cursor);
            cursor += take_d;
            self.last_prefix_len = take_p as u16;
            self.last_history_len = 0;
            self.last_decision_start = d_start as u16;
            self.last_history_ntp_start = d_start as u16;
            self.last_history_ntp_end = d_start as u16;
            self.last_decision_len = take_d as u16;
        } else if p_len + raw_hist + d_len <= seq_cap {
            let h_tok_len = cache.tok_buf.len();
            let ntp_start = p_len + 1;
            let d_start = ntp_start + h_tok_len;
            cursor = d_start + d_len;
            self.last_prefix_len = p_len as u16;
            self.last_history_len = (1 + h_tok_len) as u16;
            self.last_decision_start = d_start as u16;
            self.last_history_ntp_start = ntp_start as u16;
            self.last_history_ntp_end = d_start as u16;
            self.last_decision_len = d_len as u16;
        } else {
            let budget = seq_cap - p_len - d_len;
            cursor = p_len;
            let h_start = cursor;
            let mut ntp_start_opt: Option<usize> = None;
            if budget >= 3 {
                let avail_tail = budget - 3;
                let mut used = 0usize;
                let mut start_idx = cache.spans.len();
                for i in (0..cache.spans.len()).rev() {
                    let clen = cache.spans[i].1 as usize;
                    if used + clen > avail_tail {
                        break;
                    }
                    used += clen;
                    start_idx = i;
                }
                cursor += 3;
                if start_idx < cache.spans.len() {
                    ntp_start_opt = Some(cursor);
                    let off = cache.spans[start_idx].0 as usize;
                    cursor += cache.tok_buf.len() - off;
                }
            } else if budget >= 1 {
                cursor += 1;
            }
            let h_len = cursor - h_start;
            let d_start = cursor;
            let ntp_start = ntp_start_opt.unwrap_or(d_start);
            cursor += d_len;
            self.last_prefix_len = p_len as u16;
            self.last_history_len = h_len as u16;
            self.last_decision_start = d_start as u16;
            self.last_history_ntp_start = ntp_start as u16;
            self.last_history_ntp_end = d_start as u16;
            self.last_decision_len = d_len as u16;
        }

        self.last_decision_valid = true;
        cursor as u16
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn step_one_raw(
        &mut self,
        slot_idx: usize,
        picked_action_idx: u16,
        auto_reset: bool,
        base_seed: u64,
        act_cap: usize,
        permute: bool,
        resample_rule_on_reset: bool,
        rule_pool: &[Arc<CompiledRule>],
        rule_weights: &[f32],
        rule_cdf: &[f32],
        step_ptrs: Option<FusedStepPtrs>,
    ) {
        let acted_ep_id = self.episode_id;
        let mut acted_seat = self.state.current_seat;
        let unit_stake_i64 = self.cur_rule.spec.money.ante.max(1);
        let unit_stake_f32 = unit_stake_i64 as f32;

        if let Some(sp) = step_ptrs {
            if !sp.out_rewards.is_null() {
                slice::from_raw_parts_mut(sp.out_rewards.add(slot_idx * MAX_SEATS), MAX_SEATS)
                    .fill(0.0);
            }
            if !sp.out_value_bucket_lo.is_null() {
                slice::from_raw_parts_mut(
                    sp.out_value_bucket_lo.add(slot_idx * MAX_SEATS),
                    MAX_SEATS,
                )
                .fill(25);
            }
            if !sp.out_value_bucket_hi.is_null() {
                slice::from_raw_parts_mut(
                    sp.out_value_bucket_hi.add(slot_idx * MAX_SEATS),
                    MAX_SEATS,
                )
                .fill(25);
            }
            if !sp.out_value_bucket_hi_weight.is_null() {
                slice::from_raw_parts_mut(
                    sp.out_value_bucket_hi_weight.add(slot_idx * MAX_SEATS),
                    MAX_SEATS,
                )
                .fill(0.0);
            }
            if !sp.out_unit_stakes.is_null() {
                *sp.out_unit_stakes.add(slot_idx) = unit_stake_f32;
            }
        }

        if !self.state.is_terminal() {
            if self.legal_cache.is_empty() {
                self.refresh_legal_actions(act_cap);
            }
            self.last_event_tokens.fill(0);
            self.last_event_len = 0;

            if !self.selected_action_indices.is_empty() && !self.legal_cache.is_empty() {
                let sel_pos =
                    (picked_action_idx as usize).min(self.selected_action_indices.len() - 1);
                let real_idx =
                    (self.selected_action_indices[sel_pos] as usize).min(self.legal_cache.len() - 1);
                let act = self.legal_cache[real_idx];
                acted_seat = act.actor;
                let h_ev = TokenHistoryStep::record_before_step(&self.cur_rule, &self.state, act);
                self.local_history.push(h_ev);
                let _ = step_fast(&self.cur_rule, &mut self.state, act, None);

                let next_obs = if self.state.is_terminal() {
                    None
                } else {
                    Some(self.state.current_seat)
                };
                self.last_event_len = encode_history_step_into(
                    &h_ev,
                    next_obs,
                    self.state.num_seats,
                    &self.perm,
                    &mut self.last_event_tokens,
                );
            } else {
                self.state.pending_mode = PendingMode::Terminal;
            }
            self.prev_actor = acted_seat;
            if let Some(sp) = step_ptrs {
                if !sp.out_last_event_tokens.is_null() {
                    slice::from_raw_parts_mut(
                        sp.out_last_event_tokens.add(slot_idx * ACTION_TOKEN_STRIDE),
                        ACTION_TOKEN_STRIDE,
                    )
                    .copy_from_slice(&self.last_event_tokens);
                }
                if !sp.out_last_event_lens.is_null() {
                    *sp.out_last_event_lens.add(slot_idx) = self.last_event_len;
                }
            }
        } else {
            acted_seat = self.prev_actor;
            self.last_event_tokens.fill(0);
            self.last_event_len = 0;
            if let Some(sp) = step_ptrs {
                if !sp.out_last_event_tokens.is_null() {
                    slice::from_raw_parts_mut(
                        sp.out_last_event_tokens.add(slot_idx * ACTION_TOKEN_STRIDE),
                        ACTION_TOKEN_STRIDE,
                    )
                    .fill(0);
                }
                if !sp.out_last_event_lens.is_null() {
                    *sp.out_last_event_lens.add(slot_idx) = 0;
                }
            }
        }

        let is_done = self.state.is_terminal();
        let wg = self.state.winning_group;
        let term_flag: u8;

        if is_done && !self.terminal_emitted {
            let is_normal_halt_blk = self
                .cur_rule
                .bytecode
                .get(self.state.block_pc as usize)
                .is_some_and(|cb| {
                    matches!(
                        cb.kind,
                        CompiledBlockKind::KeeperOp(KeeperMicroOp::SetTerminal { .. })
                    ) || (!matches!(
                        cb.kind,
                        CompiledBlockKind::PlayerSelect { .. }
                            | CompiledBlockKind::PlayerYield { .. }
                    ) && (cb.e0 == BLOCK_HALT || cb.e1 == BLOCK_HALT))
                });
            term_flag = if self.state.step_count >= self.cur_rule.spec.max_steps_guard
                && !is_normal_halt_blk
            {
                TERM_TRUNCATED_MAX_STEPS
            } else {
                TERM_NORMAL
            };

            if let Some(sp) = step_ptrs {
                let n_seats = (self.state.num_seats as usize).min(MAX_SEATS);
                for s in 0..n_seats {
                    let nd = self.state.money.net_delta[s];
                    if !sp.out_rewards.is_null() {
                        *sp.out_rewards.add(slot_idx * MAX_SEATS + s) = nd as f32;
                    }
                    if !sp.out_value_bucket_lo.is_null()
                        || !sp.out_value_bucket_hi.is_null()
                        || !sp.out_value_bucket_hi_weight.is_null()
                    {
                        let (lo, hi, w) = encode_value_symlog51_twohot(nd, unit_stake_i64);
                        if !sp.out_value_bucket_lo.is_null() {
                            *sp.out_value_bucket_lo.add(slot_idx * MAX_SEATS + s) = lo;
                        }
                        if !sp.out_value_bucket_hi.is_null() {
                            *sp.out_value_bucket_hi.add(slot_idx * MAX_SEATS + s) = hi;
                        }
                        if !sp.out_value_bucket_hi_weight.is_null() {
                            *sp.out_value_bucket_hi_weight.add(slot_idx * MAX_SEATS + s) = w;
                        }
                    }
                }
            }
            self.terminal_emitted = true;

            if auto_reset {
                let next_ep = self.episode_id.wrapping_add(1);
                self.episode_id = next_ep;
                let next_rule_idx = if resample_rule_on_reset && rule_pool.len() > 1 {
                    let rseed = mix_seed(
                        base_seed ^ 0x5255_4C45_5345_4544,
                        slot_idx as u64,
                        next_ep,
                    );
                    sample_rule_cdf(rule_weights, rule_cdf, rseed)
                } else {
                    (self.rule_idx as usize).min(rule_pool.len() - 1) as u16
                };
                let next_rule = Arc::clone(&rule_pool[next_rule_idx as usize]);
                let seed = mix_seed(base_seed, slot_idx as u64, next_ep);
                self.reset_with_rule(next_rule_idx, next_rule, seed, act_cap, permute);
            } else {
                self.legal_cache.clear();
                self.selected_action_indices.clear();
            }
        } else if is_done {
            term_flag = TERM_NONE;
            self.legal_cache.clear();
            self.selected_action_indices.clear();
        } else {
            term_flag = TERM_NONE;
            self.refresh_legal_actions(act_cap);
        }

        if let Some(sp) = step_ptrs {
            if !sp.out_episode_ids.is_null() {
                *sp.out_episode_ids.add(slot_idx) = acted_ep_id;
            }
            if !sp.out_prev_actors.is_null() {
                *sp.out_prev_actors.add(slot_idx) = acted_seat;
            }
            if !sp.out_dones.is_null() {
                *sp.out_dones.add(slot_idx) = u8::from(is_done);
            }
            if !sp.out_winning_group.is_null() {
                *sp.out_winning_group.add(slot_idx) = wg;
            }
            if !sp.out_terminal_flags.is_null() {
                *sp.out_terminal_flags.add(slot_idx) = term_flag;
            }
        }
        self.last_decision_valid = false;
    }

    unsafe fn encode_one_raw(
        &mut self,
        slot_idx: usize,
        seq_cap: usize,
        act_cap: usize,
        ep: FusedEncodePtrs,
        flags: u32,
    ) {
        if self.legal_cache.is_empty() && !self.state.is_terminal() {
            self.refresh_legal_actions(act_cap);
        }

        let actor = self.state.current_seat;
        let obs_seat = Some(actor);
        if !ep.out_current_seat.is_null() {
            *ep.out_current_seat.add(slot_idx) = actor;
        }
        if !ep.out_episode_ids.is_null() {
            *ep.out_episode_ids.add(slot_idx) = self.episode_id;
        }
        if !ep.out_rule_indices.is_null() {
            *ep.out_rule_indices.add(slot_idx) = self.rule_idx;
        }
        if !ep.out_rule_num_seats.is_null() {
            *ep.out_rule_num_seats.add(slot_idx) = self.cur_rule.spec.num_seats;
        }

        let want_meta = (flags & FUSED_FLAG_META) != 0;
        let want_belief = (flags & FUSED_FLAG_BELIEF) != 0
            && (!ep.out_belief_targets.is_null()
                || !ep.out_hidden_capacities.is_null()
                || !ep.out_unseen_counts.is_null());
        let want_leaf = (flags & FUSED_FLAG_LEAF) != 0 && !ep.out_leaf_features.is_null();

        let obs_row_opt = if !ep.out_obs_tokens.is_null() {
            Some(slice::from_raw_parts_mut(
                ep.out_obs_tokens.add(slot_idx * seq_cap),
                seq_cap,
            ))
        } else {
            None
        };

        let mat_stride = BELIEF_NUM_CONTAINERS * MAX_TYPES;
        let mut stack_mat = [0u8; BELIEF_NUM_CONTAINERS * MAX_TYPES];
        let mut stack_cap = [0u16; BELIEF_NUM_CONTAINERS];
        let mut stack_uns = [0u8; MAX_TYPES];

        let need_obs_pass = obs_row_opt.is_some()
            || !ep.out_obs_lens.is_null()
            || want_belief
            || (want_meta && !self.last_decision_valid);

        if need_obs_pass {
            let belief_slices = if want_belief {
                let m_slice = if !ep.out_belief_targets.is_null() {
                    slice::from_raw_parts_mut(
                        ep.out_belief_targets.add(slot_idx * mat_stride),
                        mat_stride,
                    )
                } else {
                    &mut stack_mat[..]
                };
                let c_slice = if !ep.out_hidden_capacities.is_null() {
                    slice::from_raw_parts_mut(
                        ep.out_hidden_capacities.add(slot_idx * BELIEF_NUM_CONTAINERS),
                        BELIEF_NUM_CONTAINERS,
                    )
                } else {
                    &mut stack_cap[..]
                };
                let u_slice = if !ep.out_unseen_counts.is_null() {
                    slice::from_raw_parts_mut(
                        ep.out_unseen_counts.add(slot_idx * MAX_TYPES),
                        MAX_TYPES,
                    )
                } else {
                    &mut stack_uns[..]
                };
                Some((m_slice, c_slice, u_slice))
            } else {
                None
            };

            let olen = self.encode_obs_and_belief(seq_cap, obs_row_opt, belief_slices);
            if !ep.out_obs_lens.is_null() {
                *ep.out_obs_lens.add(slot_idx) = olen;
            }
        }

        let n_leg = self.selected_action_indices.len().min(act_cap);
        if !ep.out_num_legal.is_null() {
            *ep.out_num_legal.add(slot_idx) = n_leg as u16;
        }

        let has_base_act = !ep.out_action_tokens.is_null()
            || !ep.out_action_token_lens.is_null()
            || !ep.out_legal_mask.is_null();

        if has_base_act {
            let act_row_elems = act_cap * ACTION_TOKEN_STRIDE;
            let mut act_tok_opt = (!ep.out_action_tokens.is_null()).then(|| {
                slice::from_raw_parts_mut(
                    ep.out_action_tokens.add(slot_idx * act_row_elems),
                    act_row_elems,
                )
            });
            let mut act_len_opt = (!ep.out_action_token_lens.is_null()).then(|| {
                slice::from_raw_parts_mut(ep.out_action_token_lens.add(slot_idx * act_cap), act_cap)
            });
            let mut mask_opt = (!ep.out_legal_mask.is_null()).then(|| {
                slice::from_raw_parts_mut(ep.out_legal_mask.add(slot_idx * act_cap), act_cap)
            });

            let mut tmp_arr = [0u16; ACTION_TOKEN_STRIDE];
            for a_idx in 0..n_leg {
                if let Some(ref mut mask_row) = mask_opt {
                    mask_row[a_idx] = 1;
                }
                if act_tok_opt.is_some() || act_len_opt.is_some() {
                    let real_idx = (self.selected_action_indices[a_idx] as usize)
                        .min(self.legal_cache.len() - 1);
                    let tok_len = if let Some(ref mut act_tok_row) = act_tok_opt {
                        let base = a_idx * ACTION_TOKEN_STRIDE;
                        let dst_arr: &mut [u16; ACTION_TOKEN_STRIDE] = (&mut act_tok_row
                            [base..base + ACTION_TOKEN_STRIDE])
                            .try_into()
                            .unwrap();
                        let tl = encode_action_tokens_into(
                            &self.legal_cache[real_idx],
                            obs_seat,
                            self.state.num_seats,
                            &self.perm,
                            dst_arr,
                        );
                        let tlu = tl as usize;
                        if tlu < ACTION_TOKEN_STRIDE {
                            dst_arr[tlu..ACTION_TOKEN_STRIDE].fill(0);
                        }
                        tl
                    } else {
                        encode_action_tokens_into(
                            &self.legal_cache[real_idx],
                            obs_seat,
                            self.state.num_seats,
                            &self.perm,
                            &mut tmp_arr,
                        )
                    };
                    if let Some(ref mut act_len_row) = act_len_opt {
                        act_len_row[a_idx] = tok_len;
                    }
                }
            }

            let act_key = (ep.out_action_tokens as usize)
                ^ (ep.out_action_token_lens as usize).rotate_left(13)
                ^ (ep.out_legal_mask as usize).rotate_left(27);
            let clear_end = self.act_watermarks.update_and_clear_end(act_key, n_leg, act_cap);
            if n_leg < clear_end {
                if let Some(ref mut mask_row) = mask_opt {
                    mask_row[n_leg..clear_end].fill(0);
                }
                if let Some(ref mut act_len_row) = act_len_opt {
                    act_len_row[n_leg..clear_end].fill(0);
                }
                if let Some(ref mut act_tok_row) = act_tok_opt {
                    act_tok_row[n_leg * ACTION_TOKEN_STRIDE..clear_end * ACTION_TOKEN_STRIDE]
                        .fill(0);
                }
            }
            self.prev_n_leg = n_leg as u16;
        }

        if want_meta {
            if !ep.out_prefix_lens.is_null() {
                *ep.out_prefix_lens.add(slot_idx) = self.last_prefix_len;
            }
            if !ep.out_history_lens.is_null() {
                *ep.out_history_lens.add(slot_idx) = self.last_history_len;
            }
            if !ep.out_decision_lens.is_null() {
                *ep.out_decision_lens.add(slot_idx) = self.last_decision_len;
            }
            if !ep.out_history_ntp_starts.is_null() {
                *ep.out_history_ntp_starts.add(slot_idx) = self.last_history_ntp_start;
            }
            if !ep.out_history_ntp_ends.is_null() {
                *ep.out_history_ntp_ends.add(slot_idx) = self.last_history_ntp_end;
            }

            let d_start = self.last_decision_start as usize;
            let d_taken = self.last_decision_len as usize;

            if !ep.out_seat_anchor_pos.is_null() {
                let seat_anc_row = slice::from_raw_parts_mut(
                    ep.out_seat_anchor_pos.add(slot_idx * MAX_SEATS),
                    MAX_SEATS,
                );
                for (r, dst) in seat_anc_row.iter_mut().enumerate() {
                    let rel = self.anchors_cache.seat_rel_offsets[r];
                    if rel >= 0 && (rel as usize) < d_taken {
                        *dst = (d_start + rel as usize) as i16;
                    } else {
                        *dst = -1;
                    }
                }
            }
            if !ep.out_hidden_zone_anchor_pos.is_null() {
                let hz_anc_row = slice::from_raw_parts_mut(
                    ep.out_hidden_zone_anchor_pos.add(slot_idx * 3),
                    3,
                );
                for (z, dst) in hz_anc_row.iter_mut().enumerate() {
                    let rel = self.anchors_cache.hidden_zone_rel_offsets[z];
                    if rel >= 0 && (rel as usize) < d_taken {
                        *dst = (d_start + rel as usize) as i16;
                    } else {
                        *dst = -1;
                    }
                }
            }

            if !ep.out_choice_factors.is_null() {
                *ep.out_choice_factors.add(slot_idx) =
                    self.legal_cache.len().min(u16::MAX as usize) as u16;
            }

            let has_meta_act = !ep.out_action_macro_buckets.is_null()
                || !ep.out_action_declared_keys.is_null()
                || !ep.out_action_signatures.is_null();
            if has_meta_act {
                let mut macro_opt = (!ep.out_action_macro_buckets.is_null()).then(|| {
                    slice::from_raw_parts_mut(
                        ep.out_action_macro_buckets.add(slot_idx * act_cap),
                        act_cap,
                    )
                });
                let mut dkey_opt = (!ep.out_action_declared_keys.is_null()).then(|| {
                    slice::from_raw_parts_mut(
                        ep.out_action_declared_keys.add(slot_idx * act_cap),
                        act_cap,
                    )
                });
                let mut sig_opt = (!ep.out_action_signatures.is_null()).then(|| {
                    slice::from_raw_parts_mut(
                        ep.out_action_signatures.add(slot_idx * act_cap),
                        act_cap,
                    )
                });

                for a_idx in 0..n_leg {
                    let real_idx = (self.selected_action_indices[a_idx] as usize)
                        .min(self.legal_cache.len() - 1);
                    let act = &self.legal_cache[real_idx];
                    if let Some(ref mut macro_row) = macro_opt {
                        macro_row[a_idx] = act.macro_bucket;
                    }
                    if let Some(ref mut dkey_row) = dkey_opt {
                        dkey_row[a_idx] = act.declared_key;
                    }
                    if let Some(ref mut sig_row) = sig_opt {
                        sig_row[a_idx] = action_signature(act);
                    }
                }

                let meta_key = (ep.out_action_macro_buckets as usize)
                    ^ (ep.out_action_declared_keys as usize).rotate_left(13)
                    ^ (ep.out_action_signatures as usize).rotate_left(27);
                let clear_end = self
                    .meta_watermarks
                    .update_and_clear_end(meta_key, n_leg, act_cap);
                if n_leg < clear_end {
                    if let Some(ref mut macro_row) = macro_opt {
                        macro_row[n_leg..clear_end].fill(0);
                    }
                    if let Some(ref mut dkey_row) = dkey_opt {
                        dkey_row[n_leg..clear_end].fill(0);
                    }
                    if let Some(ref mut sig_row) = sig_opt {
                        sig_row[n_leg..clear_end].fill(0);
                    }
                }
            }

            if !ep.out_infoset_keys.is_null() {
                *ep.out_infoset_keys.add(slot_idx) =
                    compute_infoset_key(&self.cur_rule, &self.state, actor);
            }
        }

        if want_leaf {
            let feat_row = slice::from_raw_parts_mut(
                ep.out_leaf_features.add(slot_idx * FAST_LEAF_FEATURE_DIM),
                FAST_LEAF_FEATURE_DIM,
            );
            encode_fast_leaf_features(&self.cur_rule, &self.state, actor, feat_row);
        }
    }
}

fn build_normalized_cdf(weights: &[f32]) -> Result<Vec<f32>, String> {
    if weights.is_empty() {
        return Err("rule pool cannot be empty".into());
    }
    let mut sum = 0.0f64;
    let mut last_pos = None;
    for (i, &w) in weights.iter().enumerate() {
        if !w.is_finite() || w < 0.0 {
            return Err(format!("invalid rule weight at index {}: {}", i, w));
        }
        if w > 0.0 {
            sum += w as f64;
            last_pos = Some(i);
        }
    }
    let Some(last_pos_idx) = last_pos else {
        return Err("sum of rule weights must be strictly positive".into());
    };
    if sum <= 0.0 || !sum.is_finite() {
        return Err("sum of rule weights must be finite and positive".into());
    }
    let mut cdf = Vec::with_capacity(weights.len());
    let mut acc = 0.0f64;
    for (i, &w) in weights.iter().enumerate() {
        if i >= last_pos_idx {
            cdf.push(1.0f32);
        } else {
            if w > 0.0 {
                acc += (w as f64) / sum;
            }
            cdf.push((acc as f32).clamp(0.0, 1.0));
        }
    }
    Ok(cdf)
}

#[inline]
fn sample_rule_cdf_unit(weights: &[f32], cdf: &[f32], u01: f32) -> u16 {
    let n = cdf.len();
    if n <= 1 {
        return 0;
    }
    let u = u01.clamp(0.0, f32::from_bits(0x3F7F_FFFF));
    let mut idx = cdf.partition_point(|&c| c <= u).min(n - 1);
    if weights[idx] <= 0.0 {
        while idx + 1 < n && weights[idx] <= 0.0 {
            idx += 1;
        }
        if weights[idx] <= 0.0 {
            for k in (0..n).rev() {
                if weights[k] > 0.0 {
                    idx = k;
                    break;
                }
            }
        }
    }
    idx as u16
}

#[inline]
fn sample_rule_cdf(weights: &[f32], cdf: &[f32], rng_word: u64) -> u16 {
    let u = ((rng_word >> 40) as f32) * (1.0f32 / ((1u32 << 24) as f32));
    sample_rule_cdf_unit(weights, cdf, u)
}

/// Parallel multi-episode vectorized environment supporting both homogeneous single-rule batches
/// (`rule_pool.len() == 1`) and heterogeneous multi-rule + hot-swappable Fuzzer batches in a
/// unified zero-allocation engine writing directly into contiguous tensor slices.
pub struct BatchEnv {
    rule_pool: Vec<Arc<CompiledRule>>,
    rule_weights: Vec<f32>,
    rule_cdf: Vec<f32>,
    slots: Vec<EnvSlot>,
    base_seed: AtomicU64,
    max_seq_len: usize,
    max_actions: usize,
    permute_symmetry: bool,
    resample_rule_on_reset: bool,
}

/// Type alias exposing heterogeneous multi-rule capability through the shared zero-copy `BatchEnv`.
pub type MultiRuleBatchEnv = BatchEnv;

impl BatchEnv {
    pub fn new(
        rule: Arc<CompiledRule>,
        batch_size: usize,
        base_seed: u64,
        max_seq_len: usize,
        max_actions: usize,
        permute_symmetry: bool,
    ) -> Self {
        let b = batch_size.max(1);
        let seq_cap = max_seq_len.max(64);
        let act_cap = max_actions.max(2);
        let prealloc_seats = rule.spec.num_seats as usize;
        let prealloc_steps = rule.spec.max_steps_guard as usize;
        let slots: Vec<EnvSlot> = (0..b)
            .into_par_iter()
            .map(|i| {
                let seed = mix_seed(base_seed, i as u64, 0);
                EnvSlot::new_seeded(
                    0,
                    Arc::clone(&rule),
                    seed,
                    act_cap,
                    permute_symmetry,
                    prealloc_seats,
                    prealloc_steps,
                )
            })
            .collect();
        Self {
            rule_pool: vec![rule],
            rule_weights: vec![1.0],
            rule_cdf: vec![1.0],
            slots,
            base_seed: AtomicU64::new(base_seed),
            max_seq_len: seq_cap,
            max_actions: act_cap,
            permute_symmetry,
            resample_rule_on_reset: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_multi(
        rules: Vec<Arc<CompiledRule>>,
        weights: Vec<f32>,
        batch_size: usize,
        base_seed: u64,
        max_seq_len: usize,
        max_actions: usize,
        permute_symmetry: bool,
        resample_rule_on_reset: bool,
    ) -> Result<Self, String> {
        if rules.is_empty() || rules.len() != weights.len() {
            return Err("rules and weights must be non-empty and have identical lengths".into());
        }
        if rules.len() > (u16::MAX as usize) {
            return Err("rule pool exceeds u16::MAX capacity".into());
        }
        if batch_size == 0 {
            return Err("batch_size must be >= 1".into());
        }
        let rule_cdf = build_normalized_cdf(&weights)?;
        let b = batch_size;
        let seq_cap = max_seq_len.max(64);
        let act_cap = max_actions.max(2);
        let max_pool_seats = rules
            .iter()
            .map(|r| r.spec.num_seats as usize)
            .max()
            .unwrap_or(4);
        let max_pool_steps = rules
            .iter()
            .map(|r| r.spec.max_steps_guard as usize)
            .max()
            .unwrap_or(512);

        let jitter_word = mix_seed(base_seed ^ 0x5255_4C45_494E_4954, 0, 0);
        let jitter = ((jitter_word >> 40) as f64) / ((1u64 << 24) as f64);

        let slots: Vec<EnvSlot> = (0..b)
            .into_par_iter()
            .map(|i| {
                let r_idx = if rules.len() == 1 {
                    0u16
                } else {
                    let strat_u = (((i as f64) + jitter) / (b as f64)).fract() as f32;
                    sample_rule_cdf_unit(&weights, &rule_cdf, strat_u)
                };
                let seed = mix_seed(base_seed, i as u64, 0);
                EnvSlot::new_seeded(
                    r_idx,
                    Arc::clone(&rules[r_idx as usize]),
                    seed,
                    act_cap,
                    permute_symmetry,
                    max_pool_seats,
                    max_pool_steps,
                )
            })
            .collect();

        Ok(Self {
            rule_pool: rules,
            rule_weights: weights,
            rule_cdf,
            slots,
            base_seed: AtomicU64::new(base_seed),
            max_seq_len: seq_cap,
            max_actions: act_cap,
            permute_symmetry,
            resample_rule_on_reset,
        })
    }

    #[inline]
    pub fn batch_size(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn num_rules(&self) -> usize {
        self.rule_pool.len()
    }

    #[inline]
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    #[inline]
    pub fn max_actions(&self) -> usize {
        self.max_actions
    }

    /// Updates `max_seq_len` and `max_actions` buffer dimensions and refreshes stratified legal actions.
    pub fn configure_caps(&mut self, max_seq_len: usize, max_actions: usize) {
        self.max_seq_len = max_seq_len.max(64);
        self.max_actions = max_actions.max(2);
        let act_cap = self.max_actions;
        self.slots.par_iter_mut().for_each(|slot| {
            if slot.selected_action_indices.capacity() < act_cap {
                slot.selected_action_indices
                    .reserve(act_cap - slot.selected_action_indices.len());
            }
            slot.refresh_legal_actions(act_cap);
            slot.obs_watermarks.reset();
            slot.act_watermarks.reset();
            slot.meta_watermarks.reset();
            slot.last_decision_valid = false;
        });
    }

    /// Hot-swaps an existing rule slot (`pool_idx < num_rules`) or appends a new rule
    /// (`pool_idx == num_rules`) and re-normalizes `rule_cdf` without interrupting in-flight episodes.
    pub fn upsert_rule(
        &mut self,
        pool_idx: usize,
        rule: Arc<CompiledRule>,
        weight: f32,
    ) -> Result<(), String> {
        if pool_idx > self.rule_pool.len() || pool_idx >= (u16::MAX as usize) {
            return Err(format!(
                "pool_idx {} out of bounds (pool len = {})",
                pool_idx,
                self.rule_pool.len()
            ));
        }
        if !weight.is_finite() || weight < 0.0 {
            return Err(format!("invalid rule weight {}", weight));
        }
        let mut next_weights = self.rule_weights.clone();
        if pool_idx == next_weights.len() {
            next_weights.push(weight);
        } else {
            next_weights[pool_idx] = weight;
        }
        let next_cdf = build_normalized_cdf(&next_weights)?;

        let new_seats = rule.spec.num_seats as usize;
        let new_steps = rule.spec.max_steps_guard as usize;
        if pool_idx == self.rule_pool.len() {
            self.rule_pool.push(rule);
        } else {
            self.rule_pool[pool_idx] = rule;
        }
        self.rule_weights = next_weights;
        self.rule_cdf = next_cdf;

        for slot in &mut self.slots {
            slot.ensure_rule_capacities(new_seats, new_steps);
        }
        Ok(())
    }

    /// Writes each slot's currently active `rule_idx` (`[B]`) and `num_seats` (`[B]`).
    pub fn rule_info_into(
        &self,
        mut out_rule_indices: Option<&mut [u16]>,
        mut out_rule_num_seats: Option<&mut [u8]>,
    ) {
        let b = self.slots.len();
        if let Some(ref mut idx_slice) = out_rule_indices {
            assert!(idx_slice.len() >= b);
            for (dst, slot) in idx_slice[..b].iter_mut().zip(self.slots.iter()) {
                *dst = slot.rule_idx;
            }
        }
        if let Some(ref mut seats_slice) = out_rule_num_seats {
            assert!(seats_slice.len() >= b);
            for (dst, slot) in seats_slice[..b].iter_mut().zip(self.slots.iter()) {
                *dst = slot.cur_rule.spec.num_seats;
            }
        }
    }

    pub fn reset(&mut self, base_seed: u64) {
        self.base_seed.store(base_seed, Ordering::Relaxed);
        let act_cap = self.max_actions;
        let permute = self.permute_symmetry;
        let resample = self.resample_rule_on_reset;
        let rule_pool = &self.rule_pool;
        let rule_weights = &self.rule_weights;
        let rule_cdf = &self.rule_cdf;
        let b = self.slots.len();
        let jitter_word = mix_seed(base_seed ^ 0x5255_4C45_494E_4954, 0, 0);
        let jitter = ((jitter_word >> 40) as f64) / ((1u64 << 24) as f64);

        self.slots.par_iter_mut().enumerate().for_each(|(i, slot)| {
            let r_idx = if rule_pool.len() == 1 {
                0u16
            } else if resample {
                let strat_u = (((i as f64) + jitter) / (b as f64)).fract() as f32;
                sample_rule_cdf_unit(rule_weights, rule_cdf, strat_u)
            } else {
                (slot.rule_idx as usize).min(rule_pool.len() - 1) as u16
            };
            let seed = mix_seed(base_seed, i as u64, 0);
            slot.reset_with_rule(
                r_idx,
                Arc::clone(&rule_pool[r_idx as usize]),
                seed,
                act_cap,
                permute,
            );
            slot.episode_id = 0;
            slot.last_event_tokens.fill(0);
            slot.last_event_len = 0;
            slot.obs_watermarks.reset();
            slot.act_watermarks.reset();
            slot.meta_watermarks.reset();
        });
    }

    /// Writes each slot's currently active `episode_id` into `out_episode_ids [B]`.
    pub fn episode_ids_into(&self, out_episode_ids: &mut [u64]) {
        let b = self.slots.len();
        assert!(out_episode_ids.len() >= b);
        for (dst, slot) in out_episode_ids[..b].iter_mut().zip(self.slots.iter()) {
            *dst = slot.episode_id;
        }
    }

    /// Fused single-Rayon-barrier full observation, metadata, Sinkhorn belief, and Fast Leaf encoder.
    ///
    /// # Safety
    /// Every non-null pointer in `enc_ptrs` (whose corresponding `flags` bit is active) must point to
    /// valid writable memory for `batch_size` rows of the documented row stride.
    pub unsafe fn encode_all_raw(&mut self, enc_ptrs: &FusedEncodePtrs, flags: u32) {
        let seq_cap = self.max_seq_len;
        let act_cap = self.max_actions;
        let send_ep = SendEncodePtrs(*enc_ptrs);
        self.slots.par_iter_mut().enumerate().for_each(|(i, slot)| {
            let ep = send_ep;
            slot.encode_one_raw(i, seq_cap, act_cap, ep.0, flags);
        });
    }

    /// Fused single-Rayon-barrier step transition + immediate L1-hot next-state encoding.
    ///
    /// # Safety
    /// Every non-null pointer in `step_ptrs` and `enc_ptrs` (whose corresponding `flags` bit is active)
    /// must point to valid writable memory for `batch_size` rows of the documented row stride.
    pub unsafe fn step_and_encode_raw(
        &mut self,
        action_indices: &[u16],
        auto_reset: bool,
        step_ptrs: Option<&FusedStepPtrs>,
        enc_ptrs: Option<&FusedEncodePtrs>,
        flags: u32,
    ) {
        let b = self.slots.len();
        assert!(action_indices.len() >= b);
        let seq_cap = self.max_seq_len;
        let act_cap = self.max_actions;
        let base_seed = self.base_seed.load(Ordering::Relaxed);
        let permute = self.permute_symmetry;
        let resample = self.resample_rule_on_reset;
        let rule_pool = &self.rule_pool;
        let rule_weights = &self.rule_weights;
        let rule_cdf = &self.rule_cdf;
        let send_sp = step_ptrs.copied().map(SendStepPtrs);
        let send_ep = enc_ptrs.copied().map(SendEncodePtrs);

        self.slots.par_iter_mut().enumerate().for_each(|(i, slot)| {
            let sp = send_sp;
            let ep = send_ep;
            slot.step_one_raw(
                i,
                action_indices[i],
                auto_reset,
                base_seed,
                act_cap,
                permute,
                resample,
                rule_pool,
                rule_weights,
                rule_cdf,
                sp.map(|w| w.0),
            );
            if let Some(ep_inner) = ep {
                slot.encode_one_raw(i, seq_cap, act_cap, ep_inner.0, flags);
            }
        });
    }

    /// Encodes all `B` active decision states directly into caller-provided contiguous buffers:
    /// - `out_obs_tokens`: `[B * max_seq_len]` (`u16` in `0..1024`, right-padded with `0`)
    /// - `out_obs_lens`: `[B]` (`u16` actual sequence length `<= max_seq_len`)
    /// - `out_action_tokens`: `[B * max_actions * ACTION_TOKEN_STRIDE]` (`u16` in `0..1024`, right-padded with `0`)
    /// - `out_action_token_lens`: `[B * max_actions]` (`u8` exact token length `<= 39` per selected action)
    /// - `out_legal_mask`: `[B * max_actions]` (`u8` `1` if valid action slot else `0`)
    /// - `out_num_legal`: `[B]` (`u16` selected legal action count `<= max_actions`)
    /// - `out_current_seat`: `[B]` (`u8` acting observer seat)
    #[allow(clippy::too_many_arguments)]
    pub fn encode_into(
        &mut self,
        out_obs_tokens: &mut [u16],
        out_obs_lens: &mut [u16],
        out_action_tokens: &mut [u16],
        out_action_token_lens: &mut [u8],
        out_legal_mask: &mut [u8],
        out_num_legal: &mut [u16],
        out_current_seat: &mut [u8],
    ) {
        let b = self.slots.len();
        let seq_cap = self.max_seq_len;
        let act_cap = self.max_actions;
        let act_row_elems = act_cap * ACTION_TOKEN_STRIDE;
        assert!(out_obs_tokens.len() >= b * seq_cap);
        assert!(out_obs_lens.len() >= b);
        assert!(out_action_tokens.len() >= b * act_row_elems);
        assert!(out_action_token_lens.len() >= b * act_cap);
        assert!(out_legal_mask.len() >= b * act_cap);
        assert!(out_num_legal.len() >= b);
        assert!(out_current_seat.len() >= b);

        let ptrs = FusedEncodePtrs {
            out_obs_tokens: out_obs_tokens.as_mut_ptr(),
            out_obs_lens: out_obs_lens.as_mut_ptr(),
            out_action_tokens: out_action_tokens.as_mut_ptr(),
            out_action_token_lens: out_action_token_lens.as_mut_ptr(),
            out_legal_mask: out_legal_mask.as_mut_ptr(),
            out_num_legal: out_num_legal.as_mut_ptr(),
            out_current_seat: out_current_seat.as_mut_ptr(),
            ..FusedEncodePtrs::default()
        };
        // SAFETY: All slice lengths were bounds-checked against `b`, `seq_cap`, and `act_cap` above.
        unsafe {
            self.encode_all_raw(&ptrs, 0);
        }
    }

    /// Exports Transformer NTP segment lengths & exact `[history_ntp_starts..history_ntp_ends]` intervals,
    /// `torch.gather` anchor sequence indices, Stage-1/2 hierarchical action descriptors, and external
    /// search `InfoSetKey` / `ActionSignature` metadata across all `B` slots in parallel.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_metadata_into(
        &mut self,
        out_prefix_lens: &mut [u16],
        out_history_lens: &mut [u16],
        out_decision_lens: &mut [u16],
        out_history_ntp_starts: &mut [u16],
        out_history_ntp_ends: &mut [u16],
        out_seat_anchor_pos: &mut [i16],
        out_hidden_zone_anchor_pos: &mut [i16],
        out_action_macro_buckets: &mut [u8],
        out_action_declared_keys: &mut [i16],
        out_action_signatures: &mut [u64],
        out_infoset_keys: &mut [u64],
        out_choice_factors: &mut [u16],
    ) {
        let b = self.slots.len();
        let act_cap = self.max_actions;
        assert!(out_prefix_lens.len() >= b);
        assert!(out_history_lens.len() >= b);
        assert!(out_decision_lens.len() >= b);
        assert!(out_history_ntp_starts.len() >= b);
        assert!(out_history_ntp_ends.len() >= b);
        assert!(out_seat_anchor_pos.len() >= b * MAX_SEATS);
        assert!(out_hidden_zone_anchor_pos.len() >= b * 3);
        assert!(out_action_macro_buckets.len() >= b * act_cap);
        assert!(out_action_declared_keys.len() >= b * act_cap);
        assert!(out_action_signatures.len() >= b * act_cap);
        assert!(out_infoset_keys.len() >= b);
        assert!(out_choice_factors.len() >= b);

        let ptrs = FusedEncodePtrs {
            out_prefix_lens: out_prefix_lens.as_mut_ptr(),
            out_history_lens: out_history_lens.as_mut_ptr(),
            out_decision_lens: out_decision_lens.as_mut_ptr(),
            out_history_ntp_starts: out_history_ntp_starts.as_mut_ptr(),
            out_history_ntp_ends: out_history_ntp_ends.as_mut_ptr(),
            out_seat_anchor_pos: out_seat_anchor_pos.as_mut_ptr(),
            out_hidden_zone_anchor_pos: out_hidden_zone_anchor_pos.as_mut_ptr(),
            out_action_macro_buckets: out_action_macro_buckets.as_mut_ptr(),
            out_action_declared_keys: out_action_declared_keys.as_mut_ptr(),
            out_action_signatures: out_action_signatures.as_mut_ptr(),
            out_infoset_keys: out_infoset_keys.as_mut_ptr(),
            out_choice_factors: out_choice_factors.as_mut_ptr(),
            ..FusedEncodePtrs::default()
        };
        // SAFETY: All slice lengths were bounds-checked against `b` and `act_cap` above.
        unsafe {
            self.encode_all_raw(&ptrs, FUSED_FLAG_META);
        }
    }

    /// Exports omniscient ground-truth hidden card distributions in permuted anonymous card-token
    /// space (`0..128`) for `Pointer Belief Head` Sinkhorn supervision (`L_Belief`).
    pub fn encode_belief_targets_into(
        &self,
        out_belief_targets: &mut [u8],
        out_hidden_capacities: &mut [u16],
        out_unseen_counts: &mut [u8],
    ) {
        let b = self.slots.len();
        let mat_stride = BELIEF_NUM_CONTAINERS * MAX_TYPES;
        assert!(out_belief_targets.len() >= b * mat_stride);
        assert!(out_hidden_capacities.len() >= b * BELIEF_NUM_CONTAINERS);
        assert!(out_unseen_counts.len() >= b * MAX_TYPES);

        self.slots
            .par_iter()
            .zip(out_belief_targets[..b * mat_stride].par_chunks_mut(mat_stride))
            .zip(
                out_hidden_capacities[..b * BELIEF_NUM_CONTAINERS]
                    .par_chunks_mut(BELIEF_NUM_CONTAINERS),
            )
            .zip(out_unseen_counts[..b * MAX_TYPES].par_chunks_mut(MAX_TYPES))
            .for_each(|(((slot, mat_row), cap_row), uns_row)| {
                encode_belief_ground_truth(
                    &slot.cur_rule,
                    &slot.state,
                    slot.state.current_seat,
                    &slot.perm,
                    mat_row,
                    cap_row,
                    uns_row,
                );
            });
    }

    /// Exports observer-projected 64-dim normalized `f32` state delta features across all `B` slots
    /// relative to an explicit `root_st` (`None` = episode initial baseline), locking all slots to
    /// `observer_seat` when `observer_seat >= 0` or each slot's own `current_seat` when `< 0`.
    pub fn extract_leaf_deltas_into(
        &self,
        observer_seat: i8,
        root_st: Option<&VmState>,
        out_leaf_deltas: &mut [f32],
    ) {
        let b = self.slots.len();
        assert!(out_leaf_deltas.len() >= b * FAST_LEAF_FEATURE_DIM);
        self.slots
            .par_iter()
            .zip(
                out_leaf_deltas[..b * FAST_LEAF_FEATURE_DIM]
                    .par_chunks_mut(FAST_LEAF_FEATURE_DIM),
            )
            .for_each(|(slot, feat_row)| {
                let n_seats = slot.cur_rule.spec.num_seats.max(1);
                let obs = if observer_seat >= 0 {
                    (observer_seat as u8).min(n_seats - 1)
                } else {
                    slot.state.current_seat.min(n_seats - 1)
                };
                encode_fast_leaf_features_delta(&slot.cur_rule, &slot.state, root_st, obs, feat_row);
            });
    }

    /// Exports observer-projected 64-dim normalized `f32` state delta features across all `B` slots
    /// for `< 0.5M` `Fast Leaf Head` distillation & rapid leaf evaluation.
    pub fn encode_leaf_features_into(&self, out_leaf_features: &mut [f32]) {
        let b = self.slots.len();
        assert!(out_leaf_features.len() >= b * FAST_LEAF_FEATURE_DIM);
        self.slots
            .par_iter()
            .zip(
                out_leaf_features[..b * FAST_LEAF_FEATURE_DIM]
                    .par_chunks_mut(FAST_LEAF_FEATURE_DIM),
            )
            .for_each(|(slot, feat_row)| {
                encode_fast_leaf_features(
                    &slot.cur_rule,
                    &slot.state,
                    slot.state.current_seat,
                    feat_row,
                );
            });
    }

    /// Serializes `slot_idx`'s hot `VmState` into a conservation-checked `UGST` binary snapshot.
    pub fn save_slot_bytes(&self, slot_idx: usize) -> Vec<u8> {
        let slot = &self.slots[slot_idx.min(self.slots.len() - 1)];
        encode_state_bytes(&slot.cur_rule, &slot.state)
    }

    /// Restores `slot_idx`'s hot `VmState` from a `UGST` binary snapshot, clearing history & per-seat
    /// caches and refreshing `legal_cache`.
    pub fn load_slot_bytes(&mut self, slot_idx: usize, bytes: &[u8]) -> Result<(), String> {
        let idx = slot_idx.min(self.slots.len() - 1);
        let act_cap = self.max_actions;
        let permute = self.permute_symmetry;
        let base_seed = self.base_seed.load(Ordering::Relaxed);
        let slot = &mut self.slots[idx];

        let decoded = match decode_state_bytes(&slot.cur_rule, bytes) {
            Ok(st) => Ok((slot.rule_idx, Arc::clone(&slot.cur_rule), st)),
            Err(first_err) => {
                let mut matched = None;
                for (r_i, cand_rule) in self.rule_pool.iter().enumerate() {
                    if let Ok(st) = decode_state_bytes(cand_rule, bytes) {
                        matched = Some((r_i as u16, Arc::clone(cand_rule), st));
                        break;
                    }
                }
                matched.ok_or(first_err)
            }
        }?;

        let (new_r_idx, new_rule, restored) = decoded;
        let rule_changed = !Arc::ptr_eq(&slot.cur_rule, &new_rule);
        slot.rule_idx = new_r_idx;
        slot.cur_rule = new_rule;
        slot.state = restored;
        if rule_changed {
            let seed = mix_seed(base_seed, idx as u64, slot.episode_id);
            slot.perm = SymmetryPermuter::from_seed(&slot.cur_rule, seed, permute);
            slot.shared_static_prefix = None;
            encode_static_prefix_into(&slot.cur_rule, &slot.perm, &mut slot.static_prefix);
        }
        if !slot.shared_history.is_empty() {
            slot.shared_history = empty_shared_history();
        }
        slot.local_history.clear();
        slot.clear_history_caches();
        slot.prev_actor = slot.state.current_seat;
        slot.terminal_emitted = slot.state.is_terminal();
        slot.last_event_tokens.fill(0);
        slot.last_event_len = 0;
        slot.refresh_legal_actions(act_cap);
        slot.last_decision_valid = false;
        Ok(())
    }

    /// Steps all `B` episodes in parallel using `action_indices[0..B]` (mapped through each slot's
    /// stratified `selected_action_indices`), emitting lossless trajectory boundaries, terminal
    /// winning-move `last_event_tokens`, idempotent payoffs, and 51-bucket Two-Hot value targets.
    #[allow(clippy::too_many_arguments)]
    pub fn step_into(
        &mut self,
        action_indices: &[u16],
        auto_reset: bool,
        out_rewards: &mut [f32],
        out_dones: &mut [u8],
        out_winning_group: &mut [i8],
        out_episode_ids: &mut [u64],
        out_prev_actors: &mut [u8],
        out_terminal_flags: &mut [u8],
        out_last_event_tokens: &mut [u16],
        out_last_event_lens: &mut [u8],
        out_value_bucket_lo: &mut [u8],
        out_value_bucket_hi: &mut [u8],
        out_value_bucket_hi_weight: &mut [f32],
        out_unit_stakes: &mut [f32],
    ) {
        let b = self.slots.len();
        assert!(action_indices.len() >= b);
        assert!(out_rewards.len() >= b * MAX_SEATS);
        assert!(out_dones.len() >= b);
        assert!(out_winning_group.len() >= b);
        assert!(out_episode_ids.len() >= b);
        assert!(out_prev_actors.len() >= b);
        assert!(out_terminal_flags.len() >= b);
        assert!(out_last_event_tokens.len() >= b * ACTION_TOKEN_STRIDE);
        assert!(out_last_event_lens.len() >= b);
        assert!(out_value_bucket_lo.len() >= b * MAX_SEATS);
        assert!(out_value_bucket_hi.len() >= b * MAX_SEATS);
        assert!(out_value_bucket_hi_weight.len() >= b * MAX_SEATS);
        assert!(out_unit_stakes.len() >= b);

        let sp = FusedStepPtrs {
            out_rewards: out_rewards.as_mut_ptr(),
            out_dones: out_dones.as_mut_ptr(),
            out_winning_group: out_winning_group.as_mut_ptr(),
            out_episode_ids: out_episode_ids.as_mut_ptr(),
            out_prev_actors: out_prev_actors.as_mut_ptr(),
            out_terminal_flags: out_terminal_flags.as_mut_ptr(),
            out_last_event_tokens: out_last_event_tokens.as_mut_ptr(),
            out_last_event_lens: out_last_event_lens.as_mut_ptr(),
            out_value_bucket_lo: out_value_bucket_lo.as_mut_ptr(),
            out_value_bucket_hi: out_value_bucket_hi.as_mut_ptr(),
            out_value_bucket_hi_weight: out_value_bucket_hi_weight.as_mut_ptr(),
            out_unit_stakes: out_unit_stakes.as_mut_ptr(),
        };
        // SAFETY: All slice lengths were bounds-checked against `b` above.
        unsafe {
            self.step_and_encode_raw(action_indices, auto_reset, Some(&sp), None, 0);
        }
    }

    /// Forks `num_particles` parallel determinized worlds from `src_slot` for external search.
    /// When `observer_seat >= 0`, resamples all hidden cards, hidden partitions, and hidden registers
    /// consistently with `observer_seat`'s information set; when `observer_seat < 0`, clones
    /// exact state with independent per-particle `rng_state` streams.
    pub fn clone_determinize(
        &self,
        src_slot: usize,
        num_particles: usize,
        observer_seat: i8,
        base_seed: u64,
    ) -> Self {
        let p = num_particles.max(1);
        let src = &self.slots[src_slot.min(self.slots.len() - 1)];
        let rule = &src.cur_rule;
        let act_cap = self.max_actions;
        let n_seats = rule.spec.num_seats;
        let shared_hist = src.freeze_shared_history();
        let shared_pref = src.freeze_shared_static_prefix();
        let slots: Vec<EnvSlot> = (0..p)
            .into_par_iter()
            .map(|k| {
                let p_seed = mix_seed(base_seed, k as u64, src.state.rng_state);
                let st = if observer_seat >= 0 && (observer_seat as u8) < n_seats {
                    let mut prng = FastRng::from_seed(p_seed);
                    resample_hidden_for_observer(rule, &src.state, observer_seat as u8, &mut prng)
                } else {
                    let mut c = src.state;
                    c.rng_state = p_seed | 1;
                    c
                };
                let mut legal_cache = Vec::with_capacity(256);
                let mut selected_action_indices = Vec::with_capacity(act_cap.min(256));
                if !st.is_terminal() {
                    legal_actions(rule, &st, &mut legal_cache);
                    let sseed = EnvSlot::action_sample_seed(&st, legal_cache.len());
                    select_stratified_legal_actions(
                        &legal_cache,
                        act_cap,
                        sseed,
                        &mut selected_action_indices,
                    );
                }
                let mut seat_hist_caches = Vec::with_capacity(MAX_SEATS);
                for _ in 0..MAX_SEATS {
                    seat_hist_caches.push(SeatHistoryCache::with_prealloc(0, 0, st.redeal_count));
                }
                EnvSlot {
                    rule_idx: 0,
                    cur_rule: Arc::clone(rule),
                    state: st,
                    shared_history: Arc::clone(&shared_hist),
                    local_history: Vec::new(),
                    legal_cache,
                    selected_action_indices,
                    perm: src.perm,
                    shared_static_prefix: Some(Arc::clone(&shared_pref)),
                    static_prefix: Vec::new(),
                    decision_buf: Vec::with_capacity(512),
                    anchors_cache: DecisionFrameAnchors::default(),
                    seat_hist_caches,
                    prev_obs_len: 0,
                    prev_n_leg: 0,
                    obs_watermarks: RowWatermarkRing::default(),
                    act_watermarks: RowWatermarkRing::default(),
                    meta_watermarks: RowWatermarkRing::default(),
                    last_prefix_len: 0,
                    last_history_len: 0,
                    last_decision_len: 0,
                    last_decision_start: 0,
                    last_history_ntp_start: 0,
                    last_history_ntp_end: 0,
                    last_decision_valid: false,
                    episode_id: src.episode_id,
                    prev_actor: src.prev_actor,
                    terminal_emitted: st.is_terminal(),
                    last_event_tokens: [0u16; ACTION_TOKEN_STRIDE],
                    last_event_len: 0,
                }
            })
            .collect();
        Self {
            rule_pool: vec![Arc::clone(rule)],
            rule_weights: vec![1.0],
            rule_cdf: vec![1.0],
            slots,
            base_seed: AtomicU64::new(base_seed),
            max_seq_len: self.max_seq_len,
            max_actions: self.max_actions,
            permute_symmetry: self.permute_symmetry,
            resample_rule_on_reset: false,
        }
    }

    /// Runs parallel native C-speed random rollouts across all `B` slots up to `max_steps`
    /// (`0` = `rule.spec.max_steps_guard`), writing `out_rewards [B * MAX_SEATS]`,
    /// `out_steps [B]`, and `out_winning_group [B]` with zero heap allocations via `step_fast`.
    pub fn rollout_into(
        &mut self,
        max_steps: u32,
        base_seed: u64,
        out_rewards: &mut [f32],
        out_steps: &mut [u32],
        out_winning_group: &mut [i8],
    ) {
        let b = self.slots.len();
        assert!(out_rewards.len() >= b * MAX_SEATS);
        assert!(out_steps.len() >= b);
        assert!(out_winning_group.len() >= b);

        let act_cap = self.max_actions;

        self.slots
            .par_iter_mut()
            .enumerate()
            .zip(out_rewards[..b * MAX_SEATS].par_chunks_mut(MAX_SEATS))
            .zip(out_steps[..b].par_iter_mut())
            .zip(out_winning_group[..b].par_iter_mut())
            .for_each(|((((i, slot), rew_row), steps_out), wg_out)| {
                let cap_steps = if max_steps == 0 {
                    slot.cur_rule.spec.max_steps_guard as u32
                } else {
                    max_steps
                };
                let mut rng =
                    FastRng::from_seed(mix_seed(base_seed, i as u64, slot.state.rng_state));
                let mut taken = 0u32;
                while !slot.state.is_terminal() && taken < cap_steps {
                    slot.legal_cache.clear();
                    legal_actions(&slot.cur_rule, &slot.state, &mut slot.legal_cache);
                    if slot.legal_cache.is_empty() {
                        break;
                    }
                    let pick = rng.next_bounded(slot.legal_cache.len());
                    let act = slot.legal_cache[pick];
                    let _ = step_fast(&slot.cur_rule, &mut slot.state, act, None);
                    taken += 1;
                }
                slot.refresh_legal_actions(act_cap);
                slot.terminal_emitted = slot.state.is_terminal();
                slot.last_decision_valid = false;
                rew_row.fill(0.0);
                for (s, dst) in rew_row
                    .iter_mut()
                    .enumerate()
                    .take(slot.state.num_seats as usize)
                {
                    *dst = slot.state.money.net_delta[s] as f32;
                }
                *steps_out = taken;
                *wg_out = slot.state.winning_group;
            });
    }
}

#[inline]
fn mix_seed(base: u64, slot_idx: u64, ep_idx: u64) -> u64 {
    let mut z = base
        .wrapping_add(slot_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(ep_idx.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

unsafe fn write_err_buf(err: &str, err_buf: *mut u8, err_cap: usize) {
    if err_buf.is_null() || err_cap == 0 {
        return;
    }
    let bytes = err.as_bytes();
    let n = bytes.len().min(err_cap.saturating_sub(1));
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), err_buf, n);
    *err_buf.add(n) = 0;
}

pub struct RuleHandle {
    pub inner: Arc<CompiledRule>,
}

#[no_mangle]
pub unsafe extern "C" fn unigame_rule_compile_file(
    path_ptr: *const u8,
    path_len: usize,
    err_buf: *mut u8,
    err_cap: usize,
) -> *mut RuleHandle {
    if path_ptr.is_null() {
        write_err_buf("null path_ptr", err_buf, err_cap);
        return std::ptr::null_mut();
    }
    let Ok(path_str) = std::str::from_utf8(slice::from_raw_parts(path_ptr, path_len)) else {
        write_err_buf("invalid UTF-8 path", err_buf, err_cap);
        return std::ptr::null_mut();
    };
    match compile_ts_file(Path::new(path_str)) {
        Ok(rule) => Box::into_raw(Box::new(RuleHandle {
            inner: Arc::new(rule),
        })),
        Err(e) => {
            write_err_buf(&e, err_buf, err_cap);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn unigame_rule_compile_source(
    src_ptr: *const u8,
    src_len: usize,
    name_ptr: *const u8,
    name_len: usize,
    err_buf: *mut u8,
    err_cap: usize,
) -> *mut RuleHandle {
    if src_ptr.is_null() || name_ptr.is_null() {
        write_err_buf("null src_ptr or name_ptr", err_buf, err_cap);
        return std::ptr::null_mut();
    }
    let (Ok(src), Ok(name)) = (
        std::str::from_utf8(slice::from_raw_parts(src_ptr, src_len)),
        std::str::from_utf8(slice::from_raw_parts(name_ptr, name_len)),
    ) else {
        write_err_buf("invalid UTF-8 source or virtual_name", err_buf, err_cap);
        return std::ptr::null_mut();
    };
    match compile_rule_source(src, name) {
        Ok(rule) => Box::into_raw(Box::new(RuleHandle {
            inner: Arc::new(rule),
        })),
        Err(e) => {
            write_err_buf(&e, err_buf, err_cap);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn unigame_rule_load_bytes(
    bytes_ptr: *const u8,
    bytes_len: usize,
    name_ptr: *const u8,
    name_len: usize,
    err_buf: *mut u8,
    err_cap: usize,
) -> *mut RuleHandle {
    if bytes_ptr.is_null() {
        write_err_buf("null bytes_ptr", err_buf, err_cap);
        return std::ptr::null_mut();
    }
    let raw = slice::from_raw_parts(bytes_ptr, bytes_len);
    let name = if name_ptr.is_null() || name_len == 0 {
        "inline.ugbc"
    } else {
        std::str::from_utf8(slice::from_raw_parts(name_ptr, name_len)).unwrap_or("inline.ugbc")
    };
    match compile_rule_bytes(raw, name) {
        Ok(rule) => Box::into_raw(Box::new(RuleHandle {
            inner: Arc::new(rule),
        })),
        Err(e) => {
            write_err_buf(&e, err_buf, err_cap);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn unigame_rule_to_ugbc(
    rule_ptr: *const RuleHandle,
    strip_debug: bool,
    out_buf: *mut u8,
    out_cap: usize,
    err_buf: *mut u8,
    err_cap: usize,
) -> usize {
    if rule_ptr.is_null() {
        write_err_buf("null rule_ptr", err_buf, err_cap);
        return 0;
    }
    let handle = &*rule_ptr;
    match encode_ugbc_bytes(&handle.inner, strip_debug) {
        Ok(bytes) => {
            if !out_buf.is_null() && out_cap >= bytes.len() {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
            }
            bytes.len()
        }
        Err(e) => {
            write_err_buf(&e, err_buf, err_cap);
            0
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn unigame_rule_num_seats(rule_ptr: *const RuleHandle) -> u8 {
    if rule_ptr.is_null() {
        0
    } else {
        let handle = &*rule_ptr;
        handle.inner.spec.num_seats
    }
}

#[no_mangle]
pub unsafe extern "C" fn unigame_rule_num_types(rule_ptr: *const RuleHandle) -> u16 {
    if rule_ptr.is_null() {
        0
    } else {
        let handle = &*rule_ptr;
        handle.inner.num_types as u16
    }
}

#[no_mangle]
pub unsafe extern "C" fn unigame_rule_total_cards(rule_ptr: *const RuleHandle) -> u16 {
    if rule_ptr.is_null() {
        0
    } else {
        let handle = &*rule_ptr;
        handle.inner.total_cards
    }
}

#[no_mangle]
pub unsafe extern "C" fn unigame_rule_checksum64(rule_ptr: *const RuleHandle) -> u64 {
    if rule_ptr.is_null() {
        0
    } else {
        let handle = &*rule_ptr;
        handle.inner.checksum64
    }
}

/// Runs static bytecode verification plus `probe_episodes` micro-sandbox admission probing
/// (`legal_actions.len() <= max_actions_cap`, zero non-yielding infinite loops, step-by-step
/// card conservation, and `MoneyLedger` zero-sum solvency).
/// Returns `0` when safe, `-1` on null `rule_ptr`, or `1` when rejected.
#[no_mangle]
pub unsafe extern "C" fn unigame_rule_verify_fuzz_safe(
    rule_ptr: *const RuleHandle,
    probe_episodes: u32,
    max_actions_cap: usize,
) -> i32 {
    if rule_ptr.is_null() {
        return -1;
    }
    let handle = &*rule_ptr;
    match crate::bytecode::verify_fuzzer_rule_admission(
        &handle.inner,
        probe_episodes,
        max_actions_cap,
    ) {
        Ok(()) => 0,
        Err(_) => 1,
    }
}

#[no_mangle]
pub unsafe extern "C" fn unigame_rule_probe(rule_ptr: *const RuleHandle, out_probe_16: *mut f32) {
    if rule_ptr.is_null() || out_probe_16.is_null() {
        return;
    }
    let handle = &*rule_ptr;
    std::ptr::copy_nonoverlapping(handle.inner.rule_probe.as_ptr(), out_probe_16, 16);
}

#[no_mangle]
pub unsafe extern "C" fn unigame_rule_free(rule_ptr: *mut RuleHandle) {
    if !rule_ptr.is_null() {
        drop(Box::from_raw(rule_ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_create(
    rule_ptr: *const RuleHandle,
    batch_size: usize,
    base_seed: u64,
    max_seq_len: usize,
    max_actions: usize,
    permute_symmetry: bool,
) -> *mut BatchEnv {
    if rule_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let env = BatchEnv::new(
        Arc::clone(&(*rule_ptr).inner),
        batch_size,
        base_seed,
        max_seq_len,
        max_actions,
        permute_symmetry,
    );
    Box::into_raw(Box::new(env))
}

/// Creates a heterogeneous multi-rule `BatchEnv` across `num_rules` compiled rules weighted by
/// `weights_ptr`. Strictly validates `num_rules == 0`, null pointers, `batch_size == 0`, negative /
/// NaN / non-positive weight sum, returning null on any invalid input without panicking.
#[no_mangle]
pub unsafe extern "C" fn unigame_multibatch_create(
    rules_ptr: *const *const RuleHandle,
    weights_ptr: *const f32,
    num_rules: u32,
    batch_size: u32,
    seed: u64,
    permute_symmetry: u8,
    resample_rule_on_reset: u8,
) -> *mut BatchEnv {
    if rules_ptr.is_null()
        || weights_ptr.is_null()
        || num_rules == 0
        || num_rules > (u16::MAX as u32)
        || batch_size == 0
    {
        return std::ptr::null_mut();
    }
    let n = num_rules as usize;
    let raw_rules = slice::from_raw_parts(rules_ptr, n);
    let raw_weights = slice::from_raw_parts(weights_ptr, n);

    let mut rules = Vec::with_capacity(n);
    for &rp in raw_rules {
        if rp.is_null() {
            return std::ptr::null_mut();
        }
        rules.push(Arc::clone(&(*rp).inner));
    }
    let weights = raw_weights.to_vec();

    match BatchEnv::new_multi(
        rules,
        weights,
        batch_size as usize,
        seed,
        DEFAULT_MULTIBATCH_MAX_SEQ_LEN,
        DEFAULT_MULTIBATCH_MAX_ACTIONS,
        permute_symmetry != 0,
        resample_rule_on_reset != 0,
    ) {
        Ok(env) => Box::into_raw(Box::new(env)),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Configures `max_seq_len` and `max_actions` dimensions on an existing `BatchEnv` (e.g. created via
/// `unigame_multibatch_create`). Returns `0` on success or `-1` on invalid arguments.
#[no_mangle]
pub unsafe extern "C" fn unigame_batch_configure_caps(
    env_ptr: *mut BatchEnv,
    max_seq_len: usize,
    max_actions: usize,
) -> i32 {
    if env_ptr.is_null() || max_seq_len == 0 || max_actions == 0 {
        return -1;
    }
    (*env_ptr).configure_caps(max_seq_len, max_actions);
    0
}

/// Hot-swaps an existing rule slot (`pool_idx < num_rules`) or appends a new Fuzzer-generated rule
/// (`pool_idx == num_rules`) and re-normalizes sampling weights. Returns `0` on success or `-1` on
/// null pointers, out-of-bounds `pool_idx`, or invalid/zero-sum weights.
#[no_mangle]
pub unsafe extern "C" fn unigame_multibatch_upsert_rule(
    env_ptr: *mut BatchEnv,
    pool_idx: u32,
    rule_ptr: *const RuleHandle,
    weight: f32,
) -> i32 {
    if env_ptr.is_null() || rule_ptr.is_null() {
        return -1;
    }
    let env = &mut *env_ptr;
    let arc_rule = Arc::clone(&(*rule_ptr).inner);
    match env.upsert_rule(pool_idx as usize, arc_rule, weight) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

/// Writes each slot's currently active `rule_idx` (`[B]`) and `num_seats` (`[B]`).
/// Either output pointer may be null to skip it. Returns `0` on success or `-1` if `env_ptr` is null.
#[no_mangle]
pub unsafe extern "C" fn unigame_batch_get_rule_info(
    env_ptr: *const BatchEnv,
    out_rule_indices: *mut u16,
    out_rule_num_seats: *mut u8,
) -> i32 {
    if env_ptr.is_null() {
        return -1;
    }
    let env = &*env_ptr;
    let b = env.batch_size();
    let idx_opt = (!out_rule_indices.is_null())
        .then(|| slice::from_raw_parts_mut(out_rule_indices, b));
    let seats_opt = (!out_rule_num_seats.is_null())
        .then(|| slice::from_raw_parts_mut(out_rule_num_seats, b));
    env.rule_info_into(idx_opt, seats_opt);
    0
}

/// Fused single-C-ABI + single-Rayon-barrier encoder populating base tokens/actions and any
/// enabled `FUSED_FLAG_META | FUSED_FLAG_BELIEF | FUSED_FLAG_LEAF` subgroups in one L1-hot pass.
/// Returns `0` on success or `-1` if `env_ptr` or `enc_ptrs` is null.
#[no_mangle]
pub unsafe extern "C" fn unigame_batch_encode_all(
    env_ptr: *mut BatchEnv,
    enc_ptrs: *const FusedEncodePtrs,
    flags: u32,
) -> i32 {
    if env_ptr.is_null() || enc_ptrs.is_null() {
        return -1;
    }
    let env = &mut *env_ptr;
    env.encode_all_raw(&*enc_ptrs, flags);
    0
}

/// Fused single-C-ABI + single-Rayon-barrier `step_fast` transition followed immediately by
/// L1D-hot next-state encoding across all `B` episodes. `step_ptrs` or `enc_ptrs` (and any individual
/// field inside them) may be null to skip those outputs. Returns `0` on success or `-1` if
/// `env_ptr` or `action_indices_ptr` is null.
#[no_mangle]
pub unsafe extern "C" fn unigame_batch_step_and_encode(
    env_ptr: *mut BatchEnv,
    action_indices_ptr: *const u16,
    auto_reset: u8,
    step_ptrs: *const FusedStepPtrs,
    enc_ptrs: *const FusedEncodePtrs,
    flags: u32,
) -> i32 {
    if env_ptr.is_null() || action_indices_ptr.is_null() {
        return -1;
    }
    let env = &mut *env_ptr;
    let b = env.batch_size();
    let actions = slice::from_raw_parts(action_indices_ptr, b);
    let sp_opt = (!step_ptrs.is_null()).then(|| &*step_ptrs);
    let ep_opt = (!enc_ptrs.is_null()).then(|| &*enc_ptrs);
    env.step_and_encode_raw(actions, auto_reset != 0, sp_opt, ep_opt, flags);
    0
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_reset(env_ptr: *mut BatchEnv, base_seed: u64) {
    if !env_ptr.is_null() {
        (*env_ptr).reset(base_seed);
    }
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_get_episode_ids(
    env_ptr: *const BatchEnv,
    out_episode_ids: *mut u64,
) {
    if env_ptr.is_null() || out_episode_ids.is_null() {
        return;
    }
    let env = &*env_ptr;
    let b = env.batch_size();
    env.episode_ids_into(slice::from_raw_parts_mut(out_episode_ids, b));
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_encode(
    env_ptr: *mut BatchEnv,
    out_obs_tokens: *mut u16,
    out_obs_lens: *mut u16,
    out_action_tokens: *mut u16,
    out_action_token_lens: *mut u8,
    out_legal_mask: *mut u8,
    out_num_legal: *mut u16,
    out_current_seat: *mut u8,
) {
    if env_ptr.is_null()
        || out_obs_tokens.is_null()
        || out_obs_lens.is_null()
        || out_action_tokens.is_null()
        || out_action_token_lens.is_null()
        || out_legal_mask.is_null()
        || out_num_legal.is_null()
        || out_current_seat.is_null()
    {
        return;
    }
    let env = &mut *env_ptr;
    let b = env.batch_size();
    let seq_cap = env.max_seq_len();
    let act_cap = env.max_actions();
    env.encode_into(
        slice::from_raw_parts_mut(out_obs_tokens, b * seq_cap),
        slice::from_raw_parts_mut(out_obs_lens, b),
        slice::from_raw_parts_mut(out_action_tokens, b * act_cap * ACTION_TOKEN_STRIDE),
        slice::from_raw_parts_mut(out_action_token_lens, b * act_cap),
        slice::from_raw_parts_mut(out_legal_mask, b * act_cap),
        slice::from_raw_parts_mut(out_num_legal, b),
        slice::from_raw_parts_mut(out_current_seat, b),
    );
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_encode_metadata(
    env_ptr: *mut BatchEnv,
    out_prefix_lens: *mut u16,
    out_history_lens: *mut u16,
    out_decision_lens: *mut u16,
    out_history_ntp_starts: *mut u16,
    out_history_ntp_ends: *mut u16,
    out_seat_anchor_pos: *mut i16,
    out_hidden_zone_anchor_pos: *mut i16,
    out_action_macro_buckets: *mut u8,
    out_action_declared_keys: *mut i16,
    out_action_signatures: *mut u64,
    out_infoset_keys: *mut u64,
    out_choice_factors: *mut u16,
) {
    if env_ptr.is_null()
        || out_prefix_lens.is_null()
        || out_history_lens.is_null()
        || out_decision_lens.is_null()
        || out_history_ntp_starts.is_null()
        || out_history_ntp_ends.is_null()
        || out_seat_anchor_pos.is_null()
        || out_hidden_zone_anchor_pos.is_null()
        || out_action_macro_buckets.is_null()
        || out_action_declared_keys.is_null()
        || out_action_signatures.is_null()
        || out_infoset_keys.is_null()
        || out_choice_factors.is_null()
    {
        return;
    }
    let env = &mut *env_ptr;
    let b = env.batch_size();
    let act_cap = env.max_actions();
    env.encode_metadata_into(
        slice::from_raw_parts_mut(out_prefix_lens, b),
        slice::from_raw_parts_mut(out_history_lens, b),
        slice::from_raw_parts_mut(out_decision_lens, b),
        slice::from_raw_parts_mut(out_history_ntp_starts, b),
        slice::from_raw_parts_mut(out_history_ntp_ends, b),
        slice::from_raw_parts_mut(out_seat_anchor_pos, b * MAX_SEATS),
        slice::from_raw_parts_mut(out_hidden_zone_anchor_pos, b * 3),
        slice::from_raw_parts_mut(out_action_macro_buckets, b * act_cap),
        slice::from_raw_parts_mut(out_action_declared_keys, b * act_cap),
        slice::from_raw_parts_mut(out_action_signatures, b * act_cap),
        slice::from_raw_parts_mut(out_infoset_keys, b),
        slice::from_raw_parts_mut(out_choice_factors, b),
    );
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_encode_belief_targets(
    env_ptr: *const BatchEnv,
    out_belief_targets: *mut u8,
    out_hidden_capacities: *mut u16,
    out_unseen_counts: *mut u8,
) {
    if env_ptr.is_null()
        || out_belief_targets.is_null()
        || out_hidden_capacities.is_null()
        || out_unseen_counts.is_null()
    {
        return;
    }
    let env = &*env_ptr;
    let b = env.batch_size();
    env.encode_belief_targets_into(
        slice::from_raw_parts_mut(out_belief_targets, b * BELIEF_NUM_CONTAINERS * MAX_TYPES),
        slice::from_raw_parts_mut(out_hidden_capacities, b * BELIEF_NUM_CONTAINERS),
        slice::from_raw_parts_mut(out_unseen_counts, b * MAX_TYPES),
    );
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_encode_leaf_features(
    env_ptr: *const BatchEnv,
    out_leaf_features: *mut f32,
) {
    if env_ptr.is_null() || out_leaf_features.is_null() {
        return;
    }
    let env = &*env_ptr;
    let b = env.batch_size();
    env.encode_leaf_features_into(slice::from_raw_parts_mut(
        out_leaf_features,
        b * FAST_LEAF_FEATURE_DIM,
    ));
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_extract_leaf_deltas(
    env_ptr: *const BatchEnv,
    observer_seat: i8,
    root_env_ptr: *const BatchEnv,
    root_slot: usize,
    root_ugst_ptr: *const u8,
    root_ugst_len: usize,
    out_leaf_deltas: *mut f32,
    err_buf: *mut u8,
    err_cap: usize,
) -> bool {
    if env_ptr.is_null() || out_leaf_deltas.is_null() {
        write_err_buf("null env_ptr or out_leaf_deltas", err_buf, err_cap);
        return false;
    }
    let env = &*env_ptr;
    let b = env.batch_size();
    let out_slice = slice::from_raw_parts_mut(out_leaf_deltas, b * FAST_LEAF_FEATURE_DIM);

    if !root_env_ptr.is_null() {
        let root_env = &*root_env_ptr;
        if root_env.slots.is_empty() {
            write_err_buf("empty root_env slots", err_buf, err_cap);
            return false;
        }
        let r_idx = root_slot.min(root_env.slots.len() - 1);
        let root_st = root_env.slots[r_idx].state;
        env.extract_leaf_deltas_into(observer_seat, Some(&root_st), out_slice);
        true
    } else if !root_ugst_ptr.is_null() && root_ugst_len > 0 {
        let raw = slice::from_raw_parts(root_ugst_ptr, root_ugst_len);
        let mut decoded_root = None;
        let mut last_err = String::new();
        for cand_rule in &env.rule_pool {
            match decode_state_bytes(cand_rule, raw) {
                Ok(st) => {
                    decoded_root = Some(st);
                    break;
                }
                Err(e) => last_err = e,
            }
        }
        if let Some(root_st) = decoded_root {
            env.extract_leaf_deltas_into(observer_seat, Some(&root_st), out_slice);
            true
        } else {
            write_err_buf(&last_err, err_buf, err_cap);
            false
        }
    } else {
        env.extract_leaf_deltas_into(observer_seat, None, out_slice);
        true
    }
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_save_slot(
    env_ptr: *const BatchEnv,
    slot_idx: usize,
    out_buf: *mut u8,
    out_cap: usize,
) -> usize {
    if env_ptr.is_null() {
        return 0;
    }
    let bytes = (*env_ptr).save_slot_bytes(slot_idx);
    if !out_buf.is_null() && out_cap >= bytes.len() {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
    }
    bytes.len()
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_load_slot(
    env_ptr: *mut BatchEnv,
    slot_idx: usize,
    bytes_ptr: *const u8,
    bytes_len: usize,
    err_buf: *mut u8,
    err_cap: usize,
) -> bool {
    if env_ptr.is_null() || bytes_ptr.is_null() {
        write_err_buf("null env_ptr or bytes_ptr", err_buf, err_cap);
        return false;
    }
    let raw = slice::from_raw_parts(bytes_ptr, bytes_len);
    match (*env_ptr).load_slot_bytes(slot_idx, raw) {
        Ok(()) => true,
        Err(e) => {
            write_err_buf(&e, err_buf, err_cap);
            false
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_step(
    env_ptr: *mut BatchEnv,
    action_indices: *const u16,
    auto_reset: bool,
    out_rewards: *mut f32,
    out_dones: *mut u8,
    out_winning_group: *mut i8,
    out_episode_ids: *mut u64,
    out_prev_actors: *mut u8,
    out_terminal_flags: *mut u8,
    out_last_event_tokens: *mut u16,
    out_last_event_lens: *mut u8,
    out_value_bucket_lo: *mut u8,
    out_value_bucket_hi: *mut u8,
    out_value_bucket_hi_weight: *mut f32,
    out_unit_stakes: *mut f32,
) {
    if env_ptr.is_null()
        || action_indices.is_null()
        || out_rewards.is_null()
        || out_dones.is_null()
        || out_winning_group.is_null()
        || out_episode_ids.is_null()
        || out_prev_actors.is_null()
        || out_terminal_flags.is_null()
        || out_last_event_tokens.is_null()
        || out_last_event_lens.is_null()
        || out_value_bucket_lo.is_null()
        || out_value_bucket_hi.is_null()
        || out_value_bucket_hi_weight.is_null()
        || out_unit_stakes.is_null()
    {
        return;
    }
    let env = &mut *env_ptr;
    let b = env.batch_size();
    env.step_into(
        slice::from_raw_parts(action_indices, b),
        auto_reset,
        slice::from_raw_parts_mut(out_rewards, b * MAX_SEATS),
        slice::from_raw_parts_mut(out_dones, b),
        slice::from_raw_parts_mut(out_winning_group, b),
        slice::from_raw_parts_mut(out_episode_ids, b),
        slice::from_raw_parts_mut(out_prev_actors, b),
        slice::from_raw_parts_mut(out_terminal_flags, b),
        slice::from_raw_parts_mut(out_last_event_tokens, b * ACTION_TOKEN_STRIDE),
        slice::from_raw_parts_mut(out_last_event_lens, b),
        slice::from_raw_parts_mut(out_value_bucket_lo, b * MAX_SEATS),
        slice::from_raw_parts_mut(out_value_bucket_hi, b * MAX_SEATS),
        slice::from_raw_parts_mut(out_value_bucket_hi_weight, b * MAX_SEATS),
        slice::from_raw_parts_mut(out_unit_stakes, b),
    );
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_clone_determinize(
    src_env_ptr: *const BatchEnv,
    src_slot: usize,
    num_particles: usize,
    observer_seat: i8,
    base_seed: u64,
) -> *mut BatchEnv {
    if src_env_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let forked =
        (*src_env_ptr).clone_determinize(src_slot, num_particles, observer_seat, base_seed);
    Box::into_raw(Box::new(forked))
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_rollout(
    env_ptr: *mut BatchEnv,
    max_steps: u32,
    base_seed: u64,
    out_rewards: *mut f32,
    out_steps: *mut u32,
    out_winning_group: *mut i8,
) {
    if env_ptr.is_null()
        || out_rewards.is_null()
        || out_steps.is_null()
        || out_winning_group.is_null()
    {
        return;
    }
    let env = &mut *env_ptr;
    let b = env.batch_size();
    env.rollout_into(
        max_steps,
        base_seed,
        slice::from_raw_parts_mut(out_rewards, b * MAX_SEATS),
        slice::from_raw_parts_mut(out_steps, b),
        slice::from_raw_parts_mut(out_winning_group, b),
    );
}

#[no_mangle]
pub unsafe extern "C" fn unigame_batch_free(env_ptr: *mut BatchEnv) {
    if !env_ptr.is_null() {
        drop(Box::from_raw(env_ptr));
    }
}

#[cfg(all(test, feature = "ts-frontend"))]
mod tests {
    use super::*;
    use crate::tokenizer::{
        encode_episode_observation, TOK_HIDDEN_ZONE_ANCHOR, TOK_INT_POS_BASE, TOK_SEAT_ANCHOR,
    };
    use crate::ts_frontend::locate_workspace_root;

    fn load_all_14_rules() -> Vec<(String, Arc<CompiledRule>)> {
        let ws = locate_workspace_root(None);
        let mut entries: Vec<_> = std::fs::read_dir(ws.join("games"))
            .expect("read games dir")
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("ts"))
            .collect();
        entries.sort();
        assert_eq!(entries.len(), 17, "expected 17 canonical game specs");
        entries
            .into_iter()
            .map(|p| {
                let name = p.file_stem().unwrap().to_string_lossy().to_string();
                let compiled = compile_ts_file(&p)
                    .unwrap_or_else(|e| panic!("compile {} failed: {}", p.display(), e));
                (name, Arc::new(compiled))
            })
            .collect()
    }

    #[test]
    fn test_incremental_history_cache_bit_exact() {
        let rules = load_all_14_rules();
        for (rule_name, rule) in &rules {
            for &seq_cap in &[256usize, 512, 1024] {
                let b = 6usize;
                let act_cap = 256usize;
                let mut env = BatchEnv::new(Arc::clone(rule), b, 20261231, seq_cap, act_cap, true);

                let mut obs_tokens = vec![0u16; b * seq_cap];
                let mut obs_lens = vec![0u16; b];
                let mut act_tokens = vec![0u16; b * act_cap * ACTION_TOKEN_STRIDE];
                let mut act_lens = vec![0u8; b * act_cap];
                let mut legal_mask = vec![0u8; b * act_cap];
                let mut num_legal = vec![0u16; b];
                let mut current_seat = vec![0u8; b];
                let mut actions = vec![0u16; b];

                let mut rewards = vec![0.0f32; b * MAX_SEATS];
                let mut dones = vec![0u8; b];
                let mut wg = vec![0i8; b];
                let mut ep_ids = vec![0u64; b];
                let mut prev_actors = vec![0u8; b];
                let mut term_flags = vec![0u8; b];
                let mut last_ev = vec![0u16; b * ACTION_TOKEN_STRIDE];
                let mut last_ev_len = vec![0u8; b];
                let mut vlo = vec![0u8; b * MAX_SEATS];
                let mut vhi = vec![0u8; b * MAX_SEATS];
                let mut vw = vec![0.0f32; b * MAX_SEATS];
                let mut ust = vec![0.0f32; b];

                for step_k in 0..90usize {
                    env.encode_into(
                        &mut obs_tokens,
                        &mut obs_lens,
                        &mut act_tokens,
                        &mut act_lens,
                        &mut legal_mask,
                        &mut num_legal,
                        &mut current_seat,
                    );

                    for i in 0..b {
                        let slot = &env.slots[i];
                        let actor = slot.state.current_seat;
                        let olen = obs_lens[i] as usize;
                        let row = &obs_tokens[i * seq_cap..i * seq_cap + seq_cap];

                        // Compare against full from-scratch `encode_episode_observation`!
                        let p_len = slot.static_prefix_slice().len();
                        let d_len = slot.decision_buf.len();
                        if p_len + d_len + 2 < seq_cap {
                            let (ha, hb) = slot.history_slices_from(0);
                            let mut full_hist = Vec::with_capacity(ha.len() + hb.len());
                            full_hist.extend_from_slice(ha);
                            full_hist.extend_from_slice(hb);
                            let gt = encode_episode_observation(
                                rule,
                                &slot.state,
                                &full_hist,
                                &[],
                                Some(actor),
                                &slot.perm,
                                Some(seq_cap),
                            );
                            assert_eq!(
                                &row[..olen],
                                gt.sequence_tokens.as_slice(),
                                "incremental history cache mismatch on rule={} seq_cap={} step={} slot={}",
                                rule_name,
                                seq_cap,
                                step_k,
                                i
                            );
                        }
                        assert!(
                            row[olen..].iter().all(|&x| x == 0),
                            "non-zero tail token on rule={} seq_cap={} step={} slot={}",
                            rule_name,
                            seq_cap,
                            step_k,
                            i
                        );

                        let nl = (num_legal[i] as usize).max(1);
                        // Force Pass when step_k < 6 on slot 0 to exercise RedealEpisode auctions!
                        actions[i] = if i == 0 && step_k < 6 {
                            0
                        } else {
                            ((step_k * 13 + i * 5) % nl) as u16
                        };
                    }

                    // Periodically verify UGST save/load invalidates per-seat caches cleanly
                    if step_k == 25 {
                        let snap = env.save_slot_bytes(0);
                        env.load_slot_bytes(0, &snap).expect("reload slot 0");
                    }

                    env.step_into(
                        &actions,
                        true,
                        &mut rewards,
                        &mut dones,
                        &mut wg,
                        &mut ep_ids,
                        &mut prev_actors,
                        &mut term_flags,
                        &mut last_ev,
                        &mut last_ev_len,
                        &mut vlo,
                        &mut vhi,
                        &mut vw,
                        &mut ust,
                    );
                }
            }
        }
    }

    #[test]
    fn test_fused_step_and_encode_bit_exact_vs_split() {
        let rules = load_all_14_rules();
        let b = 8usize;
        let seq_cap = 1024usize;
        let act_cap = 128usize;

        for (rule_name, rule) in rules.iter().take(6) {
            let mut env_split =
                BatchEnv::new(Arc::clone(rule), b, 0xFACE_CAFE_2026, seq_cap, act_cap, true);
            let mut env_fused =
                BatchEnv::new(Arc::clone(rule), b, 0xFACE_CAFE_2026, seq_cap, act_cap, true);

            macro_rules! alloc_bufs {
                () => {{
                    (
                        vec![0u16; b * seq_cap],
                        vec![0u16; b],
                        vec![0u16; b * act_cap * ACTION_TOKEN_STRIDE],
                        vec![0u8; b * act_cap],
                        vec![0u8; b * act_cap],
                        vec![0u16; b],
                        vec![0u8; b],
                        vec![0u64; b],
                        vec![0u16; b],
                        vec![0u16; b],
                        vec![0u16; b],
                        vec![0u16; b],
                        vec![0u16; b],
                        vec![0i16; b * MAX_SEATS],
                        vec![0i16; b * 3],
                        vec![0u8; b * act_cap],
                        vec![0i16; b * act_cap],
                        vec![0u64; b * act_cap],
                        vec![0u64; b],
                        vec![0u16; b],
                        vec![0u8; b * BELIEF_NUM_CONTAINERS * MAX_TYPES],
                        vec![0u16; b * BELIEF_NUM_CONTAINERS],
                        vec![0u8; b * MAX_TYPES],
                        vec![0.0f32; b * FAST_LEAF_FEATURE_DIM],
                        vec![0.0f32; b * MAX_SEATS],
                        vec![0u8; b],
                        vec![0i8; b],
                        vec![0u64; b],
                        vec![0u8; b],
                        vec![0u8; b],
                        vec![0u16; b * ACTION_TOKEN_STRIDE],
                        vec![0u8; b],
                        vec![0u8; b * MAX_SEATS],
                        vec![0u8; b * MAX_SEATS],
                        vec![0.0f32; b * MAX_SEATS],
                        vec![0.0f32; b],
                    )
                }};
            }

            let mut s = alloc_bufs!();
            let mut f = alloc_bufs!();
            let mut r_idx_f = vec![99u16; b];
            let mut r_seats_f = vec![0u8; b];

            let make_enc_ptrs =
                |obs_tok: &mut [u16],
                 obs_l: &mut [u16],
                 act_tok: &mut [u16],
                 act_l: &mut [u8],
                 mask: &mut [u8],
                 nleg: &mut [u16],
                 cseat: &mut [u8],
                 obs_ep: &mut [u64],
                 r_idx: *mut u16,
                 r_seats: *mut u8,
                 plen: &mut [u16],
                 hlen: &mut [u16],
                 dlen: &mut [u16],
                 ntps: &mut [u16],
                 ntpe: &mut [u16],
                 sanc: &mut [i16],
                 hzanc: &mut [i16],
                 mbuk: &mut [u8],
                 dkey: &mut [i16],
                 asig: &mut [u64],
                 ikey: &mut [u64],
                 cfac: &mut [u16],
                 bmat: &mut [u8],
                 bcap: &mut [u16],
                 buns: &mut [u8],
                 leaf: &mut [f32]| FusedEncodePtrs {
                    out_obs_tokens: obs_tok.as_mut_ptr(),
                    out_obs_lens: obs_l.as_mut_ptr(),
                    out_action_tokens: act_tok.as_mut_ptr(),
                    out_action_token_lens: act_l.as_mut_ptr(),
                    out_legal_mask: mask.as_mut_ptr(),
                    out_num_legal: nleg.as_mut_ptr(),
                    out_current_seat: cseat.as_mut_ptr(),
                    out_episode_ids: obs_ep.as_mut_ptr(),
                    out_rule_indices: r_idx,
                    out_rule_num_seats: r_seats,
                    out_prefix_lens: plen.as_mut_ptr(),
                    out_history_lens: hlen.as_mut_ptr(),
                    out_decision_lens: dlen.as_mut_ptr(),
                    out_history_ntp_starts: ntps.as_mut_ptr(),
                    out_history_ntp_ends: ntpe.as_mut_ptr(),
                    out_seat_anchor_pos: sanc.as_mut_ptr(),
                    out_hidden_zone_anchor_pos: hzanc.as_mut_ptr(),
                    out_action_macro_buckets: mbuk.as_mut_ptr(),
                    out_action_declared_keys: dkey.as_mut_ptr(),
                    out_action_signatures: asig.as_mut_ptr(),
                    out_infoset_keys: ikey.as_mut_ptr(),
                    out_choice_factors: cfac.as_mut_ptr(),
                    out_belief_targets: bmat.as_mut_ptr(),
                    out_hidden_capacities: bcap.as_mut_ptr(),
                    out_unseen_counts: buns.as_mut_ptr(),
                    out_leaf_features: leaf.as_mut_ptr(),
                };

            // Initial encode comparison
            env_split.episode_ids_into(&mut s.7);
            env_split.encode_into(
                &mut s.0, &mut s.1, &mut s.2, &mut s.3, &mut s.4, &mut s.5, &mut s.6,
            );
            env_split.encode_metadata_into(
                &mut s.8, &mut s.9, &mut s.10, &mut s.11, &mut s.12, &mut s.13, &mut s.14,
                &mut s.15, &mut s.16, &mut s.17, &mut s.18, &mut s.19,
            );
            env_split.encode_belief_targets_into(&mut s.20, &mut s.21, &mut s.22);
            env_split.encode_leaf_features_into(&mut s.23);

            unsafe {
                let ep = make_enc_ptrs(
                    &mut f.0,
                    &mut f.1,
                    &mut f.2,
                    &mut f.3,
                    &mut f.4,
                    &mut f.5,
                    &mut f.6,
                    &mut f.7,
                    r_idx_f.as_mut_ptr(),
                    r_seats_f.as_mut_ptr(),
                    &mut f.8,
                    &mut f.9,
                    &mut f.10,
                    &mut f.11,
                    &mut f.12,
                    &mut f.13,
                    &mut f.14,
                    &mut f.15,
                    &mut f.16,
                    &mut f.17,
                    &mut f.18,
                    &mut f.19,
                    &mut f.20,
                    &mut f.21,
                    &mut f.22,
                    &mut f.23,
                );
                assert_eq!(unigame_batch_encode_all(&mut env_fused, &ep, FUSED_FLAG_ALL), 0);
            }
            assert_eq!(s.0, f.0, "init obs_tokens mismatch on {}", rule_name);
            assert_eq!(s.2, f.2, "init action_tokens mismatch on {}", rule_name);
            assert_eq!(s.20, f.20, "init belief_targets mismatch on {}", rule_name);
            assert_eq!(s.23, f.23, "init leaf_features mismatch on {}", rule_name);
            assert!(r_idx_f.iter().all(|&x| x == 0));
            assert!(r_seats_f.iter().all(|&x| x == rule.spec.num_seats));

            let mut actions = vec![0u16; b];
            for step_k in 0..80usize {
                for i in 0..b {
                    let nl = (s.5[i] as usize).max(1);
                    actions[i] = ((step_k * 11 + i * 3) % nl) as u16;
                }

                // 1. Legacy split path: step -> encode -> metadata -> belief -> leaf
                env_split.step_into(
                    &actions, true, &mut s.24, &mut s.25, &mut s.26, &mut s.27, &mut s.28,
                    &mut s.29, &mut s.30, &mut s.31, &mut s.32, &mut s.33, &mut s.34, &mut s.35,
                );
                env_split.episode_ids_into(&mut s.7);
                env_split.encode_into(
                    &mut s.0, &mut s.1, &mut s.2, &mut s.3, &mut s.4, &mut s.5, &mut s.6,
                );
                env_split.encode_metadata_into(
                    &mut s.8, &mut s.9, &mut s.10, &mut s.11, &mut s.12, &mut s.13, &mut s.14,
                    &mut s.15, &mut s.16, &mut s.17, &mut s.18, &mut s.19,
                );
                env_split.encode_belief_targets_into(&mut s.20, &mut s.21, &mut s.22);
                env_split.encode_leaf_features_into(&mut s.23);

                // 2. Single C-ABI fused `unigame_batch_step_and_encode`
                unsafe {
                    let sp = FusedStepPtrs {
                        out_rewards: f.24.as_mut_ptr(),
                        out_dones: f.25.as_mut_ptr(),
                        out_winning_group: f.26.as_mut_ptr(),
                        out_episode_ids: f.27.as_mut_ptr(),
                        out_prev_actors: f.28.as_mut_ptr(),
                        out_terminal_flags: f.29.as_mut_ptr(),
                        out_last_event_tokens: f.30.as_mut_ptr(),
                        out_last_event_lens: f.31.as_mut_ptr(),
                        out_value_bucket_lo: f.32.as_mut_ptr(),
                        out_value_bucket_hi: f.33.as_mut_ptr(),
                        out_value_bucket_hi_weight: f.34.as_mut_ptr(),
                        out_unit_stakes: f.35.as_mut_ptr(),
                    };
                    let ep = make_enc_ptrs(
                        &mut f.0,
                        &mut f.1,
                        &mut f.2,
                        &mut f.3,
                        &mut f.4,
                        &mut f.5,
                        &mut f.6,
                        &mut f.7,
                        r_idx_f.as_mut_ptr(),
                        r_seats_f.as_mut_ptr(),
                        &mut f.8,
                        &mut f.9,
                        &mut f.10,
                        &mut f.11,
                        &mut f.12,
                        &mut f.13,
                        &mut f.14,
                        &mut f.15,
                        &mut f.16,
                        &mut f.17,
                        &mut f.18,
                        &mut f.19,
                        &mut f.20,
                        &mut f.21,
                        &mut f.22,
                        &mut f.23,
                    );
                    assert_eq!(
                        unigame_batch_step_and_encode(
                            &mut env_fused,
                            actions.as_ptr(),
                            1,
                            &sp,
                            &ep,
                            FUSED_FLAG_ALL
                        ),
                        0
                    );
                }

                // Byte-for-byte equality across ALL 36 buffers!
                assert_eq!(s.0, f.0, "obs_tokens mismatch at step {} ({})", step_k, rule_name);
                assert_eq!(s.1, f.1, "obs_lens mismatch");
                assert_eq!(s.2, f.2, "action_tokens mismatch at step {} ({})", step_k, rule_name);
                assert_eq!(s.3, f.3, "action_token_lens mismatch");
                assert_eq!(s.4, f.4, "legal_mask mismatch");
                assert_eq!(s.5, f.5, "num_legal mismatch");
                assert_eq!(s.6, f.6, "current_seat mismatch");
                assert_eq!(s.7, f.7, "obs_episode_ids mismatch");
                assert_eq!(s.8, f.8, "prefix_lens mismatch");
                assert_eq!(s.9, f.9, "history_lens mismatch");
                assert_eq!(s.10, f.10, "decision_lens mismatch");
                assert_eq!(s.11, f.11, "history_ntp_starts mismatch");
                assert_eq!(s.12, f.12, "history_ntp_ends mismatch");
                assert_eq!(s.13, f.13, "seat_anchor_pos mismatch");
                assert_eq!(s.14, f.14, "hidden_zone_anchor_pos mismatch");
                assert_eq!(s.15, f.15, "action_macro_buckets mismatch");
                assert_eq!(s.16, f.16, "action_declared_keys mismatch");
                assert_eq!(s.17, f.17, "action_signatures mismatch");
                assert_eq!(s.18, f.18, "infoset_keys mismatch");
                assert_eq!(s.19, f.19, "choice_factors mismatch");
                assert_eq!(s.20, f.20, "belief_targets mismatch");
                assert_eq!(s.21, f.21, "hidden_capacities mismatch");
                assert_eq!(s.22, f.22, "unseen_counts mismatch");
                assert_eq!(s.23, f.23, "leaf_features mismatch");
                assert_eq!(s.24, f.24, "rewards mismatch");
                assert_eq!(s.25, f.25, "dones mismatch");
                assert_eq!(s.26, f.26, "winning_group mismatch");
                assert_eq!(s.27, f.27, "acted_episode_ids mismatch");
                assert_eq!(s.28, f.28, "prev_actors mismatch");
                assert_eq!(s.29, f.29, "terminal_flags mismatch");
                assert_eq!(s.30, f.30, "last_event_tokens mismatch");
                assert_eq!(s.31, f.31, "last_event_lens mismatch");
                assert_eq!(s.32, f.32, "value_bucket_lo mismatch");
                assert_eq!(s.33, f.33, "value_bucket_hi mismatch");
                assert_eq!(s.34, f.34, "value_bucket_hi_weight mismatch");
                assert_eq!(s.35, f.35, "unit_stakes mismatch");
            }
        }

        // Null pointer & empty subgroup flag safety checks
        unsafe {
            assert_eq!(unigame_batch_encode_all(ptr::null_mut(), ptr::null(), 0), -1);
            assert_eq!(
                unigame_batch_step_and_encode(
                    ptr::null_mut(),
                    ptr::null(),
                    1,
                    ptr::null(),
                    ptr::null(),
                    0
                ),
                -1
            );
        }
    }

    #[test]
    fn test_multirule_batch_env_and_fuzzer_hot_swap() {
        let rules = load_all_14_rules();
        let n = rules.len();
        let handles: Vec<*mut RuleHandle> = rules
            .iter()
            .map(|(_, r)| Box::into_raw(Box::new(RuleHandle { inner: Arc::clone(r) })))
            .collect();
        let const_ptrs: Vec<*const RuleHandle> = handles.iter().map(|&p| p as *const RuleHandle).collect();
        let weights = vec![1.0f32; n];

        unsafe {
            // Invalid C-ABI inputs must return null / -1 without panicking
            assert!(unigame_multibatch_create(ptr::null(), weights.as_ptr(), n as u32, 64, 42, 1, 1).is_null());
            assert!(unigame_multibatch_create(const_ptrs.as_ptr(), ptr::null(), n as u32, 64, 42, 1, 1).is_null());
            assert!(unigame_multibatch_create(const_ptrs.as_ptr(), weights.as_ptr(), 0, 64, 42, 1, 1).is_null());
            assert!(unigame_multibatch_create(const_ptrs.as_ptr(), weights.as_ptr(), n as u32, 0, 42, 1, 1).is_null());
            let zero_w = vec![0.0f32; n];
            assert!(unigame_multibatch_create(const_ptrs.as_ptr(), zero_w.as_ptr(), n as u32, 64, 42, 1, 1).is_null());
            let mut neg_w = weights.clone();
            neg_w[3] = -0.5;
            assert!(unigame_multibatch_create(const_ptrs.as_ptr(), neg_w.as_ptr(), n as u32, 64, 42, 1, 1).is_null());

            let b = 64usize;
            let env_ptr =
                unigame_multibatch_create(const_ptrs.as_ptr(), weights.as_ptr(), n as u32, b as u32, 20261231, 1, 1);
            assert!(!env_ptr.is_null());

            let seq_cap = (*env_ptr).max_seq_len();
            let act_cap = (*env_ptr).max_actions();
            let mut obs_tokens = vec![0u16; b * seq_cap];
            let mut obs_lens = vec![0u16; b];
            let mut act_tokens = vec![0u16; b * act_cap * ACTION_TOKEN_STRIDE];
            let mut act_lens = vec![0u8; b * act_cap];
            let mut legal_mask = vec![0u8; b * act_cap];
            let mut num_legal = vec![0u16; b];
            let mut current_seat = vec![0u8; b];
            let mut rule_indices = vec![0u16; b];
            let mut rule_num_seats = vec![0u8; b];
            let mut seat_anc = vec![0i16; b * MAX_SEATS];
            let mut hz_anc = vec![0i16; b * 3];
            let mut belief_mat = vec![0u8; b * BELIEF_NUM_CONTAINERS * MAX_TYPES];
            let mut hidden_caps = vec![0u16; b * BELIEF_NUM_CONTAINERS];
            let mut unseen_cnts = vec![0u8; b * MAX_TYPES];
            let mut leaf_feat = vec![0.0f32; b * FAST_LEAF_FEATURE_DIM];
            let mut actions = vec![0u16; b];

            let ep = FusedEncodePtrs {
                out_obs_tokens: obs_tokens.as_mut_ptr(),
                out_obs_lens: obs_lens.as_mut_ptr(),
                out_action_tokens: act_tokens.as_mut_ptr(),
                out_action_token_lens: act_lens.as_mut_ptr(),
                out_legal_mask: legal_mask.as_mut_ptr(),
                out_num_legal: num_legal.as_mut_ptr(),
                out_current_seat: current_seat.as_mut_ptr(),
                out_rule_indices: rule_indices.as_mut_ptr(),
                out_rule_num_seats: rule_num_seats.as_mut_ptr(),
                out_seat_anchor_pos: seat_anc.as_mut_ptr(),
                out_hidden_zone_anchor_pos: hz_anc.as_mut_ptr(),
                out_belief_targets: belief_mat.as_mut_ptr(),
                out_hidden_capacities: hidden_caps.as_mut_ptr(),
                out_unseen_counts: unseen_cnts.as_mut_ptr(),
                out_leaf_features: leaf_feat.as_mut_ptr(),
                ..FusedEncodePtrs::default()
            };

            assert_eq!(unigame_batch_encode_all(env_ptr, &ep, FUSED_FLAG_ALL), 0);
            // Stratified initial assignment across B=64 covers all N distinct rules!
            let mut seen_rules = vec![false; n + 1];
            for &ri in &rule_indices {
                seen_rules[ri as usize] = true;
            }
            assert!(
                seen_rules[..n].iter().all(|&x| x),
                "initial B=64 must cover all {} rules",
                n
            );

            for step_k in 0..120usize {
                if step_k == 40 {
                    // Out-of-bounds pool_idx=99 -> -1
                    assert_eq!(
                        unigame_multibatch_upsert_rule(env_ptr, 99, const_ptrs[0], 1.0),
                        -1
                    );
                    // Hot-swap slot 0 and append slot n with boosted weight
                    assert_eq!(
                        unigame_multibatch_upsert_rule(env_ptr, 0, const_ptrs[2], 2.0),
                        0
                    );
                    assert_eq!(
                        unigame_multibatch_upsert_rule(env_ptr, n as u32, const_ptrs[5], 8.0),
                        0
                    );
                }

                for i in 0..b {
                    let nl = (num_legal[i] as usize).max(1);
                    actions[i] = ((step_k * 7 + i) % nl) as u16;
                }
                assert_eq!(
                    unigame_batch_step_and_encode(
                        env_ptr,
                        actions.as_ptr(),
                        1,
                        ptr::null(),
                        &ep,
                        FUSED_FLAG_ALL
                    ),
                    0
                );

                for i in 0..b {
                    if rule_indices[i] == n as u16 {
                        seen_rules[n] = true;
                    }
                    let n_seats = rule_num_seats[i] as usize;
                    assert!((2..=MAX_SEATS).contains(&n_seats));
                    let row_off = i * seq_cap;
                    let cap_off = i * BELIEF_NUM_CONTAINERS;
                    for r in 0..n_seats {
                        let apos = seat_anc[i * MAX_SEATS + r] as usize;
                        assert_eq!(obs_tokens[row_off + apos], TOK_SEAT_ANCHOR);
                        let em_cap = obs_tokens[row_off + apos + 4] - TOK_INT_POS_BASE;
                        assert_eq!(em_cap, hidden_caps[cap_off + r]);
                    }
                    for z in 0..3usize {
                        let zpos = hz_anc[i * 3 + z];
                        let zcap = hidden_caps[cap_off + MAX_SEATS + z];
                        if zcap > 0 {
                            let zu = zpos as usize;
                            assert_eq!(obs_tokens[row_off + zu], TOK_HIDDEN_ZONE_ANCHOR);
                            assert_eq!(obs_tokens[row_off + zu + 2] - TOK_INT_POS_BASE, zcap);
                        } else {
                            assert_eq!(zpos, -1);
                        }
                    }
                }
            }
            assert!(
                seen_rules[n],
                "dynamically appended Fuzzer rule slot {} must be sampled during auto_reset",
                n
            );

            let mut ri_check = vec![0u16; b];
            let mut rs_check = vec![0u8; b];
            assert_eq!(
                unigame_batch_get_rule_info(env_ptr, ri_check.as_mut_ptr(), rs_check.as_mut_ptr()),
                0
            );
            assert_eq!(ri_check, rule_indices);
            assert_eq!(rs_check, rule_num_seats);

            unigame_batch_free(env_ptr);
            for h in handles {
                unigame_rule_free(h);
            }
        }
    }

    #[test]
    fn test_phase3a_clone_determinize_64_shared_history_and_verify_fuzz_safe_cabi() {
        let rules = load_all_14_rules();

        // 1. C-ABI `unigame_rule_verify_fuzz_safe`: null safety + all 14 games pass + cap rejection
        unsafe {
            assert_eq!(unigame_rule_verify_fuzz_safe(ptr::null(), 8, 4096), -1);
            for (name, rule) in &rules {
                let h = RuleHandle {
                    inner: Arc::clone(rule),
                };
                assert_eq!(
                    unigame_rule_verify_fuzz_safe(&h, 8, 4096),
                    0,
                    "canonical game {} failed unigame_rule_verify_fuzz_safe",
                    name
                );
                assert_eq!(
                    unigame_rule_checksum64(&h),
                    rule.checksum64,
                    "cached checksum64 mismatch on {}",
                    name
                );
            }
            let ddz = &rules
                .iter()
                .find(|(n, _)| n == "doudizhu_54")
                .expect("doudizhu_54")
                .1;
            let h_ddz = RuleHandle {
                inner: Arc::clone(ddz),
            };
            assert_eq!(
                unigame_rule_verify_fuzz_safe(&h_ddz, 4, 3),
                1,
                "must reject rule exceeding max_actions_cap=3"
            );
            assert_eq!(
                unigame_rule_verify_fuzz_safe(&h_ddz, 0, 4096),
                1,
                "probe_episodes=0 must be rejected"
            );
        }

        // 2. `clone_determinize` 64 particles: zero-copy `Arc<[TokenHistoryStep]>` & `Arc<[u16]>`
        //    sharing + bit-exact `SeatHistoryCache` continuation across normal & sliding-window caps!
        let sgs_rule = Arc::clone(
            &rules
                .iter()
                .find(|(n, _)| n == "sanguosha_poker_108")
                .expect("sanguosha_poker_108")
                .1,
        );
        for &seq_cap in &[384usize, 1024usize] {
            let mut base_env = BatchEnv::new(Arc::clone(&sgs_rule), 2, 20261231, seq_cap, 128, true);
            let mut num_legal = vec![0u16; 2];
            let mut ep_base = FusedEncodePtrs {
                out_num_legal: num_legal.as_mut_ptr(),
                ..FusedEncodePtrs::default()
            };
            unsafe {
                base_env.encode_all_raw(&ep_base, 0);
            }
            for step_i in 0..14usize {
                let acts = [
                    ((step_i * 3) % (num_legal[0].max(1) as usize)) as u16,
                    ((step_i * 5) % (num_legal[1].max(1) as usize)) as u16,
                ];
                unsafe {
                    base_env.step_and_encode_raw(&acts, true, None, Some(&mut ep_base), 0);
                }
            }
            assert!(
                base_env.slots[0].total_history_len() > 0,
                "expected non-empty history before clone_determinize"
            );

            let obs_seat = base_env.slots[0].state.current_seat;
            let root_ikey = compute_infoset_key(&sgs_rule, &base_env.slots[0].state, obs_seat);
            let mut particles = base_env.clone_determinize(0, 64, obs_seat as i8, 0xCAFE_BEEF);
            assert_eq!(particles.batch_size(), 64);

            let p0_hist_ptr = particles.slots[0].shared_history.as_ptr();
            let p0_pref_ptr = particles.slots[0]
                .shared_static_prefix
                .as_ref()
                .expect("shared_static_prefix must be populated")
                .as_ptr();
            let expected_shared_len = base_env.slots[0].total_history_len();

            for k in 0..64 {
                let sk = &particles.slots[k];
                assert_eq!(sk.shared_history.len(), expected_shared_len);
                assert_eq!(
                    sk.shared_history.as_ptr(),
                    p0_hist_ptr,
                    "all 64 particles must share the exact same Arc<[TokenHistoryStep]> allocation"
                );
                assert_eq!(
                    sk.local_history.capacity(),
                    0,
                    "freshly forked particle local_history must have 0 heap capacity"
                );
                assert_eq!(
                    sk.static_prefix.capacity(),
                    0,
                    "freshly forked particle static_prefix Vec must have 0 heap capacity"
                );
                assert_eq!(
                    sk.shared_static_prefix.as_ref().unwrap().as_ptr(),
                    p0_pref_ptr,
                    "all 64 particles must share the exact same Arc<[u16]> static prefix"
                );
                assert!(sk.state.verify_conservation(&sgs_rule.expected_type_counts));
                assert_eq!(
                    compute_infoset_key(&sgs_rule, &sk.state, obs_seat),
                    root_ikey,
                    "determinized particle {} leaked hidden state into InfoSetKey",
                    k
                );
            }

            // Step all 64 particles forward independently (appending into `local_history`) and verify
            // per-seat incremental history cache matches from-scratch `encode_episode_observation`!
            let mut p_obs = vec![0u16; 64 * seq_cap];
            let mut p_lens = vec![0u16; 64];
            let mut p_nleg = vec![0u16; 64];
            let mut p_ikeys = vec![0u64; 64];
            let ep_part = FusedEncodePtrs {
                out_obs_tokens: p_obs.as_mut_ptr(),
                out_obs_lens: p_lens.as_mut_ptr(),
                out_num_legal: p_nleg.as_mut_ptr(),
                out_infoset_keys: p_ikeys.as_mut_ptr(),
                ..FusedEncodePtrs::default()
            };
            unsafe {
                particles.encode_all_raw(&ep_part, FUSED_FLAG_META);
            }
            assert!(p_ikeys.iter().all(|&ik| ik == root_ikey));

            let mut p_acts = vec![0u16; 64];
            for step_p in 0..10usize {
                for k in 0..64 {
                    let nl = (p_nleg[k] as usize).max(1);
                    p_acts[k] = ((step_p * 7 + k * 3) % nl) as u16;
                }
                unsafe {
                    particles.step_and_encode_raw(
                        &p_acts,
                        false,
                        None,
                        Some(&ep_part),
                        FUSED_FLAG_META,
                    );
                }
                for k in 0..64 {
                    let sk = &particles.slots[k];
                    let actor = sk.state.current_seat;
                    let olen = p_lens[k] as usize;
                    let row = &p_obs[k * seq_cap..k * seq_cap + seq_cap];
                    let p_len = sk.static_prefix_slice().len();
                    let d_len = sk.decision_buf.len();
                    if p_len + d_len + 2 < seq_cap {
                        let (ha, hb) = sk.history_slices_from(0);
                        let mut full_hist = Vec::with_capacity(ha.len() + hb.len());
                        full_hist.extend_from_slice(ha);
                        full_hist.extend_from_slice(hb);
                        let gt = encode_episode_observation(
                            &sgs_rule,
                            &sk.state,
                            &full_hist,
                            &[],
                            Some(actor),
                            &sk.perm,
                            Some(seq_cap),
                        );
                        assert_eq!(
                            &row[..olen],
                            gt.sequence_tokens.as_slice(),
                            "shared+local history cache mismatch on particle={} step={} seq_cap={}",
                            k,
                            step_p,
                            seq_cap
                        );
                    }
                }
            }
        }
    }
}
