//! Zero-Copy C-ABI & Batch Tensor Rollout Bridge (`libunigame_vm` `cdylib` + Rust `BatchEnv`).
//!
//! Packs `|V| = 1024` closed-vocabulary observation token sequences, segment lengths,
//! Transformer hidden-state anchor indices, candidate action descriptors, hierarchical macro
//! buckets, deterministic 64-bit `InfoSetKey` / `ActionSignature` metadata, omniscient Sinkhorn
//! belief supervision matrices, 64-dim `Fast Leaf Head` state vectors, `UGST` binary state
//! snapshots, and zero-sum payoffs directly into caller-owned contiguous buffers across `B`
//! parallel episodes via `rayon` with ZERO per-step heap allocations and ZERO domain priors.

use std::path::Path;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use rayon::prelude::*;

use crate::bytecode::{decode_state_bytes, encode_state_bytes, encode_ugbc_bytes};
use crate::compiler::{CompiledBlockKind, CompiledRule, BLOCK_HALT};
use crate::ir::{KeeperMicroOp, MAX_SEATS, MAX_TYPES};
use crate::machine::{legal_actions, new_episode, step, step_fast};
use crate::simd_ops::FastRng;
use crate::snapshot::{action_signature, compute_infoset_key, resample_hidden_for_observer};
use crate::state::{ActionOp, PendingMode, VmAction, VmState};
use crate::tokenizer::{
    encode_action_tokens_into, encode_belief_ground_truth, encode_decision_frame_into,
    encode_fast_leaf_features, encode_fast_leaf_features_delta, encode_history_step,
    encode_history_step_into, encode_nonneg_int, encode_static_prefix,
    encode_value_symlog51_twohot, DecisionFrameAnchors, SymmetryPermuter, TokenHistoryStep,
    BELIEF_NUM_CONTAINERS, FAST_LEAF_FEATURE_DIM, MAX_ACTION_TOKENS, TOK_HISTORY_TRUNCATED,
    TOK_SEC_HISTORY,
};
use crate::ts_frontend::{compile_rule_bytes, compile_rule_source, compile_ts_file};

pub const ACTION_TOKEN_STRIDE: usize = MAX_ACTION_TOKENS;

/// Step did not transition into a new terminal state on this tick.
pub const TERM_NONE: u8 = 0;
/// Episode reached normal termination (`SetTerminal` or `BLOCK_HALT`) on this tick.
pub const TERM_NORMAL: u8 = 1;
/// Episode was force-terminated on this tick due to hitting `max_steps_guard`.
pub const TERM_TRUNCATED_MAX_STEPS: u8 = 2;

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
    let mut stack_bits = [0u64; 64];
    let mut heap_bits: Vec<u64> = if total > 4096 {
        vec![0u64; total.div_ceil(64)]
    } else {
        Vec::new()
    };

    let is_chosen = |idx: usize, sbits: &[u64; 64], hbits: &[u64]| -> bool {
        let w = idx >> 6;
        let b = 1u64 << (idx & 63);
        if hbits.is_empty() {
            (sbits[w] & b) != 0
        } else {
            (hbits[w] & b) != 0
        }
    };

    let try_pick = |idx: usize,
                    sbits: &mut [u64; 64],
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

struct EnvSlot {
    state: VmState,
    history: Vec<TokenHistoryStep>,
    legal_cache: Vec<VmAction>,
    selected_action_indices: Vec<u16>,
    perm: SymmetryPermuter,
    static_prefix: Vec<u16>,
    decision_buf: Vec<u16>,
    anchors_cache: DecisionFrameAnchors,
    step_tok_buf: Vec<u16>,
    step_spans: Vec<(u32, u16)>,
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
        rule: &CompiledRule,
        seed: u64,
        max_actions: usize,
        permute_symmetry: bool,
    ) -> Self {
        let st = new_episode(rule, seed);
        let perm = SymmetryPermuter::from_seed(rule, seed, permute_symmetry);
        let static_prefix = encode_static_prefix(rule, &perm);
        let mut legal_cache = Vec::with_capacity(64);
        let mut selected_action_indices = Vec::with_capacity(max_actions.min(256));
        if !st.is_terminal() {
            legal_actions(rule, &st, &mut legal_cache);
            let sseed = Self::action_sample_seed(&st, legal_cache.len());
            select_stratified_legal_actions(
                &legal_cache,
                max_actions,
                sseed,
                &mut selected_action_indices,
            );
        }
        let init_actor = st.current_seat;
        Self {
            state: st,
            history: Vec::with_capacity(128),
            legal_cache,
            selected_action_indices,
            perm,
            static_prefix,
            decision_buf: Vec::with_capacity(256),
            anchors_cache: DecisionFrameAnchors::default(),
            step_tok_buf: Vec::with_capacity(1024),
            step_spans: Vec::with_capacity(128),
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

    fn reset_seeded(
        &mut self,
        rule: &CompiledRule,
        seed: u64,
        max_actions: usize,
        permute_symmetry: bool,
    ) {
        self.state = new_episode(rule, seed);
        self.history.clear();
        self.perm = SymmetryPermuter::from_seed(rule, seed, permute_symmetry);
        self.static_prefix = encode_static_prefix(rule, &self.perm);
        self.refresh_legal_actions(rule, max_actions);
        self.prev_actor = self.state.current_seat;
        self.terminal_emitted = false;
        self.last_decision_valid = false;
    }

    #[inline]
    fn refresh_legal_actions(&mut self, rule: &CompiledRule, max_actions: usize) {
        self.legal_cache.clear();
        self.selected_action_indices.clear();
        if !self.state.is_terminal() {
            legal_actions(rule, &self.state, &mut self.legal_cache);
            let sseed = Self::action_sample_seed(&self.state, self.legal_cache.len());
            select_stratified_legal_actions(
                &self.legal_cache,
                max_actions,
                sseed,
                &mut self.selected_action_indices,
            );
        }
    }

    fn encode_obs_row(&mut self, rule: &CompiledRule, seq_cap: usize, obs_row: &mut [u16]) -> u16 {
        let actor = self.state.current_seat;
        let obs_seat = Some(actor);
        encode_decision_frame_into(
            rule,
            &self.state,
            obs_seat,
            &self.perm,
            &mut self.decision_buf,
            &mut self.anchors_cache,
        );
        let p_len = self.static_prefix.len();
        let d_len = self.decision_buf.len();

        obs_row.fill(0);
        let cur_gen = self.state.redeal_count;
        self.step_tok_buf.clear();
        self.step_spans.clear();
        for ev in self.history.iter().filter(|e| e.redeal_gen == cur_gen) {
            let start = self.step_tok_buf.len();
            encode_history_step(
                ev,
                obs_seat,
                self.state.num_seats,
                &self.perm,
                &mut self.step_tok_buf,
            );
            let len = self.step_tok_buf.len() - start;
            self.step_spans.push((start as u32, len as u16));
        }

        let raw_hist: usize = 1 + self.step_tok_buf.len();
        let mut cursor = 0usize;

        if p_len + d_len + 2 >= seq_cap {
            let take_p = p_len.min(seq_cap.saturating_sub(d_len));
            obs_row[..take_p].copy_from_slice(&self.static_prefix[..take_p]);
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
            obs_row[..p_len].copy_from_slice(&self.static_prefix);
            cursor += p_len;
            obs_row[cursor] = TOK_SEC_HISTORY;
            cursor += 1;
            let ntp_start = cursor;
            let h_tok_len = self.step_tok_buf.len();
            obs_row[cursor..cursor + h_tok_len].copy_from_slice(&self.step_tok_buf);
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
            obs_row[..p_len].copy_from_slice(&self.static_prefix);
            cursor += p_len;
            let h_start = cursor;
            let mut ntp_start_opt: Option<usize> = None;
            if budget >= 3 {
                let avail_tail = budget - 3;
                let mut used = 0usize;
                let mut start_idx = self.step_spans.len();
                for i in (0..self.step_spans.len()).rev() {
                    let clen = self.step_spans[i].1 as usize;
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
                if start_idx < self.step_spans.len() {
                    ntp_start_opt = Some(cursor);
                    let byte_off = self.step_spans[start_idx].0 as usize;
                    let tail_slice = &self.step_tok_buf[byte_off..];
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
        self.last_decision_valid = true;
        cursor as u16
    }
}

/// Parallel multi-episode vectorized environment writing directly into contiguous tensor slices.
pub struct BatchEnv {
    rule: Arc<CompiledRule>,
    slots: Vec<EnvSlot>,
    base_seed: AtomicU64,
    max_seq_len: usize,
    max_actions: usize,
    permute_symmetry: bool,
}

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
        let slots: Vec<EnvSlot> = (0..b)
            .into_par_iter()
            .map(|i| {
                let seed = mix_seed(base_seed, i as u64, 0);
                EnvSlot::new_seeded(&rule, seed, act_cap, permute_symmetry)
            })
            .collect();
        Self {
            rule,
            slots,
            base_seed: AtomicU64::new(base_seed),
            max_seq_len: seq_cap,
            max_actions: act_cap,
            permute_symmetry,
        }
    }

    #[inline]
    pub fn batch_size(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    #[inline]
    pub fn max_actions(&self) -> usize {
        self.max_actions
    }

    pub fn reset(&mut self, base_seed: u64) {
        self.base_seed.store(base_seed, Ordering::Relaxed);
        let rule = &self.rule;
        let act_cap = self.max_actions;
        let permute = self.permute_symmetry;
        self.slots.par_iter_mut().enumerate().for_each(|(i, slot)| {
            let seed = mix_seed(base_seed, i as u64, 0);
            slot.reset_seeded(rule, seed, act_cap, permute);
            slot.episode_id = 0;
            slot.last_event_tokens.fill(0);
            slot.last_event_len = 0;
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

        let rule = &self.rule;
        self.slots
            .par_iter_mut()
            .zip(out_obs_tokens[..b * seq_cap].par_chunks_mut(seq_cap))
            .zip(out_obs_lens[..b].par_iter_mut())
            .zip(out_action_tokens[..b * act_row_elems].par_chunks_mut(act_row_elems))
            .zip(out_action_token_lens[..b * act_cap].par_chunks_mut(act_cap))
            .zip(out_legal_mask[..b * act_cap].par_chunks_mut(act_cap))
            .zip(out_num_legal[..b].par_iter_mut())
            .zip(out_current_seat[..b].par_iter_mut())
            .for_each(
                |(
                    ((((((slot, obs_row), obs_len_out), act_tok_row), act_len_row), mask_row), n_leg_out),
                    seat_out,
                )| {
                    if slot.legal_cache.is_empty() && !slot.state.is_terminal() {
                        slot.refresh_legal_actions(rule, act_cap);
                    }
                    let actor = slot.state.current_seat;
                    *seat_out = actor;
                    let obs_seat = Some(actor);
                    *obs_len_out = slot.encode_obs_row(rule, seq_cap, obs_row);

                    let n_leg = slot.selected_action_indices.len().min(act_cap);
                    *n_leg_out = n_leg as u16;
                    for a_idx in 0..n_leg {
                        mask_row[a_idx] = 1;
                        let real_idx = (slot.selected_action_indices[a_idx] as usize)
                            .min(slot.legal_cache.len() - 1);
                        let base = a_idx * ACTION_TOKEN_STRIDE;
                        let dst_arr: &mut [u16; ACTION_TOKEN_STRIDE] = (&mut act_tok_row
                            [base..base + ACTION_TOKEN_STRIDE])
                            .try_into()
                            .unwrap();
                        let tok_len = encode_action_tokens_into(
                            &slot.legal_cache[real_idx],
                            obs_seat,
                            slot.state.num_seats,
                            &slot.perm,
                            dst_arr,
                        );
                        act_len_row[a_idx] = tok_len;
                        let tl = tok_len as usize;
                        if tl < ACTION_TOKEN_STRIDE {
                            dst_arr[tl..ACTION_TOKEN_STRIDE].fill(0);
                        }
                    }
                    if n_leg < act_cap {
                        mask_row[n_leg..act_cap].fill(0);
                        act_len_row[n_leg..act_cap].fill(0);
                        act_tok_row[n_leg * ACTION_TOKEN_STRIDE..].fill(0);
                    }
                },
            );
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
        let seq_cap = self.max_seq_len;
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

        let rule = &self.rule;
        self.slots
            .par_iter_mut()
            .zip(out_prefix_lens[..b].par_iter_mut())
            .zip(out_history_lens[..b].par_iter_mut())
            .zip(out_decision_lens[..b].par_iter_mut())
            .zip(out_history_ntp_starts[..b].par_iter_mut())
            .zip(out_history_ntp_ends[..b].par_iter_mut())
            .zip(out_seat_anchor_pos[..b * MAX_SEATS].par_chunks_mut(MAX_SEATS))
            .zip(out_hidden_zone_anchor_pos[..b * 3].par_chunks_mut(3))
            .zip(out_action_macro_buckets[..b * act_cap].par_chunks_mut(act_cap))
            .zip(out_action_declared_keys[..b * act_cap].par_chunks_mut(act_cap))
            .zip(out_action_signatures[..b * act_cap].par_chunks_mut(act_cap))
            .zip(out_infoset_keys[..b].par_iter_mut())
            .zip(out_choice_factors[..b].par_iter_mut())
            .for_each(
                |(
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                ((((slot, p_out), h_out), d_out), ntp_s_out),
                                                ntp_e_out,
                                            ),
                                            seat_anc_row,
                                        ),
                                        hz_anc_row,
                                    ),
                                    macro_row,
                                ),
                                dkey_row,
                            ),
                            sig_row,
                        ),
                        ikey_out,
                    ),
                    cf_out,
                )| {
                    if slot.legal_cache.is_empty() && !slot.state.is_terminal() {
                        slot.refresh_legal_actions(rule, act_cap);
                    }
                    if !slot.last_decision_valid {
                        let mut dummy = vec![0u16; seq_cap];
                        let _ = slot.encode_obs_row(rule, seq_cap, &mut dummy);
                    }

                    *p_out = slot.last_prefix_len;
                    *h_out = slot.last_history_len;
                    *d_out = slot.last_decision_len;
                    *ntp_s_out = slot.last_history_ntp_start;
                    *ntp_e_out = slot.last_history_ntp_end;

                    let d_start = slot.last_decision_start as usize;
                    let d_taken = slot.last_decision_len as usize;

                    for (r, dst) in seat_anc_row.iter_mut().enumerate() {
                        let rel = slot.anchors_cache.seat_rel_offsets[r];
                        if rel >= 0 && (rel as usize) < d_taken {
                            *dst = (d_start + rel as usize) as i16;
                        } else {
                            *dst = -1;
                        }
                    }
                    for (z, dst) in hz_anc_row.iter_mut().enumerate() {
                        let rel = slot.anchors_cache.hidden_zone_rel_offsets[z];
                        if rel >= 0 && (rel as usize) < d_taken {
                            *dst = (d_start + rel as usize) as i16;
                        } else {
                            *dst = -1;
                        }
                    }

                    let total_leg = slot.legal_cache.len();
                    *cf_out = total_leg.min(u16::MAX as usize) as u16;
                    let n_leg = slot.selected_action_indices.len().min(act_cap);
                    for a_idx in 0..n_leg {
                        let real_idx = (slot.selected_action_indices[a_idx] as usize)
                            .min(slot.legal_cache.len() - 1);
                        let act = &slot.legal_cache[real_idx];
                        macro_row[a_idx] = act.macro_bucket;
                        dkey_row[a_idx] = act.declared_key;
                        sig_row[a_idx] = action_signature(act);
                    }
                    if n_leg < act_cap {
                        macro_row[n_leg..act_cap].fill(0);
                        dkey_row[n_leg..act_cap].fill(0);
                        sig_row[n_leg..act_cap].fill(0);
                    }
                    *ikey_out = compute_infoset_key(rule, &slot.state, slot.state.current_seat);
                },
            );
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

        let rule = &self.rule;
        self.slots
            .par_iter()
            .zip(out_belief_targets[..b * mat_stride].par_chunks_mut(mat_stride))
            .zip(out_hidden_capacities[..b * BELIEF_NUM_CONTAINERS].par_chunks_mut(BELIEF_NUM_CONTAINERS))
            .zip(out_unseen_counts[..b * MAX_TYPES].par_chunks_mut(MAX_TYPES))
            .for_each(|(((slot, mat_row), cap_row), uns_row)| {
                encode_belief_ground_truth(
                    rule,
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
        let rule = &self.rule;
        let n_seats = rule.spec.num_seats.max(1);
        self.slots
            .par_iter()
            .zip(out_leaf_deltas[..b * FAST_LEAF_FEATURE_DIM].par_chunks_mut(FAST_LEAF_FEATURE_DIM))
            .for_each(|(slot, feat_row)| {
                let obs = if observer_seat >= 0 {
                    (observer_seat as u8).min(n_seats - 1)
                } else {
                    slot.state.current_seat.min(n_seats - 1)
                };
                encode_fast_leaf_features_delta(rule, &slot.state, root_st, obs, feat_row);
            });
    }

    /// Exports observer-projected 64-dim normalized `f32` state delta features across all `B` slots
    /// for `< 0.5M` `Fast Leaf Head` distillation & rapid leaf evaluation.
    pub fn encode_leaf_features_into(&self, out_leaf_features: &mut [f32]) {
        let b = self.slots.len();
        assert!(out_leaf_features.len() >= b * FAST_LEAF_FEATURE_DIM);
        let rule = &self.rule;
        self.slots
            .par_iter()
            .zip(out_leaf_features[..b * FAST_LEAF_FEATURE_DIM].par_chunks_mut(FAST_LEAF_FEATURE_DIM))
            .for_each(|(slot, feat_row)| {
                encode_fast_leaf_features(rule, &slot.state, slot.state.current_seat, feat_row);
            });
    }

    /// Serializes `slot_idx`'s hot `VmState` into a conservation-checked `UGST` binary snapshot.
    pub fn save_slot_bytes(&self, slot_idx: usize) -> Vec<u8> {
        let slot = &self.slots[slot_idx.min(self.slots.len() - 1)];
        encode_state_bytes(&self.rule, &slot.state)
    }

    /// Restores `slot_idx`'s hot `VmState` from a `UGST` binary snapshot and refreshes `legal_cache`.
    pub fn load_slot_bytes(&mut self, slot_idx: usize, bytes: &[u8]) -> Result<(), String> {
        let idx = slot_idx.min(self.slots.len() - 1);
        let restored = decode_state_bytes(&self.rule, bytes)?;
        let act_cap = self.max_actions;
        let slot = &mut self.slots[idx];
        slot.state = restored;
        slot.history.clear();
        slot.prev_actor = slot.state.current_seat;
        slot.terminal_emitted = slot.state.is_terminal();
        slot.last_event_tokens.fill(0);
        slot.last_event_len = 0;
        slot.refresh_legal_actions(&self.rule, act_cap);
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

        let rule = &self.rule;
        let act_cap = self.max_actions;
        let base_seed = self.base_seed.load(Ordering::Relaxed);
        let permute = self.permute_symmetry;
        let unit_stake_i64 = rule.spec.money.ante.max(1);
        let unit_stake_f32 = unit_stake_i64 as f32;

        self.slots
            .par_iter_mut()
            .enumerate()
            .zip(out_rewards[..b * MAX_SEATS].par_chunks_mut(MAX_SEATS))
            .zip(out_dones[..b].par_iter_mut())
            .zip(out_winning_group[..b].par_iter_mut())
            .zip(out_episode_ids[..b].par_iter_mut())
            .zip(out_prev_actors[..b].par_iter_mut())
            .zip(out_terminal_flags[..b].par_iter_mut())
            .zip(out_last_event_tokens[..b * ACTION_TOKEN_STRIDE].par_chunks_mut(ACTION_TOKEN_STRIDE))
            .zip(out_last_event_lens[..b].par_iter_mut())
            .zip(out_value_bucket_lo[..b * MAX_SEATS].par_chunks_mut(MAX_SEATS))
            .zip(out_value_bucket_hi[..b * MAX_SEATS].par_chunks_mut(MAX_SEATS))
            .zip(out_value_bucket_hi_weight[..b * MAX_SEATS].par_chunks_mut(MAX_SEATS))
            .zip(out_unit_stakes[..b].par_iter_mut())
            .for_each(
                |(
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (
                                                    ((((i, slot), rew_row), done_out), wg_out),
                                                    ep_id_out,
                                                ),
                                                prev_actor_out,
                                            ),
                                            term_flag_out,
                                        ),
                                        last_ev_row,
                                    ),
                                    last_ev_len_out,
                                ),
                                val_lo_row,
                            ),
                            val_hi_row,
                        ),
                        val_w_row,
                    ),
                    unit_stake_out,
                )| {
                    let acted_ep_id = slot.episode_id;
                    let mut acted_seat = slot.state.current_seat;
                    rew_row.fill(0.0);
                    val_lo_row.fill(25);
                    val_hi_row.fill(25);
                    val_w_row.fill(0.0);
                    *unit_stake_out = unit_stake_f32;

                    if !slot.state.is_terminal() {
                        if slot.legal_cache.is_empty() {
                            slot.refresh_legal_actions(rule, act_cap);
                        }
                        slot.last_event_tokens.fill(0);
                        slot.last_event_len = 0;

                        if !slot.selected_action_indices.is_empty() && !slot.legal_cache.is_empty()
                        {
                            let sel_pos = (action_indices[i] as usize)
                                .min(slot.selected_action_indices.len() - 1);
                            let real_idx = (slot.selected_action_indices[sel_pos] as usize)
                                .min(slot.legal_cache.len() - 1);
                            let act = slot.legal_cache[real_idx];
                            acted_seat = act.actor;
                            let h_ev = TokenHistoryStep::record_before_step(rule, &slot.state, act);
                            slot.history.push(h_ev);
                            let _ = step_fast(rule, &mut slot.state, act, None);

                            let next_obs = if slot.state.is_terminal() {
                                None
                            } else {
                                Some(slot.state.current_seat)
                            };
                            slot.last_event_len = encode_history_step_into(
                                &h_ev,
                                next_obs,
                                slot.state.num_seats,
                                &slot.perm,
                                &mut slot.last_event_tokens,
                            );
                        } else {
                            slot.state.pending_mode = PendingMode::Terminal;
                        }
                        slot.prev_actor = acted_seat;
                        last_ev_row.copy_from_slice(&slot.last_event_tokens);
                        *last_ev_len_out = slot.last_event_len;
                    } else {
                        acted_seat = slot.prev_actor;
                        slot.last_event_tokens.fill(0);
                        slot.last_event_len = 0;
                        last_ev_row.fill(0);
                        *last_ev_len_out = 0;
                    }

                    *ep_id_out = acted_ep_id;
                    *prev_actor_out = acted_seat;

                    let is_done = slot.state.is_terminal();
                    *done_out = u8::from(is_done);
                    *wg_out = slot.state.winning_group;

                    if is_done && !slot.terminal_emitted {
                        let is_normal_halt_blk = rule
                            .bytecode
                            .get(slot.state.block_pc as usize)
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
                        *term_flag_out = if slot.state.step_count >= rule.spec.max_steps_guard
                            && !is_normal_halt_blk
                        {
                            TERM_TRUNCATED_MAX_STEPS
                        } else {
                            TERM_NORMAL
                        };

                        let n_seats = (slot.state.num_seats as usize).min(MAX_SEATS);
                        for s in 0..n_seats {
                            let nd = slot.state.money.net_delta[s];
                            rew_row[s] = nd as f32;
                            let (lo, hi, w) = encode_value_symlog51_twohot(nd, unit_stake_i64);
                            val_lo_row[s] = lo;
                            val_hi_row[s] = hi;
                            val_w_row[s] = w;
                        }
                        slot.terminal_emitted = true;

                        if auto_reset {
                            let next_ep = slot.episode_id.wrapping_add(1);
                            slot.episode_id = next_ep;
                            let seed = mix_seed(base_seed, i as u64, next_ep);
                            slot.reset_seeded(rule, seed, act_cap, permute);
                        } else {
                            slot.legal_cache.clear();
                            slot.selected_action_indices.clear();
                        }
                    } else if is_done {
                        *term_flag_out = TERM_NONE;
                        slot.legal_cache.clear();
                        slot.selected_action_indices.clear();
                    } else {
                        *term_flag_out = TERM_NONE;
                        slot.refresh_legal_actions(rule, act_cap);
                    }
                    slot.last_decision_valid = false;
                },
            );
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
        let rule = &self.rule;
        let act_cap = self.max_actions;
        let n_seats = rule.spec.num_seats;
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
                let mut legal_cache = Vec::with_capacity(64);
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
                EnvSlot {
                    state: st,
                    history: src.history.clone(),
                    legal_cache,
                    selected_action_indices,
                    perm: src.perm.clone(),
                    static_prefix: src.static_prefix.clone(),
                    decision_buf: Vec::with_capacity(256),
                    anchors_cache: DecisionFrameAnchors::default(),
                    step_tok_buf: Vec::with_capacity(512),
                    step_spans: Vec::with_capacity(64),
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
            rule: Arc::clone(&self.rule),
            slots,
            base_seed: AtomicU64::new(base_seed),
            max_seq_len: self.max_seq_len,
            max_actions: self.max_actions,
            permute_symmetry: self.permute_symmetry,
        }
    }

    /// Runs parallel native C-speed random rollouts across all `B` slots up to `max_steps`
    /// (`0` = `rule.spec.max_steps_guard`), writing `out_rewards [B * MAX_SEATS]`,
    /// `out_steps [B]`, and `out_winning_group [B]` without Python round-trip overhead.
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

        let rule = &self.rule;
        let act_cap = self.max_actions;
        let cap_steps = if max_steps == 0 {
            rule.spec.max_steps_guard as u32
        } else {
            max_steps
        };

        self.slots
            .par_iter_mut()
            .enumerate()
            .zip(out_rewards[..b * MAX_SEATS].par_chunks_mut(MAX_SEATS))
            .zip(out_steps[..b].par_iter_mut())
            .zip(out_winning_group[..b].par_iter_mut())
            .for_each(|((((i, slot), rew_row), steps_out), wg_out)| {
                let mut rng =
                    FastRng::from_seed(mix_seed(base_seed, i as u64, slot.state.rng_state));
                let mut taken = 0u32;
                while !slot.state.is_terminal() && taken < cap_steps {
                    slot.legal_cache.clear();
                    legal_actions(rule, &slot.state, &mut slot.legal_cache);
                    if slot.legal_cache.is_empty() {
                        break;
                    }
                    let pick = rng.next_bounded(slot.legal_cache.len());
                    let act = slot.legal_cache[pick];
                    let _ = step(rule, &mut slot.state, act);
                    taken += 1;
                }
                slot.refresh_legal_actions(rule, act_cap);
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
        crate::bytecode::verify_bytecode_static(&handle.inner)
            .map(|r| r.checksum64)
            .unwrap_or(0)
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
        match decode_state_bytes(&env.rule, raw) {
            Ok(root_st) => {
                env.extract_leaf_deltas_into(observer_seat, Some(&root_st), out_slice);
                true
            }
            Err(e) => {
                write_err_buf(&e, err_buf, err_cap);
                false
            }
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
