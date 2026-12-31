//! Pure-Integer Closed-Vocabulary (`|V| = 1024`, `u16`) Model Tokenizer & Symmetry Permuter.
//!
//! Guarantees **ZERO text / game-prior leakage** into `UniCardLM`:
//! - Never reads `RuleSpec.title`, `CardDef.label` (`"3/4/J/Q/K"`, `"万/筒/条"`), `Pattern.name`, or `Block.id`.
//! - Maps all card types `0..K` (`K <= 128`) through a per-episode seeded random bijection
//!   (`SymmetryPermuter`) over `0..128` AND randomly permutes distinct non-negative `group` IDs,
//!   sorting card-definition rows and multiset `(card_tok, count)` pairs by permuted `card_tok`
//!   so positional order leaks zero original `CardDef.id` identity.
//! - Encodes 3-part episode sequences `[Static Rule/Card Prefix] + [FOSG Event Stream] + [Current Decision Frame]`
//!   with configurable `max_seq_len: Option<usize>` (default `Some(2048)`), strictly preserving 100% of
//!   the Static Prefix and Current Decision Frame while sliding only the oldest step events.

use serde::{Deserialize, Serialize};

use crate::compiler::{CompiledBlockKind, CompiledRule, CompiledSchedule, CompiledYieldDomain, BLOCK_HALT};
use crate::ir::{
    AttachmentSpec, BlockKind, BoxAddr, BoxVisSpec, CountSource, GroupRemap, GuardCond,
    InitialActorPolicy, ItemSelector, ItemTargetRule, KeeperMicroOp, MarkerWildSpec,
    PartitionMode, PartitionPatternSpec, PlayerScheduleMode, RandomMicroOp, RankRemap, SeatRef,
    SeatTarget, SelectorExtremum, SiteFilter, SiteSource, SubsetPatternKind, TargetBoxCond,
    TargetSeatScope, VarOperand, WildSelector, YieldDomain, YieldSchedule, MAX_REGS, MAX_SEATS, MAX_TYPES,
};
use crate::machine_automaton::{resolve_box_addr, resolve_vis_mask};
use crate::simd_ops::FastRng;
use crate::state::{
    zone_seat_box, zone_seat_private, zone_seat_public, ActionOp, PendingMode, VmAction, VmState,
    MAX_SEAT_REGS, MEM_ACTIVE_SUBSET, MEM_LAST_SINGLE, ZONE_AUX0, ZONE_AUX1, ZONE_PUBLIC,
    ZONE_SOURCE,
};

/// Closed model vocabulary size (`0 .. 1024`). Every emitted token strictly satisfies `tok < 1024`.
pub const VOCAB_SIZE: u16 = 1024;
/// Default sliding-window sequence ceiling (`2048` tokens; `None` disables truncation).
pub const DEFAULT_MAX_SEQ_LEN: usize = 2048;
/// Zero-truncation upper bound for a single encoded candidate action or step event (`<= 39` for 14 pairs).
pub const MAX_ACTION_TOKENS: usize = 40;

// ============================================================================
// Closed Vocabulary Layout (`0 ..= 1023`)
// ============================================================================

/// `0 ..= 127` (128 slots): Anonymous per-episode permuted card tokens `CARD_0 .. CARD_127`.
pub const TOK_CARD_BASE: u16 = 0;
pub const TOK_CARD_MAX: u16 = 127;

/// `128 ..= 512` (385 slots): Exact lossless non-negative integers `0 ..= 384`.
pub const TOK_INT_POS_BASE: u16 = 128;
pub const MAX_EXACT_POS_INT: i32 = 384;

/// `513 ..= 544` (32 slots): Exact signed negative integers `-32 ..= -1` (`tok = 545 + n`).
pub const TOK_INT_NEG_BASE: u16 = 513;
pub const MIN_EXACT_NEG_INT: i32 = -32;

/// `545 ..= 639` (95 slots): Symmetric log-scale `Money` / stake / pot / ratio buckets.
pub const TOK_MONEY_ZERO: u16 = 545;
/// `546 ..= 577` (32 slots): Positive log2 magnitude buckets `floor(log2(v))` (`1 .. >=2^31`).
pub const TOK_MONEY_POS_LOG_BASE: u16 = 546;
/// `578 ..= 609` (32 slots): Negative log2 magnitude buckets `floor(log2(|v|))` (`-1 .. <=-2^31`).
pub const TOK_MONEY_NEG_LOG_BASE: u16 = 578;
/// `610 ..= 639` (30 slots): Stack/pot relative ratio buckets (`0.0x .. >=64.0x`).
pub const TOK_RATIO_BUCKET_BASE: u16 = 610;

// `640 ..= 831` (192 slots): Structured Grammar, 7-Block RISC/VPU IR Opcodes, Anchors & Actions.
pub const TOK_BOS_PROGRAM: u16 = 640;
pub const TOK_SEC_CARDS: u16 = 641;
pub const TOK_CARD_DEF: u16 = 642;
pub const TOK_SEC_ZONES: u16 = 643;
pub const TOK_SEC_MONEY: u16 = 644;
pub const TOK_SEC_PATTERNS: u16 = 645;
pub const TOK_SEC_BLOCKS: u16 = 646;
pub const TOK_EOS_STATIC_PREFIX: u16 = 647;
pub const TOK_SEC_HISTORY: u16 = 648;
pub const TOK_HISTORY_TRUNCATED: u16 = 649;
pub const TOK_EVT_STEP: u16 = 650;
pub const TOK_SEC_DECISION: u16 = 651;
pub const TOK_EOS_DECISION: u16 = 652;
pub const TOK_BOS_ACTION: u16 = 653;
pub const TOK_EOS_ACTION: u16 = 654;
pub const TOK_HIDDEN_CARD: u16 = 655;

pub const TOK_PART_INDEPENDENT: u16 = 656;
pub const TOK_PART_ALT_PAIRS: u16 = 657;
pub const TOK_PART_DYN_PIVOT: u16 = 658;
pub const TOK_WILD_NONE: u16 = 659;
pub const TOK_WILD_FIXED: u16 = 660;
pub const TOK_WILD_GRP_REG: u16 = 661;
pub const TOK_WILD_RANK_REG: u16 = 662;
pub const TOK_WILD_MARKER_REVEAL: u16 = 663;
pub const TOK_REMAP_NONE: u16 = 664;
pub const TOK_REMAP_RANK_REG: u16 = 665;
pub const TOK_INIT_ACTOR_RANDOM: u16 = 666;
pub const TOK_INIT_ACTOR_FIXED: u16 = 667;
pub const TOK_INIT_ACTOR_HOLDER: u16 = 668;
pub const TOK_MONEY_ALLOW_NEG: u16 = 669;
pub const TOK_MONEY_NO_NEG: u16 = 670;
pub const TOK_MONEY_CAP_OWN: u16 = 671;
pub const TOK_MONEY_ANTE_POT: u16 = 672;
pub const TOK_VIS_PUBLIC_ALL: u16 = 673;
pub const TOK_VIS_SHARED_PAIR: u16 = 674;
pub const TOK_VIS_TARGET_ONLY: u16 = 675;
pub const TOK_BOOL_FALSE: u16 = 676;
pub const TOK_BOOL_TRUE: u16 = 677;
pub const TOK_NONE_SENTINEL: u16 = 678;

pub const TOK_PAT_ADJ_CHAIN: u16 = 680;
pub const TOK_PAT_UNIFORM_SCALE: u16 = 681;
pub const TOK_PAT_EXACT_MULTISET: u16 = 682;
pub const TOK_ATTACH_NONE: u16 = 683;
pub const TOK_ATTACH_SINGLE_STEP: u16 = 684;
pub const TOK_ATTACH_TWO_SINGLES: u16 = 685;
pub const TOK_ATTACH_PAIR_STEP: u16 = 686;
pub const TOK_ATTACH_TWO_PAIRS: u16 = 687;
pub const TOK_PART_PAT_CHAIN_TUPLE_PAIR: u16 = 688;
pub const TOK_PART_PAT_UNIFORM_PAIRS: u16 = 689;
pub const TOK_PART_PAT_COVER_DUP: u16 = 690;
pub const TOK_PART_PAT_DISJOINT_COVER: u16 = 691;

pub const TOK_BLK_DEF: u16 = 700;
pub const TOK_BLK_GUARD_JUMP: u16 = 701;
pub const TOK_BLK_HALT: u16 = 710;

pub const TOK_GUARD_PRIOR_LEN: u16 = 712;
pub const TOK_GUARD_SAME_PART: u16 = 713;
pub const TOK_GUARD_PART_CARD: u16 = 714;
pub const TOK_GUARD_SEAT_CARD: u16 = 715;
pub const TOK_GUARD_REG_GE: u16 = 716;
pub const TOK_SEAT_REF_FIXED: u16 = 717;
pub const TOK_SEAT_REF_CURRENT: u16 = 718;
pub const TOK_SEAT_REF_PIVOT: u16 = 719;
pub const TOK_SEAT_REF_PRIOR: u16 = 720;
pub const TOK_SEAT_REF_VAR: u16 = 721;
pub const TOK_CARD_ATTRS: u16 = 722;
pub const TOK_SEAT_REF_ITER: u16 = 723;

pub const TOK_ACT_PASS: u16 = 736;
pub const TOK_ACT_SELECT_OPTION: u16 = 737;
pub const TOK_ACT_TRANSFER_CARDS: u16 = 738;
pub const TOK_ACT_EMIT_SUBSET: u16 = 739;
pub const TOK_ACT_EXPOSE_TUPLE: u16 = 740;
pub const TOK_ACT_DECLARE_PARTITION: u16 = 741;

pub const TOK_MODE_SEQUENTIAL: u16 = 744;
pub const TOK_MODE_SIMUL_BARRIER: u16 = 745;
pub const TOK_MODE_PRIO_INTERRUPT: u16 = 746;
pub const TOK_MODE_TERMINAL: u16 = 747;
pub const TOK_OBS_OMNISCIENT: u16 = 748;
pub const TOK_SELF_PRIVATE_CARDS: u16 = 749;
pub const TOK_UNSEEN_CARD_POOL: u16 = 750;
pub const TOK_PUBLIC_TABLE_CARDS: u16 = 751;
pub const TOK_AUX0_CARDS: u16 = 752;
pub const TOK_MARKER_CARD: u16 = 753;
pub const TOK_ACTIVE_WILD_SET: u16 = 754;
pub const TOK_MEM_ACTIVE_SUBSET: u16 = 755;
pub const TOK_MEM_LAST_SINGLE: u16 = 756;
pub const TOK_GLOBAL_SCALARS: u16 = 757;
pub const TOK_GLOBAL_REGS: u16 = 758;
pub const TOK_SEAT_ANCHOR: u16 = 759;
pub const TOK_SEAT_PUBLIC_CARDS: u16 = 760;
pub const TOK_SEAT_DEDUCED_ELIM: u16 = 761;
pub const TOK_HIDDEN_ZONE_ANCHOR: u16 = 762;

pub const TOK_REL_SELF: u16 = 764;
pub const TOK_REL_ALLY: u16 = 765;
pub const TOK_REL_FOE: u16 = 766;
pub const TOK_REL_UNKNOWN: u16 = 767;

/// `770 ..= 779` (10 slots): Observer-relative seat index `+0 .. +9`.
pub const TOK_REL_SEAT_BASE: u16 = 770;

pub const TOK_SEAT_REG_ANCHOR: u16 = 784;
pub const TOK_TARGET_SEAT_TAG: u16 = 785;
pub const TOK_EFF_GROUP_REMAP: u16 = 788;
pub const TOK_LOCKED_CARD_MASK: u16 = 789;
pub const TOK_BOX_DECL: u16 = 804;
pub const TOK_INIT_SEAT_VAR: u16 = 805;
pub const TOK_GUARD_SEAT_VAR_GE: u16 = 806;
pub const TOK_BLK_KEEPER_OP: u16 = 807;
pub const TOK_BLK_RANDOM_OP: u16 = 808;
pub const TOK_BLK_PLAYER_SELECT: u16 = 809;
pub const TOK_SEAT_BOX2_CARDS: u16 = 810;
pub const TOK_CARRY_VARS: u16 = 811;
pub const TOK_BLK_CALL_SUB: u16 = 812;
pub const TOK_BLK_RET_SUB: u16 = 813;
pub const TOK_BLK_PLAYER_YIELD: u16 = 814;
pub const TOK_GUARD_CMP_VARS: u16 = 815;
pub const TOK_GUARD_SITE_OCC: u16 = 816;
pub const TOK_FRAME_DEPTH_TAG: u16 = 817;
pub const TOK_SEAT_KNOWN_PRIVATE_CARDS: u16 = 818;

/// `832 ..= 1023` (192 slots): Reserved future vocabulary expansion.
pub const TOK_RESERVED_BASE: u16 = 832;

// ============================================================================
// Primitive Scalar & Money Encoders
// ============================================================================

#[inline(always)]
pub fn encode_bool(b: bool) -> u16 {
    if b {
        TOK_BOOL_TRUE
    } else {
        TOK_BOOL_FALSE
    }
}

#[inline(always)]
pub fn encode_nonneg_int(v: u16) -> u16 {
    TOK_INT_POS_BASE + v.min(MAX_EXACT_POS_INT as u16)
}

#[inline(always)]
pub fn encode_signed_int(v: i32) -> u16 {
    if (0..=MAX_EXACT_POS_INT).contains(&v) {
        TOK_INT_POS_BASE + (v as u16)
    } else if (MIN_EXACT_NEG_INT..=-1).contains(&v) {
        (545 + v) as u16
    } else {
        encode_money_log_bucket(v as i64)
    }
}

/// Symmetric log2 bucket encoder in `545 ..= 609` covering `[-2^62, +2^62]` without overflow.
#[inline(always)]
pub fn encode_money_log_bucket(v: i64) -> u16 {
    if v == 0 {
        TOK_MONEY_ZERO
    } else if v > 0 {
        let mag = v as u64;
        let k = (63 - mag.leading_zeros()).min(31) as u16;
        TOK_MONEY_POS_LOG_BASE + k
    } else {
        let mag = v.unsigned_abs();
        let k = (63 - mag.leading_zeros()).min(31) as u16;
        TOK_MONEY_NEG_LOG_BASE + k
    }
}

/// Relative stack-to-unit ratio bucket in `610 ..= 639` (`30` quantized thresholds from `0.0x` to `>=128x`).
#[inline]
pub fn encode_ratio_bucket(numerator: i64, unit_denom: i64) -> u16 {
    if numerator <= 0 || unit_denom <= 0 {
        return TOK_RATIO_BUCKET_BASE;
    }
    // Fixed-point milli-units (`1000 == 1.0x`)
    const THRESH_MILLI: [i64; 29] = [
        50, 100, 150, 200, 330, 500, 750, 1000, 1250, 1500, 2000, 2500, 3000, 4000, 5000, 6000,
        8000, 10000, 12000, 16000, 20000, 24000, 32000, 40000, 48000, 64000, 80000, 96000, 128000,
    ];
    let ratio_milli = (numerator.saturating_mul(1000)) / unit_denom.max(1);
    let mut idx = 0u16;
    for &t in &THRESH_MILLI {
        if ratio_milli >= t {
            idx += 1;
        } else {
            break;
        }
    }
    TOK_RATIO_BUCKET_BASE + idx
}

#[inline(always)]
pub fn encode_action_op(op: ActionOp) -> u16 {
    match op {
        ActionOp::Pass => TOK_ACT_PASS,
        ActionOp::SelectOption => TOK_ACT_SELECT_OPTION,
        ActionOp::TransferCards => TOK_ACT_TRANSFER_CARDS,
        ActionOp::EmitSubset => TOK_ACT_EMIT_SUBSET,
        ActionOp::ExposeTuple => TOK_ACT_EXPOSE_TUPLE,
        ActionOp::DeclarePartition => TOK_ACT_DECLARE_PARTITION,
    }
}

#[inline(always)]
pub fn encode_rel_seat(seat: u8, observer_seat: Option<u8>, num_seats: u8) -> u16 {
    let n = num_seats.max(1);
    let rel = match observer_seat {
        Some(obs) if obs < n => (seat + n - obs) % n,
        _ => seat % n,
    };
    TOK_REL_SEAT_BASE + (rel.min(9) as u16)
}

// ============================================================================
// Per-Episode Symmetry Permuter (Card ID Bijection + Group Permutation)
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct SymmetryPermuter {
    pub seed: u64,
    pub permute_enabled: bool,
    pub card_to_tok: [u16; MAX_TYPES],
    pub tok_to_card: [i16; MAX_TYPES],
    low_group_perm: [u8; 16],
    high_len: u8,
    high_distinct_groups: [i16; MAX_TYPES],
    high_permuted_groups: [i16; MAX_TYPES],
}

impl SymmetryPermuter {
    /// Builds an identity permuter (`card_id -> card_id`, `group -> group`) for static IR inspection.
    pub fn identity(rule: &CompiledRule) -> Self {
        Self::from_seed(rule, 0, false)
    }

    /// Builds a seeded random bijection over `[0..128)` for card tokens AND a collision-free bijection
    /// over `[0..16)` (plus any high `>= 16` distinct groups) for non-negative `group` IDs
    /// strictly on the stack with ZERO heap allocations.
    pub fn from_seed(rule: &CompiledRule, seed: u64, permute_enabled: bool) -> Self {
        let mut pool = [0u16; MAX_TYPES];
        for (i, slot) in pool.iter_mut().enumerate() {
            *slot = i as u16;
        }

        let mut low_active = [0u8; 16];
        let mut low_is_active = [false; 16];
        let mut n_low_active = 0usize;
        let mut high_distinct_groups = [0i16; MAX_TYPES];
        let mut n_high = 0usize;
        for &g in &rule.distinct_groups {
            if (0..16).contains(&g) {
                let gu = g as usize;
                if !low_is_active[gu] {
                    low_is_active[gu] = true;
                    low_active[n_low_active] = g as u8;
                    n_low_active += 1;
                }
            } else if g >= 16 && n_high < MAX_TYPES {
                high_distinct_groups[n_high] = g;
                n_high += 1;
            }
        }
        let mut high_permuted_groups = high_distinct_groups;
        let mut low_group_perm = [0u8; 16];
        for (g, slot) in low_group_perm.iter_mut().enumerate() {
            *slot = g as u8;
        }

        if permute_enabled {
            let mut rng = FastRng::from_seed(seed ^ 0xA5A5_5A5A_F00D_CAFE);
            for i in (1..MAX_TYPES).rev() {
                let j = rng.next_bounded(i + 1);
                pool.swap(i, j);
            }

            let mut active_targets = [0u8; 16];
            for (idx, slot) in active_targets.iter_mut().enumerate().take(n_low_active) {
                *slot = idx as u8;
            }
            if n_low_active > 1 {
                for i in (1..n_low_active).rev() {
                    let j = rng.next_bounded(i + 1);
                    active_targets.swap(i, j);
                }
            }

            let n_low_inactive = 16 - n_low_active;
            let mut inactive_targets = [0u8; 16];
            for (idx, slot) in inactive_targets.iter_mut().enumerate().take(n_low_inactive) {
                *slot = (n_low_active + idx) as u8;
            }
            if n_low_inactive > 1 {
                for i in (1..n_low_inactive).rev() {
                    let j = rng.next_bounded(i + 1);
                    inactive_targets.swap(i, j);
                }
            }

            for idx in 0..n_low_active {
                low_group_perm[low_active[idx] as usize] = active_targets[idx];
            }
            let mut inact_cursor = 0usize;
            for g in 0..16usize {
                if !low_is_active[g] {
                    low_group_perm[g] = inactive_targets[inact_cursor];
                    inact_cursor += 1;
                }
            }

            if n_high > 1 {
                for i in (1..n_high).rev() {
                    let j = rng.next_bounded(i + 1);
                    high_permuted_groups.swap(i, j);
                }
            }
        }

        let mut card_to_tok = [0u16; MAX_TYPES];
        let mut tok_to_card = [-1i16; MAX_TYPES];
        for tid in 0..MAX_TYPES {
            let tok = pool[tid];
            card_to_tok[tid] = tok;
            if tid < rule.num_types {
                tok_to_card[tok as usize] = tid as i16;
            }
        }

        Self {
            seed,
            permute_enabled,
            card_to_tok,
            tok_to_card,
            low_group_perm,
            high_len: n_high as u8,
            high_distinct_groups,
            high_permuted_groups,
        }
    }

    #[inline(always)]
    pub fn card_tok(&self, type_id: u8) -> u16 {
        self.card_to_tok[(type_id as usize) & (MAX_TYPES - 1)]
    }

    #[inline]
    pub fn group_tok(&self, raw_group: i16) -> u16 {
        if raw_group < 0 {
            return encode_signed_int(-1);
        }
        if raw_group < 16 {
            return encode_nonneg_int(self.low_group_perm[raw_group as usize] as u16);
        }
        let hlen = self.high_len as usize;
        if let Ok(idx) = self.high_distinct_groups[..hlen].binary_search(&raw_group) {
            encode_signed_int(self.high_permuted_groups[idx] as i32)
        } else {
            encode_signed_int(raw_group as i32)
        }
    }

    /// Permutes a `u16` group bitmask (`0..16`) losslessly via the bijective `low_group_perm`.
    #[inline]
    pub fn permute_group_mask(&self, raw_mask: u16) -> u16 {
        let mut out = 0u16;
        for g in 0..16usize {
            if (raw_mask & (1u16 << g)) != 0 {
                out |= 1u16 << self.low_group_perm[g];
            }
        }
        out
    }
}

#[inline(always)]
fn push_permuted_group_mask16(perm: &SymmetryPermuter, raw_mask: u16, out: &mut Vec<u16>) {
    let pm = perm.permute_group_mask(raw_mask);
    out.push(encode_nonneg_int(pm & 0xFF));
    out.push(encode_nonneg_int(pm >> 8));
}

// ============================================================================
// FOSG-Safe Step Event History Record
// ============================================================================

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct TokenHistoryStep {
    pub step_num: u16,
    pub block_pc: u8,
    pub redeal_gen: u8,
    pub action: VmAction,
    /// Bit `s` == 1 iff seat `s` observed the exact `action.pairs` card identities of this event.
    pub cards_known_mask: u16,
    /// Bit `s` == 1 iff seat `s` observed the exact `action.param` option (for hidden barriers).
    pub option_known_mask: u16,
}

impl TokenHistoryStep {
    /// Captures the exact FOSG visibility masks of `action` right BEFORE `machine::step` mutates `st`
    /// directly from flat `64B` `CompiledBlock` bytecode (zero AST pointer chasing).
    pub fn record_before_step(rule: &CompiledRule, st_before: &VmState, action: VmAction) -> Self {
        let pub_all = st_before.public_mask_all();
        let pc = (st_before.block_pc as usize).min(rule.bytecode.len().saturating_sub(1));
        let mut cards_known_mask = pub_all;
        let mut option_known_mask = pub_all;

        if let Some(cb) = rule.bytecode.get(pc) {
            match cb.kind {
                CompiledBlockKind::PlayerSelect {
                    mode,
                    from_box,
                    to_box,
                    vis,
                    ..
                } => {
                    let (_, src_owner) =
                        resolve_box_addr(rule, st_before, from_box, Some(action.actor));
                    let (_, dst_owner) =
                        resolve_box_addr(rule, st_before, to_box, Some(action.actor));
                    let base_mask = resolve_vis_mask(st_before, vis, src_owner, dst_owner)
                        | (1u16 << action.actor);
                    if matches!(mode, PlayerScheduleMode::SimultaneousAll)
                        && (st_before.barrier_pending_mask & !(1u16 << action.actor)) != 0
                    {
                        cards_known_mask = 1u16 << action.actor;
                    } else {
                        cards_known_mask = base_mask;
                    }
                }
                CompiledBlockKind::PlayerYield { schedule, domain } => {
                    if matches!(schedule, CompiledSchedule::SimultaneousAll) {
                        let rem_after = st_before.barrier_pending_mask & !(1u16 << action.actor);
                        if rem_after != 0 {
                            option_known_mask = 1u16 << action.actor;
                        }
                    }
                    if let CompiledYieldDomain::BoardSite(bs_idx) = domain {
                        if let Some(bs) = rule.compiled_board_sites.get(bs_idx as usize) {
                            let (_, dst_o) = resolve_box_addr(
                                rule,
                                st_before,
                                bs.target_box,
                                Some(action.actor),
                            );
                            let m = resolve_vis_mask(st_before, bs.vis, Some(action.actor), dst_o)
                                | (1u16 << action.actor);
                            cards_known_mask = m;
                            option_known_mask &= m;
                        }
                    }
                }
                _ => {}
            }
        }

        Self {
            step_num: st_before.step_count + 1,
            block_pc: st_before.block_pc,
            redeal_gen: st_before.redeal_count,
            action,
            cards_known_mask,
            option_known_mask,
        }
    }
}

// ============================================================================
// Part 1: Static Prefix Encoder (Permuted Card Table + 5-Primitive Program IR)
// ============================================================================

pub fn encode_static_prefix(rule: &CompiledRule, perm: &SymmetryPermuter) -> Vec<u16> {
    let mut out = Vec::with_capacity(256 + rule.spec.cards.len() * 9);
    encode_static_prefix_into(rule, perm, &mut out);
    out
}

/// Zero-allocation static rule/card prefix encoder reusing caller-owned `out` buffer capacity.
pub fn encode_static_prefix_into(
    rule: &CompiledRule,
    perm: &SymmetryPermuter,
    out: &mut Vec<u16>,
) {
    out.clear();
    let spec = &rule.spec;

    out.push(TOK_BOS_PROGRAM);
    out.push(encode_nonneg_int(spec.num_seats as u16));
    out.push(match spec.partition_mode {
        PartitionMode::Independent => TOK_PART_INDEPENDENT,
        PartitionMode::AlternatingPairs => TOK_PART_ALT_PAIRS,
        PartitionMode::DynamicPivotVsRest => TOK_PART_DYN_PIVOT,
    });
    out.push(encode_nonneg_int(rule.total_cards));

    // 1. Citizen 1: `Card` table sorted by `permuted card_tok` ascending (zero original-ID positional leak!)
    out.push(TOK_SEC_CARDS);
    let n_cards = spec.cards.len().min(MAX_TYPES);
    out.push(encode_nonneg_int(n_cards as u16));

    let mut order = [(0u16, 0u16); MAX_TYPES];
    for (idx, c) in spec.cards[..n_cards].iter().enumerate() {
        order[idx] = (perm.card_tok(c.id), idx as u16);
    }
    order[..n_cards].sort_unstable_by_key(|&(ctok, _)| ctok);

    for &(ctok, idx) in &order[..n_cards] {
        let c = &spec.cards[idx as usize];
        out.push(TOK_CARD_DEF);
        out.push(ctok);
        out.push(perm.group_tok(c.group));
        out.push(encode_signed_int(c.rank as i32));
        out.push(encode_signed_int(c.coords[0] as i32));
        out.push(encode_signed_int(c.coords[1] as i32));
        out.push(encode_signed_int(c.score as i32));
        out.push(encode_nonneg_int(c.count as u16));
        out.push(encode_nonneg_int(c.back_group as u16));
        if c.attrs != [0, 0, 0, 0] {
            out.push(TOK_CARD_ATTRS);
            for a in c.attrs {
                out.push(encode_signed_int(a as i32));
            }
        }
    }

    // Wildcard & RankRemap selectors
    match &spec.wild_selector {
        WildSelector::None => out.push(TOK_WILD_NONE),
        WildSelector::FixedIds(ids) => {
            out.push(TOK_WILD_FIXED);
            let wn = ids.len().min(MAX_TYPES);
            out.push(encode_nonneg_int(wn as u16));
            let mut wtoks = [0u16; MAX_TYPES];
            for (k, &id) in ids[..wn].iter().enumerate() {
                wtoks[k] = perm.card_tok(id);
            }
            wtoks[..wn].sort_unstable();
            out.extend_from_slice(&wtoks[..wn]);
        }
        WildSelector::MatchGroupAndRankReg { group, reg } => {
            out.push(TOK_WILD_GRP_REG);
            out.push(perm.group_tok(*group));
            out.push(encode_nonneg_int(*reg as u16));
        }
        WildSelector::MatchRankReg { reg } => {
            out.push(TOK_WILD_RANK_REG);
            out.push(encode_nonneg_int(*reg as u16));
        }
    }

    match &spec.rank_remap {
        RankRemap::None => out.push(TOK_REMAP_NONE),
        RankRemap::MatchRankReg { reg, mapped_rank } => {
            out.push(TOK_REMAP_RANK_REG);
            out.push(encode_nonneg_int(*reg as u16));
            out.push(encode_signed_int(*mapped_rank as i32));
        }
    }

    if let GroupRemap::MergeToTarget {
        target_group,
        match_group_reg,
        match_rank_reg,
        fixed_ranks,
        group_rank_boost,
        fixed_rank_base,
        level_rank_base,
    } = &spec.group_remap
    {
        out.push(TOK_EFF_GROUP_REMAP);
        out.push(perm.group_tok(*target_group));
        out.push(match_group_reg.map_or(TOK_NONE_SENTINEL, |r| encode_nonneg_int(r as u16)));
        out.push(match_rank_reg.map_or(TOK_NONE_SENTINEL, |r| encode_nonneg_int(r as u16)));
        out.push(encode_nonneg_int(fixed_ranks.len() as u16));
        for &fr in fixed_ranks {
            out.push(encode_signed_int(fr as i32));
        }
        out.push(encode_signed_int(*group_rank_boost as i32));
        out.push(encode_signed_int(*fixed_rank_base as i32));
        out.push(encode_signed_int(*level_rank_base as i32));
    }

    // 2. Citizen 2: `Zone` Setup
    out.push(TOK_SEC_ZONES);
    out.push(encode_nonneg_int(spec.setup.deal_per_seat));
    out.push(encode_nonneg_int(spec.setup.aux0_cards));
    out.push(encode_nonneg_int(spec.setup.aux1_cards));
    out.push(encode_nonneg_int(spec.setup.source_tail_reserve));
    out.push(encode_nonneg_int(spec.setup.shuffle_cluster_kappa as u16));

    match spec.setup.marker_wild {
        MarkerWildSpec::None => out.push(TOK_WILD_NONE),
        MarkerWildSpec::RevealSourceTopMatchRank {
            cyclic_next,
            min_rank,
            max_rank,
        } => {
            out.push(TOK_WILD_MARKER_REVEAL);
            out.push(encode_bool(cyclic_next));
            out.push(encode_signed_int(min_rank as i32));
            out.push(encode_signed_int(max_rank as i32));
        }
    }

    match spec.setup.initial_actor {
        InitialActorPolicy::Random => out.push(TOK_INIT_ACTOR_RANDOM),
        InitialActorPolicy::FixedSeat(s) => {
            out.push(TOK_INIT_ACTOR_FIXED);
            out.push(encode_nonneg_int(s as u16));
        }
        InitialActorPolicy::HolderOfCard(cid) => {
            out.push(TOK_INIT_ACTOR_HOLDER);
            out.push(perm.card_tok(cid));
        }
    }
    for bd in &spec.setup.boxes {
        out.push(TOK_BOX_DECL);
        out.push(encode_nonneg_int(bd.slot as u16));
        out.push(encode_bool(bd.per_seat));
        out.push(encode_nonneg_int(bd.sites as u16));
        out.push(encode_bool(bd.ordered));
        encode_box_vis(bd.vis_exist, out);
        encode_box_vis(bd.vis_identity, out);
        out.push(encode_nonneg_int(bd.edges.len() as u16));
        out.push(encode_nonneg_int(bd.rays.len() as u16));
    }
    for sv in &spec.setup.init_seat_vars {
        out.push(TOK_INIT_SEAT_VAR);
        encode_seat_target(sv.target, out);
        out.push(encode_nonneg_int(sv.reg as u16));
        out.push(encode_signed_int(sv.val));
        encode_box_vis(sv.vis, out);
    }
    if !spec.setup.carry_global_vars.is_empty() || !spec.setup.carry_seat_vars.is_empty() {
        out.push(TOK_CARRY_VARS);
        out.push(encode_nonneg_int(spec.setup.carry_global_vars.len() as u16));
        for &r in &spec.setup.carry_global_vars {
            out.push(encode_nonneg_int(r as u16));
        }
        out.push(encode_nonneg_int(spec.setup.carry_seat_vars.len() as u16));
        for &r in &spec.setup.carry_seat_vars {
            out.push(encode_nonneg_int(r as u16));
        }
    }

    // 3. Citizen 3: `Money` Ledger Configuration
    out.push(TOK_SEC_MONEY);
    out.push(if spec.money.allow_negative {
        TOK_MONEY_ALLOW_NEG
    } else {
        TOK_MONEY_NO_NEG
    });
    if spec.money.cap_win_by_own_money {
        out.push(TOK_MONEY_CAP_OWN);
    }
    if spec.money.ante_to_pot {
        out.push(TOK_MONEY_ANTE_POT);
    }
    out.push(encode_money_log_bucket(spec.money.initial_balance));
    out.push(encode_money_log_bucket(spec.money.ante));
    out.push(match spec.money.max_payout {
        Some(mp) => encode_money_log_bucket(mp),
        None => TOK_NONE_SENTINEL,
    });
    out.push(encode_signed_int(spec.money.mult_cap));

    // 4. Citizen 4: `Pattern` Algebra (Subset & Partition Operators — zero string names!)
    out.push(TOK_SEC_PATTERNS);
    out.push(encode_nonneg_int(spec.subset_patterns.len() as u16));
    for pat in &spec.subset_patterns {
        out.push(encode_nonneg_int(pat.macro_bucket as u16));
        out.push(encode_nonneg_int(pat.tier as u16));
        match &pat.kind {
            SubsetPatternKind::AdjacencyChain {
                len_min,
                len_max,
                tuple_size,
                step_delta,
                use_coords,
                max_rank,
                same_group,
                allow_wild,
                pure_only,
                attach,
            } => {
                out.push(TOK_PAT_ADJ_CHAIN);
                out.push(encode_nonneg_int(*len_min as u16));
                out.push(encode_nonneg_int(*len_max as u16));
                out.push(encode_nonneg_int(*tuple_size as u16));
                out.push(encode_nonneg_int(*step_delta as u16));
                out.push(encode_bool(*use_coords));
                out.push(encode_signed_int(*max_rank as i32));
                out.push(encode_bool(*same_group));
                out.push(encode_bool(*allow_wild));
                out.push(encode_bool(*pure_only));
                out.push(match attach {
                    AttachmentSpec::None => TOK_ATTACH_NONE,
                    AttachmentSpec::SinglePerStep => TOK_ATTACH_SINGLE_STEP,
                    AttachmentSpec::TwoSinglesTotal => TOK_ATTACH_TWO_SINGLES,
                    AttachmentSpec::PairPerStep => TOK_ATTACH_PAIR_STEP,
                    AttachmentSpec::TwoPairsTotal => TOK_ATTACH_TWO_PAIRS,
                });
            }
            SubsetPatternKind::UniformTupleScale {
                min_len,
                max_len,
                max_rank,
                tier_base,
                tier_step,
                allow_wild,
                wild_tier_offset,
            } => {
                out.push(TOK_PAT_UNIFORM_SCALE);
                out.push(encode_nonneg_int(*min_len as u16));
                out.push(encode_nonneg_int(*max_len as u16));
                out.push(encode_signed_int(*max_rank as i32));
                out.push(encode_nonneg_int(*tier_base as u16));
                out.push(encode_nonneg_int(*tier_step as u16));
                out.push(encode_bool(*allow_wild));
                out.push(encode_nonneg_int(*wild_tier_offset as u16));
            }
            SubsetPatternKind::ExactMultiset { required } => {
                out.push(TOK_PAT_EXACT_MULTISET);
                let rn = required.len().min(MAX_TYPES);
                let mut req = [(0u16, 0u8); MAX_TYPES];
                for (k, &(cid, cnt)) in required[..rn].iter().enumerate() {
                    req[k] = (perm.card_tok(cid), cnt);
                }
                req[..rn].sort_unstable_by_key(|&(ctok, _)| ctok);
                out.push(encode_nonneg_int(rn as u16));
                for &(ctok, cnt) in &req[..rn] {
                    out.push(ctok);
                    out.push(encode_nonneg_int(cnt as u16));
                }
            }
        }
    }

    out.push(encode_nonneg_int(spec.partition_patterns.len() as u16));
    for ppat in &spec.partition_patterns {
        match ppat {
            PartitionPatternSpec::ChainTuplePlusPair {
                chain_groups_mask,
                allow_triplets,
                tier,
                ..
            } => {
                out.push(TOK_PART_PAT_CHAIN_TUPLE_PAIR);
                push_permuted_group_mask16(perm, *chain_groups_mask, out);
                out.push(encode_bool(*allow_triplets));
                out.push(encode_nonneg_int(*tier as u16));
            }
            PartitionPatternSpec::UniformPairs {
                pair_count,
                allow_quad_as_two,
                tier,
                ..
            } => {
                out.push(TOK_PART_PAT_UNIFORM_PAIRS);
                out.push(encode_nonneg_int(*pair_count as u16));
                out.push(encode_bool(*allow_quad_as_two));
                out.push(encode_nonneg_int(*tier as u16));
            }
            PartitionPatternSpec::CoverSetPlusOneDup {
                required_ids, tier, ..
            } => {
                out.push(TOK_PART_PAT_COVER_DUP);
                let rn = required_ids.len().min(MAX_TYPES);
                let mut rtoks = [0u16; MAX_TYPES];
                for (k, &id) in required_ids[..rn].iter().enumerate() {
                    rtoks[k] = perm.card_tok(id);
                }
                rtoks[..rn].sort_unstable();
                out.push(encode_nonneg_int(rn as u16));
                out.extend_from_slice(&rtoks[..rn]);
                out.push(encode_nonneg_int(*tier as u16));
            }
            PartitionPatternSpec::DisjointDomainCover {
                allowed_ids,
                total_count,
                min_coord_gap,
                tier,
                ..
            } => {
                out.push(TOK_PART_PAT_DISJOINT_COVER);
                out.push(encode_nonneg_int(*total_count as u16));
                out.push(encode_nonneg_int(*min_coord_gap as u16));
                out.push(encode_nonneg_int(*tier as u16));
                let an = allowed_ids.len().min(MAX_TYPES);
                let mut atoks = [0u16; MAX_TYPES];
                for (k, &id) in allowed_ids[..an].iter().enumerate() {
                    atoks[k] = perm.card_tok(id);
                }
                atoks[..an].sort_unstable();
                out.push(encode_nonneg_int(an as u16));
                out.extend_from_slice(&atoks[..an]);
            }
        }
    }


    // 5. Citizen 5: `Block` Control-Flow Graph (7 pure RISC/VPU primitives, numeric PCs, zero string labels!)
    out.push(TOK_SEC_BLOCKS);
    out.push(encode_nonneg_int(spec.blocks.len() as u16));
    for (pc, blk) in spec.blocks.iter().enumerate() {
        out.push(TOK_BLK_DEF);
        out.push(encode_nonneg_int(pc as u16));
        let (e0, e1) = rule.block_edges[pc];
        let push_edge = |buf: &mut Vec<u16>, edge_pc: u8| {
            if edge_pc == BLOCK_HALT {
                buf.push(TOK_BLK_HALT);
            } else {
                buf.push(encode_nonneg_int(edge_pc as u16));
            }
        };

        match &blk.kind {
            BlockKind::GuardJump { cond, .. } => {
                out.push(TOK_BLK_GUARD_JUMP);
                encode_guard_cond(*cond, perm, out);
                push_edge(out, e0);
                push_edge(out, e1);
            }
            BlockKind::KeeperOp { op, .. } => {
                out.push(TOK_BLK_KEEPER_OP);
                encode_keeper_op(op, perm, out);
                push_edge(out, e0);
            }
            BlockKind::RandomOp { op, .. } => {
                out.push(TOK_BLK_RANDOM_OP);
                encode_random_op(op, out);
                push_edge(out, e0);
            }
            BlockKind::PlayerSelect {
                mode,
                from_box,
                to_box,
                selector,
                vis,
                ..
            } => {
                out.push(TOK_BLK_PLAYER_SELECT);
                match *mode {
                    PlayerScheduleMode::Single(sr) => {
                        out.push(encode_nonneg_int(0));
                        encode_seat_ref(sr, out);
                    }
                    PlayerScheduleMode::SimultaneousAll => {
                        out.push(encode_nonneg_int(1));
                    }
                }
                encode_box_addr(*from_box, out);
                encode_box_addr(*to_box, out);
                encode_item_selector(*selector, perm, out);
                encode_box_vis(*vis, out);
                push_edge(out, e0);
            }
            BlockKind::CallSub { restore_actor, .. } => {
                out.push(TOK_BLK_CALL_SUB);
                out.push(encode_bool(*restore_actor));
                push_edge(out, e0);
                push_edge(out, e1);
            }
            BlockKind::RetSub { .. } => {
                out.push(TOK_BLK_RET_SUB);
                push_edge(out, e0);
            }
            BlockKind::PlayerYield {
                schedule, domain, ..
            } => {
                out.push(TOK_BLK_PLAYER_YIELD);
                match schedule {
                    YieldSchedule::Single(sr) => {
                        out.push(encode_nonneg_int(0));
                        encode_seat_ref(*sr, out);
                    }
                    YieldSchedule::SimultaneousAll => out.push(encode_nonneg_int(1)),
                    YieldSchedule::PriorityInterrupt {
                        origin_seat,
                        push_return_block,
                        ..
                    } => {
                        out.push(encode_nonneg_int(2));
                        encode_seat_ref(*origin_seat, out);
                        out.push(encode_bool(push_return_block.is_some()));
                        push_edge(out, e1);
                    }
                }
                encode_yield_domain(domain, perm, out);
                push_edge(out, e0);
            }
        }
    }

    out.push(TOK_EOS_STATIC_PREFIX);
}

fn encode_yield_domain(domain: &YieldDomain, perm: &SymmetryPermuter, out: &mut Vec<u16>) {
    match domain {
        YieldDomain::IntRange {
            step_unit,
            allow_pass,
            ..
        } => {
            out.push(encode_nonneg_int(0));
            out.push(encode_signed_int(*step_unit));
            out.push(encode_bool(*allow_pass));
        }
        YieldDomain::BoardSite {
            target_box,
            site_filter,
            displace_to_box,
            allow_pass,
            vis,
            ..
        } => {
            out.push(encode_nonneg_int(1));
            encode_box_addr(*target_box, out);
            out.push(encode_bool(*allow_pass));
            encode_box_vis(*vis, out);
            out.push(encode_bool(displace_to_box.is_some()));
            match *site_filter {
                SiteFilter::EmptyOnly => out.push(encode_nonneg_int(0)),
                SiteFilter::OccupiedOnly => out.push(encode_nonneg_int(1)),
                SiteFilter::AdjacentAlongEdges { allow_occupied, .. } => {
                    out.push(encode_nonneg_int(2));
                    out.push(encode_bool(allow_occupied));
                }
                SiteFilter::ReachableAlongGraph {
                    max_steps,
                    follow_same_dir,
                    exact_hurdles,
                    dest_occupancy,
                    ..
                } => {
                    out.push(encode_nonneg_int(3));
                    out.push(encode_nonneg_int(max_steps as u16));
                    out.push(encode_bool(follow_same_dir));
                    out.push(encode_nonneg_int(exact_hurdles as u16));
                    out.push(encode_nonneg_int(dest_occupancy as u16));
                }
            }
        }
        YieldDomain::DiscreteOptions {
            options,
            allow_pass,
            instant_max_if_card_count,
            ..
        } => {
            out.push(encode_nonneg_int(2));
            out.push(encode_bool(*allow_pass));
            if let Some((cid, min_cnt)) = *instant_max_if_card_count {
                out.push(encode_bool(true));
                out.push(perm.card_tok(cid));
                out.push(encode_nonneg_int(min_cnt as u16));
            } else {
                out.push(encode_bool(false));
            }
            out.push(encode_nonneg_int(options.len() as u16));
            for opt in options {
                out.push(encode_signed_int(opt.param));
                out.push(encode_nonneg_int(opt.tier_tag as u16));
                out.push(encode_money_log_bucket(opt.min_money));
                if let Some(mv) = opt.min_var_gt {
                    out.push(encode_bool(true));
                    encode_var_operand(mv, out);
                } else {
                    out.push(encode_bool(false));
                }
            }
        }
        YieldDomain::VpuSubsetCompare {
            allow_pass,
            collect_staging_score,
        } => {
            out.push(encode_nonneg_int(3));
            out.push(encode_bool(*allow_pass));
            out.push(encode_bool(*collect_staging_score));
        }
        YieldDomain::VpuPartitionTurn { allow_quad_claim } => {
            out.push(encode_nonneg_int(4));
            out.push(encode_bool(*allow_quad_claim));
        }
        YieldDomain::VpuPartitionClaim {
            chain_groups_mask,
            chain_next_seat_only,
            allow_triplet_claim,
            allow_quad_claim,
        } => {
            out.push(encode_nonneg_int(5));
            push_permuted_group_mask16(perm, *chain_groups_mask, out);
            out.push(encode_bool(*chain_next_seat_only));
            out.push(encode_bool(*allow_triplet_claim));
            out.push(encode_bool(*allow_quad_claim));
        }
        YieldDomain::VpuGroupTrickPlay { dominant_group } => {
            out.push(encode_nonneg_int(6));
            out.push(perm.group_tok(*dominant_group));
        }
        YieldDomain::BoxItemTarget {
            from_box,
            to_box,
            vis,
            allow_pass,
            dynamic_attr_filter,
            rules,
            ..
        } => {
            out.push(encode_nonneg_int(7));
            encode_box_addr(*from_box, out);
            encode_box_addr(*to_box, out);
            encode_box_vis(*vis, out);
            out.push(encode_bool(*allow_pass));
            if let Some((col, opv)) = *dynamic_attr_filter {
                out.push(encode_bool(true));
                out.push(encode_nonneg_int(col as u16));
                encode_var_operand(opv, out);
            } else {
                out.push(encode_bool(false));
            }
            out.push(encode_nonneg_int(rules.len() as u16));
            for rl in rules {
                encode_item_target_rule(rl, out);
            }
        }
    }
}

fn encode_item_target_rule(rl: &ItemTargetRule, out: &mut Vec<u16>) {
    if let Some((col, val)) = rl.card_attr_eq {
        out.push(encode_bool(true));
        out.push(encode_nonneg_int(col as u16));
        out.push(encode_signed_int(val as i32));
    } else {
        out.push(encode_bool(false));
    }
    out.push(encode_nonneg_int(match rl.scope {
        TargetSeatScope::SelfSeat => 0,
        TargetSeatScope::OtherActive => 1,
    }));
    if let Some(md) = rl.max_ring_dist {
        out.push(encode_bool(true));
        encode_var_operand(md, out);
    } else {
        out.push(encode_bool(false));
    }
    out.push(encode_nonneg_int(match rl.target_cond {
        None => 0,
        Some(TargetBoxCond::AnySeatBoxNonEmpty) => 1,
        Some(TargetBoxCond::SiteOccupancy { occupied: true, .. }) => 2,
        Some(TargetBoxCond::SiteOccupancy { occupied: false, .. }) => 3,
    }));
    out.push(encode_nonneg_int(match rl.dest_site {
        SiteSource::Any => 0,
        SiteSource::Top => 1,
        SiteSource::Bottom => 2,
        SiteSource::Const(_) => 3,
        SiteSource::CardAttrCol(_) => 4,
        SiteSource::GlobalVar(_) => 5,
    }));
    out.push(encode_bool(rl.displace_existing_to_default));
}

fn encode_seat_ref(sr: SeatRef, out: &mut Vec<u16>) {
    match sr {
        SeatRef::Fixed(s) => {
            out.push(TOK_SEAT_REF_FIXED);
            out.push(encode_nonneg_int(s as u16));
        }
        SeatRef::CurrentActor => out.push(TOK_SEAT_REF_CURRENT),
        SeatRef::PivotSeat => out.push(TOK_SEAT_REF_PIVOT),
        SeatRef::PriorOrderIndex(i) => {
            out.push(TOK_SEAT_REF_PRIOR);
            out.push(encode_signed_int(i as i32));
        }
        SeatRef::FromGlobalVar(r) => {
            out.push(TOK_SEAT_REF_VAR);
            out.push(encode_nonneg_int(r as u16));
        }
        SeatRef::IterSeat => out.push(TOK_SEAT_REF_ITER),
    }
}

fn encode_guard_cond(cond: GuardCond, perm: &SymmetryPermuter, out: &mut Vec<u16>) {
    match cond {
        GuardCond::PriorOrderMinLen(n) => {
            out.push(TOK_GUARD_PRIOR_LEN);
            out.push(encode_nonneg_int(n as u16));
        }
        GuardCond::SamePartitionGroup { a, b } => {
            out.push(TOK_GUARD_SAME_PART);
            encode_seat_ref(a, out);
            encode_seat_ref(b, out);
        }
        GuardCond::PartitionCardCountAtLeast {
            seat,
            card_id,
            min_count,
        } => {
            out.push(TOK_GUARD_PART_CARD);
            encode_seat_ref(seat, out);
            out.push(perm.card_tok(card_id));
            out.push(encode_nonneg_int(min_count as u16));
        }
        GuardCond::SeatCardCountAtLeast {
            seat,
            card_id,
            min_count,
        } => {
            out.push(TOK_GUARD_SEAT_CARD);
            encode_seat_ref(seat, out);
            out.push(perm.card_tok(card_id));
            out.push(encode_nonneg_int(min_count as u16));
        }
        GuardCond::RegAtLeast { reg, min_val } => {
            out.push(TOK_GUARD_REG_GE);
            out.push(encode_nonneg_int(reg as u16));
            out.push(encode_signed_int(min_val));
        }
        GuardCond::SeatVarAtLeast { seat, reg, min_val } => {
            out.push(TOK_GUARD_SEAT_VAR_GE);
            encode_seat_ref(seat, out);
            out.push(encode_nonneg_int(reg as u16));
            out.push(encode_signed_int(min_val));
        }
        GuardCond::CmpVars { op, lhs, rhs } => {
            out.push(TOK_GUARD_CMP_VARS);
            out.push(encode_nonneg_int(op as u16));
            encode_var_operand(lhs, out);
            encode_var_operand(rhs, out);
        }
        GuardCond::BoxSiteOccupied { box_addr, site } => {
            out.push(TOK_GUARD_SITE_OCC);
            encode_box_addr(box_addr, out);
            encode_var_operand(site, out);
        }
    }
}

fn encode_var_operand(op: VarOperand, out: &mut Vec<u16>) {
    match op {
        VarOperand::Const(v) => {
            out.push(encode_nonneg_int(0));
            out.push(encode_signed_int(v));
        }
        VarOperand::GlobalVar(r) => {
            out.push(encode_nonneg_int(1));
            out.push(encode_nonneg_int(r as u16));
        }
        VarOperand::SeatVar { seat, reg } => {
            out.push(encode_nonneg_int(2));
            encode_seat_ref(seat, out);
            out.push(encode_nonneg_int(reg as u16));
        }
        VarOperand::MoneyBalance(sr) => {
            out.push(encode_nonneg_int(3));
            encode_seat_ref(sr, out);
        }
        VarOperand::MoneyPot => out.push(encode_nonneg_int(4)),
        VarOperand::BoxCount(b) => {
            out.push(encode_nonneg_int(5));
            encode_box_addr(b, out);
        }
        VarOperand::NumSeats => out.push(encode_nonneg_int(6)),
        VarOperand::SeatIndex(sr) => {
            out.push(encode_nonneg_int(7));
            encode_seat_ref(sr, out);
        }
        VarOperand::FrameDepth => out.push(encode_nonneg_int(8)),
        VarOperand::RedealCount => out.push(encode_nonneg_int(9)),
        VarOperand::FinishCount => out.push(encode_nonneg_int(10)),
        VarOperand::UnfinishedCount => out.push(encode_nonneg_int(11)),
        VarOperand::LastActionOpCode => out.push(encode_nonneg_int(12)),
        VarOperand::LastActionActor => out.push(encode_nonneg_int(13)),
        VarOperand::LastActionTier => out.push(encode_nonneg_int(14)),
        VarOperand::LastActionParam => out.push(encode_nonneg_int(15)),
        VarOperand::PartitionGroupOf(sr) => {
            out.push(encode_nonneg_int(16));
            encode_seat_ref(sr, out);
        }
        VarOperand::PartitionGroupFinished(sr) => {
            out.push(encode_nonneg_int(17));
            encode_seat_ref(sr, out);
        }
        VarOperand::EmitCount(sr) => {
            out.push(encode_nonneg_int(18));
            encode_seat_ref(sr, out);
        }
        VarOperand::NonPivotEmitSum => out.push(encode_nonneg_int(19)),
        VarOperand::TrickPlaysTaken => out.push(encode_nonneg_int(20)),
        VarOperand::InterruptPendingCount => out.push(encode_nonneg_int(21)),
        VarOperand::IsTerminalState => out.push(encode_nonneg_int(22)),
        VarOperand::CardAttr { type_reg, col } => {
            out.push(encode_nonneg_int(23));
            out.push(encode_nonneg_int(type_reg as u16));
            out.push(encode_nonneg_int(col as u16));
        }
        VarOperand::IsSeatActive(sr) => {
            out.push(encode_nonneg_int(24));
            encode_seat_ref(sr, out);
        }
        VarOperand::NextActiveSeat(sr) => {
            out.push(encode_nonneg_int(25));
            encode_seat_ref(sr, out);
        }
        VarOperand::ActiveSeatCount => out.push(encode_nonneg_int(26)),
        VarOperand::ActiveGroupCount(g) => {
            out.push(encode_nonneg_int(27));
            out.push(encode_nonneg_int(g as u16));
        }
        VarOperand::BoxHasAttrCol { box_addr, col, val } => {
            out.push(encode_nonneg_int(28));
            encode_box_addr(box_addr, out);
            out.push(encode_nonneg_int(col as u16));
            out.push(encode_signed_int(val as i32));
        }
        VarOperand::IsSeatFinished(sr) => {
            out.push(encode_nonneg_int(29));
            encode_seat_ref(sr, out);
        }
        VarOperand::IsPartitionReady(sr) => {
            out.push(encode_nonneg_int(30));
            encode_seat_ref(sr, out);
        }
        VarOperand::SeatMult(sr) => {
            out.push(encode_nonneg_int(31));
            encode_seat_ref(sr, out);
        }
        VarOperand::CapturedScore(sr) => {
            out.push(encode_nonneg_int(32));
            encode_seat_ref(sr, out);
        }
        VarOperand::StagingScoreAcc => out.push(encode_nonneg_int(33)),
        VarOperand::BoxScoreSum(b) => {
            out.push(encode_nonneg_int(34));
            encode_box_addr(b, out);
        }
        VarOperand::SeatAtFinishOrder(idx) => {
            out.push(encode_nonneg_int(35));
            out.push(encode_nonneg_int(idx as u16));
        }
        VarOperand::InterruptSourceSeat => out.push(encode_nonneg_int(36)),
        VarOperand::TrickWinnerSeat => out.push(encode_nonneg_int(37)),
        VarOperand::TrickTupleSize => out.push(encode_nonneg_int(38)),
        VarOperand::TrickChainLen => out.push(encode_nonneg_int(39)),
    }
}

fn encode_box_vis(vis: BoxVisSpec, out: &mut Vec<u16>) {
    match vis {
        BoxVisSpec::HiddenNone => out.push(TOK_NONE_SENTINEL),
        BoxVisSpec::OwnerOnly => out.push(TOK_VIS_TARGET_ONLY),
        BoxVisSpec::SharedPair => out.push(TOK_VIS_SHARED_PAIR),
        BoxVisSpec::PublicAll => out.push(TOK_VIS_PUBLIC_ALL),
        BoxVisSpec::SeatMask(m) => out.push(encode_nonneg_int(m.min(384))),
    }
}

fn encode_seat_target(t: SeatTarget, out: &mut Vec<u16>) {
    match t {
        SeatTarget::AllSeats => out.push(encode_nonneg_int(0)),
        SeatTarget::OneSeat(sr) => {
            out.push(encode_nonneg_int(1));
            encode_seat_ref(sr, out);
        }
        SeatTarget::OtherThan(sr) => {
            out.push(encode_nonneg_int(2));
            encode_seat_ref(sr, out);
        }
    }
}

fn encode_box_addr(addr: BoxAddr, out: &mut Vec<u16>) {
    match addr {
        BoxAddr::Global(g) => {
            out.push(encode_nonneg_int(0));
            out.push(encode_nonneg_int(g as u16));
        }
        BoxAddr::SeatSlot { slot, seat } => {
            out.push(encode_nonneg_int(1));
            out.push(encode_nonneg_int(slot as u16));
            encode_seat_ref(seat, out);
        }
    }
}

fn encode_count_source(cs: CountSource, out: &mut Vec<u16>) {
    match cs {
        CountSource::Fixed(k) => {
            out.push(encode_nonneg_int(0));
            out.push(encode_nonneg_int(k as u16));
        }
        CountSource::GlobalVar(r) => {
            out.push(encode_nonneg_int(1));
            out.push(encode_nonneg_int(r as u16));
        }
        CountSource::SeatVar(r) => {
            out.push(encode_nonneg_int(2));
            out.push(encode_nonneg_int(r as u16));
        }
    }
}

fn encode_item_selector(sel: ItemSelector, perm: &SymmetryPermuter, out: &mut Vec<u16>) {
    encode_count_source(sel.min_count, out);
    encode_count_source(sel.max_count, out);
    out.push(encode_bool(sel.same_group));
    push_permuted_group_mask16(perm, sel.groups_mask, out);
    out.push(encode_signed_int(sel.min_base_rank as i32));
    out.push(encode_signed_int(sel.max_base_rank as i32));
    out.push(encode_nonneg_int(match sel.extremum {
        SelectorExtremum::Any => 0,
        SelectorExtremum::HighestEffRankNonWild => 1,
        SelectorExtremum::LowestEffRankNonWild => 2,
    }));
}

fn encode_keeper_op(op: &KeeperMicroOp, perm: &SymmetryPermuter, out: &mut Vec<u16>) {
    match op {
        KeeperMicroOp::SetGlobalVar { reg, val, add, vis } => {
            out.push(encode_nonneg_int(0));
            out.push(encode_nonneg_int(*reg as u16));
            out.push(encode_signed_int(*val));
            out.push(encode_bool(*add));
            encode_box_vis(*vis, out);
        }
        KeeperMicroOp::SetSeatVar {
            target,
            reg,
            val,
            add,
            vis,
        } => {
            out.push(encode_nonneg_int(1));
            encode_seat_target(*target, out);
            out.push(encode_nonneg_int(*reg as u16));
            out.push(encode_signed_int(*val));
            out.push(encode_bool(*add));
            encode_box_vis(*vis, out);
        }
        KeeperMicroOp::SetVisVar {
            is_seat,
            target,
            reg,
            vis,
        } => {
            out.push(encode_nonneg_int(2));
            out.push(encode_bool(*is_seat));
            encode_seat_target(*target, out);
            out.push(encode_nonneg_int(*reg as u16));
            encode_box_vis(*vis, out);
        }
        KeeperMicroOp::MoveBox {
            from_box,
            to_box,
            ring_offset,
            displace_to_box,
            vis,
            ..
        } => {
            out.push(encode_nonneg_int(3));
            encode_box_addr(*from_box, out);
            encode_box_addr(*to_box, out);
            out.push(ring_offset.map_or(TOK_NONE_SENTINEL, |o| encode_signed_int(o as i32)));
            out.push(encode_bool(displace_to_box.is_some()));
            encode_box_vis(*vis, out);
        }
        KeeperMicroOp::AluCompute {
            op: bin, lhs, rhs, ..
        } => {
            out.push(encode_nonneg_int(4));
            out.push(encode_nonneg_int(*bin as u16));
            encode_var_operand(*lhs, out);
            encode_var_operand(*rhs, out);
        }
        KeeperMicroOp::ReduceSeats { reg, mode, .. } => {
            out.push(encode_nonneg_int(5));
            out.push(encode_nonneg_int(*reg as u16));
            out.push(encode_nonneg_int(*mode as u16));
        }
        KeeperMicroOp::TransferMoneyVar { amount, .. } => {
            out.push(encode_nonneg_int(6));
            encode_var_operand(*amount, out);
        }
        KeeperMicroOp::QueryBestPattern { box_a, .. } => {
            out.push(encode_nonneg_int(7));
            encode_box_addr(*box_a, out);
        }
        KeeperMicroOp::QuerySitePiece {
            box_addr, site, ..
        } => {
            out.push(encode_nonneg_int(8));
            encode_box_addr(*box_addr, out);
            encode_var_operand(*site, out);
        }
        KeeperMicroOp::SetCurrentSeat { step_offset, .. } => {
            out.push(encode_nonneg_int(9));
            out.push(encode_signed_int(*step_offset as i32));
        }
        KeeperMicroOp::SetTerminal { .. } => out.push(encode_nonneg_int(10)),
        KeeperMicroOp::FindCardHolder { card_id, out_var } => {
            out.push(encode_nonneg_int(11));
            out.push(perm.card_tok(*card_id));
            match *out_var {
                crate::ir::VarDest::GlobalVar(r) => {
                    out.push(encode_nonneg_int(0));
                    out.push(encode_nonneg_int(r as u16));
                }
                crate::ir::VarDest::SeatVar { target, reg } => {
                    out.push(encode_nonneg_int(1));
                    encode_seat_target(target, out);
                    out.push(encode_nonneg_int(reg as u16));
                }
            }
        }
        KeeperMicroOp::SetPartition {
            target,
            group,
            vis,
            set_pivot,
        } => {
            out.push(encode_nonneg_int(12));
            encode_seat_target(*target, out);
            encode_var_operand(*group, out);
            encode_box_vis(*vis, out);
            out.push(encode_bool(*set_pivot));
        }
        KeeperMicroOp::SetPartitionByVar {
            seat_var,
            group,
            vis,
            set_pivot,
        } => {
            out.push(encode_nonneg_int(13));
            encode_var_operand(*seat_var, out);
            encode_var_operand(*group, out);
            encode_box_vis(*vis, out);
            out.push(encode_bool(*set_pivot));
        }
        KeeperMicroOp::ExposeBox { target_box, vis } => {
            out.push(encode_nonneg_int(14));
            encode_box_addr(*target_box, out);
            encode_box_vis(*vis, out);
        }
        KeeperMicroOp::ScaleMoney {
            target_seat,
            factor,
            is_floor,
        } => {
            out.push(encode_nonneg_int(15));
            match *target_seat {
                Some(sr) => encode_seat_ref(sr, out),
                None => out.push(TOK_NONE_SENTINEL),
            }
            encode_var_operand(*factor, out);
            out.push(encode_bool(*is_floor));
        }
        KeeperMicroOp::ApplySeatMultipliers {
            factor_seat_reg,
            expose_flag_seat_reg,
        } => {
            out.push(encode_nonneg_int(16));
            out.push(encode_nonneg_int(*factor_seat_reg as u16));
            out.push(
                expose_flag_seat_reg
                    .map_or(TOK_NONE_SENTINEL, |r| encode_nonneg_int(r as u16)),
            );
        }
        KeeperMicroOp::ConfigCardMask {
            is_reveal_on_emit,
            card_ids,
        } => {
            out.push(encode_nonneg_int(17));
            out.push(encode_bool(*is_reveal_on_emit));
            let mut ltoks = [0u16; MAX_TYPES];
            let mut ln = 0usize;
            for id in card_ids.iter() {
                if ln < MAX_TYPES {
                    ltoks[ln] = perm.card_tok(id);
                    ln += 1;
                }
            }
            ltoks[..ln].sort_unstable();
            out.push(TOK_LOCKED_CARD_MASK);
            out.push(encode_nonneg_int(ln as u16));
            out.extend_from_slice(&ltoks[..ln]);
        }
        KeeperMicroOp::ResetSubsetRound { set_actor_to_pivot } => {
            out.push(encode_nonneg_int(18));
            out.push(encode_bool(*set_actor_to_pivot));
        }
        KeeperMicroOp::RouteAfterSubsetEmit {
            non_pivot_threshold_reg,
            ring_probe_offset,
            collect_staging_score,
        } => {
            out.push(encode_nonneg_int(19));
            out.push(
                non_pivot_threshold_reg
                    .map_or(TOK_NONE_SENTINEL, |r| encode_nonneg_int(r as u16)),
            );
            out.push(
                ring_probe_offset.map_or(TOK_NONE_SENTINEL, |o| encode_nonneg_int(o as u16)),
            );
            out.push(encode_bool(*collect_staging_score));
        }
        KeeperMicroOp::AdvanceSubsetPass {
            collect_staging_score,
            ring_probe_offset,
        } => {
            out.push(encode_nonneg_int(20));
            out.push(encode_bool(*collect_staging_score));
            out.push(
                ring_probe_offset.map_or(TOK_NONE_SENTINEL, |o| encode_nonneg_int(o as u16)),
            );
        }
        KeeperMicroOp::SettleBilateral {
            weight_seat_reg,
            unit_stake,
            scale_by_global_mult,
            pair_equal_sides,
            award_pot_to_positive,
        } => {
            out.push(encode_nonneg_int(21));
            out.push(encode_nonneg_int(*weight_seat_reg as u16));
            encode_var_operand(*unit_stake, out);
            out.push(encode_bool(*scale_by_global_mult));
            out.push(encode_bool(*pair_equal_sides));
            out.push(encode_bool(*award_pot_to_positive));
        }
        KeeperMicroOp::AdvanceNextUnfinished {
            from_interrupt_source,
        } => {
            out.push(encode_nonneg_int(22));
            out.push(encode_bool(*from_interrupt_source));
        }
        KeeperMicroOp::PreparePartitionClaimInterrupt {
            chain_groups_mask,
            chain_next_seat_only,
            allow_triplet_claim,
            allow_quad_claim,
        } => {
            out.push(encode_nonneg_int(23));
            push_permuted_group_mask16(perm, *chain_groups_mask, out);
            out.push(encode_bool(*chain_next_seat_only));
            out.push(encode_bool(*allow_triplet_claim));
            out.push(encode_bool(*allow_quad_claim));
        }
        KeeperMicroOp::ResetTrickRound {
            set_leader_to_pivot,
        } => {
            out.push(encode_nonneg_int(24));
            out.push(encode_bool(*set_leader_to_pivot));
        }
        KeeperMicroOp::CompleteTrickRound => out.push(encode_nonneg_int(25)),
        KeeperMicroOp::EliminateSeat { seat } => {
            out.push(encode_nonneg_int(26));
            encode_seat_ref(*seat, out);
        }
        KeeperMicroOp::MarkSeatFinished { seat } => {
            out.push(encode_nonneg_int(27));
            encode_seat_ref(*seat, out);
        }
        KeeperMicroOp::FlushStagingScore { to_seat } => {
            out.push(encode_nonneg_int(28));
            encode_seat_ref(*to_seat, out);
        }
    }
}

fn encode_random_op(op: &RandomMicroOp, out: &mut Vec<u16>) {
    match op {
        RandomMicroOp::ShuffleBox { target_box } => {
            out.push(encode_nonneg_int(0));
            encode_box_addr(*target_box, out);
        }
        RandomMicroOp::RollVar {
            seat,
            reg,
            min_val,
            max_val,
            vis,
        } => {
            out.push(encode_nonneg_int(1));
            match *seat {
                Some(sr) => encode_seat_ref(sr, out),
                None => out.push(TOK_NONE_SENTINEL),
            }
            out.push(encode_nonneg_int(*reg as u16));
            out.push(encode_signed_int(*min_val));
            out.push(encode_signed_int(*max_val));
            encode_box_vis(*vis, out);
        }
        RandomMicroOp::RedealEpisode => out.push(encode_nonneg_int(2)),
        RandomMicroOp::PermutePartitions {
            role_groups,
            pivot_public,
        } => {
            out.push(encode_nonneg_int(3));
            out.push(encode_bool(*pivot_public));
            out.push(encode_nonneg_int(role_groups.len() as u16));
            for &rg in role_groups.as_slice() {
                out.push(encode_nonneg_int(rg as u16));
            }
        }
        RandomMicroOp::DrawBox {
            from_box,
            to_box,
            recycle_from_box,
            count,
            vis,
            ..
        } => {
            out.push(encode_nonneg_int(4));
            encode_box_addr(*from_box, out);
            encode_box_addr(*to_box, out);
            if let Some(rb) = *recycle_from_box {
                out.push(encode_bool(true));
                encode_box_addr(rb, out);
            } else {
                out.push(encode_bool(false));
            }
            encode_var_operand(*count, out);
            encode_box_vis(*vis, out);
        }
    }
}

// ============================================================================
// Part 2: FOSG-Projected History Step Event & Candidate Action Encoders
// ============================================================================

pub fn encode_history_step_into(
    ev: &TokenHistoryStep,
    observer_seat: Option<u8>,
    num_seats: u8,
    perm: &SymmetryPermuter,
    out: &mut [u16; MAX_ACTION_TOKENS],
) -> u8 {
    out[0] = TOK_EVT_STEP;
    out[1] = encode_nonneg_int(ev.block_pc as u16);
    out[2] = encode_rel_seat(ev.action.actor, observer_seat, num_seats);
    out[3] = encode_action_op(ev.action.op);
    let mut k = 4usize;
    if ev.action.target_seat >= 0 {
        out[k] = TOK_TARGET_SEAT_TAG;
        out[k + 1] = encode_rel_seat(ev.action.target_seat as u8, observer_seat, num_seats);
        k += 2;
    }

    let opt_visible = observer_seat.is_none_or(|s| (ev.option_known_mask & (1u16 << s)) != 0);
    let cards_visible = observer_seat.is_none_or(|s| (ev.cards_known_mask & (1u16 << s)) != 0);

    match ev.action.op {
        ActionOp::Pass => {}
        ActionOp::SelectOption => {
            if opt_visible {
                out[k] = encode_signed_int(ev.action.param as i32);
                out[k + 1] = encode_nonneg_int(ev.action.declared_tier as u16);
                k += 2;
            } else {
                out[k] = TOK_HIDDEN_CARD;
                k += 1;
            }
        }
        ActionOp::TransferCards
        | ActionOp::EmitSubset
        | ActionOp::ExposeTuple
        | ActionOp::DeclarePartition => {
            out[k] = encode_nonneg_int(ev.action.macro_bucket as u16);
            out[k + 1] = encode_nonneg_int(ev.action.declared_tier as u16);
            k += 2;
            if cards_visible {
                out[k] = encode_signed_int(ev.action.declared_key as i32);
                out[k + 1] = encode_signed_int(ev.action.param as i32);
                k += 2;
                k += write_sorted_action_pairs_into(&ev.action, perm, &mut out[k..]);
            } else {
                out[k] = TOK_HIDDEN_CARD;
                out[k + 1] = encode_nonneg_int(ev.action.total_cards as u16);
                k += 2;
            }
        }
    }
    k as u8
}

pub fn encode_history_step(
    ev: &TokenHistoryStep,
    observer_seat: Option<u8>,
    num_seats: u8,
    perm: &SymmetryPermuter,
    out: &mut Vec<u16>,
) {
    let mut buf = [0u16; MAX_ACTION_TOKENS];
    let n = encode_history_step_into(ev, observer_seat, num_seats, perm, &mut buf) as usize;
    out.extend_from_slice(&buf[..n]);
}

/// Zero-allocation stack encoder writing a candidate `VmAction` into `out` and returning its exact
/// length `len <= 39 < MAX_ACTION_TOKENS`, strictly terminated by `TOK_EOS_ACTION`.
pub fn encode_action_tokens_into(
    action: &VmAction,
    observer_seat: Option<u8>,
    num_seats: u8,
    perm: &SymmetryPermuter,
    out: &mut [u16; MAX_ACTION_TOKENS],
) -> u8 {
    out[0] = TOK_BOS_ACTION;
    out[1] = encode_action_op(action.op);
    out[2] = encode_rel_seat(action.actor, observer_seat, num_seats);
    let mut k = 3usize;
    if action.target_seat >= 0 {
        out[k] = TOK_TARGET_SEAT_TAG;
        out[k + 1] = encode_rel_seat(action.target_seat as u8, observer_seat, num_seats);
        k += 2;
    }
    if action.op != ActionOp::Pass {
        out[k] = encode_nonneg_int(action.macro_bucket as u16);
        out[k + 1] = encode_nonneg_int(action.declared_tier as u16);
        out[k + 2] = encode_signed_int(action.declared_key as i32);
        out[k + 3] = encode_signed_int(action.param as i32);
        k += 4;
        k += write_sorted_action_pairs_into(action, perm, &mut out[k..]);
    }
    out[k] = TOK_EOS_ACTION;
    k += 1;
    k as u8
}

pub fn encode_action_tokens(
    action: &VmAction,
    observer_seat: Option<u8>,
    num_seats: u8,
    perm: &SymmetryPermuter,
) -> Vec<u16> {
    let mut buf = [0u16; MAX_ACTION_TOKENS];
    let n = encode_action_tokens_into(action, observer_seat, num_seats, perm, &mut buf) as usize;
    buf[..n].to_vec()
}

#[inline]
fn write_sorted_action_pairs_into(
    action: &VmAction,
    perm: &SymmetryPermuter,
    dst: &mut [u16],
) -> usize {
    let n = (action.num_pairs as usize).min(action.pairs.len());
    let mut buf = [(0u16, 0u8); 14];
    for (i, slot) in buf.iter_mut().enumerate().take(n) {
        let (tid, cnt) = action.pairs[i];
        *slot = (perm.card_tok(tid), cnt);
    }
    let slice = &mut buf[..n];
    slice.sort_unstable_by_key(|&(ctok, _)| ctok);
    dst[0] = encode_nonneg_int(n as u16);
    let mut k = 1usize;
    for &(ctok, cnt) in slice.iter() {
        dst[k] = ctok;
        dst[k + 1] = encode_nonneg_int(cnt as u16);
        k += 2;
    }
    k
}

// ============================================================================
// Part 3: Current Decision Frame Encoder (FOSG-Projected Markov + Belief Anchor)
// ============================================================================

/// Relative token offsets inside `decision_frame` of `[TOK_SEAT_ANCHOR]` (`0..N`) and
/// `[TOK_HIDDEN_ZONE_ANCHOR]` (`0=Source, 1=Aux0, 2=Aux1`) for zero-scan PyTorch `torch.gather`!
#[derive(Clone, Copy, Debug)]
pub struct DecisionFrameAnchors {
    pub seat_rel_offsets: [i16; MAX_SEATS],
    pub hidden_zone_rel_offsets: [i16; 3],
}

impl Default for DecisionFrameAnchors {
    fn default() -> Self {
        Self {
            seat_rel_offsets: [-1; MAX_SEATS],
            hidden_zone_rel_offsets: [-1; 3],
        }
    }
}

pub fn encode_decision_frame(
    rule: &CompiledRule,
    st: &VmState,
    observer_seat: Option<u8>,
    perm: &SymmetryPermuter,
) -> Vec<u16> {
    let mut out = Vec::with_capacity(220);
    let mut anchors = DecisionFrameAnchors::default();
    encode_decision_frame_into(rule, st, observer_seat, perm, &mut out, &mut anchors);
    out
}

pub fn encode_decision_frame_into(
    rule: &CompiledRule,
    st: &VmState,
    observer_seat: Option<u8>,
    perm: &SymmetryPermuter,
    out: &mut Vec<u16>,
    anchors: &mut DecisionFrameAnchors,
) {
    encode_decision_frame_and_belief_into(rule, st, observer_seat, perm, out, anchors, None);
}

/// Zero-allocation fused decision-frame, anchor-offset, and optional Sinkhorn `L_Belief` encoder.
/// Computes decision-frame anchor capacities and `belief_targets [13, 128]` in a SINGLE scan over
/// `st.instances[..num_cards]` with ZERO heap allocations once `out` capacity is warmed up.
#[allow(clippy::too_many_arguments)]
pub fn encode_decision_frame_and_belief_into(
    rule: &CompiledRule,
    st: &VmState,
    observer_seat: Option<u8>,
    perm: &SymmetryPermuter,
    out: &mut Vec<u16>,
    anchors: &mut DecisionFrameAnchors,
    belief_out: Option<(&mut [u8], &mut [u16], &mut [u8])>,
) {
    out.clear();
    *anchors = DecisionFrameAnchors::default();
    let n_seats = st.num_seats;
    let pub_all = st.public_mask_all();
    let unit_denom = rule.spec.money.ante.max(10);

    // Single-source-of-truth hidden Sinkhorn container capacities, unseen type counts & optional belief matrix
    let mut hidden_caps = [0u16; BELIEF_NUM_CONTAINERS];
    let mut unseen = [0u8; MAX_TYPES];
    match (observer_seat.filter(|&s| s < n_seats), belief_out) {
        (Some(obs), Some((out_mat, out_caps, out_uns_tok))) => {
            debug_assert!(out_mat.len() >= BELIEF_NUM_CONTAINERS * 128);
            debug_assert!(out_caps.len() >= BELIEF_NUM_CONTAINERS);
            debug_assert!(out_uns_tok.len() >= 128);
            out_mat[..BELIEF_NUM_CONTAINERS * 128].fill(0);
            out_uns_tok[..128].fill(0);
            for inst in &st.instances[..(st.num_cards as usize)] {
                if let Some(c_idx) = classify_hidden_belief_container(inst, obs, n_seats) {
                    hidden_caps[c_idx] = hidden_caps[c_idx].saturating_add(1);
                    let t = inst.type_id as usize;
                    if t < MAX_TYPES {
                        unseen[t] = unseen[t].saturating_add(1);
                    }
                    let c_tok = (perm.card_tok(inst.type_id) as usize) & 127;
                    out_mat[c_idx * 128 + c_tok] = out_mat[c_idx * 128 + c_tok].saturating_add(1);
                    out_uns_tok[c_tok] = out_uns_tok[c_tok].saturating_add(1);
                }
            }
            out_caps[..BELIEF_NUM_CONTAINERS].copy_from_slice(&hidden_caps);
        }
        (Some(obs), None) => {
            for inst in &st.instances[..(st.num_cards as usize)] {
                if let Some(c_idx) = classify_hidden_belief_container(inst, obs, n_seats) {
                    hidden_caps[c_idx] = hidden_caps[c_idx].saturating_add(1);
                    let t = inst.type_id as usize;
                    if t < MAX_TYPES {
                        unseen[t] = unseen[t].saturating_add(1);
                    }
                }
            }
        }
        (None, Some((out_mat, out_caps, out_uns_tok))) => {
            encode_belief_ground_truth(
                rule,
                st,
                observer_seat.unwrap_or(0),
                perm,
                out_mat,
                out_caps,
                out_uns_tok,
            );
        }
        (None, None) => {}
    }

    out.push(TOK_SEC_DECISION);
    out.push(match observer_seat {
        Some(obs) if obs < n_seats => encode_rel_seat(obs, observer_seat, n_seats),
        _ => TOK_OBS_OMNISCIENT,
    });
    out.push(if st.is_terminal() {
        TOK_BLK_HALT
    } else {
        encode_nonneg_int(st.block_pc as u16)
    });
    out.push(match st.pending_mode {
        PendingMode::Sequential => TOK_MODE_SEQUENTIAL,
        PendingMode::SimultaneousBarrier => TOK_MODE_SIMUL_BARRIER,
        PendingMode::PriorityInterrupt => TOK_MODE_PRIO_INTERRUPT,
        PendingMode::Terminal => TOK_MODE_TERMINAL,
    });
    out.push(encode_rel_seat(st.current_seat, observer_seat, n_seats));
    out.push(encode_rel_seat(st.pivot_seat, observer_seat, n_seats));

    // Global scalars & active wild set
    out.push(TOK_GLOBAL_SCALARS);
    out.push(encode_signed_int(st.money.global_mult));
    out.push(encode_money_log_bucket(st.money.pot));
    out.push(encode_signed_int(st.staging_score_acc));
    let source_rem = st.source_end.saturating_sub(st.source_cursor);
    out.push(encode_nonneg_int(source_rem));
    out.push(encode_nonneg_int(st.zone_totals[ZONE_AUX1 as usize]));

    if st.marker_type_id >= 0 && (st.marker_type_id as usize) < rule.num_types {
        out.push(TOK_MARKER_CARD);
        out.push(perm.card_tok(st.marker_type_id as u8));
    }

    if st.wild_mask != 0 {
        out.push(TOK_ACTIVE_WILD_SET);
        let mut wtoks = [0u16; MAX_TYPES];
        let mut wn = 0usize;
        for tid in 0..rule.num_types.min(MAX_TYPES) {
            if (st.wild_mask & (1u128 << tid)) != 0 {
                wtoks[wn] = perm.card_tok(tid as u8);
                wn += 1;
            }
        }
        wtoks[..wn].sort_unstable();
        out.push(encode_nonneg_int(wn as u16));
        out.extend_from_slice(&wtoks[..wn]);
    }

    // Active non-zero scalar registers `regs[0..16]` (strictly gated by `st.reg_vis[r]` FOSG permission!)
    let obs_bit_opt = observer_seat.filter(|&s| s < n_seats).map(|s| 1u16 << s);
    let mut nz_regs = [(0u16, 0i32); MAX_REGS];
    let mut nr = 0usize;
    for r in 0..MAX_REGS {
        let readable = obs_bit_opt.is_none_or(|b| (st.reg_vis[r] & b) != 0);
        if readable && st.regs[r] != 0 {
            nz_regs[nr] = (r as u16, st.regs[r]);
            nr += 1;
        }
    }
    if nr > 0 {
        out.push(TOK_GLOBAL_REGS);
        out.push(encode_nonneg_int(nr as u16));
        for &(r, val) in &nz_regs[..nr] {
            out.push(encode_nonneg_int(r));
            out.push(encode_signed_int(val));
        }
    }


    if st.frame_depth > 0 {
        out.push(TOK_FRAME_DEPTH_TAG);
        out.push(encode_nonneg_int(st.frame_depth as u16));
        let top_f = &st.frame_stack[(st.frame_depth - 1) as usize];
        out.push(encode_nonneg_int(top_f.return_pc as u16));
        out.push(encode_rel_seat(top_f.saved_actor, observer_seat, n_seats));
    }

    // Pattern Memory Slots (`MEM_ACTIVE_SUBSET` & `MEM_LAST_SINGLE`)
    let active_slot = &st.mem_slots[MEM_ACTIVE_SUBSET];
    out.push(TOK_MEM_ACTIVE_SUBSET);
    out.push(encode_bool(active_slot.occupied));
    if active_slot.occupied {
        out.push(encode_rel_seat(active_slot.owner_seat, observer_seat, n_seats));
        out.push(encode_nonneg_int(active_slot.tier as u16));
        out.push(encode_signed_int(active_slot.primary_key as i32));
        out.push(perm.group_tok(active_slot.lead_group));
        out.push(encode_nonneg_int(active_slot.card_count as u16));
    }

    let single_slot = &st.mem_slots[MEM_LAST_SINGLE];
    if single_slot.occupied && (single_slot.single_type_id as usize) < rule.num_types {
        out.push(TOK_MEM_LAST_SINGLE);
        out.push(encode_rel_seat(single_slot.owner_seat, observer_seat, n_seats));
        out.push(perm.card_tok(single_slot.single_type_id));
    }

    // Observer's Own Known Private Hand Multiset (`SELF_PRIVATE_CARDS`)
    out.push(TOK_SELF_PRIVATE_CARDS);
    if let Some(obs) = observer_seat.filter(|&s| s < n_seats) {
        let obs_bit = 1u16 << obs;
        let hz = zone_seat_private(obs);
        push_visible_zone_multiset(rule, st, hz, Some(obs_bit), perm, out);
    } else {
        // Omniscient inspector view: current_seat's private hand
        let hz = zone_seat_private(st.current_seat.min(n_seats.saturating_sub(1)));
        push_visible_zone_multiset(rule, st, hz, None, perm, out);
    }

    // Exact Unseen Card Pool (`UNSEEN_CARD_POOL` — eliminates counting drift even after window sliding!)
    out.push(TOK_UNSEEN_CARD_POOL);
    push_counts_sorted_by_card_tok(rule.num_types, &unseen, perm, out);

    // Publicly Known `Aux0` & `Public` Table Multiset Summaries
    if st.zone_totals[ZONE_AUX0 as usize] > 0 {
        out.push(TOK_AUX0_CARDS);
        let mask_opt = observer_seat.filter(|&s| s < n_seats).map(|s| 1u16 << s);
        push_visible_zone_multiset(rule, st, ZONE_AUX0, mask_opt, perm, out);
    }
    if st.zone_totals[ZONE_PUBLIC as usize] > 0 {
        out.push(TOK_PUBLIC_TABLE_CARDS);
        let mask_opt = observer_seat.filter(|&s| s < n_seats).map(|s| 1u16 << s);
        push_visible_zone_multiset(rule, st, ZONE_PUBLIC, mask_opt, perm, out);
    }

    // Per-Seat Anchors in Observer-Relative Seat Order (`rel = 0 .. N-1`)
    let base_seat = observer_seat.filter(|&s| s < n_seats).unwrap_or(0);
    for rel in 0..n_seats {
        let s = (base_seat + rel) % n_seats;
        let s_usize = s as usize;
        let hz = zone_seat_private(s);
        let mz = zone_seat_public(s);

        if (rel as usize) < MAX_SEATS {
            anchors.seat_rel_offsets[rel as usize] = out.len() as i16;
        }
        out.push(TOK_SEAT_ANCHOR);
        out.push(TOK_REL_SEAT_BASE + (rel.min(9) as u16));

        // Coalition relation (`REL_SELF` / `REL_ALLY` / `REL_FOE` / `REL_UNKNOWN`) respecting hidden identity masks!
        let rel_tok = match observer_seat.filter(|&o| o < n_seats) {
            Some(obs) if s == obs => TOK_REL_SELF,
            Some(obs) => {
                let s_known = (st.partition_known_mask[s_usize] & (1u16 << obs)) != 0;
                let obs_known = (st.partition_known_mask[obs as usize] & (1u16 << obs)) != 0;
                if !s_known || !obs_known || st.partition_group[s_usize] == 255 {
                    TOK_REL_UNKNOWN
                } else if st.partition_group[s_usize] == st.partition_group[obs as usize] {
                    TOK_REL_ALLY
                } else {
                    TOK_REL_FOE
                }
            }
            None => encode_nonneg_int(st.partition_group[s_usize] as u16),
        };
        out.push(rel_tok);

        // Hand total, exact Sinkhorn unknown seat capacity, emit count, captured score, seat multiplier, money log bucket & stack ratio
        out.push(encode_nonneg_int(st.zone_totals[hz as usize]));
        let seat_hid_cap = if (rel as usize) < MAX_SEATS {
            hidden_caps[rel as usize]
        } else {
            0
        };
        out.push(encode_nonneg_int(seat_hid_cap));
        out.push(encode_nonneg_int(st.emit_counts[s_usize].min(384)));
        out.push(encode_signed_int(st.captured_scores[s_usize]));
        out.push(encode_signed_int(st.money.seat_mult[s_usize]));
        out.push(encode_money_log_bucket(st.money.balance[s_usize]));
        out.push(encode_ratio_bucket(st.money.balance[s_usize], unit_denom));
        out.push(encode_money_log_bucket(st.money.net_delta[s_usize]));

        let emit_seat_regs = (0..MAX_SEAT_REGS).any(|r| {
            let readable = obs_bit_opt.is_none_or(|b| (st.seat_reg_vis[s_usize][r] & b) != 0);
            !readable || st.seat_regs[s_usize][r] != 0
        });
        if emit_seat_regs {
            out.push(TOK_SEAT_REG_ANCHOR);
            for r in 0..MAX_SEAT_REGS {
                let readable = obs_bit_opt.is_none_or(|b| (st.seat_reg_vis[s_usize][r] & b) != 0);
                if readable {
                    out.push(encode_signed_int(st.seat_regs[s_usize][r]));
                } else {
                    out.push(TOK_HIDDEN_CARD);
                }
            }
        }

        // Exposed `SeatPublic[s]` cards (e.g. exposed tuples or publicly revealed private hand)
        if st.zone_totals[mz as usize] > 0 {
            out.push(TOK_SEAT_PUBLIC_CARDS);
            push_visible_zone_multiset(rule, st, mz, obs_bit_opt, perm, out);
        }
        // User-declared per-seat `Box` slot 2 (`zone_seat_box(2, s)`, e.g. blind swap buffer or cup)
        let b2z = zone_seat_box(2, s);
        if st.zone_totals[b2z as usize] > 0
            && obs_bit_opt.is_none_or(|b| (rule.box_vis_exist[b2z as usize] & b) != 0)
        {
            out.push(TOK_SEAT_BOX2_CARDS);
            push_visible_zone_multiset(rule, st, b2z, obs_bit_opt, perm, out);
        }

        if Some(s) != observer_seat {
            let mask_opt = observer_seat.filter(|&o| o < n_seats).map(|o| 1u16 << o);
            if let Some(m) = mask_opt {
                let mut known_in_opp = [0u8; MAX_TYPES];
                let mut any_known = false;
                let mut feas_union = 0u128;
                let mut any_hidden = false;
                for (idx, inst) in st.instances[..(st.num_cards as usize)].iter().enumerate() {
                    if inst.zone_id == hz {
                        if (inst.known_mask & m) != 0 {
                            known_in_opp[inst.type_id as usize] += 1;
                            any_known = true;
                        }
                        if inst.known_mask != pub_all {
                            feas_union |= st.inst_feasible[idx];
                            any_hidden = true;
                        }
                    }
                }
                if any_known {
                    out.push(TOK_SEAT_KNOWN_PRIVATE_CARDS);
                    push_counts_sorted_by_card_tok(rule.num_types, &known_in_opp, perm, out);
                }
                if any_hidden {
                    let elim = rule.all_types_mask & !feas_union;
                    if elim != 0 {
                        let mut etoks = [0u16; MAX_TYPES];
                        let mut en = 0usize;
                        for tid in 0..rule.num_types.min(MAX_TYPES) {
                            if (elim & (1u128 << tid)) != 0 {
                                etoks[en] = perm.card_tok(tid as u8);
                                en += 1;
                            }
                        }
                        etoks[..en].sort_unstable();
                        out.push(TOK_SEAT_DEDUCED_ELIM);
                        out.push(encode_nonneg_int(en as u16));
                        out.extend_from_slice(&etoks[..en]);
                    }
                }
            }
        }
    }

    // Hidden Non-Seat Zone Anchors (`0 = Source`, `1 = Aux0`, `2 = Aux1 & hidden global boxes`),
    // emitted strictly iff `hidden_caps[MAX_SEATS + code] > 0` with exact Sinkhorn container capacity.
    for code in 0..3usize {
        let cap = hidden_caps[MAX_SEATS + code];
        if cap > 0 {
            anchors.hidden_zone_rel_offsets[code] = out.len() as i16;
            out.push(TOK_HIDDEN_ZONE_ANCHOR);
            out.push(encode_nonneg_int(code as u16));
            out.push(encode_nonneg_int(cap));
        }
    }

    out.push(TOK_EOS_DECISION);
}

fn push_visible_zone_multiset(
    rule: &CompiledRule,
    st: &VmState,
    zone_id: u8,
    obs_bit: Option<u16>,
    perm: &SymmetryPermuter,
    out: &mut Vec<u16>,
) {
    let mut counts = [0u8; MAX_TYPES];
    let mut hidden_cnt = 0u16;
    for inst in &st.instances[..(st.num_cards as usize)] {
        if inst.zone_id != zone_id {
            continue;
        }
        if obs_bit.is_none_or(|b| (inst.known_mask & b) != 0) {
            counts[inst.type_id as usize] += 1;
        } else {
            hidden_cnt += 1;
        }
    }
    push_counts_sorted_by_card_tok(rule.num_types, &counts, perm, out);
    if hidden_cnt > 0 {
        out.push(TOK_HIDDEN_CARD);
        out.push(encode_nonneg_int(hidden_cnt));
    }
}

fn push_counts_sorted_by_card_tok(
    num_types: usize,
    counts: &[u8; MAX_TYPES],
    perm: &SymmetryPermuter,
    out: &mut Vec<u16>,
) {
    let limit = num_types.min(MAX_TYPES);
    let mut pairs = [(0u16, 0u8); MAX_TYPES];
    let mut n = 0usize;
    for (t, &cnt) in counts[..limit].iter().enumerate() {
        if cnt > 0 {
            pairs[n] = (perm.card_tok(t as u8), cnt);
            n += 1;
        }
    }
    pairs[..n].sort_unstable_by_key(|&(ctok, _)| ctok);
    out.push(encode_nonneg_int(n as u16));
    for &(ctok, cnt) in &pairs[..n] {
        out.push(ctok);
        out.push(encode_nonneg_int(cnt as u16));
    }
}

// ============================================================================
// Complete 3-Part Episode Sequence Builder with Head-and-Tail Sliding Window
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EncodedModelInput {
    pub vocab_size: u16,
    pub max_seq_len: Option<usize>,
    pub observer_seat: Option<u8>,
    pub permute_seed: u64,
    pub permute_enabled: bool,
    pub static_prefix_len: usize,
    pub history_section_len: usize,
    pub decision_frame_len: usize,
    pub total_seq_len: usize,
    pub truncated_history_steps: usize,
    /// Pure integer token stream (`0 .. 1023`) fed directly into `UniCardLM`.
    pub sequence_tokens: Vec<u16>,
    /// Pure integer token sequences for each candidate legal `VmAction` (`0..num_legal_actions`).
    pub legal_action_tokens: Vec<Vec<u16>>,
    /// Card bijection preview `(original_type_id, anonymous_card_token_0_127)` for human debugger verification ONLY.
    pub debug_card_bijection: Vec<(u8, u16)>,
    /// Symbolic zero-prior token mnemonics (e.g. `C#073`, `I(17)`, `ACT_EMIT`) — contains ZERO game strings!
    pub debug_mnemonics_preview: Vec<String>,
}

/// Encodes the full `[Static Prefix + Sliding Event Stream + Current Decision Frame]` + legal actions.
pub fn encode_episode_observation(
    rule: &CompiledRule,
    st: &VmState,
    history: &[TokenHistoryStep],
    legal_acts: &[VmAction],
    observer_seat: Option<u8>,
    perm: &SymmetryPermuter,
    max_seq_len: Option<usize>,
) -> EncodedModelInput {
    let obs_clamped = observer_seat.filter(|&s| s < st.num_seats);
    let prefix = encode_static_prefix(rule, perm);
    let decision = encode_decision_frame(rule, st, obs_clamped, perm);

    // Filter history to the active redeal generation so pre-redeal aborted auctions don't pollute state
    let cur_gen = st.redeal_count;
    let mut step_chunks: Vec<Vec<u16>> = Vec::with_capacity(history.len());
    for ev in history.iter().filter(|e| e.redeal_gen == cur_gen) {
        let mut chunk = Vec::with_capacity(12);
        encode_history_step(ev, obs_clamped, st.num_seats, perm, &mut chunk);
        step_chunks.push(chunk);
    }

    let raw_hist_tokens: usize = 1 + step_chunks.iter().map(|c| c.len()).sum::<usize>();
    let raw_total = prefix.len() + raw_hist_tokens + decision.len();

    let mut hist_section = Vec::new();
    let mut truncated_steps = 0usize;

    match max_seq_len {
        None => {
            hist_section.reserve(raw_hist_tokens);
            hist_section.push(TOK_SEC_HISTORY);
            for chunk in &step_chunks {
                hist_section.extend_from_slice(chunk);
            }
        }
        Some(limit) if raw_total <= limit => {
            hist_section.reserve(raw_hist_tokens);
            hist_section.push(TOK_SEC_HISTORY);
            for chunk in &step_chunks {
                hist_section.extend_from_slice(chunk);
            }
        }
        Some(limit) => {
            // Head-and-Tail-Preserving Sliding Window:
            // Prefix and Decision Frame are 100% pinned; keep as many most-recent complete events as fit!
            let fixed_ends = prefix.len() + decision.len();
            let budget = limit.saturating_sub(fixed_ends);
            // Header requires 3 tokens: `[TOK_SEC_HISTORY, TOK_HISTORY_TRUNCATED, INT(dropped)]`
            if budget >= 3 {
                let mut acc = 3usize;
                let mut keep_from = step_chunks.len();
                for idx in (0..step_chunks.len()).rev() {
                    let clen = step_chunks[idx].len();
                    if acc + clen <= budget {
                        acc += clen;
                        keep_from = idx;
                    } else {
                        break;
                    }
                }
                truncated_steps = keep_from;
                hist_section.reserve(acc);
                hist_section.push(TOK_SEC_HISTORY);
                hist_section.push(TOK_HISTORY_TRUNCATED);
                hist_section.push(encode_nonneg_int(truncated_steps.min(384) as u16));
                for chunk in &step_chunks[keep_from..] {
                    hist_section.extend_from_slice(chunk);
                }
            } else {
                truncated_steps = step_chunks.len();
            }
        }
    }

    let static_prefix_len = prefix.len();
    let history_section_len = hist_section.len();
    let decision_frame_len = decision.len();
    let total_seq_len = static_prefix_len + history_section_len + decision_frame_len;

    let mut sequence_tokens = Vec::with_capacity(total_seq_len);
    sequence_tokens.extend_from_slice(&prefix);
    sequence_tokens.extend_from_slice(&hist_section);
    sequence_tokens.extend_from_slice(&decision);

    let legal_action_tokens: Vec<Vec<u16>> = legal_acts
        .iter()
        .map(|a| encode_action_tokens(a, obs_clamped, st.num_seats, perm))
        .collect();

    let debug_card_bijection: Vec<(u8, u16)> = (0..rule.num_types)
        .map(|t| (t as u8, perm.card_tok(t as u8)))
        .collect();

    // Disassemble up to 96 tail/head tokens into symbolic zero-prior mnemonics for UI preview
    let preview_slice = if sequence_tokens.len() <= 120 {
        &sequence_tokens[..]
    } else {
        &sequence_tokens[(sequence_tokens.len() - 120)..]
    };
    let debug_mnemonics_preview = preview_slice
        .iter()
        .map(|&tok| disassemble_token(tok))
        .collect();

    EncodedModelInput {
        vocab_size: VOCAB_SIZE,
        max_seq_len,
        observer_seat: obs_clamped,
        permute_seed: perm.seed,
        permute_enabled: perm.permute_enabled,
        static_prefix_len,
        history_section_len,
        decision_frame_len,
        total_seq_len,
        truncated_history_steps: truncated_steps,
        sequence_tokens,
        legal_action_tokens,
        debug_card_bijection,
        debug_mnemonics_preview,
    }
}

/// Pure symbolic disassembler (`u16 -> anonymous mnemonic`) containing ZERO card labels or game words.
pub fn disassemble_token(tok: u16) -> String {
    match tok {
        0..=127 => format!("C#{:03}", tok),
        128..=512 => format!("I({})", tok - 128),
        513..=544 => format!("I({})", (tok as i32) - 545),
        545 => "M(0)".into(),
        546..=577 => format!("M(+2^{})", tok - 546),
        578..=609 => format!("M(-2^{})", tok - 578),
        610..=639 => format!("R#{}", tok - 610),
        TOK_BOS_PROGRAM => "[BOS_PROG]".into(),
        TOK_SEC_CARDS => "[SEC_CARDS]".into(),
        TOK_CARD_DEF => "CARD_DEF".into(),
        TOK_SEC_ZONES => "[SEC_ZONES]".into(),
        TOK_SEC_MONEY => "[SEC_MONEY]".into(),
        TOK_SEC_PATTERNS => "[SEC_PATS]".into(),
        TOK_SEC_BLOCKS => "[SEC_BLKS]".into(),
        TOK_EOS_STATIC_PREFIX => "[EOS_PREFIX]".into(),
        TOK_SEC_HISTORY => "[SEC_HIST]".into(),
        TOK_HISTORY_TRUNCATED => "[HIST_TRUNC]".into(),
        TOK_EVT_STEP => "EVT_STEP".into(),
        TOK_SEC_DECISION => "[SEC_DECISION]".into(),
        TOK_EOS_DECISION => "[EOS_DECISION]".into(),
        TOK_BOS_ACTION => "[BOS_ACT]".into(),
        TOK_EOS_ACTION => "[EOS_ACT]".into(),
        TOK_HIDDEN_CARD => "CARD_HIDDEN".into(),
        TOK_PART_INDEPENDENT => "PART_INDEP".into(),
        TOK_PART_ALT_PAIRS => "PART_PAIRS".into(),
        TOK_PART_DYN_PIVOT => "PART_PIVOT".into(),
        TOK_WILD_NONE => "WILD_NONE".into(),
        TOK_WILD_FIXED => "WILD_FIXED".into(),
        TOK_WILD_GRP_REG => "WILD_GRP_REG".into(),
        TOK_WILD_RANK_REG => "WILD_RNK_REG".into(),
        TOK_WILD_MARKER_REVEAL => "WILD_MARKER".into(),
        TOK_REMAP_NONE => "REMAP_NONE".into(),
        TOK_REMAP_RANK_REG => "REMAP_REG".into(),
        TOK_INIT_ACTOR_RANDOM => "ACT0_RND".into(),
        TOK_INIT_ACTOR_FIXED => "ACT0_FIX".into(),
        TOK_INIT_ACTOR_HOLDER => "ACT0_HOLD".into(),
        TOK_MONEY_ALLOW_NEG => "M_NEG_OK".into(),
        TOK_MONEY_NO_NEG => "M_NO_NEG".into(),
        TOK_MONEY_CAP_OWN => "M_CAP_OWN".into(),
        TOK_MONEY_ANTE_POT => "M_ANTE_POT".into(),
        TOK_VIS_PUBLIC_ALL => "VIS_ALL".into(),
        TOK_VIS_SHARED_PAIR => "VIS_PAIR".into(),
        TOK_VIS_TARGET_ONLY => "VIS_TGT".into(),
        TOK_BOOL_FALSE => "F".into(),
        TOK_BOOL_TRUE => "T".into(),
        TOK_NONE_SENTINEL => "NIL".into(),
        TOK_PAT_ADJ_CHAIN => "PAT_CHAIN".into(),
        TOK_PAT_UNIFORM_SCALE => "PAT_UNIFORM".into(),
        TOK_PAT_EXACT_MULTISET => "PAT_EXACT".into(),
        TOK_ATTACH_NONE..=TOK_ATTACH_TWO_PAIRS => format!("ATT#{}", tok - TOK_ATTACH_NONE),
        TOK_PART_PAT_CHAIN_TUPLE_PAIR => "PPAT_3N2".into(),
        TOK_PART_PAT_UNIFORM_PAIRS => "PPAT_PAIRS".into(),
        TOK_PART_PAT_COVER_DUP => "PPAT_COVER".into(),
        TOK_BLK_DEF => "BLK".into(),
        TOK_BLK_GUARD_JUMP => "OP_GUARD_JMP".into(),
        TOK_BLK_HALT => "HALT".into(),
        TOK_GUARD_PRIOR_LEN..=TOK_SEAT_REF_VAR => format!("CFG#{}", tok - 712),
        TOK_CARD_ATTRS => "CARD_ATTRS".into(),
        TOK_ACT_PASS => "ACT_PASS".into(),
        TOK_ACT_SELECT_OPTION => "ACT_OPT".into(),
        TOK_ACT_TRANSFER_CARDS => "ACT_XFER".into(),
        TOK_ACT_EMIT_SUBSET => "ACT_EMIT".into(),
        TOK_ACT_EXPOSE_TUPLE => "ACT_EXPOSE".into(),
        TOK_ACT_DECLARE_PARTITION => "ACT_PART".into(),
        TOK_MODE_SEQUENTIAL => "MODE_SEQ".into(),
        TOK_MODE_SIMUL_BARRIER => "MODE_BARRIER".into(),
        TOK_MODE_PRIO_INTERRUPT => "MODE_INTR".into(),
        TOK_MODE_TERMINAL => "MODE_TERM".into(),
        TOK_OBS_OMNISCIENT => "OBS_ALL".into(),
        TOK_SELF_PRIVATE_CARDS => "SELF_PRIV".into(),
        TOK_UNSEEN_CARD_POOL => "UNSEEN_POOL".into(),
        TOK_PUBLIC_TABLE_CARDS => "PUB_TABLE".into(),
        TOK_AUX0_CARDS => "AUX0".into(),
        TOK_MARKER_CARD => "MARKER".into(),
        TOK_ACTIVE_WILD_SET => "WILDS".into(),
        TOK_MEM_ACTIVE_SUBSET => "MEM_SUBSET".into(),
        TOK_MEM_LAST_SINGLE => "MEM_SINGLE".into(),
        TOK_GLOBAL_SCALARS => "SCALARS".into(),
        TOK_GLOBAL_REGS => "REGS".into(),
        TOK_SEAT_ANCHOR => "SEAT".into(),
        TOK_SEAT_PUBLIC_CARDS => "SEAT_PUB".into(),
        TOK_SEAT_DEDUCED_ELIM => "DEDUCED_NO".into(),
        TOK_HIDDEN_ZONE_ANCHOR => "HID_ZONE".into(),
        TOK_REL_SELF => "REL_SELF".into(),
        TOK_REL_ALLY => "REL_ALLY".into(),
        TOK_REL_FOE => "REL_FOE".into(),
        TOK_REL_UNKNOWN => "REL_UNK".into(),
        770..=779 => format!("S+{}", tok - 770),
        TOK_SEAT_REG_ANCHOR => "SEAT_REG".into(),
        TOK_TARGET_SEAT_TAG => "TGT_SEAT".into(),
        TOK_EFF_GROUP_REMAP => "EFF_GRP".into(),
        TOK_LOCKED_CARD_MASK => "LOCK_MASK".into(),
        TOK_BOX_DECL => "BOX_DECL".into(),
        TOK_INIT_SEAT_VAR => "INIT_SVAR".into(),
        TOK_GUARD_SEAT_VAR_GE => "GUARD_SVAR_GE".into(),
        TOK_BLK_KEEPER_OP => "OP_KEEPER".into(),
        TOK_BLK_RANDOM_OP => "OP_RANDOM".into(),
        TOK_BLK_PLAYER_SELECT => "OP_PLY_SEL".into(),
        TOK_SEAT_BOX2_CARDS => "SEAT_BOX2".into(),
        TOK_CARRY_VARS => "CARRY_VARS".into(),
        TOK_BLK_CALL_SUB => "OP_CALL".into(),
        TOK_BLK_RET_SUB => "OP_RET".into(),
        TOK_BLK_PLAYER_YIELD => "OP_PLY_YIELD".into(),
        TOK_GUARD_CMP_VARS => "GUARD_CMP".into(),
        TOK_GUARD_SITE_OCC => "GUARD_SITE_OCC".into(),
        TOK_FRAME_DEPTH_TAG => "FRAME_STACK".into(),
        TOK_SEAT_KNOWN_PRIVATE_CARDS => "SEAT_KNOWN_PRIV".into(),
        _ => format!("RSV#{}", tok),
    }
}

// ============================================================================
// Part 4: Transformer Training Ground-Truth Belief, 51-Bucket Value & Fast Leaf Deltas
// ============================================================================

/// Number of observer-relative hidden containers for Pointer Belief Head (`0..9` = relative seat
/// pools `S+0 .. S+9`, `10` = `Source`, `11` = `Aux0`, `12` = `Aux1` + hidden global boxes).
pub const BELIEF_NUM_CONTAINERS: usize = MAX_SEATS + 3;
/// Fixed observer-relative normalized state & relative-root delta dimension for `< 0.5M` `Fast Leaf Head`.
pub const FAST_LEAF_FEATURE_DIM: usize = 64;
/// Number of symmetric log-scale payoff distribution buckets (`idx=25` is `0.0`).
pub const NUM_VALUE_BUCKETS: usize = 51;

/// Symmetric 51-bucket value distribution centers in normalized `unit_stake` units (`[-16384, +16384]`).
/// Every adjacent span `C[k+1] - C[k]` is an exact power of two for lossless IEEE-754 Two-Hot expectation.
pub const SYMLOG_51_CENTERS: [f32; NUM_VALUE_BUCKETS] = [
    -16384.0, -8192.0, -4096.0, -2048.0, -1536.0, -1024.0, -768.0, -512.0, -384.0, -256.0, -192.0,
    -128.0, -96.0, -64.0, -48.0, -32.0, -24.0, -16.0, -12.0, -8.0, -6.0, -4.0, -3.0, -2.0, -1.0,
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0,
    256.0, 384.0, 512.0, 768.0, 1024.0, 1536.0, 2048.0, 4096.0, 8192.0, 16384.0,
];

/// Projects raw payoff `net_delta` normalized by `unit_stake = rule.spec.money.ante.max(1)` onto
/// `SYMLOG_51_CENTERS` via expectation-preserving Two-Hot interpolation `(lo_idx, hi_idx, hi_weight)`
/// such that `(1.0 - hi_weight) * C[lo_idx] + hi_weight * C[hi_idx] == clamp(net_delta / unit_stake)`.
#[inline]
pub fn encode_value_symlog51_twohot(net_delta: i64, unit_stake: i64) -> (u8, u8, f32) {
    if net_delta == 0 {
        return (25, 25, 0.0);
    }
    let denom = (unit_stake.max(1)) as f64;
    let x = (net_delta as f64) / denom;
    let c_min = SYMLOG_51_CENTERS[0] as f64;
    let c_max = SYMLOG_51_CENTERS[NUM_VALUE_BUCKETS - 1] as f64;
    if x <= c_min {
        return (0, 0, 0.0);
    }
    if x >= c_max {
        let last = (NUM_VALUE_BUCKETS - 1) as u8;
        return (last, last, 0.0);
    }
    let mut lo = 0usize;
    let mut hi = NUM_VALUE_BUCKETS - 1;
    while lo + 1 < hi {
        let mid = (lo + hi) >> 1;
        if (SYMLOG_51_CENTERS[mid] as f64) <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let c_lo = SYMLOG_51_CENTERS[lo] as f64;
    let c_hi = SYMLOG_51_CENTERS[hi] as f64;
    let w = ((x - c_lo) / (c_hi - c_lo)).clamp(0.0, 1.0) as f32;
    if w <= 0.0 {
        (lo as u8, lo as u8, 0.0)
    } else if w >= 1.0 {
        (hi as u8, hi as u8, 0.0)
    } else {
        (lo as u8, hi as u8, w)
    }
}

/// Single source of truth partitioning all `0..MAX_ZONES (40)` physical card instances unknown to `obs`
/// into `0..BELIEF_NUM_CONTAINERS (13)` mutually exclusive & collectively exhaustive Sinkhorn containers:
/// - `None` if `(inst.known_mask & (1 << obs)) != 0` (already known to `obs`);
/// - `Some(0..N)` for `zone_seat_private(s)` (`4..14`), unrevealed `zone_seat_public(s)` (`14..24`),
///   and `zone_seat_box(2, s)` (`26..36`) mapped to relative seat `(s + n_seats - obs) % n_seats`;
/// - `Some(10)` (`MAX_SEATS`) for `ZONE_SOURCE` (`0`, including `source_tail_reserve`);
/// - `Some(11)` (`MAX_SEATS + 1`) for `ZONE_AUX0` (`2`);
/// - `Some(12)` (`MAX_SEATS + 2`) for `ZONE_AUX1` (`3`), unrevealed `ZONE_PUBLIC` (`1`),
///   `ZONE_STAGING` (`24`), `ZONE_MARKER` (`25`), and `zone_global_box(6..=9)` (`36..40`).
#[inline(always)]
pub fn classify_hidden_belief_container(
    inst: &crate::state::CardInst,
    obs: u8,
    n_seats: u8,
) -> Option<usize> {
    let n = n_seats.clamp(1, MAX_SEATS as u8);
    let obs_c = obs.min(n - 1);
    if (inst.known_mask & (1u16 << obs_c)) != 0 {
        return None;
    }
    let z = inst.zone_id;
    if z >= 4 && z < 4 + n {
        let s = z - 4;
        Some(((s + n - obs_c) % n) as usize)
    } else if z >= 14 && z < 14 + n {
        let s = z - 14;
        Some(((s + n - obs_c) % n) as usize)
    } else if z >= 26 && z < 26 + n {
        let s = z - 26;
        Some(((s + n - obs_c) % n) as usize)
    } else if z == ZONE_SOURCE {
        Some(MAX_SEATS)
    } else if z == ZONE_AUX0 {
        Some(MAX_SEATS + 1)
    } else {
        Some(MAX_SEATS + 2)
    }
}

/// Writes the exact omniscient ground-truth hidden card assignment matrix in permuted anonymous
/// card-token space (`0..128`) for `Pointer Belief Head` Sinkhorn supervision (`L_Belief`):
/// - `out_matrix`: `[BELIEF_NUM_CONTAINERS * 128]` (`u8` counts of cards UNKNOWN to `observer_seat`)
/// - `out_capacities`: `[BELIEF_NUM_CONTAINERS]` (`u16` total unknown cards in each container)
/// - `out_unseen_by_tok`: `[128]` (`u8` total unknown copies per permuted `card_tok 0..127`)
///
/// Strict Sinkhorn marginal conservation holds:
/// `sum_c out_matrix[m, c] == out_capacities[m]` and `sum_m out_matrix[m, c] == out_unseen_by_tok[c]`.
pub fn encode_belief_ground_truth(
    rule: &CompiledRule,
    st: &VmState,
    observer_seat: u8,
    perm: &SymmetryPermuter,
    out_matrix: &mut [u8],
    out_capacities: &mut [u16],
    out_unseen_by_tok: &mut [u8],
) {
    debug_assert!(out_matrix.len() >= BELIEF_NUM_CONTAINERS * 128);
    debug_assert!(out_capacities.len() >= BELIEF_NUM_CONTAINERS);
    debug_assert!(out_unseen_by_tok.len() >= 128);

    out_matrix[..BELIEF_NUM_CONTAINERS * 128].fill(0);
    out_capacities[..BELIEF_NUM_CONTAINERS].fill(0);
    out_unseen_by_tok[..128].fill(0);

    let n_seats = st.num_seats.clamp(1, MAX_SEATS as u8);
    let obs = observer_seat.min(n_seats - 1);
    let _ = rule;

    for inst in &st.instances[..(st.num_cards as usize)] {
        let Some(container_idx) = classify_hidden_belief_container(inst, obs, n_seats) else {
            continue;
        };
        let c_tok = (perm.card_tok(inst.type_id) as usize) & 127;
        out_matrix[container_idx * 128 + c_tok] =
            out_matrix[container_idx * 128 + c_tok].saturating_add(1);
        out_capacities[container_idx] = out_capacities[container_idx].saturating_add(1);
        out_unseen_by_tok[c_tok] = out_unseen_by_tok[c_tok].saturating_add(1);
    }
}

#[inline]
fn sym_log_norm(v: i64, scale: f32) -> f32 {
    if v == 0 {
        0.0
    } else {
        let sign = if v > 0 { 1.0f32 } else { -1.0f32 };
        sign * ((v.unsigned_abs() as f32) + 1.0).ln() / scale
    }
}

/// Encodes a 64-dim observer-projected normalized `f32` vector for `Fast Leaf Head` (`L_FastLeafDistill`
/// and rapid IS-MCTS leaf evaluation):
/// - `[0..32]`: Strictly `observer_seat`-visible current leaf summary + zero-prior `cards_rom`-derived
///   known private hand `eff_rank` quartiles, wildcard ratio, max multiplicity, and relative seat hand ratios.
/// - `[32..64]`: Exact relative deltas of `leaf_st` against `root_st` (or episode initial baseline when
///   `root_st == None`) in `observer_seat`-relative seat order (hand count deltas, `net_delta` & pot deltas,
///   captured score deltas, log-multiplier deltas, completion/elimination bit deltas, and step advancement).
///   When `root_st == Some(leaf_st)`, `[32..64]` is identically `0.0`. Zero hidden opponent state is ever read.
pub fn encode_fast_leaf_features_delta(
    rule: &CompiledRule,
    leaf_st: &VmState,
    root_st: Option<&VmState>,
    observer_seat: u8,
    out_feat: &mut [f32],
) {
    debug_assert!(out_feat.len() >= FAST_LEAF_FEATURE_DIM);
    out_feat[..FAST_LEAF_FEATURE_DIM].fill(0.0);

    let n_seats = leaf_st.num_seats.clamp(1, MAX_SEATS as u8);
    let obs = observer_seat.min(n_seats - 1);
    let obs_usize = obs as usize;
    let obs_bit = 1u16 << obs;
    let tot_cards = (leaf_st.num_cards.max(1)) as f32;
    let max_steps = (rule.spec.max_steps_guard.max(1)) as f32;

    let dyn_vis = (0..MAX_REGS).all(|r| {
        (rule.dyn_attr_regs_mask & (1u16 << r)) == 0 || (leaf_st.reg_vis[r] & obs_bit) != 0
    });
    let obs_hz = zone_seat_private(obs);
    let min_r = rule.distinct_ranks.first().copied().unwrap_or(0) as f32;
    let max_r = rule.distinct_ranks.last().copied().unwrap_or(1) as f32;
    let r_span = (max_r - min_r).max(1.0);

    let mut unseen_total = 0u16;
    let mut hand_ranks = [0.0f32; crate::ir::MAX_CARDS];
    let mut hand_known_cnt = 0usize;
    let mut hand_type_counts = [0u8; MAX_TYPES];
    let mut wild_in_hand = 0usize;
    let mut hand_score_sum = 0i32;

    for inst in &leaf_st.instances[..(leaf_st.num_cards as usize)] {
        if (inst.known_mask & obs_bit) == 0 {
            unseen_total = unseen_total.saturating_add(1);
            continue;
        }
        if inst.zone_id == obs_hz {
            let t = (inst.type_id as usize) & (MAX_TYPES - 1);
            hand_type_counts[t] = hand_type_counts[t].saturating_add(1);
            let r_val = if dyn_vis {
                leaf_st.eff_rank[t]
            } else {
                rule.cards_rom[t].rank
            };
            let nr = ((r_val as f32 - min_r) / r_span).clamp(-1.0, 2.0);
            if hand_known_cnt < hand_ranks.len() {
                hand_ranks[hand_known_cnt] = nr;
                hand_known_cnt += 1;
            }
            if dyn_vis && (leaf_st.wild_mask & (1u128 << t)) != 0 {
                wild_in_hand += 1;
            }
            hand_score_sum = hand_score_sum.saturating_add(rule.cards_rom[t].score as i32);
        }
    }
    if hand_known_cnt > 1 {
        hand_ranks[..hand_known_cnt]
            .sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    }
    let mut max_mult_in_hand = 0u8;
    for &c in &hand_type_counts[..rule.num_types.min(MAX_TYPES)] {
        if c > max_mult_in_hand {
            max_mult_in_hand = c;
        }
    }

    // [0..14]: Global observer-visible scalar summary
    out_feat[0] = (n_seats as f32) / 10.0;
    out_feat[1] = (leaf_st.step_count as f32 / max_steps).min(1.5);
    out_feat[2] = (leaf_st.block_pc as f32) / 255.0;
    out_feat[3] = (leaf_st.pending_mode as u8 as f32) / 3.0;
    out_feat[4] = (((leaf_st.current_seat + n_seats - obs) % n_seats) as f32) / (n_seats as f32);
    out_feat[5] = (((leaf_st.pivot_seat + n_seats - obs) % n_seats) as f32) / (n_seats as f32);
    out_feat[6] = ((leaf_st.money.global_mult.max(1) as f32).ln()) / 8.0;
    out_feat[7] = sym_log_norm(leaf_st.money.pot, 16.0);
    out_feat[8] = sym_log_norm(leaf_st.staging_score_acc as i64, 8.0);
    out_feat[9] = (unseen_total as f32) / tot_cards;
    out_feat[10] = (leaf_st.zone_totals[ZONE_AUX0 as usize] as f32) / tot_cards;
    out_feat[11] = (leaf_st.zone_totals[ZONE_AUX1 as usize] as f32) / tot_cards;
    out_feat[12] = (leaf_st.zone_totals[ZONE_PUBLIC as usize] as f32) / tot_cards;
    let act_slot = &leaf_st.mem_slots[MEM_ACTIVE_SUBSET];
    out_feat[13] = if act_slot.occupied {
        0.5 + (act_slot.tier as f32) * 0.1 + (act_slot.primary_key as f32) / 100.0
    } else {
        0.0
    };

    // [14..22]: Zero-prior `cards_rom`-derived observer known hand strength statistics
    out_feat[14] = (leaf_st.zone_totals[obs_hz as usize] as f32) / tot_cards;
    if hand_known_cnt > 0 {
        out_feat[15] = hand_ranks[(hand_known_cnt - 1) / 4];
        out_feat[16] = hand_ranks[(hand_known_cnt - 1) / 2];
        out_feat[17] = hand_ranks[((hand_known_cnt - 1) * 3) / 4];
        out_feat[18] = hand_ranks[hand_known_cnt - 1];
        out_feat[19] = (wild_in_hand as f32) / (hand_known_cnt as f32);
    }
    out_feat[20] = (max_mult_in_hand as f32) / 8.0;
    out_feat[21] = sym_log_norm(hand_score_sum as i64, 8.0);

    // [22..32]: Observer-relative seat physical hand ratios (`rel = 0 .. N-1`)
    for rel in 0..n_seats {
        let s = (obs + rel) % n_seats;
        let hz = zone_seat_private(s) as usize;
        out_feat[22 + (rel as usize)] = (leaf_st.zone_totals[hz] as f32) / tot_cards;
    }

    // [32..64]: Relative deltas against `root_st` (or episode initial baseline when `root_st == None`)
    let init_hand = rule.spec.setup.deal_per_seat as i32;
    let init_ante = rule.spec.money.ante.max(0);
    let init_net = -init_ante;
    let init_pot = if rule.spec.money.ante_to_pot {
        init_ante.saturating_mul(n_seats as i64)
    } else {
        0
    };

    let obs_known_role = (leaf_st.partition_known_mask[obs_usize] & obs_bit) != 0
        && leaf_st.partition_group[obs_usize] != 255;

    let mut ally_score_delta = 0i64;
    let mut other_score_delta = 0i64;

    for rel in 0..n_seats {
        let s = ((obs + rel) % n_seats) as usize;
        let hz = zone_seat_private(s as u8) as usize;
        let leaf_hand = leaf_st.zone_totals[hz] as i32;
        let root_hand = root_st.map_or(init_hand, |r| r.zone_totals[hz] as i32);
        out_feat[32 + (rel as usize)] = ((leaf_hand - root_hand) as f32) / tot_cards;

        let leaf_net = leaf_st.money.net_delta[s];
        let root_net = root_st.map_or(init_net, |r| r.money.net_delta[s]);
        out_feat[42 + (rel as usize)] = sym_log_norm(leaf_net.saturating_sub(root_net), 10.0);

        let leaf_sc = leaf_st.captured_scores[s] as i64;
        let root_sc = root_st.map_or(0i64, |r| r.captured_scores[s] as i64);
        let sc_diff = leaf_sc.saturating_sub(root_sc);
        if rel == 0 {
            out_feat[52] = sym_log_norm(sc_diff, 8.0);
        } else {
            let is_known_ally = obs_known_role
                && (leaf_st.partition_known_mask[s] & obs_bit) != 0
                && leaf_st.partition_group[s] == leaf_st.partition_group[obs_usize];
            if is_known_ally {
                ally_score_delta = ally_score_delta.saturating_add(sc_diff);
            } else {
                other_score_delta = other_score_delta.saturating_add(sc_diff);
            }
        }
    }
    out_feat[53] = sym_log_norm(ally_score_delta, 8.0);
    out_feat[54] = sym_log_norm(other_score_delta, 8.0);

    let leaf_smult_ln = (leaf_st.money.seat_mult[obs_usize].max(1) as f32).ln();
    let root_smult_ln = root_st.map_or(0.0f32, |r| (r.money.seat_mult[obs_usize].max(1) as f32).ln());
    out_feat[55] = (leaf_smult_ln - root_smult_ln) / 8.0;

    let leaf_obs_fin = f32::from(u8::from((leaf_st.finished_mask & obs_bit) != 0));
    let root_obs_fin = root_st.map_or(0.0f32, |r| f32::from(u8::from((r.finished_mask & obs_bit) != 0)));
    out_feat[56] = leaf_obs_fin - root_obs_fin;

    let leaf_obs_elim = f32::from(u8::from((leaf_st.eliminated_mask & obs_bit) != 0));
    let root_obs_elim = root_st.map_or(0.0f32, |r| f32::from(u8::from((r.eliminated_mask & obs_bit) != 0)));
    out_feat[57] = leaf_obs_elim - root_obs_elim;

    let leaf_fincnt = leaf_st.finish_count as i32;
    let root_fincnt = root_st.map_or(0i32, |r| r.finish_count as i32);
    out_feat[58] = ((leaf_fincnt - root_fincnt) as f32) / (n_seats as f32);

    let leaf_term = f32::from(u8::from(leaf_st.is_terminal()));
    let root_term = root_st.map_or(0.0f32, |r| f32::from(u8::from(r.is_terminal())));
    out_feat[59] = leaf_term - root_term;

    let leaf_step = leaf_st.step_count as i32;
    let root_step = root_st.map_or(0i32, |r| r.step_count as i32);
    out_feat[60] = (((leaf_step - root_step) as f32) / max_steps).clamp(-1.5, 1.5);

    let leaf_gmult_ln = (leaf_st.money.global_mult.max(1) as f32).ln();
    let root_gmult_ln = root_st.map_or(0.0f32, |r| (r.money.global_mult.max(1) as f32).ln());
    out_feat[61] = (leaf_gmult_ln - root_gmult_ln) / 8.0;

    let root_pot = root_st.map_or(init_pot, |r| r.money.pot);
    out_feat[62] = sym_log_norm(leaf_st.money.pot.saturating_sub(root_pot), 16.0);

    let root_staging = root_st.map_or(0i32, |r| r.staging_score_acc);
    out_feat[63] = sym_log_norm((leaf_st.staging_score_acc - root_staging) as i64, 8.0);
}

/// Encodes a compact 64-dim observer-relative normalized `f32` state vector for `Fast Leaf Head`
/// (`L_FastLeafDistill` & rapid leaf value/policy evaluation without full Transformer self-attention).
/// Zero hidden opponent information is ever read.
pub fn encode_fast_leaf_features(
    rule: &CompiledRule,
    st: &VmState,
    observer_seat: u8,
    out_feat: &mut [f32],
) {
    encode_fast_leaf_features_delta(rule, st, None, observer_seat, out_feat);
}
