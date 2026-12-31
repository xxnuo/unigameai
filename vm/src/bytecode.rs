//! Self-Contained `.ugbc` Binary Bytecode Container, Static Bytecode Verifier,
//! Binary `UGST` State Snapshot Codec, and Cross-Backend Differential Verification Engine.
//!
//! Operates with **ZERO JavaScript / Oxc dependencies** (`--no-default-features` compatible).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::compiler::{
    CompiledBlockKind, CompiledRule, CompiledSchedule, CompiledYieldDomain, BLOCK_HALT,
    BLOCK_TRAP_NON_YIELDING,
};
use crate::ir::{
    AluBinOp, AttachmentSpec, BlockKind, BlockSpec, BoxAddr, BoxDecl, BoxVisSpec, CardDef,
    CardIdMask128, CmpOp, CountSource, DiscreteOptionSpec, GroupRemap, GuardCond, InitSeatVarSpec,
    InitialActorPolicy, ItemSelector, ItemTargetRule, KeeperMicroOp, MarkerWildSpec,
    PartitionMode, PartitionPatternSpec, PlayerScheduleMode, RandomMicroOp, RankRemap, ReduceMode,
    RoleGroupList, RuleSpec, SeatRef, SeatTarget, SelectorExtremum, SetupSpec, SiteFilter, SiteSel,
    SiteSource, SubsetPatternKind, SubsetPatternSpec, TargetBoxCond, TargetSeatScope, VarDest,
    VarOperand, WildSelector, YieldDomain, YieldSchedule, MAX_BLOCKS, MAX_CARDS, MAX_MEM_SLOTS,
    MAX_REGS, MAX_SEATS, MAX_TYPES, MAX_ZONES,
};
use crate::machine::{legal_actions, new_episode, step_fast};
use crate::money::MoneyRuleSpec;
use crate::simd_ops::FastRng;
use crate::snapshot::{action_signature, compute_infoset_key};
use crate::state::{
    zone_global_box, ActionOp, CallFrame, CardInst, MemPlaySlot, PendingMode, VmAction, VmState,
    MAX_CALL_FRAMES, MAX_SEAT_REGS,
};

pub const UGBC_MAGIC: [u8; 4] = *b"UGBC";
pub const UGBC_VERSION_V1: u16 = 1;
pub const UGBC_VERSION: u16 = 2;
pub const UGBC_FLAG_STRIPPED: u16 = 1 << 0;
pub const UGBC_FLAG_VERIFIED: u16 = 1 << 1;
pub const UGBC_HEADER_LEN: usize = 24;

const UGBC_V2_TARGET_EMPTY: u8 = 254;
const UGBC_V2_TARGET_HALT: u8 = BLOCK_HALT;

pub const UGST_MAGIC: [u8; 4] = *b"UGST";
pub const UGST_VERSION: u16 = 1;
pub const UGST_HEADER_LEN: usize = 24;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BytecodeVerifyReport {
    pub num_blocks: usize,
    pub num_types: usize,
    pub total_cards: u16,
    pub num_seats: u8,
    pub non_yielding_acyclic: bool,
    pub max_non_yielding_depth: usize,
    pub checksum64: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DifferentialAuditReport {
    pub rule_key: String,
    pub episodes: u32,
    pub total_cpu_steps: u64,
    pub ugbc_bytes_len: usize,
    pub ugst_bytes_len: usize,
    pub scalar_vs_simd_exact: bool,
    pub ugbc_roundtrip_exact: bool,
    pub ugst_snapshot_exact: bool,
    pub conservation_all_ok: bool,
    pub zero_sum_all_ok: bool,
}

#[inline]
pub fn hash_bytes64(bytes: &[u8]) -> u64 {
    hash_bytes64_slices(&[bytes])
}

/// Streaming 64-bit FNV/SplitMix hash over consecutive slices where every non-final slice
/// has length divisible by 8 (bit-exact with concatenating the slices into a single buffer,
/// with zero temporary heap allocation).
#[inline]
fn hash_bytes64_slices(slices: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (si, &bytes) in slices.iter().enumerate() {
        debug_assert!(si + 1 == slices.len() || bytes.len() % 8 == 0);
        for chunk in bytes.chunks(8) {
            let mut word = 0u64;
            for (i, &b) in chunk.iter().enumerate() {
                word |= (b as u64) << (i * 8);
            }
            h = (h ^ word).wrapping_mul(0x0000_0100_0000_01b3);
            h ^= h >> 31;
        }
    }
    let mut z = h.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Strips all human-readable debug labels (`title`, `CardDef.label`, `Pattern.name`, `BlockSpec.id`)
/// into canonical numeric symbols so a stripped `.ugbc` binary image contains ZERO text strings.
pub fn strip_spec_debug_strings(spec: &RuleSpec) -> RuleSpec {
    let mut out = spec.clone();
    out.title.clear();
    for c in &mut out.cards {
        c.label.clear();
    }
    for p in &mut out.subset_patterns {
        p.name.clear();
    }
    for pp in &mut out.partition_patterns {
        match pp {
            crate::ir::PartitionPatternSpec::ChainTuplePlusPair { name, .. }
            | crate::ir::PartitionPatternSpec::UniformPairs { name, .. }
            | crate::ir::PartitionPatternSpec::CoverSetPlusOneDup { name, .. }
            | crate::ir::PartitionPatternSpec::DisjointDomainCover { name, .. } => name.clear(),
        }
    }
    let id_map: std::collections::HashMap<String, String> = spec
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id.clone(), format!("B{}", i)))
        .collect();
    let map_lbl = |s: &str| -> String {
        if s.is_empty() || s == "HALT" {
            s.to_string()
        } else {
            id_map.get(s).cloned().unwrap_or_else(|| s.to_string())
        }
    };
    for (i, blk) in out.blocks.iter_mut().enumerate() {
        blk.id = format!("B{}", i);
        match &mut blk.kind {
            BlockKind::GuardJump {
                then_block,
                else_block,
                ..
            } => {
                *then_block = map_lbl(then_block);
                *else_block = map_lbl(else_block);
            }
            BlockKind::KeeperOp { next_block, .. }
            | BlockKind::RandomOp { next_block, .. }
            | BlockKind::PlayerSelect { next_block, .. } => {
                *next_block = map_lbl(next_block);
            }
            BlockKind::CallSub {
                target_block,
                return_block,
                ..
            } => {
                *target_block = map_lbl(target_block);
                *return_block = map_lbl(return_block);
            }
            BlockKind::RetSub { fallback_block } => {
                *fallback_block = map_lbl(fallback_block);
            }
            BlockKind::PlayerYield {
                schedule,
                next_block,
                ..
            } => {
                *next_block = map_lbl(next_block);
                if let crate::ir::YieldSchedule::PriorityInterrupt {
                    on_all_pass_block,
                    push_return_block,
                    ..
                } = schedule
                {
                    *on_all_pass_block = map_lbl(on_all_pass_block);
                    if let Some(pr) = push_return_block {
                        *pr = map_lbl(pr);
                    }
                }
            }
        }
    }
    out
}

fn wrap_ugbc_container(
    rule: &CompiledRule,
    version: u16,
    strip_debug: bool,
    payload: &[u8],
) -> Result<Vec<u8>, String> {
    if payload.len() > (u32::MAX as usize) {
        return Err("UGBC payload exceeds u32 ceiling".into());
    }
    let flags = UGBC_FLAG_VERIFIED | if strip_debug { UGBC_FLAG_STRIPPED } else { 0 };
    let mut header_pre = [0u8; 16];
    header_pre[0..4].copy_from_slice(&UGBC_MAGIC);
    header_pre[4..6].copy_from_slice(&version.to_le_bytes());
    header_pre[6..8].copy_from_slice(&flags.to_le_bytes());
    header_pre[8..12].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    header_pre[12..14].copy_from_slice(&(rule.bytecode.len() as u16).to_le_bytes());
    header_pre[14] = rule.num_types as u8;
    header_pre[15] = rule.spec.num_seats;

    let checksum = hash_bytes64_slices(&[&header_pre, payload]);

    let mut out = Vec::with_capacity(UGBC_HEADER_LEN + payload.len());
    out.extend_from_slice(&header_pre);
    out.extend_from_slice(&checksum.to_le_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

/// Encodes a verified `CompiledRule` into a legacy `UGBC v1` (JSON payload) container.
/// Retained for backward-compatibility testing and `v1` vs `v2` size/speed benchmarking.
pub fn encode_ugbc_bytes_v1(rule: &CompiledRule, strip_debug: bool) -> Result<Vec<u8>, String> {
    let _ver = verify_bytecode_static(rule)?;
    let target_spec = if strip_debug {
        strip_spec_debug_strings(&rule.spec)
    } else {
        rule.spec.clone()
    };
    let payload = serde_json::to_vec(&target_spec).map_err(|e| format!("UGBC v1 encode: {}", e))?;
    wrap_ugbc_container(rule, UGBC_VERSION_V1, strip_debug, &payload)
}

/// Encodes a verified `CompiledRule` into a self-contained `UGBC v2` pure-binary bytecode container
/// (zero JSON text overhead; `decode_ugbc_bytes` seamlessly decodes both `v1` and `v2`).
pub fn encode_ugbc_bytes(rule: &CompiledRule, strip_debug: bool) -> Result<Vec<u8>, String> {
    let _ver = verify_bytecode_static(rule)?;
    let payload = encode_rule_spec_v2(&rule.spec, strip_debug)?;
    wrap_ugbc_container(rule, UGBC_VERSION, strip_debug, &payload)
}

/// Decodes and statically verifies a `.ugbc` binary bytecode container without any JS/TS engine.
/// Automatically dispatches `version == 1` (legacy JSON payload) and `version == 2` (compact pure binary).
pub fn decode_ugbc_bytes(bytes: &[u8]) -> Result<CompiledRule, String> {
    if bytes.len() < UGBC_HEADER_LEN {
        return Err(format!(
            "UGBC Error: truncated header ({} < {} bytes)",
            bytes.len(),
            UGBC_HEADER_LEN
        ));
    }
    if bytes[0..4] != UGBC_MAGIC {
        return Err("UGBC Error: invalid magic header (expected 'UGBC')".into());
    }
    let ver = u16::from_le_bytes([bytes[4], bytes[5]]);
    if ver != UGBC_VERSION_V1 && ver != UGBC_VERSION {
        return Err(format!(
            "UGBC Error: unsupported bytecode version {} (expected {} or {})",
            ver, UGBC_VERSION_V1, UGBC_VERSION
        ));
    }
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    let payload_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if bytes.len() != UGBC_HEADER_LEN + payload_len {
        return Err(format!(
            "UGBC Error: size mismatch (header declares {} payload bytes, actual {})",
            payload_len,
            bytes.len() - UGBC_HEADER_LEN
        ));
    }
    let expected_sum = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]);
    let payload = &bytes[UGBC_HEADER_LEN..];
    let actual_sum = hash_bytes64_slices(&[&bytes[0..16], payload]);
    if actual_sum != expected_sum {
        return Err(format!(
            "UGBC Error: integrity checksum mismatch (expected 0x{:016x}, got 0x{:016x})",
            expected_sum, actual_sum
        ));
    }

    let hdr_blocks = u16::from_le_bytes([bytes[12], bytes[13]]) as usize;
    let hdr_types = bytes[14] as usize;
    let hdr_seats = bytes[15];

    let spec: RuleSpec = match ver {
        UGBC_VERSION_V1 => {
            serde_json::from_slice(payload).map_err(|e| format!("UGBC v1 decode error: {}", e))?
        }
        UGBC_VERSION => decode_rule_spec_v2(payload, (flags & UGBC_FLAG_STRIPPED) != 0)?,
        _ => unreachable!(),
    };
    let compiled = CompiledRule::compile(spec)?;
    if compiled.bytecode.len() != hdr_blocks
        || compiled.num_types != hdr_types
        || compiled.spec.num_seats != hdr_seats
    {
        return Err("UGBC Error: header metadata does not match compiled bytecode".into());
    }
    verify_bytecode_static(&compiled)?;
    Ok(compiled)
}

#[inline]
pub fn is_ugbc_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && bytes[0..4] == UGBC_MAGIC
}

fn check_seat_ref_bounds(sr: SeatRef, num_seats: u8, pc: usize) -> Result<(), String> {
    match sr {
        SeatRef::Fixed(s) if s >= num_seats => Err(format!(
            "Verifier Error @PC {}: Fixed seat {} >= num_seats {}",
            pc, s, num_seats
        )),
        SeatRef::FromGlobalVar(r) if (r as usize) >= MAX_REGS => Err(format!(
            "Verifier Error @PC {}: FromGlobalVar({}) >= MAX_REGS {}",
            pc, r, MAX_REGS
        )),
        _ => Ok(()),
    }
}

fn check_box_addr_bounds(b: BoxAddr, num_seats: u8, pc: usize) -> Result<(), String> {
    match b {
        BoxAddr::Global(slot) => {
            let z = zone_global_box(slot) as usize;
            if z >= MAX_ZONES {
                return Err(format!("Verifier Error @PC {}: global box {} out of range", pc, slot));
            }
            Ok(())
        }
        BoxAddr::SeatSlot { slot, seat } => {
            if slot > 2 {
                return Err(format!("Verifier Error @PC {}: seat box slot {} > 2", pc, slot));
            }
            check_seat_ref_bounds(seat, num_seats, pc)
        }
    }
}

fn check_var_dest_bounds(dst: VarDest, num_seats: u8, pc: usize) -> Result<(), String> {
    match dst {
        VarDest::GlobalVar(r) if (r as usize) >= MAX_REGS => Err(format!(
            "Verifier Error @PC {}: VarDest::GlobalVar({}) >= {}",
            pc, r, MAX_REGS
        )),
        VarDest::SeatVar { target, reg } => {
            if (reg as usize) >= MAX_SEAT_REGS {
                return Err(format!(
                    "Verifier Error @PC {}: VarDest::SeatVar reg {} >= {}",
                    pc, reg, MAX_SEAT_REGS
                ));
            }
            match target {
                crate::ir::SeatTarget::AllSeats => Ok(()),
                crate::ir::SeatTarget::OneSeat(sr) | crate::ir::SeatTarget::OtherThan(sr) => {
                    check_seat_ref_bounds(sr, num_seats, pc)
                }
            }
        }
        _ => Ok(()),
    }
}

fn check_var_op_bounds(vo: VarOperand, num_seats: u8, pc: usize) -> Result<(), String> {
    match vo {
        VarOperand::GlobalVar(r) if (r as usize) >= MAX_REGS => Err(format!(
            "Verifier Error @PC {}: VarOperand::GlobalVar({}) >= {}",
            pc, r, MAX_REGS
        )),
        VarOperand::SeatVar { seat, reg } => {
            check_seat_ref_bounds(seat, num_seats, pc)?;
            if (reg as usize) >= MAX_SEAT_REGS {
                return Err(format!(
                    "Verifier Error @PC {}: VarOperand::SeatVar reg {} >= {}",
                    pc, reg, MAX_SEAT_REGS
                ));
            }
            Ok(())
        }
        VarOperand::MoneyBalance(sr)
        | VarOperand::SeatIndex(sr)
        | VarOperand::PartitionGroupOf(sr)
        | VarOperand::PartitionGroupFinished(sr)
        | VarOperand::EmitCount(sr)
        | VarOperand::IsSeatActive(sr)
        | VarOperand::IsSeatFinished(sr)
        | VarOperand::IsPartitionReady(sr)
        | VarOperand::NextActiveSeat(sr)
        | VarOperand::SeatMult(sr)
        | VarOperand::CapturedScore(sr) => check_seat_ref_bounds(sr, num_seats, pc),
        VarOperand::BoxCount(b) | VarOperand::BoxScoreSum(b) => {
            check_box_addr_bounds(b, num_seats, pc)
        }
        VarOperand::BoxHasAttrCol { box_addr, col, .. } => {
            check_box_addr_bounds(box_addr, num_seats, pc)?;
            if col > 7 {
                return Err(format!("Verifier Error @PC {}: CardAttr col {} > 7", pc, col));
            }
            Ok(())
        }
        VarOperand::CardAttr { type_reg, col } => {
            if (type_reg as usize) >= MAX_REGS || col > 7 {
                return Err(format!(
                    "Verifier Error @PC {}: CardAttr(reg={}, col={}) out of bounds",
                    pc, type_reg, col
                ));
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Comprehensive Static Bytecode Verifier:
/// 1. Verifies instruction stream bounds, PC jump targets, side-table indices, register/seat/card/site bounds.
/// 2. Verifies graph topology (`edges` & `rays` endpoints `< sites`).
/// 3. Proves finite keeper completion (verifies that non-yielding zero-step paths cannot trap without guard exit or yield).
pub fn verify_bytecode_static(rule: &CompiledRule) -> Result<BytecodeVerifyReport, String> {
    let n_blks = rule.bytecode.len();
    let n_seats = rule.spec.num_seats;
    let n_types = rule.num_types;

    if n_blks == 0 || n_blks > MAX_BLOCKS {
        return Err(format!("Verifier Error: invalid bytecode length {}", n_blks));
    }
    if !(2..=MAX_SEATS as u8).contains(&n_seats) {
        return Err(format!("Verifier Error: invalid num_seats {}", n_seats));
    }
    if n_types == 0 || n_types > MAX_TYPES {
        return Err(format!("Verifier Error: invalid num_types {}", n_types));
    }
    if (rule.total_cards as usize) > MAX_CARDS {
        return Err(format!(
            "Verifier Error: total_cards {} > MAX_CARDS {}",
            rule.total_cards, MAX_CARDS
        ));
    }
    if rule.spec.max_steps_guard == 0 {
        return Err("Verifier Error: max_steps_guard must be >= 1".into());
    }

    // Validate `MoneyRuleSpec` solvency & anti-overflow bounds
    const MAX_SAFE_MONEY_BOUND: i64 = 1_000_000_000_000;
    const MAX_SAFE_MULT_CAP: i32 = 1_000_000;
    let mspec = &rule.spec.money;
    if !(0..=MAX_SAFE_MONEY_BOUND).contains(&mspec.ante) {
        return Err(format!(
            "Verifier Error: money.ante {} out of safe non-negative range 0..={}",
            mspec.ante, MAX_SAFE_MONEY_BOUND
        ));
    }
    if !(-MAX_SAFE_MONEY_BOUND..=MAX_SAFE_MONEY_BOUND).contains(&mspec.initial_balance) {
        return Err(format!(
            "Verifier Error: money.initial_balance {} out of safe range",
            mspec.initial_balance
        ));
    }
    if !mspec.allow_negative && mspec.initial_balance < mspec.ante {
        return Err(format!(
            "Verifier Error: money.initial_balance ({}) < money.ante ({}) with allow_negative=false",
            mspec.initial_balance, mspec.ante
        ));
    }
    if !(1..=MAX_SAFE_MULT_CAP).contains(&mspec.mult_cap) {
        return Err(format!(
            "Verifier Error: money.mult_cap {} out of safe range 1..={}",
            mspec.mult_cap, MAX_SAFE_MULT_CAP
        ));
    }
    if let Some(mp) = mspec.max_payout {
        if !(0..=MAX_SAFE_MONEY_BOUND).contains(&mp) {
            return Err(format!(
                "Verifier Error: money.max_payout {} out of safe non-negative range",
                mp
            ));
        }
    }

    // Verify box declarations & site graph topology bounds
    for b in &rule.spec.setup.boxes {
        let cap = b.sites.max(1);
        for &(u, v) in &b.edges {
            if u >= cap || v >= cap {
                return Err(format!(
                    "Verifier Error: box slot {} edge ({}, {}) >= sites {}",
                    b.slot, u, v, cap
                ));
            }
        }
        for &(u, v, _) in &b.rays {
            if u >= cap || v >= cap {
                return Err(format!(
                    "Verifier Error: box slot {} ray ({}, {}) >= sites {}",
                    b.slot, u, v, cap
                ));
            }
        }
    }

    let check_edge = |edge: u8, pc: usize| -> Result<(), String> {
        if edge != BLOCK_HALT && (edge as usize) >= n_blks {
            Err(format!(
                "Verifier Error @PC {}: jump target {} >= num_blocks {}",
                pc, edge, n_blks
            ))
        } else {
            Ok(())
        }
    };

    // Collect valid return targets pushed by `CallSub` or `PriorityInterrupt` for `RetSub` static analysis
    let mut return_targets: Vec<u8> = Vec::new();
    for (pc, cb) in rule.bytecode.iter().enumerate() {
        check_edge(cb.e0, pc)?;
        check_edge(cb.e1, pc)?;
        match cb.kind {
            CompiledBlockKind::CallSub { .. } => {
                if cb.e1 != BLOCK_HALT && !return_targets.contains(&cb.e1) {
                    return_targets.push(cb.e1);
                }
            }
            CompiledBlockKind::PlayerYield {
                schedule:
                    CompiledSchedule::PriorityInterrupt {
                        origin_seat,
                        push_return_pc,
                    },
                ..
            } => {
                check_seat_ref_bounds(origin_seat, n_seats, pc)?;
                check_edge(push_return_pc, pc)?;
                if push_return_pc != BLOCK_HALT && !return_targets.contains(&push_return_pc) {
                    return_targets.push(push_return_pc);
                }
            }
            _ => {}
        }
    }

    for (pc, cb) in rule.bytecode.iter().enumerate() {
        match cb.kind {
            CompiledBlockKind::GuardJump {
                cond,
                set_pivot_on_true,
            } => {
                if let Some(sr) = set_pivot_on_true {
                    check_seat_ref_bounds(sr, n_seats, pc)?;
                }
                match cond {
                    GuardCond::SamePartitionGroup { a, b } => {
                        check_seat_ref_bounds(a, n_seats, pc)?;
                        check_seat_ref_bounds(b, n_seats, pc)?;
                    }
                    GuardCond::PartitionCardCountAtLeast { seat, card_id, .. }
                    | GuardCond::SeatCardCountAtLeast { seat, card_id, .. } => {
                        check_seat_ref_bounds(seat, n_seats, pc)?;
                        if (card_id as usize) >= n_types {
                            return Err(format!(
                                "Verifier Error @PC {}: card_id {} >= {}",
                                pc, card_id, n_types
                            ));
                        }
                    }
                    GuardCond::RegAtLeast { reg, .. } => {
                        if (reg as usize) >= MAX_REGS {
                            return Err(format!("Verifier Error @PC {}: reg {} OOB", pc, reg));
                        }
                    }
                    GuardCond::SeatVarAtLeast { seat, reg, .. } => {
                        check_seat_ref_bounds(seat, n_seats, pc)?;
                        if (reg as usize) >= MAX_SEAT_REGS {
                            return Err(format!("Verifier Error @PC {}: seat_reg {} OOB", pc, reg));
                        }
                    }
                    GuardCond::CmpVars { lhs, rhs, .. } => {
                        check_var_op_bounds(lhs, n_seats, pc)?;
                        check_var_op_bounds(rhs, n_seats, pc)?;
                    }
                    GuardCond::BoxSiteOccupied { box_addr, site } => {
                        check_box_addr_bounds(box_addr, n_seats, pc)?;
                        check_var_op_bounds(site, n_seats, pc)?;
                    }
                    GuardCond::PriorOrderMinLen(_) => {}
                }
            }
            CompiledBlockKind::KeeperOp(op) => match op {
                KeeperMicroOp::SetGlobalVar { reg, .. } => {
                    if (reg as usize) >= MAX_REGS {
                        return Err(format!("Verifier Error @PC {}: reg {} OOB", pc, reg));
                    }
                }
                KeeperMicroOp::SetSeatVar { target, reg, .. } => {
                    check_var_dest_bounds(VarDest::SeatVar { target, reg }, n_seats, pc)?;
                }
                KeeperMicroOp::SetVisVar {
                    is_seat,
                    target,
                    reg,
                    ..
                } => {
                    if is_seat {
                        check_var_dest_bounds(VarDest::SeatVar { target, reg }, n_seats, pc)?;
                    } else if (reg as usize) >= MAX_REGS {
                        return Err(format!("Verifier Error @PC {}: reg {} OOB", pc, reg));
                    }
                }
                KeeperMicroOp::MoveBox {
                    from_box,
                    to_box,
                    displace_to_box,
                    set_group_reg_from_last,
                    set_pivot_to,
                    ..
                } => {
                    check_box_addr_bounds(from_box, n_seats, pc)?;
                    check_box_addr_bounds(to_box, n_seats, pc)?;
                    if let Some(db) = displace_to_box {
                        check_box_addr_bounds(db, n_seats, pc)?;
                    }
                    if let Some(r) = set_group_reg_from_last {
                        if (r as usize) >= MAX_REGS {
                            return Err(format!("Verifier Error @PC {}: reg {} OOB", pc, r));
                        }
                    }
                    if let Some(sr) = set_pivot_to {
                        check_seat_ref_bounds(sr, n_seats, pc)?;
                    }
                }
                KeeperMicroOp::AluCompute { dst, lhs, rhs, .. } => {
                    check_var_dest_bounds(dst, n_seats, pc)?;
                    check_var_op_bounds(lhs, n_seats, pc)?;
                    check_var_op_bounds(rhs, n_seats, pc)?;
                }
                KeeperMicroOp::ReduceSeats {
                    dst,
                    reg,
                    filter_nonzero_reg,
                    ..
                } => {
                    check_var_dest_bounds(dst, n_seats, pc)?;
                    if (reg as usize) >= MAX_SEAT_REGS {
                        return Err(format!("Verifier Error @PC {}: reduce reg {} OOB", pc, reg));
                    }
                    if let Some(fr) = filter_nonzero_reg {
                        if (fr as usize) >= MAX_SEAT_REGS {
                            return Err(format!(
                                "Verifier Error @PC {}: filter reg {} OOB",
                                pc, fr
                            ));
                        }
                    }
                }
                KeeperMicroOp::TransferMoneyVar {
                    from_seat,
                    to_seat,
                    amount,
                } => {
                    if let Some(s) = from_seat {
                        check_seat_ref_bounds(s, n_seats, pc)?;
                    }
                    if let Some(s) = to_seat {
                        check_seat_ref_bounds(s, n_seats, pc)?;
                    }
                    check_var_op_bounds(amount, n_seats, pc)?;
                }
                KeeperMicroOp::QueryBestPattern {
                    box_a,
                    box_b,
                    out_score_var,
                } => {
                    check_box_addr_bounds(box_a, n_seats, pc)?;
                    if let Some(bb) = box_b {
                        check_box_addr_bounds(bb, n_seats, pc)?;
                    }
                    check_var_dest_bounds(out_score_var, n_seats, pc)?;
                }
                KeeperMicroOp::QuerySitePiece {
                    box_addr,
                    site,
                    out_type_var,
                    out_rank_var,
                    out_group_var,
                    out_score_var,
                } => {
                    check_box_addr_bounds(box_addr, n_seats, pc)?;
                    check_var_op_bounds(site, n_seats, pc)?;
                    for opt_d in [out_type_var, out_rank_var, out_group_var, out_score_var]
                        .into_iter()
                        .flatten()
                    {
                        check_var_dest_bounds(opt_d, n_seats, pc)?;
                    }
                }
                KeeperMicroOp::SetCurrentSeat { seat, .. }
                | KeeperMicroOp::MarkSeatFinished { seat }
                | KeeperMicroOp::FlushStagingScore { to_seat: seat }
                | KeeperMicroOp::EliminateSeat { seat } => {
                    check_seat_ref_bounds(seat, n_seats, pc)?;
                }
                KeeperMicroOp::SetTerminal { winning_group_var } => {
                    if let Some(vo) = winning_group_var {
                        check_var_op_bounds(vo, n_seats, pc)?;
                    }
                }
                KeeperMicroOp::FindCardHolder { card_id, out_var } => {
                    if (card_id as usize) >= n_types {
                        return Err(format!("Verifier Error @PC {}: card_id {} OOB", pc, card_id));
                    }
                    check_var_dest_bounds(out_var, n_seats, pc)?;
                }
                KeeperMicroOp::SetPartition { group, .. } => {
                    check_var_op_bounds(group, n_seats, pc)?;
                }
                KeeperMicroOp::SetPartitionByVar {
                    seat_var, group, ..
                } => {
                    check_var_op_bounds(seat_var, n_seats, pc)?;
                    check_var_op_bounds(group, n_seats, pc)?;
                }
                KeeperMicroOp::ExposeBox { target_box, .. } => {
                    check_box_addr_bounds(target_box, n_seats, pc)?;
                }
                KeeperMicroOp::ScaleMoney {
                    target_seat,
                    factor,
                    ..
                } => {
                    if let Some(s) = target_seat {
                        check_seat_ref_bounds(s, n_seats, pc)?;
                    }
                    check_var_op_bounds(factor, n_seats, pc)?;
                }
                KeeperMicroOp::ApplySeatMultipliers {
                    factor_seat_reg,
                    expose_flag_seat_reg,
                } => {
                    if (factor_seat_reg as usize) >= MAX_SEAT_REGS {
                        return Err(format!("Verifier Error @PC {}: seat_reg OOB", pc));
                    }
                    if let Some(er) = expose_flag_seat_reg {
                        if (er as usize) >= MAX_SEAT_REGS {
                            return Err(format!("Verifier Error @PC {}: expose seat_reg OOB", pc));
                        }
                    }
                }
                KeeperMicroOp::SettleBilateral {
                    weight_seat_reg,
                    unit_stake,
                    ..
                } => {
                    if (weight_seat_reg as usize) >= MAX_SEAT_REGS {
                        return Err(format!("Verifier Error @PC {}: weight_seat_reg OOB", pc));
                    }
                    check_var_op_bounds(unit_stake, n_seats, pc)?;
                }
                KeeperMicroOp::ConfigCardMask { .. }
                | KeeperMicroOp::ResetSubsetRound { .. }
                | KeeperMicroOp::RouteAfterSubsetEmit { .. }
                | KeeperMicroOp::AdvanceSubsetPass { .. }
                | KeeperMicroOp::AdvanceNextUnfinished { .. }
                | KeeperMicroOp::PreparePartitionClaimInterrupt { .. }
                | KeeperMicroOp::ResetTrickRound { .. }
                | KeeperMicroOp::CompleteTrickRound => {}
            },
            CompiledBlockKind::RandomOp(rop) => match rop {
                RandomMicroOp::ShuffleBox { target_box } => {
                    check_box_addr_bounds(target_box, n_seats, pc)?;
                }
                RandomMicroOp::RollVar { seat, reg, .. } => {
                    if let Some(sr) = seat {
                        check_seat_ref_bounds(sr, n_seats, pc)?;
                        if (reg as usize) >= MAX_SEAT_REGS {
                            return Err(format!("Verifier Error @PC {}: roll seat_reg OOB", pc));
                        }
                    } else if (reg as usize) >= MAX_REGS {
                        return Err(format!("Verifier Error @PC {}: roll reg OOB", pc));
                    }
                }
                RandomMicroOp::DrawBox {
                    from_box,
                    to_box,
                    recycle_from_box,
                    count,
                    out_last_type_var,
                    ..
                } => {
                    check_box_addr_bounds(from_box, n_seats, pc)?;
                    check_box_addr_bounds(to_box, n_seats, pc)?;
                    if let Some(rb) = recycle_from_box {
                        check_box_addr_bounds(rb, n_seats, pc)?;
                    }
                    check_var_op_bounds(count, n_seats, pc)?;
                    if let Some(od) = out_last_type_var {
                        check_var_dest_bounds(od, n_seats, pc)?;
                    }
                }
                RandomMicroOp::RedealEpisode | RandomMicroOp::PermutePartitions { .. } => {}
            },
            CompiledBlockKind::PlayerSelect {
                from_box,
                to_box,
                set_group_reg_from_last,
                set_pivot_to,
                record_to_seat_mask_var,
                ..
            } => {
                check_box_addr_bounds(from_box, n_seats, pc)?;
                check_box_addr_bounds(to_box, n_seats, pc)?;
                if let Some(r) = set_group_reg_from_last {
                    if (r as usize) >= MAX_REGS {
                        return Err(format!("Verifier Error @PC {}: reg OOB", pc));
                    }
                }
                if let Some(sr) = set_pivot_to {
                    check_seat_ref_bounds(sr, n_seats, pc)?;
                }
                if let Some(mr) = record_to_seat_mask_var {
                    if (mr as usize) >= MAX_SEATS {
                        return Err(format!("Verifier Error @PC {}: mask var OOB", pc));
                    }
                }
            }
            CompiledBlockKind::CallSub { .. } | CompiledBlockKind::RetSub => {}
            CompiledBlockKind::PlayerYield { schedule, domain } => {
                if let CompiledSchedule::Single(sr) = schedule {
                    check_seat_ref_bounds(sr, n_seats, pc)?;
                }
                match domain {
                    CompiledYieldDomain::IntRange {
                        min_val,
                        max_val,
                        out_var,
                        ..
                    } => {
                        check_var_op_bounds(min_val, n_seats, pc)?;
                        check_var_op_bounds(max_val, n_seats, pc)?;
                        check_var_dest_bounds(out_var, n_seats, pc)?;
                    }
                    CompiledYieldDomain::DiscreteOptions {
                        opt_start,
                        opt_len,
                        out_var,
                        out_tier_var,
                        ..
                    } => {
                        let end = (opt_start as usize) + (opt_len as usize);
                        if end > rule.compiled_options.len() {
                            return Err(format!(
                                "Verifier Error @PC {}: DiscreteOptions slice {}..{} OOB ({})",
                                pc,
                                opt_start,
                                end,
                                rule.compiled_options.len()
                            ));
                        }
                        check_var_dest_bounds(out_var, n_seats, pc)?;
                        if let Some(tv) = out_tier_var {
                            check_var_dest_bounds(tv, n_seats, pc)?;
                        }
                    }
                    CompiledYieldDomain::BoardSite(idx) => {
                        let Some(bs) = rule.compiled_board_sites.get(idx as usize) else {
                            return Err(format!(
                                "Verifier Error @PC {}: BoardSite index {} OOB",
                                pc, idx
                            ));
                        };
                        check_box_addr_bounds(bs.target_box, n_seats, pc)?;
                        if let Some(fb) = bs.move_from_box {
                            check_box_addr_bounds(fb, n_seats, pc)?;
                        }
                        if let Some(db) = bs.displace_to_box {
                            check_box_addr_bounds(db, n_seats, pc)?;
                        }
                        check_var_dest_bounds(bs.out_site_var, n_seats, pc)?;
                        match bs.site_filter {
                            SiteFilter::AdjacentAlongEdges { from_site_var, .. }
                            | SiteFilter::ReachableAlongGraph { from_site_var, .. } => {
                                check_var_op_bounds(from_site_var, n_seats, pc)?;
                            }
                            SiteFilter::EmptyOnly | SiteFilter::OccupiedOnly => {}
                        }
                    }
                    CompiledYieldDomain::BoxItemTarget(idx) => {
                        let Some(bt) = rule.compiled_box_targets.get(idx as usize) else {
                            return Err(format!(
                                "Verifier Error @PC {}: BoxItemTarget index {} OOB",
                                pc, idx
                            ));
                        };
                        let r_end = (bt.rule_start as usize) + (bt.rule_len as usize);
                        if r_end > rule.compiled_target_rules.len()
                            || (bt.mask_slot as usize) >= rule.compiled_target_type_masks.len()
                        {
                            return Err(format!(
                                "Verifier Error @PC {}: BoxItemTarget side-table slice OOB",
                                pc
                            ));
                        }
                        check_box_addr_bounds(bt.from_box, n_seats, pc)?;
                        check_box_addr_bounds(bt.to_box, n_seats, pc)?;
                        check_var_dest_bounds(bt.out_card_var, n_seats, pc)?;
                        if let Some(tv) = bt.out_target_var {
                            check_var_dest_bounds(tv, n_seats, pc)?;
                        }
                        if let Some(sv) = bt.out_subtarget_var {
                            check_var_dest_bounds(sv, n_seats, pc)?;
                        }
                    }
                    CompiledYieldDomain::VpuSubsetCompare { .. }
                    | CompiledYieldDomain::VpuPartitionTurn { .. }
                    | CompiledYieldDomain::VpuPartitionClaim { .. }
                    | CompiledYieldDomain::VpuGroupTrickPlay { .. } => {}
                }
            }
        }
    }

    // 1. Direct self-loop check on non-yielding `KeeperOp` / `RandomOp`
    for (pc, cb) in rule.bytecode.iter().enumerate() {
        if matches!(
            cb.kind,
            CompiledBlockKind::KeeperOp(_) | CompiledBlockKind::RandomOp(_)
        ) && (cb.e0 as usize) == pc
        {
            return Err(format!(
                "Verifier Error @PC {}: direct self-loop (non-yielding infinite loop) on KeeperOp/RandomOp",
                pc
            ));
        }
    }

    // 2. Strict DAG check on pure `GuardJump` subgraph:
    //    `GuardJump` neither mutates cards nor modifies arithmetic registers, so any cycle
    //    composed exclusively of `GuardJump` blocks traps infinitely whenever its guards hold
    //    (even if an alternate branch points to `BLOCK_HALT`).
    {
        let mut color = vec![0u8; n_blks]; // 0 = unvisited, 1 = on stack, 2 = verified acyclic
        fn dfs_guard_dag(
            pc: usize,
            bc: &[crate::compiler::CompiledBlock],
            color: &mut [u8],
        ) -> Result<(), String> {
            color[pc] = 1;
            let cb = &bc[pc];
            for next in [cb.e0, cb.e1] {
                if next == BLOCK_HALT {
                    continue;
                }
                let nxt = next as usize;
                if matches!(bc[nxt].kind, CompiledBlockKind::GuardJump { .. }) {
                    if color[nxt] == 1 {
                        return Err(format!(
                            "Verifier Error @PC {}: cycle (infinite loop) detected in pure GuardJump subgraph (edge -> PC {})",
                            pc, nxt
                        ));
                    }
                    if color[nxt] == 0 {
                        dfs_guard_dag(nxt, bc, color)?;
                    }
                }
            }
            color[pc] = 2;
            Ok(())
        }

        for pc in 0..n_blks {
            if color[pc] == 0 && matches!(rule.bytecode[pc].kind, CompiledBlockKind::GuardJump { .. })
            {
                dfs_guard_dag(pc, &rule.bytecode, &mut color)?;
            }
        }
    }

    // 3. Context-sensitive `CallSub` & `PriorityInterrupt` static call-stack verifier:
    //    - Rejects direct recursion (`A -> A`), mutual recursion (`A -> B -> A`), and unbalanced
    //      looping `CallSub` chains;
    //    - Statically proves max reachable call-stack depth `<= MAX_CALL_FRAMES (8)`.
    {
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        struct StaticFrame {
            call_site: u8,
            callee: u8,
            return_pc: u8,
        }

        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        struct StackState {
            pc: u8,
            depth: u8,
            frames: [StaticFrame; MAX_CALL_FRAMES],
        }

        const EMPTY_FRAME: StaticFrame = StaticFrame {
            call_site: BLOCK_HALT,
            callee: BLOCK_HALT,
            return_pc: BLOCK_HALT,
        };
        const MAX_STATIC_CALL_STATES: usize = 32_768;

        let mut visited: std::collections::HashSet<StackState> =
            std::collections::HashSet::with_capacity(256);
        let mut worklist: Vec<StackState> = Vec::with_capacity(128);
        let mut block_seen = vec![false; n_blks];

        let push_root = |start_pc: u8,
                         visited: &mut std::collections::HashSet<StackState>,
                         worklist: &mut Vec<StackState>| {
            let st = StackState {
                pc: start_pc,
                depth: 0,
                frames: [EMPTY_FRAME; MAX_CALL_FRAMES],
            };
            if visited.insert(st) {
                worklist.push(st);
            }
        };

        push_root(0, &mut visited, &mut worklist);

        loop {
            while let Some(cur) = worklist.pop() {
                if cur.pc == BLOCK_HALT {
                    continue;
                }
                let pc = cur.pc as usize;
                block_seen[pc] = true;
                let cb = &rule.bytecode[pc];

                let enqueue_plain =
                    |target: u8,
                     cur_st: &StackState,
                     visited: &mut std::collections::HashSet<StackState>,
                     worklist: &mut Vec<StackState>|
                     -> Result<(), String> {
                        if target == BLOCK_HALT {
                            return Ok(());
                        }
                        let mut nxt = *cur_st;
                        nxt.pc = target;
                        if visited.insert(nxt) {
                            if visited.len() > MAX_STATIC_CALL_STATES {
                                return Err(
                                    "Verifier Error: static call-graph state explosion exceeds safety bound"
                                        .into(),
                                );
                            }
                            worklist.push(nxt);
                        }
                        Ok(())
                    };

                let enqueue_call =
                    |call_site: u8,
                     callee: u8,
                     ret_pc: u8,
                     cur_st: &StackState,
                     visited: &mut std::collections::HashSet<StackState>,
                     worklist: &mut Vec<StackState>|
                     -> Result<(), String> {
                        let d = cur_st.depth as usize;
                        for active in &cur_st.frames[..d] {
                            if active.call_site == call_site || active.callee == callee {
                                return Err(format!(
                                    "Verifier Error @PC {}: recursive CallSub cycle detected targeting PC {}",
                                    call_site, callee
                                ));
                            }
                        }
                        if callee == call_site {
                            return Err(format!(
                                "Verifier Error @PC {}: direct recursive CallSub to self",
                                call_site
                            ));
                        }
                        if d >= MAX_CALL_FRAMES {
                            return Err(format!(
                                "Verifier Error @PC {}: static call stack depth exceeds MAX_CALL_FRAMES ({})",
                                call_site, MAX_CALL_FRAMES
                            ));
                        }
                        if callee == BLOCK_HALT {
                            return Ok(());
                        }
                        let mut nxt = *cur_st;
                        nxt.pc = callee;
                        nxt.frames[d] = StaticFrame {
                            call_site,
                            callee,
                            return_pc: ret_pc,
                        };
                        nxt.depth += 1;
                        if visited.insert(nxt) {
                            if visited.len() > MAX_STATIC_CALL_STATES {
                                return Err(
                                    "Verifier Error: static call-graph state explosion exceeds safety bound"
                                        .into(),
                                );
                            }
                            worklist.push(nxt);
                        }
                        Ok(())
                    };

                match cb.kind {
                    CompiledBlockKind::GuardJump { .. } => {
                        enqueue_plain(cb.e0, &cur, &mut visited, &mut worklist)?;
                        enqueue_plain(cb.e1, &cur, &mut visited, &mut worklist)?;
                    }
                    CompiledBlockKind::KeeperOp(KeeperMicroOp::SetTerminal { .. }) => {}
                    CompiledBlockKind::KeeperOp(_)
                    | CompiledBlockKind::RandomOp(_)
                    | CompiledBlockKind::PlayerSelect { .. } => {
                        enqueue_plain(cb.e0, &cur, &mut visited, &mut worklist)?;
                    }
                    CompiledBlockKind::PlayerYield { schedule, .. } => match schedule {
                        CompiledSchedule::Single(_) | CompiledSchedule::SimultaneousAll => {
                            enqueue_plain(cb.e0, &cur, &mut visited, &mut worklist)?;
                        }
                        CompiledSchedule::PriorityInterrupt { push_return_pc, .. } => {
                            // All-pass branch does not push a return frame
                            enqueue_plain(cb.e1, &cur, &mut visited, &mut worklist)?;
                            // Winning claim branch pushes `push_return_pc` when non-HALT
                            if push_return_pc != BLOCK_HALT {
                                enqueue_call(
                                    cur.pc,
                                    cb.e0,
                                    push_return_pc,
                                    &cur,
                                    &mut visited,
                                    &mut worklist,
                                )?;
                            } else {
                                enqueue_plain(cb.e0, &cur, &mut visited, &mut worklist)?;
                            }
                        }
                    },
                    CompiledBlockKind::CallSub { .. } => {
                        enqueue_call(cur.pc, cb.e0, cb.e1, &cur, &mut visited, &mut worklist)?;
                    }
                    CompiledBlockKind::RetSub => {
                        let d = cur.depth as usize;
                        if d > 0 {
                            let ret_pc = cur.frames[d - 1].return_pc;
                            if ret_pc != BLOCK_HALT {
                                let mut nxt = cur;
                                nxt.depth -= 1;
                                nxt.frames[d - 1] = EMPTY_FRAME;
                                nxt.pc = ret_pc;
                                if visited.insert(nxt) {
                                    worklist.push(nxt);
                                }
                            }
                        } else {
                            enqueue_plain(cb.e0, &cur, &mut visited, &mut worklist)?;
                        }
                    }
                }
            }

            // Also verify any unreachable sub-components containing `CallSub` so dead-code
            // mutual-recursion cycles cannot hide inside unreferenced blocks.
            if let Some(unseen_pc) = (0..n_blks).find(|&i| {
                !block_seen[i] && matches!(rule.bytecode[i].kind, CompiledBlockKind::CallSub { .. })
            }) {
                push_root(unseen_pc as u8, &mut visited, &mut worklist);
            } else {
                break;
            }
        }
    }

    // 4. Static Non-Yielding Trap Verifier:
    // Every reachable non-yielding component MUST have at least one exit path reaching a yielding
    // instruction (`PlayerYield`, `PlayerSelect`), `SetTerminal`, `RedealEpisode`, or `BLOCK_HALT`!
    // (For example, an unconditional `KeeperOp` / `CallSub` loop with no `GuardJump` exit to a yield/halt
    // is statically rejected before execution.)
    let mut can_reach_yield_or_halt = vec![false; n_blks];
    for (pc, cb) in rule.bytecode.iter().enumerate() {
        let is_stop_or_yield = matches!(
            cb.kind,
            CompiledBlockKind::PlayerSelect { .. }
                | CompiledBlockKind::PlayerYield { .. }
                | CompiledBlockKind::KeeperOp(KeeperMicroOp::SetTerminal { .. })
                | CompiledBlockKind::RandomOp(RandomMicroOp::RedealEpisode)
        ) || cb.e0 == BLOCK_HALT;
        if is_stop_or_yield {
            can_reach_yield_or_halt[pc] = true;
        }
    }

    let mut changed = true;
    let mut max_depth = 0usize;
    while changed {
        changed = false;
        max_depth += 1;
        for (pc, cb) in rule.bytecode.iter().enumerate() {
            if can_reach_yield_or_halt[pc] {
                continue;
            }
            let reaches = match cb.kind {
                CompiledBlockKind::GuardJump { .. } => {
                    (cb.e0 == BLOCK_HALT || can_reach_yield_or_halt[cb.e0 as usize])
                        || (cb.e1 == BLOCK_HALT || can_reach_yield_or_halt[cb.e1 as usize])
                }
                CompiledBlockKind::KeeperOp(_) | CompiledBlockKind::RandomOp(_) => {
                    cb.e0 == BLOCK_HALT || can_reach_yield_or_halt[cb.e0 as usize]
                }
                CompiledBlockKind::CallSub { .. } => {
                    (cb.e0 == BLOCK_HALT || can_reach_yield_or_halt[cb.e0 as usize])
                        || (cb.e1 != BLOCK_HALT && can_reach_yield_or_halt[cb.e1 as usize])
                }
                CompiledBlockKind::RetSub => {
                    cb.e0 == BLOCK_HALT
                        || can_reach_yield_or_halt[cb.e0 as usize]
                        || return_targets
                            .iter()
                            .any(|&rt| rt == BLOCK_HALT || can_reach_yield_or_halt[rt as usize])
                }
                CompiledBlockKind::PlayerSelect { .. } | CompiledBlockKind::PlayerYield { .. } => {
                    true
                }
            };
            if reaches {
                can_reach_yield_or_halt[pc] = true;
                changed = true;
            }
        }
    }

    for (pc, &ok) in can_reach_yield_or_halt.iter().enumerate() {
        if !ok {
            return Err(format!(
                "Verifier Error @PC {}: closed non-yielding infinite loop with zero exit to yield or HALT",
                pc
            ));
        }
    }

    let mut ir_bytes = Vec::with_capacity(rule.canonical_ir_tokens.len() * 2);
    for &t in &rule.canonical_ir_tokens {
        ir_bytes.extend_from_slice(&t.to_le_bytes());
    }
    Ok(BytecodeVerifyReport {
        num_blocks: n_blks,
        num_types: n_types,
        total_cards: rule.total_cards,
        num_seats: n_seats,
        non_yielding_acyclic: true,
        max_non_yielding_depth: max_depth,
        checksum64: hash_bytes64(&ir_bytes),
    })
}

// ============================================================================
// Binary `UGST` Hot-State Snapshot Serializer / Deserializer (Zero Heap Strings)
// ============================================================================

struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }
    #[inline]
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    #[inline]
    fn i8(&mut self, v: i8) {
        self.buf.push(v as u8);
    }
    #[inline]
    fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }
    #[inline]
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn i16(&mut self, v: i16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn u128(&mut self, v: u128) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn varu32(&mut self, mut v: u32) {
        while v >= 0x80 {
            self.buf.push(((v as u8) & 0x7F) | 0x80);
            v >>= 7;
        }
        self.buf.push(v as u8);
    }
    #[inline]
    fn vars32(&mut self, v: i32) {
        let zz = ((v << 1) ^ (v >> 31)) as u32;
        self.varu32(zz);
    }
    #[inline]
    fn vars16(&mut self, v: i16) {
        let zz = ((v << 1) ^ (v >> 15)) as u16;
        self.varu32(zz as u32);
    }
    #[inline]
    fn varu64(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.buf.push(((v as u8) & 0x7F) | 0x80);
            v >>= 7;
        }
        self.buf.push(v as u8);
    }
    #[inline]
    fn vars64(&mut self, v: i64) {
        let zz = ((v << 1) ^ (v >> 63)) as u64;
        self.varu64(zz);
    }
    #[inline]
    fn str(&mut self, s: &str) {
        self.varu32(s.len() as u32);
        self.buf.extend_from_slice(s.as_bytes());
    }
    #[inline]
    fn opt_u8(&mut self, v: Option<u8>) {
        match v {
            None => self.u8(0),
            Some(x) => {
                self.u8(1);
                self.u8(x);
            }
        }
    }
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos.saturating_add(n) > self.data.len() {
            return Err("Binary stream unexpectedly truncated".into());
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn i8(&mut self) -> Result<i8, String> {
        Ok(self.u8()? as i8)
    }
    fn bool(&mut self) -> Result<bool, String> {
        Ok(self.u8()? != 0)
    }
    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn i16(&mut self) -> Result<i16, String> {
        let b = self.take(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn i64(&mut self) -> Result<i64, String> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn u128(&mut self) -> Result<u128, String> {
        let b = self.take(16)?;
        let mut arr = [0u8; 16];
        arr.copy_from_slice(b);
        Ok(u128::from_le_bytes(arr))
    }
    fn varu32(&mut self) -> Result<u32, String> {
        let mut out = 0u32;
        let mut shift = 0u32;
        for _ in 0..5 {
            let b = self.u8()?;
            if shift == 28 && (b & 0xF0) != 0 {
                return Err("UGBC v2 Error: varu32 overflow".into());
            }
            out |= ((b & 0x7F) as u32) << shift;
            if (b & 0x80) == 0 {
                return Ok(out);
            }
            shift += 7;
        }
        Err("UGBC v2 Error: unterminated varu32".into())
    }
    fn vars32(&mut self) -> Result<i32, String> {
        let z = self.varu32()?;
        Ok(((z >> 1) as i32) ^ -((z & 1) as i32))
    }
    fn vars16(&mut self) -> Result<i16, String> {
        let z = self.varu32()?;
        if z > (u16::MAX as u32) {
            return Err("UGBC v2 Error: vars16 out of range".into());
        }
        let zu = z as u16;
        Ok(((zu >> 1) as i16) ^ -((zu & 1) as i16))
    }
    fn varu64(&mut self) -> Result<u64, String> {
        let mut out = 0u64;
        let mut shift = 0u32;
        for _ in 0..10 {
            let b = self.u8()?;
            if shift == 63 && (b & 0xFE) != 0 {
                return Err("UGBC v2 Error: varu64 overflow".into());
            }
            out |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(out);
            }
            shift += 7;
        }
        Err("UGBC v2 Error: unterminated varu64".into())
    }
    fn vars64(&mut self) -> Result<i64, String> {
        let z = self.varu64()?;
        Ok(((z >> 1) as i64) ^ -((z & 1) as i64))
    }
    fn str(&mut self) -> Result<String, String> {
        let len = self.varu32()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(|s| s.to_string())
            .map_err(|_| "UGBC v2 Error: invalid UTF-8 string".into())
    }
    fn opt_u8(&mut self) -> Result<Option<u8>, String> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.u8()?)),
            x => Err(format!("UGBC v2 Error: invalid Option<u8> tag {}", x)),
        }
    }
    fn vec_len(&mut self, min_elem_bytes: usize, hard_cap: usize) -> Result<usize, String> {
        let n = self.varu32()? as usize;
        if n > hard_cap || n.saturating_mul(min_elem_bytes) > self.remaining() {
            return Err(format!(
                "UGBC v2 Error: vector length {} exceeds bounds/remaining bytes",
                n
            ));
        }
        Ok(n)
    }
}

// ============================================================================
// Compact Pure-Binary `UGBC v2` RuleSpec Codec (Zero JSON Parsing Overhead)
// ============================================================================

fn write_box_vis(w: &mut BinWriter, v: BoxVisSpec) {
    match v {
        BoxVisSpec::HiddenNone => w.u8(0),
        BoxVisSpec::OwnerOnly => w.u8(1),
        BoxVisSpec::SharedPair => w.u8(2),
        BoxVisSpec::PublicAll => w.u8(3),
        BoxVisSpec::SeatMask(m) => {
            w.u8(4);
            w.u16(m);
        }
    }
}

fn read_box_vis(r: &mut BinReader<'_>) -> Result<BoxVisSpec, String> {
    match r.u8()? {
        0 => Ok(BoxVisSpec::HiddenNone),
        1 => Ok(BoxVisSpec::OwnerOnly),
        2 => Ok(BoxVisSpec::SharedPair),
        3 => Ok(BoxVisSpec::PublicAll),
        4 => Ok(BoxVisSpec::SeatMask(r.u16()?)),
        x => Err(format!("UGBC v2 Error: invalid BoxVisSpec tag {}", x)),
    }
}

fn write_seat_ref(w: &mut BinWriter, sr: SeatRef) {
    match sr {
        SeatRef::Fixed(s) => {
            w.u8(0);
            w.u8(s);
        }
        SeatRef::CurrentActor => w.u8(1),
        SeatRef::PivotSeat => w.u8(2),
        SeatRef::PriorOrderIndex(i) => {
            w.u8(3);
            w.i8(i);
        }
        SeatRef::FromGlobalVar(r) => {
            w.u8(4);
            w.u8(r);
        }
        SeatRef::IterSeat => w.u8(5),
    }
}

fn read_seat_ref(r: &mut BinReader<'_>) -> Result<SeatRef, String> {
    match r.u8()? {
        0 => Ok(SeatRef::Fixed(r.u8()?)),
        1 => Ok(SeatRef::CurrentActor),
        2 => Ok(SeatRef::PivotSeat),
        3 => Ok(SeatRef::PriorOrderIndex(r.i8()?)),
        4 => Ok(SeatRef::FromGlobalVar(r.u8()?)),
        5 => Ok(SeatRef::IterSeat),
        x => Err(format!("UGBC v2 Error: invalid SeatRef tag {}", x)),
    }
}

fn write_opt_seat_ref(w: &mut BinWriter, v: Option<SeatRef>) {
    match v {
        None => w.u8(0),
        Some(sr) => {
            w.u8(1);
            write_seat_ref(w, sr);
        }
    }
}

fn read_opt_seat_ref(r: &mut BinReader<'_>) -> Result<Option<SeatRef>, String> {
    match r.u8()? {
        0 => Ok(None),
        1 => Ok(Some(read_seat_ref(r)?)),
        x => Err(format!("UGBC v2 Error: invalid Option<SeatRef> tag {}", x)),
    }
}

fn write_box_addr(w: &mut BinWriter, b: BoxAddr) {
    match b {
        BoxAddr::Global(slot) => {
            w.u8(0);
            w.u8(slot);
        }
        BoxAddr::SeatSlot { slot, seat } => {
            w.u8(1);
            w.u8(slot);
            write_seat_ref(w, seat);
        }
    }
}

fn read_box_addr(r: &mut BinReader<'_>) -> Result<BoxAddr, String> {
    match r.u8()? {
        0 => Ok(BoxAddr::Global(r.u8()?)),
        1 => Ok(BoxAddr::SeatSlot {
            slot: r.u8()?,
            seat: read_seat_ref(r)?,
        }),
        x => Err(format!("UGBC v2 Error: invalid BoxAddr tag {}", x)),
    }
}

fn write_opt_box_addr(w: &mut BinWriter, v: Option<BoxAddr>) {
    match v {
        None => w.u8(0),
        Some(b) => {
            w.u8(1);
            write_box_addr(w, b);
        }
    }
}

fn read_opt_box_addr(r: &mut BinReader<'_>) -> Result<Option<BoxAddr>, String> {
    match r.u8()? {
        0 => Ok(None),
        1 => Ok(Some(read_box_addr(r)?)),
        x => Err(format!("UGBC v2 Error: invalid Option<BoxAddr> tag {}", x)),
    }
}

fn write_seat_target(w: &mut BinWriter, t: SeatTarget) {
    match t {
        SeatTarget::AllSeats => w.u8(0),
        SeatTarget::OneSeat(sr) => {
            w.u8(1);
            write_seat_ref(w, sr);
        }
        SeatTarget::OtherThan(sr) => {
            w.u8(2);
            write_seat_ref(w, sr);
        }
    }
}

fn read_seat_target(r: &mut BinReader<'_>) -> Result<SeatTarget, String> {
    match r.u8()? {
        0 => Ok(SeatTarget::AllSeats),
        1 => Ok(SeatTarget::OneSeat(read_seat_ref(r)?)),
        2 => Ok(SeatTarget::OtherThan(read_seat_ref(r)?)),
        x => Err(format!("UGBC v2 Error: invalid SeatTarget tag {}", x)),
    }
}

fn write_count_source(w: &mut BinWriter, c: CountSource) {
    match c {
        CountSource::Fixed(v) => {
            w.u8(0);
            w.u8(v);
        }
        CountSource::GlobalVar(r) => {
            w.u8(1);
            w.u8(r);
        }
        CountSource::SeatVar(r) => {
            w.u8(2);
            w.u8(r);
        }
    }
}

fn read_count_source(r: &mut BinReader<'_>) -> Result<CountSource, String> {
    match r.u8()? {
        0 => Ok(CountSource::Fixed(r.u8()?)),
        1 => Ok(CountSource::GlobalVar(r.u8()?)),
        2 => Ok(CountSource::SeatVar(r.u8()?)),
        x => Err(format!("UGBC v2 Error: invalid CountSource tag {}", x)),
    }
}

fn write_cmp_op(w: &mut BinWriter, op: CmpOp) {
    w.u8(match op {
        CmpOp::Eq => 0,
        CmpOp::Ne => 1,
        CmpOp::Lt => 2,
        CmpOp::Le => 3,
        CmpOp::Gt => 4,
        CmpOp::Ge => 5,
    });
}

fn read_cmp_op(r: &mut BinReader<'_>) -> Result<CmpOp, String> {
    match r.u8()? {
        0 => Ok(CmpOp::Eq),
        1 => Ok(CmpOp::Ne),
        2 => Ok(CmpOp::Lt),
        3 => Ok(CmpOp::Le),
        4 => Ok(CmpOp::Gt),
        5 => Ok(CmpOp::Ge),
        x => Err(format!("UGBC v2 Error: invalid CmpOp tag {}", x)),
    }
}

fn write_var_dest(w: &mut BinWriter, d: VarDest) {
    match d {
        VarDest::GlobalVar(r) => {
            w.u8(0);
            w.u8(r);
        }
        VarDest::SeatVar { target, reg } => {
            w.u8(1);
            write_seat_target(w, target);
            w.u8(reg);
        }
    }
}

fn read_var_dest(r: &mut BinReader<'_>) -> Result<VarDest, String> {
    match r.u8()? {
        0 => Ok(VarDest::GlobalVar(r.u8()?)),
        1 => Ok(VarDest::SeatVar {
            target: read_seat_target(r)?,
            reg: r.u8()?,
        }),
        x => Err(format!("UGBC v2 Error: invalid VarDest tag {}", x)),
    }
}

fn write_opt_var_dest(w: &mut BinWriter, v: Option<VarDest>) {
    match v {
        None => w.u8(0),
        Some(d) => {
            w.u8(1);
            write_var_dest(w, d);
        }
    }
}

fn read_opt_var_dest(r: &mut BinReader<'_>) -> Result<Option<VarDest>, String> {
    match r.u8()? {
        0 => Ok(None),
        1 => Ok(Some(read_var_dest(r)?)),
        x => Err(format!("UGBC v2 Error: invalid Option<VarDest> tag {}", x)),
    }
}

fn write_var_operand(w: &mut BinWriter, vo: VarOperand) {
    match vo {
        VarOperand::Const(v) => {
            w.u8(0);
            w.vars32(v);
        }
        VarOperand::GlobalVar(r) => {
            w.u8(1);
            w.u8(r);
        }
        VarOperand::SeatVar { seat, reg } => {
            w.u8(2);
            write_seat_ref(w, seat);
            w.u8(reg);
        }
        VarOperand::MoneyBalance(sr) => {
            w.u8(3);
            write_seat_ref(w, sr);
        }
        VarOperand::MoneyPot => w.u8(4),
        VarOperand::BoxCount(b) => {
            w.u8(5);
            write_box_addr(w, b);
        }
        VarOperand::NumSeats => w.u8(6),
        VarOperand::SeatIndex(sr) => {
            w.u8(7);
            write_seat_ref(w, sr);
        }
        VarOperand::FrameDepth => w.u8(8),
        VarOperand::RedealCount => w.u8(9),
        VarOperand::FinishCount => w.u8(10),
        VarOperand::UnfinishedCount => w.u8(11),
        VarOperand::LastActionOpCode => w.u8(12),
        VarOperand::LastActionActor => w.u8(13),
        VarOperand::LastActionTier => w.u8(14),
        VarOperand::LastActionParam => w.u8(15),
        VarOperand::PartitionGroupOf(sr) => {
            w.u8(16);
            write_seat_ref(w, sr);
        }
        VarOperand::PartitionGroupFinished(sr) => {
            w.u8(17);
            write_seat_ref(w, sr);
        }
        VarOperand::EmitCount(sr) => {
            w.u8(18);
            write_seat_ref(w, sr);
        }
        VarOperand::NonPivotEmitSum => w.u8(19),
        VarOperand::TrickPlaysTaken => w.u8(20),
        VarOperand::InterruptPendingCount => w.u8(21),
        VarOperand::IsTerminalState => w.u8(22),
        VarOperand::CardAttr { type_reg, col } => {
            w.u8(23);
            w.u8(type_reg);
            w.u8(col);
        }
        VarOperand::IsSeatActive(sr) => {
            w.u8(24);
            write_seat_ref(w, sr);
        }
        VarOperand::IsSeatFinished(sr) => {
            w.u8(25);
            write_seat_ref(w, sr);
        }
        VarOperand::IsPartitionReady(sr) => {
            w.u8(26);
            write_seat_ref(w, sr);
        }
        VarOperand::NextActiveSeat(sr) => {
            w.u8(27);
            write_seat_ref(w, sr);
        }
        VarOperand::ActiveSeatCount => w.u8(28),
        VarOperand::ActiveGroupCount(g) => {
            w.u8(29);
            w.u8(g);
        }
        VarOperand::SeatMult(sr) => {
            w.u8(30);
            write_seat_ref(w, sr);
        }
        VarOperand::CapturedScore(sr) => {
            w.u8(31);
            write_seat_ref(w, sr);
        }
        VarOperand::StagingScoreAcc => w.u8(32),
        VarOperand::BoxScoreSum(b) => {
            w.u8(33);
            write_box_addr(w, b);
        }
        VarOperand::SeatAtFinishOrder(idx) => {
            w.u8(34);
            w.u8(idx);
        }
        VarOperand::InterruptSourceSeat => w.u8(35),
        VarOperand::TrickWinnerSeat => w.u8(36),
        VarOperand::TrickTupleSize => w.u8(37),
        VarOperand::TrickChainLen => w.u8(38),
        VarOperand::BoxHasAttrCol { box_addr, col, val } => {
            w.u8(39);
            write_box_addr(w, box_addr);
            w.u8(col);
            w.vars16(val);
        }
    }
}

fn read_var_operand(r: &mut BinReader<'_>) -> Result<VarOperand, String> {
    match r.u8()? {
        0 => Ok(VarOperand::Const(r.vars32()?)),
        1 => Ok(VarOperand::GlobalVar(r.u8()?)),
        2 => Ok(VarOperand::SeatVar {
            seat: read_seat_ref(r)?,
            reg: r.u8()?,
        }),
        3 => Ok(VarOperand::MoneyBalance(read_seat_ref(r)?)),
        4 => Ok(VarOperand::MoneyPot),
        5 => Ok(VarOperand::BoxCount(read_box_addr(r)?)),
        6 => Ok(VarOperand::NumSeats),
        7 => Ok(VarOperand::SeatIndex(read_seat_ref(r)?)),
        8 => Ok(VarOperand::FrameDepth),
        9 => Ok(VarOperand::RedealCount),
        10 => Ok(VarOperand::FinishCount),
        11 => Ok(VarOperand::UnfinishedCount),
        12 => Ok(VarOperand::LastActionOpCode),
        13 => Ok(VarOperand::LastActionActor),
        14 => Ok(VarOperand::LastActionTier),
        15 => Ok(VarOperand::LastActionParam),
        16 => Ok(VarOperand::PartitionGroupOf(read_seat_ref(r)?)),
        17 => Ok(VarOperand::PartitionGroupFinished(read_seat_ref(r)?)),
        18 => Ok(VarOperand::EmitCount(read_seat_ref(r)?)),
        19 => Ok(VarOperand::NonPivotEmitSum),
        20 => Ok(VarOperand::TrickPlaysTaken),
        21 => Ok(VarOperand::InterruptPendingCount),
        22 => Ok(VarOperand::IsTerminalState),
        23 => Ok(VarOperand::CardAttr {
            type_reg: r.u8()?,
            col: r.u8()?,
        }),
        24 => Ok(VarOperand::IsSeatActive(read_seat_ref(r)?)),
        25 => Ok(VarOperand::IsSeatFinished(read_seat_ref(r)?)),
        26 => Ok(VarOperand::IsPartitionReady(read_seat_ref(r)?)),
        27 => Ok(VarOperand::NextActiveSeat(read_seat_ref(r)?)),
        28 => Ok(VarOperand::ActiveSeatCount),
        29 => Ok(VarOperand::ActiveGroupCount(r.u8()?)),
        30 => Ok(VarOperand::SeatMult(read_seat_ref(r)?)),
        31 => Ok(VarOperand::CapturedScore(read_seat_ref(r)?)),
        32 => Ok(VarOperand::StagingScoreAcc),
        33 => Ok(VarOperand::BoxScoreSum(read_box_addr(r)?)),
        34 => Ok(VarOperand::SeatAtFinishOrder(r.u8()?)),
        35 => Ok(VarOperand::InterruptSourceSeat),
        36 => Ok(VarOperand::TrickWinnerSeat),
        37 => Ok(VarOperand::TrickTupleSize),
        38 => Ok(VarOperand::TrickChainLen),
        39 => Ok(VarOperand::BoxHasAttrCol {
            box_addr: read_box_addr(r)?,
            col: r.u8()?,
            val: r.vars16()?,
        }),
        x => Err(format!("UGBC v2 Error: invalid VarOperand tag {}", x)),
    }
}

fn write_opt_var_operand(w: &mut BinWriter, v: Option<VarOperand>) {
    match v {
        None => w.u8(0),
        Some(vo) => {
            w.u8(1);
            write_var_operand(w, vo);
        }
    }
}

fn read_opt_var_operand(r: &mut BinReader<'_>) -> Result<Option<VarOperand>, String> {
    match r.u8()? {
        0 => Ok(None),
        1 => Ok(Some(read_var_operand(r)?)),
        x => Err(format!("UGBC v2 Error: invalid Option<VarOperand> tag {}", x)),
    }
}

fn write_site_sel(w: &mut BinWriter, s: SiteSel) {
    match s {
        SiteSel::Any => w.u8(0),
        SiteSel::Top => w.u8(1),
        SiteSel::Bottom => w.u8(2),
        SiteSel::Exact(v) => {
            w.u8(3);
            w.varu32(v as u32);
        }
        SiteSel::FromVar(r) => {
            w.u8(4);
            w.u8(r);
        }
    }
}

fn read_site_sel(r: &mut BinReader<'_>) -> Result<SiteSel, String> {
    match r.u8()? {
        0 => Ok(SiteSel::Any),
        1 => Ok(SiteSel::Top),
        2 => Ok(SiteSel::Bottom),
        3 => {
            let v = r.varu32()?;
            if v > (u16::MAX as u32) {
                return Err("UGBC v2 Error: SiteSel::Exact overflow".into());
            }
            Ok(SiteSel::Exact(v as u16))
        }
        4 => Ok(SiteSel::FromVar(r.u8()?)),
        x => Err(format!("UGBC v2 Error: invalid SiteSel tag {}", x)),
    }
}

fn write_site_source(w: &mut BinWriter, s: SiteSource) {
    match s {
        SiteSource::Any => w.u8(0),
        SiteSource::Top => w.u8(1),
        SiteSource::Bottom => w.u8(2),
        SiteSource::Const(v) => {
            w.u8(3);
            w.varu32(v as u32);
        }
        SiteSource::CardAttrCol(c) => {
            w.u8(4);
            w.u8(c);
        }
        SiteSource::GlobalVar(r) => {
            w.u8(5);
            w.u8(r);
        }
    }
}

fn read_site_source(r: &mut BinReader<'_>) -> Result<SiteSource, String> {
    match r.u8()? {
        0 => Ok(SiteSource::Any),
        1 => Ok(SiteSource::Top),
        2 => Ok(SiteSource::Bottom),
        3 => {
            let v = r.varu32()?;
            if v > (u16::MAX as u32) {
                return Err("UGBC v2 Error: SiteSource::Const overflow".into());
            }
            Ok(SiteSource::Const(v as u16))
        }
        4 => Ok(SiteSource::CardAttrCol(r.u8()?)),
        5 => Ok(SiteSource::GlobalVar(r.u8()?)),
        x => Err(format!("UGBC v2 Error: invalid SiteSource tag {}", x)),
    }
}

fn write_guard_cond(w: &mut BinWriter, c: GuardCond) {
    match c {
        GuardCond::PriorOrderMinLen(n) => {
            w.u8(0);
            w.u8(n);
        }
        GuardCond::SamePartitionGroup { a, b } => {
            w.u8(1);
            write_seat_ref(w, a);
            write_seat_ref(w, b);
        }
        GuardCond::PartitionCardCountAtLeast {
            seat,
            card_id,
            min_count,
        } => {
            w.u8(2);
            write_seat_ref(w, seat);
            w.u8(card_id);
            w.u8(min_count);
        }
        GuardCond::SeatCardCountAtLeast {
            seat,
            card_id,
            min_count,
        } => {
            w.u8(3);
            write_seat_ref(w, seat);
            w.u8(card_id);
            w.u8(min_count);
        }
        GuardCond::RegAtLeast { reg, min_val } => {
            w.u8(4);
            w.u8(reg);
            w.vars32(min_val);
        }
        GuardCond::SeatVarAtLeast { seat, reg, min_val } => {
            w.u8(5);
            write_seat_ref(w, seat);
            w.u8(reg);
            w.vars32(min_val);
        }
        GuardCond::CmpVars { op, lhs, rhs } => {
            w.u8(6);
            write_cmp_op(w, op);
            write_var_operand(w, lhs);
            write_var_operand(w, rhs);
        }
        GuardCond::BoxSiteOccupied { box_addr, site } => {
            w.u8(7);
            write_box_addr(w, box_addr);
            write_var_operand(w, site);
        }
    }
}

fn read_guard_cond(r: &mut BinReader<'_>) -> Result<GuardCond, String> {
    match r.u8()? {
        0 => Ok(GuardCond::PriorOrderMinLen(r.u8()?)),
        1 => Ok(GuardCond::SamePartitionGroup {
            a: read_seat_ref(r)?,
            b: read_seat_ref(r)?,
        }),
        2 => Ok(GuardCond::PartitionCardCountAtLeast {
            seat: read_seat_ref(r)?,
            card_id: r.u8()?,
            min_count: r.u8()?,
        }),
        3 => Ok(GuardCond::SeatCardCountAtLeast {
            seat: read_seat_ref(r)?,
            card_id: r.u8()?,
            min_count: r.u8()?,
        }),
        4 => Ok(GuardCond::RegAtLeast {
            reg: r.u8()?,
            min_val: r.vars32()?,
        }),
        5 => Ok(GuardCond::SeatVarAtLeast {
            seat: read_seat_ref(r)?,
            reg: r.u8()?,
            min_val: r.vars32()?,
        }),
        6 => Ok(GuardCond::CmpVars {
            op: read_cmp_op(r)?,
            lhs: read_var_operand(r)?,
            rhs: read_var_operand(r)?,
        }),
        7 => Ok(GuardCond::BoxSiteOccupied {
            box_addr: read_box_addr(r)?,
            site: read_var_operand(r)?,
        }),
        x => Err(format!("UGBC v2 Error: invalid GuardCond tag {}", x)),
    }
}

fn write_keeper_op(w: &mut BinWriter, op: KeeperMicroOp) {
    match op {
        KeeperMicroOp::SetGlobalVar { reg, val, add, vis } => {
            w.u8(0);
            w.u8(reg);
            w.vars32(val);
            w.bool(add);
            write_box_vis(w, vis);
        }
        KeeperMicroOp::SetSeatVar {
            target,
            reg,
            val,
            add,
            vis,
        } => {
            w.u8(1);
            write_seat_target(w, target);
            w.u8(reg);
            w.vars32(val);
            w.bool(add);
            write_box_vis(w, vis);
        }
        KeeperMicroOp::SetVisVar {
            is_seat,
            target,
            reg,
            vis,
        } => {
            w.u8(2);
            w.bool(is_seat);
            write_seat_target(w, target);
            w.u8(reg);
            write_box_vis(w, vis);
        }
        KeeperMicroOp::MoveBox {
            from_box,
            to_box,
            from_site,
            to_site,
            displace_to_box,
            ring_offset,
            max_items,
            vis,
            set_group_reg_from_last,
            set_pivot_to,
        } => {
            w.u8(3);
            write_box_addr(w, from_box);
            write_box_addr(w, to_box);
            let mut flags = 0u8;
            if from_site != SiteSel::Any {
                flags |= 1 << 0;
            }
            if to_site != SiteSel::Any {
                flags |= 1 << 1;
            }
            if displace_to_box.is_some() {
                flags |= 1 << 2;
            }
            if ring_offset.is_some() {
                flags |= 1 << 3;
            }
            if max_items.is_some() {
                flags |= 1 << 4;
            }
            if vis != BoxVisSpec::PublicAll {
                flags |= 1 << 5;
            }
            if set_group_reg_from_last.is_some() {
                flags |= 1 << 6;
            }
            if set_pivot_to.is_some() {
                flags |= 1 << 7;
            }
            w.u8(flags);
            if from_site != SiteSel::Any {
                write_site_sel(w, from_site);
            }
            if to_site != SiteSel::Any {
                write_site_sel(w, to_site);
            }
            if let Some(db) = displace_to_box {
                write_box_addr(w, db);
            }
            if let Some(ro) = ring_offset {
                w.i8(ro);
            }
            if let Some(mi) = max_items {
                write_count_source(w, mi);
            }
            if vis != BoxVisSpec::PublicAll {
                write_box_vis(w, vis);
            }
            if let Some(gr) = set_group_reg_from_last {
                w.u8(gr);
            }
            if let Some(sp) = set_pivot_to {
                write_seat_ref(w, sp);
            }
        }
        KeeperMicroOp::AluCompute {
            dst,
            op,
            lhs,
            rhs,
            vis,
        } => {
            w.u8(4);
            write_var_dest(w, dst);
            w.u8(match op {
                AluBinOp::Add => 0,
                AluBinOp::Sub => 1,
                AluBinOp::Mul => 2,
                AluBinOp::Div => 3,
                AluBinOp::Mod => 4,
                AluBinOp::Min => 5,
                AluBinOp::Max => 6,
                AluBinOp::BitAnd => 7,
                AluBinOp::BitOr => 8,
                AluBinOp::CmpEq => 9,
                AluBinOp::CmpGt => 10,
                AluBinOp::CmpGe => 11,
            });
            write_var_operand(w, lhs);
            write_var_operand(w, rhs);
            write_box_vis(w, vis);
        }
        KeeperMicroOp::ReduceSeats {
            dst,
            reg,
            mode,
            filter_nonzero_reg,
        } => {
            w.u8(5);
            write_var_dest(w, dst);
            w.u8(reg);
            w.u8(match mode {
                ReduceMode::Sum => 0,
                ReduceMode::Max => 1,
                ReduceMode::Min => 2,
                ReduceMode::CountNonZero => 3,
                ReduceMode::ArgMaxSeat => 4,
            });
            w.opt_u8(filter_nonzero_reg);
        }
        KeeperMicroOp::TransferMoneyVar {
            from_seat,
            to_seat,
            amount,
        } => {
            w.u8(6);
            write_opt_seat_ref(w, from_seat);
            write_opt_seat_ref(w, to_seat);
            write_var_operand(w, amount);
        }
        KeeperMicroOp::QueryBestPattern {
            box_a,
            box_b,
            out_score_var,
        } => {
            w.u8(7);
            write_box_addr(w, box_a);
            write_opt_box_addr(w, box_b);
            write_var_dest(w, out_score_var);
        }
        KeeperMicroOp::QuerySitePiece {
            box_addr,
            site,
            out_type_var,
            out_rank_var,
            out_group_var,
            out_score_var,
        } => {
            w.u8(8);
            write_box_addr(w, box_addr);
            write_var_operand(w, site);
            write_opt_var_dest(w, out_type_var);
            write_opt_var_dest(w, out_rank_var);
            write_opt_var_dest(w, out_group_var);
            write_opt_var_dest(w, out_score_var);
        }
        KeeperMicroOp::SetCurrentSeat { seat, step_offset } => {
            w.u8(9);
            write_seat_ref(w, seat);
            w.i8(step_offset);
        }
        KeeperMicroOp::SetTerminal { winning_group_var } => {
            w.u8(10);
            write_opt_var_operand(w, winning_group_var);
        }
        KeeperMicroOp::FindCardHolder { card_id, out_var } => {
            w.u8(11);
            w.u8(card_id);
            write_var_dest(w, out_var);
        }
        KeeperMicroOp::SetPartition {
            target,
            group,
            vis,
            set_pivot,
        } => {
            w.u8(12);
            write_seat_target(w, target);
            write_var_operand(w, group);
            write_box_vis(w, vis);
            w.bool(set_pivot);
        }
        KeeperMicroOp::SetPartitionByVar {
            seat_var,
            group,
            vis,
            set_pivot,
        } => {
            w.u8(13);
            write_var_operand(w, seat_var);
            write_var_operand(w, group);
            write_box_vis(w, vis);
            w.bool(set_pivot);
        }
        KeeperMicroOp::ExposeBox { target_box, vis } => {
            w.u8(14);
            write_box_addr(w, target_box);
            write_box_vis(w, vis);
        }
        KeeperMicroOp::ScaleMoney {
            target_seat,
            factor,
            is_floor,
        } => {
            w.u8(15);
            write_opt_seat_ref(w, target_seat);
            write_var_operand(w, factor);
            w.bool(is_floor);
        }
        KeeperMicroOp::ApplySeatMultipliers {
            factor_seat_reg,
            expose_flag_seat_reg,
        } => {
            w.u8(16);
            w.u8(factor_seat_reg);
            w.opt_u8(expose_flag_seat_reg);
        }
        KeeperMicroOp::ConfigCardMask {
            is_reveal_on_emit,
            card_ids,
        } => {
            w.u8(17);
            w.bool(is_reveal_on_emit);
            w.u64(card_ids.words[0]);
            w.u64(card_ids.words[1]);
            w.opt_u8(card_ids.max_raw_id);
        }
        KeeperMicroOp::ResetSubsetRound { set_actor_to_pivot } => {
            w.u8(18);
            w.bool(set_actor_to_pivot);
        }
        KeeperMicroOp::RouteAfterSubsetEmit {
            non_pivot_threshold_reg,
            ring_probe_offset,
            collect_staging_score,
        } => {
            w.u8(19);
            w.opt_u8(non_pivot_threshold_reg);
            w.opt_u8(ring_probe_offset);
            w.bool(collect_staging_score);
        }
        KeeperMicroOp::AdvanceSubsetPass {
            collect_staging_score,
            ring_probe_offset,
        } => {
            w.u8(20);
            w.bool(collect_staging_score);
            w.opt_u8(ring_probe_offset);
        }
        KeeperMicroOp::SettleBilateral {
            weight_seat_reg,
            unit_stake,
            scale_by_global_mult,
            pair_equal_sides,
            award_pot_to_positive,
        } => {
            w.u8(21);
            w.u8(weight_seat_reg);
            write_var_operand(w, unit_stake);
            let flags = u8::from(scale_by_global_mult)
                | (u8::from(pair_equal_sides) << 1)
                | (u8::from(award_pot_to_positive) << 2);
            w.u8(flags);
        }
        KeeperMicroOp::MarkSeatFinished { seat } => {
            w.u8(22);
            write_seat_ref(w, seat);
        }
        KeeperMicroOp::FlushStagingScore { to_seat } => {
            w.u8(23);
            write_seat_ref(w, to_seat);
        }
        KeeperMicroOp::AdvanceNextUnfinished {
            from_interrupt_source,
        } => {
            w.u8(24);
            w.bool(from_interrupt_source);
        }
        KeeperMicroOp::PreparePartitionClaimInterrupt {
            chain_groups_mask,
            chain_next_seat_only,
            allow_triplet_claim,
            allow_quad_claim,
        } => {
            w.u8(25);
            w.u16(chain_groups_mask);
            let flags = u8::from(chain_next_seat_only)
                | (u8::from(allow_triplet_claim) << 1)
                | (u8::from(allow_quad_claim) << 2);
            w.u8(flags);
        }
        KeeperMicroOp::ResetTrickRound {
            set_leader_to_pivot,
        } => {
            w.u8(26);
            w.bool(set_leader_to_pivot);
        }
        KeeperMicroOp::CompleteTrickRound => w.u8(27),
        KeeperMicroOp::EliminateSeat { seat } => {
            w.u8(28);
            write_seat_ref(w, seat);
        }
    }
}

fn read_keeper_op(r: &mut BinReader<'_>) -> Result<KeeperMicroOp, String> {
    match r.u8()? {
        0 => Ok(KeeperMicroOp::SetGlobalVar {
            reg: r.u8()?,
            val: r.vars32()?,
            add: r.bool()?,
            vis: read_box_vis(r)?,
        }),
        1 => Ok(KeeperMicroOp::SetSeatVar {
            target: read_seat_target(r)?,
            reg: r.u8()?,
            val: r.vars32()?,
            add: r.bool()?,
            vis: read_box_vis(r)?,
        }),
        2 => Ok(KeeperMicroOp::SetVisVar {
            is_seat: r.bool()?,
            target: read_seat_target(r)?,
            reg: r.u8()?,
            vis: read_box_vis(r)?,
        }),
        3 => {
            let from_box = read_box_addr(r)?;
            let to_box = read_box_addr(r)?;
            let flags = r.u8()?;
            let from_site = if (flags & (1 << 0)) != 0 {
                read_site_sel(r)?
            } else {
                SiteSel::Any
            };
            let to_site = if (flags & (1 << 1)) != 0 {
                read_site_sel(r)?
            } else {
                SiteSel::Any
            };
            let displace_to_box = if (flags & (1 << 2)) != 0 {
                Some(read_box_addr(r)?)
            } else {
                None
            };
            let ring_offset = if (flags & (1 << 3)) != 0 {
                Some(r.i8()?)
            } else {
                None
            };
            let max_items = if (flags & (1 << 4)) != 0 {
                Some(read_count_source(r)?)
            } else {
                None
            };
            let vis = if (flags & (1 << 5)) != 0 {
                read_box_vis(r)?
            } else {
                BoxVisSpec::PublicAll
            };
            let set_group_reg_from_last = if (flags & (1 << 6)) != 0 {
                Some(r.u8()?)
            } else {
                None
            };
            let set_pivot_to = if (flags & (1 << 7)) != 0 {
                Some(read_seat_ref(r)?)
            } else {
                None
            };
            Ok(KeeperMicroOp::MoveBox {
                from_box,
                to_box,
                from_site,
                to_site,
                displace_to_box,
                ring_offset,
                max_items,
                vis,
                set_group_reg_from_last,
                set_pivot_to,
            })
        }
        4 => {
            let dst = read_var_dest(r)?;
            let op = match r.u8()? {
                0 => AluBinOp::Add,
                1 => AluBinOp::Sub,
                2 => AluBinOp::Mul,
                3 => AluBinOp::Div,
                4 => AluBinOp::Mod,
                5 => AluBinOp::Min,
                6 => AluBinOp::Max,
                7 => AluBinOp::BitAnd,
                8 => AluBinOp::BitOr,
                9 => AluBinOp::CmpEq,
                10 => AluBinOp::CmpGt,
                11 => AluBinOp::CmpGe,
                x => return Err(format!("UGBC v2 Error: invalid AluBinOp tag {}", x)),
            };
            let lhs = read_var_operand(r)?;
            let rhs = read_var_operand(r)?;
            let vis = read_box_vis(r)?;
            Ok(KeeperMicroOp::AluCompute {
                dst,
                op,
                lhs,
                rhs,
                vis,
            })
        }
        5 => {
            let dst = read_var_dest(r)?;
            let reg = r.u8()?;
            let mode = match r.u8()? {
                0 => ReduceMode::Sum,
                1 => ReduceMode::Max,
                2 => ReduceMode::Min,
                3 => ReduceMode::CountNonZero,
                4 => ReduceMode::ArgMaxSeat,
                x => return Err(format!("UGBC v2 Error: invalid ReduceMode tag {}", x)),
            };
            let filter_nonzero_reg = r.opt_u8()?;
            Ok(KeeperMicroOp::ReduceSeats {
                dst,
                reg,
                mode,
                filter_nonzero_reg,
            })
        }
        6 => Ok(KeeperMicroOp::TransferMoneyVar {
            from_seat: read_opt_seat_ref(r)?,
            to_seat: read_opt_seat_ref(r)?,
            amount: read_var_operand(r)?,
        }),
        7 => Ok(KeeperMicroOp::QueryBestPattern {
            box_a: read_box_addr(r)?,
            box_b: read_opt_box_addr(r)?,
            out_score_var: read_var_dest(r)?,
        }),
        8 => Ok(KeeperMicroOp::QuerySitePiece {
            box_addr: read_box_addr(r)?,
            site: read_var_operand(r)?,
            out_type_var: read_opt_var_dest(r)?,
            out_rank_var: read_opt_var_dest(r)?,
            out_group_var: read_opt_var_dest(r)?,
            out_score_var: read_opt_var_dest(r)?,
        }),
        9 => Ok(KeeperMicroOp::SetCurrentSeat {
            seat: read_seat_ref(r)?,
            step_offset: r.i8()?,
        }),
        10 => Ok(KeeperMicroOp::SetTerminal {
            winning_group_var: read_opt_var_operand(r)?,
        }),
        11 => Ok(KeeperMicroOp::FindCardHolder {
            card_id: r.u8()?,
            out_var: read_var_dest(r)?,
        }),
        12 => Ok(KeeperMicroOp::SetPartition {
            target: read_seat_target(r)?,
            group: read_var_operand(r)?,
            vis: read_box_vis(r)?,
            set_pivot: r.bool()?,
        }),
        13 => Ok(KeeperMicroOp::SetPartitionByVar {
            seat_var: read_var_operand(r)?,
            group: read_var_operand(r)?,
            vis: read_box_vis(r)?,
            set_pivot: r.bool()?,
        }),
        14 => Ok(KeeperMicroOp::ExposeBox {
            target_box: read_box_addr(r)?,
            vis: read_box_vis(r)?,
        }),
        15 => Ok(KeeperMicroOp::ScaleMoney {
            target_seat: read_opt_seat_ref(r)?,
            factor: read_var_operand(r)?,
            is_floor: r.bool()?,
        }),
        16 => Ok(KeeperMicroOp::ApplySeatMultipliers {
            factor_seat_reg: r.u8()?,
            expose_flag_seat_reg: r.opt_u8()?,
        }),
        17 => Ok(KeeperMicroOp::ConfigCardMask {
            is_reveal_on_emit: r.bool()?,
            card_ids: CardIdMask128 {
                words: [r.u64()?, r.u64()?],
                max_raw_id: r.opt_u8()?,
            },
        }),
        18 => Ok(KeeperMicroOp::ResetSubsetRound {
            set_actor_to_pivot: r.bool()?,
        }),
        19 => Ok(KeeperMicroOp::RouteAfterSubsetEmit {
            non_pivot_threshold_reg: r.opt_u8()?,
            ring_probe_offset: r.opt_u8()?,
            collect_staging_score: r.bool()?,
        }),
        20 => Ok(KeeperMicroOp::AdvanceSubsetPass {
            collect_staging_score: r.bool()?,
            ring_probe_offset: r.opt_u8()?,
        }),
        21 => {
            let weight_seat_reg = r.u8()?;
            let unit_stake = read_var_operand(r)?;
            let flags = r.u8()?;
            Ok(KeeperMicroOp::SettleBilateral {
                weight_seat_reg,
                unit_stake,
                scale_by_global_mult: (flags & 1) != 0,
                pair_equal_sides: (flags & 2) != 0,
                award_pot_to_positive: (flags & 4) != 0,
            })
        }
        22 => Ok(KeeperMicroOp::MarkSeatFinished {
            seat: read_seat_ref(r)?,
        }),
        23 => Ok(KeeperMicroOp::FlushStagingScore {
            to_seat: read_seat_ref(r)?,
        }),
        24 => Ok(KeeperMicroOp::AdvanceNextUnfinished {
            from_interrupt_source: r.bool()?,
        }),
        25 => {
            let chain_groups_mask = r.u16()?;
            let flags = r.u8()?;
            Ok(KeeperMicroOp::PreparePartitionClaimInterrupt {
                chain_groups_mask,
                chain_next_seat_only: (flags & 1) != 0,
                allow_triplet_claim: (flags & 2) != 0,
                allow_quad_claim: (flags & 4) != 0,
            })
        }
        26 => Ok(KeeperMicroOp::ResetTrickRound {
            set_leader_to_pivot: r.bool()?,
        }),
        27 => Ok(KeeperMicroOp::CompleteTrickRound),
        28 => Ok(KeeperMicroOp::EliminateSeat {
            seat: read_seat_ref(r)?,
        }),
        x => Err(format!("UGBC v2 Error: invalid KeeperMicroOp tag {}", x)),
    }
}

fn write_random_op(w: &mut BinWriter, op: RandomMicroOp) {
    match op {
        RandomMicroOp::ShuffleBox { target_box } => {
            w.u8(0);
            write_box_addr(w, target_box);
        }
        RandomMicroOp::RollVar {
            seat,
            reg,
            min_val,
            max_val,
            vis,
        } => {
            w.u8(1);
            write_opt_seat_ref(w, seat);
            w.u8(reg);
            w.vars32(min_val);
            w.vars32(max_val);
            write_box_vis(w, vis);
        }
        RandomMicroOp::RedealEpisode => w.u8(2),
        RandomMicroOp::PermutePartitions {
            role_groups,
            pivot_public,
        } => {
            w.u8(3);
            w.u8(role_groups.raw_len);
            let stored = (role_groups.raw_len as usize).min(MAX_SEATS);
            for &g in &role_groups.items[..stored] {
                w.u8(g);
            }
            w.bool(pivot_public);
        }
        RandomMicroOp::DrawBox {
            from_box,
            to_box,
            recycle_from_box,
            count,
            vis,
            out_last_type_var,
        } => {
            w.u8(4);
            write_box_addr(w, from_box);
            write_box_addr(w, to_box);
            write_opt_box_addr(w, recycle_from_box);
            write_var_operand(w, count);
            write_box_vis(w, vis);
            write_opt_var_dest(w, out_last_type_var);
        }
    }
}

fn read_random_op(r: &mut BinReader<'_>) -> Result<RandomMicroOp, String> {
    match r.u8()? {
        0 => Ok(RandomMicroOp::ShuffleBox {
            target_box: read_box_addr(r)?,
        }),
        1 => Ok(RandomMicroOp::RollVar {
            seat: read_opt_seat_ref(r)?,
            reg: r.u8()?,
            min_val: r.vars32()?,
            max_val: r.vars32()?,
            vis: read_box_vis(r)?,
        }),
        2 => Ok(RandomMicroOp::RedealEpisode),
        3 => {
            let raw_len = r.u8()?;
            let stored = (raw_len as usize).min(MAX_SEATS);
            let mut items = [0u8; MAX_SEATS];
            for item in &mut items[..stored] {
                *item = r.u8()?;
            }
            let pivot_public = r.bool()?;
            Ok(RandomMicroOp::PermutePartitions {
                role_groups: RoleGroupList { items, raw_len },
                pivot_public,
            })
        }
        4 => Ok(RandomMicroOp::DrawBox {
            from_box: read_box_addr(r)?,
            to_box: read_box_addr(r)?,
            recycle_from_box: read_opt_box_addr(r)?,
            count: read_var_operand(r)?,
            vis: read_box_vis(r)?,
            out_last_type_var: read_opt_var_dest(r)?,
        }),
        x => Err(format!("UGBC v2 Error: invalid RandomMicroOp tag {}", x)),
    }
}

fn write_item_selector(w: &mut BinWriter, sel: ItemSelector) {
    write_count_source(w, sel.min_count);
    write_count_source(w, sel.max_count);
    w.bool(sel.same_group);
    w.u16(sel.groups_mask);
    w.vars16(sel.min_base_rank);
    w.vars16(sel.max_base_rank);
    w.u8(match sel.extremum {
        SelectorExtremum::Any => 0,
        SelectorExtremum::HighestEffRankNonWild => 1,
        SelectorExtremum::LowestEffRankNonWild => 2,
    });
    w.opt_u8(sel.forbid_seat_mask_var);
}

fn read_item_selector(r: &mut BinReader<'_>) -> Result<ItemSelector, String> {
    let min_count = read_count_source(r)?;
    let max_count = read_count_source(r)?;
    let same_group = r.bool()?;
    let groups_mask = r.u16()?;
    let min_base_rank = r.vars16()?;
    let max_base_rank = r.vars16()?;
    let extremum = match r.u8()? {
        0 => SelectorExtremum::Any,
        1 => SelectorExtremum::HighestEffRankNonWild,
        2 => SelectorExtremum::LowestEffRankNonWild,
        x => return Err(format!("UGBC v2 Error: invalid SelectorExtremum tag {}", x)),
    };
    let forbid_seat_mask_var = r.opt_u8()?;
    Ok(ItemSelector {
        min_count,
        max_count,
        same_group,
        groups_mask,
        min_base_rank,
        max_base_rank,
        extremum,
        forbid_seat_mask_var,
    })
}

fn write_site_filter(w: &mut BinWriter, sf: SiteFilter) {
    match sf {
        SiteFilter::EmptyOnly => w.u8(0),
        SiteFilter::OccupiedOnly => w.u8(1),
        SiteFilter::AdjacentAlongEdges {
            box_decl_slot,
            per_seat,
            from_site_var,
            allow_occupied,
        } => {
            w.u8(2);
            w.u8(box_decl_slot);
            w.u8(u8::from(per_seat) | (u8::from(allow_occupied) << 1));
            write_var_operand(w, from_site_var);
        }
        SiteFilter::ReachableAlongGraph {
            box_decl_slot,
            per_seat,
            from_site_var,
            max_steps,
            follow_same_dir,
            exact_hurdles,
            dest_occupancy,
            exclude_occupant_group,
        } => {
            w.u8(3);
            w.u8(box_decl_slot);
            w.u8(u8::from(per_seat) | (u8::from(follow_same_dir) << 1));
            write_var_operand(w, from_site_var);
            w.u8(max_steps);
            w.u8(exact_hurdles);
            w.u8(dest_occupancy);
            write_opt_var_operand(w, exclude_occupant_group);
        }
    }
}

fn read_site_filter(r: &mut BinReader<'_>) -> Result<SiteFilter, String> {
    match r.u8()? {
        0 => Ok(SiteFilter::EmptyOnly),
        1 => Ok(SiteFilter::OccupiedOnly),
        2 => {
            let box_decl_slot = r.u8()?;
            let flags = r.u8()?;
            let from_site_var = read_var_operand(r)?;
            Ok(SiteFilter::AdjacentAlongEdges {
                box_decl_slot,
                per_seat: (flags & 1) != 0,
                from_site_var,
                allow_occupied: (flags & 2) != 0,
            })
        }
        3 => {
            let box_decl_slot = r.u8()?;
            let flags = r.u8()?;
            let from_site_var = read_var_operand(r)?;
            let max_steps = r.u8()?;
            let exact_hurdles = r.u8()?;
            let dest_occupancy = r.u8()?;
            let exclude_occupant_group = read_opt_var_operand(r)?;
            Ok(SiteFilter::ReachableAlongGraph {
                box_decl_slot,
                per_seat: (flags & 1) != 0,
                from_site_var,
                max_steps,
                follow_same_dir: (flags & 2) != 0,
                exact_hurdles,
                dest_occupancy,
                exclude_occupant_group,
            })
        }
        x => Err(format!("UGBC v2 Error: invalid SiteFilter tag {}", x)),
    }
}

fn write_item_target_rule(w: &mut BinWriter, rl: &ItemTargetRule) {
    let mut flags = 0u16;
    if rl.card_attr_eq.is_some() {
        flags |= 1 << 0;
    }
    if rl.actor_cond.is_some() {
        flags |= 1 << 1;
    }
    if rl.actor_or_cond.is_some() {
        flags |= 1 << 2;
    }
    if rl.scope != TargetSeatScope::SelfSeat {
        flags |= 1 << 3;
    }
    if rl.max_ring_dist.is_some() {
        flags |= 1 << 4;
    }
    if rl.dist_out_seat_reg.is_some() {
        flags |= 1 << 5;
    }
    if rl.dist_in_seat_reg.is_some() {
        flags |= 1 << 6;
    }
    if rl.target_cond.is_some() {
        flags |= 1 << 7;
    }
    if rl.subtarget_within_seat_reg.is_some() {
        flags |= 1 << 8;
    }
    if rl.dest_box.is_some() {
        flags |= 1 << 9;
    }
    if rl.dest_site != SiteSource::Any {
        flags |= 1 << 10;
    }
    if rl.displace_existing_to_default {
        flags |= 1 << 11;
    }
    w.u16(flags);
    if let Some((c, v)) = rl.card_attr_eq {
        w.u8(c);
        w.vars16(v);
    }
    if let Some((op, l, r)) = rl.actor_cond {
        write_cmp_op(w, op);
        write_var_operand(w, l);
        write_var_operand(w, r);
    }
    if let Some((op, l, r)) = rl.actor_or_cond {
        write_cmp_op(w, op);
        write_var_operand(w, l);
        write_var_operand(w, r);
    }
    if let Some(m) = rl.max_ring_dist {
        write_var_operand(w, m);
    }
    if let Some(x) = rl.dist_out_seat_reg {
        w.u8(x);
    }
    if let Some(x) = rl.dist_in_seat_reg {
        w.u8(x);
    }
    if let Some(tc) = rl.target_cond {
        match tc {
            TargetBoxCond::AnySeatBoxNonEmpty => w.u8(0),
            TargetBoxCond::SiteOccupancy {
                box_addr,
                site,
                occupied,
            } => {
                w.u8(1);
                write_box_addr(w, box_addr);
                write_site_source(w, site);
                w.bool(occupied);
            }
        }
    }
    if let Some(x) = rl.subtarget_within_seat_reg {
        w.u8(x);
    }
    if let Some(b) = rl.dest_box {
        write_box_addr(w, b);
    }
    if rl.dest_site != SiteSource::Any {
        write_site_source(w, rl.dest_site);
    }
}

fn read_item_target_rule(r: &mut BinReader<'_>) -> Result<ItemTargetRule, String> {
    let flags = r.u16()?;
    let card_attr_eq = if (flags & (1 << 0)) != 0 {
        Some((r.u8()?, r.vars16()?))
    } else {
        None
    };
    let actor_cond = if (flags & (1 << 1)) != 0 {
        Some((read_cmp_op(r)?, read_var_operand(r)?, read_var_operand(r)?))
    } else {
        None
    };
    let actor_or_cond = if (flags & (1 << 2)) != 0 {
        Some((read_cmp_op(r)?, read_var_operand(r)?, read_var_operand(r)?))
    } else {
        None
    };
    let scope = if (flags & (1 << 3)) != 0 {
        TargetSeatScope::OtherActive
    } else {
        TargetSeatScope::SelfSeat
    };
    let max_ring_dist = if (flags & (1 << 4)) != 0 {
        Some(read_var_operand(r)?)
    } else {
        None
    };
    let dist_out_seat_reg = if (flags & (1 << 5)) != 0 {
        Some(r.u8()?)
    } else {
        None
    };
    let dist_in_seat_reg = if (flags & (1 << 6)) != 0 {
        Some(r.u8()?)
    } else {
        None
    };
    let target_cond = if (flags & (1 << 7)) != 0 {
        Some(match r.u8()? {
            0 => TargetBoxCond::AnySeatBoxNonEmpty,
            1 => TargetBoxCond::SiteOccupancy {
                box_addr: read_box_addr(r)?,
                site: read_site_source(r)?,
                occupied: r.bool()?,
            },
            x => return Err(format!("UGBC v2 Error: invalid TargetBoxCond tag {}", x)),
        })
    } else {
        None
    };
    let subtarget_within_seat_reg = if (flags & (1 << 8)) != 0 {
        Some(r.u8()?)
    } else {
        None
    };
    let dest_box = if (flags & (1 << 9)) != 0 {
        Some(read_box_addr(r)?)
    } else {
        None
    };
    let dest_site = if (flags & (1 << 10)) != 0 {
        read_site_source(r)?
    } else {
        SiteSource::Any
    };
    let displace_existing_to_default = (flags & (1 << 11)) != 0;
    Ok(ItemTargetRule {
        card_attr_eq,
        actor_cond,
        actor_or_cond,
        scope,
        max_ring_dist,
        dist_out_seat_reg,
        dist_in_seat_reg,
        target_cond,
        subtarget_within_seat_reg,
        dest_box,
        dest_site,
        displace_existing_to_default,
    })
}

fn resolve_target_v2(label_map: &HashMap<&str, u8>, target: &str) -> Result<u8, String> {
    if target.is_empty() {
        Ok(UGBC_V2_TARGET_EMPTY)
    } else if target == "HALT" {
        Ok(UGBC_V2_TARGET_HALT)
    } else {
        label_map
            .get(target)
            .copied()
            .ok_or_else(|| format!("UGBC v2 encode: unknown block label '{}'", target))
    }
}

fn decode_target_v2(block_ids: &[String], idx: u8) -> Result<String, String> {
    match idx {
        UGBC_V2_TARGET_EMPTY => Ok(String::new()),
        UGBC_V2_TARGET_HALT => Ok("HALT".to_string()),
        i if (i as usize) < block_ids.len() => Ok(block_ids[i as usize].clone()),
        i => Err(format!(
            "UGBC v2 Error: block target index {} >= {}",
            i,
            block_ids.len()
        )),
    }
}

fn encode_rule_spec_v2(spec: &RuleSpec, strip_debug: bool) -> Result<Vec<u8>, String> {
    if spec.blocks.len() > MAX_BLOCKS {
        return Err(format!(
            "UGBC v2 encode: blocks count {} > MAX_BLOCKS {}",
            spec.blocks.len(),
            MAX_BLOCKS
        ));
    }
    let label_map: HashMap<&str, u8> = spec
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id.as_str(), i as u8))
        .collect();

    let mut w = BinWriter::with_capacity(512 + spec.cards.len() * 12 + spec.blocks.len() * 20);

    // 1. Header metadata & title
    if !strip_debug {
        w.str(&spec.title);
    }
    w.u8(spec.num_seats);
    w.varu32(spec.max_steps_guard as u32);

    // 2. Cards table (compact flag-packed numeric rows)
    w.varu32(spec.cards.len() as u32);
    for c in &spec.cards {
        w.u8(c.id);
        if !strip_debug {
            w.str(&c.label);
        }
        w.vars16(c.group);
        w.vars16(c.rank);
        w.u8(c.count);
        let mut cflags = 0u8;
        if c.score != 0 {
            cflags |= 1 << 0;
        }
        if c.attrs != [0; 4] {
            cflags |= 1 << 1;
        }
        if c.coords != [-1, -1] {
            cflags |= 1 << 2;
        }
        if c.back_group != 0 {
            cflags |= 1 << 3;
        }
        w.u8(cflags);
        if c.score != 0 {
            w.vars16(c.score);
        }
        if c.attrs != [0; 4] {
            for &a in &c.attrs {
                w.vars16(a);
            }
        }
        if c.coords != [-1, -1] {
            w.i8(c.coords[0]);
            w.i8(c.coords[1]);
        }
        if c.back_group != 0 {
            w.u8(c.back_group);
        }
    }

    // 3. Partition mode & MoneyRuleSpec
    w.u8(match spec.partition_mode {
        PartitionMode::Independent => 0,
        PartitionMode::AlternatingPairs => 1,
        PartitionMode::DynamicPivotVsRest => 2,
    });
    w.vars64(spec.money.initial_balance);
    w.vars64(spec.money.ante);
    let mflags = u8::from(spec.money.ante_to_pot)
        | (u8::from(spec.money.allow_negative) << 1)
        | (u8::from(spec.money.cap_win_by_own_money) << 2)
        | (u8::from(spec.money.max_payout.is_some()) << 3);
    w.u8(mflags);
    if let Some(mp) = spec.money.max_payout {
        w.vars64(mp);
    }
    w.vars32(spec.money.mult_cap);

    // 4. Dynamic card remaps
    match &spec.wild_selector {
        WildSelector::None => w.u8(0),
        WildSelector::FixedIds(ids) => {
            w.u8(1);
            w.varu32(ids.len() as u32);
            for &id in ids {
                w.u8(id);
            }
        }
        WildSelector::MatchGroupAndRankReg { group, reg } => {
            w.u8(2);
            w.vars16(*group);
            w.u8(*reg);
        }
        WildSelector::MatchRankReg { reg } => {
            w.u8(3);
            w.u8(*reg);
        }
    }
    match spec.rank_remap {
        RankRemap::None => w.u8(0),
        RankRemap::MatchRankReg { reg, mapped_rank } => {
            w.u8(1);
            w.u8(reg);
            w.vars16(mapped_rank);
        }
    }
    match &spec.group_remap {
        GroupRemap::None => w.u8(0),
        GroupRemap::MergeToTarget {
            target_group,
            match_group_reg,
            match_rank_reg,
            fixed_ranks,
            group_rank_boost,
            fixed_rank_base,
            level_rank_base,
        } => {
            w.u8(1);
            w.vars16(*target_group);
            w.opt_u8(*match_group_reg);
            w.opt_u8(*match_rank_reg);
            w.varu32(fixed_ranks.len() as u32);
            for &fr in fixed_ranks {
                w.vars16(fr);
            }
            w.vars16(*group_rank_boost);
            w.vars16(*fixed_rank_base);
            w.vars16(*level_rank_base);
        }
    }

    // 5. Subset patterns & Partition patterns
    w.varu32(spec.subset_patterns.len() as u32);
    for p in &spec.subset_patterns {
        w.u8(p.id);
        if !strip_debug {
            w.str(&p.name);
        }
        w.u8(p.macro_bucket);
        w.u8(p.tier);
        match &p.kind {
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
                w.u8(0);
                w.u8(*len_min);
                w.u8(*len_max);
                w.u8(*tuple_size);
                w.u8(*step_delta);
                w.vars16(*max_rank);
                let bflags = u8::from(*use_coords)
                    | (u8::from(*same_group) << 1)
                    | (u8::from(*allow_wild) << 2)
                    | (u8::from(*pure_only) << 3);
                w.u8(bflags);
                w.u8(match attach {
                    AttachmentSpec::None => 0,
                    AttachmentSpec::SinglePerStep => 1,
                    AttachmentSpec::TwoSinglesTotal => 2,
                    AttachmentSpec::PairPerStep => 3,
                    AttachmentSpec::TwoPairsTotal => 4,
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
                w.u8(1);
                w.u8(*min_len);
                w.u8(*max_len);
                w.vars16(*max_rank);
                w.u8(*tier_base);
                w.u8(*tier_step);
                w.bool(*allow_wild);
                w.u8(*wild_tier_offset);
            }
            SubsetPatternKind::ExactMultiset { required } => {
                w.u8(2);
                w.varu32(required.len() as u32);
                for &(cid, cnt) in required {
                    w.u8(cid);
                    w.u8(cnt);
                }
            }
        }
    }

    w.varu32(spec.partition_patterns.len() as u32);
    for pp in &spec.partition_patterns {
        match pp {
            PartitionPatternSpec::ChainTuplePlusPair {
                name,
                chain_groups_mask,
                allow_triplets,
                tier,
            } => {
                w.u8(0);
                if !strip_debug {
                    w.str(name);
                }
                w.u16(*chain_groups_mask);
                w.bool(*allow_triplets);
                w.u8(*tier);
            }
            PartitionPatternSpec::UniformPairs {
                name,
                pair_count,
                allow_quad_as_two,
                tier,
            } => {
                w.u8(1);
                if !strip_debug {
                    w.str(name);
                }
                w.u8(*pair_count);
                w.bool(*allow_quad_as_two);
                w.u8(*tier);
            }
            PartitionPatternSpec::CoverSetPlusOneDup {
                name,
                required_ids,
                tier,
            } => {
                w.u8(2);
                if !strip_debug {
                    w.str(name);
                }
                w.varu32(required_ids.len() as u32);
                for &id in required_ids {
                    w.u8(id);
                }
                w.u8(*tier);
            }
            PartitionPatternSpec::DisjointDomainCover {
                name,
                allowed_ids,
                total_count,
                min_coord_gap,
                tier,
            } => {
                w.u8(3);
                if !strip_debug {
                    w.str(name);
                }
                w.varu32(allowed_ids.len() as u32);
                for &id in allowed_ids {
                    w.u8(id);
                }
                w.u8(*total_count);
                w.u8(*min_coord_gap);
                w.u8(*tier);
            }
        }
    }

    // 6. SetupSpec
    let s = &spec.setup;
    w.u8(s.shuffle_cluster_kappa);
    w.varu32(s.deal_per_seat as u32);
    w.varu32(s.aux0_cards as u32);
    w.varu32(s.aux1_cards as u32);
    w.varu32(s.source_tail_reserve as u32);

    w.varu32(s.boxes.len() as u32);
    for b in &s.boxes {
        w.u8(b.slot);
        w.u8(u8::from(b.per_seat) | (u8::from(b.ordered) << 1));
        w.varu32(b.sites as u32);
        write_box_vis(&mut w, b.vis_exist);
        write_box_vis(&mut w, b.vis_identity);
        w.varu32(b.edges.len() as u32);
        for &(u, v) in &b.edges {
            w.varu32(u as u32);
            w.varu32(v as u32);
        }
        w.varu32(b.rays.len() as u32);
        for &(u, v, dir) in &b.rays {
            w.varu32(u as u32);
            w.varu32(v as u32);
            w.u8(dir);
        }
    }
    w.varu32(s.init_regs.len() as u32);
    for &(reg, val) in &s.init_regs {
        w.u8(reg);
        w.vars32(val);
    }
    w.varu32(s.init_seat_vars.len() as u32);
    for iv in &s.init_seat_vars {
        write_seat_target(&mut w, iv.target);
        w.u8(iv.reg);
        w.vars32(iv.val);
        write_box_vis(&mut w, iv.vis);
    }
    w.varu32(s.carry_global_vars.len() as u32);
    for &r in &s.carry_global_vars {
        w.u8(r);
    }
    w.varu32(s.carry_seat_vars.len() as u32);
    for &r in &s.carry_seat_vars {
        w.u8(r);
    }
    match s.marker_wild {
        MarkerWildSpec::None => w.u8(0),
        MarkerWildSpec::RevealSourceTopMatchRank {
            cyclic_next,
            min_rank,
            max_rank,
        } => {
            w.u8(1);
            w.bool(cyclic_next);
            w.vars16(min_rank);
            w.vars16(max_rank);
        }
    }
    match s.initial_actor {
        InitialActorPolicy::Random => w.u8(0),
        InitialActorPolicy::FixedSeat(seat) => {
            w.u8(1);
            w.u8(seat);
        }
        InitialActorPolicy::HolderOfCard(cid) => {
            w.u8(2);
            w.u8(cid);
        }
    }
    w.varu32(s.prior_order.len() as u32);
    for &seat in &s.prior_order {
        w.u8(seat);
    }

    // 7. Basic-block CFG (block labels omitted when stripped; all jump targets encoded as 1-byte indices)
    w.u8(spec.blocks.len() as u8);
    if !strip_debug {
        for blk in &spec.blocks {
            w.str(&blk.id);
        }
    }
    for blk in &spec.blocks {
        match &blk.kind {
            BlockKind::GuardJump {
                cond,
                set_pivot_on_true,
                then_block,
                else_block,
            } => {
                w.u8(0);
                write_guard_cond(&mut w, *cond);
                write_opt_seat_ref(&mut w, *set_pivot_on_true);
                w.u8(resolve_target_v2(&label_map, then_block)?);
                w.u8(resolve_target_v2(&label_map, else_block)?);
            }
            BlockKind::KeeperOp { op, next_block } => {
                w.u8(1);
                write_keeper_op(&mut w, *op);
                w.u8(resolve_target_v2(&label_map, next_block)?);
            }
            BlockKind::RandomOp { op, next_block } => {
                w.u8(2);
                write_random_op(&mut w, *op);
                w.u8(resolve_target_v2(&label_map, next_block)?);
            }
            BlockKind::PlayerSelect {
                mode,
                from_box,
                to_box,
                selector,
                vis,
                set_group_reg_from_last,
                set_pivot_to,
                record_to_seat_mask_var,
                next_block,
            } => {
                w.u8(3);
                match *mode {
                    PlayerScheduleMode::Single(sr) => {
                        w.u8(0);
                        write_seat_ref(&mut w, sr);
                    }
                    PlayerScheduleMode::SimultaneousAll => w.u8(1),
                }
                write_box_addr(&mut w, *from_box);
                write_box_addr(&mut w, *to_box);
                write_item_selector(&mut w, *selector);
                write_box_vis(&mut w, *vis);
                w.opt_u8(*set_group_reg_from_last);
                write_opt_seat_ref(&mut w, *set_pivot_to);
                w.opt_u8(*record_to_seat_mask_var);
                w.u8(resolve_target_v2(&label_map, next_block)?);
            }
            BlockKind::CallSub {
                target_block,
                return_block,
                restore_actor,
            } => {
                w.u8(4);
                w.u8(resolve_target_v2(&label_map, target_block)?);
                w.u8(resolve_target_v2(&label_map, return_block)?);
                w.bool(*restore_actor);
            }
            BlockKind::RetSub { fallback_block } => {
                w.u8(5);
                w.u8(resolve_target_v2(&label_map, fallback_block)?);
            }
            BlockKind::PlayerYield {
                schedule,
                domain,
                next_block,
            } => {
                w.u8(6);
                match schedule {
                    YieldSchedule::Single(sr) => {
                        w.u8(0);
                        write_seat_ref(&mut w, *sr);
                    }
                    YieldSchedule::SimultaneousAll => w.u8(1),
                    YieldSchedule::PriorityInterrupt {
                        origin_seat,
                        on_all_pass_block,
                        push_return_block,
                    } => {
                        w.u8(2);
                        write_seat_ref(&mut w, *origin_seat);
                        w.u8(resolve_target_v2(&label_map, on_all_pass_block)?);
                        match push_return_block {
                            None => w.u8(0),
                            Some(pr) => {
                                w.u8(1);
                                w.u8(resolve_target_v2(&label_map, pr)?);
                            }
                        }
                    }
                }
                match domain {
                    YieldDomain::IntRange {
                        min_val,
                        max_val,
                        step_unit,
                        allow_pass,
                        out_var,
                    } => {
                        w.u8(0);
                        write_var_operand(&mut w, *min_val);
                        write_var_operand(&mut w, *max_val);
                        w.vars32(*step_unit);
                        w.bool(*allow_pass);
                        write_var_dest(&mut w, *out_var);
                    }
                    YieldDomain::DiscreteOptions {
                        options,
                        allow_pass,
                        instant_max_if_card_count,
                        out_var,
                        out_tier_var,
                    } => {
                        w.u8(1);
                        w.varu32(options.len() as u32);
                        for opt in options {
                            w.vars32(opt.param);
                            w.u8(opt.tier_tag);
                            w.vars64(opt.min_money);
                            write_opt_var_operand(&mut w, opt.min_var_gt);
                        }
                        w.bool(*allow_pass);
                        match instant_max_if_card_count {
                            None => w.u8(0),
                            Some((cid, cnt)) => {
                                w.u8(1);
                                w.u8(*cid);
                                w.u8(*cnt);
                            }
                        }
                        write_var_dest(&mut w, *out_var);
                        write_opt_var_dest(&mut w, *out_tier_var);
                    }
                    YieldDomain::BoardSite {
                        target_box,
                        site_filter,
                        move_from_box,
                        move_from_site,
                        displace_to_box,
                        allow_pass,
                        out_site_var,
                        vis,
                    } => {
                        w.u8(2);
                        write_box_addr(&mut w, *target_box);
                        write_site_filter(&mut w, *site_filter);
                        write_opt_box_addr(&mut w, *move_from_box);
                        write_site_sel(&mut w, *move_from_site);
                        write_opt_box_addr(&mut w, *displace_to_box);
                        w.bool(*allow_pass);
                        write_var_dest(&mut w, *out_site_var);
                        write_box_vis(&mut w, *vis);
                    }
                    YieldDomain::VpuSubsetCompare {
                        allow_pass,
                        collect_staging_score,
                    } => {
                        w.u8(3);
                        w.u8(u8::from(*allow_pass) | (u8::from(*collect_staging_score) << 1));
                    }
                    YieldDomain::VpuPartitionTurn { allow_quad_claim } => {
                        w.u8(4);
                        w.bool(*allow_quad_claim);
                    }
                    YieldDomain::VpuPartitionClaim {
                        chain_groups_mask,
                        chain_next_seat_only,
                        allow_triplet_claim,
                        allow_quad_claim,
                    } => {
                        w.u8(5);
                        w.u16(*chain_groups_mask);
                        let flags = u8::from(*chain_next_seat_only)
                            | (u8::from(*allow_triplet_claim) << 1)
                            | (u8::from(*allow_quad_claim) << 2);
                        w.u8(flags);
                    }
                    YieldDomain::VpuGroupTrickPlay { dominant_group } => {
                        w.u8(6);
                        w.vars16(*dominant_group);
                    }
                    YieldDomain::BoxItemTarget {
                        from_box,
                        to_box,
                        vis,
                        allow_pass,
                        dynamic_attr_filter,
                        rules,
                        out_card_var,
                        out_target_var,
                        out_subtarget_var,
                    } => {
                        w.u8(7);
                        write_box_addr(&mut w, *from_box);
                        write_box_addr(&mut w, *to_box);
                        write_box_vis(&mut w, *vis);
                        w.bool(*allow_pass);
                        match dynamic_attr_filter {
                            None => w.u8(0),
                            Some((col, vo)) => {
                                w.u8(1);
                                w.u8(*col);
                                write_var_operand(&mut w, *vo);
                            }
                        }
                        w.varu32(rules.len() as u32);
                        for rl in rules {
                            write_item_target_rule(&mut w, rl);
                        }
                        write_var_dest(&mut w, *out_card_var);
                        write_opt_var_dest(&mut w, *out_target_var);
                        write_opt_var_dest(&mut w, *out_subtarget_var);
                    }
                }
                w.u8(resolve_target_v2(&label_map, next_block)?);
            }
        }
    }

    Ok(w.buf)
}

fn decode_rule_spec_v2(payload: &[u8], strip_debug: bool) -> Result<RuleSpec, String> {
    let mut r = BinReader::new(payload);

    let title = if strip_debug { String::new() } else { r.str()? };
    let num_seats = r.u8()?;
    let max_steps_guard_u32 = r.varu32()?;
    if max_steps_guard_u32 > (u16::MAX as u32) {
        return Err("UGBC v2 Error: max_steps_guard overflow".into());
    }
    let max_steps_guard = max_steps_guard_u32 as u16;

    // 2. Cards
    let n_cards = r.vec_len(4, MAX_TYPES)?;
    let mut cards = Vec::with_capacity(n_cards);
    for _ in 0..n_cards {
        let id = r.u8()?;
        let label = if strip_debug { String::new() } else { r.str()? };
        let group = r.vars16()?;
        let rank = r.vars16()?;
        let count = r.u8()?;
        let cflags = r.u8()?;
        let score = if (cflags & (1 << 0)) != 0 {
            r.vars16()?
        } else {
            0
        };
        let attrs = if (cflags & (1 << 1)) != 0 {
            [r.vars16()?, r.vars16()?, r.vars16()?, r.vars16()?]
        } else {
            [0; 4]
        };
        let coords = if (cflags & (1 << 2)) != 0 {
            [r.i8()?, r.i8()?]
        } else {
            [-1, -1]
        };
        let back_group = if (cflags & (1 << 3)) != 0 { r.u8()? } else { 0 };
        cards.push(CardDef {
            id,
            label,
            group,
            rank,
            coords,
            score,
            attrs,
            count,
            back_group,
        });
    }

    // 3. Partition mode & Money
    let partition_mode = match r.u8()? {
        0 => PartitionMode::Independent,
        1 => PartitionMode::AlternatingPairs,
        2 => PartitionMode::DynamicPivotVsRest,
        x => return Err(format!("UGBC v2 Error: invalid PartitionMode tag {}", x)),
    };
    let initial_balance = r.vars64()?;
    let ante = r.vars64()?;
    let mflags = r.u8()?;
    let max_payout = if (mflags & (1 << 3)) != 0 {
        Some(r.vars64()?)
    } else {
        None
    };
    let mult_cap = r.vars32()?;
    let money = MoneyRuleSpec {
        initial_balance,
        ante,
        ante_to_pot: (mflags & 1) != 0,
        allow_negative: (mflags & 2) != 0,
        cap_win_by_own_money: (mflags & 4) != 0,
        max_payout,
        mult_cap,
    };

    // 4. Dynamic card remaps
    let wild_selector = match r.u8()? {
        0 => WildSelector::None,
        1 => {
            let n = r.vec_len(1, MAX_TYPES)?;
            let mut ids = Vec::with_capacity(n);
            for _ in 0..n {
                ids.push(r.u8()?);
            }
            WildSelector::FixedIds(ids)
        }
        2 => WildSelector::MatchGroupAndRankReg {
            group: r.vars16()?,
            reg: r.u8()?,
        },
        3 => WildSelector::MatchRankReg { reg: r.u8()? },
        x => return Err(format!("UGBC v2 Error: invalid WildSelector tag {}", x)),
    };
    let rank_remap = match r.u8()? {
        0 => RankRemap::None,
        1 => RankRemap::MatchRankReg {
            reg: r.u8()?,
            mapped_rank: r.vars16()?,
        },
        x => return Err(format!("UGBC v2 Error: invalid RankRemap tag {}", x)),
    };
    let group_remap = match r.u8()? {
        0 => GroupRemap::None,
        1 => {
            let target_group = r.vars16()?;
            let match_group_reg = r.opt_u8()?;
            let match_rank_reg = r.opt_u8()?;
            let n_fr = r.vec_len(1, MAX_TYPES)?;
            let mut fixed_ranks = Vec::with_capacity(n_fr);
            for _ in 0..n_fr {
                fixed_ranks.push(r.vars16()?);
            }
            GroupRemap::MergeToTarget {
                target_group,
                match_group_reg,
                match_rank_reg,
                fixed_ranks,
                group_rank_boost: r.vars16()?,
                fixed_rank_base: r.vars16()?,
                level_rank_base: r.vars16()?,
            }
        }
        x => return Err(format!("UGBC v2 Error: invalid GroupRemap tag {}", x)),
    };

    // 5. Subset & Partition patterns
    let n_sub = r.vec_len(4, 256)?;
    let mut subset_patterns = Vec::with_capacity(n_sub);
    for _ in 0..n_sub {
        let id = r.u8()?;
        let name = if strip_debug { String::new() } else { r.str()? };
        let macro_bucket = r.u8()?;
        let tier = r.u8()?;
        let kind = match r.u8()? {
            0 => {
                let len_min = r.u8()?;
                let len_max = r.u8()?;
                let tuple_size = r.u8()?;
                let step_delta = r.u8()?;
                let max_rank = r.vars16()?;
                let bflags = r.u8()?;
                let attach = match r.u8()? {
                    0 => AttachmentSpec::None,
                    1 => AttachmentSpec::SinglePerStep,
                    2 => AttachmentSpec::TwoSinglesTotal,
                    3 => AttachmentSpec::PairPerStep,
                    4 => AttachmentSpec::TwoPairsTotal,
                    x => return Err(format!("UGBC v2 Error: invalid AttachmentSpec tag {}", x)),
                };
                SubsetPatternKind::AdjacencyChain {
                    len_min,
                    len_max,
                    tuple_size,
                    step_delta,
                    use_coords: (bflags & 1) != 0,
                    max_rank,
                    same_group: (bflags & 2) != 0,
                    allow_wild: (bflags & 4) != 0,
                    pure_only: (bflags & 8) != 0,
                    attach,
                }
            }
            1 => SubsetPatternKind::UniformTupleScale {
                min_len: r.u8()?,
                max_len: r.u8()?,
                max_rank: r.vars16()?,
                tier_base: r.u8()?,
                tier_step: r.u8()?,
                allow_wild: r.bool()?,
                wild_tier_offset: r.u8()?,
            },
            2 => {
                let n_req = r.vec_len(2, MAX_TYPES)?;
                let mut required = Vec::with_capacity(n_req);
                for _ in 0..n_req {
                    required.push((r.u8()?, r.u8()?));
                }
                SubsetPatternKind::ExactMultiset { required }
            }
            x => return Err(format!("UGBC v2 Error: invalid SubsetPatternKind tag {}", x)),
        };
        subset_patterns.push(SubsetPatternSpec {
            id,
            name,
            macro_bucket,
            tier,
            kind,
        });
    }

    let n_part = r.vec_len(2, 64)?;
    let mut partition_patterns = Vec::with_capacity(n_part);
    for _ in 0..n_part {
        let tag = r.u8()?;
        let name = if strip_debug { String::new() } else { r.str()? };
        let pp = match tag {
            0 => PartitionPatternSpec::ChainTuplePlusPair {
                name,
                chain_groups_mask: r.u16()?,
                allow_triplets: r.bool()?,
                tier: r.u8()?,
            },
            1 => PartitionPatternSpec::UniformPairs {
                name,
                pair_count: r.u8()?,
                allow_quad_as_two: r.bool()?,
                tier: r.u8()?,
            },
            2 => {
                let n_ids = r.vec_len(1, MAX_TYPES)?;
                let mut required_ids = Vec::with_capacity(n_ids);
                for _ in 0..n_ids {
                    required_ids.push(r.u8()?);
                }
                PartitionPatternSpec::CoverSetPlusOneDup {
                    name,
                    required_ids,
                    tier: r.u8()?,
                }
            }
            3 => {
                let n_ids = r.vec_len(1, MAX_TYPES)?;
                let mut allowed_ids = Vec::with_capacity(n_ids);
                for _ in 0..n_ids {
                    allowed_ids.push(r.u8()?);
                }
                PartitionPatternSpec::DisjointDomainCover {
                    name,
                    allowed_ids,
                    total_count: r.u8()?,
                    min_coord_gap: r.u8()?,
                    tier: r.u8()?,
                }
            }
            x => {
                return Err(format!(
                    "UGBC v2 Error: invalid PartitionPatternSpec tag {}",
                    x
                ))
            }
        };
        partition_patterns.push(pp);
    }

    // 6. SetupSpec
    let shuffle_cluster_kappa = r.u8()?;
    let deal_per_seat = u16::try_from(r.varu32()?)
        .map_err(|_| "UGBC v2 Error: deal_per_seat overflow".to_string())?;
    let aux0_cards = u16::try_from(r.varu32()?)
        .map_err(|_| "UGBC v2 Error: aux0_cards overflow".to_string())?;
    let aux1_cards = u16::try_from(r.varu32()?)
        .map_err(|_| "UGBC v2 Error: aux1_cards overflow".to_string())?;
    let source_tail_reserve = u16::try_from(r.varu32()?)
        .map_err(|_| "UGBC v2 Error: source_tail_reserve overflow".to_string())?;

    let n_boxes = r.vec_len(5, MAX_ZONES * 2)?;
    let mut boxes = Vec::with_capacity(n_boxes);
    for _ in 0..n_boxes {
        let slot = r.u8()?;
        let bflags = r.u8()?;
        let sites = u16::try_from(r.varu32()?)
            .map_err(|_| "UGBC v2 Error: box.sites overflow".to_string())?;
        let vis_exist = read_box_vis(&mut r)?;
        let vis_identity = read_box_vis(&mut r)?;
        let n_edges = r.vec_len(2, 4096)?;
        let mut edges = Vec::with_capacity(n_edges);
        for _ in 0..n_edges {
            let u = u16::try_from(r.varu32()?)
                .map_err(|_| "UGBC v2 Error: edge u overflow".to_string())?;
            let v = u16::try_from(r.varu32()?)
                .map_err(|_| "UGBC v2 Error: edge v overflow".to_string())?;
            edges.push((u, v));
        }
        let n_rays = r.vec_len(3, 4096)?;
        let mut rays = Vec::with_capacity(n_rays);
        for _ in 0..n_rays {
            let u = u16::try_from(r.varu32()?)
                .map_err(|_| "UGBC v2 Error: ray u overflow".to_string())?;
            let v = u16::try_from(r.varu32()?)
                .map_err(|_| "UGBC v2 Error: ray v overflow".to_string())?;
            let dir = r.u8()?;
            rays.push((u, v, dir));
        }
        boxes.push(BoxDecl {
            slot,
            per_seat: (bflags & 1) != 0,
            sites,
            ordered: (bflags & 2) != 0,
            vis_exist,
            vis_identity,
            edges,
            rays,
        });
    }

    let n_ir = r.vec_len(2, MAX_REGS * 4)?;
    let mut init_regs = Vec::with_capacity(n_ir);
    for _ in 0..n_ir {
        init_regs.push((r.u8()?, r.vars32()?));
    }
    let n_isv = r.vec_len(4, MAX_SEATS * MAX_SEAT_REGS * 2)?;
    let mut init_seat_vars = Vec::with_capacity(n_isv);
    for _ in 0..n_isv {
        init_seat_vars.push(InitSeatVarSpec {
            target: read_seat_target(&mut r)?,
            reg: r.u8()?,
            val: r.vars32()?,
            vis: read_box_vis(&mut r)?,
        });
    }
    let n_cg = r.vec_len(1, MAX_REGS)?;
    let mut carry_global_vars = Vec::with_capacity(n_cg);
    for _ in 0..n_cg {
        carry_global_vars.push(r.u8()?);
    }
    let n_cs = r.vec_len(1, MAX_SEAT_REGS)?;
    let mut carry_seat_vars = Vec::with_capacity(n_cs);
    for _ in 0..n_cs {
        carry_seat_vars.push(r.u8()?);
    }
    let marker_wild = match r.u8()? {
        0 => MarkerWildSpec::None,
        1 => MarkerWildSpec::RevealSourceTopMatchRank {
            cyclic_next: r.bool()?,
            min_rank: r.vars16()?,
            max_rank: r.vars16()?,
        },
        x => return Err(format!("UGBC v2 Error: invalid MarkerWildSpec tag {}", x)),
    };
    let initial_actor = match r.u8()? {
        0 => InitialActorPolicy::Random,
        1 => InitialActorPolicy::FixedSeat(r.u8()?),
        2 => InitialActorPolicy::HolderOfCard(r.u8()?),
        x => {
            return Err(format!(
                "UGBC v2 Error: invalid InitialActorPolicy tag {}",
                x
            ))
        }
    };
    let n_po = r.vec_len(1, MAX_SEATS)?;
    let mut prior_order = Vec::with_capacity(n_po);
    for _ in 0..n_po {
        prior_order.push(r.u8()?);
    }
    let setup = SetupSpec {
        shuffle_cluster_kappa,
        deal_per_seat,
        aux0_cards,
        aux1_cards,
        source_tail_reserve,
        boxes,
        init_regs,
        init_seat_vars,
        carry_global_vars,
        carry_seat_vars,
        marker_wild,
        initial_actor,
        prior_order,
    };

    // 7. Basic-block CFG
    let n_blocks = r.u8()? as usize;
    if n_blocks == 0 || n_blocks > MAX_BLOCKS {
        return Err(format!("UGBC v2 Error: invalid block count {}", n_blocks));
    }
    let mut block_ids = Vec::with_capacity(n_blocks);
    for i in 0..n_blocks {
        if strip_debug {
            block_ids.push(format!("B{}", i));
        } else {
            block_ids.push(r.str()?);
        }
    }

    let mut blocks = Vec::with_capacity(n_blocks);
    for i in 0..n_blocks {
        let kind = match r.u8()? {
            0 => BlockKind::GuardJump {
                cond: read_guard_cond(&mut r)?,
                set_pivot_on_true: read_opt_seat_ref(&mut r)?,
                then_block: decode_target_v2(&block_ids, r.u8()?)?,
                else_block: decode_target_v2(&block_ids, r.u8()?)?,
            },
            1 => BlockKind::KeeperOp {
                op: read_keeper_op(&mut r)?,
                next_block: decode_target_v2(&block_ids, r.u8()?)?,
            },
            2 => BlockKind::RandomOp {
                op: read_random_op(&mut r)?,
                next_block: decode_target_v2(&block_ids, r.u8()?)?,
            },
            3 => {
                let mode = match r.u8()? {
                    0 => PlayerScheduleMode::Single(read_seat_ref(&mut r)?),
                    1 => PlayerScheduleMode::SimultaneousAll,
                    x => {
                        return Err(format!(
                            "UGBC v2 Error: invalid PlayerScheduleMode tag {}",
                            x
                        ))
                    }
                };
                BlockKind::PlayerSelect {
                    mode,
                    from_box: read_box_addr(&mut r)?,
                    to_box: read_box_addr(&mut r)?,
                    selector: read_item_selector(&mut r)?,
                    vis: read_box_vis(&mut r)?,
                    set_group_reg_from_last: r.opt_u8()?,
                    set_pivot_to: read_opt_seat_ref(&mut r)?,
                    record_to_seat_mask_var: r.opt_u8()?,
                    next_block: decode_target_v2(&block_ids, r.u8()?)?,
                }
            }
            4 => BlockKind::CallSub {
                target_block: decode_target_v2(&block_ids, r.u8()?)?,
                return_block: decode_target_v2(&block_ids, r.u8()?)?,
                restore_actor: r.bool()?,
            },
            5 => BlockKind::RetSub {
                fallback_block: decode_target_v2(&block_ids, r.u8()?)?,
            },
            6 => {
                let schedule = match r.u8()? {
                    0 => YieldSchedule::Single(read_seat_ref(&mut r)?),
                    1 => YieldSchedule::SimultaneousAll,
                    2 => {
                        let origin_seat = read_seat_ref(&mut r)?;
                        let on_all_pass_block = decode_target_v2(&block_ids, r.u8()?)?;
                        let push_return_block = match r.u8()? {
                            0 => None,
                            1 => Some(decode_target_v2(&block_ids, r.u8()?)?),
                            x => {
                                return Err(format!(
                                    "UGBC v2 Error: invalid push_return_block tag {}",
                                    x
                                ))
                            }
                        };
                        YieldSchedule::PriorityInterrupt {
                            origin_seat,
                            on_all_pass_block,
                            push_return_block,
                        }
                    }
                    x => return Err(format!("UGBC v2 Error: invalid YieldSchedule tag {}", x)),
                };
                let domain = match r.u8()? {
                    0 => YieldDomain::IntRange {
                        min_val: read_var_operand(&mut r)?,
                        max_val: read_var_operand(&mut r)?,
                        step_unit: r.vars32()?,
                        allow_pass: r.bool()?,
                        out_var: read_var_dest(&mut r)?,
                    },
                    1 => {
                        let n_opts = r.vec_len(4, 255)?;
                        let mut options = Vec::with_capacity(n_opts);
                        for _ in 0..n_opts {
                            options.push(DiscreteOptionSpec {
                                param: r.vars32()?,
                                tier_tag: r.u8()?,
                                min_money: r.vars64()?,
                                min_var_gt: read_opt_var_operand(&mut r)?,
                            });
                        }
                        let allow_pass = r.bool()?;
                        let instant_max_if_card_count = match r.u8()? {
                            0 => None,
                            1 => Some((r.u8()?, r.u8()?)),
                            x => {
                                return Err(format!(
                                    "UGBC v2 Error: invalid instant_max tag {}",
                                    x
                                ))
                            }
                        };
                        YieldDomain::DiscreteOptions {
                            options,
                            allow_pass,
                            instant_max_if_card_count,
                            out_var: read_var_dest(&mut r)?,
                            out_tier_var: read_opt_var_dest(&mut r)?,
                        }
                    }
                    2 => YieldDomain::BoardSite {
                        target_box: read_box_addr(&mut r)?,
                        site_filter: read_site_filter(&mut r)?,
                        move_from_box: read_opt_box_addr(&mut r)?,
                        move_from_site: read_site_sel(&mut r)?,
                        displace_to_box: read_opt_box_addr(&mut r)?,
                        allow_pass: r.bool()?,
                        out_site_var: read_var_dest(&mut r)?,
                        vis: read_box_vis(&mut r)?,
                    },
                    3 => {
                        let flags = r.u8()?;
                        YieldDomain::VpuSubsetCompare {
                            allow_pass: (flags & 1) != 0,
                            collect_staging_score: (flags & 2) != 0,
                        }
                    }
                    4 => YieldDomain::VpuPartitionTurn {
                        allow_quad_claim: r.bool()?,
                    },
                    5 => {
                        let chain_groups_mask = r.u16()?;
                        let flags = r.u8()?;
                        YieldDomain::VpuPartitionClaim {
                            chain_groups_mask,
                            chain_next_seat_only: (flags & 1) != 0,
                            allow_triplet_claim: (flags & 2) != 0,
                            allow_quad_claim: (flags & 4) != 0,
                        }
                    }
                    6 => YieldDomain::VpuGroupTrickPlay {
                        dominant_group: r.vars16()?,
                    },
                    7 => {
                        let from_box = read_box_addr(&mut r)?;
                        let to_box = read_box_addr(&mut r)?;
                        let vis = read_box_vis(&mut r)?;
                        let allow_pass = r.bool()?;
                        let dynamic_attr_filter = match r.u8()? {
                            0 => None,
                            1 => Some((r.u8()?, read_var_operand(&mut r)?)),
                            x => {
                                return Err(format!(
                                    "UGBC v2 Error: invalid dynamic_attr_filter tag {}",
                                    x
                                ))
                            }
                        };
                        let n_rules = r.vec_len(2, 64)?;
                        let mut rules = Vec::with_capacity(n_rules);
                        for _ in 0..n_rules {
                            rules.push(read_item_target_rule(&mut r)?);
                        }
                        YieldDomain::BoxItemTarget {
                            from_box,
                            to_box,
                            vis,
                            allow_pass,
                            dynamic_attr_filter,
                            rules,
                            out_card_var: read_var_dest(&mut r)?,
                            out_target_var: read_opt_var_dest(&mut r)?,
                            out_subtarget_var: read_opt_var_dest(&mut r)?,
                        }
                    }
                    x => return Err(format!("UGBC v2 Error: invalid YieldDomain tag {}", x)),
                };
                BlockKind::PlayerYield {
                    schedule,
                    domain,
                    next_block: decode_target_v2(&block_ids, r.u8()?)?,
                }
            }
            x => return Err(format!("UGBC v2 Error: invalid BlockKind tag {}", x)),
        };
        blocks.push(BlockSpec {
            id: block_ids[i].clone(),
            kind,
        });
    }

    if r.pos != payload.len() {
        return Err(format!(
            "UGBC v2 Error: trailing payload bytes ({} unread of {})",
            payload.len() - r.pos,
            payload.len()
        ));
    }

    Ok(RuleSpec {
        title,
        num_seats,
        max_steps_guard,
        cards,
        partition_mode,
        money,
        wild_selector,
        rank_remap,
        group_remap,
        subset_patterns,
        partition_patterns,
        setup,
        blocks,
    })
}

fn write_vm_action(w: &mut BinWriter, a: &VmAction) {
    w.u8(a.op as u8);
    w.u8(a.actor);
    w.i8(a.target_seat);
    w.u8(a.macro_bucket);
    w.u8(a.declared_tier);
    w.i16(a.declared_key);
    w.i16(a.param);
    w.u32(a.declared_shape);
    w.u8(a.num_pairs);
    w.u8(a.total_cards);
    for &(t, c) in &a.pairs[..(a.num_pairs as usize).min(14)] {
        w.u8(t);
        w.u8(c);
    }
}

fn read_vm_action(r: &mut BinReader<'_>) -> Result<VmAction, String> {
    let op = match r.u8()? {
        0 => ActionOp::Pass,
        1 => ActionOp::SelectOption,
        2 => ActionOp::TransferCards,
        3 => ActionOp::EmitSubset,
        4 => ActionOp::ExposeTuple,
        5 => ActionOp::DeclarePartition,
        x => return Err(format!("UGST invalid ActionOp {}", x)),
    };
    let actor = r.u8()?;
    let target_seat = r.i8()?;
    let macro_bucket = r.u8()?;
    let declared_tier = r.u8()?;
    let declared_key = r.i16()?;
    let param = r.i16()?;
    let declared_shape = r.u32()?;
    let num_pairs = r.u8()?.min(14);
    let total_cards = r.u8()?;
    let mut pairs = [(0u8, 0u8); 14];
    for slot in &mut pairs[..(num_pairs as usize)] {
        *slot = (r.u8()?, r.u8()?);
    }
    Ok(VmAction {
        op,
        actor,
        target_seat,
        macro_bucket,
        declared_tier,
        declared_key,
        param,
        declared_shape,
        num_pairs,
        total_cards,
        pairs,
    })
}

/// Compact deterministic binary snapshot of `VmState` (`~500B - 4KB`, scaling only with `num_cards` & `num_types`).
pub fn encode_state_bytes(rule: &CompiledRule, st: &VmState) -> Vec<u8> {
    let nc = (st.num_cards as usize).min(MAX_CARDS);
    let nt = rule.num_types.min(MAX_TYPES);
    let ns = (st.num_seats as usize).min(MAX_SEATS);
    let mut w = BinWriter::with_capacity(512 + nc * 24);

    w.u16(st.num_cards);
    w.u16(st.source_cursor);
    w.u16(st.source_end);
    w.u8(st.num_seats);
    w.u16(st.active_mask);
    w.u16(st.finished_mask);
    w.u16(st.eliminated_mask);
    w.u8(st.finish_count);
    for s in 0..ns {
        w.u8(st.finish_order[s]);
        w.u8(st.partition_group[s]);
        w.u16(st.partition_known_mask[s]);
        w.u16(st.emit_counts[s]);
        w.i32(st.captured_scores[s]);
        w.u128(st.seat_masks[s]);
    }
    w.u8(st.pivot_seat);
    w.i32(st.staging_score_acc);

    for i in 0..nc {
        let inst = &st.instances[i];
        w.u8(inst.type_id);
        w.u8(inst.zone_id);
        w.u8(inst.back_group);
        w.u8(inst.order_idx);
        w.u16(inst.known_mask);
        w.u16(inst.site_id);
        w.u128(st.inst_feasible[i]);
    }
    for t in 0..nt {
        w.i16(st.eff_rank[t]);
        w.i16(st.eff_group[t]);
    }
    w.u128(st.wild_mask);
    w.u128(st.locked_mask);
    w.u128(st.reveal_emit_mask);
    w.i16(st.marker_type_id);

    for ms in &st.mem_slots {
        w.bool(ms.occupied);
        if ms.occupied {
            w.u8(ms.owner_seat);
            w.u8(ms.tier);
            w.i16(ms.primary_key);
            w.u32(ms.shape_sig);
            w.i16(ms.lead_group);
            w.u8(ms.card_count);
            w.u8(ms.single_type_id);
        }
    }

    // MoneyLedger
    w.u8(st.money.num_seats);
    w.i64(st.money.pot);
    w.i64(st.money.rake_collected);
    w.i32(st.money.global_mult);
    for s in 0..ns {
        w.i64(st.money.balance[s]);
        w.i64(st.money.entry_cap[s]);
        w.i64(st.money.net_delta[s]);
        w.i32(st.money.seat_mult[s]);
    }

    for r in 0..MAX_REGS {
        w.i32(st.regs[r]);
        w.u16(st.reg_vis[r]);
    }
    for s in 0..ns {
        for r in 0..MAX_SEAT_REGS {
            w.i32(st.seat_regs[s][r]);
            w.u16(st.seat_reg_vis[s][r]);
        }
    }
    for z in 0..MAX_ZONES {
        w.u16(st.box_vis_identity[z]);
    }

    w.u8(st.block_pc);
    w.u8(st.pending_mode as u8);
    w.u8(st.current_seat);
    w.i8(st.step_dir);
    w.u8(st.consecutive_passes);
    w.bool(st.ring_probe_tried);
    w.u8(st.redeal_count);
    w.u8(st.last_action_op as u8);
    w.u8(st.last_action_actor);
    w.u8(st.last_action_tier);
    w.i16(st.last_action_param);

    w.u16(st.barrier_pending_mask);
    w.u8(st.interrupt_source_seat);
    w.u8(st.interrupt_card_type);
    w.u16(st.interrupt_pending_mask);
    w.u8(st.interrupt_best_prio);
    write_vm_action(&mut w, &st.interrupt_best_action);

    w.u8(st.trick_plays_taken);
    w.u8(st.trick_leader);
    w.i16(st.trick_lead_group);
    w.u8(st.trick_tuple_size);
    w.u8(st.trick_chain_len);
    w.u8(st.trick_card_count);
    w.u8(st.trick_best_seat);
    w.bool(st.trick_best_is_dom);
    w.i16(st.trick_best_key);

    w.u8(st.frame_depth);
    for d in 0..(st.frame_depth as usize).min(MAX_CALL_FRAMES) {
        let f = &st.frame_stack[d];
        w.u8(f.return_pc);
        w.u8(f.saved_actor);
        w.bool(f.restore_actor);
    }
    w.u16(st.step_count);
    w.i8(st.winning_group);
    w.u64(st.rng_state);

    let payload = w.buf;
    let mut header_pre = [0u8; 16];
    header_pre[0..4].copy_from_slice(&UGST_MAGIC);
    header_pre[4..6].copy_from_slice(&UGST_VERSION.to_le_bytes());
    header_pre[6..8].copy_from_slice(&(nt as u16).to_le_bytes());
    header_pre[8..12].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    header_pre[12..14].copy_from_slice(&st.num_cards.to_le_bytes());
    header_pre[14] = st.num_seats;
    header_pre[15] = st.block_pc;

    let mut hash_in = Vec::with_capacity(16 + payload.len());
    hash_in.extend_from_slice(&header_pre);
    hash_in.extend_from_slice(&payload);
    let checksum = hash_bytes64(&hash_in);

    let mut out = Vec::with_capacity(UGST_HEADER_LEN + payload.len());
    out.extend_from_slice(&header_pre);
    out.extend_from_slice(&checksum.to_le_bytes());
    out.extend_from_slice(&payload);
    out
}

/// Restores and conservation-verifies a `VmState` from its compact `UGST` binary snapshot.
pub fn decode_state_bytes(rule: &CompiledRule, bytes: &[u8]) -> Result<VmState, String> {
    if bytes.len() < UGST_HEADER_LEN || bytes[0..4] != UGST_MAGIC {
        return Err("UGST Error: invalid magic or truncated header".into());
    }
    let ver = u16::from_le_bytes([bytes[4], bytes[5]]);
    if ver != UGST_VERSION {
        return Err(format!("UGST Error: unsupported version {}", ver));
    }
    let payload_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if bytes.len() != UGST_HEADER_LEN + payload_len {
        return Err("UGST Error: payload size mismatch".into());
    }
    let expected_sum = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]);
    let payload = &bytes[UGST_HEADER_LEN..];
    let mut hash_in = Vec::with_capacity(16 + payload_len);
    hash_in.extend_from_slice(&bytes[0..16]);
    hash_in.extend_from_slice(payload);
    if hash_bytes64(&hash_in) != expected_sum {
        return Err("UGST Error: state snapshot checksum mismatch".into());
    }

    let mut r = BinReader::new(payload);
    let mut st = VmState::zeroed();
    st.num_cards = r.u16()?;
    st.source_cursor = r.u16()?;
    st.source_end = r.u16()?;
    st.num_seats = r.u8()?;
    if st.num_seats != rule.spec.num_seats || st.num_cards != rule.total_cards {
        return Err("UGST Error: snapshot seat/card count incompatible with rule".into());
    }
    let nc = st.num_cards as usize;
    let nt = rule.num_types.min(MAX_TYPES);
    let ns = st.num_seats as usize;

    st.active_mask = r.u16()?;
    st.finished_mask = r.u16()?;
    st.eliminated_mask = r.u16()?;
    st.finish_count = r.u8()?;
    for s in 0..ns {
        st.finish_order[s] = r.u8()?;
        st.partition_group[s] = r.u8()?;
        st.partition_known_mask[s] = r.u16()?;
        st.emit_counts[s] = r.u16()?;
        st.captured_scores[s] = r.i32()?;
        st.seat_masks[s] = r.u128()?;
    }
    st.pivot_seat = r.u8()?;
    st.staging_score_acc = r.i32()?;

    for i in 0..nc {
        let type_id = r.u8()?;
        let zone_id = r.u8()?;
        if (type_id as usize) >= nt || (zone_id as usize) >= MAX_ZONES {
            return Err("UGST Error: card instance type/zone out of bounds".into());
        }
        let back_group = r.u8()?;
        let order_idx = r.u8()?;
        let known_mask = r.u16()?;
        let site_id = r.u16()?;
        st.instances[i] = CardInst {
            type_id,
            zone_id,
            back_group,
            order_idx,
            known_mask,
            site_id,
        };
        st.inst_feasible[i] = r.u128()?;
        crate::machine::add_histogram(&mut st, zone_id, type_id, 1);
    }
    for t in 0..nt {
        st.eff_rank[t] = r.i16()?;
        st.eff_group[t] = r.i16()?;
    }
    st.wild_mask = r.u128()?;
    st.locked_mask = r.u128()?;
    st.reveal_emit_mask = r.u128()?;
    st.marker_type_id = r.i16()?;

    for slot in 0..MAX_MEM_SLOTS {
        let occ = r.bool()?;
        if occ {
            st.mem_slots[slot] = MemPlaySlot {
                occupied: true,
                owner_seat: r.u8()?,
                tier: r.u8()?,
                primary_key: r.i16()?,
                shape_sig: r.u32()?,
                lead_group: r.i16()?,
                card_count: r.u8()?,
                single_type_id: r.u8()?,
            };
        }
    }

    st.money.num_seats = r.u8()?;
    st.money.pot = r.i64()?;
    st.money.rake_collected = r.i64()?;
    st.money.global_mult = r.i32()?;
    for s in 0..ns {
        st.money.balance[s] = r.i64()?;
        st.money.entry_cap[s] = r.i64()?;
        st.money.net_delta[s] = r.i64()?;
        st.money.seat_mult[s] = r.i32()?;
    }

    for reg in 0..MAX_REGS {
        st.regs[reg] = r.i32()?;
        st.reg_vis[reg] = r.u16()?;
    }
    for s in 0..ns {
        for reg in 0..MAX_SEAT_REGS {
            st.seat_regs[s][reg] = r.i32()?;
            st.seat_reg_vis[s][reg] = r.u16()?;
        }
    }
    for z in 0..MAX_ZONES {
        st.box_vis_identity[z] = r.u16()?;
    }

    st.block_pc = r.u8()?;
    st.pending_mode = match r.u8()? {
        0 => PendingMode::Sequential,
        1 => PendingMode::SimultaneousBarrier,
        2 => PendingMode::PriorityInterrupt,
        3 => PendingMode::Terminal,
        x => return Err(format!("UGST Error: invalid PendingMode {}", x)),
    };
    st.current_seat = r.u8()?;
    st.step_dir = r.i8()?;
    st.consecutive_passes = r.u8()?;
    st.ring_probe_tried = r.bool()?;
    st.redeal_count = r.u8()?;
    st.last_action_op = match r.u8()? {
        0 => ActionOp::Pass,
        1 => ActionOp::SelectOption,
        2 => ActionOp::TransferCards,
        3 => ActionOp::EmitSubset,
        4 => ActionOp::ExposeTuple,
        5 => ActionOp::DeclarePartition,
        x => return Err(format!("UGST Error: invalid last ActionOp {}", x)),
    };
    st.last_action_actor = r.u8()?;
    st.last_action_tier = r.u8()?;
    st.last_action_param = r.i16()?;

    st.barrier_pending_mask = r.u16()?;
    st.interrupt_source_seat = r.u8()?;
    st.interrupt_card_type = r.u8()?;
    st.interrupt_pending_mask = r.u16()?;
    st.interrupt_best_prio = r.u8()?;
    st.interrupt_best_action = read_vm_action(&mut r)?;

    st.trick_plays_taken = r.u8()?;
    st.trick_leader = r.u8()?;
    st.trick_lead_group = r.i16()?;
    st.trick_tuple_size = r.u8()?;
    st.trick_chain_len = r.u8()?;
    st.trick_card_count = r.u8()?;
    st.trick_best_seat = r.u8()?;
    st.trick_best_is_dom = r.bool()?;
    st.trick_best_key = r.i16()?;

    st.frame_depth = r.u8()?.min(MAX_CALL_FRAMES as u8);
    for d in 0..(st.frame_depth as usize) {
        st.frame_stack[d] = CallFrame {
            return_pc: r.u8()?,
            saved_actor: r.u8()?,
            restore_actor: r.bool()?,
            pad: 0,
        };
    }
    st.step_count = r.u16()?;
    st.winning_group = r.i8()?;
    st.rng_state = r.u64()?;

    if !st.verify_conservation(&rule.expected_type_counts) {
        return Err("UGST Error: restored state violates particle conservation law".into());
    }
    Ok(st)
}

/// Cross-backend & formal invariant differential auditor:
/// 1. Compiles rule -> stripped `.ugbc` -> reloads via zero-JS `decode_ugbc_bytes` and verifies bit-exact execution parity.
/// 2. Forces Scalar vs SIMD bitmask kernels across `episodes` episodes and checks step-by-step action & `InfoSetKey` equivalence.
/// 3. Checkpoints mid-episode `UGST` binary snapshots, restores them, and verifies bit-exact terminal trajectory reproduction.
/// 4. Audits particle conservation & zero-sum ledger accounting on every single step and terminal state.
pub fn run_differential_audit(
    rule_key: &str,
    rule: &CompiledRule,
    episodes: u32,
    base_seed: u64,
) -> Result<DifferentialAuditReport, String> {
    let ugbc_bytes = encode_ugbc_bytes(rule, true)?;
    let ugbc_rule = decode_ugbc_bytes(&ugbc_bytes)?;
    if ugbc_rule.canonical_ir_tokens != rule.canonical_ir_tokens {
        return Err(format!(
            "[{}] canonical_ir_tokens diverged after stripped .ugbc round-trip",
            rule_key
        ));
    }

    let mut total_cpu_steps = 0u64;
    let mut ugst_bytes_len = 0usize;
    let mut acts_a = Vec::with_capacity(128);
    let mut acts_b = Vec::with_capacity(128);
    let mut acts_snap = Vec::with_capacity(128);

    for ep in 0..episodes {
        let seed = base_seed.wrapping_add((ep as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut st_orig = new_episode(rule, seed);
        let mut st_ugbc = new_episode(&ugbc_rule, seed);
        let mut rng_a = FastRng::from_seed(seed ^ 0xA5A5_5A5A_F0F0_0F0F);

        // Verify SIMD vs Scalar bitmask equivalence on current zone counts
        for s in 0..(st_orig.num_seats as usize) {
            let hz = crate::state::zone_seat_private(s as u8) as usize;
            for thr in 1..=4u8 {
                let m_simd = crate::simd_ops::mask_counts_ge(&st_orig.zone_counts[hz], thr);
                let m_scal = crate::simd_ops::mask_counts_ge_scalar(&st_orig.zone_counts[hz], thr);
                if m_simd != m_scal {
                    return Err(format!("[{}] SIMD vs Scalar mask mismatch", rule_key));
                }
            }
        }

        let mut checkpoint: Option<(Vec<u8>, [u64; 4])> = None;
        while !st_orig.is_terminal() && st_orig.step_count < rule.spec.max_steps_guard {
            if st_orig.step_count == 3 && checkpoint.is_none() {
                let snap_b = encode_state_bytes(rule, &st_orig);
                ugst_bytes_len = snap_b.len();
                checkpoint = Some((snap_b, rng_a.state_words()));
            }

            let ik_a = compute_infoset_key(rule, &st_orig, st_orig.current_seat);
            let ik_b = compute_infoset_key(&ugbc_rule, &st_ugbc, st_ugbc.current_seat);
            if ik_a != ik_b {
                return Err(format!(
                    "[{}] InfoSetKey mismatch between AST-compiled and .ugbc-loaded rule at step {}",
                    rule_key, st_orig.step_count
                ));
            }

            legal_actions(rule, &st_orig, &mut acts_a);
            legal_actions(&ugbc_rule, &st_ugbc, &mut acts_b);
            if acts_a.len() != acts_b.len() {
                return Err(format!(
                    "[{}] legal_actions count mismatch ({} vs {})",
                    rule_key,
                    acts_a.len(),
                    acts_b.len()
                ));
            }
            for (aa, bb) in acts_a.iter().zip(acts_b.iter()) {
                if action_signature(aa) != action_signature(bb) {
                    return Err(format!("[{}] action_signature mismatch", rule_key));
                }
            }
            if acts_a.is_empty() {
                break;
            }
            let pick = rng_a.next_bounded(acts_a.len());
            let chosen_a = acts_a[pick];
            let chosen_b = acts_b[pick];
            let _ = step_fast(rule, &mut st_orig, chosen_a, None);
            let _ = step_fast(&ugbc_rule, &mut st_ugbc, chosen_b, None);
            total_cpu_steps += 1;

            if !st_orig.verify_conservation(&rule.expected_type_counts) {
                return Err(format!("[{}] particle conservation violated", rule_key));
            }
            if !st_orig.money.verify_accounting_conservation(rule.spec.money.allow_negative) {
                return Err(format!("[{}] zero-sum ledger conservation violated", rule_key));
            }
        }

        if st_orig.money.net_delta != st_ugbc.money.net_delta
            || st_orig.winning_group != st_ugbc.winning_group
            || st_orig.step_count != st_ugbc.step_count
        {
            return Err(format!(
                "[{}] terminal state diverged between original and .ugbc rule",
                rule_key
            ));
        }

        // Verify mid-episode UGST binary snapshot deterministic replay!
        if let Some((snap_bytes, saved_rng_words)) = checkpoint {
            let mut st_restored = decode_state_bytes(rule, &snap_bytes)?;
            let mut rng_replay = FastRng::from_state_words(saved_rng_words);
            while !st_restored.is_terminal() && st_restored.step_count < rule.spec.max_steps_guard {
                legal_actions(rule, &st_restored, &mut acts_snap);
                if acts_snap.is_empty() {
                    break;
                }
                let pick = rng_replay.next_bounded(acts_snap.len());
                let act = acts_snap[pick];
                let _ = step_fast(rule, &mut st_restored, act, None);
            }
            if st_restored.money.net_delta != st_orig.money.net_delta
                || st_restored.winning_group != st_orig.winning_group
                || st_restored.step_count != st_orig.step_count
                || st_restored.rng_state != st_orig.rng_state
            {
                return Err(format!(
                    "[{}] UGST binary snapshot replay diverged from original episode",
                    rule_key
                ));
            }
        }
    }

    Ok(DifferentialAuditReport {
        rule_key: rule_key.to_string(),
        episodes,
        total_cpu_steps,
        ugbc_bytes_len: ugbc_bytes.len(),
        ugst_bytes_len,
        scalar_vs_simd_exact: true,
        ugbc_roundtrip_exact: true,
        ugst_snapshot_exact: true,
        conservation_all_ok: true,
        zero_sum_all_ok: true,
    })
}

/// Dynamic + static Rule Fuzzer safety admission gate (`verify_fuzzer_rule_admission`):
/// 1. Runs full `verify_bytecode_static` (`GuardJump` DAG, `CallSub` recursion & `<= 8` stack proof,
///    register/box/graph bounds, and `MoneyRuleSpec` solvency/overflow checks);
/// 2. Executes `probe_episodes` (e.g. `8`) micro-sandbox rollouts under deterministic seeds, rejecting:
///    - Combinatorial action-branching explosion (`legal_actions.len() > max_actions_cap`, e.g. `> 4096`),
///    - Deadlocked non-terminal states with `0` legal actions,
///    - Runtime non-yielding infinite-loop traps (`st.block_pc == BLOCK_TRAP_NON_YIELDING`),
///    - Any step or terminal violation of multiset particle conservation or `MoneyLedger` zero-sum solvency.
pub fn verify_fuzzer_rule_admission(
    rule: &CompiledRule,
    probe_episodes: u32,
    max_actions_cap: usize,
) -> Result<(), String> {
    if probe_episodes == 0 {
        return Err("Fuzzer admission rejected: probe_episodes must be >= 1".into());
    }
    if max_actions_cap == 0 {
        return Err("Fuzzer admission rejected: max_actions_cap must be >= 1".into());
    }
    verify_bytecode_static(rule)?;

    let mut acts = Vec::with_capacity(max_actions_cap.min(512));
    for ep in 0..probe_episodes {
        let seed = 0xF022_5AFE_2026_1231u64
            .wrapping_add((ep as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut st = new_episode(rule, seed);
        if st.block_pc == BLOCK_TRAP_NON_YIELDING {
            return Err(format!(
                "Fuzzer admission rejected (ep {}): non-yielding infinite loop trapped during setup",
                ep
            ));
        }
        if !st.verify_conservation(&rule.expected_type_counts) {
            return Err(format!(
                "Fuzzer admission rejected (ep {}): initial state violated card conservation",
                ep
            ));
        }
        if !st.money.verify_accounting_conservation(rule.spec.money.allow_negative) {
            return Err(format!(
                "Fuzzer admission rejected (ep {}): initial state violated zero-sum money ledger",
                ep
            ));
        }

        let mut rng = FastRng::from_seed(seed ^ 0xA5A5_5A5A_F0F0_0F0F);
        while !st.is_terminal() {
            if st.step_count >= rule.spec.max_steps_guard {
                break;
            }
            legal_actions(rule, &st, &mut acts);
            if acts.len() > max_actions_cap {
                return Err(format!(
                    "Fuzzer admission rejected (ep {}, step {}, PC {}): legal_actions count {} > max_actions_cap {}",
                    ep,
                    st.step_count,
                    st.block_pc,
                    acts.len(),
                    max_actions_cap
                ));
            }
            if acts.is_empty() {
                return Err(format!(
                    "Fuzzer admission rejected (ep {}, step {}, PC {}): non-terminal deadlock with 0 legal actions",
                    ep, st.step_count, st.block_pc
                ));
            }
            let chosen = acts[rng.next_bounded(acts.len())];
            let _ = step_fast(rule, &mut st, chosen, None);
            if st.block_pc == BLOCK_TRAP_NON_YIELDING {
                return Err(format!(
                    "Fuzzer admission rejected (ep {}, step {}): non-yielding infinite loop trapped in step_fast",
                    ep, st.step_count
                ));
            }
            if !st.verify_conservation(&rule.expected_type_counts) {
                return Err(format!(
                    "Fuzzer admission rejected (ep {}, step {}): card conservation violated",
                    ep, st.step_count
                ));
            }
            if !st.money.verify_accounting_conservation(rule.spec.money.allow_negative) {
                return Err(format!(
                    "Fuzzer admission rejected (ep {}, step {}): MoneyLedger zero-sum/solvency violated",
                    ep, st.step_count
                ));
            }
        }
    }
    Ok(())
}
