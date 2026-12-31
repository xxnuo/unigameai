//! Self-Contained `.ugbc` Binary Bytecode Container, Static Bytecode Verifier,
//! Binary `UGST` State Snapshot Codec, and Cross-Backend Differential Verification Engine.
//!
//! Operates with **ZERO JavaScript / Oxc dependencies** (`--no-default-features` compatible).

use serde::{Deserialize, Serialize};

use crate::compiler::{
    CompiledBlockKind, CompiledRule, CompiledSchedule, CompiledYieldDomain, BLOCK_HALT,
    BLOCK_TRAP_NON_YIELDING,
};
use crate::ir::{
    BlockKind, BoxAddr, GuardCond, KeeperMicroOp, RandomMicroOp, RuleSpec, SeatRef, SiteFilter,
    VarDest, VarOperand, MAX_BLOCKS, MAX_CARDS, MAX_MEM_SLOTS, MAX_REGS, MAX_SEATS, MAX_TYPES,
    MAX_ZONES,
};
use crate::machine::{legal_actions, new_episode, step_fast};
use crate::simd_ops::FastRng;
use crate::snapshot::{action_signature, compute_infoset_key};
use crate::state::{
    zone_global_box, ActionOp, CallFrame, CardInst, MemPlaySlot, PendingMode, VmAction, VmState,
    MAX_CALL_FRAMES, MAX_SEAT_REGS,
};

pub const UGBC_MAGIC: [u8; 4] = *b"UGBC";
pub const UGBC_VERSION: u16 = 1;
pub const UGBC_FLAG_STRIPPED: u16 = 1 << 0;
pub const UGBC_FLAG_VERIFIED: u16 = 1 << 1;
pub const UGBC_HEADER_LEN: usize = 24;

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
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for chunk in bytes.chunks(8) {
        let mut word = 0u64;
        for (i, &b) in chunk.iter().enumerate() {
            word |= (b as u64) << (i * 8);
        }
        h = (h ^ word).wrapping_mul(0x0000_0100_0000_01b3);
        h ^= h >> 31;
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

/// Encodes a verified `CompiledRule` into a self-contained `.ugbc` binary bytecode container.
pub fn encode_ugbc_bytes(rule: &CompiledRule, strip_debug: bool) -> Result<Vec<u8>, String> {
    let _ver = verify_bytecode_static(rule)?;
    let target_spec = if strip_debug {
        strip_spec_debug_strings(&rule.spec)
    } else {
        rule.spec.clone()
    };
    let payload = serde_json::to_vec(&target_spec).map_err(|e| format!("UGBC encode: {}", e))?;
    if payload.len() > (u32::MAX as usize) {
        return Err("UGBC payload exceeds u32 ceiling".into());
    }
    let flags = UGBC_FLAG_VERIFIED | if strip_debug { UGBC_FLAG_STRIPPED } else { 0 };
    let mut header_pre = [0u8; 16];
    header_pre[0..4].copy_from_slice(&UGBC_MAGIC);
    header_pre[4..6].copy_from_slice(&UGBC_VERSION.to_le_bytes());
    header_pre[6..8].copy_from_slice(&flags.to_le_bytes());
    header_pre[8..12].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    header_pre[12..14].copy_from_slice(&(rule.bytecode.len() as u16).to_le_bytes());
    header_pre[14] = rule.num_types as u8;
    header_pre[15] = rule.spec.num_seats;

    let mut hash_in = Vec::with_capacity(16 + payload.len());
    hash_in.extend_from_slice(&header_pre);
    hash_in.extend_from_slice(&payload);
    let checksum = hash_bytes64(&hash_in);

    let mut out = Vec::with_capacity(UGBC_HEADER_LEN + payload.len());
    out.extend_from_slice(&header_pre);
    out.extend_from_slice(&checksum.to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Decodes and statically verifies a `.ugbc` binary bytecode container without any JS/TS engine.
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
    if ver != UGBC_VERSION {
        return Err(format!(
            "UGBC Error: unsupported bytecode version {} (expected {})",
            ver, UGBC_VERSION
        ));
    }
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
    let mut hash_in = Vec::with_capacity(16 + payload_len);
    hash_in.extend_from_slice(&bytes[0..16]);
    hash_in.extend_from_slice(payload);
    let actual_sum = hash_bytes64(&hash_in);
    if actual_sum != expected_sum {
        return Err(format!(
            "UGBC Error: integrity checksum mismatch (expected 0x{:016x}, got 0x{:016x})",
            expected_sum, actual_sum
        ));
    }

    let hdr_blocks = u16::from_le_bytes([bytes[12], bytes[13]]) as usize;
    let hdr_types = bytes[14] as usize;
    let hdr_seats = bytes[15];

    let spec: RuleSpec =
        serde_json::from_slice(payload).map_err(|e| format!("UGBC decode error: {}", e))?;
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
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.data.len() {
            return Err("UGST binary snapshot unexpectedly truncated".into());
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
