//! `unigame-vm` v0.9 Pure RISC/VPU Instruction Execution Core:
//! 1. 4-Frame Call/Interrupt Stack (`FrameStack[0..4]`: `CallSub` / `RetSub`)
//! 2. Register `ALU`, Permissioned Partitions, `Money` Scaling & Bilateral `SettleMatrix`
//! 3. Physical Container `site_id` Indexed, Ordered (`Top` / `Bottom`) & Graph-Edge (`edges`) Addressing
//! 4. Multi-Domain & VPU Vector `PlayerYield` (`IntRange`, `DiscreteOptions`, `BoardSite`, `Vpu*`)

use crate::compiler::{CompiledBoardSiteSpec, CompiledBoxTargetSpec, CompiledCardRom, CompiledRule, CompiledSchedule, CompiledYieldDomain, BLOCK_HALT};
use crate::ir::*;
use crate::machine::{
    count_unfinished_seats_public, enter_block_public, expose_zone_to_mask_public,
    find_partner_or_next_unfinished_public, move_cards_by_type_public, move_inst_direct_public,
    next_unfinished_seat_public, refresh_dynamic_attrs, resolve_seat_ref_iter_public,
    resolve_seat_ref_public,
};
use crate::machine_automaton::{resolve_box_addr, resolve_seat_targets, resolve_vis_mask};
use crate::pattern::{
    best_partition_tier, generate_subset_actions, is_ready_for_partition, matches_any_partition,
};
use crate::state::*;

#[inline(always)]
pub fn read_card_rom_col(c: &CompiledCardRom, col: u8) -> i32 {
    match col {
        0..=3 => c.attrs[col as usize] as i32,
        4 => c.group as i32,
        5 => c.rank as i32,
        6 => c.score as i32,
        _ => 0,
    }
}

#[inline(always)]
pub fn read_card_col(c: &CardDef, col: u8) -> i32 {
    match col {
        0..=3 => c.attrs[col as usize] as i32,
        4 => c.group as i32,
        5 => c.rank as i32,
        6 => c.score as i32,
        _ => 0,
    }
}

#[inline(always)]
pub fn is_seat_active(st: &VmState, seat: u8) -> bool {
    seat < st.num_seats && (st.eliminated_mask & (1u16 << seat)) == 0
}

#[inline]
pub fn next_active_seat(st: &VmState, from: u8) -> u8 {
    let n = st.num_seats as i8;
    if n <= 0 {
        return 0;
    }
    let dir = if st.step_dir < 0 { -1 } else { 1 };
    let mut cur = from as i8;
    for _ in 0..st.num_seats {
        cur = (cur + dir).rem_euclid(n);
        if is_seat_active(st, cur as u8) {
            return cur as u8;
        }
    }
    from
}

#[inline]
pub fn active_ring_distance(
    st: &VmState,
    from: u8,
    to: u8,
    out_mod_reg: Option<u8>,
    in_mod_reg: Option<u8>,
) -> i32 {
    if from == to {
        return 0;
    }
    let mut cw = 0i32;
    let mut cur = from;
    for _ in 0..st.num_seats {
        cur = (cur + 1) % st.num_seats;
        if is_seat_active(st, cur) {
            cw += 1;
            if cur == to {
                break;
            }
        }
    }
    let active_cnt = ((st.active_mask & !st.eliminated_mask).count_ones() as i32).max(1);
    let base = cw.min(active_cnt - cw).max(1);
    let o_mod = out_mod_reg
        .and_then(|r| st.seat_regs.get(from as usize)?.get(r as usize).copied())
        .unwrap_or(0);
    let i_mod = in_mod_reg
        .and_then(|r| st.seat_regs.get(to as usize)?.get(r as usize).copied())
        .unwrap_or(0);
    (base + o_mod + i_mod).max(1)
}

#[inline]
pub fn eval_var_operand(
    rule: &CompiledRule,
    st: &VmState,
    op: VarOperand,
    actor_override: Option<u8>,
) -> i32 {
    eval_var_operand_lane(rule, st, op, actor_override, None)
}

#[inline]
pub fn eval_var_operand_lane(
    rule: &CompiledRule,
    st: &VmState,
    op: VarOperand,
    actor_override: Option<u8>,
    iter_seat: Option<u8>,
) -> i32 {
    let res_sr = |sr: SeatRef| -> u8 {
        match sr {
            SeatRef::CurrentActor => actor_override
                .unwrap_or(st.current_seat)
                .min(st.num_seats.saturating_sub(1)),
            SeatRef::IterSeat => iter_seat
                .or(actor_override)
                .unwrap_or(st.current_seat)
                .min(st.num_seats.saturating_sub(1)),
            _ => resolve_seat_ref_iter_public(rule, st, sr, iter_seat.or(actor_override)),
        }
    };
    let box_ov = iter_seat.or(actor_override);
    match op {
        VarOperand::Const(v) => v,
        VarOperand::GlobalVar(r) => st.regs.get(r as usize).copied().unwrap_or(0),
        VarOperand::SeatVar { seat, reg } => {
            let s = res_sr(seat) as usize;
            st.seat_regs
                .get(s)
                .and_then(|row| row.get(reg as usize))
                .copied()
                .unwrap_or(0)
        }
        VarOperand::MoneyBalance(sr) => {
            let s = res_sr(sr) as usize;
            st.money.balance[s].clamp(i32::MIN as i64, i32::MAX as i64) as i32
        }
        VarOperand::MoneyPot => st.money.pot.clamp(i32::MIN as i64, i32::MAX as i64) as i32,
        VarOperand::BoxCount(addr) => {
            let (z, _) = resolve_box_addr(rule, st, addr, box_ov);
            if z == ZONE_SOURCE {
                st.source_end.saturating_sub(st.source_cursor) as i32
            } else {
                st.zone_totals[z as usize] as i32
            }
        }
        VarOperand::NumSeats => st.num_seats as i32,
        VarOperand::SeatIndex(sr) => res_sr(sr) as i32,
        VarOperand::FrameDepth => st.frame_depth as i32,
        VarOperand::RedealCount => st.redeal_count as i32,
        VarOperand::FinishCount => st.finish_count as i32,
        VarOperand::UnfinishedCount => count_unfinished_seats_public(st) as i32,
        VarOperand::LastActionOpCode => st.last_action_op as i32,
        VarOperand::LastActionActor => st.last_action_actor as i32,
        VarOperand::LastActionTier => st.last_action_tier as i32,
        VarOperand::LastActionParam => st.last_action_param as i32,
        VarOperand::PartitionGroupOf(sr) => st.partition_group[res_sr(sr) as usize] as i32,
        VarOperand::PartitionGroupFinished(sr) => {
            let s0 = if matches!(sr, SeatRef::CurrentActor)
                && (st.finished_mask & (1u16 << st.last_action_actor)) != 0
            {
                st.last_action_actor as usize
            } else {
                res_sr(sr) as usize
            };
            let grp = st.partition_group[s0];
            let all_done = grp != 255
                && (0..(st.num_seats as usize)).all(|s| {
                    st.partition_group[s] != grp || (st.finished_mask & (1u16 << s)) != 0
                });
            i32::from(all_done || (st.finish_count + 1 >= st.num_seats))
        }
        VarOperand::EmitCount(sr) => st.emit_counts[res_sr(sr) as usize] as i32,
        VarOperand::NonPivotEmitSum => (0..(st.num_seats as usize))
            .filter(|&s| s != (st.pivot_seat as usize))
            .map(|s| st.emit_counts[s] as i32)
            .sum(),
        VarOperand::TrickPlaysTaken => st.trick_plays_taken as i32,
        VarOperand::InterruptPendingCount => st.interrupt_pending_mask.count_ones() as i32,
        VarOperand::IsTerminalState => i32::from(st.is_terminal()),
        VarOperand::CardAttr { type_reg, col } => {
            let tid = st.regs.get(type_reg as usize).copied().unwrap_or(-1);
            if tid >= 0 && (tid as usize) < rule.num_types {
                read_card_rom_col(&rule.cards_rom[tid as usize], col)
            } else {
                -1
            }
        }
        VarOperand::IsSeatActive(sr) => i32::from(is_seat_active(st, res_sr(sr))),
        VarOperand::IsSeatFinished(sr) => {
            let s = res_sr(sr);
            i32::from((st.finished_mask & (1u16 << s)) != 0)
        }
        VarOperand::IsPartitionReady(sr) => {
            let s = res_sr(sr);
            let hz = zone_seat_private(s) as usize;
            i32::from(is_ready_for_partition(rule, &st.zone_counts[hz], st.wild_mask))
        }
        VarOperand::NextActiveSeat(sr) => next_active_seat(st, res_sr(sr)) as i32,
        VarOperand::ActiveSeatCount => (st.active_mask & !st.eliminated_mask).count_ones() as i32,
        VarOperand::ActiveGroupCount(grp) => (0..st.num_seats)
            .filter(|&s| is_seat_active(st, s) && st.partition_group[s as usize] == grp)
            .count() as i32,
        VarOperand::SeatMult(sr) => st.money.seat_mult[res_sr(sr) as usize],
        VarOperand::CapturedScore(sr) => st.captured_scores[res_sr(sr) as usize],
        VarOperand::StagingScoreAcc => st.staging_score_acc,
        VarOperand::BoxScoreSum(addr) => {
            let (z, _) = resolve_box_addr(rule, st, addr, box_ov);
            let mut pm = st.zone_presence[z as usize];
            let mut pts = 0i32;
            while pm != 0 {
                let tid = pm.trailing_zeros() as usize;
                pm &= pm - 1;
                if tid < rule.num_types {
                    pts += (rule.cards_rom[tid].score as i32)
                        * (st.zone_counts[z as usize][tid] as i32);
                }
            }
            pts
        }
        VarOperand::SeatAtFinishOrder(rank) => {
            if rank < st.finish_count && (rank as usize) < MAX_SEATS {
                st.finish_order[rank as usize] as i32
            } else {
                -1
            }
        }
        VarOperand::InterruptSourceSeat => st.interrupt_source_seat as i32,
        VarOperand::TrickWinnerSeat => st.trick_best_seat as i32,
        VarOperand::TrickTupleSize => st.trick_tuple_size as i32,
        VarOperand::TrickChainLen => st.trick_chain_len as i32,
        VarOperand::BoxHasAttrCol {
            box_addr,
            col,
            val,
        } => {
            let (z, _) = resolve_box_addr(rule, st, box_addr, box_ov);
            let mut pm = st.zone_presence[z as usize];
            let mut sum = 0i32;
            while pm != 0 {
                let tid = pm.trailing_zeros() as usize;
                pm &= pm - 1;
                if tid < rule.num_types && read_card_rom_col(&rule.cards_rom[tid], col) == val as i32 {
                    sum += st.zone_counts[z as usize][tid] as i32;
                }
            }
            sum
        }
    }
}

#[inline]
pub fn write_var_dest(
    rule: &CompiledRule,
    st: &mut VmState,
    dst: VarDest,
    val: i32,
    vis_opt: Option<BoxVisSpec>,
    actor_override: Option<u8>,
) {
    match dst {
        VarDest::GlobalVar(r) => {
            if (r as usize) < MAX_REGS {
                st.regs[r as usize] = val;
                if let Some(vis) = vis_opt {
                    st.reg_vis[r as usize] = resolve_vis_mask(st, vis, None, None);
                }
                if (rule.dyn_attr_regs_mask & (1u16 << r)) != 0 {
                    refresh_dynamic_attrs(rule, st);
                }
            }
        }
        VarDest::SeatVar { target, reg } => {
            if (reg as usize) >= MAX_SEAT_REGS {
                return;
            }
            let mask = match (target, actor_override) {
                (SeatTarget::OneSeat(SeatRef::CurrentActor), Some(ov)) => {
                    1u16 << ov.min(st.num_seats.saturating_sub(1))
                }
                _ => resolve_seat_targets(rule, st, target),
            };
            for s in 0..st.num_seats {
                if (mask & (1u16 << s)) != 0 {
                    st.seat_regs[s as usize][reg as usize] = val;
                    if let Some(vis) = vis_opt {
                        st.seat_reg_vis[s as usize][reg as usize] =
                            resolve_vis_mask(st, vis, Some(s), Some(s));
                    }
                }
            }
        }
    }
}

#[inline]
pub fn eval_alu_binop(op: AluBinOp, a: i32, b: i32) -> i32 {
    match op {
        AluBinOp::Add => a.saturating_add(b),
        AluBinOp::Sub => a.saturating_sub(b),
        AluBinOp::Mul => a.saturating_mul(b),
        AluBinOp::Div => if b == 0 { 0 } else { a.wrapping_div(b) },
        AluBinOp::Mod => if b == 0 { 0 } else { a.wrapping_rem(b) },
        AluBinOp::Min => a.min(b),
        AluBinOp::Max => a.max(b),
        AluBinOp::BitAnd => a & b,
        AluBinOp::BitOr => a | b,
        AluBinOp::CmpEq => i32::from(a == b),
        AluBinOp::CmpGt => i32::from(a > b),
        AluBinOp::CmpGe => i32::from(a >= b),
    }
}

#[inline]
pub fn eval_cmp_op(op: CmpOp, a: i32, b: i32) -> bool {
    match op {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

#[inline]
pub fn is_box_site_occupied(rule: &CompiledRule, st: &VmState, addr: BoxAddr, site: i32) -> bool {
    if site < 0 {
        return false;
    }
    let (z, _) = resolve_box_addr(rule, st, addr, None);
    if st.zone_totals[z as usize] == 0 {
        return false;
    }
    let su = site as u16;
    st.instances[..(st.num_cards as usize)]
        .iter()
        .any(|inst| inst.zone_id == z && inst.site_id == su)
}

#[inline]
pub fn exec_call_sub(st: &mut VmState, target_pc: u8, return_pc: u8, restore_actor: bool) -> u8 {
    let d = st.frame_depth as usize;
    if d >= MAX_CALL_FRAMES {
        return BLOCK_HALT;
    }
    st.frame_stack[d] = CallFrame {
        return_pc,
        saved_actor: st.current_seat,
        restore_actor,
        pad: 0,
    };
    st.frame_depth += 1;
    target_pc
}

#[inline]
pub fn exec_ret_sub(st: &mut VmState, fallback_pc: u8) -> u8 {
    if st.frame_depth == 0 {
        return fallback_pc;
    }
    st.frame_depth -= 1;
    let frame = st.frame_stack[st.frame_depth as usize];
    if frame.restore_actor {
        st.current_seat = frame.saved_actor;
    }
    frame.return_pc
}

pub fn pick_inst_in_zone(rule: &CompiledRule, st: &VmState, src_z: u8, sel: SiteSel) -> Option<usize> {
    let n = st.num_cards as usize;
    match sel {
        SiteSel::Any => (0..n).find(|&i| st.instances[i].zone_id == src_z),
        SiteSel::Top => {
            if src_z == ZONE_SOURCE {
                let start = st.source_cursor as usize;
                (start..n).find(|&i| st.instances[i].zone_id == ZONE_SOURCE)
            } else if rule.box_ordered[src_z as usize] {
                (0..n)
                    .filter(|&i| st.instances[i].zone_id == src_z)
                    .max_by_key(|&i| st.instances[i].site_id)
            } else {
                (0..n).find(|&i| st.instances[i].zone_id == src_z)
            }
        }
        SiteSel::Bottom => {
            if src_z == ZONE_SOURCE {
                (0..n).rev().find(|&i| st.instances[i].zone_id == ZONE_SOURCE)
            } else if rule.box_ordered[src_z as usize] {
                (0..n)
                    .filter(|&i| st.instances[i].zone_id == src_z)
                    .min_by_key(|&i| st.instances[i].site_id)
            } else {
                (0..n).rev().find(|&i| st.instances[i].zone_id == src_z)
            }
        }
        SiteSel::Exact(su) => {
            (0..n).find(|&i| st.instances[i].zone_id == src_z && st.instances[i].site_id == su)
        }
        SiteSel::FromVar(r) => {
            let v = st.regs.get(r as usize).copied().unwrap_or(-1);
            if v < 0 {
                None
            } else {
                let su = v as u16;
                (0..n).find(|&i| st.instances[i].zone_id == src_z && st.instances[i].site_id == su)
            }
        }
    }
}

pub fn compute_dst_site_id(rule: &CompiledRule, st: &VmState, dst_z: u8, to_site: SiteSel) -> u16 {
    let n = st.num_cards as usize;
    match to_site {
        SiteSel::Exact(su) => su,
        SiteSel::FromVar(r) => st.regs.get(r as usize).copied().unwrap_or(0).max(0) as u16,
        SiteSel::Top => {
            let cur_max = (0..n)
                .filter(|&i| st.instances[i].zone_id == dst_z)
                .map(|i| st.instances[i].site_id)
                .max();
            cur_max.map_or(0, |m| m.saturating_add(1))
        }
        SiteSel::Bottom => 0,
        SiteSel::Any => {
            if rule.box_ordered[dst_z as usize] {
                let cur_max = (0..n)
                    .filter(|&i| st.instances[i].zone_id == dst_z)
                    .map(|i| st.instances[i].site_id)
                    .max();
                cur_max.map_or(0, |m| m.saturating_add(1))
            } else {
                0
            }
        }
    }
}

pub fn exec_keeper_v08_op(rule: &CompiledRule, st: &mut VmState, op: &KeeperMicroOp) {
    match op {
        &KeeperMicroOp::AluCompute {
            dst,
            op: bin,
            lhs,
            rhs,
            vis,
        } => match dst {
            VarDest::GlobalVar(_) => {
                let a = eval_var_operand(rule, st, lhs, None);
                let b = eval_var_operand(rule, st, rhs, None);
                let res = eval_alu_binop(bin, a, b);
                write_var_dest(rule, st, dst, res, Some(vis), None);
            }
            VarDest::SeatVar { target, reg } => {
                if (reg as usize) >= MAX_SEAT_REGS {
                    return;
                }
                let mask = resolve_seat_targets(rule, st, target);
                let mut staged = [0i32; MAX_SEATS];
                for s in 0..st.num_seats {
                    if (mask & (1u16 << s)) != 0 {
                        let a = eval_var_operand_lane(rule, st, lhs, None, Some(s));
                        let b = eval_var_operand_lane(rule, st, rhs, None, Some(s));
                        staged[s as usize] = eval_alu_binop(bin, a, b);
                    }
                }
                for s in 0..st.num_seats {
                    if (mask & (1u16 << s)) != 0 {
                        st.seat_regs[s as usize][reg as usize] = staged[s as usize];
                        st.seat_reg_vis[s as usize][reg as usize] =
                            resolve_vis_mask(st, vis, Some(s), Some(s));
                    }
                }
            }
        },
        &KeeperMicroOp::ReduceSeats {
            dst,
            reg,
            mode,
            filter_nonzero_reg,
        } => {
            if (reg as usize) >= MAX_SEAT_REGS {
                return;
            }
            let mut acc_sum: i32 = 0;
            let mut acc_max: i32 = i32::MIN;
            let mut acc_min: i32 = i32::MAX;
            let mut acc_nz: i32 = 0;
            let mut best_seat: i32 = -1;
            let mut any = false;
            for s in 0..(st.num_seats as usize) {
                if let Some(freg) = filter_nonzero_reg {
                    if (freg as usize) < MAX_SEAT_REGS && st.seat_regs[s][freg as usize] == 0 {
                        continue;
                    }
                }
                any = true;
                let v = st.seat_regs[s][reg as usize];
                acc_sum = acc_sum.saturating_add(v);
                if v > acc_max {
                    acc_max = v;
                    best_seat = s as i32;
                }
                if v < acc_min {
                    acc_min = v;
                }
                if v != 0 {
                    acc_nz += 1;
                }
            }
            let out_v = match mode {
                ReduceMode::Sum => acc_sum,
                ReduceMode::Max => if any { acc_max } else { 0 },
                ReduceMode::Min => if any { acc_min } else { 0 },
                ReduceMode::CountNonZero => acc_nz,
                ReduceMode::ArgMaxSeat => best_seat,
            };
            write_var_dest(rule, st, dst, out_v, None, None);
        }
        &KeeperMicroOp::TransferMoneyVar {
            from_seat,
            to_seat,
            amount,
        } => {
            let raw = (eval_var_operand(rule, st, amount, None) as i64).max(0);
            if raw == 0 {
                return;
            }
            match (from_seat, to_seat) {
                (Some(fs), None) => {
                    let s = resolve_seat_ref_public(rule, st, fs) as usize;
                    let paid = if rule.spec.money.allow_negative {
                        raw
                    } else {
                        raw.min(st.money.balance[s].max(0))
                    };
                    st.money.balance[s] -= paid;
                    st.money.net_delta[s] -= paid;
                    st.money.pot += paid;
                }
                (None, Some(ts)) => {
                    let s = resolve_seat_ref_public(rule, st, ts) as usize;
                    let paid = raw.min(st.money.pot.max(0));
                    st.money.pot -= paid;
                    st.money.balance[s] += paid;
                    st.money.net_delta[s] += paid;
                }
                (Some(fs), Some(ts)) => {
                    let a = resolve_seat_ref_public(rule, st, fs);
                    let b = resolve_seat_ref_public(rule, st, ts);
                    st.money.transfer_single(&rule.spec.money, a, b, raw);
                }
                (None, None) => {}
            }
        }
        &KeeperMicroOp::QueryBestPattern {
            box_a,
            box_b,
            out_score_var,
        } => {
            let (za, _) = resolve_box_addr(rule, st, box_a, None);
            let mut merged = st.zone_counts[za as usize];
            let mut total = st.zone_totals[za as usize];
            if let Some(bb) = box_b {
                let (zb, _) = resolve_box_addr(rule, st, bb, None);
                if zb != za {
                    for t in 0..rule.num_types {
                        merged[t] = merged[t].saturating_add(st.zone_counts[zb as usize][t]);
                    }
                    total = total.saturating_add(st.zone_totals[zb as usize]);
                }
            }
            let best_score = crate::pattern::query_best_subset_pattern_score(
                rule,
                st.current_seat,
                &merged,
                total,
                &st.eff_rank,
                st.wild_mask,
            );
            write_var_dest(rule, st, out_score_var, best_score, None, None);
        }
        &KeeperMicroOp::QuerySitePiece {
            box_addr,
            site,
            out_type_var,
            out_rank_var,
            out_group_var,
            out_score_var,
        } => {
            let sv = eval_var_operand(rule, st, site, None);
            let (z, _) = resolve_box_addr(rule, st, box_addr, None);
            let hit = if sv >= 0 && st.zone_totals[z as usize] > 0 {
                let su = sv as u16;
                st.instances[..(st.num_cards as usize)]
                    .iter()
                    .find(|inst| inst.zone_id == z && inst.site_id == su)
                    .map(|inst| inst.type_id)
            } else {
                None
            };
            if let Some(tdst) = out_type_var {
                write_var_dest(rule, st, tdst, hit.map_or(-1, |t| t as i32), None, None);
            }
            if let Some(rdst) = out_rank_var {
                let rnk = hit.map_or(-1, |t| st.eff_rank[t as usize] as i32);
                write_var_dest(rule, st, rdst, rnk, None, None);
            }
            if let Some(gdst) = out_group_var {
                let grp = hit.map_or(-1, |t| st.eff_group[t as usize] as i32);
                write_var_dest(rule, st, gdst, grp, None, None);
            }
            if let Some(sdst) = out_score_var {
                let sc = hit.map_or(0, |t| rule.spec.cards[t as usize].score as i32);
                write_var_dest(rule, st, sdst, sc, None, None);
            }
        }
        &KeeperMicroOp::SetCurrentSeat { seat, step_offset } => {
            let base = resolve_seat_ref_public(rule, st, seat) as i32;
            let n = (st.num_seats as i32).max(1);
            st.current_seat = (base + (step_offset as i32)).rem_euclid(n) as u8;
        }
        &KeeperMicroOp::SetTerminal { winning_group_var } => {
            if let Some(wv) = winning_group_var {
                st.winning_group = eval_var_operand(rule, st, wv, None).clamp(-1, 127) as i8;
            }
            let pub_all = st.public_mask_all();
            for s in 0..(st.num_seats as usize) {
                st.partition_known_mask[s] = pub_all;
            }
            st.pending_mode = PendingMode::Terminal;
        }
        &KeeperMicroOp::FindCardHolder { card_id, out_var } => {
            let mut found = st.pivot_seat as i32;
            if (card_id as usize) < MAX_TYPES {
                for s in 0..st.num_seats {
                    if st.zone_counts[zone_seat_private(s) as usize][card_id as usize] > 0 {
                        found = s as i32;
                        break;
                    }
                }
            }
            write_var_dest(rule, st, out_var, found, None, None);
        }
        &KeeperMicroOp::SetPartition {
            target,
            group,
            vis,
            set_pivot,
        } => {
            let grp = eval_var_operand(rule, st, group, None).clamp(0, 255) as u8;
            let mask = resolve_seat_targets(rule, st, target);
            for s in 0..st.num_seats {
                if (mask & (1u16 << s)) != 0 {
                    st.partition_group[s as usize] = grp;
                    st.partition_known_mask[s as usize] =
                        resolve_vis_mask(st, vis, Some(s), Some(s));
                    if set_pivot {
                        st.pivot_seat = s;
                        st.current_seat = s;
                    }
                }
            }
        }
        &KeeperMicroOp::SetPartitionByVar {
            seat_var,
            group,
            vis,
            set_pivot,
        } => {
            let raw_s = eval_var_operand(rule, st, seat_var, None);
            let s = if raw_s < 0 {
                st.pivot_seat
            } else {
                (raw_s as u8).min(st.num_seats.saturating_sub(1))
            };
            let grp = eval_var_operand(rule, st, group, None).clamp(0, 255) as u8;
            st.partition_group[s as usize] = grp;
            st.partition_known_mask[s as usize] = resolve_vis_mask(st, vis, Some(s), Some(s));
            if set_pivot {
                st.pivot_seat = s;
                st.current_seat = s;
            }
        }
        &KeeperMicroOp::ExposeBox { target_box, vis } => {
            let (z, owner) = resolve_box_addr(rule, st, target_box, None);
            let m = resolve_vis_mask(st, vis, owner, owner);
            expose_zone_to_mask_public(st, z, m);
        }
        &KeeperMicroOp::ScaleMoney {
            target_seat,
            factor,
            is_floor,
        } => {
            let f = eval_var_operand(rule, st, factor, None).max(1);
            if let Some(sr) = target_seat {
                let s = resolve_seat_ref_public(rule, st, sr);
                st.money.scale_seat(s, f);
            } else if is_floor {
                if f > st.money.global_mult {
                    st.money.global_mult = f.min(rule.spec.money.mult_cap.max(1));
                }
            } else {
                st.money.scale_global(&rule.spec.money, f);
            }
        }
        &KeeperMicroOp::ApplySeatMultipliers {
            factor_seat_reg,
            expose_flag_seat_reg,
        } => {
            let pub_all = st.public_mask_all();
            let freg = (factor_seat_reg as usize).min(MAX_SEAT_REGS - 1);
            for s in 0..st.num_seats {
                let f = st.seat_regs[s as usize][freg].max(1);
                st.money.scale_seat(s, f);
                if let Some(ereg) = expose_flag_seat_reg {
                    if (ereg as usize) < MAX_SEAT_REGS && st.seat_regs[s as usize][ereg as usize] > 0
                    {
                        expose_zone_to_mask_public(st, zone_seat_private(s), pub_all);
                    }
                }
            }
        }
        KeeperMicroOp::ConfigCardMask {
            is_reveal_on_emit,
            card_ids,
        } => {
            if *is_reveal_on_emit {
                st.reveal_emit_mask = card_ids.mask();
            } else {
                st.locked_mask = card_ids.mask();
            }
        }
        &KeeperMicroOp::ResetSubsetRound { set_actor_to_pivot } => {
            st.mem_slots[MEM_ACTIVE_SUBSET] = MemPlaySlot::default();
            st.consecutive_passes = 0;
            st.ring_probe_tried = false;
            if set_actor_to_pivot {
                st.current_seat = st.pivot_seat;
            }
        }
        &KeeperMicroOp::RouteAfterSubsetEmit {
            non_pivot_threshold_reg,
            ring_probe_offset,
            collect_staging_score,
        } => {
            let actor = st.last_action_actor;
            let src = zone_seat_private(actor) as usize;
            let rem_cards = st.zone_totals[src];
            let thresh = match non_pivot_threshold_reg {
                Some(hreg) if actor != st.pivot_seat && (hreg as usize) < MAX_REGS => {
                    st.regs[hreg as usize].max(0) as u16
                }
                _ => 0u16,
            };
            if rem_cards <= thresh && (st.finished_mask & (1u16 << actor)) == 0 {
                st.finished_mask |= 1u16 << actor;
                st.finish_order[st.finish_count as usize] = actor;
                st.finish_count += 1;
                if collect_staging_score && st.staging_score_acc != 0 {
                    st.captured_scores[actor as usize] += st.staging_score_acc;
                    st.staging_score_acc = 0;
                }
            }
            if let Some(off) = ring_probe_offset {
                let probe = (actor + off) % st.num_seats;
                if probe != actor && (st.finished_mask & (1u16 << probe)) == 0 {
                    st.ring_probe_tried = true;
                    st.current_seat = probe;
                    return;
                }
            }
            st.current_seat = next_unfinished_seat_public(st, actor);
        }
        &KeeperMicroOp::AdvanceSubsetPass {
            collect_staging_score,
            ring_probe_offset,
        } => {
            let actor = st.last_action_actor;
            let active_not_finished = count_unfinished_seats_public(st);
            let owner = st.mem_slots[MEM_ACTIVE_SUBSET].owner_seat;
            let needed_passes = if (st.finished_mask & (1u16 << owner)) != 0 {
                active_not_finished
            } else {
                active_not_finished.saturating_sub(1)
            };

            if st.consecutive_passes >= needed_passes {
                if collect_staging_score && st.staging_score_acc != 0 {
                    st.captured_scores[owner as usize] += st.staging_score_acc;
                    st.staging_score_acc = 0;
                }
                st.mem_slots[MEM_ACTIVE_SUBSET] = MemPlaySlot::default();
                st.consecutive_passes = 0;
                st.ring_probe_tried = false;
                st.current_seat = if (st.finished_mask & (1u16 << owner)) != 0 {
                    find_partner_or_next_unfinished_public(st, owner)
                } else {
                    owner
                };
            } else if st.ring_probe_tried && st.consecutive_passes == 1 {
                let mut nxt = next_unfinished_seat_public(st, owner);
                if nxt == actor {
                    nxt = next_unfinished_seat_public(st, actor);
                }
                st.current_seat = nxt;
            } else {
                let mut nxt = next_unfinished_seat_public(st, actor);
                if st.ring_probe_tried {
                    if let Some(off) = ring_probe_offset {
                        let probe = (owner + off) % st.num_seats;
                        if nxt == probe {
                            nxt = next_unfinished_seat_public(st, probe);
                        }
                    }
                }
                st.current_seat = nxt;
            }
        }
        &KeeperMicroOp::SettleBilateral {
            weight_seat_reg,
            unit_stake,
            scale_by_global_mult,
            pair_equal_sides,
            award_pot_to_positive,
        } => {
            exec_settle_bilateral(
                rule,
                st,
                weight_seat_reg,
                unit_stake,
                scale_by_global_mult,
                pair_equal_sides,
                award_pot_to_positive,
            );
        }
        &KeeperMicroOp::MarkSeatFinished { seat } => {
            let s = resolve_seat_ref_public(rule, st, seat);
            if s < st.num_seats && (st.finished_mask & (1u16 << s)) == 0 {
                st.finished_mask |= 1u16 << s;
                st.finish_order[st.finish_count as usize] = s;
                st.finish_count += 1;
            }
        }
        &KeeperMicroOp::FlushStagingScore { to_seat } => {
            let s = resolve_seat_ref_public(rule, st, to_seat) as usize;
            if s < (st.num_seats as usize) && st.staging_score_acc != 0 {
                st.captured_scores[s] = st.captured_scores[s].saturating_add(st.staging_score_acc);
                st.staging_score_acc = 0;
            }
        }
        &KeeperMicroOp::AdvanceNextUnfinished {
            from_interrupt_source,
        } => {
            let base = if from_interrupt_source {
                st.interrupt_source_seat
            } else {
                st.current_seat
            };
            st.current_seat = next_unfinished_seat_public(st, base);
        }
        &KeeperMicroOp::PreparePartitionClaimInterrupt {
            chain_groups_mask,
            chain_next_seat_only,
            allow_triplet_claim,
            allow_quad_claim,
        } => {
            let emitter = st.last_action_actor;
            let card = st.interrupt_card_type;
            st.interrupt_source_seat = emitter;
            st.interrupt_best_prio = 0;
            let mut cand_mask = 0u16;
            let next_seat = next_unfinished_seat_public(st, emitter);
            for s in 0..st.num_seats {
                if s == emitter || (st.finished_mask & (1u16 << s)) != 0 {
                    continue;
                }
                if seat_has_partition_claim(
                    rule,
                    st,
                    s,
                    card,
                    s == next_seat,
                    chain_groups_mask,
                    chain_next_seat_only,
                    allow_triplet_claim,
                    allow_quad_claim,
                ) {
                    cand_mask |= 1u16 << s;
                }
            }
            st.interrupt_pending_mask = cand_mask;
        }
        &KeeperMicroOp::ResetTrickRound {
            set_leader_to_pivot,
        } => {
            crate::machine_trick::reset_trick_round(st, set_leader_to_pivot);
        }
        KeeperMicroOp::CompleteTrickRound => {
            crate::machine_trick::complete_trick_round(st);
        }
        &KeeperMicroOp::EliminateSeat { seat } => {
            let s = resolve_seat_ref_public(rule, st, seat);
            if s < st.num_seats {
                st.eliminated_mask |= 1u16 << s;
                st.finished_mask |= 1u16 << s;
                st.partition_known_mask[s as usize] = st.public_mask_all();
            }
        }
        _ => {}
    }
}

fn exec_settle_bilateral(
    rule: &CompiledRule,
    st: &mut VmState,
    weight_seat_reg: u8,
    unit_stake: VarOperand,
    scale_by_global_mult: bool,
    pair_equal_sides: bool,
    award_pot_to_positive: bool,
) {
    if (weight_seat_reg as usize) >= MAX_SEAT_REGS {
        return;
    }
    let mut base_stake = (eval_var_operand(rule, st, unit_stake, None) as i64).max(0);
    if scale_by_global_mult {
        base_stake = base_stake.saturating_mul(st.money.global_mult.max(1) as i64);
    }
    let mut pos = [0usize; MAX_SEATS];
    let mut neg = [0usize; MAX_SEATS];
    let (mut np, mut nn) = (0usize, 0usize);
    let mut pos_mask = 0u16;
    let wreg = weight_seat_reg as usize;
    for s in 0..(st.num_seats as usize) {
        let w = st.seat_regs[s][wreg];
        if w > 0 {
            pos[np] = s;
            np += 1;
            pos_mask |= 1u16 << s;
        } else if w < 0 {
            neg[nn] = s;
            nn += 1;
        }
    }
    if base_stake > 0 && np > 0 && nn > 0 {
        let mut owed = [[0i64; MAX_SEATS]; MAX_SEATS];
        if pair_equal_sides && np == nn {
            for i in 0..nn {
                let u = neg[i];
                let v = pos[i];
                let wu = (-st.seat_regs[u][wreg]) as i64;
                let wv = st.seat_regs[v][wreg] as i64;
                owed[u][v] = base_stake.saturating_mul(wu).saturating_mul(wv);
            }
        } else {
            for &u in &neg[..nn] {
                let wu = (-st.seat_regs[u][wreg]) as i64;
                for &v in &pos[..np] {
                    let wv = st.seat_regs[v][wreg] as i64;
                    owed[u][v] = base_stake.saturating_mul(wu).saturating_mul(wv);
                }
            }
        }
        st.money.transfer_matrix(&rule.spec.money, &owed);
    }
    if award_pot_to_positive && pos_mask != 0 {
        st.money.award_pot(pos_mask);
    }
}

#[allow(clippy::too_many_arguments)]
fn seat_has_partition_claim(
    rule: &CompiledRule,
    st: &VmState,
    actor: u8,
    card: u8,
    is_next: bool,
    chain_groups_mask: u16,
    chain_next_seat_only: bool,
    allow_triplet_claim: bool,
    allow_quad_claim: bool,
) -> bool {
    let hcounts = &st.zone_counts[zone_seat_private(actor) as usize];
    if matches_any_partition(rule, hcounts, Some(card), st.wild_mask) {
        return true;
    }
    if allow_quad_claim && hcounts[card as usize] >= 3 && st.source_cursor < st.source_end {
        return true;
    }
    if allow_triplet_claim && hcounts[card as usize] >= 2 {
        return true;
    }
    if (!chain_next_seat_only || is_next) && chain_groups_mask != 0 {
        let cdef = &rule.spec.cards[card as usize];
        if cdef.group >= 0
            && (cdef.group as u16) < 16
            && (chain_groups_mask & (1u16 << cdef.group)) != 0
        {
            let sc = cdef.coords[0];
            if let Ok(g_idx) = rule.distinct_groups.binary_search(&cdef.group) {
                let gmap = &rule.group_coord_mask[g_idx];
                for (d1, d2) in [(-2i8, -1i8), (-1, 1), (1, 2)] {
                    let (c1, c2) = (sc + d1, sc + d2);
                    if c1 >= 1 && c2 >= 1 && (c1 as usize) < 32 && (c2 as usize) < 32 {
                        let (m1, m2) = (gmap[c1 as usize], gmap[c2 as usize]);
                        if m1 != 0 && m2 != 0 {
                            let (t1, t2) =
                                (m1.trailing_zeros() as usize, m2.trailing_zeros() as usize);
                            if hcounts[t1] >= 1 && hcounts[t2] >= 1 {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

pub fn enter_player_yield(
    rule: &CompiledRule,
    st: &mut VmState,
    schedule: &CompiledSchedule,
    domain: &CompiledYieldDomain,
) {
    match schedule {
        CompiledSchedule::Single(sr) => {
            st.pending_mode = PendingMode::Sequential;
            st.current_seat = resolve_seat_ref_public(rule, st, *sr);
        }
        CompiledSchedule::SimultaneousAll => {
            st.pending_mode = PendingMode::SimultaneousBarrier;
            st.barrier_pending_mask = st.active_mask;
            st.current_seat = st.barrier_pending_mask.trailing_zeros() as u8;
        }
        CompiledSchedule::PriorityInterrupt { origin_seat, .. } => {
            let orig = resolve_seat_ref_public(rule, st, *origin_seat);
            st.pending_mode = PendingMode::PriorityInterrupt;
            st.interrupt_source_seat = orig;
            if !matches!(domain, CompiledYieldDomain::VpuPartitionClaim { .. })
                || st.interrupt_pending_mask == 0
            {
                st.interrupt_pending_mask = st.active_mask;
            }
            st.interrupt_best_prio = 0;
            st.interrupt_best_action = VmAction::empty(ActionOp::Pass, orig);
            st.current_seat = st.interrupt_pending_mask.trailing_zeros() as u8;
        }
    }
}

pub fn legal_actions_player_yield(
    rule: &CompiledRule,
    st: &VmState,
    schedule: &CompiledSchedule,
    domain: &CompiledYieldDomain,
    out: &mut Vec<VmAction>,
) {
    let actor = match schedule {
        CompiledSchedule::Single(_) => st.current_seat,
        CompiledSchedule::SimultaneousAll => st.barrier_pending_mask.trailing_zeros() as u8,
        CompiledSchedule::PriorityInterrupt { .. } => st.interrupt_pending_mask.trailing_zeros() as u8,
    };
    let is_intr = matches!(schedule, CompiledSchedule::PriorityInterrupt { .. });

    match domain {
        &CompiledYieldDomain::IntRange {
            min_val,
            max_val,
            step_unit,
            allow_pass,
            ..
        } => {
            if allow_pass || is_intr {
                out.push(VmAction::empty(ActionOp::Pass, actor));
            }
            let lo = eval_var_operand(rule, st, min_val, Some(actor));
            let hi = eval_var_operand(rule, st, max_val, Some(actor));
            if hi >= lo {
                let step = step_unit.max(1);
                let steps_total = ((hi as i64 - lo as i64) / (step as i64)) + 1;
                let push_int_opt = |buf: &mut Vec<VmAction>, v: i32, idx_bucket: u8| {
                    let mut a = VmAction::empty(ActionOp::SelectOption, actor);
                    a.param = v.clamp(-32000, 32000) as i16;
                    a.declared_shape = v as u32;
                    a.declared_tier = 1;
                    a.macro_bucket = idx_bucket.min(31);
                    buf.push(a);
                };
                if steps_total <= 12 {
                    for k in 0..steps_total {
                        let v = (lo as i64 + k * (step as i64)) as i32;
                        push_int_opt(out, v, (k as u8) + 1);
                    }
                } else {
                    push_int_opt(out, lo, 1);
                    let mut mult = 1i64;
                    let mut b_idx = 2u8;
                    while b_idx < 14 {
                        let cand = lo as i64 + mult * (step as i64);
                        if cand >= hi as i64 {
                            break;
                        }
                        push_int_opt(out, cand as i32, b_idx);
                        mult *= 2;
                        b_idx += 1;
                    }
                    if hi > lo {
                        push_int_opt(out, hi, b_idx);
                    }
                }
            } else if out.is_empty() {
                out.push(VmAction::empty(ActionOp::Pass, actor));
            }
        }
        CompiledYieldDomain::DiscreteOptions {
            opt_start,
            opt_len,
            allow_pass,
            instant_max_if_card_count,
            ..
        } => {
            let options = &rule.compiled_options[(*opt_start as usize)..((*opt_start as usize) + (*opt_len as usize))];
            let max_opt_param = options.iter().map(|o| o.param).max().unwrap_or(1);
            let mut must_max = false;
            if let Some((cid, req_c)) = *instant_max_if_card_count {
                if (cid as usize) < MAX_TYPES
                    && st.zone_counts[zone_seat_private(actor) as usize][cid as usize] >= req_c
                {
                    let can_reach_max = options.iter().any(|o| {
                        o.param == max_opt_param
                            && st.money.require(actor, o.min_money)
                            && o.min_var_gt.is_none_or(|gv| {
                                o.param > eval_var_operand(rule, st, gv, Some(actor))
                            })
                    });
                    if can_reach_max {
                        must_max = true;
                    }
                }
            }
            if (*allow_pass || is_intr) && !must_max {
                out.push(VmAction::empty(ActionOp::Pass, actor));
            }
            for opt in options {
                if must_max && opt.param < max_opt_param {
                    continue;
                }
                if !st.money.require(actor, opt.min_money) {
                    continue;
                }
                if let Some(gv) = opt.min_var_gt {
                    if opt.param <= eval_var_operand(rule, st, gv, Some(actor)) {
                        continue;
                    }
                }
                let mut a = VmAction::empty(ActionOp::SelectOption, actor);
                a.param = opt.param.clamp(-32000, 32000) as i16;
                a.declared_shape = opt.param as u32;
                a.declared_tier = opt.tier_tag;
                a.macro_bucket = (opt.param.max(1) as u8).min(31);
                out.push(a);
            }
            if out.is_empty() {
                if *allow_pass || is_intr {
                    out.push(VmAction::empty(ActionOp::Pass, actor));
                } else {
                    let mut a = VmAction::empty(ActionOp::SelectOption, actor);
                    a.param = 1;
                    a.declared_shape = 1;
                    a.macro_bucket = 1;
                    out.push(a);
                }
            }
        }
        &CompiledYieldDomain::BoardSite(bs_idx) => {
            let CompiledBoardSiteSpec {
                target_box,
                site_filter,
                allow_pass,
                ..
            } = rule.compiled_board_sites[bs_idx as usize];
            if allow_pass || is_intr {
                out.push(VmAction::empty(ActionOp::Pass, actor));
            }
            let (tz, _) = resolve_box_addr(rule, st, target_box, Some(actor));
            let lim = rule.box_sites[tz as usize].max(1).min(512);
            let mut occ = [false; 512];
            let mut occ_grp = [-1i16; 512];
            for inst in &st.instances[..(st.num_cards as usize)] {
                if inst.zone_id == tz && (inst.site_id as usize) < 512 {
                    let su = inst.site_id as usize;
                    occ[su] = true;
                    occ_grp[su] = st.eff_group[inst.type_id as usize];
                }
            }
            let mut reach_ok = [false; 512];
            if let SiteFilter::ReachableAlongGraph {
                box_decl_slot,
                per_seat,
                from_site_var,
                max_steps,
                follow_same_dir,
                exact_hurdles,
                dest_occupancy,
                exclude_occupant_group,
            } = site_filter
            {
                let from_s = eval_var_operand(rule, st, from_site_var, Some(actor));
                let excl_g = exclude_occupant_group
                    .map(|vo| eval_var_operand(rule, st, vo, Some(actor)) as i16);
                if from_s >= 0 && (from_s as u16) < lim {
                    if let Some(bdecl) = rule
                        .spec
                        .setup
                        .boxes
                        .iter()
                        .find(|b| b.slot == box_decl_slot && b.per_seat == per_seat)
                    {
                        let fs = from_s as u16;
                        let max_k = max_steps.max(1);
                        if follow_same_dir {
                            for &(u0, v0, dir) in &bdecl.rays {
                                if u0 != fs || v0 >= lim {
                                    continue;
                                }
                                let mut cur = v0;
                                let mut steps_taken = 1u8;
                                let mut hurdles = 0u8;
                                loop {
                                    let cur_occ = occ[cur as usize];
                                    if hurdles == exact_hurdles {
                                        reach_ok[cur as usize] = true;
                                    }
                                    if cur_occ {
                                        hurdles = hurdles.saturating_add(1);
                                        if hurdles > exact_hurdles {
                                            break;
                                        }
                                    }
                                    if steps_taken >= max_k {
                                        break;
                                    }
                                    if let Some(&(_, nxt, _)) = bdecl
                                        .rays
                                        .iter()
                                        .find(|&&(ru, rv, rd)| ru == cur && rd == dir && rv < lim)
                                    {
                                        cur = nxt;
                                        steps_taken += 1;
                                    } else {
                                        break;
                                    }
                                }
                            }
                        } else {
                            // Undirected graph / multi-step network traversal up to `max_k` with `<= exact_hurdles`
                            let mut best_h = [u8::MAX; 512];
                            let mut queue = [(0u16, 0u8, 0u8); 512];
                            let (mut qh, mut qt) = (0usize, 0usize);
                            best_h[fs as usize] = 0;
                            queue[qt] = (fs, 0, 0);
                            qt += 1;
                            while qh < qt {
                                let (u, dist, h_used) = queue[qh];
                                qh += 1;
                                if dist >= max_k {
                                    continue;
                                }
                                let mut visit_nb = |v: u16| {
                                    if v >= lim || v == fs {
                                        return;
                                    }
                                    if h_used == exact_hurdles {
                                        reach_ok[v as usize] = true;
                                    }
                                    let nh = h_used.saturating_add(u8::from(occ[v as usize]));
                                    if nh <= exact_hurdles && nh < best_h[v as usize] && qt < 512 {
                                        best_h[v as usize] = nh;
                                        queue[qt] = (v, dist + 1, nh);
                                        qt += 1;
                                    }
                                };
                                for &(eu, ev) in &bdecl.edges {
                                    if eu == u {
                                        visit_nb(ev);
                                    } else if ev == u {
                                        visit_nb(eu);
                                    }
                                }
                                for &(ru, rv, _) in &bdecl.rays {
                                    if ru == u {
                                        visit_nb(rv);
                                    }
                                }
                            }
                        }
                        for s_id in 0..lim {
                            if !reach_ok[s_id as usize] {
                                continue;
                            }
                            let is_occ = occ[s_id as usize];
                            let occ_match = match dest_occupancy {
                                0 => !is_occ,
                                1 => is_occ,
                                _ => true,
                            };
                            let grp_match = !is_occ
                                || excl_g.is_none_or(|eg| occ_grp[s_id as usize] != eg);
                            reach_ok[s_id as usize] = occ_match && grp_match;
                        }
                    }
                }
            }
            for s_id in 0..lim {
                let is_occ = occ[s_id as usize];
                let ok = match site_filter {
                    SiteFilter::EmptyOnly => !is_occ,
                    SiteFilter::OccupiedOnly => is_occ,
                    SiteFilter::AdjacentAlongEdges {
                        box_decl_slot,
                        per_seat,
                        from_site_var,
                        allow_occupied,
                    } => {
                        if is_occ && !allow_occupied {
                            false
                        } else {
                            let from_s = eval_var_operand(rule, st, from_site_var, Some(actor));
                            from_s >= 0
                                && rule
                                    .spec
                                    .setup
                                    .boxes
                                    .iter()
                                    .find(|b| b.slot == box_decl_slot && b.per_seat == per_seat)
                                    .is_some_and(|b| {
                                        let fs = from_s as u16;
                                        b.edges.iter().any(|&(u, v)| {
                                            (u == fs && v == s_id) || (v == fs && u == s_id)
                                        })
                                    })
                        }
                    }
                    SiteFilter::ReachableAlongGraph { .. } => reach_ok[s_id as usize],
                };
                if ok {
                    let mut a = VmAction::empty(ActionOp::SelectOption, actor);
                    a.param = s_id as i16;
                    a.declared_shape = s_id as u32;
                    a.declared_tier = 1;
                    a.macro_bucket = ((s_id & 30) as u8) + 1;
                    out.push(a);
                }
            }
            if out.is_empty() {
                out.push(VmAction::empty(ActionOp::Pass, actor));
            }
        }
        &CompiledYieldDomain::VpuSubsetCompare { allow_pass, .. } => {
            let hz = zone_seat_private(actor) as usize;
            generate_subset_actions(
                rule,
                actor,
                &st.zone_counts[hz],
                st.zone_totals[hz],
                &st.eff_rank,
                st.wild_mask,
                Some(&st.mem_slots[MEM_ACTIVE_SUBSET]),
                allow_pass,
                out,
            );
            if st.locked_mask != 0 && (st.zone_presence[hz] & !st.locked_mask) != 0 {
                out.retain(|a| {
                    a.op == ActionOp::Pass
                        || (0..(a.num_pairs as usize))
                            .all(|i| (st.locked_mask & (1u128 << a.pairs[i].0)) == 0)
                });
            }
            if out.is_empty() && st.mem_slots[MEM_ACTIVE_SUBSET].occupied {
                out.push(VmAction::empty(ActionOp::Pass, actor));
            }
        }
        &CompiledYieldDomain::VpuPartitionTurn { allow_quad_claim } => {
            let hz = zone_seat_private(actor) as usize;
            let hcounts = &st.zone_counts[hz];
            if let Some(ptier) = best_partition_tier(rule, hcounts, None, st.wild_mask) {
                let mut a = VmAction::empty(ActionOp::DeclarePartition, actor);
                a.param = 0;
                a.declared_tier = ptier;
                a.declared_key = ptier as i16;
                a.macro_bucket = 31;
                out.push(a);
            }
            if allow_quad_claim && st.source_cursor < st.source_end {
                let mut pm = st.zone_presence[hz];
                while pm != 0 {
                    let tid = pm.trailing_zeros() as usize;
                    if hcounts[tid] == 4 {
                        let mut a = VmAction::empty(ActionOp::ExposeTuple, actor);
                        a.param = 0;
                        a.macro_bucket = 30;
                        a.push_card(tid as u8, 4);
                        out.push(a);
                    }
                    pm &= pm - 1;
                }
            }
            let mut pm = st.zone_presence[hz];
            while pm != 0 {
                let tid = pm.trailing_zeros() as u8;
                let mut a = VmAction::empty(ActionOp::TransferCards, actor);
                a.macro_bucket = 1;
                a.declared_key = rule.spec.cards[tid as usize].rank;
                a.push_card(tid, 1);
                out.push(a);
                pm &= pm - 1;
            }
        }
        &CompiledYieldDomain::VpuPartitionClaim {
            chain_groups_mask,
            chain_next_seat_only,
            allow_triplet_claim,
            allow_quad_claim,
        } => {
            let hcounts = &st.zone_counts[zone_seat_private(actor) as usize];
            let card = st.interrupt_card_type;
            out.push(VmAction::empty(ActionOp::Pass, actor));
            if let Some(ptier) = best_partition_tier(rule, hcounts, Some(card), st.wild_mask) {
                let mut a = VmAction::empty(ActionOp::DeclarePartition, actor);
                a.param = 1;
                a.declared_tier = ptier.max(1).saturating_add(2);
                a.declared_key = ptier as i16;
                a.macro_bucket = 31;
                a.push_card(card, 1);
                out.push(a);
            }
            if allow_quad_claim && hcounts[card as usize] >= 3 && st.source_cursor < st.source_end {
                let mut a = VmAction::empty(ActionOp::ExposeTuple, actor);
                a.param = 3;
                a.declared_tier = 2;
                a.macro_bucket = 29;
                a.push_card(card, 3);
                out.push(a);
            }
            if allow_triplet_claim && hcounts[card as usize] >= 2 {
                let mut a = VmAction::empty(ActionOp::ExposeTuple, actor);
                a.param = 2;
                a.declared_tier = 2;
                a.macro_bucket = 28;
                a.push_card(card, 2);
                out.push(a);
            }
            let is_next = actor == next_unfinished_seat_public(st, st.interrupt_source_seat);
            if (!chain_next_seat_only || is_next) && chain_groups_mask != 0 {
                let cdef = &rule.spec.cards[card as usize];
                if cdef.group >= 0
                    && (cdef.group as u16) < 16
                    && (chain_groups_mask & (1u16 << cdef.group)) != 0
                {
                    let sc = cdef.coords[0];
                    if let Ok(g_idx) = rule.distinct_groups.binary_search(&cdef.group) {
                        let gmap = &rule.group_coord_mask[g_idx];
                        for (d1, d2) in [(-2i8, -1i8), (-1, 1), (1, 2)] {
                            let (c1, c2) = (sc + d1, sc + d2);
                            if c1 >= 1 && c2 >= 1 && (c1 as usize) < 32 && (c2 as usize) < 32 {
                                let (m1, m2) = (gmap[c1 as usize], gmap[c2 as usize]);
                                if m1 != 0 && m2 != 0 {
                                    let (t1, t2) =
                                        (m1.trailing_zeros() as usize, m2.trailing_zeros() as usize);
                                    if hcounts[t1] >= 1 && hcounts[t2] >= 1 {
                                        let mut a = VmAction::empty(ActionOp::ExposeTuple, actor);
                                        a.param = 1;
                                        a.declared_tier = 1;
                                        a.macro_bucket = 27;
                                        a.push_card(t1 as u8, 1);
                                        a.push_card(t2 as u8, 1);
                                        out.push(a);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        &CompiledYieldDomain::VpuGroupTrickPlay { dominant_group } => {
            crate::machine_trick::legal_actions_trick_follow(rule, st, dominant_group, out);
        }
        &CompiledYieldDomain::BoxItemTarget(bt_idx) => {
            let CompiledBoxTargetSpec {
                ref from_box,
                ref allow_pass,
                ref dynamic_attr_filter,
                ref rule_start,
                ref rule_len,
                ref mask_slot,
                ref has_site_occ_cond,
                ..
            } = rule.compiled_box_targets[bt_idx as usize];
            let rules = &rule.compiled_target_rules[(*rule_start as usize)..((*rule_start as usize) + (*rule_len as usize))];
            if *allow_pass || is_intr {
                out.push(VmAction::empty(ActionOp::Pass, actor));
            }
            let (src_z, _) = resolve_box_addr(rule, st, *from_box, Some(actor));
            if let Some((col, op_var)) = *dynamic_attr_filter {
                let want = eval_var_operand(rule, st, op_var, Some(actor));
                let mut pm = st.zone_presence[src_z as usize];
                while pm != 0 {
                    let tid = pm.trailing_zeros() as usize;
                    pm &= pm - 1;
                    if tid >= rule.num_types {
                        continue;
                    }
                    let crom = &rule.cards_rom[tid];
                    if want < 0 || read_card_rom_col(crom, col) == want {
                        let aop = if want < 0 {
                            ActionOp::TransferCards
                        } else {
                            ActionOp::EmitSubset
                        };
                        let mut a = VmAction::empty(aop, actor);
                        a.target_seat = actor as i8;
                        a.macro_bucket = if want < 0 { 6 } else { 9 };
                        a.declared_key = crom.rank;
                        a.push_card(tid as u8, 1);
                        out.push(a);
                    }
                }
            } else {
                let eval_site_src = |ss: SiteSource, crom: &CompiledCardRom| -> i32 {
                    match ss {
                        SiteSource::Const(k) => k as i32,
                        SiteSource::CardAttrCol(col) => read_card_rom_col(crom, col).max(0),
                        SiteSource::GlobalVar(r) => st.regs.get(r as usize).copied().unwrap_or(0).max(0),
                        _ => 0,
                    }
                };
                let mut zone_site_occ = [0u16; MAX_ZONES];
                if *has_site_occ_cond {
                    for inst in &st.instances[..(st.num_cards as usize)] {
                        if (inst.site_id as usize) < 16 {
                            zone_site_occ[inst.zone_id as usize] |= 1u16 << inst.site_id;
                        }
                    }
                }
                let type_masks = &rule.compiled_target_type_masks[*mask_slot as usize];
                let mut pm = st.zone_presence[src_z as usize];
                while pm != 0 {
                    let tid = pm.trailing_zeros() as usize;
                    pm &= pm - 1;
                    if tid >= rule.num_types {
                        continue;
                    }
                    let crom = &rule.cards_rom[tid];
                    let mut rmask = type_masks[tid];
                    while rmask != 0 {
                        let r_idx = rmask.trailing_zeros() as usize;
                        rmask &= rmask - 1;
                        let rl = &rules[r_idx];
                        if let Some((cop, lhs, rhs)) = rl.actor_cond {
                            let ok1 = eval_cmp_op(
                                cop,
                                eval_var_operand_lane(rule, st, lhs, Some(actor), Some(actor)),
                                eval_var_operand_lane(rule, st, rhs, Some(actor), Some(actor)),
                            );
                            if !ok1 {
                                let ok2 = rl.actor_or_cond.is_some_and(|(oc, ol, orh)| {
                                    eval_cmp_op(
                                        oc,
                                        eval_var_operand_lane(rule, st, ol, Some(actor), Some(actor)),
                                        eval_var_operand_lane(rule, st, orh, Some(actor), Some(actor)),
                                    )
                                });
                                if !ok2 {
                                    continue;
                                }
                            }
                        }
                        let max_d = rl.max_ring_dist.map(|vo| {
                            eval_var_operand_lane(rule, st, vo, Some(actor), Some(actor)).max(1)
                        });
                        let check_target = |t: u8| -> Option<i16> {
                            if let Some(md) = max_d {
                                if active_ring_distance(
                                    st,
                                    actor,
                                    t,
                                    rl.dist_out_seat_reg,
                                    rl.dist_in_seat_reg,
                                ) > md
                                {
                                    return None;
                                }
                            }
                            if let Some(tcond) = rl.target_cond {
                                match tcond {
                                    TargetBoxCond::AnySeatBoxNonEmpty => {
                                        if st.zone_totals[zone_seat_private(t) as usize] == 0
                                            && st.zone_totals[zone_seat_public(t) as usize] == 0
                                        {
                                            return None;
                                        }
                                    }
                                    TargetBoxCond::SiteOccupancy {
                                        box_addr,
                                        site,
                                        occupied,
                                    } => {
                                        let (bz, _) = resolve_box_addr(rule, st, box_addr, Some(t));
                                        let sv = eval_site_src(site, crom) as u16;
                                        let is_occ = if sv < 16 {
                                            (zone_site_occ[bz as usize] & (1u16 << sv)) != 0
                                        } else {
                                            st.zone_totals[bz as usize] > 0
                                                && st.instances[..(st.num_cards as usize)]
                                                    .iter()
                                                    .any(|inst| inst.zone_id == bz && inst.site_id == sv)
                                        };
                                        if is_occ != occupied {
                                            return None;
                                        }
                                    }
                                }
                            }
                            if let Some(sreg) = rl.subtarget_within_seat_reg {
                                let reach = st.seat_regs[t as usize]
                                    .get(sreg as usize)
                                    .copied()
                                    .unwrap_or(1)
                                    .max(1);
                                let sub = (0..st.num_seats).find(|&v| {
                                    v != t
                                        && is_seat_active(st, v)
                                        && active_ring_distance(
                                            st,
                                            t,
                                            v,
                                            rl.dist_out_seat_reg,
                                            rl.dist_in_seat_reg,
                                        ) <= reach
                                })?;
                                Some(sub as i16)
                            } else {
                                Some(0)
                            }
                        };
                        let mut emit_cand = |tgt: u8, sub_p: i16| {
                            let aop = if rl.dest_box.is_some() {
                                ActionOp::ExposeTuple
                            } else {
                                ActionOp::EmitSubset
                            };
                            let mut a = VmAction::empty(aop, actor);
                            a.target_seat = tgt as i8;
                            a.param = sub_p;
                            a.declared_tier = (r_idx as u8).saturating_add(1);
                            a.macro_bucket = ((r_idx as u8) & 15) + 1;
                            a.declared_key = crom.rank;
                            a.push_card(tid as u8, 1);
                            out.push(a);
                        };
                        match rl.scope {
                            TargetSeatScope::SelfSeat => {
                                if let Some(sub_p) = check_target(actor) {
                                    emit_cand(actor, sub_p);
                                }
                            }
                            TargetSeatScope::OtherActive => {
                                for t in 0..st.num_seats {
                                    if t != actor && is_seat_active(st, t) {
                                        if let Some(sub_p) = check_target(t) {
                                            emit_cand(t, sub_p);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if out.is_empty() {
                out.push(VmAction::empty(ActionOp::Pass, actor));
            }
        }
    }
}

fn apply_yield_domain(
    rule: &CompiledRule,
    st: &mut VmState,
    actor: u8,
    action: VmAction,
    domain: &CompiledYieldDomain,
    mut ev_cards: Option<&mut Vec<(u8, u8)>>,
) {
    st.last_action_op = action.op;
    st.last_action_actor = actor;
    st.last_action_tier = action.declared_tier;
    st.last_action_param = action.param;
    let pub_all = st.public_mask_all();
    let val = if action.op == ActionOp::Pass {
        -1
    } else if action.declared_shape != 0 || action.param == 0 {
        action.declared_shape as i32
    } else {
        action.param as i32
    };

    match domain {
        &CompiledYieldDomain::IntRange { out_var, .. } => {
            write_var_dest(rule, st, out_var, val, None, Some(actor));
        }
        &CompiledYieldDomain::DiscreteOptions {
            out_var,
            out_tier_var,
            ..
        } => {
            write_var_dest(rule, st, out_var, val, None, Some(actor));
            if let Some(t_dst) = out_tier_var {
                let tv = if action.op == ActionOp::Pass {
                    0
                } else {
                    action.declared_tier as i32
                };
                write_var_dest(rule, st, t_dst, tv, None, Some(actor));
            }
        }
        &CompiledYieldDomain::BoardSite(bs_idx) => {
            let CompiledBoardSiteSpec {
                target_box,
                move_from_box,
                move_from_site,
                displace_to_box,
                out_site_var,
                vis,
                ..
            } = rule.compiled_board_sites[bs_idx as usize];
            write_var_dest(rule, st, out_site_var, val, None, Some(actor));
            if val >= 0 {
                let dst_su = val as u16;
                let (dst_z, dst_o) = resolve_box_addr(rule, st, target_box, Some(actor));
                if let Some(fbox) = move_from_box {
                    let (src_z, src_o) = resolve_box_addr(rule, st, fbox, Some(actor));
                    if let Some(idx) = pick_inst_in_zone(rule, st, src_z, move_from_site) {
                        if let Some(dbox) = displace_to_box {
                            let (disp_z, disp_o) = resolve_box_addr(rule, st, dbox, Some(actor));
                            let disp_kmask = resolve_vis_mask(st, vis, dst_o, disp_o);
                            for o_idx in 0..(st.num_cards as usize) {
                                if o_idx != idx
                                    && st.instances[o_idx].zone_id == dst_z
                                    && st.instances[o_idx].site_id == dst_su
                                {
                                    let disp_site = compute_dst_site_id(rule, st, disp_z, SiteSel::Any);
                                    move_inst_direct_public(st, o_idx, disp_z, disp_kmask);
                                    st.instances[o_idx].site_id = disp_site;
                                }
                            }
                        }
                        let tid = st.instances[idx].type_id;
                        if src_z == ZONE_SOURCE && idx == (st.source_cursor as usize) {
                            st.source_cursor = st.source_cursor.saturating_add(1);
                        }
                        let kmask = resolve_vis_mask(st, vis, src_o, dst_o);
                        move_inst_direct_public(st, idx, dst_z, kmask);
                        st.instances[idx].site_id = dst_su;
                        if let Some(ev) = ev_cards.as_deref_mut() {
                            ev.push((tid, 1));
                        }
                    }
                } else if let Some(dbox) = displace_to_box {
                    let (disp_z, disp_o) = resolve_box_addr(rule, st, dbox, Some(actor));
                    let disp_kmask = resolve_vis_mask(st, vis, dst_o, disp_o);
                    for o_idx in 0..(st.num_cards as usize) {
                        if st.instances[o_idx].zone_id == dst_z
                            && st.instances[o_idx].site_id == dst_su
                        {
                            let disp_site = compute_dst_site_id(rule, st, disp_z, SiteSel::Any);
                            move_inst_direct_public(st, o_idx, disp_z, disp_kmask);
                            st.instances[o_idx].site_id = disp_site;
                        }
                    }
                }
            }
        }
        &CompiledYieldDomain::VpuSubsetCompare {
            allow_pass,
            collect_staging_score,
        } => {
            if action.op == ActionOp::Pass {
                if !allow_pass
                    && st.mem_slots[MEM_ACTIVE_SUBSET].occupied
                    && st.mem_slots[MEM_ACTIVE_SUBSET].card_count == 1
                    && st.mem_slots[MEM_ACTIVE_SUBSET].tier == 0
                {
                    let target_key = st.mem_slots[MEM_ACTIVE_SUBSET].primary_key;
                    let target_shape = st.mem_slots[MEM_ACTIVE_SUBSET].shape_sig;
                    let mut elim_mask = 0u128;
                    for tid in 0..rule.num_types {
                        let ep = st.eff_rank[tid];
                        let is_wild = (st.wild_mask & (1u128 << tid)) != 0;
                        let can_beat_single = rule.spec.subset_patterns.iter().any(|pat| match &pat.kind {
                            SubsetPatternKind::AdjacencyChain {
                                len_min,
                                tuple_size,
                                step_delta,
                                max_rank,
                                pure_only,
                                attach,
                                ..
                            } => {
                                *step_delta == 0
                                    && *tuple_size == 1
                                    && *len_min <= 1
                                    && matches!(attach, AttachmentSpec::None)
                                    && ep <= *max_rank
                                    && (!*pure_only || !is_wild)
                                    && (pat.tier > 0
                                        || (ep > target_key
                                            && crate::pattern::encode_shape_sig(
                                                pat.id,
                                                1,
                                                1,
                                                AttachmentSpec::None,
                                            ) == target_shape))
                            }
                            SubsetPatternKind::UniformTupleScale {
                                min_len,
                                max_len,
                                max_rank,
                                tier_base,
                                ..
                            } => {
                                *min_len <= 1
                                    && *max_len >= 1
                                    && ep <= *max_rank
                                    && (*tier_base > 0
                                        || (ep > target_key
                                            && crate::pattern::encode_shape_sig(
                                                pat.id,
                                                1,
                                                1,
                                                AttachmentSpec::None,
                                            ) == target_shape))
                            }
                            SubsetPatternKind::ExactMultiset { required } => {
                                required.len() == 1
                                    && required[0] == (tid as u8, 1)
                                    && (pat.tier > 0 || i16::MAX > target_key)
                            }
                        });
                        if can_beat_single {
                            elim_mask |= 1u128 << tid;
                        }
                    }
                    elim_mask &= !st.locked_mask;
                    let hz = zone_seat_private(actor);
                    for idx in 0..(st.num_cards as usize) {
                        if st.instances[idx].zone_id == hz {
                            st.inst_feasible[idx] &= !elim_mask;
                            debug_assert!(
                                (st.inst_feasible[idx] & (1u128 << st.instances[idx].type_id))
                                    != 0,
                                "inst_feasible deduction falsely eliminated ground-truth card type {} (locked_mask=0x{:x})",
                                st.instances[idx].type_id,
                                st.locked_mask
                            );
                        }
                    }
                }
                st.consecutive_passes = st.consecutive_passes.saturating_add(1);
            } else {
                let src = zone_seat_private(actor);
                let mut lead_group = -1i16;
                for i in 0..(action.num_pairs as usize) {
                    let (tid, cnt) = action.pairs[i];
                    if i == 0 {
                        lead_group = rule.cards_rom[tid as usize].group;
                    }
                    if (st.reveal_emit_mask & (1u128 << tid)) != 0 {
                        st.partition_known_mask[actor as usize] = pub_all;
                    }
                    if collect_staging_score {
                        st.staging_score_acc +=
                            (rule.cards_rom[tid as usize].score as i32) * (cnt as i32);
                    }
                    move_cards_by_type_public(st, src, ZONE_PUBLIC, tid, cnt, pub_all);
                    if let Some(ev) = ev_cards.as_deref_mut() {
                        ev.push((tid, cnt));
                    }
                }
                st.emit_counts[actor as usize] = st.emit_counts[actor as usize].saturating_add(1);
                st.mem_slots[MEM_ACTIVE_SUBSET] = MemPlaySlot {
                    occupied: true,
                    owner_seat: actor,
                    tier: action.declared_tier,
                    primary_key: action.declared_key,
                    shape_sig: action.declared_shape,
                    lead_group,
                    card_count: action.total_cards,
                    single_type_id: action.pairs[0].0,
                };
                st.consecutive_passes = 0;
                st.ring_probe_tried = false;
            }
        }
        &CompiledYieldDomain::VpuPartitionTurn { .. } => match action.op {
            ActionOp::DeclarePartition => {}
            ActionOp::ExposeTuple => {
                let tid = action.pairs[0].0;
                move_cards_by_type_public(
                    st,
                    zone_seat_private(actor),
                    zone_seat_public(actor),
                    tid,
                    4,
                    pub_all,
                );
                if let Some(ev) = ev_cards.as_deref_mut() {
                    ev.push((tid, 4));
                }
            }
            ActionOp::TransferCards => {
                let tid = action.pairs[0].0;
                move_cards_by_type_public(st, zone_seat_private(actor), ZONE_PUBLIC, tid, 1, pub_all);
                if let Some(ev) = ev_cards.as_deref_mut() {
                    ev.push((tid, 1));
                }
                st.mem_slots[MEM_LAST_SINGLE] = MemPlaySlot {
                    occupied: true,
                    owner_seat: actor,
                    tier: 0,
                    primary_key: rule.spec.cards[tid as usize].rank,
                    shape_sig: 1,
                    lead_group: rule.spec.cards[tid as usize].group,
                    card_count: 1,
                    single_type_id: tid,
                };
                st.interrupt_card_type = tid;
            }
            _ => {}
        },
        &CompiledYieldDomain::VpuPartitionClaim { .. } => {
            let claimed_card = st.interrupt_card_type;
            st.last_action_op = action.op;
            st.last_action_actor = actor;
            st.last_action_tier = if action.op == ActionOp::DeclarePartition {
                (action.declared_key as u8).max(1)
            } else {
                action.declared_tier
            };
            st.last_action_param = action.param;
            match (action.op, action.param) {
                (ActionOp::DeclarePartition, _) => {
                    move_cards_by_type_public(
                        st,
                        ZONE_PUBLIC,
                        zone_seat_public(actor),
                        claimed_card,
                        1,
                        pub_all,
                    );
                }
                (ActionOp::ExposeTuple, 3) => {
                    move_cards_by_type_public(
                        st,
                        ZONE_PUBLIC,
                        zone_seat_public(actor),
                        claimed_card,
                        1,
                        pub_all,
                    );
                    move_cards_by_type_public(
                        st,
                        zone_seat_private(actor),
                        zone_seat_public(actor),
                        claimed_card,
                        3,
                        pub_all,
                    );
                }
                (ActionOp::ExposeTuple, 2) => {
                    move_cards_by_type_public(
                        st,
                        ZONE_PUBLIC,
                        zone_seat_public(actor),
                        claimed_card,
                        1,
                        pub_all,
                    );
                    move_cards_by_type_public(
                        st,
                        zone_seat_private(actor),
                        zone_seat_public(actor),
                        claimed_card,
                        2,
                        pub_all,
                    );
                }
                (ActionOp::ExposeTuple, 1) => {
                    move_cards_by_type_public(
                        st,
                        ZONE_PUBLIC,
                        zone_seat_public(actor),
                        claimed_card,
                        1,
                        pub_all,
                    );
                    for i in 0..(action.num_pairs as usize) {
                        let (tid, cnt) = action.pairs[i];
                        move_cards_by_type_public(
                            st,
                            zone_seat_private(actor),
                            zone_seat_public(actor),
                            tid,
                            cnt,
                            pub_all,
                        );
                    }
                }
                _ => {}
            }
        }
        &CompiledYieldDomain::VpuGroupTrickPlay { dominant_group } => {
            crate::machine_trick::apply_vpu_group_trick_play(
                rule,
                st,
                action,
                dominant_group,
                ev_cards,
            );
        }
        &CompiledYieldDomain::BoxItemTarget(bt_idx) => {
            let CompiledBoxTargetSpec {
                ref from_box,
                ref to_box,
                ref vis,
                ref rule_start,
                ref rule_len,
                ref out_card_var,
                ref out_target_var,
                ref out_subtarget_var,
                ..
            } = rule.compiled_box_targets[bt_idx as usize];
            let rules = &rule.compiled_target_rules[(*rule_start as usize)..((*rule_start as usize) + (*rule_len as usize))];
            if action.op == ActionOp::Pass || action.num_pairs == 0 {
                write_var_dest(rule, st, *out_card_var, -1, None, Some(actor));
                if let Some(tv) = *out_target_var {
                    write_var_dest(rule, st, tv, -1, None, Some(actor));
                }
                if let Some(sv) = *out_subtarget_var {
                    write_var_dest(rule, st, sv, -1, None, Some(actor));
                }
            } else {
                let tid = action.pairs[0].0;
                let tgt = if action.target_seat >= 0 {
                    (action.target_seat as u8).min(st.num_seats.saturating_sub(1))
                } else {
                    actor
                };
                write_var_dest(rule, st, *out_card_var, tid as i32, None, Some(actor));
                if let Some(tv) = *out_target_var {
                    write_var_dest(rule, st, tv, tgt as i32, None, Some(actor));
                }
                if let Some(sv) = *out_subtarget_var {
                    write_var_dest(rule, st, sv, action.param as i32, None, Some(actor));
                }
                st.emit_counts[actor as usize] = st.emit_counts[actor as usize].saturating_add(1);
                if (st.reveal_emit_mask & (1u128 << tid)) != 0 {
                    st.partition_known_mask[actor as usize] = pub_all;
                }
                if let Some(ev) = ev_cards.as_deref_mut() {
                    ev.push((tid, 1));
                }
                let (src_z, src_o) = resolve_box_addr(rule, st, *from_box, Some(actor));
                let (def_z, def_o) = resolve_box_addr(rule, st, *to_box, Some(actor));
                let def_kmask = resolve_vis_mask(st, *vis, src_o, def_o);
                let matched_rl = action
                    .declared_tier
                    .checked_sub(1)
                    .and_then(|ri| rules.get(ri as usize));
                if let Some(rl) = matched_rl.filter(|r| r.dest_box.is_some()) {
                    let dbox = rl.dest_box.unwrap();
                    let (custom_z, custom_o) = resolve_box_addr(rule, st, dbox, Some(tgt));
                    let custom_kmask = resolve_vis_mask(st, *vis, src_o, custom_o);
                    let crom = &rule.cards_rom[tid as usize];
                    let slot_site = match rl.dest_site {
                        SiteSource::Const(k) => k,
                        SiteSource::CardAttrCol(col) => read_card_rom_col(crom, col).max(0) as u16,
                        SiteSource::GlobalVar(r) => st.regs.get(r as usize).copied().unwrap_or(0).max(0) as u16,
                        SiteSource::Top => compute_dst_site_id(rule, st, custom_z, SiteSel::Top),
                        SiteSource::Bottom => 0,
                        SiteSource::Any => compute_dst_site_id(rule, st, custom_z, SiteSel::Any),
                    };
                    if rl.displace_existing_to_default {
                        for idx in 0..(st.num_cards as usize) {
                            if st.instances[idx].zone_id == custom_z && st.instances[idx].site_id == slot_site {
                                let disp_site = compute_dst_site_id(rule, st, def_z, SiteSel::Any);
                                move_inst_direct_public(st, idx, def_z, def_kmask);
                                st.instances[idx].site_id = disp_site;
                            }
                        }
                    }
                    for idx in 0..(st.num_cards as usize) {
                        if st.instances[idx].zone_id == src_z && st.instances[idx].type_id == tid {
                            move_inst_direct_public(st, idx, custom_z, custom_kmask);
                            st.instances[idx].site_id = slot_site;
                            break;
                        }
                    }
                } else {
                    let dst_site = compute_dst_site_id(rule, st, def_z, SiteSel::Any);
                    for idx in 0..(st.num_cards as usize) {
                        if st.instances[idx].zone_id == src_z && st.instances[idx].type_id == tid {
                            move_inst_direct_public(st, idx, def_z, def_kmask);
                            st.instances[idx].site_id = dst_site;
                            break;
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn step_player_yield(
    rule: &CompiledRule,
    st: &mut VmState,
    action: VmAction,
    schedule: &CompiledSchedule,
    domain: &CompiledYieldDomain,
    next_pc: u8,
    alt_pc: u8,
    ev_cards: Option<&mut Vec<(u8, u8)>>,
) {
    let actor = action.actor;
    match schedule {
        CompiledSchedule::Single(_) => {
            apply_yield_domain(rule, st, actor, action, domain, ev_cards);
            enter_block_public(rule, st, next_pc);
        }
        CompiledSchedule::SimultaneousAll => {
            apply_yield_domain(rule, st, actor, action, domain, ev_cards);
            st.barrier_pending_mask &= !(1u16 << actor);
            if st.barrier_pending_mask == 0 {
                enter_block_public(rule, st, next_pc);
            } else {
                st.current_seat = st.barrier_pending_mask.trailing_zeros() as u8;
            }
        }
        CompiledSchedule::PriorityInterrupt {
            origin_seat,
            push_return_pc,
        } => {
            st.interrupt_pending_mask &= !(1u16 << actor);
            if action.op != ActionOp::Pass {
                let n = st.num_seats.max(1);
                let orig = resolve_seat_ref_public(rule, st, *origin_seat);
                let cw_dist = (actor + n - orig) % n;
                let prio = (action.declared_tier.max(1)).saturating_mul(16) + (n - cw_dist);
                if prio > st.interrupt_best_prio {
                    st.interrupt_best_prio = prio;
                    st.interrupt_best_action = action;
                }
            }
            if st.interrupt_pending_mask != 0 {
                st.current_seat = st.interrupt_pending_mask.trailing_zeros() as u8;
            } else if st.interrupt_best_prio == 0 {
                st.pending_mode = PendingMode::Sequential;
                enter_block_public(rule, st, alt_pc);
            } else {
                let win_act = st.interrupt_best_action;
                let winner = win_act.actor;
                let saved_actor = st.interrupt_source_seat;
                st.pending_mode = PendingMode::Sequential;
                st.current_seat = winner;
                apply_yield_domain(rule, st, winner, win_act, domain, ev_cards);
                if *push_return_pc != BLOCK_HALT {
                    let d = st.frame_depth as usize;
                    if d < MAX_CALL_FRAMES {
                        st.frame_stack[d] = CallFrame {
                            return_pc: *push_return_pc,
                            saved_actor,
                            restore_actor: true,
                            pad: 0,
                        };
                        st.frame_depth += 1;
                    }
                }
                enter_block_public(rule, st, next_pc);
            }
        }
    }
}
