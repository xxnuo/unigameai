//! FOSG State Projection (`observe_state`), Mid-Game Hydration (`load_snapshot`), & Hidden Resampling.

use serde::{Deserialize, Serialize};

use crate::compiler::CompiledRule;
use crate::ir::*;
use crate::machine::{add_histogram, sub_histogram};
use crate::money::MoneyLedger;
use crate::simd_ops::FastRng;
use crate::state::*;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObservedCallFrame {
    pub depth: u8,
    pub return_pc: u8,
    pub return_block_id: String,
    pub saved_actor: u8,
    pub restore_actor: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlayerObservation {
    pub observer_seat: Option<u8>,
    pub phase_idx: u8,
    pub block_id: String,
    pub pending_mode: PendingMode,
    pub current_seat: u8,
    pub pivot_seat: u8,
    pub consecutive_passes: u8,
    pub frame_depth: u8,
    pub frame_stack: Vec<ObservedCallFrame>,
    pub step_count: u16,
    pub redeal_count: u8,
    pub indicator_label: Option<String>,
    pub global_mult: i32,
    pub seat_mult: Vec<i32>,
    pub team_id: Vec<u8>,
    pub money_balance: Vec<i64>,
    pub money_entry_cap: Vec<i64>,
    pub money_net_delta: Vec<i64>,
    pub money_pot: i64,
    pub money_rake: i64,
    pub stack: Vec<i64>,
    pub payoff_delta: Vec<i64>,
    pub play_counts: Vec<u16>,
    pub captured_points: Vec<i32>,
    pub trick_points_acc: i32,
    pub winner_team: i8,
    pub counters: Vec<i32>,
    pub mem_last_play: MemPlaySlot,
    pub mem_last_discard: MemPlaySlot,
    pub stock_remaining: u16,
    pub dead_pool_count: u16,
    pub public_box_sites: u16,
    pub bonus_cards: Vec<ObservedCard>,
    pub staging_cards: Vec<ObservedCard>,
    pub table_cards: Vec<ObservedCard>,
    pub extra_global_boxes: Vec<(u8, u16, Vec<ObservedCard>)>,
    pub seats: Vec<SeatObservation>,
    pub unknown_type_pool: Vec<(u8, String, u8)>,
    pub eff_ranks: Vec<i16>,
    pub eff_groups: Vec<i16>,
    pub wild_type_ids: Vec<u8>,
    pub conservation_ok: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObservedCard {
    pub inst_idx: u16,
    pub site_id: u16,
    pub known: bool,
    pub is_public_known_in_hand: bool,
    pub type_id: Option<u8>,
    pub label: String,
    pub suit: i16,
    pub eff_group: i16,
    pub eff_rank: i16,
    pub score: i16,
    pub is_wild: bool,
    pub known_mask: u16,
    pub feasible_count: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeatObservation {
    pub seat: u8,
    pub team: u8,
    pub seat_regs: [i32; MAX_SEAT_REGS],
    pub eliminated: bool,
    pub finished: bool,
    pub finish_rank: Option<u8>,
    pub hand_count: u16,
    pub seat_public_sites: u16,
    pub hand_cards: Vec<ObservedCard>,
    pub open_meld_cards: Vec<ObservedCard>,
    pub seat_slot2_cards: Vec<ObservedCard>,
    pub feasible_union_mask_hex: String,
    pub deduced_eliminated_labels: Vec<String>,
}

pub fn load_snapshot(rule: &CompiledRule, snap: &MidGameSnapshot) -> Result<VmState, String> {
    let n = rule.spec.num_seats;
    if snap.observer_seat >= n || snap.seat_private_totals.len() != n as usize {
        return Err("Invalid snapshot seat bounds".into());
    }
    let mut st = VmState::zeroed();
    st.num_seats = n;
    st.active_mask = (1u16 << n) - 1;
    st.step_dir = 1;

    let custom_bal = (snap.money_balances.len() == n as usize).then_some(snap.money_balances.as_slice());
    st.money = MoneyLedger::init(&rule.spec.money, n, custom_bal);
    if custom_bal.is_some() {
        for s in 0..(n as usize) {
            st.money.balance[s] = snap.money_balances[s];
            st.money.entry_cap[s] = snap.money_balances[s].max(0);
            st.money.net_delta[s] = 0;
        }
        st.money.pot = 0;
        st.money.rake_collected = 0;
    }
    st.money.global_mult = snap.global_mult.max(1);
    for (s, &m) in snap.seat_mult.iter().enumerate().take(n as usize) {
        st.money.seat_mult[s] = m.max(1);
    }
    for &(r, v) in rule.spec.setup.init_regs.iter().chain(snap.regs.iter()) {
        if (r as usize) < MAX_REGS {
            st.regs[r as usize] = v;
        }
    }

    let mut dummy_rng = FastRng::from_seed(snap.seed ^ 0x55AA_55AA);
    for tid in 0..rule.num_types {
        let (eg, er) = rule.compute_dynamic_group_and_rank(tid, &st.regs);
        st.eff_group[tid] = eg;
        st.eff_rank[tid] = er;
    }
    st.wild_mask = rule.compute_base_wild_mask(&st.regs);

    let mut rem_deck = rule.expected_type_counts;
    let pub_all = (1u16 << n) - 1;
    let mut inst_idx = 0usize;

    let emit_known = |st: &mut VmState, cur: &mut usize, rem: &mut [u8; MAX_TYPES], zone: u8, tid: u8, cnt: u8, kmask: u16| -> Result<(), String> {
        if (tid as usize) >= rule.num_types || rem[tid as usize] < cnt {
            return Err(format!("Snapshot card conservation violation on type {}", tid));
        }
        rem[tid as usize] -= cnt;
        let cdef = &rule.cards_rom[tid as usize];
        let feas = if kmask == pub_all { 1u128 << tid } else { rule.back_domain_masks[(cdef.back_group as usize).min(15)] };
        for _ in 0..cnt {
            st.instances[*cur] = CardInst {
                type_id: tid,
                zone_id: zone,
                back_group: cdef.back_group,
                order_idx: (*cur & 0xFF) as u8,
                known_mask: kmask,
                site_id: *cur as u16,
            };
            st.inst_feasible[*cur] = feas;
            add_histogram(st, zone, tid, 1);
            *cur += 1;
        }
        Ok(())
    };

    let obs_zone = zone_seat_private(snap.observer_seat);
    let mut placed = vec![0u16; n as usize];
    for &(tid, cnt) in &snap.observer_private_cards {
        emit_known(&mut st, &mut inst_idx, &mut rem_deck, obs_zone, tid, cnt, 1u16 << snap.observer_seat)?;
        placed[snap.observer_seat as usize] += cnt as u16;
    }
    if placed[snap.observer_seat as usize] != snap.seat_private_totals[snap.observer_seat as usize] {
        return Err("Observer private cards sum mismatch".into());
    }

    for (seat, cards) in &snap.public_known_in_private {
        if *seat >= n { continue; }
        if *seat == snap.observer_seat {
            for &(tid, mut cnt) in cards {
                for k_i in 0..inst_idx {
                    if cnt == 0 { break; }
                    if st.instances[k_i].zone_id == obs_zone && st.instances[k_i].type_id == tid && st.instances[k_i].known_mask != pub_all {
                        st.instances[k_i].known_mask = pub_all;
                        st.inst_feasible[k_i] = 1u128 << tid;
                        cnt -= 1;
                    }
                }
            }
        } else {
            for &(tid, cnt) in cards {
                emit_known(&mut st, &mut inst_idx, &mut rem_deck, zone_seat_private(*seat), tid, cnt, pub_all)?;
                placed[*seat as usize] += cnt as u16;
            }
        }
    }

    for &(tid, cnt) in &snap.public_zone_cards {
        emit_known(&mut st, &mut inst_idx, &mut rem_deck, ZONE_PUBLIC, tid, cnt, pub_all)?;
    }
    for (seat, cards) in &snap.seat_public_zones {
        if *seat < n {
            for &(tid, cnt) in cards {
                emit_known(&mut st, &mut inst_idx, &mut rem_deck, zone_seat_public(*seat), tid, cnt, pub_all)?;
            }
        }
    }

    let mut unseen_pool = Vec::with_capacity(MAX_CARDS);
    for tid in 0..rule.num_types {
        for _ in 0..rem_deck[tid] { unseen_pool.push(tid as u8); }
    }
    for i in (1..unseen_pool.len()).rev() {
        unseen_pool.swap(i, dummy_rng.next_bounded(i + 1));
    }

    let mut pool_cur = 0usize;
    for s in 0..n {
        if s == snap.observer_seat { continue; }
        let tot = snap.seat_private_totals[s as usize];
        if placed[s as usize] > tot { return Err("Public known exceeds private total".into()); }
        let need = (tot - placed[s as usize]) as usize;
        if pool_cur + need > unseen_pool.len() { return Err("Not enough unseen cards".into()); }
        let hz = zone_seat_private(s);
        for _ in 0..need {
            let tid = unseen_pool[pool_cur];
            pool_cur += 1;
            let cdef = &rule.cards_rom[tid as usize];
            st.instances[inst_idx] = CardInst {
                type_id: tid, zone_id: hz, back_group: cdef.back_group,
                order_idx: (inst_idx & 0xFF) as u8, known_mask: 1u16 << s,
                site_id: inst_idx as u16,
            };
            st.inst_feasible[inst_idx] = rule.back_domain_masks[(cdef.back_group as usize).min(15)];
            add_histogram(&mut st, hz, tid, 1);
            inst_idx += 1;
        }
        if tot == 0 {
            st.finished_mask |= 1u16 << s;
            st.finish_order[st.finish_count as usize] = s;
            st.finish_count += 1;
        }
    }

    let aux1_n = snap.aux1_hidden_count as usize;
    if pool_cur + aux1_n > unseen_pool.len() { return Err("Not enough unseen cards for aux1".into()); }
    for _ in 0..aux1_n {
        let tid = unseen_pool[pool_cur];
        pool_cur += 1;
        let cdef = &rule.cards_rom[tid as usize];
        st.instances[inst_idx] = CardInst {
            type_id: tid, zone_id: ZONE_AUX1, back_group: cdef.back_group,
            order_idx: (inst_idx & 0xFF) as u8, known_mask: 0,
            site_id: inst_idx as u16,
        };
        st.inst_feasible[inst_idx] = rule.back_domain_masks[(cdef.back_group as usize).min(15)];
        add_histogram(&mut st, ZONE_AUX1, tid, 1);
        inst_idx += 1;
    }

    let src_start = inst_idx as u16;
    while pool_cur < unseen_pool.len() {
        let tid = unseen_pool[pool_cur];
        pool_cur += 1;
        let cdef = &rule.cards_rom[tid as usize];
        st.instances[inst_idx] = CardInst {
            type_id: tid, zone_id: ZONE_SOURCE, back_group: cdef.back_group,
            order_idx: (inst_idx & 0xFF) as u8, known_mask: 0,
            site_id: inst_idx as u16,
        };
        st.inst_feasible[inst_idx] = rule.back_domain_masks[(cdef.back_group as usize).min(15)];
        add_histogram(&mut st, ZONE_SOURCE, tid, 1);
        inst_idx += 1;
    }

    st.num_cards = inst_idx as u16;
    st.source_cursor = src_start;
    st.source_end = (inst_idx.saturating_sub(rule.spec.setup.source_tail_reserve as usize).max(src_start as usize)) as u16;
    st.pivot_seat = snap.pivot_seat.min(n - 1);
    for (s, &g) in snap.partition_group.iter().enumerate().take(n as usize) {
        st.partition_group[s] = g;
        st.partition_known_mask[s] = pub_all;
    }
    st.block_pc = snap.block_pc.min((rule.spec.blocks.len() - 1) as u8);
    st.pending_mode = PendingMode::Sequential;
    st.current_seat = snap.current_seat.min(n - 1);
    st.rng_state = dummy_rng.next_u64() ^ 0xD1B5_4A32_D192_ED03;
    if let Some(lp) = snap.active_subset {
        st.mem_slots[MEM_ACTIVE_SUBSET] = lp;
    }
    Ok(st)
}

fn try_augment_slot(
    unknown_indices: &[u16],
    inst_feas_lookup: &[u128; MAX_CARDS],
    types: &mut [u8],
    cur_slot: usize,
    filled_len: usize,
    total_len: usize,
    visited: &mut [bool; MAX_CARDS],
) -> bool {
    let my_feas = inst_feas_lookup[unknown_indices[cur_slot] as usize];
    for rem_pos in filled_len..total_len {
        if (my_feas & (1u128 << types[rem_pos])) != 0 {
            types.swap(cur_slot, rem_pos);
            return true;
        }
    }
    for prev_slot in 0..filled_len {
        if prev_slot == cur_slot || visited[prev_slot] {
            continue;
        }
        if (my_feas & (1u128 << types[prev_slot])) != 0 {
            visited[prev_slot] = true;
            if try_augment_slot(
                unknown_indices,
                inst_feas_lookup,
                types,
                prev_slot,
                filled_len,
                total_len,
                visited,
            ) {
                types.swap(cur_slot, prev_slot);
                return true;
            }
        }
    }
    false
}

fn solve_bipartite_hidden_assignment(
    unknown_indices: &mut [u16],
    unknown_types: &mut [u8],
    inst_feas_lookup: &[u128; MAX_CARDS],
) -> bool {
    let u_len = unknown_indices.len();
    unknown_indices.sort_unstable_by_key(|&idx| inst_feas_lookup[idx as usize].count_ones());
    for slot_pos in 0..u_len {
        let feas = inst_feas_lookup[unknown_indices[slot_pos] as usize];
        let mut found = None;
        for cand_pos in slot_pos..u_len {
            if (feas & (1u128 << unknown_types[cand_pos])) != 0 {
                found = Some(cand_pos);
                break;
            }
        }
        if let Some(cp) = found {
            unknown_types.swap(slot_pos, cp);
        } else {
            let mut visited = [false; MAX_CARDS];
            visited[slot_pos] = true;
            if !try_augment_slot(
                unknown_indices,
                inst_feas_lookup,
                unknown_types,
                slot_pos,
                slot_pos,
                u_len,
                &mut visited,
            ) {
                return false;
            }
        }
    }
    true
}

#[inline]
fn sample_inclusive_i32(rng: &mut FastRng, lo: i32, hi: i32) -> i32 {
    let a = lo.min(hi) as i64;
    let b = lo.max(hi) as i64;
    let span = (b - a) as u64;
    if span == 0 {
        return a as i32;
    }
    if span < (usize::MAX as u64) {
        (a + (rng.next_bounded((span + 1) as usize) as i64)) as i32
    } else {
        let off = rng.next_u64() % span.saturating_add(1);
        (a + (off as i64)) as i32
    }
}

/// Zero-cheat FOSG / Belief-SG determinization (in-place on a copied `VmState`):
/// 1. Resamples all unobserved `CardInst`s with exact bipartite matching (MRV + Kuhn augmenting paths),
///    automatically falling back to `back_domain_masks` if an external snapshot carries conflicting
///    `inst_feasible` deductions, and strictly enforcing multiset particle conservation.
/// 2. Permutes unobserved `partition_group[s]` (conserving secret role counts).
/// 3. Re-rolls / recomputes / resets unobserved `seat_regs` and `regs` (zero hidden-register leakage).
/// 4. Forks an independent `rng_state` for future `RandomOp` Nature transitions.
fn resample_hidden_in_place(
    rule: &CompiledRule,
    cloned: &mut VmState,
    observer_seat: u8,
    rng: &mut FastRng,
) {
    let n_seats = cloned.num_seats as usize;
    let obs_clamped = if n_seats > 0 {
        observer_seat.min((n_seats - 1) as u8)
    } else {
        0
    };
    let obs_bit = 1u16 << obs_clamped;

    // 1. Hidden Card Instances (`known_mask & obs_bit == 0`)
    let mut unknown_indices = [0u16; MAX_CARDS];
    let mut unknown_types = [0u8; MAX_CARDS];
    let mut u_len = 0usize;

    for idx in 0..(cloned.num_cards as usize) {
        if (cloned.instances[idx].known_mask & obs_bit) == 0 {
            let z = cloned.instances[idx].zone_id;
            let t = cloned.instances[idx].type_id;
            sub_histogram(cloned, z, t, 1);
            unknown_indices[u_len] = idx as u16;
            unknown_types[u_len] = t;
            u_len += 1;
        }
    }
    for i in (1..u_len).rev() {
        unknown_types.swap(i, rng.next_bounded(i + 1));
    }

    if u_len > 0 {
        let matched = solve_bipartite_hidden_assignment(
            &mut unknown_indices[..u_len],
            &mut unknown_types[..u_len],
            &cloned.inst_feasible,
        );
        if !matched {
            // Fallback 1: relax conflicting external snapshot deductions back to `back_domain_masks`
            for &idx_u16 in &unknown_indices[..u_len] {
                let idx = idx_u16 as usize;
                let bgrp = (cloned.instances[idx].back_group as usize).min(15);
                let bmask = rule.back_domain_masks[bgrp];
                cloned.inst_feasible[idx] = if bmask != 0 {
                    bmask
                } else {
                    rule.all_types_mask
                };
            }
            for i in (1..u_len).rev() {
                unknown_types.swap(i, rng.next_bounded(i + 1));
            }
            let matched_back = solve_bipartite_hidden_assignment(
                &mut unknown_indices[..u_len],
                &mut unknown_types[..u_len],
                &cloned.inst_feasible,
            );
            if !matched_back {
                // Fallback 2: malformed external `back_group` metadata -> relax to `all_types_mask`
                for &idx_u16 in &unknown_indices[..u_len] {
                    cloned.inst_feasible[idx_u16 as usize] = rule.all_types_mask;
                }
                let ok_all = solve_bipartite_hidden_assignment(
                    &mut unknown_indices[..u_len],
                    &mut unknown_types[..u_len],
                    &cloned.inst_feasible,
                );
                assert!(ok_all, "all_types_mask bipartite assignment must succeed");
            }
        }
    }

    for slot_pos in 0..u_len {
        let inst_idx = unknown_indices[slot_pos] as usize;
        let tid = unknown_types[slot_pos];
        cloned.instances[inst_idx].type_id = tid;
        debug_assert!((cloned.inst_feasible[inst_idx] & (1u128 << tid)) != 0);
        let z = cloned.instances[inst_idx].zone_id;
        add_histogram(cloned, z, tid, 1);
    }

    // 2. Hidden Seat Partitions / Secret Roles (`partition_known_mask[s] & obs_bit == 0`)
    let mut hid_p_seats = [0usize; MAX_SEATS];
    let mut hp_len = 0usize;
    for s in 0..n_seats {
        if (cloned.partition_known_mask[s] & obs_bit) == 0 {
            hid_p_seats[hp_len] = s;
            hp_len += 1;
        }
    }
    for i in (1..hp_len).rev() {
        let j = rng.next_bounded(i + 1);
        cloned.partition_group.swap(hid_p_seats[i], hid_p_seats[j]);
    }

    // 3. Hidden Per-Seat & Global Variables (`seat_reg_vis` / `reg_vis`)
    for r in 0..MAX_SEAT_REGS {
        let mut hid_s = [0usize; MAX_SEATS];
        let mut hs_len = 0usize;
        for s in 0..n_seats {
            if (cloned.seat_reg_vis[s][r] & obs_bit) == 0 {
                hid_s[hs_len] = s;
                hs_len += 1;
            }
        }
        if hs_len == 0 {
            continue;
        }
        let ranges = &rule.roll_seat_reg_ranges[r];
        if !ranges.is_empty() {
            for &s in &hid_s[..hs_len] {
                let &(lo, hi) = &ranges[rng.next_bounded(ranges.len())];
                cloned.seat_regs[s][r] = sample_inclusive_i32(rng, lo, hi);
            }
        } else if let Some((lo, hi)) = rule.roll_seat_reg_bounds[r] {
            for &s in &hid_s[..hs_len] {
                cloned.seat_regs[s][r] = sample_inclusive_i32(rng, lo, hi);
            }
        } else if hs_len == 1 {
            // A single hidden opponent seat cannot be masked by permutation; reset to initial default!
            let s = hid_s[0];
            cloned.seat_regs[s][r] = rule.init_seat_regs[s][r];
        } else {
            for i in (1..hs_len).rev() {
                let j = rng.next_bounded(i + 1);
                let (sa, sb) = (hid_s[i], hid_s[j]);
                let tmp = cloned.seat_regs[sa][r];
                cloned.seat_regs[sa][r] = cloned.seat_regs[sb][r];
                cloned.seat_regs[sb][r] = tmp;
            }
        }
    }

    let mut need_refresh_dyn = false;
    for r in 0..MAX_REGS {
        if (cloned.reg_vis[r] & obs_bit) == 0 {
            let prev_val = cloned.regs[r];
            let ranges = &rule.roll_global_reg_ranges[r];
            let new_val = if !ranges.is_empty() {
                let &(lo, hi) = &ranges[rng.next_bounded(ranges.len())];
                sample_inclusive_i32(rng, lo, hi)
            } else if let Some((lo, hi)) = rule.roll_global_reg_bounds[r] {
                sample_inclusive_i32(rng, lo, hi)
            } else if let Some(cid) = rule.find_holder_global_card[r] {
                let mut found = cloned.pivot_seat as i32;
                if (cid as usize) < MAX_TYPES {
                    for s in 0..cloned.num_seats {
                        if cloned.zone_counts[zone_seat_private(s) as usize][cid as usize] > 0 {
                            found = s as i32;
                            break;
                        }
                    }
                }
                found
            } else {
                rule.init_global_regs[r]
            };
            cloned.regs[r] = new_val;
            if new_val != prev_val && (rule.dyn_attr_regs_mask & (1u16 << r)) != 0 {
                need_refresh_dyn = true;
            }
        }
    }
    if need_refresh_dyn {
        crate::machine::refresh_dynamic_attrs(rule, cloned);
    }

    // 4. Independent Future Nature PRNG Stream + Mandatory Conservation Assertion
    cloned.rng_state = rng.next_u64() ^ 0x9E37_79B9_7F4A_7C15;
    assert!(
        cloned.verify_conservation(&rule.expected_type_counts),
        "resample_hidden_for_observer violated particle conservation"
    );
}

/// Zero-cheat FOSG / Belief-SG determinization into a pre-allocated destination `VmState`
/// using active-prefix copy (`copy_active_into`) to avoid copying inactive `instances`/`inst_feasible` tails.
pub fn resample_hidden_into(
    rule: &CompiledRule,
    st: &VmState,
    observer_seat: u8,
    rng: &mut FastRng,
    dst: &mut VmState,
) {
    st.copy_active_into(dst);
    resample_hidden_in_place(rule, dst, observer_seat, rng);
}

/// Zero-cheat FOSG / Belief-SG determinization returning a newly constructed `VmState`.
pub fn resample_hidden_for_observer(
    rule: &CompiledRule,
    st: &VmState,
    observer_seat: u8,
    rng: &mut FastRng,
) -> VmState {
    let mut cloned = *st;
    resample_hidden_in_place(rule, &mut cloned, observer_seat, rng);
    cloned
}

/// Forks `num_worlds` particle states from `root` for Anytime IS-MCTS / Belief-SG search.
/// When `observer_seat` is `Some(s)`, each particle undergoes full zero-cheat FOSG determinization;
/// when `None`, clones the exact state with independent future Nature `rng_state` streams.
pub fn fork_determinized_worlds(
    rule: &CompiledRule,
    root: &VmState,
    observer_seat: Option<u8>,
    num_worlds: usize,
    seed: u64,
) -> Vec<VmState> {
    let mut rng = FastRng::from_seed(seed ^ 0xA5A5_5A5A_F0F0_0F0F);
    let obs_clamped = observer_seat.filter(|&s| s < root.num_seats);
    let mut out = vec![VmState::zeroed(); num_worlds];
    for (k, st_k) in out.iter_mut().enumerate() {
        match obs_clamped {
            Some(s) => resample_hidden_into(rule, root, s, &mut rng, st_k),
            None => root.copy_active_into(st_k),
        }
        st_k.rng_state ^= rng
            .next_u64()
            .wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    }
    out
}

pub fn observe_state(rule: &CompiledRule, st: &VmState, observer_seat: Option<u8>) -> PlayerObservation {
    let wild_mask = st.wild_mask;
    let pub_all = st.public_mask_all();

    let project_zone = |zone_id: u8| -> Vec<ObservedCard> {
        let mut list = Vec::new();
        let sites_cap = rule.box_sites[zone_id as usize];
        for idx in 0..(st.num_cards as usize) {
            let inst = &st.instances[idx];
            if inst.zone_id != zone_id { continue; }
            let visible = observer_seat.is_none_or(|s| (inst.known_mask & (1u16 << s)) != 0);
            if visible {
                let tid = inst.type_id as usize;
                let cdef = &rule.spec.cards[tid];
                list.push(ObservedCard {
                    inst_idx: idx as u16,
                    site_id: inst.site_id,
                    known: true,
                    is_public_known_in_hand: inst.known_mask == pub_all,
                    type_id: Some(inst.type_id),
                    label: cdef.label.clone(),
                    suit: cdef.group,
                    eff_group: st.eff_group[tid],
                    eff_rank: st.eff_rank[tid],
                    score: cdef.score,
                    is_wild: (wild_mask & (1u128 << inst.type_id)) != 0,
                    known_mask: inst.known_mask,
                    feasible_count: st.inst_feasible[idx].count_ones(),
                });
            } else {
                list.push(ObservedCard {
                    inst_idx: idx as u16,
                    site_id: inst.site_id,
                    known: false,
                    is_public_known_in_hand: false,
                    type_id: None,
                    label: "🂠 ?".into(),
                    suit: -1,
                    eff_group: -1,
                    eff_rank: -1,
                    score: 0,
                    is_wild: false,
                    known_mask: inst.known_mask,
                    feasible_count: st.inst_feasible[idx].count_ones(),
                });
            }
        }
        if sites_cap > 1 || rule.box_ordered[zone_id as usize] {
            list.sort_by(|a, b| a.site_id.cmp(&b.site_id).then_with(|| a.inst_idx.cmp(&b.inst_idx)));
        } else {
            list.sort_by(|a, b| match (a.type_id, b.type_id) {
                (Some(ta), Some(tb)) => st.eff_rank[tb as usize].cmp(&st.eff_rank[ta as usize]).then_with(|| ta.cmp(&tb)),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => a.inst_idx.cmp(&b.inst_idx),
            });
        }
        list
    };

    let mut unknown_counts = rule.expected_type_counts;
    if let Some(s) = observer_seat {
        let sbit = 1u16 << s;
        for inst in &st.instances[..(st.num_cards as usize)] {
            if (inst.known_mask & sbit) != 0 {
                unknown_counts[inst.type_id as usize] = unknown_counts[inst.type_id as usize].saturating_sub(1);
            }
        }
    } else {
        unknown_counts = [0; MAX_TYPES];
    }
    let unknown_type_pool: Vec<(u8, String, u8)> = (0..rule.num_types)
        .filter(|&t| unknown_counts[t] > 0)
        .map(|t| (t as u8, rule.spec.cards[t].label.clone(), unknown_counts[t]))
        .collect();

    let proj_team = |s: usize| -> u8 {
        match observer_seat {
            None => st.partition_group[s],
            Some(obs) => {
                if (st.partition_known_mask[s] & (1u16 << obs)) != 0 {
                    st.partition_group[s]
                } else {
                    255
                }
            }
        }
    };

    let mut seats = Vec::with_capacity(st.num_seats as usize);
    for s in 0..st.num_seats {
        let hz = zone_seat_private(s);
        let mz = zone_seat_public(s);
        let mut feas_union = 0u128;
        let mut has_hidden = false;
        for (idx, inst) in st.instances[..(st.num_cards as usize)].iter().enumerate() {
            if inst.zone_id == hz && inst.known_mask != pub_all {
                feas_union |= st.inst_feasible[idx];
                has_hidden = true;
            }
        }
        let mut deduced_eliminated_labels = Vec::new();
        if has_hidden {
            let elim = rule.all_types_mask & !feas_union;
            for tid in 0..rule.num_types {
                if (elim & (1u128 << tid)) != 0 {
                    deduced_eliminated_labels.push(rule.spec.cards[tid].label.clone());
                }
            }
        }
        let mut proj_sregs = st.seat_regs[s as usize];
        if let Some(obs) = observer_seat {
            let obit = 1u16 << obs;
            for r in 0..MAX_SEAT_REGS {
                if (st.seat_reg_vis[s as usize][r] & obit) == 0 {
                    proj_sregs[r] = i32::MIN;
                }
            }
        }
        let s2z = zone_seat_box(2, s);
        let is_fin = (st.finished_mask & (1u16 << s)) != 0;
        let fin_rank = is_fin.then(|| {
            st.finish_order[..(st.finish_count as usize)]
                .iter()
                .position(|&fs| fs == s)
                .map(|p| (p + 1) as u8)
                .unwrap_or(1)
        });
        seats.push(SeatObservation {
            seat: s,
            team: proj_team(s as usize),
            seat_regs: proj_sregs,
            eliminated: (st.eliminated_mask & (1u16 << s)) != 0,
            finished: is_fin,
            finish_rank: fin_rank,
            hand_count: st.zone_totals[hz as usize],
            seat_public_sites: rule.box_sites[mz as usize],
            hand_cards: project_zone(hz),
            open_meld_cards: project_zone(mz),
            seat_slot2_cards: project_zone(s2z),
            feasible_union_mask_hex: format!("0x{:032x}", feas_union),
            deduced_eliminated_labels,
        });
    }

    let n_usize = st.num_seats as usize;
    let indicator_label = (st.marker_type_id >= 0 && (st.marker_type_id as usize) < rule.spec.cards.len())
        .then(|| rule.spec.cards[st.marker_type_id as usize].label.clone());
    let block_id = rule.spec.blocks.get(st.block_pc as usize).map(|b| b.id.clone()).unwrap_or_else(|| "HALT".into());
    let money_bal = st.money.balance[..n_usize].to_vec();
    let money_delta = st.money.net_delta[..n_usize].to_vec();
    let team_id_vec: Vec<u8> = (0..n_usize).map(&proj_team).collect();
    let mut proj_gregs = st.regs.to_vec();
    if let Some(obs) = observer_seat {
        let obit = 1u16 << obs;
        for (r, slot) in proj_gregs.iter_mut().enumerate() {
            if (st.reg_vis[r] & obit) == 0 {
                *slot = i32::MIN;
            }
        }
    }

    let frame_stack: Vec<ObservedCallFrame> = (0..(st.frame_depth as usize).min(MAX_CALL_FRAMES))
        .map(|d| {
            let f = st.frame_stack[d];
            let ret_lbl = rule
                .spec
                .blocks
                .get(f.return_pc as usize)
                .map(|b| b.id.clone())
                .unwrap_or_else(|| "HALT".into());
            ObservedCallFrame {
                depth: d as u8,
                return_pc: f.return_pc,
                return_block_id: ret_lbl,
                saved_actor: f.saved_actor,
                restore_actor: f.restore_actor,
            }
        })
        .collect();

    let mut extra_global_boxes = Vec::new();
    for box_id in 6u8..=9u8 {
        let zid = zone_global_box(box_id);
        let sites_n = rule.box_sites[zid as usize];
        if st.zone_totals[zid as usize] > 0 || sites_n > 1 {
            extra_global_boxes.push((box_id, sites_n, project_zone(zid)));
        }
    }

    let eff_ranks = st.eff_rank[..rule.num_types].to_vec();
    let eff_groups = st.eff_group[..rule.num_types].to_vec();
    let wild_type_ids: Vec<u8> = (0..rule.num_types)
        .filter(|&t| (wild_mask & (1u128 << t)) != 0)
        .map(|t| t as u8)
        .collect();

    PlayerObservation {
        observer_seat, phase_idx: st.block_pc, block_id, pending_mode: st.pending_mode,
        current_seat: st.current_seat, pivot_seat: st.pivot_seat,
        consecutive_passes: st.consecutive_passes, frame_depth: st.frame_depth, frame_stack,
        step_count: st.step_count, redeal_count: st.redeal_count,
        indicator_label, global_mult: st.money.global_mult, seat_mult: st.money.seat_mult[..n_usize].to_vec(),
        team_id: team_id_vec, money_balance: money_bal.clone(),
        money_entry_cap: st.money.entry_cap[..n_usize].to_vec(), money_net_delta: money_delta.clone(),
        money_pot: st.money.pot, money_rake: st.money.rake_collected, stack: money_bal, payoff_delta: money_delta,
        play_counts: st.emit_counts[..n_usize].to_vec(), captured_points: st.captured_scores[..n_usize].to_vec(),
        trick_points_acc: st.staging_score_acc, winner_team: st.winning_group, counters: proj_gregs,
        mem_last_play: st.mem_slots[MEM_ACTIVE_SUBSET], mem_last_discard: st.mem_slots[MEM_LAST_SINGLE],
        stock_remaining: st.source_end.saturating_sub(st.source_cursor),
        dead_pool_count: st.zone_totals[ZONE_AUX1 as usize],
        public_box_sites: rule.box_sites[ZONE_PUBLIC as usize],
        bonus_cards: project_zone(ZONE_AUX0),
        staging_cards: project_zone(ZONE_STAGING),
        table_cards: project_zone(ZONE_PUBLIC),
        extra_global_boxes,
        seats, unknown_type_pool, eff_ranks, eff_groups, wild_type_ids,
        conservation_ok: st.verify_conservation(&rule.expected_type_counts),
    }
}

#[inline(always)]
fn fx_mix64(h: u64, word: u64) -> u64 {
    (h.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95)
}

#[inline(always)]
fn fx_mix128(h: u64, v: u128) -> u64 {
    fx_mix64(fx_mix64(h, v as u64), (v >> 64) as u64)
}

/// Pure deterministic 64-bit signature of a `VmAction` independent of candidate slice order
/// and canonicalized over `pairs[0..num_pairs]` multiset order (sorted ascending by `type_id`
/// on a zero-heap stack buffer, including `macro_bucket`).
#[inline]
pub fn action_signature(a: &VmAction) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64;
    let raw_n = (a.num_pairs as usize).min(a.pairs.len());
    let mut sorted_pairs = [(0u8, 0u8); 14];
    let mut merged_n = 0usize;
    let mut total_c = a.total_cards;

    if raw_n > 0 {
        let mut valid_n = 0usize;
        let mut sum_c = 0u8;
        for i in 0..raw_n {
            let (t, c) = a.pairs[i];
            if c > 0 {
                sorted_pairs[valid_n] = (t, c);
                valid_n += 1;
                sum_c = sum_c.saturating_add(c);
            }
        }
        if valid_n > 1 {
            sorted_pairs[..valid_n].sort_unstable_by_key(|&(t, _)| t);
        }
        for i in 0..valid_n {
            let (t, c) = sorted_pairs[i];
            if merged_n > 0 && sorted_pairs[merged_n - 1].0 == t {
                sorted_pairs[merged_n - 1].1 = sorted_pairs[merged_n - 1].1.saturating_add(c);
            } else {
                sorted_pairs[merged_n] = (t, c);
                merged_n += 1;
            }
        }
        if total_c == 0 {
            total_c = sum_c;
        }
    }

    let head0 = (a.op as u64)
        | ((a.macro_bucket as u64) << 8)
        | (((a.target_seat as u8) as u64) << 16)
        | ((a.declared_tier as u64) << 24)
        | (((a.declared_key as u16) as u64) << 32)
        | (((a.param as u16) as u64) << 48);
    let head1 = (a.declared_shape as u64)
        | ((merged_n as u64) << 32)
        | ((total_c as u64) << 40);
    h = fx_mix64(h, head0);
    h = fx_mix64(h, head1);
    for &(t, c) in &sorted_pairs[..merged_n] {
        h = fx_mix64(h, ((t as u64) << 8) | (c as u64));
    }
    h
}

/// Pure deterministic observer-projected 64-bit information-set hash for `actor`.
///
/// Covers all transition- and payoff-relevant observer-visible state (`rule.checksum64`,
/// full `frame_stack`, dynamic masks/attrs when visible, `finish_order`, `emit_counts`,
/// full `MoneyLedger`, complete `mem_slots`, all 9 `trick_*` fields, barrier/interrupt masks,
/// public `last_action_*`, seat-level `inst_feasible` deduction masks, and visible `seat_masks`)
/// while strictly preventing any side-channel leakage of hidden cards, hidden registers, or
/// unresolved `interrupt_best_prio / interrupt_best_action` claims, with zero 5 KB stack clearing.
pub fn compute_infoset_key(rule: &CompiledRule, st: &VmState, actor: u8) -> u64 {
    let n = (st.num_seats as usize).min(MAX_SEATS);
    let actor_clamped = if n > 0 { actor.min((n - 1) as u8) } else { 0 };
    let abit = 1u16 << actor_clamped;
    let pub_all = st.public_mask_all();
    let nt = rule.num_types.min(MAX_TYPES);

    let mut h = fx_mix64(0xcbf2_9ce4_8422_2325u64, rule.checksum64);

    // 1. Core automaton & turn-scheduler control words
    let f_depth = (st.frame_depth as usize).min(MAX_CALL_FRAMES);
    let fin_cnt = (st.finish_count as usize).min(n);
    let meta0 = (st.block_pc as u64)
        | ((actor_clamped as u64) << 8)
        | ((st.pending_mode as u64) << 16)
        | (((st.step_dir as u8) as u64) << 24)
        | ((st.pivot_seat as u64) << 32)
        | ((st.finished_mask as u64) << 40)
        | ((f_depth as u64) << 56);
    let meta1 = (st.active_mask as u64)
        | ((st.eliminated_mask as u64) << 16)
        | ((st.consecutive_passes as u64) << 32)
        | ((st.redeal_count as u64) << 40)
        | ((u64::from(st.ring_probe_tried)) << 48)
        | ((fin_cnt as u64) << 50)
        | (((st.winning_group as u8) as u64) << 56);
    let meta2 = (st.source_cursor as u64)
        | ((st.source_end as u64) << 16)
        | (((st.marker_type_id as u16) as u64) << 32);
    h = fx_mix64(h, meta0);
    h = fx_mix64(h, meta1);
    h = fx_mix64(h, meta2);

    // 2. Active Call / Interrupt Return Stack (`frame_stack[0..frame_depth]`)
    for d in 0..f_depth {
        let f = &st.frame_stack[d];
        let fw = (f.return_pc as u64)
            | ((f.saved_actor as u64) << 8)
            | ((u64::from(f.restore_actor)) << 16);
        h = fx_mix64(h, fw);
    }

    // 3. Card masks & dynamic runtime attributes (gated against hidden `dyn_attr_regs_mask` leakage!)
    h = fx_mix128(h, st.locked_mask);
    h = fx_mix128(h, st.reveal_emit_mask);
    let dyn_vis = (0..MAX_REGS).all(|r| {
        (rule.dyn_attr_regs_mask & (1u16 << r)) == 0 || (st.reg_vis[r] & abit) != 0
    });
    if dyn_vis {
        h = fx_mix64(h, 1);
        h = fx_mix128(h, st.wild_mask);
        for t in 0..nt {
            let attr_w = ((st.eff_rank[t] as u16) as u64)
                | (((st.eff_group[t] as u16) as u64) << 16);
            h = fx_mix64(h, attr_w);
        }
    } else {
        h = fx_mix64(h, 0);
    }

    // 4. Completion rank order & full MoneyLedger scalars
    for i in 0..fin_cnt {
        h = fx_mix64(h, st.finish_order[i] as u64);
    }
    h = fx_mix64(h, st.money.pot as u64);
    h = fx_mix64(h, st.money.rake_collected as u64);
    h = fx_mix64(
        h,
        ((st.money.global_mult as u32) as u64)
            | (((st.staging_score_acc as u32) as u64) << 32),
    );

    // 5. Per-seat accounting, emit counts, visible partition groups, visible `seat_regs` & visible `seat_masks`
    for s in 0..n {
        h = fx_mix64(h, st.money.balance[s] as u64);
        h = fx_mix64(h, st.money.net_delta[s] as u64);
        h = fx_mix64(h, st.money.entry_cap[s] as u64);
        h = fx_mix64(
            h,
            ((st.money.seat_mult[s] as u32) as u64)
                | (((st.captured_scores[s] as u32) as u64) << 32),
        );
        let vis_grp = if (st.partition_known_mask[s] & abit) != 0 {
            (st.partition_group[s] as u64) + 1
        } else {
            0
        };
        h = fx_mix64(h, ((st.emit_counts[s] as u64) << 16) | vis_grp);

        for r in 0..MAX_SEAT_REGS {
            let rv = if (st.seat_reg_vis[s][r] & abit) != 0 {
                (st.seat_regs[s][r] as i64 + 0x1_0000_0000) as u64
            } else {
                0xDEAD_BEEF
            };
            h = fx_mix64(h, rv);
        }

        if s == (actor_clamped as usize) || rule.seat_mask_public {
            h = fx_mix128(h, st.seat_masks[s]);
        } else {
            h = fx_mix64(h, 0xDEAD_5EA7);
        }
    }

    // 6. Global scalar registers (`reg_vis`-gated)
    for r in 0..MAX_REGS {
        let gv = if (st.reg_vis[r] & abit) != 0 {
            (st.regs[r] as i64 + 0x1_0000_0000) as u64
        } else {
            0xDEAD_CAFE
        };
        h = fx_mix64(h, gv);
    }

    // 7. Pattern memory slots (including `lead_group` and `single_type_id`, zero bitfield truncation)
    for ms in &st.mem_slots {
        if ms.occupied {
            let mw0 = 1u64
                | ((ms.owner_seat as u64) << 8)
                | ((ms.tier as u64) << 16)
                | (((ms.primary_key as u16) as u64) << 24)
                | (((ms.lead_group as u16) as u64) << 40)
                | ((ms.card_count as u64) << 56);
            let mw1 = (ms.shape_sig as u64) | ((ms.single_type_id as u64) << 32);
            h = fx_mix64(fx_mix64(h, mw0), mw1);
        } else {
            h = fx_mix64(h, 0);
        }
    }

    // 8. Trick-taking runtime state (all 9 public `trick_*` fields)
    let tw0 = (st.trick_plays_taken as u64)
        | ((st.trick_leader as u64) << 8)
        | (((st.trick_lead_group as u16) as u64) << 16)
        | ((st.trick_tuple_size as u64) << 32)
        | ((st.trick_chain_len as u64) << 40)
        | ((st.trick_card_count as u64) << 48)
        | ((st.trick_best_seat as u64) << 56);
    let tw1 = u64::from(st.trick_best_is_dom) | (((st.trick_best_key as u16) as u64) << 8);
    h = fx_mix64(fx_mix64(h, tw0), tw1);

    // 9. Barrier & PriorityInterrupt pending masks + strictly public `last_action_*`
    //    (NEVER mix unresolved `interrupt_best_prio` or `interrupt_best_action`!)
    let iw = (st.barrier_pending_mask as u64)
        | ((st.interrupt_pending_mask as u64) << 16)
        | ((st.interrupt_source_seat as u64) << 32)
        | ((st.interrupt_card_type as u64) << 40);
    h = fx_mix64(h, iw);

    if matches!(st.pending_mode, PendingMode::Sequential | PendingMode::Terminal) {
        if st.last_action_actor == actor_clamped || !rule.has_hidden_action_params {
            let lw = (st.last_action_op as u64)
                | ((st.last_action_actor as u64) << 8)
                | ((st.last_action_tier as u64) << 16)
                | (((st.last_action_param as u16) as u64) << 24);
            h = fx_mix64(h, lw);
        } else {
            let lw = (st.last_action_op as u64)
                | ((st.last_action_actor as u64) << 8)
                | (0xACAC_0000_0000u64);
            h = fx_mix64(h, lw);
        }
    } else {
        h = fx_mix64(h, 0xDEAD_AC70);
    }

    // 10. Non-empty zone visible/hidden particle projection & per-seat public `inst_feasible`
    //     deduction masks WITHOUT zeroing a `40 * 128 = 5,120 B` stack matrix!
    let nc = (st.num_cards as usize).min(MAX_CARDS);
    let mut hidden_by_zone = [0u16; MAX_ZONES];
    let mut vis_zone_mask = 0u64;
    let mut seat_feas_union = [0u128; MAX_SEATS];
    let mut seat_has_unpub = [false; MAX_SEATS];
    let mut ordered_vis = [0u32; MAX_CARDS];
    let mut ord_len = 0usize;

    for idx in 0..nc {
        let inst = &st.instances[idx];
        let z = inst.zone_id as usize;
        if z >= 4 && z < 4 + n && inst.known_mask != pub_all {
            let s = z - 4;
            seat_feas_union[s] |= st.inst_feasible[idx];
            seat_has_unpub[s] = true;
        }
        if (inst.known_mask & abit) != 0 {
            vis_zone_mask |= 1u64 << z;
            if rule.box_sites[z] > 1 || rule.box_ordered[z] {
                ordered_vis[ord_len] = ((z as u32) << 24)
                    | (((inst.site_id as u32) & 0xFFFF) << 8)
                    | (inst.type_id as u32);
                ord_len += 1;
            }
        } else {
            hidden_by_zone[z] += 1;
        }
    }

    if ord_len > 1 {
        ordered_vis[..ord_len].sort_unstable();
    }
    for &ow in &ordered_vis[..ord_len] {
        h = fx_mix64(h, ow as u64);
    }

    for s in 0..n {
        let elim = if seat_has_unpub[s] {
            rule.all_types_mask & !seat_feas_union[s]
        } else {
            0
        };
        h = fx_mix128(h, elim);
    }

    let mut mixed_counts = [0u8; MAX_TYPES];
    for z in 0..MAX_ZONES {
        if st.zone_totals[z] == 0 {
            continue;
        }
        let hid = hidden_by_zone[z];
        if hid > 0 {
            h = fx_mix64(h, ((z as u64) << 16) | (hid as u64));
        }
        if (vis_zone_mask & (1u64 << z)) == 0 {
            continue;
        }
        if hid == 0 {
            // Fast path (99% of active zones): every card in `z` is visible to `actor`,
            // so visible counts equal `st.zone_counts[z]` directly via `st.zone_presence[z]`!
            let mut pres = st.zone_presence[z];
            while pres != 0 {
                let t = pres.trailing_zeros() as usize;
                if t < nt {
                    let c = st.zone_counts[z][t];
                    if c > 0 {
                        h = fx_mix64(h, ((z as u64) << 24) | ((t as u64) << 8) | (c as u64));
                    }
                }
                pres &= pres - 1;
            }
        } else {
            // Mixed visible/hidden zone: zero only `[0..nt]` locally (`<= 128 B`)
            mixed_counts[..nt].fill(0);
            let z_u8 = z as u8;
            for idx in 0..nc {
                let inst = &st.instances[idx];
                if inst.zone_id == z_u8 && (inst.known_mask & abit) != 0 {
                    let t = inst.type_id as usize;
                    if t < nt {
                        mixed_counts[t] = mixed_counts[t].saturating_add(1);
                    }
                }
            }
            for (t, &c) in mixed_counts[..nt].iter().enumerate() {
                if c > 0 {
                    h = fx_mix64(h, ((z as u64) << 24) | ((t as u64) << 8) | (c as u64));
                }
            }
        }
    }
    h
}
