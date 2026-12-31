//! LLVM-Inspired 3-Pass VM Compiler (`RuleSpec -> Verified 64B Bytecode, 20B Card ROM & Static Box Tables`).
//!
//! - **Pass 1 (`pass1_verify_and_link_blocks`)**: Verifies `Card` dense indexing, `Zone` conservation,
//!   `Money` solvency invariants, `Pattern` card-ID bounds, unique `Block` labels, valid jump targets,
//!   and acyclic zero-step `GuardJump` paths, linking labels into `O(1)` program counter edges.
//! - **Pass 2 (`pass2_compute_probe` + flat `64B` `CompiledBlock` + `20B` `CompiledCardRom`)**: Emits
//!   cache-line-aligned `Copy` bytecode, static box topology tables, and canonical `|V|=1024` IR tokens.
//! - **Pass 3 (`pass3_lower_ir_ops` + `bytecode::verify_bytecode_static`)**: Emits inspectable `IrOp`s
//!   and runs the full Static Bytecode Verifier (bounds + non-yielding loop termination proof).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::ir::*;
use crate::state::{zone_global_box, zone_seat_box, ZONE_SOURCE};

pub const BLOCK_TRAP_NON_YIELDING: u8 = 254;
pub const BLOCK_HALT: u8 = u8::MAX;

/// Compact 20-byte `Copy` static card ROM row (zero `String` heap pointers on hot execution loops).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompiledCardRom {
    pub id: u8,
    pub count: u8,
    pub back_group: u8,
    pub pad: u8,
    pub coords: [i8; 2],
    pub group: i16,
    pub rank: i16,
    pub score: i16,
    pub attrs: [i16; 4],
}

#[inline(always)]
fn resolve_static_vis_mask(num_seats: u8, spec: BoxVisSpec, owner: Option<u8>) -> u16 {
    let pub_all = (1u16 << num_seats) - 1;
    match spec {
        BoxVisSpec::HiddenNone => 0,
        BoxVisSpec::OwnerOnly | BoxVisSpec::SharedPair => {
            owner.map_or(0, |s| (1u16 << s) & pub_all)
        }
        BoxVisSpec::PublicAll => pub_all,
        BoxVisSpec::SeatMask(m) => m & pub_all,
    }
}

/// Cache-line-aligned `Copy` schedule descriptor with pre-linked return PC (`BLOCK_HALT` = none).
#[derive(Clone, Copy, Debug)]
pub enum CompiledSchedule {
    Single(SeatRef),
    SimultaneousAll,
    PriorityInterrupt {
        origin_seat: SeatRef,
        push_return_pc: u8,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct CompiledBoardSiteSpec {
    pub target_box: BoxAddr,
    pub site_filter: SiteFilter,
    pub move_from_box: Option<BoxAddr>,
    pub move_from_site: SiteSel,
    pub displace_to_box: Option<BoxAddr>,
    pub allow_pass: bool,
    pub out_site_var: VarDest,
    pub vis: BoxVisSpec,
}

#[derive(Clone, Copy, Debug)]
pub struct CompiledBoxTargetSpec {
    pub from_box: BoxAddr,
    pub to_box: BoxAddr,
    pub vis: BoxVisSpec,
    pub allow_pass: bool,
    pub dynamic_attr_filter: Option<(u8, VarOperand)>,
    pub rule_start: u16,
    pub rule_len: u8,
    pub mask_slot: u8,
    pub has_site_occ_cond: bool,
    pub out_card_var: VarDest,
    pub out_target_var: Option<VarDest>,
    pub out_subtarget_var: Option<VarDest>,
}

/// Zero-heap `Copy` yield domain descriptor referencing flat side tables in `CompiledRule`.
#[derive(Clone, Copy, Debug)]
pub enum CompiledYieldDomain {
    IntRange {
        min_val: VarOperand,
        max_val: VarOperand,
        step_unit: i32,
        allow_pass: bool,
        out_var: VarDest,
    },
    DiscreteOptions {
        opt_start: u16,
        opt_len: u8,
        allow_pass: bool,
        instant_max_if_card_count: Option<(u8, u8)>,
        out_var: VarDest,
        out_tier_var: Option<VarDest>,
    },
    BoardSite(u16),
    VpuSubsetCompare {
        allow_pass: bool,
        collect_staging_score: bool,
    },
    VpuPartitionTurn {
        allow_quad_claim: bool,
    },
    VpuPartitionClaim {
        chain_groups_mask: u16,
        chain_next_seat_only: bool,
        allow_triplet_claim: bool,
        allow_quad_claim: bool,
    },
    VpuGroupTrickPlay {
        dominant_group: i16,
    },
    BoxItemTarget(u16),
}

#[derive(Clone, Copy, Debug)]
pub enum CompiledBlockKind {
    GuardJump {
        cond: GuardCond,
        set_pivot_on_true: Option<SeatRef>,
    },
    KeeperOp(KeeperMicroOp),
    RandomOp(RandomMicroOp),
    PlayerSelect {
        mode: PlayerScheduleMode,
        from_box: BoxAddr,
        to_box: BoxAddr,
        selector: ItemSelector,
        vis: BoxVisSpec,
        set_group_reg_from_last: Option<u8>,
        set_pivot_to: Option<SeatRef>,
        record_to_seat_mask_var: Option<u8>,
    },
    CallSub {
        restore_actor: bool,
    },
    RetSub,
    PlayerYield {
        schedule: CompiledSchedule,
        domain: CompiledYieldDomain,
    },
}

/// Contiguous L1-cache-friendly `Copy` RISC instruction (`<= 64` bytes, zero `String`, zero `Vec`).
#[derive(Clone, Copy, Debug)]
pub struct CompiledBlock {
    pub e0: u8,
    pub e1: u8,
    pub kind: CompiledBlockKind,
}

#[derive(Clone, Debug)]
pub struct CompiledRule {
    pub spec: RuleSpec,
    /// Pre-linked `(primary_next_pc, alt_else_pc)` for each `BlockSpec` (`BLOCK_HALT` terminates).
    pub block_edges: Vec<(u8, u8)>,
    /// Flat `Copy` RISC bytecode stream executed by `machine.rs` hot loops without AST pointer chasing.
    pub bytecode: Vec<CompiledBlock>,
    /// Flat `Copy` 20-byte card ROM array (zero `String` heap indirection on hot paths).
    pub cards_rom: [CompiledCardRom; MAX_TYPES],
    /// Static per-zone site capacities, ordering flags, and existence visibility masks (hoisted out of `VmState`).
    pub box_sites: [u16; MAX_ZONES],
    pub box_ordered: [bool; MAX_ZONES],
    pub box_vis_exist: [u16; MAX_ZONES],
    pub compiled_options: Vec<DiscreteOptionSpec>,
    pub compiled_board_sites: Vec<CompiledBoardSiteSpec>,
    pub compiled_box_targets: Vec<CompiledBoxTargetSpec>,
    pub compiled_target_rules: Vec<ItemTargetRule>,
    pub compiled_target_type_masks: Vec<[u32; MAX_TYPES]>,
    pub sorted_partition_patterns: Vec<PartitionPatternSpec>,
    pub lowered_ir: Vec<IrOp>,
    pub num_types: usize,
    pub total_cards: u16,
    pub expected_type_counts: [u8; MAX_TYPES],
    pub back_domain_masks: [u128; 16],
    pub all_types_mask: u128,
    pub distinct_groups: Vec<i16>,
    pub distinct_ranks: Vec<i16>,
    pub group_coord_mask: Vec<[u128; 32]>,
    pub any_coord_mask: [u128; 32],
    pub dyn_attr_regs_mask: u16,
    pub roll_seat_reg_bounds: [Option<(i32, i32)>; crate::state::MAX_SEAT_REGS],
    pub roll_global_reg_bounds: [Option<(i32, i32)>; MAX_REGS],
    pub roll_seat_reg_ranges: [Vec<(i32, i32)>; crate::state::MAX_SEAT_REGS],
    pub roll_global_reg_ranges: [Vec<(i32, i32)>; MAX_REGS],
    pub init_global_regs: [i32; MAX_REGS],
    pub init_seat_regs: [[i32; crate::state::MAX_SEAT_REGS]; MAX_SEATS],
    pub find_holder_global_card: [Option<u8>; MAX_REGS],
    pub seat_mask_public: bool,
    pub has_hidden_action_params: bool,
    pub checksum64: u64,
    pub canonical_ir_tokens: Vec<u16>,
    pub rule_probe: [f32; 16],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledBlockInfo {
    pub pc: u8,
    pub id: String,
    pub kind_tag: String,
    pub vpu_tag: Option<String>,
    pub primary_next: Option<u8>,
    pub alt_next: Option<u8>,
    pub summary: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RuleCompileReport {
    pub title: String,
    pub num_seats: u8,
    pub num_types: usize,
    pub total_cards: u16,
    pub num_blocks: usize,
    pub dyn_attr_regs_mask: u16,
    pub partition_mode: String,
    pub max_steps_guard: u16,
    pub canonical_token_len: usize,
    pub ugbc_stripped_bytes: usize,
    pub bytecode_checksum_hex: String,
    pub lowered_ir_ops: Vec<String>,
    pub money_mode_summary: String,
    pub rule_probe: [f32; 16],
    pub box_decls: Vec<BoxDecl>,
    pub cards_rom: Vec<CardDef>,
    pub blocks_summary: Vec<CompiledBlockInfo>,
}

impl CompiledRule {
    pub fn compile(spec: RuleSpec) -> Result<Self, String> {
        let (total_cards, block_edges) = Self::pass1_verify_and_link_blocks(&spec)?;

        let mut cards_rom = [CompiledCardRom::default(); MAX_TYPES];
        let mut expected_type_counts = [0u8; MAX_TYPES];
        let mut back_domain_masks = [0u128; 16];
        let mut all_types_mask = 0u128;
        let mut distinct_groups = Vec::new();
        let mut distinct_ranks = Vec::new();

        for (idx, c) in spec.cards.iter().enumerate() {
            cards_rom[idx] = CompiledCardRom {
                id: c.id,
                count: c.count,
                back_group: c.back_group,
                pad: 0,
                coords: c.coords,
                group: c.group,
                rank: c.rank,
                score: c.score,
                attrs: c.attrs,
            };
            expected_type_counts[idx] = c.count;
            let bit = 1u128 << idx;
            all_types_mask |= bit;
            let bgrp = (c.back_group as usize).min(15);
            back_domain_masks[bgrp] |= bit;

            if c.group >= 0 && !distinct_groups.contains(&c.group) {
                distinct_groups.push(c.group);
            }
            if !distinct_ranks.contains(&c.rank) {
                distinct_ranks.push(c.rank);
            }
        }
        distinct_groups.sort_unstable();
        distinct_ranks.sort_unstable();

        let pub_all = (1u16 << spec.num_seats) - 1;
        let mut box_sites = [1u16; MAX_ZONES];
        let mut box_ordered = [false; MAX_ZONES];
        let mut box_vis_exist = [pub_all; MAX_ZONES];
        box_ordered[ZONE_SOURCE as usize] = true;
        for b in &spec.setup.boxes {
            if b.per_seat {
                for s in 0..spec.num_seats {
                    let z = zone_seat_box(b.slot, s) as usize;
                    box_sites[z] = b.sites.max(1);
                    box_ordered[z] = b.ordered;
                    box_vis_exist[z] = resolve_static_vis_mask(spec.num_seats, b.vis_exist, Some(s));
                }
            } else {
                let z = zone_global_box(b.slot) as usize;
                box_sites[z] = b.sites.max(1);
                box_ordered[z] = b.ordered;
                box_vis_exist[z] = resolve_static_vis_mask(spec.num_seats, b.vis_exist, None);
            }
        }

        let mut group_coord_mask = vec![[0u128; 32]; distinct_groups.len().max(1)];
        let mut any_coord_mask = [0u128; 32];

        for c in &spec.cards {
            let bit = 1u128 << c.id;
            for &sc in &c.coords {
                if sc >= 0 && (sc as usize) < 32 {
                    any_coord_mask[sc as usize] |= bit;
                    if let Ok(g_idx) = distinct_groups.binary_search(&c.group) {
                        group_coord_mask[g_idx][sc as usize] |= bit;
                    }
                }
            }
        }

        let mut dyn_attr_regs_mask = 0u16;
        match &spec.wild_selector {
            WildSelector::MatchGroupAndRankReg { reg, .. }
            | WildSelector::MatchRankReg { reg } => {
                if (*reg as usize) < MAX_REGS {
                    dyn_attr_regs_mask |= 1u16 << *reg;
                }
            }
            _ => {}
        }
        if let RankRemap::MatchRankReg { reg, .. } = spec.rank_remap {
            if (reg as usize) < MAX_REGS {
                dyn_attr_regs_mask |= 1u16 << reg;
            }
        }
        if let GroupRemap::MergeToTarget {
            match_group_reg,
            match_rank_reg,
            ..
        } = &spec.group_remap
        {
            if let Some(r) = *match_group_reg {
                if (r as usize) < MAX_REGS {
                    dyn_attr_regs_mask |= 1u16 << r;
                }
            }
            if let Some(r) = *match_rank_reg {
                if (r as usize) < MAX_REGS {
                    dyn_attr_regs_mask |= 1u16 << r;
                }
            }
        }

        let mut init_global_regs = [0i32; MAX_REGS];
        for &(r, v) in &spec.setup.init_regs {
            if (r as usize) < MAX_REGS {
                init_global_regs[r as usize] = v;
            }
        }
        let mut init_seat_regs = [[0i32; crate::state::MAX_SEAT_REGS]; MAX_SEATS];
        for iv in &spec.setup.init_seat_vars {
            if (iv.reg as usize) >= crate::state::MAX_SEAT_REGS {
                continue;
            }
            match iv.target {
                SeatTarget::AllSeats => {
                    for s in 0..(spec.num_seats as usize).min(MAX_SEATS) {
                        init_seat_regs[s][iv.reg as usize] = iv.val;
                    }
                }
                SeatTarget::OneSeat(SeatRef::Fixed(fs)) => {
                    if (fs as usize) < (spec.num_seats as usize).min(MAX_SEATS) {
                        init_seat_regs[fs as usize][iv.reg as usize] = iv.val;
                    }
                }
                SeatTarget::OtherThan(SeatRef::Fixed(fs)) => {
                    for s in 0..(spec.num_seats as usize).min(MAX_SEATS) {
                        if s != (fs as usize) {
                            init_seat_regs[s][iv.reg as usize] = iv.val;
                        }
                    }
                }
                _ => {}
            }
        }

        let mut roll_seat_reg_bounds: [Option<(i32, i32)>; crate::state::MAX_SEAT_REGS] =
            [None; crate::state::MAX_SEAT_REGS];
        let mut roll_global_reg_bounds: [Option<(i32, i32)>; MAX_REGS] = [None; MAX_REGS];
        let mut roll_seat_reg_ranges: [Vec<(i32, i32)>; crate::state::MAX_SEAT_REGS] =
            std::array::from_fn(|_| Vec::new());
        let mut roll_global_reg_ranges: [Vec<(i32, i32)>; MAX_REGS] =
            std::array::from_fn(|_| Vec::new());
        let mut find_holder_global_card: [Option<u8>; MAX_REGS] = [None; MAX_REGS];
        let mut seat_mask_public = true;
        let mut has_hidden_action_params = false;

        for blk in &spec.blocks {
            match &blk.kind {
                BlockKind::RandomOp {
                    op:
                        RandomMicroOp::RollVar {
                            seat,
                            reg,
                            min_val,
                            max_val,
                            ..
                        },
                    ..
                } => {
                    let lo = (*min_val).min(*max_val);
                    let hi = (*min_val).max(*max_val);
                    if seat.is_some() {
                        if (*reg as usize) < crate::state::MAX_SEAT_REGS {
                            let r_idx = *reg as usize;
                            roll_seat_reg_bounds[r_idx] =
                                Some(match roll_seat_reg_bounds[r_idx] {
                                    Some((a, b)) => (a.min(lo), b.max(hi)),
                                    None => (lo, hi),
                                });
                            if !roll_seat_reg_ranges[r_idx].contains(&(lo, hi)) {
                                roll_seat_reg_ranges[r_idx].push((lo, hi));
                            }
                        }
                    } else if (*reg as usize) < MAX_REGS {
                        let r_idx = *reg as usize;
                        roll_global_reg_bounds[r_idx] =
                            Some(match roll_global_reg_bounds[r_idx] {
                                Some((a, b)) => (a.min(lo), b.max(hi)),
                                None => (lo, hi),
                            });
                        if !roll_global_reg_ranges[r_idx].contains(&(lo, hi)) {
                            roll_global_reg_ranges[r_idx].push((lo, hi));
                        }
                    }
                }
                BlockKind::KeeperOp {
                    op:
                        KeeperMicroOp::FindCardHolder {
                            card_id,
                            out_var: VarDest::GlobalVar(r),
                        },
                    ..
                } => {
                    if (*r as usize) < MAX_REGS {
                        find_holder_global_card[*r as usize] = Some(*card_id);
                    }
                }
                BlockKind::PlayerSelect {
                    mode,
                    vis,
                    record_to_seat_mask_var,
                    ..
                } => {
                    if record_to_seat_mask_var.is_some()
                        && (!matches!(vis, BoxVisSpec::PublicAll)
                            || matches!(mode, PlayerScheduleMode::SimultaneousAll))
                    {
                        seat_mask_public = false;
                    }
                }
                BlockKind::PlayerYield {
                    schedule, domain, ..
                } => {
                    if matches!(schedule, YieldSchedule::SimultaneousAll) {
                        has_hidden_action_params = true;
                    }
                    if let YieldDomain::BoardSite { vis, .. } = domain {
                        if !matches!(vis, BoxVisSpec::PublicAll) {
                            has_hidden_action_params = true;
                        }
                    }
                }
                _ => {}
            }
        }

        let rule_probe = Self::pass2_compute_probe(&spec, total_cards);
        let lowered_ir = Self::pass3_lower_ir_ops(&spec, &block_edges);

        let mut sorted_partition_patterns = spec.partition_patterns.clone();
        sorted_partition_patterns.sort_by_key(|p| std::cmp::Reverse(p.tier()));

        let label_to_pc: HashMap<&str, u8> = spec
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id.as_str(), i as u8))
            .collect();
        let mut bytecode = Vec::with_capacity(spec.blocks.len());
        let mut compiled_options = Vec::new();
        let mut compiled_board_sites = Vec::new();
        let mut compiled_box_targets = Vec::new();
        let mut compiled_target_rules = Vec::new();
        let mut compiled_target_type_masks: Vec<[u32; MAX_TYPES]> = Vec::new();

        for (pc, blk) in spec.blocks.iter().enumerate() {
            let (e0, e1) = block_edges[pc];
            let kind = match &blk.kind {
                BlockKind::GuardJump {
                    cond,
                    set_pivot_on_true,
                    ..
                } => CompiledBlockKind::GuardJump {
                    cond: *cond,
                    set_pivot_on_true: *set_pivot_on_true,
                },
                BlockKind::KeeperOp { op, .. } => CompiledBlockKind::KeeperOp(*op),
                BlockKind::RandomOp { op, .. } => CompiledBlockKind::RandomOp(*op),
                BlockKind::PlayerSelect {
                    mode,
                    from_box,
                    to_box,
                    selector,
                    vis,
                    set_group_reg_from_last,
                    set_pivot_to,
                    record_to_seat_mask_var,
                    ..
                } => CompiledBlockKind::PlayerSelect {
                    mode: *mode,
                    from_box: *from_box,
                    to_box: *to_box,
                    selector: *selector,
                    vis: *vis,
                    set_group_reg_from_last: *set_group_reg_from_last,
                    set_pivot_to: *set_pivot_to,
                    record_to_seat_mask_var: *record_to_seat_mask_var,
                },
                BlockKind::CallSub { restore_actor, .. } => CompiledBlockKind::CallSub {
                    restore_actor: *restore_actor,
                },
                BlockKind::RetSub { .. } => CompiledBlockKind::RetSub,
                BlockKind::PlayerYield {
                    schedule, domain, ..
                } => {
                    let c_sched = match schedule {
                        YieldSchedule::Single(sr) => CompiledSchedule::Single(*sr),
                        YieldSchedule::SimultaneousAll => CompiledSchedule::SimultaneousAll,
                        YieldSchedule::PriorityInterrupt {
                            origin_seat,
                            push_return_block,
                            ..
                        } => CompiledSchedule::PriorityInterrupt {
                            origin_seat: *origin_seat,
                            push_return_pc: push_return_block
                                .as_deref()
                                .and_then(|lbl| label_to_pc.get(lbl).copied())
                                .unwrap_or(BLOCK_HALT),
                        },
                    };
                    let c_dom = match domain {
                        &YieldDomain::IntRange {
                            min_val,
                            max_val,
                            step_unit,
                            allow_pass,
                            out_var,
                        } => CompiledYieldDomain::IntRange {
                            min_val,
                            max_val,
                            step_unit,
                            allow_pass,
                            out_var,
                        },
                        YieldDomain::DiscreteOptions {
                            options,
                            allow_pass,
                            instant_max_if_card_count,
                            out_var,
                            out_tier_var,
                        } => {
                            let opt_start = compiled_options.len() as u16;
                            let opt_len = options.len().min(255) as u8;
                            compiled_options.extend_from_slice(&options[..(opt_len as usize)]);
                            CompiledYieldDomain::DiscreteOptions {
                                opt_start,
                                opt_len,
                                allow_pass: *allow_pass,
                                instant_max_if_card_count: *instant_max_if_card_count,
                                out_var: *out_var,
                                out_tier_var: *out_tier_var,
                            }
                        }
                        &YieldDomain::BoardSite {
                            target_box,
                            site_filter,
                            move_from_box,
                            move_from_site,
                            displace_to_box,
                            allow_pass,
                            out_site_var,
                            vis,
                        } => {
                            let idx = compiled_board_sites.len() as u16;
                            compiled_board_sites.push(CompiledBoardSiteSpec {
                                target_box,
                                site_filter,
                                move_from_box,
                                move_from_site,
                                displace_to_box,
                                allow_pass,
                                out_site_var,
                                vis,
                            });
                            CompiledYieldDomain::BoardSite(idx)
                        }
                        &YieldDomain::VpuSubsetCompare {
                            allow_pass,
                            collect_staging_score,
                        } => CompiledYieldDomain::VpuSubsetCompare {
                            allow_pass,
                            collect_staging_score,
                        },
                        &YieldDomain::VpuPartitionTurn { allow_quad_claim } => {
                            CompiledYieldDomain::VpuPartitionTurn { allow_quad_claim }
                        }
                        &YieldDomain::VpuPartitionClaim {
                            chain_groups_mask,
                            chain_next_seat_only,
                            allow_triplet_claim,
                            allow_quad_claim,
                        } => CompiledYieldDomain::VpuPartitionClaim {
                            chain_groups_mask,
                            chain_next_seat_only,
                            allow_triplet_claim,
                            allow_quad_claim,
                        },
                        &YieldDomain::VpuGroupTrickPlay { dominant_group } => {
                            CompiledYieldDomain::VpuGroupTrickPlay { dominant_group }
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
                            let rule_start = compiled_target_rules.len() as u16;
                            let rule_len = rules.len().min(32) as u8;
                            let r_slice = &rules[..(rule_len as usize)];
                            compiled_target_rules.extend_from_slice(r_slice);
                            let mut tmask = [0u32; MAX_TYPES];
                            for idx_c in 0..spec.cards.len() {
                                let crom = &cards_rom[idx_c];
                                let mut m = 0u32;
                                for (ri, rl) in r_slice.iter().enumerate() {
                                    let ok = match rl.card_attr_eq {
                                        None => true,
                                        Some((col, want_v)) => {
                                            crate::machine_isa::read_card_rom_col(crom, col)
                                                == (want_v as i32)
                                        }
                                    };
                                    if ok {
                                        m |= 1u32 << ri;
                                    }
                                }
                                tmask[crom.id as usize] = m;
                            }
                            let mask_slot = compiled_target_type_masks.len().min(255) as u8;
                            compiled_target_type_masks.push(tmask);
                            let has_site_occ_cond = r_slice.iter().any(|rl| {
                                matches!(rl.target_cond, Some(TargetBoxCond::SiteOccupancy { .. }))
                            });
                            let bt_idx = compiled_box_targets.len() as u16;
                            compiled_box_targets.push(CompiledBoxTargetSpec {
                                from_box: *from_box,
                                to_box: *to_box,
                                vis: *vis,
                                allow_pass: *allow_pass,
                                dynamic_attr_filter: *dynamic_attr_filter,
                                rule_start,
                                rule_len,
                                mask_slot,
                                has_site_occ_cond,
                                out_card_var: *out_card_var,
                                out_target_var: *out_target_var,
                                out_subtarget_var: *out_subtarget_var,
                            });
                            CompiledYieldDomain::BoxItemTarget(bt_idx)
                        }
                    };
                    CompiledBlockKind::PlayerYield {
                        schedule: c_sched,
                        domain: c_dom,
                    }
                }
            };
            bytecode.push(CompiledBlock { e0, e1, kind });
        }

        let mut compiled = Self {
            num_types: spec.cards.len(),
            spec,
            block_edges,
            bytecode,
            cards_rom,
            box_sites,
            box_ordered,
            box_vis_exist,
            compiled_options,
            compiled_board_sites,
            compiled_box_targets,
            compiled_target_rules,
            compiled_target_type_masks,
            sorted_partition_patterns,
            lowered_ir,
            total_cards,
            expected_type_counts,
            back_domain_masks,
            all_types_mask,
            distinct_groups,
            distinct_ranks,
            group_coord_mask,
            any_coord_mask,
            dyn_attr_regs_mask,
            roll_seat_reg_bounds,
            roll_global_reg_bounds,
            roll_seat_reg_ranges,
            roll_global_reg_ranges,
            init_global_regs,
            init_seat_regs,
            find_holder_global_card,
            seat_mask_public,
            has_hidden_action_params,
            checksum64: 0,
            canonical_ir_tokens: Vec::new(),
            rule_probe,
        };
        let id_perm = crate::tokenizer::SymmetryPermuter::identity(&compiled);
        compiled.canonical_ir_tokens = crate::tokenizer::encode_static_prefix(&compiled, &id_perm);
        let ver_rep = crate::bytecode::verify_bytecode_static(&compiled)?;
        compiled.checksum64 = ver_rep.checksum64;
        Ok(compiled)
    }

    #[inline]
    pub fn to_ugbc_bytes(&self, strip_debug: bool) -> Result<Vec<u8>, String> {
        crate::bytecode::encode_ugbc_bytes(self, strip_debug)
    }

    #[inline]
    pub fn from_ugbc_bytes(bytes: &[u8]) -> Result<Self, String> {
        crate::bytecode::decode_ugbc_bytes(bytes)
    }

    /// Pass 1: Static Conservation, Reference Bounds & Basic-Block Control-Flow Linking.
    fn pass1_verify_and_link_blocks(spec: &RuleSpec) -> Result<(u16, Vec<(u8, u8)>), String> {
        if spec.num_seats < 2 || (spec.num_seats as usize) > MAX_SEATS {
            return Err(format!(
                "Pass1 Error: num_seats {} out of range 2..={}",
                spec.num_seats, MAX_SEATS
            ));
        }
        if spec.cards.is_empty() || spec.cards.len() > MAX_TYPES {
            return Err(format!(
                "Pass1 Error: cards count {} out of range 1..={}",
                spec.cards.len(),
                MAX_TYPES
            ));
        }
        if spec.max_steps_guard == 0 {
            return Err("Pass1 Error: max_steps_guard must be >= 1".into());
        }
        if spec.blocks.is_empty() || spec.blocks.len() > MAX_BLOCKS {
            return Err(format!(
                "Pass1 Error: blocks count {} out of range 1..={}",
                spec.blocks.len(),
                MAX_BLOCKS
            ));
        }

        if spec.money.ante < 0 {
            return Err(format!(
                "Pass1 Error: money.ante ({}) cannot be negative",
                spec.money.ante
            ));
        }
        if !spec.money.allow_negative && spec.money.initial_balance < spec.money.ante {
            return Err(format!(
                "Pass1 Error: initial_balance ({}) < ante ({}) in non-negative money mode",
                spec.money.initial_balance, spec.money.ante
            ));
        }

        let k_types = spec.cards.len();
        let mut total_cards = 0u16;
        for (idx, c) in spec.cards.iter().enumerate() {
            if c.id as usize != idx {
                return Err(format!(
                    "Pass1 Error: CardDef.id must be dense 0..K-1 (expected {}, got {})",
                    idx, c.id
                ));
            }
            if c.count == 0 {
                return Err(format!("Pass1 Error: CardDef '{}' has 0 count", c.label));
            }
            total_cards += c.count as u16;
        }
        if total_cards as usize > MAX_CARDS {
            return Err(format!(
                "Pass1 Error: total physical cards {} exceeds MAX_CARDS {}",
                total_cards, MAX_CARDS
            ));
        }

        let needed_setup = (spec.setup.deal_per_seat as u16) * (spec.num_seats as u16)
            + (spec.setup.aux0_cards as u16)
            + (spec.setup.aux1_cards as u16)
            + (spec.setup.source_tail_reserve as u16);
        if needed_setup > total_cards {
            return Err(format!(
                "Pass1 Error: setup requires {} cards (deal+aux0+aux1+tail_reserve), exceeding total cards {}",
                needed_setup, total_cards
            ));
        }

        match spec.setup.initial_actor {
            InitialActorPolicy::FixedSeat(s) if s >= spec.num_seats => {
                return Err(format!(
                    "Pass1 Error: FixedSeat({}) >= num_seats {}",
                    s, spec.num_seats
                ));
            }
            InitialActorPolicy::HolderOfCard(cid) if (cid as usize) >= k_types => {
                return Err(format!(
                    "Pass1 Error: HolderOfCard({}) >= card types {}",
                    cid, k_types
                ));
            }
            _ => {}
        }

        if let WildSelector::FixedIds(ids) = &spec.wild_selector {
            for &id in ids {
                if (id as usize) >= k_types {
                    return Err(format!(
                        "Pass1 Error: WildSelector card id {} >= card types {}",
                        id, k_types
                    ));
                }
            }
        }

        for pat in &spec.subset_patterns {
            if let SubsetPatternKind::ExactMultiset { required } = &pat.kind {
                if required.is_empty() {
                    return Err(format!(
                        "Pass1 Error: SubsetPattern '{}' ExactMultiset cannot be empty",
                        pat.name
                    ));
                }
                for &(cid, cnt) in required {
                    if (cid as usize) >= k_types || cnt == 0 {
                        return Err(format!(
                            "Pass1 Error: SubsetPattern '{}' invalid card ref ({}, {})",
                            pat.name, cid, cnt
                        ));
                    }
                }
            }
        }

        for ppat in &spec.partition_patterns {
            match ppat {
                PartitionPatternSpec::CoverSetPlusOneDup {
                    name, required_ids, ..
                }
                | PartitionPatternSpec::DisjointDomainCover {
                    name,
                    allowed_ids: required_ids,
                    ..
                } => {
                    for &cid in required_ids {
                        if (cid as usize) >= k_types {
                            return Err(format!(
                                "Pass1 Error: PartitionPattern '{}' card id {} >= {}",
                                name, cid, k_types
                            ));
                        }
                    }
                }
                _ => {}
            }
        }

        let mut label_map: HashMap<&str, u8> = HashMap::with_capacity(spec.blocks.len());
        for (pc, blk) in spec.blocks.iter().enumerate() {
            let trimmed = blk.id.trim();
            if trimmed.is_empty() || trimmed == "HALT" {
                return Err(format!(
                    "Pass1 Error: invalid block id '{}' at index {}",
                    blk.id, pc
                ));
            }
            if label_map.insert(trimmed, pc as u8).is_some() {
                return Err(format!("Pass1 Error: duplicate block id '{}'", trimmed));
            }
        }

        let resolve_target = |target: &str, from_id: &str| -> Result<u8, String> {
            if target == "HALT" {
                return Ok(BLOCK_HALT);
            }
            label_map.get(target).copied().ok_or_else(|| {
                format!(
                    "Pass1 Error: block '{}' jumps to undefined target block '{}'",
                    from_id, target
                )
            })
        };

        let check_seat_ref = |sr: SeatRef, ctx: &str| -> Result<(), String> {
            match sr {
                SeatRef::Fixed(s) if s >= spec.num_seats => {
                    return Err(format!(
                        "Pass1 Error in block '{}': SeatRef::Fixed({}) >= num_seats {}",
                        ctx, s, spec.num_seats
                    ));
                }
                SeatRef::FromGlobalVar(r) if (r as usize) >= MAX_REGS => {
                    return Err(format!(
                        "Pass1 Error in block '{}': SeatRef::FromGlobalVar({}) >= MAX_REGS {}",
                        ctx, r, MAX_REGS
                    ));
                }
                _ => {}
            }
            Ok(())
        };

        let mut edges = Vec::with_capacity(spec.blocks.len());
        for blk in &spec.blocks {
            let edge = match &blk.kind {
                BlockKind::GuardJump {
                    cond,
                    set_pivot_on_true,
                    then_block,
                    else_block,
                } => {
                    if let Some(sr) = *set_pivot_on_true {
                        check_seat_ref(sr, &blk.id)?;
                    }
                    match *cond {
                        GuardCond::SamePartitionGroup { a, b } => {
                            check_seat_ref(a, &blk.id)?;
                            check_seat_ref(b, &blk.id)?;
                        }
                        GuardCond::PartitionCardCountAtLeast { seat, card_id, .. }
                        | GuardCond::SeatCardCountAtLeast { seat, card_id, .. } => {
                            check_seat_ref(seat, &blk.id)?;
                            if (card_id as usize) >= k_types {
                                return Err(format!(
                                    "Pass1 Error in block '{}': guard card_id {} >= {}",
                                    blk.id, card_id, k_types
                                ));
                            }
                        }
                        GuardCond::RegAtLeast { reg, .. } => {
                            if (reg as usize) >= MAX_REGS {
                                return Err(format!(
                                    "Pass1 Error in block '{}': reg {} >= {}",
                                    blk.id, reg, MAX_REGS
                                ));
                            }
                        }
                        GuardCond::SeatVarAtLeast { seat, reg, .. } => {
                            check_seat_ref(seat, &blk.id)?;
                            if (reg as usize) >= crate::state::MAX_SEAT_REGS {
                                return Err(format!(
                                    "Pass1 Error in block '{}': seat_reg {} >= {}",
                                    blk.id,
                                    reg,
                                    crate::state::MAX_SEAT_REGS
                                ));
                            }
                        }
                        GuardCond::PriorOrderMinLen(_)
                        | GuardCond::CmpVars { .. }
                        | GuardCond::BoxSiteOccupied { .. } => {}
                    }
                    (
                        resolve_target(then_block, &blk.id)?,
                        resolve_target(else_block, &blk.id)?,
                    )
                }
                BlockKind::KeeperOp { op, next_block } => {
                    match op {
                        KeeperMicroOp::FindCardHolder { card_id, .. } => {
                            if (*card_id as usize) >= k_types {
                                return Err(format!(
                                    "Pass1 Error in block '{}': card_id {} >= {}",
                                    blk.id, card_id, k_types
                                ));
                            }
                        }
                        KeeperMicroOp::ConfigCardMask { card_ids, .. } => {
                            if let Some(mx) = card_ids.max_raw_id {
                                if (mx as usize) >= k_types {
                                    return Err(format!(
                                        "Pass1 Error in block '{}': mask card_id {} >= {}",
                                        blk.id, mx, k_types
                                    ));
                                }
                            }
                        }
                        _ => {}
                    }
                    (resolve_target(next_block, &blk.id)?, BLOCK_HALT)
                }
                BlockKind::RandomOp { op, next_block } => {
                    if let RandomMicroOp::PermutePartitions { role_groups, .. } = op {
                        if role_groups.len() != spec.num_seats as usize {
                            return Err(format!(
                                "Pass1 Error in block '{}': role_groups len {} != num_seats {}",
                                blk.id,
                                role_groups.len(),
                                spec.num_seats
                            ));
                        }
                    }
                    (resolve_target(next_block, &blk.id)?, BLOCK_HALT)
                }
                BlockKind::PlayerSelect {
                    mode,
                    set_pivot_to,
                    next_block,
                    ..
                } => {
                    if let PlayerScheduleMode::Single(sr) = *mode {
                        check_seat_ref(sr, &blk.id)?;
                    }
                    if let Some(sr) = *set_pivot_to {
                        check_seat_ref(sr, &blk.id)?;
                    }
                    (resolve_target(next_block, &blk.id)?, BLOCK_HALT)
                }
                BlockKind::CallSub {
                    target_block,
                    return_block,
                    ..
                } => (
                    resolve_target(target_block, &blk.id)?,
                    resolve_target(return_block, &blk.id)?,
                ),
                BlockKind::RetSub { fallback_block } => {
                    let fb = if fallback_block.is_empty() {
                        BLOCK_HALT
                    } else {
                        resolve_target(fallback_block, &blk.id)?
                    };
                    (fb, BLOCK_HALT)
                }
                BlockKind::PlayerYield {
                    schedule,
                    domain,
                    next_block,
                } => {
                    if let YieldDomain::DiscreteOptions {
                        options,
                        allow_pass,
                        instant_max_if_card_count,
                        ..
                    } = domain
                    {
                        if options.is_empty() && !*allow_pass {
                            return Err(format!(
                                "Pass1 Error in block '{}': DiscreteOptions cannot be empty without allow_pass",
                                blk.id
                            ));
                        }
                        if let Some((cid, _)) = *instant_max_if_card_count {
                            if (cid as usize) >= k_types {
                                return Err(format!(
                                    "Pass1 Error in block '{}': instant_max card_id {} >= {}",
                                    blk.id, cid, k_types
                                ));
                            }
                        }
                    }
                    let e0 = resolve_target(next_block, &blk.id)?;
                    let e1 = match schedule {
                        YieldSchedule::Single(sr) => {
                            check_seat_ref(*sr, &blk.id)?;
                            BLOCK_HALT
                        }
                        YieldSchedule::SimultaneousAll => BLOCK_HALT,
                        YieldSchedule::PriorityInterrupt {
                            origin_seat,
                            on_all_pass_block,
                            push_return_block,
                        } => {
                            check_seat_ref(*origin_seat, &blk.id)?;
                            if let Some(ret_b) = push_return_block {
                                let _ = resolve_target(ret_b, &blk.id)?;
                            }
                            resolve_target(on_all_pass_block, &blk.id)?
                        }
                    };
                    (e0, e1)
                }
            };
            edges.push(edge);
        }

        let is_readonly_zero_step = |k: &BlockKind| matches!(k, BlockKind::GuardJump { .. });
        for start_pc in 0..spec.blocks.len() {
            if is_readonly_zero_step(&spec.blocks[start_pc].kind) {
                let mut stack = vec![(start_pc as u8, [0u64; 4])];
                while let Some((cur, visited_mask)) = stack.pop() {
                    if cur == BLOCK_HALT {
                        continue;
                    }
                    let word = (cur as usize) >> 6;
                    let bit = 1u64 << ((cur as usize) & 63);
                    if (visited_mask[word] & bit) != 0 {
                        return Err(format!(
                            "Pass1 Error: cycle detected in zero-step blocks involving '{}'",
                            spec.blocks[cur as usize].id
                        ));
                    }
                    if is_readonly_zero_step(&spec.blocks[cur as usize].kind) {
                        let (t_pc, e_pc) = edges[cur as usize];
                        let mut next_mask = visited_mask;
                        next_mask[word] |= bit;
                        stack.push((t_pc, next_mask));
                        stack.push((e_pc, next_mask));
                    }
                }
            }
        }

        Ok((total_cards, edges))
    }

    #[inline(always)]
    pub fn compute_static_eff_rank(&self, type_id: usize, regs: &[i32; MAX_REGS]) -> i16 {
        self.compute_dynamic_group_and_rank(type_id, regs).1
    }

    #[inline]
    pub fn compute_dynamic_group_and_rank(
        &self,
        type_id: usize,
        regs: &[i32; MAX_REGS],
    ) -> (i16, i16) {
        let c = &self.cards_rom[type_id];
        let base_rank = match self.spec.rank_remap {
            RankRemap::None => c.rank,
            RankRemap::MatchRankReg { reg, mapped_rank } => {
                if c.rank as i32 == regs[reg as usize] {
                    mapped_rank
                } else {
                    c.rank
                }
            }
        };
        match &self.spec.group_remap {
            GroupRemap::None => (c.group, base_rank),
            GroupRemap::MergeToTarget {
                target_group,
                match_group_reg,
                match_rank_reg,
                fixed_ranks,
                group_rank_boost,
                fixed_rank_base,
                level_rank_base,
            } => {
                if c.group == *target_group {
                    return (*target_group, base_rank);
                }
                let in_grp = match_group_reg.is_some_and(|r| {
                    (r as usize) < MAX_REGS
                        && regs[r as usize] >= 0
                        && c.group as i32 == regs[r as usize]
                });
                let in_rnk = match_rank_reg
                    .is_some_and(|r| (r as usize) < MAX_REGS && c.rank as i32 == regs[r as usize]);
                if in_rnk {
                    (*target_group, *level_rank_base + i16::from(in_grp))
                } else if let Some(k) = fixed_ranks.iter().position(|&fr| fr == c.rank) {
                    (
                        *target_group,
                        *fixed_rank_base + (k as i16) * 2 + i16::from(in_grp),
                    )
                } else if in_grp {
                    (*target_group, c.rank + *group_rank_boost)
                } else {
                    (c.group, base_rank)
                }
            }
        }
    }

    /// Computes register-driven wildcard bitmask (before dynamic marker reveal).
    #[inline(always)]
    pub fn compute_base_wild_mask(&self, regs: &[i32; MAX_REGS]) -> u128 {
        match &self.spec.wild_selector {
            WildSelector::None => 0,
            WildSelector::FixedIds(ids) => {
                let mut m = 0u128;
                for &id in ids {
                    m |= 1u128 << id;
                }
                m
            }
            WildSelector::MatchGroupAndRankReg { group, reg } => {
                let target_rank = regs[*reg as usize] as i16;
                let mut m = 0u128;
                for tid in 0..self.num_types {
                    let c = &self.cards_rom[tid];
                    if c.group == *group && c.rank == target_rank {
                        m |= 1u128 << c.id;
                    }
                }
                m
            }
            WildSelector::MatchRankReg { reg } => {
                let target_rank = regs[*reg as usize] as i16;
                let mut m = 0u128;
                for tid in 0..self.num_types {
                    let c = &self.cards_rom[tid];
                    if c.rank == target_rank {
                        m |= 1u128 << c.id;
                    }
                }
                m
            }
        }
    }

    /// Pass 2: Compute 16-Dim Normalized Rule Feature Probe.
    fn pass2_compute_probe(spec: &RuleSpec, total_cards: u16) -> [f32; 16] {
        let mut p = [0.0f32; 16];
        let tot = (total_cards as f32).max(1.0);
        let dealt = (spec.setup.deal_per_seat as f32) * (spec.num_seats as f32);
        p[0] = spec.num_seats as f32 / 10.0;
        p[1] = tot / 384.0;
        p[2] = (spec.setup.deal_per_seat as f32) / tot;
        p[3] = ((tot - dealt).max(0.0)) / tot;
        p[4] = (spec.setup.aux1_cards as f32 + spec.setup.source_tail_reserve as f32) / tot;
        p[5] = spec.setup.shuffle_cluster_kappa as f32 / 255.0;
        p[6] = match (&spec.wild_selector, spec.setup.marker_wild) {
            (_, MarkerWildSpec::RevealSourceTopMatchRank { cyclic_next: true, .. }) => 8.0 / tot,
            (_, MarkerWildSpec::RevealSourceTopMatchRank { cyclic_next: false, .. }) => 4.0 / tot,
            (WildSelector::None, _) => 0.0,
            (WildSelector::FixedIds(v), _) => (v.len() as f32 * 4.0) / tot,
            (WildSelector::MatchGroupAndRankReg { .. }, _) => 2.0 / tot,
            (WildSelector::MatchRankReg { .. }, _) => 4.0 / tot,
        };
        p[7] = match spec.partition_mode {
            PartitionMode::Independent => 0.0,
            PartitionMode::AlternatingPairs => 0.5,
            PartitionMode::DynamicPivotVsRest => 1.0,
        };
        p[8] = (spec.subset_patterns.len() as f32) / 16.0;
        p[9] = (spec.partition_patterns.len() as f32) / 4.0;
        p[10] = if !spec.money.allow_negative { 1.0 } else { 0.0 };
        p[11] = if spec.money.cap_win_by_own_money { 1.0 } else { 0.0 };
        for blk in &spec.blocks {
            match &blk.kind {
                BlockKind::PlayerYield { domain, .. } => match domain {
                    YieldDomain::DiscreteOptions { .. } | YieldDomain::IntRange { .. } => {
                        p[12] = 1.0
                    }
                    YieldDomain::VpuSubsetCompare { .. }
                    | YieldDomain::VpuGroupTrickPlay { .. } => p[14] = 1.0,
                    YieldDomain::VpuPartitionTurn { .. }
                    | YieldDomain::VpuPartitionClaim { .. } => p[15] = 1.0,
                    _ => {}
                },
                BlockKind::PlayerSelect { .. } => p[13] = 1.0,
                _ => {}
            }
        }
        p
    }

    /// Pass 3: Lower Basic-Block Graph into flat inspectable `IrOp` stream.
    fn pass3_lower_ir_ops(spec: &RuleSpec, edges: &[(u8, u8)]) -> Vec<IrOp> {
        let mut ops = Vec::with_capacity(spec.blocks.len() * 2 + 2);
        ops.push(IrOp::MoneyInit {
            initial: spec.money.initial_balance,
            ante: spec.money.ante,
            ante_to_pot: spec.money.ante_to_pot,
            allow_negative: spec.money.allow_negative,
            cap_win_by_own_money: spec.money.cap_win_by_own_money,
            max_payout: spec.money.max_payout,
        });
        ops.push(IrOp::ZoneDeal {
            per_seat: spec.setup.deal_per_seat,
            aux0: spec.setup.aux0_cards,
            aux1: spec.setup.aux1_cards,
            source_tail_reserve: spec.setup.source_tail_reserve,
        });
        for (pc, blk) in spec.blocks.iter().enumerate() {
            ops.push(IrOp::BlockLabel {
                pc: pc as u8,
                id: blk.id.clone(),
            });
            let (e0, e1) = edges[pc];
            match &blk.kind {
                BlockKind::GuardJump { cond, .. } => ops.push(IrOp::BranchCond {
                    cond: format!("{:?}", cond),
                    then_pc: e0,
                    else_pc: e1,
                }),
                BlockKind::KeeperOp { op, .. } => ops.push(IrOp::KeeperMicroStep {
                    op: format!("{:?}", op),
                    next_pc: e0,
                }),
                BlockKind::RandomOp { op, .. } => ops.push(IrOp::RandomMicroStep {
                    op: format!("{:?}", op),
                    next_pc: e0,
                }),
                BlockKind::PlayerSelect { mode, .. } => ops.push(IrOp::PlayerSelectStep {
                    mode: format!("{:?}", mode),
                    next_pc: e0,
                }),
                BlockKind::CallSub { .. } => ops.push(IrOp::CallSubStep {
                    target_pc: e0,
                    return_pc: e1,
                }),
                BlockKind::RetSub { .. } => ops.push(IrOp::RetSubStep { fallback_pc: e0 }),
                BlockKind::PlayerYield {
                    schedule, domain, ..
                } => ops.push(IrOp::PlayerYieldStep {
                    schedule: format!("{:?}", schedule),
                    domain: format!("{:?}", domain),
                    next_pc: e0,
                }),
            }
        }
        ops
    }

    pub fn report(&self) -> RuleCompileReport {
        let lowered_ir_ops = self
            .lowered_ir
            .iter()
            .map(|op| match op {
                IrOp::MoneyInit {
                    initial,
                    ante,
                    ante_to_pot,
                    ..
                } => format!(
                    "Money.Init(init={}, ante={}, pot={})",
                    initial, ante, ante_to_pot
                ),
                IrOp::ZoneDeal {
                    per_seat,
                    aux0,
                    aux1,
                    source_tail_reserve,
                } => format!(
                    "Zone.Deal(per_seat={}, aux0={}, aux1={}, tail_reserve={})",
                    per_seat, aux0, aux1, source_tail_reserve
                ),
                IrOp::BlockLabel { pc, id } => format!("@B{}_{}:", pc, id),
                IrOp::BranchCond {
                    cond,
                    then_pc,
                    else_pc,
                } => format!("  Guard.Branch({}) ? B{} : B{}", cond, then_pc, else_pc),
                IrOp::KeeperMicroStep { op, next_pc } => {
                    format!("  Keeper.Op({}) -> B{}", op, next_pc)
                }
                IrOp::RandomMicroStep { op, next_pc } => {
                    format!("  Random.Op({}) -> B{}", op, next_pc)
                }
                IrOp::PlayerSelectStep { mode, next_pc } => {
                    format!("  Player.Select({}) -> B{}", mode, next_pc)
                }
                IrOp::CallSubStep {
                    target_pc,
                    return_pc,
                } => format!("  Frame.Call(B{}, ret=B{})", target_pc, return_pc),
                IrOp::RetSubStep { fallback_pc } => format!("  Frame.Ret(fb=B{})", fallback_pc),
                IrOp::PlayerYieldStep {
                    schedule,
                    domain,
                    next_pc,
                } => format!("  Player.Yield({}, {}) -> B{}", schedule, domain, next_pc),
            })
            .collect();

        let money_mode_summary = if self.spec.money.allow_negative {
            format!("Zero-Sum Score Mode (mult_cap={}x)", self.spec.money.mult_cap)
        } else {
            format!(
                "Bounded Ledger Mode (init={}, ante={}, cap_own={}, max_payout={:?}, mult_cap={}x)",
                self.spec.money.initial_balance,
                self.spec.money.ante,
                self.spec.money.cap_win_by_own_money,
                self.spec.money.max_payout,
                self.spec.money.mult_cap
            )
        };

        let blocks_summary = self
            .spec
            .blocks
            .iter()
            .enumerate()
            .map(|(pc, blk)| {
                let (e0, e1) = self.block_edges[pc];
                let primary_next = (e0 != BLOCK_HALT).then_some(e0);
                let alt_next = (e1 != BLOCK_HALT).then_some(e1);
                let (kind_tag, vpu_tag, summary) = match &blk.kind {
                    BlockKind::GuardJump { cond, .. } => {
                        ("GuardJump".to_string(), None, format!("{:?}", cond))
                    }
                    BlockKind::KeeperOp { op, .. } => {
                        ("KeeperOp".to_string(), None, format!("{:?}", op))
                    }
                    BlockKind::RandomOp { op, .. } => {
                        ("RandomOp".to_string(), None, format!("{:?}", op))
                    }
                    BlockKind::PlayerSelect { mode, .. } => {
                        ("PlayerSelect".to_string(), None, format!("{:?}", mode))
                    }
                    BlockKind::CallSub {
                        target_block,
                        return_block,
                        ..
                    } => (
                        "CallSub".to_string(),
                        None,
                        format!("call @{} (ret @{})", target_block, return_block),
                    ),
                    BlockKind::RetSub { fallback_block } => (
                        "RetSub".to_string(),
                        None,
                        if fallback_block.is_empty() {
                            "ret (halt on empty)".to_string()
                        } else {
                            format!("ret (fallback @{})", fallback_block)
                        },
                    ),
                    BlockKind::PlayerYield {
                        schedule, domain, ..
                    } => {
                        let vpu = match domain {
                            YieldDomain::VpuSubsetCompare { .. } => {
                                Some("VpuSubsetCompare".to_string())
                            }
                            YieldDomain::VpuPartitionTurn { .. } => {
                                Some("VpuPartitionTurn".to_string())
                            }
                            YieldDomain::VpuPartitionClaim { .. } => {
                                Some("VpuPartitionClaim".to_string())
                            }
                            YieldDomain::VpuGroupTrickPlay { .. } => {
                                Some("VpuGroupTrickPlay".to_string())
                            }
                            _ => None,
                        };
                        (
                            "PlayerYield".to_string(),
                            vpu,
                            format!("{:?} | {:?}", schedule, domain),
                        )
                    }
                };
                CompiledBlockInfo {
                    pc: pc as u8,
                    id: blk.id.clone(),
                    kind_tag,
                    vpu_tag,
                    primary_next,
                    alt_next,
                    summary,
                }
            })
            .collect();

        let ugbc_stripped_bytes = self
            .to_ugbc_bytes(true)
            .map(|b| b.len())
            .unwrap_or(0);
        let checksum = format!("0x{:016x}", self.checksum64);

        RuleCompileReport {
            title: self.spec.title.clone(),
            num_seats: self.spec.num_seats,
            num_types: self.num_types,
            total_cards: self.total_cards,
            num_blocks: self.spec.blocks.len(),
            dyn_attr_regs_mask: self.dyn_attr_regs_mask,
            partition_mode: format!("{:?}", self.spec.partition_mode),
            max_steps_guard: self.spec.max_steps_guard,
            canonical_token_len: self.canonical_ir_tokens.len(),
            ugbc_stripped_bytes,
            bytecode_checksum_hex: checksum,
            lowered_ir_ops,
            money_mode_summary,
            rule_probe: self.rule_probe,
            box_decls: self.spec.setup.boxes.clone(),
            cards_rom: self.spec.cards.clone(),
            blocks_summary,
        }
    }
}
