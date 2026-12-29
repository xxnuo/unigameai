//! Universal Zero-Prior Belief-Guided Information-Set Monte Carlo Tree Search (`IS-MCTS`).
//!
//! Implements the Anytime `0 ~ 9s` search architecture (`docs/02_unicardlm_and_search_spec.md` §3):
//! - **L0 Instant Move**: Immediately returns when `legal_actions.len() <= 1`.
//! - **Zero-Cheat Determinization & HyperPlay `ChoiceFactor` Weighting** (Schofield & Thielscher 2016):
//!   Forks `W` belief worlds strictly consistent with `observer_seat`'s `known_mask`, `public_feasible`
//!   deductions, hidden `partition_group` permutations, and hidden `RollVar` registers.
//! - **Anti-Strategy-Fusion `InfoSetKey` Merging** (Cowling et al. 2012):
//!   Hashes strictly the acting player's observable projection so hidden opponent particles never
//!   split tree nodes, selecting actions via scale-normalized availability-adjusted PUCT.
//! - **Pluggable `LeafEvaluator`**: Defaults to zero-allocation `step_fast` rollouts and accepts
//!   external neural root priors (`UniCardLM` Stage-1/2 policy) + `ArgmaxVal*` threshold protection.

use std::collections::HashMap;
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::compiler::CompiledRule;
use crate::machine::{legal_actions, new_episode, step_fast};
use crate::simd_ops::FastRng;
use crate::snapshot::resample_hidden_for_observer;
use crate::ir::{MAX_REGS, MAX_SEATS, MAX_ZONES};
use crate::state::{
    zone_seat_private, zone_seat_public, ActionOp, VmAction, VmState, MAX_SEAT_REGS, ZONE_PUBLIC,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IsMctsConfig {
    pub num_worlds: usize,
    pub simulations: u32,
    pub max_time_ms: Option<u64>,
    pub c_puct: f64,
    pub max_tree_depth: u16,
    pub max_rollout_steps: u32,
    pub prior_min_threshold: f32,
    pub use_choice_factor: bool,
    pub parallel: bool,
    pub seed: u64,
}

impl Default for IsMctsConfig {
    fn default() -> Self {
        Self {
            num_worlds: 32,
            simulations: 512,
            max_time_ms: Some(1500),
            c_puct: 1.25,
            max_tree_depth: 48,
            max_rollout_steps: 0,
            prior_min_threshold: 0.0,
            use_choice_factor: true,
            parallel: true,
            seed: 0x2026_1229_5EA2_C401,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchCandidateStat {
    pub action_index: usize,
    pub action: VmAction,
    pub visits: u32,
    pub avail_count: u32,
    pub visit_share: f32,
    pub expected_delta: f64,
    pub norm_q: f64,
    pub prior: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchReport {
    pub observer_seat: u8,
    pub best_action_index: usize,
    pub best_action: VmAction,
    pub tier_label: String,
    pub simulations_run: u32,
    pub worlds_sampled: u32,
    pub elapsed_ms: f64,
    pub sims_per_sec: f64,
    pub root_expected_delta: f64,
    pub candidates: Vec<SearchCandidateStat>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArenaReport {
    pub episodes: u32,
    pub search_seat: u8,
    pub wins: u32,
    pub draws: u32,
    pub losses: u32,
    pub win_rate: f64,
    pub mean_net_delta: f64,
    pub elapsed_ms: f64,
}

/// Pluggable leaf evaluator for IS-MCTS (fast native rollout or neural `Fast Leaf Head`).
pub trait LeafEvaluator: Sync {
    fn evaluate_leaf(
        &self,
        rule: &CompiledRule,
        state: &VmState,
        rng: &mut FastRng,
        scratch: &mut Vec<VmAction>,
    ) -> [f64; MAX_SEATS];
}

pub struct FastRolloutEvaluator {
    pub max_rollout_steps: u32,
}

impl LeafEvaluator for FastRolloutEvaluator {
    #[inline]
    fn evaluate_leaf(
        &self,
        rule: &CompiledRule,
        state: &VmState,
        rng: &mut FastRng,
        scratch: &mut Vec<VmAction>,
    ) -> [f64; MAX_SEATS] {
        let mut st = state.clone();
        let cap = if self.max_rollout_steps == 0 {
            rule.spec.max_steps_guard as u32
        } else {
            self.max_rollout_steps
        };
        let mut taken = 0u32;
        while !st.is_terminal() && taken < cap {
            legal_actions(rule, &st, scratch);
            if scratch.is_empty() {
                break;
            }
            let pick = pick_structural_rollout_action(&st, scratch, rng);
            let act = scratch[pick];
            let _ = step_fast(rule, &mut st, act, None);
            taken += 1;
        }
        extract_zero_sum_returns(&st)
    }
}

#[inline]
fn pick_structural_rollout_action(st: &VmState, actions: &[VmAction], rng: &mut FastRng) -> usize {
    if actions.len() <= 1 {
        return 0;
    }
    let actor = actions[0].actor;
    let hand_rem = st.zone_totals[zone_seat_private(actor) as usize];
    for (idx, a) in actions.iter().enumerate() {
        if a.op == ActionOp::DeclarePartition {
            return idx;
        }
        if a.op == ActionOp::EmitSubset && hand_rem > 0 && (a.total_cards as u16) == hand_rem {
            return idx;
        }
    }
    rng.next_bounded(actions.len())
}

#[inline]
fn extract_zero_sum_returns(st: &VmState) -> [f64; MAX_SEATS] {
    let mut out = [0.0f64; MAX_SEATS];
    let n = (st.num_seats as usize).clamp(1, MAX_SEATS);
    let mut sum = 0.0f64;
    for s in 0..n {
        let mut v = st.money.net_delta[s] as f64;
        if !st.is_terminal() {
            let hand_rem = st.zone_totals[zone_seat_private(s as u8) as usize] as f64;
            v += (st.captured_scores[s] as f64) * 0.01 - hand_rem * 0.005;
        }
        out[s] = v;
        sum += v;
    }
    let mean = sum / (n as f64);
    for slot in &mut out[..n] {
        *slot -= mean;
    }
    out
}

#[inline(always)]
fn fx_mix(h: u64, word: u64) -> u64 {
    (h.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95)
}

/// Canonical 64-bit signature of a `VmAction` independent of slice index across determinized worlds.
#[inline]
pub fn action_signature(a: &VmAction) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64;
    let head = (a.op as u64)
        | (((a.param as u16) as u64) << 8)
        | (((a.target_seat as u8) as u64) << 24)
        | ((a.declared_tier as u64) << 32)
        | (((a.declared_key as u16) as u64) << 40)
        | ((a.num_pairs as u64) << 56);
    h = fx_mix(h, head);
    h = fx_mix(h, a.declared_shape as u64);
    for i in 0..(a.num_pairs as usize) {
        let (t, c) = a.pairs[i];
        h = fx_mix(h, ((t as u64) << 8) | (c as u64));
    }
    h
}

/// Observer-projected 64-bit information-set hash for `actor` (strictly masks all hidden opponent state).
pub fn compute_infoset_key(rule: &CompiledRule, st: &VmState, actor: u8) -> u64 {
    let n = (st.num_seats as usize).min(MAX_SEATS);
    let abit = 1u16 << actor;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let meta = (st.block_pc as u64)
        | ((actor as u64) << 8)
        | ((st.pending_mode as u64) << 16)
        | (((st.step_dir as u8) as u64) << 24)
        | ((st.pivot_seat as u64) << 32)
        | ((st.finished_mask as u64) << 40)
        | ((st.frame_depth as u64) << 56);
    h = fx_mix(h, meta);
    h = fx_mix(
        h,
        (st.active_mask as u64)
            | ((st.consecutive_passes as u64) << 16)
            | ((st.money.global_mult as u64) << 32),
    );
    h = fx_mix(h, st.money.pot as u64);
    h = fx_mix(h, st.staging_score_acc as u64);

    for s in 0..n {
        h = fx_mix(h, st.money.balance[s] as u64);
        h = fx_mix(
            h,
            (st.money.seat_mult[s] as u64) | (((st.captured_scores[s] as u32) as u64) << 32),
        );
        let vis_grp = if (st.partition_known_mask[s] & abit) != 0 {
            (st.partition_group[s] as u64) + 1
        } else {
            0
        };
        h = fx_mix(h, vis_grp);
        for r in 0..MAX_SEAT_REGS {
            let rv = if (st.seat_reg_vis[s][r] & abit) != 0 {
                (st.seat_regs[s][r] as i64 + 0x1_0000_0000) as u64
            } else {
                0xDEAD_BEEF
            };
            h = fx_mix(h, rv);
        }
    }
    for r in 0..MAX_REGS {
        let gv = if (st.reg_vis[r] & abit) != 0 {
            (st.regs[r] as i64 + 0x1_0000_0000) as u64
        } else {
            0xDEAD_CAFE
        };
        h = fx_mix(h, gv);
    }
    for ms in &st.mem_slots {
        let mw = (u64::from(ms.occupied))
            | ((ms.owner_seat as u64) << 4)
            | ((ms.tier as u64) << 12)
            | (((ms.primary_key as u16) as u64) << 20)
            | (((ms.lead_group as u16) as u64) << 36)
            | ((ms.card_count as u64) << 52)
            | ((ms.single_type_id as u64) << 58);
        h = fx_mix(h, mw);
        h = fx_mix(h, ms.shape_sig as u64);
    }
    for z in 0..MAX_ZONES {
        h = fx_mix(h, st.zone_totals[z] as u64);
    }
    let priv_z = zone_seat_private(actor) as usize;
    for &c in &st.zone_counts[priv_z][..rule.num_types] {
        h = fx_mix(h, c as u64);
    }
    for &c in &st.zone_counts[ZONE_PUBLIC as usize][..rule.num_types] {
        h = fx_mix(h, c as u64);
    }
    for s in 0..n {
        let pz = zone_seat_public(s as u8) as usize;
        for &c in &st.zone_counts[pz][..rule.num_types] {
            h = fx_mix(h, c as u64);
        }
    }
    h
}

#[derive(Clone, Debug)]
struct EdgeStat {
    sig: u64,
    action: VmAction,
    prior: f32,
    visits: u32,
    avail: u32,
    weight_visits: f64,
    weight_avail: f64,
    value_sum: f64,
}

#[derive(Default)]
struct InfoSetNode {
    edges: Vec<EdgeStat>,
}

struct WorkerSummary {
    sims: u32,
    worlds: u32,
    root_edges: Vec<EdgeStat>,
}

/// Runs Anytime Belief-Guided IS-MCTS from `root_state` for `observer_seat`, optionally conditioned on
/// external neural action priors `root_priors` (aligned 1-to-1 with `legal_actions(rule, root_state)`).
pub fn search_ismcts_with_evaluator<E: LeafEvaluator>(
    rule: &CompiledRule,
    root_state: &VmState,
    observer_seat: u8,
    cfg: &IsMctsConfig,
    root_priors: Option<&[f32]>,
    evaluator: &E,
) -> SearchReport {
    let t0 = Instant::now();
    let mut root_legal = Vec::with_capacity(64);
    legal_actions(rule, root_state, &mut root_legal);
    assert!(
        !root_legal.is_empty(),
        "search_ismcts called on terminal or empty-action state"
    );

    let unif_p = 1.0f32 / (root_legal.len() as f32);
    let priors: Vec<f32> = match root_priors {
        Some(rp) if rp.len() == root_legal.len() => {
            let s: f32 = rp.iter().map(|&x| x.max(0.0)).sum();
            if s > 1e-8 {
                rp.iter().map(|&x| x.max(0.0) / s).collect()
            } else {
                vec![unif_p; root_legal.len()]
            }
        }
        _ => vec![unif_p; root_legal.len()],
    };

    if root_legal.len() == 1 || cfg.simulations == 0 {
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let only = root_legal[0];
        return SearchReport {
            observer_seat,
            best_action_index: 0,
            best_action: only,
            tier_label: "L0_INSTANT".to_string(),
            simulations_run: 0,
            worlds_sampled: 1,
            elapsed_ms,
            sims_per_sec: 0.0,
            root_expected_delta: 0.0,
            candidates: vec![SearchCandidateStat {
                action_index: 0,
                action: only,
                visits: 1,
                avail_count: 1,
                visit_share: 1.0,
                expected_delta: 0.0,
                norm_q: 0.0,
                prior: 1.0,
            }],
        };
    }

    let root_sigs: Vec<u64> = root_legal.iter().map(action_signature).collect();
    let total_sims = cfg.simulations.max(1);
    let total_worlds = cfg.num_worlds.max(1);
    let n_workers = if cfg.parallel && total_sims >= 64 {
        rayon::current_num_threads().clamp(1, 16).min(total_worlds).min((total_sims / 16) as usize).max(1)
    } else {
        1
    };

    let run_worker = |w_idx: usize| -> WorkerSummary {
        let sims_quota = (total_sims as usize / n_workers)
            + usize::from(w_idx < (total_sims as usize % n_workers));
        let worlds_quota = (total_worlds / n_workers)
            + usize::from(w_idx < (total_worlds % n_workers));
        let w_count = worlds_quota.max(1);
        let mut rng = FastRng::from_seed(
            cfg.seed
                .wrapping_add((w_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ root_state.rng_state,
        );

        let mut worlds = Vec::with_capacity(w_count);
        let mut weights = Vec::with_capacity(w_count);
        let mut scratch = Vec::with_capacity(64);

        for _ in 0..w_count {
            let det = resample_hidden_for_observer(rule, root_state, observer_seat, &mut rng);
            let w = if cfg.use_choice_factor {
                legal_actions(rule, &det, &mut scratch);
                1.0f64 / (scratch.len().max(1) as f64)
            } else {
                1.0f64
            };
            worlds.push(det);
            weights.push(w);
        }
        let w_mean = weights.iter().sum::<f64>() / (w_count as f64);
        if w_mean > 1e-12 {
            for w in &mut weights {
                *w /= w_mean;
            }
        }

        let root_key = compute_infoset_key(rule, &worlds[0], worlds[0].current_seat);
        let mut table: HashMap<u64, InfoSetNode> = HashMap::with_capacity(sims_quota * 2 + 16);
        let mut root_node = InfoSetNode {
            edges: root_legal
                .iter()
                .zip(root_sigs.iter())
                .zip(priors.iter())
                .map(|((&act, &sig), &pr)| EdgeStat {
                    sig,
                    action: act,
                    prior: pr,
                    visits: 0,
                    avail: 0,
                    weight_visits: 0.0,
                    weight_avail: 0.0,
                    value_sum: 0.0,
                })
                .collect(),
        };

        let mut scale = (rule.spec.money.ante.max(10) as f64).max(1.0);
        let mut done_sims = 0u32;
        let mut path: Vec<(u64, usize, u8)> = Vec::with_capacity(cfg.max_tree_depth as usize + 2);

        for sim_i in 0..sims_quota {
            if (sim_i & 15) == 15 {
                if let Some(limit_ms) = cfg.max_time_ms {
                    if t0.elapsed().as_millis() as u64 >= limit_ms {
                        break;
                    }
                }
            }
            let pidx = sim_i % w_count;
            let pw = weights[pidx];
            let mut st = worlds[pidx].clone();
            st.rng_state ^= rng.next_u64() | 1;
            path.clear();

            let mut depth = 0u16;
            let mut expanded_leaf = false;
            while !st.is_terminal() && depth < cfg.max_tree_depth {
                legal_actions(rule, &st, &mut scratch);
                if scratch.is_empty() {
                    break;
                }
                let actor = st.current_seat;
                let key = if depth == 0 {
                    root_key
                } else {
                    compute_infoset_key(rule, &st, actor)
                };
                let node = if depth == 0 {
                    &mut root_node
                } else {
                    table.entry(key).or_default()
                };

                let inv_leg = 1.0f32 / (scratch.len() as f32);
                let mut best_eidx = 0usize;
                let mut best_score = f64::NEG_INFINITY;
                let mut had_unvisited = false;

                for &cand in &scratch {
                    let csig = action_signature(&cand);
                    let eidx = if let Some(pos) = node.edges.iter().position(|e| e.sig == csig) {
                        pos
                    } else {
                        let pos = node.edges.len();
                        node.edges.push(EdgeStat {
                            sig: csig,
                            action: cand,
                            prior: inv_leg,
                            visits: 0,
                            avail: 0,
                            weight_visits: 0.0,
                            weight_avail: 0.0,
                            value_sum: 0.0,
                        });
                        pos
                    };
                    let edge = &mut node.edges[eidx];
                    edge.avail += 1;
                    edge.weight_avail += pw;

                    let q_norm = if edge.weight_visits > 1e-9 {
                        (edge.value_sum / edge.weight_visits) / scale
                    } else {
                        had_unvisited = true;
                        0.0
                    };
                    let u_term = cfg.c_puct
                        * (edge.prior as f64)
                        * edge.weight_avail.max(1.0).sqrt()
                        / (1.0 + edge.weight_visits);
                    let tie_jitter = (rng.next_u64() & 0xFFFF) as f64 * 1e-11;
                    let score = q_norm + u_term + tie_jitter;
                    if score > best_score {
                        best_score = score;
                        best_eidx = eidx;
                    }
                }

                let chosen_act = node.edges[best_eidx].action;
                let was_new = node.edges[best_eidx].visits == 0;
                path.push((key, best_eidx, actor));
                let _ = step_fast(rule, &mut st, chosen_act, None);
                depth += 1;
                if was_new && had_unvisited {
                    expanded_leaf = true;
                    break;
                }
            }

            let leaf_returns = if st.is_terminal() {
                extract_zero_sum_returns(&st)
            } else {
                let _ = expanded_leaf;
                evaluator.evaluate_leaf(rule, &st, &mut rng, &mut scratch)
            };

            for &rv in &leaf_returns[..(st.num_seats as usize)] {
                let av = rv.abs();
                if av > scale {
                    scale = av;
                }
            }

            for &(key, eidx, actor) in &path {
                let edge = if key == root_key && eidx < root_node.edges.len() {
                    &mut root_node.edges[eidx]
                } else if let Some(n) = table.get_mut(&key) {
                    &mut n.edges[eidx]
                } else {
                    continue;
                };
                edge.visits += 1;
                edge.weight_visits += pw;
                edge.value_sum += pw * leaf_returns[actor as usize];
            }
            done_sims += 1;
        }

        WorkerSummary {
            sims: done_sims,
            worlds: w_count as u32,
            root_edges: root_node.edges,
        }
    };

    let summaries: Vec<WorkerSummary> = if n_workers > 1 {
        (0..n_workers).into_par_iter().map(run_worker).collect()
    } else {
        vec![run_worker(0)]
    };

    let mut agg_edges: Vec<EdgeStat> = root_legal
        .iter()
        .zip(root_sigs.iter())
        .zip(priors.iter())
        .map(|((&act, &sig), &pr)| EdgeStat {
            sig,
            action: act,
            prior: pr,
            visits: 0,
            avail: 0,
            weight_visits: 0.0,
            weight_avail: 0.0,
            value_sum: 0.0,
        })
        .collect();

    let mut total_done_sims = 0u32;
    let mut total_sampled_worlds = 0u32;
    let mut global_scale = (rule.spec.money.ante.max(10) as f64).max(1.0);

    for sum in summaries {
        total_done_sims += sum.sims;
        total_sampled_worlds += sum.worlds;
        for (i, e) in sum.root_edges.into_iter().take(agg_edges.len()).enumerate() {
            agg_edges[i].visits += e.visits;
            agg_edges[i].avail += e.avail;
            agg_edges[i].weight_visits += e.weight_visits;
            agg_edges[i].weight_avail += e.weight_avail;
            agg_edges[i].value_sum += e.value_sum;
            if agg_edges[i].weight_visits > 1e-9 {
                let m = (agg_edges[i].value_sum / agg_edges[i].weight_visits).abs();
                if m > global_scale {
                    global_scale = m;
                }
            }
        }
    }

    let visit_denom = (total_done_sims.max(1)) as f32;
    let max_prior = priors.iter().copied().fold(0.0f32, f32::max);
    let eff_thresh = if cfg.prior_min_threshold > 0.0 && cfg.prior_min_threshold <= max_prior {
        cfg.prior_min_threshold
    } else {
        0.0
    };

    let mut candidates: Vec<SearchCandidateStat> = agg_edges
        .iter()
        .enumerate()
        .map(|(idx, e)| {
            let ev = if e.weight_visits > 1e-9 {
                e.value_sum / e.weight_visits
            } else {
                0.0
            };
            SearchCandidateStat {
                action_index: idx,
                action: e.action,
                visits: e.visits,
                avail_count: e.avail,
                visit_share: (e.visits as f32) / visit_denom,
                expected_delta: ev,
                norm_q: ev / global_scale,
                prior: e.prior,
            }
        })
        .collect();

    candidates.sort_by(|a, b| {
        let a_ok = a.prior >= eff_thresh;
        let b_ok = b.prior >= eff_thresh;
        b_ok.cmp(&a_ok)
            .then_with(|| b.visits.cmp(&a.visits))
            .then_with(|| {
                b.expected_delta
                    .partial_cmp(&a.expected_delta)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    let best = &candidates[0];
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let sims_per_sec = if elapsed_ms > 1e-6 {
        (total_done_sims as f64) / (elapsed_ms / 1000.0)
    } else {
        0.0
    };
    let tier_label = if total_done_sims <= 128 {
        "L1_FAST"
    } else if total_done_sims <= 1024 {
        "L2_TACTICAL"
    } else {
        "L3_DEEP"
    }
    .to_string();

    SearchReport {
        observer_seat,
        best_action_index: best.action_index,
        best_action: best.action,
        tier_label,
        simulations_run: total_done_sims,
        worlds_sampled: total_sampled_worlds,
        elapsed_ms,
        sims_per_sec,
        root_expected_delta: best.expected_delta,
        candidates,
    }
}

pub fn search_ismcts(
    rule: &CompiledRule,
    root_state: &VmState,
    observer_seat: u8,
    cfg: &IsMctsConfig,
    root_priors: Option<&[f32]>,
) -> SearchReport {
    let eval = FastRolloutEvaluator {
        max_rollout_steps: cfg.max_rollout_steps,
    };
    search_ismcts_with_evaluator(rule, root_state, observer_seat, cfg, root_priors, &eval)
}

/// Evaluates `IsMctsConfig` on `search_seat` (and any publicly known teammates) against uniform-random
/// opponents over `episodes` seeded games, strictly isolating hidden information on every search decision.
pub fn run_arena_vs_random(
    rule: &CompiledRule,
    episodes: u32,
    search_seat: u8,
    cfg: &IsMctsConfig,
    base_seed: u64,
) -> ArenaReport {
    let t0 = Instant::now();
    let s_seat = search_seat.min(rule.spec.num_seats.saturating_sub(1));
    let mut wins = 0u32;
    let mut draws = 0u32;
    let mut losses = 0u32;
    let mut sum_delta = 0.0f64;
    let mut acts = Vec::with_capacity(64);

    for ep in 0..episodes {
        let ep_seed = base_seed.wrapping_add((ep as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut st = new_episode(rule, ep_seed);
        let mut opp_rng = FastRng::from_seed(ep_seed ^ 0xA5A5_5A5A_F0F0_0F0F);
        while !st.is_terminal() {
            legal_actions(rule, &st, &mut acts);
            if acts.is_empty() {
                break;
            }
            let actor = st.current_seat;
            let chosen = if actor == s_seat {
                let mut scfg = cfg.clone();
                scfg.seed = ep_seed ^ ((st.step_count as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
                search_ismcts(rule, &st, actor, &scfg, None).best_action
            } else {
                acts[opp_rng.next_bounded(acts.len())]
            };
            let _ = step_fast(rule, &mut st, chosen, None);
        }
        let d = st.money.net_delta[s_seat as usize];
        sum_delta += d as f64;
        if d > 0 {
            wins += 1;
        } else if d < 0 {
            losses += 1;
        } else {
            draws += 1;
        }
    }

    let denom = episodes.max(1) as f64;
    ArenaReport {
        episodes,
        search_seat: s_seat,
        wins,
        draws,
        losses,
        win_rate: (wins as f64 + 0.5 * draws as f64) / denom,
        mean_net_delta: sum_delta / denom,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}
