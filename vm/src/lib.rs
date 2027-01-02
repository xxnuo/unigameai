//! `unigame-vm` v1.4.0: Pure Zero-Domain-Prior Universal Imperfect-Information Game Virtual Machine
//! built on 5 computer-science primitives, strictly 7 pure RISC `BlockKind`s + 3 mathematical set-solver VPUs
//! (`GuardJump`, `KeeperOp`, `RandomOp`, `PlayerSelect`, `CallSub`, `RetSub`, `PlayerYield`),
//! `.ugbc` zero-JS binary bytecode + static verifier, CPU SIMD + Rayon parallel execution,
//! zero-copy `BatchEnv` C-ABI tensor bridge, and `|V| = 1024` pure-integer tokenizer.

pub mod bytecode;
pub mod compiler;
pub mod ffi;
pub mod ir;
pub mod machine;
pub mod machine_automaton;
pub mod machine_isa;
pub mod machine_trick;
pub mod money;
pub mod pattern;
pub mod scheduler;
pub mod server;
pub mod simd_ops;
pub mod snapshot;
pub mod state;
pub mod tokenizer;
pub mod ts_frontend;

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use crate::compiler::CompiledRule;
    use crate::ir::*;
    use crate::machine::{
        legal_actions, load_snapshot, new_episode, new_episode_with_balances, observe_state,
        resample_hidden_for_observer, rollout_to_end, step,
    };
    use crate::money::{MoneyLedger, MoneyRuleSpec};
    use crate::pattern::{
        generate_subset_actions, is_ready_for_partition, matches_any_partition, parse_played_cards,
    };
    use crate::scheduler::HeterogeneousVmScheduler;
    use crate::simd_ops::{mask_counts_ge, mask_counts_ge_scalar, FastRng};
    use crate::state::*;
    use crate::ts_frontend::{
        compile_rule_source, compile_ts_file, eval_ts_source_to_rule_spec, locate_workspace_root,
    };

    fn load_external_game_spec(stem: &str) -> RuleSpec {
        let ws = locate_workspace_root(None);
        let path: PathBuf = ws.join("games").join(format!("{}.ts", stem));
        let src = std::fs::read_to_string(&path).expect("read external game .ts");
        eval_ts_source_to_rule_spec(&src, &path, &ws).expect("eval external game .ts")
    }

    #[test]
    fn test_simd_vs_scalar_bit_exact() {
        let mut rng = FastRng::from_seed(123456789);
        for _ in 0..400 {
            let mut counts = [0u8; MAX_TYPES];
            for slot in &mut counts {
                *slot = (rng.next_bounded(10)) as u8;
            }
            for thresh in 1..=8 {
                assert_eq!(
                    mask_counts_ge_scalar(&counts, thresh),
                    mask_counts_ge(&counts, thresh)
                );
            }
        }
    }

    #[test]
    fn test_money_bankruptcy_anti_arbitrage_and_ante() {
        let mspec = MoneyRuleSpec {
            initial_balance: 3000,
            ante: 0,
            ante_to_pot: false,
            allow_negative: false,
            cap_win_by_own_money: true,
            max_payout: Some(8000),
            mult_cap: 64,
        };

        let mut l1 = MoneyLedger::init(&mspec, 3, Some(&[2000, 300, 10000]));
        let mut owed_win = [[0i64; MAX_SEATS]; MAX_SEATS];
        owed_win[1][0] = 2400;
        owed_win[2][0] = 2400;
        l1.transfer_matrix(&mspec, &owed_win);
        assert_eq!(l1.net_delta[0], 2000);
        assert!(l1.balance[1] >= 0 && l1.net_delta[1] >= -300);
        assert_eq!(l1.net_delta[0] + l1.net_delta[1] + l1.net_delta[2], 0);

        let mut l2 = MoneyLedger::init(&mspec, 3, Some(&[2000, 300, 10000]));
        let mut owed_lose = [[0i64; MAX_SEATS]; MAX_SEATS];
        owed_lose[0][1] = 2400;
        owed_lose[0][2] = 2400;
        l2.transfer_matrix(&mspec, &owed_lose);
        assert_eq!(l2.net_delta[1], 300);
        assert_eq!(l2.net_delta[2], 1000);
        assert_eq!(l2.net_delta[0], -1300);
        assert_eq!(l2.balance[0], 700);
    }

    #[test]
    fn test_external_doudizhu_54_auction_redeal_and_money_gated_options() {
        let rule = CompiledRule::compile(load_external_game_spec("doudizhu_54")).unwrap();
        let mut st = new_episode_with_balances(&rule, 1001, Some(&[3000, 500, 5000]));
        assert_eq!(st.money.rake_collected, 150);

        // 3 passes in SequentialAuction -> automatic redeal!
        for _ in 0..3 {
            let actor = st.current_seat;
            step(&rule, &mut st, VmAction::empty(ActionOp::Pass, actor));
        }
        assert_eq!(st.redeal_count, 1);
        assert_eq!(rule.spec.blocks[st.block_pc as usize].id, "auction_pivot_ask");
        assert!(st.verify_conservation(&rule.expected_type_counts));

        // Select expose_private_zone max auction option (`declared_tier == 1`)
        let mut acts = Vec::new();
        legal_actions(&rule, &st, &mut acts);
        let expose_bid = *acts
            .iter()
            .find(|a| a.op == ActionOp::SelectOption && a.declared_tier > 0)
            .expect("expose private zone option present");
        let pivot = st.current_seat;
        step(&rule, &mut st, expose_bid);
        assert_eq!(st.money.global_mult, 6);
        let obs_other = observe_state(&rule, &st, Some((pivot + 1) % 3));
        assert_eq!(
            obs_other.seats[pivot as usize]
                .hand_cards
                .iter()
                .filter(|c| c.known)
                .count(),
            20
        );

        // Block 1: SimultaneousOptions -> Seat 1 (450 < 2000) cannot pick x4!
        for s in 0..3u8 {
            legal_actions(&rule, &st, &mut acts);
            assert_eq!(st.current_seat, s);
            let has_x4 = acts.iter().any(|a| a.param == 4);
            if s == 1 {
                assert!(!has_x4);
            } else {
                assert!(has_x4);
            }
            let pick = acts.last().copied().unwrap();
            step(&rule, &mut st, pick);
        }

        let mut scratch = Vec::with_capacity(256);
        for ep in 0..120u64 {
            let s0 = new_episode_with_balances(&rule, 5000 + ep, Some(&[1200, 400, 8000]));
            let mut rng = FastRng::from_seed(9000 + ep);
            let (steps, fin) = rollout_to_end(&rule, s0, &mut rng, &mut scratch);
            assert!(steps > 0 && fin.is_terminal());
            assert!(fin.verify_conservation(&rule.expected_type_counts));
            for s in 0..3 {
                assert!(fin.money.balance[s] >= 0);
            }
            let net_sum: i64 = fin.money.net_delta[..3].iter().sum();
            assert_eq!(net_sum + fin.money.rake_collected, 0);
        }
    }

    #[test]
    fn test_basic_block_guard_jump_exchange_and_reverse_parser() {
        let mut spec = load_external_game_spec("guandan_108");
        spec.setup.prior_order = vec![0, 2, 1, 3];
        let rule = CompiledRule::compile(spec).expect("compile guandan_108 basic-block graph");
        assert_eq!(
            rule.spec.blocks.len(),
            40,
            "PriorOrderExchange + main loop + pure RISC settlement must compile to 40 Basic Blocks!"
        );

        let find_tid = |lbl: &str| -> u8 {
            rule.spec.cards.iter().find(|c| c.label == lbl).unwrap().id
        };

        let mut tested_exchange = false;
        let mut tested_resist = false;
        for seed in 1..400u64 {
            let mut st = new_episode(&rule, seed);
            let cur_blk = &rule.spec.blocks[st.block_pc as usize].id;
            if cur_blk == "opening_exchange_give_high" && !tested_exchange {
                assert_eq!(st.current_seat, 3);
                let mut acts = Vec::new();
                legal_actions(&rule, &st, &mut acts);
                assert!(acts.iter().all(|a| a.op == ActionOp::TransferCards));
                step(&rule, &mut st, acts[0]);

                assert_eq!(
                    rule.spec.blocks[st.block_pc as usize].id,
                    "opening_exchange_return_low"
                );
                assert_eq!(st.current_seat, 0);
                legal_actions(&rule, &st, &mut acts);
                let ret_tid = acts[0].pairs[0].0;
                assert!(rule.spec.cards[ret_tid as usize].rank <= 10);
                step(&rule, &mut st, acts[0]);

                assert_eq!(rule.spec.blocks[st.block_pc as usize].id, "main_play_loop_yield");
                assert_eq!(st.current_seat, 3);
                assert!(st.verify_conservation(&rule.expected_type_counts));
                tested_exchange = true;
            } else if cur_blk == "main_play_loop_yield" {
                assert_eq!(st.current_seat, 0, "GuardJump resistance branch must set pivot to Seat 0!");
                tested_resist = true;
            }
            if tested_exchange && tested_resist {
                break;
            }
        }
        assert!(tested_exchange, "Must exercise SequentialTransfer basic blocks");

        // Reverse physical card parser & wildcard disambiguation
        let st = new_episode(&rule, 42);
        let h7 = find_tid("♥7");
        let s7 = find_tid("♠7");
        let c7 = find_tid("♣7");
        let d8 = find_tid("♦8");
        let s8 = find_tid("♠8");
        let cands = parse_played_cards(
            &rule,
            0,
            &st.eff_rank,
            st.wild_mask,
            None,
            &[(h7, 1), (s7, 1), (c7, 1), (d8, 1), (s8, 1)],
        );
        assert!(cands.iter().any(|a| a.macro_bucket == 5 && a.declared_key == 15));
        assert!(cands.iter().any(|a| a.macro_bucket == 5 && a.declared_key == 8));

        let sf_cands = parse_played_cards(
            &rule,
            0,
            &st.eff_rank,
            st.wild_mask,
            None,
            &[
                (find_tid("♠5"), 1),
                (find_tid("♠6"), 1),
                (h7, 1),
                (find_tid("♠8"), 1),
                (find_tid("♠9"), 1),
            ],
        );
        assert_eq!(sf_cands[0].declared_tier, 3);
    }

    #[test]
    fn test_simultaneous_rotate_and_draw_interrupt_partition_solver() {
        let sc_rule =
            CompiledRule::compile(load_external_game_spec("mahjong_sichuan_108")).unwrap();
        let mut st = new_episode(&sc_rule, 2026);
        assert_eq!(st.pending_mode, PendingMode::SimultaneousBarrier);
        let mut acts = Vec::new();
        for s in 0..4u8 {
            legal_actions(&sc_rule, &st, &mut acts);
            assert_eq!(acts[0].op, ActionOp::TransferCards);
            assert_eq!(acts[0].total_cards, 3);
            assert_eq!(acts[0].actor, s);
            step(&sc_rule, &mut st, acts[0]);
        }
        assert_eq!(sc_rule.spec.blocks[st.block_pc as usize].id, "bloody_draw_loop_turn");
        assert!(st.verify_conservation(&sc_rule.expected_type_counts));

        let mut scratch = Vec::with_capacity(128);
        let mut multi_done_seen = false;
        for ep in 0..100u64 {
            let s0 = new_episode(&sc_rule, 60000 + ep);
            let mut rng = FastRng::from_seed(70000 + ep);
            let (_, fin) = rollout_to_end(&sc_rule, s0, &mut rng, &mut scratch);
            assert!(fin.is_terminal());
            assert!(fin.verify_conservation(&sc_rule.expected_type_counts));
            if fin.finish_count >= 2 {
                multi_done_seen = true;
            }
        }
        assert!(multi_done_seen);

        let mj_rule = CompiledRule::compile(load_external_game_spec("mahjong_136")).unwrap();
        let tid_of = |lbl: &str| mj_rule.spec.cards.iter().find(|c| c.label == lbl).unwrap().id;
        let mut waiting = [0u8; MAX_TYPES];
        for lbl in [
            "1万", "2万", "3万", "4筒", "5筒", "6筒", "7条", "8条", "东", "东", "东", "中", "中",
        ] {
            waiting[tid_of(lbl) as usize] += 1;
        }
        assert!(is_ready_for_partition(&mj_rule, &waiting, 0));
        assert!(!matches_any_partition(&mj_rule, &waiting, None, 0));
    }

    #[test]
    fn test_mid_game_load_snapshot_and_marker_wild() {
        let rule = CompiledRule::compile(load_external_game_spec("doudizhu_54")).unwrap();
        let snap = MidGameSnapshot {
            observer_seat: 0,
            observer_private_cards: vec![(12, 2), (13, 1), (14, 1)],
            public_known_in_private: vec![(1, vec![(11, 1)])],
            seat_private_totals: vec![4, 5, 6],
            public_zone_cards: vec![(11, 2), (0, 4)],
            seat_public_zones: vec![],
            aux1_hidden_count: 0,
            money_balances: vec![1500, 400, 5000],
            global_mult: 4,
            seat_mult: vec![2, 1, 2],
            pivot_seat: 0,
            partition_group: vec![0, 1, 1],
            current_seat: 0,
            block_pc: rule.spec.blocks.iter().position(|b| b.id == "main_play_loop_yield").unwrap() as u8,
            active_subset: Some(MemPlaySlot {
                occupied: true,
                owner_seat: 1,
                tier: 0,
                primary_key: 14,
                shape_sig: ((1u32) << 24) | (1 << 16) | (2 << 8),
                lead_group: 0,
                card_count: 2,
                single_type_id: 11,
            }),
            regs: vec![],
            seed: 99,
        };

        let hydrated = load_snapshot(&rule, &snap).expect("load mid-game snapshot");
        assert!(hydrated.verify_conservation(&rule.expected_type_counts));
        let obs = observe_state(&rule, &hydrated, Some(0));
        assert_eq!(obs.seats[0].hand_count, 4);
        assert_eq!(
            obs.seats[1].hand_cards.iter().filter(|c| c.known).count(),
            1
        );

        let mut acts = Vec::new();
        legal_actions(&rule, &hydrated, &mut acts);
        assert!(acts.iter().any(|a| a.op == ActionOp::Pass));
        assert!(acts.iter().any(|a| a.declared_key == 15 && a.total_cards == 2));
        assert!(acts.iter().any(|a| a.declared_tier == 2 && a.total_cards == 2));

        let mut rng = FastRng::from_seed(1234);
        let resampled = resample_hidden_for_observer(&rule, &hydrated, 0, &mut rng);
        assert!(resampled.verify_conservation(&rule.expected_type_counts));

        let mut marker_spec = load_external_game_spec("doudizhu_54");
        marker_spec.setup.marker_wild = MarkerWildSpec::RevealSourceTopMatchRank {
            cyclic_next: true,
            min_rank: 3,
            max_rank: 15,
        };
        let marker_rule = CompiledRule::compile(marker_spec).unwrap();
        let lst = new_episode(&marker_rule, 77);
        assert!(lst.marker_type_id >= 0);
        assert!(lst.wild_mask.count_ones() >= 2);
        let mut tmp = Vec::new();
        let mut h = [0u8; MAX_TYPES];
        h[0] = 1;
        generate_subset_actions(
            &marker_rule,
            0,
            &h,
            1,
            &lst.eff_rank,
            lst.wild_mask,
            None,
            true,
            &mut tmp,
        );
        assert!(!tmp.is_empty());
    }

    #[test]
    fn test_all_external_games_cpu_simd_scheduler_execution() {
        let ws = locate_workspace_root(None);
        let sched = HeterogeneousVmScheduler::discover();
        for name in [
            "doudizhu_54",
            "guandan_108",
            "mahjong_136",
            "mahjong_sichuan_108",
            "doudizhu_2p_46",
            "tractor_108",
            "gouji_216",
            "baohuang_216",
            "sanguosha_poker_108",
        ] {
            let rule = compile_ts_file(&ws.join("games").join(format!("{}.ts", name))).unwrap();
            let rep = sched.benchmark_suite(&rule, 128);
            assert!(!rep.records.is_empty());
            assert!(rep.optimal_steps_per_sec > 1000.0);
        }
    }

    #[test]
    fn test_bare_core_primitives_custom_game_and_sandbox_guards() {
        // 1. Author a brand-new 3-seat 36-card custom game importing ONLY `../stdlib/core` bare primitives
        // (zero use of `cards.ts`, `patterns.ts`, or `flows.ts`!)
        let bare_core_ts = r#"
            import {
              defineProgram,
              Card,
              Zone,
              Money,
              Pattern,
              Block,
              Dest,
              Guard,
              Seat,
              Op,
              type CardDef,
            } from "../stdlib/core";

            // Build a custom 1..9 x 4 copies = 36-card universe directly from `Card.def`
            const cards: CardDef[] = [];
            for (let r = 1; r <= 9; r++) {
              cards.push(
                Card.def({
                  label: `C${r}`,
                  group: 0,
                  rank: r,
                  coords: [r, -1],
                  score: r === 5 ? 10 : 0,
                  count: 4,
                })
              );
            }

            export default defineProgram({
              title: "Bare-Core 36-Card Custom Climbing Arena",
              seats: 3,
              cards,
              partitionMode: "Independent",
              money: Money.ledger({ initial: 1000, ante: 10, allowNegative: false }),
              subsetPatterns: [
                Pattern.adjacencyChain({ name: "1-Tuple", bucket: 1, lenMin: 1, lenMax: 1, tupleSize: 1, stepDelta: 0 }),
                Pattern.adjacencyChain({ name: "2-Tuple", bucket: 2, lenMin: 1, lenMax: 1, tupleSize: 2, stepDelta: 0 }),
                Pattern.adjacencyChain({ name: "3-Run", bucket: 6, lenMin: 3, lenMax: 6, tupleSize: 1, stepDelta: 1, useCoords: true }),
                Pattern.uniformScale({ name: "4-Bomb", bucket: 14, minLen: 4, maxLen: 4, tierBase: 1 }),
              ],
              setup: Zone.setup({
                perSeat: 12,
                initialActor: { HolderOfCard: 0 }, // Holder of C1 leads!
              }),
              blocks: [
                Block.guardJump("entry_check", {
                  cond: Guard.seatCardCountAtLeast(Seat.fixed(0), 8, 4),
                  setPivotOnTrue: Seat.fixed(0),
                  thenBlock: "loop",
                  elseBlock: "loop",
                }),
                Block.keeperOp("loop", { op: { ResetSubsetRound: { set_actor_to_pivot: true } }, nextBlock: "loop_y" }),
                Block.playerYield("loop_y", {
                  schedule: { Single: Seat.current() },
                  domain: { VpuSubsetCompare: { allow_pass: false, collect_staging_score: true } },
                  nextBlock: "loop_br",
                }),
                Block.guardJump("loop_br", {
                  cond: Guard.cmpVars("Eq", Op.lastActionOpCode(), Op.const(0)),
                  thenBlock: "loop_p",
                  elseBlock: "loop_ct",
                }),
                Block.keeperOp("loop_p", {
                  op: { AdvanceSubsetPass: { collect_staging_score: true, ring_probe_offset: null } },
                  nextBlock: "loop_y",
                }),
                Block.guardJump("loop_ct", {
                  cond: Guard.cmpVars("Ge", Op.lastActionTier(), Op.const(1)),
                  thenBlock: "loop_sc",
                  elseBlock: "loop_rt",
                }),
                Block.keeperOp("loop_sc", { op: { ScaleMoney: { factor: Op.const(2), is_floor: false } }, nextBlock: "loop_rt" }),
                Block.keeperOp("loop_rt", {
                  op: { RouteAfterSubsetEmit: { non_pivot_threshold_reg: null, ring_probe_offset: null, collect_staging_score: true } },
                  nextBlock: "loop_dn",
                }),
                Block.guardJump("loop_dn", {
                  cond: Guard.cmpVars("Ge", Op.finishCount(), Op.const(1)),
                  thenBlock: "loop_st",
                  elseBlock: "loop_y",
                }),
                Block.keeperOp("loop_st", { op: { FlushStagingScore: { to_seat: Seat.current() } }, nextBlock: "loop_w0" }),
                Block.keeperOp("loop_w0", { op: { AluCompute: { dst: Dest.global(14), op: "Add", lhs: Op.seatAtFinishOrder(0), rhs: Op.const(0) } }, nextBlock: "loop_w1" }),
                Block.keeperOp("loop_w1", { op: { AluCompute: { dst: Dest.seat("AllSeats", 7), op: "CmpEq", lhs: Op.seatIndex(Seat.iter()), rhs: Op.global(14) } }, nextBlock: "loop_w2" }),
                Block.keeperOp("loop_w2", { op: { AluCompute: { dst: Dest.seat("AllSeats", 7), op: "Mul", lhs: Op.seat(Seat.iter(), 7), rhs: Op.const(2) } }, nextBlock: "loop_w3" }),
                Block.keeperOp("loop_w3", { op: { AluCompute: { dst: Dest.seat("AllSeats", 7), op: "Sub", lhs: Op.seat(Seat.iter(), 7), rhs: Op.const(1) } }, nextBlock: "loop_sb" }),
                Block.keeperOp("loop_sb", { op: { SettleBilateral: { weight_seat_reg: 7, unit_stake: Op.const(5), scale_by_global_mult: true, pair_equal_sides: false, award_pot_to_positive: true } }, nextBlock: "loop_end" }),
                Block.keeperOp("loop_end", { op: { SetTerminal: { winning_group_var: Op.global(14) } }, nextBlock: "HALT" }),
              ],
            });
        "#;

        let compiled = compile_rule_source(bare_core_ts, "bare_core_36.ts")
            .expect("compile bare core.ts primitives program");
        assert_eq!(compiled.total_cards, 36);
        let mut scratch = Vec::new();
        for ep in 0..30u64 {
            let s0 = new_episode(&compiled, 400 + ep);
            let mut rng = FastRng::from_seed(500 + ep);
            let (steps, fin) = rollout_to_end(&compiled, s0, &mut rng, &mut scratch);
            assert!(steps > 0 && fin.is_terminal());
            assert!(fin.verify_conservation(&compiled.expected_type_counts));
        }

        // 2. Guard A: Unknown misspelled field rejected by core.ts / #[serde(deny_unknown_fields)]
        let bad_field_ts = r#"
            import { defineProgram, Card, Zone, Block } from "../stdlib/core";
            export default defineProgram({
              title: "Bad",
              seats: 2,
              unknownProp: 42,
              cards: [Card.def({ label: "A", rank: 1, count: 4 })],
              partitionMode: "Independent",
              setup: Zone.setup({ perSeat: 2 }),
              blocks: [Block.keeperOp("main", { op: { SetTerminal: { winning_group_var: null } }, nextBlock: "HALT" })],
            });
        "#;
        assert!(compile_rule_source(bad_field_ts, "bad_field.ts").is_err());

        // 3. Guard B: Undefined Basic-Block jump target rejected by Pass 1 linker
        let bad_jump_ts = r#"
            import { defineProgram, Card, Zone, Block, Guard } from "../stdlib/core";
            export default defineProgram({
              title: "BadJump",
              seats: 2,
              cards: [Card.def({ label: "A", rank: 1, count: 4 })],
              partitionMode: "Independent",
              setup: Zone.setup({ perSeat: 2 }),
              blocks: [
                Block.guardJump("b0", { cond: Guard.priorOrderMinLen(2), thenBlock: "non_existent", elseBlock: "HALT" }),
              ],
            });
        "#;
        assert!(compile_rule_source(bad_jump_ts, "bad_jump.ts").is_err());

        // 4. Guard C: External/bare module import & directory traversal strictly blocked
        let evil_ext_ts = r#"import fs from "node:fs"; export default {};"#;
        assert!(compile_rule_source(evil_ext_ts, "evil_ext.ts").is_err());

        let evil_escape_ts = r#"import x from "../../../../etc/passwd"; export default x;"#;
        assert!(compile_rule_source(evil_escape_ts, "evil_escape.ts").is_err());
    }

    #[test]
    fn test_pure_integer_vocab_1024_and_zero_string_leakage() {
        use crate::tokenizer::{
            disassemble_token, encode_episode_observation, SymmetryPermuter, TokenHistoryStep,
            DEFAULT_MAX_SEQ_LEN, VOCAB_SIZE,
        };

        for name in [
            "doudizhu_54",
            "guandan_108",
            "mahjong_136",
            "mahjong_sichuan_108",
            "doudizhu_2p_46",
            "tractor_108",
            "gouji_216",
            "baohuang_216",
            "sanguosha_poker_108",
        ] {
            let rule = CompiledRule::compile(load_external_game_spec(name)).unwrap();
            assert!(rule.canonical_ir_tokens.iter().all(|&t| t < VOCAB_SIZE));
            let mut st = new_episode(&rule, 2026);
            let perm = SymmetryPermuter::from_seed(&rule, 2026, true);
            let mut hist = Vec::new();
            let mut acts = Vec::new();
            let mut rng = FastRng::from_seed(98765);

            for _ in 0..40 {
                if st.is_terminal() {
                    break;
                }
                legal_actions(&rule, &st, &mut acts);
                let enc = encode_episode_observation(
                    &rule,
                    &st,
                    &hist,
                    &acts,
                    Some(st.current_seat),
                    &perm,
                    Some(DEFAULT_MAX_SEQ_LEN),
                );
                assert!(enc.sequence_tokens.iter().all(|&t| t < VOCAB_SIZE));
                for atoks in &enc.legal_action_tokens {
                    assert!(atoks.iter().all(|&t| t < VOCAB_SIZE));
                }
                for m in &enc.debug_mnemonics_preview {
                    assert!(!m.contains('万') && !m.contains('筒') && !m.contains("JQK"));
                }
                let chosen = acts[rng.next_bounded(acts.len())];
                hist.push(TokenHistoryStep::record_before_step(&rule, &st, chosen));
                let _ = step(&rule, &mut st, chosen);
            }
        }
        for tok in 0..VOCAB_SIZE {
            assert!(!disassemble_token(tok).is_empty());
        }

        // Mutating all human strings (`title`, `CardDef.label`, `Pattern.name`, `Block.id`) produces bit-identical u16[]!
        let spec_a = load_external_game_spec("guandan_108");
        let mut spec_b = spec_a.clone();
        spec_b.title = "POISON_TITLE_123456JQK_MAHJONG".into();
        for (i, c) in spec_b.cards.iter_mut().enumerate() {
            c.label = format!("POISON_LBL_{}_万筒条JQK", i);
        }
        for (i, p) in spec_b.subset_patterns.iter_mut().enumerate() {
            p.name = format!("PAT_{}", i);
        }
        let mut id_map = std::collections::HashMap::new();
        for (i, b) in spec_b.blocks.iter().enumerate() {
            id_map.insert(b.id.clone(), format!("b_{}", i));
        }
        for b in &mut spec_b.blocks {
            b.id = id_map[&b.id].clone();
            match &mut b.kind {
                BlockKind::GuardJump {
                    then_block,
                    else_block,
                    ..
                } => {
                    if then_block != "HALT" {
                        *then_block = id_map[then_block].clone();
                    }
                    if else_block != "HALT" {
                        *else_block = id_map[else_block].clone();
                    }
                }
                BlockKind::KeeperOp { next_block, .. }
                | BlockKind::RandomOp { next_block, .. }
                | BlockKind::PlayerSelect { next_block, .. } => {
                    if next_block != "HALT" {
                        *next_block = id_map[next_block].clone();
                    }
                }
                BlockKind::CallSub {
                    target_block,
                    return_block,
                    ..
                } => {
                    if target_block != "HALT" {
                        *target_block = id_map[target_block].clone();
                    }
                    if return_block != "HALT" {
                        *return_block = id_map[return_block].clone();
                    }
                }
                BlockKind::RetSub { fallback_block } => {
                    if !fallback_block.is_empty() && fallback_block != "HALT" {
                        *fallback_block = id_map[fallback_block].clone();
                    }
                }
                BlockKind::PlayerYield {
                    schedule,
                    next_block,
                    ..
                } => {
                    if next_block != "HALT" {
                        *next_block = id_map[next_block].clone();
                    }
                    if let crate::ir::YieldSchedule::PriorityInterrupt {
                        on_all_pass_block,
                        push_return_block,
                        ..
                    } = schedule
                    {
                        if on_all_pass_block != "HALT" {
                            *on_all_pass_block = id_map[on_all_pass_block].clone();
                        }
                        if let Some(rb) = push_return_block {
                            if rb != "HALT" {
                                *rb = id_map[rb].clone();
                            }
                        }
                    }
                }
            }
        }
        let rule_a = CompiledRule::compile(spec_a).unwrap();
        let rule_b = CompiledRule::compile(spec_b).unwrap();
        let (st_a, st_b) = (new_episode(&rule_a, 777), new_episode(&rule_b, 777));
        let (perm_a, perm_b) = (
            SymmetryPermuter::from_seed(&rule_a, 555, true),
            SymmetryPermuter::from_seed(&rule_b, 555, true),
        );
        let (mut acts_a, mut acts_b) = (Vec::new(), Vec::new());
        legal_actions(&rule_a, &st_a, &mut acts_a);
        legal_actions(&rule_b, &st_b, &mut acts_b);
        let enc_a = encode_episode_observation(&rule_a, &st_a, &[], &acts_a, Some(0), &perm_a, Some(2048));
        let enc_b = encode_episode_observation(&rule_b, &st_b, &[], &acts_b, Some(0), &perm_b, Some(2048));
        assert_eq!(enc_a.sequence_tokens, enc_b.sequence_tokens);
        assert_eq!(enc_a.legal_action_tokens, enc_b.legal_action_tokens);
    }

    #[test]
    fn test_symmetry_permuter_bijection_and_fosg_hidden_transfer() {
        use crate::tokenizer::{
            encode_episode_observation, SymmetryPermuter, TokenHistoryStep, TOK_CARD_MAX,
            TOK_HIDDEN_CARD,
        };

        let rule = CompiledRule::compile(load_external_game_spec("mahjong_sichuan_108")).unwrap();
        let perm1 = SymmetryPermuter::from_seed(&rule, 111, true);
        let perm2 = SymmetryPermuter::from_seed(&rule, 222, true);
        assert_ne!(perm1.card_to_tok, perm2.card_to_tok);

        let mut seen = [false; MAX_TYPES];
        for tid in 0..MAX_TYPES {
            let tok = perm1.card_to_tok[tid];
            assert!(tok <= TOK_CARD_MAX && !seen[tok as usize]);
            seen[tok as usize] = true;
            if tid < rule.num_types {
                assert_eq!(perm1.tok_to_card[tok as usize], tid as i16);
            }
        }

        let mut st = new_episode(&rule, 999);
        let mut acts = Vec::new();
        legal_actions(&rule, &st, &mut acts);
        let ev0 = TokenHistoryStep::record_before_step(&rule, &st, acts[0]);
        let _ = step(&rule, &mut st, acts[0]);
        legal_actions(&rule, &st, &mut acts);

        let enc_s0 = encode_episode_observation(&rule, &st, &[ev0], &acts, Some(0), &perm1, Some(2048));
        let enc_s2 = encode_episode_observation(&rule, &st, &[ev0], &acts, Some(2), &perm1, Some(2048));
        let hist_s0 = &enc_s0.sequence_tokens[enc_s0.static_prefix_len..(enc_s0.static_prefix_len + enc_s0.history_section_len)];
        let hist_s2 = &enc_s2.sequence_tokens[enc_s2.static_prefix_len..(enc_s2.static_prefix_len + enc_s2.history_section_len)];
        assert!(!hist_s0.contains(&TOK_HIDDEN_CARD));
        assert!(hist_s2.contains(&TOK_HIDDEN_CARD));
    }

    #[test]
    fn test_head_and_tail_sliding_window_max_seq_len() {
        use crate::tokenizer::{
            encode_decision_frame, encode_episode_observation, encode_static_prefix,
            SymmetryPermuter, TokenHistoryStep, TOK_HISTORY_TRUNCATED, TOK_SEC_HISTORY, VOCAB_SIZE,
        };

        let rule = CompiledRule::compile(load_external_game_spec("doudizhu_54")).unwrap();
        let st = new_episode(&rule, 31415);
        let perm = SymmetryPermuter::from_seed(&rule, 31415, true);
        let mut acts = Vec::new();
        legal_actions(&rule, &st, &mut acts);

        let mut long_hist = Vec::with_capacity(360);
        for i in 0..360u16 {
            let mut a = VmAction::empty(ActionOp::EmitSubset, (i % 3) as u8);
            a.macro_bucket = 1;
            a.declared_key = (i % 15) as i16;
            a.push_card((i as usize % rule.num_types) as u8, 1);
            long_hist.push(TokenHistoryStep {
                step_num: i + 1,
                block_pc: st.block_pc,
                redeal_gen: st.redeal_count,
                action: a,
                cards_known_mask: st.public_mask_all(),
                option_known_mask: st.public_mask_all(),
            });
        }

        let expected_prefix = encode_static_prefix(&rule, &perm);
        let expected_decision = encode_decision_frame(&rule, &st, Some(0), &perm);

        let enc_unbounded =
            encode_episode_observation(&rule, &st, &long_hist, &acts, Some(0), &perm, None);
        assert!(enc_unbounded.total_seq_len > 2500 && enc_unbounded.truncated_history_steps == 0);

        let enc_2048 =
            encode_episode_observation(&rule, &st, &long_hist, &acts, Some(0), &perm, Some(2048));
        assert!(enc_2048.total_seq_len <= 2048 && enc_2048.truncated_history_steps > 0);
        assert!(enc_2048.sequence_tokens.iter().all(|&t| t < VOCAB_SIZE));
        assert_eq!(&enc_2048.sequence_tokens[..enc_2048.static_prefix_len], &expected_prefix[..]);
        assert_eq!(
            &enc_2048.sequence_tokens[(enc_2048.total_seq_len - enc_2048.decision_frame_len)..],
            &expected_decision[..]
        );
        assert_eq!(enc_2048.sequence_tokens[enc_2048.static_prefix_len], TOK_SEC_HISTORY);
        assert_eq!(enc_2048.sequence_tokens[enc_2048.static_prefix_len + 1], TOK_HISTORY_TRUNCATED);
    }

    #[test]
    fn test_max_types_128_and_max_cards_384_six_deck_conservation() {
        use crate::tokenizer::{encode_episode_observation, SymmetryPermuter, VOCAB_SIZE};

        let ts_128t_324c = r#"
            import { defineProgram, Card, Wild, Zone, Money, Pattern, Flows, Transfers, type CardDef } from "../stdlib";
            const cards: CardDef[] = [];
            for (let t = 0; t < 128; t++) {
              cards.push(Card.def({
                label: `T${t}`, group: t % 4, rank: (t >> 2) + 1,
                coords: [t >> 2, -1], score: t === 127 ? 25 : 0, count: t < 68 ? 3 : 2,
              }));
            }
            export default defineProgram({
              title: "128-Type 324-Card Six-Deck Stress Program",
              seats: 6, maxStepsGuard: 900, cards: Card.reindex(cards),
              partitionMode: "AlternatingPairs",
              money: Money.ledger({ initial: 5000, ante: 50, allowNegative: false }),
              wildSelector: Wild.fixedIds([127]),
              subsetPatterns: [
                Pattern.adjacencyChain({ name: "1", bucket: 1, lenMin: 1, lenMax: 1, tupleSize: 1, stepDelta: 0 }),
                Pattern.adjacencyChain({ name: "2", bucket: 2, lenMin: 1, lenMax: 1, tupleSize: 2, stepDelta: 0 }),
                Pattern.uniformScale({ name: "3+", bucket: 14, minLen: 3, maxLen: 6, tierBase: 1 }),
              ],
              setup: Zone.setup({ perSeat: 54 }),
              blocks: [Flows.climbingLoop("play", {
                allowPass: true, finishAllInGroup: true,
                transfer: Transfers.groupFinishOrder(60, 30, 0),
              })],
            });
        "#;

        let compiled = compile_rule_source(ts_128t_324c, "stress_128t_324c.ts").unwrap();
        assert_eq!(compiled.num_types, 128);
        assert_eq!(compiled.total_cards, 324);
        assert_eq!(compiled.all_types_mask, u128::MAX);

        let st0 = new_episode(&compiled, 8888);
        assert_eq!(st0.wild_mask, 1u128 << 127);
        assert!(st0.verify_conservation(&compiled.expected_type_counts));

        let perm = SymmetryPermuter::from_seed(&compiled, 8888, true);
        let mut acts = Vec::new();
        legal_actions(&compiled, &st0, &mut acts);
        let enc = encode_episode_observation(&compiled, &st0, &[], &acts, Some(0), &perm, Some(2048));
        assert!(enc.sequence_tokens.iter().all(|&t| t < VOCAB_SIZE));

        let mut rng = FastRng::from_seed(424242);
        let mut scratch = Vec::new();
        let (steps, fin) = rollout_to_end(&compiled, st0, &mut rng, &mut scratch);
        assert!(steps > 0 && fin.is_terminal());
        assert!(fin.verify_conservation(&compiled.expected_type_counts));
        let net_sum: i64 = fin.money.net_delta[..6].iter().sum();
        assert_eq!(net_sum + fin.money.rake_collected, 0);
    }

    #[test]
    fn test_v06_tractor_108_eff_group_and_trick_follow() {
        let rule = CompiledRule::compile(load_external_game_spec("tractor_108")).unwrap();
        assert_eq!(rule.total_cards, 108);
        let total_pts: i32 = rule.spec.cards.iter().map(|c| (c.score as i32) * (c.count as i32)).sum();
        assert_eq!(total_pts, 200);

        let mut scratch = Vec::new();
        for ep in 0..24u64 {
            let st0 = new_episode(&rule, 10000 + ep);
            assert_eq!(st0.partition_group[0], st0.partition_group[2]);
            assert_eq!(st0.partition_group[1], st0.partition_group[3]);
            let mut rng = FastRng::from_seed(20000 + ep);
            let (steps, fin) = rollout_to_end(&rule, st0, &mut rng, &mut scratch);
            assert!(steps >= 40 && fin.is_terminal());
            assert!((0..4u8).all(|s| fin.zone_totals[zone_seat_private(s) as usize] == 0));
            assert!(fin.verify_conservation(&rule.expected_type_counts));
            // 2v2 AlternatingPairs preserved across SequentialAuction + Aux0Exchange + TrickFollowLoop
            assert_eq!(fin.partition_group[0], fin.partition_group[2]);
            assert_eq!(fin.partition_group[1], fin.partition_group[3]);
            // All 4 level-7 types and both jokers merged into eff_group == 4
            for c in &rule.spec.cards {
                if c.rank == 7 || c.group == 4 {
                    assert_eq!(fin.eff_group[c.id as usize], 4);
                }
            }
            let sum_delta: i64 = fin.money.net_delta[..4].iter().sum();
            assert_eq!(sum_delta + fin.money.rake_collected, 0);
        }
    }

    #[test]
    fn test_v06_gouji_216_locked_three_and_opposite_priority() {
        let rule = CompiledRule::compile(load_external_game_spec("gouji_216")).unwrap();
        assert_eq!(rule.total_cards, 216);
        assert_eq!(rule.spec.num_seats, 6);

        let mut st = new_episode(&rule, 30303);
        let mut acts = Vec::new();
        legal_actions(&rule, &st, &mut acts);
        let leader = st.current_seat;
        // 憋三: Seat holds 36 cards at start (cannot consist solely of 16 copies of rank 3), so id=0 ("3") must NEVER appear in opening legal actions!
        assert!(!acts.iter().any(|a| a.pairs[..(a.num_pairs as usize)].iter().any(|&(tid, cnt)| tid == 0 && cnt > 0)));
        // 对头优先: Lead emit routes directly to opposite rival `(leader + 3) % 6`
        let lead_emit = acts.iter().copied().find(|a| a.op == ActionOp::EmitSubset).unwrap();
        step(&rule, &mut st, lead_emit);
        assert_eq!(st.current_seat, (leader + 3) % 6);

        let mut scratch = Vec::new();
        for ep in 0..16u64 {
            let s0 = new_episode(&rule, 40000 + ep);
            let mut rng = FastRng::from_seed(50000 + ep);
            let (steps, fin) = rollout_to_end(&rule, s0, &mut rng, &mut scratch);
            assert!(steps > 50 && fin.is_terminal());
            assert!(fin.verify_conservation(&rule.expected_type_counts));
            let sum_delta: i64 = fin.money.net_delta[..6].iter().sum();
            assert_eq!(sum_delta + fin.money.rake_collected, 0);
        }
    }

    #[test]
    fn test_v06_baohuang_216_hidden_guard_and_reveal() {
        let rule = CompiledRule::compile(load_external_game_spec("baohuang_216")).unwrap();
        assert_eq!(rule.total_cards, 216);
        let mut saw_hidden_guard = false;
        let mut saw_reveal = false;
        let mut scratch = Vec::new();

        for ep in 0..32u64 {
            let mut st = new_episode(&rule, 61000 + ep);
            let pivot = st.pivot_seat;
            let third_party = (0..5u8).find(|&s| st.partition_group[s as usize] == 1).unwrap();
            let obs = observe_state(&rule, &st, Some(third_party));
            assert_eq!(obs.seats[pivot as usize].team, 0);
            for s in 0..5usize {
                if s != pivot as usize && s != third_party as usize {
                    assert_eq!(obs.seats[s].team, 255, "Non-pivot roles must stay hidden in FOSG!");
                    if st.partition_group[s] == 0 {
                        saw_hidden_guard = true;
                    }
                }
            }

            let mut rng = FastRng::from_seed(71000 + ep);
            while !st.is_terminal() {
                legal_actions(&rule, &st, &mut scratch);
                let act = scratch[rng.next_bounded(scratch.len())];
                let had_ally = act.pairs[..(act.num_pairs as usize)].iter().any(|&(t, c)| t == 14 && c > 0);
                let actor = act.actor;
                step(&rule, &mut st, act);
                if had_ally && actor != pivot {
                    assert_eq!(st.partition_known_mask[actor as usize], st.public_mask_all());
                    saw_reveal = true;
                }
            }
            assert!(st.verify_conservation(&rule.expected_type_counts));
            let sum_delta: i64 = st.money.net_delta[..5].iter().sum();
            assert_eq!(sum_delta + st.money.rake_collected, 0);
        }
        assert!(saw_hidden_guard && saw_reveal);
    }

    #[test]
    fn test_v06_sanguosha_poker_108_targeted_stack_and_equips() {
        let rule = CompiledRule::compile(load_external_game_spec("sanguosha_poker_108")).unwrap();
        assert_eq!(rule.total_cards, 108);
        assert_eq!(rule.num_types, 94);
        assert!(rule.spec.cards.iter().any(|c| c.label == "♠2·八卦阵"));
        assert!(rule.spec.cards.iter().any(|c| c.label == "♣Q·借刀杀人"));

        let mut saw_resp_stack = false;
        let mut saw_equip_slot = false;
        let mut saw_elim_victory = false;
        let mut scratch = Vec::new();

        for ep in 0..24u64 {
            let mut st = new_episode(&rule, 82000 + ep);
            assert_eq!(st.seat_regs[st.pivot_seat as usize][1], 5);
            for s in 0..5usize {
                if s != st.pivot_seat as usize {
                    assert_eq!(st.seat_regs[s][1], 4);
                }
            }
            let mut rng = FastRng::from_seed(92000 + ep);
            while !st.is_terminal() {
                if st.frame_depth > 0 {
                    saw_resp_stack = true;
                }
                if (0..5u8).any(|s| st.zone_totals[zone_seat_public(s) as usize] > 0) {
                    saw_equip_slot = true;
                }
                legal_actions(&rule, &st, &mut scratch);
                assert!(!scratch.is_empty());
                let act = scratch[rng.next_bounded(scratch.len())];
                step(&rule, &mut st, act);
                assert!(st.verify_conservation(&rule.expected_type_counts));
            }
            if st.winning_group >= 0 {
                saw_elim_victory = true;
            }
            let sum_delta: i64 = st.money.net_delta[..5].iter().sum();
            assert_eq!(sum_delta + st.money.rake_collected, 0);
        }
        assert!(saw_resp_stack && saw_equip_slot && saw_elim_victory);
    }

    #[test]
    fn test_v07_unigame_asymmetric_blind_swap_and_permissioned_vars_and_carry() {
        use crate::machine::new_episode_with_carry;
        use crate::machine_automaton::export_match_carry;
        use crate::tokenizer::{
            encode_episode_observation, SymmetryPermuter, TokenHistoryStep, TOK_HIDDEN_CARD,
            VOCAB_SIZE,
        };

        let rule =
            CompiledRule::compile(load_external_game_spec("asymmetric_blind_swap_54")).unwrap();
        let mut st = new_episode(&rule, 2027001);
        // KeeperOp incremented cross-episode round counter `regs[5]` from 0 -> 1 on entry
        assert_eq!(st.regs[5], 1);

        // Step auction: pick level-3 bid so current actor immediately becomes PivotSeat with 20 cards
        let mut acts = Vec::new();
        legal_actions(&rule, &st, &mut acts);
        let max_bid = *acts
            .iter()
            .find(|a| a.op == ActionOp::SelectOption && a.param == 3)
            .unwrap();
        let pivot = st.current_seat;
        step(&rule, &mut st, max_bid);
        assert_eq!(st.pivot_seat, pivot);
        assert_eq!(st.zone_totals[zone_seat_private(pivot) as usize], 20);

        // RandomOp rolled secret die `1..=6` into `seat_regs[pivot][2]` with `OwnerOnly` visibility!
        let rolled_die = st.seat_regs[pivot as usize][2];
        assert!((1..=6).contains(&rolled_die));
        let other = (pivot + 1) % 3;
        let obs_other_before = observe_state(&rule, &st, Some(other));
        let obs_pivot_before = observe_state(&rule, &st, Some(pivot));
        assert_eq!(obs_other_before.seats[pivot as usize].seat_regs[2], i32::MIN);
        assert_eq!(obs_other_before.seats[pivot as usize].seat_regs[3], i32::MIN);
        assert_eq!(obs_pivot_before.seats[pivot as usize].seat_regs[2], rolled_die);
        assert_eq!(obs_pivot_before.seats[pivot as usize].seat_regs[3], 7);

        // Asymmetric Simultaneous Blind Swap (`PlayerSelect::SimultaneousAll -> Box.seatSlot(2)`):
        // Pivot has bounds `[1, 2]`; non-pivot seats have bounds `[3, 3]`!
        assert_eq!(st.pending_mode, PendingMode::SimultaneousBarrier);
        let perm = SymmetryPermuter::from_seed(&rule, 2027001, true);
        let mut hist = Vec::new();
        for s in 0..3u8 {
            assert_eq!(st.current_seat, s);
            legal_actions(&rule, &st, &mut acts);
            if s == pivot {
                assert!(acts.iter().any(|a| a.total_cards == 1));
                assert!(acts.iter().any(|a| a.total_cards == 2));
                assert!(acts.iter().all(|a| a.total_cards == 1 || a.total_cards == 2));
                // Intentionally select 1 card for PivotSeat!
                let pick1 = *acts.iter().find(|a| a.total_cards == 1).unwrap();
                hist.push(TokenHistoryStep::record_before_step(&rule, &st, pick1));
                step(&rule, &mut st, pick1);
            } else {
                assert!(acts.iter().all(|a| a.total_cards == 3));
                let pick3 = acts[0];
                hist.push(TokenHistoryStep::record_before_step(&rule, &st, pick3));
                step(&rule, &mut st, pick3);
            }
            if s == 0 {
                // Mid-barrier check: seat 0's items sit inside `Box.seatSlot(2, 0)` and stay blind to seat 1!
                assert!(st.zone_totals[zone_seat_box(2, 0) as usize] > 0);
                legal_actions(&rule, &st, &mut acts);
                let enc1 = encode_episode_observation(&rule, &st, &hist, &acts, Some(1), &perm, Some(2048));
                assert!(enc1.sequence_tokens.iter().all(|&t| t < VOCAB_SIZE));
                let hist_slice = &enc1.sequence_tokens[enc1.static_prefix_len..(enc1.static_prefix_len + enc1.history_section_len)];
                assert!(hist_slice.contains(&TOK_HIDDEN_CARD));
            }
        }

        // KeeperOp::MoveBox (`ring_offset = +1`) atomically delivered `tmp[s] -> hand[(s+1)%3]` and emptied `tmp`!
        for s in 0..3u8 {
            assert_eq!(st.zone_totals[zone_seat_box(2, s) as usize], 0);
        }
        assert_eq!(st.zone_totals[zone_seat_private(pivot) as usize], 22);
        assert_eq!(st.zone_totals[zone_seat_private((pivot + 1) % 3) as usize], 15);
        assert_eq!(st.zone_totals[zone_seat_private((pivot + 2) % 3) as usize], 17);
        assert!(st.verify_conservation(&rule.expected_type_counts));

        // KeeperOp::SetVisVar flipped `seat_regs[pivot][2]` to `PublicAll`, while `seat_regs[pivot][3]` remained `OwnerOnly`!
        let obs_other_after = observe_state(&rule, &st, Some(other));
        assert_eq!(obs_other_after.seats[pivot as usize].seat_regs[2], rolled_die);
        assert_eq!(obs_other_after.seats[pivot as usize].seat_regs[3], i32::MIN);

        // Roll out Episode 1 to completion and test `MatchCarry` across Episode 2
        let mut rng = FastRng::from_seed(77777);
        let mut scratch = Vec::new();
        let (steps, fin1) = rollout_to_end(&rule, st, &mut rng, &mut scratch);
        assert!(steps > 0 && fin1.is_terminal());
        assert!(fin1.verify_conservation(&rule.expected_type_counts));
        let net_sum: i64 = fin1.money.net_delta[..3].iter().sum();
        assert_eq!(net_sum + fin1.money.rake_collected, 0);

        let carry1 = export_match_carry(&rule, &fin1);
        assert_eq!(carry1.carried_global_vars, vec![(5, 1)]);
        assert_eq!(carry1.carried_seat_vars[0].0, 4);
        assert_eq!(carry1.carried_seat_vars[0].1[pivot as usize], 1);

        let st2 = new_episode_with_carry(&rule, 2027002, &carry1);
        assert_eq!(st2.regs[5], 2);
        assert_eq!(st2.seat_regs[pivot as usize][4], 1);
    }

    #[test]
    fn test_v07_cross_genre_dice_cup_spatial_board_lines_and_automaton() {
        use crate::tokenizer::{encode_episode_observation, SymmetryPermuter, VOCAB_SIZE};

        let gd_rule = CompiledRule::compile(load_external_game_spec("guandan_108")).unwrap();
        let dice_rule =
            CompiledRule::compile(load_external_game_spec("dice_cup_clash_36")).unwrap();
        let grid_rule =
            CompiledRule::compile(load_external_game_spec("spatial_grid_line_36")).unwrap();
        assert!(!gd_rule.spec.blocks.is_empty());

        // 1. Dice Cup Game (`dice_cup_clash_36`): 36 6-sided dice, 1-pip universal wild ("飞"), RandomOp table & secret die
        assert_eq!(dice_rule.total_cards, 36);
        assert_eq!(dice_rule.num_types, 6);
        let st_d = new_episode(&dice_rule, 9911);
        assert_eq!(st_d.wild_mask, 1u128 << 0);
        assert!((1..=6).contains(&st_d.regs[1]));
        // 2x ⚅ (id=5) + 2x ⚀ wild (id=0) -> parses as 4-of-a-kind CupBomb (tier >= 1)!
        let bomb_cands =
            parse_played_cards(&dice_rule, 0, &st_d.eff_rank, st_d.wild_mask, None, &[(5, 2), (0, 2)]);
        assert!(bomb_cands.iter().any(|a| a.declared_tier >= 1));

        let mut scratch = Vec::new();
        for ep in 0..32u64 {
            let s0 = new_episode(&dice_rule, 51000 + ep);
            let mut rng = FastRng::from_seed(61000 + ep);
            let (steps, fin) = rollout_to_end(&dice_rule, s0, &mut rng, &mut scratch);
            assert!(steps > 0 && fin.is_terminal());
            assert!(fin.verify_conservation(&dice_rule.expected_type_counts));
            let net_sum: i64 = fin.money.net_delta[..3].iter().sum();
            assert_eq!(net_sum + fin.money.rake_collected, 0);
        }

        // 2. 2D 6x6 Spatial Board Line Game (`spatial_grid_line_36`): 4 directions + 2x2 center square + zero edge wrap!
        assert_eq!(grid_rule.total_cards, 36);
        assert_eq!(grid_rule.num_types, 36);
        let cell = |lbl: &str| -> u8 {
            grid_rule.spec.cards.iter().find(|c| c.label == lbl).unwrap().id
        };
        let st_g = new_episode(&grid_rule, 7722);
        // Horizontal 4-line: A1-A2-A3-A4 (bucket 2)
        let horiz = parse_played_cards(
            &grid_rule,
            0,
            &st_g.eff_rank,
            0,
            None,
            &[(cell("A1"), 1), (cell("A2"), 1), (cell("A3"), 1), (cell("A4"), 1)],
        );
        assert!(horiz.iter().any(|a| a.macro_bucket == 2 && a.declared_tier == 1));
        // Vertical 4-line: A3-B3-C3-D3 (bucket 3)
        let vert = parse_played_cards(
            &grid_rule,
            0,
            &st_g.eff_rank,
            0,
            None,
            &[(cell("A3"), 1), (cell("B3"), 1), (cell("C3"), 1), (cell("D3"), 1)],
        );
        assert!(vert.iter().any(|a| a.macro_bucket == 3 && a.declared_tier == 1));
        // Main diagonal `\` 4-line: A1-B2-C3-D4 (bucket 4)
        let mdiag = parse_played_cards(
            &grid_rule,
            0,
            &st_g.eff_rank,
            0,
            None,
            &[(cell("A1"), 1), (cell("B2"), 1), (cell("C3"), 1), (cell("D4"), 1)],
        );
        assert!(mdiag.iter().any(|a| a.macro_bucket == 4 && a.declared_tier == 1));
        // Anti-diagonal `/` 4-line: A4-B3-C2-D1 (bucket 5)
        let adiag = parse_played_cards(
            &grid_rule,
            0,
            &st_g.eff_rank,
            0,
            None,
            &[(cell("A4"), 1), (cell("B3"), 1), (cell("C2"), 1), (cell("D1"), 1)],
        );
        assert!(adiag.iter().any(|a| a.macro_bucket == 5 && a.declared_tier == 1));
        // Center 2x2 fortress square: C3-C4-D3-D4 (bucket 6, tier 2)
        let sq = parse_played_cards(
            &grid_rule,
            0,
            &st_g.eff_rank,
            0,
            None,
            &[(cell("C3"), 1), (cell("C4"), 1), (cell("D3"), 1), (cell("D4"), 1)],
        );
        assert!(sq.iter().any(|a| a.macro_bucket == 6 && a.declared_tier == 2));
        // Row-boundary non-wraparound invariant: A5-A6-B1 must NEVER match any line!
        let wrap = parse_played_cards(
            &grid_rule,
            0,
            &st_g.eff_rank,
            0,
            None,
            &[(cell("A5"), 1), (cell("A6"), 1), (cell("B1"), 1)],
        );
        assert!(wrap.is_empty(), "Off-board sentinel stride must reject row wraparound!");

        let perm = SymmetryPermuter::from_seed(&grid_rule, 7722, true);
        let mut acts = Vec::new();
        legal_actions(&grid_rule, &st_g, &mut acts);
        let enc = encode_episode_observation(&grid_rule, &st_g, &[], &acts, Some(0), &perm, Some(2048));
        assert!(enc.sequence_tokens.iter().all(|&t| t < VOCAB_SIZE));

        for ep in 0..32u64 {
            let s0 = new_episode(&grid_rule, 81000 + ep);
            let mut rng = FastRng::from_seed(91000 + ep);
            let (steps, fin) = rollout_to_end(&grid_rule, s0, &mut rng, &mut scratch);
            assert!(steps > 0 && fin.is_terminal());
            assert!(fin.verify_conservation(&grid_rule.expected_type_counts));
            let net_sum: i64 = fin.money.net_delta[..4].iter().sum();
            assert_eq!(net_sum + fin.money.rake_collected, 0);
        }
    }

    #[test]
    fn test_v08_nlh_call_ret_betting_and_pure_alu_all_in_side_pots() {
        use crate::machine::enter_block_public;
        use crate::tokenizer::{encode_episode_observation, SymmetryPermuter, TOK_FRAME_DEPTH_TAG, VOCAB_SIZE};

        let rule = CompiledRule::compile(load_external_game_spec("texas_holdem_nlh_52")).unwrap();
        let st0 = new_episode(&rule, 42);
        // Pre-Flop SB=10, BB=20 posted automatically, then `CALL @bet_street_entry` pushed FrameStack[0]!
        assert_eq!(st0.frame_depth, 1);
        assert_eq!(st0.money.pot, 30);
        assert_eq!(st0.seat_regs[1][0], 10);
        assert_eq!(st0.seat_regs[2][0], 20);

        let perm = SymmetryPermuter::from_seed(&rule, 808, true);
        let mut acts = Vec::new();
        legal_actions(&rule, &st0, &mut acts);
        assert!(!acts.is_empty());
        let enc = encode_episode_observation(&rule, &st0, &[], &acts, Some(0), &perm, Some(2048));
        assert!(enc.sequence_tokens.iter().all(|&t| t < VOCAB_SIZE));
        assert!(enc.sequence_tokens.contains(&TOK_FRAME_DEPTH_TAG));

        // Verify pure-ALU 3-player unequal All-In water-level main/side-pot + uncalled overbet refund (ZERO kernel Escrow!)
        let mut st_pot = new_episode(&rule, 100);
        let commits = [100i64, 500, 1000];
        let scores = [9000i32, 5000, 1000];
        st_pot.money.pot = 1600;
        for s in 0..3 {
            st_pot.money.entry_cap[s] = commits[s];
            st_pot.money.balance[s] = 0;
            st_pot.money.net_delta[s] = -commits[s];
            st_pot.seat_regs[s][0] = commits[s] as i32; // sCommitted
            st_pot.seat_regs[s][1] = 1; // sActive
            st_pot.seat_regs[s][2] = scores[s]; // sScore
        }
        let settle_pc = rule.spec.blocks.iter().position(|b| b.id == "settle_pots_cp_0").unwrap() as u8;
        enter_block_public(&rule, &mut st_pot, settle_pc);
        assert!(st_pot.is_terminal());
        assert_eq!(st_pot.money.pot, 0);
        assert_eq!(st_pot.money.balance[0], 300); // 100*3 main pot
        assert_eq!(st_pot.money.balance[1], 800); // (500-100)*2 side pot
        assert_eq!(st_pot.money.balance[2], 500); // (1000-500)*1 uncalled overbet refund
        assert_eq!(st_pot.money.net_delta[0] + st_pot.money.net_delta[1] + st_pot.money.net_delta[2], 0);

        let mut scratch = Vec::new();
        for ep in 0..48u64 {
            let s = new_episode(&rule, 92000 + ep);
            let mut rng = FastRng::from_seed(93000 + ep);
            let (steps, fin) = rollout_to_end(&rule, s, &mut rng, &mut scratch);
            assert!(steps > 0 && fin.is_terminal());
            assert_eq!(fin.money.pot, 0);
            assert_eq!(fin.frame_depth, 0);
            assert!(fin.verify_conservation(&rule.expected_type_counts));
            assert_eq!(fin.money.net_delta[..3].iter().sum::<i64>() + fin.money.rake_collected, 0);
        }
    }

    #[test]
    fn test_v08_board_graph_site_id_edges_bottom_draw_and_priority_interrupt_framestack() {
        use crate::state::{zone_seat_private, ActionOp, CardInst, ZONE_PUBLIC, ZONE_SOURCE};

        // `CardInst` shrunk to 8 bytes (`u128` feasibility masks hoisted to SoA `st.inst_feasible`)!
        assert_eq!(std::mem::size_of::<CardInst>(), 8);

        let rule = CompiledRule::compile(load_external_game_spec("board_graph_tactics_16")).unwrap();
        let n_cards = rule.total_cards as usize;
        assert!(rule.spec.blocks.iter().all(|b| matches!(
            b.kind,
            BlockKind::GuardJump { .. }
                | BlockKind::KeeperOp { .. }
                | BlockKind::RandomOp { .. }
                | BlockKind::PlayerSelect { .. }
                | BlockKind::PlayerYield { .. }
                | BlockKind::CallSub { .. }
                | BlockKind::RetSub { .. }
        )));

        let act_val = |a: &crate::state::VmAction| -> i32 {
            if a.declared_shape != 0 || a.param == 0 { a.declared_shape as i32 } else { a.param as i32 }
        };
        let mut st = new_episode(&rule, 77);
        let mut acts = Vec::new();
        legal_actions(&rule, &st, &mut acts);
        assert_eq!(acts.len(), 16);
        let pick5 = *acts.iter().find(|a| act_val(a) == 5).unwrap();
        let _ = step(&rule, &mut st, pick5);
        assert!(st.seat_regs[0][0] > 0);
        assert!(st.instances[..n_cards].iter().any(|c| c.zone_id == ZONE_PUBLIC && c.site_id == 5));

        let src_ids: Vec<usize> = (0..n_cards).filter(|&i| st.instances[i].zone_id == ZONE_SOURCE).collect();
        let (top_src, bot_src) = (*src_ids.first().unwrap(), *src_ids.last().unwrap());
        assert_ne!(top_src, bot_src);

        // PriorityInterrupt: Seat 0 passes, Seat 1 preempts -> pushes `post_interrupt` onto FrameStack & draws Source[Bottom]!
        for _ in 0..2 {
            legal_actions(&rule, &st, &mut acts);
            let chosen = if st.current_seat == 0 {
                *acts.iter().find(|a| a.op == ActionOp::Pass).unwrap()
            } else {
                *acts.iter().find(|a| a.op != ActionOp::Pass).unwrap()
            };
            let _ = step(&rule, &mut st, chosen);
        }
        assert_eq!(st.frame_depth, 1);
        assert_eq!(st.instances[top_src].zone_id, ZONE_SOURCE);
        assert_eq!(st.instances[bot_src].zone_id, zone_seat_private(1));

        // AdjacentAlongEdges from site 5 on 4x4 + X-diagonal [5,10] -> {1, 4, 6, 9, 10}
        legal_actions(&rule, &st, &mut acts);
        let mut adj: Vec<i32> = acts.iter().map(act_val).collect();
        adj.sort();
        assert_eq!(adj, vec![1, 4, 6, 9, 10]);
        let pick10 = *acts.iter().find(|a| act_val(a) == 10).unwrap();
        let _ = step(&rule, &mut st, pick10);
        assert_eq!(st.frame_depth, 0);
        assert!(!st.instances[..n_cards].iter().any(|c| c.zone_id == ZONE_PUBLIC && c.site_id == 5));
        assert!(st.instances[..n_cards].iter().any(|c| c.zone_id == ZONE_PUBLIC && c.site_id == 10));

        let mut scratch = Vec::new();
        for ep in 0..32u64 {
            let s = new_episode(&rule, 94000 + ep);
            let mut rng = FastRng::from_seed(95000 + ep);
            let (steps, fin) = rollout_to_end(&rule, s, &mut rng, &mut scratch);
            assert!(steps > 0 && fin.is_terminal() && fin.frame_depth == 0);
            assert!(fin.verify_conservation(&rule.expected_type_counts));
            assert_eq!(fin.money.net_delta[..2].iter().sum::<i64>() + fin.money.rake_collected, 0);
        }
    }

    #[test]
    fn test_v09_all_14_games_pure_7_block_risc_isa() {
        let ws = locate_workspace_root(None);
        let games_dir = ws.join("games");
        let mut paths: Vec<PathBuf> = std::fs::read_dir(&games_dir)
            .expect("read games dir")
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("ts"))
            .collect();
        paths.sort();
        assert_eq!(paths.len(), 17);

        let mut scratch = Vec::new();
        for path in &paths {
            let rule = compile_ts_file(path)
                .unwrap_or_else(|e| panic!("failed to compile {:?}: {}", path, e));
            assert!(!rule.spec.blocks.is_empty());
            for blk in &rule.spec.blocks {
                assert!(matches!(
                    blk.kind,
                    BlockKind::GuardJump { .. }
                        | BlockKind::KeeperOp { .. }
                        | BlockKind::RandomOp { .. }
                        | BlockKind::PlayerSelect { .. }
                        | BlockKind::CallSub { .. }
                        | BlockKind::RetSub { .. }
                        | BlockKind::PlayerYield { .. }
                ));
            }
            for seed in 0..8u64 {
                let s = new_episode(&rule, 0x0900_0000 + seed);
                let mut rng = FastRng::from_seed(0x0900_CAFE ^ seed);
                let (steps, fin) = rollout_to_end(&rule, s, &mut rng, &mut scratch);
                assert!(steps > 0 && fin.is_terminal(), "game '{}' failed rollout", rule.spec.title);
                assert!(fin.verify_conservation(&rule.expected_type_counts));
                let net_sum: i64 = fin.money.net_delta[..(rule.spec.num_seats as usize)].iter().sum();
                assert_eq!(net_sum + fin.money.pot + fin.money.rake_collected, 0, "zero-sum violated in '{}'", rule.spec.title);
            }
        }
    }

    #[test]
    fn test_v10_zero_copy_batch_ffi_and_pure_3_vpu_isa() {
        use std::sync::Arc;
        use crate::ffi::{BatchEnv, ACTION_TOKEN_STRIDE};
        use crate::tokenizer::VOCAB_SIZE;

        let ws = locate_workspace_root(None);
        let mut paths: Vec<PathBuf> = std::fs::read_dir(ws.join("games"))
            .expect("read games dir")
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("ts"))
            .collect();
        paths.sort();
        assert_eq!(paths.len(), 17);

        let (b, seq_cap, act_cap) = (8usize, 768usize, 64usize);
        let mut obs_tokens = vec![0u16; b * seq_cap];
        let mut obs_lens = vec![0u16; b];
        let mut act_tokens = vec![0u16; b * act_cap * ACTION_TOKEN_STRIDE];
        let mut act_token_lens = vec![0u8; b * act_cap];
        let mut legal_mask = vec![0u8; b * act_cap];
        let mut num_legal = vec![0u16; b];
        let mut cur_seat = vec![0u8; b];
        let mut act_idx = vec![0u16; b];
        let mut rewards = vec![0.0f32; b * MAX_SEATS];
        let mut dones = vec![0u8; b];
        let mut win_grp = vec![-1i8; b];
        let mut ep_ids = vec![0u64; b];
        let mut prev_actors = vec![0u8; b];
        let mut term_flags = vec![0u8; b];
        let mut last_ev_toks = vec![0u16; b * ACTION_TOKEN_STRIDE];
        let mut last_ev_lens = vec![0u8; b];
        let mut val_lo = vec![0u8; b * MAX_SEATS];
        let mut val_hi = vec![0u8; b * MAX_SEATS];
        let mut val_w = vec![0.0f32; b * MAX_SEATS];
        let mut unit_stakes = vec![0.0f32; b];

        for path in &paths {
            let rule = Arc::new(compile_ts_file(path).expect("compile ts"));
            let mut env = BatchEnv::new(Arc::clone(&rule), b, 0x1000_2027, seq_cap, act_cap, true);
            for step_k in 0..32usize {
                env.encode_into(
                    &mut obs_tokens,
                    &mut obs_lens,
                    &mut act_tokens,
                    &mut act_token_lens,
                    &mut legal_mask,
                    &mut num_legal,
                    &mut cur_seat,
                );
                for i in 0..b {
                    let olen = obs_lens[i] as usize;
                    assert!((16..=seq_cap).contains(&olen));
                    let nleg = num_legal[i] as usize;
                    assert!(nleg >= 1);
                    act_idx[i] = ((step_k + i * 3) % nleg) as u16;
                }
                assert!(obs_tokens.iter().all(|&t| t < VOCAB_SIZE));
                assert!(act_tokens.iter().all(|&t| t < VOCAB_SIZE));
                env.step_into(
                    &act_idx,
                    true,
                    &mut rewards,
                    &mut dones,
                    &mut win_grp,
                    &mut ep_ids,
                    &mut prev_actors,
                    &mut term_flags,
                    &mut last_ev_toks,
                    &mut last_ev_lens,
                    &mut val_lo,
                    &mut val_hi,
                    &mut val_w,
                    &mut unit_stakes,
                );
            }
        }
    }

    #[test]
    fn test_v11_five_pillars_risc_rng_determinize_rays_and_ismcts() {
        use crate::ffi::BatchEnv;
        use crate::pattern::best_partition_tier;
        use crate::snapshot::fork_determinized_worlds;
        use crate::ts_frontend::{compile_rule_source, compile_ts_file};
        use std::sync::Arc;

        // Pillar 1: Advancing rng_state across RedealEpisode produces distinct hands
        let ddz = compile_ts_file(&PathBuf::from("games/doudizhu_54.ts")).unwrap();
        let mut st = new_episode(&ddz, 20261224);
        let hand_before = st.zone_counts[zone_seat_private(0) as usize];
        let rng_before = st.rng_state;
        crate::machine_automaton::exec_random_op(&ddz, &mut st, &RandomMicroOp::RedealEpisode);
        assert_ne!(st.rng_state, rng_before);
        assert_ne!(st.zone_counts[zone_seat_private(0) as usize], hand_before);

        // Pillar 2: Zero-cheat determinization resamples hidden roles & hidden RollVar regs
        let sgs = compile_ts_file(&PathBuf::from("games/sanguosha_poker_108.ts")).unwrap();
        let st_sgs = new_episode(&sgs, 77);
        let worlds = fork_determinized_worlds(&sgs, &st_sgs, Some(1), 24, 9001);
        let mut saw_diff_role = false;
        for w in &worlds {
            assert_eq!(w.partition_group[1], st_sgs.partition_group[1]);
            assert_eq!(w.partition_group[st_sgs.pivot_seat as usize], 0);
            if w.partition_group != st_sgs.partition_group {
                saw_diff_role = true;
            }
        }
        assert!(saw_diff_role, "hidden roles must be resampled across IS-MCTS worlds");

        let asym = compile_ts_file(&PathBuf::from("games/asymmetric_blind_swap_54.ts")).unwrap();
        let mut st_asym = new_episode(&asym, 123);
        let mut acts = Vec::new();
        while !st_asym.is_terminal() && st_asym.seat_regs[st_asym.pivot_seat as usize][2] == 0 {
            legal_actions(&asym, &st_asym, &mut acts);
            step(&asym, &mut st_asym, acts[0]).unwrap();
        }
        let non_piv = (st_asym.pivot_seat + 1) % 3;
        let die_worlds = fork_determinized_worlds(&asym, &st_asym, Some(non_piv), 24, 5555);
        let mut distinct_dice = std::collections::BTreeSet::new();
        for w in &die_worlds {
            let d = w.seat_regs[st_asym.pivot_seat as usize][2];
            assert!((1..=6).contains(&d));
            distinct_dice.insert(d);
        }
        assert!(distinct_dice.len() >= 2, "hidden RollVar die must resample without leaking truth");

        // Pillar 4a: DisjointDomainCover + PartitionPatternSpec tier
        let ray_and_cover_ts = r#"
          import { Block, Box, Card, Count, Dest, Guard, Money, Op, Pattern, Seat, Zone, defineProgram } from "../stdlib";
          const cards = [
            Card.def({ id: 0, label: "R0", group: 0, rank: 10, coords: [1, -1], count: 2 }),
            Card.def({ id: 1, label: "R1", group: 0, rank: 11, coords: [2, -1], count: 2 }),
            Card.def({ id: 2, label: "R2", group: 0, rank: 12, coords: [4, -1], count: 2 }),
            Card.def({ id: 3, label: "E0", group: 1, rank: 10, coords: [7, -1], count: 2 }),
          ];
          export default defineProgram({
            title: "RayHurdleCaptureTest",
            seats: 2,
            cards,
            partitionMode: "Independent",
            money: Money.ledger({ initial: 100, allowNegative: true }),
            partitionPatterns: [
              Pattern.disjointDomainCover("Gap3Cover", [0, 1, 2, 3], 3, { minCoordGap: 3, tier: 4 }),
            ],
            setup: Zone.setup({
              perSeat: 0,
              boxes: [
                Box.declGlobal(4, {
                  sites: 5,
                  ordered: true,
                  visExist: "PublicAll",
                  visIdentity: "PublicAll",
                  rays: [[0, 1, 0], [1, 2, 0], [2, 3, 0], [3, 4, 0]],
                }),
              ],
              initialActor: { FixedSeat: 0 },
            }),
            blocks: [
              Block.keeperOp("p0", { op: { MoveBox: { from_box: Box.global(0), to_box: Box.global(4), from_site: "Top", to_site: { Exact: 0 }, ring_offset: null, max_items: Count.fixed(1), vis: "PublicAll", set_group_reg_from_last: null, set_pivot_to: null } }, nextBlock: "p2" }),
              Block.keeperOp("p2", { op: { MoveBox: { from_box: Box.global(0), to_box: Box.global(4), from_site: "Top", to_site: { Exact: 2 }, ring_offset: null, max_items: Count.fixed(1), vis: "PublicAll", set_group_reg_from_last: null, set_pivot_to: null } }, nextBlock: "p4" }),
              Block.keeperOp("p4", { op: { MoveBox: { from_box: Box.global(0), to_box: Box.global(4), from_site: "Bottom", to_site: { Exact: 4 }, ring_offset: null, max_items: Count.fixed(1), vis: "PublicAll", set_group_reg_from_last: null, set_pivot_to: null } }, nextBlock: "qg4" }),
              Block.keeperOp("qg4", { op: { QuerySitePiece: { box_addr: Box.global(4), site: Op.const(4), out_group_var: Dest.global(1) } }, nextBlock: "ag" }),
              Block.keeperOp("ag", { op: { AluCompute: { dst: Dest.global(2), op: "Sub", lhs: Op.const(1), rhs: Op.global(1) } }, nextBlock: "jmp" }),
              Block.playerYield("jmp", {
                schedule: { Single: Seat.fixed(0) },
                domain: {
                  BoardSite: {
                    target_box: Box.global(4),
                    site_filter: { ReachableAlongGraph: { box_decl_slot: 4, from_site_var: Op.const(0), max_steps: 4, follow_same_dir: true, exact_hurdles: 1, dest_occupancy: 1, exclude_occupant_group: Op.global(2) } },
                    move_from_box: Box.global(4),
                    move_from_site: { Exact: 0 },
                    displace_to_box: Box.global(1),
                    out_site_var: Dest.global(0),
                    vis: "PublicAll",
                  },
                },
                nextBlock: "fin",
              }),
              Block.keeperOp("fin", { op: { SetTerminal: {} }, nextBlock: "HALT" }),
            ],
          });
        "#;
        let rc_rule = compile_rule_source(ray_and_cover_ts, "ray_cover.ts").unwrap();
        let mut counts = [0u8; MAX_TYPES];
        counts[0] = 1; counts[2] = 1; counts[3] = 1; // coords 1, 4, 7 -> gap >= 3!
        assert_eq!(best_partition_tier(&rc_rule, &counts, None, 0), Some(4));
        counts[2] = 0; counts[1] = 1; // coords 1, 2, 7 -> gap 1 < 3 -> fails!
        assert_eq!(best_partition_tier(&rc_rule, &counts, None, 0), None);

        // Pillar 4b: Cannon hurdle jump along ray + enemy-only capture + particle-conserving displacement
        let mut rc_st = new_episode(&rc_rule, 1);
        legal_actions(&rc_rule, &rc_st, &mut acts);
        assert_eq!(acts.len(), 1);
        assert_eq!(acts[0].param, 4, "must jump over single hurdle at site 2 to capture enemy group 1 at site 4");
        let tot_before: u16 = rc_st.zone_totals.iter().sum();
        step(&rc_rule, &mut rc_st, acts[0]).unwrap();
        let tot_after: u16 = rc_st.zone_totals.iter().sum();
        assert_eq!(tot_before, tot_after, "capture displacement must strictly conserve particles");
        assert_eq!(rc_st.zone_totals[ZONE_PUBLIC as usize], 1);

        // Pillar 5: BatchEnv clone_determinize + rollout_into
        let arc_ddz = Arc::new(ddz);
        let env = BatchEnv::new(arc_ddz, 2, 42, 512, 64, true);
        let mut forked = env.clone_determinize(0, 8, 0, 999);
        let mut rews = vec![0.0f32; 8 * MAX_SEATS];
        let mut rsteps = vec![0u32; 8];
        let mut wgrp = vec![0i8; 8];
        forked.rollout_into(0, 777, &mut rews, &mut rsteps, &mut wgrp);
        assert!(rsteps.iter().all(|&s| s > 0));
    }

    #[test]
    fn test_v13_hot_cold_state_ugbc_verifier_and_training_hooks() {
        use crate::bytecode::{decode_ugbc_bytes, encode_ugbc_bytes, run_differential_audit};
        use crate::compiler::{CompiledBlock, CompiledCardRom};
        use crate::ffi::{BatchEnv, ACTION_TOKEN_STRIDE};
        use crate::server::discover_external_games;
        use crate::snapshot::{compute_infoset_key, fork_determinized_worlds};
        use crate::state::{CardInst, VmState};
        use crate::tokenizer::{
            BELIEF_NUM_CONTAINERS, FAST_LEAF_FEATURE_DIM, TOK_HIDDEN_ZONE_ANCHOR, TOK_SEAT_ANCHOR,
        };
        use crate::ts_frontend::{compile_ts_file, locate_workspace_root};
        use std::sync::Arc;

        // 1. Hot/Cold struct layout invariants: CardInst == 8B, CompiledCardRom <= 24B, CompiledBlock <= 64B
        assert_eq!(std::mem::size_of::<CardInst>(), 8);
        assert!(std::mem::size_of::<CompiledCardRom>() <= 24);
        assert!(std::mem::size_of::<CompiledBlock>() <= 64);
        assert!(
            std::mem::size_of::<VmState>() < 20_000,
            "VmState size {} expected < 20,000 bytes after hot/cold split",
            std::mem::size_of::<VmState>()
        );

        // 2. Anti-Strategy-Fusion: distinct determinized hidden worlds share identical observer InfoSetKey
        let sgs = compile_ts_file(&PathBuf::from("games/sanguosha_poker_108.ts")).unwrap();
        let st_sgs = new_episode(&sgs, 2026);
        let obs = st_sgs.current_seat;
        let worlds = fork_determinized_worlds(&sgs, &st_sgs, Some(obs), 12, 8888);
        let base_key = compute_infoset_key(&sgs, &worlds[0], obs);
        for w in &worlds[1..] {
            assert_eq!(
                compute_infoset_key(&sgs, w, obs),
                base_key,
                "InfoSetKey must never leak opponent hidden hands or hidden roles"
            );
        }

        // 3. Stripped `.ugbc` zero-string binary round-trip + tamper detection + static infinite-loop rejection
        let mut ugbc_buf = encode_ugbc_bytes(&sgs, true).unwrap();
        let reloaded = decode_ugbc_bytes(&ugbc_buf).unwrap();
        assert_eq!(reloaded.canonical_ir_tokens, sgs.canonical_ir_tokens);
        assert!(reloaded.spec.title.is_empty());
        assert!(reloaded.spec.cards.iter().all(|c| c.label.is_empty()));
        let last_idx = ugbc_buf.len() - 1;
        ugbc_buf[last_idx] ^= 0x55;
        assert!(decode_ugbc_bytes(&ugbc_buf).is_err(), "Tampered .ugbc must fail checksum");

        let mut bad_loop_spec = sgs.spec.clone();
        bad_loop_spec.blocks = vec![BlockSpec {
            id: "spin_forever".into(),
            kind: BlockKind::KeeperOp {
                op: KeeperMicroOp::SetGlobalVar {
                    reg: 0,
                    val: 1,
                    add: true,
                    vis: BoxVisSpec::PublicAll,
                },
                next_block: "spin_forever".into(),
            },
        }];
        let loop_err = CompiledRule::compile(bad_loop_spec).unwrap_err();
        assert!(
            loop_err.contains("infinite loop"),
            "Expected static infinite-loop verifier rejection, got: {}",
            loop_err
        );

        // 4. All 17 external games pass differential audit (.ugbc round-trip, Scalar vs SIMD, UGST, conservation & zero-sum)
        let ws = locate_workspace_root(None);
        let all_games = discover_external_games(&ws).unwrap();
        assert_eq!(all_games.len(), 17);
        for (key, _src, rule) in &all_games {
            let audit = run_differential_audit(key, rule, 8, 20261230).unwrap();
            assert!(audit.scalar_vs_simd_exact && audit.ugbc_roundtrip_exact && audit.ugst_snapshot_exact);
            assert!(audit.conservation_all_ok && audit.zero_sum_all_ok);
        }

        // 5. Full-pipeline zero-copy Transformer training hooks & UGST slot checkpointing
        let b = 4usize;
        let l = 1024usize;
        let a = 64usize;
        let mut env = BatchEnv::new(Arc::new(reloaded), b, 4242, l, a, true);
        let mut obs_toks = vec![0u16; b * l];
        let mut obs_lens = vec![0u16; b];
        let mut act_toks = vec![0u16; b * a * ACTION_TOKEN_STRIDE];
        let mut act_tok_lens = vec![0u8; b * a];
        let mut leg_mask = vec![0u8; b * a];
        let mut num_leg = vec![0u16; b];
        let mut cur_seat = vec![0u8; b];
        env.encode_into(
            &mut obs_toks,
            &mut obs_lens,
            &mut act_toks,
            &mut act_tok_lens,
            &mut leg_mask,
            &mut num_leg,
            &mut cur_seat,
        );

        let mut p_lens = vec![0u16; b];
        let mut h_lens = vec![0u16; b];
        let mut d_lens = vec![0u16; b];
        let mut ntp_starts = vec![0u16; b];
        let mut ntp_ends = vec![0u16; b];
        let mut seat_anc = vec![0i16; b * MAX_SEATS];
        let mut hz_anc = vec![0i16; b * 3];
        let mut macro_b = vec![0u8; b * a];
        let mut decl_k = vec![0i16; b * a];
        let mut act_sigs = vec![0u64; b * a];
        let mut ikeys = vec![0u64; b];
        let mut cfactors = vec![0u16; b];
        env.encode_metadata_into(
            &mut p_lens,
            &mut h_lens,
            &mut d_lens,
            &mut ntp_starts,
            &mut ntp_ends,
            &mut seat_anc,
            &mut hz_anc,
            &mut macro_b,
            &mut decl_k,
            &mut act_sigs,
            &mut ikeys,
            &mut cfactors,
        );

        let mut belief_mat = vec![0u8; b * BELIEF_NUM_CONTAINERS * MAX_TYPES];
        let mut hid_caps = vec![0u16; b * BELIEF_NUM_CONTAINERS];
        let mut unseen = vec![0u8; b * MAX_TYPES];
        env.encode_belief_targets_into(&mut belief_mat, &mut hid_caps, &mut unseen);

        let mut leaf_feat = vec![0.0f32; b * FAST_LEAF_FEATURE_DIM];
        env.encode_leaf_features_into(&mut leaf_feat);
        assert!(leaf_feat.iter().all(|v| v.is_finite()));

        for i in 0..b {
            assert_eq!(p_lens[i] + h_lens[i] + d_lens[i], obs_lens[i]);
            for r in 0..(sgs.spec.num_seats as usize) {
                let pos = seat_anc[i * MAX_SEATS + r];
                assert!(pos >= 0 && (pos as u16) < obs_lens[i]);
                assert_eq!(obs_toks[i * l + pos as usize], TOK_SEAT_ANCHOR);
            }
            for z in 0..3 {
                let zpos = hz_anc[i * 3 + z];
                if zpos >= 0 {
                    assert_eq!(obs_toks[i * l + zpos as usize], TOK_HIDDEN_ZONE_ANCHOR);
                }
            }
            let mat_off = i * BELIEF_NUM_CONTAINERS * MAX_TYPES;
            let mut col_sums = [0u16; MAX_TYPES];
            for m in 0..BELIEF_NUM_CONTAINERS {
                let mut rsum = 0u16;
                for c in 0..MAX_TYPES {
                    let v = belief_mat[mat_off + m * MAX_TYPES + c] as u16;
                    rsum += v;
                    col_sums[c] += v;
                }
                assert_eq!(rsum, hid_caps[i * BELIEF_NUM_CONTAINERS + m]);
            }
            for c in 0..MAX_TYPES {
                assert_eq!(col_sums[c], unseen[i * MAX_TYPES + c] as u16);
            }
        }

        let saved_ikey = ikeys[0];
        let snap0 = env.save_slot_bytes(0);
        let mut rews = vec![0.0f32; b * MAX_SEATS];
        let mut dones = vec![0u8; b];
        let mut wgrp = vec![0i8; b];
        let mut ep_ids = vec![0u64; b];
        let mut prev_actors = vec![0u8; b];
        let mut term_flags = vec![0u8; b];
        let mut last_ev_toks = vec![0u16; b * ACTION_TOKEN_STRIDE];
        let mut last_ev_lens = vec![0u8; b];
        let mut val_lo = vec![0u8; b * MAX_SEATS];
        let mut val_hi = vec![0u8; b * MAX_SEATS];
        let mut val_w = vec![0.0f32; b * MAX_SEATS];
        let mut unit_stakes = vec![0.0f32; b];
        env.step_into(
            &[0, 0, 0, 0],
            true,
            &mut rews,
            &mut dones,
            &mut wgrp,
            &mut ep_ids,
            &mut prev_actors,
            &mut term_flags,
            &mut last_ev_toks,
            &mut last_ev_lens,
            &mut val_lo,
            &mut val_hi,
            &mut val_w,
            &mut unit_stakes,
        );
        env.load_slot_bytes(0, &snap0).unwrap();
        env.encode_metadata_into(
            &mut p_lens,
            &mut h_lens,
            &mut d_lens,
            &mut ntp_starts,
            &mut ntp_ends,
            &mut seat_anc,
            &mut hz_anc,
            &mut macro_b,
            &mut decl_k,
            &mut act_sigs,
            &mut ikeys,
            &mut cfactors,
        );
        assert_eq!(ikeys[0], saved_ikey);
    }

    #[test]
    fn test_phase1_zero_truncation_14_pairs_and_stratified_macro_bucket_sampling() {
        use crate::ffi::{select_stratified_legal_actions, BatchEnv, ACTION_TOKEN_STRIDE};
        use crate::snapshot::{action_signature, compute_infoset_key};
        use crate::tokenizer::{
            encode_action_tokens, encode_action_tokens_into, encode_history_step_into,
            SymmetryPermuter, TokenHistoryStep, MAX_ACTION_TOKENS, TOK_BOS_ACTION, TOK_EOS_ACTION,
            TOK_EVT_STEP, VOCAB_SIZE,
        };
        use std::sync::Arc;

        assert_eq!(ACTION_TOKEN_STRIDE, 40);
        assert_eq!(MAX_ACTION_TOKENS, 40);

        // 1. Extreme 14-pair max-load VmAction with target_seat >= 0 -> exact 39 tokens, zero truncation!
        let rule = CompiledRule::compile(load_external_game_spec("guandan_108")).unwrap();
        let perm = SymmetryPermuter::from_seed(&rule, 20261231, true);
        let mut full_act = VmAction::empty(ActionOp::EmitSubset, 1);
        full_act.target_seat = 3;
        full_act.macro_bucket = 9;
        full_act.declared_tier = 2;
        full_act.declared_key = 14;
        full_act.param = 5;
        for pid in 0..14u8 {
            full_act.push_card(pid, 2);
        }
        assert_eq!(full_act.num_pairs, 14);
        assert_eq!(full_act.total_cards, 28);

        let mut act_buf = [0u16; MAX_ACTION_TOKENS];
        let act_len = encode_action_tokens_into(&full_act, Some(0), 4, &perm, &mut act_buf);
        assert_eq!(act_len, 39);
        assert!((act_len as usize) <= ACTION_TOKEN_STRIDE);
        assert_eq!(act_buf[0], TOK_BOS_ACTION);
        assert_eq!(act_buf[(act_len as usize) - 1], TOK_EOS_ACTION);
        assert!(act_buf[..(act_len as usize)].iter().all(|&t| t < VOCAB_SIZE));
        assert_eq!(
            encode_action_tokens(&full_act, Some(0), 4, &perm),
            &act_buf[..(act_len as usize)]
        );

        let st0 = new_episode(&rule, 77);
        let full_ev = TokenHistoryStep::record_before_step(&rule, &st0, full_act);
        let mut ev_buf = [0u16; MAX_ACTION_TOKENS];
        let ev_len = encode_history_step_into(&full_ev, Some(0), 4, &perm, &mut ev_buf);
        assert_eq!(ev_len, 39);
        assert_eq!(ev_buf[0], TOK_EVT_STEP);
        assert!(ev_buf[..(ev_len as usize)].iter().all(|&t| t < VOCAB_SIZE));

        // 2. 500 synthetic legal actions across 6 macro_buckets + Pass/ExposeTuple/DeclarePartition -> 64 slots
        let mut synth = Vec::with_capacity(500);
        synth.push(VmAction::empty(ActionOp::Pass, 0));
        let mut exp_act = VmAction::empty(ActionOp::ExposeTuple, 0);
        exp_act.param = 2;
        synth.push(exp_act);
        let mut dec_act = VmAction::empty(ActionOp::DeclarePartition, 0);
        dec_act.declared_tier = 4;
        synth.push(dec_act);

        let bucket_sizes = [120usize, 110, 95, 75, 55, 42]; // 3 + 497 = 500 actions across 6 buckets
        let mut expected_must_keep = vec![0u16, 1u16, 2u16];
        for (b_off, &b_cnt) in bucket_sizes.iter().enumerate() {
            let bucket_id = (b_off + 1) as u8;
            let first_idx = synth.len() as u16;
            let high_tier_pos = b_cnt / 2;
            for k in 0..b_cnt {
                let mut a = VmAction::empty(ActionOp::EmitSubset, 0);
                a.macro_bucket = bucket_id;
                a.declared_key = (k as i16) - 10;
                a.declared_tier = if k == high_tier_pos { 7 } else { 1 };
                a.push_card((k % 50) as u8, 1);
                synth.push(a);
            }
            let last_idx = (synth.len() - 1) as u16;
            let tier_idx = first_idx + (high_tier_pos as u16);
            expected_must_keep.push(first_idx);
            expected_must_keep.push(last_idx);
            expected_must_keep.push(tier_idx);
        }
        assert_eq!(synth.len(), 500);

        let mut selected = Vec::new();
        select_stratified_legal_actions(&synth, 64, 0xCAFE_2026, &mut selected);
        assert_eq!(selected.len(), 64);
        for w in selected.windows(2) {
            assert!(w[0] < w[1], "selected_action_indices must be strictly ascending & unique");
        }
        for must_idx in expected_must_keep {
            assert!(
                selected.contains(&must_idx),
                "stratified sampler dropped mandatory representative index {}",
                must_idx
            );
        }

        // 3. End-to-end `encode` -> `step(k)` exact mapping when `choice_factors > max_actions`
        let arc_rule = Arc::new(rule);
        let mut small_env = BatchEnv::new(Arc::clone(&arc_rule), 1, 1024, 1024, 8, true);
        let mut obs_toks = vec![0u16; 1024];
        let mut obs_lens = vec![0u16; 1];
        let mut act_toks = vec![0u16; 8 * ACTION_TOKEN_STRIDE];
        let mut act_lens = vec![0u8; 8];
        let mut leg_mask = vec![0u8; 8];
        let mut num_leg = vec![0u16; 1];
        let mut cur_seat = vec![0u8; 1];
        let mut p_lens = vec![0u16; 1];
        let mut h_lens = vec![0u16; 1];
        let mut d_lens = vec![0u16; 1];
        let mut ntp_s = vec![0u16; 1];
        let mut ntp_e = vec![0u16; 1];
        let mut seat_anc = vec![0i16; MAX_SEATS];
        let mut hz_anc = vec![0i16; 3];
        let mut macro_b = vec![0u8; 8];
        let mut decl_k = vec![0i16; 8];
        let mut act_sigs = vec![0u64; 8];
        let mut ikeys = vec![0u64; 1];
        let mut cfactors = vec![0u16; 1];

        let mut verified_cropped_state = false;
        for _ in 0..20 {
            small_env.encode_into(
                &mut obs_toks,
                &mut obs_lens,
                &mut act_toks,
                &mut act_lens,
                &mut leg_mask,
                &mut num_leg,
                &mut cur_seat,
            );
            small_env.encode_metadata_into(
                &mut p_lens,
                &mut h_lens,
                &mut d_lens,
                &mut ntp_s,
                &mut ntp_e,
                &mut seat_anc,
                &mut hz_anc,
                &mut macro_b,
                &mut decl_k,
                &mut act_sigs,
                &mut ikeys,
                &mut cfactors,
            );
            if cfactors[0] > 8 {
                assert_eq!(num_leg[0], 8);
                let root_act_sigs = act_sigs.clone();
                let root_macro_b = macro_b.clone();
                let root_decl_k = decl_k.clone();
                let snap = small_env.save_slot_bytes(0);
                let raw_st = crate::bytecode::decode_state_bytes(&arc_rule, &snap).unwrap();
                let mut raw_acts = Vec::new();
                legal_actions(&arc_rule, &raw_st, &mut raw_acts);
                assert_eq!(raw_acts.len(), cfactors[0] as usize);

                for pick_k in 0..8usize {
                    small_env.load_slot_bytes(0, &snap).unwrap();
                    let expected_sig = root_act_sigs[pick_k];
                    let expected_mb = root_macro_b[pick_k];
                    let expected_dk = root_decl_k[pick_k];
                    let matched_raw = *raw_acts
                        .iter()
                        .find(|a| {
                            action_signature(a) == expected_sig
                                && a.macro_bucket == expected_mb
                                && a.declared_key == expected_dk
                        })
                        .expect("exported signature must exist in legal_actions");
                    let mut ref_st = raw_st;
                    crate::machine::step_fast(&arc_rule, &mut ref_st, matched_raw, None);
                    let ref_ikey = compute_infoset_key(&arc_rule, &ref_st, ref_st.current_seat);

                    let (mut rews, mut dones, mut wgrp) = (vec![0.0; MAX_SEATS], vec![0], vec![0]);
                    let (mut ep_ids, mut p_act, mut tflags) = (vec![0u64], vec![0u8], vec![0u8]);
                    let (mut lev_t, mut lev_l) = (vec![0u16; ACTION_TOKEN_STRIDE], vec![0u8]);
                    let (mut vlo, mut vhi, mut vw, mut ust) = (
                        vec![0u8; MAX_SEATS],
                        vec![0u8; MAX_SEATS],
                        vec![0.0f32; MAX_SEATS],
                        vec![0.0f32; 1],
                    );
                    small_env.step_into(
                        &[pick_k as u16],
                        false,
                        &mut rews,
                        &mut dones,
                        &mut wgrp,
                        &mut ep_ids,
                        &mut p_act,
                        &mut tflags,
                        &mut lev_t,
                        &mut lev_l,
                        &mut vlo,
                        &mut vhi,
                        &mut vw,
                        &mut ust,
                    );
                    small_env.encode_metadata_into(
                        &mut p_lens,
                        &mut h_lens,
                        &mut d_lens,
                        &mut ntp_s,
                        &mut ntp_e,
                        &mut seat_anc,
                        &mut hz_anc,
                        &mut macro_b,
                        &mut decl_k,
                        &mut act_sigs,
                        &mut ikeys,
                        &mut cfactors,
                    );
                    assert_eq!(ikeys[0], ref_ikey, "step(k) must execute exact selected action k");
                }
                verified_cropped_state = true;
                break;
            }
            let (mut rews, mut dones, mut wgrp) = (vec![0.0; MAX_SEATS], vec![0], vec![0]);
            let (mut ep_ids, mut p_act, mut tflags) = (vec![0u64], vec![0u8], vec![0u8]);
            let (mut lev_t, mut lev_l) = (vec![0u16; ACTION_TOKEN_STRIDE], vec![0u8]);
            let (mut vlo, mut vhi, mut vw, mut ust) = (
                vec![0u8; MAX_SEATS],
                vec![0u8; MAX_SEATS],
                vec![0.0f32; MAX_SEATS],
                vec![0.0f32; 1],
            );
            small_env.step_into(
                &[0],
                true,
                &mut rews,
                &mut dones,
                &mut wgrp,
                &mut ep_ids,
                &mut p_act,
                &mut tflags,
                &mut lev_t,
                &mut lev_l,
                &mut vlo,
                &mut vhi,
                &mut vw,
                &mut ust,
            );
        }
        assert!(verified_cropped_state, "must encounter >8 legal actions in guandan_108");
    }

    #[test]
    fn test_phase1_terminal_idempotence_autoreset_boundary_and_max_steps_flag() {
        use crate::ffi::{
            BatchEnv, ACTION_TOKEN_STRIDE, TERM_NONE, TERM_NORMAL, TERM_TRUNCATED_MAX_STEPS,
        };
        use crate::tokenizer::{TOK_BLK_HALT, TOK_EVT_STEP, TOK_MODE_TERMINAL, VOCAB_SIZE};
        use std::sync::Arc;

        let rule = Arc::new(CompiledRule::compile(load_external_game_spec("doudizhu_54")).unwrap());
        let b = 4usize;
        let l = 1024usize;
        let a = 128usize;

        // 1. `auto_reset = false`: step until all 4 slots finish, then step 5 extra times idempotently
        let mut env = BatchEnv::new(Arc::clone(&rule), b, 20261231, l, a, true);
        let mut obs_toks = vec![0u16; b * l];
        let mut obs_lens = vec![0u16; b];
        let mut act_toks = vec![0u16; b * a * ACTION_TOKEN_STRIDE];
        let mut act_lens = vec![0u8; b * a];
        let mut leg_mask = vec![0u8; b * a];
        let mut num_leg = vec![0u16; b];
        let mut cur_seat = vec![0u8; b];
        let mut act_idx = vec![0u16; b];
        let mut rews = vec![0.0f32; b * MAX_SEATS];
        let mut dones = vec![0u8; b];
        let mut wgrp = vec![0i8; b];
        let mut ep_ids = vec![0u64; b];
        let mut prev_actors = vec![0u8; b];
        let mut term_flags = vec![0u8; b];
        let mut last_ev_toks = vec![0u16; b * ACTION_TOKEN_STRIDE];
        let mut last_ev_lens = vec![0u8; b];
        let mut val_lo = vec![0u8; b * MAX_SEATS];
        let mut val_hi = vec![0u8; b * MAX_SEATS];
        let mut val_w = vec![0.0f32; b * MAX_SEATS];
        let mut unit_stakes = vec![0.0f32; b];

        let mut term_emitted_count = [0usize; 4];
        let mut saw_nonzero_payoff = [false; 4];

        for step_i in 0..400usize {
            env.encode_into(
                &mut obs_toks,
                &mut obs_lens,
                &mut act_toks,
                &mut act_lens,
                &mut leg_mask,
                &mut num_leg,
                &mut cur_seat,
            );
            for i in 0..b {
                let nl = num_leg[i] as usize;
                act_idx[i] = if nl > 0 { ((step_i * 5 + i) % nl) as u16 } else { 0 };
            }
            env.step_into(
                &act_idx,
                false,
                &mut rews,
                &mut dones,
                &mut wgrp,
                &mut ep_ids,
                &mut prev_actors,
                &mut term_flags,
                &mut last_ev_toks,
                &mut last_ev_lens,
                &mut val_lo,
                &mut val_hi,
                &mut val_w,
                &mut unit_stakes,
            );
            for i in 0..b {
                let row_rew_abs: f32 = rews[i * MAX_SEATS..(i + 1) * MAX_SEATS]
                    .iter()
                    .map(|x| x.abs())
                    .sum();
                if term_flags[i] != TERM_NONE {
                    assert_eq!(term_flags[i], TERM_NORMAL);
                    assert_eq!(dones[i], 1);
                    assert_eq!(ep_ids[i], 0);
                    assert!(last_ev_lens[i] >= 4);
                    assert_eq!(last_ev_toks[i * ACTION_TOKEN_STRIDE], TOK_EVT_STEP);
                    term_emitted_count[i] += 1;
                    if row_rew_abs > 0.0 {
                        saw_nonzero_payoff[i] = true;
                    }
                } else {
                    assert_eq!(row_rew_abs, 0.0, "non-emitting tick must output zero reward");
                }
            }
            if dones.iter().all(|&d| d == 1) {
                break;
            }
        }
        assert_eq!(term_emitted_count, [1, 1, 1, 1]);
        assert!(saw_nonzero_payoff.iter().any(|&x| x));

        // 5 consecutive extra steps after terminal with `auto_reset = false` -> strictly idempotent 0 reward!
        for _ in 0..5 {
            env.step_into(
                &[0, 0, 0, 0],
                false,
                &mut rews,
                &mut dones,
                &mut wgrp,
                &mut ep_ids,
                &mut prev_actors,
                &mut term_flags,
                &mut last_ev_toks,
                &mut last_ev_lens,
                &mut val_lo,
                &mut val_hi,
                &mut val_w,
                &mut unit_stakes,
            );
            assert_eq!(dones, vec![1, 1, 1, 1]);
            assert_eq!(term_flags, vec![TERM_NONE; b]);
            assert_eq!(last_ev_lens, vec![0; b]);
            assert!(rews.iter().all(|&r| r == 0.0));
        }
        env.encode_into(
            &mut obs_toks,
            &mut obs_lens,
            &mut act_toks,
            &mut act_lens,
            &mut leg_mask,
            &mut num_leg,
            &mut cur_seat,
        );
        for i in 0..b {
            assert_eq!(num_leg[i], 0);
            let slice = &obs_toks[i * l..i * l + (obs_lens[i] as usize)];
            assert!(slice.contains(&TOK_EVT_STEP));
            assert!(slice.contains(&TOK_MODE_TERMINAL));
            assert!(slice.contains(&TOK_BLK_HALT));
        }

        // 2. `auto_reset = true`: cross-episode boundary check
        env.reset(20261231);
        let mut expected_ep = [0u64; 4];
        let mut live_ep = vec![0u64; b];
        let mut crossed = 0usize;
        for step_i in 0..300usize {
            env.episode_ids_into(&mut live_ep);
            assert_eq!(&live_ep[..], &expected_ep[..]);
            env.encode_into(
                &mut obs_toks,
                &mut obs_lens,
                &mut act_toks,
                &mut act_lens,
                &mut leg_mask,
                &mut num_leg,
                &mut cur_seat,
            );
            for i in 0..b {
                assert!(num_leg[i] >= 1);
                act_idx[i] = ((step_i * 3 + i) % (num_leg[i] as usize)) as u16;
            }
            let expected_actor = cur_seat.clone();
            env.step_into(
                &act_idx,
                true,
                &mut rews,
                &mut dones,
                &mut wgrp,
                &mut ep_ids,
                &mut prev_actors,
                &mut term_flags,
                &mut last_ev_toks,
                &mut last_ev_lens,
                &mut val_lo,
                &mut val_hi,
                &mut val_w,
                &mut unit_stakes,
            );
            for i in 0..b {
                assert_eq!(prev_actors[i], expected_actor[i]);
                assert_eq!(ep_ids[i], expected_ep[i], "terminal step must report OLD episode_id");
                let ev_len = last_ev_lens[i] as usize;
                assert!(ev_len >= 4 && ev_len <= ACTION_TOKEN_STRIDE);
                let ev_slice = &last_ev_toks[i * ACTION_TOKEN_STRIDE..i * ACTION_TOKEN_STRIDE + ev_len];
                assert_eq!(ev_slice[0], TOK_EVT_STEP);
                assert!(ev_slice.iter().all(|&t| t < VOCAB_SIZE));
                if term_flags[i] != TERM_NONE {
                    assert_eq!(dones[i], 1);
                    expected_ep[i] += 1;
                    crossed += 1;
                }
            }
        }
        assert!(crossed >= 4, "expected multiple auto_reset episode transitions");

        // 3. `max_steps_guard` truncation emits `TERM_TRUNCATED_MAX_STEPS`
        let mut short_spec = load_external_game_spec("doudizhu_54");
        short_spec.max_steps_guard = 2;
        let short_rule = Arc::new(CompiledRule::compile(short_spec).unwrap());
        let mut short_env = BatchEnv::new(short_rule, 1, 99, 512, 64, true);
        let (mut r1, mut d1, mut w1) = (vec![0.0; MAX_SEATS], vec![0u8], vec![0i8]);
        let (mut e1, mut p1, mut tf1) = (vec![0u64], vec![0u8], vec![0u8]);
        let (mut le1, mut ll1) = (vec![0u16; ACTION_TOKEN_STRIDE], vec![0u8]);
        let (mut lo1, mut hi1, mut vw1, mut us1) = (
            vec![0u8; MAX_SEATS],
            vec![0u8; MAX_SEATS],
            vec![0.0f32; MAX_SEATS],
            vec![0.0f32; 1],
        );
        short_env.step_into(
            &[0], false, &mut r1, &mut d1, &mut w1, &mut e1, &mut p1, &mut tf1, &mut le1, &mut ll1,
            &mut lo1, &mut hi1, &mut vw1, &mut us1,
        );
        assert_eq!(tf1[0], TERM_NONE);
        short_env.step_into(
            &[0], false, &mut r1, &mut d1, &mut w1, &mut e1, &mut p1, &mut tf1, &mut le1, &mut ll1,
            &mut lo1, &mut hi1, &mut vw1, &mut us1,
        );
        assert_eq!(d1[0], 1);
        assert_eq!(tf1[0], TERM_TRUNCATED_MAX_STEPS);
    }

    #[test]
    fn test_phase1_sinkhorn_triple_conservation_500_steps_all_14_games_and_group_mask16() {
        use crate::ffi::{BatchEnv, ACTION_TOKEN_STRIDE};
        use crate::server::discover_external_games;
        use crate::tokenizer::{
            encode_static_prefix, SymmetryPermuter, BELIEF_NUM_CONTAINERS, TOK_EOS_ACTION,
            TOK_EVT_STEP, TOK_HIDDEN_ZONE_ANCHOR, TOK_INT_POS_BASE, TOK_SEAT_ANCHOR,
            TOK_SEAT_KNOWN_PRIVATE_CARDS,
        };
        use std::sync::Arc;

        // 1. Lossless 16-bit group mask (`group = 7`, `group = 15`, non-contiguous `[2, 7, 15, 20]`)
        let mask_ts = r#"
          import { Block, Card, Money, Pattern, Seat, Zone, defineProgram } from "../stdlib";
          const cards = [
            Card.def({ id: 0, label: "G2_A", group: 2, rank: 1, coords: [1, -1], count: 4 }),
            Card.def({ id: 1, label: "G2_B", group: 2, rank: 2, coords: [2, -1], count: 4 }),
            Card.def({ id: 2, label: "G2_C", group: 2, rank: 3, coords: [3, -1], count: 4 }),
            Card.def({ id: 3, label: "G7_A", group: 7, rank: 1, coords: [1, -1], count: 4 }),
            Card.def({ id: 4, label: "G7_B", group: 7, rank: 2, coords: [2, -1], count: 4 }),
            Card.def({ id: 5, label: "G7_C", group: 7, rank: 3, coords: [3, -1], count: 4 }),
            Card.def({ id: 6, label: "G15_A", group: 15, rank: 1, coords: [1, -1], count: 4 }),
            Card.def({ id: 7, label: "G20_A", group: 20, rank: 9, coords: [9, -1], count: 4 }),
          ];
          export default defineProgram({
            title: "GroupMask16NonContiguousTest",
            seats: 2,
            cards,
            partitionMode: "Independent",
            money: Money.ledger({ initial: 100, allowNegative: true }),
            partitionPatterns: [
              Pattern.chainTuplePlusPair("M", (1 << 7) | (1 << 15), true, 1),
            ],
            setup: Zone.setup({ perSeat: 14, initialActor: { FixedSeat: 0 } }),
            blocks: [
              Block.playerYield("turn", {
                schedule: { Single: Seat.current() },
                domain: { VpuPartitionClaim: { chain_groups_mask: (1 << 7) | (1 << 15), chain_next_seat_only: false, allow_triplet_claim: true, allow_quad_claim: true } },
                nextBlock: "fin",
              }),
              Block.keeperOp("fin", { op: { SetTerminal: {} }, nextBlock: "HALT" }),
            ],
          });
        "#;
        let base_mask_rule = compile_rule_source(mask_ts, "mask16_test.ts").unwrap();
        for seed in 0..16u64 {
            let perm = SymmetryPermuter::from_seed(&base_mask_rule, 1000 + seed, seed > 0);
            let pm7 = perm.permute_group_mask(1u16 << 7);
            let pm15 = perm.permute_group_mask(1u16 << 15);
            let pm2 = perm.permute_group_mask(1u16 << 2);
            let pm0 = perm.permute_group_mask(1u16 << 0);
            assert_eq!(pm7.count_ones(), 1);
            assert_eq!(pm15.count_ones(), 1);
            assert_eq!(pm2.count_ones(), 1);
            assert_eq!(pm0.count_ones(), 1);
            assert_ne!(pm7, pm15);
            assert_ne!(pm7, pm2);
            assert_ne!(pm7, pm0);
            assert_ne!(pm15, pm0);
            assert_ne!(perm.group_tok(20), perm.group_tok(7));
        }

        // Verify distinct `chain_groups_mask` values `(1<<7)` vs `(1<<15)` vs `0` produce distinct static prefixes
        let mut spec_g7 = base_mask_rule.spec.clone();
        spec_g7.partition_patterns = vec![PartitionPatternSpec::ChainTuplePlusPair {
            name: String::new(),
            chain_groups_mask: 1u16 << 7,
            allow_triplets: true,
            tier: 1,
        }];
        let mut spec_g15 = base_mask_rule.spec.clone();
        spec_g15.partition_patterns = vec![PartitionPatternSpec::ChainTuplePlusPair {
            name: String::new(),
            chain_groups_mask: 1u16 << 15,
            allow_triplets: true,
            tier: 1,
        }];
        let mut spec_g0 = base_mask_rule.spec.clone();
        spec_g0.partition_patterns = vec![PartitionPatternSpec::ChainTuplePlusPair {
            name: String::new(),
            chain_groups_mask: 0,
            allow_triplets: true,
            tier: 1,
        }];
        let (r_g7, r_g15, r_g0) = (
            CompiledRule::compile(spec_g7).unwrap(),
            CompiledRule::compile(spec_g15).unwrap(),
            CompiledRule::compile(spec_g0).unwrap(),
        );
        let (p7, p15, p0) = (
            encode_static_prefix(&r_g7, &SymmetryPermuter::from_seed(&r_g7, 42, true)),
            encode_static_prefix(&r_g15, &SymmetryPermuter::from_seed(&r_g15, 42, true)),
            encode_static_prefix(&r_g0, &SymmetryPermuter::from_seed(&r_g0, 42, true)),
        );
        assert_ne!(p7, p0, "group=7 bitmask must never truncate to 0");
        assert_ne!(p15, p0, "group=15 bitmask must never truncate to 0");
        assert_ne!(p7, p15, "group=7 and group=15 masks must never collide");

        // 2. All 17 external games x 500 steps full Sinkhorn triple-conservation & NTP start audit
        let ws = locate_workspace_root(None);
        let all_games = discover_external_games(&ws).unwrap();
        assert_eq!(all_games.len(), 17);

        let (b, l, a) = (2usize, 1024usize, 256usize);
        let mut obs_toks = vec![0u16; b * l];
        let mut obs_lens = vec![0u16; b];
        let mut act_toks = vec![0u16; b * a * ACTION_TOKEN_STRIDE];
        let mut act_lens = vec![0u8; b * a];
        let mut leg_mask = vec![0u8; b * a];
        let mut num_leg = vec![0u16; b];
        let mut cur_seat = vec![0u8; b];
        let mut p_lens = vec![0u16; b];
        let mut h_lens = vec![0u16; b];
        let mut d_lens = vec![0u16; b];
        let mut ntp_starts = vec![0u16; b];
        let mut ntp_ends = vec![0u16; b];
        let mut seat_anc = vec![0i16; b * MAX_SEATS];
        let mut hz_anc = vec![0i16; b * 3];
        let mut macro_b = vec![0u8; b * a];
        let mut decl_k = vec![0i16; b * a];
        let mut act_sigs = vec![0u64; b * a];
        let mut ikeys = vec![0u64; b];
        let mut cfactors = vec![0u16; b];
        let mut belief_mat = vec![0u8; b * BELIEF_NUM_CONTAINERS * MAX_TYPES];
        let mut hid_caps = vec![0u16; b * BELIEF_NUM_CONTAINERS];
        let mut unseen = vec![0u8; b * MAX_TYPES];
        let mut act_idx = vec![0u16; b];
        let mut rews = vec![0.0f32; b * MAX_SEATS];
        let mut dones = vec![0u8; b];
        let mut wgrp = vec![0i8; b];
        let mut ep_ids = vec![0u64; b];
        let mut prev_actors = vec![0u8; b];
        let mut term_flags = vec![0u8; b];
        let mut last_ev_toks = vec![0u16; b * ACTION_TOKEN_STRIDE];
        let mut last_ev_lens = vec![0u8; b];
        let mut val_lo = vec![0u8; b * MAX_SEATS];
        let mut val_hi = vec![0u8; b * MAX_SEATS];
        let mut val_w = vec![0.0f32; b * MAX_SEATS];
        let mut unit_stakes = vec![0.0f32; b];

        let mut saw_known_priv_tok = false;

        for (key, _src, rule_val) in &all_games {
            let n_seats = rule_val.spec.num_seats as usize;
            let rule = Arc::new(rule_val.clone());
            let mut env = BatchEnv::new(rule, b, 20261231, l, a, true);

            for step_i in 0..500usize {
                env.encode_into(
                    &mut obs_toks,
                    &mut obs_lens,
                    &mut act_toks,
                    &mut act_lens,
                    &mut leg_mask,
                    &mut num_leg,
                    &mut cur_seat,
                );
                env.encode_metadata_into(
                    &mut p_lens,
                    &mut h_lens,
                    &mut d_lens,
                    &mut ntp_starts,
                    &mut ntp_ends,
                    &mut seat_anc,
                    &mut hz_anc,
                    &mut macro_b,
                    &mut decl_k,
                    &mut act_sigs,
                    &mut ikeys,
                    &mut cfactors,
                );
                env.encode_belief_targets_into(&mut belief_mat, &mut hid_caps, &mut unseen);

                for i in 0..b {
                    let row_off = i * l;
                    let olen = obs_lens[i] as usize;
                    if obs_toks[row_off..row_off + olen].contains(&TOK_SEAT_KNOWN_PRIVATE_CARDS) {
                        saw_known_priv_tok = true;
                    }

                    // NTP span exactness
                    assert_eq!(ntp_ends[i], p_lens[i] + h_lens[i]);
                    assert!(ntp_starts[i] <= ntp_ends[i]);
                    if ntp_starts[i] < ntp_ends[i] {
                        assert_eq!(
                            obs_toks[row_off + (ntp_starts[i] as usize)],
                            TOK_EVT_STEP,
                            "[{}] history_ntp_starts must point to TOK_EVT_STEP",
                            key
                        );
                    }

                    // Zero action truncation check
                    let nl = num_leg[i] as usize;
                    assert!(nl >= 1);
                    for k in 0..nl {
                        let alen = act_lens[i * a + k] as usize;
                        assert!((4..=ACTION_TOKEN_STRIDE).contains(&alen));
                        let abase = (i * a + k) * ACTION_TOKEN_STRIDE;
                        assert_eq!(
                            act_toks[abase + alen - 1],
                            TOK_EOS_ACTION,
                            "[{}] action {} missing TOK_EOS_ACTION",
                            key,
                            k
                        );
                    }

                    // Triple Sinkhorn conservation check across all 13 containers & 128 card tokens
                    let mat_base = i * BELIEF_NUM_CONTAINERS * MAX_TYPES;
                    let cap_base = i * BELIEF_NUM_CONTAINERS;
                    let uns_base = i * MAX_TYPES;
                    let mut col_sums = [0u16; MAX_TYPES];

                    for m in 0..BELIEF_NUM_CONTAINERS {
                        let mut rsum = 0u16;
                        for c in 0..MAX_TYPES {
                            let v = belief_mat[mat_base + m * MAX_TYPES + c] as u16;
                            rsum += v;
                            col_sums[c] += v;
                        }
                        let gt_cap = hid_caps[cap_base + m];
                        assert_eq!(rsum, gt_cap, "[{}] row sum != hidden_capacities[{}]", key, m);

                        if m < n_seats {
                            let spos = seat_anc[i * MAX_SEATS + m];
                            assert!(spos >= 0 && (spos as usize) + 4 < olen);
                            assert_eq!(obs_toks[row_off + (spos as usize)], TOK_SEAT_ANCHOR);
                            let anchor_cap =
                                obs_toks[row_off + (spos as usize) + 4] - TOK_INT_POS_BASE;
                            assert_eq!(
                                anchor_cap, gt_cap,
                                "[{}] seat anchor {} emitted cap {} != gt_cap {}",
                                key, m, anchor_cap, gt_cap
                            );
                        } else if m < MAX_SEATS {
                            assert_eq!(seat_anc[i * MAX_SEATS + m], -1);
                            assert_eq!(gt_cap, 0);
                        } else {
                            let z = m - MAX_SEATS;
                            let zpos = hz_anc[i * 3 + z];
                            if gt_cap > 0 {
                                assert!(
                                    zpos >= 0 && (zpos as usize) + 2 < olen,
                                    "[{}] missing hidden_zone_anchor {} for gt_cap={}",
                                    key,
                                    z,
                                    gt_cap
                                );
                                assert_eq!(
                                    obs_toks[row_off + (zpos as usize)],
                                    TOK_HIDDEN_ZONE_ANCHOR
                                );
                                let anchor_cap =
                                    obs_toks[row_off + (zpos as usize) + 2] - TOK_INT_POS_BASE;
                                assert_eq!(
                                    anchor_cap, gt_cap,
                                    "[{}] hidden_zone_anchor {} emitted cap {} != gt_cap {}",
                                    key, z, anchor_cap, gt_cap
                                );
                            } else {
                                assert_eq!(
                                    zpos, -1,
                                    "[{}] hidden_zone_anchor {} must be omitted when gt_cap == 0",
                                    key, z
                                );
                            }
                        }
                    }

                    for c in 0..MAX_TYPES {
                        assert_eq!(
                            col_sums[c],
                            unseen[uns_base + c] as u16,
                            "[{}] col sum != unseen_counts[{}]",
                            key,
                            c
                        );
                    }

                    act_idx[i] = ((step_i * 7 + i * 3) % nl) as u16;
                }

                env.step_into(
                    &act_idx,
                    true,
                    &mut rews,
                    &mut dones,
                    &mut wgrp,
                    &mut ep_ids,
                    &mut prev_actors,
                    &mut term_flags,
                    &mut last_ev_toks,
                    &mut last_ev_lens,
                    &mut val_lo,
                    &mut val_hi,
                    &mut val_w,
                    &mut unit_stakes,
                );
            }
        }
        assert!(
            saw_known_priv_tok,
            "TOK_SEAT_KNOWN_PRIVATE_CARDS (818) must be exercised in games with known opponent private cards"
        );
    }

    #[test]
    fn test_phase1_symlog51_twohot_leaf_deltas_zero_leak_and_kernel_prior_audit() {
        use crate::ffi::{BatchEnv, ACTION_TOKEN_STRIDE};
        use crate::tokenizer::{
            encode_fast_leaf_features_delta, encode_value_symlog51_twohot, FAST_LEAF_FEATURE_DIM,
            NUM_VALUE_BUCKETS, SYMLOG_51_CENTERS,
        };
        use std::sync::Arc;

        // 1. Symmetry & expectation accuracy (< 1e-4) of 51-bucket Two-Hot projection
        assert_eq!(NUM_VALUE_BUCKETS, 51);
        assert_eq!(SYMLOG_51_CENTERS[25], 0.0);
        for k in 1..=25 {
            assert_eq!(SYMLOG_51_CENTERS[25 - k], -SYMLOG_51_CENTERS[25 + k]);
            assert!(SYMLOG_51_CENTERS[24 + k] < SYMLOG_51_CENTERS[25 + k]);
        }
        for v in -16384i64..=16384i64 {
            let (lo, hi, w) = encode_value_symlog51_twohot(v, 1);
            assert!((lo as usize) < NUM_VALUE_BUCKETS && (hi as usize) < NUM_VALUE_BUCKETS);
            assert!(lo <= hi && (0.0..=1.0).contains(&w));
            let recon = (1.0 - (w as f64)) * (SYMLOG_51_CENTERS[lo as usize] as f64)
                + (w as f64) * (SYMLOG_51_CENTERS[hi as usize] as f64);
            assert!(
                (recon - (v as f64)).abs() < 1e-4,
                "Two-Hot error at {}: recon={} err={}",
                v,
                recon,
                (recon - (v as f64)).abs()
            );
        }
        for q in -8192i64..=8192i64 {
            let (lo, hi, w) = encode_value_symlog51_twohot(q, 4);
            let x = (q as f64) / 4.0;
            let recon = (1.0 - (w as f64)) * (SYMLOG_51_CENTERS[lo as usize] as f64)
                + (w as f64) * (SYMLOG_51_CENTERS[hi as usize] as f64);
            assert!((recon - x).abs() < 1e-4);
        }

        // 2. `extract_leaf_deltas`: `[32..64] == 0.0` when `leaf == root`, non-zero after stepping,
        //    and 100% zero leakage across 32 determinized hidden worlds!
        let sgs = Arc::new(CompiledRule::compile(load_external_game_spec("sanguosha_poker_108")).unwrap());
        let env = BatchEnv::new(Arc::clone(&sgs), 2, 2026, 512, 128, true);
        let snap0 = env.save_slot_bytes(0);
        let root_st = crate::bytecode::decode_state_bytes(&sgs, &snap0).unwrap();
        let obs = root_st.current_seat;

        let mut same_feat = [0.0f32; FAST_LEAF_FEATURE_DIM];
        encode_fast_leaf_features_delta(&sgs, &root_st, Some(&root_st), obs, &mut same_feat);
        assert!(same_feat.iter().all(|v| v.is_finite()));
        for d_idx in 32..64 {
            assert_eq!(
                same_feat[d_idx], 0.0,
                "delta slot {} must be 0.0 when leaf == root",
                d_idx
            );
        }

        let mut particles = env.clone_determinize(0, 32, obs as i8, 77777);
        let mut p_deltas = vec![0.0f32; 32 * FAST_LEAF_FEATURE_DIM];
        particles.extract_leaf_deltas_into(obs as i8, Some(&root_st), &mut p_deltas);
        let row0 = p_deltas[..FAST_LEAF_FEATURE_DIM].to_vec();
        for d_idx in 32..64 {
            assert_eq!(row0[d_idx], 0.0);
        }
        for k in 1..32 {
            assert_eq!(
                &p_deltas[k * FAST_LEAF_FEATURE_DIM..(k + 1) * FAST_LEAF_FEATURE_DIM],
                &row0[..],
                "extract_leaf_deltas leaked hidden opponent cards/roles in particle {}",
                k
            );
        }

        // Advance particles by 1 step and confirm step-advancement delta (`[60]`) > 0
        let (mut rews, mut dones, mut wgrp) = (vec![0.0; 32 * MAX_SEATS], vec![0; 32], vec![0; 32]);
        let (mut ep_ids, mut p_act, mut tflags) = (vec![0u64; 32], vec![0u8; 32], vec![0u8; 32]);
        let (mut lev_t, mut lev_l) = (vec![0u16; 32 * ACTION_TOKEN_STRIDE], vec![0u8; 32]);
        let (mut vlo, mut vhi, mut vw, mut ust) = (
            vec![0u8; 32 * MAX_SEATS],
            vec![0u8; 32 * MAX_SEATS],
            vec![0.0f32; 32 * MAX_SEATS],
            vec![0.0f32; 32],
        );
        particles.step_into(
            &vec![0u16; 32],
            false,
            &mut rews,
            &mut dones,
            &mut wgrp,
            &mut ep_ids,
            &mut p_act,
            &mut tflags,
            &mut lev_t,
            &mut lev_l,
            &mut vlo,
            &mut vhi,
            &mut vw,
            &mut ust,
        );
        particles.extract_leaf_deltas_into(obs as i8, Some(&root_st), &mut p_deltas);
        assert!(p_deltas[60] > 0.0, "step advancement delta must be positive after stepping");

        // 3. `KERNEL_LEAK_HITS == 0` lexical zero-prior audit on non-test `vm/src/*.rs` & `vm/stdlib/core.ts`
        let contains_ascii_word = |haystack: &str, word: &str| -> bool {
            if !word.is_ascii() {
                return haystack.contains(word);
            }
            for (idx, _) in haystack.match_indices(word) {
                let prev_ok = idx == 0
                    || !haystack.as_bytes()[idx - 1].is_ascii_alphanumeric();
                let end = idx + word.len();
                let next_ok = end >= haystack.len()
                    || !haystack.as_bytes()[end].is_ascii_alphanumeric();
                if prev_ok && next_ok {
                    return true;
                }
            }
            false
        };

        let ws = locate_workspace_root(None);
        let banned = [
            "doudizhu",
            "mahjong",
            "guandan",
            "gouji",
            "baohuang",
            "sanguosha",
            "texas_holdem",
            "tractor_108",
            "斗地主",
            "麻将",
            "掼蛋",
            "够级",
            "保皇",
            "三国杀",
            "德州",
            "五子棋",
            "骰盅",
            "暗盒",
            "tribute",
        ];
        let mut files_to_scan = Vec::new();
        for entry in std::fs::read_dir(ws.join("src")).unwrap() {
            let p = entry.unwrap().path();
            if p.extension().and_then(|s| s.to_str()) == Some("rs") {
                files_to_scan.push(p);
            }
        }
        files_to_scan.push(ws.join("stdlib").join("core.ts"));
        let mut leak_hits = 0usize;
        for p in files_to_scan {
            let raw = std::fs::read_to_string(&p).unwrap();
            let non_test = raw
                .split("#[cfg(test)]")
                .next()
                .unwrap_or(&raw)
                .split("#[cfg(all(test")
                .next()
                .unwrap_or(&raw);
            let low = non_test.to_lowercase();
            for &word in &banned {
                if contains_ascii_word(&low, word) {
                    eprintln!("KERNEL_LEAK in {}: '{}'", p.display(), word);
                    leak_hits += 1;
                }
            }
        }
        assert_eq!(leak_hits, 0, "KERNEL_LEAK_HITS must be strictly 0");
    }

    fn make_minimal_test_cards(n: u8, count_each: u8) -> Vec<CardDef> {
        (0..n)
            .map(|i| CardDef {
                id: i,
                label: format!("C{}", i),
                group: (i % 2) as i16,
                rank: (i as i16) + 3,
                coords: [-1, -1],
                score: 0,
                attrs: [0, 0, 0, 0],
                count: count_each,
                back_group: 0,
            })
            .collect()
    }

    fn make_minimal_setup(deal_per_seat: u16) -> SetupSpec {
        SetupSpec {
            shuffle_cluster_kappa: 0,
            deal_per_seat,
            aux0_cards: 0,
            aux1_cards: 0,
            source_tail_reserve: 0,
            boxes: Vec::new(),
            init_regs: Vec::new(),
            init_seat_vars: Vec::new(),
            carry_global_vars: Vec::new(),
            carry_seat_vars: Vec::new(),
            marker_wild: MarkerWildSpec::None,
            initial_actor: InitialActorPolicy::FixedSeat(0),
            prior_order: Vec::new(),
        }
    }

    #[test]
    fn test_phase3a_step31_infoset_key_no_collision_zero_leak_and_canonical_action_sig() {
        use crate::money::MoneyRuleSpec;
        use crate::snapshot::{action_signature, compute_infoset_key, fork_determinized_worlds};
        use crate::state::{
            zone_seat_private, ActionOp, CallFrame, MemPlaySlot, PendingMode, VmAction,
            MEM_ACTIVE_SUBSET, MEM_LAST_SINGLE,
        };
        use std::collections::HashSet;

        // 1. Canonical `action_signature`: order-independent `pairs` + `macro_bucket` discrimination
        let mut a1 = VmAction::empty(ActionOp::EmitSubset, 0);
        a1.macro_bucket = 3;
        a1.declared_tier = 1;
        a1.declared_key = 12;
        a1.param = 7;
        a1.declared_shape = 0x1234_5678;
        a1.pairs[0] = (9, 1);
        a1.pairs[1] = (2, 3);
        a1.pairs[2] = (5, 2);
        a1.num_pairs = 3;
        a1.total_cards = 6;

        let mut a2 = a1;
        a2.pairs[0] = (2, 3);
        a2.pairs[1] = (5, 2);
        a2.pairs[2] = (9, 1);
        assert_eq!(
            action_signature(&a1),
            action_signature(&a2),
            "permuted `pairs` multiset must produce identical action_signature"
        );

        let mut a_split = a1;
        a_split.pairs[0] = (5, 1);
        a_split.pairs[1] = (2, 1);
        a_split.pairs[2] = (9, 1);
        a_split.pairs[3] = (2, 2);
        a_split.pairs[4] = (5, 1);
        a_split.num_pairs = 5;
        assert_eq!(
            action_signature(&a1),
            action_signature(&a_split),
            "unmerged duplicate `type_id` entries of equal multiset must produce identical action_signature"
        );

        let mut a_diff_bucket = a1;
        a_diff_bucket.macro_bucket = 4;
        assert_ne!(
            action_signature(&a1),
            action_signature(&a_diff_bucket),
            "distinct `macro_bucket` must produce distinct action_signature"
        );

        // 2. `compute_infoset_key` zero-collision check across every newly covered visible field
        let spec_a = RuleSpec {
            title: "InfoSetSpecA".into(),
            num_seats: 4,
            max_steps_guard: 100,
            cards: make_minimal_test_cards(8, 2),
            partition_mode: PartitionMode::Independent,
            money: MoneyRuleSpec::default(),
            wild_selector: WildSelector::MatchRankReg { reg: 2 },
            rank_remap: RankRemap::MatchRankReg {
                reg: 2,
                mapped_rank: 99,
            },
            group_remap: GroupRemap::None,
            subset_patterns: Vec::new(),
            partition_patterns: Vec::new(),
            setup: make_minimal_setup(4),
            blocks: vec![
                BlockSpec {
                    id: "b0".into(),
                    kind: BlockKind::PlayerYield {
                        schedule: YieldSchedule::Single(SeatRef::CurrentActor),
                        domain: YieldDomain::IntRange {
                            min_val: VarOperand::Const(0),
                            max_val: VarOperand::Const(1),
                            step_unit: 1,
                            allow_pass: true,
                            out_var: VarDest::GlobalVar(0),
                        },
                        next_block: "b1".into(),
                    },
                },
                BlockSpec {
                    id: "b1".into(),
                    kind: BlockKind::KeeperOp {
                        op: KeeperMicroOp::SetTerminal {
                            winning_group_var: None,
                        },
                        next_block: "HALT".into(),
                    },
                },
            ],
        };
        let mut spec_b = spec_a.clone();
        spec_b.blocks[0] = BlockSpec {
            id: "b0".into(),
            kind: BlockKind::PlayerYield {
                schedule: YieldSchedule::Single(SeatRef::CurrentActor),
                domain: YieldDomain::IntRange {
                    min_val: VarOperand::Const(0),
                    max_val: VarOperand::Const(5),
                    step_unit: 2,
                    allow_pass: false,
                    out_var: VarDest::GlobalVar(0),
                },
                next_block: "b1".into(),
            },
        };
        let rule_a = CompiledRule::compile(spec_a).unwrap();
        let rule_b = CompiledRule::compile(spec_b).unwrap();
        assert_ne!(rule_a.checksum64, 0);
        assert_ne!(rule_a.checksum64, rule_b.checksum64);

        let base_st = new_episode(&rule_a, 20261231);
        let base_ik = compute_infoset_key(&rule_a, &base_st, 0);
        assert_ne!(
            base_ik,
            compute_infoset_key(&rule_b, &base_st, 0),
            "different rule.checksum64 must never collide on identical VmState"
        );

        let mut seen_keys = HashSet::new();
        seen_keys.insert(base_ik);

        let mut assert_distinct_mutation = |label: &str, mut_fn: &dyn Fn(&mut crate::state::VmState)| {
            let mut m = base_st;
            mut_fn(&mut m);
            let k = compute_infoset_key(&rule_a, &m, 0);
            assert_ne!(k, base_ik, "mutation '{}' collided with base InfoSetKey!", label);
            assert!(
                seen_keys.insert(k),
                "mutation '{}' collided with another distinct state mutation!",
                label
            );
        };

        assert_distinct_mutation("redeal_count", &|s| s.redeal_count = 2);
        assert_distinct_mutation("ring_probe_tried", &|s| s.ring_probe_tried = true);
        assert_distinct_mutation("frame_stack_ret_pc_1", &|s| {
            s.frame_depth = 1;
            s.frame_stack[0] = CallFrame {
                return_pc: 1,
                saved_actor: 2,
                restore_actor: true,
                pad: 0,
            };
        });
        assert_distinct_mutation("frame_stack_ret_pc_2", &|s| {
            s.frame_depth = 1;
            s.frame_stack[0] = CallFrame {
                return_pc: 2,
                saved_actor: 2,
                restore_actor: true,
                pad: 0,
            };
        });
        assert_distinct_mutation("frame_stack_saved_actor", &|s| {
            s.frame_depth = 1;
            s.frame_stack[0] = CallFrame {
                return_pc: 1,
                saved_actor: 3,
                restore_actor: true,
                pad: 0,
            };
        });
        assert_distinct_mutation("frame_stack_restore_flag", &|s| {
            s.frame_depth = 1;
            s.frame_stack[0] = CallFrame {
                return_pc: 1,
                saved_actor: 2,
                restore_actor: false,
                pad: 0,
            };
        });
        assert_distinct_mutation("locked_mask_lo", &|s| s.locked_mask = 1u128 << 3);
        assert_distinct_mutation("locked_mask_hi", &|s| s.locked_mask = 1u128 << 90);
        assert_distinct_mutation("reveal_emit_mask", &|s| s.reveal_emit_mask = 1u128 << 2);
        assert_distinct_mutation("marker_type_id", &|s| s.marker_type_id = 5);
        assert_distinct_mutation("visible_wild_mask", &|s| s.wild_mask = 1u128 << 4);
        assert_distinct_mutation("visible_eff_rank", &|s| s.eff_rank[0] = 77);
        assert_distinct_mutation("finish_order_1_2", &|s| {
            s.finished_mask = (1 << 1) | (1 << 2);
            s.finish_count = 2;
            s.finish_order[0] = 1;
            s.finish_order[1] = 2;
        });
        assert_distinct_mutation("finish_order_2_1", &|s| {
            s.finished_mask = (1 << 1) | (1 << 2);
            s.finish_count = 2;
            s.finish_order[0] = 2;
            s.finish_order[1] = 1;
        });
        assert_distinct_mutation("emit_counts", &|s| s.emit_counts[2] = 4);
        assert_distinct_mutation("money_net_delta", &|s| s.money.net_delta[1] = -50);
        assert_distinct_mutation("money_entry_cap", &|s| s.money.entry_cap[1] = 750);
        assert_distinct_mutation("money_rake", &|s| s.money.rake_collected = 20);
        assert_distinct_mutation("mem_lead_group_0", &|s| {
            s.mem_slots[MEM_ACTIVE_SUBSET] = MemPlaySlot {
                occupied: true,
                owner_seat: 1,
                tier: 0,
                primary_key: 8,
                shape_sig: 0x0101_0100,
                lead_group: 0,
                card_count: 1,
                single_type_id: 2,
            };
        });
        assert_distinct_mutation("mem_lead_group_1", &|s| {
            s.mem_slots[MEM_ACTIVE_SUBSET] = MemPlaySlot {
                occupied: true,
                owner_seat: 1,
                tier: 0,
                primary_key: 8,
                shape_sig: 0x0101_0100,
                lead_group: 1,
                card_count: 1,
                single_type_id: 2,
            };
        });
        assert_distinct_mutation("mem_single_type_id", &|s| {
            s.mem_slots[MEM_LAST_SINGLE] = MemPlaySlot {
                occupied: true,
                owner_seat: 2,
                tier: 0,
                primary_key: 5,
                shape_sig: 1,
                lead_group: 0,
                card_count: 1,
                single_type_id: 6,
            };
        });
        assert_distinct_mutation("trick_plays_taken", &|s| s.trick_plays_taken = 2);
        assert_distinct_mutation("trick_leader", &|s| s.trick_leader = 3);
        assert_distinct_mutation("trick_lead_group_0", &|s| s.trick_lead_group = 0);
        assert_distinct_mutation("trick_lead_group_2", &|s| s.trick_lead_group = 2);
        assert_distinct_mutation("trick_tuple_size", &|s| s.trick_tuple_size = 2);
        assert_distinct_mutation("trick_chain_len", &|s| s.trick_chain_len = 3);
        assert_distinct_mutation("trick_card_count", &|s| s.trick_card_count = 6);
        assert_distinct_mutation("trick_best_seat", &|s| s.trick_best_seat = 2);
        assert_distinct_mutation("trick_best_is_dom", &|s| s.trick_best_is_dom = true);
        assert_distinct_mutation("trick_best_key", &|s| s.trick_best_key = 42);
        assert_distinct_mutation("barrier_pending_mask", &|s| s.barrier_pending_mask = 0b1100);
        assert_distinct_mutation("interrupt_source_seat", &|s| s.interrupt_source_seat = 2);
        assert_distinct_mutation("interrupt_card_type", &|s| s.interrupt_card_type = 4);
        assert_distinct_mutation("interrupt_pending_mask", &|s| s.interrupt_pending_mask = 0b0110);
        assert_distinct_mutation("public_last_action_param", &|s| {
            s.last_action_op = ActionOp::SelectOption;
            s.last_action_actor = 1;
            s.last_action_param = 99;
        });
        assert_distinct_mutation("seat_masks", &|s| s.seat_masks[0] = 1u128 << 5);
        assert_distinct_mutation("inst_feasible_deduction", &|s| {
            let opp_hz = zone_seat_private(1);
            for i in 0..(s.num_cards as usize) {
                if s.instances[i].zone_id == opp_hz {
                    let truth = s.instances[i].type_id;
                    let elim_t = if truth == 0 { 1 } else { 0 };
                    s.inst_feasible[i] &= !(1u128 << elim_t);
                }
            }
        });

        // 3. Zero side-channel leakage across 64 resampled hidden worlds + unresolved PriorityInterrupt
        //    claims + hidden dynamic-attribute register (`dyn_attr_regs_mask`)!
        let mut secret_st = base_st;
        // Make dynamic attribute register `reg 2` hidden from seat 0 and roll across worlds
        secret_st.reg_vis[2] = 0; // HiddenNone!
        secret_st.regs[2] = 5;
        crate::machine::refresh_dynamic_attrs(&rule_a, &mut secret_st);

        let mut rule_hidden_dyn = rule_a.clone();
        rule_hidden_dyn.roll_global_reg_ranges[2] = vec![(3, 10)];
        rule_hidden_dyn.roll_global_reg_bounds[2] = Some((3, 10));

        let worlds_64 = fork_determinized_worlds(&rule_hidden_dyn, &secret_st, Some(0), 64, 0x7777_8888);
        let key_ref = compute_infoset_key(&rule_hidden_dyn, &secret_st, 0);
        let mut saw_diff_wild = false;
        for (wi, w) in worlds_64.iter().enumerate() {
            if w.wild_mask != secret_st.wild_mask || w.eff_rank != secret_st.eff_rank {
                saw_diff_wild = true;
            }
            assert_eq!(
                compute_infoset_key(&rule_hidden_dyn, w, 0),
                key_ref,
                "world {} leaked hidden cards or hidden dyn_attr wild_mask/eff_rank into InfoSetKey!",
                wi
            );
        }
        assert!(
            saw_diff_wild,
            "64 worlds must explore different hidden dyn_attr wild_mask/eff_rank configurations"
        );

        // Unresolved `PriorityInterrupt` window: 64 different hidden opponent claim intents must
        // yield 100% identical `InfoSetKey` for the next deciding seat (`actor = 2`)!
        let mut int_base = base_st;
        int_base.pending_mode = PendingMode::PriorityInterrupt;
        int_base.current_seat = 2;
        int_base.interrupt_source_seat = 0;
        int_base.interrupt_card_type = 3;
        int_base.interrupt_pending_mask = (1 << 2) | (1 << 3);
        int_base.interrupt_best_prio = 0;
        int_base.last_action_actor = 1;
        int_base.last_action_op = ActionOp::Pass;
        let int_ref_key = compute_infoset_key(&rule_a, &int_base, 2);

        for k in 0..64u8 {
            let mut int_w = int_base;
            int_w.interrupt_best_prio = k.wrapping_mul(3) + 1;
            let mut secret_claim = VmAction::empty(
                if (k & 1) == 0 {
                    ActionOp::ExposeTuple
                } else {
                    ActionOp::DeclarePartition
                },
                1,
            );
            secret_claim.param = (k % 4) as i16;
            secret_claim.declared_tier = (k % 5) + 1;
            secret_claim.push_card(k % 8, 2);
            int_w.interrupt_best_action = secret_claim;
            int_w.last_action_op = secret_claim.op;
            int_w.last_action_actor = 1;
            int_w.last_action_tier = secret_claim.declared_tier;
            int_w.last_action_param = secret_claim.param;

            assert_eq!(
                compute_infoset_key(&rule_a, &int_w, 2),
                int_ref_key,
                "InfoSetKey leaked unresolved opponent PriorityInterrupt claim intent on world {}!",
                k
            );
        }
    }

    #[test]
    fn test_phase3a_step32_locked_mask_deduction_conflict_fallback_and_hidden_reg_zero_leak() {
        use crate::money::MoneyRuleSpec;
        use crate::snapshot::{fork_determinized_worlds, resample_hidden_for_observer};
        use crate::state::{zone_seat_private, ActionOp, CardInst, ZONE_PUBLIC};

        // 1. Locked high card + `!allow_pass` mandatory single beat:
        //    Seat 0 plays single card type 1 (rank 10).
        //    Seat 1 holds card type 0 (rank 5) and LOCKED card type 2 (rank 15), plus unlocked type 3 (rank 20) is absent.
        //    Seat 1 is forced to Pass because type 2 is locked (`locked_mask = 1 << 2`).
        //    Deduction MUST eliminate unlocked type 3 (`rank 20 > 10`) while preserving locked truth type 2!
        let cards = vec![
            CardDef {
                id: 0,
                label: "R5".into(),
                group: 0,
                rank: 5,
                coords: [-1, -1],
                score: 0,
                attrs: [0; 4],
                count: 2,
                back_group: 0,
            },
            CardDef {
                id: 1,
                label: "R10".into(),
                group: 0,
                rank: 10,
                coords: [-1, -1],
                score: 0,
                attrs: [0; 4],
                count: 2,
                back_group: 0,
            },
            CardDef {
                id: 2,
                label: "R15_LOCKED".into(),
                group: 0,
                rank: 15,
                coords: [-1, -1],
                score: 0,
                attrs: [0; 4],
                count: 2,
                back_group: 0,
            },
            CardDef {
                id: 3,
                label: "R20_FREE".into(),
                group: 0,
                rank: 20,
                coords: [-1, -1],
                score: 0,
                attrs: [0; 4],
                count: 2,
                back_group: 0,
            },
        ];
        let mut setup = make_minimal_setup(2);
        setup.init_regs = vec![(5, 77)]; // default init_regs[5] = 77
        setup.init_seat_vars = vec![InitSeatVarSpec {
            target: SeatTarget::AllSeats,
            reg: 0,
            val: 33,
            vis: BoxVisSpec::OwnerOnly,
        }];

        let lock_spec = RuleSpec {
            title: "LockedMustBeatTest".into(),
            num_seats: 2,
            max_steps_guard: 50,
            cards,
            partition_mode: PartitionMode::Independent,
            money: MoneyRuleSpec::default(),
            wild_selector: WildSelector::None,
            rank_remap: RankRemap::None,
            group_remap: GroupRemap::None,
            subset_patterns: vec![SubsetPatternSpec {
                id: 0,
                name: "Single".into(),
                macro_bucket: 1,
                tier: 0,
                kind: SubsetPatternKind::AdjacencyChain {
                    len_min: 1,
                    len_max: 1,
                    tuple_size: 1,
                    step_delta: 0,
                    use_coords: false,
                    max_rank: 100,
                    same_group: false,
                    allow_wild: false,
                    pure_only: false,
                    attach: AttachmentSpec::None,
                },
            }],
            partition_patterns: Vec::new(),
            setup,
            blocks: vec![
                BlockSpec {
                    id: "cfg_lock".into(),
                    kind: BlockKind::KeeperOp {
                        op: KeeperMicroOp::ConfigCardMask {
                            is_reveal_on_emit: false,
                            card_ids: CardIdMask128 {
                                words: [1u64 << 2, 0],
                                max_raw_id: Some(2),
                            },
                        },
                        next_block: "secret_reg".into(),
                    },
                },
                BlockSpec {
                    id: "secret_reg".into(),
                    kind: BlockKind::KeeperOp {
                        op: KeeperMicroOp::SetGlobalVar {
                            reg: 5,
                            val: 9999,
                            add: false,
                            vis: BoxVisSpec::HiddenNone,
                        },
                        next_block: "find_holder".into(),
                    },
                },
                BlockSpec {
                    id: "find_holder".into(),
                    kind: BlockKind::KeeperOp {
                        op: KeeperMicroOp::FindCardHolder {
                            card_id: 2,
                            out_var: VarDest::GlobalVar(6),
                        },
                        next_block: "hide_holder".into(),
                    },
                },
                BlockSpec {
                    id: "hide_holder".into(),
                    kind: BlockKind::KeeperOp {
                        op: KeeperMicroOp::SetVisVar {
                            is_seat: false,
                            target: SeatTarget::AllSeats,
                            reg: 6,
                            vis: BoxVisSpec::HiddenNone,
                        },
                        next_block: "play".into(),
                    },
                },
                BlockSpec {
                    id: "play".into(),
                    kind: BlockKind::PlayerYield {
                        schedule: YieldSchedule::Single(SeatRef::CurrentActor),
                        domain: YieldDomain::VpuSubsetCompare {
                            allow_pass: false,
                            collect_staging_score: false,
                        },
                        next_block: "route".into(),
                    },
                },
                BlockSpec {
                    id: "route".into(),
                    kind: BlockKind::GuardJump {
                        cond: GuardCond::CmpVars {
                            op: CmpOp::Eq,
                            lhs: VarOperand::LastActionOpCode,
                            rhs: VarOperand::Const(0),
                        },
                        set_pivot_on_true: None,
                        then_block: "adv_pass".into(),
                        else_block: "adv_emit".into(),
                    },
                },
                BlockSpec {
                    id: "adv_emit".into(),
                    kind: BlockKind::KeeperOp {
                        op: KeeperMicroOp::RouteAfterSubsetEmit {
                            non_pivot_threshold_reg: None,
                            ring_probe_offset: None,
                            collect_staging_score: false,
                        },
                        next_block: "chk_done".into(),
                    },
                },
                BlockSpec {
                    id: "adv_pass".into(),
                    kind: BlockKind::KeeperOp {
                        op: KeeperMicroOp::AdvanceSubsetPass {
                            collect_staging_score: false,
                            ring_probe_offset: None,
                        },
                        next_block: "play".into(),
                    },
                },
                BlockSpec {
                    id: "chk_done".into(),
                    kind: BlockKind::GuardJump {
                        cond: GuardCond::CmpVars {
                            op: CmpOp::Ge,
                            lhs: VarOperand::FinishCount,
                            rhs: VarOperand::Const(1),
                        },
                        set_pivot_on_true: None,
                        then_block: "term".into(),
                        else_block: "play".into(),
                    },
                },
                BlockSpec {
                    id: "term".into(),
                    kind: BlockKind::KeeperOp {
                        op: KeeperMicroOp::SetTerminal {
                            winning_group_var: None,
                        },
                        next_block: "HALT".into(),
                    },
                },
            ],
        };

        let rule = CompiledRule::compile(lock_spec).unwrap();
        let mut st = new_episode(&rule, 101);
        assert_eq!(st.locked_mask, 1u128 << 2);
        assert_eq!(st.regs[5], 9999);
        assert_eq!(st.reg_vis[5], 0);

        // Configure deterministic card distribution conserving 2 copies each of types 0..=3 (total 8 cards):
        // Seat 0 hand (zone 4): [type 1 (R10), type 3 (R20_FREE)]
        // Seat 1 hand (zone 5): [type 0 (R5), type 2 (R15_LOCKED)]
        // Source (zone 0):      [type 0, type 1, type 2, type 3]
        st.zone_counts = [[0; MAX_TYPES]; crate::ir::MAX_ZONES];
        st.zone_presence = [0; crate::ir::MAX_ZONES];
        st.zone_totals = [0; crate::ir::MAX_ZONES];
        let layout: [(u8, u8, u16); 8] = [
            (1, zone_seat_private(0), 1 << 0),
            (3, zone_seat_private(0), 1 << 0),
            (0, zone_seat_private(1), 1 << 1),
            (2, zone_seat_private(1), 1 << 1),
            (0, crate::state::ZONE_SOURCE, 0),
            (1, crate::state::ZONE_SOURCE, 0),
            (2, crate::state::ZONE_SOURCE, 0),
            (3, crate::state::ZONE_SOURCE, 0),
        ];
        for (i, &(tid, zid, km)) in layout.iter().enumerate() {
            st.instances[i] = CardInst {
                type_id: tid,
                zone_id: zid,
                back_group: 0,
                order_idx: i as u8,
                known_mask: km,
                site_id: i as u16,
            };
            st.inst_feasible[i] = rule.back_domain_masks[0];
            crate::machine::add_histogram(&mut st, zid, tid, 1);
        }
        st.source_cursor = 4;
        st.source_end = 8;
        st.current_seat = 0;
        st.regs[6] = 1; // Seat 1 holds type 2 initially
        st.seat_regs[1][0] = 8888; // Opponent Seat 1 secret seat_reg!
        assert!(st.verify_conservation(&rule.expected_type_counts));

        // Seat 0 emits R10 (type 1)
        let mut acts = Vec::new();
        legal_actions(&rule, &st, &mut acts);
        let play_r10 = *acts
            .iter()
            .find(|a| a.op == ActionOp::EmitSubset && a.pairs[0] == (1, 1))
            .expect("Seat 0 must be able to play R10");
        step(&rule, &mut st, play_r10).unwrap();
        assert_eq!(st.current_seat, 1);
        assert_eq!(st.instances[0].zone_id, ZONE_PUBLIC);

        // Seat 1 holds R5 (< R10) and R15_LOCKED (locked!). Under `!allow_pass`, Seat 1 can ONLY Pass!
        legal_actions(&rule, &st, &mut acts);
        assert_eq!(acts.len(), 1);
        assert_eq!(acts[0].op, ActionOp::Pass);
        step(&rule, &mut st, acts[0]).unwrap();

        // Check `inst_feasible` on Seat 1's cards (indices 2 and 3):
        // - Unlocked type 3 (R20_FREE > R10) MUST be eliminated!
        // - Locked truth type 2 (R15_LOCKED) MUST NOT be eliminated!
        for idx in [2usize, 3usize] {
            let feas = st.inst_feasible[idx];
            assert_eq!(
                feas & (1u128 << 3),
                0,
                "unlocked R20_FREE must be deduced-eliminated after forced Pass"
            );
            assert_ne!(
                feas & (1u128 << 2),
                0,
                "locked R15_LOCKED must NOT be eliminated by `!allow_pass` deduction"
            );
            assert_ne!(
                feas & (1u128 << st.instances[idx].type_id),
                0,
                "ground-truth card type must remain feasible"
            );
        }

        // Resample 64 worlds for observer Seat 0:
        // - 100% particle conservation;
        // - Non-RollVar hidden global `regs[5]` must reset to `init_regs` default `77` (NEVER leak `9999`!);
        // - Single-opponent hidden `seat_regs[1][0]` must reset to `init_seat_vars` default `33` (NEVER leak `8888`!);
        // - `FindCardHolder` hidden global `regs[6]` must dynamically track whoever holds card `2` in each world!
        let worlds = fork_determinized_worlds(&rule, &st, Some(0), 64, 0x1234_5678);
        let mut saw_holder_0_or_1 = std::collections::BTreeSet::new();
        for (wi, w) in worlds.iter().enumerate() {
            assert!(
                w.verify_conservation(&rule.expected_type_counts),
                "world {} violated conservation",
                wi
            );
            assert_eq!(
                w.regs[5], 77,
                "non-RollVar hidden global reg leaked secret 9999 in world {}",
                wi
            );
            assert_eq!(
                w.seat_regs[1][0], 33,
                "single-opponent non-RollVar hidden seat_reg leaked secret 8888 in world {}",
                wi
            );
            // Verify `regs[6]` matches `FindCardHolder(card_id=2)` in resampled world `w`
            let mut expected_holder = w.pivot_seat as i32;
            for s in 0..w.num_seats {
                if w.zone_counts[zone_seat_private(s) as usize][2] > 0 {
                    expected_holder = s as i32;
                    break;
                }
            }
            assert_eq!(w.regs[6], expected_holder);
            saw_holder_0_or_1.insert(w.regs[6]);
            // Verify Seat 1 never received eliminated unlocked type 3!
            assert_eq!(w.zone_counts[zone_seat_private(1) as usize][3], 0);
        }
        assert!(
            saw_holder_0_or_1.len() >= 2,
            "FindCardHolder hidden global reg must vary across resampled card distributions"
        );

        // 2. Conflicting external snapshot `inst_feasible` -> automatic fallback to `back_domain_masks`
        //    without losing conservation!
        let mut conflict_st = st;
        for idx in 2..8 {
            // Force all 6 unknown cards to claim they can ONLY be type 0 (impossible: only 2 copies exist!)
            conflict_st.inst_feasible[idx] = 1u128 << 0;
        }
        let mut rng = FastRng::from_seed(0xBEEF_2026);
        let recovered = resample_hidden_for_observer(&rule, &conflict_st, 0, &mut rng);
        assert!(
            recovered.verify_conservation(&rule.expected_type_counts),
            "fallback bipartite matching must strictly conserve card counts"
        );

        // 3. Disjoint multi-block `RollVar` intervals (`1..=2` and `100..=101`) must never sample
        //    illegal convex-hull intermediate values (`3..=99`)!
        let mut disjoint_roll_rule = rule.clone();
        disjoint_roll_rule.roll_global_reg_ranges[7] = vec![(1, 2), (100, 101)];
        disjoint_roll_rule.roll_global_reg_bounds[7] = Some((1, 101));
        let mut st_roll = st;
        st_roll.reg_vis[7] = 0;
        st_roll.regs[7] = 1;
        for w in fork_determinized_worlds(&disjoint_roll_rule, &st_roll, Some(0), 64, 0xABCD_EF01)
        {
            assert!(
                matches!(w.regs[7], 1 | 2 | 100 | 101),
                "disjoint RollVar sampled out-of-domain convex hull value {}",
                w.regs[7]
            );
        }
    }

    #[test]
    fn test_phase3a_step33_static_verifier_cycles_recursion_and_fuzzer_admission_gate() {
        use crate::bytecode::{verify_bytecode_static, verify_fuzzer_rule_admission};
        use crate::compiler::{CompiledBlock, CompiledBlockKind};
        use crate::money::MoneyRuleSpec;

        let base_valid_spec = || RuleSpec {
            title: "VerifierBase".into(),
            num_seats: 2,
            max_steps_guard: 64,
            cards: make_minimal_test_cards(4, 2),
            partition_mode: PartitionMode::Independent,
            money: MoneyRuleSpec::default(),
            wild_selector: WildSelector::None,
            rank_remap: RankRemap::None,
            group_remap: GroupRemap::None,
            subset_patterns: Vec::new(),
            partition_patterns: Vec::new(),
            setup: make_minimal_setup(2),
            blocks: vec![
                BlockSpec {
                    id: "b0".into(),
                    kind: BlockKind::PlayerYield {
                        schedule: YieldSchedule::Single(SeatRef::Fixed(0)),
                        domain: YieldDomain::IntRange {
                            min_val: VarOperand::Const(0),
                            max_val: VarOperand::Const(1),
                            step_unit: 1,
                            allow_pass: true,
                            out_var: VarDest::GlobalVar(0),
                        },
                        next_block: "b1".into(),
                    },
                },
                BlockSpec {
                    id: "b1".into(),
                    kind: BlockKind::KeeperOp {
                        op: KeeperMicroOp::SetTerminal {
                            winning_group_var: None,
                        },
                        next_block: "HALT".into(),
                    },
                },
            ],
        };

        let valid_rule = CompiledRule::compile(base_valid_spec()).unwrap();
        assert!(verify_fuzzer_rule_admission(&valid_rule, 8, 4096).is_ok());

        // (a) Conditional `GuardJump` self-loop (`B0: GuardJump(RegAtLeast(0,0), then=B0, else=HALT)`)
        let mut guard_self_loop = base_valid_spec();
        guard_self_loop.blocks = vec![BlockSpec {
            id: "g0".into(),
            kind: BlockKind::GuardJump {
                cond: GuardCond::RegAtLeast { reg: 0, min_val: 0 },
                set_pivot_on_true: None,
                then_block: "g0".into(),
                else_block: "HALT".into(),
            },
        }];
        assert!(
            CompiledRule::compile(guard_self_loop).is_err(),
            "GuardJump self-loop must be rejected at compile time"
        );
        // Also test direct bytecode mutation bypassing Pass 1 directly against `verify_bytecode_static`!
        let mut raw_guard_cycle = valid_rule.clone();
        raw_guard_cycle.bytecode = vec![
            CompiledBlock {
                e0: 1,
                e1: crate::compiler::BLOCK_HALT,
                kind: CompiledBlockKind::GuardJump {
                    cond: GuardCond::RegAtLeast { reg: 0, min_val: 0 },
                    set_pivot_on_true: None,
                },
            },
            CompiledBlock {
                e0: 0,
                e1: crate::compiler::BLOCK_HALT,
                kind: CompiledBlockKind::GuardJump {
                    cond: GuardCond::RegAtLeast { reg: 1, min_val: 0 },
                    set_pivot_on_true: None,
                },
            },
        ];
        assert!(
            verify_bytecode_static(&raw_guard_cycle).is_err(),
            "verify_bytecode_static must reject 2-node pure GuardJump cycle even with HALT exit"
        );

        // (b) Direct `KeeperOp` / `RandomOp` self-loop
        let mut raw_keeper_self = valid_rule.clone();
        raw_keeper_self.bytecode[0] = CompiledBlock {
            e0: 0,
            e1: crate::compiler::BLOCK_HALT,
            kind: CompiledBlockKind::KeeperOp(KeeperMicroOp::SetGlobalVar {
                reg: 0,
                val: 1,
                add: true,
                vis: BoxVisSpec::PublicAll,
            }),
        };
        assert!(verify_bytecode_static(&raw_keeper_self).is_err());

        // (c) `CallSub` direct recursion (`B0 -> B0`), mutual recursion (`B0 -> B1 -> B0`),
        //     and stack overflow (`depth 9 > MAX_CALL_FRAMES = 8`) vs valid `depth == 8`!
        let mut mutual_rec = base_valid_spec();
        mutual_rec.blocks = vec![
            BlockSpec {
                id: "sub_a".into(),
                kind: BlockKind::CallSub {
                    target_block: "sub_b".into(),
                    return_block: "HALT".into(),
                    restore_actor: false,
                },
            },
            BlockSpec {
                id: "sub_b".into(),
                kind: BlockKind::CallSub {
                    target_block: "sub_a".into(),
                    return_block: "HALT".into(),
                    restore_actor: false,
                },
            },
        ];
        assert!(
            CompiledRule::compile(mutual_rec).is_err(),
            "CallSub mutual recursion A -> B -> A must be statically rejected"
        );

        let build_call_chain = |depth: usize| -> RuleSpec {
            let mut sp = base_valid_spec();
            let mut blks = Vec::new();
            for d in 0..depth {
                blks.push(BlockSpec {
                    id: format!("call_{}", d),
                    kind: BlockKind::CallSub {
                        target_block: if d + 1 < depth {
                            format!("call_{}", d + 1)
                        } else {
                            "leaf_yield".into()
                        },
                        return_block: if d == 0 {
                            "HALT".into()
                        } else {
                            format!("ret_{}", d - 1)
                        },
                        restore_actor: false,
                    },
                });
            }
            blks.push(BlockSpec {
                id: "leaf_yield".into(),
                kind: BlockKind::PlayerYield {
                    schedule: YieldSchedule::Single(SeatRef::Fixed(0)),
                    domain: YieldDomain::IntRange {
                        min_val: VarOperand::Const(0),
                        max_val: VarOperand::Const(1),
                        step_unit: 1,
                        allow_pass: true,
                        out_var: VarDest::GlobalVar(0),
                    },
                    next_block: "leaf_ret".into(),
                },
            });
            blks.push(BlockSpec {
                id: "leaf_ret".into(),
                kind: BlockKind::RetSub {
                    fallback_block: "HALT".into(),
                },
            });
            for d in 0..depth.saturating_sub(1) {
                blks.push(BlockSpec {
                    id: format!("ret_{}", d),
                    kind: BlockKind::RetSub {
                        fallback_block: "HALT".into(),
                    },
                });
            }
            sp.blocks = blks;
            sp
        };
        assert!(
            CompiledRule::compile(build_call_chain(8)).is_ok(),
            "acyclic CallSub chain of exact depth MAX_CALL_FRAMES (8) must pass"
        );
        assert!(
            CompiledRule::compile(build_call_chain(9)).is_err(),
            "CallSub chain of depth 9 (> MAX_CALL_FRAMES = 8) must be statically rejected"
        );

        // (d) Invalid `MoneyRuleSpec` overflow / negative ante rejection in `verify_bytecode_static`
        let mut bad_money = valid_rule.clone();
        bad_money.spec.money.ante = i64::MAX;
        assert!(verify_bytecode_static(&bad_money).is_err());
        bad_money.spec.money.ante = -1;
        assert!(verify_bytecode_static(&bad_money).is_err());
        bad_money.spec.money.ante = 0;
        bad_money.spec.money.mult_cap = 0;
        assert!(verify_bytecode_static(&bad_money).is_err());

        // (e1) Dynamic non-yielding runtime infinite loop (`KeeperOp(reg0 += 1) -> GuardJump(reg0 >= 0 ? loop : HALT)`)
        //      statically has a HALT branch, so `verify_fuzzer_rule_admission` must catch `BLOCK_TRAP_NON_YIELDING`!
        let mut dyn_spin_spec = base_valid_spec();
        dyn_spin_spec.blocks = vec![
            BlockSpec {
                id: "yield_once".into(),
                kind: BlockKind::PlayerYield {
                    schedule: YieldSchedule::Single(SeatRef::Fixed(0)),
                    domain: YieldDomain::IntRange {
                        min_val: VarOperand::Const(1),
                        max_val: VarOperand::Const(1),
                        step_unit: 1,
                        allow_pass: false,
                        out_var: VarDest::GlobalVar(0),
                    },
                    next_block: "inc".into(),
                },
            },
            BlockSpec {
                id: "inc".into(),
                kind: BlockKind::KeeperOp {
                    op: KeeperMicroOp::SetGlobalVar {
                        reg: 0,
                        val: 1,
                        add: true,
                        vis: BoxVisSpec::PublicAll,
                    },
                    next_block: "chk".into(),
                },
            },
            BlockSpec {
                id: "chk".into(),
                kind: BlockKind::GuardJump {
                    cond: GuardCond::RegAtLeast { reg: 0, min_val: 0 },
                    set_pivot_on_true: None,
                    then_block: "inc".into(),
                    else_block: "HALT".into(),
                },
            },
        ];
        let dyn_spin_rule = CompiledRule::compile(dyn_spin_spec).unwrap();
        let spin_err = verify_fuzzer_rule_admission(&dyn_spin_rule, 4, 4096)
            .expect_err("runtime non-yielding infinite loop must be rejected by Fuzzer admission");
        assert!(spin_err.contains("infinite loop"));

        // (e2) Combinatorial action branching explosion (> 4096 legal actions in a single step
        //      via Fuzzer-synthesized multi-pattern winged chains over a 36-type hand)
        let mut explode_spec = base_valid_spec();
        explode_spec.cards = make_minimal_test_cards(36, 2);
        explode_spec.setup = make_minimal_setup(36);
        explode_spec.subset_patterns = (0..16u8)
            .map(|pid| SubsetPatternSpec {
                id: pid,
                name: format!("WingChain{}", pid),
                macro_bucket: (pid % 8) + 1,
                tier: 0,
                kind: SubsetPatternKind::AdjacencyChain {
                    len_min: 1,
                    len_max: 12,
                    tuple_size: 1,
                    step_delta: 1,
                    use_coords: false,
                    max_rank: 100,
                    same_group: false,
                    allow_wild: false,
                    pure_only: false,
                    attach: AttachmentSpec::TwoSinglesTotal,
                },
            })
            .collect();
        explode_spec.blocks[0] = BlockSpec {
            id: "b0".into(),
            kind: BlockKind::PlayerYield {
                schedule: YieldSchedule::Single(SeatRef::Fixed(0)),
                domain: YieldDomain::VpuSubsetCompare {
                    allow_pass: true,
                    collect_staging_score: false,
                },
                next_block: "b1".into(),
            },
        };
        let explode_rule = CompiledRule::compile(explode_spec).unwrap();
        let exp_err = verify_fuzzer_rule_admission(&explode_rule, 4, 4096)
            .expect_err("combinatorial action branching > 4096 must be rejected by Fuzzer admission");
        assert!(exp_err.contains("max_actions_cap"));

        // (f) All 17 canonical games pass `verify_bytecode_static` & `verify_fuzzer_rule_admission(8, 4096)` with 0 false positives!
        #[cfg(feature = "ts-frontend")]
        {
            let ws = locate_workspace_root(None);
            let mut game_files: Vec<PathBuf> = std::fs::read_dir(ws.join("games"))
                .unwrap()
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("ts"))
                .collect();
            game_files.sort();
            assert_eq!(game_files.len(), 17);
            for gp in &game_files {
                let r = compile_ts_file(gp).unwrap();
                verify_bytecode_static(&r).unwrap_or_else(|e| {
                    panic!("canonical game {:?} failed static verifier: {}", gp, e)
                });
                verify_fuzzer_rule_admission(&r, 8, 4096).unwrap_or_else(|e| {
                    panic!("canonical game {:?} failed Fuzzer admission: {}", gp, e)
                });
            }
        }
    }

    #[test]
    fn test_phase3b_ugbc_v2_binary_roundtrip_v1_compat_and_active_clone() {
        use crate::bytecode::{
            decode_ugbc_bytes, encode_ugbc_bytes, encode_ugbc_bytes_v1, UGBC_VERSION,
            UGBC_VERSION_V1,
        };
        use crate::snapshot::{compute_infoset_key, resample_hidden_for_observer, resample_hidden_into};
        use crate::state::VmState;

        // Always-on check (runs even under `--no-default-features` without ts-frontend)
        let synth_spec = RuleSpec {
            title: "phase3b_min".into(),
            num_seats: 2,
            max_steps_guard: 32,
            cards: (0..4u8)
                .map(|i| CardDef {
                    id: i,
                    label: format!("C{}", i),
                    group: (i % 2) as i16,
                    rank: i as i16,
                    coords: [i as i8, -1],
                    score: (i as i16) * 5,
                    attrs: [i as i16, 0, 1, -1],
                    count: 2,
                    back_group: i % 2,
                })
                .collect(),
            partition_mode: PartitionMode::Independent,
            money: crate::money::MoneyRuleSpec::default(),
            wild_selector: WildSelector::None,
            rank_remap: RankRemap::None,
            group_remap: GroupRemap::None,
            subset_patterns: vec![],
            partition_patterns: vec![],
            setup: SetupSpec {
                shuffle_cluster_kappa: 0,
                deal_per_seat: 2,
                aux0_cards: 0,
                aux1_cards: 0,
                source_tail_reserve: 0,
                boxes: vec![],
                init_regs: vec![(0, 7)],
                init_seat_vars: vec![],
                carry_global_vars: vec![0],
                carry_seat_vars: vec![],
                marker_wild: MarkerWildSpec::None,
                initial_actor: InitialActorPolicy::FixedSeat(0),
                prior_order: vec![],
            },
            blocks: vec![
                BlockSpec {
                    id: "b0".into(),
                    kind: BlockKind::PlayerYield {
                        schedule: YieldSchedule::Single(SeatRef::Fixed(0)),
                        domain: YieldDomain::IntRange {
                            min_val: VarOperand::Const(0),
                            max_val: VarOperand::Const(3),
                            step_unit: 1,
                            allow_pass: true,
                            out_var: VarDest::GlobalVar(0),
                        },
                        next_block: "end".into(),
                    },
                },
                BlockSpec {
                    id: "end".into(),
                    kind: BlockKind::KeeperOp {
                        op: KeeperMicroOp::SetTerminal {
                            winning_group_var: None,
                        },
                        next_block: "HALT".into(),
                    },
                },
            ],
        };
        let synth_rule = CompiledRule::compile(synth_spec).unwrap();
        let sv1 = encode_ugbc_bytes_v1(&synth_rule, true).unwrap();
        let sv2 = encode_ugbc_bytes(&synth_rule, true).unwrap();
        assert_eq!(u16::from_le_bytes([sv1[4], sv1[5]]), UGBC_VERSION_V1);
        assert_eq!(u16::from_le_bytes([sv2[4], sv2[5]]), UGBC_VERSION);
        assert!(sv2.len() < sv1.len());
        let d1 = decode_ugbc_bytes(&sv1).unwrap();
        let d2 = decode_ugbc_bytes(&sv2).unwrap();
        assert_eq!(d1.canonical_ir_tokens, synth_rule.canonical_ir_tokens);
        assert_eq!(d2.canonical_ir_tokens, synth_rule.canonical_ir_tokens);
        let st_s = new_episode(&d2, 42);
        let mut st_dst = VmState::zeroed();
        let mut r1 = FastRng::from_seed(123);
        let mut r2 = FastRng::from_seed(123);
        let out1 = resample_hidden_for_observer(&d2, &st_s, 0, &mut r1);
        resample_hidden_into(&d2, &st_s, 0, &mut r2, &mut st_dst);
        assert_eq!(
            compute_infoset_key(&d2, &out1, 0),
            compute_infoset_key(&d2, &st_dst, 0)
        );
        assert_eq!(out1.zone_counts, st_dst.zone_counts);

        #[cfg(feature = "ts-frontend")]
        {
            use crate::bytecode::strip_spec_debug_strings;
            use crate::ffi::BatchEnv;
            use crate::machine::step_fast;
            use crate::server::discover_external_games;
            use crate::snapshot::fork_determinized_worlds;
            use crate::ts_frontend::locate_workspace_root;
            use std::sync::Arc;
            use std::time::Instant;

            let ws = locate_workspace_root(None);
            let all_games = discover_external_games(&ws).unwrap();
            assert_eq!(all_games.len(), 17);

            let mut total_v1_stripped = 0usize;
            let mut total_v2_stripped = 0usize;
            let mut total_v1_debug = 0usize;
            let mut total_v2_debug = 0usize;
            let mut total_v1_decode_ns = 0u128;
            let mut total_v2_decode_ns = 0u128;

            println!("=== PHASE 3B: UGBC v1 (JSON) vs v2 (Pure Binary) across {} games ===", all_games.len());
            for (key, _src, rule) in &all_games {
                // Both stripped and unstripped v2 round-trip must be 100% structurally identical
                for strip in [true, false] {
                    let b_v1 = encode_ugbc_bytes_v1(rule, strip).unwrap();
                    let b_v2 = encode_ugbc_bytes(rule, strip).unwrap();
                    assert_eq!(u16::from_le_bytes([b_v1[4], b_v1[5]]), UGBC_VERSION_V1);
                    assert_eq!(u16::from_le_bytes([b_v2[4], b_v2[5]]), UGBC_VERSION);

                    let dec_v1 = decode_ugbc_bytes(&b_v1).unwrap();
                    let dec_v2 = decode_ugbc_bytes(&b_v2).unwrap();
                    assert_eq!(dec_v1.canonical_ir_tokens, rule.canonical_ir_tokens);
                    assert_eq!(dec_v2.canonical_ir_tokens, rule.canonical_ir_tokens);
                    assert_eq!(dec_v1.checksum64, rule.checksum64);
                    assert_eq!(dec_v2.checksum64, rule.checksum64);

                    // Exact field-by-field structural equality of RuleSpec
                    let expected_spec = if strip {
                        strip_spec_debug_strings(&rule.spec)
                    } else {
                        rule.spec.clone()
                    };
                    let exp_json = serde_json::to_value(&expected_spec).unwrap();
                    let v1_json = serde_json::to_value(&dec_v1.spec).unwrap();
                    let v2_json = serde_json::to_value(&dec_v2.spec).unwrap();
                    assert_eq!(
                        v2_json, exp_json,
                        "[{}] UGBC v2 (strip={}) spec diverged from original",
                        key, strip
                    );
                    assert_eq!(
                        v1_json, exp_json,
                        "[{}] UGBC v1 (strip={}) spec diverged from original",
                        key, strip
                    );

                    // Tamper & trailing-byte corruption checks on v2
                    let mut tampered = b_v2.clone();
                    let last = tampered.len() - 1;
                    tampered[last] ^= 0x01;
                    assert!(decode_ugbc_bytes(&tampered).is_err());

                    if strip {
                        total_v1_stripped += b_v1.len();
                        total_v2_stripped += b_v2.len();

                        // Benchmark decode latency (50 iterations per game)
                        let iters = 50u32;
                        let t1 = Instant::now();
                        for _ in 0..iters {
                            let r = decode_ugbc_bytes(&b_v1).unwrap();
                            std::hint::black_box(r.checksum64);
                        }
                        let d1_ns = t1.elapsed().as_nanos() / (iters as u128);

                        let t2 = Instant::now();
                        for _ in 0..iters {
                            let r = decode_ugbc_bytes(&b_v2).unwrap();
                            std::hint::black_box(r.checksum64);
                        }
                        let d2_ns = t2.elapsed().as_nanos() / (iters as u128);

                        total_v1_decode_ns += d1_ns;
                        total_v2_decode_ns += d2_ns;
                        println!(
                            "  {:24} | v1={:6}B -> v2={:5}B ({:5.1}% smaller) | decode v1={:6.1}us -> v2={:6.1}us ({:.2}x)",
                            key,
                            b_v1.len(),
                            b_v2.len(),
                            (1.0 - (b_v2.len() as f64) / (b_v1.len() as f64)) * 100.0,
                            (d1_ns as f64) / 1000.0,
                            (d2_ns as f64) / 1000.0,
                            (d1_ns as f64) / (d2_ns.max(1) as f64),
                        );
                    } else {
                        total_v1_debug += b_v1.len();
                        total_v2_debug += b_v2.len();
                    }
                }
            }
            println!(
                "  TOTAL (stripped)         | v1={:6}B -> v2={:5}B ({:5.1}% smaller) | sum_decode v1={:6.1}us -> v2={:6.1}us ({:.2}x)",
                total_v1_stripped,
                total_v2_stripped,
                (1.0 - (total_v2_stripped as f64) / (total_v1_stripped as f64)) * 100.0,
                (total_v1_decode_ns as f64) / 1000.0,
                (total_v2_decode_ns as f64) / 1000.0,
                (total_v1_decode_ns as f64) / (total_v2_decode_ns.max(1) as f64),
            );
            println!(
                "  TOTAL (with debug)       | v1={:6}B -> v2={:5}B ({:5.1}% smaller)",
                total_v1_debug,
                total_v2_debug,
                (1.0 - (total_v2_debug as f64) / (total_v1_debug as f64)) * 100.0,
            );
            assert!(
                total_v2_stripped * 3 < total_v1_stripped,
                "expected UGBC v2 stripped total ({}) to be < 1/3 of v1 JSON ({})",
                total_v2_stripped,
                total_v1_stripped
            );

            // Verify `copy_active_into` + `resample_hidden_into` exact bit-equivalence across card counts
            let bench_keys = ["texas_holdem_nlh_52", "doudizhu_54", "mahjong_136", "gouji_216"];
            for &bkey in &bench_keys {
                let Some((_, _, rule)) = all_games.iter().find(|(k, _, _)| k == bkey) else {
                    panic!("expected benchmark rule '{}' to exist", bkey);
                };
                let mut st = new_episode(rule, 20261231);
                let mut acts = Vec::with_capacity(128);
                let mut rng = FastRng::from_seed(42);
                for _ in 0..4 {
                    if st.is_terminal() {
                        break;
                    }
                    legal_actions(rule, &st, &mut acts);
                    if acts.is_empty() {
                        break;
                    }
                    let a = acts[rng.next_bounded(acts.len())];
                    let _ = step_fast(rule, &mut st, a, None);
                }
                let obs = st.current_seat;
                // Seed destination with stale non-zero state from a different episode to prove
                // `copy_active_into` clears stale non-empty `zone_counts` rows cleanly.
                let mut dst = new_episode(rule, 999999);
                st.copy_active_into(&mut dst);
                assert_eq!(compute_infoset_key(rule, &dst, obs), compute_infoset_key(rule, &st, obs));
                assert!(dst.verify_conservation(&rule.expected_type_counts));
                assert_eq!(dst.zone_counts, st.zone_counts);

                // Exact RNG-synchronized parity between `resample_hidden_for_observer` and `resample_hidden_into`
                let mut r_a = FastRng::from_seed(9999);
                let mut r_b = FastRng::from_seed(9999);
                let out_a = resample_hidden_for_observer(rule, &st, obs, &mut r_a);
                let mut out_b = new_episode(rule, 111111);
                resample_hidden_into(rule, &st, obs, &mut r_b, &mut out_b);
                assert_eq!(
                    out_a.instances[..(out_a.num_cards as usize)],
                    out_b.instances[..(out_b.num_cards as usize)]
                );
                assert_eq!(
                    out_a.inst_feasible[..(out_a.num_cards as usize)],
                    out_b.inst_feasible[..(out_b.num_cards as usize)]
                );
                assert_eq!(out_a.zone_counts, out_b.zone_counts);
                assert_eq!(out_a.rng_state, out_b.rng_state);

                // Verify `fork_determinized_worlds` preserves observer InfoSetKey & conservation
                let worlds = fork_determinized_worlds(rule, &st, Some(obs), 16, 12345);
                let base_ik = compute_infoset_key(rule, &st, obs);
                for w in &worlds {
                    assert_eq!(compute_infoset_key(rule, w, obs), base_ik);
                    assert!(w.verify_conservation(&rule.expected_type_counts));
                }

                // Verify `BatchEnv::clone_determinize` works seamlessly with v2-decoded rule
                let v2_bytes = encode_ugbc_bytes(rule, true).unwrap();
                let v2_rule = Arc::new(decode_ugbc_bytes(&v2_bytes).unwrap());
                let benv = BatchEnv::new(v2_rule, 1, 1024, 128, 777, false);
                let forked = benv.clone_determinize(0, 8, obs as i8, 2000);
                assert_eq!(forked.batch_size(), 8);
            }
        }
    }
}
