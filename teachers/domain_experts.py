"""Fast, strong domain experts operating strictly on `DecodedObservation` (`permute_symmetry=True` safe).

Includes:
  - `DoudizhuHeuristicPro`: hand-decomposition turn estimator, bomb/rocket discipline, coalition
    (`ally_seats_rel`) cooperation, and hand-strength bidding/doubling for all 5 Doudizhu variants.
  - `MahjongShantenExpert`: exact Shanten + Ukeire (effective draw count from `unseen_pool`)
    evaluator, Hu/Gang/Peng/Chi decision logic, and Sichuan 3-tile swap optimizer.
  - `HoldemEquityExpert`: preflop Chen formula + postflop 5..7-card hand & draw equity estimator
    with pot-odds aware value betting, calling, checking, and folding.
  - `ClimbingTrickExpert`: coalition-aware shedding & score trick-taking expert covering
    `tractor_108`, `gouji_216`, `baohuang_216`, `guandan_108`, and general/fuzzer rules.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Mapping, Optional

from teachers.base import ExternalTeacher
from teachers.obs_decoder import (
    TOK_ACT_DECLARE_PARTITION,
    TOK_ACT_EMIT_SUBSET,
    TOK_ACT_EXPOSE_TUPLE,
    TOK_ACT_PASS,
    TOK_ACT_SELECT_OPTION,
    TOK_ACT_TRANSFER_CARDS,
    TOK_MODE_SIMUL_BARRIER,
    DecodedAction,
    DecodedObservation,
)

# ============================================================================
# 1. DoudizhuHeuristicPro
# ============================================================================


def _ddz_estimate_turns_and_value(
    rank_counts: dict[int, int],
    wild_count: int = 0,
) -> tuple[float, float]:
    """Estimates `(turns_needed, control_value)` for a Doudizhu hand (ranks 3..17)."""
    cnt = dict(rank_counts)
    turns = 0.0
    control = 0.0

    # Rocket (small joker 16 + big joker 17)
    has_sj = cnt.get(16, 0) > 0
    has_bj = cnt.get(17, 0) > 0
    if has_sj and has_bj:
        turns += 1.0
        control += 13.0
        cnt[16] -= 1
        cnt[17] -= 1
    else:
        if has_bj:
            turns += 1.0
            control += 4.6
            cnt[17] -= 1
        if has_sj:
            turns += 1.0
            control += 3.3
            cnt[16] -= 1

    # 2s (rank 15) — strong control cards
    c2 = cnt.get(15, 0)
    if c2 == 4:
        turns += 1.0
        control += 10.5
        cnt[15] = 0
    elif c2 > 0:
        control += 2.2 * c2 + (0.6 if c2 >= 2 else 0.0)

    # Bombs (4-of-a-kind in 3..14)
    for r in range(3, 15):
        if cnt.get(r, 0) >= 4:
            turns += 1.0
            control += 7.5 + 0.12 * (r - 3)
            cnt[r] -= 4

    # High-rank control bonuses (A=14, K=13)
    control += 0.95 * cnt.get(14, 0) + 0.35 * cnt.get(13, 0)
    control += 3.4 * wild_count

    # Extract greedy straights (>=5 in 3..14) that reduce turn count
    while True:
        best_run: tuple[int, int] = (0, 0)
        start = 3
        while start <= 14:
            if cnt.get(start, 0) >= 1:
                end = start
                while end <= 14 and cnt.get(end, 0) >= 1:
                    end += 1
                length = end - start
                if length >= 5 and length > best_run[1]:
                    best_run = (start, length)
                start = end
            else:
                start += 1
        if best_run[1] < 5:
            break
        s0, ln = best_run
        # Only pull straight if it saves turns (doesn't shatter multiple triplets unnecessarily)
        trips_broken = sum(1 for r in range(s0, s0 + ln) if cnt.get(r, 0) == 3)
        if ln - trips_broken >= 4:
            for r in range(s0, s0 + ln):
                cnt[r] -= 1
            turns += 1.0
        else:
            break

    # Extract greedy consecutive pairs (>=3 in 3..14)
    while True:
        best_prun: tuple[int, int] = (0, 0)
        start = 3
        while start <= 14:
            if cnt.get(start, 0) >= 2:
                end = start
                while end <= 14 and cnt.get(end, 0) >= 2:
                    end += 1
                length = end - start
                if length >= 3 and length > best_prun[1]:
                    best_prun = (start, length)
                start = end
            else:
                start += 1
        if best_prun[1] < 3:
            break
        s0, ln = best_prun
        for r in range(s0, s0 + ln):
            cnt[r] -= 2
        turns += 1.0

    # Remaining triplets, pairs, singles
    triplets = 0
    pairs = 0
    singles = 0
    low_penalty = 0.0
    for r in range(3, 16):
        c = cnt.get(r, 0)
        if c == 3:
            triplets += 1
        elif c == 2:
            pairs += 1
            if r <= 9:
                low_penalty += (10 - r) * 0.08
        elif c == 1:
            singles += 1
            if r <= 10:
                low_penalty += (11 - r) * 0.14

    # Consecutive triplets (airplane) merge into 1 turn
    # Triplets absorb singles or pairs as kickers
    absorbed = min(triplets, singles + pairs)
    turns += triplets + pairs + singles - absorbed
    # Wildcards reduce turns roughly by 0.7 each
    turns = max(0.0, turns - 0.7 * wild_count)
    return turns, control - low_penalty


def evaluate_ddz_hand_strength(dec: DecodedObservation) -> float:
    """Computes a scalar strength index (roughly -4 .. +20) for Doudizhu bidding/doubling."""
    rank_counts: dict[int, int] = {}
    wild_cnt = 0
    for ctok, c in dec.self_hand.items():
        if ctok in dec.wild_toks:
            wild_cnt += c
        else:
            ci = dec.tok_to_card.get(ctok)
            if ci is not None:
                rank_counts[ci.rank] = rank_counts.get(ci.rank, 0) + c
    turns, ctrl = _ddz_estimate_turns_and_value(rank_counts, wild_cnt)
    return ctrl - 1.35 * turns + 7.5


class DoudizhuHeuristicPro(ExternalTeacher):
    """High-speed Doudizhu specialist (`< 0.3ms/step`, 100% `permute_symmetry=True` safe)."""

    name = "doudizhu_heuristic_pro"
    supported_rules = (
        "doudizhu_54",
        "doudizhu_huanle_54",
        "doudizhu_noshuffle_54",
        "doudizhu_2p_46",
        "doudizhu_laizi_54",
    )

    def _select_bid_or_double(self, dec: DecodedObservation) -> int:
        strength = evaluate_ddz_hand_strength(dec)
        acts = dec.legal_actions

        # Simultaneous multiplier barrier (`1x / 2x / 4x`)
        if dec.pending_mode == TOK_MODE_SIMUL_BARRIER:
            target = 1
            if dec.is_pivot:
                if strength >= 11.5:
                    target = 4
                elif strength >= 7.0:
                    target = 2
            else:
                if strength >= 10.5:
                    target = 4
                elif strength >= 6.5:
                    target = 2
            # Pick highest param <= target (fallback to lowest available)
            best_act = acts[0]
            best_score = -1e9
            for a in acts:
                p = a.param
                sc = -abs(p - target) - (2.0 if p > target else 0.0)
                if sc > best_score:
                    best_score = sc
                    best_act = a
            return best_act.action_idx

        # Auction / Grabbing phase (`PASS` vs `SELECT_OPTION` param 1/2/3/6...)
        pass_act: Optional[DecodedAction] = None
        non_pass: list[DecodedAction] = []
        for a in acts:
            if a.op_code == TOK_ACT_PASS or a.param <= 0:
                pass_act = a
            else:
                non_pass.append(a)

        if not non_pass:
            return acts[0].action_idx

        # Separate standard bids (`declared_tier == 0`) from 明牌 / high-risk bids (`declared_tier > 0`)
        std_bids = [a for a in non_pass if a.declared_tier == 0]
        expose_bids = [a for a in non_pass if a.declared_tier > 0]

        if strength < 4.5:
            return pass_act.action_idx if pass_act is not None else min(non_pass, key=lambda a: a.param).action_idx

        if expose_bids and strength >= 13.0:
            return max(expose_bids, key=lambda a: a.param).action_idx

        pool = std_bids if std_bids else non_pass
        pool_sorted = sorted(pool, key=lambda a: a.param)
        if len(pool_sorted) == 1:
            # Binary grab/bid (e.g. Huanle DDZ grab landlord)
            if strength >= 5.8:
                return pool_sorted[0].action_idx
            return pass_act.action_idx if pass_act is not None else pool_sorted[0].action_idx

        # Multi-level bid (1 / 2 / 3)
        if strength >= 9.5:
            return pool_sorted[-1].action_idx
        elif strength >= 7.0:
            return pool_sorted[min(1, len(pool_sorted) - 1)].action_idx
        elif strength >= 5.0:
            return pool_sorted[0].action_idx
        return pass_act.action_idx if pass_act is not None else pool_sorted[0].action_idx

    def _select_action_impl(
        self,
        views: Mapping[str, Any],
        slot_idx: int,
        *,
        rule_name: str,
        decoded: DecodedObservation,
    ) -> int:
        dec = decoded
        acts = dec.legal_actions
        if not acts:
            return 0

        # Detect bidding / multiplier phase
        has_emit = any(a.op_code == TOK_ACT_EMIT_SUBSET for a in acts)
        if not has_emit:
            return self._select_bid_or_double(dec)

        # Build current hand rank counts
        hand_ranks: dict[int, int] = {}
        hand_wilds = 0
        for ctok, c in dec.self_hand.items():
            if ctok in dec.wild_toks:
                hand_wilds += c
            else:
                ci = dec.tok_to_card.get(ctok)
                if ci is not None:
                    hand_ranks[ci.rank] = hand_ranks.get(ci.rank, 0) + c

        # 1. Immediate win check!
        for a in acts:
            if a.op_code == TOK_ACT_EMIT_SUBSET and a.total_cards == dec.self_hand_total:
                return a.action_idx

        before_turns, before_ctrl = _ddz_estimate_turns_and_value(hand_ranks, hand_wilds)
        before_val = before_ctrl - 3.3 * before_turns

        foe_counts = [
            dec.seat_hand_counts[r]
            for r in dec.foe_seats_rel
            if dec.seat_hand_counts[r] > 0
        ]
        min_foe = min(foe_counts) if foe_counts else 17

        ally_counts = [
            dec.seat_hand_counts[r]
            for r in dec.ally_seats_rel
            if dec.seat_hand_counts[r] > 0
        ]
        min_ally = min(ally_counts) if ally_counts else 99
        next_is_foe = 1 in dec.foe_seats_rel
        next_cards = dec.seat_hand_counts[1] if dec.num_seats > 1 else 17

        ally_owns_table = dec.active_occupied and (dec.active_owner_rel in dec.ally_seats_rel)
        foe_owns_table = dec.active_occupied and (dec.active_owner_rel in dec.foe_seats_rel)

        best_idx = acts[0].action_idx
        best_score = -1e18

        for a in acts:
            if a.op_code == TOK_ACT_PASS:
                score = before_val
                if ally_owns_table:
                    if dec.active_tier >= 1 or dec.active_primary_key >= 13 or min_ally <= 4:
                        score += 18.0
                    elif dec.active_primary_key >= 10 and min_foe > 3:
                        score += 9.0
                    elif min_foe > 5:
                        score += 3.5
                elif foe_owns_table:
                    if min_foe <= 1:
                        score -= 45.0
                    elif min_foe <= 2:
                        score -= 32.0
                    elif min_foe <= 4:
                        score -= 14.0
                    elif min_foe <= 7:
                        score -= 5.0
                    else:
                        score -= 1.0
                if score > best_score:
                    best_score = score
                    best_idx = a.action_idx
                continue

            # Simulate remaining hand after playing `a`
            rem_ranks = dict(hand_ranks)
            rem_wilds = hand_wilds
            used_joker = 0
            used_two = 0
            for ctok, cnt in a.card_pairs:
                if ctok in dec.wild_toks:
                    rem_wilds = max(0, rem_wilds - cnt)
                else:
                    ci = dec.tok_to_card.get(ctok)
                    if ci is not None:
                        rem_ranks[ci.rank] = max(0, rem_ranks.get(ci.rank, 0) - cnt)
                        if ci.rank >= 16:
                            used_joker += cnt
                        elif ci.rank == 15:
                            used_two += cnt

            after_turns, after_ctrl = _ddz_estimate_turns_and_value(rem_ranks, rem_wilds)
            after_val = after_ctrl - 3.3 * after_turns

            # Base score = residual hand quality + progress bonus
            score = after_val + 0.45 * a.total_cards

            # Almost winning bonus
            if after_turns <= 1.0:
                score += 14.0
            elif after_turns <= 2.0 and after_ctrl >= 4.0:
                score += 5.0

            is_bomb = a.declared_tier >= 1 or a.macro_bucket in (14, 15)
            key = a.declared_key

            if not dec.active_occupied:
                # Leading: shed low/multi-card combos first, keep high cards & bombs
                score -= 0.35 * max(0, key - 3)
                if a.macro_bucket in (4, 5, 6, 7, 8, 9, 10):
                    score += 2.2
                if is_bomb:
                    # Do not lead bombs unless almost out
                    score -= 18.0 if after_turns > 1.0 else 0.0
                if used_joker > 0 and after_turns > 1.5:
                    score -= 5.0
                if used_two > 0 and after_turns > 2.0:
                    score -= 2.5

                # Feed ally who has 1 card left
                if min_ally == 1 and a.macro_bucket == 1 and key <= 10:
                    score += 14.0
                # Guard against foe next-seat who has 1 card left!
                if next_is_foe and next_cards == 1:
                    if a.macro_bucket == 1:
                        # Only lead highest single if forced to lead single
                        max_hand_rank = max((r for r, c in hand_ranks.items() if c > 0), default=15)
                        if key < max_hand_rank:
                            score -= 18.0
                        else:
                            score += 2.0
                    else:
                        score += 8.0
            else:
                # Following
                score += 2.2  # slight tempo bonus for winning the trick
                score -= 0.25 * max(0, key - 3)

                if is_bomb:
                    if min_foe <= 4 or after_turns <= 1.5:
                        score += 4.0
                    elif ally_owns_table:
                        score -= 30.0
                    else:
                        score -= 14.0

                if ally_owns_table:
                    # Don't waste big cards beating our own ally
                    if key >= 13 or used_two > 0 or used_joker > 0:
                        score -= 12.0
                    if after_turns > 2.0:
                        score -= 4.0
                elif foe_owns_table:
                    if min_foe <= 3:
                        score += 8.0
                    # Cheaply overtaking foe is great
                    if not is_bomb and key <= 14:
                        score += 1.5

            if score > best_score:
                best_score = score
                best_idx = a.action_idx

        return best_idx


# ============================================================================
# 2. MahjongShantenExpert
# ============================================================================


@lru_cache(maxsize=65536)
def _suit_meld_taatsu(counts: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    """Computes Pareto-optimal `(melds, taatsu)` pairs for a 9-tile numbered suit."""
    # Find first non-zero index
    n = len(counts)
    first = -1
    for i in range(n):
        if counts[i] > 0:
            first = i
            break
    if first == -1:
        return ((0, 0),)

    c = list(counts)
    results: set[tuple[int, int]] = set()

    # Option 1: form a triplet at `first`
    if c[first] >= 3:
        c[first] -= 3
        for m, t in _suit_meld_taatsu(tuple(c)):
            results.add((m + 1, t))
        c[first] += 3

    # Option 2: form a sequence (first, first+1, first+2)
    if first + 2 < n and c[first + 1] >= 1 and c[first + 2] >= 1:
        c[first] -= 1
        c[first + 1] -= 1
        c[first + 2] -= 1
        for m, t in _suit_meld_taatsu(tuple(c)):
            results.add((m + 1, t))
        c[first] += 1
        c[first + 1] += 1
        c[first + 2] += 1

    # Option 3: form a pair/taatsu at `first`
    if c[first] >= 2:
        c[first] -= 2
        for m, t in _suit_meld_taatsu(tuple(c)):
            results.add((m, t + 1))
        c[first] += 2

    # Option 4: ryanmen/penchan proto-sequence (first, first+1)
    if first + 1 < n and c[first + 1] >= 1:
        c[first] -= 1
        c[first + 1] -= 1
        for m, t in _suit_meld_taatsu(tuple(c)):
            results.add((m, t + 1))
        c[first] += 1
        c[first + 1] += 1

    # Option 5: kanchan proto-sequence (first, first+2)
    if first + 2 < n and c[first + 2] >= 1:
        c[first] -= 1
        c[first + 2] -= 1
        for m, t in _suit_meld_taatsu(tuple(c)):
            results.add((m, t + 1))
        c[first] += 1
        c[first + 2] += 1

    # Option 6: treat `first` as isolated tile
    c[first] -= 1
    for m, t in _suit_meld_taatsu(tuple(c)):
        results.add((m, t))

    # Pareto prune: keep only non-dominated `(m, t)` pairs
    by_m: dict[int, int] = {}
    for m, t in results:
        if t > by_m.get(m, -1):
            by_m[m] = t
    sorted_items = sorted(by_m.items(), reverse=True)
    pruned: list[tuple[int, int]] = []
    best_sum = -1
    for m, t in sorted_items:
        # Dominance: higher m with higher or equal (2m + t) always dominates
        if 2 * m + t > best_sum or (not pruned) or t > pruned[-1][1]:
            pruned.append((m, t))
            if 2 * m + t > best_sum:
                best_sum = 2 * m + t
    return tuple(pruned)


def _compute_mahjong_shanten(
    suits: dict[int, list[int]],
    honors: dict[int, int],
    total_tiles: int,
) -> int:
    """Computes exact Mahjong shanten (`-1` = complete winning hand, `0` = Tenpai)."""
    target_melds = max(0, total_tiles // 3)

    # Collect per-suit Pareto options without head
    suit_keys = list(suits.keys())
    base_suit_opts = {g: _suit_meld_taatsu(tuple(suits[g])) for g in suit_keys}

    # Honor contributions (no sequences possible)
    base_honor_m = 0
    base_honor_t = 0
    for c in honors.values():
        if c >= 3:
            base_honor_m += 1
        elif c == 2:
            base_honor_t += 1

    def eval_combination(
        suit_opts_map: dict[int, tuple[tuple[int, int], ...]],
        hm: int,
        ht: int,
        has_head: int,
    ) -> int:
        # Combine across <= 3 suits (tiny cartesian product)
        acc: dict[int, int] = {hm: ht}
        for g in suit_keys:
            nxt: dict[int, int] = {}
            for m0, t0 in acc.items():
                for dm, dt in suit_opts_map[g]:
                    nm = m0 + dm
                    nt = t0 + dt
                    if nt > nxt.get(nm, -1):
                        nxt[nm] = nt
            acc = nxt
        best = 99
        for m, t in acc.items():
            eff_m = min(m, target_melds)
            eff_t = min(t, target_melds - eff_m)
            sh = 2 * target_melds - 2 * eff_m - eff_t - has_head
            if sh < best:
                best = sh
        return best

    # Case A: no head chosen yet
    best_sh = eval_combination(base_suit_opts, base_honor_m, base_honor_t, 0)

    # Case B: try each numbered pair as the head
    for g in suit_keys:
        arr = suits[g]
        for i in range(9):
            if arr[i] >= 2:
                arr[i] -= 2
                mod_opts = dict(base_suit_opts)
                mod_opts[g] = _suit_meld_taatsu(tuple(arr))
                arr[i] += 2
                sh = eval_combination(mod_opts, base_honor_m, base_honor_t, 1)
                if sh < best_sh:
                    best_sh = sh

    # Case C: try each honor pair as the head
    for r, c in honors.items():
        if c >= 2:
            # Removing 2 from c==3 removes 1 meld; removing 2 from c==2 removes 1 taatsu
            dm = -1 if c == 3 else 0
            dt = -1 if c == 2 else (1 if c == 4 else 0)
            sh = eval_combination(base_suit_opts, base_honor_m + dm, base_honor_t + dt, 1)
            if sh < best_sh:
                best_sh = sh

    # Case D: Seven Pairs (only when hand has 13 or 14 tiles, i.e., no exposed melds)
    if total_tiles >= 13:
        pairs = 0
        kinds = 0
        for arr in suits.values():
            for c in arr:
                if c > 0:
                    kinds += 1
                    pairs += c // 2
        for c in honors.values():
            if c > 0:
                kinds += 1
                pairs += c // 2
        sh7 = 6 - min(pairs, 7) + max(0, 7 - kinds)
        if sh7 < best_sh:
            best_sh = sh7

    return best_sh


def _hand_to_mahjong_buckets(
    hand_toks: Mapping[int, int],
    dec: DecodedObservation,
) -> tuple[dict[int, list[int]], dict[int, int], int]:
    """Splits a `card_tok -> count` hand into `(numbered_suits, honors, total_tiles)`
    using ONLY `coords` and `rank` from `CARD_DEF` (100% `permute_symmetry=True` invariant!)."""
    suits: dict[int, list[int]] = {}
    honors: dict[int, int] = {}
    total = 0
    for ctok, cnt in hand_toks.items():
        if cnt <= 0:
            continue
        ci = dec.tok_to_card.get(ctok)
        if ci is None:
            continue
        total += cnt
        if ci.coords[0] >= 1 and 1 <= ci.rank <= 9:
            arr = suits.get(ci.group)
            if arr is None:
                arr = [0] * 9
                suits[ci.group] = arr
            arr[ci.rank - 1] += cnt
        else:
            honors[ci.rank] = honors.get(ci.rank, 0) + cnt
    return suits, honors, total


class MahjongShantenExpert(ExternalTeacher):
    """Exact Shanten + Ukeire Mahjong specialist (`mahjong_136`, `mahjong_sichuan_108`)."""

    name = "mahjong_shanten_expert"
    supported_rules = ("mahjong_136", "mahjong_sichuan_108")

    def _compute_ukeire(
        self,
        suits: dict[int, list[int]],
        honors: dict[int, int],
        total_tiles: int,
        base_shanten: int,
        dec: DecodedObservation,
    ) -> int:
        """Counts unseen tiles that strictly reduce shanten."""
        ukeire = 0
        # Build quick map of `(group, rank)` -> unseen count for numbered tiles and `rank` -> unseen for honors
        for ctok, ucnt in dec.unseen_pool.items():
            if ucnt <= 0:
                continue
            ci = dec.tok_to_card.get(ctok)
            if ci is None:
                continue
            if ci.coords[0] >= 1 and 1 <= ci.rank <= 9:
                arr = suits.get(ci.group)
                if arr is None:
                    continue
                idx = ci.rank - 1
                # Only tiles within distance <= 2 of an existing tile can improve shanten
                lo = max(0, idx - 2)
                hi = min(9, idx + 3)
                if not any(arr[k] > 0 for k in range(lo, hi)):
                    continue
                if arr[idx] >= 4:
                    continue
                arr[idx] += 1
                sh = _compute_mahjong_shanten(suits, honors, total_tiles + 1)
                arr[idx] -= 1
                if sh < base_shanten:
                    ukeire += ucnt
            else:
                cur_h = honors.get(ci.rank, 0)
                if cur_h == 0 or cur_h >= 4:
                    continue
                honors[ci.rank] = cur_h + 1
                sh = _compute_mahjong_shanten(suits, honors, total_tiles + 1)
                honors[ci.rank] = cur_h
                if sh < base_shanten:
                    ukeire += ucnt
        return ukeire

    def _select_action_impl(
        self,
        views: Mapping[str, Any],
        slot_idx: int,
        *,
        rule_name: str,
        decoded: DecodedObservation,
    ) -> int:
        dec = decoded
        acts = dec.legal_actions
        if not acts:
            return 0

        # 1. Immediate HU / Winning partition ALWAYS has top priority!
        for a in acts:
            if a.op_code == TOK_ACT_DECLARE_PARTITION:
                return a.action_idx

        base_suits, base_honors, base_total = _hand_to_mahjong_buckets(dec.self_hand, dec)
        base_sh = _compute_mahjong_shanten(base_suits, base_honors, base_total)

        # 2. Check if this is an ExposeTuple (Chi / Peng / Gang) decision or interrupt claim
        expose_acts = [a for a in acts if a.op_code == TOK_ACT_EXPOSE_TUPLE]
        pass_act = next((a for a in acts if a.op_code == TOK_ACT_PASS), None)
        discard_acts = [a for a in acts if a.op_code == TOK_ACT_TRANSFER_CARDS]

        if expose_acts and not discard_acts:
            # Interrupt claim window: compare taking Chi/Peng/Gang vs PASS
            best_claim_idx = pass_act.action_idx if pass_act is not None else expose_acts[0].action_idx
            best_claim_score = 0.0  # PASS baseline = 0.0
            for a in expose_acts:
                rem = dict(dec.self_hand)
                for ctok, cnt in a.card_pairs:
                    rem[ctok] = max(0, rem.get(ctok, 0) - cnt)
                r_suits, r_honors, r_tot = _hand_to_mahjong_buckets(rem, dec)
                # After Peng/Chi, player still needs to discard 1 tile -> test best post-claim shanten
                if a.total_cards >= 3:
                    # Gang! Instant stake bonus + replacement draw
                    sh_after = _compute_mahjong_shanten(r_suits, r_honors, r_tot)
                    sc = 12.0 + 4.0 * (base_sh - sh_after)
                else:
                    # Peng or Chi removes 2 tiles from hand, leaving r_tot % 3 == 2 (about to discard 1)
                    sh_after = _compute_mahjong_shanten(r_suits, r_honors, r_tot)
                    delta = base_sh - sh_after
                    # Prefer claiming when it strictly reduces shanten (or brings us to Tenpai!)
                    if delta >= 1:
                        sc = 5.0 * delta + (3.0 if sh_after == 0 else 0.0)
                    elif sh_after == 0 and base_sh == 0:
                        sc = 0.5
                    else:
                        sc = -3.0
                if sc > best_claim_score:
                    best_claim_score = sc
                    best_claim_idx = a.action_idx
            return best_claim_idx

        # Also check concealed/added Gang during normal turn (alongside discards)
        if expose_acts and discard_acts:
            for a in expose_acts:
                if a.total_cards >= 3:
                    rem = dict(dec.self_hand)
                    for ctok, cnt in a.card_pairs:
                        rem[ctok] = max(0, rem.get(ctok, 0) - cnt)
                    r_suits, r_honors, r_tot = _hand_to_mahjong_buckets(rem, dec)
                    sh_after = _compute_mahjong_shanten(r_suits, r_honors, r_tot)
                    if sh_after <= base_sh:
                        return a.action_idx

        # 3. Sichuan 3-tile swap (`total_cards == 3`)
        if discard_acts and discard_acts[0].total_cards >= 2:
            best_idx = discard_acts[0].action_idx
            best_key = (-999, -999.0)
            for a in discard_acts:
                rem = dict(dec.self_hand)
                for ctok, cnt in a.card_pairs:
                    rem[ctok] = max(0, rem.get(ctok, 0) - cnt)
                r_suits, r_honors, r_tot = _hand_to_mahjong_buckets(rem, dec)
                sh = _compute_mahjong_shanten(r_suits, r_honors, r_tot)
                # Prefer flushing our shortest suit & keeping central tiles
                suit_sizes = sorted((sum(arr) for arr in r_suits.values()), reverse=True)
                conc = float(suit_sizes[0] + (suit_sizes[1] if len(suit_sizes) > 1 else 0)) if suit_sizes else 0.0
                k = (-sh, conc)
                if k > best_key:
                    best_key = k
                    best_idx = a.action_idx
            return best_idx

        # 4. Standard single-tile discard: minimize Shanten, maximize Ukeire, prefer discarding isolated honors/terminals
        if discard_acts:
            evals: list[tuple[int, DecodedAction, dict[int, list[int]], dict[int, int], int]] = []
            min_sh = 99
            for a in discard_acts:
                rem = dict(dec.self_hand)
                for ctok, cnt in a.card_pairs:
                    rem[ctok] = max(0, rem.get(ctok, 0) - cnt)
                r_suits, r_honors, r_tot = _hand_to_mahjong_buckets(rem, dec)
                sh = _compute_mahjong_shanten(r_suits, r_honors, r_tot)
                if sh < min_sh:
                    min_sh = sh
                evals.append((sh, a, r_suits, r_honors, r_tot))

            best_idx = discard_acts[0].action_idx
            best_rank_key: tuple[int, float] = (-999999, -1e9)
            for sh, a, r_suits, r_honors, r_tot in evals:
                if sh > min_sh:
                    continue
                uke = self._compute_ukeire(r_suits, r_honors, r_tot, sh, dec)
                # Tie-breaker: prefer discarding isolated honors > terminals (1/9) > 2/8 > center (4/5/6)
                tie = 0.0
                if a.card_pairs:
                    ctok = a.card_pairs[0][0]
                    ci = dec.tok_to_card.get(ctok)
                    if ci is not None:
                        if ci.coords[0] < 0:
                            tie += 3.0  # honor tile
                        else:
                            dist_center = abs(ci.rank - 5)
                            tie += 0.5 * dist_center
                            # In Sichuan (no honors), slight bonus for trimming weakest suit
                            if not r_honors and ci.group in r_suits:
                                suit_cnt = sum(r_suits[ci.group])
                                if suit_cnt <= 2:
                                    tie += 1.2
                rk = (uke, tie)
                if rk > best_rank_key:
                    best_rank_key = rk
                    best_idx = a.action_idx
            return best_idx

        return acts[0].action_idx


# ============================================================================
# 3. HoldemEquityExpert
# ============================================================================


def _chen_preflop_equity(c1_rank: int, c1_grp: int, c2_rank: int, c2_grp: int) -> float:
    """Computes calibrated preflop hand equity in `[0.20, 0.96]` via Chen Formula."""
    hi, lo = (c1_rank, c2_rank) if c1_rank >= c2_rank else (c2_rank, c1_rank)
    suited = c1_grp == c2_grp and c1_grp >= 0

    def base_val(r: int) -> float:
        if r == 14:
            return 10.0
        if r == 13:
            return 8.0
        if r == 12:
            return 7.0
        if r == 11:
            return 6.0
        return r * 0.5

    score = base_val(hi)
    if hi == lo:
        score = max(5.0, score * 2.0)
    else:
        if suited:
            score += 2.0
        gap = hi - lo - 1
        if gap == 0:
            if hi < 12:
                score += 1.0
        elif gap == 1:
            score -= 1.0
            if hi < 12:
                score += 0.5
        elif gap == 2:
            score -= 2.0
        elif gap == 3:
            score -= 4.0
        else:
            score -= 5.0

    # Map Chen score (-1..20) into calibrated heads-up equity (~0.32 for 72o .. ~0.86 for AA)
    eq = 0.39 + 0.030 * score
    return max(0.30, min(0.88, eq))


def _eval_holdem_5to7(cards: list[tuple[int, int]]) -> tuple[int, tuple[int, ...]]:
    """Evaluates best 5-card poker hand from 5..7 `(rank 2..14, suit)` cards.

    Returns `(category 0..8, tiebreak_ranks)` where 8=SF, 7=Quads, 6=FH, 5=Flush,
    4=Straight, 3=Trips, 2=TwoPair, 1=OnePair, 0=HighCard.
    """
    rank_cnt: dict[int, int] = {}
    suit_ranks: dict[int, list[int]] = {}
    for r, g in cards:
        rank_cnt[r] = rank_cnt.get(r, 0) + 1
        suit_ranks.setdefault(g, []).append(r)

    def highest_straight(rset: set[int]) -> int:
        if 14 in rset:
            rset = rset | {1}
        run = 0
        best = 0
        for v in range(1, 15):
            if v in rset:
                run += 1
                if run >= 5:
                    best = v
            else:
                run = 0
        return best

    # Flush / Straight Flush
    flush_ranks: list[int] = []
    for g, rs in suit_ranks.items():
        if len(rs) >= 5:
            sf_hi = highest_straight(set(rs))
            if sf_hi > 0:
                return (8, (sf_hi,))
            sr = sorted(rs, reverse=True)[:5]
            if sr > flush_ranks:
                flush_ranks = sr

    # Multiples
    quads = sorted((r for r, c in rank_cnt.items() if c == 4), reverse=True)
    trips = sorted((r for r, c in rank_cnt.items() if c == 3), reverse=True)
    pairs = sorted((r for r, c in rank_cnt.items() if c == 2), reverse=True)
    singles = sorted((r for r, c in rank_cnt.items() if c == 1), reverse=True)

    if quads:
        kicker = max((r for r in rank_cnt if r != quads[0]), default=0)
        return (7, (quads[0], kicker))
    if trips and (len(trips) >= 2 or pairs):
        pair_r = max((trips[1] if len(trips) >= 2 else 0), (pairs[0] if pairs else 0))
        return (6, (trips[0], pair_r))
    if flush_ranks:
        return (5, tuple(flush_ranks))

    st_hi = highest_straight(set(rank_cnt.keys()))
    if st_hi > 0:
        return (4, (st_hi,))

    if trips:
        kickers = sorted((r for r in rank_cnt if r != trips[0]), reverse=True)[:2]
        return (3, (trips[0], *kickers))
    if len(pairs) >= 2:
        kicker = max((r for r in rank_cnt if r not in (pairs[0], pairs[1])), default=0)
        return (2, (pairs[0], pairs[1], kicker))
    if pairs:
        kickers = sorted((r for r in rank_cnt if r != pairs[0]), reverse=True)[:3]
        return (1, (pairs[0], *kickers))
    return (0, tuple(singles[:5]))


def _postflop_equity(
    hole: list[tuple[int, int]],
    board: list[tuple[int, int]],
) -> float:
    """Estimates postflop hand equity in `[0.08, 0.99]` combining made hand + draw outs."""
    all_cards = hole + board
    cat, tb = _eval_holdem_5to7(all_cards)
    board_ranks = sorted((r for r, _ in board), reverse=True)
    board_rank_cnt: dict[int, int] = {}
    for r, _ in board:
        board_rank_cnt[r] = board_rank_cnt.get(r, 0) + 1
    hole_ranks = sorted((r for r, _ in hole), reverse=True)
    top_board = board_ranks[0] if board_ranks else 0

    if cat >= 7:
        eq = 0.98
    elif cat == 6:
        eq = 0.94
    elif cat == 5:
        eq = 0.87 + 0.005 * max(0, tb[0] - 8)
    elif cat == 4:
        eq = 0.83 + 0.004 * max(0, tb[0] - 8)
    elif cat == 3:
        # Check if board itself has trips (weaker than set/trips using hole card)
        is_board_trips = board_rank_cnt.get(tb[0], 0) >= 3
        eq = 0.62 if is_board_trips else 0.81
    elif cat == 2:
        p0, p1 = tb[0], tb[1]
        hole_uses = (p0 in hole_ranks) + (p1 in hole_ranks)
        if hole_uses >= 2:
            eq = 0.77
        elif hole_uses == 1:
            eq = 0.69 if p0 >= top_board else 0.62
        else:
            eq = 0.44  # board has two pair
    elif cat == 1:
        pr = tb[0]
        if board_rank_cnt.get(pr, 0) >= 2:
            # Board pair only -> essentially high card
            eq = 0.25 + 0.015 * max(0, hole_ranks[0] - 8)
        elif pr > top_board:
            eq = 0.73  # overpair!
        elif pr == top_board:
            kicker = hole_ranks[1] if hole_ranks[0] == pr else hole_ranks[0]
            eq = 0.63 + 0.008 * max(0, kicker - 7)  # top pair
        elif len(board_ranks) >= 2 and pr >= board_ranks[1]:
            eq = 0.50  # middle pair
        else:
            eq = 0.40  # bottom pair
    else:
        eq = 0.18 + 0.014 * max(0, hole_ranks[0] - 7) + 0.006 * max(0, hole_ranks[1] - 7)

    # Add draw equity on Flop (3 board) or Turn (4 board)
    if len(board) in (3, 4) and cat < 5:
        cards_left = 2 if len(board) == 3 else 1
        # Flush draw (4 to a flush involving at least 1 hole card)
        suit_cnt: dict[int, int] = {}
        hole_suits = {g for _, g in hole}
        for _, g in all_cards:
            suit_cnt[g] = suit_cnt.get(g, 0) + 1
        if any(c == 4 and g in hole_suits for g, c in suit_cnt.items()):
            eq += 0.17 if cards_left == 2 else 0.09

        # Straight draw (count distinct 5-card straights completable by 1 card)
        if cat < 4:
            rset = {r for r, _ in all_cards}
            if 14 in rset:
                rset.add(1)
            outs = 0
            for cand in range(2, 15):
                if cand in rset:
                    continue
                tset = rset | {cand}
                if cand == 14:
                    tset.add(1)
                run = 0
                ok = False
                for v in range(1, 15):
                    if v in tset:
                        run += 1
                        if run >= 5:
                            ok = True
                            break
                    else:
                        run = 0
                if ok:
                    outs += 1
            if outs >= 2:
                eq += 0.14 if cards_left == 2 else 0.07
            elif outs == 1:
                eq += 0.07 if cards_left == 2 else 0.035

    return max(0.08, min(0.99, eq))


class HoldemEquityExpert(ExternalTeacher):
    """Texas Hold'em NLH specialist using Chen preflop + postflop hand/draw equity & pot odds."""

    name = "holdem_equity_expert"
    supported_rules = ("texas_holdem_nlh_52",)

    def _select_action_impl(
        self,
        views: Mapping[str, Any],
        slot_idx: int,
        *,
        rule_name: str,
        decoded: DecodedObservation,
    ) -> int:
        dec = decoded
        acts = dec.legal_actions
        if not acts:
            return 0

        # Extract hole cards & community cards
        hole: list[tuple[int, int]] = []
        for ctok, cnt in dec.self_hand.items():
            ci = dec.tok_to_card.get(ctok)
            if ci is not None:
                for _ in range(cnt):
                    hole.append((ci.rank, ci.group))
        board: list[tuple[int, int]] = []
        for ctok, cnt in dec.public_table_cards.items():
            ci = dec.tok_to_card.get(ctok)
            if ci is not None:
                for _ in range(cnt):
                    board.append((ci.rank, ci.group))

        if len(hole) >= 2 and len(board) == 0:
            eq = _chen_preflop_equity(hole[0][0], hole[0][1], hole[1][0], hole[1][1])
        elif len(hole) >= 2 and len(board) >= 3:
            eq = _postflop_equity(hole[:2], board)
        else:
            eq = 0.50

        # Active opponents (seat_reg[1] == 1 means not folded in texas_holdem_nlh_52)
        n_active_opps = sum(
            1
            for r in range(1, dec.num_seats)
            if dec.seat_regs[r][1] is None or dec.seat_regs[r][1] > 0
        )
        # Multi-way pot equity adjustment (heads-up eq^1 -> 3-way eq^1.22)
        eff_eq = eq ** (1.0 + 0.22 * max(0, n_active_opps - 1))

        # Parse pot & call cost from global_regs / seat_regs / legal actions
        pass_act = next((a for a in acts if a.op_code == TOK_ACT_PASS), None)
        opt_acts = sorted(
            (a for a in acts if a.op_code == TOK_ACT_SELECT_OPTION),
            key=lambda a: a.param,
        )
        if not opt_acts:
            return acts[0].action_idx

        need_call = dec.global_regs.get(10, opt_acts[0].param)
        if opt_acts[0].param == 0:
            need_call = 0

        committed_sum = sum(
            max(0, dec.seat_regs[r][0] or 0) for r in range(dec.num_seats)
        )
        pot = max(30, dec.pot_approx, committed_sum)
        my_stack = max(opt_acts[-1].param, dec.seat_balance_approx[0], 20)

        check_act = next((a for a in opt_acts if a.param == 0), pass_act)
        call_act = opt_acts[0]  # smallest legal chip addition (== min_add == need_call)
        raises = [a for a in opt_acts if a.param > max(need_call, 0)]

        def pick_closest_raise(target_amt: float) -> int:
            if not raises:
                return call_act.action_idx
            return min(raises, key=lambda a: abs(a.param - target_amt)).action_idx

        pot_odds = need_call / float(max(1, pot + need_call))

        # Monster hand -> strong value raise / all-in
        if eff_eq >= 0.72:
            if len(board) >= 4 or eff_eq >= 0.80:
                target = max(need_call * 2.5, pot * 1.2)
                return pick_closest_raise(target)
            target = max(need_call * 2.0, pot * 0.80)
            return pick_closest_raise(target)

        # Strong hand -> value bet / raise or call big bets profitably
        if eff_eq >= 0.56:
            if need_call == 0:
                return pick_closest_raise(max(40.0, pot * 0.60))
            if eff_eq >= pot_odds + 0.14 and need_call <= 0.35 * my_stack:
                return pick_closest_raise(max(need_call * 2.0, pot * 0.65))
            if eff_eq >= pot_odds + 0.02:
                return call_act.action_idx
            return pass_act.action_idx if pass_act is not None else call_act.action_idx

        # Medium / playable hand -> check/small bet or call when pot odds are favorable
        if need_call == 0:
            if eff_eq >= 0.48 and len(board) >= 3:
                return pick_closest_raise(max(20.0, pot * 0.40))
            return check_act.action_idx if check_act is not None else call_act.action_idx

        if eff_eq >= pot_odds + 0.03:
            return call_act.action_idx

        # Fold!
        return pass_act.action_idx if pass_act is not None else call_act.action_idx


# ============================================================================
# 4. ClimbingTrickExpert (Tractor / Gouji / Baohuang / Guandan / General)
# ============================================================================


class ClimbingTrickExpert(ExternalTeacher):
    """Coalition-aware climbing, score trick-taking & general rule specialist."""

    name = "climbing_trick_expert"
    supported_rules = (
        "tractor_108",
        "gouji_216",
        "baohuang_216",
        "guandan_108",
    )

    def _select_action_impl(
        self,
        views: Mapping[str, Any],
        slot_idx: int,
        *,
        rule_name: str,
        decoded: DecodedObservation,
    ) -> int:
        dec = decoded
        acts = dec.legal_actions
        if not acts:
            return 0

        # 1. Immediate win partition
        for a in acts:
            if a.op_code == TOK_ACT_DECLARE_PARTITION:
                return a.action_idx

        # 2. Immediate hand-emptying play in climbing games
        for a in acts:
            if a.op_code == TOK_ACT_EMIT_SUBSET and a.total_cards == dec.self_hand_total:
                return a.action_idx

        # Detect trick-taking score game (e.g., tractor_108: group_remap present + score cards)
        is_score_trick = dec.group_remap_target is not None or any(
            ci.score > 0 for ci in dec.tok_to_card.values()
        ) and rule_name.startswith("tractor")

        # 3. Bidding / Option selection (e.g. Tractor bid / general options)
        has_emit = any(a.op_code == TOK_ACT_EMIT_SUBSET for a in acts)
        has_xfer = any(a.op_code == TOK_ACT_TRANSFER_CARDS for a in acts)
        if not has_emit and not has_xfer:
            pass_act = next((a for a in acts if a.op_code == TOK_ACT_PASS), None)
            opts = [a for a in acts if a.op_code != TOK_ACT_PASS]
            if not opts:
                return acts[0].action_idx
            # For Tractor / auction options: bid modestly when holding jokers/level cards
            level_rank = dec.global_regs.get(0, 7)
            trump_power = sum(
                cnt * (3 if ci.rank >= 80 else (2 if ci.rank == level_rank else 0))
                for ctok, cnt in dec.self_hand.items()
                if (ci := dec.tok_to_card.get(ctok)) is not None
            )
            if rule_name.startswith("tractor"):
                if trump_power >= 8:
                    return max(opts, key=lambda a: a.param).action_idx
                if trump_power >= 4:
                    return opts[0].action_idx
                return pass_act.action_idx if pass_act is not None else opts[0].action_idx
            # General non-pass productive option
            return opts[0].action_idx

        # 4. Card transfer (e.g. Tractor bury kitty / Guandan tribute / Blind swap)
        if has_xfer and not has_emit:
            best_idx = acts[0].action_idx
            best_sc = -1e18
            level_rank = dec.global_regs.get(0, 7)
            for a in acts:
                if a.op_code == TOK_ACT_PASS:
                    sc = -5.0
                else:
                    # Prefer transferring low-rank, non-wild, non-score cards (e.g. burying kitty or return tribute)
                    sc = 0.0
                    for rnk, grp, card_score, cnt in a.cards_info:
                        sc -= cnt * rnk * 0.6
                        sc -= cnt * card_score * 1.5
                        if rnk == level_rank or rnk >= 16:
                            sc -= cnt * 15.0
                    for ctok, cnt in a.card_pairs:
                        if ctok in dec.wild_toks:
                            sc -= cnt * 25.0
                if sc > best_sc:
                    best_sc = sc
                    best_idx = a.action_idx
            return best_idx

        # 5. Subset emission (Tractor trick play / Gouji / Baohuang / Guandan / Fuzzer climbing)
        ally_owns = dec.active_occupied and (dec.active_owner_rel in dec.ally_seats_rel)
        foe_owns = dec.active_occupied and (dec.active_owner_rel in dec.foe_seats_rel)
        foe_counts = [
            dec.seat_hand_counts[r]
            for r in dec.foe_seats_rel
            if dec.seat_hand_counts[r] > 0
        ]
        min_foe = min(foe_counts) if foe_counts else 20
        ally_counts = [
            dec.seat_hand_counts[r]
            for r in dec.ally_seats_rel
            if dec.seat_hand_counts[r] > 0
        ]
        min_ally = min(ally_counts) if ally_counts else 99
        level_rank = dec.global_regs.get(0, -1)

        best_idx = acts[0].action_idx
        best_sc = -1e18

        for a in acts:
            if a.op_code == TOK_ACT_PASS:
                sc = 0.0
                if ally_owns:
                    if dec.active_tier >= 1 or dec.active_primary_key >= 12 or min_ally <= 5:
                        sc += 18.0
                    else:
                        sc += 6.0
                elif foe_owns:
                    if min_foe <= 4:
                        sc -= 24.0
                    elif min_foe <= 10:
                        sc -= 9.0
                    else:
                        sc -= 2.5
                if sc > best_sc:
                    best_sc = sc
                    best_idx = a.action_idx
                continue

            # Score cards in action
            act_points = sum(card_score * cnt for _, _, card_score, cnt in a.cards_info)
            avg_rank = (
                sum(rnk * cnt for rnk, _, _, cnt in a.cards_info) / max(1, a.total_cards)
            )
            wild_used = sum(cnt for ctok, cnt in a.card_pairs if ctok in dec.wild_toks)
            is_bomb = a.declared_tier >= 1

            if is_score_trick:
                # Score-bearing trick-taking (Tractor):
                # - If ally is winning, dump score cards (5/10/K) and keep trumps!
                # - If foe is winning and points are on the table, overtake cheaply!
                # - When leading, lead high Aces/pairs or non-score low cards.
                if ally_owns:
                    sc = 2.0 * act_points - 0.5 * avg_rank - 8.0 * is_bomb
                elif foe_owns:
                    # Estimate whether this play beats current active play
                    beats_est = (
                        a.declared_tier > dec.active_tier
                        or (
                            a.declared_tier == dec.active_tier
                            and a.declared_key > dec.active_primary_key
                        )
                    )
                    if beats_est:
                        sc = 12.0 + 1.8 * (dec.staging_score_acc + act_points) - 0.35 * avg_rank
                    else:
                        # Cannot beat foe: avoid throwing points!
                        sc = -3.0 * act_points - 0.5 * avg_rank
                else:
                    # Leading in Tractor: prefer multi-card pairs/tractors & high safe cards, avoid donating points
                    sc = 3.5 * a.total_cards - 0.8 * act_points + 0.15 * avg_rank
            else:
                # Climbing / shedding (Guandan, Gouji, Baohuang, generic)
                sc = 2.6 * a.total_cards - 0.45 * avg_rank - 4.0 * wild_used

                # Bonus for multi-card combos (straights, full houses, tubes, plates, multi-tuples)
                if a.macro_bucket in (4, 5, 6, 7, 8, 9, 10):
                    sc += 4.5
                elif a.macro_bucket in (2, 3):
                    sc += 1.5

                # Save level cards / jokers / bombs for control
                if level_rank > 0 and not is_bomb:
                    level_used = sum(cnt for rnk, _, _, cnt in a.cards_info if rnk == level_rank)
                    sc -= 2.2 * level_used
                jokers_used = sum(cnt for rnk, _, _, cnt in a.cards_info if rnk >= 16)
                sc -= 2.5 * jokers_used

                if is_bomb:
                    if not dec.active_occupied:
                        sc -= 20.0 if dec.self_hand_total > a.total_cards + 4 else 2.0
                    elif ally_owns:
                        sc -= 32.0
                    elif min_foe <= 6:
                        sc += 8.0 - 2.0 * a.declared_tier
                    else:
                        sc -= 14.0 + 2.0 * a.declared_tier
                elif ally_owns:
                    sc -= 8.0
                elif foe_owns and min_foe <= 6:
                    sc += 6.0

                # Prefer not breaking existing natural bombs or triplets unnecessarily
                for ctok, cnt in a.card_pairs:
                    have = dec.self_hand.get(ctok, 0)
                    if have >= 4 and cnt < have and not is_bomb:
                        sc -= 5.0

            if sc > best_sc:
                best_sc = sc
                best_idx = a.action_idx

        return best_idx
