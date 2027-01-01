"""Procedural multi-paradigm Raw IR JSON rule generators for `unigame-vm`.

Synthesizes zero-prior, strictly zero-sum, particle-conserved card/tile game programs across
four orthogonal game-theoretic paradigm families with ZERO hardcoded game names or single-game
branching:
  - Family A (`shedding`):         `VpuSubsetCompare` climbing / shedding races (2..6 seats, 24..120 cards)
  - Family B (`trick_taking`):     `VpuGroupTrickPlay` suit-follow & trump point-trick games (2..6 seats, 32..108 cards)
  - Family C (`partition_draw`):   `VpuPartitionTurn` (+ optional `VpuPartitionClaim`) draw-discard partition games (2..4 seats, 36..136 cards)
  - Family D (`betting_showdown`): Shared-pot `Money` + multi-street betting (`IntRange` / `PlayerSelect` draw-exchange) + showdown (2..6 seats)
"""

from __future__ import annotations

import hashlib
import random
from typing import Any, Optional

SPLIT_TRAIN = "train"
SPLIT_EVAL_HOLDOUT = "eval_holdout"
VALID_SPLITS: tuple[str, ...] = (SPLIT_TRAIN, SPLIT_EVAL_HOLDOUT)

FAMILY_SHEDDING = "shedding"
FAMILY_TRICK_TAKING = "trick_taking"
FAMILY_PARTITION_DRAW = "partition_draw"
FAMILY_BETTING_SHOWDOWN = "betting_showdown"
FAMILIES: tuple[str, ...] = (
    FAMILY_SHEDDING,
    FAMILY_TRICK_TAKING,
    FAMILY_PARTITION_DRAW,
    FAMILY_BETTING_SHOWDOWN,
)

# Domain-separated salts guaranteeing strict cryptographic disjointness between splits.
_SPLIT_SALTS: dict[str, str] = {
    SPLIT_TRAIN: "unigameai.fuzzer.v1::TRAIN_NAMESPACE::7f3c9b1d",
    SPLIT_EVAL_HOLDOUT: "unigameai.fuzzer.v1::EVAL_HOLDOUT_NAMESPACE::e4a1206f",
}


def derive_seed(split: str, base_seed: int, index: int = 0) -> int:
    """Deterministically derives a 64-bit RNG seed isolated per `(split, base_seed, index)`."""
    if split not in _SPLIT_SALTS:
        raise ValueError(f"Unknown split '{split}'; expected one of {VALID_SPLITS}")
    msg = f"{_SPLIT_SALTS[split]}::{int(base_seed)}::{int(index)}".encode("utf-8")
    digest = hashlib.sha256(msg).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def _op_const(v: int) -> dict[str, Any]:
    return {"Const": int(v)}


def _op_global(reg: int) -> dict[str, Any]:
    return {"GlobalVar": int(reg)}


def _op_seat(seat: Any, reg: int) -> dict[str, Any]:
    return {"SeatVar": {"seat": seat, "reg": int(reg)}}


def _dest_global(reg: int) -> dict[str, Any]:
    return {"GlobalVar": int(reg)}


def _dest_seat(target: Any, reg: int) -> dict[str, Any]:
    return {"SeatVar": {"target": target, "reg": int(reg)}}


def _box_global(slot: int) -> dict[str, Any]:
    return {"Global": int(slot)}


def _box_seat(slot: int, seat: Any) -> dict[str, Any]:
    return {"SeatSlot": {"slot": int(slot), "seat": seat}}


def _keeper(bid: str, op: Any, next_block: str) -> dict[str, Any]:
    return {"id": bid, "kind": {"KeeperOp": {"op": op, "next_block": next_block}}}


def _guard(
    bid: str,
    cond: Any,
    then_block: str,
    else_block: str,
    *,
    set_pivot_on_true: Any = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "cond": cond,
        "then_block": then_block,
        "else_block": else_block,
    }
    if set_pivot_on_true is not None:
        body["set_pivot_on_true"] = set_pivot_on_true
    return {"id": bid, "kind": {"GuardJump": body}}


def _cmp(op: str, lhs: Any, rhs: Any) -> dict[str, Any]:
    return {"CmpVars": {"op": op, "lhs": lhs, "rhs": rhs}}


def _alu(dst: Any, op: str, lhs: Any, rhs: Any, vis: str = "PublicAll") -> dict[str, Any]:
    return {"AluCompute": {"dst": dst, "op": op, "lhs": lhs, "rhs": rhs, "vis": vis}}


def _set_gvar(reg: int, val: int, *, add: bool = False, vis: str = "PublicAll") -> dict[str, Any]:
    return {"SetGlobalVar": {"reg": int(reg), "val": int(val), "add": bool(add), "vis": vis}}


def _set_svar(
    target: Any, reg: int, val: int, *, add: bool = False, vis: str = "PublicAll"
) -> dict[str, Any]:
    return {
        "SetSeatVar": {
            "target": target,
            "reg": int(reg),
            "val": int(val),
            "add": bool(add),
            "vis": vis,
        }
    }


def _build_auction_blocks(
    prefix: str,
    *,
    max_level: int,
    expose_aux0: bool,
    preserve_teams: bool,
    redeal_max: int,
    next_block: str,
) -> list[dict[str, Any]]:
    """Compact 1vRest or team-preserving opening auction transferring Global(2) (`aux0`) to pivot."""
    options = [
        {"param": lvl, "tier_tag": 0, "min_money": 0, "min_var_gt": _op_global(12)}
        for lvl in range(1, max_level + 1)
    ]
    out: list[dict[str, Any]] = [
        _keeper(prefix, _set_gvar(12, 0), f"{prefix}_iw"),
        _keeper(f"{prefix}_iw", _set_gvar(13, -1), f"{prefix}_it"),
        _keeper(f"{prefix}_it", _set_gvar(14, 0), f"{prefix}_ask"),
        {
            "id": f"{prefix}_ask",
            "kind": {
                "PlayerYield": {
                    "schedule": {"Single": "CurrentActor"},
                    "domain": {
                        "DiscreteOptions": {
                            "options": options,
                            "allow_pass": True,
                            "instant_max_if_card_count": None,
                            "out_var": _dest_global(15),
                            "out_tier_var": None,
                        }
                    },
                    "next_block": f"{prefix}_cb",
                }
            },
        },
        _guard(
            f"{prefix}_cb",
            _cmp("Gt", _op_global(15), _op_const(0)),
            f"{prefix}_sc",
            f"{prefix}_st",
        ),
        _keeper(
            f"{prefix}_sc",
            {"ScaleMoney": {"target_seat": None, "factor": _op_global(15), "is_floor": True}},
            f"{prefix}_rw",
        ),
        _keeper(
            f"{prefix}_rw",
            _alu(_dest_global(13), "Add", {"SeatIndex": "CurrentActor"}, _op_const(0)),
            f"{prefix}_rh",
        ),
        _keeper(
            f"{prefix}_rh",
            _alu(_dest_global(12), "Add", _op_global(15), _op_const(0)),
            f"{prefix}_st",
        ),
        _keeper(
            f"{prefix}_st",
            {"SetCurrentSeat": {"seat": "CurrentActor", "step_offset": 1}},
            f"{prefix}_nt",
        ),
        _keeper(f"{prefix}_nt", _set_gvar(14, 1, add=True), f"{prefix}_cm"),
        _guard(
            f"{prefix}_cm",
            _cmp("Ge", _op_global(12), _op_const(max_level)),
            f"{prefix}_fin",
            f"{prefix}_ct",
        ),
        _guard(
            f"{prefix}_ct",
            _cmp("Lt", _op_global(14), "NumSeats"),
            f"{prefix}_ask",
            f"{prefix}_fin",
        ),
        _guard(
            f"{prefix}_fin",
            _cmp("Ge", _op_global(13), _op_const(0)),
            f"{prefix}_sp",
            f"{prefix}_crd" if redeal_max > 0 else f"{prefix}_fb",
        ),
    ]
    if redeal_max > 0:
        out.extend(
            [
                _guard(
                    f"{prefix}_crd",
                    _cmp("Lt", "RedealCount", _op_const(redeal_max)),
                    f"{prefix}_rd",
                    f"{prefix}_fb",
                ),
                {
                    "id": f"{prefix}_rd",
                    "kind": {"RandomOp": {"op": "RedealEpisode", "next_block": prefix}},
                },
            ]
        )

    after_assign = f"{prefix}_ex" if expose_aux0 else f"{prefix}_mv"
    out.append(
        _keeper(
            f"{prefix}_fb",
            _alu(_dest_global(13), "Add", {"SeatIndex": "CurrentActor"}, _op_const(0)),
            f"{prefix}_sp",
        )
    )
    if preserve_teams:
        out.extend(
            [
                _keeper(
                    f"{prefix}_sp",
                    _alu(_dest_global(14), "Mod", _op_global(13), _op_const(2)),
                    f"{prefix}_sp2",
                ),
                _keeper(
                    f"{prefix}_sp2",
                    {
                        "SetPartitionByVar": {
                            "seat_var": _op_global(13),
                            "group": _op_global(14),
                            "vis": "PublicAll",
                            "set_pivot": True,
                        }
                    },
                    after_assign,
                ),
            ]
        )
    else:
        out.extend(
            [
                _keeper(
                    f"{prefix}_sp",
                    {
                        "SetPartitionByVar": {
                            "seat_var": _op_global(13),
                            "group": _op_const(0),
                            "vis": "PublicAll",
                            "set_pivot": True,
                        }
                    },
                    f"{prefix}_sr",
                ),
                _keeper(
                    f"{prefix}_sr",
                    {
                        "SetPartition": {
                            "target": {"OtherThan": "PivotSeat"},
                            "group": _op_const(1),
                            "vis": "PublicAll",
                            "set_pivot": False,
                        }
                    },
                    after_assign,
                ),
            ]
        )
    if expose_aux0:
        out.append(
            _keeper(
                f"{prefix}_ex",
                {"ExposeBox": {"target_box": _box_global(2), "vis": "PublicAll"}},
                f"{prefix}_mv",
            )
        )
    out.append(
        _keeper(
            f"{prefix}_mv",
            {
                "MoveBox": {
                    "from_box": _box_global(2),
                    "to_box": _box_seat(0, "PivotSeat"),
                    "from_site": "Any",
                    "to_site": "Any",
                    "displace_to_box": None,
                    "ring_offset": None,
                    "max_items": None,
                    "vis": "PublicAll" if expose_aux0 else "OwnerOnly",
                    "set_group_reg_from_last": None,
                    "set_pivot_to": "PivotSeat",
                }
            },
            next_block,
        )
    )
    return out


# =============================================================================
# Family A: Shedding / Climbing Race (`VpuSubsetCompare`)
# =============================================================================


def generate_shedding_spec(rng: random.Random) -> dict[str, Any]:
    """Synthesizes a parameterized `VpuSubsetCompare` shedding-race game (`2..6` seats, `24..120` cards)."""
    num_seats = rng.randint(2, 6)
    partition_choices = ["Independent"]
    if num_seats in (4, 6):
        partition_choices.append("AlternatingPairs")
    if num_seats >= 3:
        partition_choices.append("DynamicPivotVsRest")
    partition_mode = rng.choice(partition_choices)

    suited = rng.random() < 0.45
    if suited:
        num_suits = rng.choice([2, 3, 4])
        decks = rng.choice([1, 2])
        min_ranks = max(6, (24 + num_suits * decks - 1) // (num_suits * decks))
        max_ranks = min(14, 114 // (num_suits * decks))
        if min_ranks > max_ranks:
            decks = 1
            num_suits = 4
            min_ranks, max_ranks = 6, 13
        num_ranks = rng.randint(min_ranks, max_ranks)
        copies_per_rank = num_suits * decks
        joker_count = rng.choice([0, 0, decks]) if (num_suits * num_ranks * decks + 2 * decks <= 120) else 0
    else:
        copies_per_rank = rng.choice([3, 4, 5, 6])
        min_ranks = max(6, (24 + copies_per_rank - 1) // copies_per_rank)
        max_ranks = min(15, 116 // copies_per_rank)
        num_ranks = rng.randint(min_ranks, max_ranks)
        num_suits = 1
        decks = copies_per_rank
        joker_count = rng.choice([0, 1, 2]) if (num_ranks * copies_per_rank + 2 * 2 <= 120) else 0

    collect_score = rng.random() < 0.30
    cards: list[dict[str, Any]] = []
    cid = 0
    if suited:
        for s in range(num_suits):
            for r in range(num_ranks):
                sc = 10 if (collect_score and r in (num_ranks - 1, num_ranks - 4)) else (
                    5 if (collect_score and r == num_ranks // 2) else 0
                )
                cards.append(
                    {
                        "id": cid,
                        "label": f"G{s}R{r + 1}",
                        "group": s,
                        "rank": r + 1,
                        "coords": [r + 1, -1],
                        "score": sc,
                        "attrs": [r + 1, s, sc, 0],
                        "count": decks,
                        "back_group": 0,
                    }
                )
                cid += 1
    else:
        for r in range(num_ranks):
            sc = 10 if (collect_score and (r % 4 == 3)) else (
                5 if (collect_score and (r % 4 == 1)) else 0
            )
            cards.append(
                {
                    "id": cid,
                    "label": f"R{r + 1}",
                    "group": 0,
                    "rank": r + 1,
                    "coords": [r + 1, -1],
                    "score": sc,
                    "attrs": [r + 1, 0, sc, 0],
                    "count": copies_per_rank,
                    "back_group": 0,
                }
            )
            cid += 1

    joker_ids: list[int] = []
    if joker_count > 0:
        for j in range(2):
            cards.append(
                {
                    "id": cid,
                    "label": f"J{j}",
                    "group": -1,
                    "rank": num_ranks + 2 + j,
                    "coords": [-1, -1],
                    "score": 0,
                    "attrs": [num_ranks + 2 + j, -1, 0, 1],
                    "count": joker_count,
                    "back_group": 0,
                }
            )
            joker_ids.append(cid)
            cid += 1

    total_cards = sum(int(c["count"]) for c in cards)
    # Allocate aux0 / aux1 blind waste piles (0..22% and 0..14%) while keeping deal_per_seat >= 4
    min_hand = 4
    max_hand_cap = min(20, total_cards // num_seats)
    if max_hand_cap < min_hand:
        # Fallback safety (cannot happen for 24..120 cards and 2..6 seats)
        min_hand = max(2, max_hand_cap)

    spare = total_cards - min_hand * num_seats
    aux0_cards = 0
    aux1_cards = 0
    if partition_mode == "DynamicPivotVsRest" and spare >= 2:
        aux0_cards = rng.randint(2, min(6, max(2, int(total_cards * 0.12)), spare))
        spare -= aux0_cards
    elif spare > 0 and rng.random() < 0.55:
        aux0_cards = rng.randint(1, min(max(1, int(total_cards * 0.18)), spare))
        spare -= aux0_cards
    if spare > 0 and rng.random() < 0.40:
        aux1_cards = rng.randint(1, min(max(1, int(total_cards * 0.12)), spare))
        spare -= aux1_cards

    avail_for_deal = total_cards - aux0_cards - aux1_cards
    max_deal = min(20, avail_for_deal // num_seats)
    min_deal = min(max_deal, max(min_hand, max_deal - 4))
    deal_per_seat = rng.randint(min_deal, max_deal)

    # Wildcard & RankRemap (keep moderate to avoid action explosion)
    init_regs: list[list[int]] = []
    wild_selector: Any = "None"
    rank_remap: Any = "None"
    enable_wild = rng.random() < 0.28 and num_ranks >= 7 and deal_per_seat <= 14
    if enable_wild:
        wild_rank = rng.randint(2, num_ranks - 1)
        init_regs.append([0, wild_rank])
        if suited:
            wild_group = rng.randint(0, num_suits - 1)
            wild_selector = {"MatchGroupAndRankReg": {"group": wild_group, "reg": 0}}
        else:
            wild_selector = {"FixedIds": [wild_rank - 1]}
        if rng.random() < 0.50:
            rank_remap = {"MatchRankReg": {"reg": 0, "mapped_rank": num_ranks + 1}}
    elif rng.random() < 0.20:
        lvl_rank = rng.randint(2, num_ranks)
        init_regs.append([0, lvl_rank])
        rank_remap = {"MatchRankReg": {"reg": 0, "mapped_rank": num_ranks + 1}}

    max_any_rank = num_ranks + 4
    chain_max_rank = num_ranks - (1 if num_ranks >= 8 and rng.random() < 0.5 else 0)
    use_coords = suited and (rng.random() < 0.6)

    # Build randomized subset_patterns (always starts with Single)
    patterns: list[dict[str, Any]] = []
    pid = 0

    def add_pat(name: str, bucket: int, tier: int, kind: dict[str, Any]) -> None:
        nonlocal pid
        patterns.append(
            {"id": pid, "name": name, "macro_bucket": bucket, "tier": tier, "kind": kind}
        )
        pid += 1

    add_pat(
        "Single",
        1,
        0,
        {
            "AdjacencyChain": {
                "len_min": 1,
                "len_max": 1,
                "tuple_size": 1,
                "step_delta": 0,
                "use_coords": False,
                "max_rank": max_any_rank,
                "same_group": False,
                "allow_wild": False,
                "pure_only": True,
                "attach": "None",
            }
        },
    )
    if copies_per_rank >= 2 and rng.random() < 0.92:
        add_pat(
            "Pair",
            2,
            0,
            {
                "AdjacencyChain": {
                    "len_min": 1,
                    "len_max": 1,
                    "tuple_size": 2,
                    "step_delta": 0,
                    "use_coords": False,
                    "max_rank": num_ranks + 1,
                    "same_group": False,
                    "allow_wild": enable_wild,
                    "pure_only": False,
                    "attach": "None",
                }
            },
        )
    if copies_per_rank >= 3 and rng.random() < 0.78:
        add_pat(
            "Triplet",
            3,
            0,
            {
                "AdjacencyChain": {
                    "len_min": 1,
                    "len_max": 1,
                    "tuple_size": 3,
                    "step_delta": 0,
                    "use_coords": False,
                    "max_rank": num_ranks + 1,
                    "same_group": False,
                    "allow_wild": enable_wild,
                    "pure_only": False,
                    "attach": "None",
                }
            },
        )
        if rng.random() < 0.55 and deal_per_seat <= 16:
            att = rng.choice(["SinglePerStep", "PairPerStep"])
            add_pat(
                f"Triplet+{att}",
                4 if att == "SinglePerStep" else 5,
                0,
                {
                    "AdjacencyChain": {
                        "len_min": 1,
                        "len_max": 1,
                        "tuple_size": 3,
                        "step_delta": 0,
                        "use_coords": False,
                        "max_rank": num_ranks + 1,
                        "same_group": False,
                        "allow_wild": False,
                        "pure_only": True,
                        "attach": att,
                    }
                },
            )
    if chain_max_rank >= 5 and rng.random() < 0.75:
        s_min = rng.choice([3, 4, 5])
        s_max = min(chain_max_rank, s_min + rng.randint(1, 4))
        add_pat(
            "Straight",
            6,
            0,
            {
                "AdjacencyChain": {
                    "len_min": s_min,
                    "len_max": s_max,
                    "tuple_size": 1,
                    "step_delta": 1,
                    "use_coords": use_coords,
                    "max_rank": chain_max_rank,
                    "same_group": False,
                    "allow_wild": enable_wild and (s_max <= 6),
                    "pure_only": not (enable_wild and (s_max <= 6)),
                    "attach": "None",
                }
            },
        )
    if copies_per_rank >= 2 and chain_max_rank >= 4 and rng.random() < 0.65:
        p_min = rng.choice([2, 3])
        p_max = min(chain_max_rank, p_min + rng.randint(1, 3))
        add_pat(
            "PairChain",
            7,
            0,
            {
                "AdjacencyChain": {
                    "len_min": p_min,
                    "len_max": p_max,
                    "tuple_size": 2,
                    "step_delta": 1,
                    "use_coords": use_coords,
                    "max_rank": chain_max_rank,
                    "same_group": False,
                    "allow_wild": False,
                    "pure_only": True,
                    "attach": "None",
                }
            },
        )
    if copies_per_rank >= 3 and chain_max_rank >= 4 and rng.random() < 0.45:
        add_pat(
            "Airplane",
            8,
            0,
            {
                "AdjacencyChain": {
                    "len_min": 2,
                    "len_max": min(3, chain_max_rank),
                    "tuple_size": 3,
                    "step_delta": 1,
                    "use_coords": use_coords,
                    "max_rank": chain_max_rank,
                    "same_group": False,
                    "allow_wild": False,
                    "pure_only": True,
                    "attach": "None",
                }
            },
        )
    # Bomb pattern
    has_bomb = False
    if copies_per_rank >= 3 and rng.random() < 0.80:
        b_min = 4 if copies_per_rank >= 4 and rng.random() < 0.7 else 3
        b_max = min(copies_per_rank, b_min + rng.randint(0, 2))
        add_pat(
            "Bomb",
            14,
            1,
            {
                "UniformTupleScale": {
                    "min_len": b_min,
                    "max_len": b_max,
                    "max_rank": num_ranks + 1,
                    "tier_base": 1,
                    "tier_step": 1,
                    "allow_wild": enable_wild,
                    "wild_tier_offset": 0,
                }
            },
        )
        has_bomb = True
    if suited and chain_max_rank >= 5 and rng.random() < 0.35:
        sf_len = rng.choice([4, 5])
        add_pat(
            "StraightFlushBomb",
            13,
            2,
            {
                "AdjacencyChain": {
                    "len_min": sf_len,
                    "len_max": sf_len,
                    "tuple_size": 1,
                    "step_delta": 1,
                    "use_coords": True,
                    "max_rank": chain_max_rank,
                    "same_group": True,
                    "allow_wild": False,
                    "pure_only": True,
                    "attach": "None",
                }
            },
        )
        has_bomb = True
    if len(joker_ids) == 2 and joker_count >= 1 and rng.random() < 0.65:
        add_pat(
            "TopPairBomb",
            15,
            3,
            {"ExactMultiset": {"required": [[joker_ids[0], 1], [joker_ids[1], 1]]}},
        )
        has_bomb = True

    ante = rng.choice([10, 20, 50, 100])
    allow_negative = rng.random() < 0.50
    ante_to_pot = True
    init_bal = 0 if allow_negative else ante * rng.choice([80, 150, 250])
    cap_own = (not allow_negative) and (rng.random() < 0.45)
    max_payout = None if rng.random() < 0.50 else ante * rng.choice([40, 80, 160])

    # Blocks: optional auction (for DynamicPivotVsRest with aux0) -> climbing loop -> SettleBilateral -> HALT
    blocks: list[dict[str, Any]] = []
    use_auction = partition_mode == "DynamicPivotVsRest" and aux0_cards > 0 and (rng.random() < 0.70)
    if use_auction:
        blocks.extend(
            _build_auction_blocks(
                "auc",
                max_level=rng.choice([2, 3]),
                expose_aux0=rng.random() < 0.75,
                preserve_teams=False,
                redeal_max=2,
                next_block="play_init",
            )
        )
    elif partition_mode == "DynamicPivotVsRest":
        role_groups = [0] + [1] * (num_seats - 1)
        blocks.append(
            {
                "id": "assign_pivot",
                "kind": {
                    "RandomOp": {
                        "op": {
                            "PermutePartitions": {
                                "role_groups": role_groups,
                                "pivot_public": True,
                            }
                        },
                        "next_block": "play_init",
                    }
                },
            }
        )

    scale_on_bomb = has_bomb and (rng.random() < 0.65)
    finish_all_group = partition_mode == "AlternatingPairs" and (rng.random() < 0.45)
    blocks.extend(
        [
            _keeper(
                "play_init",
                {"ResetSubsetRound": {"set_actor_to_pivot": partition_mode == "DynamicPivotVsRest"}},
                "play_yield",
            ),
            {
                "id": "play_yield",
                "kind": {
                    "PlayerYield": {
                        "schedule": {"Single": "CurrentActor"},
                        "domain": {
                            "VpuSubsetCompare": {
                                "allow_pass": True,
                                "collect_staging_score": collect_score,
                            }
                        },
                        "next_block": "play_brop",
                    }
                },
            },
            _guard(
                "play_brop",
                _cmp("Eq", "LastActionOpCode", _op_const(0)),
                "play_pass",
                "play_chkt" if scale_on_bomb else "play_route",
            ),
            _keeper(
                "play_pass",
                {
                    "AdvanceSubsetPass": {
                        "collect_staging_score": collect_score,
                        "ring_probe_offset": None,
                    }
                },
                "play_yield",
            ),
        ]
    )
    if scale_on_bomb:
        blocks.extend(
            [
                _guard(
                    "play_chkt",
                    _cmp("Ge", "LastActionTier", _op_const(1)),
                    "play_tscale",
                    "play_route",
                ),
                _keeper(
                    "play_tscale",
                    {"ScaleMoney": {"target_seat": None, "factor": _op_const(2), "is_floor": False}},
                    "play_route",
                ),
            ]
        )
    blocks.extend(
        [
            _keeper(
                "play_route",
                {
                    "RouteAfterSubsetEmit": {
                        "non_pivot_threshold_reg": None,
                        "ring_probe_offset": None,
                        "collect_staging_score": collect_score,
                    }
                },
                "play_done",
            ),
            _guard(
                "play_done",
                _cmp("Ne", {"PartitionGroupFinished": "CurrentActor"}, _op_const(0))
                if finish_all_group
                else _cmp("Ge", "FinishCount", _op_const(1)),
                "settle_entry",
                "play_yield",
            ),
        ]
    )

    # Zero-sum settlement
    unit_stake = ante if ante > 0 else 10
    blocks.extend(
        [
            _keeper(
                "settle_entry",
                _alu(_dest_global(14), "Add", {"SeatAtFinishOrder": 0}, _op_const(0)),
                "settle_wg",
            ),
            _keeper(
                "settle_wg",
                _alu(
                    _dest_global(15),
                    "Add",
                    {"PartitionGroupOf": {"FromGlobalVar": 14}},
                    _op_const(0),
                ),
                "settle_w0",
            ),
            _keeper(
                "settle_w0",
                _alu(
                    _dest_seat("AllSeats", 7),
                    "CmpEq",
                    {"PartitionGroupOf": "IterSeat"},
                    _op_global(15),
                ),
                "settle_w1",
            ),
            _keeper(
                "settle_w1",
                _alu(
                    _dest_seat("AllSeats", 7),
                    "Mul",
                    _op_seat("IterSeat", 7),
                    _op_const(2),
                ),
                "settle_w2",
            ),
            _keeper(
                "settle_w2",
                _alu(
                    _dest_seat("AllSeats", 7),
                    "Sub",
                    _op_seat("IterSeat", 7),
                    _op_const(1),
                ),
                "settle_sb",
            ),
            _keeper(
                "settle_sb",
                {
                    "SettleBilateral": {
                        "weight_seat_reg": 7,
                        "unit_stake": _op_const(unit_stake),
                        "scale_by_global_mult": True,
                        "pair_equal_sides": partition_mode == "AlternatingPairs",
                        "award_pot_to_positive": True,
                    }
                },
                "settle_term",
            ),
            _keeper(
                "settle_term",
                {"SetTerminal": {"winning_group_var": _op_global(15)}},
                "HALT",
            ),
        ]
    )

    return {
        "title": f"SynthShed_{num_seats}P_{total_cards}C_{partition_mode}",
        "num_seats": num_seats,
        "max_steps_guard": min(450, max(160, deal_per_seat * num_seats * 6)),
        "cards": cards,
        "partition_mode": partition_mode,
        "money": {
            "initial_balance": init_bal,
            "ante": ante,
            "ante_to_pot": ante_to_pot,
            "allow_negative": allow_negative,
            "cap_win_by_own_money": cap_own,
            "max_payout": max_payout,
            "mult_cap": rng.choice([32, 64, 128]),
        },
        "wild_selector": wild_selector,
        "rank_remap": rank_remap,
        "group_remap": "None",
        "subset_patterns": patterns,
        "partition_patterns": [],
        "setup": {
            "shuffle_cluster_kappa": 0,
            "deal_per_seat": deal_per_seat,
            "aux0_cards": aux0_cards,
            "aux1_cards": aux1_cards,
            "source_tail_reserve": 0,
            "boxes": [],
            "init_regs": init_regs,
            "init_seat_vars": [],
            "carry_global_vars": [],
            "carry_seat_vars": [],
            "marker_wild": "None",
            "initial_actor": "Random",
            "prior_order": [],
        },
        "blocks": blocks,
    }


# =============================================================================
# Family B: Trick-Taking & Point-Capture (`VpuGroupTrickPlay`)
# =============================================================================


def generate_trick_taking_spec(rng: random.Random) -> dict[str, Any]:
    """Synthesizes a parameterized `VpuGroupTrickPlay` game (`2..6` seats, `32..108` cards)."""
    num_seats = rng.randint(2, 6)
    partition_mode = (
        rng.choice(["AlternatingPairs", "Independent"])
        if num_seats in (4, 6)
        else "Independent"
    )

    # Choose deck size strictly inside 32..108
    decks = rng.choice([1, 2])
    num_suits = rng.choice([3, 4])
    if decks == 2:
        min_r = max(5, (32 + num_suits * 2 - 1) // (num_suits * 2))
        max_r = min(13, 104 // (num_suits * 2))
    else:
        min_r = max(8, (32 + num_suits - 1) // num_suits)
        max_r = min(16, 104 // num_suits)
    num_ranks = rng.randint(min_r, max_r)
    use_trump_remap = rng.random() < 0.60
    add_jokers = use_trump_remap and (num_suits * num_ranks * decks + 2 * decks <= 108) and (rng.random() < 0.50)

    # Point-card schedule (ensure total deck points > 0)
    score_mode = rng.choice(["510K", "top3", "evens"])
    cards: list[dict[str, Any]] = []
    cid = 0
    for s in range(num_suits):
        for r in range(num_ranks):
            if score_mode == "510K":
                sc = 5 if r == (num_ranks // 3) else (
                    10 if r in (num_ranks - 1, max(0, num_ranks - 4)) else 0
                )
            elif score_mode == "top3":
                sc = 10 if r == num_ranks - 1 else (5 if r in (num_ranks - 2, num_ranks - 3) else 0)
            else:
                sc = 5 if (r % 2 == 1) else 0
            cards.append(
                {
                    "id": cid,
                    "label": f"S{s}R{r + 2}",
                    "group": s,
                    "rank": r + 2,
                    "coords": [r + 2, -1],
                    "score": sc,
                    "attrs": [r + 2, s, sc, 0],
                    "count": decks,
                    "back_group": 0,
                }
            )
            cid += 1

    trump_group = num_suits
    if add_jokers:
        for j in range(2):
            cards.append(
                {
                    "id": cid,
                    "label": f"TJ{j}",
                    "group": trump_group,
                    "rank": 80 + j,
                    "coords": [-1, -1],
                    "score": 0,
                    "attrs": [80 + j, trump_group, 0, 1],
                    "count": decks,
                    "back_group": 0,
                }
            )
            cid += 1

    total_cards = sum(int(c["count"]) for c in cards)
    total_points = sum(int(c["count"]) * int(c["score"]) for c in cards)

    # Bottom kitty (`aux0_cards`) for bury/exchange or blind discard
    use_kitty = (total_cards >= num_seats * 6 + 4) and (rng.random() < 0.55)
    aux0_cards = 0
    if use_kitty:
        max_k = min(8, total_cards - num_seats * 5)
        aux0_cards = rng.randint(2, max(2, max_k))
    deal_per_seat = min(25, (total_cards - aux0_cards) // num_seats)
    # Keep hands evenly divisible across seats (exact trick rounds)
    if deal_per_seat < 4:
        aux0_cards = 0
        deal_per_seat = total_cards // num_seats

    # GroupRemap (trump suit & optional level rank)
    init_regs: list[list[int]] = []
    group_remap: Any = "None"
    dominant_group = -1
    if use_trump_remap:
        level_rank = rng.randint(2, num_ranks + 1)
        init_regs.append([0, level_rank])
        init_regs.append([1, rng.randint(0, num_suits - 1)])
        group_remap = {
            "MergeToTarget": {
                "target_group": trump_group,
                "match_group_reg": 1,
                "match_rank_reg": 0 if rng.random() < 0.70 else None,
                "fixed_ranks": [],
                "group_rank_boost": 20,
                "fixed_rank_base": 40,
                "level_rank_base": 60,
            }
        }
        dominant_group = trump_group
    elif rng.random() < 0.45:
        dominant_group = rng.randint(0, num_suits - 1)

    ante = rng.choice([0, 10, 20, 50])
    unit_stake = ante if ante > 0 else rng.choice([10, 20, 50])
    allow_negative = rng.random() < 0.65
    init_bal = 0 if allow_negative else unit_stake * rng.choice([50, 100, 200])

    blocks: list[dict[str, Any]] = []
    # Optional opening auction + aux0 bury (when aux0_cards > 0)
    if aux0_cards > 0:
        blocks.extend(
            _build_auction_blocks(
                "decl",
                max_level=rng.choice([2, 3, 4]),
                expose_aux0=False,
                preserve_teams=partition_mode == "AlternatingPairs",
                redeal_max=1,
                next_block="bury_pick",
            )
        )
        # Note: auc already moved Global(2) into PivotSeat hand; now pivot buries `aux0_cards` back into Global(2)
        blocks.extend(
            [
                {
                    "id": "bury_pick",
                    "kind": {
                        "PlayerSelect": {
                            "mode": {"Single": "PivotSeat"},
                            "from_box": _box_seat(0, "PivotSeat"),
                            "to_box": _box_global(2),
                            "selector": {
                                "min_count": {"Fixed": 1},
                                "max_count": {"Fixed": 1},
                                "same_group": False,
                                "groups_mask": 0xFFFF,
                                "min_base_rank": -32000,
                                "max_base_rank": 32000,
                                "extremum": "Any",
                                "forbid_seat_mask_var": None,
                            },
                            "vis": "OwnerOnly",
                            "set_group_reg_from_last": 1 if use_trump_remap else None,
                            "set_pivot_to": None,
                            "record_to_seat_mask_var": None,
                            "next_block": "bury_chk",
                        }
                    },
                },
                _guard(
                    "bury_chk",
                    _cmp("Lt", {"BoxCount": _box_global(2)}, _op_const(aux0_cards)),
                    "bury_pick",
                    "trick_init",
                ),
            ]
        )
    elif use_trump_remap:
        # Randomize trump suit per episode via RollVar
        blocks.append(
            {
                "id": "roll_trump",
                "kind": {
                    "RandomOp": {
                        "op": {
                            "RollVar": {
                                "seat": None,
                                "reg": 1,
                                "min_val": 0,
                                "max_val": num_suits - 1,
                                "vis": "PublicAll",
                            }
                        },
                        "next_block": "trick_init",
                    }
                },
            }
        )

    # Core trick-follow loop
    blocks.extend(
        [
            _keeper(
                "trick_init",
                {"ResetTrickRound": {"set_leader_to_pivot": aux0_cards > 0}},
                "trick_rem",
            ),
            _guard(
                "trick_rem",
                _cmp("Gt", {"BoxCount": _box_seat(0, "CurrentActor")}, _op_const(0)),
                "trick_play",
                "trick_end",
            ),
            {
                "id": "trick_play",
                "kind": {
                    "PlayerYield": {
                        "schedule": {"Single": "CurrentActor"},
                        "domain": {"VpuGroupTrickPlay": {"dominant_group": dominant_group}},
                        "next_block": "trick_chkt",
                    }
                },
            },
            _guard(
                "trick_chkt",
                _cmp("Ge", "TrickPlaysTaken", "NumSeats"),
                "trick_comp",
                "trick_step",
            ),
            _keeper(
                "trick_step",
                {"SetCurrentSeat": {"seat": "CurrentActor", "step_offset": 1}},
                "trick_play",
            ),
            _keeper("trick_comp", "CompleteTrickRound", "trick_rem"),
        ]
    )

    # Settlement: AlternatingPairs (team score threshold + optional bottom bonus) vs Independent (top capturer wins)
    if partition_mode == "AlternatingPairs":
        target_score = max(10, int(total_points * rng.uniform(0.35, 0.55)))
        score_step = max(10, total_points // 5)
        m_single = rng.choice([1, 2])
        m_pair = rng.choice([2, 4])
        blocks.extend(
            [
                _keeper(
                    "trick_end",
                    {"ExposeBox": {"target_box": _box_global(2), "vis": "PublicAll"}},
                    "te_tw",
                ),
                _keeper(
                    "te_tw",
                    _alu(_dest_global(14), "Add", "TrickWinnerSeat", _op_const(0)),
                    "te_z12",
                ),
                _keeper("te_z12", _set_gvar(12, 0), "te_ckb"),
                _guard(
                    "te_ckb",
                    _cmp(
                        "Ne",
                        {"PartitionGroupOf": {"FromGlobalVar": 14}},
                        {"PartitionGroupOf": "PivotSeat"},
                    ),
                    "te_ckt",
                    "te_np0",
                ),
                _guard(
                    "te_ckt",
                    _cmp("Ge", "TrickTupleSize", _op_const(2)),
                    "te_kbp",
                    "te_kbs",
                ),
                _keeper("te_kbp", _set_gvar(12, m_pair), "te_kbm"),
                _keeper("te_kbs", _set_gvar(12, m_single), "te_kbm"),
                _keeper(
                    "te_kbm",
                    _alu(
                        _dest_global(12),
                        "Mul",
                        _op_global(12),
                        {"BoxScoreSum": _box_global(2)},
                    ),
                    "te_np0",
                ),
                _keeper(
                    "te_np0",
                    _alu(
                        _dest_seat("AllSeats", 7),
                        "CmpEq",
                        {"PartitionGroupOf": "IterSeat"},
                        {"PartitionGroupOf": "PivotSeat"},
                    ),
                    "te_np1",
                ),
                _keeper(
                    "te_np1",
                    _alu(
                        _dest_seat("AllSeats", 7),
                        "Sub",
                        _op_const(1),
                        _op_seat("IterSeat", 7),
                    ),
                    "te_npg0",
                ),
                _keeper(
                    "te_npg0",
                    _alu(
                        _dest_seat("AllSeats", 7),
                        "Mul",
                        _op_seat("IterSeat", 7),
                        {"CapturedScore": "IterSeat"},
                    ),
                    "te_nprd",
                ),
                _keeper(
                    "te_nprd",
                    {
                        "ReduceSeats": {
                            "dst": _dest_global(13),
                            "reg": 7,
                            "mode": "Sum",
                            "filter_nonzero_reg": None,
                        }
                    },
                    "te_npa",
                ),
                _keeper(
                    "te_npa",
                    _alu(_dest_global(13), "Add", _op_global(13), _op_global(12)),
                    "te_npg1",
                ),
                _keeper(
                    "te_npg1",
                    _alu(
                        _dest_seat("AllSeats", 7),
                        "CmpEq",
                        {"PartitionGroupOf": "IterSeat"},
                        {"PartitionGroupOf": "PivotSeat"},
                    ),
                    "te_npg2",
                ),
                _keeper(
                    "te_npg2",
                    _alu(
                        _dest_seat("AllSeats", 7),
                        "Sub",
                        _op_const(1),
                        _op_seat("IterSeat", 7),
                    ),
                    "te_npg3",
                ),
                _keeper(
                    "te_npg3",
                    _alu(
                        _dest_seat("AllSeats", 7),
                        "Mul",
                        _op_seat("IterSeat", 7),
                        {"PartitionGroupOf": "IterSeat"},
                    ),
                    "te_npg4",
                ),
                _keeper(
                    "te_npg4",
                    {
                        "ReduceSeats": {
                            "dst": _dest_global(11),
                            "reg": 7,
                            "mode": "Max",
                            "filter_nonzero_reg": None,
                        }
                    },
                    "te_ckw",
                ),
                _guard(
                    "te_ckw",
                    _cmp("Ge", _op_global(13), _op_const(target_score)),
                    "te_wnp",
                    "te_wpv",
                ),
                _keeper(
                    "te_wnp",
                    _alu(_dest_global(15), "Add", _op_global(11), _op_const(0)),
                    "te_wnp1",
                ),
                _keeper(
                    "te_wnp1",
                    _alu(_dest_global(12), "Sub", _op_global(13), _op_const(target_score)),
                    "te_wnp2",
                ),
                _keeper(
                    "te_wnp2",
                    _alu(_dest_global(12), "Div", _op_global(12), _op_const(score_step)),
                    "te_wnp3",
                ),
                _keeper(
                    "te_wnp3",
                    _alu(_dest_global(12), "Add", _op_global(12), _op_const(1)),
                    "te_st0",
                ),
                _keeper(
                    "te_wpv",
                    _alu(_dest_global(15), "Add", {"PartitionGroupOf": "PivotSeat"}, _op_const(0)),
                    "te_wpv1",
                ),
                _keeper(
                    "te_wpv1",
                    _alu(_dest_global(12), "Sub", _op_const(target_score), _op_global(13)),
                    "te_wpv2",
                ),
                _keeper(
                    "te_wpv2",
                    _alu(_dest_global(12), "Div", _op_global(12), _op_const(score_step)),
                    "te_wpv3",
                ),
                _keeper(
                    "te_wpv3",
                    _alu(_dest_global(12), "Add", _op_global(12), _op_const(1)),
                    "te_st0",
                ),
                _keeper(
                    "te_st0",
                    _alu(_dest_global(12), "Mul", _op_global(12), _op_const(unit_stake)),
                    "te_st1",
                ),
                _keeper(
                    "te_st1",
                    _alu(
                        _dest_seat("AllSeats", 7),
                        "CmpEq",
                        {"PartitionGroupOf": "IterSeat"},
                        _op_global(15),
                    ),
                    "te_st2",
                ),
                _keeper(
                    "te_st2",
                    _alu(_dest_seat("AllSeats", 7), "Mul", _op_seat("IterSeat", 7), _op_const(2)),
                    "te_st3",
                ),
                _keeper(
                    "te_st3",
                    _alu(_dest_seat("AllSeats", 7), "Sub", _op_seat("IterSeat", 7), _op_const(1)),
                    "te_sb",
                ),
                _keeper(
                    "te_sb",
                    {
                        "SettleBilateral": {
                            "weight_seat_reg": 7,
                            "unit_stake": _op_global(12),
                            "scale_by_global_mult": True,
                            "pair_equal_sides": True,
                            "award_pot_to_positive": True,
                        }
                    },
                    "te_term",
                ),
                _keeper(
                    "te_term",
                    {"SetTerminal": {"winning_group_var": _op_global(15)}},
                    "HALT",
                ),
            ]
        )
    else:
        # Independent trick-taking: copy CapturedScore -> seat_reg[2], add aux0 bonus to last trick winner,
        # settle ArgMaxSeat winner (+1) vs others (-1) via zero-sum SettleBilateral.
        blocks.extend(
            [
                _keeper(
                    "trick_end",
                    {"ExposeBox": {"target_box": _box_global(2), "vis": "PublicAll"}},
                    "ti_cp",
                ),
                _keeper(
                    "ti_cp",
                    _alu(
                        _dest_seat("AllSeats", 2),
                        "Add",
                        {"CapturedScore": "IterSeat"},
                        _op_const(0),
                    ),
                    "ti_tw",
                ),
                _keeper(
                    "ti_tw",
                    _alu(_dest_global(14), "Add", "TrickWinnerSeat", _op_const(0)),
                    "ti_bns",
                ),
                _keeper(
                    "ti_bns",
                    _alu(
                        _dest_seat({"OneSeat": {"FromGlobalVar": 14}}, 2),
                        "Add",
                        _op_seat({"FromGlobalVar": 14}, 2),
                        {"BoxScoreSum": _box_global(2)},
                    ),
                    "ti_argm",
                ),
                _keeper(
                    "ti_argm",
                    {
                        "ReduceSeats": {
                            "dst": _dest_global(15),
                            "reg": 2,
                            "mode": "ArgMaxSeat",
                            "filter_nonzero_reg": None,
                        }
                    },
                    "ti_w0",
                ),
                _keeper("ti_w0", _set_svar("AllSeats", 7, -1), "ti_w1"),
                _keeper(
                    "ti_w1",
                    _set_svar({"OneSeat": {"FromGlobalVar": 15}}, 7, 1),
                    "ti_sb",
                ),
                _keeper(
                    "ti_sb",
                    {
                        "SettleBilateral": {
                            "weight_seat_reg": 7,
                            "unit_stake": _op_const(unit_stake),
                            "scale_by_global_mult": True,
                            "pair_equal_sides": False,
                            "award_pot_to_positive": True,
                        }
                    },
                    "ti_term",
                ),
                _keeper(
                    "ti_term",
                    {"SetTerminal": {"winning_group_var": _op_global(15)}},
                    "HALT",
                ),
            ]
        )

    return {
        "title": f"SynthTrick_{num_seats}P_{total_cards}C_{partition_mode}",
        "num_seats": num_seats,
        "max_steps_guard": max(200, deal_per_seat * num_seats * 3 + 40),
        "cards": cards,
        "partition_mode": partition_mode,
        "money": {
            "initial_balance": init_bal,
            "ante": ante,
            "ante_to_pot": ante > 0,
            "allow_negative": allow_negative,
            "cap_win_by_own_money": False,
            "max_payout": None,
            "mult_cap": rng.choice([32, 64]),
        },
        "wild_selector": "None",
        "rank_remap": "None",
        "group_remap": group_remap,
        "subset_patterns": [],
        "partition_patterns": [],
        "setup": {
            "shuffle_cluster_kappa": 0,
            "deal_per_seat": deal_per_seat,
            "aux0_cards": aux0_cards,
            "aux1_cards": 0,
            "source_tail_reserve": 0,
            "boxes": [],
            "init_regs": init_regs,
            "init_seat_vars": [],
            "carry_global_vars": [],
            "carry_seat_vars": [],
            "marker_wild": "None",
            "initial_actor": "Random",
            "prior_order": [],
        },
        "blocks": blocks,
    }


# =============================================================================
# Family C: Partition Draw-Discard (`VpuPartitionTurn` + optional `VpuPartitionClaim`)
# =============================================================================


def generate_partition_draw_spec(rng: random.Random) -> dict[str, Any]:
    """Synthesizes a parameterized `VpuPartitionTurn` / `VpuPartitionClaim` tile-partition game (`2..4` seats, `36..136` cards)."""
    num_seats = rng.randint(2, 4)
    copies = 4

    # Pick hand meld count k in {2, 3, 4} -> deal_per_seat = 3*k + 1 (7, 10, 13)
    # Ensure total_cards in 36..136 leaves enough draw wall cards (>= 12).
    k_choices = [2, 3, 4]
    if num_seats == 4:
        # 4 * 13 = 52 -> needs total_cards >= 68
        hand_melds = rng.choice([2, 3, 4])
    else:
        hand_melds = rng.choice(k_choices)
    deal_per_seat = 3 * hand_melds + 1
    win_hand_size = deal_per_seat + 1  # 8, 11, or 14

    min_total = max(36, num_seats * deal_per_seat + 12)
    min_types = (min_total + copies - 1) // copies
    max_types = 136 // copies  # 34

    num_suits = rng.choice([2, 3])
    max_num_hi = min(9, max_types // num_suits)
    max_num_lo = max(4, min(max_num_hi, (min_types + num_suits - 1) // num_suits - 2))
    max_number = rng.randint(max(4, max_num_lo), max(4, max_num_hi))

    base_types = num_suits * max_number
    min_honors = max(0, min_types - base_types)
    max_honors = min(7, max_types - base_types)
    if min_honors > max_honors:
        num_suits = 3
        max_number = 9
        base_types = 27
        min_honors = 0
        max_honors = 7
    num_honors = rng.randint(min_honors, max_honors)

    cards: list[dict[str, Any]] = []
    cid = 0
    for g in range(num_suits):
        for v in range(1, max_number + 1):
            cards.append(
                {
                    "id": cid,
                    "label": f"S{g}_{v}",
                    "group": g,
                    "rank": v,
                    "coords": [v, -1],
                    "score": 0,
                    "attrs": [v, g, 0, 0],
                    "count": copies,
                    "back_group": 0,
                }
            )
            cid += 1
    honor_group = num_suits
    for h in range(num_honors):
        cards.append(
            {
                "id": cid,
                "label": f"H{h}",
                "group": honor_group,
                "rank": 20 + h,
                "coords": [-1, -1],
                "score": 0,
                "attrs": [20 + h, honor_group, 0, 1],
                "count": copies,
                "back_group": 0,
            }
        )
        cid += 1

    total_cards = sum(int(c["count"]) for c in cards)
    wall_cards = total_cards - num_seats * deal_per_seat
    reserve_max = min(14, max(0, wall_cards - 10))
    source_tail_reserve = rng.randint(0, reserve_max) if reserve_max > 0 and rng.random() < 0.70 else 0

    chain_groups_mask = (1 << num_suits) - 1
    # Partition patterns: always ChainTuplePlusPair, plus optional UniformPairs / DisjointDomainCover / CoverSetPlusOneDup
    partition_patterns: list[dict[str, Any]] = [
        {
            "ChainTuplePlusPair": {
                "name": "MeldsPlusPair",
                "chain_groups_mask": chain_groups_mask,
                "allow_triplets": True,
                "tier": 1,
            }
        }
    ]
    if (win_hand_size % 2) == 0 and rng.random() < 0.80:
        partition_patterns.append(
            {
                "UniformPairs": {
                    "name": "AllPairs",
                    "pair_count": win_hand_size // 2,
                    "allow_quad_as_two": rng.random() < 0.70,
                    "tier": 2,
                }
            }
        )
    if rng.random() < 0.50:
        gap = rng.choice([2, 3])
        # Feasibility check: distinct tiles with min_coord_gap must be able to cover win_hand_size
        max_per_suit = (max_number + gap - 1) // gap
        if num_suits * max_per_suit + num_honors >= win_hand_size:
            partition_patterns.append(
                {
                    "DisjointDomainCover": {
                        "name": "DisjointCover",
                        "allowed_ids": list(range(cid)),
                        "total_count": win_hand_size,
                        "min_coord_gap": gap,
                        "tier": 2,
                    }
                }
            )
    if win_hand_size >= 8 and cid >= win_hand_size - 1 and rng.random() < 0.30:
        req_count = win_hand_size - 1
        # Terminals + honors first, then fill up to req_count
        cand: list[int] = []
        for g in range(num_suits):
            cand.append(g * max_number)
            cand.append(g * max_number + max_number - 1)
        for h in range(num_honors):
            cand.append(num_suits * max_number + h)
        for i in range(cid):
            if len(cand) >= req_count:
                break
            if i not in cand:
                cand.append(i)
        if len(cand) >= req_count:
            partition_patterns.append(
                {
                    "CoverSetPlusOneDup": {
                        "name": "SpecialCover",
                        "required_ids": sorted(cand[:req_count]),
                        "tier": 3,
                    }
                }
            )

    enable_claims = rng.random() < 0.75
    allow_triplet_claim = enable_claims and (rng.random() < 0.85)
    allow_quad_claim = rng.random() < 0.70
    chain_next_only = rng.random() < 0.75

    ante = rng.choice([0, 20, 50, 100])
    ante_to_pot = ante > 0
    self_stake = rng.choice([100, 200, 500, 800])
    claim_stake = self_stake * rng.choice([2, 3])
    quad_stake = self_stake // 2
    ready_stake = self_stake
    allow_negative = rng.random() < 0.45
    init_bal = 0 if allow_negative else self_stake * rng.choice([20, 30, 50])
    max_completions = 1 if num_seats <= 2 else rng.choice([1, 1, min(2, num_seats - 1)])

    # Optional MarkerWildSpec (draw-tile wildcard)
    marker_wild: Any = "None"
    wild_selector: Any = "None"
    if wall_cards - source_tail_reserve >= 14 and rng.random() < 0.25:
        marker_wild = {
            "RevealSourceTopMatchRank": {
                "cyclic_next": rng.random() < 0.50,
                "min_rank": 1,
                "max_rank": max_number,
            }
        }
        wild_selector = {"MatchRankReg": {"reg": 0}}

    p = "pd"
    blocks: list[dict[str, Any]] = [
        _guard(p, _cmp("Gt", {"BoxCount": _box_global(0)}, _op_const(0)), f"{p}_draw", f"{p}_e0"),
        # Wall empty -> Tenpai (IsPartitionReady) zero-sum settlement
        _keeper(
            f"{p}_e0",
            _alu(_dest_seat("AllSeats", 7), "Sub", _op_const(1), {"IsSeatFinished": "IterSeat"}),
            f"{p}_e1",
        ),
        _keeper(
            f"{p}_e1",
            _alu(
                _dest_seat("AllSeats", 7),
                "Mul",
                _op_seat("IterSeat", 7),
                {"IsPartitionReady": "IterSeat"},
            ),
            f"{p}_e2",
        ),
        _keeper(
            f"{p}_e2",
            _alu(_dest_seat("AllSeats", 7), "Mul", _op_seat("IterSeat", 7), _op_const(2)),
            f"{p}_e3",
        ),
        _keeper(
            f"{p}_e3",
            _alu(
                _dest_seat("AllSeats", 7),
                "Add",
                _op_seat("IterSeat", 7),
                {"IsSeatFinished": "IterSeat"},
            ),
            f"{p}_e4",
        ),
        _keeper(
            f"{p}_e4",
            _alu(_dest_seat("AllSeats", 7), "Sub", _op_seat("IterSeat", 7), _op_const(1)),
            f"{p}_esb",
        ),
        _keeper(
            f"{p}_esb",
            {
                "SettleBilateral": {
                    "weight_seat_reg": 7,
                    "unit_stake": _op_const(ready_stake),
                    "scale_by_global_mult": False,
                    "pair_equal_sides": False,
                    "award_pot_to_positive": False,
                }
            },
            f"{p}_ewg",
        ),
        _guard(f"{p}_ewg", _cmp("Eq", "FinishCount", _op_const(0)), f"{p}_enw", f"{p}_term"),
        _keeper(f"{p}_enw", _set_gvar(15, -1), f"{p}_term"),
        # Draw 1 tile from Global(0) -> CurrentActor hand
        _keeper(
            f"{p}_draw",
            {
                "MoveBox": {
                    "from_box": _box_global(0),
                    "to_box": _box_seat(0, "CurrentActor"),
                    "from_site": "Top",
                    "to_site": "Any",
                    "displace_to_box": None,
                    "ring_offset": None,
                    "max_items": {"Fixed": 1},
                    "vis": "OwnerOnly",
                    "set_group_reg_from_last": None,
                    "set_pivot_to": None,
                }
            },
            f"{p}_turn",
        ),
        {
            "id": f"{p}_turn",
            "kind": {
                "PlayerYield": {
                    "schedule": {"Single": "CurrentActor"},
                    "domain": {"VpuPartitionTurn": {"allow_quad_claim": allow_quad_claim}},
                    "next_block": f"{p}_aturn",
                }
            },
        },
        _guard(
            f"{p}_aturn",
            _cmp("Eq", "LastActionOpCode", _op_const(5)),
            f"{p}_sw0",
            f"{p}_chk_sq",
        ),
        _guard(
            f"{p}_chk_sq",
            _cmp("Eq", "LastActionOpCode", _op_const(4)),
            f"{p}_sq0",
            f"{p}_prep_c" if enable_claims else f"{p}_nxtd_noclaim",
        ),
        # Self quad bonus -> draw replacement tile
        _keeper(
            f"{p}_sq0",
            _alu(_dest_seat("AllSeats", 7), "Sub", {"IsSeatFinished": "IterSeat"}, _op_const(1)),
            f"{p}_sq1",
        ),
        _keeper(f"{p}_sq1", _set_svar({"OneSeat": "CurrentActor"}, 7, 1), f"{p}_sq2"),
        _keeper(
            f"{p}_sq2",
            {
                "SettleBilateral": {
                    "weight_seat_reg": 7,
                    "unit_stake": _op_const(quad_stake),
                    "scale_by_global_mult": False,
                    "pair_equal_sides": False,
                    "award_pot_to_positive": False,
                }
            },
            p,
        ),
        # Self-drawn partition win
        _guard(f"{p}_sw0", _cmp("Eq", "FinishCount", _op_const(0)), f"{p}_sww", f"{p}_sw1"),
        _keeper(
            f"{p}_sww",
            _alu(_dest_global(15), "Add", {"PartitionGroupOf": "CurrentActor"}, _op_const(0)),
            f"{p}_sw1",
        ),
        _keeper(
            f"{p}_sw1",
            _alu(_dest_seat("AllSeats", 7), "Sub", {"IsSeatFinished": "IterSeat"}, _op_const(1)),
            f"{p}_sw2",
        ),
        _keeper(
            f"{p}_sw2",
            _alu(
                _dest_seat({"OneSeat": "CurrentActor"}, 7),
                "Max",
                "LastActionTier",
                _op_const(1),
            ),
            f"{p}_sw3",
        ),
        _keeper(
            f"{p}_sw3",
            {
                "SettleBilateral": {
                    "weight_seat_reg": 7,
                    "unit_stake": _op_const(self_stake),
                    "scale_by_global_mult": True,
                    "pair_equal_sides": False,
                    "award_pot_to_positive": True,
                }
            },
            f"{p}_sw4",
        ),
        _keeper(f"{p}_sw4", {"MarkSeatFinished": {"seat": "CurrentActor"}}, f"{p}_cend"),
    ]

    if enable_claims:
        blocks.extend(
            [
                _keeper(
                    f"{p}_prep_c",
                    {
                        "PreparePartitionClaimInterrupt": {
                            "chain_groups_mask": chain_groups_mask,
                            "chain_next_seat_only": chain_next_only,
                            "allow_triplet_claim": allow_triplet_claim,
                            "allow_quad_claim": allow_quad_claim,
                        }
                    },
                    f"{p}_has_c",
                ),
                _guard(
                    f"{p}_has_c",
                    _cmp("Gt", "InterruptPendingCount", _op_const(0)),
                    f"{p}_cyield",
                    f"{p}_nxtd",
                ),
                _keeper(
                    f"{p}_nxtd",
                    {"AdvanceNextUnfinished": {"from_interrupt_source": True}},
                    p,
                ),
                {
                    "id": f"{p}_cyield",
                    "kind": {
                        "PlayerYield": {
                            "schedule": {
                                "PriorityInterrupt": {
                                    "origin_seat": "CurrentActor",
                                    "on_all_pass_block": f"{p}_nxtd",
                                    "push_return_block": None,
                                }
                            },
                            "domain": {
                                "VpuPartitionClaim": {
                                    "chain_groups_mask": chain_groups_mask,
                                    "chain_next_seat_only": chain_next_only,
                                    "allow_triplet_claim": allow_triplet_claim,
                                    "allow_quad_claim": allow_quad_claim,
                                }
                            },
                            "next_block": f"{p}_aclaim",
                        }
                    },
                },
                _guard(
                    f"{p}_aclaim",
                    _cmp("Eq", "LastActionOpCode", _op_const(5)),
                    f"{p}_cw0",
                    f"{p}_chk_cq",
                ),
                _guard(f"{p}_cw0", _cmp("Eq", "FinishCount", _op_const(0)), f"{p}_cww", f"{p}_cw1"),
                _keeper(
                    f"{p}_cww",
                    _alu(
                        _dest_global(15),
                        "Add",
                        {"PartitionGroupOf": "CurrentActor"},
                        _op_const(0),
                    ),
                    f"{p}_cw1",
                ),
                _keeper(f"{p}_cw1", _set_svar("AllSeats", 7, 0), f"{p}_cw2"),
                _keeper(
                    f"{p}_cw2",
                    _alu(_dest_global(14), "Add", "InterruptSourceSeat", _op_const(0)),
                    f"{p}_cw3",
                ),
                _keeper(
                    f"{p}_cw3",
                    _set_svar({"OneSeat": {"FromGlobalVar": 14}}, 7, -1),
                    f"{p}_cw4",
                ),
                _keeper(
                    f"{p}_cw4",
                    _alu(
                        _dest_seat({"OneSeat": "CurrentActor"}, 7),
                        "Max",
                        "LastActionTier",
                        _op_const(1),
                    ),
                    f"{p}_cw5",
                ),
                _keeper(
                    f"{p}_cw5",
                    {
                        "SettleBilateral": {
                            "weight_seat_reg": 7,
                            "unit_stake": _op_const(claim_stake),
                            "scale_by_global_mult": True,
                            "pair_equal_sides": False,
                            "award_pot_to_positive": True,
                        }
                    },
                    f"{p}_cw6",
                ),
                _keeper(f"{p}_cw6", {"MarkSeatFinished": {"seat": "CurrentActor"}}, f"{p}_cend"),
                _guard(
                    f"{p}_chk_cq",
                    _cmp("Eq", "LastActionParam", _op_const(3)),
                    f"{p}_cq0",
                    f"{p}_turn",
                ),
                _keeper(f"{p}_cq0", _set_svar("AllSeats", 7, 0), f"{p}_cq1"),
                _keeper(
                    f"{p}_cq1",
                    _alu(_dest_global(14), "Add", "InterruptSourceSeat", _op_const(0)),
                    f"{p}_cq2",
                ),
                _keeper(
                    f"{p}_cq2",
                    _set_svar({"OneSeat": {"FromGlobalVar": 14}}, 7, -1),
                    f"{p}_cq3",
                ),
                _keeper(f"{p}_cq3", _set_svar({"OneSeat": "CurrentActor"}, 7, 1), f"{p}_cq4"),
                _keeper(
                    f"{p}_cq4",
                    {
                        "SettleBilateral": {
                            "weight_seat_reg": 7,
                            "unit_stake": _op_const(quad_stake),
                            "scale_by_global_mult": False,
                            "pair_equal_sides": False,
                            "award_pot_to_positive": False,
                        }
                    },
                    p,
                ),
            ]
        )
    else:
        blocks.append(
            _keeper(
                f"{p}_nxtd_noclaim",
                {"AdvanceNextUnfinished": {"from_interrupt_source": False}},
                p,
            )
        )

    blocks.extend(
        [
            _guard(
                f"{p}_cend",
                _cmp("Ge", "FinishCount", _op_const(max_completions)),
                f"{p}_term",
                f"{p}_c1l",
            ),
            _guard(
                f"{p}_c1l",
                _cmp("Le", "UnfinishedCount", _op_const(1)),
                f"{p}_term",
                f"{p}_advw",
            ),
            _keeper(
                f"{p}_advw",
                {"AdvanceNextUnfinished": {"from_interrupt_source": False}},
                p,
            ),
            _keeper(
                f"{p}_term",
                {"SetTerminal": {"winning_group_var": _op_global(15)}},
                "HALT",
            ),
        ]
    )

    return {
        "title": f"SynthPart_{num_seats}P_{total_cards}C_H{deal_per_seat}",
        "num_seats": num_seats,
        "max_steps_guard": max(240, wall_cards * 4 + 40),
        "cards": cards,
        "partition_mode": "Independent",
        "money": {
            "initial_balance": init_bal,
            "ante": ante,
            "ante_to_pot": ante_to_pot,
            "allow_negative": allow_negative,
            "cap_win_by_own_money": False,
            "max_payout": None if allow_negative else init_bal,
            "mult_cap": 64,
        },
        "wild_selector": wild_selector,
        "rank_remap": "None",
        "group_remap": "None",
        "subset_patterns": [],
        "partition_patterns": partition_patterns,
        "setup": {
            "shuffle_cluster_kappa": 0,
            "deal_per_seat": deal_per_seat,
            "aux0_cards": 0,
            "aux1_cards": 0,
            "source_tail_reserve": source_tail_reserve,
            "boxes": [],
            "init_regs": [],
            "init_seat_vars": [],
            "carry_global_vars": [],
            "carry_seat_vars": [],
            "marker_wild": marker_wild,
            "initial_actor": "Random",
            "prior_order": [],
        },
        "blocks": blocks,
    }


# =============================================================================
# Family D: Betting & Showdown (`Money` Pot + Multi-Street Betting + Private/Public Cards)
# =============================================================================


def _build_betting_street_subroutine(
    prefix: str, *, step_unit: int, discrete_bet: bool, small_bet: int, big_bet: int
) -> list[dict[str, Any]]:
    """Reusable `CallSub`/`RetSub` betting street supporting fold/check/call/raise/all-in."""
    g_high, g_to_act, g_need, g_min_add, g_chosen, g_live = 8, 9, 10, 11, 12, 13
    s_comm, s_act, s_st_bet = 0, 1, 3

    if discrete_bet:
        # Discrete bet sizing: Call/Check (0), +small_bet, +big_bet, All-In via IntRange capped to a few steps
        yield_domain: dict[str, Any] = {
            "IntRange": {
                "min_val": _op_global(g_min_add),
                "max_val": {"MoneyBalance": "CurrentActor"},
                "step_unit": max(1, big_bet),
                "allow_pass": True,
                "out_var": _dest_global(g_chosen),
            }
        }
    else:
        yield_domain = {
            "IntRange": {
                "min_val": _op_global(g_min_add),
                "max_val": {"MoneyBalance": "CurrentActor"},
                "step_unit": max(1, step_unit),
                "allow_pass": True,
                "out_var": _dest_global(g_chosen),
            }
        }

    return [
        _keeper(
            f"{prefix}_entry",
            _alu(_dest_global(g_to_act), "Add", "NumSeats", _op_const(0)),
            f"{prefix}_chk_live",
        ),
        _keeper(
            f"{prefix}_chk_live",
            {
                "ReduceSeats": {
                    "dst": _dest_global(g_live),
                    "reg": s_act,
                    "mode": "CountNonZero",
                    "filter_nonzero_reg": None,
                }
            },
            f"{prefix}_grd_live",
        ),
        _guard(
            f"{prefix}_grd_live",
            _cmp("Le", _op_global(g_live), _op_const(1)),
            f"{prefix}_ret",
            f"{prefix}_grd_act",
        ),
        _guard(
            f"{prefix}_grd_act",
            _cmp("Le", _op_global(g_to_act), _op_const(0)),
            f"{prefix}_ret",
            f"{prefix}_grd_sa",
        ),
        _guard(
            f"{prefix}_grd_sa",
            _cmp("Le", _op_seat("CurrentActor", s_act), _op_const(0)),
            f"{prefix}_skip",
            f"{prefix}_grd_ch",
        ),
        _guard(
            f"{prefix}_grd_ch",
            _cmp("Le", {"MoneyBalance": "CurrentActor"}, _op_const(0)),
            f"{prefix}_skip",
            f"{prefix}_need",
        ),
        _keeper(
            f"{prefix}_need",
            _alu(
                _dest_global(g_need),
                "Sub",
                _op_global(g_high),
                _op_seat("CurrentActor", s_st_bet),
            ),
            f"{prefix}_cneed",
        ),
        _keeper(
            f"{prefix}_cneed",
            _alu(_dest_global(g_need), "Max", _op_global(g_need), _op_const(0)),
            f"{prefix}_madd",
        ),
        _keeper(
            f"{prefix}_madd",
            _alu(
                _dest_global(g_min_add),
                "Min",
                {"MoneyBalance": "CurrentActor"},
                _op_global(g_need),
            ),
            f"{prefix}_yield",
        ),
        {
            "id": f"{prefix}_yield",
            "kind": {
                "PlayerYield": {
                    "schedule": {"Single": "CurrentActor"},
                    "domain": yield_domain,
                    "next_block": f"{prefix}_cp",
                }
            },
        },
        _guard(
            f"{prefix}_cp",
            _cmp("Lt", _op_global(g_chosen), _op_const(0)),
            f"{prefix}_onp",
            f"{prefix}_pay",
        ),
        _guard(
            f"{prefix}_onp",
            _cmp("Gt", _op_global(g_need), _op_const(0)),
            f"{prefix}_fold",
            f"{prefix}_skip",
        ),
        _keeper(
            f"{prefix}_fold",
            _set_svar({"OneSeat": "CurrentActor"}, s_act, 0),
            f"{prefix}_skip",
        ),
        _keeper(
            f"{prefix}_pay",
            {
                "TransferMoneyVar": {
                    "from_seat": "CurrentActor",
                    "to_seat": None,
                    "amount": _op_global(g_chosen),
                }
            },
            f"{prefix}_addc",
        ),
        _keeper(
            f"{prefix}_addc",
            _alu(
                _dest_seat({"OneSeat": "CurrentActor"}, s_comm),
                "Add",
                _op_seat("CurrentActor", s_comm),
                _op_global(g_chosen),
            ),
            f"{prefix}_adds",
        ),
        _keeper(
            f"{prefix}_adds",
            _alu(
                _dest_seat({"OneSeat": "CurrentActor"}, s_st_bet),
                "Add",
                _op_seat("CurrentActor", s_st_bet),
                _op_global(g_chosen),
            ),
            f"{prefix}_cr",
        ),
        _guard(
            f"{prefix}_cr",
            _cmp("Gt", _op_seat("CurrentActor", s_st_bet), _op_global(g_high)),
            f"{prefix}_rh",
            f"{prefix}_skip",
        ),
        _keeper(
            f"{prefix}_rh",
            _alu(
                _dest_global(g_high),
                "Add",
                _op_seat("CurrentActor", s_st_bet),
                _op_const(0),
            ),
            f"{prefix}_rta",
        ),
        _keeper(
            f"{prefix}_rta",
            _alu(_dest_global(g_to_act), "Sub", "NumSeats", _op_const(1)),
            f"{prefix}_adv",
        ),
        _keeper(f"{prefix}_skip", _set_gvar(g_to_act, -1, add=True), f"{prefix}_adv"),
        _keeper(
            f"{prefix}_adv",
            {"SetCurrentSeat": {"seat": "CurrentActor", "step_offset": 1}},
            f"{prefix}_chk_live",
        ),
        {"id": f"{prefix}_ret", "kind": {"RetSub": {"fallback_block": "HALT"}}},
    ]


def _build_water_level_settlement(prefix: str, num_seats: int) -> list[dict[str, Any]]:
    """Pure-ALU zero-sum multi-player All-In side-pot & split-pot water-level settlement."""
    g_water, g_cnt, g_slice, g_best, g_share = 10, 11, 12, 13, 14
    s_comm, s_act, s_score, s_rem, s_elig, s_win = 0, 1, 2, 4, 5, 6
    blocks: list[dict[str, Any]] = []

    for s in range(num_seats):
        nxt = f"{prefix}_cp_{s + 1}" if s + 1 < num_seats else f"{prefix}_lh"
        blocks.append(
            _keeper(
                f"{prefix}_cp_{s}",
                _alu(
                    _dest_seat({"OneSeat": {"Fixed": s}}, s_rem),
                    "Add",
                    _op_seat({"Fixed": s}, s_comm),
                    _op_const(0),
                ),
                nxt,
            )
        )

    blocks.extend(
        [
            _keeper(
                f"{prefix}_lh",
                {
                    "ReduceSeats": {
                        "dst": _dest_global(g_water),
                        "reg": s_rem,
                        "mode": "Min",
                        "filter_nonzero_reg": s_rem,
                    }
                },
                f"{prefix}_lc",
            ),
            _guard(
                f"{prefix}_lc",
                _cmp("Gt", _op_global(g_water), _op_const(0)),
                f"{prefix}_lcnt",
                f"{prefix}_frem",
            ),
            _keeper(
                f"{prefix}_lcnt",
                {
                    "ReduceSeats": {
                        "dst": _dest_global(g_cnt),
                        "reg": s_rem,
                        "mode": "CountNonZero",
                        "filter_nonzero_reg": None,
                    }
                },
                f"{prefix}_lpot",
            ),
            _keeper(
                f"{prefix}_lpot",
                _alu(_dest_global(g_slice), "Mul", _op_global(g_water), _op_global(g_cnt)),
                f"{prefix}_el_0",
            ),
        ]
    )

    for s in range(num_seats):
        nxt = f"{prefix}_el_{s + 1}" if s + 1 < num_seats else f"{prefix}_bsc"
        fs = {"Fixed": s}
        os_t = {"OneSeat": fs}
        blocks.extend(
            [
                _keeper(
                    f"{prefix}_el_{s}",
                    _alu(_dest_seat(os_t, s_elig), "CmpGe", _op_seat(fs, s_rem), _op_global(g_water)),
                    f"{prefix}_ela_{s}",
                ),
                _keeper(
                    f"{prefix}_ela_{s}",
                    _alu(_dest_seat(os_t, s_elig), "BitAnd", _op_seat(fs, s_elig), _op_seat(fs, s_act)),
                    f"{prefix}_sub_{s}",
                ),
                _keeper(
                    f"{prefix}_sub_{s}",
                    _alu(_dest_seat(os_t, s_rem), "Sub", _op_seat(fs, s_rem), _op_global(g_water)),
                    f"{prefix}_clm_{s}",
                ),
                _keeper(
                    f"{prefix}_clm_{s}",
                    _alu(_dest_seat(os_t, s_rem), "Max", _op_seat(fs, s_rem), _op_const(0)),
                    nxt,
                ),
            ]
        )

    blocks.append(
        _keeper(
            f"{prefix}_bsc",
            {
                "ReduceSeats": {
                    "dst": _dest_global(g_best),
                    "reg": s_score,
                    "mode": "Max",
                    "filter_nonzero_reg": s_elig,
                }
            },
            f"{prefix}_wm_0",
        )
    )

    for s in range(num_seats):
        nxt = f"{prefix}_wm_{s + 1}" if s + 1 < num_seats else f"{prefix}_wcnt"
        fs = {"Fixed": s}
        os_t = {"OneSeat": fs}
        blocks.extend(
            [
                _keeper(
                    f"{prefix}_wm_{s}",
                    _alu(_dest_seat(os_t, s_win), "CmpEq", _op_seat(fs, s_score), _op_global(g_best)),
                    f"{prefix}_wma_{s}",
                ),
                _keeper(
                    f"{prefix}_wma_{s}",
                    _alu(_dest_seat(os_t, s_win), "BitAnd", _op_seat(fs, s_win), _op_seat(fs, s_elig)),
                    nxt,
                ),
            ]
        )

    blocks.extend(
        [
            _keeper(
                f"{prefix}_wcnt",
                {
                    "ReduceSeats": {
                        "dst": _dest_global(g_cnt),
                        "reg": s_win,
                        "mode": "CountNonZero",
                        "filter_nonzero_reg": None,
                    }
                },
                f"{prefix}_wcnts",
            ),
            _keeper(
                f"{prefix}_wcnts",
                _alu(_dest_global(g_cnt), "Max", _op_global(g_cnt), _op_const(1)),
                f"{prefix}_wsh",
            ),
            _keeper(
                f"{prefix}_wsh",
                _alu(_dest_global(g_share), "Div", _op_global(g_slice), _op_global(g_cnt)),
                f"{prefix}_pay_0",
            ),
        ]
    )

    for s in range(num_seats):
        nxt = f"{prefix}_pay_{s + 1}" if s + 1 < num_seats else f"{prefix}_lh"
        fs = {"Fixed": s}
        blocks.extend(
            [
                _keeper(
                    f"{prefix}_pay_{s}",
                    _alu(_dest_global(g_best), "Mul", _op_global(g_share), _op_seat(fs, s_win)),
                    f"{prefix}_payx_{s}",
                ),
                _keeper(
                    f"{prefix}_payx_{s}",
                    {"TransferMoneyVar": {"from_seat": None, "to_seat": fs, "amount": _op_global(g_best)}},
                    nxt,
                ),
            ]
        )

    blocks.extend(
        [
            _keeper(
                f"{prefix}_frem",
                {
                    "ReduceSeats": {
                        "dst": _dest_global(g_best),
                        "reg": s_score,
                        "mode": "ArgMaxSeat",
                        "filter_nonzero_reg": s_act,
                    }
                },
                f"{prefix}_sws",
            ),
            _keeper(
                f"{prefix}_sws",
                _alu(_dest_global(g_best), "Max", _op_global(g_best), _op_const(0)),
                f"{prefix}_odd_0",
            ),
        ]
    )

    for s in range(num_seats):
        nxt = f"{prefix}_odd_{s + 1}" if s + 1 < num_seats else f"{prefix}_done"
        blocks.extend(
            [
                _guard(
                    f"{prefix}_odd_{s}",
                    _cmp("Eq", _op_global(g_best), _op_const(s)),
                    f"{prefix}_odx_{s}",
                    nxt,
                ),
                _keeper(
                    f"{prefix}_odx_{s}",
                    {"TransferMoneyVar": {"from_seat": None, "to_seat": {"Fixed": s}, "amount": "MoneyPot"}},
                    f"{prefix}_done",
                ),
            ]
        )

    blocks.append(
        _keeper(
            f"{prefix}_done",
            {"SetTerminal": {"winning_group_var": _op_global(g_best)}},
            "HALT",
        )
    )
    return blocks


def generate_betting_showdown_spec(rng: random.Random) -> dict[str, Any]:
    """Synthesizes a parameterized multi-street betting & showdown game (`2..6` seats).

    Supports both community-board poker variants (`QueryBestPattern`) and private-hand draw/point
    showdown variants (including optional `PlayerSelect` card-discard + redraw exchange).
    """
    num_seats = rng.randint(2, 6)
    num_suits = rng.choice([3, 4])
    num_ranks = rng.randint(7, 13)  # e.g., short-deck 28..36 or full 52
    use_community = rng.random() < 0.65
    use_draw_exchange = (not use_community) and (rng.random() < 0.65)
    score_showdown = (not use_community) and (rng.random() < 0.40)

    if use_community:
        hole_cards = rng.choice([2, 3])
        street_deals = rng.choice([[3, 1, 1], [2, 2], [3, 1], [2, 1, 1]])
        board_size = sum(street_deals)
    else:
        hole_cards = rng.choice([3, 4, 5])
        street_deals = []
        board_size = 0

    # Ensure deck has plenty of cards for hole cards + board + optional redraws
    needed = num_seats * hole_cards + board_size + (num_seats * 2 if use_draw_exchange else 0)
    while num_suits * num_ranks < needed:
        if num_ranks < 13:
            num_ranks += 1
        else:
            num_suits = 4
            break

    cards: list[dict[str, Any]] = []
    cid = 0
    for s in range(num_suits):
        for r in range(num_ranks):
            r_val = r + 2
            pts = min(10, r_val) if r_val < num_ranks + 1 else 11
            coords = [1, r_val] if r == num_ranks - 1 else [r_val, -1]
            cards.append(
                {
                    "id": cid,
                    "label": f"B{s}R{r_val}",
                    "group": s,
                    "rank": r_val,
                    "coords": coords,
                    "score": pts,
                    "attrs": [r_val, s, pts, 0],
                    "count": 1,
                    "back_group": 0,
                }
            )
            cid += 1

    total_cards = sum(int(c["count"]) for c in cards)
    max_rank = num_ranks + 1

    # Hand-ranking patterns for QueryBestPattern showdown
    subset_patterns: list[dict[str, Any]] = []
    if not score_showdown:
        straight_len = 5 if (hole_cards + board_size) >= 5 else max(3, hole_cards + board_size)
        raw_pats = [
            ("HighCard", 1, 0, 1, 1, 1, 0, False, False, "None"),
            ("OnePair", 2, 1, 1, 1, 2, 0, False, False, "None"),
            ("TwoPair", 3, 2, 1, 1, 2, 0, False, False, "PairPerStep"),
            ("Trips", 4, 3, 1, 1, 3, 0, False, False, "None"),
            ("Straight", 5, 4, straight_len, straight_len, 1, 1, True, False, "None"),
            ("FullHouse", 6, 5, 1, 1, 3, 0, False, False, "PairPerStep"),
            ("Quads", 7, 6, 1, 1, 4, 0, False, False, "None"),
            ("StraightFlush", 8, 7, straight_len, straight_len, 1, 1, True, True, "None"),
        ]
        for idx, (nm, bkt, tr, lmin, lmax, tsz, sd, uc, sg, att) in enumerate(raw_pats):
            if tsz > num_suits:
                continue
            if lmin > num_ranks:
                continue
            if (tsz == 3 and att == "PairPerStep") and (hole_cards + board_size < 5):
                continue
            if (tsz == 2 and att == "PairPerStep") and (hole_cards + board_size < 4):
                continue
            subset_patterns.append(
                {
                    "id": idx,
                    "name": nm,
                    "macro_bucket": bkt,
                    "tier": tr,
                    "kind": {
                        "AdjacencyChain": {
                            "len_min": lmin,
                            "len_max": lmax,
                            "tuple_size": tsz,
                            "step_delta": sd,
                            "use_coords": uc,
                            "max_rank": max_rank,
                            "same_group": sg,
                            "allow_wild": False,
                            "pure_only": True,
                            "attach": att,
                        }
                    },
                }
            )
        # Reindex dense pattern IDs
        for idx, sp in enumerate(subset_patterns):
            sp["id"] = idx

    ante = rng.choice([10, 20, 25, 50])
    init_bal = ante * rng.choice([20, 30, 40, 50])
    # Keep IntRange action count strictly bounded (<= 64 actions)
    step_unit = max(ante, init_bal // rng.choice([20, 25, 40, 50]))
    use_blinds = (num_seats >= 2) and (rng.random() < 0.65)
    sb_amt = ante if use_blinds else 0
    bb_amt = ante * 2 if use_blinds else 0
    # When using blinds only, set ante=0 so blinds are explicitly posted into pot & sCommitted;
    # otherwise ante_to_pot=True and initialize sCommitted (reg 0) = ante for every seat.
    if use_blinds:
        ledger_ante = 0
        init_s_comm = 0
    else:
        ledger_ante = ante
        init_s_comm = ante

    boxes: list[dict[str, Any]] = []
    if use_community:
        boxes.append(
            {
                "slot": 1,
                "per_seat": False,
                "sites": board_size,
                "ordered": True,
                "vis_exist": "PublicAll",
                "vis_identity": "PublicAll",
                "edges": [],
                "rays": [],
            }
        )
    if use_draw_exchange:
        boxes.append(
            {
                "slot": 3,
                "per_seat": False,
                "sites": num_seats * 2,
                "ordered": False,
                "vis_exist": "PublicAll",
                "vis_identity": "HiddenNone",
                "edges": [],
                "rays": [],
            }
        )

    init_seat_vars: list[dict[str, Any]] = [
        {"target": "AllSeats", "reg": 1, "val": 1, "vis": "PublicAll"},
    ]
    if init_s_comm > 0:
        init_seat_vars.append(
            {"target": "AllSeats", "reg": 0, "val": init_s_comm, "vis": "PublicAll"}
        )

    blocks: list[dict[str, Any]] = []
    if use_blinds:
        sb_seat = 1 % num_seats
        bb_seat = 2 % num_seats if num_seats >= 3 else 0
        blocks.extend(
            [
                _keeper(
                    "sb_calc",
                    _alu(_dest_global(10), "Min", {"MoneyBalance": {"Fixed": sb_seat}}, _op_const(sb_amt)),
                    "sb_pay",
                ),
                _keeper(
                    "sb_pay",
                    {"TransferMoneyVar": {"from_seat": {"Fixed": sb_seat}, "to_seat": None, "amount": _op_global(10)}},
                    "sb_comm",
                ),
                _keeper(
                    "sb_comm",
                    _alu(_dest_seat({"OneSeat": {"Fixed": sb_seat}}, 0), "Add", _op_global(10), _op_const(0)),
                    "sb_st",
                ),
                _keeper(
                    "sb_st",
                    _alu(_dest_seat({"OneSeat": {"Fixed": sb_seat}}, 3), "Add", _op_global(10), _op_const(0)),
                    "bb_calc",
                ),
                _keeper(
                    "bb_calc",
                    _alu(_dest_global(11), "Min", {"MoneyBalance": {"Fixed": bb_seat}}, _op_const(bb_amt)),
                    "bb_pay",
                ),
                _keeper(
                    "bb_pay",
                    {"TransferMoneyVar": {"from_seat": {"Fixed": bb_seat}, "to_seat": None, "amount": _op_global(11)}},
                    "bb_comm",
                ),
                _keeper(
                    "bb_comm",
                    _alu(_dest_seat({"OneSeat": {"Fixed": bb_seat}}, 0), "Add", _op_global(11), _op_const(0)),
                    "bb_st",
                ),
                _keeper(
                    "bb_st",
                    _alu(_dest_seat({"OneSeat": {"Fixed": bb_seat}}, 3), "Add", _op_global(11), _op_const(0)),
                    "pre_hi",
                ),
                _keeper(
                    "pre_hi",
                    _alu(_dest_global(8), "Max", _op_global(10), _op_global(11)),
                    "pre_act",
                ),
                _keeper(
                    "pre_act",
                    {"SetCurrentSeat": {"seat": {"Fixed": 0}, "step_offset": 0}},
                    "call_s0",
                ),
            ]
        )
    else:
        blocks.extend(
            [
                _keeper("pre_hi", _set_gvar(8, 0), "pre_act"),
                _keeper(
                    "pre_act",
                    {"SetCurrentSeat": {"seat": {"Fixed": 0}, "step_offset": 0}},
                    "call_s0",
                ),
            ]
        )

    # Street 0 (pre-flop / initial betting)
    if use_community:
        first_post = "deal_st_0"
    elif use_draw_exchange:
        first_post = "exch_sel"
    else:
        first_post = "eval_s_0"

    blocks.append(
        {
            "id": "call_s0",
            "kind": {
                "CallSub": {
                    "target_block": "bet_entry",
                    "return_block": first_post,
                    "restore_actor": False,
                }
            },
        }
    )

    if use_community:
        for st_idx, deal_cnt in enumerate(street_deals):
            nxt_ret = f"deal_st_{st_idx + 1}" if (st_idx + 1) < len(street_deals) else "eval_s_0"
            blocks.extend(
                [
                    _keeper(
                        f"deal_st_{st_idx}",
                        {
                            "MoveBox": {
                                "from_box": _box_global(0),
                                "to_box": _box_global(1),
                                "from_site": "Top",
                                "to_site": "Top",
                                "displace_to_box": None,
                                "ring_offset": None,
                                "max_items": {"Fixed": deal_cnt},
                                "vis": "PublicAll",
                                "set_group_reg_from_last": None,
                                "set_pivot_to": None,
                            }
                        },
                        f"rst_st_{st_idx}",
                    ),
                    _keeper(f"rst_st_{st_idx}", _set_svar("AllSeats", 3, 0), f"rst_hi_{st_idx}"),
                    _keeper(f"rst_hi_{st_idx}", _set_gvar(8, 0), f"act_st_{st_idx}"),
                    _keeper(
                        f"act_st_{st_idx}",
                        {"SetCurrentSeat": {"seat": {"Fixed": 1 % num_seats}, "step_offset": 0}},
                        f"call_st_{st_idx}",
                    ),
                    {
                        "id": f"call_st_{st_idx}",
                        "kind": {
                            "CallSub": {
                                "target_block": "bet_entry",
                                "return_block": nxt_ret,
                                "restore_actor": False,
                            }
                        },
                    },
                ]
            )
    elif use_draw_exchange:
        # SimultaneousAll PlayerSelect: every player discards 1 card to Global(3) and draws 1 replacement!
        swap_cnt = 1 if hole_cards <= 3 else rng.choice([1, 2])
        blocks.append(
            {
                "id": "exch_sel",
                "kind": {
                    "PlayerSelect": {
                        "mode": "SimultaneousAll",
                        "from_box": _box_seat(0, "CurrentActor"),
                        "to_box": _box_global(3),
                        "selector": {
                            "min_count": {"Fixed": swap_cnt},
                            "max_count": {"Fixed": swap_cnt},
                            "same_group": False,
                            "groups_mask": 0xFFFF,
                            "min_base_rank": -32000,
                            "max_base_rank": 32000,
                            "extremum": "Any",
                            "forbid_seat_mask_var": None,
                        },
                        "vis": "HiddenNone",
                        "set_group_reg_from_last": None,
                        "set_pivot_to": None,
                        "record_to_seat_mask_var": None,
                        "next_block": "exch_draw_0",
                    }
                },
            }
        )
        for s in range(num_seats):
            nxt = f"exch_draw_{s + 1}" if (s + 1) < num_seats else "exch_rst_st"
            blocks.append(
                {
                    "id": f"exch_draw_{s}",
                    "kind": {
                        "RandomOp": {
                            "op": {
                                "DrawBox": {
                                    "from_box": _box_global(0),
                                    "to_box": _box_seat(0, {"Fixed": s}),
                                    "recycle_from_box": None,
                                    "count": _op_const(swap_cnt),
                                    "vis": "OwnerOnly",
                                    "out_last_type_var": None,
                                }
                            },
                            "next_block": nxt,
                        }
                    },
                }
            )
        blocks.extend(
            [
                _keeper("exch_rst_st", _set_svar("AllSeats", 3, 0), "exch_rst_hi"),
                _keeper("exch_rst_hi", _set_gvar(8, 0), "exch_act"),
                _keeper(
                    "exch_act",
                    {"SetCurrentSeat": {"seat": {"Fixed": 0}, "step_offset": 0}},
                    "call_s1",
                ),
                {
                    "id": "call_s1",
                    "kind": {
                        "CallSub": {
                            "target_block": "bet_entry",
                            "return_block": "eval_s_0",
                            "restore_actor": False,
                        }
                    },
                },
            ]
        )

    # Showdown evaluation per seat -> seat_reg[2]
    for s in range(num_seats):
        nxt = f"eval_s_{s + 1}" if (s + 1) < num_seats else "settle_cp_0"
        if score_showdown:
            blocks.append(
                _keeper(
                    f"eval_s_{s}",
                    _alu(
                        _dest_seat({"OneSeat": {"Fixed": s}}, 2),
                        "Add",
                        {"BoxScoreSum": _box_seat(0, {"Fixed": s})},
                        _op_const(0),
                    ),
                    nxt,
                )
            )
        else:
            blocks.append(
                _keeper(
                    f"eval_s_{s}",
                    {
                        "QueryBestPattern": {
                            "box_a": _box_seat(0, {"Fixed": s}),
                            "box_b": _box_global(1) if use_community else None,
                            "out_score_var": _dest_seat({"OneSeat": {"Fixed": s}}, 2),
                        }
                    },
                    nxt,
                )
            )

    blocks.extend(_build_water_level_settlement("settle", num_seats))
    blocks.extend(
        _build_betting_street_subroutine(
            "bet",
            step_unit=step_unit,
            discrete_bet=rng.random() < 0.35,
            small_bet=ante,
            big_bet=max(step_unit, ante * 2),
        )
    )

    return {
        "title": f"SynthBet_{num_seats}P_{total_cards}C_{'Comm' if use_community else ('Draw' if use_draw_exchange else 'Show')}",
        "num_seats": num_seats,
        "max_steps_guard": 350,
        "cards": cards,
        "partition_mode": "Independent",
        "money": {
            "initial_balance": init_bal,
            "ante": ledger_ante,
            "ante_to_pot": ledger_ante > 0,
            "allow_negative": False,
            "cap_win_by_own_money": False,
            "max_payout": None,
            "mult_cap": 64,
        },
        "wild_selector": "None",
        "rank_remap": "None",
        "group_remap": "None",
        "subset_patterns": subset_patterns,
        "partition_patterns": [],
        "setup": {
            "shuffle_cluster_kappa": 0,
            "deal_per_seat": hole_cards,
            "aux0_cards": 0,
            "aux1_cards": 0,
            "source_tail_reserve": 0,
            "boxes": boxes,
            "init_regs": [],
            "init_seat_vars": init_seat_vars,
            "carry_global_vars": [],
            "carry_seat_vars": [],
            "marker_wild": "None",
            "initial_actor": {"FixedSeat": 0},
            "prior_order": [],
        },
        "blocks": blocks,
    }


_FAMILY_GENERATORS = {
    FAMILY_SHEDDING: generate_shedding_spec,
    FAMILY_TRICK_TAKING: generate_trick_taking_spec,
    FAMILY_PARTITION_DRAW: generate_partition_draw_spec,
    FAMILY_BETTING_SHOWDOWN: generate_betting_showdown_spec,
}


def synthesize_rule_spec(
    rng: random.Random,
    family: Optional[str] = None,
) -> tuple[str, dict[str, Any]]:
    """Synthesizes `(family_name, rule_spec_dict)` from the given `random.Random` instance."""
    if family is None:
        chosen = rng.choice(FAMILIES)
    else:
        if family not in _FAMILY_GENERATORS:
            raise ValueError(f"Unknown family '{family}'; expected one of {FAMILIES}")
        chosen = family
    return chosen, _FAMILY_GENERATORS[chosen](rng)


def synthesize_for_split(
    split: str,
    index: int,
    *,
    base_seed: int = 20270101,
    family: Optional[str] = None,
) -> tuple[str, dict[str, Any]]:
    """Deterministically synthesizes `(family_name, rule_spec_dict)` in a split-isolated seed namespace."""
    seed = derive_seed(split, base_seed, index)
    rng = random.Random(seed)
    return synthesize_rule_spec(rng, family=family)


__all__ = [
    "SPLIT_TRAIN",
    "SPLIT_EVAL_HOLDOUT",
    "VALID_SPLITS",
    "FAMILY_SHEDDING",
    "FAMILY_TRICK_TAKING",
    "FAMILY_PARTITION_DRAW",
    "FAMILY_BETTING_SHOWDOWN",
    "FAMILIES",
    "derive_seed",
    "generate_shedding_spec",
    "generate_trick_taking_spec",
    "generate_partition_draw_spec",
    "generate_betting_showdown_spec",
    "synthesize_rule_spec",
    "synthesize_for_split",
]
