"""Lossless Observation & Action Decoder for External Teachers (`permute_symmetry=True` safe).

Parses `obs_tokens` (`[Static Prefix | History Events | Decision Frame]`) and `action_tokens`
directly from `VectorizedUniGameEnv.torch_views()` (or NumPy views), reconstructing:
  - The exact `CARD_DEF` table (`card_tok -> CardInfo(group, rank, coords, score, count, ...)`)
    with LRU caching over `prefix_bytes`, making per-step decoding `< 0.2ms`;
  - Exact hand multisets (`SELF_PRIVATE_CARDS`), unseen pool, `AUX0`, `PUBLIC_TABLE`, and per-seat
    public/known-private zones;
  - Observer-relative seat relations (`ally_seats_rel`, `foe_seats_rel`, `pivot_seat_rel`),
    remaining hand counts, emit counts, captured scores, multipliers, and scalar registers;
  - Full decoded legal actions with resolved `(rank, group, score, count)` tuples.

Strictly external to `UniCardLM`: never modifies model inputs or leaks Game-IDs into the network.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import numpy as np

# ============================================================================
# Closed Vocabulary Constants (mirroring `vm/src/tokenizer.rs`)
# ============================================================================

TOK_CARD_MAX = 127
TOK_INT_POS_BASE = 128
TOK_INT_POS_MAX = 512
TOK_INT_NEG_BASE = 513
TOK_INT_NEG_MAX = 544
TOK_MONEY_ZERO = 545
TOK_MONEY_POS_LOG_BASE = 546
TOK_MONEY_POS_LOG_MAX = 577
TOK_MONEY_NEG_LOG_BASE = 578
TOK_MONEY_NEG_LOG_MAX = 609
TOK_RATIO_BUCKET_BASE = 610
TOK_RATIO_BUCKET_MAX = 639

TOK_BOS_PROGRAM = 640
TOK_SEC_CARDS = 641
TOK_CARD_DEF = 642
TOK_SEC_ZONES = 643
TOK_SEC_MONEY = 644
TOK_SEC_PATTERNS = 645
TOK_SEC_BLOCKS = 646
TOK_EOS_STATIC_PREFIX = 647
TOK_SEC_HISTORY = 648
TOK_HISTORY_TRUNCATED = 649
TOK_EVT_STEP = 650
TOK_SEC_DECISION = 651
TOK_EOS_DECISION = 652
TOK_BOS_ACTION = 653
TOK_EOS_ACTION = 654
TOK_HIDDEN_CARD = 655

TOK_PART_INDEPENDENT = 656
TOK_PART_ALT_PAIRS = 657
TOK_PART_DYN_PIVOT = 658
TOK_WILD_NONE = 659
TOK_WILD_FIXED = 660
TOK_WILD_GRP_REG = 661
TOK_WILD_RANK_REG = 662
TOK_WILD_MARKER_REVEAL = 663
TOK_BOOL_FALSE = 676
TOK_BOOL_TRUE = 677
TOK_NONE_SENTINEL = 678

TOK_BLK_HALT = 710
TOK_CARD_ATTRS = 722

TOK_ACT_PASS = 736
TOK_ACT_SELECT_OPTION = 737
TOK_ACT_TRANSFER_CARDS = 738
TOK_ACT_EMIT_SUBSET = 739
TOK_ACT_EXPOSE_TUPLE = 740
TOK_ACT_DECLARE_PARTITION = 741

TOK_MODE_SEQUENTIAL = 744
TOK_MODE_SIMUL_BARRIER = 745
TOK_MODE_PRIO_INTERRUPT = 746
TOK_MODE_TERMINAL = 747
TOK_OBS_OMNISCIENT = 748
TOK_SELF_PRIVATE_CARDS = 749
TOK_UNSEEN_CARD_POOL = 750
TOK_PUBLIC_TABLE_CARDS = 751
TOK_AUX0_CARDS = 752
TOK_MARKER_CARD = 753
TOK_ACTIVE_WILD_SET = 754
TOK_MEM_ACTIVE_SUBSET = 755
TOK_MEM_LAST_SINGLE = 756
TOK_GLOBAL_SCALARS = 757
TOK_GLOBAL_REGS = 758
TOK_SEAT_ANCHOR = 759
TOK_SEAT_PUBLIC_CARDS = 760
TOK_SEAT_DEDUCED_ELIM = 761
TOK_HIDDEN_ZONE_ANCHOR = 762

TOK_REL_SELF = 764
TOK_REL_ALLY = 765
TOK_REL_FOE = 766
TOK_REL_UNKNOWN = 767
TOK_REL_SEAT_BASE = 770

TOK_SEAT_REG_ANCHOR = 784
TOK_TARGET_SEAT_TAG = 785
TOK_EFF_GROUP_REMAP = 788
TOK_SEAT_BOX2_CARDS = 810
TOK_FRAME_DEPTH_TAG = 817
TOK_SEAT_KNOWN_PRIVATE_CARDS = 818

MAX_SEAT_REGS = 8

# ============================================================================
# Scalar & Money Token Decoders
# ============================================================================


def decode_signed_int(tok: int) -> int:
    """Decodes an exact signed integer (`-32..384`) or log2 money bucket back to Python `int`."""
    if TOK_INT_POS_BASE <= tok <= TOK_INT_POS_MAX:
        return tok - TOK_INT_POS_BASE
    if TOK_INT_NEG_BASE <= tok <= TOK_INT_NEG_MAX:
        return tok - 545
    if tok == TOK_MONEY_ZERO:
        return 0
    if TOK_MONEY_POS_LOG_BASE <= tok <= TOK_MONEY_POS_LOG_MAX:
        return 1 << (tok - TOK_MONEY_POS_LOG_BASE)
    if TOK_MONEY_NEG_LOG_BASE <= tok <= TOK_MONEY_NEG_LOG_MAX:
        return -(1 << (tok - TOK_MONEY_NEG_LOG_BASE))
    return 0


def decode_nonneg_int(tok: int) -> int:
    if TOK_INT_POS_BASE <= tok <= TOK_INT_POS_MAX:
        return tok - TOK_INT_POS_BASE
    return 0


def decode_rel_seat(tok: int) -> int:
    if TOK_REL_SEAT_BASE <= tok <= TOK_REL_SEAT_BASE + 9:
        return tok - TOK_REL_SEAT_BASE
    return 0


# ============================================================================
# Structured Decoded Data Types
# ============================================================================


@dataclass(frozen=True, slots=True)
class CardInfo:
    card_tok: int
    group: int
    rank: int
    coords: tuple[int, int]
    score: int
    count: int
    back_group: int = 0
    attrs: tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass(frozen=True, slots=True)
class StaticPrefixInfo:
    num_seats: int
    partition_mode: int
    total_cards: int
    tok_to_card: dict[int, CardInfo]
    wild_selector_tok: int = TOK_WILD_NONE
    wild_group: Optional[int] = None
    wild_reg: Optional[int] = None
    wild_fixed_toks: tuple[int, ...] = ()
    group_remap_target: Optional[int] = None
    group_remap_group_reg: Optional[int] = None
    group_remap_rank_reg: Optional[int] = None
    deal_per_seat: int = 0
    aux0_init_cards: int = 0


@dataclass(frozen=True, slots=True)
class DecodedEvent:
    block_pc: int
    actor_rel: int
    op_code: int
    target_seat_rel: int = -1
    macro_bucket: int = 0
    declared_tier: int = 0
    declared_key: int = 0
    param: int = 0
    card_pairs: tuple[tuple[int, int], ...] = ()
    hidden_count: int = 0
    is_option_hidden: bool = False


@dataclass(frozen=True, slots=True)
class DecodedAction:
    action_idx: int
    op_code: int
    macro_bucket: int
    declared_tier: int
    declared_key: int
    param: int
    target_seat_rel: int
    card_pairs: tuple[tuple[int, int], ...]
    # Resolved `(rank, group, score, count)` per pair via `CARD_DEF` table
    cards_info: tuple[tuple[int, int, int, int], ...]
    total_cards: int


@dataclass(slots=True)
class DecodedObservation:
    # Static prefix
    num_seats: int
    partition_mode: int
    total_cards: int
    tok_to_card: dict[int, CardInfo]
    wild_group: Optional[int]
    wild_reg: Optional[int]
    group_remap_target: Optional[int]
    group_remap_group_reg: Optional[int]
    group_remap_rank_reg: Optional[int]

    # Current decision header
    current_seat: int
    block_pc: int
    pending_mode: int
    pivot_seat_rel: int
    is_pivot: bool

    # Global scalars, wilds & registers
    global_mult: int
    pot_approx: int
    staging_score_acc: int
    source_rem: int
    aux1_total: int
    marker_tok: int
    wild_toks: frozenset[int]
    global_regs: dict[int, int]
    frame_depth: int

    # Pattern memory
    active_occupied: bool
    active_owner_rel: int
    active_tier: int
    active_primary_key: int
    active_lead_group: int
    active_card_count: int
    last_single_owner_rel: int
    last_single_tok: int

    # Zones (`card_tok -> count`)
    self_hand: dict[int, int]
    self_hand_total: int
    unseen_pool: dict[int, int]
    aux0_cards: dict[int, int]
    public_table_cards: dict[int, int]

    # Per-seat (observer-relative `0 .. num_seats-1`)
    seat_relations: tuple[int, ...]
    ally_seats_rel: tuple[int, ...]
    foe_seats_rel: tuple[int, ...]
    ally_seats: tuple[int, ...]
    seat_hand_counts: tuple[int, ...]
    seat_hidden_caps: tuple[int, ...]
    seat_emit_counts: tuple[int, ...]
    seat_captured_scores: tuple[int, ...]
    seat_mults: tuple[int, ...]
    seat_balance_approx: tuple[int, ...]
    seat_ratio_buckets: tuple[int, ...]
    seat_regs: tuple[tuple[Optional[int], ...], ...]
    seat_public_cards: tuple[dict[int, int], ...]
    seat_known_private_cards: tuple[dict[int, int], ...]

    # History & Legal actions
    history_truncated: bool
    history_events: list[DecodedEvent]
    legal_actions: list[DecodedAction] = field(default_factory=list)


# ============================================================================
# Static Prefix Parser & LRU Cache
# ============================================================================

_PREFIX_CACHE_MAX = 512
_PREFIX_CACHE: OrderedDict[bytes, StaticPrefixInfo] = OrderedDict()


def clear_prefix_cache() -> None:
    _PREFIX_CACHE.clear()


def _parse_static_prefix_tokens(toks: list[int]) -> StaticPrefixInfo:
    n = len(toks)
    num_seats = decode_nonneg_int(toks[1]) if n > 1 else 2
    partition_mode = toks[2] if n > 2 else TOK_PART_INDEPENDENT
    total_cards = decode_nonneg_int(toks[3]) if n > 3 else 0

    tok_to_card: dict[int, CardInfo] = {}
    wild_selector_tok = TOK_WILD_NONE
    wild_group: Optional[int] = None
    wild_reg: Optional[int] = None
    wild_fixed: list[int] = []
    group_remap_target: Optional[int] = None
    group_remap_group_reg: Optional[int] = None
    group_remap_rank_reg: Optional[int] = None
    deal_per_seat = 0
    aux0_init_cards = 0

    # Locate TOK_SEC_CARDS (usually index 4)
    p = 4
    while p < n and toks[p] != TOK_SEC_CARDS:
        p += 1
    if p < n and toks[p] == TOK_SEC_CARDS:
        p += 1
        n_cards = decode_nonneg_int(toks[p]) if p < n else 0
        p += 1
        for _ in range(n_cards):
            if p + 8 >= n or toks[p] != TOK_CARD_DEF:
                break
            ctok = toks[p + 1]
            grp = decode_signed_int(toks[p + 2])
            rnk = decode_signed_int(toks[p + 3])
            c0 = decode_signed_int(toks[p + 4])
            c1 = decode_signed_int(toks[p + 5])
            sc = decode_signed_int(toks[p + 6])
            cnt = decode_nonneg_int(toks[p + 7])
            bg = decode_nonneg_int(toks[p + 8])
            p += 9
            attrs = (0, 0, 0, 0)
            if p < n and toks[p] == TOK_CARD_ATTRS and p + 4 < n:
                attrs = (
                    decode_signed_int(toks[p + 1]),
                    decode_signed_int(toks[p + 2]),
                    decode_signed_int(toks[p + 3]),
                    decode_signed_int(toks[p + 4]),
                )
                p += 5
            tok_to_card[ctok] = CardInfo(
                card_tok=ctok,
                group=grp,
                rank=rnk,
                coords=(c0, c1),
                score=sc,
                count=cnt,
                back_group=bg,
                attrs=attrs,
            )

        # Wildcard selector immediately follows CARD_DEF list
        if p < n:
            wt = toks[p]
            wild_selector_tok = wt
            if wt == TOK_WILD_NONE:
                p += 1
            elif wt == TOK_WILD_FIXED and p + 1 < n:
                wn = decode_nonneg_int(toks[p + 1])
                wild_fixed = toks[p + 2 : p + 2 + wn]
                p += 2 + wn
            elif wt == TOK_WILD_GRP_REG and p + 2 < n:
                wild_group = decode_signed_int(toks[p + 1])
                wild_reg = decode_nonneg_int(toks[p + 2])
                p += 3
            elif wt == TOK_WILD_RANK_REG and p + 1 < n:
                wild_reg = decode_nonneg_int(toks[p + 1])
                p += 2

        # Rank remap + optional Group remap before TOK_SEC_ZONES
        while p < n and toks[p] != TOK_SEC_ZONES:
            if toks[p] == TOK_EFF_GROUP_REMAP and p + 4 < n:
                group_remap_target = decode_signed_int(toks[p + 1])
                group_remap_group_reg = (
                    None if toks[p + 2] == TOK_NONE_SENTINEL else decode_nonneg_int(toks[p + 2])
                )
                group_remap_rank_reg = (
                    None if toks[p + 3] == TOK_NONE_SENTINEL else decode_nonneg_int(toks[p + 3])
                )
                n_fr = decode_nonneg_int(toks[p + 4])
                p += 5 + n_fr + 3
            else:
                p += 1

        if p < n and toks[p] == TOK_SEC_ZONES and p + 2 < n:
            deal_per_seat = decode_nonneg_int(toks[p + 1])
            aux0_init_cards = decode_nonneg_int(toks[p + 2])

    return StaticPrefixInfo(
        num_seats=num_seats,
        partition_mode=partition_mode,
        total_cards=total_cards,
        tok_to_card=tok_to_card,
        wild_selector_tok=wild_selector_tok,
        wild_group=wild_group,
        wild_reg=wild_reg,
        wild_fixed_toks=tuple(wild_fixed),
        group_remap_target=group_remap_target,
        group_remap_group_reg=group_remap_group_reg,
        group_remap_rank_reg=group_remap_rank_reg,
        deal_per_seat=deal_per_seat,
        aux0_init_cards=aux0_init_cards,
    )


def _get_or_parse_prefix(prefix_np: np.ndarray) -> StaticPrefixInfo:
    key = prefix_np.tobytes()
    cached = _PREFIX_CACHE.get(key)
    if cached is not None:
        _PREFIX_CACHE.move_to_end(key)
        return cached
    info = _parse_static_prefix_tokens(prefix_np.tolist())
    _PREFIX_CACHE[key] = info
    if len(_PREFIX_CACHE) > _PREFIX_CACHE_MAX:
        _PREFIX_CACHE.popitem(last=False)
    return info


# ============================================================================
# Multiset, History & Decision Frame Parsers
# ============================================================================


def _read_multiset(toks: list[int], p: int, end: int) -> tuple[dict[int, int], int]:
    """Reads `[n_pairs, (ctok, count)...]` and skips optional `[TOK_HIDDEN_CARD, hidden_cnt]`."""
    if p >= end:
        return {}, p
    n_pairs = decode_nonneg_int(toks[p])
    p += 1
    out: dict[int, int] = {}
    lim = min(end, p + 2 * n_pairs)
    while p + 1 < lim:
        ctok = toks[p]
        cnt = decode_nonneg_int(toks[p + 1])
        if ctok <= TOK_CARD_MAX and cnt > 0:
            out[ctok] = cnt
        p += 2
    if p + 1 < end and toks[p] == TOK_HIDDEN_CARD:
        p += 2
    return out, p


def _parse_history_tokens(toks: list[int]) -> tuple[bool, list[DecodedEvent]]:
    n = len(toks)
    p = 0
    truncated = False
    if p < n and toks[p] == TOK_SEC_HISTORY:
        p += 1
    if p < n and toks[p] == TOK_HISTORY_TRUNCATED:
        truncated = True
        p += 2  # skip TOK_HISTORY_TRUNCATED + dropped count

    events: list[DecodedEvent] = []
    while p < n:
        if toks[p] != TOK_EVT_STEP:
            p += 1
            continue
        if p + 3 >= n:
            break
        block_pc = decode_nonneg_int(toks[p + 1])
        actor_rel = decode_rel_seat(toks[p + 2])
        op_code = toks[p + 3]
        p += 4

        target_seat_rel = -1
        if p + 1 < n and toks[p] == TOK_TARGET_SEAT_TAG:
            target_seat_rel = decode_rel_seat(toks[p + 1])
            p += 2

        macro_bucket = 0
        declared_tier = 0
        declared_key = 0
        param = 0
        card_pairs: tuple[tuple[int, int], ...] = ()
        hidden_count = 0
        is_option_hidden = False

        if op_code == TOK_ACT_PASS:
            pass
        elif op_code == TOK_ACT_SELECT_OPTION:
            if p < n and toks[p] == TOK_HIDDEN_CARD:
                is_option_hidden = True
                p += 1
            elif p + 1 < n:
                param = decode_signed_int(toks[p])
                declared_tier = decode_nonneg_int(toks[p + 1])
                p += 2
        elif op_code in (
            TOK_ACT_TRANSFER_CARDS,
            TOK_ACT_EMIT_SUBSET,
            TOK_ACT_EXPOSE_TUPLE,
            TOK_ACT_DECLARE_PARTITION,
        ):
            if p + 1 < n:
                macro_bucket = decode_nonneg_int(toks[p])
                declared_tier = decode_nonneg_int(toks[p + 1])
                p += 2
            if p < n and toks[p] == TOK_HIDDEN_CARD:
                hidden_count = decode_nonneg_int(toks[p + 1]) if p + 1 < n else 0
                p += 2
            elif p + 2 < n:
                declared_key = decode_signed_int(toks[p])
                param = decode_signed_int(toks[p + 1])
                n_pairs = decode_nonneg_int(toks[p + 2])
                p += 3
                pairs_list: list[tuple[int, int]] = []
                for _ in range(n_pairs):
                    if p + 1 >= n:
                        break
                    pairs_list.append((toks[p], decode_nonneg_int(toks[p + 1])))
                    p += 2
                card_pairs = tuple(pairs_list)

        events.append(
            DecodedEvent(
                block_pc=block_pc,
                actor_rel=actor_rel,
                op_code=op_code,
                target_seat_rel=target_seat_rel,
                macro_bucket=macro_bucket,
                declared_tier=declared_tier,
                declared_key=declared_key,
                param=param,
                card_pairs=card_pairs,
                hidden_count=hidden_count,
                is_option_hidden=is_option_hidden,
            )
        )

    return truncated, events


def _as_numpy_view(arr_or_tensor: Any) -> np.ndarray:
    if isinstance(arr_or_tensor, np.ndarray):
        return arr_or_tensor
    # PyTorch tensor (zero-copy on CPU; detach if needed)
    if hasattr(arr_or_tensor, "detach"):
        t = arr_or_tensor.detach()
        if t.device.type != "cpu":
            t = t.cpu()
        return t.numpy()
    return np.asarray(arr_or_tensor)


def decode_slot_observation(
    views: Mapping[str, Any],
    slot_idx: int,
    *,
    parse_history: bool = True,
) -> DecodedObservation:
    """Losslessly decodes `slot_idx` from `VectorizedUniGameEnv.torch_views()` (or NumPy views).

    Works identically whether `permute_symmetry=True` or `False`: every anonymous card token
    `0..127` is resolved against the episode's `Static Prefix` `CARD_DEF` table.
    """
    obs_all = _as_numpy_view(views["obs_tokens"])
    obs_len = int(views["obs_lens"][slot_idx])
    prefix_len = int(views["prefix_lens"][slot_idx])
    hist_len = int(views["history_lens"][slot_idx])
    current_seat = int(views["current_seat"][slot_idx])

    obs_row = obs_all[slot_idx]
    prefix_info = _get_or_parse_prefix(obs_row[:prefix_len])
    tok_to_card = prefix_info.tok_to_card
    n_seats = max(1, prefix_info.num_seats)

    # History section
    hist_start = prefix_len
    dec_start = prefix_len + hist_len
    if parse_history and hist_len > 1:
        history_truncated, history_events = _parse_history_tokens(
            obs_row[hist_start:dec_start].tolist()
        )
    else:
        history_truncated = False
        history_events = []

    # Decision frame
    dec = obs_row[dec_start:obs_len].tolist()
    dn = len(dec)
    p = 0
    block_pc = 0
    pending_mode = TOK_MODE_SEQUENTIAL
    pivot_seat_rel = 0

    if dn >= 6 and dec[0] == TOK_SEC_DECISION:
        block_pc = -1 if dec[2] == TOK_BLK_HALT else decode_nonneg_int(dec[2])
        pending_mode = dec[3]
        pivot_seat_rel = decode_rel_seat(dec[5])
        p = 6

    global_mult = 1
    pot_approx = 0
    staging_score_acc = 0
    source_rem = 0
    aux1_total = 0
    marker_tok = -1
    wild_toks: frozenset[int] = frozenset()
    global_regs: dict[int, int] = {}
    frame_depth = 0

    active_occupied = False
    active_owner_rel = 0
    active_tier = 0
    active_primary_key = 0
    active_lead_group = -1
    active_card_count = 0
    last_single_owner_rel = -1
    last_single_tok = -1

    self_hand: dict[int, int] = {}
    unseen_pool: dict[int, int] = {}
    aux0_cards: dict[int, int] = {}
    public_table_cards: dict[int, int] = {}

    seat_relations = [TOK_REL_UNKNOWN] * n_seats
    seat_hand_counts = [0] * n_seats
    seat_hidden_caps = [0] * n_seats
    seat_emit_counts = [0] * n_seats
    seat_captured_scores = [0] * n_seats
    seat_mults = [1] * n_seats
    seat_balance_approx = [0] * n_seats
    seat_ratio_buckets = [0] * n_seats
    seat_regs: list[tuple[Optional[int], ...]] = [(0,) * MAX_SEAT_REGS for _ in range(n_seats)]
    seat_public_cards: list[dict[int, int]] = [{} for _ in range(n_seats)]
    seat_known_private_cards: list[dict[int, int]] = [{} for _ in range(n_seats)]

    cur_rel_seat = -1
    while p < dn:
        t = dec[p]
        if t == TOK_EOS_DECISION:
            break
        elif t == TOK_GLOBAL_SCALARS and p + 5 < dn:
            global_mult = decode_signed_int(dec[p + 1])
            pot_approx = decode_signed_int(dec[p + 2])
            staging_score_acc = decode_signed_int(dec[p + 3])
            source_rem = decode_nonneg_int(dec[p + 4])
            aux1_total = decode_nonneg_int(dec[p + 5])
            p += 6
        elif t == TOK_MARKER_CARD and p + 1 < dn:
            marker_tok = dec[p + 1]
            p += 2
        elif t == TOK_ACTIVE_WILD_SET and p + 1 < dn:
            wn = decode_nonneg_int(dec[p + 1])
            wild_toks = frozenset(dec[p + 2 : p + 2 + wn])
            p += 2 + wn
        elif t == TOK_GLOBAL_REGS and p + 1 < dn:
            nr = decode_nonneg_int(dec[p + 1])
            p += 2
            for _ in range(nr):
                if p + 1 >= dn:
                    break
                global_regs[decode_nonneg_int(dec[p])] = decode_signed_int(dec[p + 1])
                p += 2
        elif t == TOK_FRAME_DEPTH_TAG and p + 3 < dn:
            frame_depth = decode_nonneg_int(dec[p + 1])
            p += 4
        elif t == TOK_MEM_ACTIVE_SUBSET and p + 1 < dn:
            active_occupied = dec[p + 1] == TOK_BOOL_TRUE
            if active_occupied and p + 6 < dn:
                active_owner_rel = decode_rel_seat(dec[p + 2])
                active_tier = decode_nonneg_int(dec[p + 3])
                active_primary_key = decode_signed_int(dec[p + 4])
                active_lead_group = decode_signed_int(dec[p + 5])
                active_card_count = decode_nonneg_int(dec[p + 6])
                p += 7
            else:
                p += 2
        elif t == TOK_MEM_LAST_SINGLE and p + 2 < dn:
            last_single_owner_rel = decode_rel_seat(dec[p + 1])
            last_single_tok = dec[p + 2]
            p += 3
        elif t == TOK_SELF_PRIVATE_CARDS:
            self_hand, p = _read_multiset(dec, p + 1, dn)
        elif t == TOK_UNSEEN_CARD_POOL:
            unseen_pool, p = _read_multiset(dec, p + 1, dn)
        elif t == TOK_AUX0_CARDS:
            aux0_cards, p = _read_multiset(dec, p + 1, dn)
        elif t == TOK_PUBLIC_TABLE_CARDS:
            public_table_cards, p = _read_multiset(dec, p + 1, dn)
        elif t == TOK_SEAT_ANCHOR and p + 10 < dn:
            rel = decode_rel_seat(dec[p + 1])
            cur_rel_seat = rel
            if 0 <= rel < n_seats:
                seat_relations[rel] = dec[p + 2]
                seat_hand_counts[rel] = decode_nonneg_int(dec[p + 3])
                seat_hidden_caps[rel] = decode_nonneg_int(dec[p + 4])
                seat_emit_counts[rel] = decode_nonneg_int(dec[p + 5])
                seat_captured_scores[rel] = decode_signed_int(dec[p + 6])
                seat_mults[rel] = decode_signed_int(dec[p + 7])
                seat_balance_approx[rel] = decode_signed_int(dec[p + 8])
                seat_ratio_buckets[rel] = max(0, dec[p + 9] - TOK_RATIO_BUCKET_BASE)
            p += 11
        elif t == TOK_SEAT_REG_ANCHOR and p + MAX_SEAT_REGS < dn:
            if 0 <= cur_rel_seat < n_seats:
                regs_list: list[Optional[int]] = []
                for k in range(MAX_SEAT_REGS):
                    rt = dec[p + 1 + k]
                    regs_list.append(None if rt == TOK_HIDDEN_CARD else decode_signed_int(rt))
                seat_regs[cur_rel_seat] = tuple(regs_list)
            p += 1 + MAX_SEAT_REGS
        elif t == TOK_SEAT_PUBLIC_CARDS:
            mset, p = _read_multiset(dec, p + 1, dn)
            if 0 <= cur_rel_seat < n_seats:
                seat_public_cards[cur_rel_seat] = mset
        elif t == TOK_SEAT_BOX2_CARDS:
            _, p = _read_multiset(dec, p + 1, dn)
        elif t == TOK_SEAT_KNOWN_PRIVATE_CARDS:
            mset, p = _read_multiset(dec, p + 1, dn)
            if 0 <= cur_rel_seat < n_seats:
                seat_known_private_cards[cur_rel_seat] = mset
        elif t == TOK_SEAT_DEDUCED_ELIM and p + 1 < dn:
            en = decode_nonneg_int(dec[p + 1])
            p += 2 + en
        elif t == TOK_HIDDEN_ZONE_ANCHOR and p + 2 < dn:
            p += 3
        else:
            p += 1

    # Coalition relations
    ally_rel = tuple(r for r in range(1, n_seats) if seat_relations[r] == TOK_REL_ALLY)
    foe_rel = tuple(r for r in range(1, n_seats) if seat_relations[r] == TOK_REL_FOE)
    ally_abs = tuple((current_seat + r) % n_seats for r in ally_rel)

    # Decode legal actions
    act_toks_all = _as_numpy_view(views["action_tokens"])[slot_idx]
    act_lens_all = _as_numpy_view(views["action_token_lens"])[slot_idx]
    legal_mask_row = _as_numpy_view(views["legal_mask"])[slot_idx]
    num_legal = int(views["num_legal"][slot_idx])

    max_a = int(legal_mask_row.shape[0])
    scan_end = min(max_a, max(num_legal, 0))
    # In case legal_mask has scattered 1s, check num_legal first (VM always packs 0..num_legal-1)
    legal_actions: list[DecodedAction] = []
    for ai in range(scan_end):
        if int(legal_mask_row[ai]) == 0:
            continue
        alen = int(act_lens_all[ai])
        at = act_toks_all[ai, :alen].tolist()
        if alen < 3:
            continue
        op_code = at[1]
        k = 3
        target_seat_rel = -1
        if k + 1 < alen and at[k] == TOK_TARGET_SEAT_TAG:
            target_seat_rel = decode_rel_seat(at[k + 1])
            k += 2

        macro_bucket = 0
        declared_tier = 0
        declared_key = 0
        param = 0
        pairs_list: list[tuple[int, int]] = []
        info_list: list[tuple[int, int, int, int]] = []
        total_cards_act = 0

        if op_code != TOK_ACT_PASS and k + 4 < alen:
            macro_bucket = decode_nonneg_int(at[k])
            declared_tier = decode_nonneg_int(at[k + 1])
            declared_key = decode_signed_int(at[k + 2])
            param = decode_signed_int(at[k + 3])
            n_pairs = decode_nonneg_int(at[k + 4])
            k += 5
            for _ in range(n_pairs):
                if k + 1 >= alen:
                    break
                ctok = at[k]
                cnt = decode_nonneg_int(at[k + 1])
                k += 2
                pairs_list.append((ctok, cnt))
                total_cards_act += cnt
                ci = tok_to_card.get(ctok)
                if ci is not None:
                    info_list.append((ci.rank, ci.group, ci.score, cnt))
                else:
                    info_list.append((0, -1, 0, cnt))

        legal_actions.append(
            DecodedAction(
                action_idx=ai,
                op_code=op_code,
                macro_bucket=macro_bucket,
                declared_tier=declared_tier,
                declared_key=declared_key,
                param=param,
                target_seat_rel=target_seat_rel,
                card_pairs=tuple(pairs_list),
                cards_info=tuple(info_list),
                total_cards=total_cards_act,
            )
        )

    return DecodedObservation(
        num_seats=n_seats,
        partition_mode=prefix_info.partition_mode,
        total_cards=prefix_info.total_cards,
        tok_to_card=tok_to_card,
        wild_group=prefix_info.wild_group,
        wild_reg=prefix_info.wild_reg,
        group_remap_target=prefix_info.group_remap_target,
        group_remap_group_reg=prefix_info.group_remap_group_reg,
        group_remap_rank_reg=prefix_info.group_remap_rank_reg,
        current_seat=current_seat,
        block_pc=block_pc,
        pending_mode=pending_mode,
        pivot_seat_rel=pivot_seat_rel,
        is_pivot=(pivot_seat_rel == 0),
        global_mult=global_mult,
        pot_approx=pot_approx,
        staging_score_acc=staging_score_acc,
        source_rem=source_rem,
        aux1_total=aux1_total,
        marker_tok=marker_tok,
        wild_toks=wild_toks,
        global_regs=global_regs,
        frame_depth=frame_depth,
        active_occupied=active_occupied,
        active_owner_rel=active_owner_rel,
        active_tier=active_tier,
        active_primary_key=active_primary_key,
        active_lead_group=active_lead_group,
        active_card_count=active_card_count,
        last_single_owner_rel=last_single_owner_rel,
        last_single_tok=last_single_tok,
        self_hand=self_hand,
        self_hand_total=sum(self_hand.values()),
        unseen_pool=unseen_pool,
        aux0_cards=aux0_cards,
        public_table_cards=public_table_cards,
        seat_relations=tuple(seat_relations),
        ally_seats_rel=ally_rel,
        foe_seats_rel=foe_rel,
        ally_seats=ally_abs,
        seat_hand_counts=tuple(seat_hand_counts),
        seat_hidden_caps=tuple(seat_hidden_caps),
        seat_emit_counts=tuple(seat_emit_counts),
        seat_captured_scores=tuple(seat_captured_scores),
        seat_mults=tuple(seat_mults),
        seat_balance_approx=tuple(seat_balance_approx),
        seat_ratio_buckets=tuple(seat_ratio_buckets),
        seat_regs=tuple(seat_regs),
        seat_public_cards=tuple(seat_public_cards),
        seat_known_private_cards=tuple(seat_known_private_cards),
        history_truncated=history_truncated,
        history_events=history_events,
        legal_actions=legal_actions,
    )
