// Universal Zero-Prior 7-Block RISC + 3-VPU Bytecode VM Compute Kernel (WGSL v1.3.0)
// Target Backend for Vulkan (Intel / AMD / NVIDIA / Adreno), Metal (Apple Silicon), and DX12.
//
// Unified 256-Block, 10-Seat, 128-Type, 384-Card Constant-Cache Interpreter:
// - Zero `loop_arch` approximations: executes actual compiled `CompiledBlock` bytecode from PC=0 to HALT.
// - Byte-packed `4xu8` private arrays (`deck[96]`, `hands[320]`, `pub_counts[32]`, `aux0_counts[32]`, `site_cards[32]`)
//   keep thread-private footprint smaller than v1.2.0 while scaling from 4 seats/128 blocks to 10 seats/254 blocks.
// - Exact zero-sum `Money` bilateral transfer matrix (`max_payout`, bankruptcy floor, anti-arbitrage own-money cap).

struct GpuRuleHeader {
    num_seats: u32,
    num_types: u32,
    total_cards: u32,
    deal_per_seat: u32,

    aux0_cards: u32,
    aux1_cards: u32,
    source_tail_reserve: u32,
    max_steps_guard: u32,

    partition_mode: u32,
    initial_actor_mode: u32,
    initial_actor_arg: u32,
    mult_cap: u32,

    init_money: i32,
    ante: i32,
    money_flags: u32,
    max_payout: i32,

    tier_scale_min_len: u32,
    batch_episodes: u32,
    base_seed_lo: u32,
    base_seed_hi: u32,

    num_cfg_blocks: u32,
    prior_order_len: u32,
    num_init_seat_vars: u32,
    num_subset_pats: u32,

    group_remap_target: i32,
    group_remap_regs: i32,
    group_remap_boosts: i32,
    rank_remap_packed: i32,

    wild_mode: u32,
    wild_arg0: i32,
    wild_arg1: i32,
    marker_wild_packed: u32,

    num_part_pats: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

struct GpuCardMeta {
    suit: i32,
    base_rank: i32,
    seq_coord0: i32,
    seq_coord1: i32,
    count_and_flags: u32,
    points: i32,
    attrs01: i32,
    attrs23: i32,
}

struct GpuEpisodeResult {
    steps: u32,
    winner_team: i32,
    seat0_money_delta: i32,
    net_sum_and_pot: i32,
}

struct GpuCfgOps {
    ops: array<vec4<i32>, 512>,
}

struct GpuSideTables {
    data: array<vec4<i32>, 256>,
}

@group(0) @binding(0) var<uniform> rule: GpuRuleHeader;
@group(0) @binding(1) var<storage, read> card_meta: array<GpuCardMeta, 128>;
@group(0) @binding(2) var<storage, read> deck_template: array<u32, 384>;
@group(0) @binding(3) var<storage, read_write> results: array<GpuEpisodeResult>;
@group(0) @binding(4) var<uniform> cfg_buf: GpuCfgOps;
@group(0) @binding(5) var<uniform> side_buf: GpuSideTables;

fn rng_next(state: ptr<function, vec2<u32>>) -> u32 {
    var x = (*state).x;
    var y = (*state).y;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    y = y * 1664525u + 1013904223u;
    (*state).x = x + y;
    (*state).y = y ^ x;
    return (*state).x;
}

fn rng_bounded(state: ptr<function, vec2<u32>>, bound: u32) -> u32 {
    if (bound <= 1u) {
        return 0u;
    }
    return rng_next(state) % bound;
}

// Byte-packed `deck[96]` (`384 x u8`) helpers
fn deck_get(deck: ptr<function, array<u32, 96>>, pos: u32) -> u32 {
    let w = pos >> 2u;
    let sh = (pos & 3u) * 8u;
    return ((*deck)[w] >> sh) & 0xFFu;
}

fn deck_set(deck: ptr<function, array<u32, 96>>, pos: u32, val: u32) {
    let w = pos >> 2u;
    let sh = (pos & 3u) * 8u;
    (*deck)[w] = ((*deck)[w] & ~(0xFFu << sh)) | ((val & 0xFFu) << sh);
}

// Byte-packed `hands[320]` (`10 seats x 128 card types x u8`) helpers
fn get_hand_count(hands: ptr<function, array<u32, 320>>, seat: u32, tid: u32) -> u32 {
    let idx = seat * 32u + (tid >> 2u);
    let sh = (tid & 3u) * 8u;
    return ((*hands)[idx] >> sh) & 0xFFu;
}

fn add_hand_count(hands: ptr<function, array<u32, 320>>, seat: u32, tid: u32, delta: i32) {
    let idx = seat * 32u + (tid >> 2u);
    let sh = (tid & 3u) * 8u;
    let cur = i32(((*hands)[idx] >> sh) & 0xFFu);
    let nxt = u32(clamp(cur + delta, 0, 255));
    (*hands)[idx] = ((*hands)[idx] & ~(0xFFu << sh)) | (nxt << sh);
}

// Byte-packed 128-type single-zone (`pub_counts[32]` / `aux0_counts[32]`) helpers
fn zone32_get(z: ptr<function, array<u32, 32>>, tid: u32) -> u32 {
    let idx = tid >> 2u;
    let sh = (tid & 3u) * 8u;
    return ((*z)[idx] >> sh) & 0xFFu;
}

fn zone32_add(z: ptr<function, array<u32, 32>>, tid: u32, delta: i32) {
    let idx = tid >> 2u;
    let sh = (tid & 3u) * 8u;
    let cur = i32(((*z)[idx] >> sh) & 0xFFu);
    let nxt = u32(clamp(cur + delta, 0, 255));
    (*z)[idx] = ((*z)[idx] & ~(0xFFu << sh)) | (nxt << sh);
}

// Byte-packed `site_cards[32]` (`128` physical sites: `0..63` = Board `Global(1)`, `64 + s*6 + k` = `SeatPublic[s][k]`; `255` = empty)
fn site_get(sites: ptr<function, array<u32, 32>>, idx_s: u32) -> u32 {
    let u = min(idx_s, 127u);
    let w = u >> 2u;
    let sh = (u & 3u) * 8u;
    return ((*sites)[w] >> sh) & 0xFFu;
}

fn site_set(sites: ptr<function, array<u32, 32>>, idx_s: u32, val: u32) {
    let u = min(idx_s, 127u);
    let w = u >> 2u;
    let sh = (u & 3u) * 8u;
    (*sites)[w] = ((*sites)[w] & ~(0xFFu << sh)) | ((val & 0xFFu) << sh);
}

fn card_col_val(tid: u32, col: i32) -> i32 {
    let m = card_meta[min(tid, 127u)];
    if (col == 0) { return (m.attrs01 << 16) >> 16; }
    if (col == 1) { return m.attrs01 >> 16; }
    if (col == 2) { return (m.attrs23 << 16) >> 16; }
    if (col == 3) { return m.attrs23 >> 16; }
    if (col == 4) { return m.suit; }
    if (col == 5) { return m.base_rank; }
    if (col == 6) { return m.points; }
    return 0;
}

fn card_eff_group_rank(tid: u32, regs: ptr<function, array<i32, 16>>) -> vec2<i32> {
    let m = card_meta[min(tid, 127u)];
    var rnk = m.base_rank;
    if (rule.rank_remap_packed >= 0) {
        let rr = u32(rule.rank_remap_packed & 15);
        let mapped = rule.rank_remap_packed >> 8;
        if (rnk == (*regs)[rr]) {
            rnk = mapped;
        }
    }
    if (rule.group_remap_target < 0) {
        return vec2<i32>(m.suit, rnk);
    }
    let tgt = rule.group_remap_target;
    if (m.suit == tgt) {
        return vec2<i32>(tgt, rnk);
    }
    let gr = rule.group_remap_regs & 0xFF;
    let lr = (rule.group_remap_regs >> 8) & 0xFF;
    let in_grp = (gr < 16) && ((*regs)[u32(gr)] >= 0) && (m.suit == (*regs)[u32(gr)]);
    let in_rnk = (lr < 16) && (m.base_rank == (*regs)[u32(lr)]);
    let grp_boost = rule.group_remap_boosts & 0x3FF;
    let lvl_base = (rule.group_remap_boosts >> 20) & 0x3FF;
    if (in_rnk) {
        return vec2<i32>(tgt, lvl_base + select(0, 1, in_grp));
    }
    if (in_grp) {
        return vec2<i32>(tgt, m.base_rank + grp_boost);
    }
    return vec2<i32>(m.suit, rnk);
}

fn mask128_has(mask: vec4<u32>, tid: u32) -> bool {
    let lane = tid >> 5u;
    let bit = 1u << (tid & 31u);
    if (lane == 0u) { return (mask.x & bit) != 0u; }
    if (lane == 1u) { return (mask.y & bit) != 0u; }
    if (lane == 2u) { return (mask.z & bit) != 0u; }
    return (mask.w & bit) != 0u;
}

fn side_mask128(slot: i32) -> vec4<u32> {
    let w = side_buf.data[240u + u32(clamp(slot, 0, 7))];
    return vec4<u32>(bitcast<u32>(w.x), bitcast<u32>(w.y), bitcast<u32>(w.z), bitcast<u32>(w.w));
}

fn graph_has_edge(u: u32, v: u32) -> bool {
    if (u >= 64u || v >= 64u) { return false; }
    let w = side_buf.data[u >> 1u];
    let lo = bitcast<u32>(select(w.z, w.x, (u & 1u) == 0u));
    let hi = bitcast<u32>(select(w.w, w.y, (u & 1u) == 0u));
    if (v < 32u) { return (lo & (1u << v)) != 0u; }
    return (hi & (1u << (v - 32u))) != 0u;
}

fn ray_step_site(u: u32, dir: u32) -> i32 {
    if (u >= 64u || dir >= 8u) { return -1; }
    let w = side_buf.data[32u + (u >> 1u)];
    let p0 = select(w.z, w.x, (u & 1u) == 0u);
    let p1 = select(w.w, w.y, (u & 1u) == 0u);
    let word = select(p1, p0, dir < 4u);
    let sh = (dir & 3u) * 8u;
    let raw_byte = (bitcast<u32>(word) >> sh) & 0xFFu;
    if (raw_byte >= 128u) { return -1; }
    return i32(raw_byte);
}

fn gpu_resolve_sr(code: i32, cur_s: u32, piv_s: u32, iter_s: u32, n_seats: u32, regs: ptr<function, array<i32, 16>>) -> u32 {
    if (code == 10) { return cur_s % n_seats; }
    if (code == 11) { return piv_s % n_seats; }
    if (code == 12) { return iter_s % n_seats; }
    if (code >= 20) {
        let rv = (*regs)[u32(clamp(code - 20, 0, 15))];
        return u32(((rv % i32(n_seats)) + i32(n_seats)) % i32(n_seats));
    }
    return u32(clamp(code, 0, i32(n_seats) - 1));
}

fn gpu_next_active_seat(from_s: u32, n_seats: u32, elim_mask: u32) -> u32 {
    let valid_m = ((1u << n_seats) - 1u) & ~elim_mask;
    if (valid_m == 0u) { return from_s % n_seats; }
    let hi = valid_m & ~((1u << ((from_s % n_seats) + 1u)) - 1u);
    return firstTrailingBit(select(valid_m, hi, hi != 0u));
}

fn gpu_next_unfinished_seat(from_s: u32, n_seats: u32, fin_mask: u32, elim_mask: u32) -> u32 {
    let valid_m = ((1u << n_seats) - 1u) & ~(fin_mask | elim_mask);
    if (valid_m == 0u) { return from_s % n_seats; }
    let hi = valid_m & ~((1u << ((from_s % n_seats) + 1u)) - 1u);
    return firstTrailingBit(select(valid_m, hi, hi != 0u));
}

fn gpu_ring_dist_ord(
    from_s: u32,
    to_s: u32,
    act_cnt: i32,
    act_ord: ptr<function, array<i32, 10>>,
    out_reg: u32,
    in_reg: u32,
    sregs: ptr<function, array<i32, 80>>
) -> i32 {
    if (from_s == to_s || act_cnt <= 1) { return 0; }
    let diff = abs((*act_ord)[from_s] - (*act_ord)[to_s]);
    var d = min(diff, act_cnt - diff);
    if (out_reg < 8u) { d = d + (*sregs)[from_s * 8u + out_reg]; }
    if (in_reg < 8u) { d = d + (*sregs)[to_s * 8u + in_reg]; }
    return max(1, d);
}

fn gpu_alu_bin(op_code: i32, lv: i32, rv: i32) -> i32 {
    if (op_code == 0) { return lv + rv; }
    if (op_code == 1) { return lv - rv; }
    if (op_code == 2) { return lv * rv; }
    if (op_code == 3) { return select(0, lv / rv, rv != 0); }
    if (op_code == 4) { return select(0, ((lv % rv) + abs(rv)) % abs(rv), rv != 0); }
    if (op_code == 5) { return min(lv, rv); }
    if (op_code == 6) { return max(lv, rv); }
    if (op_code == 7) { return lv & rv; }
    if (op_code == 8) { return lv | rv; }
    if (op_code == 9) { return select(0, 1, lv == rv); }
    if (op_code == 10) { return select(0, 1, lv > rv); }
    return select(0, 1, lv >= rv);
}

fn gpu_cmp(cmp_code: i32, lv: i32, rv: i32) -> bool {
    if (cmp_code == 0) { return lv == rv; }
    if (cmp_code == 1) { return lv != rv; }
    if (cmp_code == 2) { return lv < rv; }
    if (cmp_code == 3) { return lv <= rv; }
    if (cmp_code == 4) { return lv > rv; }
    return lv >= rv;
}

fn gpu_eval_cs(cs: i32, s: u32, regs: ptr<function, array<i32, 16>>, sregs: ptr<function, array<i32, 80>>) -> u32 {
    if (cs >= 200) { return u32(clamp((*sregs)[s * 8u + u32(min(7, cs - 200))], 0, 64)); }
    if (cs >= 100) { return u32(clamp((*regs)[u32(min(15, cs - 100))], 0, 64)); }
    return u32(clamp(cs, 0, 384));
}

// O(1) strictly loop-free BoxCount evaluator!
fn gpu_box_count(
    box_code: i32,
    cur_s: u32,
    piv_s: u32,
    iter_s: u32,
    n_seats: u32,
    stock_rem: u32,
    pub_tot: u32,
    aux0_rem: u32,
    aux1_rem: u32,
    regs: ptr<function, array<i32, 16>>,
    htot: ptr<function, array<u32, 10>>,
    sites: ptr<function, array<u32, 32>>
) -> i32 {
    if (box_code == 0) { return i32(stock_rem); }
    if (box_code == 1) { return i32(pub_tot); }
    if (box_code == 2) { return i32(aux0_rem); }
    if (box_code == 3) { return i32(aux1_rem); }
    if (box_code >= 100 && box_code < 200) {
        let s = gpu_resolve_sr(box_code - 100, cur_s, piv_s, iter_s, n_seats, regs);
        return i32((*htot)[s]);
    }
    if (box_code >= 200 && box_code < 300) {
        let s = gpu_resolve_sr(box_code - 200, cur_s, piv_s, iter_s, n_seats, regs);
        let b = 64u + s * 6u;
        return i32(
            select(0u, 1u, site_get(sites, b) < 128u) +
            select(0u, 1u, site_get(sites, b + 1u) < 128u) +
            select(0u, 1u, site_get(sites, b + 2u) < 128u) +
            select(0u, 1u, site_get(sites, b + 3u) < 128u) +
            select(0u, 1u, site_get(sites, b + 4u) < 128u) +
            select(0u, 1u, site_get(sites, b + 5u) < 128u)
        );
    }
    return 0;
}

// O(1) strictly loop-free VarOperand evaluator (safe for multi-call inlining in SPIR-V!)
fn gpu_eval_vo_fast(
    code: i32,
    cur_s: u32,
    piv_s: u32,
    iter_s: u32,
    n_seats: u32,
    redeals: u32,
    stock_rem: u32,
    pub_tot: u32,
    aux0_rem: u32,
    aux1_rem: u32,
    pot: i32,
    fin_mask: u32,
    elim_mask: u32,
    fin_cnt: u32,
    call_sp: u32,
    total_emits: u32,
    trick_state: vec4<i32>,
    intr_state: vec2<i32>,
    staging_pts: i32,
    last_act: vec4<i32>,
    regs: ptr<function, array<i32, 16>>,
    sregs: ptr<function, array<i32, 80>>,
    bal: ptr<function, array<i32, 10>>,
    smult: ptr<function, array<i32, 10>>,
    htot: ptr<function, array<u32, 10>>,
    teams: ptr<function, array<u32, 10>>,
    emits: ptr<function, array<u32, 10>>,
    cscores: ptr<function, array<i32, 10>>,
    forder: ptr<function, array<u32, 10>>,
    sites: ptr<function, array<u32, 32>>
) -> i32 {
    if (code < 900000) { return code; }
    if (code < 1001000) { return (*regs)[u32(clamp(code - 1000000, 0, 15))]; }
    if (code < 1002000) {
        let rem = code - 1001000;
        let s = gpu_resolve_sr(rem / 16, cur_s, piv_s, iter_s, n_seats, regs);
        let r = u32(clamp(rem % 16, 0, 7));
        return (*sregs)[s * 8u + r];
    }
    if (code < 1003000) { return (*bal)[gpu_resolve_sr(code - 1002000, cur_s, piv_s, iter_s, n_seats, regs)]; }
    if (code == 1003000) { return pot; }
    if (code == 1004000) { return i32(n_seats); }
    if (code < 1006000) { return i32(gpu_resolve_sr(code - 1005000, cur_s, piv_s, iter_s, n_seats, regs)); }
    if (code == 1006000) { return i32(redeals); }
    if (code == 1007000) { return last_act.x; }
    if (code == 1008000) { return last_act.y; }
    if (code == 1009000) { return last_act.z; }
    if (code == 1010000) { return last_act.w; }
    if (code < 1012000) {
        return gpu_box_count(code - 1011000, cur_s, piv_s, iter_s, n_seats, stock_rem, pub_tot, aux0_rem, aux1_rem, regs, htot, sites);
    }
    if (code < 1013000) { return i32((*teams)[gpu_resolve_sr(code - 1012000, cur_s, piv_s, iter_s, n_seats, regs)]); }
    if (code >= 1014000 && code < 1015000) { return i32((*emits)[gpu_resolve_sr(code - 1014000, cur_s, piv_s, iter_s, n_seats, regs)]); }
    if (code == 1015000) { return i32(total_emits - min(total_emits, (*emits)[piv_s])); }
    if (code == 1016000) { return i32(fin_cnt); }
    if (code == 1016500) {
        let valid_m = ((1u << n_seats) - 1u) & ~(fin_mask | elim_mask);
        return i32(countOneBits(valid_m));
    }
    if (code == 1017000) { return i32(call_sp); }
    if (code == 1018000) { return trick_state.x; }
    if (code == 1019000) { return intr_state.x; }
    if (code == 1019500) { return 0; }
    if (code < 1021000) {
        let rem = code - 1020000;
        let tr = (*regs)[u32(clamp(rem / 16, 0, 15))];
        if (tr < 0 || u32(tr) >= rule.num_types) { return -1; }
        return card_col_val(u32(tr), rem % 16);
    }
    if (code < 1022000) {
        let s = gpu_resolve_sr(code - 1021000, cur_s, piv_s, iter_s, n_seats, regs);
        return select(0, 1, (elim_mask & (1u << s)) == 0u);
    }
    if (code < 1023000) {
        let s = gpu_resolve_sr(code - 1022000, cur_s, piv_s, iter_s, n_seats, regs);
        return select(0, 1, (fin_mask & (1u << s)) != 0u);
    }
    if (code >= 1024000 && code < 1025000) {
        let s = gpu_resolve_sr(code - 1024000, cur_s, piv_s, iter_s, n_seats, regs);
        return i32(gpu_next_active_seat(s, n_seats, elim_mask));
    }
    if (code == 1025000) {
        return i32(countOneBits(((1u << n_seats) - 1u) & ~elim_mask));
    }
    if (code >= 1027000 && code < 1028000) { return (*smult)[gpu_resolve_sr(code - 1027000, cur_s, piv_s, iter_s, n_seats, regs)]; }
    if (code >= 1028000 && code < 1029000) { return (*cscores)[gpu_resolve_sr(code - 1028000, cur_s, piv_s, iter_s, n_seats, regs)]; }
    if (code == 1029000) { return staging_pts; }
    if (code >= 1031000 && code < 1032000) {
        let ord = u32(clamp(code - 1031000, 0, 9));
        if (ord < fin_cnt) { return i32((*forder)[ord]); }
        return -1;
    }
    if (code == 1032000) { return intr_state.y; }
    if (code == 1033000) { return trick_state.y; }
    if (code == 1034000) { return trick_state.z; }
    if (code == 1035000) { return trick_state.w; }
    return 0;
}

// Full VarOperand evaluator (called at ONLY ONE pre-decode site in `main()` -> zero SPIR-V loop bloat!)
fn gpu_eval_vo_full(
    code: i32,
    cur_s: u32,
    piv_s: u32,
    iter_s: u32,
    n_seats: u32,
    redeals: u32,
    stock_rem: u32,
    pub_tot: u32,
    aux0_rem: u32,
    aux1_rem: u32,
    pot: i32,
    fin_mask: u32,
    elim_mask: u32,
    fin_cnt: u32,
    call_sp: u32,
    total_emits: u32,
    trick_state: vec4<i32>,
    intr_state: vec2<i32>,
    staging_pts: i32,
    last_act: vec4<i32>,
    regs: ptr<function, array<i32, 16>>,
    sregs: ptr<function, array<i32, 80>>,
    bal: ptr<function, array<i32, 10>>,
    smult: ptr<function, array<i32, 10>>,
    htot: ptr<function, array<u32, 10>>,
    teams: ptr<function, array<u32, 10>>,
    emits: ptr<function, array<u32, 10>>,
    cscores: ptr<function, array<i32, 10>>,
    forder: ptr<function, array<u32, 10>>,
    hands: ptr<function, array<u32, 320>>,
    pub_c: ptr<function, array<u32, 32>>,
    aux0_c: ptr<function, array<u32, 32>>,
    sites: ptr<function, array<u32, 32>>
) -> i32 {
    if (code >= 1013000 && code < 1014000) {
        let s = gpu_resolve_sr(code - 1013000, cur_s, piv_s, iter_s, n_seats, regs);
        let g = (*teams)[s];
        var all_done = true;
        for (var i = 0u; i < n_seats; i = i + 1u) {
            if ((*teams)[i] == g && (fin_mask & (1u << i)) == 0u) { all_done = false; }
        }
        return select(0, 1, all_done || (fin_cnt + 1u >= n_seats));
    }
    if (code >= 1026000 && code < 1027000) {
        let grp = u32(clamp(code - 1026000, 0, 15));
        var gc = 0;
        for (var s = 0u; s < n_seats; s = s + 1u) {
            if ((elim_mask & (1u << s)) == 0u && (*teams)[s] == grp) { gc = gc + 1; }
        }
        return gc;
    }
    if (code >= 1030000 && code < 1031000) {
        let bc = code - 1030000;
        var pts = 0;
        if (bc == 2) {
            for (var t = 0u; t < rule.num_types; t = t + 1u) {
                pts = pts + i32(zone32_get(aux0_c, t)) * card_meta[t].points;
            }
        } else if (bc == 1) {
            for (var t = 0u; t < rule.num_types; t = t + 1u) {
                pts = pts + i32(zone32_get(pub_c, t)) * card_meta[t].points;
            }
        } else if (bc >= 100 && bc < 200) {
            let s = gpu_resolve_sr(bc - 100, cur_s, piv_s, iter_s, n_seats, regs);
            for (var t = 0u; t < rule.num_types; t = t + 1u) {
                pts = pts + i32(get_hand_count(hands, s, t)) * card_meta[t].points;
            }
        }
        return pts;
    }
    if (code >= 1040000) {
        let packed = code - 1040000;
        let bc = packed & 0x1FF;
        let col = (packed >> 9) & 7;
        let want = ((packed >> 12) & 0x7F) - 64;
        var cnt = 0;
        if (bc >= 100 && bc < 200) {
            let s = gpu_resolve_sr(bc - 100, cur_s, piv_s, iter_s, n_seats, regs);
            for (var t = 0u; t < rule.num_types; t = t + 1u) {
                let hc = get_hand_count(hands, s, t);
                if (hc > 0u && card_col_val(t, col) == want) { cnt = cnt + i32(hc); }
            }
        } else if (bc >= 200 && bc < 300) {
            let s = gpu_resolve_sr(bc - 200, cur_s, piv_s, iter_s, n_seats, regs);
            for (var k = 0u; k < 6u; k = k + 1u) {
                let st_tid = site_get(sites, 64u + s * 6u + k);
                if (st_tid < 128u && card_col_val(st_tid, col) == want) { cnt = cnt + 1; }
            }
        }
        return cnt;
    }
    return gpu_eval_vo_fast(
        code, cur_s, piv_s, iter_s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem,
        pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_state, intr_state,
        staging_pts, last_act, regs, sregs, bal, smult, htot, teams, emits, cscores, forder, sites
    );
}

// O(1) strictly loop-free single-destination register writeback!
fn gpu_write_dest_single(
    dest_enc: i32,
    actor: u32,
    piv_s: u32,
    n_seats: u32,
    val: i32,
    regs: ptr<function, array<i32, 16>>,
    sregs: ptr<function, array<i32, 80>>
) {
    if (dest_enc < 0 || dest_enc >= 1000) { return; }
    if (dest_enc < 100) {
        (*regs)[u32(clamp(dest_enc, 0, 15))] = val;
        return;
    }
    if (dest_enc < 200) {
        let r = u32(clamp(dest_enc - 100, 0, 7));
        (*sregs)[(actor % n_seats) * 8u + r] = val;
        return;
    }
    let rem = dest_enc - 200;
    let ds = gpu_resolve_sr(rem / 16, actor, piv_s, actor, n_seats, regs);
    let dr = u32(clamp(rem % 16, 0, 7));
    (*sregs)[ds * 8u + dr] = val;
}

// Universal 10-Seat Rank-1 Bilateral Zero-Sum Settlement (`SettleBilateral`)
// Matches `MoneyLedger::transfer_matrix` + `award_pot` with exact solvency & own-money caps!
fn gpu_settle_bilateral(
    bal: ptr<function, array<i32, 10>>,
    cap: ptr<function, array<i32, 10>>,
    delta: ptr<function, array<i32, 10>>,
    pot: ptr<function, i32>,
    sregs: ptr<function, array<i32, 80>>,
    n_seats: u32,
    wreg: u32,
    base_stake: i32,
    pair_equal: bool,
    award_pot: bool
) {
    var pos_s = array<u32, 10>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    var neg_s = array<u32, 10>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    var np = 0u;
    var nn = 0u;
    for (var s = 0u; s < n_seats; s = s + 1u) {
        let w = (*sregs)[s * 8u + wreg];
        if (w > 0) { pos_s[np] = s; np = np + 1u; }
        else if (w < 0) { neg_s[nn] = s; nn = nn + 1u; }
    }
    if (base_stake > 0 && np > 0u && nn > 0u) {
        var d = array<i32, 100>();
        for (var k = 0u; k < 100u; k = k + 1u) { d[k] = 0; }

        if (pair_equal && np == nn) {
            for (var i = 0u; i < nn; i = i + 1u) {
                let u = neg_s[i];
                let v = pos_s[i];
                let wu = -(*sregs)[u * 8u + wreg];
                let wv = (*sregs)[v * 8u + wreg];
                d[u * 10u + v] = min(max(0, base_stake * wu * wv), rule.max_payout);
            }
        } else {
            for (var i = 0u; i < nn; i = i + 1u) {
                let u = neg_s[i];
                let wu = -(*sregs)[u * 8u + wreg];
                for (var j = 0u; j < np; j = j + 1u) {
                    let v = pos_s[j];
                    let wv = (*sregs)[v * 8u + wreg];
                    d[u * 10u + v] = min(max(0, base_stake * wu * wv), rule.max_payout);
                }
            }
        }

        // Step B: Payer Solvency Protection (`!allow_negative`)
        if ((rule.money_flags & 1u) != 0u) {
            for (var i = 0u; i < n_seats; i = i + 1u) {
                var out_sum = 0;
                for (var j = 0u; j < n_seats; j = j + 1u) { out_sum = out_sum + d[i * 10u + j]; }
                let avail = max(0, (*bal)[i]);
                if (out_sum > avail) {
                    if (avail == 0) {
                        for (var j = 0u; j < n_seats; j = j + 1u) { d[i * 10u + j] = 0; }
                    } else {
                        var alloc = 0;
                        var best_j = 0u;
                        var best_rem = -1;
                        for (var j = 0u; j < n_seats; j = j + 1u) {
                            let val = d[i * 10u + j];
                            if (val > 0) {
                                let scaled = (val * avail) / out_sum;
                                let rem = (val * avail) % out_sum;
                                d[i * 10u + j] = scaled;
                                alloc = alloc + scaled;
                                if (rem > best_rem) { best_rem = rem; best_j = j; }
                            }
                        }
                        if (avail > alloc && best_rem >= 0) {
                            d[i * 10u + best_j] = d[i * 10u + best_j] + (avail - alloc);
                        }
                    }
                }
            }
        }

        // Step C: Payee Anti-Arbitrage Own-Money Cap (`cap_win_by_own_money`)
        if ((rule.money_flags & 2u) != 0u) {
            for (var j = 0u; j < n_seats; j = j + 1u) {
                var in_sum = 0;
                for (var i = 0u; i < n_seats; i = i + 1u) { in_sum = in_sum + d[i * 10u + j]; }
                let wcap = max(0, (*cap)[j]);
                if (in_sum > wcap) {
                    if (wcap == 0) {
                        for (var i = 0u; i < n_seats; i = i + 1u) { d[i * 10u + j] = 0; }
                    } else {
                        var alloc = 0;
                        var best_i = 0u;
                        var best_rem = -1;
                        for (var i = 0u; i < n_seats; i = i + 1u) {
                            let val = d[i * 10u + j];
                            if (val > 0) {
                                let scaled = (val * wcap) / in_sum;
                                let rem = (val * wcap) % in_sum;
                                d[i * 10u + j] = scaled;
                                alloc = alloc + scaled;
                                if (rem > best_rem) { best_rem = rem; best_i = i; }
                            }
                        }
                        if (wcap > alloc && best_rem >= 0) {
                            d[best_i * 10u + j] = d[best_i * 10u + j] + (wcap - alloc);
                        }
                    }
                }
            }
        }

        // Step D: Zero-sum bilateral commit
        for (var i = 0u; i < n_seats; i = i + 1u) {
            for (var j = 0u; j < n_seats; j = j + 1u) {
                let amt = d[i * 10u + j];
                if (amt > 0) {
                    (*bal)[i] = (*bal)[i] - amt;
                    (*delta)[i] = (*delta)[i] - amt;
                    (*bal)[j] = (*bal)[j] + amt;
                    (*delta)[j] = (*delta)[j] + amt;
                }
            }
        }
    }

    if (award_pot && (*pot) > 0 && np > 0u) {
        let share = (*pot) / i32(np);
        var rem = (*pot) % i32(np);
        for (var k = 0u; k < np; k = k + 1u) {
            let s = pos_s[k];
            let extra = select(0, 1, rem > 0);
            if (rem > 0) { rem = rem - 1; }
            let gain = share + extra;
            (*bal)[s] = (*bal)[s] + gain;
            (*delta)[s] = (*delta)[s] + gain;
        }
        (*pot) = 0;
    }
}

fn reg3_get(v: vec4<u32>, t: u32) -> u32 {
    let lane = t / 10u;
    let shift = (t % 10u) * 3u;
    if (lane == 0u) { return (v.x >> shift) & 7u; }
    if (lane == 1u) { return (v.y >> shift) & 7u; }
    if (lane == 2u) { return (v.z >> shift) & 7u; }
    return (v.w >> shift) & 7u;
}

fn reg3_sub(v: vec4<u32>, t: u32, amt: u32) -> vec4<u32> {
    let lane = t / 10u;
    let shift = (t % 10u) * 3u;
    let sub_val = amt << shift;
    var r = v;
    if (lane == 0u) { r.x = r.x - sub_val; }
    else if (lane == 1u) { r.y = r.y - sub_val; }
    else if (lane == 2u) { r.z = r.z - sub_val; }
    else { r.w = r.w - sub_val; }
    return r;
}

fn check_partition_tier_gpu(
    hands: ptr<function, array<u32, 320>>,
    seat: u32,
    extra_tid: i32,
    num_types: u32
) -> i32 {
    // Also check `DisjointDomainCover` / `CoverSetPlusOneDup` / `UniformPairs` from `side_buf[252..256]`
    let n_t = min(num_types, 40u);
    var packed = vec4<u32>(0u, 0u, 0u, 0u);
    var total = 0u;
    var odd_cnt = 0u;
    var pair_slots = 0u;
    var quad_slots = 0u;
    var isolated_nonseq = 0u;
    var pair_cand_mask_lo = 0u;
    var pair_cand_mask_hi = 0u;

    for (var t = 0u; t < num_types; t = t + 1u) {
        var c = get_hand_count(hands, seat, t);
        if (i32(t) == extra_tid) { c = c + 1u; }
        if (c > 0u) {
            total = total + c;
            if ((c & 1u) != 0u) { odd_cnt = odd_cnt + 1u; }
            if (c >= 2u) { pair_slots = pair_slots + 1u; }
            if (c >= 4u) { quad_slots = quad_slots + 1u; }
            if (t < 40u) {
                if (card_meta[t].seq_coord0 < 0 && (c == 1u || c == 4u)) {
                    isolated_nonseq = isolated_nonseq + 1u;
                }
                if (c >= 2u) {
                    if (t < 32u) { pair_cand_mask_lo = pair_cand_mask_lo | (1u << t); }
                    else { pair_cand_mask_hi = pair_cand_mask_hi | (1u << (t - 32u)); }
                }
                let lane = t / 10u;
                let shift = (t % 10u) * 3u;
                let bits = (min(c, 7u)) << shift;
                if (lane == 0u) { packed.x = packed.x | bits; }
                else if (lane == 1u) { packed.y = packed.y | bits; }
                else if (lane == 2u) { packed.z = packed.z | bits; }
                else { packed.w = packed.w | bits; }
            }
        }
    }

    for (var pi = 0u; pi < rule.num_part_pats; pi = pi + 1u) {
        let pp = side_buf.data[252u + pi];
        let pkind = pp.x;
        let ptier = max(1, pp.y);
        if (pkind == 1) {
            let need_pairs = u32(max(1, pp.z));
            let eff_pairs = pair_slots + select(0u, quad_slots, pp.w != 0);
            if (total == need_pairs * 2u && odd_cnt == 0u && eff_pairs >= need_pairs) {
                return ptier;
            }
        } else if (pkind == 2) {
            let req_mask = side_mask128(pp.z);
            let req_len = u32(max(1, pp.w));
            if (total == req_len + 1u) {
                var distinct_hit = 0u;
                var bad = false;
                for (var t = 0u; t < num_types; t = t + 1u) {
                    var c = get_hand_count(hands, seat, t);
                    if (i32(t) == extra_tid) { c = c + 1u; }
                    if (c > 0u) {
                        if (!mask128_has(req_mask, t)) { bad = true; break; }
                        distinct_hit = distinct_hit + 1u;
                    }
                }
                if (!bad && distinct_hit == req_len) { return ptier; }
            }
        } else if (pkind == 3) {
            let allow_mask = side_mask128(pp.z);
            let need_tot = u32(pp.w & 0xFF);
            let min_gap = (pp.w >> 8) & 0xFF;
            if (total == need_tot) {
                var ok_d = true;
                var prev_suit = -99;
                var prev_coord = -99;
                for (var t = 0u; t < num_types; t = t + 1u) {
                    var c = get_hand_count(hands, seat, t);
                    if (i32(t) == extra_tid) { c = c + 1u; }
                    if (c > 1u || (c == 1u && !mask128_has(allow_mask, t))) { ok_d = false; break; }
                    if (c == 1u && min_gap > 1 && card_meta[t].suit >= 0 && card_meta[t].seq_coord0 >= 0) {
                        if (card_meta[t].suit == prev_suit && (card_meta[t].seq_coord0 - prev_coord) < min_gap) {
                            ok_d = false; break;
                        }
                        prev_suit = card_meta[t].suit;
                        prev_coord = card_meta[t].seq_coord0;
                    }
                }
                if (ok_d) { return ptier; }
            }
        } else if (pkind == 0) {
            if (total >= 2u && ((total - 2u) % 3u) == 0u && isolated_nonseq == 0u) {
                for (var head = 0u; head < n_t; head = head + 1u) {
                    let has_pair = select(
                        (pair_cand_mask_hi & (1u << (head - 32u))) != 0u,
                        (pair_cand_mask_lo & (1u << head)) != 0u,
                        head < 32u
                    );
                    if (!has_pair) { continue; }
                    var work = reg3_sub(packed, head, 2u);
                    var ok = true;
                    for (var i = 0u; i < n_t; i = i + 1u) {
                        var ci = reg3_get(work, i);
                        if (ci >= 3u && pp.w != 0) {
                            work = reg3_sub(work, i, 3u);
                            ci = ci - 3u;
                        }
                        if (ci > 0u) {
                            let s_i = card_meta[i].suit;
                            let sc_i = card_meta[i].seq_coord0;
                            let grp_ok = s_i >= 0 && ((u32(pp.z) & (1u << u32(s_i))) != 0u);
                            if (grp_ok && sc_i >= 1 && (i + 2u) < n_t) {
                                if (card_meta[i + 1u].suit == s_i && card_meta[i + 2u].suit == s_i &&
                                    card_meta[i + 1u].seq_coord0 == sc_i + 1 && card_meta[i + 2u].seq_coord0 == sc_i + 2 &&
                                    reg3_get(work, i + 1u) >= ci && reg3_get(work, i + 2u) >= ci) {
                                    work = reg3_sub(work, i, ci);
                                    work = reg3_sub(work, i + 1u, ci);
                                    work = reg3_sub(work, i + 2u, ci);
                                } else { ok = false; break; }
                            } else { ok = false; break; }
                        }
                    }
                    if (ok) { return ptier; }
                }
            }
        }
    }
    return 0;
}

// Evaluates `QueryBestPattern(box_a U box_b)` returning `(best_tier << 12) + best_primary_key`
fn gpu_query_best_pattern(
    box_a: i32,
    box_b: i32,
    cur_s: u32,
    piv_s: u32,
    n_seats: u32,
    regs: ptr<function, array<i32, 16>>,
    hands: ptr<function, array<u32, 320>>,
    pub_c: ptr<function, array<u32, 32>>
) -> i32 {
    let sa = select(0u, gpu_resolve_sr(box_a - 100, cur_s, piv_s, cur_s, n_seats, regs), box_a >= 100 && box_a < 200);
    let use_ha = box_a >= 100 && box_a < 200;
    let use_pa = box_a == 1;
    let use_pb = box_b == 1;

    var rank_cnt = array<u32, 20>();
    var coord_mask = 0u;
    var suit_cmask = array<u32, 4>(0u, 0u, 0u, 0u);
    var best_r1 = -1;
    var best_r2_hi = -1;
    var best_r2_lo = -1;
    var best_r3 = -1;
    var best_r4 = -1;
    for (var k = 0u; k < 20u; k = k + 1u) { rank_cnt[k] = 0u; }

    for (var t = 0u; t < rule.num_types; t = t + 1u) {
        var c = 0u;
        if (use_ha) { c = c + get_hand_count(hands, sa, t); }
        if (use_pa || use_pb) { c = c + zone32_get(pub_c, t); }
        if (c == 0u) { continue; }
        let m = card_meta[t];
        let r = clamp(m.base_rank, 0, 19);
        rank_cnt[u32(r)] = rank_cnt[u32(r)] + c;
        if (m.seq_coord0 >= 0 && m.seq_coord0 < 31) {
            let b0 = 1u << u32(m.seq_coord0);
            coord_mask = coord_mask | b0;
            if (m.suit >= 0 && m.suit < 4) { suit_cmask[u32(m.suit)] = suit_cmask[u32(m.suit)] | b0; }
        }
        if (m.seq_coord1 >= 0 && m.seq_coord1 < 31) {
            let b1 = 1u << u32(m.seq_coord1);
            coord_mask = coord_mask | b1;
            if (m.suit >= 0 && m.suit < 4) { suit_cmask[u32(m.suit)] = suit_cmask[u32(m.suit)] | b1; }
        }
    }

    for (var r = 0; r < 20; r = r + 1) {
        let rc = rank_cnt[u32(r)];
        if (rc >= 1u) { best_r1 = r; }
        if (rc >= 2u) { best_r2_lo = best_r2_hi; best_r2_hi = r; }
        if (rc >= 3u) { best_r3 = r; }
        if (rc >= 4u) { best_r4 = r; }
    }

    var best_score = 0;
    for (var pi = 0u; pi < rule.num_subset_pats; pi = pi + 1u) {
        let p0 = side_buf.data[208u + pi * 2u];
        if (p0.x != 0) { continue; }
        let tier = p0.y;
        let lmin = p0.z & 0xFF;
        let tup = (p0.z >> 16) & 0xFF;
        let step_d = p0.w & 0xFF;
        let same_g = ((p0.w >> 9) & 1) != 0;
        let att = (p0.w >> 12) & 0xF;

        var hit_key = -1;
        if (lmin == 1 && step_d == 0) {
            if (tup == 4 && best_r4 >= 0) { hit_key = best_r4; }
            else if (tup == 3 && att == 3) {
                if (best_r3 >= 0 && (best_r2_lo >= 0 || (best_r2_hi >= 0 && best_r2_hi != best_r3))) {
                    hit_key = best_r3;
                }
            } else if (tup == 3 && att == 0 && best_r3 >= 0) { hit_key = best_r3; }
            else if (tup == 2 && att == 3 && best_r2_lo >= 0) { hit_key = best_r2_hi; }
            else if (tup == 2 && att == 0 && best_r2_hi >= 0) { hit_key = best_r2_hi; }
            else if (tup == 1 && best_r1 >= 0) { hit_key = best_r1; }
        } else if (lmin >= 3 && tup == 1 && step_d == 1) {
            let need_bits = (1u << u32(min(lmin, 16))) - 1u;
            if (same_g) {
                for (var g = 0u; g < 4u; g = g + 1u) {
                    let sm = suit_cmask[g];
                    for (var c_st = 1u; c_st + u32(lmin) <= 20u; c_st = c_st + 1u) {
                        if (((sm >> c_st) & need_bits) == need_bits) {
                            hit_key = max(hit_key, i32(c_st) + lmin - 1);
                        }
                    }
                }
            } else {
                for (var c_st = 1u; c_st + u32(lmin) <= 20u; c_st = c_st + 1u) {
                    if (((coord_mask >> c_st) & need_bits) == need_bits) {
                        hit_key = max(hit_key, i32(c_st) + lmin - 1);
                    }
                }
            }
        }
        if (hit_key >= 0) {
            best_score = max(best_score, (tier << 12) + hit_key);
        }
    }
    return best_score;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ep_idx = gid.x;
    if (ep_idx >= rule.batch_episodes) {
        return;
    }

    var rng = vec2<u32>(
        rule.base_seed_lo ^ (ep_idx * 747796405u + 2891336453u),
        rule.base_seed_hi ^ ((ep_idx + 1u) * 277803737u)
    );
    let _w = rng_next(&rng);

    let n_seats = clamp(rule.num_seats, 2u, 10u);
    let tot = min(rule.total_cards, 384u);

    // 1. Initialize First-Class `Money` Ledger + Opening Ante
    var money_bal: array<i32, 10>;
    var money_cap: array<i32, 10>;
    var money_delta: array<i32, 10>;
    var seat_mult: array<i32, 10>;
    var pot: i32 = 0;
    var rake_collected: i32 = 0;

    for (var s = 0u; s < 10u; s = s + 1u) {
        let init_b = select(rule.init_money, max(0, rule.init_money), (rule.money_flags & 1u) != 0u);
        money_bal[s] = select(0, init_b, s < n_seats);
        money_delta[s] = 0;
        seat_mult[s] = 1;
        if (s < n_seats && rule.ante > 0) {
            var paid = rule.ante;
            if ((rule.money_flags & 1u) != 0u) {
                paid = min(paid, max(0, money_bal[s]));
            }
            money_bal[s] = money_bal[s] - paid;
            money_delta[s] = money_delta[s] - paid;
            if ((rule.money_flags & 4u) != 0u) {
                pot = pot + paid;
            } else {
                rake_collected = rake_collected + paid;
            }
        }
        money_cap[s] = max(0, money_bal[s]);
    }

    // 2. Compact Byte-Packed Episode State
    var deck: array<u32, 96>;
    var hands: array<u32, 320>;
    var pub_counts: array<u32, 32>;
    var aux0_counts: array<u32, 32>;
    var site_cards: array<u32, 32>;
    var stage_xfer: array<u32, 16>;
    var stage_len: u32 = 0u;

    var hand_totals: array<u32, 10>;
    var team_id: array<u32, 10>;
    var emit_counts: array<u32, 10>;
    var captured_scores: array<i32, 10>;
    var finish_order: array<u32, 10>;
    var regs: array<i32, 16>;
    var seat_regs: array<i32, 80>;

    var cur_s: u32 = 0u;
    var piv_s: u32 = 0u;
    var mult: u32 = 1u;
    var steps: u32 = 0u;
    var redeals: u32 = 0u;
    var winner_team: i32 = -1;

    for (var redeal_iter = 0u; redeal_iter < 16u; redeal_iter = redeal_iter + 1u) {
        for (var i = 0u; i < 96u; i = i + 1u) { deck[i] = 0u; }
        for (var i = 0u; i < tot; i = i + 1u) { deck_set(&deck, i, deck_template[i]); }
        if (tot > 1u) {
            for (var i = tot - 1u; i > 0u; i = i - 1u) {
                let j = rng_bounded(&rng, i + 1u);
                let ti = deck_get(&deck, i);
                let tj = deck_get(&deck, j);
                deck_set(&deck, i, tj);
                deck_set(&deck, j, ti);
            }
        }
        for (var k = 0u; k < 320u; k = k + 1u) { hands[k] = 0u; }
        for (var k = 0u; k < 32u; k = k + 1u) {
            pub_counts[k] = 0u;
            aux0_counts[k] = 0u;
            site_cards[k] = 0xFFFFFFFFu;
        }
        stage_len = 0u;

        for (var row = 0u; row < 4u; row = row + 1u) {
            let ir = side_buf.data[64u + row];
            regs[row * 4u] = ir.x;
            regs[row * 4u + 1u] = ir.y;
            regs[row * 4u + 2u] = ir.z;
            regs[row * 4u + 3u] = ir.w;
        }
        for (var sr = 0u; sr < 80u; sr = sr + 1u) { seat_regs[sr] = 0; }
        for (var s = 0u; s < 10u; s = s + 1u) {
            hand_totals[s] = 0u;
            emit_counts[s] = 0u;
            captured_scores[s] = 0;
            finish_order[s] = 0u;
            seat_mult[s] = 1;
            if (rule.partition_mode == 1u) { team_id[s] = s & 1u; }
            else if (rule.partition_mode == 2u) { team_id[s] = 255u; }
            else { team_id[s] = s; }
        }
        mult = 1u;

        var stock_cur: u32 = 0u;
        for (var s = 0u; s < n_seats; s = s + 1u) {
            for (var c = 0u; c < rule.deal_per_seat; c = c + 1u) {
                if (stock_cur < tot) {
                    add_hand_count(&hands, s, deck_get(&deck, stock_cur), 1);
                    hand_totals[s] = hand_totals[s] + 1u;
                    stock_cur = stock_cur + 1u;
                }
            }
        }
        var aux0_rem = min(rule.aux0_cards, tot - stock_cur);
        for (var b = 0u; b < aux0_rem; b = b + 1u) {
            zone32_add(&aux0_counts, deck_get(&deck, stock_cur), 1);
            stock_cur = stock_cur + 1u;
        }
        let aux1_rem = min(rule.aux1_cards, tot - stock_cur);
        stock_cur = stock_cur + aux1_rem;
        var stock_end = tot - min(tot - stock_cur, rule.source_tail_reserve);
        var pub_tot: u32 = 0u;

        if (rule.initial_actor_mode == 1u) {
            cur_s = min(rule.initial_actor_arg, n_seats - 1u);
        } else if (rule.initial_actor_mode == 2u) {
            cur_s = 0u;
            let hcid = min(rule.initial_actor_arg, 127u);
            for (var s = 0u; s < n_seats; s = s + 1u) {
                if (get_hand_count(&hands, s, hcid) > 0u) { cur_s = s; break; }
            }
        } else {
            cur_s = rng_bounded(&rng, n_seats);
        }
        piv_s = cur_s;

        for (var iv = 0u; iv < rule.num_init_seat_vars; iv = iv + 1u) {
            let spec_iv = side_buf.data[71u + iv];
            let tc = spec_iv.x;
            let srg = u32(clamp(spec_iv.y, 0, 7));
            for (var s = 0u; s < n_seats; s = s + 1u) {
                var hit = tc == 0;
                if (tc >= 100 && tc < 200) { hit = s == gpu_resolve_sr(tc - 100, cur_s, piv_s, s, n_seats, &regs); }
                else if (tc >= 200) { hit = s != gpu_resolve_sr(tc - 200, cur_s, piv_s, s, n_seats, &regs); }
                if (hit) { seat_regs[s * 8u + srg] = spec_iv.z; }
            }
        }

        // Runtime VM status registers
        var fin_mask: u32 = 0u;
        var elim_mask: u32 = 0u;
        var fin_cnt: u32 = 0u;
        var total_emits: u32 = 0u;
        var staging_pts: i32 = 0;
        var locked_mask = vec4<u32>(0u, 0u, 0u, 0u);
        var last_act = vec4<i32>(0, i32(cur_s), 0, 0);

        // Subset / Climbing active table slot
        var sub_occupied = false;
        var sub_owner: u32 = cur_s;
        var sub_tier: u32 = 0u;
        var sub_key: i32 = -999;
        var sub_mult_req: u32 = 1u;
        var passes: u32 = 0u;
        var ring_probe_tried = false;

        // Trick-taking runtime state
        var trick_plays: i32 = 0;
        var trick_lead_grp: i32 = -1;
        var trick_tup: i32 = 1;
        var trick_clen: i32 = 1;
        var trick_cards: u32 = 1u;
        var trick_best_s: u32 = cur_s;
        var trick_best_dom = false;
        var trick_best_k: i32 = -999;

        // Partition interrupt window state
        var intr_src_s: u32 = 0u;
        var intr_card_t: u32 = 0u;
        var intr_cand_mask: u32 = 0u;
        var intr_tiers: array<i32, 10>;

        // 8-level Bit-Packed Subroutine / Interrupt Call Stack (zero local array indexing!)
        var call_pc_lo: u32 = 0u;
        var call_pc_hi: u32 = 0u;
        var call_seat_pk: u32 = 0u;
        var call_sp: u32 = 0u;

        var pc: i32 = 0;
        var do_redeal = false;
        var halted = false;
        var zero_yield_budget: u32 = 0u;

        while (steps < rule.max_steps_guard && zero_yield_budget < 2048u) {
            if (pc < 0 || u32(pc) >= rule.num_cfg_blocks) {
                halted = true;
                break;
            }
            let w0 = cfg_buf.ops[u32(pc) * 2u];
            let w1 = cfg_buf.ops[u32(pc) * 2u + 1u];
            let op_t = w0.x;
            let stock_rem = select(0u, stock_end - stock_cur, stock_end > stock_cur);
            let trick_vec = vec4<i32>(trick_plays, i32(trick_best_s), trick_tup, trick_clen);
            let intr_vec = vec2<i32>(i32(countOneBits(intr_cand_mask)), i32(intr_src_s));

            // Single shared full-operand pre-decode stage (1 call site -> zero SPIR-V loop duplication!)
            var pre_lv: i32 = 0;
            var pre_rv: i32 = 0;
            if ((op_t == 1 && w0.y == 5) || (op_t == 5 && w0.y == 5 && w0.z < 1000)) {
                let iter_ds = select(cur_s, gpu_resolve_sr((w0.z - 200) / 16, cur_s, piv_s, cur_s, n_seats, &regs), op_t == 5 && w0.z >= 200);
                for (var oi = 0u; oi < 2u; oi = oi + 1u) {
                    let vo_c = select(w1.y, w1.z, oi == 1u);
                    let ev_v = gpu_eval_vo_full(vo_c, cur_s, piv_s, iter_ds, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &hands, &pub_counts, &aux0_counts, &site_cards);
                    if (oi == 0u) { pre_lv = ev_v; } else { pre_rv = ev_v; }
                }
            }

            if (op_t == 1) {
                // GuardJump
                zero_yield_budget = zero_yield_budget + 1u;
                let gk = w0.y;
                var cond = false;
                if (gk == 0) { cond = i32(rule.prior_order_len) >= w1.x; }
                else if (gk == 1) { cond = regs[u32(clamp(w1.x, 0, 15))] >= w1.y; }
                else if (gk == 2) {
                    let gs = gpu_resolve_sr(w1.x, cur_s, piv_s, cur_s, n_seats, &regs);
                    cond = seat_regs[gs * 8u + u32(clamp(w1.y, 0, 7))] >= w1.z;
                }
                else if (gk == 3) {
                    cond = team_id[gpu_resolve_sr(w1.x, cur_s, piv_s, cur_s, n_seats, &regs)] ==
                           team_id[gpu_resolve_sr(w1.y, cur_s, piv_s, cur_s, n_seats, &regs)];
                }
                else if (gk == 4) {
                    let gs = gpu_resolve_sr(w1.x, cur_s, piv_s, cur_s, n_seats, &regs);
                    cond = i32(get_hand_count(&hands, gs, u32(clamp(w1.y, 0, 127)))) >= w1.z;
                }
                else if (gk == 14) {
                    let gs = gpu_resolve_sr(w1.x, cur_s, piv_s, cur_s, n_seats, &regs);
                    let gt = team_id[gs];
                    var sum_c = 0;
                    for (var s = 0u; s < n_seats; s = s + 1u) {
                        if (team_id[s] == gt) {
                            sum_c = sum_c + i32(get_hand_count(&hands, s, u32(clamp(w1.y, 0, 127))));
                        }
                    }
                    cond = sum_c >= w1.z;
                }
                else if (gk == 5) {
                    cond = gpu_cmp(w1.x, pre_lv, pre_rv);
                }
                else if (gk == 6) {
                    let sv = gpu_eval_vo_fast(w1.y, cur_s, piv_s, cur_s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards);
                    if (sv >= 0) {
                        var sidx = u32(sv);
                        if (w1.x >= 200 && w1.x < 300) {
                            let os = gpu_resolve_sr(w1.x - 200, cur_s, piv_s, cur_s, n_seats, &regs);
                            sidx = 64u + os * 6u + min(u32(sv), 5u);
                        }
                        cond = site_get(&site_cards, sidx) < 128u;
                    }
                }
                if (cond && w1.w >= 0) {
                    piv_s = gpu_resolve_sr(w1.w, cur_s, piv_s, cur_s, n_seats, &regs);
                    cur_s = piv_s;
                }
                pc = select(w0.w, w0.z, cond);
            } else if (op_t == 5) {
                // KeeperOp
                zero_yield_budget = zero_yield_budget + 1u;
                let sk = w0.y;
                if (sk == 0) { regs[u32(clamp(w0.z, 0, 15))] = w1.y; }
                else if (sk == 1) { let rg = u32(clamp(w0.z, 0, 15)); regs[rg] = regs[rg] + w1.y; }
                else if (sk == 2 || sk == 3) {
                    let srg = u32(clamp(w0.z, 0, 7));
                    let tc = w1.x;
                    for (var s = 0u; s < n_seats; s = s + 1u) {
                        var hit = tc == 0;
                        if (tc >= 100 && tc < 200) { hit = s == gpu_resolve_sr(tc - 100, cur_s, piv_s, s, n_seats, &regs); }
                        else if (tc >= 200) { hit = s != gpu_resolve_sr(tc - 200, cur_s, piv_s, s, n_seats, &regs); }
                        if (hit) {
                            let idx = s * 8u + srg;
                            seat_regs[idx] = select(w1.y, seat_regs[idx] + w1.y, sk == 3);
                        }
                    }
                } else if (sk == 5) {
                    if (w0.z >= 1000) {
                        var out_buf: array<i32, 10>;
                        var excl: i32 = -1;
                        var dr = 0u;
                        if (w0.z >= 1100) {
                            let rem = w0.z - 1100;
                            excl = i32(gpu_resolve_sr(rem / 16, cur_s, piv_s, cur_s, n_seats, &regs));
                            dr = u32(clamp(rem % 16, 0, 7));
                        } else {
                            dr = u32(clamp(w0.z - 1000, 0, 7));
                        }
                        for (var s = 0u; s < n_seats; s = s + 1u) {
                            out_buf[s] = 0;
                            if (i32(s) != excl) {
                                let lv_s = gpu_eval_vo_fast(w1.y, cur_s, piv_s, s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards);
                                let rv_s = gpu_eval_vo_fast(w1.z, cur_s, piv_s, s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards);
                                out_buf[s] = gpu_alu_bin(w1.x, lv_s, rv_s);
                            }
                        }
                        for (var s = 0u; s < n_seats; s = s + 1u) {
                            if (i32(s) != excl) { seat_regs[s * 8u + dr] = out_buf[s]; }
                        }
                    } else {
                        gpu_write_dest_single(w0.z, cur_s, piv_s, n_seats, gpu_alu_bin(w1.x, pre_lv, pre_rv), &regs, &seat_regs);
                    }
                } else if (sk == 6) {
                    let base_s = gpu_resolve_sr(w1.x, cur_s, piv_s, cur_s, n_seats, &regs);
                    cur_s = u32(((i32(base_s) + w0.z) % i32(n_seats) + i32(n_seats)) % i32(n_seats));
                } else if (sk == 7) {
                    let grp = u32(max(0, gpu_eval_vo_fast(w0.z, cur_s, piv_s, cur_s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards)));
                    let tc = w1.x;
                    for (var s = 0u; s < n_seats; s = s + 1u) {
                        var hit = tc == 0;
                        if (tc >= 100 && tc < 200) { hit = s == gpu_resolve_sr(tc - 100, cur_s, piv_s, s, n_seats, &regs); }
                        else if (tc >= 200) { hit = s != gpu_resolve_sr(tc - 200, cur_s, piv_s, s, n_seats, &regs); }
                        if (hit) {
                            team_id[s] = grp;
                            if (w1.y != 0) { piv_s = s; }
                        }
                    }
                } else if (sk == 8) {
                    let sv = gpu_eval_vo_fast(w1.x, cur_s, piv_s, cur_s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards);
                    let grp = u32(max(0, gpu_eval_vo_fast(w0.z, cur_s, piv_s, cur_s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards)));
                    if (sv >= 0 && u32(sv) < n_seats) {
                        let us = u32(sv);
                        team_id[us] = grp;
                        if (w1.y != 0) { piv_s = us; }
                    }
                } else if (sk == 9) {
                    let fv = max(1, gpu_eval_vo_fast(w1.y, cur_s, piv_s, cur_s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards));
                    if (w1.x >= 0) {
                        let ts = gpu_resolve_sr(w1.x, cur_s, piv_s, cur_s, n_seats, &regs);
                        seat_mult[ts] = select(seat_mult[ts] * fv, max(seat_mult[ts], fv), w0.z != 0);
                    } else {
                        mult = min(rule.mult_cap, u32(select(i32(mult) * fv, max(i32(mult), fv), w0.z != 0)));
                    }
                } else if (sk == 10) {
                    let fr = u32(clamp(w0.z, 0, 7));
                    for (var s = 0u; s < n_seats; s = s + 1u) {
                        seat_mult[s] = max(1, seat_regs[s * 8u + fr]);
                    }
                } else if (sk == 11) {
                    sub_occupied = false;
                    passes = 0u;
                    ring_probe_tried = false;
                    if (w0.z != 0) { cur_s = piv_s; }
                } else if (sk == 12) {
                    var found: i32 = -1;
                    let cid = u32(clamp(w0.z, 0, 127));
                    for (var s = 0u; s < n_seats; s = s + 1u) {
                        if (get_hand_count(&hands, s, cid) > 0u) { found = i32(s); break; }
                    }
                    gpu_write_dest_single(w1.x, cur_s, piv_s, n_seats, found, &regs, &seat_regs);
                } else if (sk == 13) {
                    let srg = u32(clamp(w1.x, 0, 7));
                    let mcode = w1.y;
                    let freg = w1.z;
                    var acc = select(0, select(2147483647, -2147483647, mcode == 1 || mcode == 4), mcode == 1 || mcode == 2 || mcode == 4);
                    var arg_s: i32 = 0;
                    var any_hit = false;
                    for (var s = 0u; s < n_seats; s = s + 1u) {
                        if (freg >= 0 && seat_regs[s * 8u + u32(freg)] == 0) { continue; }
                        let v = seat_regs[s * 8u + srg];
                        any_hit = true;
                        if (mcode == 0) { acc = acc + v; }
                        else if (mcode == 1) { acc = max(acc, v); }
                        else if (mcode == 2) { acc = min(acc, v); }
                        else if (mcode == 3) { if (v != 0) { acc = acc + 1; } }
                        else if (v > acc) { acc = v; arg_s = i32(s); }
                    }
                    let res_v = select(select(0, acc, any_hit), arg_s, mcode == 4);
                    gpu_write_dest_single(w0.z, cur_s, piv_s, n_seats, res_v, &regs, &seat_regs);
                } else if (sk == 14) {
                    // TransferMoneyVar (seat->seat, seat->pot, pot->seat)
                    var amt = max(0, gpu_eval_vo_fast(w1.z, cur_s, piv_s, cur_s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards));
                    if (amt > 0) {
                        let has_f = w1.x >= 0;
                        let has_t = w1.y >= 0;
                        if (has_f && has_t) {
                            let fs = gpu_resolve_sr(w1.x, cur_s, piv_s, cur_s, n_seats, &regs);
                            let ts = gpu_resolve_sr(w1.y, cur_s, piv_s, cur_s, n_seats, &regs);
                            if (fs != ts) {
                                amt = min(amt, rule.max_payout);
                                if ((rule.money_flags & 1u) != 0u) { amt = min(amt, max(0, money_bal[fs])); }
                                if ((rule.money_flags & 2u) != 0u) { amt = min(amt, max(0, money_cap[ts])); }
                                money_bal[fs] = money_bal[fs] - amt;
                                money_delta[fs] = money_delta[fs] - amt;
                                money_bal[ts] = money_bal[ts] + amt;
                                money_delta[ts] = money_delta[ts] + amt;
                            }
                        } else if (has_f && !has_t) {
                            let fs = gpu_resolve_sr(w1.x, cur_s, piv_s, cur_s, n_seats, &regs);
                            if ((rule.money_flags & 1u) != 0u) { amt = min(amt, max(0, money_bal[fs])); }
                            money_bal[fs] = money_bal[fs] - amt;
                            money_delta[fs] = money_delta[fs] - amt;
                            pot = pot + amt;
                        } else if (!has_f && has_t) {
                            let ts = gpu_resolve_sr(w1.y, cur_s, piv_s, cur_s, n_seats, &regs);
                            amt = min(amt, max(0, pot));
                            money_bal[ts] = money_bal[ts] + amt;
                            money_delta[ts] = money_delta[ts] + amt;
                            pot = pot - amt;
                        }
                    }
                } else if (sk == 15) {
                    // SettleBilateral
                    var u_stake = max(0, gpu_eval_vo_fast(w1.x, cur_s, piv_s, cur_s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards));
                    if ((w1.y & 1) != 0) { u_stake = u_stake * max(1, i32(mult)); }
                    gpu_settle_bilateral(
                        &money_bal, &money_cap, &money_delta, &pot, &seat_regs,
                        n_seats, u32(clamp(w0.z, 0, 7)), u_stake,
                        (w1.y & 2) != 0, (w1.y & 4) != 0
                    );
                } else if (sk == 16) {
                    let fs = gpu_resolve_sr(w0.z, cur_s, piv_s, cur_s, n_seats, &regs);
                    if ((fin_mask & (1u << fs)) == 0u && fin_cnt < n_seats) {
                        fin_mask = fin_mask | (1u << fs);
                        finish_order[fin_cnt] = fs;
                        fin_cnt = fin_cnt + 1u;
                    }
                } else if (sk == 17) {
                    let ts = gpu_resolve_sr(w0.z, cur_s, piv_s, cur_s, n_seats, &regs);
                    captured_scores[ts] = captured_scores[ts] + staging_pts;
                    staging_pts = 0;
                } else if (sk == 18) {
                    let base_s = select(cur_s, intr_src_s, w0.z != 0);
                    cur_s = gpu_next_unfinished_seat(base_s, n_seats, fin_mask, elim_mask);
                } else if (sk == 19) {
                    // RouteAfterSubsetEmit
                    let emitter = u32(clamp(last_act.y, 0, i32(n_seats) - 1));
                    let np_reg = w1.x;
                    let thresh = select(0u, u32(max(0, regs[u32(clamp(np_reg, 0, 15))])), np_reg >= 0 && emitter != piv_s);
                    if (hand_totals[emitter] <= thresh && (fin_mask & (1u << emitter)) == 0u) {
                        fin_mask = fin_mask | (1u << emitter);
                        if (fin_cnt < n_seats) { finish_order[fin_cnt] = emitter; fin_cnt = fin_cnt + 1u; }
                    }
                    let roff = w1.y;
                    if (roff > 0 && !ring_probe_tried) {
                        let opp = (emitter + u32(roff)) % n_seats;
                        if (((fin_mask | elim_mask) & (1u << opp)) == 0u) {
                            ring_probe_tried = true;
                            cur_s = opp;
                        } else {
                            cur_s = gpu_next_unfinished_seat(emitter, n_seats, fin_mask, elim_mask);
                        }
                    } else {
                        cur_s = gpu_next_unfinished_seat(emitter, n_seats, fin_mask, elim_mask);
                    }
                } else if (sk == 20) {
                    // AdvanceSubsetPass
                    let roff = w1.x;
                    if (roff > 0 && ring_probe_tried && passes == 1u) {
                        cur_s = gpu_next_unfinished_seat(sub_owner, n_seats, fin_mask, elim_mask);
                    } else {
                        var active_left = 0u;
                        let blk = fin_mask | elim_mask;
                        for (var s = 0u; s < n_seats; s = s + 1u) {
                            if ((blk & (1u << s)) == 0u) { active_left = active_left + 1u; }
                        }
                        let owner_done = (blk & (1u << sub_owner)) != 0u;
                        let need_p = select(max(1u, active_left - 1u), active_left, owner_done);
                        if (passes >= need_p) {
                            if (w0.z != 0) {
                                captured_scores[sub_owner] = captured_scores[sub_owner] + staging_pts;
                                staging_pts = 0;
                            }
                            sub_occupied = false;
                            passes = 0u;
                            ring_probe_tried = false;
                            if (!owner_done) {
                                cur_s = sub_owner;
                            } else {
                                // Partner inheritance or next unfinished
                                let o_team = team_id[sub_owner];
                                var partner = 99u;
                                for (var off = 1u; off < n_seats; off = off + 1u) {
                                    let cs = (sub_owner + off) % n_seats;
                                    if (team_id[cs] == o_team && (blk & (1u << cs)) == 0u) { partner = cs; break; }
                                }
                                cur_s = select(gpu_next_unfinished_seat(sub_owner, n_seats, fin_mask, elim_mask), partner, partner < n_seats);
                            }
                        } else {
                            cur_s = gpu_next_unfinished_seat(cur_s, n_seats, fin_mask, elim_mask);
                        }
                    }
                } else if (sk == 21) {
                    if (w0.z == 0) { locked_mask = side_mask128(w1.x); }
                } else if (sk == 22) {
                    let best_sc = gpu_query_best_pattern(w1.x, w1.y, cur_s, piv_s, n_seats, &regs, &hands, &pub_counts);
                    gpu_write_dest_single(w0.z, cur_s, piv_s, n_seats, best_sc, &regs, &seat_regs);
                } else if (sk == 23) {
                    let sv = gpu_eval_vo_fast(w1.x, cur_s, piv_s, cur_s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards);
                    var sidx = u32(clamp(sv, 0, 63));
                    if (w0.z >= 200 && w0.z < 300) {
                        let os = gpu_resolve_sr(w0.z - 200, cur_s, piv_s, cur_s, n_seats, &regs);
                        sidx = 64u + os * 6u + u32(clamp(sv, 0, 5));
                    }
                    let ptid = site_get(&site_cards, sidx);
                    let out_t = (w1.y << 16) >> 16;
                    let out_r = w1.y >> 16;
                    let out_g = (w1.z << 16) >> 16;
                    let out_s = w1.z >> 16;
                    var vt: i32 = -1; var vr: i32 = 0; var vg: i32 = -1; var vs: i32 = 0;
                    if (ptid < 128u) {
                        let gr = card_eff_group_rank(ptid, &regs);
                        vt = i32(ptid); vr = gr.y; vg = gr.x; vs = card_meta[ptid].points;
                    }
                    gpu_write_dest_single(out_t, cur_s, piv_s, n_seats, vt, &regs, &seat_regs);
                    gpu_write_dest_single(out_r, cur_s, piv_s, n_seats, vr, &regs, &seat_regs);
                    gpu_write_dest_single(out_g, cur_s, piv_s, n_seats, vg, &regs, &seat_regs);
                    gpu_write_dest_single(out_s, cur_s, piv_s, n_seats, vs, &regs, &seat_regs);
                } else if (sk == 24) {
                    if (w0.z != 0) { cur_s = piv_s; }
                    trick_plays = 0;
                    staging_pts = 0;
                    sub_occupied = false;
                } else if (sk == 25) {
                    captured_scores[trick_best_s] = captured_scores[trick_best_s] + staging_pts;
                    staging_pts = 0;
                    trick_plays = 0;
                    sub_occupied = false;
                    cur_s = trick_best_s;
                } else if (sk == 26) {
                    let es = gpu_resolve_sr(w0.z, cur_s, piv_s, cur_s, n_seats, &regs);
                    elim_mask = elim_mask | (1u << es);
                    for (var t = 0u; t < rule.num_types; t = t + 1u) {
                        let hc = get_hand_count(&hands, es, t);
                        if (hc > 0u) {
                            add_hand_count(&hands, es, t, -i32(hc));
                            zone32_add(&pub_counts, t, i32(hc));
                            pub_tot = pub_tot + hc;
                        }
                    }
                    hand_totals[es] = 0u;
                    for (var k = 0u; k < 6u; k = k + 1u) {
                        let eq_t = site_get(&site_cards, 64u + es * 6u + k);
                        if (eq_t < 128u) {
                            site_set(&site_cards, 64u + es * 6u + k, 255u);
                            zone32_add(&pub_counts, eq_t, 1);
                            pub_tot = pub_tot + 1u;
                        }
                    }
                } else if (sk == 27) {
                    intr_src_s = u32(clamp(last_act.y, 0, i32(n_seats) - 1));
                    intr_cand_mask = 0u;
                    let allow_trip = (w1.x & 2) != 0;
                    let allow_quad = (w1.x & 4) != 0;
                    for (var off = 1u; off < n_seats; off = off + 1u) {
                        let rs = (intr_src_s + off) % n_seats;
                        intr_tiers[rs] = 0;
                        if (((fin_mask | elim_mask) & (1u << rs)) != 0u) { continue; }
                        let hc_c = get_hand_count(&hands, rs, intr_card_t);
                        let wt = check_partition_tier_gpu(&hands, rs, i32(intr_card_t), rule.num_types);
                        intr_tiers[rs] = wt;
                        if (wt > 0 || (allow_quad && hc_c >= 3u && stock_cur < stock_end) || (allow_trip && hc_c >= 2u)) {
                            intr_cand_mask = intr_cand_mask | (1u << rs);
                        }
                    }
                } else if (sk == 28) {
                    if (w1.x != -999999) {
                        winner_team = gpu_eval_vo_fast(w1.x, cur_s, piv_s, cur_s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards);
                    }
                    halted = true;
                    break;
                }
                pc = w0.w;
            } else if (op_t == 6) {
                // MoveBox
                zero_yield_budget = zero_yield_budget + 1u;
                let fb = w0.y;
                let tb = w0.z;
                let fs_sel = w1.x & 0x3FF;
                let ts_sel = (w1.x >> 10) & 0x3FF;
                let max_cs = (w1.x >> 20) & 0x3FF;
                let roff = w1.y;
                let greg = (w1.z << 24) >> 24;
                let piv_code = (w1.z << 16) >> 24;
                let cap_items = gpu_eval_cs(max_cs, cur_s, &regs, &seat_regs);
                var last_moved_t: i32 = -1;

                if (fb >= 300 && roff != -999) {
                    // Flush staged simultaneous rotation items `(src_seat << 8) | tid`
                    for (var si = 0u; si < stage_len; si = si + 1u) {
                        let word = stage_xfer[si >> 1u];
                        let entry = (word >> ((si & 1u) * 16u)) & 0xFFFFu;
                        let src_seat = (entry >> 8u) & 0xFFu;
                        let tid = entry & 0xFFu;
                        let dst_seat = u32(((i32(src_seat) + roff) % i32(n_seats) + i32(n_seats)) % i32(n_seats));
                        add_hand_count(&hands, dst_seat, tid, 1);
                        hand_totals[dst_seat] = hand_totals[dst_seat] + 1u;
                        last_moved_t = i32(tid);
                    }
                    stage_len = 0u;
                } else if (fb == 2 && tb >= 100 && tb < 200) {
                    let dst_s = gpu_resolve_sr(tb - 100, cur_s, piv_s, cur_s, n_seats, &regs);
                    var taken = 0u;
                    for (var t = 0u; t < rule.num_types; t = t + 1u) {
                        let ac = zone32_get(&aux0_counts, t);
                        if (ac > 0u && taken < cap_items) {
                            let mv = min(ac, cap_items - taken);
                            zone32_add(&aux0_counts, t, -i32(mv));
                            add_hand_count(&hands, dst_s, t, i32(mv));
                            hand_totals[dst_s] = hand_totals[dst_s] + mv;
                            aux0_rem = aux0_rem - mv;
                            taken = taken + mv;
                            last_moved_t = i32(t);
                        }
                    }
                } else if (fb == 0) {
                    var taken = 0u;
                    while (taken < cap_items && stock_cur < stock_end) {
                        var pick_pos = stock_cur;
                        if (fs_sel == 2) {
                            stock_end = stock_end - 1u;
                            pick_pos = stock_end;
                        } else {
                            stock_cur = stock_cur + 1u;
                        }
                        let tid = deck_get(&deck, pick_pos);
                        last_moved_t = i32(tid);
                        if (tb >= 100 && tb < 200) {
                            let dst_s = gpu_resolve_sr(tb - 100, cur_s, piv_s, cur_s, n_seats, &regs);
                            add_hand_count(&hands, dst_s, tid, 1);
                            hand_totals[dst_s] = hand_totals[dst_s] + 1u;
                        } else if (tb == 1) {
                            zone32_add(&pub_counts, tid, 1);
                            pub_tot = pub_tot + 1u;
                        }
                        taken = taken + 1u;
                    }
                } else if ((fb == 1 || (fb >= 200 && fb < 300)) && (tb == 1 || (tb >= 200 && tb < 300))) {
                    var src_site = 0u;
                    if (fs_sel >= 300) { src_site = u32(clamp(regs[u32(clamp(fs_sel - 300, 0, 15))], 0, 63)); }
                    else if (fs_sel >= 100) { src_site = u32(clamp(fs_sel - 100, 0, 63)); }
                    if (fb >= 200) {
                        let fs_seat = gpu_resolve_sr(fb - 200, cur_s, piv_s, cur_s, n_seats, &regs);
                        if (fs_sel == 0) {
                            for (var k = 0u; k < 6u; k = k + 1u) {
                                if (site_get(&site_cards, 64u + fs_seat * 6u + k) < 128u) { src_site = 64u + fs_seat * 6u + k; break; }
                            }
                        } else {
                            src_site = 64u + fs_seat * 6u + min(src_site, 5u);
                        }
                    }
                    let ptid = site_get(&site_cards, src_site);
                    if (ptid < 128u) {
                        site_set(&site_cards, src_site, 255u);
                        last_moved_t = i32(ptid);
                        if (tb == 1 && ts_sel >= 100) {
                            var dst_site = 0u;
                            if (ts_sel >= 300) { dst_site = u32(clamp(regs[u32(clamp(ts_sel - 300, 0, 15))], 0, 63)); }
                            else { dst_site = u32(clamp(ts_sel - 100, 0, 63)); }
                            let old_t = site_get(&site_cards, dst_site);
                            if (old_t < 128u) { zone32_add(&pub_counts, old_t, 1); }
                            site_set(&site_cards, dst_site, ptid);
                        } else if (tb >= 200 && tb < 300) {
                            let ts_seat = gpu_resolve_sr(tb - 200, cur_s, piv_s, cur_s, n_seats, &regs);
                            var dst_k = 0u;
                            if (ts_sel >= 300) { dst_k = u32(clamp(regs[u32(clamp(ts_sel - 300, 0, 15))], 0, 5)); }
                            else if (ts_sel >= 100) { dst_k = u32(clamp(ts_sel - 100, 0, 5)); }
                            site_set(&site_cards, 64u + ts_seat * 6u + dst_k, ptid);
                        } else {
                            zone32_add(&pub_counts, ptid, 1);
                            pub_tot = pub_tot + 1u;
                        }
                    }
                }
                if (greg >= 0 && last_moved_t >= 0) {
                    regs[u32(min(15, greg))] = card_meta[u32(last_moved_t)].suit;
                }
                if (piv_code >= 0) {
                    piv_s = gpu_resolve_sr(piv_code, cur_s, piv_s, cur_s, n_seats, &regs);
                    cur_s = piv_s;
                }
                pc = w0.w;
            } else if (op_t == 7) {
                // RandomOp
                zero_yield_budget = zero_yield_budget + 1u;
                let rk = w0.y;
                if (rk == 3) {
                    redeals = redeals + 1u;
                    do_redeal = true;
                    break;
                } else if (rk == 1 || rk == 2) {
                    let span = u32(max(1, w1.z - w1.y + 1));
                    let rv = w1.y + i32(rng_bounded(&rng, span));
                    if (rk == 1) { regs[u32(clamp(w0.z, 0, 15))] = rv; }
                    else {
                        let gs = gpu_resolve_sr(w1.x, cur_s, piv_s, cur_s, n_seats, &regs);
                        seat_regs[gs * 8u + u32(clamp(w0.z, 0, 7))] = rv;
                    }
                } else if (rk == 4) {
                    // PermutePartitions
                    let rpacked = side_buf.data[248u + u32(clamp(w0.z, 0, 3))];
                    var roles: array<u32, 10>;
                    for (var s = 0u; s < n_seats; s = s + 1u) {
                        let rw = select(select(rpacked.z, rpacked.y, (s >> 2u) == 1u), rpacked.x, (s >> 2u) == 0u);
                        roles[s] = (bitcast<u32>(rw) >> ((s & 3u) * 8u)) & 0xFFu;
                    }
                    for (var i = n_seats - 1u; i > 0u; i = i - 1u) {
                        let j = rng_bounded(&rng, i + 1u);
                        let tmp = roles[i]; roles[i] = roles[j]; roles[j] = tmp;
                    }
                    for (var s = 0u; s < n_seats; s = s + 1u) {
                        team_id[s] = roles[s];
                        if (roles[s] == 0u) { piv_s = s; cur_s = s; }
                    }
                } else if (rk == 5) {
                    // DrawBox (with automatic discard->deck recycle!)
                    let fb = w0.z;
                    let tb = w1.x;
                    let cnt = u32(clamp(gpu_eval_vo_fast(w1.z, cur_s, piv_s, cur_s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards), 0, 64));
                    var last_t: i32 = -1;
                    for (var di = 0u; di < cnt; di = di + 1u) {
                        if (fb == 0) {
                            if (stock_cur >= stock_end && w1.y == 1 && pub_tot > 0u) {
                                // Recycle `pub_counts` back into `deck[0..rec_n]` & Fisher-Yates shuffle!
                                var rec_n = 0u;
                                for (var t = 0u; t < rule.num_types; t = t + 1u) {
                                    let pc_t = zone32_get(&pub_counts, t);
                                    if (pc_t > 0u) {
                                        zone32_add(&pub_counts, t, -i32(pc_t));
                                        for (var c_i = 0u; c_i < pc_t; c_i = c_i + 1u) {
                                            if (rec_n < 384u) { deck_set(&deck, rec_n, t); rec_n = rec_n + 1u; }
                                        }
                                    }
                                }
                                pub_tot = 0u;
                                if (rec_n > 1u) {
                                    for (var si = rec_n - 1u; si > 0u; si = si - 1u) {
                                        let sj = rng_bounded(&rng, si + 1u);
                                        let ti = deck_get(&deck, si);
                                        deck_set(&deck, si, deck_get(&deck, sj));
                                        deck_set(&deck, sj, ti);
                                    }
                                }
                                stock_cur = 0u;
                                stock_end = rec_n;
                            }
                            if (stock_cur >= stock_end) { break; }
                            let tid = deck_get(&deck, stock_cur);
                            stock_cur = stock_cur + 1u;
                            last_t = i32(tid);
                            if (tb >= 100 && tb < 200) {
                                let ds = gpu_resolve_sr(tb - 100, cur_s, piv_s, cur_s, n_seats, &regs);
                                add_hand_count(&hands, ds, tid, 1);
                                hand_totals[ds] = hand_totals[ds] + 1u;
                            } else if (tb == 1) {
                                zone32_add(&pub_counts, tid, 1);
                                pub_tot = pub_tot + 1u;
                            }
                        } else if (fb >= 100 && fb < 200) {
                            let ss = gpu_resolve_sr(fb - 100, cur_s, piv_s, cur_s, n_seats, &regs);
                            if (hand_totals[ss] == 0u) { break; }
                            var chosen: i32 = -1;
                            var seen = 0u;
                            for (var t = 0u; t < rule.num_types; t = t + 1u) {
                                let hc = get_hand_count(&hands, ss, t);
                                if (hc > 0u) {
                                    seen = seen + hc;
                                    if (rng_bounded(&rng, seen) < hc) { chosen = i32(t); }
                                }
                            }
                            if (chosen < 0) { break; }
                            let ut = u32(chosen);
                            add_hand_count(&hands, ss, ut, -1);
                            hand_totals[ss] = hand_totals[ss] - 1u;
                            last_t = chosen;
                            if (tb >= 100 && tb < 200) {
                                let ds = gpu_resolve_sr(tb - 100, cur_s, piv_s, cur_s, n_seats, &regs);
                                add_hand_count(&hands, ds, ut, 1);
                                hand_totals[ds] = hand_totals[ds] + 1u;
                            } else {
                                zone32_add(&pub_counts, ut, 1);
                                pub_tot = pub_tot + 1u;
                            }
                        }
                    }
                    gpu_write_dest_single(w1.w, cur_s, piv_s, n_seats, last_t, &regs, &seat_regs);
                }
                pc = w0.w;
            } else if (op_t == 8) {
                // PlayerSelect
                zero_yield_budget = 0u;
                let is_sim = (w0.y & 1) != 0;
                let extr = (w0.y >> 2) & 3;
                let act_sr = (w0.y >> 8) & 0xFF;
                let min_cs = w0.z & 0xFFFF;
                let max_cs = (w0.z >> 16) & 0xFFFF;
                let fb = w1.x;
                let tb = w1.y;
                let s_begin = select(gpu_resolve_sr(act_sr, cur_s, piv_s, cur_s, n_seats, &regs), 0u, is_sim);
                let s_end = select(s_begin + 1u, n_seats, is_sim);
                var last_t: i32 = -1;

                for (var s = s_begin; s < s_end; s = s + 1u) {
                    steps = steps + 1u;
                    let src_s = select(s, gpu_resolve_sr(fb - 100, s, piv_s, s, n_seats, &regs), fb >= 100 && fb < 200 && !is_sim);
                    let lo = min(hand_totals[src_s], gpu_eval_cs(min_cs, s, &regs, &seat_regs));
                    let hi = clamp(gpu_eval_cs(max_cs, s, &regs, &seat_regs), lo, hand_totals[src_s]);
                    let k_sel = lo + rng_bounded(&rng, (hi - lo) + 1u);
                    for (var pi = 0u; pi < k_sel; pi = pi + 1u) {
                        var chosen: i32 = -1;
                        if (extr != 0) {
                            var best_rk = select(99999, -99999, extr == 1);
                            for (var t = 0u; t < rule.num_types; t = t + 1u) {
                                if (get_hand_count(&hands, src_s, t) > 0u) {
                                    let rk = card_eff_group_rank(t, &regs).y;
                                    if ((extr == 1 && rk > best_rk) || (extr == 2 && rk < best_rk)) {
                                        best_rk = rk;
                                        chosen = i32(t);
                                    }
                                }
                            }
                        } else {
                            var seen = 0u;
                            for (var t = 0u; t < rule.num_types; t = t + 1u) {
                                let hc = get_hand_count(&hands, src_s, t);
                                if (hc > 0u) {
                                    seen = seen + hc;
                                    if (rng_bounded(&rng, seen) < hc) { chosen = i32(t); }
                                }
                            }
                        }
                        if (chosen < 0) { break; }
                        let ut = u32(chosen);
                        add_hand_count(&hands, src_s, ut, -1);
                        hand_totals[src_s] = hand_totals[src_s] - 1u;
                        last_t = chosen;
                        if (tb >= 300 && stage_len < 32u) {
                            let entry = ((src_s & 0xFFu) << 8u) | (ut & 0xFFu);
                            let sw = stage_len >> 1u;
                            let ssh = (stage_len & 1u) * 16u;
                            stage_xfer[sw] = (stage_xfer[sw] & ~(0xFFFFu << ssh)) | (entry << ssh);
                            stage_len = stage_len + 1u;
                        } else if (tb >= 100 && tb < 200) {
                            let dst_s = gpu_resolve_sr(tb - 100, s, piv_s, s, n_seats, &regs);
                            add_hand_count(&hands, dst_s, ut, 1);
                            hand_totals[dst_s] = hand_totals[dst_s] + 1u;
                        } else if (tb == 2) {
                            zone32_add(&aux0_counts, ut, 1);
                            aux0_rem = aux0_rem + 1u;
                        } else {
                            zone32_add(&pub_counts, ut, 1);
                            pub_tot = pub_tot + 1u;
                        }
                    }
                    last_act = vec4<i32>(2, i32(s), 0, i32(k_sel));
                }
                if (w1.z >= 0 && last_t >= 0) { regs[u32(min(15, w1.z))] = card_meta[u32(last_t)].suit; }
                if (w1.w >= 0) {
                    piv_s = gpu_resolve_sr(w1.w, cur_s, piv_s, cur_s, n_seats, &regs);
                    cur_s = piv_s;
                }
                pc = w0.w;
            } else if (op_t == 9) {
                // PlayerYield across all 8 domains & 3 schedules
                zero_yield_budget = 0u;
                let sched_k = w0.y & 0xF;
                let sched_sr = (w0.y >> 4) & 0xFF;
                let push_rpc = (w0.y >> 12) & 0xFF;
                let all_pass_pc = (w0.y >> 20) & 0xFF;
                let dom_k = w0.z;

                if (dom_k == 0) {
                    // DiscreteOptions
                    let opt_start = u32(w1.x & 0xFFF);
                    let opt_len = u32((w1.x >> 12) & 0xFF);
                    let allow_p = ((w1.x >> 20) & 1) != 0;
                    let icid = w1.y & 0xFF;
                    let icnt = u32((w1.y >> 8) & 0xFF);
                    let s_begin = select(gpu_resolve_sr(sched_sr, cur_s, piv_s, cur_s, n_seats, &regs), 0u, sched_k == 1);
                    let s_end = select(s_begin + 1u, n_seats, sched_k == 1);

                    for (var s = s_begin; s < s_end; s = s + 1u) {
                        if ((elim_mask & (1u << s)) != 0u) { continue; }
                        steps = steps + 1u;
                        var chosen_op = 0;
                        var chosen_p = 0;
                        var chosen_t = 0;

                        if (icid < 128 && icnt > 0u && get_hand_count(&hands, s, u32(icid)) >= icnt && opt_len > 0u) {
                            let top_o = side_buf.data[96u + opt_start + opt_len - 1u];
                            chosen_op = 1; chosen_p = top_o.x; chosen_t = top_o.y;
                        } else {
                            var seen_o = select(0u, 1u, allow_p);
                            for (var oi = 0u; oi < opt_len; oi = oi + 1u) {
                                let o = side_buf.data[96u + opt_start + oi];
                                var ok = money_bal[s] >= o.z;
                                if (ok && o.w != -999999) {
                                    let mv = gpu_eval_vo_fast(o.w, s, piv_s, s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards);
                                    ok = o.x > mv;
                                }
                                if (ok) {
                                    seen_o = seen_o + 1u;
                                    if (rng_bounded(&rng, seen_o) == 0u) {
                                        chosen_op = 1; chosen_p = o.x; chosen_t = o.y;
                                    }
                                }
                            }
                            if (seen_o == 0u && opt_len > 0u) {
                                let o0 = side_buf.data[96u + opt_start];
                                chosen_op = 1; chosen_p = o0.x; chosen_t = o0.y;
                            }
                        }
                        last_act = vec4<i32>(chosen_op, i32(s), chosen_t, chosen_p);
                        gpu_write_dest_single(w1.z, s, piv_s, n_seats, chosen_p, &regs, &seat_regs);
                        gpu_write_dest_single(w1.w, s, piv_s, n_seats, chosen_t, &regs, &seat_regs);
                    }
                    pc = w0.w;
                } else if (dom_k == 1) {
                    // IntRange (supports PriorityInterrupt + No-Limit Betting!)
                    let step_u = max(1, w1.z >> 1);
                    let allow_p = (w1.z & 1) != 0;
                    if (sched_k == 2) {
                        let orig = gpu_resolve_sr(sched_sr, cur_s, piv_s, cur_s, n_seats, &regs);
                        var winner_s = 99u;
                        var chosen_v = 0;
                        for (var off = 1u; off < n_seats; off = off + 1u) {
                            let rs = (orig + off) % n_seats;
                            if ((elim_mask & (1u << rs)) != 0u) { continue; }
                            steps = steps + 1u;
                            let lo = gpu_eval_vo_fast(w1.x, rs, piv_s, rs, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards);
                            let hi = gpu_eval_vo_fast(w1.y, rs, piv_s, rs, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards);
                            if (hi >= lo && rng_bounded(&rng, 2u) == 1u) {
                                let n_pts = u32(min(16, (hi - lo) / step_u + 1));
                                chosen_v = lo + i32(rng_bounded(&rng, n_pts)) * step_u;
                                winner_s = rs;
                                break;
                            }
                        }
                        if (winner_s < n_seats) {
                            if (push_rpc < 255 && call_sp < 8u) {
                                let rpc = u32(push_rpc);
                                if (call_sp < 4u) { let sh = call_sp * 8u; call_pc_lo = (call_pc_lo & ~(0xFFu << sh)) | (rpc << sh); }
                                else { let sh = (call_sp - 4u) * 8u; call_pc_hi = (call_pc_hi & ~(0xFFu << sh)) | (rpc << sh); }
                                let sh4 = call_sp * 4u;
                                call_seat_pk = (call_seat_pk & ~(15u << sh4)) | ((orig & 15u) << sh4);
                                call_sp = call_sp + 1u;
                            }
                            cur_s = winner_s;
                            last_act = vec4<i32>(1, i32(winner_s), 0, chosen_v);
                            gpu_write_dest_single(w1.w, winner_s, piv_s, n_seats, chosen_v, &regs, &seat_regs);
                            pc = w0.w;
                        } else {
                            last_act = vec4<i32>(0, i32(orig), 0, 0);
                            pc = all_pass_pc;
                        }
                    } else {
                        let s = gpu_resolve_sr(sched_sr, cur_s, piv_s, cur_s, n_seats, &regs);
                        steps = steps + 1u;
                        let lo = gpu_eval_vo_fast(w1.x, s, piv_s, s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards);
                        let hi = gpu_eval_vo_fast(w1.y, s, piv_s, s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards);
                        var chosen_op = 0;
                        var chosen_v = -1;
                        if (hi >= lo) {
                            let n_pts = u32(clamp((hi - lo) / step_u + 1, 1, 16));
                            let tot_c = n_pts + select(0u, 1u, allow_p);
                            let pick = rng_bounded(&rng, tot_c);
                            if (allow_p && pick == 0u) {
                                chosen_op = 0; chosen_v = -1;
                            } else {
                                let idx_p = select(pick, pick - 1u, allow_p);
                                chosen_op = 1;
                                chosen_v = select(lo + i32(idx_p) * step_u, hi, idx_p + 1u == n_pts);
                            }
                        }
                        last_act = vec4<i32>(chosen_op, i32(s), 0, chosen_v);
                        gpu_write_dest_single(w1.w, s, piv_s, n_seats, chosen_v, &regs, &seat_regs);
                        pc = w0.w;
                    }
                } else if (dom_k == 2) {
                    // BoardSite (Empty, Occupied, AdjacentAlongEdges, ReachableAlongGraph rays + hurdles!)
                    let bs0 = side_buf.data[80u + u32(clamp(w1.x, 0, 7)) * 2u];
                    let bs1 = side_buf.data[80u + u32(clamp(w1.x, 0, 7)) * 2u + 1u];
                    let s = gpu_resolve_sr(sched_sr, cur_s, piv_s, cur_s, n_seats, &regs);
                    steps = steps + 1u;

                    let sites_cap = u32(clamp(bs0.y, 1, 64));
                    let flags = bs0.z;
                    let f_kind = flags & 0xF;
                    let max_st = u32((flags >> 4) & 0x3F);
                    let hurdles_req = u32((flags >> 12) & 0xF);
                    let dest_occ = (flags >> 16) & 3;
                    let allow_p = ((flags >> 20) & 1) != 0;
                    let has_excl = ((bs0.x >> 16) & 1) != 0;
                    let excl_grp = select(-999, gpu_eval_vo_fast(bs1.z, s, piv_s, s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards), has_excl);

                    var reach_lo: u32 = 0u;
                    var reach_hi: u32 = 0u;
                    if (f_kind == 2 || f_kind == 3) {
                        let from_sv = gpu_eval_vo_fast(bs0.w, s, piv_s, s, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards);
                        if (from_sv >= 0 && u32(from_sv) < sites_cap) {
                            let u0 = u32(from_sv);
                            if (f_kind == 2) {
                                for (var v = 0u; v < sites_cap; v = v + 1u) {
                                    if (graph_has_edge(u0, v)) {
                                        if (v < 32u) { reach_lo = reach_lo | (1u << v); } else { reach_hi = reach_hi | (1u << (v - 32u)); }
                                    }
                                }
                            } else {
                                for (var dir = 0u; dir < 8u; dir = dir + 1u) {
                                    var cur_u = i32(u0);
                                    var h_seen = 0u;
                                    for (var st_i = 0u; st_i < max_st; st_i = st_i + 1u) {
                                        let nxt_u = ray_step_site(u32(cur_u), dir);
                                        if (nxt_u < 0 || u32(nxt_u) >= sites_cap) { break; }
                                        let occ_t = site_get(&site_cards, u32(nxt_u));
                                        let is_occ = occ_t < 128u;
                                        if (h_seen == hurdles_req) {
                                            if (u32(nxt_u) < 32u) { reach_lo = reach_lo | (1u << u32(nxt_u)); }
                                            else { reach_hi = reach_hi | (1u << (u32(nxt_u) - 32u)); }
                                        }
                                        if (is_occ) {
                                            h_seen = h_seen + 1u;
                                            if (h_seen > hurdles_req) { break; }
                                        }
                                        cur_u = nxt_u;
                                    }
                                }
                            }
                        }
                    }

                    var chosen_site: i32 = -1;
                    var seen_s = select(0u, 1u, allow_p);
                    for (var su = 0u; su < sites_cap; su = su + 1u) {
                        let ptid = site_get(&site_cards, su);
                        let is_occ = ptid < 128u;
                        var ok = false;
                        if (f_kind == 0) { ok = !is_occ; }
                        else if (f_kind == 1) { ok = is_occ; }
                        else {
                            let r_hit = select((reach_hi & (1u << (su - 32u))) != 0u, (reach_lo & (1u << su)) != 0u, su < 32u);
                            let occ_ok = (dest_occ == 2) || (dest_occ == 0 && !is_occ) || (dest_occ == 1 && is_occ);
                            let grp_ok = !is_occ || !has_excl || (card_eff_group_rank(ptid, &regs).x != excl_grp);
                            ok = r_hit && occ_ok && grp_ok;
                        }
                        if (ok) {
                            seen_s = seen_s + 1u;
                            if (rng_bounded(&rng, seen_s) == 0u) { chosen_site = i32(su); }
                        }
                    }

                    if (chosen_site >= 0 && bs1.x >= 100 && bs1.x < 200) {
                        let src_s = gpu_resolve_sr(bs1.x - 100, s, piv_s, s, n_seats, &regs);
                        if (hand_totals[src_s] > 0u) {
                            var picked_t: i32 = -1;
                            var seen_c = 0u;
                            for (var t = 0u; t < rule.num_types; t = t + 1u) {
                                let hc = get_hand_count(&hands, src_s, t);
                                if (hc > 0u) {
                                    seen_c = seen_c + hc;
                                    if (rng_bounded(&rng, seen_c) < hc) { picked_t = i32(t); }
                                }
                            }
                            if (picked_t >= 0) {
                                add_hand_count(&hands, src_s, u32(picked_t), -1);
                                hand_totals[src_s] = hand_totals[src_s] - 1u;
                                let old_t = site_get(&site_cards, u32(chosen_site));
                                if (old_t < 128u) { zone32_add(&pub_counts, old_t, 1); pub_tot = pub_tot + 1u; }
                                site_set(&site_cards, u32(chosen_site), u32(picked_t));
                            }
                        }
                    }
                    last_act = vec4<i32>(select(0, 1, chosen_site >= 0), i32(s), 0, chosen_site);
                    gpu_write_dest_single(bs1.w, s, piv_s, n_seats, chosen_site, &regs, &seat_regs);
                    pc = w0.w;
                } else if (dom_k == 3) {
                    // VpuSubsetCompare
                    steps = steps + 1u;
                    let allow_p = w1.x != 0;
                    let collect_pts = w1.y != 0;
                    let htot_cur = hand_totals[cur_s];
                    var chosen_tid: i32 = -1;
                    var chosen_cnt: u32 = 0u;
                    var chosen_tier: u32 = 0u;
                    var chosen_key: i32 = -999;
                    var num_cands = 0u;

                    if (!sub_occupied) {
                        for (var t = 0u; t < rule.num_types; t = t + 1u) {
                            let c = get_hand_count(&hands, cur_s, t);
                            if (c == 0u) { continue; }
                            if (mask128_has(locked_mask, t) && c < htot_cur) { continue; }
                            let ep = card_eff_group_rank(t, &regs).y;
                            num_cands = num_cands + 1u;
                            if (rng_bounded(&rng, num_cands) == 0u) {
                                chosen_tid = i32(t);
                                chosen_cnt = c;
                                chosen_tier = select(0u, 1u + (c - rule.tier_scale_min_len), c >= rule.tier_scale_min_len);
                                chosen_key = ep;
                            }
                        }
                        if (chosen_tid < 0) {
                            for (var t = 0u; t < rule.num_types; t = t + 1u) {
                                let c = get_hand_count(&hands, cur_s, t);
                                if (c > 0u) {
                                    chosen_tid = i32(t); chosen_cnt = c;
                                    chosen_tier = select(0u, 1u, c >= rule.tier_scale_min_len);
                                    chosen_key = card_eff_group_rank(t, &regs).y;
                                    break;
                                }
                            }
                        }
                    } else {
                        if (allow_p) { num_cands = 1u; }
                        for (var t = 0u; t < rule.num_types; t = t + 1u) {
                            let c = get_hand_count(&hands, cur_s, t);
                            if (c == 0u) { continue; }
                            let is_locked = mask128_has(locked_mask, t);
                            let ep = card_eff_group_rank(t, &regs).y;
                            if (sub_tier == 0u && c >= sub_mult_req && ep > sub_key && (!is_locked || sub_mult_req == htot_cur)) {
                                num_cands = num_cands + 1u;
                                if (rng_bounded(&rng, num_cands) == 0u) {
                                    chosen_tid = i32(t);
                                    chosen_cnt = sub_mult_req;
                                    chosen_tier = 0u;
                                    chosen_key = ep;
                                }
                            } else if (c >= rule.tier_scale_min_len && (!is_locked || c == htot_cur)) {
                                let btier = 1u + (c - rule.tier_scale_min_len);
                                if (btier > sub_tier || (btier == sub_tier && ep > sub_key)) {
                                    num_cands = num_cands + 1u;
                                    if (rng_bounded(&rng, num_cands) == 0u) {
                                        chosen_tid = i32(t);
                                        chosen_cnt = c;
                                        chosen_tier = btier;
                                        chosen_key = ep;
                                    }
                                }
                            }
                        }
                    }

                    if (chosen_tid < 0) {
                        passes = passes + 1u;
                        last_act = vec4<i32>(0, i32(cur_s), 0, 0);
                    } else {
                        let ut = u32(chosen_tid);
                        add_hand_count(&hands, cur_s, ut, -i32(chosen_cnt));
                        hand_totals[cur_s] = hand_totals[cur_s] - chosen_cnt;
                        zone32_add(&pub_counts, ut, i32(chosen_cnt));
                        pub_tot = pub_tot + chosen_cnt;
                        emit_counts[cur_s] = emit_counts[cur_s] + 1u;
                        total_emits = total_emits + 1u;
                        if (collect_pts) {
                            staging_pts = staging_pts + card_meta[ut].points * i32(chosen_cnt);
                        }
                        sub_occupied = true;
                        sub_owner = cur_s;
                        sub_tier = chosen_tier;
                        sub_key = chosen_key;
                        sub_mult_req = chosen_cnt;
                        passes = 0u;
                        last_act = vec4<i32>(3, i32(cur_s), i32(chosen_tier), i32(chosen_cnt));
                    }
                    pc = w0.w;
                } else if (dom_k == 4) {
                    // VpuPartitionTurn
                    steps = steps + 1u;
                    let win_tier = check_partition_tier_gpu(&hands, cur_s, -1, rule.num_types);
                    if (win_tier > 0) {
                        last_act = vec4<i32>(5, i32(cur_s), win_tier, 0);
                    } else {
                        var self_quad: i32 = -1;
                        if (w1.x != 0 && stock_cur < stock_end) {
                            for (var t = 0u; t < rule.num_types; t = t + 1u) {
                                if (get_hand_count(&hands, cur_s, t) >= 4u) { self_quad = i32(t); break; }
                            }
                        }
                        if (self_quad >= 0) {
                            add_hand_count(&hands, cur_s, u32(self_quad), -4);
                            hand_totals[cur_s] = hand_totals[cur_s] - 4u;
                            last_act = vec4<i32>(4, i32(cur_s), 0, 0);
                        } else {
                            var disc_t = 0u;
                            var seen = 0u;
                            for (var t = 0u; t < rule.num_types; t = t + 1u) {
                                let hc = get_hand_count(&hands, cur_s, t);
                                if (hc > 0u) {
                                    seen = seen + hc;
                                    if (rng_bounded(&rng, seen) < hc) { disc_t = t; }
                                }
                            }
                            add_hand_count(&hands, cur_s, disc_t, -1);
                            hand_totals[cur_s] = hand_totals[cur_s] - 1u;
                            zone32_add(&pub_counts, disc_t, 1);
                            pub_tot = pub_tot + 1u;
                            intr_card_t = disc_t;
                            intr_src_s = cur_s;
                            last_act = vec4<i32>(2, i32(cur_s), 0, i32(disc_t));
                        }
                    }
                    pc = w0.w;
                } else if (dom_k == 5) {
                    // VpuPartitionClaim (PriorityInterrupt)
                    var best_s = 99u;
                    var best_op = 0;
                    var best_tier = 0;
                    var best_param = 0;
                    let allow_trip = (w1.y & 2) != 0;
                    let allow_quad = (w1.y & 4) != 0;

                    for (var off = 1u; off < n_seats; off = off + 1u) {
                        let rs = (intr_src_s + off) % n_seats;
                        if ((intr_cand_mask & (1u << rs)) == 0u) { continue; }
                        steps = steps + 1u;
                        let wt = intr_tiers[rs];
                        if (wt > 0) {
                            best_s = rs; best_op = 5; best_tier = wt; best_param = 1;
                            break;
                        }
                        let hc = get_hand_count(&hands, rs, intr_card_t);
                        if (best_op == 0 && allow_quad && hc >= 3u && stock_cur < stock_end && rng_bounded(&rng, 3u) == 0u) {
                            best_s = rs; best_op = 4; best_tier = 0; best_param = 3;
                        } else if (best_op == 0 && allow_trip && hc >= 2u && rng_bounded(&rng, 4u) == 0u) {
                            best_s = rs; best_op = 4; best_tier = 0; best_param = 2;
                        }
                    }
                    intr_cand_mask = 0u;
                    if (best_s < n_seats) {
                        if (best_op == 4) {
                            let rm = select(2, 3, best_param == 3);
                            add_hand_count(&hands, best_s, intr_card_t, -rm);
                            hand_totals[best_s] = hand_totals[best_s] - u32(rm);
                        }
                        cur_s = best_s;
                        last_act = vec4<i32>(best_op, i32(best_s), best_tier, best_param);
                        pc = w0.w;
                    } else {
                        last_act = vec4<i32>(0, i32(intr_src_s), 0, 0);
                        pc = all_pass_pc;
                    }
                } else if (dom_k == 6) {
                    // VpuGroupTrickPlay (mandatory group follow & dominant group evaluation)
                    steps = steps + 1u;
                    let dom_g = w1.x;
                    if (hand_totals[cur_s] == 0u) {
                        last_act = vec4<i32>(0, i32(cur_s), 0, 0);
                    } else if (trick_plays == 0) {
                        var chosen_t = 0u;
                        var chosen_k = 1u;
                        var seen = 0u;
                        for (var t = 0u; t < rule.num_types; t = t + 1u) {
                            let hc = get_hand_count(&hands, cur_s, t);
                            if (hc > 0u) {
                                seen = seen + 1u;
                                if (rng_bounded(&rng, seen) == 0u) {
                                    chosen_t = t;
                                    chosen_k = select(1u, 2u, hc >= 2u && rng_bounded(&rng, 2u) == 1u);
                                }
                            }
                        }
                        let gr = card_eff_group_rank(chosen_t, &regs);
                        add_hand_count(&hands, cur_s, chosen_t, -i32(chosen_k));
                        hand_totals[cur_s] = hand_totals[cur_s] - chosen_k;
                        staging_pts = staging_pts + card_meta[chosen_t].points * i32(chosen_k);
                        trick_plays = 1;
                        trick_lead_grp = gr.x;
                        trick_tup = i32(chosen_k);
                        trick_clen = 1;
                        trick_cards = chosen_k;
                        trick_best_s = cur_s;
                        trick_best_dom = gr.x == dom_g;
                        trick_best_k = gr.y;
                        last_act = vec4<i32>(3, i32(cur_s), i32(chosen_k), 1);
                        cur_s = (cur_s + 1u) % n_seats;
                    } else {
                        let req_k = min(trick_cards, hand_totals[cur_s]);
                        var same_g_avail = 0u;
                        var pair_t: i32 = -1;
                        for (var t = 0u; t < rule.num_types; t = t + 1u) {
                            let hc = get_hand_count(&hands, cur_s, t);
                            if (hc > 0u && card_eff_group_rank(t, &regs).x == trick_lead_grp) {
                                same_g_avail = same_g_avail + hc;
                                if (hc >= 2u) { pair_t = i32(t); }
                            }
                        }
                        if (req_k == 2u && pair_t >= 0) {
                            let ut = u32(pair_t);
                            let gr = card_eff_group_rank(ut, &regs);
                            add_hand_count(&hands, cur_s, ut, -2);
                            hand_totals[cur_s] = hand_totals[cur_s] - 2u;
                            staging_pts = staging_pts + card_meta[ut].points * 2;
                            let is_d = gr.x == dom_g;
                            if ((is_d && !trick_best_dom) || (is_d == trick_best_dom && gr.y > trick_best_k)) {
                                trick_best_s = cur_s; trick_best_dom = is_d; trick_best_k = gr.y;
                            }
                        } else {
                            var rem_k = req_k;
                            var single_t: i32 = -1;
                            // First drain mandatory `trick_lead_grp`
                            for (var t = 0u; t < rule.num_types; t = t + 1u) {
                                if (rem_k == 0u) { break; }
                                let hc = get_hand_count(&hands, cur_s, t);
                                if (hc > 0u && card_eff_group_rank(t, &regs).x == trick_lead_grp) {
                                    let mv = min(hc, rem_k);
                                    add_hand_count(&hands, cur_s, t, -i32(mv));
                                    hand_totals[cur_s] = hand_totals[cur_s] - mv;
                                    staging_pts = staging_pts + card_meta[t].points * i32(mv);
                                    single_t = i32(t);
                                    rem_k = rem_k - mv;
                                }
                            }
                            for (var t = 0u; t < rule.num_types; t = t + 1u) {
                                if (rem_k == 0u) { break; }
                                let hc = get_hand_count(&hands, cur_s, t);
                                if (hc > 0u) {
                                    let mv = min(hc, rem_k);
                                    add_hand_count(&hands, cur_s, t, -i32(mv));
                                    hand_totals[cur_s] = hand_totals[cur_s] - mv;
                                    staging_pts = staging_pts + card_meta[t].points * i32(mv);
                                    single_t = i32(t);
                                    rem_k = rem_k - mv;
                                }
                            }
                            if (req_k == 1u && single_t >= 0) {
                                let gr = card_eff_group_rank(u32(single_t), &regs);
                                let is_d = gr.x == dom_g;
                                if ((is_d && !trick_best_dom) || (gr.x == trick_lead_grp && !trick_best_dom && gr.y > trick_best_k) || (is_d && trick_best_dom && gr.y > trick_best_k)) {
                                    trick_best_s = cur_s; trick_best_dom = is_d; trick_best_k = gr.y;
                                }
                            }
                        }
                        trick_plays = trick_plays + 1;
                        last_act = vec4<i32>(3, i32(cur_s), 1, 1);
                        cur_s = (cur_s + 1u) % n_seats;
                    }
                    pc = w0.w;
                } else if (dom_k == 7) {
                    // BoxItemTarget (targeted item dispatch & priority-interrupt response prompts)
                    let bt0 = side_buf.data[128u + u32(clamp(w1.x, 0, 7)) * 2u];
                    let bt1 = side_buf.data[128u + u32(clamp(w1.x, 0, 7)) * 2u + 1u];
                    let allow_p = (bt0.z & 1) != 0;
                    let r_start = u32((bt0.z >> 4) & 0xFF);
                    let r_len = u32((bt0.z >> 12) & 0xFF);
                    let dcol = bt0.w;

                    if (sched_k == 2) {
                        // PriorityInterrupt response scan
                        let orig = gpu_resolve_sr(sched_sr, cur_s, piv_s, cur_s, n_seats, &regs);
                        let want = gpu_eval_vo_fast(bt1.x, orig, piv_s, orig, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards);
                        var resp_s = 99u;
                        var resp_t: i32 = -1;
                        for (var off = 0u; off < n_seats; off = off + 1u) {
                            let rs = (orig + off) % n_seats;
                            if ((elim_mask & (1u << rs)) != 0u) { continue; }
                            steps = steps + 1u;
                            for (var t = 0u; t < rule.num_types; t = t + 1u) {
                                if (get_hand_count(&hands, rs, t) > 0u && (dcol < 0 || want < 0 || card_col_val(t, dcol) == want)) {
                                    if (rng_bounded(&rng, 2u) == 1u) {
                                        resp_s = rs; resp_t = i32(t); break;
                                    }
                                }
                            }
                            if (resp_s < n_seats) { break; }
                        }
                        if (resp_s < n_seats && resp_t >= 0) {
                            add_hand_count(&hands, resp_s, u32(resp_t), -1);
                            hand_totals[resp_s] = hand_totals[resp_s] - 1u;
                            zone32_add(&pub_counts, u32(resp_t), 1);
                            pub_tot = pub_tot + 1u;
                            cur_s = resp_s;
                            last_act = vec4<i32>(3, i32(resp_s), 0, 0);
                            gpu_write_dest_single(bt1.y, resp_s, piv_s, n_seats, resp_t, &regs, &seat_regs);
                            gpu_write_dest_single(bt1.z, resp_s, piv_s, n_seats, i32(resp_s), &regs, &seat_regs);
                            pc = w0.w;
                        } else {
                            last_act = vec4<i32>(0, i32(orig), 0, 0);
                            pc = all_pass_pc;
                        }
                    } else {
                        let actor = gpu_resolve_sr(sched_sr, cur_s, piv_s, cur_s, n_seats, &regs);
                        steps = steps + 1u;
                        var chosen_card: i32 = -1;
                        var chosen_tgt: i32 = -1;
                        var chosen_sub: i32 = -1;
                        var chosen_ri: i32 = -1;
                        var seen_m = select(0u, 1u, allow_p);

                        if (dcol >= 0) {
                            let want = gpu_eval_vo_fast(bt1.x, actor, piv_s, actor, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards);
                            for (var t = 0u; t < rule.num_types; t = t + 1u) {
                                if (get_hand_count(&hands, actor, t) > 0u && (want < 0 || card_col_val(t, dcol) == want)) {
                                    seen_m = seen_m + 1u;
                                    if (rng_bounded(&rng, seen_m) == 0u) {
                                        chosen_card = i32(t);
                                        chosen_tgt = i32(actor);
                                    }
                                }
                            }
                        } else {
                            // O(N) active ring ordinal table -> O(1) loop-free pairwise distance!
                            var act_ord: array<i32, 10>;
                            var act_cnt: i32 = 0;
                            for (var s_o = 0u; s_o < n_seats; s_o = s_o + 1u) {
                                act_ord[s_o] = act_cnt;
                                if ((elim_mask & (1u << s_o)) == 0u) { act_cnt = act_cnt + 1; }
                            }
                            for (var t = 0u; t < rule.num_types; t = t + 1u) {
                                if (get_hand_count(&hands, actor, t) == 0u) { continue; }
                                for (var ri = 0u; ri < r_len; ri = ri + 1u) {
                                    let rl0 = side_buf.data[144u + (r_start + ri) * 2u];
                                    let rl1 = side_buf.data[144u + (r_start + ri) * 2u + 1u];
                                    if (rl0.x >= 0 && card_col_val(t, rl0.x) != rl0.y) { continue; }
                                    let ac_op = (rl1.x << 24) >> 24;
                                    if (ac_op >= 0) {
                                        let alv = gpu_eval_vo_fast(rl1.y, actor, piv_s, actor, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards);
                                        let arv = gpu_eval_vo_fast(rl1.z, actor, piv_s, actor, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards);
                                        if (!gpu_cmp(ac_op, alv, arv)) { continue; }
                                    }
                                    let rflags = rl0.z;
                                    let scope_other = (rflags & 1) != 0;
                                    let tcond_k = (rflags >> 2) & 0xF;
                                    let out_dreg = u32((rflags >> 12) & 0xF);
                                    let in_dreg = u32((rflags >> 16) & 0xF);
                                    let sub_reg = u32((rflags >> 20) & 0xF);
                                    let mdist = select(99, gpu_eval_vo_fast(rl0.w, actor, piv_s, actor, n_seats, redeals, stock_rem, pub_tot, aux0_rem, aux1_rem, pot, fin_mask, elim_mask, fin_cnt, call_sp, total_emits, trick_vec, intr_vec, staging_pts, last_act, &regs, &seat_regs, &money_bal, &seat_mult, &hand_totals, &team_id, &emit_counts, &captured_scores, &finish_order, &site_cards), rl0.w != -999999);

                                    for (var ts = 0u; ts < n_seats; ts = ts + 1u) {
                                        if ((elim_mask & (1u << ts)) != 0u) { continue; }
                                        if (scope_other && ts == actor) { continue; }
                                        if (!scope_other && ts != actor) { continue; }
                                        if (scope_other && gpu_ring_dist_ord(actor, ts, act_cnt, &act_ord, out_dreg, in_dreg, &seat_regs) > mdist) {
                                            continue;
                                        }
                                        if (tcond_k == 1) {
                                            let b_ts = 64u + ts * 6u;
                                            let has_any_eq = site_get(&site_cards, b_ts) < 128u || site_get(&site_cards, b_ts + 1u) < 128u ||
                                                             site_get(&site_cards, b_ts + 2u) < 128u || site_get(&site_cards, b_ts + 3u) < 128u ||
                                                             site_get(&site_cards, b_ts + 4u) < 128u || site_get(&site_cards, b_ts + 5u) < 128u;
                                            if (hand_totals[ts] == 0u && !has_any_eq) { continue; }
                                        } else if (tcond_k == 2 || tcond_k == 3) {
                                            let tc_sv = (rl1.x >> 8) & 0x1FF;
                                            var site_k = u32(clamp(tc_sv, 0, 5));
                                            if (tc_sv >= 200) { site_k = u32(clamp(regs[u32(clamp(tc_sv - 200, 0, 15))], 0, 5)); }
                                            else if (tc_sv >= 100) { site_k = u32(clamp(card_col_val(t, tc_sv - 100), 0, 5)); }
                                            let is_occ = site_get(&site_cards, 64u + ts * 6u + site_k) < 128u;
                                            if ((tcond_k == 2 && !is_occ) || (tcond_k == 3 && is_occ)) { continue; }
                                        }
                                        var sub_s: i32 = -1;
                                        if (sub_reg < 8u) {
                                            let sub_lim = max(1, seat_regs[ts * 8u + sub_reg]);
                                            for (var vs = 0u; vs < n_seats; vs = vs + 1u) {
                                                if (vs != ts && (elim_mask & (1u << vs)) == 0u &&
                                                    gpu_ring_dist_ord(ts, vs, act_cnt, &act_ord, out_dreg, in_dreg, &seat_regs) <= sub_lim) {
                                                    sub_s = i32(vs); break;
                                                }
                                            }
                                            if (sub_s < 0) { continue; }
                                        }
                                        seen_m = seen_m + 1u;
                                        if (rng_bounded(&rng, seen_m) == 0u) {
                                            chosen_card = i32(t);
                                            chosen_tgt = i32(ts);
                                            chosen_sub = sub_s;
                                            chosen_ri = i32(r_start + ri);
                                        }
                                    }
                                }
                            }
                        }

                        if (chosen_card >= 0) {
                            let ut = u32(chosen_card);
                            add_hand_count(&hands, actor, ut, -1);
                            hand_totals[actor] = hand_totals[actor] - 1u;
                            var placed_site = false;
                            if (chosen_ri >= 0) {
                                let rl0 = side_buf.data[144u + u32(chosen_ri) * 2u];
                                let rl1 = side_buf.data[144u + u32(chosen_ri) * 2u + 1u];
                                if (rl1.w >= 200 && rl1.w < 300) {
                                    let dsite_k = (rl0.z >> 6) & 0xF;
                                    let dsite_v = (rl1.x >> 18) & 0xFF;
                                    var sk = 0u;
                                    if (dsite_k == 3) { sk = u32(min(5, dsite_v)); }
                                    else if (dsite_k == 4) { sk = u32(clamp(card_col_val(ut, dsite_v), 0, 5)); }
                                    else if (dsite_k == 5) { sk = u32(clamp(regs[u32(min(15, dsite_v))], 0, 5)); }
                                    let dst_s = u32(clamp(chosen_tgt, 0, i32(n_seats) - 1));
                                    let old_eq = site_get(&site_cards, 64u + dst_s * 6u + sk);
                                    if (old_eq < 128u) { zone32_add(&pub_counts, old_eq, 1); pub_tot = pub_tot + 1u; }
                                    site_set(&site_cards, 64u + dst_s * 6u + sk, ut);
                                    placed_site = true;
                                }
                            }
                            if (!placed_site) {
                                zone32_add(&pub_counts, ut, 1);
                                pub_tot = pub_tot + 1u;
                            }
                            last_act = vec4<i32>(3, i32(actor), 0, chosen_sub);
                            gpu_write_dest_single(bt1.y, actor, piv_s, n_seats, chosen_card, &regs, &seat_regs);
                            gpu_write_dest_single(bt1.z, actor, piv_s, n_seats, chosen_tgt, &regs, &seat_regs);
                            gpu_write_dest_single(bt1.w, actor, piv_s, n_seats, chosen_sub, &regs, &seat_regs);
                        } else {
                            last_act = vec4<i32>(0, i32(actor), 0, -1);
                            gpu_write_dest_single(bt1.y, actor, piv_s, n_seats, -1, &regs, &seat_regs);
                        }
                        pc = w0.w;
                    }
                } else {
                    halted = true;
                    break;
                }
            } else if (op_t == 10) {
                // CallSub (8-level bit-packed scalar shift stack)
                zero_yield_budget = zero_yield_budget + 1u;
                if (call_sp < 8u) {
                    let rpc = u32(clamp(w0.w, 0, 255));
                    if (call_sp < 4u) {
                        let sh = call_sp * 8u;
                        call_pc_lo = (call_pc_lo & ~(0xFFu << sh)) | (rpc << sh);
                    } else {
                        let sh = (call_sp - 4u) * 8u;
                        call_pc_hi = (call_pc_hi & ~(0xFFu << sh)) | (rpc << sh);
                    }
                    let sv4 = select(15u, cur_s & 15u, w0.y != 0);
                    let sh4 = call_sp * 4u;
                    call_seat_pk = (call_seat_pk & ~(15u << sh4)) | (sv4 << sh4);
                    call_sp = call_sp + 1u;
                    pc = w0.z;
                } else {
                    pc = w0.w;
                }
            } else if (op_t == 11) {
                // RetSub
                zero_yield_budget = zero_yield_budget + 1u;
                if (call_sp > 0u) {
                    call_sp = call_sp - 1u;
                    let sv4 = (call_seat_pk >> (call_sp * 4u)) & 15u;
                    if (sv4 < 15u) { cur_s = sv4 % n_seats; }
                    if (call_sp < 4u) {
                        pc = i32((call_pc_lo >> (call_sp * 8u)) & 0xFFu);
                    } else {
                        pc = i32((call_pc_hi >> ((call_sp - 4u) * 8u)) & 0xFFu);
                    }
                } else {
                    pc = w0.z;
                }
            } else {
                halted = true;
                break;
            }
        }

        if (do_redeal) { continue; }
        break;
    }

    var net_sum: i32 = pot + rake_collected;
    for (var s = 0u; s < n_seats; s = s + 1u) {
        net_sum = net_sum + money_delta[s];
    }
    results[ep_idx] = GpuEpisodeResult(max(1u, steps), winner_team, money_delta[0], net_sum);
}
