import {
  Cards,
  defineProgram,
  Flows,
  MarkerWild,
  Money,
  Pattern,
  Patterns,
  Transfers,
  Zone,
} from "../stdlib";

const cards = Cards.suitlessPoker({ copies: 4, jokers: true });

export default defineProgram({
  title: "欢乐斗地主·天地癞子 (54张 · 双点数百搭 · 软硬炸弹分档 · 超级加倍)",
  seats: 3,
  cards,
  partitionMode: "DynamicPivotVsRest",
  money: Money.ledger({
    initial: 3000,
    ante: 50,
    anteToPot: false,
    allowNegative: false,
    capWinByOwnMoney: true,
    maxPayout: 16000,
    multCap: 256,
  }),
  subsetPatterns: [
    // Core wild-enabled patterns: Single, Pair, Triplet, Triplet+1/+2, Straight, PairChain, TripletChain
    Patterns.single(17),
    Patterns.pair(15),
    Patterns.triplet(15),
    Patterns.tripletWithSingle(15),
    Patterns.tripletWithPair(15),
    Patterns.chain({ lenMin: 5, lenMax: 12, tupleSize: 1, maxRank: 14 }),
    Patterns.chain({ lenMin: 3, lenMax: 10, tupleSize: 2, maxRank: 14 }),
    Patterns.chain({ lenMin: 2, lenMax: 6, tupleSize: 3, maxRank: 14 }),
    // Winged multi-step & quad attachments use pure bases to avoid double-wild combinatorial blowup
    Pattern.adjacencyChain({
      name: "TripletChain+Singles",
      bucket: 9,
      lenMin: 2,
      lenMax: 6,
      tupleSize: 3,
      stepDelta: 1,
      maxRank: 14,
      allowWild: false,
      attach: "SinglePerStep",
    }),
    Pattern.adjacencyChain({
      name: "TripletChain+Pairs",
      bucket: 10,
      lenMin: 2,
      lenMax: 6,
      tupleSize: 3,
      stepDelta: 1,
      maxRank: 14,
      allowWild: false,
      attach: "PairPerStep",
    }),
    Pattern.adjacencyChain({
      name: "Quad+1+1",
      bucket: 11,
      lenMin: 1,
      lenMax: 1,
      tupleSize: 4,
      stepDelta: 0,
      maxRank: 15,
      allowWild: false,
      attach: "TwoSinglesTotal",
    }),
    Pattern.adjacencyChain({
      name: "Quad+2+2",
      bucket: 12,
      lenMin: 1,
      lenMax: 1,
      tupleSize: 4,
      stepDelta: 0,
      maxRank: 15,
      allowWild: false,
      attach: "TwoPairsTotal",
    }),
    // Soft bomb (with wild): tier = 2 - 1 = 1; Hard bomb (pure 4-of-a-kind): tier = 2
    Patterns.uniformScaleTier(4, 4, {
      maxRank: 15,
      tierBase: 2,
      wildTierOffset: 1,
      allowWild: true,
    }),
    // Rocket (Dual Joker): tier = 3 > Hard bomb (2) > Soft bomb (1)
    Patterns.exactCombo("DualJoker", 3, [
      [13, 1],
      [14, 1],
    ]),
  ],
  setup: Zone.setup({
    perSeat: 17,
    aux0Cards: 3,
    markerWild: MarkerWild.revealSourceTop(3, 15, true),
    initialActor: "Random",
  }),
  blocks: [
    Flows.auction1vRest("auction_grab", {
      maxLevel: 4,
      overbidScale: 2,
      exposeAux0Public: true,
      redealOnAllPassMax: 3,
      nextBlock: "multiplier_barrier",
    }),
    Flows.simultaneousMultipliers("multiplier_barrier", {
      options: [
        { scaleFactor: 1 },
        { scaleFactor: 2, minMoney: 800 },
        { scaleFactor: 4, minMoney: 2000 },
      ],
      nextBlock: "main_play_loop",
    }),
    Flows.climbingLoop("main_play_loop", {
      allowPass: true,
      scaleMinTier: 1,
      zeroEmitBonusScale: 2,
      singlePivotEmitBonusScale: 2,
      transfer: Transfers.pivotAsymmetric(100),
    }),
  ],
});
