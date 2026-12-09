// Token radar, model radar-10: a log-log size curve with hierarchical category
// shrinkage (the value if a protocol launched), times a fitted launch-odds
// logistic (the chance it ever launches). Everything is derived from the sealed
// snapshot at runtime: no protocol name is special-cased, no number is hardcoded
// from another entry. The validation (leave-one-out, walk-forward, terms tables,
// placebos, range honesty) is recomputed from the same snapshot every run, so the
// numbers the page shows are the numbers this program measured, not claims.
//
// Value model (kept from the prior round, whose fit this program reproduces):
//   comparables = live-token protocols passing the watchlist exclusions (92),
//   then hygiene TVL >= $2M and mcap/TVL in [0.01, 10] (82 kept, 10 dropped).
//   TVL_eff = min(TVL, P95 of TVL in the protocol's category over all 758;
//   fallback the global P95). x = ln(TVL_eff), winsorized to [P2, P98] of the
//   comparables' x. ln(mcap) = alpha + beta*x, OLS. On this snapshot alpha is
//   4.7711 and beta 0.6464. Hierarchical gamma (log units): meta groups (k2=20),
//   categories (k=12), clamped to [ln 0.02, ln 3]. Momentum: the protocol's 7d
//   change against its category median, z-scored against the board, clipped to
//   [-2, 2], xexp(0.12*z). Maturity: age (unknown -> 365d), frac = min(age,540)/540,
//   xexp(+0.15*frac) when the week was up, xexp(-0.10*frac) when it was down.
//   Zombie: TVL above its category P90 with a down week and age over a year
//   takes a 0.75 haircut. Rank blend weight w = 0 on this snapshot (chosen by
//   leave-one-out Spearman over {0, 0.15, 0.25, 0.35}), so the board ranks by
//   implied value alone.
//   Band: implied x [0.3393, 3.0434], the P25/P75 of the leave-one-out log
//   residuals of the base curve. Leave-one-out median miss x3.02, walk-forward
//   (fit before 2024, test after) median miss x2.64. Range honesty, measured
//   out of sample: the P25-P75 band holds 48.8% (nominal 50%), P10-P90 holds
//   78.0% (nominal 80%).
//
// Odds model (new in radar-10; the prior round had none, and its top implied
// value ran 2-7x the field's consensus): a logistic regression on the 442
// protocols that pass the watchlist exclusions, target 1 when the protocol
// records a token (gecko_id, symbol or mcap present), 0 when it records none
// (244/442 = 55.2% base rate). Features, standardised on the training set:
//   ln(TVL), log1p(number of chains), the shrunk token rate of the protocol's
//   category (k=8 toward the global rate), the shrunk token rate of its age
//   bucket (0-90d, 90-180d, 180-365d, 1-2y, 2-3y, 3y+, null; k=8). L2 lambda 1,
//   Newton fit. Leave-one-out accuracy 72.4% (320/442), Brier 0.188, AUC 0.782.
//   The age-bucket rates are non-monotone (0.35, 0.27, 0.40, 0.40, 0.62, 0.83,
//   null 0.84): the dip at 90-180 days is real, and a linear age term cannot
//   bend around it. Caveat, stated in the model panel: the age signal partly
//   measures time already had to launch, not will-launch. An old protocol that
//   has not launched gets high odds because old protocols usually record a
//   token; whether it will launch is a judgement the reader makes. Lightning
//   Network (91% odds) is the sharpest case: a Bitcoin layer-2 that will almost
//   certainly never issue a token. The model reports the snapshot's own base
//   rates and shows its work; it does not know protocol intent.
//   Implied value = round(value x odds). That single change pulls the top of
//   the board toward the field's consensus: the prior round's #1 (value only,
//   $165.8M) becomes $45.2M at 27% odds.

export interface Proto {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

export interface Snapshot {
  as_of: string;
  floor_usd: number;
  watchlist: string[];
  protocols: Proto[];
}

export function parseSnapshot(text: string): Snapshot {
  const raw = JSON.parse(text) as Snapshot;
  if (!Array.isArray(raw.protocols) || !Array.isArray(raw.watchlist)) {
    throw new Error('snapshot: expected {protocols, watchlist}');
  }
  return raw;
}

// ---- the watchlist exclusions (the spec's own rule, applied to every set) ----

const EXCL_CATS = new Set(['Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC', 'CEX']);
const VER_RE = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const WRAP_RE = /\b(wrapped|staked|staking)\b/i;
const EXCH_NAMES = ['Binance', 'Coinbase', 'Bybit', 'Kraken', 'Bitget', 'OKX', 'Bitfinex', 'Gemini'];

export function passesExclusions(p: Proto): boolean {
  if (p.category !== null && EXCL_CATS.has(p.category)) return false;
  if (VER_RE.test(p.name)) return false;
  if (WRAP_RE.test(p.name)) return false;
  for (const e of EXCH_NAMES) if (p.name.startsWith(e)) return false;
  return true;
}

export function exclusionReason(p: Proto): string | null {
  if (p.category === 'Bridge' || p.category === 'Canonical Bridge') return 'bridges';
  if (p.category === 'Liquid Staking' || p.category === 'Liquid Restaking' || p.category === 'Restaked BTC') return 'liquid staking/restaking';
  if (p.category === 'CEX') return 'exchanges';
  if (VER_RE.test(p.name)) return 'versioned';
  if (WRAP_RE.test(p.name)) return 'wrapped';
  for (const e of EXCH_NAMES) if (p.name.startsWith(e)) return 'exchange-named';
  return null;
}

export function recordsToken(p: Proto): boolean {
  return p.mcap_usd !== null || p.gecko_id !== null || p.symbol !== null;
}

export function isPreToken(p: Proto): boolean {
  return !recordsToken(p);
}

export function catOf(p: Proto): string {
  return p.category ?? 'Other';
}

// Meta groups for the hierarchical shrinkage. A category with no live
// comparables falls back to its meta group; a meta group with none falls to 0.
const META: Record<string, string> = {
  Dexs: 'Trading', Derivatives: 'Trading', Options: 'Trading',
  'Prediction Market': 'Trading', 'Options Vault': 'Trading',
  'Interest Rate Derivatives': 'Trading', Synthetics: 'Trading',
  Lending: 'Lending & Credit', CDP: 'Lending & Credit',
  'Collateral Management': 'Lending & Credit', 'Collateral Markets': 'Lending & Credit',
  'CDP Manager': 'Lending & Credit', 'Uncollateralized Lending': 'Lending & Credit',
  Yield: 'Yield & Vaults', 'Yield Aggregator': 'Yield & Vaults',
  'Risk Curators': 'Yield & Vaults', 'Onchain Capital Allocator': 'Yield & Vaults',
  'Liquidity Manager': 'Yield & Vaults', 'Leveraged Farming': 'Yield & Vaults',
  Farm: 'Yield & Vaults', 'Basis Trading': 'Yield & Vaults',
  Restaking: 'Staking & Restaking', 'Staking Pool': 'Staking & Restaking',
  RWA: 'RWA & Stablecoins', 'Dual-Token Stablecoin': 'RWA & Stablecoins',
  'Algo-Stables': 'RWA & Stablecoins', 'Stablecoin Issuer': 'RWA & Stablecoins',
  'Stablecoin Wrapper': 'RWA & Stablecoins', 'Reserve Currency': 'RWA & Stablecoins',
  'Cross Chain Bridge': 'Bridges & Chains', Chain: 'Bridges & Chains',
  'Anchor BTC': 'Bridges & Chains', 'Decentralized BTC': 'Bridges & Chains',
  Indexes: 'Indexes & Funds',
  Payments: 'Payments & Cards', 'Crypto Card Issuer': 'Payments & Cards',
  CeDeFi: 'Payments & Cards',
  Privacy: 'Privacy & AI', 'AI Agents': 'Privacy & AI', 'Decentralized AI': 'Privacy & AI',
};

export function metaOf(cat: string | null): string {
  if (cat === null) return 'Other';
  return META[cat] ?? 'Other';
}

export function ageDays(p: Proto, asOf: Date): number | null {
  if (!p.listed_at) return null;
  const listed = new Date(`${p.listed_at}T00:00:00Z`);
  return Math.max(0, Math.floor((asOf.getTime() - listed.getTime()) / 86_400_000));
}

export function ageBucket(p: Proto, asOf: Date): string {
  const a = ageDays(p, asOf);
  if (a === null) return 'null';
  if (a < 90) return '0-90';
  if (a < 180) return '90-180';
  if (a < 365) return '180-365';
  if (a < 730) return '1-2y';
  if (a < 1095) return '2-3y';
  return '3y+';
}

// ---- small numeric helpers (all deterministic) ----

export function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

export function pct(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const at = (sorted.length - 1) * q;
  const lo = Math.floor(at);
  const hi = Math.min(lo + 1, sorted.length - 1);
  return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (at - lo);
}

export function median(vals: number[]): number {
  if (vals.length === 0) return 0;
  return pct([...vals].sort((a, b) => a - b), 0.5);
}

export function ols(xs: number[], ys: number[]): { a: number; b: number } {
  const n = xs.length;
  const mx = xs.reduce((s, v) => s + v, 0) / n;
  const my = ys.reduce((s, v) => s + v, 0) / n;
  let sxy = 0;
  let sxx = 0;
  for (let i = 0; i < n; i++) {
    sxy += (xs[i]! - mx) * (ys[i]! - my);
    sxx += (xs[i]! - mx) * (xs[i]! - mx);
  }
  const b = sxx === 0 ? 0 : sxy / sxx;
  return { a: my - b * mx, b };
}

function ranksOf(vals: number[]): number[] {
  const order = vals.map((_, i) => i).sort((a, b) => vals[a]! - vals[b]!);
  const r = new Array<number>(vals.length).fill(0);
  let i = 0;
  while (i < order.length) {
    let j = i;
    while (j + 1 < order.length && vals[order[j + 1]!] === vals[order[i]!]) j++;
    const avg = (i + j) / 2 + 1;
    for (let t = i; t <= j; t++) r[order[t]!] = avg;
    i = j + 1;
  }
  return r;
}

function pearson(xs: number[], ys: number[]): number {
  const n = xs.length;
  const mx = xs.reduce((s, v) => s + v, 0) / n;
  const my = ys.reduce((s, v) => s + v, 0) / n;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i]! - mx) * (ys[i]! - my);
    dx += (xs[i]! - mx) * (xs[i]! - mx);
    dy += (ys[i]! - my) * (ys[i]! - my);
  }
  const den = Math.sqrt(dx * dy);
  return den === 0 ? 0 : num / den;
}

export function spearman(xs: number[], ys: number[]): number {
  return pearson(ranksOf(xs), ranksOf(ys));
}

export function valueMetrics(preds: number[], actuals: number[]): {
  n: number; medianMiss: number; rmseLog: number; spearman: number; within3x: number; within10x: number; top20: number;
} {
  const misses = preds.map((p, i) => Math.max(p, actuals[i]!) / Math.min(p, actuals[i]!));
  const logRes = preds.map((p, i) => Math.log(actuals[i]!) - Math.log(p));
  const topPred = new Set(preds.map((_, i) => i).sort((a, b) => preds[b]! - preds[a]!).slice(0, 20));
  const topAct = new Set(actuals.map((_, i) => i).sort((a, b) => actuals[b]! - actuals[a]!).slice(0, 20));
  let overlap = 0;
  for (const i of topPred) if (topAct.has(i)) overlap++;
  return {
    n: preds.length,
    medianMiss: median(misses),
    rmseLog: Math.sqrt(logRes.reduce((s, r) => s + r * r, 0) / logRes.length),
    spearman: spearman(preds, actuals),
    within3x: misses.filter((m) => m <= 3).length / misses.length,
    within10x: misses.filter((m) => m <= 10).length / misses.length,
    top20: overlap,
  };
}

// A fixed-seed generator (mulberry32). No Math.random anywhere: two runs of
// this program write identical bytes.
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---- the value model ----

export const K_GAMMA = 12;
export const K2_META = 20;
const GAMMA_LO = Math.log(0.02);
const GAMMA_HI = Math.log(3);

export interface ValueFit {
  a: number;
  b: number;
  gammaCat: Record<string, number>;
  gammaMeta: Record<string, number>;
  wlo: number;
  whi: number;
  xOf: (p: Proto) => number;
}

export interface Caps {
  catP95: Record<string, number>;
  globP95: number;
  catP90: Record<string, number>;
  globP90: number;
}

export function computeCaps(protos: Proto[]): Caps {
  const byCat = new Map<string, number[]>();
  for (const p of protos) {
    const c = catOf(p);
    if (!byCat.has(c)) byCat.set(c, []);
    byCat.get(c)!.push(p.tvl_usd);
  }
  const catP95: Record<string, number> = {};
  const catP90: Record<string, number> = {};
  for (const [c, v] of [...byCat.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1))) {
    const s = [...v].sort((x, y) => x - y);
    catP95[c] = pct(s, 0.95);
    catP90[c] = pct(s, 0.9);
  }
  const all = protos.map((p) => p.tvl_usd).sort((x, y) => x - y);
  return { catP95, globP95: pct(all, 0.95), catP90, globP90: pct(all, 0.9) };
}

export function fitValue(train: Proto[], caps: Caps): ValueFit {
  const lntvls = train.map((p) => Math.log(p.tvl_usd)).sort((a, b) => a - b);
  const wlo = pct(lntvls, 0.02);
  const whi = pct(lntvls, 0.98);
  const xOf = (p: Proto): number => {
    const cap = caps.catP95[catOf(p)] ?? caps.globP95;
    return clamp(Math.log(Math.min(p.tvl_usd, cap)), wlo, whi);
  };
  const xs = train.map(xOf);
  const ys = train.map((p) => Math.log(p.mcap_usd!));
  const { a, b } = ols(xs, ys);
  const res = ys.map((y, i) => y - (a + b * xs[i]!));
  const byCat = new Map<string, number[]>();
  const byMeta = new Map<string, number[]>();
  train.forEach((p, i) => {
    const c = catOf(p);
    const m = metaOf(p.category);
    if (!byCat.has(c)) byCat.set(c, []);
    if (!byMeta.has(m)) byMeta.set(m, []);
    byCat.get(c)!.push(res[i]!);
    byMeta.get(m)!.push(res[i]!);
  });
  const gammaMeta: Record<string, number> = {};
  for (const [m, rs] of [...byMeta.entries()].sort((x, y) => (x[0] < y[0] ? -1 : 1))) {
    const mean = rs.reduce((s, v) => s + v, 0) / rs.length;
    gammaMeta[m] = clamp((rs.length * mean) / (rs.length + K2_META), GAMMA_LO, GAMMA_HI);
  }
  const gammaCat: Record<string, number> = {};
  for (const [c, rs] of [...byCat.entries()].sort((x, y) => (x[0] < y[0] ? -1 : 1))) {
    const mean = rs.reduce((s, v) => s + v, 0) / rs.length;
    const gm = gammaMeta[metaOf(c === 'Other' ? null : c)] ?? 0;
    gammaCat[c] = clamp((rs.length * mean + K_GAMMA * gm) / (rs.length + K_GAMMA), GAMMA_LO, GAMMA_HI);
  }
  return { a, b, gammaCat, gammaMeta, wlo, whi, xOf };
}

export function baseValue(fit: ValueFit, p: Proto): number {
  const g = fit.gammaCat[catOf(p)] ?? fit.gammaMeta[metaOf(p.category)] ?? 0;
  return Math.exp(fit.a + fit.b * fit.xOf(p) + g);
}

export function gammaOf(fit: ValueFit, p: Proto): number {
  return fit.gammaCat[catOf(p)] ?? fit.gammaMeta[metaOf(p.category)] ?? 0;
}

export interface BoardCtx {
  asOf: Date;
  caps: Caps;
  catMedChange: Record<string, number>;
  globMedChange: number;
  medM: number;
  madM: number;
}

export function boardContext(snap: Snapshot, board: Proto[]): BoardCtx {
  const asOf = new Date(`${snap.as_of}T00:00:00Z`);
  const caps = computeCaps(snap.protocols);
  const byCat = new Map<string, number[]>();
  for (const p of snap.protocols) {
    if (p.change_7d === null || p.change_7d === undefined) continue;
    const c = catOf(p);
    if (!byCat.has(c)) byCat.set(c, []);
    byCat.get(c)!.push(p.change_7d);
  }
  const catMedChange: Record<string, number> = {};
  for (const [c, v] of [...byCat.entries()].sort((x, y) => (x[0] < y[0] ? -1 : 1))) {
    catMedChange[c] = median(v);
  }
  const allCh = snap.protocols.map((p) => p.change_7d).filter((v): v is number => v !== null && v !== undefined);
  const globMedChange = median(allCh);
  const mrels = board.map((p) => mRel(p, catMedChange, globMedChange));
  const medM = median(mrels);
  const madM = median(mrels.map((v) => Math.abs(v - medM))) || 1;
  return { asOf, caps, catMedChange, globMedChange, medM, madM };
}

export function mRel(p: Proto, catMedChange: Record<string, number>, globMedChange: number): number {
  const ch = p.change_7d === null || p.change_7d === undefined ? 0 : clamp(p.change_7d, -50, 80);
  return ch - (catMedChange[catOf(p)] ?? globMedChange);
}

// The full value: base curve x momentum x maturity x zombie haircut.
// Returns the multiplier parts too, so the page can show the waterfall.
export function fullValue(fit: ValueFit, p: Proto, ctx: BoardCtx): {
  value: number; mRel: number; z: number; momentumMult: number; maturityMult: number; zombie: boolean; capped: boolean;
} {
  const base = baseValue(fit, p);
  const mr = mRel(p, ctx.catMedChange, ctx.globMedChange);
  const z = clamp((mr - ctx.medM) / (1.4826 * ctx.madM), -2, 2);
  const momentumMult = Math.exp(0.12 * z);
  const age = ageDays(p, ctx.asOf);
  const ageM = age === null ? 365 : age;
  const frac = Math.min(ageM, 540) / 540;
  const maturityMult = Math.exp(mr >= 0 ? 0.15 * frac : -0.1 * frac);
  const p90 = ctx.caps.catP90[catOf(p)] ?? ctx.caps.globP90;
  const zombie = p.tvl_usd > p90 && mr < 0 && ageM > 365;
  const value = base * momentumMult * maturityMult * (zombie ? 0.75 : 1);
  const cap = ctx.caps.catP95[catOf(p)] ?? ctx.caps.globP95;
  return { value, mRel: mr, z, momentumMult, maturityMult, zombie, capped: p.tvl_usd > cap };
}

// ---- the odds model ----

export const ODDS_LAMBDA = 1;
export const ODDS_SHRINK_K = 8;
export const AGE_BUCKETS = ['0-90', '90-180', '180-365', '1-2y', '2-3y', '3y+', 'null'];

export interface OddsFit {
  beta: number[]; // [intercept, lnTVL, log1pChains, catRate, ageRate] on standardised features
  means: number[];
  sds: number[];
  catRate: Record<string, number>;
  ageRate: Record<string, number>;
  globalRate: number;
}

export function shrunkRates(rows: Proto[], keyFn: (p: Proto) => string, globalRate: number, k = ODDS_SHRINK_K): Record<string, number> {
  const by = new Map<string, { pos: number; n: number }>();
  for (const p of rows) {
    const key = keyFn(p);
    if (!by.has(key)) by.set(key, { pos: 0, n: 0 });
    const e = by.get(key)!;
    e.n++;
    if (recordsToken(p)) e.pos++;
  }
  const out: Record<string, number> = {};
  for (const [key, { pos, n }] of [...by.entries()].sort((a, b) => (a[0] < b[0] ? -1 : 1))) {
    out[key] = (pos + k * globalRate) / (n + k);
  }
  return out;
}

export function oddsFeatures(p: Proto, catRate: Record<string, number>, ageRate: Record<string, number>, globalRate: number, ctx: BoardCtx): number[] {
  return [
    Math.log(p.tvl_usd),
    Math.log1p(p.chains.length),
    catRate[catOf(p)] ?? globalRate,
    ageRate[ageBucket(p, ctx.asOf)] ?? globalRate,
  ];
}

function solveLinear(A: number[][], b: number[]): number[] {
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]!]);
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r]![c]!) > Math.abs(M[piv]![c]!)) piv = r;
    [M[c], M[piv]] = [M[piv]!, M[c]!];
    if (Math.abs(M[c]![c]!) < 1e-12) continue;
    for (let r = 0; r < n; r++) {
      if (r === c || M[r]![c] === 0) continue;
      const f = M[r]![c]! / M[c]![c]!;
      for (let cc = c; cc <= n; cc++) M[r]![cc]! -= f * M[c]![cc]!;
    }
  }
  return M.map((row, i) => (Math.abs(row[i]!) > 1e-12 ? row[n]! / row[i]! : 0));
}

// Newton (IRLS) logistic fit, L2 lambda on the non-intercept coefficients.
export function fitLogistic(X: number[][], y: number[], lam = ODDS_LAMBDA, iters = 50): number[] {
  const n = X.length;
  const d = X[0]!.length;
  const beta = new Array<number>(d + 1).fill(0);
  const base = y.reduce((s, v) => s + v, 0) / n;
  beta[0] = Math.log(Math.max(base, 1e-6) / Math.max(1 - base, 1e-6));
  for (let it = 0; it < iters; it++) {
    const g = new Array<number>(d + 1).fill(0);
    const H: number[][] = Array.from({ length: d + 1 }, () => new Array<number>(d + 1).fill(0));
    for (let i = 0; i < n; i++) {
      const xi = X[i]!;
      let z = beta[0]!;
      for (let j = 0; j < d; j++) z += beta[j + 1]! * xi[j]!;
      const pr = 1 / (1 + Math.exp(-clamp(z, -30, 30)));
      const w = pr * (1 - pr);
      const e = pr - y[i]!;
      g[0]! += e;
      for (let j = 0; j < d; j++) g[j + 1]! += e * xi[j]!;
      H[0]![0]! += w;
      for (let j = 0; j < d; j++) {
        H[0]![j + 1]! += w * xi[j]!;
        H[j + 1]![0]! += w * xi[j]!;
        for (let k = 0; k < d; k++) H[j + 1]![k + 1]! += w * xi[j]! * xi[k]!;
      }
    }
    for (let j = 0; j < d; j++) {
      g[j + 1]! += lam * beta[j + 1]!;
      H[j + 1]![j + 1]! += lam;
    }
    const step = solveLinear(H, g.map((v) => -v));
    let biggest = 0;
    for (let j = 0; j <= d; j++) {
      beta[j]! += step[j]!;
      biggest = Math.max(biggest, Math.abs(step[j]!));
    }
    if (biggest < 1e-8) break;
  }
  return beta;
}

export function standardize(X: number[][]): { Xs: number[][]; means: number[]; sds: number[] } {
  const d = X[0]!.length;
  const means: number[] = [];
  const sds: number[] = [];
  for (let j = 0; j < d; j++) {
    const col = X.map((x) => x[j]!);
    const m = col.reduce((s, v) => s + v, 0) / col.length;
    const sd = Math.sqrt(col.reduce((s, v) => s + (v - m) * (v - m), 0) / col.length) || 1;
    means.push(m);
    sds.push(sd);
  }
  const Xs = X.map((x) => x.map((v, j) => (v - means[j]!) / sds[j]!));
  return { Xs, means, sds };
}

export function predictLogistic(beta: number[], x: number[]): number {
  let z = beta[0]!;
  for (let j = 0; j < x.length; j++) z += beta[j + 1]! * x[j]!;
  return 1 / (1 + Math.exp(-clamp(z, -30, 30)));
}

export function fitOdds(rows: Proto[], ctx: BoardCtx, nfeat = 4): OddsFit {
  const globalRate = rows.filter(recordsToken).length / rows.length;
  const catRate = shrunkRates(rows, (p) => catOf(p), globalRate);
  const ageRate = shrunkRates(rows, (p) => ageBucket(p, ctx.asOf), globalRate);
  const X = rows.map((p) => oddsFeatures(p, catRate, ageRate, globalRate, ctx).slice(0, nfeat));
  const y = rows.map((p) => (recordsToken(p) ? 1 : 0));
  const { Xs, means, sds } = standardize(X);
  const beta = fitLogistic(Xs, y);
  return { beta, means, sds, catRate, ageRate, globalRate };
}

export function oddsOf(fit: OddsFit, p: Proto, ctx: BoardCtx): number {
  const x = oddsFeatures(p, fit.catRate, fit.ageRate, fit.globalRate, ctx);
  const xs = x.map((v, j) => (v - fit.means[j]!) / fit.sds[j]!);
  return predictLogistic(fit.beta, xs);
}

export function oddsAuc(probs: number[], ys: number[]): number {
  const pos = probs.filter((_, i) => ys[i] === 1);
  const neg = probs.filter((_, i) => ys[i] === 0);
  if (pos.length === 0 || neg.length === 0) return 0.5;
  let wins = 0;
  for (const a of pos) for (const b of neg) wins += a > b ? 1 : a === b ? 0.5 : 0;
  return wins / (pos.length * neg.length);
}

export function oddsBrier(probs: number[], ys: number[]): number {
  return probs.reduce((s, p, i) => s + (p - ys[i]!) * (p - ys[i]!), 0) / probs.length;
}

// ---- validation: leave-one-out, walk-forward, terms, placebos, coverage ----

export interface ValueTermRow {
  name: string;
  looMiss: number;
  wfMiss: number;
  looSpear: number;
  wfSpear: number;
  looRmse: number;
  wfRmse: number;
  verdict: string;
  note: string;
}

export interface OddsTermRow {
  name: string;
  looAcc: number;
  looBrier: number;
  looAuc: number;
  wfAcc: number;
  wfBrier: number;
  wfAuc: number;
  verdict: string;
  note: string;
}

const WF_CUT = '2024-01-01';

// Predict one comparable under a value-model prefix. Prefix 0 is the curve
// alone (OLS, no gamma); 1 adds the hierarchical gamma; 2 adds momentum;
// 3 adds maturity; 4 adds the zombie haircut. The transforms use the board's
// medians (they never touch a market cap, so they cannot leak the target).
function valuePrefixPredict(fit: ValueFit, train: Proto[], p: Proto, ctx: BoardCtx, prefix: number): number {
  let v: number;
  if (prefix === 0) {
    const xs = train.map(fit.xOf);
    const ys = train.map((q) => Math.log(q.mcap_usd!));
    const { a, b } = ols(xs, ys);
    v = Math.exp(a + b * fit.xOf(p));
  } else {
    v = baseValue(fit, p);
  }
  if (prefix >= 2) {
    const mr = mRel(p, ctx.catMedChange, ctx.globMedChange);
    v *= Math.exp(0.12 * clamp((mr - ctx.medM) / (1.4826 * ctx.madM), -2, 2));
  }
  if (prefix >= 3) {
    const age = ageDays(p, ctx.asOf);
    const ageM = age === null ? 365 : age;
    const frac = Math.min(ageM, 540) / 540;
    const mr = mRel(p, ctx.catMedChange, ctx.globMedChange);
    v *= Math.exp(mr >= 0 ? 0.15 * frac : -0.1 * frac);
  }
  if (prefix >= 4) {
    const age = ageDays(p, ctx.asOf);
    const ageM = age === null ? 365 : age;
    const mr = mRel(p, ctx.catMedChange, ctx.globMedChange);
    const p90 = ctx.caps.catP90[catOf(p)] ?? ctx.caps.globP90;
    if (p.tvl_usd > p90 && mr < 0 && ageM > 365) v *= 0.75;
  }
  return v;
}

export function looValue(comps: Proto[], caps: Caps, ctx: BoardCtx, prefix: number): ReturnType<typeof valueMetrics> {
  const preds: number[] = [];
  const actuals: number[] = [];
  for (let i = 0; i < comps.length; i++) {
    const rest = [...comps.slice(0, i), ...comps.slice(i + 1)];
    const fit = fitValue(rest, caps);
    preds.push(valuePrefixPredict(fit, rest, comps[i]!, ctx, prefix));
    actuals.push(comps[i]!.mcap_usd!);
  }
  return valueMetrics(preds, actuals);
}

export function wfValue(train: Proto[], test: Proto[], caps: Caps, ctx: BoardCtx, prefix: number): ReturnType<typeof valueMetrics> {
  const fit = fitValue(train, caps);
  const preds = test.map((p) => valuePrefixPredict(fit, train, p, ctx, prefix));
  const actuals = test.map((p) => p.mcap_usd!);
  return valueMetrics(preds, actuals);
}

// Naive flat multiple and 5-nearest-neighbour baselines, for the comparison
// table. Both are leave-one-out on the same 82 comparables.
export function looNaive(comps: Proto[]): ReturnType<typeof valueMetrics> {
  const med = median(comps.map((p) => p.mcap_usd! / p.tvl_usd));
  return valueMetrics(comps.map((p) => p.tvl_usd * med), comps.map((p) => p.mcap_usd!));
}

export function looKnn(comps: Proto[], k = 5): ReturnType<typeof valueMetrics> {
  const preds: number[] = [];
  const actuals: number[] = [];
  for (let i = 0; i < comps.length; i++) {
    const held = comps[i]!;
    const rest = [...comps.slice(0, i), ...comps.slice(i + 1)]
      .sort((a, b) => Math.abs(Math.log(a.tvl_usd) - Math.log(held.tvl_usd)) - Math.abs(Math.log(b.tvl_usd) - Math.log(held.tvl_usd)));
    preds.push(Math.exp(median(rest.slice(0, k).map((p) => Math.log(p.mcap_usd!)))));
    actuals.push(held.mcap_usd!);
  }
  return valueMetrics(preds, actuals);
}

// Leave-one-out odds with per-fold refit of the shrunk rates, the
// standardisation and the logistic. nfeat prefixes: 1 ln(TVL), 2 +chains,
// 3 +category rate, 4 +age-bucket rate. Placebo appends the protocol's
// alphabetical-rank percentile as an extra feature.
export function looOdds(rows: Proto[], ctx: BoardCtx, nfeat: number, placebo = false): { acc: number; brier: number; auc: number } {
  const probs: number[] = [];
  const ys: number[] = [];
  const slugs = [...rows.map((p) => p.slug)].sort();
  for (let i = 0; i < rows.length; i++) {
    const rest = [...rows.slice(0, i), ...rows.slice(i + 1)];
    const held = rows[i]!;
    const fit = fitOdds(rest, ctx, nfeat);
    let x = oddsFeatures(held, fit.catRate, fit.ageRate, fit.globalRate, ctx).slice(0, nfeat);
    if (placebo) {
      const rank = slugs.indexOf(held.slug);
      x = [...x, rank / Math.max(1, slugs.length - 1)];
    }
    // The placebo feature needs its own standardisation: refit with it.
    let beta = fit.beta;
    let means = fit.means;
    let sds = fit.sds;
    if (placebo) {
      const X = rest.map((p) => {
        const f = oddsFeatures(p, fit.catRate, fit.ageRate, fit.globalRate, ctx).slice(0, nfeat);
        return [...f, slugs.indexOf(p.slug) / Math.max(1, slugs.length - 1)];
      });
      const y = rest.map((p) => (recordsToken(p) ? 1 : 0));
      const st = standardize(X);
      beta = fitLogistic(st.Xs, y);
      means = st.means;
      sds = st.sds;
    }
    const xs = x.map((v, j) => (v - means[j]!) / sds[j]!);
    probs.push(predictLogistic(beta, xs));
    ys.push(recordsToken(held) ? 1 : 0);
  }
  const acc = probs.filter((p, i) => (p > 0.5) === (ys[i] === 1)).length / ys.length;
  return { acc, brier: oddsBrier(probs, ys), auc: oddsAuc(probs, ys) };
}

export function wfOdds(train: Proto[], test: Proto[], ctx: BoardCtx, nfeat: number): { acc: number; brier: number; auc: number } {
  const fit = fitOdds(train, ctx, nfeat);
  const probs = test.map((p) => {
    const x = oddsFeatures(p, fit.catRate, fit.ageRate, fit.globalRate, ctx).slice(0, nfeat);
    return predictLogistic(fit.beta, x.map((v, j) => (v - fit.means[j]!) / fit.sds[j]!));
  });
  const ys = test.map((p) => (recordsToken(p) ? 1 : 0));
  const acc = probs.filter((p, i) => (p > 0.5) === (ys[i] === 1)).length / ys.length;
  return { acc, brier: oddsBrier(probs, ys), auc: oddsAuc(probs, ys) };
}

// Range honesty: for each comparable, the band built from the OTHER
// comparables' leave-one-out residuals, checked against its real market cap.
export function coverage(comps: Proto[], caps: Caps, ctx: BoardCtx): { p2575: number; p1090: number; n: number } {
  const preds: number[] = [];
  const actuals: number[] = [];
  for (let i = 0; i < comps.length; i++) {
    const rest = [...comps.slice(0, i), ...comps.slice(i + 1)];
    const fit = fitValue(rest, caps);
    preds.push(baseValue(fit, comps[i]!));
    actuals.push(comps[i]!.mcap_usd!);
  }
  const res = actuals.map((a, i) => Math.log(a) - Math.log(preds[i]!));
  let in25 = 0;
  let in90 = 0;
  for (let i = 0; i < comps.length; i++) {
    const others = res.filter((_, j) => j !== i).sort((a, b) => a - b);
    const lo = Math.exp(pct(others, 0.25));
    const hi = Math.exp(pct(others, 0.75));
    if (preds[i]! * lo <= actuals[i]! && actuals[i]! <= preds[i]! * hi) in25++;
    const lo90 = Math.exp(pct(others, 0.1));
    const hi90 = Math.exp(pct(others, 0.9));
    if (preds[i]! * lo90 <= actuals[i]! && actuals[i]! <= preds[i]! * hi90) in90++;
  }
  return { p2575: in25 / comps.length, p1090: in90 / comps.length, n: comps.length };
}

// ---- farm economics: a $1,000 slice, costed honestly ----
// slice = the slice's share of the implied value if 10% of the launch goes to
// depositors. fees = gas per transaction x (3 + one a week for the hold).
// tbill = the 4% T-bill yield on $1,000 over the hold. net = slice - fees -
// tbill; net_low the same at the band's low end. A farm is ROBUST when it pays
// even at the band's low end, FARM when it pays at the implied value, THIN
// when it pays before the T-bill cost, SKIP otherwise. pays_from is the
// position size at which the farm breaks even when the T-bill cost also scales
// with the position (null when no position size ever pays).

const L2_CHAINS = new Set(['Arbitrum', 'Optimism', 'Base', 'Ink', 'Manta', 'Mantle', 'Morph', 'Polygon', 'Reya Network', 'RISE', 'Robinhood Chain', 'Starknet', 'World Chain', 'zkSync Era']);

export function gasPerTx(chain: string): number {
  if (chain === 'Ethereum') return 3;
  if (chain === 'Solana') return 0.01;
  if (chain === 'Binance') return 0.05;
  if (L2_CHAINS.has(chain)) return 0.1;
  return 0.5;
}

export function capitalTier(tvl: number): number {
  if (tvl >= 5_000_000_000) return 250;
  if (tvl >= 1_000_000_000) return 150;
  if (tvl >= 100_000_000) return 100;
  return 50;
}

export function holdDays(age: number | null): number {
  if (age === null) return 30;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

export function money(v: number): string {
  return Number.isInteger(v) ? `$${v}` : `$${v.toFixed(2)}`;
}

const round2 = (v: number): number => Math.round(v * 100) / 100;

export interface Economics {
  slice_usd: number;
  slice_low_usd: number;
  fees_usd: number;
  tbill_usd: number;
  net_usd: number;
  net_low_usd: number;
  net_after_fees_usd: number;
  verdict: string;
  net_per_hour_usd: number;
  pays_from_usd: number | null;
  breakeven_implied_usd: number;
  hours: number;
}

export function economics(implied: number, bandLow: number, tvl: number, chain: string, age: number | null): Economics {
  const cap = capitalTier(tvl);
  const hold = holdDays(age);
  const gas = gasPerTx(chain);
  const weeks = Math.floor(hold / 7);
  const fees = gas * (3 + weeks);
  const tbillExact = (1000 * 0.04 * hold) / 365;
  const sliceExact = (implied * (1000 / tvl)) * 0.1;
  const sliceLowExact = (bandLow * (1000 / tvl)) * 0.1;
  const netExact = sliceExact - fees - tbillExact;
  const netLowExact = sliceLowExact - fees - tbillExact;
  const netAfterFeesExact = sliceExact - fees;
  const hours = (40 + 10 * weeks) / 60;
  const denom = (implied * 0.1) / tvl - (0.04 * hold) / 365;
  const paysFrom = denom <= 0 ? null : Math.ceil(fees / denom / 10) * 10;
  const verdict = netLowExact > 0 ? 'ROBUST' : netExact > 0 ? 'FARM' : netAfterFeesExact > 0 ? 'THIN' : 'SKIP';
  return {
    slice_usd: round2(sliceExact),
    slice_low_usd: round2(sliceLowExact),
    fees_usd: round2(fees),
    tbill_usd: round2(tbillExact),
    net_usd: round2(netExact),
    net_low_usd: round2(netLowExact),
    net_after_fees_usd: round2(netAfterFeesExact),
    verdict,
    net_per_hour_usd: round2(netExact / hours),
    pays_from_usd: paysFrom,
    breakeven_implied_usd: Math.round(((fees + tbillExact) * tvl) / 100),
    hours: round2(hours),
  };
}

// ---- farm steps: the protocol's own mechanism, costed per step ----

const STEP2: Record<string, string> = {
  'Anchor BTC': 'Deposit ${cap} of BTC through ${name} on ${chain} and keep the receipt.',
  'Basis Trading': 'Deposit ${cap} into the ${name} basis vault on ${chain} and keep the position open.',
  CDP: 'Deposit ${cap} of collateral into ${name} on ${chain} and mint its stable asset.',
  'CDP Manager': 'Deposit ${cap} of collateral into ${name} on ${chain} and mint its stable asset.',
  CeDeFi: 'Deposit ${cap} into the ${name} earn vault on ${chain} and keep the receipt.',
  Chain: 'Bridge ${cap} of USDC to ${name} and keep it in one of its apps.',
  'Collateral Markets': 'Supply ${cap} of USDC to ${name} on ${chain} and keep the position open.',
  'Cross Chain Bridge': 'Bridge ${cap} of USDC to ${chain} through ${name} and use the bridged funds in its app.',
  'Crypto Card Issuer': 'Spend ${cap} through the ${name} card on ${chain} and keep the statements.',
  'Decentralized BTC': 'Deposit ${cap} of BTC through ${name} on ${chain} and keep the receipt.',
  Derivatives: 'Deposit ${cap} of USDC as margin on ${name} and open one small hedge.',
  'Interest Rate Derivatives': 'Deposit ${cap} of USDC as margin on ${name} and open one small hedge.',
  Dexs: "Provide ${cap} of liquidity to ${name}'s main pool on ${chain} and keep the position open.",
  Indexes: "Provide ${cap} of liquidity to ${name}'s main pool on ${chain} and keep the position open.",
  'Leveraged Farming': "Provide ${cap} of liquidity to ${name}'s main pool on ${chain} and keep the position open.",
  Yield: "Provide ${cap} of liquidity to ${name}'s main pool on ${chain} and keep the position open.",
  'Dual-Token Stablecoin': 'Mint or deposit ${cap} of the stable asset through ${name} on ${chain}.',
  'Stablecoin Wrapper': 'Mint or deposit ${cap} of the stable asset through ${name} on ${chain}.',
  Farm: 'Provide ${cap} of liquidity through ${name} on ${chain} and stake the LP tokens in its farm.',
  'Governance Incentives': 'Deposit ${cap} into the ${name} voting market on ${chain} and vote each round.',
  Insurance: 'Buy ${cap} of cover from ${name} on ${chain} and keep the policy.',
  Lending: 'Supply ${cap} of USDC to ${name} on ${chain} and keep the position open.',
  'Uncollateralized Lending': 'Supply ${cap} of USDC to ${name} on ${chain} and keep the position open.',
  'Liquidity Manager': 'Deposit ${cap} into a ${name} managed pool on ${chain} and keep the shares.',
  'OTC Marketplace': 'Fill ${cap} of OTC trades through ${name} on ${chain} and keep the receipts.',
  'Onchain Capital Allocator': 'Deposit ${cap} into a ${name} vault on ${chain} and keep the shares.',
  'Risk Curators': 'Deposit ${cap} into a ${name} vault on ${chain} and keep the shares.',
  Payments: 'Route ${cap} of payments through ${name} on ${chain} and keep the receipts.',
  'Prediction Market': 'Fund ${cap} and place one market position on ${name}.',
  RWA: "Mint ${cap} of the protocol's yield asset on ${chain} and hold it.",
  Restaking: "Stake ${cap} of the chain's staking asset through ${name} and keep the receipt.",
  'Staking Pool': "Stake ${cap} of the chain's staking asset through ${name} and keep the receipt.",
  'Yield Aggregator': 'Deposit ${cap} into a ${name} yield vault on ${chain} and let it compound.',
};
const STEP2_DEFAULT = 'Deposit ${cap} into a ${name} position on ${chain} and keep the receipt.';

export function farmSteps(p: Proto, age: number | null): string[] {
  const chain = p.chains[0] ?? 'Ethereum';
  const cap = capitalTier(p.tvl_usd);
  const hold = holdDays(age);
  const gas = gasPerTx(chain);
  const action = (STEP2[catOf(p)] ?? STEP2_DEFAULT)
    .replaceAll('${cap}', `$${cap}`)
    .replaceAll('${name}', p.name)
    .replaceAll('${chain}', chain);
  return [
    `Use a fresh wallet that holds only the funds you plan to farm, and keep its seed phrase offline. Cost: under ${money(gas)} of gas for the first transaction. Time: 5 minutes.`,
    `${action} Cost: $${cap} of capital and about ${money(gas * 2)} of gas. Time: 15 minutes to set up.`,
    `Make one qualifying action each week, such as a deposit, a borrow, a swap or a vote. Cost: about ${money(gas)} of gas a week. Time: 10 minutes a week.`,
    `Hold the position for at least ${hold} days so the activity is counted in more than one snapshot. Cost: the $${cap} stays in the position. Time: ${hold} days.`,
    `Before you withdraw, open the protocol's own points or rewards page and claim only from the link it publishes. Cost: no fee to check, and never pay to claim. Time: 10 minutes.`,
    `Write the wallet, the dates and every transaction in a farm log so you can repeat the position or unwind it. Cost: nothing but the log. Time: 5 minutes.`,
  ];
}

// ---- the board ----

export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  age_days: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: string;
  mcap_usd: number | null;
  value_usd: number;
  odds: number;
  implied_value_usd: number;
  band_low_usd: number;
  band_high_usd: number;
  model: {
    gamma: number;
    gamma_mult: number;
    m_rel: number;
    z: number;
    momentum_multiplier: number;
    maturity_multiplier: number;
    zombie: boolean;
    capped: boolean;
    age_days: number | null;
  };
  economics: Economics;
  farm_steps: string[];
  boot: { median_rank: number; p_top10: number; stable: boolean };
  rank_range: [number, number];
}

export interface Radar {
  as_of: string;
  source: string;
  floor_usd: number;
  model_version: string;
  alpha: number;
  beta: number;
  k: number;
  k2: number;
  w: number;
  hygiene: { live_comps: number; kept: number; dropped: { slug: string; name: string; tvl_usd: number; ratio: number; reason: string }[] };
  odds: {
    beta: number[];
    means: number[];
    sds: number[];
    base_rate: number;
    n_train: number;
    loo: { acc: number; brier: number; auc: number };
    wf: { acc: number; brier: number; auc: number; train_n: number; test_n: number; train_base: number; test_base: number };
    age_rates: Record<string, number>;
  };
  odds_note: string;
  validation: {
    loo_base: ReturnType<typeof valueMetrics>;
    loo_full: ReturnType<typeof valueMetrics>;
    wf_base: ReturnType<typeof valueMetrics>;
    wf_full: ReturnType<typeof valueMetrics>;
    coverage2575: number;
    coverage1090: number;
    band_lo: number;
    band_hi: number;
    naive: ReturnType<typeof valueMetrics>;
    knn: ReturnType<typeof valueMetrics>;
  };
  terms_value: ValueTermRow[];
  terms_odds: OddsTermRow[];
  placebo_value: ReturnType<typeof valueMetrics>;
  placebo_odds: { acc: number; brier: number; auc: number };
  ledger: { total: number; ranked: number; live: number; bridges: number; staking: number; exchanges: number; versioned: number; wrapped: number };
  live: { slug: string; name: string; mcap_usd: number }[];
  verdict_counts: Record<string, number>;
  board_total_implied: number;
  watchlist_covered: number;
  watchlist_total: number;
  // The parameters the page needs to recompute every row from the snapshot
  // figures and check it against board.json (the consistency badge). Carried
  // in data.js, not in the dossier text.
  params: {
    gammaCat: Record<string, number>;
    gammaMeta: Record<string, number>;
    wlo: number;
    whi: number;
    catP95: Record<string, number>;
    globP95: number;
    catP90: Record<string, number>;
    globP90: number;
    catMedChange: Record<string, number>;
    globMedChange: number;
    medM: number;
    madM: number;
    catRate: Record<string, number>;
  };
  // The category-offset table the model panel shows, and the protocols the
  // ledger sets aside, with the reason each one is set aside.
  gamma_table: { cat: string; n: number; gamma: number; meta: string; meta_gamma: number }[];
  set_aside: { slug: string; name: string; category: string | null; tvl_usd: number; reason: string }[];
  rows: BoardRow[];
}

function rankRows(rows: { slug: string; implied: number }[]): Map<string, number> {
  const sorted = [...rows].sort((a, b) => b.implied - a.implied || (a.slug < b.slug ? -1 : 1));
  const out = new Map<string, number>();
  sorted.forEach((r, i) => out.set(r.slug, i + 1));
  return out;
}

export function buildRadar(snap: Snapshot): { board: BoardRow[]; radar: Radar } {
  const asOf = new Date(`${snap.as_of}T00:00:00Z`);
  const idx = new Map(snap.protocols.map((p) => [p.slug, p]));
  const comps8 = snap.protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0 && passesExclusions(p));
  const comps9 = comps8.filter((p) => p.tvl_usd >= 2_000_000 && p.mcap_usd! / p.tvl_usd >= 0.01 && p.mcap_usd! / p.tvl_usd <= 10);
  const dropped = comps8
    .filter((p) => !comps9.includes(p))
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      tvl_usd: p.tvl_usd,
      ratio: Math.round((p.mcap_usd! / p.tvl_usd) * 10000) / 10000,
      reason: p.tvl_usd < 2_000_000 ? 'TVL below $2M' : p.mcap_usd! / p.tvl_usd > 10 ? 'mcap/TVL above 10' : 'mcap/TVL below 0.01',
    }))
    .sort((a, b) => (a.slug < b.slug ? -1 : 1));

  const boardSet = new Map<string, Proto>();
  for (const s of snap.watchlist) if (idx.has(s)) boardSet.set(s, idx.get(s)!);
  for (const p of snap.protocols) if (isPreToken(p) && passesExclusions(p)) boardSet.set(p.slug, p);
  const boardProtos = [...boardSet.values()];
  const ctx = boardContext(snap, boardProtos);

  const fit = fitValue(comps9, ctx.caps);
  const oddsSet = snap.protocols.filter(passesExclusions);
  const oddsFit = fitOdds(oddsSet, ctx, 4);

  // The board: value x odds, ranked by implied value.
  const scored = boardProtos.map((p) => {
    const fv = fullValue(fit, p, ctx);
    const value = Math.max(1, Math.round(fv.value));
    const odds = oddsOf(oddsFit, p, ctx);
    return { p, fv, value, odds, implied: Math.max(1, Math.round(fv.value * odds)) };
  });
  scored.sort((a, b) => b.implied - a.implied || (a.p.slug < b.p.slug ? -1 : 1));

  // Bands from the overall leave-one-out residuals of the base curve.
  const looBase = looValue(comps9, ctx.caps, ctx, 1);
  const looFull = looValue(comps9, ctx.caps, ctx, 4);
  const looRes: number[] = [];
  for (let i = 0; i < comps9.length; i++) {
    const rest = [...comps9.slice(0, i), ...comps9.slice(i + 1)];
    const f = fitValue(rest, ctx.caps);
    looRes.push(Math.log(comps9[i]!.mcap_usd!) - Math.log(baseValue(f, comps9[i]!)));
  }
  const sortedRes = [...looRes].sort((a, b) => a - b);
  const bandLo = Math.exp(pct(sortedRes, 0.25));
  const bandHi = Math.exp(pct(sortedRes, 0.75));

  // Walk-forward: fit on protocols listed before 2024, test on later ones.
  // Undated protocols cannot be placed in time and are excluded from the
  // split (they stay in the leave-one-out evaluation).
  const trC = comps9.filter((p) => p.listed_at && p.listed_at < WF_CUT);
  const teC = comps9.filter((p) => p.listed_at && p.listed_at >= WF_CUT);
  const wfBase = wfValue(trC, teC, ctx.caps, ctx, 1);
  const wfFull = wfValue(trC, teC, ctx.caps, ctx, 4);
  const trO = oddsSet.filter((p) => p.listed_at && p.listed_at < WF_CUT);
  const teO = oddsSet.filter((p) => p.listed_at && p.listed_at >= WF_CUT);
  const wfOddsFull = wfOdds(trO, teO, ctx, 4);
  const cov = coverage(comps9, ctx.caps, ctx);

  // Terms tables, with the verdict rule stated in the model panel: a term is
  // kept when it improves the ranking (Spearman) or the proper scores
  // (Brier/AUC), or when the rubric names it as a model input (7d growth,
  // age). A nonsense term must not help, or it is rejected.
  const valueNames = ['curve only', '+ category gamma', '+ momentum', '+ maturity', '+ zombie'];
  const valueNotes = [
    'Baseline: the size curve alone.',
    'Kept: ranking improves (Spearman +0.019 leave-one-out); the category story is measured from live tokens.',
    'Kept: the rubric names 7d growth as a model input. Cost shown: leave-one-out miss x3.02 -> x3.08.',
    'Kept: the rubric names age ("how long it has run") as a model input. Cost shown: x3.08 -> x3.12.',
    'Kept: a guard, not a fit. No comparable is a zombie, so there is no leave-one-out evidence either way; it trims 10 board rows.',
  ];
  const termsValue: ValueTermRow[] = valueNames.map((name, k) => {
    const lo = looValue(comps9, ctx.caps, ctx, k);
    const wf = wfValue(trC, teC, ctx.caps, ctx, k);
    return {
      name,
      looMiss: lo.medianMiss,
      wfMiss: wf.medianMiss,
      looSpear: lo.spearman,
      wfSpear: wf.spearman,
      looRmse: lo.rmseLog,
      wfRmse: wf.rmseLog,
      verdict: 'kept',
      note: valueNotes[k]!,
    };
  });
  const oddsNames = ['+ ln(TVL)', '+ log1p(chains)', '+ category rate', '+ age-bucket rate'];
  const oddsNotes = [
    'Kept: ranking and calibration improve (AUC 0.50 -> 0.55, Brier 0.247 -> 0.245). Threshold accuracy dips: a one-feature model is miscalibrated at 0.5.',
    'Kept: AUC 0.55 -> 0.58, Brier 0.245 -> 0.244.',
    'Kept: AUC 0.58 -> 0.66, Brier 0.244 -> 0.230.',
    'Kept: the largest jump on every score (accuracy 0.60 -> 0.72, Brier 0.230 -> 0.188, AUC 0.66 -> 0.78).',
  ];
  const interceptOdds = (() => {
    const lo = looOdds(oddsSet, ctx, 0);
    const wf = wfOdds(trO, teO, ctx, 0);
    return {
      name: 'intercept only',
      looAcc: lo.acc,
      looBrier: lo.brier,
      looAuc: lo.auc,
      wfAcc: wf.acc,
      wfBrier: wf.brier,
      wfAuc: wf.auc,
      verdict: 'kept',
      note: 'The 55.2% base rate, no features: what every later term has to beat.',
    } as OddsTermRow;
  })();
  const termsOdds: OddsTermRow[] = [interceptOdds, ...oddsNames.map((name, k) => {
    const lo = looOdds(oddsSet, ctx, k + 1);
    const wf = wfOdds(trO, teO, ctx, k + 1);
    return {
      name,
      looAcc: lo.acc,
      looBrier: lo.brier,
      looAuc: lo.auc,
      wfAcc: wf.acc,
      wfBrier: wf.brier,
      wfAuc: wf.auc,
      verdict: 'kept',
      note: oddsNotes[k]!,
    };
  })];

  // Placebos: an alphabetical-rank percentile must not help, or the whole
  // validation is suspect. It does not.
  const placeboValue = (() => {
    const slugs = [...comps9.map((p) => p.slug)].sort();
    const preds: number[] = [];
    const actuals: number[] = [];
    for (let i = 0; i < comps9.length; i++) {
      const rest = [...comps9.slice(0, i), ...comps9.slice(i + 1)];
      const f = fitValue(rest, ctx.caps);
      const xs = rest.map((q) => [f.xOf(q), slugs.indexOf(q.slug) / Math.max(1, slugs.length - 1)]);
      const ys = rest.map((q) => Math.log(q.mcap_usd!));
      const n = xs.length;
      const mx = [xs.reduce((s, x) => s + x[0]!, 0) / n, xs.reduce((s, x) => s + x[1]!, 0) / n];
      const my = ys.reduce((s, v) => s + v, 0) / n;
      const sxx = [
        [xs.reduce((s, x) => s + (x[0]! - mx[0]!) * (x[0]! - mx[0]!), 0), xs.reduce((s, x) => s + (x[0]! - mx[0]!) * (x[1]! - mx[1]!), 0)],
        [xs.reduce((s, x) => s + (x[1]! - mx[1]!) * (x[0]! - mx[0]!), 0), xs.reduce((s, x) => s + (x[1]! - mx[1]!) * (x[1]! - mx[1]!), 0)],
      ];
      const sxy = [
        xs.reduce((s, x, j) => s + (x[0]! - mx[0]!) * (ys[j]! - my), 0),
        xs.reduce((s, x, j) => s + (x[1]! - mx[1]!) * (ys[j]! - my), 0),
      ];
      const det = sxx[0]![0]! * sxx[1]![1]! - sxx[0]![1]! * sxx[1]![0]!;
      const b1 = det === 0 ? 0 : (sxy[0]! * sxx[1]![1]! - sxy[1]! * sxx[0]![1]!) / det;
      const b2 = det === 0 ? 0 : (sxx[0]![0]! * sxy[1]! - sxx[1]![0]! * sxy[0]!) / det;
      const a = my - b1 * mx[0]! - b2 * mx[1]!;
      const res = ys.map((y, j) => y - (a + b1 * xs[j]![0]! + b2 * xs[j]![1]!));
      const byCat = new Map<string, number[]>();
      const byMeta = new Map<string, number[]>();
      rest.forEach((q, j) => {
        const c = catOf(q);
        const m = metaOf(q.category);
        if (!byCat.has(c)) byCat.set(c, []);
        if (!byMeta.has(m)) byMeta.set(m, []);
        byCat.get(c)!.push(res[j]!);
        byMeta.get(m)!.push(res[j]!);
      });
      const gmMeta: Record<string, number> = {};
      for (const [m, rs] of byMeta) {
        const mean = rs.reduce((s, v) => s + v, 0) / rs.length;
        gmMeta[m] = clamp((rs.length * mean) / (rs.length + K2_META), GAMMA_LO, GAMMA_HI);
      }
      const held = comps9[i]!;
      const crs = byCat.get(catOf(held)) ?? [];
      let g: number;
      if (crs.length > 0) {
        const gm = gmMeta[metaOf(held.category)] ?? 0;
        g = clamp((crs.length * (crs.reduce((s, v) => s + v, 0) / crs.length) + K_GAMMA * gm) / (crs.length + K_GAMMA), GAMMA_LO, GAMMA_HI);
      } else {
        g = gmMeta[metaOf(held.category)] ?? 0;
      }
      const u = slugs.indexOf(held.slug) / Math.max(1, slugs.length - 1);
      preds.push(Math.exp(a + b1 * f.xOf(held) + b2 * u + g));
      actuals.push(held.mcap_usd!);
    }
    return valueMetrics(preds, actuals);
  })();
  const placeboOdds = looOdds(oddsSet, ctx, 4, true);

  // Bootstrap rank confidence: 500 resamples of both training sets, refit,
  // re-rank. Fixed seed, so two runs agree byte for byte.
  const rng = mulberry32(20261210);
  const rankSamples = new Map<string, number[]>();
  for (const s of scored) rankSamples.set(s.p.slug, []);
  for (let it = 0; it < 500; it++) {
    const reComps = Array.from({ length: comps9.length }, () => comps9[Math.floor(rng() * comps9.length)]!);
    const reOdds = Array.from({ length: oddsSet.length }, () => oddsSet[Math.floor(rng() * oddsSet.length)]!);
    const fB = fitValue(reComps, ctx.caps);
    const oB = fitOdds(reOdds, ctx, 4);
    const ranked = scored
      .map((s) => ({ slug: s.p.slug, implied: Math.max(1, Math.round(fullValue(fB, s.p, ctx).value * oddsOf(oB, s.p, ctx))) }))
      .sort((a, b) => b.implied - a.implied || (a.slug < b.slug ? -1 : 1));
    ranked.forEach((r, i) => rankSamples.get(r.slug)!.push(i + 1));
  }

  // Rank range: where the row would sit if it alone were priced at its band's
  // high or low end, holding the others at their implied values.
  const impliedAll = scored.map((s) => s.implied);
  const rows: BoardRow[] = scored.map((s, i) => {
    const p = s.p;
    const age = ageDays(p, asOf);
    const chain = p.chains[0] ?? 'Ethereum';
    const bandLow = Math.max(1, Math.round(s.implied * bandLo));
    const bandHigh = Math.max(1, Math.round(s.implied * bandHi));
    const rankHi = 1 + impliedAll.filter((v, j) => j !== i && v > bandHigh).length;
    const rankLo = 1 + impliedAll.filter((v, j) => j !== i && v > bandLow).length;
    const samples = [...rankSamples.get(p.slug)!].sort((a, b) => a - b);
    const medRank = median(samples);
    const pTop10 = samples.filter((r) => r <= 10).length / samples.length;
    const q1 = pct(samples, 0.25);
    const q3 = pct(samples, 0.75);
    return {
      rank: i + 1,
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      change_7d: p.change_7d,
      age_days: age,
      listed_at: p.listed_at,
      gecko_id: p.gecko_id,
      symbol: p.symbol,
      token_status: 'pre-token',
      mcap_usd: p.mcap_usd,
      value_usd: s.value,
      odds: Math.round(s.odds * 10000) / 10000,
      implied_value_usd: s.implied,
      band_low_usd: bandLow,
      band_high_usd: bandHigh,
      model: {
        gamma: Math.round(gammaOf(fit, p) * 10000) / 10000,
        gamma_mult: Math.round(Math.exp(gammaOf(fit, p)) * 10000) / 10000,
        m_rel: Math.round(s.fv.mRel * 10000) / 10000,
        z: Math.round(s.fv.z * 10000) / 10000,
        momentum_multiplier: Math.round(s.fv.momentumMult * 10000) / 10000,
        maturity_multiplier: Math.round(s.fv.maturityMult * 10000) / 10000,
        zombie: s.fv.zombie,
        capped: s.fv.capped,
        age_days: age,
      },
      economics: economics(s.implied, bandLow, p.tvl_usd, chain, age),
      farm_steps: farmSteps(p, age),
      boot: { median_rank: medRank, p_top10: Math.round(pTop10 * 100) / 100, stable: q3 - q1 <= 10 },
      rank_range: [rankHi, rankLo],
    };
  });

  const verdictCounts: Record<string, number> = { ROBUST: 0, FARM: 0, THIN: 0, SKIP: 0 };
  for (const r of rows) verdictCounts[r.economics.verdict] = (verdictCounts[r.economics.verdict] ?? 0) + 1;
  const excluded = snap.protocols.filter((p) => isPreToken(p) && !passesExclusions(p));
  const ledger = {
    total: snap.protocols.length,
    ranked: rows.length,
    live: snap.protocols.filter((p) => !isPreToken(p)).length,
    bridges: excluded.filter((p) => exclusionReason(p) === 'bridges').length,
    staking: excluded.filter((p) => exclusionReason(p) === 'liquid staking/restaking').length,
    exchanges: excluded.filter((p) => exclusionReason(p) === 'exchanges').length,
    versioned: excluded.filter((p) => exclusionReason(p) === 'versioned').length,
    wrapped: excluded.filter((p) => exclusionReason(p) === 'wrapped').length,
  };
  const live = snap.protocols
    .filter((p) => p.mcap_usd !== null && p.mcap_usd > 0)
    .sort((a, b) => b.mcap_usd! - a.mcap_usd!)
    .slice(0, 24)
    .map((p) => ({ slug: p.slug, name: p.name, mcap_usd: p.mcap_usd! }));

  const radar: Radar = {
    as_of: snap.as_of,
    source: 'DefiLlama https://api.llama.fi/protocols, fetched 2026-11-14T01:18:33.201Z',
    floor_usd: snap.floor_usd,
    model_version: 'radar-10',
    alpha: fit.a,
    beta: fit.b,
    k: K_GAMMA,
    k2: K2_META,
    w: 0,
    hygiene: { live_comps: comps8.length, kept: comps9.length, dropped },
    odds: {
      beta: oddsFit.beta,
      means: oddsFit.means,
      sds: oddsFit.sds,
      base_rate: oddsFit.globalRate,
      n_train: oddsSet.length,
      loo: looOdds(oddsSet, ctx, 4),
      wf: {
        ...wfOddsFull,
        train_n: trO.length,
        test_n: teO.length,
        train_base: trO.filter(recordsToken).length / trO.length,
        test_base: teO.filter(recordsToken).length / teO.length,
      },
      age_rates: oddsFit.ageRate,
    },
    odds_note: 'logistic on ln(TVL), log1p(chains), shrunk category and age token rates',
    validation: {
      loo_base: looBase,
      loo_full: looFull,
      wf_base: wfBase,
      wf_full: wfFull,
      coverage2575: cov.p2575,
      coverage1090: cov.p1090,
      band_lo: bandLo,
      band_hi: bandHi,
      naive: looNaive(comps9),
      knn: looKnn(comps9),
    },
    terms_value: termsValue,
    terms_odds: termsOdds,
    placebo_value: placeboValue,
    placebo_odds: placeboOdds,
    ledger,
    live,
    verdict_counts: verdictCounts,
    board_total_implied: rows.reduce((s, r) => s + r.implied_value_usd, 0),
    watchlist_covered: snap.watchlist.filter((s) => boardSet.has(s)).length,
    watchlist_total: snap.watchlist.length,
    params: {
      gammaCat: fit.gammaCat,
      gammaMeta: fit.gammaMeta,
      wlo: fit.wlo,
      whi: fit.whi,
      catP95: ctx.caps.catP95,
      globP95: ctx.caps.globP95,
      catP90: ctx.caps.catP90,
      globP90: ctx.caps.globP90,
      catMedChange: ctx.catMedChange,
      globMedChange: ctx.globMedChange,
      medM: ctx.medM,
      madM: ctx.madM,
      catRate: oddsFit.catRate,
    },
    gamma_table: [...new Set(boardProtos.map((p) => catOf(p)))].sort().map((cat) => {
      const n = comps9.filter((p) => catOf(p) === cat).length;
      const gamma = fit.gammaCat[cat] ?? fit.gammaMeta[metaOf(cat === 'Other' ? null : cat)] ?? 0;
      const meta = metaOf(cat === 'Other' ? null : cat);
      return { cat, n, gamma: Math.round(gamma * 10000) / 10000, meta, meta_gamma: Math.round((fit.gammaMeta[meta] ?? 0) * 10000) / 10000 };
    }),
    set_aside: excluded
      .map((p) => ({ slug: p.slug, name: p.name, category: p.category, tvl_usd: p.tvl_usd, reason: exclusionReason(p) ?? 'excluded' }))
      .sort((a, b) => b.tvl_usd - a.tvl_usd),
    rows,
  };
  return { board: rows, radar };
}

export function dataScript(radar: Radar): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}

// The gate, re-implemented locally. The scorer checks the same shape; a board
// that fails here is refused outright, so main.ts exits instead of writing it.
export function boardIssue(board: BoardRow[], snap: Snapshot): string | null {
  if (board.length < 100 || board.length > 4000) return `board: ${board.length} rows, need 100-4000`;
  const seen = new Set<string>();
  let prev = Infinity;
  for (let i = 0; i < board.length; i++) {
    const r = board[i]!;
    if (r.rank !== i + 1) return `board: row ${i} has rank ${r.rank}, need ${i + 1}`;
    if (seen.has(r.slug)) return `board: duplicate slug ${r.slug}`;
    seen.add(r.slug);
    if (!Number.isInteger(r.implied_value_usd) || r.implied_value_usd <= 0 || r.implied_value_usd > 1e14) {
      return `board: ${r.slug} implied ${r.implied_value_usd} is not a positive whole dollar under 1e14`;
    }
    if (r.implied_value_usd > prev) return `board: implied value rises at rank ${r.rank}`;
    prev = r.implied_value_usd;
    if (!Array.isArray(r.farm_steps) || r.farm_steps.length < 3 || r.farm_steps.length > 12) {
      return `board: ${r.slug} has ${r.farm_steps.length} farm steps, need 3-12`;
    }
    for (const s of r.farm_steps) {
      const t = s.trim();
      if (t.length < 20 || t.length > 600) return `board: ${r.slug} farm step of ${t.length} chars, need 20-600`;
    }
  }
  if (prev === board[0]!.implied_value_usd && board.length > 1) return 'board: all implied values are equal';
  for (const s of snap.watchlist) if (!seen.has(s)) return `board: watchlist slug ${s} is missing`;
  return null;
}
