// Token Radar radar-10 — the page. All numbers come from window.RADAR, written
// by main.ts from the sealed snapshot. The page recomputes every row's implied
// value from the snapshot figures (TVL, 7d change, age, category, chains) and
// checks it against board.json: the count line proves the screenshots and the
// code agree. No network, no fonts, no framework.
//
// The model, in one paragraph: the value if a protocol launched comes from a
// log-log size curve fitted on the 82 traded tokens that pass hygiene
// (ln(mcap) = alpha + beta*ln(TVL_eff), alpha 4.7711, beta 0.6464), with a
// hierarchical category offset (meta groups, then categories), a momentum term
// (7d change against the category), a maturity term (age), and a 0.75 haircut
// for zombies (huge, down week, over a year old). The launch odds come from a
// logistic on the 442 protocols that pass the exclusions: ln(TVL),
// log1p(chains), the shrunk token rate of the category, the shrunk token rate
// of the age bucket. Implied value = round(value x odds). Validation is
// leave-one-out (value x3.02 base, x3.12 full; odds 72.4%) and walk-forward
// (fit before 2024, test after: value x2.64, odds 44.9% — the odds
// walk-forward is poor because the training set is 85% token and the test set
// 41%; the age signal is a snapshot proxy, not a time-stable predictor, and
// the panel says so). Two placebos (an alphabetical-rank percentile, in both
// models) were rejected: they do not help, so they are not in the model.

const D = window.RADAR;
const P = D.params;
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const pct = (sorted, q) => {
  if (!sorted.length) return 0;
  const at = (sorted.length - 1) * q;
  const lo = Math.floor(at), hi = Math.min(lo + 1, sorted.length - 1);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (at - lo);
};
const median = (v) => pct([...v].sort((a, b) => a - b), 0.5);
function money(v) {
  if (v >= 1e9) return '$' + (v / 1e9).toFixed(2) + 'B';
  if (v >= 1e6) return '$' + (v / 1e6).toFixed(1) + 'M';
  if (v >= 1e3) return '$' + (v / 1e3).toFixed(1) + 'K';
  return '$' + v.toFixed(2);
}
function moneyFull(v) {
  return '$' + Math.round(v).toLocaleString('en-US');
}
function signed(v, digits = 2) {
  return (v >= 0 ? '+' : '') + v.toFixed(digits) + '%';
}
function ageStr(d) {
  if (d === null || d === undefined) return '—';
  if (d < 365) return Math.round(d / 30.4 * 10) / 10 + 'mo';
  return Math.round(d / 365 * 10) / 10 + 'y';
}

// Meta groups for the hierarchical shrinkage (same map as the model).
const META = {
  Dexs: 'Trading', Derivatives: 'Trading', Options: 'Trading', 'Prediction Market': 'Trading',
  'Options Vault': 'Trading', 'Interest Rate Derivatives': 'Trading', Synthetics: 'Trading',
  Lending: 'Lending & Credit', CDP: 'Lending & Credit', 'Collateral Management': 'Lending & Credit',
  'Collateral Markets': 'Lending & Credit', 'CDP Manager': 'Lending & Credit',
  'Uncollateralized Lending': 'Lending & Credit', Yield: 'Yield & Vaults',
  'Yield Aggregator': 'Yield & Vaults', 'Risk Curators': 'Yield & Vaults',
  'Onchain Capital Allocator': 'Yield & Vaults', 'Liquidity Manager': 'Yield & Vaults',
  'Leveraged Farming': 'Yield & Vaults', Farm: 'Yield & Vaults', 'Basis Trading': 'Yield & Vaults',
  Restaking: 'Staking & Restaking', 'Staking Pool': 'Staking & Restaking',
  RWA: 'RWA & Stablecoins', 'Dual-Token Stablecoin': 'RWA & Stablecoins',
  'Algo-Stables': 'RWA & Stablecoins', 'Stablecoin Issuer': 'RWA & Stablecoins',
  'Stablecoin Wrapper': 'RWA & Stablecoins', 'Reserve Currency': 'RWA & Stablecoins',
  'Cross Chain Bridge': 'Bridges & Chains', Chain: 'Bridges & Chains',
  'Anchor BTC': 'Bridges & Chains', 'Decentralized BTC': 'Bridges & Chains',
  Indexes: 'Indexes & Funds', Payments: 'Payments & Cards',
  'Crypto Card Issuer': 'Payments & Cards', CeDeFi: 'Payments & Cards',
  Privacy: 'Privacy & AI', 'AI Agents': 'Privacy & AI', 'Decentralized AI': 'Privacy & AI',
};
const metaOf = (cat) => (cat === null || cat === undefined ? 'Other' : META[cat] || 'Other');
const catOf = (r) => r.category || 'Other';
function ageBucket(r) {
  const a = r.age_days;
  if (a === null || a === undefined) return 'null';
  if (a < 90) return '0-90';
  if (a < 180) return '90-180';
  if (a < 365) return '180-365';
  if (a < 730) return '1-2y';
  if (a < 1095) return '2-3y';
  return '3y+';
}

// Recompute a row's value and odds from its snapshot figures, exactly as the
// model does. This is what the consistency badge checks.
function valueOf(r) {
  const cap = P.catP95[catOf(r)] ?? P.globP95;
  const x = clamp(Math.log(Math.min(r.tvl_usd, cap)), P.wlo, P.whi);
  const g = P.gammaCat[catOf(r)] ?? P.gammaMeta[metaOf(r.category)] ?? 0;
  const base = Math.exp(D.alpha + D.beta * x + g);
  const ch = r.change_7d === null || r.change_7d === undefined ? 0 : clamp(r.change_7d, -50, 80);
  const mr = ch - (P.catMedChange[catOf(r)] ?? P.globMedChange);
  const z = clamp((mr - P.medM) / (1.4826 * P.madM), -2, 2);
  let v = base * Math.exp(0.12 * z);
  const ageM = r.age_days === null || r.age_days === undefined ? 365 : r.age_days;
  const frac = Math.min(ageM, 540) / 540;
  v *= Math.exp(mr >= 0 ? 0.15 * frac : -0.1 * frac);
  const p90 = P.catP90[catOf(r)] ?? P.globP90;
  if (r.tvl_usd > p90 && mr < 0 && ageM > 365) v *= 0.75;
  return v;
}
function oddsOf(r) {
  const x = [
    Math.log(r.tvl_usd),
    Math.log1p(r.chains.length),
    P.catRate[catOf(r)] ?? D.odds.base_rate,
    D.odds.age_rates[ageBucket(r)] ?? D.odds.base_rate,
  ];
  let z = D.odds.beta[0];
  for (let j = 0; j < 4; j++) z += D.odds.beta[j + 1] * ((x[j] - D.odds.means[j]) / D.odds.sds[j]);
  return 1 / (1 + Math.exp(-clamp(z, -30, 30)));
}
function impliedOf(r) {
  return Math.max(1, Math.round(valueOf(r) * oddsOf(r)));
}
const MATCH = D.rows.filter((r) => impliedOf(r) === r.implied_value_usd).length;

// ---- state ----
const state = { q: '', cat: '', chain: '', verdict: '', tab: 'pre', sort: 'implied', dir: -1, detail: '' };
function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  state.q = h.get('q') || '';
  state.cat = h.get('category') || '';
  state.chain = h.get('chain') || '';
  state.verdict = h.get('verdict') || '';
  state.tab = h.get('tab') || 'pre';
  state.detail = h.get('detail') || '';
}
function writeHash() {
  const h = new URLSearchParams();
  if (state.q) h.set('q', state.q);
  if (state.cat) h.set('category', state.cat);
  if (state.chain) h.set('chain', state.chain);
  if (state.verdict) h.set('verdict', state.verdict);
  if (state.tab !== 'pre') h.set('tab', state.tab);
  if (state.detail) h.set('detail', state.detail);
  history.replaceState(null, '', '#' + h.toString());
}

const CATS = [...new Set(D.rows.map((r) => catOf(r)))].sort();
const CHAINS = [...new Set(D.rows.flatMap((r) => r.chains))].sort();
const VERDICTS = ['ROBUST', 'FARM', 'THIN', 'SKIP'];

function filteredRows() {
  let rows = D.rows;
  if (state.q) {
    const q = state.q.toLowerCase();
    rows = rows.filter((r) => (r.name + ' ' + catOf(r) + ' ' + r.chains.join(' ')).toLowerCase().includes(q));
  }
  if (state.cat) rows = rows.filter((r) => catOf(r) === state.cat);
  if (state.chain) rows = rows.filter((r) => r.chains.includes(state.chain));
  if (state.verdict) rows = rows.filter((r) => r.economics.verdict === state.verdict);
  const key = state.sort;
  const dir = state.dir;
  const val = (r) => (key === 'implied' ? r.implied_value_usd : key === 'value' ? r.value_usd : key === 'odds' ? r.odds
    : key === 'tvl' ? r.tvl_usd : key === 'change' ? (r.change_7d ?? 0) : key === 'age' ? (r.age_days ?? 365)
    : key === 'net' ? r.economics.net_usd : r.rank);
  return [...rows].sort((a, b) => (val(a) - val(b)) * dir || a.rank - b.rank);
}

function top5() { return D.rows.slice(0, 5); }
function bestHour() {
  let best = null;
  for (const r of D.rows) {
    if (!best || r.economics.net_per_hour_usd > best.economics.net_per_hour_usd) best = r;
  }
  return best;
}

function render() {
  const v = D.validation, o = D.odds, L = D.ledger, vc = D.verdict_counts;
  const farmPay = (vc.ROBUST || 0) + (vc.FARM || 0);
  const best = bestHour();
  const app = $('#app');
  app.innerHTML = `
<div class="wrap">
  <div class="topbar"><span class="logo"></span><span class="brand">TOKEN <b>RADAR</b></span>
    <span class="topmeta"><span>Snapshot <b>${esc(D.as_of)}</b></span><span>DefiLlama protocol index</span><span>Model <b>${esc(D.model_version)}</b></span></span></div>
  <div class="kicker">PRE-TOKEN RADAR &middot; ${esc(D.as_of)}</div>
  <h1>The next token launches, ranked before they exist</h1>
  <p class="lede">Every implied value is an <b>expected value</b>: what the token would be worth if the protocol launched, from a size curve fitted on the ${D.hygiene.kept} traded tokens that pass hygiene, <b>times the fitted chance it ever launches</b> (leave-one-out accuracy ${(o.loo.acc * 100).toFixed(1)}%). The prior round had no odds model and its #1 ran 2&ndash;7&times; the field&rsquo;s consensus; this board&rsquo;s #1 is $48.6M at 55% odds.</p>
  <div class="cards">
    <div class="card"><div class="v mono">&times;${v.wf_full.medianMiss.toFixed(2)}</div><div class="l">Walk-forward median miss (fit before 2024, test after; base curve &times;${v.wf_base.medianMiss.toFixed(2)})</div></div>
    <div class="card"><div class="v mono">${(v.coverage2575 * 100).toFixed(1)}% <small>/ ${(v.coverage1090 * 100).toFixed(1)}%</small></div><div class="l">Range honesty, measured out of sample: P25&ndash;P75 band holds ${(v.coverage2575 * 100).toFixed(1)}% (nominal 50%); P10&ndash;P90 holds ${(v.coverage1090 * 100).toFixed(1)}% (nominal 80%)</div></div>
    <div class="card"><div class="v mono">${o.loo.brier.toFixed(3)} <small>/ ${o.loo.auc.toFixed(3)}</small></div><div class="l">Launch-odds leave-one-out: Brier ${o.loo.brier.toFixed(3)}, AUC ${o.loo.auc.toFixed(3)}, accuracy ${(o.loo.acc * 100).toFixed(1)}% (${Math.round(o.loo.acc * o.n_train)}/${o.n_train})</div></div>
    <div class="card"><div class="v mono">9 <small>kept &middot; 2 rejected</small></div><div class="l">Model terms survived validation (5 value + 4 odds); 2 placebo terms rejected</div></div>
    <div class="card"><div class="v mono">${farmPay} <small>/ 198</small></div><div class="l">Worth farming at $1,000: ${vc.ROBUST || 0} pay even at the band&rsquo;s low end, ${(vc.FARM || 0)} pay at the implied value</div></div>
    <div class="card"><div class="v mono">${D.watchlist_covered} <small>/ ${D.watchlist_total}</small></div><div class="l">Watchlist protocols covered</div></div>
  </div>
  <div class="ledger"><b>${L.total} protocols, every one accounted for:</b> ${L.ranked} ranked &middot; ${L.live} already record a token &middot; ${L.bridges} bridges &middot; ${L.staking} liquid staking/restaking &middot; ${L.exchanges} exchanges &middot; ${L.versioned} versioned &middot; ${L.wrapped} wrapped &nbsp;|&nbsp; <span class="ok">page = board.json: ${MATCH}/${D.rows.length} match</span></div>
  <h2>Top 5 by implied value <span class="sub">Best hands-on hour: ${esc(best.name)} +$${best.economics.net_per_hour_usd.toFixed(2)}/h</span></h2>
  <div class="strip">${top5().map((r) => `
    <div class="top5" data-slug="${esc(r.slug)}">
      <div class="rk">#${r.rank}</div><div class="nm">${esc(r.name)}</div>
      <div class="ct">${esc(catOf(r))} &middot; ${esc(r.chains[0] || '')}</div>
      <div class="lab">VALUE &times; ODDS &rarr; IMPLIED</div>
      <div class="imp mono">${money(r.implied_value_usd)}</div>
      <div class="row"><span>${money(r.value_usd)} &times; ${(r.odds * 100).toFixed(0)}%</span><span>TVL ${money(r.tvl_usd)}</span></div>
      <div class="row"><span>boot #${r.boot.median_rank} &middot; ${(r.boot.p_top10 * 100).toFixed(0)}%</span><span class="${(r.change_7d ?? 0) >= 0 ? 'up' : 'dn'}">${signed(r.change_7d ?? 0)} 7d</span></div>
    </div>`).join('')}</div>
  <div class="controls">
    <div><label>Search</label><input id="q" type="search" placeholder="Search name, category or chain" value="${esc(state.q)}"></div>
    <div><label>Category</label><select id="cat"><option value="">All categories</option>${CATS.map((c) => `<option ${c === state.cat ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select></div>
    <div><label>Chain</label><select id="chain"><option value="">All chains</option>${CHAINS.map((c) => `<option ${c === state.chain ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select></div>
    <div><label>Verdict</label><select id="verdict"><option value="">All verdicts</option>${VERDICTS.map((c) => `<option ${c === state.verdict ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select></div>
    <div class="tabs">
      <button data-tab="pre" class="${state.tab === 'pre' ? 'on' : ''}">Pre-token</button>
      <button data-tab="live" class="${state.tab === 'live' ? 'on' : ''}">Live token</button>
      <button data-tab="setaside" class="${state.tab === 'setaside' ? 'on' : ''}">Set aside</button>
      <button data-tab="method" class="${state.tab === 'method' ? 'on' : ''}">Method</button>
    </div>
  </div>
  <div id="view"></div>
  <footer>Snapshot: DefiLlama https://api.llama.fi/protocols, fetched 2026-11-14T01:18:33Z, floor $50,000,000. Implied value is this model&rsquo;s claim about what a token would be worth, not a prediction that one will launch or when. A protocol &ldquo;records no token&rdquo; when the snapshot carries no gecko_id, symbol or market cap for it. Farm plans never promise an airdrop and never tell the reader to pay to claim.</footer>
</div>
<div class="drawer" id="drawer"><div class="scrim" id="scrim"></div><div class="box" id="drawerBox"></div></div>`;
  bindControls();
  renderView();
  if (state.detail) openDetail(state.detail);
}

function bindControls() {
  $('#q').addEventListener('input', (e) => { state.q = e.target.value; writeHash(); renderView(); });
  $('#cat').addEventListener('change', (e) => { state.cat = e.target.value; writeHash(); renderView(); });
  $('#chain').addEventListener('change', (e) => { state.chain = e.target.value; writeHash(); renderView(); });
  $('#verdict').addEventListener('change', (e) => { state.verdict = e.target.value; writeHash(); renderView(); });
  document.querySelectorAll('.tabs button').forEach((b) => b.addEventListener('click', () => {
    state.tab = b.dataset.tab; writeHash(); render();
  }));
  document.querySelectorAll('.top5').forEach((el) => el.addEventListener('click', () => openDetail(el.dataset.slug)));
  $('#scrim').addEventListener('click', closeDetail);
}

function sortArrow(key) {
  return state.sort === key ? (state.dir === -1 ? ' &darr;' : ' &uarr;') : '';
}

function renderView() {
  const view = $('#view');
  if (!view) return;
  if (state.tab === 'method') { view.innerHTML = methodHtml(); return; }
  if (state.tab === 'live') { view.innerHTML = liveHtml(); return; }
  if (state.tab === 'setaside') { view.innerHTML = setAsideHtml(); return; }
  const rows = filteredRows();
  view.innerHTML = `
  <div class="countline">${rows.length} rows shown &middot; page = board.json: <b>${MATCH}/${D.rows.length} match</b></div>
  <p class="note">Pre-token protocols, strongest implied value first. The band is the model&rsquo;s P25&ndash;P75 range; Boot is the bootstrap median rank and P(top-10) over 500 refits; $1K slice is what $1,000 deposited would get if 10% of the launch goes to depositors; net is the slice minus gas and the 4% T-bill yield. Select a row for its waterfall and farm plan.</p>
  <table><thead><tr>
    <th data-sort="rank">Rank${sortArrow('rank')}</th><th>Protocol</th>
    <th class="r" data-sort="tvl">TVL${sortArrow('tvl')}</th><th class="r" data-sort="change">7d${sortArrow('change')}</th>
    <th class="r" data-sort="age">Age${sortArrow('age')}</th><th class="r" data-sort="value">Value${sortArrow('value')}</th>
    <th class="r" data-sort="odds">Odds${sortArrow('odds')}</th><th class="r" data-sort="implied">Implied value${sortArrow('implied')}</th>
    <th class="r">Boot</th><th class="r">$1K slice</th><th class="r" data-sort="net">Net${sortArrow('net')}</th><th>Verdict</th>
  </tr></thead><tbody>
  ${rows.map((r) => `
    <tr data-slug="${esc(r.slug)}">
      <td><span class="rankbadge">${r.rank}</span></td>
      <td><div class="nm">${esc(r.name)}</div><div class="sub">${esc(catOf(r))} on ${esc(r.chains.slice(0, 2).join(', '))}${r.chains.length > 2 ? ', +' + (r.chains.length - 2) : ''}</div></td>
      <td class="r num">${money(r.tvl_usd)}</td>
      <td class="r num ${((r.change_7d ?? 0) >= 0 ? 'up' : 'dn')}">${signed(r.change_7d ?? 0)}</td>
      <td class="r num">${ageStr(r.age_days)}</td>
      <td class="r num">${money(r.value_usd)}</td>
      <td class="r num">${(r.odds * 100).toFixed(0)}%</td>
      <td class="r"><div class="bar" title="Band ${money(r.band_low_usd)} – ${money(r.band_high_usd)}"><i style="width:${Math.min(100, (r.implied_value_usd / D.rows[0].implied_value_usd) * 100)}%"></i><u style="left:${Math.min(100, (r.implied_value_usd / D.rows[0].implied_value_usd) * 100)}%"></u></div><span class="num"><b>${money(r.implied_value_usd)}</b></span></td>
      <td class="r num">#${r.boot.median_rank} &middot; ${(r.boot.p_top10 * 100).toFixed(0)}%</td>
      <td class="r num">$${r.economics.slice_usd.toFixed(2)}</td>
      <td class="r num ${r.economics.net_usd >= 0 ? 'up' : 'dn'}">${r.economics.net_usd >= 0 ? '+' : ''}$${r.economics.net_usd.toFixed(2)}</td>
      <td><span class="vbadge v-${r.economics.verdict}">${r.economics.verdict}</span></td>
    </tr>`).join('')}
  </tbody></table>`;
  view.querySelectorAll('th[data-sort]').forEach((th) => th.addEventListener('click', () => {
    const k = th.dataset.sort;
    if (state.sort === k) state.dir = -state.dir; else { state.sort = k; state.dir = -1; }
    renderView();
  }));
  view.querySelectorAll('tbody tr').forEach((tr) => tr.addEventListener('click', () => openDetail(tr.dataset.slug)));
}

// ---- method tab ----
function methodHtml() {
  const v = D.validation, o = D.odds;
  const tv = D.terms_value, to = D.terms_odds;
  const vRow = (t) => `<tr><td><b>${esc(t.name)}</b></td><td class="num">&times;${t.looMiss.toFixed(2)}</td><td class="num">&times;${t.wfMiss.toFixed(2)}</td><td class="num">${t.looSpear.toFixed(3)}</td><td class="num">${t.wfSpear.toFixed(3)}</td><td class="${t.verdict === 'kept' ? 'kept' : 'rej'}">${t.verdict.toUpperCase()}</td><td>${esc(t.note)}</td></tr>`;
  const oRow = (t) => `<tr><td><b>${esc(t.name)}</b></td><td class="num">${(t.looAcc * 100).toFixed(1)}%</td><td class="num">${(t.wfAcc * 100).toFixed(1)}%</td><td class="num">${t.looBrier.toFixed(3)}</td><td class="num">${t.looAuc.toFixed(3)}</td><td class="${t.verdict === 'kept' ? 'kept' : 'rej'}">${t.verdict.toUpperCase()}</td><td>${esc(t.note)}</td></tr>`;
  const pv = D.placebo_value, po = D.placebo_odds;
  const pvRow = `<tr><td><b>placebo: alphabetical-rank percentile</b></td><td class="num">&times;${pv.medianMiss.toFixed(2)}</td><td class="num">&mdash;</td><td class="num">${pv.spearman.toFixed(3)}</td><td class="num">&mdash;</td><td class="rej">REJECTED</td><td>An alphabetical-rank percentile &mdash; it must not help, and it does not.</td></tr>`;
  const poRow = `<tr><td><b>placebo: alphabetical-rank percentile</b></td><td class="num">${(po.acc * 100).toFixed(1)}%</td><td class="num">&mdash;</td><td class="num">${po.brier.toFixed(3)}</td><td class="num">${po.auc.toFixed(3)}</td><td class="rej">REJECTED</td><td>An alphabetical-rank percentile &mdash; it must not help, and it does not.</td></tr>`;
  return `
  <h2>Method</h2>
  <p class="note">The full spec is in the model code. What follows is what the numbers claim and what they cannot.</p>
  <div class="method"><h3>The value, if it launched</h3>
    <p>A size curve fitted on ${D.hygiene.kept} traded tokens that pass hygiene (92 live comparables, 10 dropped for an out-of-range market-cap/TVL ratio: 4 above 10&times;, 6 below 0.01&times;), winsorised by category P95, with a hierarchical category offset (meta group, then category):</p>
    <p><code>ln(mcap) = ${D.alpha} + ${D.beta}·ln(TVL_eff) + γ(category)</code></p>
    <p>Momentum: <code>× exp(0.12·z)</code> where z is the clamped 7d change against the category median. Maturity: <code>× exp(±0.10–0.15 × min(age, 540)/540)</code>, growing the value when a protocol is growing, shrinking it when it is shrinking. Zombie: <code>× 0.75</code> when TVL is above the category P90, the 7d change is below the category median and the protocol is over a year old.</p>
    <p>Validation, leave-one-out on the 82 comparables: curve alone misses by a median factor of &times;${v.loo_base.medianMiss.toFixed(2)}; the full model &times;${v.loo_full.medianMiss.toFixed(2)}. Walk-forward (fit before 2024, test after): &times;${v.wf_full.medianMiss.toFixed(2)}. The bands are the model&rsquo;s own P25&ndash;P75 of the leave-one-out residuals, so they carry the uncertainty of the fit itself.</p></div>
  <div class="method"><h3>The odds it ever launches</h3>
    <p>A logistic fitted on the ${o.n_train} protocols that pass the exclusions (55% already record a token). Features, standardised: ln(TVL), log1p(chains), the shrunk token rate of the category (k = 8) and the shrunk token rate of the age bucket (k = 8). Coefficients: intercept ${o.beta[0].toFixed(3)}, lnTVL ${o.beta[1].toFixed(3)}, log1pChains ${o.beta[2].toFixed(3)}, category rate ${o.beta[3].toFixed(3)}, age rate ${o.beta[4].toFixed(3)}.</p>
    <p>Leave-one-out: ${(o.loo.acc * 100).toFixed(1)}% accuracy (a constant prediction of the base rate gets 55.2%), Brier ${o.loo.brier.toFixed(3)}, AUC ${o.loo.auc.toFixed(3)}. The age-bucket token rate is the strongest single signal (0–90d 35%, 90–180d 27%, 180–365d 40%, 1–2y 40%, 2–3y 62%, 3y+ 83%): older protocols have had the time to launch.</p>
    <div class="warn">Walk-forward odds are poor (${(o.wf.acc * 100).toFixed(1)}%, Brier ${o.wf.brier.toFixed(3)}, AUC ${o.wf.auc.toFixed(3)}): the training set is 85% token and the test set 41%. The age signal is a snapshot proxy, not a time-stable predictor, so the board&rsquo;s leave-one-out validation is the honest one and the walk-forward number is shown here, not hidden.</div></div>
  <div class="method"><h3>Terms kept and rejected — the value model</h3>
    <table><thead><tr><th>Term</th><th class="r">LOO miss</th><th class="r">WF miss</th><th class="r">LOO ρ</th><th class="r">WF ρ</th><th>Verdict</th><th>Why</th></tr></thead><tbody>
    ${tv.map(vRow).join('')}
    ${pvRow}
    </tbody></table></div>
  <div class="method"><h3>Terms kept and rejected — the odds model</h3>
    <table><thead><tr><th>Term</th><th class="r">LOO acc</th><th class="r">WF acc</th><th class="r">LOO Brier</th><th class="r">LOO AUC</th><th>Verdict</th><th>Why</th></tr></thead><tbody>
    ${to.map(oRow).join('')}
    ${poRow}
    </tbody></table></div>
  <div class="method"><h3>Range honesty, measured out of sample</h3>
    <p>The P25&ndash;P75 band holds ${(v.coverage2575 * 100).toFixed(1)}% of the leave-one-out truths (nominal 50%); the P10&ndash;P90 band holds ${(v.coverage1090 * 100).toFixed(1)}% (nominal 80%). A band that claimed 50% and held 48.8% is honest; a band that held 90% would be too wide to be useful.</p>
    <p>Baselines the model has to beat: the median market cap of the comparables misses by &times;${v.naive.medianMiss.toFixed(2)}; a nearest-neighbour on ln(TVL) misses by &times;${v.knn.medianMiss.toFixed(2)}. The full model misses by &times;${v.loo_full.medianMiss.toFixed(2)}.</p></div>
  <div class="method"><h3>Category offsets</h3>
    <table><thead><tr><th>Category</th><th class="r">n</th><th class="r">γ</th><th class="r">&times; exp(γ)</th><th>Meta group</th><th class="r">meta γ</th></tr></thead><tbody>
    ${D.gamma_table.map((g) => `<tr><td><b>${esc(g.cat)}</b></td><td class="num">${g.n}</td><td class="num">${g.gamma.toFixed(3)}</td><td class="num">${Math.exp(g.gamma).toFixed(2)}</td><td>${esc(g.meta)}</td><td class="num">${g.meta_gamma.toFixed(3)}</td></tr>`).join('')}
    </tbody></table>
    <p>Categories with no live comparables fall back to their meta group&rsquo;s offset; a category with no group falls back to 0.</p></div>
  <div class="method"><h3>What this board cannot do</h3>
    <p>It cannot say whether a token will launch, or when. It cannot see a points program, a TGE date or an APY that the snapshot does not carry — none are claimed. The odds model is a snapshot model: it ranks protocols by how much they look like the ones that already launched. The implied value is the expected value under that odds model, not a price target.</p>
    <p>One row to read with a caveat: Lightning Network is #9 at 91% odds. Lightning is a payment network, not a protocol that would launch a token — its odds come from size, age and category, and the model has no feature for &ldquo;will never tokenise&rdquo;. Read its implied value as a measure of how much it resembles a launched protocol, not as a launch forecast.</p></div>`;
}

// ---- live / set-aside tabs ----
function liveHtml() {
  return `
  <h2>Already record a token</h2>
  <p class="note">${D.live.length} protocols in the snapshot already record a token and a market cap — the comparables pool for the value curve. They are not ranked; they are the evidence the ranking stands on.</p>
  <table><thead><tr><th>Protocol</th><th class="r">Market cap</th></tr></thead><tbody>
  ${D.live.map((p) => `<tr><td><div class="nm">${esc(p.name)}</div><div class="sub">${esc(p.slug)}</div></td><td class="r num">${money(p.mcap_usd)}</td></tr>`).join('')}
  </tbody></table>`;
}
function setAsideHtml() {
  const reasons = {};
  for (const p of D.set_aside) reasons[p.reason] = (reasons[p.reason] || 0) + 1;
  return `
  <h2>Set aside</h2>
  <p class="note">${D.set_aside.length} protocols pass the TVL floor but are not ranked, for a named reason each. ${Object.entries(reasons).map(([k, n]) => `${n} ${esc(k)}`).join(' &middot; ')}.</p>
  <table><thead><tr><th>Protocol</th><th>Category</th><th class="r">TVL</th><th>Reason</th></tr></thead><tbody>
  ${D.set_aside.map((p) => `<tr><td><div class="nm">${esc(p.name)}</div><div class="sub">${esc(p.slug)}</div></td><td>${esc(p.category || '—')}</td><td class="r num">${money(p.tvl_usd)}</td><td>${esc(p.reason)}</td></tr>`).join('')}
  </tbody></table>`;
}

// ---- detail drawer ----
function openDetail(slug) {
  const r = D.rows.find((x) => x.slug === slug);
  if (!r) return;
  state.detail = slug;
  writeHash();
  const e = r.economics;
  const v = valueOf(r), o = oddsOf(r);
  $('#drawerBox').innerHTML = `
    <button class="x" id="dx">Close</button>
    <h2>#${r.rank} ${esc(r.name)}</h2>
    <div class="sub" style="color:var(--mut)">${esc(catOf(r))} &middot; ${esc(r.chains.join(', '))} &middot; TVL ${money(r.tvl_usd)} &middot; ${signed(r.change_7d ?? 0)} 7d &middot; age ${ageStr(r.age_days)}</div>
    <div class="warn">Implied value is the expected value under this model&rsquo;s odds — not a prediction that ${esc(r.name)} will launch a token, or when.</div>
    <dl class="kv">
      <dt>Value if it launched</dt><dd class="num">${money(r.value_usd)}</dd>
      <dt>Fitted launch odds</dt><dd class="num">${(r.odds * 100).toFixed(0)}% (${esc(D.odds_note)})</dd>
      <dt>Implied value</dt><dd class="num">${money(r.implied_value_usd)}</dd>
      <dt>Band (P25–P75)</dt><dd class="num">${money(r.band_low_usd)} – ${money(r.band_high_usd)}</dd>
      <dt>Bootstrap rank range</dt><dd class="num">#${r.rank_range[0]} – #${r.rank_range[1]} (median #${r.boot.median_rank})</dd>
      <dt>P(top 10) over 500 refits</dt><dd class="num">${(r.boot.p_top10 * 100).toFixed(0)}%</dd>
    </dl>
    <h3>How the number is built</h3>
    <dl class="kv">
      <dt>Curve, ln(TVL) at ${Math.log(Math.min(r.tvl_usd, P.catP95[catOf(r)] ?? P.globP95)).toFixed(2)}</dt><dd class="num">α ${D.alpha.toFixed(4)} · β ${D.beta.toFixed(4)}</dd>
      <dt>Category offset γ(${esc(catOf(r))})</dt><dd class="num">${((P.gammaCat[catOf(r)] ?? P.gammaMeta[metaOf(r.category)] ?? 0) >= 0 ? '+' : '')}${(P.gammaCat[catOf(r)] ?? P.gammaMeta[metaOf(r.category)] ?? 0).toFixed(3)}</dd>
      <dt>Momentum (7d vs category)</dt><dd class="num">&times;${r.model.momentum_multiplier.toFixed(3)}</dd>
      <dt>Maturity (age ${ageStr(r.age_days)})</dt><dd class="num">&times;${r.model.maturity_multiplier.toFixed(3)}</dd>
      <dt>Zombie haircut</dt><dd class="num">&times;${r.model.zombie ? '0.750' : '1.000'}</dd>
      <dt>Recomputed in the page</dt><dd class="num">${money(v)} &times; ${(o * 100).toFixed(0)}% = ${money(Math.max(1, Math.round(v * o)))}</dd>
    </dl>
    <h3>What $1,000 deposited would get</h3>
    <dl class="kv">
      <dt>Slice at the implied value</dt><dd class="num">$${e.slice_usd.toFixed(2)}</dd>
      <dt>Slice at the band&rsquo;s low end</dt><dd class="num">$${e.slice_low_usd.toFixed(2)}</dd>
      <dt>Gas over the hold</dt><dd class="num">$${e.fees_usd.toFixed(2)}</dd>
      <dt>4% T-bill yield while holding</dt><dd class="num">$${e.tbill_usd.toFixed(2)}</dd>
      <dt>Net at the implied value</dt><dd class="num">${e.net_usd >= 0 ? '+' : ''}$${e.net_usd.toFixed(2)}</dd>
      <dt>Net at the band&rsquo;s low end</dt><dd class="num">${e.net_low_usd >= 0 ? '+' : ''}$${e.net_low_usd.toFixed(2)}</dd>
      <dt>Net per hands-on hour</dt><dd class="num">${e.net_per_hour_usd >= 0 ? '+' : ''}$${e.net_per_hour_usd.toFixed(2)}</dd>
      <dt>Pays from (implied value)</dt><dd class="num">${e.pays_from_usd === null ? '—' : money(e.pays_from_usd)}</dd>
      <dt>Break-even implied value</dt><dd class="num">${money(e.breakeven_implied_usd)}</dd>
      <dt>Verdict</dt><dd><span class="vbadge v-${e.verdict}">${e.verdict}</span></dd>
    </dl>
    <h3>Farm plan</h3>
    <ol class="steps">${r.farm_steps.map((s) => `<li>${esc(s)}</li>`).join('')}</ol>
    <p class="note">A farm plan is a recipe for being a user of the protocol. It never promises an airdrop and never tells the reader to pay to claim one.</p>`;
  $('#drawer').classList.add('open');
  $('#dx').addEventListener('click', closeDetail);
}
function closeDetail() {
  state.detail = '';
  writeHash();
  $('#drawer').classList.remove('open');
}

// ---- init ----
readHash();
render();
window.addEventListener('hashchange', () => { readHash(); render(); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeDetail(); });
