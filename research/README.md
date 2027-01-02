# DMan research desk

Every Saturday `.github/workflows/dman_research.yml` runs a Claude session that
reviews the live bot's week and tests ONE new trading idea. This folder is the
desk's whole memory: the agent starts each week with no recollection except
what is written here.

## The protocol (enforced by `tools/research_desk.py`, not by trust)

| Stage | Data | Who sees it | Bar |
|---|---|---|---|
| train | 2022-01 .. 2024-12 | the agent, while it tunes | none (information only) |
| holdout | 2025-01 .. registration day | nobody until the rule is frozen | mean > 0 vs SPY, date-clustered t >= 2, both halves > 0, every calendar year > 0 |
| forward | after registration | paper trades as the market prints | judged once at 30 trades / 15 days: mean > 0, t >= 2, both halves > 0 |

* One registration a week. At most 12 train runs per idea.
* A registered rule is frozen by hash. Changing it voids it (`TAMPERED`);
  a better version is a new id.
* Holdout and forward verdicts are written once and never recomputed.
* Every entry must be executable: close >= $5 and >= $10M/day over the prior
  20 sessions. Long only. Entry next open, exit after `HOLD` closes, 0.15%
  round trip, measured against SPY over the same days.
* `CANDIDATE` = passed both. **Nothing here trades.** Real money needs the
  operator's explicit approval and a separate, human-started change to the
  live bot at probation size.

Most weeks the honest answer is "nothing new survived". That is the desk
working, not failing.

## Writing a rule

`research/rules/<id>.py`, id = lowercase letters/digits/underscores:

```python
"""One paragraph: the hypothesis and WHY it should work (who is on the
other side of the trade, what risk is being paid for)."""
import numpy as np, pandas as pd

HOLD = 5          # sessions, 1..60

def rule(open_: pd.DataFrame, close: pd.DataFrame, dv: pd.DataFrame) -> pd.DataFrame:
    """date x symbol booleans, decided at t's CLOSE using data up to t only.
    dv = close * volume. SPY is a column. Never use shift(-k) or any
    full-sample statistic (global mean, rank over all dates)."""
    ...
```

Data available: split-adjusted daily open, close, dollar volume for every US
listing incl. delisted names (no high/low, no fundamentals, no news).

## Non-price data (added 2026-12-22, operator request)

Declare `rule(open_, close, dv, x)` and `x` is a dict of date x symbol frames
on the same session index (columns = the symbols each source covers; use
`x[k].reindex_like(close)`). NaN = no data, never zero. `x` is cut exactly like
the bars: train mode never shows holdout rows, and the lookahead check
recomputes with `x` cut short too. Built by `tools/research_data.py`.

| key | source | from | known at |
|---|---|---|---|
| `short_ratio` | FINRA Reg SHO daily short volume / total (off-exchange prints only, so ~0.3-0.6 is normal; market makers' hedging is in it) | 2022-01 | that day's close (posted ~18:00 ET) |
| `ins_buyers`, `ins_officer_buyers`, `ins_buy_usd`, `ins_sellers`, `ins_sell_usd` | SEC Form 4 structured data, open-market P and S codes only (grants, exercises, gifts excluded), joint filings counted once | 2022-01 (needs the SEC_EDGAR_USER_AGENT secret; absent until set) | FILING date, weekend/holiday filings rolled to the next session. Sparse event counts: most cells NaN |
| `opt_call_vol`, `opt_put_vol`, `opt_call_prem`, `opt_put_prem`, `opt_otm_call_vol`, `opt_otm_put_vol`, `opt_call_oi`, `opt_put_oi`, `opt_atm_iv`, `opt_iv_put95`, `opt_iv_call105`, `opt_n_contracts`, `opt_spot` | Alpaca option-chain snapshot after each close, ~116 liquid underlyings (`data/optflow_universe.txt`) | 2026-12-22 ONLY | that day's close |

Insider data arrives in SEC's quarterly sets, so the newest quarter fills in
late: forward rows appear weeks after the filings. That delays a forward
verdict; it does not leak, because every row is dated by its filing.

**Options flow has no history.** Alpaca option bars begin mid-2024 and are
sparse, and the data plan has no historical option aggregates. A rule that
reads `opt_*` sets `FORWARD_ONLY = True`: it skips the holdout and is judged
on forward paper trades at 60 trades (not 30) and 15 days. Registration
REFUSES `FORWARD_ONLY` on a rule that would have traded before today -- it is
for data with no past, not a way around the holdout. Expect the first
options-flow verdicts no earlier than spring 2027.

Published evidence worth testing (not results): insider open-market purchase
clusters, especially several officers buying at once (Lakonishok-Lee 2001,
Cohen-Malloy-Pomorski 2012 "opportunistic" vs routine); short-selling flow
predicting LOWER returns (Diether-Lee-Werner 2009, Boehmer-Jones-Zhang) --
this desk is long-only, so the usable side is "unusually little shorting";
options: implied-vol skew (Xing-Zhang-Zhao 2010: steep put skew -> lower
returns), option/stock volume ratio (Johnson-So 2012: high O/S -> lower
returns), call-put IV spread (Cremers-Weinbaum 2010). Several of these are
short-side effects; long-only versions are weaker.

## Already tested in this repo -- do not re-run these as "new"

All FAILED the bar unless noted (see tools/pit_harness.py and the studies in
tools/ for numbers):

* Momentum of every kind: 20-day high breakouts, gap-and-hold, morning
  runners, low-float runners, day-2 continuation (+0.40 vs SPY, unproven),
  relative-strength leaders after market shocks (negative at every cut).
* Breakout zone (52-week high, +100% off the low, $5-15): mean +0.04%, median
  -2.44% vs SPY, t 0.06.
* Dip in uptrend (above MA200, RSI(2) < 10): n=164k, -0.15% vs SPY, t -4.4,
  every year negative.
* Mean reversion on small caps; the small-cap list itself (-5%/week baseline).
* Earnings: PEAD (beat + gap) ~0 vs SPY; earnings-gap plays day/1d/5d up and
  down all lose 2024-26; straddles -7.7%/trade.
* Calendar: turn-of-month (dead after 2008), pre-holiday (n too small),
  overnight vs intraday (loses net of 1-2bp).
* Machine learning: walk-forward gradient boosting ranker, IC ~0 at $25M+;
  LLM scoring of signals = no better than chance.
* Trend following portfolios (SPY 10-month MA, GTAA5, GEM, rotation): no
  out-of-sample edge over SPY or 60/40.
* 50/200 death cross timing: no edge (38 crosses since 1950).
* Option overlays: SPY put spreads ~SPY with smaller drawdown only WITH a SPY
  core; buying premium loses.
* 1-week reversal, bottom 5% of 5-day return among $100M+/day names, hold 5
  (desk smoke test 2026-12-19): train -0.29% vs SPY (t -1.8), holdout -0.03%.
* "Buy the day's worst decile above MA200 after a -1.25..-1.75% day": h10
  +0.3..+0.7, t ~1 -- 36 cells searched, research only.
* High-volume return premium (GKM: dv >= 3x prior-50d mean, |day ret| <= 2%,
  hold 10, desk 2026-12-19): train n=7022 mean -0.70% vs SPY, t -5.78, all
  years negative. On $10M+ names a quiet volume spike is distribution, not
  attention -- robustly a FADE, not a long.
* Post-index-shock residual reversal (SPY <= -1.5%, residual vs 120d beta
  <= -2.5%, hold 5, desk 2026-12-19): train n=9483 mean -0.31% vs SPY,
  t -2.00, 2022 +0.17 / 2023 -2.09 / 2024 -0.31. Works only in true
  deleveraging regimes; in bull years the beta-adjusted losers had real news.
* FINRA short volume, first three ideas (operator session 2026-12-22, Fridays,
  $5+/$25M+ names, top 5%, hold 5, train 2022-24): lowest 20d short ratio
  (low_short_ratio) n=9584 -0.10% vs SPY t -0.99; largest 5d-vs-60d DROP
  (short_covering_drop) -0.30% t -2.80; largest RISE (short_ratio_spike,
  sign flipped after seeing the drop) -0.27% t -2.31. Both extremes lose:
  the change in short ratio just selects volatile names. The FILTER use was
  tried 2027-01-02 (quiet_short_dip below) and also died; still untried: the
  level on hard-to-borrow names (needs borrow-fee data the desk lacks).
* Group rotation "demand" model (28 sector/theme ETFs, 12-1 + 3m momentum +
  volume surge + vs SMA200, top 3 monthly, operator session 2026-12-22):
  holdout 2023-26 -0.33%/mo vs SPY, IC -0.01; momentum alone -0.12%/mo. Dead.
* Insider purchase clusters, SEC Form 4 open-market buys (desk 2026-12-26):
  2+ distinct buyers incl. an officer within 5 sessions, $100k+, zero insider
  sellers, $5+/$10M+ names, enter on cluster completion. Hold 20: n=793 mean
  -1.28% vs SPY, t -3.32, ALL years negative. Hold 60 (published horizon):
  -0.53%, t -0.95. Officers >= 2 and $250k+ (conviction), hold 60: n=567
  -0.06%, t 0.26, median -0.81%. The Lakonishok-Lee effect does not survive
  the $10M+/day universe at <= 60-session horizons; each tightening improved
  the mean monotonically, which is the overfit gradient -- stopped at 3 runs.
  Untried and possibly real: small/illiquid names (outside this desk's
  executability bar) or 6-12 month holds (outside MAX_HOLD).
* Down-gap absorbed intraday on deep-liquidity names (open gap <= -3%,
  close > open, ADV >= $100M, hold 3, desk 2026-12-19): train n=4844 mean
  -0.19% vs SPY, t -1.01, all years negative.
* Short ratio as a FILTER on 1-week reversal (quiet_short_dip, desk
  2027-01-02): bottom 5% of 5-day return on $5+/$25M+ names AND 5d mean short
  ratio <= pre-dip 60d mean, hold 5. Train n=25017 mean -0.16% vs SPY,
  t -1.04, 2023/2024 negative. The filter added only +0.13% over the
  unfiltered reversal (-0.29%), and tightening it points at the already-dead
  short_covering_drop extreme. Fourth and final form of FINRA short ratio
  tried on this universe; the source carries no usable cross-sectional signal
  at $25M+.
* 52-week-high proximity (George-Hwang, high_52wk_proximity, desk
  2027-01-02): top decile of close/252d-high on $5+/$10M+ names, formed first
  session of each month, hold 20. Train (2023-24 only, 252d burn-in) n=2268
  mean -0.63% vs SPY, t -1.33, halves -1.43/+0.15. Run 1 had a LOOKAHEAD
  (forward-peeking month-end marker), fixed in run 2; numbers are the clean
  run. Anchoring drift does not survive this universe/period.

## Live bot: questions already settled -- do not re-propose

Read by the nightly review bot as well as the desk. Each was measured or
decided; re-opening one needs NEW evidence, not the same idea again.

* Confluence score: saturated (most signals sit at exactly 100, ties fall to
  scan order), but uncapping it does not help -- within a setup the raw total
  is ANTI-predictive of mean P/L (higher total = higher win rate, worse mean;
  audit 2026-10-14). Do not propose ranking or splitting by the raw total.
* Gap minimum stays 1.5% (2.0% removes the biggest winners). Gap & Hold
  conditions are frozen: RSI caps and N-day-high gates remove winners; the
  multi-timeframe hard gate is the fix that stayed.
* Exit: +3% share take-profit with the original stop (2026-12-19, minute-bar
  replay of 165 live signals); 3:1-style targets were among the worst.
  Entry: stop-aware limit (2026-12-20). Both shipped -- tune only with a new
  minute-bar study.
* MAX_POSITIONS stays 5 (negative average in every bucket). Widening the
  auto-trade WATCHLIST was tested and rejected (off-list as bad as on-list).
* Kill switch: killed setups stay off until the operator sends /revive.
  Flagging that "only Day 2 is live" is fine; recommending a re-enable is not
  the bot's call.
* AI/LLM scoring of signals: no better than chance as an entry filter; the
  veto stays SHADOW. Any case for giving it authority must use the tradable
  WATCHLIST subset, not the headline split (alert-only names dominate it).
* DMan calls (2027-01-02, 225 play-rule calls, minute bars): holding longer for
  the runner loses in every form tried (20-25% trails for 3-5 nights, half
  positions, no trail), and so does re-buying a breakout on days 2-4. Recent
  dilution filings (424B, S-1/F-1, S-3/F-3; 7/30 days) do not separate losers.
  What helped was trailing off 1-minute highs, shipped.
* Pre-market gap fade ("biggest gap of 40 awake names, 10 minutes, 10x"):
  zero before costs over 211 days and 6,596 trades (2027-01-02). The account
  cannot short or use margin either.
* Operator decisions (do not re-ask): idle cash stays cash (no SPY parking);
  DMan auto-exec stays ON with real money (no shadow mode); option buys are
  spreads only; CORE_HOLD positions are the operator's and are never stopped
  or exited by the bot; sizing and the PDT floor use Alpaca's equity even
  when its option marks are stale.

## Where an edge could still plausibly live (ideas, not results)

Cross-sectional effects the repo has NOT tested on this universe: industry/sector momentum,
low-volatility / betting-against-beta, liquidity shocks (volume spikes
without price moves), idiosyncratic volatility, max-daily-return (lottery)
avoidance, gap fills on liquid large caps, post-index-shock reversal by beta
bucket. (Note: low-vol/BAB and lottery-avoidance are alphas after beta
adjustment; this harness scores raw mean vs SPY, so they likely fail
mechanically in bull years — design around that before spending runs.) Published anomalies decay
after publication (McLean-Pontiff ~ -30..-50%), so expect most to fail.

Files: `registry.json` (frozen rules), `results.json` (verdicts, written by
the desk only), `train_log.json` (train runs per id), `journal.md` (the
agent's weekly notes -- read it first).
