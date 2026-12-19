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
* Down-gap absorbed intraday on deep-liquidity names (open gap <= -3%,
  close > open, ADV >= $100M, hold 3, desk 2026-12-19): train n=4844 mean
  -0.19% vs SPY, t -1.01, all years negative.

## Where an edge could still plausibly live (ideas, not results)

Cross-sectional effects the repo has NOT tested on this universe: industry/sector momentum,
low-volatility / betting-against-beta, liquidity shocks (volume spikes
without price moves), 52-week-high proximity (George-Hwang), idiosyncratic
volatility, max-daily-return (lottery) avoidance, gap fills on liquid large
caps, post-index-shock reversal by beta bucket. Published anomalies decay
after publication (McLean-Pontiff ~ -30..-50%), so expect most to fail.

Files: `registry.json` (frozen rules), `results.json` (verdicts, written by
the desk only), `train_log.json` (train runs per id), `journal.md` (the
agent's weekly notes -- read it first).
