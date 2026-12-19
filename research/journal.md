# Research desk journal

Newest week first. One entry per Saturday run: what the live bot did, which
idea was tested and why, its train result, and what to try next.

## 2026-12-19 — desk week 1: three ideas tried, none registered

> CORRECTION (operator session, same day): the "live week" below is WRONG.
> dman_live_outcomes.csv is the paper outcome of every alerted signal; Low
> Float Catalyst is kill-switched and alert-only. The bot placed ZERO trades
> Dec 14-18 (no is_live rows in dman_win_rate.json). Real trades = is_live
> rows only. The research part of this entry stands.

**Live week (exits Dec 14–18, from dman_live_outcomes.csv):** 10 closes.
Wins: PUSA +100.44% (Low Float Catalyst, 15-session time exit), NEXR +7.41%.
Losses: CABO -18.0, BRNX -19.99, HCAI -20.0, IMCC -20.01 — all Low Float
Catalyst day-1 stops. Scratches: EHGO, ARTL, MANE (-0.33), XENE. December so
far shows the same shape: 13 Low Float Catalyst stop-outs at ~-18..-20% vs
two low-float wins (NEXR, PUSA) — the book is paying for lottery tickets and
PUSA covered the month's tab. dman_positions.json is empty (no open swing
risk). Core holds per flags (operator's, not questioned): GOOGL, META, TSM,
AVGO, NVDA Jun-27 160/170 calls, AMD Jul-27 610/620 calls. Possible tracking
gap: dman_monthly_pnl.json has nothing after Dec 10 (backfill ABTS -0.71%)
while the outcomes CSV has closes through Dec 18. Only one commit in 8 days
(the research-desk feature itself).

**Idea 1 — volume_shock_quiet** (GKM high-volume return premium: dv >= 3x
prior-50d mean, |day ret| <= 2%, hold 10). Rationale: attention/investor-
recognition premium; holders supply liquidity into the attention spike.
Train, verbatim: "n=7022 days=677 mean -0.70% vs SPY, median -0.45%, beats
SPY 47%, t -5.78, halves -0.77/-0.64, years {'2022': -0.57, '2023': -0.69,
'2024': -0.8}". Dead — and informative: on liquid names a quiet 3x volume
day is distribution. t -5.8 means the FADE side is the real effect, but the
desk is long-only. Not tuned (no tweak flips that sign).

**Idea 2 — shock_day_residual_reversal** (SPY <= -1.5% day, buy names with
return <= beta-implied -2.5%, 120d beta, hold 5). Rationale: indiscriminate
deleveraging flow on shock days; liquidity provider gets paid. Train,
verbatim: "n=9483 days=48 mean -0.31% vs SPY, median -0.54%, beats SPY 46%,
t -2.00, halves +0.29/-0.90, years {'2022': 0.17, '2023': -2.09, '2024':
-0.31}". Only the true 2022 deleveraging year was positive; in bull years
the beta-adjusted losers had real news. Daily price/volume can't separate
flow from information here. Not tuned.

**Idea 3 — downgap_absorbed_largecap** (open gap <= -3%, close > open,
ADV >= $100M, hold 3). Rationale: thin opening auction overshoots; intraday
absorption marks panic > information. Train, verbatim: "n=4844 days=624 mean
-0.19% vs SPY, median -0.22%, beats SPY 48%, t -1.01, halves -0.16/-0.23,
years {'2022': -0.1, '2023': -0.56, '2024': -0.08}". Dead, all years
negative. Not tuned.

**Decision:** nothing registered. All three went into the README
already-tested list with numbers.

**Next worth trying:** 52-week-high proximity (George–Hwang anchoring) —
distinct mechanism from the dead momentum family, though only ~2 train years
of 252d history exist; or industry/sector momentum via liquid names. Also
worth remembering: quiet-volume-spike is a strong NEGATIVE signal (t -5.8) —
usable someday as an avoidance filter on other long rules, not as a rule.

