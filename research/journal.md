# Research desk journal

Newest week first. One entry per Saturday run: what the live bot did, which
idea was tested and why, its train result, and what to try next.

## 2027-01-02 — desk week 3: short-ratio filter and 52wk-high proximity both dead; nothing registered

**Live week (Dec 26 – Jan 2):** ONE real trade closed — APVO, "DMan Call
(adopted)", entered 2026-12-29, exited 2026-12-30, +1.84%, **+$3.79**. That
closes December at roughly **-$11.69 realized** (GOVX -$0.49, ABTS -$14.99,
APVO +$3.79); January has no closes yet. Open risk: one position, WOK 171 sh
@ $1.0499 (~$180, "DMan Call (adopted)", entered 12-31, stop $0.85 ≈ -$34 to
stop). Core holds per flags (operator's, not questioned): GOOGL, META, TSM,
AVGO shares plus NVDA Jun-27 160/170, AMD Jul-27 610/620, AVGO Jan-27
410/415, GOOGL Feb-27 305/310, TSM Jan-27 360/365 call spreads (the last
three are new this week). Flags also show SETUP_REVIVED_GAP_HOLD (operator
/revive). Alert outcomes (paper, NOT trades): more LFC stop-outs (IMCC
-19.99, and late-Dec tail) plus G&H UUUU -5.51 / OKTA -5.0; KMX scratches.
One commit in 8 days: "fix: DMan auto-buys stop when the daily loss limit is
hit". flat_put_skew forward shows 0/60 trades as of 12-31 — expected, not
broken: first entries formed Mon 12-28 close, hold 5, nothing has closed and
been scored yet. Nothing looks broken.

**Idea 1 — quiet_short_dip** (the journal's #1 next item: short_ratio as a
FILTER). Hypothesis: a bottom-5% 5-day decline that off-exchange short flow
did NOT join (5d mean short ratio <= pre-dip 60d mean) is uninformed selling
and reverts; informed shorts' absence is the signal. $5+/$25M+, hold 5.
Train run 1, verbatim: "n=25017 days=704 mean -0.16% vs SPY, median -0.57%,
beats SPY 46%, t -1.04, halves +0.20/-0.50, years {'2022': 0.33, '2023':
-0.17, '2024': -0.53}". DEAD in one run. The filter moved the unfiltered
reversal only +0.13% (-0.29% → -0.16%), and making it stricter walks toward
short_covering_drop, already dead at t -2.80. Not tuned. This was the fourth
and last sensible form of the FINRA short ratio (low level, drop, rise,
filter): the source has no usable cross-sectional signal at $25M+. README'd.

**Idea 2 — high_52wk_proximity** (George-Hwang anchoring, top of the
price-only backlog). Top decile of close/252d-high, $5+/$10M+, monthly
formation, hold 20; only 2023-24 trainable (252d burn-in). Run 1 tripped the
LOOKAHEAD check — my month-end marker peeked at the next session — fixed to
a backward-looking month-start marker. Clean run 2, verbatim: "n=2268
days=22 mean -0.63% vs SPY, median -1.24%, beats SPY 43%, t -1.33, halves
-1.43/+0.15, years {'2023': -1.43, '2024': 0.15}". DEAD. Consistent with the
momentum graveyard here and McLean-Pontiff decay. Not tuned (2 runs total,
one being the lookahead fix). README'd.

**Decision: nothing registered** — the normal outcome. Both deaths are
clean and informative; no third idea forced (the remaining backlog items
need design work, see below). flat_put_skew's forward clock runs; first
scored trades should appear next week.

**Next worth trying:** (1) gap fills on liquid LARGE caps (distinct from the
dead down-gap-absorbed small/mid test — restrict to $1B+/day names where the
opening auction is the known weak point); (2) insider data in its other
published form — routine vs opportunistic SELLING as an avoid filter is
short-side, but ins_buy_usd as a FILTER on an existing long entry is untried
and cheap; (3) a second FORWARD_ONLY options rule once flat_put_skew has
forward trades on the board (call-put IV spread, Cremers-Weinbaum) — don't
spend the weekly registration before the first one shows it executes. Avoid:
low-vol/BAB and lottery-avoidance as raw long rules — they are
beta-adjusted alphas and this harness scores raw mean vs SPY.

## 2026-12-26 — desk week 2: insider clusters dead in train; flat_put_skew registered FORWARD_ONLY

**Live week (Dec 19–26):** ZERO real trades — no is_live rows in
dman_win_rate.json after Dec 7 (that last one: "Adopted (orphan
reconciliation)", -$0.49). December realized so far is just that -$0.49 plus
the Dec 10 ABTS backfill (-0.71%). dman_positions.json empty — no open swing
risk. Core holds per flags (operator's, not questioned): GOOGL, META, TSM,
AVGO, NVDA Jun-27 160/170 calls, AMD Jul-27 610/620 calls. Alert outcomes
(paper, NOT trades — Low Float Catalyst is kill-switched): ugly week, 8 LFC
stops at ~-20% (BGLC, RETO, IMCC, ATPC, VBIO x2, NAMI, KIDZ) plus Gap & Hold
MP -4.65 / ALM -9.74; only scratches on the other side. The kill switch is
earning its keep. Infra: optflow logger healthy (Dec 22/23/24 logged; Dec 25
holiday); insider build SUCCEEDED — research_extra/insider.pkl exists, the
SEC data-sets path fix of 2026-12-23 worked, so ins_* is live for rules.
Only one commit in 8 days (cache update); daily/monthly P&L logs empty after
Dec 10, consistent with zero trades, not a tracking bug.

**Idea 1 — insider_cluster_buy** (ins_* first fair test, the top item from
last week). 2+ distinct open-market buyers incl. >= 1 officer within 5
sessions, $100k+ total, zero insider sellers, $5+/$10M+ names, enter on
cluster completion. Train, verbatim:
run 1 (hold 20): "n=793 days=412 mean -1.28% vs SPY, median -1.53%, beats
SPY 43%, t -3.32, halves -1.52/-0.99, years {'2022': -1.04, '2023': -1.17,
'2024': -1.82}".
run 2 (hold 60, published horizon is months): "n=769 days=395 mean -0.53%
vs SPY, median -2.04%, beats SPY 46%, t -0.95, halves -0.67/-0.36, years
{'2022': 1.17, '2023': -2.83, '2024': 0.2}".
run 3 (officers >= 2, $250k+, hold 60 — Cohen-Malloy conviction subset):
"n=567 days=325 mean -0.06% vs SPY, median -0.81%, beats SPY 48%, t 0.26,
halves +0.48/-0.63, years {'2022': 1.55, '2023': -1.59, '2024': -0.61}".
DEAD. Each tightening improved the mean monotonically (-1.28 → -0.53 →
-0.06) — that is the overfit gradient, so stopped at 3 of 12 runs. On
$10M+/day names at <= 60 sessions the insider-cluster premium is not there;
the literature effect lives in small caps and 6-12 month holds, both
outside this desk's bars. NOT registered. Added to README tested list.

**Idea 2 — flat_put_skew, REGISTERED (the week's one registration),
FORWARD_ONLY.** Xing-Zhang-Zhao 2010: steep OTM put skew (iv_put95 -
atm_iv) predicts lower returns; long-only usable side = buy the FLATTEST
quartile. Each Monday close, optioned liquid universe (~116 names), hold 5,
START gated to 2026-12-28 so zero entries predate the freeze. Train shows
"n=0 / no trades" by construction (opt_* exists only from 2026-12-22) —
this is NOT evidence of anything; the rule is judged at 60 forward trades /
15 days, expect a verdict no earlier than ~Feb 2027. Registered now exactly
to start that clock, per last week's plan.

**Decision:** insider_cluster_buy dead in train, README'd with numbers;
flat_put_skew registered and frozen (train_runs 1, forward-only).

**Next worth trying:** (1) short_ratio as a FILTER on another entry, not
alone (still untried); (2) a second options-flow candidate for a future
week once skew's forward clock runs — call-put IV spread (Cremers-Weinbaum)
or O/S ratio (Johnson-So) low side; (3) from the price-only backlog:
52-week-high proximity (George-Hwang) or sector momentum via liquid names.
Remember quiet-volume-spike (t -5.8) stays available as a NEGATIVE filter.

## 2026-12-22 — operator session: NEW DATA for the desk + first short-volume tests

Operator: "set up the options flow and insider research, do everything
possible". Built tools/research_data.py; rules can now be
rule(open_, close, dv, x) -- see the README "Non-price data" section.
- FINRA short volume: built, 2022-01..today. First three ideas all died in
  train (README already-tested list): low level -0.10% (t -0.99), big drop
  -0.30% (t -2.80), big rise -0.27% (t -2.31). Both extremes lose = the
  change selects volatile names, no information in the sign.
- SEC Form 4 insider data: code ready and tested, NOT BUILT -- SEC refuses
  requests without a contact in the User-Agent, and the operator must set
  the SEC_EDGAR_USER_AGENT secret. Once present, the desk builds it every
  Saturday. Insider purchase clusters are the best-documented of the new
  ideas: try first (several officers/directors buying, open market, >$X).
- Options flow: logged daily from 2026-12-22 evening (dman_optflow.yml +
  cloud timer). No history, so rules are FORWARD_ONLY (60 forward trades).
  Register one early so its forward clock starts; candidates: steep put
  skew (iv_put95 - atm_iv) as an AVOID filter, call/put premium surge.

NEXT for the desk: (1) insider clusters as soon as ins_* exists; (2) one
FORWARD_ONLY options-flow rule registered early; (3) short ratio only as a
filter on another signal, not alone.

## 2026-12-22 — operator session (not a desk run): group-rotation "demand" model, DEAD

Do not retest without a genuinely new input. Pre-registered before results:
28 sector/theme ETFs (SPY QQQ IWM, 11 SPDR sectors, SMH IGV XBI ITA KRE XHB
IYT GDX URA TAN KWEB GLD TLT ARKK IBB), month-end score = mean percentile
rank of 12-1 momentum, 3m momentum, 20d/120d dollar-volume surge, close vs
SMA200; top 3 equal weight, monthly, 5bp/side. Train 2017-22: composite
+0.07%/mo vs SPY (t 0.14), IC +0.04 (t 0.97); 12-1 momentum alone best
+0.65%/mo (t 1.21); volume surge IC NEGATIVE (-0.047, t -1.56: a surge is
late, matches volume_shock_quiet). HOLDOUT 2023-01..2026-11, run once:
composite -0.33%/mo (t -0.49), IC -0.013; 12-1 momentum -0.12%/mo, IC
-0.008, years 2023 +9.7 vs SPY +20.6, 2024 +8.8 vs +26.2, 2025 +59.8 vs
+16.3, 2026 -12.7 vs +6.9 (boom then bust). 2026 monthly leaders rotated
almost every month (URA Jan, GDX Feb, XLE Mar, SMH Apr, TAN May, XBI Jun,
KWEB Jul, GDX Aug, SMH Sep, XLE Oct, XLY Nov, ARKK Dec). Scripts were in the
operator's local scratchpad (demand/study.py), not committed.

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

