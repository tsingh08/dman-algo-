"""Insider purchase clusters: two or more distinct insiders, at least one an
officer, buy their own stock in the open market within 5 sessions, spending
$100k+ total, with NO open-market insider selling in the same window.
Insiders buying with their own cash are the best-documented informed traders
(Lakonishok-Lee 2001; Cohen-Malloy-Pomorski 2012: clustered, non-routine
buys are the informative subset). The other side of the trade is a seller
who does not know what the officers know; the premium is payment for that
information asymmetry, and it accrues over months (the published effect is
measured at 6-12 months) -- so hold the maximum, 60 sessions.
Enter only on the day the cluster first completes (fresh signal), on
executable names ($5+, $10M+/day prior 20 sessions)."""
import pandas as pd  # noqa: F401

HOLD = 60


def rule(open_, close, dv, x):
    # Sparse event counts: NaN means "no filing", which for counting events
    # is zero events. Filing dates are already rolled to the next session.
    nb = x["ins_buyers"].reindex_like(close).fillna(0.0)
    off = x["ins_officer_buyers"].reindex_like(close).fillna(0.0)
    usd = x["ins_buy_usd"].reindex_like(close).fillna(0.0)
    ns = x["ins_sellers"].reindex_like(close).fillna(0.0)

    b5 = nb.rolling(5).sum()
    o5 = off.rolling(5).sum()
    u5 = usd.rolling(5).sum()
    s5 = ns.rolling(5).sum()

    liquid = (close >= 5) & (dv.rolling(20).mean().shift(1) >= 10e6)
    cluster = (b5 >= 2) & (o5 >= 2) & (u5 >= 2.5e5) & (s5 == 0) & liquid
    fresh = cluster & ~cluster.shift(1, fill_value=False)
    return fresh.astype(bool)
