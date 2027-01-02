"""Dip without shorts: buy sharp 5-day decliners ONLY when off-exchange short
flow stayed at or below the name's own pre-dip baseline. Short flow is
informed on average (Boehmer-Jones-Zhang; Diether-Lee-Werner), so a decline
that shorts did not join is more likely uninformed selling -- liquidation,
flow, index rebalance -- and should revert, while a decline shorts piled into
carries information and should not be bought. The buyer is paid for providing
liquidity exactly where informed traders are not on the other side. This is
the journal's 'short_ratio as a FILTER' idea: pure 1-week reversal died in
train (-0.29% vs SPY, t -1.8), so the filter must add the separation.
Daily: among liquid names ($5+, $25M+/day prior 20 sessions), 5-day return in
the bottom 5%, and the 5-session mean short ratio (the dip window) at or
below the 60-session mean ending 5 sessions back. Hold 5."""
import pandas as pd

HOLD = 5


def rule(open_, close, dv, x):
    sr = x["short_ratio"].reindex_like(close)
    sr5 = sr.rolling(5, min_periods=4).mean()
    sr60_pre = sr.rolling(60, min_periods=40).mean().shift(5)
    quiet = sr5 <= sr60_pre
    ret5 = close / close.shift(5) - 1
    liquid = (close >= 5) & (dv.rolling(20).mean().shift(1) >= 25e6)
    r = ret5.where(liquid).rank(axis=1, pct=True)
    return ((r <= 0.05) & quiet).astype(bool)
