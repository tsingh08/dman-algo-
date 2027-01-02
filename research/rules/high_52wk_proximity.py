"""52-week-high proximity (George-Hwang 2004). Traders anchor on the 52-week
high: when good news pushes a stock near that salient level they are slow to
pay above it (sellers anchored at 'the high' supply stock), so news is
incorporated slowly and the price drifts up afterward. The buyer is paid for
taking the other side of anchored profit-taking. In GH this nearness measure
dominates plain momentum, and plain momentum's failure here (README) does not
test it. Monthly, long the top decile of close / 252-session high among
liquid names ($5+, $10M+/day prior 20 sessions), decided at the close of the
first session of each month (backward-looking calendar marker), hold 20.
252-session lookback means signals start ~Jan 2023, so train is 2023-24
only."""
import pandas as pd

HOLD = 20


def rule(open_, close, dv, x):
    hi252 = close.rolling(252, min_periods=252).max()
    nearness = close / hi252
    liquid = (close >= 5) & (dv.rolling(20).mean().shift(1) >= 10e6)
    r = nearness.where(liquid).rank(axis=1, pct=True)
    idx = close.index
    month_start = pd.Series(
        [idx[i].month != idx[i - 1].month if i > 0 else False
         for i in range(len(idx))], index=idx)
    return (r >= 0.95).mul(month_start, axis=0).astype(bool)
