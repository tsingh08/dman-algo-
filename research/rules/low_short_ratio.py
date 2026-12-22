"""Lightly shorted liquid stocks outperform (Boehmer-Jones-Zhang 2008; Diether-
Lee-Werner 2009 show short-sale flow predicts LOWER returns, so the long side
is the names short sellers avoid). Informed shorts are on the other side of
the heavily shorted names; here we hold the names they leave alone.
Each Friday: among liquid names ($5+, $25M+/day over the prior 20 sessions),
buy the 5% with the lowest 20-session mean FINRA short-volume ratio. Hold 5."""
import pandas as pd

HOLD = 5


def rule(open_, close, dv, x):
    sr = x["short_ratio"].reindex_like(close)
    sr20 = sr.rolling(20, min_periods=15).mean()
    liquid = (close >= 5) & (dv.rolling(20).mean().shift(1) >= 25e6)
    r = sr20.where(liquid).rank(axis=1, pct=True)
    fri = pd.Series([d.weekday() == 4 for d in close.index], index=close.index)
    return (r <= 0.05).mul(fri, axis=0).astype(bool)
