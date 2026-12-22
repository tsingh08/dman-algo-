"""Short sellers leaving a name: the 5-session mean FINRA short-volume ratio
falls far below its own 60-session mean. Short flow is informed on average
(Boehmer-Jones-Zhang), so a sharp withdrawal of shorting should precede better
returns than the market, and covering itself is buying pressure.
Each Friday: among liquid names ($5+, $25M+/day over the prior 20 sessions),
buy the 5% with the largest drop (sr5 - sr60). Hold 5."""
import pandas as pd

HOLD = 5


def rule(open_, close, dv, x):
    sr = x["short_ratio"].reindex_like(close)
    drop = sr.rolling(5, min_periods=4).mean() - sr.rolling(60, min_periods=40).mean()
    liquid = (close >= 5) & (dv.rolling(20).mean().shift(1) >= 25e6)
    r = drop.where(liquid).rank(axis=1, pct=True)
    fri = pd.Series([d.weekday() == 4 for d in close.index], index=close.index)
    return (r <= 0.05).mul(fri, axis=0).astype(bool)
