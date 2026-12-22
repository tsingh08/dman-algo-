"""FINRA short volume is mostly market makers selling short to fill customer
BUY orders, not bearish bets -- so a jump in the short-volume ratio can mark a
surge of buying demand being absorbed. Motivated by short_covering_drop's
train result (the largest DROPS lost -0.30%/trade vs SPY, t -2.80): this is
that rule's sign flipped, decided after seeing it -- treat its train number
as one degree of freedom spent.
Each Friday: among liquid names ($5+, $25M+/day over the prior 20 sessions),
buy the 5% with the largest RISE (sr5 - sr60). Hold 5."""
import pandas as pd

HOLD = 5


def rule(open_, close, dv, x):
    sr = x["short_ratio"].reindex_like(close)
    rise = sr.rolling(5, min_periods=4).mean() - sr.rolling(60, min_periods=40).mean()
    liquid = (close >= 5) & (dv.rolling(20).mean().shift(1) >= 25e6)
    r = rise.where(liquid).rank(axis=1, pct=True, ascending=False)
    fri = pd.Series([d.weekday() == 4 for d in close.index], index=close.index)
    return (r <= 0.05).mul(fri, axis=0).astype(bool)
