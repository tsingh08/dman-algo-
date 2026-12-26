"""Flattest put skew, weekly. Steep OTM put skew (iv_put95 - atm_iv) marks
informed demand for downside insurance and predicts LOWER stock returns
(Xing-Zhang-Zhao 2010); the effect persists for weeks. This desk is
long-only, so the usable side is the other end: each Monday close, among the
optioned liquid universe, buy the quartile with the FLATTEST put skew --
names where nobody is paying up for crash protection. The seller of that
protection is cheap because informed option traders see no left tail; the
stockholder collects the difference. Options flow is logged daily only since
2026-12-22 (no history), so FORWARD_ONLY: judged on forward paper trades.
Hold 5, re-formed weekly."""
import pandas as pd

HOLD = 5
FORWARD_ONLY = True   # opt_* exists only from 2026-12-22
START = "2026-12-28"  # registered 2026-12-26; no entries predate the freeze


def rule(open_, close, dv, x):
    put95 = x["opt_iv_put95"].reindex_like(close)
    atm = x["opt_atm_iv"].reindex_like(close)
    skew = put95 - atm
    liquid = (close >= 5) & (dv.rolling(20).mean().shift(1) >= 10e6)
    r = skew.where(liquid).rank(axis=1, pct=True)
    mon = pd.Series([d.weekday() == 0 for d in close.index], index=close.index)
    aft = pd.Series([str(d)[:10] >= START for d in close.index], index=close.index)
    return (r <= 0.25).mul(mon, axis=0).mul(aft, axis=0).astype(bool)
