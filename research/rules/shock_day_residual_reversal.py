"""Post-index-shock liquidity provision: on a day when SPY falls sharply
(<= -1.5%), buy liquid names that fell far MORE than their beta to SPY
implies (residual <= -2.5%). Why it should exist: on market shock days the
selling is dominated by indiscriminate, liquidity-demanding flow -- margin
calls, risk-parity and vol-target deleveraging, ETF redemptions -- which hits
whatever is liquid hardest, regardless of firm news. A stock down much more
than beta-implied on a day when everything is being sold is more likely
price-pressured than newly informed. The buyer supplies liquidity when it is
most expensive and is paid as the pressure unwinds over the next week. The
other side is the forced seller who cannot wait."""
import numpy as np, pandas as pd

HOLD = 5          # price-pressure reversal plays out over days, not weeks

SPY_SHOCK = -0.015   # a genuine market-wide down day
RESID_MIN = -0.025   # fell >= 2.5% beyond what beta to SPY explains


def rule(open_: pd.DataFrame, close: pd.DataFrame, dv: pd.DataFrame) -> pd.DataFrame:
    r = close.pct_change()
    spy = r["SPY"]
    lag_r, lag_spy = r.shift(1), spy.shift(1)
    cov = lag_r.rolling(120, min_periods=60).cov(lag_spy)
    var = lag_spy.rolling(120, min_periods=60).var()
    beta = cov.div(var, axis=0).clip(-1.0, 4.0)
    resid = r.sub(beta.mul(spy, axis=0))
    sig = resid.le(RESID_MIN).mul(spy <= SPY_SHOCK, axis=0)
    sig["SPY"] = False
    return sig.fillna(False).astype(bool)
