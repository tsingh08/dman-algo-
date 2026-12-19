"""Down-gap absorption in deeply liquid names: a stock that gapped down >= 3%
at the open but closed ABOVE its open (intraday buyers absorbed the supply).
Why it should exist: the overnight/opening auction is the thinnest liquidity
of the session -- sellers reacting to overnight news, stop orders and retail
market-on-open flow all transact against a shallow book, so the open
overshoots. When the full intraday book then bids the stock back up all day,
the overnight panic was deeper than the information. The buyer is paid for
providing liquidity the overnight seller demanded at the worst time. Only
names with a deep intraday book (>= $100M/day traded) qualify -- the
asymmetry between overnight and intraday liquidity is the whole mechanism."""
import numpy as np, pandas as pd

HOLD = 3            # gap fills resolve in days

GAP = -0.03         # opened >= 3% below prior close
MIN_DEEP = 100e6    # prior-20-session mean dollar volume


def rule(open_: pd.DataFrame, close: pd.DataFrame, dv: pd.DataFrame) -> pd.DataFrame:
    gap = open_.div(close.shift(1)) - 1.0
    absorbed = close > open_
    deep = dv.shift(1).rolling(20, min_periods=15).mean() >= MIN_DEEP
    sig = (gap <= GAP) & absorbed & deep
    sig["SPY"] = False
    return sig.fillna(False).astype(bool)
