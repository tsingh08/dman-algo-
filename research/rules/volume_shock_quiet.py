"""High-volume return premium (Gervais-Kaniel-Mingelgrin 2001): a stock whose
dollar volume spikes to a multiple of its own recent average WITHOUT a large
price move tends to outperform over the following weeks. Why it should exist:
the volume shock marks a surge of attention (screens, news scans, newly
engaged buyers) before the price has repriced for the wider ownership base --
Merton's investor-recognition premium. The other side is existing holders
supplying liquidity into the attention spike; the buyer is paid for taking
inventory in a name that is about to be followed by more investors. The quiet
-price condition separates this from earnings gaps and momentum chasing, both
already tested and dead in this repo."""
import numpy as np, pandas as pd

HOLD = 10        # GKM's effect plays out over ~2-4 weeks; 10 sessions is mid

VOL_MULT = 3.0   # an unmistakable shock vs the prior 50-day average
QUIET = 0.02     # |day return| <= 2%: volume event, not a price event


def rule(open_: pd.DataFrame, close: pd.DataFrame, dv: pd.DataFrame) -> pd.DataFrame:
    base = dv.shift(1).rolling(50, min_periods=40).mean()
    shock = dv >= VOL_MULT * base
    quiet = close.pct_change().abs() <= QUIET
    sig = shock & quiet
    if "SPY" in sig.columns:   # index-fund flow is not an attention event
        sig["SPY"] = False
    return sig.fillna(False)
