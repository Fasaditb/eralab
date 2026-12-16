"""Feature neutralisation.

If a model's predictions are largely a linear bet on a few features, it does
badly whenever those features stop working. Neutralising removes (a share of)
the part of the predictions that a linear combination of the features can
explain, era by era:

    p_neutral = p - proportion * F (F^+ p)

where F holds the centred features of that era and F^+ is the pseudo-inverse
(least squares). proportion = 1 removes all linear exposure; 0.5 removes half.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eralab.data import ERA


def neutralize_era(preds: np.ndarray, F: np.ndarray, proportion: float = 1.0) -> np.ndarray:
    p = preds.astype(np.float64) - preds.mean()
    X = F.astype(np.float64)
    X = X - X.mean(axis=0)
    coef, *_ = np.linalg.lstsq(X, p, rcond=None)
    out = p - proportion * (X @ coef)
    sd = out.std()
    return out / sd if sd > 0 else out


def neutralize(
    df: pd.DataFrame, pred_col: str, features: list[str], proportion: float = 1.0
) -> pd.Series:
    """Neutralise ``pred_col`` against ``features`` separately in every era."""
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for _, g in df.groupby(ERA):
        out.loc[g.index] = neutralize_era(
            g[pred_col].to_numpy(), g[features].to_numpy(), proportion
        )
    return out
