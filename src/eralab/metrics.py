"""Numerai-style scoring, done era by era.

Numerai scores each era (date) separately and treats each era as one data
point, because stocks in the same week move together. A model is judged by the
average per-era score *and* how steady it is across eras.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from eralab.data import ERA


def numerai_corr(preds: np.ndarray, target: np.ndarray) -> float:
    """Numerai's correlation for one era (from the official docs).

    Rank the predictions, map ranks to a normal distribution, raise both sides
    to the power 1.5 (keeping the sign) to stress the tails, then correlate.
    """
    p = pd.Series(preds)
    ranked = (p.rank(method="average").to_numpy() - 0.5) / p.count()
    g = stats.norm.ppf(ranked)
    t = np.asarray(target, dtype=float)
    t = t - t.mean()
    g15 = np.sign(g) * np.abs(g) ** 1.5
    t15 = np.sign(t) * np.abs(t) ** 1.5
    return float(np.corrcoef(g15, t15)[0, 1])


def per_era_corr(df: pd.DataFrame, pred_col: str, target_col: str) -> pd.Series:
    """numerai_corr for every era: a time series of scores."""
    d = df[[ERA, pred_col, target_col]].dropna()
    return d.groupby(ERA).apply(
        lambda g: numerai_corr(g[pred_col].to_numpy(), g[target_col].to_numpy())
    )


def summary(scores: pd.Series) -> dict[str, float]:
    """Mean, standard deviation, Sharpe (mean/std), hit rate and max drawdown
    of a per-era score series."""
    s = scores.dropna()
    cum = s.cumsum()
    return {
        "mean": float(s.mean()),
        "std": float(s.std()),
        "sharpe": float(s.mean() / s.std()) if s.std() > 0 else float("nan"),
        "hit_rate": float((s > 0).mean()),
        "max_drawdown": float((cum - cum.cummax()).min()),
        "n_eras": len(s),
    }


def feature_exposure(df: pd.DataFrame, pred_col: str, features: list[str]) -> pd.Series:
    """Per-era root-mean-square correlation between predictions and features.

    High exposure means the model is mostly a bet on a few features, which is
    risky when those features stop working.
    """

    def one(g: pd.DataFrame) -> float:
        X = g[features].to_numpy(dtype=np.float32)
        X = X - X.mean(axis=0)
        p = g[pred_col].to_numpy(dtype=np.float32)
        p = p - p.mean()
        denom = np.sqrt((X**2).sum(axis=0) * (p**2).sum())
        c = np.where(denom > 0, X.T @ p / np.where(denom > 0, denom, 1.0), 0.0)
        return float(np.sqrt(np.mean(c**2)))

    return df.groupby(ERA).apply(one)
