"""Run many model configurations through the same walk-forward folds.

Every configuration's per-era scores are kept, not just the best one's. That
matters: after trying 20 configurations, the best looks good partly by luck.
:func:`audit` hands the whole score matrix to ``trialcount`` (the
multiple-testing tool in this series) to ask whether the winner really beats
the baseline.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from eralab.cv import walk_forward_eras
from eralab.data import ERA, TARGET
from eralab.metrics import feature_exposure, per_era_corr, summary
from eralab.models import make_model
from eralab.neutralize import neutralize


@dataclass
class Config:
    name: str
    model: str
    params: dict[str, Any] = field(default_factory=dict)
    neutralize: float = 0.0
    """Share of linear feature exposure removed after prediction (0 = none)."""


def default_grid(fast: bool = False) -> list[Config]:
    """A small, deliberate grid: baselines, ridge, LightGBM, and neutralisation."""
    n = 300 if fast else 2000
    grid = [
        Config("ridge_l1e-2", "ridge", {"lam": 1e-2}),
        Config("ridge_l1", "ridge", {"lam": 1.0}),
        Config("lgbm_d5", "lgbm", {"n_estimators": n}),
        Config("lgbm_d5_neut50", "lgbm", {"n_estimators": n}, neutralize=0.5),
        Config("lgbm_d5_neut100", "lgbm", {"n_estimators": n}, neutralize=1.0),
        Config("lgbm_d3", "lgbm", {"n_estimators": n, "max_depth": 3, "num_leaves": 7}),
        Config("lgbm_d7", "lgbm", {"n_estimators": n, "max_depth": 7, "num_leaves": 127}),
        Config("lgbm_d5_col30", "lgbm", {"n_estimators": n, "colsample_bytree": 0.3}),
    ]
    return grid


@dataclass
class Results:
    scores: pd.DataFrame
    """Per-era numerai_corr, one column per configuration (test eras only)."""
    exposure: pd.DataFrame
    """Per-era RMS feature exposure, one column per configuration."""
    timings: dict[str, float]

    def table(self) -> pd.DataFrame:
        rows = {c: summary(self.scores[c]) for c in self.scores}
        t = pd.DataFrame(rows).T
        t["feature_exposure"] = self.exposure.mean()
        t["fit_seconds"] = pd.Series(self.timings)
        return t.sort_values("sharpe", ascending=False)


def run(
    df: pd.DataFrame,
    features: list[str],
    configs: list[Config],
    target: str = TARGET,
    n_splits: int = 4,
    embargo_days: int = 91,
    verbose: bool = True,
) -> Results:
    """Fit every configuration on every walk-forward fold and score the test eras."""
    df = df.dropna(subset=[target])
    scores: dict[str, list[pd.Series]] = {c.name: [] for c in configs}
    expo: dict[str, list[pd.Series]] = {c.name: [] for c in configs}
    timings = dict.fromkeys(scores, 0.0)
    for k, (tr_eras, te_eras) in enumerate(walk_forward_eras(df[ERA], n_splits, embargo_days)):
        tr = df[df[ERA].isin(tr_eras)]
        te = df[df[ERA].isin(te_eras)].copy()
        X_tr = tr[features].to_numpy()
        y_tr = tr[target].to_numpy()
        X_te = te[features].to_numpy()
        if verbose:
            print(
                f"fold {k + 1}: train {len(tr_eras)} eras ({len(tr):,} rows), "
                f"test {len(te_eras)} eras"
            )
        for c in configs:
            t0 = time.perf_counter()
            m = make_model(c.model, **c.params)
            m.fit(X_tr, y_tr)
            te["pred"] = m.predict(X_te)
            if c.neutralize > 0:
                te["pred"] = neutralize(te, "pred", features, c.neutralize)
            timings[c.name] += time.perf_counter() - t0
            scores[c.name].append(per_era_corr(te, "pred", target))
            expo[c.name].append(feature_exposure(te, "pred", features))
    return Results(
        pd.DataFrame({k: pd.concat(v) for k, v in scores.items()}),
        pd.DataFrame({k: pd.concat(v) for k, v in expo.items()}),
        timings,
    )


def audit(results: Results, baseline: str, periods_per_year: float = 52.0) -> Any:
    """Does any configuration beat ``baseline`` after accounting for the search?

    Uses per-era score *differences* versus the baseline as "returns" and runs
    trialcount's audit on them. Requires ``pip install trialcount``.
    """
    from trialcount import audit as tc_audit

    diff = results.scores.drop(columns=[baseline]).sub(results.scores[baseline], axis=0)
    return tc_audit(
        diff.dropna(),
        periods_per_year=round(periods_per_year),
        pbo_blocks=min(16, 2 * (len(diff) // 8)) or 2,
        n_boot=2000,
    )


def feature_importance_drift(
    df: pd.DataFrame, features: list[str], target: str = TARGET, window_eras: int = 52
) -> pd.DataFrame:
    """Per-era correlation of each feature with the target, smoothed over a
    rolling window. Shows which features flip sign over time (regime risk)."""

    def one(g: pd.DataFrame) -> pd.Series:
        X = g[features].to_numpy(dtype=np.float32)
        y = g[target].to_numpy(dtype=np.float32)
        X = X - X.mean(axis=0)
        y = y - y.mean()
        den = np.sqrt((X**2).sum(axis=0) * (y**2).sum())
        return pd.Series(
            np.where(den > 0, X.T @ y / np.where(den > 0, den, 1), 0.0), index=features
        )

    per_era = df.dropna(subset=[target]).groupby(ERA).apply(one)
    return pd.DataFrame(per_era.rolling(window_eras, min_periods=window_eras // 2).mean())
