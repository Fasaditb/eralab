"""Loading Numerai data without running out of memory, plus a synthetic stand-in.

The Numerai training file has millions of rows (one per stock per week) and
about a thousand features. Stored as 64-bit floats, the full table would need
tens of gigabytes. Every Numerai feature is a bin from 0 to 4, so we keep
features as int8 (one byte each), which is 8 times smaller than float64, and we
read only the columns we need.

Column names (v6): ``date`` groups rows into eras (one era per date),
``numerai_ticker`` identifies the stock, ``target`` is the main target, and
feature columns start with ``feature_``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ERA = "date"
TARGET = "target"


def download(
    version: str = "v6.0",
    dest: str | Path = "data",
    files: tuple[str, ...] = (
        "features.json",
        "train.parquet",
        "validation.parquet",
        "live.parquet",
    ),
) -> list[Path]:
    """Download dataset files with the official ``numerapi`` client (no API key needed).

    Lists what the server offers first, so a renamed file gives a clear error.
    """
    from numerapi import NumerAPI

    napi = NumerAPI()
    available = set(napi.list_datasets())
    out = []
    Path(dest).mkdir(parents=True, exist_ok=True)
    for f in files:
        name = f"{version}/{f}"
        if name not in available:
            options = sorted(a for a in available if a.startswith(version))
            raise FileNotFoundError(f"{name} not offered. Available: {options}")
        path = Path(dest) / version / f
        path.parent.mkdir(parents=True, exist_ok=True)
        napi.download_dataset(name, str(path))
        out.append(path)
    return out


def feature_set(features_json: str | Path, name: str = "small") -> list[str]:
    """Feature names from ``features.json`` (for example "small", "medium", "all")."""
    meta = json.loads(Path(features_json).read_text())
    sets = meta["feature_sets"]
    if name not in sets:
        raise KeyError(f"feature set {name!r} not in {sorted(sets)}")
    return list(sets[name])


def load(
    parquet: str | Path,
    features: list[str],
    targets: tuple[str, ...] = (TARGET,),
    every_nth_era: int = 1,
) -> pd.DataFrame:
    """Read only the needed columns and shrink them.

    * features -> int8 (missing values -> 2, the middle bin, as Numerai does);
      non-numeric features (such as ``feature_country``) are dropped.
    * targets -> float32.
    * ``every_nth_era`` > 1 keeps every n-th era. Targets look 20-60 days ahead,
      so neighbouring weekly eras overlap heavily; thinning saves memory and
      loses little information.
    """
    import pyarrow.parquet as pq

    schema = pq.read_schema(parquet)
    cols = [ERA, *features, *[t for t in targets if t in schema.names]]
    df = pd.read_parquet(parquet, columns=[c for c in cols if c in schema.names])
    # v6.0 stores the era as an ISO date string; the fold splitter needs real dates.
    df[ERA] = pd.to_datetime(df[ERA])
    if every_nth_era > 1:
        eras = np.sort(df[ERA].unique())
        df = df[df[ERA].isin(eras[::every_nth_era])]
    keep = []
    for f in features:
        if f in df and pd.api.types.is_numeric_dtype(df[f]):
            keep.append(f)
    df[keep] = df[keep].fillna(2).astype(np.int8)
    for t in targets:
        if t in df:
            df[t] = df[t].astype(np.float32)
    drop = [f for f in features if f in df and f not in keep]
    return df.drop(columns=drop).reset_index(drop=True)


def memory_gb(df: pd.DataFrame) -> float:
    return float(df.memory_usage(deep=True).sum() / 1e9)


def synthetic(
    n_eras: int = 200,
    n_stocks: int = 1500,
    n_features: int = 60,
    signal: float = 0.03,
    regime_flip_every: int = 50,
    seed: int = 0,
) -> pd.DataFrame:
    """A small fake dataset with the same shape as Numerai's, for tests and demos.

    Each feature is a 0-4 bin. The target (0-1, binned like Numerai's) depends
    weakly on 5 features. One of them switches sign every
    ``regime_flip_every`` eras, so a model that leans on it too much does badly
    in some periods, which is what feature neutralisation is meant to fix.
    """
    rng = np.random.default_rng(seed)
    rows = []
    w = np.zeros(n_features)
    w[:5] = signal * np.array([1.0, 0.8, 0.6, 0.5, 1.5])
    for e in range(n_eras):
        X = rng.integers(0, 5, size=(n_stocks, n_features)).astype(np.int8)
        we = w.copy()
        if (e // regime_flip_every) % 2 == 1:
            we[4] = -we[4]  # the "risky" feature flips
        z = (X - 2.0) @ we + rng.normal(0, 1, n_stocks)
        ranks = (np.argsort(np.argsort(z)) + 0.5) / n_stocks
        tgt = np.digitize(ranks, [0.05, 0.25, 0.75, 0.95]) / 4.0  # 0, .25, .5, .75, 1
        df = pd.DataFrame(X, columns=[f"feature_{i:03d}" for i in range(n_features)])
        df.insert(0, ERA, pd.Timestamp("2010-01-01") + pd.Timedelta(weeks=e))
        df[TARGET] = tgt.astype(np.float32)
        rows.append(df)
    return pd.concat(rows, ignore_index=True)
