import numpy as np
import pandas as pd
import pytest

from eralab.cv import walk_forward_eras
from eralab.data import ERA, TARGET, load, synthetic
from eralab.experiment import Config, run
from eralab.metrics import feature_exposure, numerai_corr, summary
from eralab.models import Ridge
from eralab.neutralize import neutralize


def reference_corr(preds, target):
    # copied from the Numerai docs
    from scipy import stats

    preds = pd.Series(preds)
    target = pd.Series(target)
    ranked_preds = (preds.rank(method="average").values - 0.5) / preds.count()
    gauss_ranked_preds = stats.norm.ppf(ranked_preds)
    centered_target = target - target.mean()
    preds_p15 = np.sign(gauss_ranked_preds) * np.abs(gauss_ranked_preds) ** 1.5
    target_p15 = np.sign(centered_target) * np.abs(centered_target) ** 1.5
    return np.corrcoef(preds_p15, target_p15)[0, 1]


def test_numerai_corr_matches_docs():
    rng = np.random.default_rng(0)
    p, t = rng.normal(size=500), rng.integers(0, 5, 500) / 4
    assert numerai_corr(p, t) == pytest.approx(reference_corr(p, t))


def test_numerai_corr_only_uses_ranks():
    rng = np.random.default_rng(1)
    p, t = rng.normal(size=300), rng.integers(0, 5, 300) / 4
    assert numerai_corr(np.exp(3 * p), t) == pytest.approx(numerai_corr(p, t))


def test_summary_fields():
    s = summary(pd.Series([0.01, -0.02, 0.03, 0.02]))
    assert s["hit_rate"] == 0.75
    assert s["max_drawdown"] == pytest.approx(-0.02)


def test_walk_forward_respects_embargo():
    eras = pd.date_range("2015-01-02", periods=300, freq="W-FRI")
    splits = list(walk_forward_eras(eras, n_splits=4, embargo_days=91))
    assert len(splits) == 3  # the first block has too little training data after the embargo
    for tr, te in splits:
        assert (te[0] - tr.max()) >= np.timedelta64(91, "D")
        assert len(set(tr) & set(te)) == 0


def test_neutralize_removes_linear_exposure():
    df = synthetic(n_eras=5, n_stocks=400, n_features=10, seed=2)
    feats = [c for c in df if c.startswith("feature_")]
    df["pred"] = df[feats[:3]].sum(axis=1) + np.random.default_rng(0).normal(size=len(df))
    df["neut"] = neutralize(df, "pred", feats, 1.0)
    assert feature_exposure(df, "neut", feats).max() < 1e-6
    assert feature_exposure(df, "pred", feats).mean() > 0.1


def test_ridge_small_lambda_equals_least_squares():
    rng = np.random.default_rng(3)
    X = rng.integers(0, 5, size=(500, 6)).astype(np.int8)
    y = X @ np.arange(6) * 0.1 + rng.normal(size=500)
    r = Ridge(lam=1e-10).fit(X, y)
    A = np.column_stack([X, np.ones(500)])
    np.testing.assert_allclose(r.coef_, np.linalg.lstsq(A, y, rcond=None)[0][:6], rtol=1e-4)


def test_load_shrinks_to_int8(tmp_path):
    df = synthetic(n_eras=8, n_stocks=50, n_features=5)
    df.loc[0, "feature_001"] = np.nan
    df["feature_country"] = "US"
    df = df.astype({c: "float64" for c in df if c.startswith("feature_0")})
    path = tmp_path / "d.parquet"
    df.to_parquet(path)
    feats = [f"feature_{i:03d}" for i in range(5)] + ["feature_country"]
    out = load(path, feats, every_nth_era=2)
    assert out[ERA].nunique() == 4
    assert out["feature_001"].dtype == np.int8 and out.loc[0, "feature_001"] == 2
    assert "feature_country" not in out
    assert out[TARGET].dtype == np.float32


def test_experiment_finds_synthetic_signal():
    df = synthetic(n_eras=120, n_stocks=400, n_features=12, signal=0.05)
    feats = [c for c in df if c.startswith("feature_")]
    res = run(df, feats, [Config("ridge", "ridge", {"lam": 1.0})], n_splits=3, verbose=False)
    assert res.table().loc["ridge", "mean"] > 0.02


def test_load_parses_text_dates(tmp_path):
    """Numerai v6.0 stores the era as an ISO date string; load() must parse it."""
    import numpy as np
    import pandas as pd

    from eralab.data import ERA, TARGET, load

    dates = pd.date_range("2020-01-03", periods=6, freq="7D").strftime("%Y-%m-%d")
    df = pd.DataFrame(
        {
            ERA: np.repeat(dates, 3),
            "feature_a": np.arange(18) % 5,
            TARGET: np.linspace(0, 1, 18),
        }
    )
    path = tmp_path / "train.parquet"
    df.to_parquet(path)
    out = load(path, ["feature_a"], every_nth_era=2)
    assert pd.api.types.is_datetime64_any_dtype(out[ERA])
    assert out[ERA].nunique() == 3
    assert out["feature_a"].dtype == np.int8
