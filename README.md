# eralab

**Era-aware alpha research on Numerai's stock-market data, with every configuration audited
for luck.**

[![CI](https://github.com/Fasaditb/eralab/actions/workflows/ci.yml/badge.svg)](https://github.com/Fasaditb/eralab/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)

[Numerai](https://numer.ai) publishes an obfuscated global equity dataset: one row per stock
per week, about a thousand features, and targets that measure each stock's future
(residualised) return. Contestants predict the cross-section of returns each week and are scored
by correlation. It is one of the few public datasets that looks like real alpha research,
and it is large: millions of rows.

`eralab` is a compact, tested research pipeline for it. It focuses on the parts that decide
whether a result is real:

| step | what eralab does | why it matters |
|---|---|---|
| Loading | reads only the needed columns; features as **int8** (bins 0–4), targets float32; optional every-n-th-era thinning | 8× less memory than float64, so the data fit on a laptop |
| Validation | **walk-forward by era with a 91-day embargo**; rows never split inside an era | targets look 20–60 business days ahead, so neighbouring eras leak into each other |
| Scoring | the official `numerai_corr` per era (rank → Gaussian → power 1.5), plus Sharpe, hit rate and drawdown across eras | one era = one data point; stability matters as much as the mean |
| Risk | per-era **feature exposure** and **feature neutralisation** (remove a share of the linear bet on features) | models that lean on a few features fail when those features flip |
| Honesty | keeps the per-era scores of **every** configuration and audits the search with [trialcount](https://github.com/Fasaditb/trialcount) (SPA, Romano–Wolf, PBO) | the best of 8 configurations looks good partly by luck |

## Quick start

```bash
pip install -e ".[dev,plot]"
pip install git+https://github.com/Fasaditb/trialcount      # for the audit step
python scripts/demo_synthetic.py                            # 30 s, synthetic data, no download
python scripts/run_numerai.py --feature-set small           # real data: downloads v6.0 (several GB)
```

`run_numerai.py` downloads `features.json`, `train.parquet` and `validation.parquet` with the
official `numerapi` client (no account needed for data), runs the configuration grid through
four walk-forward folds, audits it, and writes tables, per-era scores and a figure to
`results/` and `docs/`. It never uploads anything.

```python
from eralab import load, feature_set, run, default_grid

feats = feature_set("data/v6.0/features.json", "small")
df = load("data/v6.0/train.parquet", feats, every_nth_era=4)
res = run(df, feats, default_grid())
print(res.table())               # mean / std / Sharpe of per-era numerai_corr, exposure, time
```

## Results

First real run: Numerai v6.0, `small` feature set (100 features), every 4th era
(310 eras, 2003-01 to 2026-09, 1.76 M of the 7.1 M train+validation rows, 0.2 GB in int8 vs 1.4 GB as float64),
`--fast` (300 trees), 4 embargoed walk-forward folds of 62 test eras each.

| Model | Mean per-era corr | Per-era Sharpe |
|---|---|---|
| LightGBM, depth 7 | 0.0132 | 0.89 |
| LightGBM, depth 5 | 0.0130 | 0.87 |
| Ridge, penalty 1 (baseline) | 0.0119 | 0.77 |
| LightGBM, depth 5, fully neutralised | 0.0084 | 0.54 |

Every configuration has a positive mean, with 71-82% of test eras positive, so the features carry
real signal. But the **trialcount audit against the ridge baseline says LIKELY LUCK**:
SPA p = 0.18, Romano-Wolf p = 0.18, PBO = 0.81, implied trials 4.5. None of the
seven other configurations beats the baseline by more than picking the best of seven would
give by chance. (The audit's strongest candidate was ridge with a lighter penalty, whose gain
was the steadiest; LightGBM depth 7 had the highest raw score.) Full neutralisation costs about a third of the signal, which shows how much of it
comes from linear feature exposure.

Caveats: one run, small feature set, reduced trees, thinned eras; results may change with the
full feature set and full training. 98 of 100 features change the sign of their era-level
correlation at least once, which is weak evidence of drift (any zero crossing counts).

The synthetic demo (`scripts/demo_synthetic.py`) checks the plumbing: a known linear signal
is recovered by ridge, full neutralisation removes it, and the audit declines to call any
configuration better than the baseline.

## Tests

`pytest` runs 8 tests. They check that `numerai_corr` matches the formula in Numerai's
documentation and depends only on ranks, that the walk-forward embargo is respected, that
neutralisation removes linear exposure exactly, that ridge matches least squares, that the
loader shrinks dtypes and handles missing and text features, and that the pipeline recovers a
planted signal.

## License

MIT. Numerai data are subject to Numerai's own terms and are not included in this repository.
