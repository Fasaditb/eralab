"""Full pipeline on the real Numerai data. Run this on your own computer.

    pip install -e ".[dev,plot]"
    pip install git+https://github.com/Fasaditb/trialcount     # for the audit step
    python scripts/run_numerai.py --feature-set small          # start here (~15-30 min)
    python scripts/run_numerai.py --feature-set medium         # bigger, needs ~16 GB RAM

What it does:
1. Downloads features.json, train.parquet and validation.parquet (v6.0) with numerapi.
2. Loads only the needed columns as int8, keeping every 4th era, and reports memory use.
3. Runs every configuration in eralab.experiment.default_grid through 4 walk-forward folds
   with a 91-day embargo, scoring each test era with numerai_corr.
4. Audits the search with trialcount: does any configuration beat the ridge baseline?
5. Writes everything to results/ (tables, per-era scores, figures). Nothing is uploaded.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import pandas as pd

from eralab.data import ERA, TARGET, download, feature_set, load, memory_gb
from eralab.experiment import audit, default_grid, feature_importance_drift, run

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v6.0")
    ap.add_argument("--feature-set", default="small")
    ap.add_argument("--every-nth-era", type=int, default=4)
    ap.add_argument("--fast", action="store_true", help="300 trees instead of 2000")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)
    data_dir = ROOT / "data"

    t0 = time.perf_counter()
    if not args.skip_download:
        download(args.version, data_dir, ("features.json", "train.parquet", "validation.parquet"))
    vdir = data_dir / args.version
    feats = feature_set(vdir / "features.json", args.feature_set)
    parts = [
        load(vdir / f, feats, every_nth_era=args.every_nth_era)
        for f in ("train.parquet", "validation.parquet")
    ]
    df = pd.concat(parts, ignore_index=True).dropna(subset=[TARGET])
    feats = [f for f in feats if f in df.columns]
    info = {
        "version": args.version,
        "feature_set": args.feature_set,
        "n_features": len(feats),
        "rows": len(df),
        "eras": int(df[ERA].nunique()),
        "first_era": str(df[ERA].min())[:10],
        "last_era": str(df[ERA].max())[:10],
        "memory_gb_int8": round(memory_gb(df), 2),
        "memory_gb_if_float64": round(len(df) * len(feats) * 8 / 1e9, 2),
        "load_seconds": round(time.perf_counter() - t0, 1),
        "machine": platform.processor() or platform.machine(),
    }
    print(json.dumps(info, indent=2))

    res = run(df, feats, default_grid(fast=args.fast), n_splits=4)
    table = res.table()
    print(table.round(4).to_string())
    tag = f"{args.version}_{args.feature_set}"
    table.to_csv(RES / f"summary_{tag}.csv")
    res.scores.to_csv(RES / f"per_era_scores_{tag}.csv")
    info["fit_seconds_total"] = round(sum(res.timings.values()), 1)
    (RES / f"run_info_{tag}.json").write_text(json.dumps(info, indent=2))

    try:
        rep = audit(res, baseline="ridge_l1", periods_per_year=52 / args.every_nth_era)
        (RES / f"audit_{tag}.txt").write_text(str(rep) + "\n")
        print(rep)
    except ImportError:
        print("trialcount not installed: skipping the audit")

    drift = feature_importance_drift(df, feats)
    flips = ((drift > 0).any() & (drift < 0).any()).sum()
    print(
        f"{flips} of {len(feats)} features changed the sign of their correlation with the target over time"
    )
    drift.iloc[-1].sort_values().to_csv(RES / f"feature_corr_latest_{tag}.csv")

    try:
        plot(res.scores, tag)
    except ImportError:
        pass


def plot(scores: pd.DataFrame, tag: str) -> None:
    import matplotlib.pyplot as plt

    colours = ["#257de0", "#f47230", "#00b894", "#6b6b6b"]
    best = scores.mean().sort_values(ascending=False).index[:3].tolist()
    show = [*best, "ridge_l1"] if "ridge_l1" not in best else best
    fig, ax = plt.subplots(figsize=(9, 4))
    for c, col in zip(show, colours):
        ax.plot(scores.index, scores[c].cumsum(), label=c, color=col, lw=2 if c in best else 1.5)
    ax.set_title("Cumulative numerai_corr over walk-forward test eras", loc="left")
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / f"cumulative_{tag}.png", dpi=150)


if __name__ == "__main__":
    main()
