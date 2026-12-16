"""Run the whole pipeline on a small synthetic dataset (no download, ~30 s).

python scripts/demo_synthetic.py
"""

import pandas as pd

from eralab import default_grid, run, synthetic

df = synthetic(n_eras=200, n_stocks=1000, n_features=40)
features = [c for c in df if c.startswith("feature_")]
res = run(df, features, default_grid(fast=True), n_splits=4)
pd.set_option("display.width", 160)
print(res.table().round(4).to_string())
try:
    from eralab.experiment import audit

    print(audit(res, baseline="ridge_l1"))
except ImportError:
    print("(install trialcount for the multiple-testing audit)")
