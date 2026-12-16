"""eralab: era-aware alpha research on Numerai data."""

from eralab.data import feature_set, load, synthetic
from eralab.experiment import Config, default_grid, run
from eralab.metrics import numerai_corr, per_era_corr, summary

__version__ = "0.1.0"
__all__ = [
    "Config",
    "default_grid",
    "feature_set",
    "load",
    "numerai_corr",
    "per_era_corr",
    "run",
    "summary",
    "synthetic",
]
