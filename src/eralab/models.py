"""Models: a ridge regression (closed form) and LightGBM.

Both expose ``fit(X, y)`` and ``predict(X)``. X is the int8 feature matrix.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Numerai's published starting point for LightGBM (example scripts), scaled
# down in n_estimators so a laptop can run several configurations.
LGBM_DEFAULT: dict[str, Any] = {
    "n_estimators": 2000,
    "learning_rate": 0.01,
    "max_depth": 5,
    "num_leaves": 2**5 - 1,
    "colsample_bytree": 0.1,
    "verbose": -1,
}


@dataclass
class Ridge:
    """Ridge regression solved in closed form: b = (X'X + lam*n*I)^-1 X'y."""

    lam: float = 1.0
    coef_: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mean_: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def fit(self, X: np.ndarray, y: np.ndarray) -> Ridge:
        Xf = X.astype(np.float32)
        self.mean_ = Xf.mean(axis=0)
        Xc = Xf - self.mean_
        n, k = Xc.shape
        A = Xc.T @ Xc + self.lam * n * np.eye(k, dtype=np.float32)
        self.coef_ = np.linalg.solve(
            A.astype(np.float64), (Xc.T @ (y - y.mean())).astype(np.float64)
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (X.astype(np.float32) - self.mean_) @ self.coef_


def make_model(name: str, **params: Any) -> Any:
    if name == "ridge":
        return Ridge(**params)
    if name == "lgbm":
        import lightgbm as lgb

        return lgb.LGBMRegressor(**{**LGBM_DEFAULT, **params})
    raise ValueError(f"unknown model {name!r}")
