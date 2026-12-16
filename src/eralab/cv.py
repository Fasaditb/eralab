"""Walk-forward cross-validation by era, with an embargo.

Numerai targets measure returns 20 to 60 business days *after* each date. So
the target of an era in late March already overlaps with prices in May. If a
training era sits just before a test era, its target has "seen" part of the
test period. The embargo drops training eras within ``embargo_days`` before the
test block. Rows are never split inside an era.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd


def walk_forward_eras(
    eras: pd.Series | np.ndarray,
    n_splits: int = 4,
    embargo_days: int = 91,
    min_train_eras: int = 52,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield up to n_splits (train_eras, test_eras) pairs, oldest test block first.

    The last ``n_splits`` blocks of eras are test blocks. Each is trained on all
    eras that end at least ``embargo_days`` before the block starts. A block
    with fewer than ``min_train_eras`` training eras is skipped.
    """
    u = np.sort(np.asarray(pd.unique(pd.to_datetime(pd.Series(eras)))))
    blocks = np.array_split(np.arange(len(u)), n_splits + 1)[1:]
    for b in blocks:
        test = u[b]
        cutoff = test[0] - np.timedelta64(embargo_days, "D")
        train = u[u < cutoff]
        if len(train) < min_train_eras:
            continue
        yield train, test
