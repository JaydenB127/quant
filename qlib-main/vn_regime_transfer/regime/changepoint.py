# -*- coding: utf-8 -*-
"""
Changepoint detection using ruptures PELT algorithm.
"""
from __future__ import annotations
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _safe_import_ruptures():
    try:
        import ruptures
        return ruptures
    except ImportError:
        raise ImportError("ruptures is required: pip install ruptures")


def detect_changepoints(
    index_df: pd.DataFrame,
    model: str = "rbf",
    min_size: int = 20,
    penalty: float = 10.0,
    min_train_days: int = 252,
) -> pd.DataFrame:
    """
    Detect structural breaks in VN-Index returns using PELT.

    Uses expanding window: at time T, only data [0, T-1] is used.

    Parameters
    ----------
    index_df : pd.DataFrame
        Indexed by date with column [returns].
    model : str
        ruptures cost model.
    min_size : int
        Minimum segment size.
    penalty : float
        Penalty for adding a breakpoint.
    min_train_days : int
        Minimum days before first detection.

    Returns
    -------
    pd.DataFrame
        Columns: [cp_flag, days_since_cp], indexed by date.
    """
    rpt = _safe_import_ruptures()

    df = index_df.copy()
    returns = df["returns"].dropna().values
    dates = df["returns"].dropna().index
    n = len(returns)

    cp_flag = np.zeros(n, dtype=np.int8)
    days_since_cp = np.zeros(n, dtype=np.float64)

    refit_interval = 60
    last_bkps = []
    last_fit = 0

    for t in range(min_train_days, n):
        if t - last_fit >= refit_interval or not last_bkps:
            signal = returns[:t]
            try:
                algo = rpt.Pelt(model=model, min_size=min_size).fit(signal)
                bkps = algo.predict(pen=penalty)
                # Remove last element (= length of signal)
                last_bkps = [b for b in bkps if b < t]
                last_fit = t
            except Exception as exc:
                logger.warning("Changepoint detection failed at t=%d: %s", t, exc)
                continue

        # Is current point a changepoint?
        if t in last_bkps:
            cp_flag[t] = 1

        # Days since last changepoint
        past_bkps = [b for b in last_bkps if b <= t]
        if past_bkps:
            days_since_cp[t] = t - max(past_bkps)
        else:
            days_since_cp[t] = t - min_train_days

    result = pd.DataFrame(
        {"cp_flag": cp_flag, "days_since_cp": days_since_cp},
        index=dates,
    )

    n_cp = cp_flag.sum()
    logger.info("Detected %d changepoints in %d trading days", n_cp, n)
    return result
