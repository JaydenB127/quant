# -*- coding: utf-8 -*-
"""
Hidden Markov Model regime detector.

Fits GaussianHMM on VN-Index returns + realised vol to identify
bull / sideways / bear states.  Uses expanding window to avoid look-ahead.
"""
from __future__ import annotations
import logging
import numpy as np
import pandas as pd
from ..config import CFG

logger = logging.getLogger(__name__)


def _safe_import_hmmlearn():
    try:
        from hmmlearn.hmm import GaussianHMM
        return GaussianHMM
    except ImportError:
        raise ImportError("hmmlearn is required: pip install hmmlearn")


def fit_hmm_expanding(
    index_df: pd.DataFrame,
    n_states: int = 3,
    min_train_days: int = 252,
    covariance_type: str = "full",
    n_iter: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Fit GaussianHMM on expanding window — at each time T, model is trained
    on [0, T-1] only (no look-ahead).

    Features used: [returns, realised_vol_20d].

    Parameters
    ----------
    index_df : pd.DataFrame
        Indexed by date with columns [returns, close].
    n_states : int
        Number of hidden states.
    min_train_days : int
        Minimum days before first prediction.
    covariance_type : str
        HMM covariance type.
    n_iter : int
        EM iterations.
    seed : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        Columns: [hmm_state, hmm_prob], indexed by date.
    """
    GaussianHMM = _safe_import_hmmlearn()

    df = index_df.copy()
    df = df.dropna(subset=["returns"])

    # Compute realised vol
    df["rvol_20"] = df["returns"].rolling(20, min_periods=10).std()
    df = df.dropna(subset=["rvol_20"])

    obs_cols = ["returns", "rvol_20"]
    dates = df.index.tolist()
    n = len(dates)

    states = np.full(n, np.nan)
    probs = np.full(n, np.nan)

    # Refit every 60 trading days to balance speed vs. freshness
    refit_interval = 60
    model = None
    last_fit = 0

    for t in range(min_train_days, n):
        if model is None or (t - last_fit) >= refit_interval:
            train_data = df[obs_cols].iloc[:t].values
            try:
                model = GaussianHMM(
                    n_components=n_states,
                    covariance_type=covariance_type,
                    n_iter=n_iter,
                    random_state=seed,
                )
                model.fit(train_data)
                last_fit = t
            except Exception as exc:
                logger.warning("HMM fit failed at t=%d: %s", t, exc)
                continue

        # Predict current state using data up to t (inclusive for state,
        # but the observation at t itself is already "known" at end of day t)
        try:
            obs_seq = df[obs_cols].iloc[:t + 1].values
            hidden_states = model.predict(obs_seq)
            posteriors = model.predict_proba(obs_seq)
            states[t] = hidden_states[-1]
            probs[t] = posteriors[-1, int(hidden_states[-1])]
        except Exception:
            pass

    # Sort states by mean return so that state 0 = bull, 2 = bear
    result = pd.DataFrame(
        {"hmm_state": states, "hmm_prob": probs},
        index=df.index,
    )
    result = _relabel_states_by_return(result, df["returns"])

    logger.info(
        "HMM regime detection complete. State distribution:\n%s",
        result["hmm_state"].value_counts().to_string(),
    )
    return result


def _relabel_states_by_return(
    regime_df: pd.DataFrame,
    returns: pd.Series,
) -> pd.DataFrame:
    """Relabel HMM states so 0=bull (highest return), 2=bear (lowest)."""
    df = regime_df.copy()
    valid = df["hmm_state"].notna()
    if valid.sum() == 0:
        return df

    mean_ret = {}
    for s in df.loc[valid, "hmm_state"].unique():
        mask = df["hmm_state"] == s
        mean_ret[s] = returns[mask].mean()

    # Sort states by mean return descending
    sorted_states = sorted(mean_ret, key=mean_ret.get, reverse=True)
    mapping = {old: new for new, old in enumerate(sorted_states)}
    df["hmm_state"] = df["hmm_state"].map(mapping)

    return df
