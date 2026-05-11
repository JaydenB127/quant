# -*- coding: utf-8 -*-
"""
Statistical tests: Diebold-Mariano, Bootstrap CI, PSI, KS test.
"""
from __future__ import annotations
import logging
import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


def diebold_mariano_test(
    actual: np.ndarray,
    pred1: np.ndarray,
    pred2: np.ndarray,
    h: int = 1,
    loss: str = "squared",
) -> dict:
    """
    Diebold-Mariano test for comparing two forecasts.

    H0: Both forecasts have equal predictive accuracy.
    H1: pred1 is more accurate than pred2 (one-sided).

    Parameters
    ----------
    actual : np.ndarray
        Actual values.
    pred1 : np.ndarray
        Predictions from model 1 (expected to be better).
    pred2 : np.ndarray
        Predictions from model 2.
    h : int
        Forecast horizon.
    loss : str
        Loss function ("squared" or "absolute").

    Returns
    -------
    dict
        {"dm_statistic": float, "p_value": float}
    """
    if loss == "squared":
        e1 = (actual - pred1) ** 2
        e2 = (actual - pred2) ** 2
    elif loss == "absolute":
        e1 = np.abs(actual - pred1)
        e2 = np.abs(actual - pred2)
    else:
        raise ValueError(f"Unknown loss: {loss}")

    d = e1 - e2  # loss differential
    n = len(d)
    mean_d = d.mean()

    # Autocovariance-adjusted variance (Newey-West style)
    gamma_0 = np.var(d, ddof=1)
    gamma_sum = 0
    for k in range(1, h):
        gamma_k = np.cov(d[k:], d[:-k])[0, 1] if len(d[k:]) > 1 else 0
        gamma_sum += gamma_k

    var_d = (gamma_0 + 2 * gamma_sum) / n
    if var_d <= 0:
        return {"dm_statistic": np.nan, "p_value": np.nan}

    dm_stat = mean_d / np.sqrt(var_d)
    p_value = 1 - stats.norm.cdf(dm_stat)  # one-sided

    return {"dm_statistic": dm_stat, "p_value": p_value}


def bootstrap_confidence_interval(
    data: np.ndarray,
    statistic_fn=np.mean,
    n_bootstrap: int = 10_000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict:
    """
    Bootstrap confidence interval for a statistic.

    Parameters
    ----------
    data : np.ndarray
        Data to bootstrap.
    statistic_fn : callable
        Function computing the statistic (e.g. np.mean, np.median).
    n_bootstrap : int
        Number of bootstrap samples.
    ci : float
        Confidence level (e.g. 0.95).
    seed : int
        Random seed.

    Returns
    -------
    dict
        {"point_estimate", "ci_lower", "ci_upper", "std_error"}
    """
    rng = np.random.RandomState(seed)
    n = len(data)
    boot_stats = np.empty(n_bootstrap)

    for i in range(n_bootstrap):
        sample = data[rng.randint(0, n, size=n)]
        boot_stats[i] = statistic_fn(sample)

    alpha = 1 - ci
    lower = np.percentile(boot_stats, 100 * alpha / 2)
    upper = np.percentile(boot_stats, 100 * (1 - alpha / 2))

    return {
        "point_estimate": statistic_fn(data),
        "ci_lower": lower,
        "ci_upper": upper,
        "std_error": boot_stats.std(),
    }


def sharpe_bootstrap_ci(
    daily_returns: np.ndarray,
    n_bootstrap: int = 10_000,
    ci: float = 0.95,
    trading_days: int = 252,
    seed: int = 42,
) -> dict:
    """Bootstrap CI specifically for Sharpe ratio."""
    def sharpe_fn(rets):
        if rets.std() == 0:
            return 0.0
        return rets.mean() / rets.std() * np.sqrt(trading_days)

    return bootstrap_confidence_interval(
        daily_returns, statistic_fn=sharpe_fn,
        n_bootstrap=n_bootstrap, ci=ci, seed=seed,
    )


def population_stability_index(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Population Stability Index for distribution drift detection.

    PSI < 0.10 → no significant shift
    0.10 ≤ PSI < 0.25 → moderate shift
    PSI ≥ 0.25 → significant shift

    Parameters
    ----------
    reference : np.ndarray
        Reference distribution (training period).
    current : np.ndarray
        Current distribution (test period).
    n_bins : int
        Number of bins.

    Returns
    -------
    float
        PSI value.
    """
    eps = 1e-6

    # Create bins from reference
    _, bin_edges = np.histogram(reference, bins=n_bins)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    ref_counts = np.histogram(reference, bins=bin_edges)[0]
    cur_counts = np.histogram(current, bins=bin_edges)[0]

    ref_pct = ref_counts / len(reference) + eps
    cur_pct = cur_counts / len(current) + eps

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return psi


def compute_feature_psi(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    threshold: float = 0.25,
) -> pd.DataFrame:
    """
    Compute PSI for all features.

    Returns
    -------
    pd.DataFrame
        Columns: [feature, psi, drifted]
    """
    results = []
    for col in X_train.columns:
        ref = X_train[col].dropna().values
        cur = X_test[col].dropna().values
        if len(ref) < 10 or len(cur) < 10:
            continue
        psi_val = population_stability_index(ref, cur)
        results.append({
            "feature": col, "psi": psi_val,
            "drifted": psi_val >= threshold,
        })

    df = pd.DataFrame(results).sort_values("psi", ascending=False)
    n_drifted = df["drifted"].sum()
    logger.info("PSI check: %d/%d features drifted (threshold=%.2f)",
                n_drifted, len(df), threshold)
    return df


def ks_test_returns(returns_a: np.ndarray, returns_b: np.ndarray) -> dict:
    """
    KS test: do two return distributions differ?

    Returns
    -------
    dict
        {"ks_statistic": float, "p_value": float}
    """
    stat, p = stats.ks_2samp(returns_a, returns_b)
    return {"ks_statistic": stat, "p_value": p}
