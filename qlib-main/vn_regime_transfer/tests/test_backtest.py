# -*- coding: utf-8 -*-
"""Tests for backtest execution constraints."""
import numpy as np
import pandas as pd
import pytest

from vn_regime_transfer.validation.metrics import portfolio_metrics, classification_metrics
from vn_regime_transfer.validation.statistical_tests import (
    bootstrap_confidence_interval,
    population_stability_index,
    diebold_mariano_test,
)


class TestMetrics:
    def test_portfolio_metrics(self):
        rng = np.random.RandomState(42)
        returns = pd.Series(rng.normal(0.001, 0.02, 252))
        m = portfolio_metrics(returns)
        assert "sharpe" in m
        assert "max_drawdown" in m
        assert m["max_drawdown"] <= 0

    def test_classification_metrics(self):
        y_true = np.array([0, 1, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 0, 0, 1, 1])
        y_proba = np.array([0.2, 0.8, 0.4, 0.3, 0.9, 0.6])
        m = classification_metrics(y_true, y_pred, y_proba)
        assert "auc_roc" in m
        assert 0 <= m["accuracy"] <= 1


class TestStatisticalTests:
    def test_bootstrap_ci(self):
        data = np.random.RandomState(42).normal(0.01, 0.02, 100)
        result = bootstrap_confidence_interval(data, n_bootstrap=1000)
        assert result["ci_lower"] < result["ci_upper"]
        assert result["ci_lower"] <= result["point_estimate"] <= result["ci_upper"]

    def test_psi(self):
        ref = np.random.RandomState(42).normal(0, 1, 1000)
        cur = np.random.RandomState(42).normal(0.5, 1, 1000)  # shifted
        psi = population_stability_index(ref, cur)
        assert psi > 0
        # Same distribution should have low PSI
        psi_same = population_stability_index(ref, ref)
        assert psi_same < psi

    def test_diebold_mariano(self):
        rng = np.random.RandomState(42)
        actual = rng.randn(100)
        pred1 = actual + rng.randn(100) * 0.1
        pred2 = actual + rng.randn(100) * 0.5
        result = diebold_mariano_test(actual, pred1, pred2)
        assert "dm_statistic" in result
        assert "p_value" in result
