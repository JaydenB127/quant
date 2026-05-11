# -*- coding: utf-8 -*-
"""
Main pipeline entry point.

Usage:
    python -m vn_regime_transfer.run_pipeline
    python -m vn_regime_transfer.run_pipeline --quick
    python -m vn_regime_transfer.run_pipeline --skip-download
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-30s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("pipeline")


def set_global_seed(seed: int = 42):
    """Set random seed for reproducibility across all libraries."""
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def main(args=None):
    """Run the full pipeline."""
    parser = argparse.ArgumentParser(
        description="Regime-Aware Transfer Learning Pipeline for VN Equity"
    )
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: fewer folds, subset features")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip data download, use cached data")
    parser.add_argument("--fast", action="store_true",
                        help="Use vectorized feature computation (15x faster)")
    parser.add_argument("--no-dl", action="store_true",
                        help="Skip LSTM/Transformer baselines (faster)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default=None)
    opts = parser.parse_args(args)

    set_global_seed(opts.seed)

    from .config import CFG, OUTPUT_DIR, REPORT_DIR
    from .data.downloader import download_all
    from .data.processor import process_stock_data, process_index_data
    from .features.builder import build_feature_matrix, build_feature_matrix_fast, get_feature_columns
    from .data.schema import TARGET
    from .regime.hybrid import detect_regime
    from .validation.walk_forward import (
        run_walk_forward, aggregate_fold_results,
    )
    from .validation.metrics import portfolio_metrics
    from .validation.statistical_tests import (
        diebold_mariano_test, sharpe_bootstrap_ci, compute_feature_psi,
    )
    from .reporting.tables import (
        ablation_study_table, regime_performance_table, statistical_summary_table,
        model_comparison_table,
    )
    from .reporting.plots import (
        plot_equity_curve_with_regime, plot_fold_comparison,
        plot_regime_distribution, plot_feature_importance, plot_drawdown,
    )
    from .reporting.paper_report import generate_latex_report

    start_time = time.time()

    # ════════════════════════════════════════════════════════════════════
    # PHASE 1: DATA INGESTION
    # ════════════════════════════════════════════════════════════════════
    logger.info("╔══════════════════════════════════════════════════════╗")
    logger.info("║  PHASE 1: DATA INGESTION                           ║")
    logger.info("╚══════════════════════════════════════════════════════╝")

    if opts.skip_download:
        logger.info("Loading cached data...")
    data = download_all(cache=True)
    stocks_raw = data["stocks"]
    index_raw = data["index"]

    logger.info("Stocks: %d rows, Index: %d rows", len(stocks_raw), len(index_raw))

    # ════════════════════════════════════════════════════════════════════
    # PHASE 2: DATA PROCESSING
    # ════════════════════════════════════════════════════════════════════
    logger.info("╔══════════════════════════════════════════════════════╗")
    logger.info("║  PHASE 2: DATA PROCESSING                          ║")
    logger.info("╚══════════════════════════════════════════════════════╝")

    stock_df = process_stock_data(stocks_raw)
    index_df = process_index_data(index_raw)

    logger.info("Processed stocks: %d rows", len(stock_df))
    logger.info("Processed index: %d rows", len(index_df))

    # ════════════════════════════════════════════════════════════════════
    # PHASE 3: FEATURE ENGINEERING
    # ════════════════════════════════════════════════════════════════════
    logger.info("╔══════════════════════════════════════════════════════╗")
    logger.info("║  PHASE 3: FEATURE ENGINEERING                      ║")
    logger.info("╚══════════════════════════════════════════════════════╝")

    if opts.fast:
        feature_df = build_feature_matrix_fast(stock_df, index_df, validate=True)
    else:
        feature_df = build_feature_matrix(stock_df, index_df, validate=True)
    feature_cols = get_feature_columns(feature_df)
    logger.info("Feature matrix: %d rows, %d features", len(feature_df), len(feature_cols))

    # ════════════════════════════════════════════════════════════════════
    # PHASE 4: REGIME DETECTION
    # ════════════════════════════════════════════════════════════════════
    logger.info("╔══════════════════════════════════════════════════════╗")
    logger.info("║  PHASE 4: REGIME DETECTION                         ║")
    logger.info("╚══════════════════════════════════════════════════════╝")

    regime_df = detect_regime(index_df)

    plot_regime_distribution(regime_df["regime"])

    # ════════════════════════════════════════════════════════════════════
    # PHASE 5: WALK-FORWARD VALIDATION
    # ════════════════════════════════════════════════════════════════════
    logger.info("╔══════════════════════════════════════════════════════╗")
    logger.info("║  PHASE 5: WALK-FORWARD VALIDATION                  ║")
    logger.info("╚══════════════════════════════════════════════════════╝")

    run_dl = not opts.no_dl
    if opts.quick:
        fold_results = run_walk_forward(
            feature_df, regime_df,
            initial_train_months=36,
            test_months=6, step_months=6,
            run_dl=run_dl,
        )
    else:
        fold_results = run_walk_forward(feature_df, regime_df, run_dl=run_dl)

    if not fold_results:
        logger.error("No fold results! Check data coverage.")
        sys.exit(1)

    fold_metrics_df = aggregate_fold_results(fold_results)

    # ════════════════════════════════════════════════════════════════════
    # PHASE 6: STATISTICAL TESTING
    # ════════════════════════════════════════════════════════════════════
    logger.info("╔══════════════════════════════════════════════════════╗")
    logger.info("║  PHASE 6: STATISTICAL TESTING                      ║")
    logger.info("╚══════════════════════════════════════════════════════╝")

    # Concatenate predictions across folds
    all_y_true = np.concatenate([r.y_true for r in fold_results])
    all_y_proba_ens = np.concatenate([r.y_proba_ensemble for r in fold_results])
    all_y_proba_static = np.concatenate([r.y_proba_static for r in fold_results])

    # Diebold-Mariano: ensemble vs all baselines
    dm_results = {
        "ensemble_vs_static": diebold_mariano_test(
            all_y_true, all_y_proba_ens, all_y_proba_static,
            loss="squared",
        ),
    }

    # Ensemble vs XGBoost
    all_y_proba_xgb = np.concatenate([r.y_proba_xgb for r in fold_results])
    dm_results["ensemble_vs_xgb"] = diebold_mariano_test(
        all_y_true, all_y_proba_ens, all_y_proba_xgb, loss="squared",
    )

    # Ensemble vs LSTM (if available)
    all_y_proba_lstm = np.concatenate([r.y_proba_lstm for r in fold_results])
    if not (all_y_proba_lstm == 0.5).all():
        dm_results["ensemble_vs_lstm"] = diebold_mariano_test(
            all_y_true, all_y_proba_ens, all_y_proba_lstm, loss="squared",
        )

    # Ensemble vs Transformer (if available)
    all_y_proba_tf = np.concatenate([r.y_proba_transformer for r in fold_results])
    if not (all_y_proba_tf == 0.5).all():
        dm_results["ensemble_vs_transformer"] = diebold_mariano_test(
            all_y_true, all_y_proba_ens, all_y_proba_tf, loss="squared",
        )

    for name, dm in dm_results.items():
        logger.info("DM test (%s): stat=%.4f, p=%.4f",
                    name, dm["dm_statistic"], dm["p_value"])

    # Bootstrap CI for ensemble Sharpe
    from .validation.statistical_tests import bootstrap_confidence_interval
    bootstrap_results = {}
    if len(all_y_proba_ens) > 0:
        bootstrap_results["ensemble_auc"] = bootstrap_confidence_interval(
            all_y_proba_ens, statistic_fn=np.mean,
            n_bootstrap=CFG.validation.n_bootstrap,
        )

    # ════════════════════════════════════════════════════════════════════
    # PHASE 7: REPORTING
    # ════════════════════════════════════════════════════════════════════
    logger.info("╔══════════════════════════════════════════════════════╗")
    logger.info("║  PHASE 7: REPORTING                                ║")
    logger.info("╚══════════════════════════════════════════════════════╝")

    # Tables
    ablation_tbl = ablation_study_table(fold_results)
    regime_tbl = regime_performance_table(fold_results)
    stat_tbl = statistical_summary_table(dm_results, bootstrap_results)
    comparison_tbl = model_comparison_table(fold_results)

    # Save tables
    ablation_tbl.to_csv(REPORT_DIR / "ablation_study.csv")
    regime_tbl.to_csv(REPORT_DIR / "regime_performance.csv")
    stat_tbl.to_csv(REPORT_DIR / "statistical_tests.csv")
    comparison_tbl.to_csv(REPORT_DIR / "model_comparison.csv")
    fold_metrics_df.to_csv(REPORT_DIR / "fold_metrics.csv", index=False)

    # Plots
    plot_fold_comparison(fold_metrics_df, metric="auc_roc")
    plot_fold_comparison(fold_metrics_df, metric="f1_score")

    # LaTeX report
    portfolio_m = {"overall": {}}
    generate_latex_report(
        ablation_tbl, regime_tbl, stat_tbl,
        portfolio_m, fold_metrics_df,
    )

    # ════════════════════════════════════════════════════════════════════
    # SUMMARY
    # ════════════════════════════════════════════════════════════════════
    elapsed = time.time() - start_time
    logger.info("╔══════════════════════════════════════════════════════╗")
    logger.info("║  PIPELINE COMPLETE                                  ║")
    logger.info("╚══════════════════════════════════════════════════════╝")
    logger.info("Total time: %.1f seconds (%.1f minutes)", elapsed, elapsed / 60)
    logger.info("Results saved to: %s", REPORT_DIR)
    logger.info("")
    logger.info("═══ ABLATION STUDY ═══")
    logger.info("\n%s", ablation_tbl.to_string())
    logger.info("")
    logger.info("═══ REGIME PERFORMANCE ═══")
    logger.info("\n%s", regime_tbl.to_string())
    logger.info("")
    logger.info("═══ STATISTICAL TESTS ═══")
    logger.info("\n%s", stat_tbl.to_string())

    print("\n✅ Pipeline completed successfully!")
    print(f"   Reports: {REPORT_DIR}")
    print(f"   Time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
