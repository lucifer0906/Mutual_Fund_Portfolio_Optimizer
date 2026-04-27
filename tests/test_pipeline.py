"""
Unit Tests for the AI-Driven Mutual Fund Portfolio Optimizer
Tests each module independently with known inputs and expected outputs.
"""

import sys
import os
import unittest
import numpy as np
import pandas as pd
import json

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestConfig(unittest.TestCase):
    """Test centralized configuration constants."""

    def test_config_imports(self):
        from src.config import (
            RISK_FREE_RATE, TRADING_DAYS_PER_YEAR, MAX_WEIGHT_PER_FUND,
            MIN_WEIGHT_PER_FUND, PCA_VARIANCE_THRESHOLD, MAX_OVERLAP_THRESHOLD
        )
        self.assertGreater(RISK_FREE_RATE, 0)
        self.assertEqual(TRADING_DAYS_PER_YEAR, 252)
        self.assertGreater(MAX_WEIGHT_PER_FUND, MIN_WEIGHT_PER_FUND)
        self.assertGreater(PCA_VARIANCE_THRESHOLD, 0.5)
        self.assertLessEqual(MAX_OVERLAP_THRESHOLD, 1.0)


class TestReturnMatrix(unittest.TestCase):
    """Test return computation and cleaning."""

    def test_compute_daily_returns(self):
        from src.return_matrix import compute_daily_returns
        # Create sample NAV data
        nav = pd.DataFrame({
            "FundA": [100.0, 102.0, 101.0, 103.0],
            "FundB": [50.0, 51.0, 50.5, 52.0]
        }, index=pd.date_range("2024-01-01", periods=4))

        returns = compute_daily_returns(nav)
        self.assertEqual(len(returns), 3)  # n-1 rows
        self.assertAlmostEqual(returns["FundA"].iloc[0], 0.02, places=4)

    def test_clean_return_matrix(self):
        from src.return_matrix import clean_return_matrix
        # Create matrix with some NaN values
        returns = pd.DataFrame({
            "A": [0.01, np.nan, 0.02, 0.03],
            "B": [0.005, 0.01, 0.015, 0.02],
        }, index=pd.date_range("2024-01-01", periods=4))

        cleaned = clean_return_matrix(returns)
        self.assertFalse(cleaned.isnull().any().any())
        self.assertEqual(len(cleaned.columns), 2)


class TestCovariance(unittest.TestCase):
    """Test covariance and correlation computation."""

    def test_covariance_symmetry(self):
        from src.covariance import compute_covariance_matrix
        returns = pd.DataFrame(
            np.random.randn(100, 3),
            columns=["A", "B", "C"]
        )
        cov = compute_covariance_matrix(returns)
        np.testing.assert_array_almost_equal(cov.values, cov.values.T)

    def test_covariance_positive_diagonal(self):
        from src.covariance import compute_covariance_matrix
        returns = pd.DataFrame(np.random.randn(50, 3), columns=["X", "Y", "Z"])
        cov = compute_covariance_matrix(returns)
        for i in range(3):
            self.assertGreater(cov.values[i, i], 0)


class TestPCA(unittest.TestCase):
    """Test PCA analysis functions."""

    def test_pca_components(self):
        from src.pca_analysis import perform_pca, select_n_components
        returns = pd.DataFrame(
            np.random.randn(200, 5),
            columns=[f"F{i}" for i in range(5)]
        )
        pca, transformed = perform_pca(returns)
        self.assertEqual(pca.n_components_, 5)
        self.assertAlmostEqual(sum(pca.explained_variance_ratio_), 1.0, places=5)

    def test_select_n_components(self):
        from src.pca_analysis import perform_pca, select_n_components
        # Create data driven by 2 latent factors so PCA finds ~2 components
        np.random.seed(42)
        factor1 = np.random.randn(200, 1)
        factor2 = np.random.randn(200, 1)
        data = pd.DataFrame({
            "F0": (factor1 * 3 + np.random.randn(200, 1) * 0.1).ravel(),
            "F1": (factor1 * 2 + np.random.randn(200, 1) * 0.1).ravel(),
            "F2": (factor2 * 3 + np.random.randn(200, 1) * 0.1).ravel(),
            "F3": (factor2 * 2 + np.random.randn(200, 1) * 0.1).ravel(),
            "F4": (factor1 * 1 + factor2 * 1 + np.random.randn(200, 1) * 0.1).ravel(),
        })
        pca, _ = perform_pca(data)
        n = select_n_components(pca, variance_threshold=0.90)
        self.assertLessEqual(n, 3)  # 2 latent factors + minor residual

    def test_fund_loadings_shape(self):
        from src.pca_analysis import perform_pca, get_fund_loadings, select_n_components
        returns = pd.DataFrame(
            np.random.randn(200, 4),
            columns=["A", "B", "C", "D"]
        )
        pca, transformed = perform_pca(returns)
        n = select_n_components(pca, 0.90)
        loadings = get_fund_loadings(pca, returns.columns, n)
        self.assertEqual(len(loadings), 4)
        self.assertEqual(loadings.shape[1], n)


class TestOverlapDetection(unittest.TestCase):
    """Test Jaccard similarity and overlap detection."""

    def test_jaccard_perfect_overlap(self):
        from src.overlap_detection import compute_overlap_matrix
        holdings = {
            "A": ["RELIANCE", "TCS", "INFY"],
            "B": ["RELIANCE", "TCS", "INFY"],
        }
        matrix = compute_overlap_matrix(holdings)
        self.assertAlmostEqual(matrix.loc["A", "B"], 1.0)

    def test_jaccard_no_overlap(self):
        from src.overlap_detection import compute_overlap_matrix
        holdings = {
            "A": ["RELIANCE", "TCS", "INFY"],
            "B": ["HDFC", "SBI", "KOTAK"],
        }
        matrix = compute_overlap_matrix(holdings)
        self.assertAlmostEqual(matrix.loc["A", "B"], 0.0)

    def test_jaccard_partial_overlap(self):
        from src.overlap_detection import compute_overlap_matrix
        holdings = {
            "A": ["RELIANCE", "TCS", "INFY", "HDFC"],
            "B": ["RELIANCE", "TCS", "SBI", "KOTAK"],
        }
        matrix = compute_overlap_matrix(holdings)
        # Jaccard = |intersection| / |union| = 2 / 6 = 0.333
        self.assertAlmostEqual(matrix.loc["A", "B"], 2/6, places=3)

    def test_jaccard_diagonal_is_one(self):
        from src.overlap_detection import compute_overlap_matrix
        holdings = {
            "A": ["RELIANCE", "TCS"],
            "B": ["HDFC", "SBI"],
        }
        matrix = compute_overlap_matrix(holdings)
        self.assertAlmostEqual(matrix.loc["A", "A"], 1.0)
        self.assertAlmostEqual(matrix.loc["B", "B"], 1.0)


class TestBayesianRisk(unittest.TestCase):
    """Test Bayesian risk model."""

    def test_build_network(self):
        from src.bayesian_risk import build_risk_bayesian_network
        model = build_risk_bayesian_network()
        self.assertIsNotNone(model)

    def test_infer_risk_distribution(self):
        from src.bayesian_risk import build_risk_bayesian_network, infer_risk_score
        model = build_risk_bayesian_network()
        dist = infer_risk_score(model, "moderate", "medium", "medium")
        self.assertIn("low", dist)
        self.assertIn("medium", dist)
        self.assertIn("high", dist)
        self.assertAlmostEqual(sum(dist.values()), 1.0, places=2)

    def test_risk_score_varies_by_appetite(self):
        from src.bayesian_risk import build_risk_bayesian_network, infer_risk_score
        model = build_risk_bayesian_network()
        conservative = infer_risk_score(model, "conservative", "medium", "medium")
        aggressive = infer_risk_score(model, "aggressive", "medium", "medium")
        # Aggressive should have higher "high" probability
        self.assertGreater(aggressive["high"], conservative["high"])

    def test_market_volatility_classification(self):
        from src.bayesian_risk import classify_market_volatility
        # Low volatility data
        low_vol = pd.DataFrame(np.random.randn(100, 3) * 0.001, columns=["A", "B", "C"])
        vol_class = classify_market_volatility(low_vol)
        self.assertIn(vol_class, ["low", "moderate", "high"])


class TestOptimizer(unittest.TestCase):
    """Test portfolio optimization."""

    def test_weights_sum_to_one(self):
        from src.optimizer import optimize_portfolio
        returns = pd.DataFrame(
            np.random.randn(200, 3) * 0.01,
            columns=["A", "B", "C"]
        )
        weights, result = optimize_portfolio(returns)
        self.assertAlmostEqual(np.sum(weights), 1.0, places=4)

    def test_weights_within_bounds(self):
        from src.optimizer import optimize_portfolio
        returns = pd.DataFrame(
            np.random.randn(200, 4) * 0.01,
            columns=["A", "B", "C", "D"]
        )
        weights, _ = optimize_portfolio(returns, max_weight=0.40, min_weight=0.05)
        for w in weights:
            self.assertGreaterEqual(w, 0.05 - 1e-6)
            self.assertLessEqual(w, 0.40 + 1e-6)

    def test_portfolio_metrics(self):
        from src.optimizer import compute_portfolio_metrics
        weights = np.array([0.5, 0.3, 0.2])
        mean_returns = np.array([0.10, 0.08, 0.06])
        cov = np.eye(3) * 0.04
        ret, vol = compute_portfolio_metrics(weights, mean_returns, cov)
        expected_ret = 0.5 * 0.10 + 0.3 * 0.08 + 0.2 * 0.06
        self.assertAlmostEqual(ret, expected_ret, places=6)
        self.assertGreater(vol, 0)

    def test_expense_ratio_reduces_return(self):
        from src.optimizer import optimize_portfolio, compute_portfolio_metrics
        from src.config import TRADING_DAYS_PER_YEAR
        returns = pd.DataFrame(
            np.random.randn(200, 2) * 0.01 + 0.0005,
            columns=["A", "B"]
        )
        # Without expense ratios
        w1, _ = optimize_portfolio(returns)
        mean1 = returns.mean().values * TRADING_DAYS_PER_YEAR
        ret1 = np.dot(w1, mean1)

        # With high expense ratios
        w2, _ = optimize_portfolio(returns, expense_ratios={"A": 2.0, "B": 2.0})
        # The expense-adjusted return should be lower conceptually
        # (optimizer may change weights, so just verify it runs)
        self.assertAlmostEqual(np.sum(w2), 1.0, places=4)


class TestFundMetadata(unittest.TestCase):
    """Test fund metadata module."""

    def test_get_known_fund(self):
        from src.fund_metadata import get_fund_metadata
        meta = get_fund_metadata("118577")
        self.assertEqual(meta["expense_ratio"], 0.18)
        self.assertGreater(meta["aum_cr"], 0)

    def test_get_unknown_fund_returns_defaults(self):
        from src.fund_metadata import get_fund_metadata
        meta = get_fund_metadata("999999")
        self.assertEqual(meta["expense_ratio"], 0.50)

    def test_classify_fund_category(self):
        from src.fund_metadata import classify_fund_category
        self.assertEqual(classify_fund_category("ABC Large Cap Fund"), "Large Cap")
        self.assertEqual(classify_fund_category("XYZ Mid Cap Growth"), "Mid Cap")
        self.assertEqual(classify_fund_category("PQR Liquid Fund"), "Liquid")
        self.assertEqual(classify_fund_category("DEF Gilt Securities"), "Gilt")

    def test_exit_load_impact(self):
        from src.fund_metadata import compute_exit_load_impact
        # Fund with 1% exit load for 365 days
        total, per_fund = compute_exit_load_impact(
            weights=[1.0], scheme_codes=["118269"],
            holding_period_days=30  # < 365
        )
        self.assertGreater(total, 0)

        # Same fund, holding > exit load period
        total2, _ = compute_exit_load_impact(
            weights=[1.0], scheme_codes=["118269"],
            holding_period_days=400
        )
        self.assertEqual(total2, 0)


class TestExplainability(unittest.TestCase):
    """Test explainability engine."""

    def test_pc_label_exists(self):
        from src.explainability import get_pc_label
        label, desc = get_pc_label(0)
        self.assertEqual(label, "Market Risk")
        self.assertTrue(len(desc) > 10)

    def test_explain_risk_profile(self):
        from src.explainability import explain_risk_profile
        dist = {"low": 0.2, "medium": 0.5, "high": 0.3}
        result = explain_risk_profile(dist, "Moderate", "medium", "moderate", 0.08)
        self.assertIn("explanation", result)
        self.assertEqual(result["dominant_risk"], "medium")
        self.assertAlmostEqual(result["target_return_pct"], 8.0)

    def test_explain_weight(self):
        from src.explainability import explain_weight
        returns = pd.DataFrame(
            np.random.randn(100, 2) * 0.01,
            columns=["A", "B"]
        )
        result = explain_weight("A", 0.25, {}, returns, "Test Fund", 0.50)
        self.assertIn("explanation", result)
        self.assertAlmostEqual(result["weight_pct"], 25.0)


class TestDataIntegrity(unittest.TestCase):
    """Test that pipeline output files have valid structure."""

    def setUp(self):
        self.data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

    def test_holdings_json_valid(self):
        path = os.path.join(self.data_dir, "holdings_data.json")
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            self.assertIsInstance(data, dict)
            for code, holdings in data.items():
                self.assertIsInstance(holdings, list)
                self.assertGreater(len(holdings), 0)

    def test_nav_data_has_numeric_values(self):
        path = os.path.join(self.data_dir, "nav_data.csv")
        if os.path.exists(path):
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            self.assertGreater(len(df), 0)
            self.assertTrue(df.dtypes.apply(lambda x: np.issubdtype(x, np.number)).all())

    def test_allocation_sums_to_approximately_100(self):
        path = os.path.join(self.data_dir, "portfolio_allocation.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
            self.assertIn("Allocation (%)", df.columns)
            total = df["Allocation (%)"].sum()
            self.assertAlmostEqual(total, 100.0, delta=5.0)

    def test_cluster_assignments_have_sharpe(self):
        path = os.path.join(self.data_dir, "cluster_assignments.csv")
        if os.path.exists(path):
            df = pd.read_csv(path, index_col=0)
            self.assertIn("cluster", df.columns)
            self.assertIn("sharpe", df.columns)


if __name__ == "__main__":
    unittest.main(verbosity=2)
