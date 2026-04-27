"""
Portfolio Optimization Module
Solves for optimal fund allocation weights using mean-variance optimization.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import RISK_FREE_RATE, TRADING_DAYS_PER_YEAR, MAX_WEIGHT_PER_FUND, MIN_WEIGHT_PER_FUND


def compute_portfolio_metrics(weights, mean_returns, cov_matrix):
    """
    Compute portfolio expected return and volatility.

    Args:
        weights: array of fund weights
        mean_returns: array of mean returns (annualized)
        cov_matrix: N×N covariance matrix

    Returns:
        portfolio_return: expected annual return
        portfolio_volatility: annual standard deviation
    """
    portfolio_return = np.dot(weights, mean_returns)
    portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return portfolio_return, portfolio_volatility


def optimize_portfolio(
    returns_df,
    target_return=None,
    max_weight=MAX_WEIGHT_PER_FUND,
    min_weight=MIN_WEIGHT_PER_FUND,
    overlap_penalties=None,
    risk_free_rate=RISK_FREE_RATE,
    expense_ratios=None,
    category_constraints=None,
):
    """
    Optimize portfolio weights using mean-variance optimization.

    Args:
        returns_df: Daily returns DataFrame for selected funds only
        target_return: Target annual return (if None, maximize Sharpe)
        max_weight: Maximum allocation per fund (default 30%)
        min_weight: Minimum allocation per fund (default 2%)
        overlap_penalties: dict of penalties by fund code
        risk_free_rate: Annual risk-free rate (Indian govt bond ~6%)
        expense_ratios: dict mapping fund code to annual expense ratio %
                        (e.g., {"118577": 0.18}). Subtracted from returns.
        category_constraints: dict mapping category name to list of fund indices
                              and max allocation. Format:
                              {"Large Cap": {"indices": [0,1], "max_alloc": 0.40}}

    Returns:
        weights: optimized weight array
        result: optimization result object
    """
    n_funds = returns_df.shape[1]
    fund_codes = list(returns_df.columns)

    # Annualized mean returns and covariance
    mean_returns = returns_df.mean().values * TRADING_DAYS_PER_YEAR
    cov_matrix = returns_df.cov().values * TRADING_DAYS_PER_YEAR

    # Subtract expense ratios from expected returns
    if expense_ratios:
        for i, code in enumerate(fund_codes):
            if str(code) in expense_ratios:
                mean_returns[i] -= expense_ratios[str(code)] / 100.0

    # Apply overlap penalties to expected returns (reduce returns for overlapping funds)
    if overlap_penalties:
        for i, code in enumerate(fund_codes):
            if code in overlap_penalties:
                mean_returns[i] *= (1 - overlap_penalties[code])

    # Initial guess: equal weights
    w0 = np.array([1.0 / n_funds] * n_funds)

    # Constraints
    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},  # Weights sum to 1
    ]

    if target_return is not None:
        constraints.append(
            {"type": "ineq", "fun": lambda w: np.dot(w, mean_returns) - target_return}
        )

    # SEBI category constraints: max allocation per category
    if category_constraints:
        for cat_name, cat_info in category_constraints.items():
            indices = cat_info["indices"]
            max_alloc = cat_info["max_alloc"]
            # Use default argument to capture loop variable
            constraints.append({
                "type": "ineq",
                "fun": lambda w, idx=indices, mx=max_alloc: mx - np.sum(w[idx])
            })

    # Bounds: each weight between min_weight and max_weight
    bounds = tuple((min_weight, max_weight) for _ in range(n_funds))

    if target_return is not None:
        # Minimize variance subject to target return
        def objective(w):
            return np.dot(w.T, np.dot(cov_matrix, w))
    else:
        # Maximize Sharpe ratio (minimize negative Sharpe)
        def objective(w):
            port_ret, port_vol = compute_portfolio_metrics(w, mean_returns, cov_matrix)
            sharpe = (port_ret - risk_free_rate) / (port_vol + 1e-10)
            return -sharpe

    result = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12}
    )

    if result.success:
        weights = result.x
        ret, vol = compute_portfolio_metrics(weights, mean_returns, cov_matrix)
        sharpe = (ret - risk_free_rate) / (vol + 1e-10)
        print(f"  Optimization converged successfully.")
        print(f"  Portfolio Return: {ret:.4f} ({ret*100:.2f}%), Volatility: {vol:.4f} ({vol*100:.2f}%), Sharpe: {sharpe:.4f}")
    else:
        print(f"  WARNING: Optimization did not converge: {result.message}")
        weights = w0

    return weights, result


def generate_efficient_frontier(returns_df, n_points=50, risk_free_rate=RISK_FREE_RATE):
    """
    Generate points on the efficient frontier by varying the target return.

    Returns:
        frontier_df: DataFrame with columns [target_return, volatility, sharpe]
    """
    mean_returns = returns_df.mean().values * TRADING_DAYS_PER_YEAR
    min_ret = mean_returns.min()
    max_ret = mean_returns.max()

    frontier = []
    for target in np.linspace(min_ret, max_ret, n_points):
        weights, _ = optimize_portfolio(returns_df, target_return=target, risk_free_rate=risk_free_rate)
        
        ret, vol = compute_portfolio_metrics(weights, mean_returns, returns_df.cov().values * TRADING_DAYS_PER_YEAR)
        sharpe = (ret - risk_free_rate) / (vol + 1e-10)
        
        frontier.append({"target_return": target, "volatility": vol, "sharpe": sharpe})

    return pd.DataFrame(frontier)


def format_allocation(weights, fund_codes, fund_names=None, min_display_pct=1.0):
    """
    Format allocation weights into a readable DataFrame.

    Args:
        weights: array of portfolio weights
        fund_codes: list of fund codes (column names)
        fund_names: optional dict mapping code to name
        min_display_pct: minimum percentage to display (hide tiny allocations)

    Returns:
        allocation_df: formatted DataFrame
    """
    allocation_pct = weights * 100
    
    allocation_data = {
        "Fund Code": fund_codes,
        "Allocation (%)": allocation_pct
    }
    
    if fund_names:
        allocation_data["Fund Name"] = [fund_names.get(code, code) for code in fund_codes]

    allocation_df = pd.DataFrame(allocation_data)
    allocation_df = allocation_df[allocation_df["Allocation (%)"] >= min_display_pct].sort_values(
        "Allocation (%)", ascending=False
    ).reset_index(drop=True)

    return allocation_df


# ============================================================
# RUN THIS FILE DIRECTLY
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("STEP 9: Portfolio Optimization")
    print("=" * 60)

    try:
        print("\n[1/2] Loading returns data...")
        returns_df = pd.read_csv("data/returns.csv", index_col=0, parse_dates=True)
        
        # Use only selected funds
        selected_funds = pd.read_csv("data/selected_funds.csv")["schemeCode"].astype(str).tolist()
        returns_df = returns_df[[col for col in returns_df.columns if str(col) in selected_funds]]

        print("\n[2/2] Optimizing portfolio...")
        weights, result = optimize_portfolio(returns_df)

        # Format and save
        allocation_df = format_allocation(weights, returns_df.columns)
        allocation_df.to_csv("data/portfolio_allocation.csv", index=False)
        print("\n  Allocation saved to data/portfolio_allocation.csv")
        print(allocation_df.to_string())

    except FileNotFoundError as e:
        print(f"  Error: {e}")
        print("  Please run data collection and clustering first.")
