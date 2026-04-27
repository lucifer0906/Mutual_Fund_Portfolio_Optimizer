"""
Bayesian Risk Modeling Module
Uses a Bayesian Network to model investor risk profiles and assign
personalized risk scores.
"""

import numpy as np
import pandas as pd

from src.config import TRADING_DAYS_PER_YEAR

try:
    # pgmpy >= 1.1.0 uses DiscreteBayesianNetwork
    try:
        from pgmpy.models import DiscreteBayesianNetwork as BayesianNetwork
    except ImportError:
        from pgmpy.models import BayesianNetwork
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import VariableElimination
    HAS_PGMPY = True
except ImportError:
    HAS_PGMPY = False
    print("  WARNING: pgmpy not installed. Bayesian inference disabled.")


def build_risk_bayesian_network():
    """
    Build a Bayesian Network for investor risk profiling.

    Network Structure:
        RiskAppetite ──────┐
                           ├─→ RiskScore
        InvestmentHorizon ─┤
                           │
        MarketVolatility ──┘

    Nodes:
        - RiskAppetite: conservative(0), moderate(1), aggressive(2)
        - InvestmentHorizon: short(0), medium(1), long(2)
        - MarketVolatility: low(0), medium(1), high(2)
        - RiskScore: low(0), medium(1), high(2)
    """
    if not HAS_PGMPY:
        print("  pgmpy not available - returning None")
        return None
    
    # Define the DAG structure
    model = BayesianNetwork([
        ("RiskAppetite", "RiskScore"),
        ("InvestmentHorizon", "RiskScore"),
        ("MarketVolatility", "RiskScore"),
    ])

    # CPD for RiskAppetite (prior)
    cpd_appetite = TabularCPD(
        variable="RiskAppetite",
        variable_card=3,
        values=[[0.4], [0.4], [0.2]],
        state_names={"RiskAppetite": ["conservative", "moderate", "aggressive"]}
    )

    # CPD for InvestmentHorizon (prior)
    cpd_horizon = TabularCPD(
        variable="InvestmentHorizon",
        variable_card=3,
        values=[[0.3], [0.4], [0.3]],
        state_names={"InvestmentHorizon": ["short", "medium", "long"]}
    )

    # CPD for MarketVolatility (prior)
    cpd_volatility = TabularCPD(
        variable="MarketVolatility",
        variable_card=3,
        values=[[0.33], [0.33], [0.34]],
        state_names={"MarketVolatility": ["low", "medium", "high"]}
    )

    # CPD for RiskScore (child node)
    # 3×27 table: 3 states × (3×3×3) parent combinations
    cpd_risk_values = np.array([
        # low risk scores
        [0.9, 0.7, 0.5, 0.7, 0.5, 0.3, 0.5, 0.3, 0.2, 
         0.8, 0.6, 0.4, 0.6, 0.4, 0.2, 0.4, 0.2, 0.1,
         0.7, 0.5, 0.3, 0.5, 0.3, 0.1, 0.3, 0.1, 0.05],
        # medium risk scores
        [0.08, 0.25, 0.35, 0.25, 0.35, 0.4, 0.35, 0.4, 0.35,
         0.15, 0.3, 0.4, 0.3, 0.4, 0.4, 0.4, 0.4, 0.3,
         0.2, 0.35, 0.4, 0.35, 0.4, 0.35, 0.4, 0.35, 0.3],
        # high risk scores
        [0.02, 0.05, 0.15, 0.05, 0.15, 0.3, 0.15, 0.3, 0.45,
         0.05, 0.1, 0.2, 0.1, 0.2, 0.4, 0.2, 0.4, 0.6,
         0.1, 0.15, 0.3, 0.15, 0.3, 0.55, 0.3, 0.55, 0.65]
    ])
    # Normalize each column to sum to exactly 1.0
    col_sums = cpd_risk_values.sum(axis=0)
    cpd_risk_values = cpd_risk_values / col_sums

    cpd_risk = TabularCPD(
        variable="RiskScore",
        variable_card=3,
        values=cpd_risk_values,
        evidence=["RiskAppetite", "InvestmentHorizon", "MarketVolatility"],
        evidence_card=[3, 3, 3],
        state_names={
            "RiskScore": ["low", "medium", "high"],
            "RiskAppetite": ["conservative", "moderate", "aggressive"],
            "InvestmentHorizon": ["short", "medium", "long"],
            "MarketVolatility": ["low", "medium", "high"]
        }
    )

    model.add_cpds(cpd_appetite, cpd_horizon, cpd_volatility, cpd_risk)

    # Validate the model
    assert model.check_model(), "Bayesian network model is invalid!"
    print("  Bayesian network built and validated successfully.")

    return model


def infer_risk_score(model, risk_appetite, investment_horizon, market_volatility=None):
    """
    Given investor profile and optionally market conditions,
    infer the posterior distribution over RiskScore.

    Args:
        model: Built Bayesian network
        risk_appetite: "conservative", "moderate", "aggressive"
        investment_horizon: "short", "medium", "long"
        market_volatility: "low", "medium", "high", or None (marginalize)

    Returns:
        dict with probabilities for each risk level
    """
    if not HAS_PGMPY or model is None:
        return {"low": 0.33, "medium": 0.33, "high": 0.34}
    
    inference = VariableElimination(model)

    evidence = {
        "RiskAppetite": risk_appetite,
        "InvestmentHorizon": investment_horizon,
    }
    if market_volatility is not None:
        evidence["MarketVolatility"] = market_volatility

    result = inference.query(variables=["RiskScore"], evidence=evidence)

    risk_distribution = {}
    for i, state in enumerate(result.state_names["RiskScore"]):
        risk_distribution[state] = float(result.values[i])

    return risk_distribution


def classify_market_volatility(returns_df, window=60):
    """
    Classify the current market volatility based on recent fund returns.

    Uses the average rolling standard deviation of all funds.

    Args:
        returns_df: Daily returns DataFrame
        window: Rolling window in days

    Returns:
        "low", "medium", or "high"
    """
    # Average rolling volatility across all funds
    recent_vol = returns_df.iloc[-window:].std().mean()

    # Percentile thresholds (approximate for Indian market)
    if recent_vol < 0.01:
        return "low"
    elif recent_vol < 0.02:
        return "medium"
    else:
        return "high"


def get_risk_adjusted_target_return(risk_distribution, returns_df):
    """
    Based on the Bayesian risk score, set a target return for optimization.

    - Low risk → target = 25th percentile of fund returns (conservative)
    - Medium risk → target = 50th percentile (balanced)
    - High risk → target = 75th percentile (aggressive)
    """
    annual_returns = returns_df.mean() * TRADING_DAYS_PER_YEAR  # Annualized mean returns

    # Weighted target based on posterior risk distribution
    p_low = risk_distribution.get("low", 0)
    p_med = risk_distribution.get("medium", 0)
    p_high = risk_distribution.get("high", 0)

    target = (
        p_low * np.percentile(annual_returns, 25) +
        p_med * np.percentile(annual_returns, 50) +
        p_high * np.percentile(annual_returns, 75)
    )

    return target


# ============================================================
# RUN THIS FILE DIRECTLY
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("STEP 8: Bayesian Risk Modeling")
    print("=" * 60)

    print("\n[1/3] Building Bayesian network...")
    model = build_risk_bayesian_network()

    print("\n[2/3] Example inferences:")

    # Test case 1: Conservative investor, short horizon
    dist1 = infer_risk_score(model, "conservative", "short", "low")
    print(f"\n  Conservative + Short + Low volatility:")
    for k, v in dist1.items():
        print(f"    {k}: {v:.4f}")

    # Test case 2: Aggressive investor, long horizon
    dist2 = infer_risk_score(model, "aggressive", "long", "high")
    print(f"\n  Aggressive + Long + High volatility:")
    for k, v in dist2.items():
        print(f"    {k}: {v:.4f}")

    # Test case 3: Moderate investor, medium horizon (no market info)
    dist3 = infer_risk_score(model, "moderate", "medium")
    print(f"\n  Moderate + Medium (no market info):")
    for k, v in dist3.items():
        print(f"    {k}: {v:.4f}")

    print("\n[3/3] Classifying market volatility from data...")
    try:
        returns_df = pd.read_csv("data/returns.csv", index_col=0, parse_dates=True)
        vol_classification = classify_market_volatility(returns_df)
        target = get_risk_adjusted_target_return(dist3, returns_df)
        print(f"  Current market volatility: {vol_classification}")
        print(f"  Risk-adjusted target return: {target:.4f} ({target*100:.2f}% annualized)")
    except FileNotFoundError:
        print("  (Skipping market analysis — returns.csv not found)")
