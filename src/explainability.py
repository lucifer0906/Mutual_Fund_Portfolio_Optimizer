"""
Explainability Engine
Generates human-readable explanations for each decision in the pipeline:
- Why each principal component matters
- Why each fund was selected
- Why the optimizer chose specific weights
- How Bayesian risk profiling influenced the target
"""

import numpy as np
import pandas as pd
from src.config import RISK_FREE_RATE, TRADING_DAYS_PER_YEAR


# ============================================================
# PCA Interpretation
# ============================================================

# Map principal components to intuitive risk factor names
PC_LABELS = {
    0: ("Market Risk", "Captures overall equity market movement (beta). "
        "Funds with high PC1 loading move closely with the broad market."),
    1: ("Duration / Rate Risk", "Captures sensitivity to interest rate changes. "
        "Debt and gilt funds load heavily here; equity funds are near zero."),
    2: ("Credit / Sector Tilt", "Differentiates between government bonds, "
        "corporate debt, and equity sectors. Separates credit risk from rate risk."),
    3: ("Market-Cap Style", "Captures the large-cap vs small/mid-cap tilt. "
        "Funds loading high here lean toward smaller, higher-growth companies."),
    4: ("Idiosyncratic / Liquidity", "Captures fund-specific behavior not explained "
        "by the first four factors. May relate to fund manager alpha or liquidity risk."),
}


def get_pc_label(pc_index):
    """Get human-readable label for a principal component."""
    if pc_index in PC_LABELS:
        return PC_LABELS[pc_index]
    return (f"Factor {pc_index + 1}", "Higher-order risk factor.")


def explain_fund_loadings(fund_code, loadings_df, fund_name=None):
    """
    Explain what risk factors drive a specific fund.

    Args:
        fund_code: scheme code (string)
        loadings_df: DataFrame with PCA loadings (index=fund codes)
        fund_name: optional human-readable name

    Returns:
        dict with 'dominant_factor', 'factor_name', 'explanation', 'all_loadings'
    """
    code = str(fund_code)
    if code not in loadings_df.index:
        return {"explanation": "No PCA data available for this fund."}

    loadings = loadings_df.loc[code]
    pc_cols = [c for c in loadings.index if c.startswith("PC")]

    # Find dominant factor (highest absolute loading)
    abs_loadings = {col: abs(loadings[col]) for col in pc_cols}
    dominant_col = max(abs_loadings, key=abs_loadings.get)
    dominant_idx = int(dominant_col.replace("PC", "")) - 1
    factor_name, factor_desc = get_pc_label(dominant_idx)

    direction = "positively" if loadings[dominant_col] > 0 else "negatively"
    display_name = fund_name or code

    explanation = (
        f"{display_name} is most influenced by {factor_name} ({dominant_col}), "
        f"loading {direction} at {loadings[dominant_col]:.3f}. "
        f"{factor_desc}"
    )

    return {
        "dominant_factor": dominant_col,
        "factor_name": factor_name,
        "factor_description": factor_desc,
        "direction": direction,
        "loading_value": float(loadings[dominant_col]),
        "explanation": explanation,
        "all_loadings": {col: float(loadings[col]) for col in pc_cols}
    }


# ============================================================
# Fund Selection Explanation
# ============================================================

def explain_fund_selection(fund_code, cluster_df, returns_df, fund_name=None):
    """
    Explain why a fund was selected from its cluster.

    Args:
        fund_code: scheme code (string)
        cluster_df: DataFrame with cluster assignments and Sharpe ratios
        returns_df: DataFrame of daily returns
        fund_name: optional human-readable name

    Returns:
        dict with explanation
    """
    code = str(fund_code)
    if code not in cluster_df.index:
        return {"explanation": "No cluster data available."}

    fund_row = cluster_df.loc[code]
    cluster_id = int(fund_row["cluster"])
    fund_sharpe = fund_row["sharpe"]

    # Get all funds in same cluster
    cluster_members = cluster_df[cluster_df["cluster"] == cluster_id]
    n_members = len(cluster_members)
    rank = int((cluster_members["sharpe"] >= fund_sharpe).sum())

    # Compute annualized metrics
    if code in returns_df.columns:
        ann_ret = float(returns_df[code].mean() * TRADING_DAYS_PER_YEAR * 100)
        ann_vol = float(returns_df[code].std() * np.sqrt(TRADING_DAYS_PER_YEAR) * 100)
    else:
        ann_ret = 0
        ann_vol = 0

    display_name = fund_name or code

    explanation = (
        f"{display_name} was selected as the best fund from Cluster {cluster_id} "
        f"(containing {n_members} similar funds). It ranked #{rank} by Sharpe ratio "
        f"({fund_sharpe:.2f}), with {ann_ret:.1f}% annualized return and "
        f"{ann_vol:.1f}% volatility."
    )

    return {
        "cluster_id": cluster_id,
        "cluster_size": n_members,
        "sharpe_ratio": float(fund_sharpe),
        "sharpe_rank": rank,
        "annual_return_pct": ann_ret,
        "annual_volatility_pct": ann_vol,
        "explanation": explanation,
    }


# ============================================================
# Weight Explanation
# ============================================================

def explain_weight(fund_code, weight, all_weights, returns_df,
                   fund_name=None, expense_ratio=None):
    """
    Explain why the optimizer assigned a specific weight to a fund.

    Args:
        fund_code: scheme code
        weight: allocation weight (0-1)
        all_weights: dict of all weights {code: weight}
        returns_df: DataFrame of daily returns
        fund_name: optional name
        expense_ratio: optional expense ratio percentage

    Returns:
        dict with explanation
    """
    code = str(fund_code)
    display_name = fund_name or code
    pct = weight * 100

    if code in returns_df.columns:
        ann_ret = float(returns_df[code].mean() * TRADING_DAYS_PER_YEAR)
        ann_vol = float(returns_df[code].std() * np.sqrt(TRADING_DAYS_PER_YEAR))
        sharpe = (ann_ret - RISK_FREE_RATE) / (ann_vol + 1e-10)
    else:
        sharpe = 0
        ann_vol = 0

    # Determine why this weight was chosen
    reasons = []

    if pct >= 25:
        reasons.append("high allocation due to strong risk-adjusted returns")
    elif pct >= 10:
        reasons.append("moderate allocation for balanced contribution")
    else:
        reasons.append("small allocation for diversification benefit")

    if sharpe > 1.5:
        reasons.append("excellent Sharpe ratio")
    elif sharpe > 1.0:
        reasons.append("good Sharpe ratio")
    elif sharpe < 0:
        reasons.append("negative Sharpe (included for diversification)")

    if ann_vol < 0.05:
        reasons.append("very low volatility stabilizes the portfolio")
    elif ann_vol > 0.20:
        reasons.append("higher volatility offset by return potential")

    if expense_ratio is not None and expense_ratio < 0.3:
        reasons.append(f"low expense ratio ({expense_ratio}%)")

    explanation = (
        f"{display_name}: allocated {pct:.1f}% - "
        + "; ".join(reasons) + "."
    )

    return {
        "weight_pct": pct,
        "explanation": explanation,
        "reasons": reasons,
    }


# ============================================================
# Bayesian Risk Explanation
# ============================================================

def explain_risk_profile(risk_dist, risk_appetite, horizon, vol_class, target_return):
    """
    Explain the Bayesian risk profiling decision.

    Args:
        risk_dist: dict with low/medium/high probabilities
        risk_appetite: user's risk appetite
        horizon: investment horizon
        vol_class: detected market volatility
        target_return: computed target return

    Returns:
        dict with explanation
    """
    dominant_risk = max(risk_dist, key=risk_dist.get)
    dominant_prob = risk_dist[dominant_risk] * 100

    explanation = (
        f"Based on your {risk_appetite} risk appetite and {horizon} investment horizon, "
        f"combined with the current {vol_class} market volatility, the Bayesian network "
        f"assigned a {dominant_prob:.0f}% probability to a {dominant_risk} risk profile. "
        f"This translates to a target annual return of {target_return*100:.1f}%. "
    )

    if dominant_risk == "low":
        explanation += "The optimizer will prioritize capital preservation over growth."
    elif dominant_risk == "medium":
        explanation += "The optimizer will seek a balanced trade-off between risk and return."
    else:
        explanation += "The optimizer will pursue higher returns, accepting more volatility."

    return {
        "dominant_risk": dominant_risk,
        "dominant_probability": dominant_prob,
        "target_return_pct": target_return * 100,
        "explanation": explanation,
    }


# ============================================================
# Full Portfolio Explanation
# ============================================================

def generate_portfolio_explanation(allocation_df, cluster_df, loadings_df,
                                   returns_df, fund_list_df, risk_dist=None,
                                   risk_appetite=None, horizon=None,
                                   vol_class=None, target_return=None):
    """
    Generate a comprehensive explanation for the entire portfolio.

    Returns:
        dict with per-fund explanations and overall summary
    """
    from src.fund_metadata import get_fund_metadata, classify_fund_category

    fund_explanations = []

    for _, row in allocation_df.iterrows():
        code = str(row["Fund Code"])
        weight = row["Allocation (%)"] / 100.0

        # Get fund name
        match = fund_list_df[fund_list_df["schemeCode"] == int(code)]
        name = match.iloc[0]["schemeName"] if len(match) > 0 else code
        if len(name) > 50:
            name = name[:47] + "..."

        # Get metadata
        meta = get_fund_metadata(code)
        category = classify_fund_category(name) if len(match) > 0 else "Other"

        # Build explanations
        loading_exp = explain_fund_loadings(code, loadings_df, name)
        selection_exp = explain_fund_selection(code, cluster_df, returns_df, name)
        weight_exp = explain_weight(code, weight, {}, returns_df, name, meta["expense_ratio"])

        fund_explanations.append({
            "code": code,
            "name": name,
            "category": category,
            "expense_ratio": meta["expense_ratio"],
            "exit_load": f"{meta['exit_load_pct']}% if < {meta['exit_load_days']} days",
            "loading_explanation": loading_exp,
            "selection_explanation": selection_exp,
            "weight_explanation": weight_exp,
        })

    result = {"funds": fund_explanations}

    if risk_dist and risk_appetite and target_return:
        result["risk_explanation"] = explain_risk_profile(
            risk_dist, risk_appetite, horizon or "medium",
            vol_class or "unknown", target_return
        )

    return result
