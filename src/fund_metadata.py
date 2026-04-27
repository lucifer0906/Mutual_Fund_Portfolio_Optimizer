"""
Fund Metadata Module
Provides expense ratios, SEBI categories, exit loads, and other metadata
for mutual funds used in the optimization pipeline.
"""

import json
import os
import pandas as pd

# ============================================================
# SEBI Category Definitions
# ============================================================
SEBI_CATEGORIES = {
    "Large Cap": {
        "description": "Top 100 companies by market cap",
        "max_allocation": 0.40,
        "risk_level": "moderate"
    },
    "Mid Cap": {
        "description": "101st to 250th companies by market cap",
        "max_allocation": 0.30,
        "risk_level": "high"
    },
    "Small Cap": {
        "description": "251st onwards by market cap",
        "max_allocation": 0.25,
        "risk_level": "very_high"
    },
    "Large & Mid Cap": {
        "description": "Mix of large and mid cap stocks",
        "max_allocation": 0.35,
        "risk_level": "moderate_high"
    },
    "Flexi Cap": {
        "description": "Dynamic allocation across market caps",
        "max_allocation": 0.35,
        "risk_level": "moderate_high"
    },
    "Balanced Advantage": {
        "description": "Dynamic equity-debt allocation",
        "max_allocation": 0.30,
        "risk_level": "moderate"
    },
    "Gilt": {
        "description": "Government securities only",
        "max_allocation": 0.30,
        "risk_level": "low"
    },
    "Liquid": {
        "description": "Money market and short-term debt",
        "max_allocation": 0.25,
        "risk_level": "very_low"
    },
    "Corporate Debt": {
        "description": "Corporate bond funds",
        "max_allocation": 0.25,
        "risk_level": "low_moderate"
    },
    "Other": {
        "description": "Uncategorized funds",
        "max_allocation": 0.20,
        "risk_level": "moderate"
    }
}


def classify_fund_category(scheme_name):
    """
    Classify a mutual fund into a SEBI category based on its scheme name.
    Uses keyword matching on the scheme name string.

    Args:
        scheme_name: Full scheme name from MFAPI

    Returns:
        SEBI category string
    """
    name = scheme_name.upper()

    if "LIQUID" in name:
        return "Liquid"
    elif "GILT" in name:
        return "Gilt"
    elif "CORPORATE" in name or "CREDIT" in name or "BOND" in name:
        return "Corporate Debt"
    elif "BALANCED" in name or "ADVANTAGE" in name or "HYBRID" in name:
        return "Balanced Advantage"
    elif "SMALL" in name and "CAP" in name:
        return "Small Cap"
    elif "MID" in name and "CAP" in name and ("LARGE" in name or "MULTI" in name):
        return "Large & Mid Cap"
    elif "MID" in name and "CAP" in name:
        return "Mid Cap"
    elif "LARGE" in name and "CAP" in name:
        return "Large Cap"
    elif "FLEXI" in name or "MULTI" in name or "MULTICAP" in name:
        return "Flexi Cap"
    elif "FOCUSED" in name:
        return "Large Cap"
    else:
        return "Other"


# ============================================================
# Fund Metadata Database
# Maps scheme codes to their metadata. In production, this would
# come from AMFI/fund house factsheets. For now, we use realistic
# values based on typical Indian mutual fund characteristics.
# ============================================================

# Default metadata for funds we don't have specific data for
DEFAULT_METADATA = {
    "expense_ratio": 0.50,  # 0.50% — conservative default for direct plans
    "exit_load_pct": 1.0,   # 1% if redeemed < 1 year
    "exit_load_days": 365,  # Exit load applies for 1 year
    "aum_cr": 5000,         # Default 5000 Cr AUM
    "fund_age_years": 10,   # Default 10 years old
}

# Known fund metadata (realistic values for popular Indian direct-plan funds)
FUND_METADATA_DB = {
    # Quantum Liquid Fund
    "103734": {"expense_ratio": 0.24, "exit_load_pct": 0.0, "exit_load_days": 0,
               "aum_cr": 700, "fund_age_years": 18},
    # Canara Robeco Large Cap
    "118269": {"expense_ratio": 0.42, "exit_load_pct": 1.0, "exit_load_days": 365,
               "aum_cr": 2800, "fund_age_years": 11},
    # Canara Robeco Large & Mid Cap
    "118278": {"expense_ratio": 0.55, "exit_load_pct": 1.0, "exit_load_days": 365,
               "aum_cr": 4200, "fund_age_years": 11},
    # Canara Robeco Gilt
    "118299": {"expense_ratio": 0.36, "exit_load_pct": 0.0, "exit_load_days": 0,
               "aum_cr": 150, "fund_age_years": 11},
    # Canara Robeco Gilt Fund
    "118305": {"expense_ratio": 0.34, "exit_load_pct": 0.0, "exit_load_days": 0,
               "aum_cr": 120, "fund_age_years": 11},
    # Canara Robeco Liquid
    "118341": {"expense_ratio": 0.20, "exit_load_pct": 0.007, "exit_load_days": 7,
               "aum_cr": 3800, "fund_age_years": 11},
    # IDBI Gilt
    "118345": {"expense_ratio": 0.45, "exit_load_pct": 0.0, "exit_load_days": 0,
               "aum_cr": 85, "fund_age_years": 10},
    # IDBI Liquid
    "118364": {"expense_ratio": 0.22, "exit_load_pct": 0.0, "exit_load_days": 0,
               "aum_cr": 450, "fund_age_years": 10},
    # Bandhan Liquid
    "118387": {"expense_ratio": 0.25, "exit_load_pct": 0.007, "exit_load_days": 7,
               "aum_cr": 6200, "fund_age_years": 11},
    # Bandhan Gilt 10yr
    "118419": {"expense_ratio": 0.40, "exit_load_pct": 0.0, "exit_load_days": 0,
               "aum_cr": 320, "fund_age_years": 11},
    # Bandhan Large & Mid Cap
    "118425": {"expense_ratio": 0.58, "exit_load_pct": 1.0, "exit_load_days": 365,
               "aum_cr": 1800, "fund_age_years": 11},
    # Bandhan Flexi Cap
    "118459": {"expense_ratio": 0.52, "exit_load_pct": 1.0, "exit_load_days": 365,
               "aum_cr": 4500, "fund_age_years": 11},
    # Bandhan Gilt
    "118485": {"expense_ratio": 0.38, "exit_load_pct": 0.0, "exit_load_days": 0,
               "aum_cr": 280, "fund_age_years": 11},
    # Bandhan Large Cap
    "118495": {"expense_ratio": 0.48, "exit_load_pct": 1.0, "exit_load_days": 365,
               "aum_cr": 1200, "fund_age_years": 11},
    # Franklin Large & Mid Cap
    "118525": {"expense_ratio": 0.96, "exit_load_pct": 1.0, "exit_load_days": 365,
               "aum_cr": 900, "fund_age_years": 11},
    # Franklin Small Cap
    "118533": {"expense_ratio": 0.88, "exit_load_pct": 1.0, "exit_load_days": 365,
               "aum_cr": 8500, "fund_age_years": 11},
    # Franklin Large Cap
    "118541": {"expense_ratio": 1.02, "exit_load_pct": 1.0, "exit_load_days": 365,
               "aum_cr": 600, "fund_age_years": 11},
    # Franklin Mid Cap
    "118549": {"expense_ratio": 0.92, "exit_load_pct": 1.0, "exit_load_days": 365,
               "aum_cr": 1100, "fund_age_years": 11},
    # Franklin Flexi Cap
    "118557": {"expense_ratio": 0.95, "exit_load_pct": 1.0, "exit_load_days": 365,
               "aum_cr": 7200, "fund_age_years": 11},
    # Franklin Corporate Debt
    "118569": {"expense_ratio": 0.30, "exit_load_pct": 0.0, "exit_load_days": 0,
               "aum_cr": 1300, "fund_age_years": 11},
    # Franklin Liquid
    "118577": {"expense_ratio": 0.18, "exit_load_pct": 0.007, "exit_load_days": 7,
               "aum_cr": 5800, "fund_age_years": 11},
    # Nippon Large Cap
    "118585": {"expense_ratio": 0.65, "exit_load_pct": 1.0, "exit_load_days": 365,
               "aum_cr": 18000, "fund_age_years": 11},
    # Edelweiss BAF
    "118597": {"expense_ratio": 0.62, "exit_load_pct": 0.0, "exit_load_days": 0,
               "aum_cr": 11000, "fund_age_years": 11},
    # Edelweiss Large Cap
    "118601": {"expense_ratio": 0.52, "exit_load_pct": 1.0, "exit_load_days": 365,
               "aum_cr": 750, "fund_age_years": 11},
    # Edelweiss Gilt
    "118609": {"expense_ratio": 0.42, "exit_load_pct": 0.0, "exit_load_days": 0,
               "aum_cr": 250, "fund_age_years": 11},
    # Edelweiss Liquid
    "118617": {"expense_ratio": 0.20, "exit_load_pct": 0.007, "exit_load_days": 7,
               "aum_cr": 2600, "fund_age_years": 11},
    # Nippon Growth Mid Cap
    "118625": {"expense_ratio": 0.78, "exit_load_pct": 1.0, "exit_load_days": 365,
               "aum_cr": 25000, "fund_age_years": 11},
    # Nippon Gilt
    "118641": {"expense_ratio": 0.38, "exit_load_pct": 0.0, "exit_load_days": 0,
               "aum_cr": 1800, "fund_age_years": 11},
    # Nippon Vision Large & Mid Cap
    "118657": {"expense_ratio": 0.72, "exit_load_pct": 1.0, "exit_load_days": 365,
               "aum_cr": 3200, "fund_age_years": 11},
    # Nippon Liquid
    "118673": {"expense_ratio": 0.20, "exit_load_pct": 0.007, "exit_load_days": 7,
               "aum_cr": 22000, "fund_age_years": 11},
    # Nippon BAF
    "118681": {"expense_ratio": 0.54, "exit_load_pct": 1.0, "exit_load_days": 365,
               "aum_cr": 6500, "fund_age_years": 11},
    # Nippon Small Cap
    "118697": {"expense_ratio": 0.68, "exit_load_pct": 1.0, "exit_load_days": 365,
               "aum_cr": 48000, "fund_age_years": 11},
}


def get_fund_metadata(scheme_code):
    """
    Get metadata for a fund by scheme code.
    Falls back to defaults if the fund isn't in the database.

    Args:
        scheme_code: string scheme code

    Returns:
        dict with expense_ratio, exit_load_pct, exit_load_days, aum_cr, fund_age_years
    """
    code = str(scheme_code)
    return FUND_METADATA_DB.get(code, DEFAULT_METADATA.copy())


def build_fund_metadata_df(fund_list_df, scheme_codes=None):
    """
    Build a comprehensive metadata DataFrame for pipeline funds.

    Args:
        fund_list_df: DataFrame with schemeCode and schemeName columns
        scheme_codes: optional list of scheme codes to include (default: all)

    Returns:
        DataFrame with columns: schemeCode, schemeName, category, expense_ratio,
        exit_load_pct, exit_load_days, aum_cr, fund_age_years
    """
    if scheme_codes is not None:
        codes = [int(c) if str(c).isdigit() else c for c in scheme_codes]
        df = fund_list_df[fund_list_df["schemeCode"].isin(codes)].copy()
    else:
        df = fund_list_df.copy()

    df["category"] = df["schemeName"].apply(classify_fund_category)

    metadata_rows = []
    for _, row in df.iterrows():
        code = str(row["schemeCode"])
        meta = get_fund_metadata(code)
        metadata_rows.append({
            "schemeCode": code,
            "schemeName": row["schemeName"],
            "category": row["category"],
            **meta
        })

    result = pd.DataFrame(metadata_rows)
    return result


def get_expense_adjusted_returns(returns_df, fund_list_df):
    """
    Adjust daily returns by subtracting the daily expense ratio.
    Expense ratios are annual percentages, so divide by trading days.

    Args:
        returns_df: DataFrame of daily returns (columns = scheme codes)
        fund_list_df: DataFrame with scheme code to name mapping

    Returns:
        DataFrame of expense-adjusted daily returns
    """
    from src.config import TRADING_DAYS_PER_YEAR

    adjusted = returns_df.copy()
    for col in adjusted.columns:
        meta = get_fund_metadata(col)
        daily_expense = (meta["expense_ratio"] / 100) / TRADING_DAYS_PER_YEAR
        adjusted[col] = adjusted[col] - daily_expense

    return adjusted


def compute_exit_load_impact(weights, scheme_codes, holding_period_days=365):
    """
    Compute the exit load cost as a percentage of portfolio value.

    Args:
        weights: array of portfolio weights
        scheme_codes: list of scheme codes
        holding_period_days: how long the investor plans to hold

    Returns:
        total_exit_load_pct: weighted average exit load
        per_fund_loads: dict of exit loads per fund
    """
    per_fund = {}
    total = 0.0

    for w, code in zip(weights, scheme_codes):
        meta = get_fund_metadata(str(code))
        if holding_period_days < meta["exit_load_days"]:
            load = meta["exit_load_pct"]
        else:
            load = 0.0
        per_fund[str(code)] = load
        total += w * load

    return total, per_fund
