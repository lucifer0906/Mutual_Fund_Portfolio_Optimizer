"""
Overlap Detection Module
Detects overlapping stock holdings between mutual funds to ensure true diversification.
Uses Jaccard Similarity to quantify overlap.
"""

import json
import numpy as np
import pandas as pd
import os

from src.config import MAX_OVERLAP_THRESHOLD, MIN_FUNDS_AFTER_OVERLAP


def load_holdings_data(filepath="data/holdings_data.json"):
    """
    Load fund holdings data from JSON.

    Expected format:
    {
        "scheme_code": ["STOCK1", "STOCK2", ...],
        ...
    }
    """
    if not os.path.exists(filepath):
        print(f"  WARNING: {filepath} not found. Creating sample data.")
        create_sample_holdings_data(filepath)

    with open(filepath, "r") as f:
        holdings = json.load(f)

    print(f"  Loaded holdings for {len(holdings)} funds")
    return holdings


def create_sample_holdings_data(filepath="data/holdings_data.json"):
    """
    Create sample holdings data for demonstration.
    In a real project, this would be scraped or manually collected.
    """
    # Sample data — replace with real holdings
    sample = {
        "119551": ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "KOTAKBANK", "HINDUNILVR", "ITC", "SBIN", "BHARTIARTL"],
        "120503": ["HDFCBANK", "ICICIBANK", "RELIANCE", "INFY", "TCS", "LT", "AXISBANK", "SBIN", "KOTAKBANK", "BAJFINANCE"],
        "120505": ["PERSISTENT", "COFORGE", "HAPPSTMNDS", "LTTS", "MPHASIS", "TATAELXSI", "NAUKRI", "ZOMATO", "DELHIVERY", "PAYTM"],
        "119589": ["MARUTI", "M&M", "TATASTEEL", "JSW", "EICHERMOT", "HEROMOTOCO", "BHEL", "BAJAJFINSV", "ASHOCKLEY", "HINDALCO"],
        "120712": ["TECHM", "INFIBEAM", "CDSL", "KPITTECH", "SONACOMS", "GNFC", "AXISBANK", "JSWSTEEL", "TCS", "INFY"]
    }
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(sample, f, indent=2)
    print(f"  Sample holdings data created at {filepath}")


def compute_jaccard_similarity(set_a, set_b):
    """
    Compute Jaccard Similarity between two sets.

    Jaccard(A, B) = |A ∩ B| / |A ∪ B|

    Returns a value between 0 (no overlap) and 1 (identical).
    """
    set_a = set(set_a)
    set_b = set(set_b)
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    if union == 0:
        return 0.0
    return intersection / union


def compute_overlap_matrix(holdings):
    """
    Compute pairwise Jaccard similarity between all funds.

    Args:
        holdings: dict {fund_code: [list of stock tickers]}

    Returns:
        overlap_df: DataFrame (N×N) of Jaccard similarities
    """
    fund_codes = list(holdings.keys())
    n = len(fund_codes)
    matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(i, n):
            sim = compute_jaccard_similarity(holdings[fund_codes[i]], holdings[fund_codes[j]])
            matrix[i, j] = sim
            matrix[j, i] = sim

    overlap_df = pd.DataFrame(matrix, index=fund_codes, columns=fund_codes)
    return overlap_df


def get_overlap_penalty_vector(selected_funds, holdings, overlap_threshold=0.3):
    """
    For a given set of selected funds, compute a penalty score.
    Funds with high overlap to already-selected funds get penalized.

    Args:
        selected_funds: list of fund codes
        holdings: dict of holdings
        overlap_threshold: Jaccard similarity above this is considered high overlap

    Returns:
        penalties: dict {fund_code: penalty_score}
    """
    available = {k: v for k, v in holdings.items() if k in selected_funds}
    if not available:
        return {}

    overlap_matrix = compute_overlap_matrix(available)
    penalties = {}

    for fund in selected_funds:
        if fund not in overlap_matrix.index:
            penalties[fund] = 0
            continue
        
        overlaps = overlap_matrix.loc[fund]
        high_overlaps = overlaps[overlaps > overlap_threshold]
        penalty = len(high_overlaps) / len(selected_funds)
        penalties[fund] = penalty

    return penalties


def filter_overlapping_funds(selected_funds, holdings, max_overlap=MAX_OVERLAP_THRESHOLD,
                             min_funds=MIN_FUNDS_AFTER_OVERLAP):
    """
    Remove funds from the selected set that overlap too much with each other.

    Strategy: Greedily keep funds, removing any new fund whose maximum
    overlap with already-kept funds exceeds max_overlap.

    Funds without holdings data are kept by default (no overlap can be calculated).
    A minimum number of funds is always preserved.

    Args:
        selected_funds: list of fund codes
        holdings: dict of holdings
        max_overlap: Maximum allowed Jaccard overlap
        min_funds: Minimum number of funds to keep regardless of overlap

    Returns:
        filtered_funds: list of fund codes with excessive overlap removed
    """
    available = {k: v for k, v in holdings.items() if k in selected_funds}

    if len(available) <= 1:
        return selected_funds

    filtered = [selected_funds[0]]  # Always keep the first fund

    for fund in selected_funds[1:]:
        if fund not in available:
            # Fund has no holdings data — keep it (cannot assess overlap)
            filtered.append(fund)
            continue
        
        # Only compare against funds that also have holdings data
        comparable = [f for f in filtered if f in available]
        if not comparable:
            filtered.append(fund)
            continue
        
        max_sim = max([compute_jaccard_similarity(available[fund], available[f]) for f in comparable])
        
        if max_sim <= max_overlap:
            filtered.append(fund)

    # Safeguard: ensure we keep at least min_funds
    if len(filtered) < min_funds and len(selected_funds) >= min_funds:
        for fund in selected_funds:
            if fund not in filtered:
                filtered.append(fund)
            if len(filtered) >= min_funds:
                break

    print(f"  Funds after overlap filter: {len(filtered)} (from {len(selected_funds)})")
    return filtered


# ============================================================
# RUN THIS FILE DIRECTLY
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("STEP 7: Overlap Detection")
    print("=" * 60)

    print("\n[1/2] Loading holdings data...")
    holdings = load_holdings_data()

    print("\n[2/2] Computing overlap matrix...")
    overlap_df = compute_overlap_matrix(holdings)
    print("\n  Overlap Matrix:")
    print(overlap_df.round(3).to_string())

    overlap_df.to_csv("data/overlap_matrix.csv")
    print("\n  Overlap matrix saved to data/overlap_matrix.csv")
