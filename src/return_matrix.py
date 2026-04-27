"""
Return Matrix Computation
Converts raw NAV data into a returns matrix for further analysis.
"""

import pandas as pd
import numpy as np


def load_nav_data(filepath="data/nav_data.csv"):
    """Load the NAV data CSV created in Step 1."""
    df = pd.read_csv(filepath, parse_dates=["date"])
    df = df.set_index("date")
    df = df.sort_index()
    return df


def compute_daily_returns(nav_df):
    """
    Compute daily percentage returns from NAV data.

    Formula: return_t = (NAV_t - NAV_{t-1}) / NAV_{t-1}

    Args:
        nav_df: DataFrame with date index and fund NAVs as columns

    Returns:
        DataFrame of daily returns (same shape minus first row)
    """
    returns = nav_df.pct_change(fill_method=None).dropna(how="all")
    return returns


def clean_return_matrix(returns_df, min_non_null_fraction=0.5, min_funds=10):
    """
    Clean the return matrix with a smarter approach:
    1. Forward-fill small gaps (holidays, non-trading days).
    2. Find the latest common start date where at least min_funds have data.
    3. Trim to that window.
    4. Drop funds (columns) with too many missing values in that window.
    5. Drop any remaining rows with NaN.

    Args:
        returns_df: DataFrame of daily returns
        min_non_null_fraction: Minimum fraction of non-null values to keep a fund
        min_funds: Minimum number of funds to retain

    Returns:
        Cleaned DataFrame
    """
    print(f"  Raw return matrix: {returns_df.shape[0]} days × {returns_df.shape[1]} funds")

    # Step 1: Forward-fill small gaps (holidays, weekends)
    cleaned = returns_df.ffill(limit=5)

    # Step 2: Find a good start date — where at least half the funds have data
    non_null_counts = cleaned.notna().sum(axis=1)
    target_fund_count = max(min_funds, cleaned.shape[1] // 2)
    valid_dates = non_null_counts[non_null_counts >= target_fund_count]

    if len(valid_dates) == 0:
        # Fallback: use all data
        print(f"  WARNING: No date range found with {target_fund_count}+ funds. Using all data.")
    else:
        start_date = valid_dates.index[0]
        cleaned = cleaned.loc[start_date:]
        print(f"  Trimmed to dates from {start_date.strftime('%Y-%m-%d')} ({len(cleaned)} days)")

    # Step 3: Drop funds with too many missing values in the trimmed window
    threshold = int(len(cleaned) * min_non_null_fraction)
    cleaned = cleaned.dropna(axis=1, thresh=threshold)

    # Step 4: Drop remaining rows with NaN
    cleaned = cleaned.dropna()

    # Safety check: ensure we have enough data
    if cleaned.shape[1] < 2:
        raise ValueError(f"Only {cleaned.shape[1]} fund(s) survived cleaning. "
                         "Check data collection — too few funds have overlapping date ranges.")

    print(f"  Cleaned return matrix: {cleaned.shape[0]} days × {cleaned.shape[1]} funds")
    return cleaned


def resample_to_weekly(returns_df):
    """
    Optionally resample daily returns to weekly returns.
    Weekly returns reduce noise and are sometimes preferred.

    Args:
        returns_df: Daily returns DataFrame

    Returns:
        Weekly returns DataFrame
    """
    # Compute weekly cumulative return
    weekly = (1 + returns_df).resample("W").prod() - 1
    weekly = weekly.dropna()
    return weekly


def get_return_matrix_as_numpy(returns_df):
    """
    Convert the returns DataFrame to a NumPy matrix.
    Returns shape: (T, N) where T = time periods, N = funds

    Also returns the list of fund codes (column names).
    """
    matrix = returns_df.values  # shape: (T, N)
    fund_codes = list(returns_df.columns)
    return matrix, fund_codes


# ============================================================
# RUN THIS FILE DIRECTLY TO COMPUTE RETURNS
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("STEP 2: Return Matrix Computation")
    print("=" * 60)

    print("\n[1/3] Loading NAV data...")
    nav_df = load_nav_data()
    print(f"  NAV data shape: {nav_df.shape}")

    print("\n[2/3] Computing daily returns...")
    returns_df = compute_daily_returns(nav_df)
    returns_df = clean_return_matrix(returns_df)

    print("\n[3/3] Converting to matrix form...")
    matrix, fund_codes = get_return_matrix_as_numpy(returns_df)
    print(f"  Final matrix: {matrix.shape[0]} time periods × {matrix.shape[1]} funds")
    print(f"  Fund codes: {fund_codes[:5]}... (showing first 5)")

    # Save cleaned returns for later use
    returns_df.to_csv("data/returns.csv")
    print("\n  Returns saved to data/returns.csv")
