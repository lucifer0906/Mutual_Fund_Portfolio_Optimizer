"""
Data Collection Module
Fetches mutual fund data from MFAPI (https://www.mfapi.in/)
"""

import requests
import pandas as pd
import time
import os
import json

from src.config import (
    API_CALL_DELAY, API_MAX_RETRIES, API_RETRY_BACKOFF,
    DEFAULT_MAX_FUNDS, MIN_HISTORY_DAYS
)


def fetch_all_fund_list():
    """
    Fetch the complete list of all mutual fund schemes from MFAPI.
    Returns a DataFrame with columns: schemeCode, schemeName
    """
    url = "https://api.mfapi.in/mf"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    data = response.json()
    df = pd.DataFrame(data)
    return df


def filter_funds_by_category(fund_list_df, keywords=None):
    """
    Filter funds by keywords in the scheme name.
    We want a diverse set: large-cap, mid-cap, small-cap, flexi-cap, debt, hybrid.

    Args:
        fund_list_df: DataFrame from fetch_all_fund_list()
        keywords: list of strings to search in scheme names

    Returns:
        Filtered DataFrame
    """
    if keywords is None:
        keywords = [
            "Large Cap", "Mid Cap", "Small Cap", "Flexi Cap",
            "Balanced", "Debt", "Liquid", "Gilt", "Ultra Short"
        ]

    # Filter: keep only "direct" plans (lower expense ratio) and "growth" option
    mask_direct = fund_list_df["schemeName"].str.contains("Direct", case=False, na=False)
    mask_growth = fund_list_df["schemeName"].str.contains("Growth", case=False, na=False)

    # Filter by any of the keywords
    keyword_pattern = "|".join(keywords)
    mask_category = fund_list_df["schemeName"].str.contains(keyword_pattern, case=False, na=False)

    filtered = fund_list_df[mask_direct & mask_growth & mask_category].copy()
    filtered = filtered.drop_duplicates(subset="schemeCode").reset_index(drop=True)

    return filtered


def fetch_nav_history(scheme_code):
    """
    Fetch historical NAV data for a single fund.
    Includes exponential backoff retry for 429 and 5xx errors.

    Args:
        scheme_code: integer scheme code from MFAPI

    Returns:
        DataFrame with columns: date, nav
        Returns None if the request fails after all retries.
    """
    url = f"https://api.mfapi.in/mf/{scheme_code}"
    
    for attempt in range(1, API_MAX_RETRIES + 1):
        try:
            response = requests.get(url, timeout=30)
            
            # Handle rate limiting and server errors with retry
            if response.status_code == 429 or response.status_code >= 500:
                if attempt < API_MAX_RETRIES:
                    wait_time = API_RETRY_BACKOFF * (2 ** (attempt - 1))
                    print(f"    [RETRY] HTTP {response.status_code} for scheme {scheme_code}. "
                          f"Waiting {wait_time:.1f}s (attempt {attempt}/{API_MAX_RETRIES})")
                    time.sleep(wait_time)
                    continue
                else:
                    print(f"  [ERROR] HTTP {response.status_code} for scheme {scheme_code} "
                          f"after {API_MAX_RETRIES} attempts. Skipping.")
                    return None
            
            response.raise_for_status()
            data = response.json()
            
            if "data" not in data or not data["data"]:
                return None
            
            df = pd.DataFrame(data["data"])
            df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
            df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
            df = df[["date", "nav"]].dropna()
            df = df.sort_values("date").reset_index(drop=True)
            
            return df

        except requests.exceptions.Timeout:
            if attempt < API_MAX_RETRIES:
                wait_time = API_RETRY_BACKOFF * (2 ** (attempt - 1))
                print(f"    [RETRY] Timeout for scheme {scheme_code}. "
                      f"Waiting {wait_time:.1f}s (attempt {attempt}/{API_MAX_RETRIES})")
                time.sleep(wait_time)
            else:
                print(f"  [ERROR] Timeout for scheme {scheme_code} after {API_MAX_RETRIES} attempts.")
                return None
        except Exception as e:
            print(f"  [ERROR] Failed to fetch scheme {scheme_code}: {e}")
            return None
    
    return None


def collect_nav_data_for_funds(fund_list_df, max_funds=DEFAULT_MAX_FUNDS,
                               min_history_days=MIN_HISTORY_DAYS):
    """
    Fetch NAV history for multiple funds. Keeps only funds with enough history.

    Args:
        fund_list_df: DataFrame with schemeCode and schemeName columns
        max_funds: Maximum number of funds to fetch
        min_history_days: Minimum number of calendar days of NAV history required

    Returns:
        dict: {scheme_code: nav_dataframe}
    """
    nav_dict = {}
    count = 0

    for _, row in fund_list_df.iterrows():
        if count >= max_funds:
            break
        
        scheme_code = str(row["schemeCode"])
        scheme_name = row["schemeName"][:50]
        
        print(f"  [{count+1}/{max_funds}] Fetching {scheme_name[:40]}...")
        
        nav_df = fetch_nav_history(scheme_code)
        
        if nav_df is not None and len(nav_df) >= min_history_days:
            nav_dict[scheme_code] = nav_df
            count += 1
        
        time.sleep(API_CALL_DELAY)

    print(f"\n  Successfully collected NAV data for {len(nav_dict)} funds.")
    return nav_dict


def save_fund_list(fund_list_df, filepath="data/fund_list.csv"):
    """Save the filtered fund list to CSV."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    fund_list_df.to_csv(filepath, index=False)
    print(f"  Fund list saved to {filepath}")


def save_nav_data(nav_dict, filepath="data/nav_data.csv"):
    """
    Merge all NAV DataFrames into one wide-format CSV.
    Columns: date, fund1_nav, fund2_nav, ...
    """
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

    merged = None
    for scheme_code, nav_df in nav_dict.items():
        temp = nav_df[["date", "nav"]].rename(columns={"nav": str(scheme_code)})
        
        if merged is None:
            merged = temp
        else:
            merged = pd.merge(merged, temp, on="date", how="outer")

    if merged is not None:
        merged = merged.sort_values("date").reset_index(drop=True)
        merged.to_csv(filepath, index=False)
        print(f"  NAV data saved to {filepath}")
        return merged
    return None


# ============================================================
# RUN THIS FILE DIRECTLY TO COLLECT DATA
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("STEP 1: Data Collection from MFAPI")
    print("=" * 60)

    print("\n[1/4] Fetching complete fund list...")
    all_funds = fetch_all_fund_list()
    print(f"  Total funds available: {len(all_funds)}")

    print("\n[2/4] Filtering funds by category (Direct Growth plans)...")
    filtered_funds = filter_funds_by_category(all_funds)
    print(f"  Funds after filtering: {len(filtered_funds)}")

    print("\n[3/4] Saving filtered fund list...")
    save_fund_list(filtered_funds)

    print("\n[4/4] Fetching historical NAV data (this may take a few minutes)...")
    nav_dict = collect_nav_data_for_funds(filtered_funds, max_funds=60)

    print("\n[DONE] Saving NAV data to CSV...")
    save_nav_data(nav_dict)

    print("\n  Data collection complete!")
