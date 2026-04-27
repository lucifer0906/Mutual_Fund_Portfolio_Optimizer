# AI-Driven Mutual Fund Portfolio Optimizer — Complete Implementation Guide

> **For:** Beginner developer using GitHub Copilot  
> **Language:** Python  
> **Estimated Modules:** 9 Python files + 1 Streamlit app  
> **Data:** Freely available (no API keys needed)

---

## Table of Contents

1. [Prerequisites & Environment Setup](#1-prerequisites--environment-setup)
2. [Project Folder Structure](#2-project-folder-structure)
3. [Step 1 — Data Collection (MFAPI)](#step-1--data-collection-from-mfapi)
4. [Step 2 — Return Matrix Computation](#step-2--return-matrix-computation)
5. [Step 3 — Covariance Matrix](#step-3--covariance-matrix)
6. [Step 4 — PCA / Eigenvalue Decomposition](#step-4--pca--eigenvalue-decomposition)
7. [Step 5 — Dimensionality Reduction](#step-5--dimensionality-reduction)
8. [Step 6 — Fund Clustering](#step-6--fund-clustering)
9. [Step 7 — Overlap Detection Layer](#step-7--overlap-detection-layer)
10. [Step 8 — Bayesian Risk Modeling](#step-8--bayesian-risk-modeling)
11. [Step 9 — Portfolio Optimization](#step-9--portfolio-optimization)
12. [Step 10 — Streamlit Frontend](#step-10--streamlit-frontend)
13. [How to Use GitHub Copilot Effectively](#how-to-use-github-copilot-effectively)
14. [Testing & Validation Checklist](#testing--validation-checklist)
15. [Common Errors & Fixes](#common-errors--fixes)
16. [References & Useful Links](#references--useful-links)

---

## 1. Prerequisites & Environment Setup

### 1.1 Install Required Software

| Software | Download Link | Purpose |
| --- | --- | --- |
| **Python 3.10+** | https://www.python.org/downloads/ | Core language |
| **VS Code** | https://code.visualstudio.com/ | Code editor |
| **Git** | https://git-scm.com/downloads | Version control |
| **GitHub Copilot Extension** | Install from VS Code Extensions tab (search "GitHub Copilot") | AI coding assistant |

### 1.2 Install Python (if not already)

1. Download Python 3.10 or higher from the link above.
2. **During installation, CHECK the box "Add Python to PATH".** This is critical.
3. After install, open a terminal (Command Prompt or PowerShell) and verify:

```bash
python --version
```

You should see something like `Python 3.10.x` or higher.

### 1.3 Install VS Code Extensions

Open VS Code → Click the Extensions icon on the left sidebar (or press `Ctrl+Shift+X`) → Search and install:

1. **GitHub Copilot** — AI code suggestions (requires GitHub account with Copilot access)
2. **GitHub Copilot Chat** — Chat with Copilot directly in VS Code
3. **Python** (by Microsoft) — Python language support
4. **Pylance** (by Microsoft) — Fast Python IntelliSense
5. **Jupyter** (by Microsoft) — For running notebooks if needed

### 1.4 Create the Project & Virtual Environment

Open a terminal and run these commands one by one:

```bash
# Navigate to where you want the project
cd C:\Users\YourName\Desktop\Projects

# Create the project folder
mkdir mf-portfolio-optimizer
cd mf-portfolio-optimizer

# Create a Python virtual environment
python -m venv venv

# Activate the virtual environment (Windows)
venv\Scripts\activate

# You should now see (venv) at the start of your terminal prompt
```

> **What is a virtual environment?** It's an isolated Python environment for your project so that libraries you install here don't conflict with other projects.

### 1.5 Install All Required Python Libraries

With the virtual environment activated, run:

```bash
pip install numpy pandas scikit-learn scipy cvxpy pgmpy matplotlib seaborn plotly streamlit requests
```

**What each library does:**

| Library | Purpose |
| --- | --- |
| `numpy` | Matrix operations, numerical computing |
| `pandas` | Data manipulation, DataFrames |
| `scikit-learn` | PCA, K-Means clustering |
| `scipy` | Optimization (scipy.optimize) |
| `cvxpy` | Convex optimization (alternative to scipy) |
| `pgmpy` | Bayesian network modeling |
| `matplotlib` | Static plots |
| `seaborn` | Statistical visualizations |
| `plotly` | Interactive plots |
| `streamlit` | Web-based frontend/UI |
| `requests` | HTTP requests to fetch data from APIs |

### 1.6 Create a `requirements.txt`

Create a file called `requirements.txt` in your project root with this content:

```
numpy
pandas
scikit-learn
scipy
cvxpy
pgmpy
matplotlib
seaborn
plotly
streamlit
requests
```

This allows anyone to install all dependencies with `pip install -r requirements.txt`.

### 1.7 Initialize Git

```bash
git init
```

Create a `.gitignore` file with:

```
venv/
__pycache__/
*.pyc
.env
data/*.csv
data/*.json
```

---

## 2. Project Folder Structure

Create the following folder structure. You can do this manually in VS Code's file explorer or via terminal:

```
mf-portfolio-optimizer/
│
├── data/                          # Stored data files (CSVs, JSONs)
│   ├── fund_list.csv              # Will be auto-generated
│   ├── nav_data.csv               # Will be auto-generated
│   └── holdings_data.json         # Will be auto-generated
│
├── src/                           # All source code
│   ├── __init__.py                # Empty file (makes src a Python package)
│   ├── data_collection.py         # Step 1: Fetch data from MFAPI
│   ├── return_matrix.py           # Step 2: Compute returns
│   ├── covariance.py              # Step 3: Covariance matrix
│   ├── pca_analysis.py            # Steps 4 & 5: PCA + dimensionality reduction
│   ├── clustering.py              # Step 6: Fund clustering
│   ├── overlap_detection.py       # Step 7: Holdings overlap analysis
│   ├── bayesian_risk.py           # Step 8: Bayesian risk profiling
│   ├── optimizer.py               # Step 9: Portfolio optimization
│   └── utils.py                   # Helper/utility functions
│
├── app.py                         # Streamlit frontend (Step 10)
├── main.py                        # Main pipeline script (runs everything)
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
└── README.md                      # Project documentation
```

**To create this structure:**

```bash
mkdir data src
# Create empty __init__.py
echo. > src\__init__.py
# Create empty placeholder files
echo. > src\data_collection.py
echo. > src\return_matrix.py
echo. > src\covariance.py
echo. > src\pca_analysis.py
echo. > src\clustering.py
echo. > src\overlap_detection.py
echo. > src\bayesian_risk.py
echo. > src\optimizer.py
echo. > src\utils.py
echo. > app.py
echo. > main.py
```

---

## Step 1 — Data Collection from MFAPI

**File:** `src/data_collection.py`

### What is MFAPI?

MFAPI (https://www.mfapi.in/) is a **free, open API** that provides historical NAV (Net Asset Value) data for all Indian mutual funds. **No API key or registration is needed.**

### How the API works

- **Get list of all mutual funds:**  
  `GET https://api.mfapi.in/mf`  
  Returns a JSON array of `{"schemeCode": 119551, "schemeName": "Aditya Birla Sun Life ..."}`.

- **Get historical NAV for one fund:**  
  `GET https://api.mfapi.in/mf/{scheme_code}`  
  Returns JSON with scheme info and an array of `{"date": "09-03-2026", "nav": "45.6700"}`.

### Implementation Steps

**Open `src/data_collection.py` in VS Code and follow along:**

```python
"""
Data Collection Module
Fetches mutual fund data from MFAPI (https://www.mfapi.in/)
"""

import requests
import pandas as pd
import time
import os
import json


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
            "large cap", "largecap",
            "mid cap", "midcap",
            "small cap", "smallcap",
            "flexi cap", "flexicap",
            "multi cap", "multicap",
            "hybrid", "balanced",
            "debt", "liquid",
            "index", "nifty", "sensex"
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

    Args:
        scheme_code: integer scheme code from MFAPI

    Returns:
        DataFrame with columns: date, nav
        Returns None if the request fails.
    """
    url = f"https://api.mfapi.in/mf/{scheme_code}"
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        data = response.json()

        nav_data = data.get("data", [])
        if not nav_data:
            return None

        df = pd.DataFrame(nav_data)
        df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
        df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
        df = df.dropna(subset=["nav"])
        df = df.sort_values("date").reset_index(drop=True)
        return df

    except Exception as e:
        print(f"  [ERROR] Failed to fetch scheme {scheme_code}: {e}")
        return None


def collect_nav_data_for_funds(fund_list_df, max_funds=60, min_history_days=365):
    """
    Fetch NAV history for multiple funds. Keeps only funds with enough history.

    Args:
        fund_list_df: DataFrame with schemeCode and schemeName columns
        max_funds: Maximum number of funds to collect (to keep API calls manageable)
        min_history_days: Minimum number of calendar days of NAV history required

    Returns:
        dict: {scheme_code: nav_dataframe}
    """
    nav_dict = {}
    count = 0

    for _, row in fund_list_df.iterrows():
        if count >= max_funds:
            break

        scheme_code = row["schemeCode"]
        scheme_name = row["schemeName"]
        print(f"  Fetching [{count + 1}/{max_funds}]: {scheme_name[:60]}...")

        nav_df = fetch_nav_history(scheme_code)

        if nav_df is not None and len(nav_df) > 0:
            date_range = (nav_df["date"].max() - nav_df["date"].min()).days
            if date_range >= min_history_days:
                nav_dict[scheme_code] = nav_df
                count += 1
            else:
                print(f"    Skipped (only {date_range} days of history)")
        else:
            print(f"    Skipped (no data)")

        # Be polite to the API — wait 0.5 seconds between requests
        time.sleep(0.5)

    print(f"\n  Successfully collected NAV data for {len(nav_dict)} funds.")
    return nav_dict


def save_fund_list(fund_list_df, filepath="data/fund_list.csv"):
    """Save the filtered fund list to CSV."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fund_list_df.to_csv(filepath, index=False)
    print(f"  Fund list saved to {filepath}")


def save_nav_data(nav_dict, filepath="data/nav_data.csv"):
    """
    Merge all NAV DataFrames into one wide-format CSV.
    Columns: date, fund1_nav, fund2_nav, ...
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    merged = None
    for scheme_code, nav_df in nav_dict.items():
        temp = nav_df[["date", "nav"]].rename(columns={"nav": str(scheme_code)})
        if merged is None:
            merged = temp
        else:
            merged = pd.merge(merged, temp, on="date", how="outer")

    merged = merged.sort_values("date").reset_index(drop=True)
    merged.to_csv(filepath, index=False)
    print(f"  NAV data saved to {filepath}")
    return merged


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
```

### How to run this step

```bash
# Make sure virtual environment is activated
cd mf-portfolio-optimizer
venv\Scripts\activate

# Run the data collection
python -m src.data_collection
```

> **Expected output:** Two files will be created in `data/` folder — `fund_list.csv` and `nav_data.csv`. This step will take 2-5 minutes depending on your internet speed (it makes ~60 API calls with delays).

### Copilot Tips for This Step

- Type the function signature and docstring, then let Copilot auto-complete the body.
- If Copilot suggests `import urllib`, prefer `requests` instead (it's simpler).
- Ask Copilot Chat: *"How do I handle rate limiting when calling an API in a loop?"*

---

## Step 2 — Return Matrix Computation

**File:** `src/return_matrix.py`

### What is a Return Matrix?

Instead of raw NAV prices, we need **returns** (percentage change). If NAV today = 100 and tomorrow = 102, the daily return = 2%.

The **return matrix** is an N×T matrix where:  
- N = number of funds  
- T = number of time periods (days)  
- Each cell = the return for fund i on day t

### Implementation

```python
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
    returns = nav_df.pct_change().dropna(how="all")
    return returns


def clean_return_matrix(returns_df, min_non_null_fraction=0.7):
    """
    Clean the return matrix:
    1. Drop funds (columns) with too many missing values.
    2. Forward-fill remaining small gaps (for holidays/non-trading days).
    3. Drop any remaining rows with NaN.

    Args:
        returns_df: DataFrame of daily returns
        min_non_null_fraction: Minimum fraction of non-null values to keep a fund

    Returns:
        Cleaned DataFrame
    """
    # Drop funds with too many missing values
    threshold = int(len(returns_df) * min_non_null_fraction)
    cleaned = returns_df.dropna(axis=1, thresh=threshold)

    # Forward-fill small gaps
    cleaned = cleaned.ffill(limit=5)

    # Drop any remaining rows with NaN
    cleaned = cleaned.dropna()

    print(f"  Return matrix shape: {cleaned.shape[0]} days × {cleaned.shape[1]} funds")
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
```

### How to run

```bash
python -m src.return_matrix
```

---

## Step 3 — Covariance Matrix

**File:** `src/covariance.py`

### What is a Covariance Matrix?

The covariance matrix tells you **how funds move together**. If two funds have high covariance, they tend to go up and down together (not diverse). We want funds with LOW covariance to each other.

For N funds, the covariance matrix is an N×N symmetric matrix.

### Implementation

```python
"""
Covariance Matrix Computation
Computes the covariance matrix of fund returns, which is the foundation for PCA and optimization.
"""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def compute_covariance_matrix(returns_df):
    """
    Compute the covariance matrix of fund returns.

    Math: Σ = (1/(T-1)) * (R - μ)ᵀ(R - μ)
    where R is the return matrix and μ is the mean return vector.

    Args:
        returns_df: DataFrame with daily returns (T rows × N columns)

    Returns:
        cov_matrix: N×N covariance matrix as DataFrame
    """
    cov_matrix = returns_df.cov()
    print(f"  Covariance matrix shape: {cov_matrix.shape}")
    return cov_matrix


def compute_correlation_matrix(returns_df):
    """
    Compute the correlation matrix (normalized covariance).
    Correlation ranges from -1 to +1, making it easier to interpret.
    """
    corr_matrix = returns_df.corr()
    return corr_matrix


def visualize_correlation_matrix(corr_matrix, save_path="data/correlation_heatmap.png"):
    """
    Plot a heatmap of the correlation matrix.
    Highly correlated funds will appear in bright colors.
    """
    plt.figure(figsize=(14, 10))
    sns.heatmap(
        corr_matrix,
        cmap="RdYlBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        annot=False,
        square=True,
    )
    plt.title("Mutual Fund Correlation Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Heatmap saved to {save_path}")


def annualize_covariance(cov_matrix, periods_per_year=252):
    """
    Annualize the daily covariance matrix.
    For daily data, multiply by 252 (trading days per year).
    For weekly data, multiply by 52.
    """
    return cov_matrix * periods_per_year


# ============================================================
# RUN THIS FILE DIRECTLY
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("STEP 3: Covariance Matrix Computation")
    print("=" * 60)

    print("\n[1/3] Loading returns data...")
    returns_df = pd.read_csv("data/returns.csv", index_col=0, parse_dates=True)
    print(f"  Returns shape: {returns_df.shape}")

    print("\n[2/3] Computing covariance matrix...")
    cov_matrix = compute_covariance_matrix(returns_df)

    print("\n[3/3] Computing and visualizing correlation matrix...")
    corr_matrix = compute_correlation_matrix(returns_df)
    visualize_correlation_matrix(corr_matrix)

    # Save covariance matrix
    cov_matrix.to_csv("data/covariance_matrix.csv")
    print("\n  Covariance matrix saved to data/covariance_matrix.csv")

    # Show some stats
    print(f"\n  Top correlated fund pairs:")
    # Unstack correlation matrix and ignore self-correlation
    corr_pairs = corr_matrix.unstack()
    corr_pairs = corr_pairs[corr_pairs < 1.0]  # Remove diagonal (self-correlation)
    top_pairs = corr_pairs.sort_values(ascending=False).head(10)
    for (f1, f2), val in top_pairs.items():
        print(f"    {f1} ↔ {f2}: {val:.4f}")
```

### How to run

```bash
python -m src.covariance
```

> **Expected output:** `covariance_matrix.csv` and `correlation_heatmap.png` in the `data/` folder.

---

## Step 4 — PCA / Eigenvalue Decomposition

**File:** `src/pca_analysis.py`

### What is PCA and Why Do We Need It?

PCA (Principal Component Analysis) decomposes the covariance matrix into **eigenvalues** and **eigenvectors**. Each eigenvector represents a **latent risk factor** (e.g., "market risk", "sector risk"). Each eigenvalue tells you **how much variance** that factor explains.

- **Eigenvalue decomposition:** Σ = V × Λ × Vᵀ  
  where Σ is the covariance matrix, V is the matrix of eigenvectors, Λ is the diagonal matrix of eigenvalues.

### Why PCA for mutual funds?

If 50 funds essentially all move with the market, PCA will show that 1 principal component explains 80%+ of the variance. This means those 50 funds are NOT truly diverse. PCA helps us see through the illusion of diversification.

### Implementation

```python
"""
PCA Analysis Module
Applies PCA to the fund covariance matrix to extract latent risk factors
and reduce dimensionality.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


def perform_pca(returns_df, n_components=None):
    """
    Perform PCA on the returns matrix.

    Args:
        returns_df: DataFrame of daily returns (T × N)
        n_components: Number of PCA components. None = keep all.

    Returns:
        pca: Fitted PCA object
        transformed: Fund projections onto principal components (T × n_components)
    """
    # Standardize the data (zero mean, unit variance per fund)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    scaled_returns = scaler.fit_transform(returns_df)

    pca = PCA(n_components=n_components)
    transformed = pca.fit_transform(scaled_returns)

    print(f"  PCA fitted: {pca.n_components_} components")
    print(f"  Total variance explained: {pca.explained_variance_ratio_.sum():.4f}")

    return pca, transformed


def get_eigenvalues_and_eigenvectors(pca):
    """
    Extract eigenvalues and eigenvectors from the fitted PCA.

    Returns:
        eigenvalues: array of eigenvalues (variances per component)
        eigenvectors: matrix where each row is an eigenvector (loadings)
    """
    eigenvalues = pca.explained_variance_
    eigenvectors = pca.components_  # shape: (n_components, n_features)

    print(f"\n  Eigenvalues (top 10): {eigenvalues[:10].round(6)}")
    return eigenvalues, eigenvectors


def select_n_components(pca, variance_threshold=0.90):
    """
    Determine how many components to keep to explain the desired variance.

    Args:
        pca: Fitted PCA object
        variance_threshold: Cumulative variance to retain (default 90%)

    Returns:
        n: Number of components needed
    """
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    n = int(np.searchsorted(cumulative_variance, variance_threshold) + 1)
    print(f"  Components needed for {variance_threshold*100:.0f}% variance: {n}")
    return n


def plot_explained_variance(pca, save_path="data/pca_variance.png"):
    """
    Plot the scree plot (explained variance per component)
    and cumulative variance plot.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    n = len(pca.explained_variance_ratio_)
    components = range(1, n + 1)

    # Scree plot
    ax1.bar(components, pca.explained_variance_ratio_, alpha=0.7, color="steelblue")
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Variance Explained")
    ax1.set_title("Scree Plot")

    # Cumulative variance
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    ax2.plot(components, cumulative, "o-", color="steelblue")
    ax2.axhline(y=0.9, color="red", linestyle="--", label="90% threshold")
    ax2.set_xlabel("Number of Components")
    ax2.set_ylabel("Cumulative Variance Explained")
    ax2.set_title("Cumulative Variance")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Scree plot saved to {save_path}")


def get_fund_loadings(pca, fund_codes, n_components=5):
    """
    Get fund loadings (how much each fund loads on each principal component).
    This tells you which risk factor each fund is most exposed to.

    Returns:
        DataFrame where rows = funds, columns = PC1, PC2, ..., PCk
    """
    loadings = pca.components_[:n_components].T  # shape: (N_funds, n_components)
    cols = [f"PC{i+1}" for i in range(n_components)]
    loadings_df = pd.DataFrame(loadings, index=fund_codes, columns=cols)
    return loadings_df


# ============================================================
# RUN THIS FILE DIRECTLY
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("STEP 4: PCA / Eigenvalue Decomposition")
    print("=" * 60)

    print("\n[1/4] Loading returns data...")
    returns_df = pd.read_csv("data/returns.csv", index_col=0, parse_dates=True)

    print("\n[2/4] Performing PCA...")
    pca, transformed = perform_pca(returns_df)

    print("\n[3/4] Extracting eigenvalues and eigenvectors...")
    eigenvalues, eigenvectors = get_eigenvalues_and_eigenvectors(pca)

    print("\n[4/4] Selecting optimal number of components...")
    n_opt = select_n_components(pca, variance_threshold=0.90)
    plot_explained_variance(pca)

    # Save fund loadings
    fund_codes = list(returns_df.columns)
    loadings_df = get_fund_loadings(pca, fund_codes, n_components=n_opt)
    loadings_df.to_csv("data/fund_loadings.csv")
    print(f"\n  Fund loadings saved to data/fund_loadings.csv")
```

### How to run

```bash
python -m src.pca_analysis
```

---

## Step 5 — Dimensionality Reduction

This is already handled inside Step 4 by the `select_n_components()` function. The idea is:

1. PCA gives us N components (one per fund).
2. Most variance is captured by the first few components.
3. We keep only the top-k components that explain 90% of the variance.
4. The rest is "noise" and can be discarded.

**No separate file needed.** The logic is in `pca_analysis.py`.

---

## Step 6 — Fund Clustering

**File:** `src/clustering.py`

### What is Fund Clustering?

After PCA, we project each fund into the reduced PCA space. Funds that are close together in this space are **redundant** (they behave similarly). We use K-Means clustering to group similar funds and **pick one representative from each cluster** for true diversification.

### Implementation

```python
"""
Fund Clustering Module
Groups similar funds based on PCA projections using K-Means.
Selects one representative fund per cluster for diversification.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt


def cluster_funds(loadings_df, n_clusters=None, max_clusters=15):
    """
    Cluster funds based on their PCA loadings.

    If n_clusters is None, automatically find the optimal number
    using the silhouette score.

    Args:
        loadings_df: DataFrame of fund loadings (funds × PCs)
        n_clusters: Number of clusters (None = auto-detect)
        max_clusters: Maximum clusters to try during auto-detection

    Returns:
        labels: cluster label for each fund
        n_clusters: number of clusters used
    """
    X = loadings_df.values

    if n_clusters is None:
        # Auto-detect optimal cluster count using silhouette score
        best_score = -1
        best_k = 2
        max_k = min(max_clusters, len(X) - 1)

        for k in range(2, max_k + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X)
            score = silhouette_score(X, labels)
            if score > best_score:
                best_score = score
                best_k = k

        n_clusters = best_k
        print(f"  Optimal clusters (silhouette): {n_clusters} (score: {best_score:.4f})")

    # Final clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)

    return labels, n_clusters


def select_representative_funds(returns_df, loadings_df, labels):
    """
    From each cluster, select the best representative fund.
    Selection criteria: highest Sharpe ratio within the cluster.

    Args:
        returns_df: Daily returns DataFrame
        loadings_df: PCA loadings DataFrame
        labels: Cluster labels array

    Returns:
        selected_funds: list of scheme codes of selected funds
        cluster_info: DataFrame showing cluster assignments
    """
    loadings_df = loadings_df.copy()
    loadings_df["cluster"] = labels

    # Compute Sharpe ratio for each fund
    mean_returns = returns_df.mean() * 252  # Annualized
    std_returns = returns_df.std() * np.sqrt(252)  # Annualized
    risk_free_rate = 0.06  # ~6% for India (approximate)
    sharpe_ratios = (mean_returns - risk_free_rate) / std_returns

    loadings_df["sharpe"] = sharpe_ratios.reindex(loadings_df.index).values

    # Select best fund per cluster (highest Sharpe)
    selected_funds = []
    for cluster_id in sorted(loadings_df["cluster"].unique()):
        cluster_funds = loadings_df[loadings_df["cluster"] == cluster_id]
        best_fund = cluster_funds["sharpe"].idxmax()
        selected_funds.append(best_fund)

    print(f"  Selected {len(selected_funds)} representative funds from {len(set(labels))} clusters")

    return selected_funds, loadings_df


def plot_clusters(loadings_df, labels, save_path="data/fund_clusters.png"):
    """
    Plot funds in PCA space colored by cluster.
    Uses the first 2 principal components for visualization.
    """
    plt.figure(figsize=(10, 8))

    X = loadings_df[["PC1", "PC2"]].values if "PC1" in loadings_df.columns else loadings_df.iloc[:, :2].values

    scatter = plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", alpha=0.7, s=50)
    plt.colorbar(scatter, label="Cluster")
    plt.xlabel("PC1 (Market Risk Factor)")
    plt.ylabel("PC2 (Sector Risk Factor)")
    plt.title("Mutual Fund Clusters in PCA Space")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Cluster plot saved to {save_path}")


# ============================================================
# RUN THIS FILE DIRECTLY
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("STEP 6: Fund Clustering")
    print("=" * 60)

    print("\n[1/3] Loading PCA loadings...")
    loadings_df = pd.read_csv("data/fund_loadings.csv", index_col=0)
    returns_df = pd.read_csv("data/returns.csv", index_col=0, parse_dates=True)

    print("\n[2/3] Clustering funds...")
    labels, n_clusters = cluster_funds(loadings_df)

    print("\n[3/3] Selecting representative funds...")
    selected_funds, cluster_info = select_representative_funds(returns_df, loadings_df, labels)
    plot_clusters(loadings_df, labels)

    # Save results
    cluster_info.to_csv("data/cluster_assignments.csv")
    pd.Series(selected_funds, name="schemeCode").to_csv("data/selected_funds.csv", index=False)
    print(f"\n  Selected funds: {selected_funds}")
```

### How to run

```bash
python -m src.clustering
```

---

## Step 7 — Overlap Detection Layer

**File:** `src/overlap_detection.py`

### Why Overlap Detection?

Two "different" mutual funds (e.g., "HDFC Large Cap" and "ICICI Bluechip") might both hold 40% of the same stocks (Reliance, TCS, HDFC Bank, etc.). If you invest in both, you're NOT diversified — you just doubled down.

We detect this by:
1. Fetching the top holdings of each fund.
2. Computing **Jaccard Similarity** between every pair's holdings.
3. Penalizing (or removing) funds with high overlap.

### Where to Get Holdings Data

Holdings data is harder to get programmatically for Indian mutual funds. Options:

1. **Manual approach:** Download holdings from AMFI/fund house websites and store as JSON.
2. **Scraping approach:** Scrape from moneycontrol.com or valueresearchonline.com (be careful of terms of service).
3. **Simplified approach (recommended for beginners):** Create a sample `holdings_data.json` manually for 10-20 funds using publicly available portfolio disclosures.

### Holdings Data Format

Create `data/holdings_data.json` with this structure:

```json
{
    "119551": ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "KOTAKBANK", "HINDUNILVR", "ITC", "SBIN", "BHARTIARTL"],
    "120503": ["HDFCBANK", "ICICIBANK", "RELIANCE", "INFY", "TCS", "LT", "AXISBANK", "SBIN", "KOTAKBANK", "BAJFINANCE"],
    "120505": ["PERSISTENT", "COFORGE", "HAPPSTMNDS", "LTTS", "MPHASIS", "TATAELXSI", "NAUKRI", "ZOMATO", "DELHIVERY", "PAYTM"]
}
```

> **How to fill this:** Go to https://www.moneycontrol.com/, search for each fund, go to "Portfolio" tab, and note the top 10 stock holdings. Store the stock ticker symbols.

### Implementation

```python
"""
Overlap Detection Module
Detects overlapping stock holdings between mutual funds to ensure true diversification.
Uses Jaccard Similarity to quantify overlap.
"""

import json
import numpy as np
import pandas as pd
import os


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
        "large_cap_fund_1": ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
                              "KOTAKBANK", "HINDUNILVR", "ITC", "SBIN", "BHARTIARTL"],
        "large_cap_fund_2": ["HDFCBANK", "ICICIBANK", "RELIANCE", "INFY", "TCS",
                              "LT", "AXISBANK", "SBIN", "KOTAKBANK", "BAJFINANCE"],
        "mid_cap_fund_1":   ["PERSISTENT", "COFORGE", "MPHASIS", "LTTS", "TATAELXSI",
                              "VOLTAS", "CROMPTON", "AUROPHARMA", "GODREJCP", "FEDERALBNK"],
        "small_cap_fund_1": ["HAPPSTMNDS", "NAUKRI", "ZOMATO", "DELHIVERY", "PAYTM",
                              "TANLA", "ROUTE", "CAMS", "KPITECH", "RATEGAIN"],
    }
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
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
        for j in range(n):
            if i == j:
                matrix[i][j] = 1.0
            else:
                matrix[i][j] = compute_jaccard_similarity(
                    holdings[fund_codes[i]],
                    holdings[fund_codes[j]]
                )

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
            penalties[fund] = 0.0
            continue

        # Average overlap with all OTHER selected funds
        others = [f for f in selected_funds if f != fund and f in overlap_matrix.columns]
        if others:
            avg_overlap = overlap_matrix.loc[fund, others].mean()
            # Penalty: if average overlap > threshold, penalize proportionally
            penalty = max(0, avg_overlap - overlap_threshold)
        else:
            penalty = 0.0

        penalties[fund] = penalty

    return penalties


def filter_overlapping_funds(selected_funds, holdings, max_overlap=0.4):
    """
    Remove funds from the selected set that overlap too much with each other.

    Strategy: Greedily keep funds, removing any new fund whose maximum
    overlap with already-kept funds exceeds max_overlap.

    Args:
        selected_funds: list of fund codes
        holdings: dict of holdings
        max_overlap: Maximum allowed Jaccard overlap

    Returns:
        filtered_funds: list of fund codes with excessive overlap removed
    """
    available = {k: v for k, v in holdings.items() if k in selected_funds}

    if len(available) <= 1:
        return selected_funds

    filtered = [selected_funds[0]]  # Always keep the first fund

    for fund in selected_funds[1:]:
        if fund not in available:
            filtered.append(fund)  # No holdings data, keep by default
            continue

        # Check overlap against all already-accepted funds
        max_sim = 0
        for kept_fund in filtered:
            if kept_fund in available:
                sim = compute_jaccard_similarity(available[fund], available[kept_fund])
                max_sim = max(max_sim, sim)

        if max_sim <= max_overlap:
            filtered.append(fund)
        else:
            print(f"  Removed {fund} (overlap {max_sim:.2f} > {max_overlap})")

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
```

### How to run

```bash
python -m src.overlap_detection
```

---

## Step 8 — Bayesian Risk Modeling

**File:** `src/bayesian_risk.py`

### What is Bayesian Risk Modeling?

We use a **Bayesian Network** to model the investor's risk profile. Instead of a simple questionnaire, we build a probabilistic graph where:

- **Observed nodes:** Investor inputs (risk appetite, investment horizon, income level)
- **Hidden nodes:** Risk tolerance (derived from evidence)
- **Evidence nodes:** Market conditions (fund volatility, max drawdown)

The Bayesian network uses **conditional probabilities** to compute a posterior risk score.

### Library: pgmpy

`pgmpy` is a Python library for Probabilistic Graphical Models. It lets you:
- Define the structure of a Bayesian network (which variables depend on which)
- Define conditional probability tables (CPTs)
- Make inference queries (e.g., "Given risk_appetite=aggressive and horizon=long, what is the posterior risk score?")

**Documentation:** https://pgmpy.org/

### Implementation

```python
"""
Bayesian Risk Modeling Module
Uses a Bayesian Network to model investor risk profiles and assign
personalized risk scores.
"""

import numpy as np
import pandas as pd
from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination


def build_risk_bayesian_network():
    """
    Build a Bayesian Network for investor risk profiling.

    Network Structure:
        RiskAppetite ──────┐
                           ├──→ RiskScore
        InvestmentHorizon ─┤
                           ├──→ RiskScore
        MarketVolatility ──┘

    Nodes:
        - RiskAppetite: conservative(0), moderate(1), aggressive(2)
        - InvestmentHorizon: short(0), medium(1), long(2)
        - MarketVolatility: low(0), medium(1), high(2)
        - RiskScore: low(0), medium(1), high(2)
    """
    # Define the DAG structure
    model = BayesianNetwork([
        ("RiskAppetite", "RiskScore"),
        ("InvestmentHorizon", "RiskScore"),
        ("MarketVolatility", "RiskScore"),
    ])

    # CPD for RiskAppetite (prior — no parents)
    # P(conservative) = 0.4, P(moderate) = 0.4, P(aggressive) = 0.2
    cpd_appetite = TabularCPD(
        variable="RiskAppetite",
        variable_card=3,
        values=[[0.4], [0.4], [0.2]],
        state_names={"RiskAppetite": ["conservative", "moderate", "aggressive"]}
    )

    # CPD for InvestmentHorizon (prior)
    # P(short) = 0.3, P(medium) = 0.4, P(long) = 0.3
    cpd_horizon = TabularCPD(
        variable="InvestmentHorizon",
        variable_card=3,
        values=[[0.3], [0.4], [0.3]],
        state_names={"InvestmentHorizon": ["short", "medium", "long"]}
    )

    # CPD for MarketVolatility (prior — can be updated with real data)
    cpd_volatility = TabularCPD(
        variable="MarketVolatility",
        variable_card=3,
        values=[[0.3], [0.4], [0.3]],
        state_names={"MarketVolatility": ["low", "medium", "high"]}
    )

    # CPD for RiskScore (child node — depends on all three parents)
    # This is a 3×27 table: 3 states for RiskScore × (3×3×3) parent combinations
    # Each column must sum to 1
    #
    # Order of parents: RiskAppetite, InvestmentHorizon, MarketVolatility
    # Columns iterate: RA=consv,IH=short,MV=low | RA=consv,IH=short,MV=med | ...
    cpd_risk = TabularCPD(
        variable="RiskScore",
        variable_card=3,
        values=[
            # P(RiskScore=low | parents)
            [0.80, 0.70, 0.60,  # RA=conservative, IH=short, MV=low/med/high
             0.60, 0.50, 0.40,  # RA=conservative, IH=medium, MV=low/med/high
             0.40, 0.30, 0.25,  # RA=conservative, IH=long, MV=low/med/high
             0.50, 0.40, 0.30,  # RA=moderate, IH=short, MV=low/med/high
             0.35, 0.25, 0.20,  # RA=moderate, IH=medium, MV=low/med/high
             0.20, 0.15, 0.10,  # RA=moderate, IH=long, MV=low/med/high
             0.25, 0.20, 0.15,  # RA=aggressive, IH=short, MV=low/med/high
             0.15, 0.10, 0.08,  # RA=aggressive, IH=medium, MV=low/med/high
             0.10, 0.05, 0.05], # RA=aggressive, IH=long, MV=low/med/high
            # P(RiskScore=medium | parents)
            [0.15, 0.20, 0.25,
             0.30, 0.35, 0.35,
             0.40, 0.40, 0.35,
             0.35, 0.35, 0.35,
             0.40, 0.45, 0.40,
             0.40, 0.40, 0.35,
             0.40, 0.35, 0.30,
             0.40, 0.40, 0.32,
             0.35, 0.35, 0.25],
            # P(RiskScore=high | parents)
            [0.05, 0.10, 0.15,
             0.10, 0.15, 0.25,
             0.20, 0.30, 0.40,
             0.15, 0.25, 0.35,
             0.25, 0.30, 0.40,
             0.40, 0.45, 0.55,
             0.35, 0.45, 0.55,
             0.45, 0.50, 0.60,
             0.55, 0.60, 0.70],
        ],
        evidence=["RiskAppetite", "InvestmentHorizon", "MarketVolatility"],
        evidence_card=[3, 3, 3],
        state_names={
            "RiskScore": ["low", "medium", "high"],
            "RiskAppetite": ["conservative", "moderate", "aggressive"],
            "InvestmentHorizon": ["short", "medium", "long"],
            "MarketVolatility": ["low", "medium", "high"],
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
        risk_appetite: "conservative", "moderate", or "aggressive"
        investment_horizon: "short", "medium", or "long"
        market_volatility: "low", "medium", "high", or None (marginalize)

    Returns:
        dict with probabilities for each risk level
    """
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
    annual_returns = returns_df.mean() * 252  # Annualized mean returns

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
        vol_class = classify_market_volatility(returns_df)
        print(f"  Current market volatility: {vol_class}")

        target = get_risk_adjusted_target_return(dist3, returns_df)
        print(f"  Risk-adjusted target return: {target:.4f} ({target*100:.2f}% annualized)")
    except FileNotFoundError:
        print("  (Skipping market analysis — returns.csv not found)")
```

### How to run

```bash
python -m src.bayesian_risk
```

---

## Step 9 — Portfolio Optimization

**File:** `src/optimizer.py`

### What is Portfolio Optimization?

Given N funds, find the **weight** (fraction of total investment) for each fund such that:

- **Minimize** portfolio variance (risk)
- **Subject to:**
  - Weights sum to 1 (invest 100% of the budget)
  - Each weight ≥ 0 (no short selling)
  - Portfolio expected return ≥ target return
  - Optional: maximum weight per fund (e.g., ≤ 30%)

This is a **quadratic programming** problem.

### Mathematical Formulation

$$\text{minimize } \mathbf{w}^\top \Sigma \mathbf{w}$$
$$\text{subject to } \mathbf{w}^\top \mathbf{\mu} \geq r_{\text{target}}$$
$$\sum_i w_i = 1$$
$$w_i \geq 0 \quad \forall i$$

Where:
- $\mathbf{w}$ = weight vector
- $\Sigma$ = covariance matrix
- $\mathbf{\mu}$ = expected return vector
- $r_{\text{target}}$ = target return from Bayesian model

### Implementation

```python
"""
Portfolio Optimization Module
Solves for optimal fund allocation weights using mean-variance optimization.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def compute_portfolio_metrics(weights, mean_returns, cov_matrix):
    """
    Compute portfolio expected return and volatility.

    Args:
        weights: array of fund weights
        mean_returns: array of expected returns per fund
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
    max_weight=0.30,
    min_weight=0.02,
    overlap_penalties=None,
    risk_free_rate=0.06
):
    """
    Optimize portfolio weights using mean-variance optimization.

    Args:
        returns_df: Daily returns DataFrame for selected funds only
        target_return: Target annual return (from Bayesian model).
                       If None, maximizes Sharpe ratio instead.
        max_weight: Maximum allocation to any single fund
        min_weight: Minimum allocation (funds below this are excluded)
        overlap_penalties: dict {fund_code: penalty} from overlap detection
        risk_free_rate: Annual risk-free rate (Indian govt bond ~6%)

    Returns:
        weights: optimized weight array
        result: optimization result object
    """
    n_funds = returns_df.shape[1]
    fund_codes = list(returns_df.columns)

    # Annualized mean returns and covariance
    mean_returns = returns_df.mean().values * 252
    cov_matrix = returns_df.cov().values * 252

    # Apply overlap penalties to expected returns (reduce returns for overlapping funds)
    if overlap_penalties:
        for i, code in enumerate(fund_codes):
            str_code = str(code)
            if str_code in overlap_penalties:
                penalty = overlap_penalties[str_code]
                mean_returns[i] -= penalty * 0.1  # Scale the penalty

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

    # Bounds: each weight between min_weight and max_weight
    bounds = tuple((min_weight, max_weight) for _ in range(n_funds))

    if target_return is not None:
        # Minimize variance subject to target return
        def objective(w):
            return np.dot(w.T, np.dot(cov_matrix, w))
    else:
        # Maximize Sharpe ratio (minimize negative Sharpe)
        def objective(w):
            ret = np.dot(w, mean_returns)
            vol = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)))
            if vol < 1e-10:
                return 100
            return -(ret - risk_free_rate) / vol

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
        # Normalize to handle tiny floating point errors
        weights = weights / weights.sum()
        print(f"  Optimization converged successfully.")
    else:
        print(f"  WARNING: Optimization did not converge: {result.message}")
        print(f"  Using equal weights as fallback.")
        weights = w0

    return weights, result


def generate_efficient_frontier(returns_df, n_points=50, risk_free_rate=0.06):
    """
    Generate points on the efficient frontier by varying the target return.

    Returns:
        frontier_df: DataFrame with columns [target_return, volatility, sharpe]
    """
    mean_returns = returns_df.mean().values * 252
    min_ret = mean_returns.min()
    max_ret = mean_returns.max()

    target_returns = np.linspace(min_ret, max_ret, n_points)
    frontier = []

    for target in target_returns:
        try:
            weights, result = optimize_portfolio(returns_df, target_return=target)
            if result.success:
                cov_matrix = returns_df.cov().values * 252
                ret, vol = compute_portfolio_metrics(weights, mean_returns, cov_matrix)
                sharpe = (ret - risk_free_rate) / vol if vol > 0 else 0
                frontier.append({"target_return": ret, "volatility": vol, "sharpe": sharpe})
        except Exception:
            continue

    return pd.DataFrame(frontier)


def format_allocation(weights, fund_codes, fund_names=None, min_display_pct=1.0):
    """
    Format the portfolio allocation for display.

    Args:
        weights: array of optimized weights
        fund_codes: list of scheme codes
        fund_names: optional dict {code: name} for readable output
        min_display_pct: Only show funds with allocation >= this %

    Returns:
        allocation_df: DataFrame with fund details and weights
    """
    allocation = []
    for i, (code, weight) in enumerate(zip(fund_codes, weights)):
        pct = weight * 100
        if pct >= min_display_pct:
            name = fund_names.get(str(code), str(code)) if fund_names else str(code)
            allocation.append({
                "Fund Code": code,
                "Fund Name": name,
                "Allocation (%)": round(pct, 2)
            })

    allocation_df = pd.DataFrame(allocation)
    allocation_df = allocation_df.sort_values("Allocation (%)", ascending=False)
    allocation_df = allocation_df.reset_index(drop=True)
    return allocation_df


# ============================================================
# RUN THIS FILE DIRECTLY
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("STEP 9: Portfolio Optimization")
    print("=" * 60)

    print("\n[1/3] Loading selected funds returns...")
    returns_df = pd.read_csv("data/returns.csv", index_col=0, parse_dates=True)

    # If selected_funds.csv exists, filter to those funds
    try:
        selected = pd.read_csv("data/selected_funds.csv")
        selected_codes = [str(c) for c in selected["schemeCode"].tolist()]
        available_cols = [c for c in selected_codes if c in returns_df.columns]
        if available_cols:
            returns_df = returns_df[available_cols]
    except FileNotFoundError:
        print("  No selected_funds.csv found — using all funds")

    print(f"  Optimizing over {returns_df.shape[1]} funds")

    print("\n[2/3] Running optimization (max Sharpe ratio)...")
    weights, result = optimize_portfolio(returns_df, target_return=None)

    print("\n[3/3] Portfolio allocation:")
    fund_codes = list(returns_df.columns)
    allocation_df = format_allocation(weights, fund_codes)
    print(allocation_df.to_string(index=False))

    # Portfolio metrics
    mean_returns = returns_df.mean().values * 252
    cov_matrix = returns_df.cov().values * 252
    ret, vol = compute_portfolio_metrics(weights, mean_returns, cov_matrix)
    sharpe = (ret - 0.06) / vol
    print(f"\n  Expected Annual Return: {ret*100:.2f}%")
    print(f"  Annual Volatility:      {vol*100:.2f}%")
    print(f"  Sharpe Ratio:           {sharpe:.4f}")

    allocation_df.to_csv("data/portfolio_allocation.csv", index=False)
    print("\n  Allocation saved to data/portfolio_allocation.csv")
```

### How to run

```bash
python -m src.optimizer
```

---

## Step 10 — Streamlit Frontend

**File:** `app.py` (in project root)

### What is Streamlit?

Streamlit is a Python library that lets you build web-based UIs with just Python code. No HTML/CSS/JavaScript needed. You write Python and Streamlit renders it as a web app.

**Documentation:** https://docs.streamlit.io/

### Implementation

```python
"""
Streamlit Frontend
Interactive web UI for the Mutual Fund Portfolio Optimizer.

Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

# Import project modules
from src.data_collection import fetch_all_fund_list, filter_funds_by_category
from src.return_matrix import load_nav_data, compute_daily_returns, clean_return_matrix
from src.covariance import compute_covariance_matrix, compute_correlation_matrix
from src.pca_analysis import perform_pca, select_n_components, get_fund_loadings
from src.clustering import cluster_funds, select_representative_funds
from src.overlap_detection import load_holdings_data, compute_overlap_matrix, filter_overlapping_funds, get_overlap_penalty_vector
from src.bayesian_risk import build_risk_bayesian_network, infer_risk_score, classify_market_volatility, get_risk_adjusted_target_return
from src.optimizer import optimize_portfolio, compute_portfolio_metrics, format_allocation, generate_efficient_frontier

# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="MF Portfolio Optimizer",
    page_icon="📊",
    layout="wide"
)

st.title("🇮🇳 AI-Driven Mutual Fund Portfolio Optimizer")
st.markdown("*PCA-based diversification + Bayesian risk profiling for the Indian market*")

# ==================================================
# SIDEBAR — INVESTOR PROFILE
# ==================================================
st.sidebar.header("📋 Your Investor Profile")

risk_appetite = st.sidebar.selectbox(
    "Risk Appetite",
    ["conservative", "moderate", "aggressive"],
    index=1
)

investment_horizon = st.sidebar.selectbox(
    "Investment Horizon",
    ["short (1-2 years)", "medium (3-5 years)", "long (5+ years)"],
    index=1
)
# Map display names to model values
horizon_map = {
    "short (1-2 years)": "short",
    "medium (3-5 years)": "medium",
    "long (5+ years)": "long"
}
horizon_value = horizon_map[investment_horizon]

investment_amount = st.sidebar.number_input(
    "Investment Amount (₹)",
    min_value=10000,
    max_value=10000000,
    value=100000,
    step=10000
)

max_funds = st.sidebar.slider(
    "Maximum Funds in Portfolio",
    min_value=3,
    max_value=15,
    value=8
)

max_single_fund_pct = st.sidebar.slider(
    "Max Allocation per Fund (%)",
    min_value=10,
    max_value=50,
    value=30
)

# ==================================================
# MAIN PAGE
# ==================================================

# Check if data exists
data_exists = os.path.exists("data/returns.csv")

if not data_exists:
    st.warning("⚠️ No data found. Please run data collection first:")
    st.code("python -m src.data_collection", language="bash")
    st.stop()

# Load data
returns_df = pd.read_csv("data/returns.csv", index_col=0, parse_dates=True)

if st.button("🚀 Optimize My Portfolio", type="primary"):

    # ---- Step 1: Bayesian Risk Profiling ----
    with st.spinner("Analyzing your risk profile..."):
        model = build_risk_bayesian_network()
        market_vol = classify_market_volatility(returns_df)
        risk_dist = infer_risk_score(model, risk_appetite, horizon_value, market_vol)
        target_return = get_risk_adjusted_target_return(risk_dist, returns_df)

    st.subheader("1️⃣ Risk Profile Analysis")
    col1, col2, col3 = st.columns(3)
    col1.metric("Market Volatility", market_vol.upper())
    col2.metric("Target Return", f"{target_return*100:.1f}%")
    dominant_risk = max(risk_dist, key=risk_dist.get)
    col3.metric("Risk Classification", dominant_risk.upper())

    # Risk distribution chart
    risk_fig = px.bar(
        x=list(risk_dist.keys()),
        y=list(risk_dist.values()),
        labels={"x": "Risk Level", "y": "Probability"},
        title="Posterior Risk Score Distribution (Bayesian)",
        color=list(risk_dist.keys()),
        color_discrete_map={"low": "#2ecc71", "medium": "#f39c12", "high": "#e74c3c"}
    )
    st.plotly_chart(risk_fig, use_container_width=True)

    # ---- Step 2: PCA Analysis ----
    with st.spinner("Performing PCA analysis..."):
        returns_clean = clean_return_matrix(returns_df)
        pca, transformed = perform_pca(returns_clean)
        n_opt = select_n_components(pca, variance_threshold=0.90)
        fund_codes = list(returns_clean.columns)
        loadings_df = get_fund_loadings(pca, fund_codes, n_components=n_opt)

    st.subheader("2️⃣ PCA Risk Factor Analysis")

    # Explained variance chart
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    pca_fig = go.Figure()
    pca_fig.add_trace(go.Bar(
        x=list(range(1, len(pca.explained_variance_ratio_)+1)),
        y=pca.explained_variance_ratio_,
        name="Individual"
    ))
    pca_fig.add_trace(go.Scatter(
        x=list(range(1, len(cumvar)+1)),
        y=cumvar,
        name="Cumulative",
        mode="lines+markers"
    ))
    pca_fig.add_hline(y=0.9, line_dash="dash", line_color="red",
                       annotation_text="90% threshold")
    pca_fig.update_layout(title=f"PCA Variance Explained (keeping {n_opt} components)",
                          xaxis_title="Component", yaxis_title="Variance Ratio")
    st.plotly_chart(pca_fig, use_container_width=True)

    # ---- Step 3: Clustering ----
    with st.spinner("Clustering funds..."):
        labels, n_clusters = cluster_funds(loadings_df, max_clusters=max_funds)
        selected_funds, cluster_info = select_representative_funds(
            returns_clean, loadings_df, labels
        )

    st.subheader("3️⃣ Fund Clustering")
    st.write(f"Found **{n_clusters} natural clusters** among {len(fund_codes)} funds. "
             f"Selected **{len(selected_funds)} representative funds**.")

    # Cluster scatter plot
    if "PC1" in loadings_df.columns and "PC2" in loadings_df.columns:
        scatter_df = loadings_df.copy()
        scatter_df["cluster"] = labels
        scatter_df["fund"] = scatter_df.index
        scatter_fig = px.scatter(
            scatter_df, x="PC1", y="PC2", color="cluster",
            hover_data=["fund"],
            title="Fund Clusters in PCA Space",
            labels={"PC1": "PC1 (Market Risk)", "PC2": "PC2 (Sector Risk)"}
        )
        st.plotly_chart(scatter_fig, use_container_width=True)

    # ---- Step 4: Overlap Detection ----
    with st.spinner("Checking holdings overlap..."):
        try:
            holdings = load_holdings_data()
            filtered_funds = filter_overlapping_funds(selected_funds, holdings, max_overlap=0.4)
            overlap_penalties = get_overlap_penalty_vector(filtered_funds, holdings)
        except Exception:
            filtered_funds = selected_funds
            overlap_penalties = None

    # ---- Step 5: Optimization ----
    with st.spinner("Optimizing portfolio weights..."):
        opt_cols = [str(f) for f in filtered_funds if str(f) in returns_clean.columns]
        if len(opt_cols) < 2:
            opt_cols = list(returns_clean.columns[:max_funds])

        opt_returns = returns_clean[opt_cols]
        weights, result = optimize_portfolio(
            opt_returns,
            target_return=target_return,
            max_weight=max_single_fund_pct / 100,
            overlap_penalties=overlap_penalties
        )

    st.subheader("4️⃣ Optimized Portfolio")

    # Load fund names if available
    fund_names = {}
    try:
        fund_list = pd.read_csv("data/fund_list.csv")
        fund_names = dict(zip(fund_list["schemeCode"].astype(str), fund_list["schemeName"]))
    except Exception:
        pass

    allocation_df = format_allocation(weights, opt_cols, fund_names)

    # Portfolio metrics
    mean_returns_vec = opt_returns.mean().values * 252
    cov_mat = opt_returns.cov().values * 252
    port_ret, port_vol = compute_portfolio_metrics(weights, mean_returns_vec, cov_mat)
    sharpe = (port_ret - 0.06) / port_vol if port_vol > 0 else 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Expected Return", f"{port_ret*100:.1f}%")
    col2.metric("Volatility (Risk)", f"{port_vol*100:.1f}%")
    col3.metric("Sharpe Ratio", f"{sharpe:.2f}")
    col4.metric("Invest Amount", f"₹{investment_amount:,.0f}")

    # Allocation table
    allocation_df["Amount (₹)"] = (allocation_df["Allocation (%)"] / 100 * investment_amount).round(0).astype(int)
    st.dataframe(allocation_df, use_container_width=True)

    # Pie chart
    pie_fig = px.pie(
        allocation_df,
        values="Allocation (%)",
        names="Fund Name",
        title="Portfolio Allocation"
    )
    st.plotly_chart(pie_fig, use_container_width=True)

    # ---- Efficient Frontier ----
    st.subheader("5️⃣ Efficient Frontier")
    with st.spinner("Generating efficient frontier..."):
        frontier_df = generate_efficient_frontier(opt_returns, n_points=30)

    if not frontier_df.empty:
        ef_fig = go.Figure()
        ef_fig.add_trace(go.Scatter(
            x=frontier_df["volatility"] * 100,
            y=frontier_df["target_return"] * 100,
            mode="lines+markers",
            name="Efficient Frontier",
            line=dict(color="blue")
        ))
        # Mark the optimal portfolio
        ef_fig.add_trace(go.Scatter(
            x=[port_vol * 100],
            y=[port_ret * 100],
            mode="markers",
            name="Your Portfolio",
            marker=dict(color="red", size=15, symbol="star")
        ))
        ef_fig.update_layout(
            xaxis_title="Annual Volatility (%)",
            yaxis_title="Annual Return (%)",
            title="Efficient Frontier"
        )
        st.plotly_chart(ef_fig, use_container_width=True)

    st.success("✅ Portfolio optimization complete!")

    # ---- Explanation Section ----
    st.subheader("📖 Explanation")
    st.markdown(f"""
    **How your portfolio was built:**

    1. **PCA Analysis:** We decomposed {len(fund_codes)} funds into {n_opt} principal risk factors.
       - PC1 represents broad market risk, PC2 captures sector divergence, etc.

    2. **Clustering:** Funds were grouped into {n_clusters} clusters. Funds within a cluster move
       similarly, so we picked one representative per cluster for true diversification.

    3. **Bayesian Risk Profiling:** Your profile ({risk_appetite}, {horizon_value} horizon) combined
       with current market volatility ({market_vol}) produced a risk score: **{dominant_risk}**.

    4. **Optimization:** We found weights that minimize portfolio variance while targeting
       {target_return*100:.1f}% annual return, with no single fund exceeding {max_single_fund_pct}%.
    """)
```

### How to run the Streamlit app

```bash
streamlit run app.py
```

This will open a browser window at `http://localhost:8501` with the interactive UI.

---

## How to Use GitHub Copilot Effectively

GitHub Copilot is your AI coding assistant. Here's how to use it at each stage:

### Setup

1. Install the **GitHub Copilot** and **GitHub Copilot Chat** extensions in VS Code.
2. Sign in with your GitHub account (requires Copilot subscription or student access).
3. Once enabled, Copilot will automatically suggest code as you type.

### Tips for Each Stage

#### While Writing Code
- **Type a comment describing what you want, then press Enter.** Copilot will suggest the implementation.
  ```python
  # Fetch historical NAV data for a given scheme code from MFAPI
  ```
  Copilot will auto-suggest the full function.

- **Type the function signature and docstring, press Enter.** Copilot fills in the body.
  ```python
  def compute_jaccard_similarity(set_a, set_b):
      """Compute Jaccard similarity between two sets."""
  ```

- **Accept suggestions** with `Tab`. **Dismiss** with `Esc`. **See alternatives** with `Alt+]`.

#### Using Copilot Chat (Ctrl+Shift+I or the chat icon)

Ask Copilot Chat questions like:
- *"Explain what PCA does in this code"*
- *"How do I fix this error: ValueError: shapes not aligned?"*
- *"Write a function to compute the efficient frontier"*
- *"Convert this daily return to weekly return"*
- *"Add error handling to this API call"*

#### Inline Chat (Ctrl+I)

Select a block of code → Press `Ctrl+I` → Ask Copilot to modify it:
- *"Add type hints to this function"*
- *"Optimize this loop using vectorized NumPy operations"*
- *"Add a try-except block for network errors"*

#### Copilot for Debugging

When you get an error:
1. Copy the error traceback.
2. Open Copilot Chat (`Ctrl+Shift+I`).
3. Paste the error and ask: *"What does this error mean and how do I fix it?"*

---

## Main Pipeline Script

**File:** `main.py`

This script runs the entire pipeline from start to finish:

```python
"""
Main Pipeline Script
Runs all steps of the portfolio optimizer sequentially.
"""

import os
import pandas as pd
import numpy as np

from src.data_collection import (
    fetch_all_fund_list, filter_funds_by_category,
    save_fund_list, collect_nav_data_for_funds, save_nav_data
)
from src.return_matrix import load_nav_data, compute_daily_returns, clean_return_matrix
from src.covariance import compute_covariance_matrix, compute_correlation_matrix, visualize_correlation_matrix
from src.pca_analysis import perform_pca, select_n_components, get_fund_loadings, plot_explained_variance
from src.clustering import cluster_funds, select_representative_funds, plot_clusters
from src.overlap_detection import load_holdings_data, filter_overlapping_funds, get_overlap_penalty_vector
from src.bayesian_risk import (
    build_risk_bayesian_network, infer_risk_score,
    classify_market_volatility, get_risk_adjusted_target_return
)
from src.optimizer import optimize_portfolio, compute_portfolio_metrics, format_allocation


def main():
    print("=" * 70)
    print("  AI-DRIVEN MUTUAL FUND PORTFOLIO OPTIMIZER")
    print("  Indian Market — PCA + Bayesian + Overlap Analysis")
    print("=" * 70)

    # ======================================
    # STEP 1: Data Collection
    # ======================================
    if not os.path.exists("data/nav_data.csv"):
        print("\n" + "=" * 50)
        print("STEP 1: Collecting data from MFAPI...")
        print("=" * 50)

        all_funds = fetch_all_fund_list()
        filtered_funds = filter_funds_by_category(all_funds)
        save_fund_list(filtered_funds)
        nav_dict = collect_nav_data_for_funds(filtered_funds, max_funds=60)
        save_nav_data(nav_dict)
    else:
        print("\n  [SKIP] Data already exists. Delete data/ folder to re-fetch.")

    # ======================================
    # STEP 2: Return Matrix
    # ======================================
    print("\n" + "=" * 50)
    print("STEP 2: Computing return matrix...")
    print("=" * 50)

    nav_df = load_nav_data()
    returns_df = compute_daily_returns(nav_df)
    returns_df = clean_return_matrix(returns_df)
    returns_df.to_csv("data/returns.csv")

    # ======================================
    # STEP 3: Covariance Matrix
    # ======================================
    print("\n" + "=" * 50)
    print("STEP 3: Computing covariance matrix...")
    print("=" * 50)

    cov_matrix = compute_covariance_matrix(returns_df)
    corr_matrix = compute_correlation_matrix(returns_df)
    visualize_correlation_matrix(corr_matrix)

    # ======================================
    # STEP 4 & 5: PCA
    # ======================================
    print("\n" + "=" * 50)
    print("STEP 4 & 5: PCA analysis & dimensionality reduction...")
    print("=" * 50)

    pca, transformed = perform_pca(returns_df)
    n_opt = select_n_components(pca, variance_threshold=0.90)
    plot_explained_variance(pca)
    fund_codes = list(returns_df.columns)
    loadings_df = get_fund_loadings(pca, fund_codes, n_components=n_opt)

    # ======================================
    # STEP 6: Clustering
    # ======================================
    print("\n" + "=" * 50)
    print("STEP 6: Clustering funds...")
    print("=" * 50)

    labels, n_clusters = cluster_funds(loadings_df)
    selected_funds, cluster_info = select_representative_funds(returns_df, loadings_df, labels)
    plot_clusters(loadings_df, labels)

    # ======================================
    # STEP 7: Overlap Detection
    # ======================================
    print("\n" + "=" * 50)
    print("STEP 7: Overlap detection...")
    print("=" * 50)

    try:
        holdings = load_holdings_data()
        filtered_funds = filter_overlapping_funds(selected_funds, holdings, max_overlap=0.4)
        overlap_penalties = get_overlap_penalty_vector(filtered_funds, holdings)
    except Exception as e:
        print(f"  Overlap detection skipped: {e}")
        filtered_funds = selected_funds
        overlap_penalties = None

    # ======================================
    # STEP 8: Bayesian Risk Modeling
    # ======================================
    print("\n" + "=" * 50)
    print("STEP 8: Bayesian risk modeling...")
    print("=" * 50)

    model = build_risk_bayesian_network()
    market_vol = classify_market_volatility(returns_df)
    print(f"  Current market volatility: {market_vol}")

    # Get investor profile
    print("\n  --- Enter Your Profile ---")
    appetite = input("  Risk appetite (conservative/moderate/aggressive): ").strip().lower()
    if appetite not in ("conservative", "moderate", "aggressive"):
        appetite = "moderate"

    horizon = input("  Investment horizon (short/medium/long): ").strip().lower()
    if horizon not in ("short", "medium", "long"):
        horizon = "medium"

    risk_dist = infer_risk_score(model, appetite, horizon, market_vol)
    print(f"\n  Risk distribution: {risk_dist}")

    target_return = get_risk_adjusted_target_return(risk_dist, returns_df)
    print(f"  Target return: {target_return*100:.2f}% annualized")

    # ======================================
    # STEP 9: Portfolio Optimization
    # ======================================
    print("\n" + "=" * 50)
    print("STEP 9: Optimizing portfolio...")
    print("=" * 50)

    opt_cols = [str(f) for f in filtered_funds if str(f) in returns_df.columns]
    if len(opt_cols) < 2:
        opt_cols = list(returns_df.columns[:8])

    opt_returns = returns_df[opt_cols]
    weights, result = optimize_portfolio(
        opt_returns,
        target_return=target_return,
        overlap_penalties=overlap_penalties
    )

    # ======================================
    # OUTPUT
    # ======================================
    print("\n" + "=" * 50)
    print("RESULT: Optimized Portfolio")
    print("=" * 50)

    fund_names = {}
    try:
        fund_list = pd.read_csv("data/fund_list.csv")
        fund_names = dict(zip(fund_list["schemeCode"].astype(str), fund_list["schemeName"]))
    except Exception:
        pass

    allocation_df = format_allocation(weights, opt_cols, fund_names)
    print("\n" + allocation_df.to_string(index=False))

    mean_returns_vec = opt_returns.mean().values * 252
    cov_mat = opt_returns.cov().values * 252
    port_ret, port_vol = compute_portfolio_metrics(weights, mean_returns_vec, cov_mat)
    sharpe = (port_ret - 0.06) / port_vol if port_vol > 0 else 0

    print(f"\n  Expected Annual Return:  {port_ret*100:.2f}%")
    print(f"  Annual Volatility:       {port_vol*100:.2f}%")
    print(f"  Sharpe Ratio:            {sharpe:.4f}")

    allocation_df.to_csv("data/portfolio_allocation.csv", index=False)
    print("\n  Portfolio saved to data/portfolio_allocation.csv")
    print("\n  🎉 Done! Run 'streamlit run app.py' for the interactive UI.")


if __name__ == "__main__":
    main()
```

### How to run the full pipeline

```bash
python main.py
```

---

## Utility Functions

**File:** `src/utils.py`

```python
"""
Utility functions used across modules.
"""

import pandas as pd
import numpy as np


def annualized_return(returns_series, periods_per_year=252):
    """Compute annualized return from daily returns."""
    total_return = (1 + returns_series).prod()
    n_years = len(returns_series) / periods_per_year
    if n_years <= 0:
        return 0.0
    return total_return ** (1 / n_years) - 1


def annualized_volatility(returns_series, periods_per_year=252):
    """Compute annualized volatility from daily returns."""
    return returns_series.std() * np.sqrt(periods_per_year)


def sharpe_ratio(returns_series, risk_free_rate=0.06, periods_per_year=252):
    """Compute Sharpe ratio."""
    ann_ret = annualized_return(returns_series, periods_per_year)
    ann_vol = annualized_volatility(returns_series, periods_per_year)
    if ann_vol == 0:
        return 0.0
    return (ann_ret - risk_free_rate) / ann_vol


def max_drawdown(returns_series):
    """Compute maximum drawdown from daily returns."""
    cumulative = (1 + returns_series).cumprod()
    peak = cumulative.cummax()
    drawdown = (cumulative - peak) / peak
    return drawdown.min()
```

---

## Testing & Validation Checklist

Use this checklist to verify each step works correctly:

| # | Check | Command | Expected |
| --- | --- | --- | --- |
| 1 | Python installed | `python --version` | 3.10+ |
| 2 | Libraries installed | `pip list` | All packages listed |
| 3 | Data collection | `python -m src.data_collection` | CSV files in data/ |
| 4 | Returns computed | `python -m src.return_matrix` | returns.csv in data/ |
| 5 | Covariance computed | `python -m src.covariance` | Heatmap PNG in data/ |
| 6 | PCA works | `python -m src.pca_analysis` | Scree plot in data/ |
| 7 | Clustering works | `python -m src.clustering` | Cluster plot in data/ |
| 8 | Overlap detection | `python -m src.overlap_detection` | Overlap matrix printed |
| 9 | Bayesian model | `python -m src.bayesian_risk` | Risk probabilities printed |
| 10 | Optimizer | `python -m src.optimizer` | Portfolio weights printed |
| 11 | Full pipeline | `python main.py` | Complete run, CSV saved |
| 12 | Streamlit UI | `streamlit run app.py` | Browser opens with UI |

---

## Common Errors & Fixes

### `ModuleNotFoundError: No module named 'src'`

**Fix:** Make sure you are running from the **project root folder** (where `src/` is a subfolder).
```bash
cd mf-portfolio-optimizer
python -m src.data_collection  # Use -m flag, not python src/data_collection.py
```

### `requests.exceptions.ConnectionError`

**Fix:** Check your internet connection. MFAPI needs internet access.

### `ValueError: shapes (X,Y) and (A,B) not aligned`

**Fix:** This means your matrix dimensions don't match. Check that you filtered the same funds in returns and covariance matrices.

### `cvxpy` installation fails on Windows

**Fix:** Try:
```bash
pip install cvxpy --only-binary :all:
```
Or use `scipy.optimize` instead (the code uses scipy by default).

### `pgmpy` import errors

**Fix:**
```bash
pip install pgmpy --upgrade
```
If it still fails, try:
```bash
pip install pgmpy==0.0.23
```

### Streamlit shows "No data found"

**Fix:** Run data collection first:
```bash
python -m src.data_collection
python -m src.return_matrix
```
Then run `streamlit run app.py`.

### `KeyError` when accessing fund columns

**Fix:** Fund scheme codes may be integers in one place and strings in another. Always convert to string for consistency:
```python
fund_code = str(fund_code)
```

---

## References & Useful Links

| Resource | Link | Use |
| --- | --- | --- |
| MFAPI Documentation | https://www.mfapi.in/ | Free mutual fund NAV data API |
| AMFI India | https://www.amfiindia.com/ | Fund metadata, NAV downloads |
| pgmpy Documentation | https://pgmpy.org/ | Bayesian network library docs |
| scikit-learn PCA | https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html | PCA reference |
| scipy.optimize.minimize | https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html | Optimizer docs |
| Streamlit Docs | https://docs.streamlit.io/ | Frontend framework docs |
| NumPy Linear Algebra | https://numpy.org/doc/stable/reference/routines.linalg.html | Matrix operations |
| Markowitz Portfolio Theory | https://en.wikipedia.org/wiki/Modern_portfolio_theory | Theory background |
| Plotly Python | https://plotly.com/python/ | Interactive charts |
| GitHub Copilot Docs | https://docs.github.com/en/copilot | Copilot usage guide |

---

## Quick-Start Summary (TL;DR)

```bash
# 1. Clone/create the project and setup
mkdir mf-portfolio-optimizer && cd mf-portfolio-optimizer
python -m venv venv
venv\Scripts\activate
pip install numpy pandas scikit-learn scipy cvxpy pgmpy matplotlib seaborn plotly streamlit requests

# 2. Create folder structure
mkdir data src

# 3. Copy all the code from this guide into the respective files

# 4. Run data collection (takes 2-5 minutes)
python -m src.data_collection

# 5. Run the full pipeline
python main.py

# 6. Launch the web UI
streamlit run app.py
```

**That's it!** Follow each step in order, use Copilot to help you understand and modify the code, and you'll have a working portfolio optimizer.

---

*Document created for the MFAI Course Project — AI-Driven Mutual Fund Portfolio Optimizer for the Indian Market*
