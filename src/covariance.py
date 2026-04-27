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
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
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
    if len(corr_pairs) > 0:
        top_pairs = corr_pairs.sort_values(ascending=False).head(10)
        for (f1, f2), val in top_pairs.items():
            print(f"    {f1} ↔ {f2}: {val:.4f}")
