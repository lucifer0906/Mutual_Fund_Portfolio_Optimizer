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

from src.config import RISK_FREE_RATE, TRADING_DAYS_PER_YEAR


def cluster_funds(loadings_df, n_clusters=None, max_clusters=15):
    """
    Cluster funds based on their PCA loadings.

    If n_clusters is None, automatically find the optimal number
    using the silhouette score.

    Args:
        loadings_df: DataFrame of fund loadings (funds × PCs)
        n_clusters: Number of clusters to create
        max_clusters: Maximum clusters to try during auto-detection

    Returns:
        labels: cluster label for each fund
        n_clusters: number of clusters used
    """
    X = loadings_df.values

    if n_clusters is None:
        # Auto-detect optimal cluster count using silhouette score
        best_score = -1
        best_n = 2
        
        for n in range(2, min(max_clusters + 1, len(X))):
            kmeans = KMeans(n_clusters=n, random_state=42, n_init=10)
            labels_temp = kmeans.fit_predict(X)
            score = silhouette_score(X, labels_temp)
            
            if score > best_score:
                best_score = score
                best_n = n
        
        n_clusters = best_n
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
        loadings_df: Loadings dataframe
        labels: Cluster labels array

    Returns:
        selected_funds: list of scheme codes of selected funds
        cluster_info: DataFrame showing cluster assignments
    """
    loadings_df = loadings_df.copy()
    loadings_df["cluster"] = labels

    # Ensure indices are strings for consistent matching
    returns_df.columns = returns_df.columns.astype(str)
    loadings_df.index = loadings_df.index.astype(str)

    # Compute Sharpe ratio for each fund
    mean_returns = returns_df.mean() * TRADING_DAYS_PER_YEAR  # Annualized
    std_returns = returns_df.std() * np.sqrt(TRADING_DAYS_PER_YEAR)  # Annualized
    # Avoid division by zero
    std_returns = std_returns.replace(0, np.nan)
    sharpe_ratios = (mean_returns - RISK_FREE_RATE) / std_returns

    # Map Sharpe ratios to loadings index
    loadings_df["sharpe"] = loadings_df.index.map(
        lambda x: sharpe_ratios.get(str(x), np.nan)
    )

    # Select best fund per cluster (highest Sharpe)
    selected_funds = []
    for cluster_id in sorted(loadings_df["cluster"].unique()):
        cluster_df = loadings_df[loadings_df["cluster"] == cluster_id]
        # Filter to funds that have valid Sharpe ratios
        valid = cluster_df[cluster_df["sharpe"].notna()]
        if len(valid) > 0:
            best_fund = valid["sharpe"].idxmax()
        else:
            # Fallback: pick the first fund in the cluster
            best_fund = cluster_df.index[0]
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
