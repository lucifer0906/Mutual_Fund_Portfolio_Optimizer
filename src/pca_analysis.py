"""
PCA Analysis Module
Applies PCA to the fund covariance matrix to extract latent risk factors
and reduce dimensionality.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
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
