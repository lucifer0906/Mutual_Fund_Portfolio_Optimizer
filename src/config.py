"""
Configuration constants for the MF Portfolio Optimizer.
Centralizes all tunable parameters so they can be changed in one place.
"""

# ============================================================
# Financial Constants
# ============================================================

# Annual risk-free rate (approximate Indian govt bond yield)
# Used in Sharpe ratio calculations, optimization, and risk modeling
RISK_FREE_RATE = 0.06

# Trading days per year (Indian stock market)
TRADING_DAYS_PER_YEAR = 252

# ============================================================
# Data Collection Settings
# ============================================================

# Maximum number of funds to collect NAV data for
DEFAULT_MAX_FUNDS = 40

# Minimum calendar days of NAV history required to include a fund
MIN_HISTORY_DAYS = 365

# Delay between API calls (seconds) to respect MFAPI rate limits
API_CALL_DELAY = 0.5

# Number of retry attempts for failed API calls
API_MAX_RETRIES = 3

# Initial backoff delay for retries (seconds), doubles each attempt
API_RETRY_BACKOFF = 1.0

# ============================================================
# PCA & Clustering Settings
# ============================================================

# Cumulative variance threshold for selecting PCA components
PCA_VARIANCE_THRESHOLD = 0.90

# ============================================================
# Optimization Settings
# ============================================================

# Maximum allocation per fund (prevents over-concentration)
MAX_WEIGHT_PER_FUND = 0.30

# Minimum allocation per fund (prevents dust positions)
MIN_WEIGHT_PER_FUND = 0.02

# ============================================================
# Overlap Detection Settings
# ============================================================

# Maximum Jaccard overlap allowed between two funds
MAX_OVERLAP_THRESHOLD = 0.40

# Minimum number of funds to keep after overlap filtering
MIN_FUNDS_AFTER_OVERLAP = 3
