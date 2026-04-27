# AI-Driven Mutual Fund Portfolio Optimizer

An intelligent portfolio optimization system for the Indian mutual fund market that combines **PCA-based diversification**, **Bayesian risk personalization**, and **mean-variance optimization** into a single unified pipeline — with a 10-tab interactive Streamlit dashboard.

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow)
![Data Source: MFAPI](https://img.shields.io/badge/Data-MFAPI-green)
![Tests: 31 passing](https://img.shields.io/badge/tests-31%20passing-brightgreen)
![Version: 2.0](https://img.shields.io/badge/version-2.0-orange)

---

## What This Project Does (Simple Explanation)

Imagine you have ₹1,00,000 to invest in mutual funds. India has 1,500+ schemes. How do you pick the right 4-5 funds and decide how much to put in each one?

**This project answers that question using AI and math.** Here's what it does, step by step:

### The Problem It Solves

1. **Too many choices** — 1,500+ mutual fund schemes in India, impossible to compare manually
2. **Hidden overlap** — Two "different" large-cap funds may secretly hold 40% of the same stocks (Reliance, TCS, HDFC). You *think* you're diversified, but you're not.
3. **One-size-fits-all advice** — A 25-year-old aggressive investor and a 55-year-old conservative retiree shouldn't get the same portfolio, but most tools treat them identically.
4. **No explanation** — Most optimizers just say "put 30% here" without telling you *why*.

### How It Solves It

The system takes your **risk appetite** (conservative/moderate/aggressive), **investment horizon** (short/medium/long), and **budget** — then runs a 9-step AI pipeline that:

1. **Fetches real data** — Downloads daily NAV prices for ~40 mutual funds from MFAPI (free, no API key)
2. **Finds hidden patterns** — Uses PCA (a machine learning technique) to discover what risk factors *actually* drive fund performance
3. **Groups similar funds** — Uses K-Means clustering so you don't accidentally pick 3 funds that all behave the same way
4. **Checks for overlap** — Compares the actual stock holdings inside each fund to catch hidden redundancy
5. **Personalizes for you** — Uses a Bayesian network to match the portfolio to YOUR risk profile
6. **Optimizes mathematically** — Finds the exact percentage to put in each fund that gives you the best return for your risk level
7. **Explains everything** — Tells you in plain English *why* each fund was chosen and *why* it got that weight

**Output:** A specific allocation like "Put 30% in Franklin Liquid Fund, 28% in Quantum Liquid Fund, 9% in Franklin Small Cap..." — fully personalized, diversified, and explained.

---

## How the AI / ML Models Work (In Simple Words)

This project does NOT use a single "AI model" that you train once and deploy. Instead, it uses **three different ML/AI techniques in a pipeline**, each solving a specific sub-problem:

### 1. PCA (Principal Component Analysis) — "Find the Hidden Risk Factors"

**What it is:** A dimensionality reduction technique from linear algebra.

**What data it uses:** A matrix of daily returns — rows are trading days (~500-700 days), columns are funds (~30-40 funds). This matrix is computed from the historical NAV (Net Asset Value) prices fetched from MFAPI.

**What it does in simple words:**
- 40 funds have 40 different daily return patterns. PCA looks at all of them together and says: "Actually, most of this movement can be explained by just 5-6 hidden factors."
- **Factor 1 (PC1)** usually captures "overall market movement" — when the stock market goes up, most equity funds go up together. This is Market Risk.
- **Factor 2 (PC2)** might capture "interest rate sensitivity" — debt funds move oppositely to equity funds.
- **Factor 3 (PC3)** might capture "large-cap vs small-cap" style differences.
- PCA discovers these factors automatically from the data. We don't tell it what to look for.

**Is it trained?** Not in the traditional sense. PCA is a mathematical decomposition (eigenvalue decomposition of the covariance matrix). It doesn't have "training epochs" or "loss functions". It computes the answer in one pass from the return data. But it does learn the structure of the data — the eigenvectors define the principal directions of variance in the fund return space.

**Why we need it:** After PCA, we know which funds are *truly* different from each other (they load on different risk factors), vs which funds just *look* different but actually move together.

### 2. K-Means Clustering — "Group Similar Funds"

**What it is:** An unsupervised ML algorithm that groups data points into K clusters.

**What data it uses:** The PCA loadings (output of Step 1) — each fund is now a point in a 5-6 dimensional space where the axes are risk factors.

**What it does in simple words:**
- Takes all 30-40 funds and asks: "Which funds behave most similarly?"
- Funds that load heavily on the same risk factors get put in the same cluster
- Example: "HDFC Large Cap, ICICI Large Cap, and SBI Bluechip all behave almost identically → Cluster 1. Franklin Small Cap and Axis Small Cap → Cluster 2."
- **Then picks the BEST fund from each cluster** (highest Sharpe ratio = best return per unit of risk)

**Is it trained?** K-Means is unsupervised — no labels, no "correct answer". It uses the silhouette score to automatically pick the optimal number of clusters. The algorithm iterates until cluster assignments stabilize (typically 10-50 iterations).

**Why we need it:** Instead of investing in 5 large-cap funds that all do the same thing, you pick 1 large-cap + 1 small-cap + 1 debt + 1 liquid + 1 hybrid = true diversification.

### 3. Bayesian Network — "Personalize the Risk"

**What it is:** A probabilistic graphical model that reasons about uncertain events using Bayes' theorem.

**What data it uses:** NOT trained on historical data. Instead, it uses a hand-crafted probability table (CPD — Conditional Probability Distribution) that encodes financial domain knowledge. The evidence variables come from the user's input and the current market conditions.

**Network Structure:**
```
RiskAppetite (conservative / moderate / aggressive) ──┐
                                                       ├─→ RiskScore (low / medium / high)
InvestmentHorizon (short / medium / long) ─────────────┤
                                                       │
MarketVolatility (low / medium / high) ────────────────┘
```

**What it does in simple words:**
- You say "I'm a moderate investor with a medium horizon."
- The system measures current market volatility from recent return data.
- The Bayesian network combines these three inputs using probability tables to produce a risk score distribution: e.g., "30% chance you should take low risk, 50% medium, 20% high."
- This risk score then adjusts the optimization target — a conservative investor gets a lower target return (safer funds), an aggressive investor gets a higher target (growth funds).

**Is it trained?** No. The CPD tables are defined by domain knowledge (financial rules of thumb). The inference is done using Variable Elimination (exact inference algorithm). If you had historical data of investor outcomes, you could *learn* the CPDs from data, but that data doesn't exist publicly.

**Why we need it:** Without this, every investor gets the same portfolio. The Bayesian network personalizes the result.

### 4. SLSQP Optimization — "Find the Best Weights"

**What it is:** Sequential Least-Squares Quadratic Programming — a mathematical optimization algorithm (not ML, but crucial).

**What it does:**
- Given 5 selected funds, find the exact percentage to put in each one
- **Minimize** portfolio volatility (risk)
- **Subject to:** weights sum to 100%, each fund gets between 2% and 30%, and the portfolio meets the target return from the Bayesian network
- Also subtracts expense ratios from expected returns and enforces SEBI category limits

**Formula being solved:**
```
minimize:   w^T × Σ × w              (portfolio variance)
subject to: Σ w_i = 1                (weights sum to 1)
            w_i × μ_i ≥ target_ret   (meet target return)
            0.02 ≤ w_i ≤ 0.30        (per-fund limits)
            SEBI category limits      (max 40% in large-cap, etc.)
```

---

## What Data Is Used

| Data | Source | Format | Size |
|------|--------|--------|------|
| **Fund list** | [MFAPI](https://api.mfapi.in/mf) | JSON → CSV | ~1,500 schemes |
| **Historical NAV** | [MFAPI](https://api.mfapi.in/mf/{schemeCode}) per fund | JSON → CSV | ~500-700 daily prices per fund |
| **Fund holdings** | Manually curated from AMFI factsheets | JSON | Top-10 stocks/bonds for 31 funds |
| **Fund metadata** | Manually curated | Python dict | Expense ratios, exit loads, AUM, SEBI categories |
| **Bayesian CPDs** | Domain knowledge (financial rules) | Python code | Probability tables (3×3×3×3 matrix) |

**Important:** No data is "trained" in the deep-learning sense. PCA and K-Means learn structure from the NAV return data. The Bayesian network uses hand-coded probability tables. The optimizer solves a mathematical equation.

**Data is fetched live** from MFAPI on first run. Subsequent runs reuse cached data if it's less than 24 hours old.

---

## Features

| Feature | Description |
|---------|-------------|
| **9-Step AI Pipeline** | Data → Returns → Covariance → PCA → Clustering → Overlap → Bayesian Risk → Optimization → Explanation |
| **10-Tab Dashboard** | Interactive Streamlit UI with Plotly charts |
| **SEBI Category Constraints** | Enforces max allocation per SEBI category (40% large-cap, 30% mid-cap, etc.) |
| **Expense Ratio Deduction** | Subtracts fund expense ratios from expected returns before optimization |
| **Exit Load Calculator** | Shows exit load impact based on holding period |
| **LTCG Tax Modeling** | After-tax return estimation: equity (10% above ₹1L) and debt (20% with indexation) |
| **AI Explainability** | Human-readable explanations for every decision in the pipeline |
| **Overlap Detection** | Jaccard similarity on actual stock holdings to catch hidden redundancy |
| **Skip-if-Fresh** | Skips API calls if NAV data is < 24 hours old (saves ~5 minutes) |
| **31 Unit Tests** | Comprehensive test suite covering every module |

---

## Quick Start

### Prerequisites

- Python 3.10 or higher
- Internet connection (for MFAPI data on first run)

### Installation

```bash
# Clone the project
cd mf-portfolio-optimizer

# Create & activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Pipeline

```bash
# Runs all 9 steps (~5-10 minutes first time, ~30 seconds after)
python main.py
```

### Launch the Dashboard

```bash
# Opens browser at http://localhost:8501
streamlit run app.py
```

### Run Tests

```bash
# 31 tests across 10 modules
python -m pytest tests/ -v
```

---

## Project Structure

```
mf-portfolio-optimizer/
│
├── main.py                            # Pipeline orchestrator (runs all 9 steps)
├── app.py                             # Streamlit dashboard (10 tabs, 840 lines)
├── requirements.txt                   # Python dependencies
├── idea.md                            # Original project concept
├── README.md                          # This file
├── IMPLEMENTATION_GUIDE.md            # Detailed technical guide
│
├── src/                               # Core source modules (13 files)
│   ├── __init__.py                    # Package init
│   ├── config.py                      # All tunable constants in one place
│   ├── data_collection.py             # Step 1: Fetch NAV data from MFAPI
│   ├── return_matrix.py               # Step 2: Compute daily returns
│   ├── covariance.py                  # Step 3: Covariance & correlation matrix
│   ├── pca_analysis.py                # Step 4-5: PCA decomposition
│   ├── clustering.py                  # Step 6: K-Means with silhouette scoring
│   ├── overlap_detection.py           # Step 7: Jaccard similarity on holdings
│   ├── bayesian_risk.py               # Step 8: Bayesian network (pgmpy)
│   ├── optimizer.py                   # Step 9: SLSQP mean-variance optimization
│   ├── fund_metadata.py               # SEBI categories, expense ratios, exit loads
│   ├── explainability.py              # AI decision explanations
│   └── utils.py                       # Helper functions
│
├── data/                              # Pipeline output (auto-generated)
│   ├── fund_list.csv                  # All MFAPI schemes
│   ├── nav_data.csv                   # Historical NAV prices (~1.2 MB)
│   ├── returns.csv                    # Daily return matrix (~2.4 MB)
│   ├── covariance_matrix.csv          # Fund covariance matrix
│   ├── fund_loadings.csv              # PCA loadings per fund
│   ├── cluster_assignments.csv        # Cluster labels + Sharpe ratios
│   ├── selected_funds.csv             # Final fund shortlist
│   ├── portfolio_allocation.csv       # Optimized weights
│   ├── holdings_data.json             # Top-10 holdings for 31 funds
│   ├── correlation_heatmap.png        # Correlation visualization
│   ├── pca_variance.png               # Scree plot
│   └── fund_clusters.png              # Cluster visualization
│
└── tests/                             # Unit tests
    ├── __init__.py
    └── test_pipeline.py               # 31 tests across 10 classes
```

---

## Dashboard Tabs

The dashboard (`streamlit run app.py`) has **10 interactive tabs**:

| # | Tab | What It Shows |
|---|-----|---------------|
| 1 | **Portfolio** | Final allocation pie chart + investment breakdown table |
| 2 | **NAV Trends** | Historical NAV price lines for your selected funds |
| 3 | **PCA Analysis** | Scree plot (variance explained) + fund loadings heatmap |
| 4 | **Clusters** | K-Means cluster scatter plot in PCA space |
| 5 | **Overlap** | Jaccard similarity heatmap between fund stock holdings |
| 6 | **Risk-Return** | Scatter plot of all funds (risk vs return) with selections highlighted |
| 7 | **Bayesian Risk** | Your personalized risk score distribution from the Bayesian network |
| 8 | **Efficient Frontier** | Markowitz efficient frontier curve with your portfolio marked |
| 9 | **Fund Details** | SEBI categories, expense ratios, exit load calculator, LTCG tax impact |
| 10 | **Explainability** | Per-fund AI decision explanations + PCA risk factor legend |

### Sidebar Controls

- **Risk Appetite:** Conservative / Moderate / Aggressive
- **Investment Horizon:** Short (< 1yr) / Medium (1-5yr) / Long (5+ yr)
- **Investment Amount:** ₹10,000 to ₹50,00,000 (slider)
- **Optimize Portfolio:** Re-runs Bayesian inference + optimization with your settings

---

## Pipeline Steps (Technical)

```
Step 1: Data Collection     → Fetch NAV from api.mfapi.in (skips if < 24h old)
Step 2: Return Matrix       → daily_return = (NAV_today - NAV_yesterday) / NAV_yesterday
Step 3: Covariance Matrix   → How funds move together (N×N matrix)
Step 4: PCA Decomposition   → Eigenvalue decomposition → latent risk factors
Step 5: Dimensionality      → Keep top components explaining 90%+ variance
Step 6: K-Means Clustering  → Group similar funds, pick best per cluster
Step 7: Overlap Detection   → Jaccard similarity on stock holdings
Step 8: Bayesian Risk       → Personalize target return via Bayesian network
Step 9: SLSQP Optimization  → Find optimal weights with constraints
```

### PCA Risk Factor Mapping

| Component | Risk Factor | What It Captures |
|-----------|-------------|-----------------|
| PC1 | Market Risk | Overall equity market movement |
| PC2 | Duration / Rate Risk | Interest rate sensitivity (debt vs equity) |
| PC3 | Credit / Sector Tilt | Government vs corporate bond exposure |
| PC4 | Market-Cap Style | Large-cap vs small/mid-cap behavior |
| PC5 | Liquidity / Idiosyncratic | Fund-specific or illiquidity effects |

### SEBI Category Constraints

| Category | Max Allocation | Example Funds |
|----------|---------------|---------------|
| Large Cap | 40% | HDFC Top 100, SBI Bluechip |
| Mid Cap | 30% | Kotak Emerging Equity |
| Small Cap | 25% | Franklin Small Cap |
| Flexi Cap | 35% | Parag Parikh Flexi Cap |
| Balanced Advantage | 30% | ICICI Balanced Advantage |
| Gilt | 30% | SBI Magnum Gilt |
| Liquid | 25% | Franklin India Liquid |
| Debt | 30% | Franklin Corporate Debt |

### Tax Rules Applied (LTCG Calculator)

| Type | Holding Period | Tax Rate |
|------|---------------|----------|
| Equity STCG | < 1 year | 15% |
| Equity LTCG | ≥ 1 year | 10% above ₹1,00,000 |
| Debt STCG | < 3 years | 30% (slab rate) |
| Debt LTCG | ≥ 3 years | 20% with indexation |

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.10+ |
| Data Source | [MFAPI](https://www.mfapi.in/) (free, no key needed) |
| PCA & Clustering | scikit-learn (PCA, KMeans, silhouette_score) |
| Bayesian Network | pgmpy (DiscreteBayesianNetwork, VariableElimination) |
| Optimization | scipy.optimize (SLSQP) |
| Dashboard | Streamlit + Plotly |
| Testing | pytest (31 tests) |

### Dependencies (requirements.txt)

```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
scipy>=1.7.0
cvxpy>=1.2.0
pgmpy>=0.4.3
matplotlib>=3.4.0
seaborn>=0.11.0
plotly>=5.0.0
streamlit>=1.20.0
requests>=2.26.0
```

---

## API Reference

### Optimizer

```python
from src.optimizer import optimize_portfolio

weights, result = optimize_portfolio(
    returns_df=returns_df,          # Daily returns DataFrame
    target_return=0.10,             # 10% annual target
    max_weight=0.30,                # Max 30% per fund
    expense_ratios={"118577": 0.18},  # Subtract expense ratios
    category_constraints={          # SEBI limits
        "Large Cap": {"indices": [0, 1], "max_alloc": 0.40}
    }
)
```

### Fund Metadata

```python
from src.fund_metadata import get_fund_metadata, classify_fund_category

meta = get_fund_metadata("118577")
# {'expense_ratio': 0.18, 'exit_load_pct': 0.007, 'aum_cr': 7800, ...}

category = classify_fund_category("HDFC Large Cap Fund Direct Growth")
# 'Large Cap'
```

### Explainability

```python
from src.explainability import explain_fund_loadings, explain_risk_profile

# Get risk explanation
dist = {"low": 0.3, "medium": 0.5, "high": 0.2}
result = explain_risk_profile(dist, "Moderate", "medium", "medium", 0.08)
print(result["explanation"])
# "Given your Moderate risk appetite with a medium-term horizon..."
```

### Bayesian Risk

```python
from src.bayesian_risk import build_risk_bayesian_network, infer_risk_score

model = build_risk_bayesian_network()
risk_dist = infer_risk_score(model, "moderate", "long", "medium")
# {'low': 0.25, 'medium': 0.50, 'high': 0.25}
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'src'` | Run from project root: `cd mf-portfolio-optimizer && python main.py` |
| `requests.exceptions.ConnectionError` | Check internet connection: `ping api.mfapi.in` |
| Slow first run (~10 min) | That's normal — fetching NAV data for 40 funds. Second run skips this (< 30 sec). |
| `pgmpy` install fails | Try: `pip install pgmpy --only-binary :all:` |
| Plotly deprecation warnings | Harmless. Plotly updated their API; our charts still work. |

---

## What Makes This Project Unique

| Gap in Existing Work | How This Project Fills It |
|---------------------|--------------------------|
| All optimizers target stocks, not mutual funds | This optimizes at the fund level with fund-specific constraints |
| PCA and Bayesian models exist in separate projects | This combines both in a single unified pipeline |
| Nobody checks underlying holdings overlap | Jaccard similarity on actual stock holdings catches hidden redundancy |
| No India-specific optimizer exists | Uses MFAPI data, SEBI categories, Indian tax rules |
| Optimizers give weights without explanation | Full explainability engine explains every decision |

---

## References

| Resource | Link |
|----------|------|
| MFAPI (Data Source) | https://www.mfapi.in/ |
| AMFI (Fund Metadata) | https://www.amfiindia.com/ |
| scikit-learn (PCA, KMeans) | https://scikit-learn.org/ |
| pgmpy (Bayesian Networks) | https://pgmpy.org/ |
| Streamlit (Dashboard) | https://streamlit.io/ |
| Modern Portfolio Theory | https://en.wikipedia.org/wiki/Modern_portfolio_theory |
| SEBI Mutual Fund Categories | https://www.sebi.gov.in/ |

---

## Disclaimer

**This tool is for educational and research purposes only. It is NOT investment advice.**

- Past performance does not guarantee future results
- All investments carry risk, including loss of principal
- Consult a SEBI-registered financial advisor before making investment decisions
- MFAPI data may have delays or inaccuracies

---

## Learning Resources

This project covers the following CS / Finance topics:

| Topic | Where It's Used |
|-------|----------------|
| REST API data fetching | `data_collection.py` — MFAPI calls with retry logic |
| Matrix operations (NumPy) | Return matrix, covariance matrix computation |
| Eigenvalue decomposition | PCA on the covariance matrix |
| Unsupervised ML (K-Means) | Fund clustering with silhouette scoring |
| Probabilistic graphical models | Bayesian network with pgmpy |
| Mathematical optimization | SLSQP with equality/inequality constraints |
| Interactive dashboards | Streamlit + Plotly (10 tabs) |
| Financial math | Sharpe ratio, Markowitz efficient frontier, LTCG tax |
| Unit testing | pytest with 31 tests across all modules |

**Perfect for:** Finance students, ML engineers, data scientists, anyone learning portfolio theory.

---

**Last Updated:** April 25, 2026
**Version:** 2.0.0
**Author:** AI-Driven Mutual Fund Portfolio Optimizer Team
**Tests:** 31 passing
