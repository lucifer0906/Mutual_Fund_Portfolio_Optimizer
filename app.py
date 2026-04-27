"""
AI-Driven Mutual Fund Portfolio Optimizer — Streamlit Dashboard
Reads results from the pipeline (main.py) and displays interactive analytics.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json
import os
import warnings

warnings.filterwarnings("ignore")

from src.config import RISK_FREE_RATE, TRADING_DAYS_PER_YEAR
from src.optimizer import optimize_portfolio, generate_efficient_frontier, compute_portfolio_metrics
from src.bayesian_risk import (
    build_risk_bayesian_network, infer_risk_score,
    classify_market_volatility, get_risk_adjusted_target_return
)
from src.overlap_detection import compute_overlap_matrix
from src.fund_metadata import (
    get_fund_metadata, build_fund_metadata_df, classify_fund_category,
    get_expense_adjusted_returns, compute_exit_load_impact, SEBI_CATEGORIES
)
from src.explainability import (
    explain_fund_loadings, explain_fund_selection, explain_weight,
    explain_risk_profile, generate_portfolio_explanation, get_pc_label
)

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="MF Portfolio Optimizer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .main .block-container {
        padding-top: 1.5rem;
        max-width: 1200px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 20px;
        border-radius: 8px 8px 0 0;
        font-weight: 500;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 12px;
        padding: 20px;
        border: 1px solid rgba(255,255,255,0.08);
        text-align: center;
    }
    .metric-card h3 {
        color: #8892b0;
        font-size: 0.85rem;
        font-weight: 400;
        margin-bottom: 4px;
    }
    .metric-card h2 {
        color: #e6f1ff;
        font-size: 1.6rem;
        font-weight: 600;
        margin: 0;
    }
    .metric-card .delta-positive { color: #64ffda; }
    .metric-card .delta-negative { color: #ff6b6b; }
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a192f 0%, #112240 100%);
    }
    .hero-title {
        background: linear-gradient(120deg, #64ffda, #48b1bf, #6c63ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 0;
    }
    .hero-sub {
        color: #8892b0;
        font-size: 0.95rem;
        margin-top: 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# DATA LOADING (CACHED)
# ============================================================
DATA_DIR = "data"

def _check_pipeline_data():
    """Check if pipeline output files exist."""
    required = ["portfolio_allocation.csv", "returns.csv", "nav_data.csv",
                 "fund_loadings.csv", "cluster_assignments.csv", "fund_list.csv"]
    missing = [f for f in required if not os.path.exists(os.path.join(DATA_DIR, f))]
    return missing

@st.cache_data(ttl=3600)
def load_fund_list():
    return pd.read_csv(os.path.join(DATA_DIR, "fund_list.csv"))

@st.cache_data(ttl=3600)
def load_nav_data():
    df = pd.read_csv(os.path.join(DATA_DIR, "nav_data.csv"), parse_dates=["date"])
    df = df.set_index("date").sort_index()
    return df

@st.cache_data(ttl=3600)
def load_returns():
    df = pd.read_csv(os.path.join(DATA_DIR, "returns.csv"), index_col=0, parse_dates=True)
    df.columns = df.columns.astype(str)
    return df

@st.cache_data(ttl=3600)
def load_allocation():
    return pd.read_csv(os.path.join(DATA_DIR, "portfolio_allocation.csv"))

@st.cache_data(ttl=3600)
def load_cluster_assignments():
    df = pd.read_csv(os.path.join(DATA_DIR, "cluster_assignments.csv"), index_col=0)
    df.index = df.index.astype(str)
    return df

@st.cache_data(ttl=3600)
def load_fund_loadings():
    df = pd.read_csv(os.path.join(DATA_DIR, "fund_loadings.csv"), index_col=0)
    df.index = df.index.astype(str)
    return df

@st.cache_data(ttl=3600)
def load_holdings():
    path = os.path.join(DATA_DIR, "holdings_data.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}

@st.cache_data(ttl=3600)
def load_covariance():
    path = os.path.join(DATA_DIR, "covariance_matrix.csv")
    if os.path.exists(path):
        df = pd.read_csv(path, index_col=0)
        df.index = df.index.astype(str)
        df.columns = df.columns.astype(str)
        return df
    return None

def get_fund_name(code, fund_list_df):
    """Map scheme code to human-readable fund name."""
    code = int(code) if str(code).isdigit() else code
    match = fund_list_df[fund_list_df["schemeCode"] == code]
    if len(match) > 0:
        name = match.iloc[0]["schemeName"]
        # Shorten long names
        if len(name) > 40:
            name = name[:37] + "..."
        return name
    return str(code)

# ============================================================
# MAIN APP
# ============================================================
def main():
    # Check for pipeline data
    missing = _check_pipeline_data()
    if missing:
        st.error(f"Pipeline data not found. Missing files: {', '.join(missing)}")
        st.info("Run `python main.py` first to generate the pipeline output data.")
        return

    # Load all data
    fund_list = load_fund_list()
    nav_df = load_nav_data()
    returns_df = load_returns()
    allocation_df = load_allocation()
    clusters_df = load_cluster_assignments()
    loadings_df = load_fund_loadings()
    holdings = load_holdings()
    cov_df = load_covariance()

    # Map fund codes to names
    allocation_df["Fund Code"] = allocation_df["Fund Code"].astype(str)
    allocation_df["Fund Name"] = allocation_df["Fund Code"].apply(
        lambda c: get_fund_name(c, fund_list)
    )

    # ============================================================
    # SIDEBAR — Investor Profile
    # ============================================================
    with st.sidebar:
        st.markdown("### Investor Profile")

        risk_appetite = st.selectbox(
            "Risk Appetite",
            ["Conservative", "Moderate", "Aggressive"],
            index=1,
            help="Conservative = low risk, Aggressive = high return potential"
        )

        horizon = st.selectbox(
            "Investment Horizon",
            ["Short (< 1 year)", "Medium (1-5 years)", "Long (5+ years)"],
            index=1,
        )
        horizon_map = {"Short (< 1 year)": "short", "Medium (1-5 years)": "medium", "Long (5+ years)": "long"}
        horizon_key = horizon_map[horizon]

        investment = st.slider(
            "Investment Amount (INR)",
            min_value=10000, max_value=5000000, value=100000, step=10000,
            format="₹%d"
        )

        st.divider()
        st.markdown("### Re-Optimize")
        reoptimize = st.button("Optimize Portfolio", type="primary", width="stretch")
        st.caption("Re-runs optimization with your profile settings.")

        st.divider()
        st.markdown(
            "<p style='color: #8892b0; font-size: 0.75rem;'>"
            "Powered by PCA, Bayesian Networks & Mean-Variance Optimization</p>",
            unsafe_allow_html=True
        )

    # Handle re-optimization
    if reoptimize:
        with st.spinner("Running Bayesian risk inference and portfolio optimization..."):
            try:
                selected_codes = list(allocation_df["Fund Code"].values)
                returns_selected = returns_df[[c for c in selected_codes if c in returns_df.columns]]

                model = build_risk_bayesian_network()
                vol_class = classify_market_volatility(returns_selected)
                risk_dist = infer_risk_score(model, risk_appetite.lower(), horizon_key, vol_class)
                target_ret = get_risk_adjusted_target_return(risk_dist, returns_selected)

                # Build expense ratios dict for the optimizer
                exp_ratios = {str(c): get_fund_metadata(str(c))["expense_ratio"]
                              for c in returns_selected.columns}

                # Build SEBI category constraints
                cat_groups = {}
                for i, code in enumerate(returns_selected.columns):
                    name = get_fund_name(code, fund_list)
                    cat = classify_fund_category(name)
                    if cat not in cat_groups:
                        cat_groups[cat] = {"indices": [], "max_alloc": SEBI_CATEGORIES.get(cat, {}).get("max_allocation", 0.40)}
                    cat_groups[cat]["indices"].append(i)

                weights, _ = optimize_portfolio(
                    returns_selected, target_return=target_ret * 0.8,
                    expense_ratios=exp_ratios, category_constraints=cat_groups
                )

                new_alloc = pd.DataFrame({
                    "Fund Code": list(returns_selected.columns),
                    "Allocation (%)": (weights * 100)
                }).sort_values("Allocation (%)", ascending=False).reset_index(drop=True)
                new_alloc["Fund Name"] = new_alloc["Fund Code"].apply(
                    lambda c: get_fund_name(c, fund_list)
                )

                allocation_df = new_alloc
                st.session_state["custom_allocation"] = new_alloc
                st.session_state["risk_dist"] = risk_dist
                st.session_state["target_return"] = target_ret
                st.toast("Portfolio re-optimized!", icon="✅")
            except Exception as e:
                st.error(f"Optimization failed: {e}")

    if "custom_allocation" in st.session_state:
        allocation_df = st.session_state["custom_allocation"]

    # ============================================================
    # HEADER
    # ============================================================
    st.markdown('<p class="hero-title">AI-Driven Mutual Fund Portfolio Optimizer</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">PCA + Bayesian Risk + Mean-Variance Optimization for the Indian Market</p>', unsafe_allow_html=True)

    # ============================================================
    # KEY METRICS
    # ============================================================
    selected_codes = list(allocation_df["Fund Code"].values)
    returns_selected = returns_df[[c for c in selected_codes if c in returns_df.columns]]
    weights = allocation_df["Allocation (%)"].values / 100.0

    ann_returns = returns_selected.mean() * TRADING_DAYS_PER_YEAR
    ann_vol = returns_selected.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    port_return = np.dot(weights, ann_returns.values) if len(weights) == len(ann_returns) else ann_returns.mean()
    port_vol = np.sqrt(np.dot(weights.T, np.dot(returns_selected.cov().values * TRADING_DAYS_PER_YEAR, weights))) if len(weights) == len(ann_returns) else ann_vol.mean()
    port_sharpe = (port_return - RISK_FREE_RATE) / (port_vol + 1e-10)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card"><h3>Expected Return</h3>
        <h2 class="delta-positive">{port_return*100:.2f}%</h2></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card"><h3>Portfolio Volatility</h3>
        <h2>{port_vol*100:.2f}%</h2></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card"><h3>Sharpe Ratio</h3>
        <h2 class="{'delta-positive' if port_sharpe > 1 else 'delta-negative'}">{port_sharpe:.2f}</h2></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="metric-card"><h3>Funds Selected</h3>
        <h2>{len(selected_codes)}</h2></div>""", unsafe_allow_html=True)

    st.markdown("")

    # ============================================================
    # TABS
    # ============================================================
    tabs = st.tabs([
        "Portfolio", "NAV Trends", "PCA Analysis",
        "Clusters", "Overlap", "Risk-Return",
        "Bayesian Risk", "Efficient Frontier",
        "Fund Details", "Explainability"
    ])

    # ------ TAB 1: Portfolio Overview ------
    with tabs[0]:
        st.subheader("Optimized Portfolio Allocation")
        col1, col2 = st.columns([1, 1])

        with col1:
            fig_pie = px.pie(
                allocation_df, names="Fund Name", values="Allocation (%)",
                color_discrete_sequence=px.colors.qualitative.Set2,
                hole=0.45
            )
            fig_pie.update_layout(
                margin=dict(t=20, b=20, l=20, r=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter"),
                legend=dict(font=dict(size=11))
            )
            fig_pie.update_traces(textinfo="percent+label", textfont_size=11)
            st.plotly_chart(fig_pie, width="stretch")

        with col2:
            display_alloc = allocation_df[["Fund Name", "Fund Code", "Allocation (%)"]].copy()
            display_alloc["Invest (INR)"] = (display_alloc["Allocation (%)"] / 100 * investment).round(0).astype(int)
            display_alloc["Allocation (%)"] = display_alloc["Allocation (%)"].round(2)
            st.dataframe(display_alloc, width="stretch", hide_index=True)

    # ------ TAB 2: NAV Trends ------
    with tabs[1]:
        st.subheader("Historical NAV Trends")
        nav_cols = [c for c in selected_codes if c in nav_df.columns]
        if nav_cols:
            plot_df = nav_df[nav_cols].dropna(how="all")
            # Rename columns to fund names
            rename_map = {c: get_fund_name(c, fund_list) for c in nav_cols}
            plot_df = plot_df.rename(columns=rename_map)

            fig_nav = px.line(plot_df, title="NAV History — Selected Funds")
            fig_nav.update_layout(
                xaxis_title="Date", yaxis_title="NAV (INR)",
                hovermode="x unified",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02)
            )
            st.plotly_chart(fig_nav, width="stretch")
        else:
            st.info("No NAV data for selected funds.")

    # ------ TAB 3: PCA Analysis ------
    with tabs[2]:
        st.subheader("Principal Component Analysis")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Scree Plot — Variance Explained**")
            pca_img = os.path.join(DATA_DIR, "pca_variance.png")
            if os.path.exists(pca_img):
                st.image(pca_img)
            else:
                st.info("PCA scree plot not found.")

        with col2:
            st.markdown("**Fund Loadings (first 5 PCs)**")
            display_loadings = loadings_df.copy()
            display_loadings.index = display_loadings.index.map(
                lambda c: get_fund_name(c, fund_list)
            )
            st.dataframe(display_loadings.round(4), width="stretch")

        st.markdown("---")
        st.markdown("**PCA Interpretation**")
        st.markdown("""
        - **PC1** captures the dominant market risk factor (systematic risk)
        - **PC2** typically represents sector rotation or style tilt (growth vs value)
        - **PC3-5** capture idiosyncratic patterns specific to fund subcategories
        - Funds with similar loadings behave similarly — this drives cluster formation
        """)

    # ------ TAB 4: Fund Clusters ------
    with tabs[3]:
        st.subheader("Fund Clustering (K-Means on PCA Loadings)")
        col1, col2 = st.columns([1.2, 0.8])

        with col1:
            cluster_img = os.path.join(DATA_DIR, "fund_clusters.png")
            if os.path.exists(cluster_img):
                st.image(cluster_img)
            else:
                # Plot interactively
                if "PC1" in clusters_df.columns and "PC2" in clusters_df.columns:
                    plot_cl = clusters_df.copy()
                    plot_cl["Fund"] = plot_cl.index.map(lambda c: get_fund_name(c, fund_list))
                    plot_cl["Cluster"] = plot_cl["cluster"].astype(str)
                    plot_cl["_size"] = np.clip(np.abs(plot_cl["sharpe"]), 0.3, None)
                    fig_cl = px.scatter(plot_cl, x="PC1", y="PC2", color="Cluster",
                                       hover_name="Fund", size="_size",
                                       hover_data={"sharpe": True, "_size": False},
                                       title="Fund Clusters in PCA Space")
                    st.plotly_chart(fig_cl, width="stretch")

        with col2:
            st.markdown("**Cluster Summary**")
            n_clusters = clusters_df["cluster"].nunique()
            for cid in sorted(clusters_df["cluster"].unique()):
                members = clusters_df[clusters_df["cluster"] == cid]
                names = [get_fund_name(c, fund_list) for c in members.index[:3]]
                avg_sharpe = members["sharpe"].mean()
                st.markdown(f"**Cluster {cid}** ({len(members)} funds, avg Sharpe: {avg_sharpe:.2f})")
                for n in names:
                    st.markdown(f"  - {n}")

    # ------ TAB 5: Overlap Detection ------
    with tabs[4]:
        st.subheader("Portfolio Overlap Analysis (Jaccard Similarity)")
        if holdings:
            fund_codes_with_holdings = [c for c in selected_codes if c in holdings]
            if len(fund_codes_with_holdings) >= 2:
                filtered_holdings = {c: holdings[c] for c in fund_codes_with_holdings}
                overlap_matrix = compute_overlap_matrix(filtered_holdings)
                labels = [get_fund_name(c, fund_list) for c in fund_codes_with_holdings]
                fig_ov = go.Figure(data=go.Heatmap(
                    z=overlap_matrix.values,
                    x=labels, y=labels,
                    colorscale="RdYlGn_r",
                    zmin=0, zmax=1,
                    text=np.round(overlap_matrix.values, 2),
                    texttemplate="%{text}",
                    hovertemplate="Overlap: %{z:.2f}<extra></extra>"
                ))
                fig_ov.update_layout(
                    title="Jaccard Overlap Between Fund Holdings",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="Inter"),
                    height=450
                )
                st.plotly_chart(fig_ov, width="stretch")
                st.caption("Lower overlap = better diversification. Values > 0.4 indicate significant overlap.")
            else:
                st.info("Not enough selected funds have holdings data for overlap analysis.")
        else:
            st.info("Holdings data not available. Run pipeline with real holdings data.")

    # ------ TAB 6: Risk-Return Scatter ------
    with tabs[5]:
        st.subheader("Risk vs Return — All Pipeline Funds")
        ann_ret_all = returns_df.mean() * TRADING_DAYS_PER_YEAR
        ann_vol_all = returns_df.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        sharpe_all = (ann_ret_all - RISK_FREE_RATE) / (ann_vol_all + 1e-10)

        rr_df = pd.DataFrame({
            "Fund": [get_fund_name(c, fund_list) for c in returns_df.columns],
            "Code": list(returns_df.columns),
            "Annual Return (%)": (ann_ret_all.values * 100).round(2),
            "Annual Volatility (%)": (ann_vol_all.values * 100).round(2),
            "Sharpe Ratio": sharpe_all.values.round(2),
            "Selected": [c in selected_codes for c in returns_df.columns],
            "_size": np.clip(np.abs(sharpe_all.values), 0.3, None).round(2)
        })

        fig_rr = px.scatter(
            rr_df, x="Annual Volatility (%)", y="Annual Return (%)",
            color="Selected", hover_name="Fund", size="_size",
            hover_data={"Sharpe Ratio": True, "_size": False},
            color_discrete_map={True: "#64ffda", False: "#8892b0"},
            title="Risk-Return Map (annualized)",
            size_max=18
        )
        fig_rr.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)")
        )
        st.plotly_chart(fig_rr, width="stretch")

    # ------ TAB 7: Bayesian Risk ------
    with tabs[6]:
        st.subheader("Bayesian Risk Profiling")
        try:
            model = build_risk_bayesian_network()
            returns_selected = returns_df[[c for c in selected_codes if c in returns_df.columns]]
            vol_class = classify_market_volatility(returns_selected)

            risk_dist = st.session_state.get(
                "risk_dist",
                infer_risk_score(model, risk_appetite.lower(), horizon_key, vol_class)
            )

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Your Risk Profile Inputs**")
                st.markdown(f"- Risk Appetite: **{risk_appetite}**")
                st.markdown(f"- Investment Horizon: **{horizon}**")
                st.markdown(f"- Market Volatility: **{vol_class}**")

                st.markdown("**Risk Score Distribution**")
                dist_df = pd.DataFrame({
                    "Risk Level": list(risk_dist.keys()),
                    "Probability": list(risk_dist.values())
                })
                fig_bar = px.bar(
                    dist_df, x="Risk Level", y="Probability",
                    color="Risk Level",
                    color_discrete_map={"low": "#64ffda", "medium": "#ffd93d", "high": "#ff6b6b"},
                    title="Posterior Risk Distribution"
                )
                fig_bar.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    showlegend=False,
                    font=dict(family="Inter")
                )
                st.plotly_chart(fig_bar, width="stretch")

            with col2:
                st.markdown("**How Bayesian Inference Works**")
                st.markdown("""
                The system uses a **Bayesian Network** with three parent nodes:
                1. **Risk Appetite** — your tolerance for volatility
                2. **Investment Horizon** — how long you plan to hold
                3. **Market Volatility** — current market conditions (auto-detected)

                These feed into a **Risk Score** child node via conditional probability
                tables (CPDs). The posterior distribution tells the optimizer what
                target return to aim for.
                """)

                target_ret = st.session_state.get(
                    "target_return",
                    get_risk_adjusted_target_return(risk_dist, returns_selected)
                )
                st.metric("Target Annual Return", f"{target_ret*100:.2f}%")

        except Exception as e:
            st.error(f"Bayesian risk inference failed: {e}")

    # ------ TAB 8: Efficient Frontier ------
    with tabs[7]:
        st.subheader("Efficient Frontier")
        returns_selected = returns_df[[c for c in selected_codes if c in returns_df.columns]]

        if len(returns_selected.columns) >= 2:
            with st.spinner("Computing efficient frontier..."):
                try:
                    frontier_df = generate_efficient_frontier(returns_selected, n_points=30)

                    fig_ef = go.Figure()
                    fig_ef.add_trace(go.Scatter(
                        x=frontier_df["volatility"] * 100,
                        y=frontier_df["target_return"] * 100,
                        mode="lines+markers",
                        name="Efficient Frontier",
                        line=dict(color="#64ffda", width=2),
                        marker=dict(size=4)
                    ))

                    # Mark current portfolio
                    fig_ef.add_trace(go.Scatter(
                        x=[port_vol * 100], y=[port_return * 100],
                        mode="markers+text",
                        name="Your Portfolio",
                        marker=dict(size=14, color="#ff6b6b", symbol="star"),
                        text=["Current"], textposition="top center"
                    ))

                    # Max Sharpe point
                    best_idx = frontier_df["sharpe"].idxmax()
                    best = frontier_df.loc[best_idx]
                    fig_ef.add_trace(go.Scatter(
                        x=[best["volatility"] * 100], y=[best["target_return"] * 100],
                        mode="markers+text",
                        name="Max Sharpe",
                        marker=dict(size=14, color="#ffd93d", symbol="diamond"),
                        text=["Max Sharpe"], textposition="bottom center"
                    ))

                    fig_ef.update_layout(
                        xaxis_title="Volatility (%)",
                        yaxis_title="Expected Return (%)",
                        title="Mean-Variance Efficient Frontier",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(family="Inter"),
                        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                        height=500
                    )
                    st.plotly_chart(fig_ef, width="stretch")

                    st.caption(f"Max Sharpe portfolio: Return={best['target_return']*100:.2f}%, "
                               f"Vol={best['volatility']*100:.2f}%, Sharpe={best['sharpe']:.2f}")

                except Exception as e:
                    st.error(f"Could not compute efficient frontier: {e}")
        else:
            st.info("Need at least 2 funds to compute efficient frontier.")

    # ------ TAB 9: Fund Details ------
    with tabs[8]:
        st.subheader("Fund Details & Metadata")

        # Build metadata table for selected funds
        meta_rows = []
        for code in selected_codes:
            meta = get_fund_metadata(code)
            name = get_fund_name(code, fund_list)
            category = classify_fund_category(name)
            alloc_row = allocation_df[allocation_df["Fund Code"] == code]
            alloc_pct = float(alloc_row["Allocation (%)"].values[0]) if len(alloc_row) > 0 else 0

            meta_rows.append({
                "Fund Name": name,
                "Code": code,
                "SEBI Category": category,
                "Expense Ratio (%)": meta["expense_ratio"],
                "Exit Load (%)": meta["exit_load_pct"],
                "Exit Load Period (days)": meta["exit_load_days"],
                "AUM (Cr)": meta["aum_cr"],
                "Fund Age (yrs)": meta["fund_age_years"],
                "Allocation (%)": round(alloc_pct, 2),
            })

        meta_df = pd.DataFrame(meta_rows)
        st.dataframe(meta_df, width="stretch", hide_index=True)

        # SEBI Category allocation chart
        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Allocation by SEBI Category**")
            cat_alloc = meta_df.groupby("SEBI Category")["Allocation (%)"].sum().reset_index()
            cat_alloc = cat_alloc.sort_values("Allocation (%)", ascending=False)
            fig_cat = px.bar(
                cat_alloc, x="SEBI Category", y="Allocation (%)",
                color="SEBI Category",
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            fig_cat.update_layout(
                showlegend=False,
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter"),
                yaxis_title="Portfolio Weight (%)"
            )
            st.plotly_chart(fig_cat, width="stretch")

        with col2:
            st.markdown("**Exit Load Impact**")
            horizon_days_map = {"short": 90, "medium": 365 * 3, "long": 365 * 7}
            hold_days = horizon_days_map.get(horizon_key, 365)
            total_exit, per_fund = compute_exit_load_impact(
                weights, selected_codes, hold_days
            )

            if total_exit > 0:
                st.warning(f"Estimated exit load cost: **{total_exit*100:.2f}%** of portfolio "
                           f"if redeemed within {hold_days} days.")
                exit_df = pd.DataFrame([
                    {"Fund": get_fund_name(c, fund_list), "Exit Load (%)": v}
                    for c, v in per_fund.items() if v > 0
                ])
                if not exit_df.empty:
                    st.dataframe(exit_df, hide_index=True)
            else:
                st.success(f"No exit loads apply for a {hold_days}-day holding period.")

            st.markdown("**Expense Ratio Impact (Annual)**")
            weighted_expense = sum(
                meta_df["Expense Ratio (%)"].values * meta_df["Allocation (%)"].values / 100
            )
            st.metric("Weighted Portfolio Expense Ratio", f"{weighted_expense:.2f}%")
            st.caption("This is automatically deducted from NAV. Lower is better.")

        # LTCG Tax Impact
        st.markdown("---")
        st.markdown("### Capital Gains Tax Impact (LTCG)")
        st.caption("Based on Indian tax rules: Equity = 10% above Rs 1L; Debt = 20% with indexation")

        col_tax1, col_tax2 = st.columns(2)
        with col_tax1:
            holding_years = {"short": 0.5, "medium": 3, "long": 7}.get(horizon_key, 3)
            pre_tax_return = port_return * 100
            gain_amount = investment * (port_return * holding_years)
            ltcg_exempt = 100000  # Rs 1 lakh exemption for equity

            # Separate equity and debt allocation
            equity_cats = {"Large Cap", "Mid Cap", "Small Cap", "Large & Mid Cap", "Flexi Cap", "Balanced Advantage"}
            equity_pct = sum(
                r["Allocation (%)"] for r in meta_rows if r["SEBI Category"] in equity_cats
            ) / 100
            debt_pct = 1 - equity_pct

            equity_gain = gain_amount * equity_pct
            debt_gain = gain_amount * debt_pct

            # Equity LTCG: 10% above Rs 1L (if held > 1 year)
            if holding_years >= 1:
                taxable_equity = max(0, equity_gain - ltcg_exempt)
                equity_tax = taxable_equity * 0.10
            else:
                equity_tax = equity_gain * 0.15  # STCG 15%

            # Debt LTCG: 20% with indexation (held > 3 years) or slab rate
            if holding_years >= 3:
                # Approximate indexation benefit of 5% per year
                indexed_cost = (investment * debt_pct) * (1.05 ** holding_years)
                taxable_debt = max(0, debt_gain + (investment * debt_pct) - indexed_cost)
                debt_tax = taxable_debt * 0.20
            else:
                debt_tax = debt_gain * 0.30  # Assume 30% slab

            total_tax = equity_tax + debt_tax
            after_tax_gain = gain_amount - total_tax
            after_tax_return = (after_tax_gain / investment / holding_years) * 100 if holding_years > 0 else 0

            tax_data = pd.DataFrame([
                {"Component": "Equity Gains", "Amount (Rs)": f"{equity_gain:,.0f}", "Tax (Rs)": f"{equity_tax:,.0f}"},
                {"Component": "Debt Gains", "Amount (Rs)": f"{debt_gain:,.0f}", "Tax (Rs)": f"{debt_tax:,.0f}"},
                {"Component": "Total", "Amount (Rs)": f"{gain_amount:,.0f}", "Tax (Rs)": f"{total_tax:,.0f}"},
            ])
            st.dataframe(tax_data, hide_index=True)

        with col_tax2:
            st.metric("Pre-Tax Annual Return", f"{pre_tax_return:.2f}%")
            st.metric("After-Tax Annual Return", f"{after_tax_return:.2f}%",
                       delta=f"{after_tax_return - pre_tax_return:.2f}%")
            st.metric("Est. Tax on Gains", f"Rs {total_tax:,.0f}")
            st.caption(f"Based on {holding_years:.0f}-year holding, Rs {investment:,} invested. "
                       f"Equity: {equity_pct*100:.0f}%, Debt: {debt_pct*100:.0f}%")

    # ------ TAB 10: Explainability ------
    with tabs[9]:
        st.subheader("AI Decision Explainability")
        st.markdown("Understand **why** the AI made each decision in your portfolio.")

        # Risk Profile Explanation
        st.markdown("### Bayesian Risk Decision")
        try:
            returns_selected = returns_df[[c for c in selected_codes if c in returns_df.columns]]
            model = build_risk_bayesian_network()
            vol_class = classify_market_volatility(returns_selected)
            risk_dist = st.session_state.get(
                "risk_dist",
                infer_risk_score(model, risk_appetite.lower(), horizon_key, vol_class)
            )
            target_ret = st.session_state.get(
                "target_return",
                get_risk_adjusted_target_return(risk_dist, returns_selected)
            )
            risk_exp = explain_risk_profile(risk_dist, risk_appetite, horizon, vol_class, target_ret)
            st.info(risk_exp["explanation"])
        except Exception:
            st.info("Risk explanation unavailable.")

        # Per-fund explanations
        st.markdown("### Fund-by-Fund Explanation")
        for _, row in allocation_df.iterrows():
            code = str(row["Fund Code"])
            name = row.get("Fund Name", code)
            weight_pct = row["Allocation (%)"]
            meta = get_fund_metadata(code)

            with st.expander(f"{name} ({weight_pct:.1f}%)", expanded=False):
                col1, col2 = st.columns(2)

                with col1:
                    # Selection explanation
                    sel_exp = explain_fund_selection(code, clusters_df, returns_df, name)
                    st.markdown("**Why selected?**")
                    st.markdown(sel_exp["explanation"])

                    # Weight explanation
                    wt_exp = explain_weight(code, weight_pct / 100, {}, returns_df, name, meta["expense_ratio"])
                    st.markdown("**Why this weight?**")
                    st.markdown(wt_exp["explanation"])

                with col2:
                    # PCA explanation
                    load_exp = explain_fund_loadings(code, loadings_df, name)
                    st.markdown("**Dominant Risk Factor**")
                    st.markdown(load_exp["explanation"])

                    # Fund metadata
                    st.markdown("**Fund Info**")
                    category = classify_fund_category(name)
                    st.markdown(f"- Category: **{category}**")
                    st.markdown(f"- Expense Ratio: **{meta['expense_ratio']}%**")
                    st.markdown(f"- AUM: **{meta['aum_cr']:,} Cr**")

        # PCA Factor Legend
        st.markdown("### PCA Risk Factor Legend")
        legend_data = []
        for i in range(5):
            label, desc = get_pc_label(i)
            legend_data.append({"Component": f"PC{i+1}", "Risk Factor": label, "Description": desc})
        st.dataframe(pd.DataFrame(legend_data), hide_index=True, width="stretch")


if __name__ == "__main__":
    main()