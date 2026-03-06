"""
March ML Mania 2026 — Betting & Analysis Dashboard
Run with:  streamlit run app.py
"""
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="March ML Mania 2026",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Colour palette ────────────────────────────────────────────────────────────
C_PRIMARY  = "#FF6B35"
C_STRONG   = "#2ECC71"
C_MEDIUM   = "#F39C12"
C_LEAN     = "#3498DB"
C_SKIP     = "#95A5A6"
TIER_COLORS = {"STRONG": C_STRONG, "MEDIUM": C_MEDIUM, "LEAN": C_LEAN, "SKIP": C_SKIP}

# ── Data loading ──────────────────────────────────────────────────────────────

@st.cache_data
def load_betting(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

@st.cache_data
def load_cv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

@st.cache_data
def load_importance(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def find_latest(pattern: str) -> str | None:
    sub = Path("submissions")
    files = sorted(sub.glob(pattern), reverse=True)
    latest_fixed = sub / f"latest_{pattern.replace('*_', '')}"
    if latest_fixed.exists():
        return str(latest_fixed)
    return str(files[0]) if files else None


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.image(
    "https://upload.wikimedia.org/wikipedia/commons/thumb/2/28/March_Madness_logo.svg/320px-March_Madness_logo.svg.png",
    use_column_width=True,
)
st.sidebar.title("March ML Mania 2026")
st.sidebar.markdown("---")

bet_path = find_latest("betting_report*.csv")
cv_path  = find_latest("cv_results*.csv")
imp_path = find_latest("feature_importance*.csv")

uploaded_bet = st.sidebar.file_uploader("Upload betting report CSV", type="csv")
uploaded_cv  = st.sidebar.file_uploader("Upload CV results CSV",     type="csv")
uploaded_imp = st.sidebar.file_uploader("Upload importance CSV",     type="csv")

if uploaded_bet:
    bet_df = pd.read_csv(uploaded_bet)
elif bet_path:
    bet_df = load_betting(bet_path)
else:
    st.warning("No betting report found. Run `python run.py` first.")
    st.stop()

if uploaded_cv and Path(uploaded_cv.name).exists() if uploaded_cv else False:
    cv_df = pd.read_csv(uploaded_cv)
elif cv_path:
    cv_df = load_cv(cv_path)
else:
    cv_df = None

if uploaded_imp:
    imp_df = pd.read_csv(uploaded_imp)
elif imp_path:
    imp_df = load_importance(imp_path)
else:
    imp_df = None

# ── Sidebar filters ───────────────────────────────────────────────────────────
st.sidebar.markdown("### Filters")
seasons = sorted(bet_df["Season"].unique(), reverse=True)
sel_seasons = st.sidebar.multiselect("Seasons", seasons, default=seasons)

tiers = ["STRONG", "MEDIUM", "LEAN", "SKIP"]
sel_tiers = st.sidebar.multiselect("Certainty tier", tiers,
                                    default=["STRONG", "MEDIUM", "LEAN"])

min_prob = st.sidebar.slider("Min P(TeamA wins)", 0.0, 1.0, 0.0)
max_prob = st.sidebar.slider("Max P(TeamA wins)", 0.0, 1.0, 1.0)

# Team search
all_teams = sorted(set(
    bet_df.get("TeamA_Name", pd.Series(dtype=str)).dropna().tolist() +
    bet_df.get("TeamB_Name", pd.Series(dtype=str)).dropna().tolist()
))
team_search = st.sidebar.selectbox("Focus on team", ["All"] + all_teams)

# Apply filters
filtered = bet_df[
    bet_df["Season"].isin(sel_seasons) &
    bet_df["Certainty_Tier"].isin(sel_tiers) &
    (bet_df["P_TeamA"] >= min_prob) &
    (bet_df["P_TeamA"] <= max_prob)
].copy()

if team_search != "All":
    name_a = bet_df.get("TeamA_Name", pd.Series(dtype=str))
    name_b = bet_df.get("TeamB_Name", pd.Series(dtype=str))
    mask = (
        (filtered.get("TeamA_Name", pd.Series([""] * len(filtered))) == team_search) |
        (filtered.get("TeamB_Name", pd.Series([""] * len(filtered))) == team_search)
    )
    filtered = filtered[mask]


# ── Main tabs ─────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏀 Overview",
    "📊 Matchup Explorer",
    "💰 Betting Opportunities",
    "📈 Model Performance",
    "🔍 Feature Importance",
])


# ═══════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════
with tab1:
    st.title("🏀 March ML Mania 2026 — Dashboard")

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total matchups",    f"{len(filtered):,}")
    c2.metric("STRONG certainty",  f"{(filtered['Certainty_Tier'] == 'STRONG').sum():,}")
    c3.metric("MEDIUM certainty",  f"{(filtered['Certainty_Tier'] == 'MEDIUM').sum():,}")
    c4.metric("Avg certainty",     f"{filtered['Certainty'].mean():.3f}")
    c5.metric("Avg |P - 0.5|",     f"{(filtered['P_TeamA'] - 0.5).abs().mean():.3f}")

    if "Model_Edge" in filtered.columns:
        c_edge = st.columns(3)
        pos_edge = filtered[filtered["Model_Edge"] > 0]
        c_edge[0].metric("Bettable matchups (edge > 0)", f"{len(pos_edge):,}")
        c_edge[1].metric("Avg edge (bettable)",
                         f"{pos_edge['Model_Edge'].mean():.3f}" if len(pos_edge) else "N/A")
        c_edge[2].metric("Avg Kelly fraction",
                         f"{pos_edge['Kelly_Fraction'].mean():.3f}" if len(pos_edge) else "N/A")

    st.markdown("---")

    col_l, col_r = st.columns(2)

    with col_l:
        # Certainty tier pie
        tier_counts = filtered["Certainty_Tier"].value_counts().reset_index()
        tier_counts.columns = ["Tier", "Count"]
        fig = px.pie(tier_counts, names="Tier", values="Count",
                     color="Tier",
                     color_discrete_map=TIER_COLORS,
                     title="Certainty Tier Distribution",
                     hole=0.45)
        fig.update_layout(margin=dict(t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        # P_TeamA distribution
        fig = px.histogram(filtered, x="P_TeamA", nbins=50,
                           color_discrete_sequence=[C_PRIMARY],
                           title="Predicted Win Probability Distribution",
                           labels={"P_TeamA": "P(TeamA wins)"})
        fig.add_vline(x=0.5, line_dash="dash", line_color="white", opacity=0.5)
        fig.update_layout(margin=dict(t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)

    # Certainty scatter
    fig = px.scatter(
        filtered.head(2000),
        x="P_TeamA", y="Certainty",
        color="Certainty_Tier",
        color_discrete_map=TIER_COLORS,
        hover_data=[c for c in ["TeamA_Name", "TeamB_Name", "Season"] if c in filtered.columns],
        title="Win Probability vs Certainty Score",
        labels={"P_TeamA": "P(TeamA wins)", "Certainty": "Certainty Score"},
        opacity=0.7,
    )
    fig.add_hline(y=0.6, line_dash="dot", line_color=C_MEDIUM,
                  annotation_text="MEDIUM threshold")
    fig.add_hline(y=0.8, line_dash="dot", line_color=C_STRONG,
                  annotation_text="STRONG threshold")
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    # Model agreement (if individual model cols available)
    model_cols = [c for c in filtered.columns if c.startswith("P_") and
                  c not in ("P_TeamA", "P_TeamB")]
    if len(model_cols) >= 2 and "Model_Std" in filtered.columns:
        st.markdown("### Model Agreement")
        fig = px.histogram(filtered, x="Model_Std", nbins=40,
                           color_discrete_sequence=[C_LEAN],
                           title="Ensemble Standard Deviation (lower = more agreement)",
                           labels={"Model_Std": "Std across models"})
        fig.update_layout(height=300, margin=dict(t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════
# TAB 2 — MATCHUP EXPLORER
# ═══════════════════════════════════════════════════════════════════════
with tab2:
    st.header("Matchup Explorer")

    # Seed heatmap if seed data available
    if "A_SeedNum" in filtered.columns and "B_SeedNum" in filtered.columns:
        st.subheader("Historical Seed Matchup Win Rates")
        seed_pivot = (
            filtered.groupby(["A_SeedNum", "B_SeedNum"])["P_TeamA"]
            .mean()
            .reset_index()
            .pivot(index="A_SeedNum", columns="B_SeedNum", values="P_TeamA")
        )
        fig = px.imshow(
            seed_pivot,
            color_continuous_scale="RdBu",
            color_continuous_midpoint=0.5,
            title="Average P(TeamA wins) by Seed Matchup",
            labels={"x": "TeamB Seed", "y": "TeamA Seed", "color": "P(TeamA wins)"},
            aspect="auto",
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Top Matchups Table")

    display_cols = [c for c in [
        "Season", "TeamA_Name", "TeamB_Name",
        "P_TeamA", "P_TeamB", "Certainty", "Certainty_Tier",
        "A_SeedNum", "B_SeedNum", "Model_Std",
        "Model_Edge", "Kelly_Fraction",
    ] if c in filtered.columns]

    sort_col = st.selectbox("Sort by", ["Certainty", "P_TeamA", "Model_Edge"]
                            if "Model_Edge" in filtered.columns else ["Certainty", "P_TeamA"])
    top_n_disp = st.slider("Show top N", 10, 500, 100)

    sorted_df = (
        filtered[display_cols]
        .sort_values(sort_col, ascending=False)
        .head(top_n_disp)
        .reset_index(drop=True)
    )

    def colour_tier(val):
        c = TIER_COLORS.get(val, "#FFFFFF")
        return f"background-color: {c}22; color: {c}; font-weight: bold"

    styled = sorted_df.style.map(colour_tier, subset=["Certainty_Tier"]) \
        if "Certainty_Tier" in sorted_df.columns else sorted_df.style
    if "P_TeamA" in sorted_df.columns:
        styled = styled.background_gradient(subset=["P_TeamA", "Certainty"],
                                            cmap="RdYlGn")
    st.dataframe(styled, use_container_width=True, height=500)

    # Team-level summary
    if "TeamA_Name" in filtered.columns:
        st.markdown("---")
        st.subheader("Team Win Probability Summary")
        team_a = filtered[["Season", "TeamA_Name", "P_TeamA"]].rename(
            columns={"TeamA_Name": "Team", "P_TeamA": "P_Win"})
        team_b = filtered[["Season", "TeamB_Name", "P_TeamB"]].rename(
            columns={"TeamB_Name": "Team", "P_TeamB": "P_Win"})
        team_summary = pd.concat([team_a, team_b]).groupby(["Season", "Team"])["P_Win"].agg(
            ["mean", "count"]).reset_index().rename(
            columns={"mean": "Avg P(Win)", "count": "Matchups"})
        team_summary = team_summary.sort_values("Avg P(Win)", ascending=False)

        fig = px.bar(
            team_summary.head(30),
            x="Team", y="Avg P(Win)",
            color="Avg P(Win)",
            color_continuous_scale="RdYlGn",
            color_continuous_midpoint=0.5,
            title="Top 30 Teams by Average Predicted Win Probability",
        )
        fig.add_hline(y=0.5, line_dash="dash", line_color="white", opacity=0.4)
        fig.update_layout(height=450, xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════
# TAB 3 — BETTING OPPORTUNITIES
# ═══════════════════════════════════════════════════════════════════════
with tab3:
    st.header("💰 Betting Opportunities")

    has_odds = "Model_Edge" in filtered.columns and "Kelly_Fraction" in filtered.columns

    if not has_odds:
        st.info(
            "No market odds loaded. Re-run with `--odds market_odds.csv` to unlock "
            "Kelly criterion sizing and edge analysis."
        )
        st.markdown("### Certainty-based Bet Candidates (no market odds)")
        strong_bets = filtered[filtered["Certainty_Tier"].isin(["STRONG", "MEDIUM"])]
        st.metric("Candidates (STRONG + MEDIUM)", len(strong_bets))

        display = [c for c in ["Season", "TeamA_Name", "TeamB_Name",
                               "P_TeamA", "Certainty", "Certainty_Tier",
                               "A_SeedNum", "B_SeedNum"] if c in strong_bets.columns]
        st.dataframe(strong_bets[display].reset_index(drop=True),
                     use_container_width=True, height=500)

    else:
        bettable = filtered[filtered["Kelly_Fraction"] > 0].copy()
        c1, c2, c3 = st.columns(3)
        c1.metric("Bettable matchups", len(bettable))
        c2.metric("Avg edge", f"{bettable['Model_Edge'].mean():.3f}")
        c3.metric("Avg Kelly %", f"{bettable['Kelly_Fraction'].mean()*100:.1f}%")

        # Edge distribution
        fig = px.histogram(filtered, x="Model_Edge", nbins=60,
                           color_discrete_sequence=[C_PRIMARY],
                           title="Model Edge Distribution (Model prob - Market implied prob)",
                           labels={"Model_Edge": "Edge"})
        fig.add_vline(x=0, line_dash="dash", line_color="white")
        st.plotly_chart(fig, use_container_width=True)

        # Kelly distribution
        fig2 = px.histogram(bettable, x="Kelly_Fraction", nbins=40,
                            color_discrete_sequence=[C_STRONG],
                            title="Kelly Fraction Distribution (fraction of bankroll)",
                            labels={"Kelly_Fraction": "Kelly Fraction"})
        st.plotly_chart(fig2, use_container_width=True)

        # Top bets table
        st.subheader("Top Bets by Kelly Fraction")
        top_bet_cols = [c for c in [
            "Season", "TeamA_Name", "TeamB_Name", "P_TeamA",
            "Market_ImpliedProb_A", "Model_Edge",
            "Kelly_Fraction", "Certainty_Tier",
        ] if c in bettable.columns]
        st.dataframe(
            bettable[top_bet_cols]
            .sort_values("Kelly_Fraction", ascending=False)
            .head(50)
            .reset_index(drop=True)
            .style.background_gradient(subset=["Kelly_Fraction", "Model_Edge"],
                                       cmap="Greens"),
            use_container_width=True, height=500,
        )

        # Edge vs Kelly scatter
        fig3 = px.scatter(
            bettable,
            x="Model_Edge", y="Kelly_Fraction",
            color="Certainty_Tier",
            color_discrete_map=TIER_COLORS,
            size="Certainty",
            hover_data=[c for c in ["TeamA_Name", "TeamB_Name", "Season"]
                        if c in bettable.columns],
            title="Edge vs Kelly Fraction (size = certainty)",
        )
        st.plotly_chart(fig3, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════
# TAB 4 — MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════
with tab4:
    st.header("Model Performance — Temporal CV")

    if cv_df is None:
        st.info("No CV results found. Run `python run.py` (without `--no-cv`).")
    else:
        # Log-loss over seasons
        ll_cols = [c for c in cv_df.columns if c.startswith("logloss_")]
        model_names = [c.replace("logloss_", "") for c in ll_cols]

        mean_row = {col: cv_df[col].mean() for col in ll_cols}
        c_cols = st.columns(len(ll_cols))
        for i, (col, name) in enumerate(zip(ll_cols, model_names)):
            delta_vs_best = cv_df[col].mean() - cv_df[ll_cols].mean().min()
            c_cols[i].metric(
                f"{name} avg log-loss",
                f"{mean_row[col]:.4f}",
                delta=f"{delta_vs_best:+.4f}" if delta_vs_best > 0.001 else "BEST",
                delta_color="inverse",
            )

        fig = go.Figure()
        for col, name in zip(ll_cols, model_names):
            fig.add_trace(go.Scatter(
                x=cv_df["Season"], y=cv_df[col],
                mode="lines+markers", name=name,
                line=dict(width=2),
            ))
        fig.update_layout(
            title="Log-Loss by Season (lower is better)",
            xaxis_title="Season",
            yaxis_title="Log-Loss",
            height=450,
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Rolling average
        window = st.slider("Rolling window (seasons)", 1, 10, 3)
        fig2 = go.Figure()
        for col, name in zip(ll_cols, model_names):
            rolled = cv_df[col].rolling(window, min_periods=1).mean()
            fig2.add_trace(go.Scatter(
                x=cv_df["Season"], y=rolled,
                mode="lines", name=f"{name} ({window}-season avg)",
                line=dict(width=2, dash="dot"),
            ))
        fig2.update_layout(
            title=f"Rolling {window}-Season Log-Loss",
            xaxis_title="Season", yaxis_title="Rolling Log-Loss",
            height=350, hovermode="x unified",
        )
        st.plotly_chart(fig2, use_container_width=True)

        # Per-season table
        with st.expander("Full CV results table"):
            st.dataframe(cv_df.sort_values("Season", ascending=False), use_container_width=True)

        # Model improvement over time
        if "logloss_ensemble" in cv_df.columns:
            st.subheader("Ensemble vs Seed Baseline")
            seed_baseline = 0.693  # log(2) = random guessing
            fig3 = go.Figure()
            fig3.add_trace(go.Bar(
                x=cv_df["Season"],
                y=cv_df["logloss_ensemble"],
                name="Ensemble",
                marker_color=C_PRIMARY,
            ))
            fig3.add_hline(y=seed_baseline, line_dash="dash", line_color="red",
                           annotation_text="Random baseline (log2)")
            fig3.update_layout(title="Ensemble Log-Loss vs Random Baseline",
                               xaxis_title="Season", yaxis_title="Log-Loss",
                               height=350)
            st.plotly_chart(fig3, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════
# TAB 5 — FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════════════════════
with tab5:
    st.header("Feature Importance Analysis")

    if imp_df is None:
        st.info("No feature importance data found. Run `python run.py` first.")
    else:
        top_n_imp = st.slider("Show top N features", 10, min(100, len(imp_df)), 40)

        # Grouped bar: lgb vs xgb gain
        gain_cols = [c for c in imp_df.columns if c.endswith("_gain")]
        top = imp_df.head(top_n_imp)

        if gain_cols:
            fig = go.Figure()
            colors = [C_PRIMARY, C_LEAN, C_STRONG]
            for i, col in enumerate(gain_cols):
                if col in top.columns:
                    fig.add_trace(go.Bar(
                        name=col.replace("_gain", "").upper(),
                        x=top["feature"],
                        y=top[col],
                        marker_color=colors[i % len(colors)],
                    ))
            fig.update_layout(
                barmode="group",
                title=f"Top {top_n_imp} Features by Model Gain (normalised)",
                xaxis_title="Feature",
                yaxis_title="Normalised Gain",
                height=500,
                xaxis_tickangle=-45,
            )
            st.plotly_chart(fig, use_container_width=True)

        # Mean gain bar
        if "mean_gain" in imp_df.columns:
            fig2 = px.bar(
                top.sort_values("mean_gain"),
                x="mean_gain", y="feature",
                orientation="h",
                color="mean_gain",
                color_continuous_scale="Oranges",
                title=f"Top {top_n_imp} Features — Mean Gain",
                labels={"mean_gain": "Mean Gain", "feature": "Feature"},
            )
            fig2.update_layout(height=max(400, top_n_imp * 18), showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

        # Feature group analysis
        st.subheader("Feature Group Summary")
        imp_copy = imp_df.copy()
        imp_copy["group"] = imp_copy["feature"].apply(lambda f:
            "ELO"      if "ELO"    in f  else
            "Massey"   if "Massey" in f or "Rank_" in f else
            "Seed"     if "Seed"   in f  else
            "Coach"    if "Coach"  in f  else
            "Conf"     if "Conf"   in f  else
            "4Factor"  if any(x in f for x in ["eFG", "TOR", "ORPct", "FTR"]) else
            "BoxScore" if any(x in f for x in ["FGM", "FGA", "FTM", "OR", "DR", "Ast", "TO"]) else
            "Rating"   if any(x in f for x in ["OffRtg", "DefRtg", "NetRtg"]) else
            "WinPct"   if "Win" in f else
            "Recent"   if "Recent" in f else
            "Other"
        )
        group_summary = (
            imp_copy.groupby("group")["mean_gain"]
            .agg(total="sum", count="count", mean="mean")
            .sort_values("total", ascending=False)
            .reset_index()
        )
        fig3 = px.bar(group_summary, x="group", y="total",
                      color="total",
                      color_continuous_scale="Oranges",
                      title="Total Gain by Feature Group",
                      labels={"total": "Total Gain", "group": "Feature Group"})
        fig3.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)
        st.dataframe(group_summary, use_container_width=True)

        # Full table
        with st.expander("Full importance table"):
            st.dataframe(imp_df, use_container_width=True, height=400)


# ── Footer ────────────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.caption(f"Showing {len(filtered):,} / {len(bet_df):,} matchups after filters")
st.sidebar.markdown("Run `python run.py` to refresh data.")
