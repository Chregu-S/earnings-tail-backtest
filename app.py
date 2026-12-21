"""
Interactive Streamlit & Plotly backtest dashboard for the Post-Earnings Right-Tail Screener.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.scoring import (
    DEFAULT_EVENTS_PATH,
    GatekeeperConfig,
    ScoreWeights,
    apply_gatekeepers,
    compute_composite_score,
)

st.set_page_config(
    page_title="Post-Earnings Right-Tail Screener",
    page_icon="📈",
    layout="wide",
)

TARGET_LABELS = {
    "c2c_pct": "Close-to-Close (%)",
    "gap_pct": "Overnight Gap (%)",
    "max_intraday_pct": "Max Intraday High (%)",
}


@st.cache_data(show_spinner="Loading events.parquet...")
def load_events(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Run `python -m src.features` first."
        )
    df = pd.read_parquet(path)
    df["earnings_date"] = pd.to_datetime(df["earnings_date"])
    return df


def compute_target_metrics(df: pd.DataFrame, target_col: str) -> dict[str, float]:
    """Compute hit rates and asymmetry dynamically for the selected target metric."""
    n = len(df)
    if n == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "median": np.nan,
            "gt_10": np.nan,
            "gt_15": np.nan,
            "gt_20": np.nan,
            "gt_2x_med": np.nan,
            "asym_15": np.nan,
            "cnt_gt_15": 0,
            "cnt_lt_neg15": 0,
        }

    vals = df[target_col]
    tail_mult = np.where(df["median_abs_move_8q"] > 0, vals / df["median_abs_move_8q"], np.nan)

    cnt_gt_15 = int((vals > 0.15).sum())
    cnt_lt_neg15 = int((vals < -0.15).sum())
    asym = (cnt_gt_15 / cnt_lt_neg15) if cnt_lt_neg15 > 0 else (float(cnt_gt_15) if cnt_gt_15 > 0 else np.nan)

    return {
        "n": n,
        "mean": 100.0 * float(vals.mean()),
        "median": 100.0 * float(vals.median()),
        "gt_10": 100.0 * float((vals > 0.10).mean()),
        "gt_15": 100.0 * float((vals > 0.15).mean()),
        "gt_20": 100.0 * float((vals > 0.20).mean()),
        "gt_2x_med": 100.0 * float(np.nanmean(tail_mult > 2.0)),
        "asym_15": asym,
        "cnt_gt_15": cnt_gt_15,
        "cnt_lt_neg15": cnt_lt_neg15,
    }


def main() -> None:
    st.title("📈 Post-Earnings Right-Tail Screener — Phase 1 Backtest")
    st.caption(
        "Cross-sectional event-driven backtest validating post-earnings fat-tail upside moves "
        "with strict anti-lookahead controls."
    )

    try:
        raw_df = load_events(DEFAULT_EVENTS_PATH)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    all_quarters = sorted(raw_df["calendar_quarter"].dropna().unique().tolist())
    has_dtc = "dtc_pre" in raw_df.columns and raw_df["dtc_pre"].notna().any()

    # ------------------------------------------------------------------
    # Sidebar Controls
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("1. Scope & Target")

        q_start, q_end = st.select_slider(
            "Earnings Season Range",
            options=all_quarters,
            value=(all_quarters[0], all_quarters[-1]),
        )

        target_col = st.radio(
            "Target Return Metric",
            options=list(TARGET_LABELS.keys()),
            format_func=lambda k: TARGET_LABELS[k],
            index=0,
        )

        st.divider()
        st.header("2. Tier 1 — Gatekeepers")

        min_adv_m = st.slider(
            "Min 20d Avg Dollar Volume ($M)",
            min_value=0.0,
            max_value=100.0,
            value=5.0,
            step=1.0,
        )
        min_quarters = st.slider(
            "Min Prior Earnings Quarters",
            min_value=4,
            max_value=12,
            value=4,
            step=1,
        )
        top_n = st.slider(
            "Top-N Stocks per Season",
            min_value=5,
            max_value=150,
            value=50,
            step=5,
        )
        exclude_inferred = st.checkbox(
            "Exclude inferred BMO/AMC timestamps",
            value=True,
        )

        st.divider()
        st.header("3. Tier 2 — Score Weights")
        st.caption("Raw weights are automatically normalized to 100%.")

        w_dd = st.slider("6m Drawdown (deeper = higher)", 0, 100, 25, 5)
        w_pop = st.slider("Historical Upside Pops (8Q)", 0, 100, 25, 5)
        w_eps = st.slider("EPS Beat Streak (4Q, more = higher)", 0, 100, 20, 5)
        w_vol = st.slider("Vol Compression (20d/120d, tighter = higher)", 0, 100, 15, 5)
        w_ret20 = st.slider("20d Pre-Earnings Drift (selloff = higher)", 0, 100, 15, 5)
        w_sma = st.slider("Dist. to 200 SMA (lower = higher)", 0, 100, 0, 5)
        w_gm = st.slider("Gross Margin (higher = higher)", 0, 100, 0, 5)

        if has_dtc:
            w_dtc = st.slider("Days to Cover (Short Interest)", 0, 100, 0, 5)
        else:
            w_dtc = 0
            st.slider(
                "Days to Cover (Unavailable — no SI data)",
                0,
                100,
                0,
                disabled=True,
            )

        total_w = w_dd + w_pop + w_eps + w_vol + w_ret20 + w_sma + w_gm + w_dtc
        if total_w == 0:
            st.warning("All weights are 0. Set at least one weight > 0.")
            st.stop()

        norm_weights = ScoreWeights(
            drawdown_6m=w_dd / total_w,
            upside_pop_count_8q=w_pop / total_w,
            eps_beat_count_4q=w_eps / total_w,
            vol_compression_pre=w_vol / total_w,
            ret_20d_pre=w_ret20 / total_w,
            dist_sma200=w_sma / total_w,
            gross_margin_pre=w_gm / total_w,
            dtc_pre=w_dtc / total_w,
        )

        active_parts = [
            f"{lbl} `{val:.0%}`"
            for lbl, val in [
                ("DD", norm_weights.drawdown_6m),
                ("Pops", norm_weights.upside_pop_count_8q),
                ("EPS", norm_weights.eps_beat_count_4q),
                ("VolC", norm_weights.vol_compression_pre),
                ("20d", norm_weights.ret_20d_pre),
                ("SMA", norm_weights.dist_sma200),
                ("GM", norm_weights.gross_margin_pre),
                ("DTC", norm_weights.dtc_pre),
            ]
            if val > 0
        ]
        st.caption("**Normalized:** " + " | ".join(active_parts))

    # ------------------------------------------------------------------
    # Live Filtering & Scoring
    # ------------------------------------------------------------------
    selected_quarters = [q for q in all_quarters if q_start <= q <= q_end]
    scoped_df = raw_df[raw_df["calendar_quarter"].isin(selected_quarters)]

    gk = GatekeeperConfig(
        min_adv_dollar=min_adv_m * 1_000_000.0,
        min_prior_quarters=min_quarters,
        exclude_inferred_timing=exclude_inferred,
    )
    filtered_df = apply_gatekeepers(scoped_df, gk)
    scored_df = compute_composite_score(filtered_df, norm_weights)

    if scored_df.empty:
        st.warning("No events pass the current gatekeeper filters. Loosen your sidebar constraints.")
        st.stop()

    scored_df = scored_df.sort_values(
        ["calendar_quarter", "composite_score"], ascending=[True, False]
    ).reset_index(drop=True)
    scored_df["quarter_rank"] = scored_df.groupby("calendar_quarter").cumcount() + 1
    scored_df["is_top_n"] = scored_df["quarter_rank"] <= top_n

    top_df = scored_df[scored_df["is_top_n"]]
    rest_df = scored_df[~scored_df["is_top_n"]]

    base_m = compute_target_metrics(scored_df, target_col)
    top_m = compute_target_metrics(top_df, target_col)

    # ------------------------------------------------------------------
    # Top KPI Row
    # ------------------------------------------------------------------
    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        label="Qualifying Events (Top-N Picks)",
        value=f"{base_m['n']:,}",
        delta=f"{top_m['n']:,} in Top-{top_n}/Q",
        delta_color="off",
    )
    k2.metric(
        label=f"Top-{top_n} > +15% Hit Rate",
        value=f"{top_m['gt_15']:.2f}%",
        delta=f"{top_m['gt_15'] - base_m['gt_15']:+.2f}% vs {base_m['gt_15']:.2f}% base",
    )
    k3.metric(
        label=f"Top-{top_n} > 2x Median Move",
        value=f"{top_m['gt_2x_med']:.2f}%",
        delta=f"{top_m['gt_2x_med'] - base_m['gt_2x_med']:+.2f}% vs {base_m['gt_2x_med']:.2f}% base",
    )
    asym_val = f"{top_m['asym_15']:.2f}x" if pd.notna(top_m["asym_15"]) else "N/A"
    asym_delta = (
        f"{top_m['asym_15'] - base_m['asym_15']:+.2f}x vs {base_m['asym_15']:.2f}x base"
        if pd.notna(top_m["asym_15"]) and pd.notna(base_m["asym_15"])
        else f"{top_m['cnt_gt_15']} up / {top_m['cnt_lt_neg15']} down"
    )
    k4.metric(
        label="Upside / Downside Asymmetry (±15%)",
        value=asym_val,
        delta=asym_delta,
    )

    st.divider()

    # ------------------------------------------------------------------
    # Chart 1 (Quintile Staircase) & Chart 2 (Right-Tail Distribution)
    # ------------------------------------------------------------------
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("1. Quintile Staircase (Q1 Lowest → Q5 Highest)")
        q_labels = ["Q1", "Q2", "Q3", "Q4", "Q5"]
        q_stats = [
            compute_target_metrics(scored_df[scored_df["score_quintile"] == q], target_col)
            for q in q_labels
        ]

        fig_q = go.Figure()
        fig_q.add_trace(
            go.Bar(
                name="> +10%",
                x=q_labels,
                y=[m["gt_10"] for m in q_stats],
                marker_color="#60a5fa",
                text=[f"{m['gt_10']:.1f}%" for m in q_stats],
                textposition="outside",
            )
        )
        fig_q.add_trace(
            go.Bar(
                name="> +15%",
                x=q_labels,
                y=[m["gt_15"] for m in q_stats],
                marker_color="#2563eb",
                text=[f"{m['gt_15']:.1f}%" for m in q_stats],
                textposition="outside",
            )
        )
        fig_q.add_trace(
            go.Bar(
                name="> 2x Median Move",
                x=q_labels,
                y=[m["gt_2x_med"] for m in q_stats],
                marker_color="#10b981",
                text=[f"{m['gt_2x_med']:.1f}%" for m in q_stats],
                textposition="outside",
            )
        )
        fig_q.update_layout(
            barmode="group",
            yaxis_title="Hit Rate (%)",
            xaxis_title="Composite Score Quintile",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=40, b=20),
            height=420,
        )
        st.plotly_chart(fig_q, width="stretch")

    with col_right:
        st.subheader(f"2. Return Distribution: Top-{top_n}/Q vs. Rest of Universe")
        top_vals = (top_df[target_col] * 100.0).clip(-50, 60)
        rest_vals = (rest_df[target_col] * 100.0).clip(-50, 60)

        fig_dist = go.Figure()
        fig_dist.add_trace(
            go.Histogram(
                x=rest_vals,
                name="Rest of Universe",
                histnorm="probability density",
                xbins=dict(start=-50, end=60, size=2.0),
                marker_color="#94a3b8",
                opacity=0.45,
            )
        )
        fig_dist.add_trace(
            go.Histogram(
                x=top_vals,
                name=f"Top-{top_n} / Season",
                histnorm="probability density",
                xbins=dict(start=-50, end=60, size=2.0),
                marker_color="#10b981",
                opacity=0.60,
            )
        )
        fig_dist.add_vline(
            x=15.0,
            line_dash="dash",
            line_color="#16a34a",
            annotation_text="+15%",
            annotation_position="top right",
        )
        fig_dist.add_vline(
            x=-15.0,
            line_dash="dash",
            line_color="#dc2626",
            annotation_text="-15%",
            annotation_position="top left",
        )
        fig_dist.update_layout(
            barmode="overlay",
            xaxis_title=f"{TARGET_LABELS[target_col]} (clipped at -50% / +60%)",
            yaxis_title="Probability Density",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=40, b=20),
            height=420,
        )
        st.plotly_chart(fig_dist, width="stretch")

    # ------------------------------------------------------------------
    # Chart 3: Season-by-Season Stability
    # ------------------------------------------------------------------
    st.subheader(f"3. Season-by-Season Stability — Top-{top_n} > +15% Hit Rate per Quarter")

    season_rows = []
    for q in selected_quarters:
        q_all = scored_df[scored_df["calendar_quarter"] == q]
        q_top = top_df[top_df["calendar_quarter"] == q]
        if q_all.empty:
            continue
        season_rows.append(
            {
                "calendar_quarter": q,
                "top_hit_15": 100.0 * float((q_top[target_col] > 0.15).mean()) if not q_top.empty else 0.0,
                "base_hit_15": 100.0 * float((q_all[target_col] > 0.15).mean()),
                "top_n_count": len(q_top),
            }
        )

    season_df = pd.DataFrame(season_rows)
    fig_stab = go.Figure()
    fig_stab.add_trace(
        go.Bar(
            x=season_df["calendar_quarter"],
            y=season_df["top_hit_15"],
            name=f"Top-{top_n} > +15% Hit Rate",
            marker_color="#2563eb",
            customdata=season_df["top_n_count"],
            hovertemplate="<b>%{x}</b><br>Top-N > +15%: %{y:.1f}%<br>Events: %{customdata}<extra></extra>",
        )
    )
    fig_stab.add_trace(
        go.Scatter(
            x=season_df["calendar_quarter"],
            y=season_df["base_hit_15"],
            name="Universe Baseline > +15%",
            mode="lines+markers",
            line=dict(color="#f59e0b", width=2.5),
            hovertemplate="<b>%{x}</b><br>Baseline > +15%: %{y:.1f}%<extra></extra>",
        )
    )
    fig_stab.update_layout(
        xaxis_title="Calendar Quarter",
        yaxis_title="> +15% Hit Rate (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=40, b=20),
        height=380,
    )
    st.plotly_chart(fig_stab, width="stretch")

    # ------------------------------------------------------------------
    # Data Explorer Table
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("4. Historical Events Explorer")

    f1, f2, f3 = st.columns([2, 2, 1])
    with f1:
        ticker_filter = st.text_input("Filter by Ticker (comma-separated, e.g. NVDA, SMCI)", "")
    with f2:
        quarter_filter = st.multiselect(
            "Filter by Calendar Quarter",
            options=selected_quarters,
            default=[],
        )
    with f3:
        only_top_n = st.checkbox(f"Only Top-{top_n} / Q", value=True)

    table_df = top_df.copy() if only_top_n else scored_df.copy()

    if ticker_filter.strip():
        wanted = {t.strip().upper() for t in ticker_filter.split(",") if t.strip()}
        table_df = table_df[table_df["ticker"].isin(wanted)]

    if quarter_filter:
        table_df = table_df[table_df["calendar_quarter"].isin(quarter_filter)]

    display_cols = [
        "ticker",
        "earnings_date",
        "calendar_quarter",
        "timing",
        "composite_score",
        "score_quintile",
        "drawdown_6m",
        "upside_pop_count_8q",
        "eps_beat_count_4q",
        "vol_compression_pre",
        "ret_20d_pre",
        "median_abs_move_8q",
        target_col,
        "tail_multiple",
    ]
    display_cols = [c for c in display_cols if c in table_df.columns]

    view_df = (
        table_df[display_cols]
        .sort_values("composite_score", ascending=False)
        .head(500)
        .copy()
    )

    pct_cols = ["drawdown_6m", "ret_20d_pre", "median_abs_move_8q", target_col]
    for col in pct_cols:
        if col in view_df.columns:
            view_df[col] = view_df[col] * 100.0

    view_df["earnings_date"] = view_df["earnings_date"].dt.strftime("%Y-%m-%d")

    col_config = {
        "ticker": st.column_config.TextColumn("Ticker"),
        "earnings_date": st.column_config.TextColumn("Earnings Date"),
        "calendar_quarter": st.column_config.TextColumn("Quarter"),
        "timing": st.column_config.TextColumn("Timing"),
        "composite_score": st.column_config.NumberColumn("Score", format="%.1f"),
        "score_quintile": st.column_config.TextColumn("Quintile"),
        "drawdown_6m": st.column_config.NumberColumn("6m DD (%)", format="%.1f%%"),
        "upside_pop_count_8q": st.column_config.NumberColumn("Upside Pops (8Q)", format="%.0f"),
        "eps_beat_count_4q": st.column_config.NumberColumn("EPS Beats (4Q)", format="%.0f"),
        "vol_compression_pre": st.column_config.NumberColumn("Vol Comp (20/120)", format="%.2f"),
        "ret_20d_pre": st.column_config.NumberColumn("20d Drift (%)", format="%+.1f%%"),
        "median_abs_move_8q": st.column_config.NumberColumn("Med Abs Move (%)", format="%.1f%%"),
        target_col: st.column_config.NumberColumn(TARGET_LABELS[target_col], format="%+.1f%%"),
        "tail_multiple": st.column_config.NumberColumn("Tail Multiple (x)", format="%.2fx"),
    }

    st.dataframe(
        view_df,
        column_config=col_config,
        width="stretch",
        hide_index=True,
    )


if __name__ == "__main__":
    main()
