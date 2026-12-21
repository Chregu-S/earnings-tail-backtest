"""
Interactive Streamlit & Plotly backtest dashboard for the Post-Earnings Right-Tail Screener.

Includes:
  - Tab 1: Phase 1 Stock Screener (historical stock-level right-tail validation)
  - Tab 2: Phase 2 Options Backtest (ThetaData v3 Ask-to-Bid strategy bake-off)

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

DEFAULT_OPTIONS_RESULTS_PATH = Path("data/options_results.parquet")

TARGET_LABELS = {
    "c2c_pct": "Close-to-Close (%)",
    "gap_pct": "Overnight Gap (%)",
    "max_intraday_pct": "Max Intraday High (%)",
}

STRATEGY_OPTIONS = {
    "A_25d_call": "25-Delta Call",
    "B_15d_call": "15-Delta Call",
    "C_25_10d_spread": "25/10 Call Debit Spread",
}

SLIPPAGE_OPTIONS = {
    "realistic": "Realistic (35% spread)",
    "worst_case": "Worst-Case (Ask-to-Bid)",
    "mid_to_mid": "Mid-to-Mid",
}

COLOR_TOP50 = "#2563eb"
COLOR_CONTROL = "#f59e0b"


# ---------------------------------------------------------------------------
# Cached Data Loaders
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Loading events.parquet...")
def load_events(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Run `python -m src.features` first."
        )
    df = pd.read_parquet(path)
    df["earnings_date"] = pd.to_datetime(df["earnings_date"])
    return df


@st.cache_data(show_spinner="Loading options_results.parquet...")
def load_options_results(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Run `python src/options_backtest.py` first."
        )
    df = pd.read_parquet(path).copy()

    for dt_col in ("earnings_date", "entry_date", "exit_date", "earnings_expiration"):
        if dt_col in df.columns:
            df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce")

    # Normalize realized close-to-close move to percentage points (matching implied_move_pct)
    if "c2c_pct" in df.columns and df["c2c_pct"].notna().any():
        c2c_num = pd.to_numeric(df["c2c_pct"], errors="coerce")
        scale = 100.0 if float(c2c_num.abs().median()) < 1.0 else 1.0
        df["c2c_pct_pp"] = c2c_num * scale
        if "underlying_ret_pct" in df.columns:
            df["c2c_pct_pp"] = df["c2c_pct_pp"].fillna(
                pd.to_numeric(df["underlying_ret_pct"], errors="coerce")
            )
    elif "underlying_ret_pct" in df.columns:
        df["c2c_pct_pp"] = pd.to_numeric(df["underlying_ret_pct"], errors="coerce")
    else:
        df["c2c_pct_pp"] = np.nan

    # Convert 25-delta call skew to vol points above ATM (e.g. 0.03 -> +3.0 vol pts)
    skew_num = pd.to_numeric(df["call_skew_25d"], errors="coerce")
    skew_scale = 100.0 if (skew_num.notna().any() and float(skew_num.abs().median()) < 1.0) else 1.0
    df["call_skew_25d_vp"] = skew_num * skew_scale

    # Spread percentage in percentage points (0.20 -> 20.0%)
    df["entry_spread_pct_pp"] = (
        pd.to_numeric(df["entry_spread_pct"], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        * 100.0
    )

    # Pre-format strike label once so slider updates stay fast
    def _fmt_strike(row: pd.Series) -> str:
        sl = row.get("strike_long")
        ss = row.get("strike_short")
        if pd.isna(sl):
            return "-"
        if pd.notna(ss):
            return f"{sl:g} / {ss:g}"
        return f"{sl:g}"

    df["strike_display"] = df.apply(_fmt_strike, axis=1)

    # Pre-compute base quote validity (excluding spread threshold, which is slider-controlled)
    long_ok = (
        df["entry_bid_long"].notna()
        & df["entry_ask_long"].notna()
        & (df["entry_bid_long"] > 0.0)
        & (df["entry_ask_long"] > 0.0)
        & (df["entry_ask_long"] >= df["entry_bid_long"])
    )
    is_spread = df["strategy"] == "C_25_10d_spread"
    short_ok = (
        (~is_spread)
        | (
            df["entry_bid_short"].notna()
            & df["entry_ask_short"].notna()
            & (df["entry_bid_short"] > 0.0)
            & (df["entry_ask_short"] > 0.0)
            & (df["entry_ask_short"] >= df["entry_bid_short"])
            & (df["spread_width"] > 0.0)
            & (df["entry_px_worst_case"] > 0.0)
            & (df["entry_px_worst_case"] < df["spread_width"])
        )
    )
    df["quotes_valid"] = long_ok & short_ok
    return df


# ---------------------------------------------------------------------------
# Phase 1 Helpers & Tab Renderer
# ---------------------------------------------------------------------------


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


def render_phase1_sidebar(raw_df: pd.DataFrame) -> dict:
    all_quarters = sorted(raw_df["calendar_quarter"].dropna().unique().tolist())
    has_dtc = "dtc_pre" in raw_df.columns and raw_df["dtc_pre"].notna().any()

    with st.sidebar:
        st.caption("Applies to **Phase 1: Stock Screener** tab")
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
        norm_weights = None
        if total_w > 0:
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
        else:
            st.warning("All Phase 1 weights are 0. Set at least one weight > 0.")

    return {
        "all_quarters": all_quarters,
        "q_start": q_start,
        "q_end": q_end,
        "target_col": target_col,
        "min_adv_m": min_adv_m,
        "min_quarters": min_quarters,
        "top_n": top_n,
        "exclude_inferred": exclude_inferred,
        "norm_weights": norm_weights,
    }


def render_phase1_tab(raw_df: pd.DataFrame, cfg: dict) -> None:
    if cfg["norm_weights"] is None:
        st.warning("All Phase 1 weights are 0. Set at least one weight > 0 in the sidebar.")
        return

    all_quarters = cfg["all_quarters"]
    selected_quarters = [q for q in all_quarters if cfg["q_start"] <= q <= cfg["q_end"]]
    scoped_df = raw_df[raw_df["calendar_quarter"].isin(selected_quarters)]

    gk = GatekeeperConfig(
        min_adv_dollar=cfg["min_adv_m"] * 1_000_000.0,
        min_prior_quarters=cfg["min_quarters"],
        exclude_inferred_timing=cfg["exclude_inferred"],
    )
    filtered_df = apply_gatekeepers(scoped_df, gk)
    scored_df = compute_composite_score(filtered_df, cfg["norm_weights"])

    if scored_df.empty:
        st.warning("No events pass the current gatekeeper filters. Loosen your sidebar constraints.")
        return

    target_col = cfg["target_col"]
    top_n = cfg["top_n"]

    scored_df = scored_df.sort_values(
        ["calendar_quarter", "composite_score"], ascending=[True, False]
    ).reset_index(drop=True)
    scored_df["quarter_rank"] = scored_df.groupby("calendar_quarter").cumcount() + 1
    scored_df["is_top_n"] = scored_df["quarter_rank"] <= top_n

    top_df = scored_df[scored_df["is_top_n"]]
    rest_df = scored_df[~scored_df["is_top_n"]]

    base_m = compute_target_metrics(scored_df, target_col)
    top_m = compute_target_metrics(top_df, target_col)

    # Top KPI Row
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

    # Chart 1 (Quintile Staircase) & Chart 2 (Right-Tail Distribution)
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

    # Chart 3: Season-by-Season Stability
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

    # Data Explorer Table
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


# ---------------------------------------------------------------------------
# Phase 2 Helpers & Tab Renderer
# ---------------------------------------------------------------------------


def compute_option_kpis(df: pd.DataFrame, ret_col: str, bet_size: float) -> dict[str, float]:
    valid = df[df[ret_col].notna()]
    n = len(valid)
    if n == 0:
        return {
            "n": 0,
            "mean_ret_pct": np.nan,
            "med_ret_pct": np.nan,
            "win_rate": np.nan,
            "gt_100": np.nan,
            "total_pnl": 0.0,
        }
    r = valid[ret_col].to_numpy(dtype=float)  # decimal return (e.g. 1.0 = +100%)
    return {
        "n": n,
        "mean_ret_pct": float(np.mean(r) * 100.0),
        "med_ret_pct": float(np.median(r) * 100.0),
        "win_rate": float((r > 0.0).mean() * 100.0),
        "gt_100": float((r > 1.0).mean() * 100.0),
        "total_pnl": float(np.sum(r * bet_size)),
    }


def build_equity_curve(df: pd.DataFrame, pnl_col: str) -> pd.DataFrame:
    """Aggregate chronological daily P&L on exit_date and compute cumulative equity."""
    if df.empty:
        return pd.DataFrame(columns=["exit_date", "trades", "daily_pnl", "cum_pnl", "tickers"])

    ordered = df.sort_values(["exit_date", "earnings_date", "symbol"])
    daily = (
        ordered.groupby("exit_date", as_index=False)
        .agg(
            trades=("event_id", "count"),
            daily_pnl=(pnl_col, "sum"),
            tickers=("symbol", lambda s: ", ".join(s.head(6)) + ("..." if len(s) > 6 else "")),
        )
        .sort_values("exit_date")
        .reset_index(drop=True)
    )
    daily["cum_pnl"] = daily["daily_pnl"].cumsum()
    return daily


def render_phase2_tab(options_path: Path) -> None:
    try:
        opt_df = load_options_results(options_path)
    except FileNotFoundError as exc:
        st.warning(str(exc))
        return

    # ------------------------------------------------------------------
    # Top Control Panel
    # ------------------------------------------------------------------
    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            strategy_key = st.selectbox(
                "Option Strategy",
                options=list(STRATEGY_OPTIONS.keys()),
                format_func=lambda k: STRATEGY_OPTIONS[k],
                index=0,
                key="p2_strategy",
            )
        with c2:
            slippage_key = st.selectbox(
                "Slippage / Execution Model",
                options=list(SLIPPAGE_OPTIONS.keys()),
                format_func=lambda k: SLIPPAGE_OPTIONS[k],
                index=0,
                key="p2_slippage",
            )
        with c3:
            bet_size = float(
                st.number_input(
                    "Fixed Bet Size ($)",
                    min_value=100,
                    max_value=100_000,
                    value=1_000,
                    step=250,
                    key="p2_bet_size",
                )
            )

        s1, s2, s3 = st.columns(3)
        with s1:
            max_im_ratio = st.slider(
                "Max Implied Move / 8Q Median Ratio",
                min_value=0.50,
                max_value=2.00,
                value=2.00,
                step=0.05,
                help="Values < 1.0 filter for options pricing a smaller move than the 8Q median. At 2.00 = no filter.",
                key="p2_max_im_ratio",
            )
            st.caption(
                "No IM ratio filter active (includes all ratios)"
                if max_im_ratio >= 2.00
                else f"Filtering: `im_to_median_ratio <= {max_im_ratio:.2f}`"
            )
        with s2:
            max_skew_vp = st.slider(
                "Max Call Skew 25d (vol pts above ATM)",
                min_value=-10.0,
                max_value=30.0,
                value=30.0,
                step=1.0,
                help="25-delta call IV minus ATM call IV in vol points (e.g. +3.0 = Cheap Skew). At +30.0 = no filter.",
                key="p2_max_skew_vp",
            )
            st.caption(
                "No skew filter active (includes all skews)"
                if max_skew_vp >= 30.0
                else f"Filtering: `call_skew_25d <= {max_skew_vp:+.1f} vol pts`"
            )
        with s3:
            max_spread_pct = st.slider(
                "Max Entry Bid-Ask Spread (%)",
                min_value=5,
                max_value=100,
                value=20,
                step=5,
                help="Liquidity gatekeeper on (ask - bid) / mid at entry (plus bid > 0, ask > 0).",
                key="p2_max_spread_pct",
            )
            st.caption(f"Filtering: valid quotes & `entry_spread_pct <= {max_spread_pct}%`")

    # ------------------------------------------------------------------
    # Live Filtering
    # ------------------------------------------------------------------
    ret_col = f"ret_{slippage_key}"
    ret_pct_col = f"ret_pct_{slippage_key}"
    entry_px_col = f"entry_px_{slippage_key}"
    exit_px_col = f"exit_px_{slippage_key}"

    mask = (
        (opt_df["strategy"] == strategy_key)
        & opt_df["quotes_valid"]
        & opt_df["entry_spread_pct_pp"].notna()
        & (opt_df["entry_spread_pct_pp"] <= float(max_spread_pct))
        & opt_df[ret_col].notna()
    )
    if max_im_ratio < 2.00:
        mask &= opt_df["im_to_median_ratio"].notna() & (opt_df["im_to_median_ratio"] <= max_im_ratio)
    if max_skew_vp < 30.0:
        mask &= opt_df["call_skew_25d_vp"].notna() & (opt_df["call_skew_25d_vp"] <= max_skew_vp)

    work = opt_df.loc[mask].copy()
    work["trade_pnl"] = work[ret_col] * bet_size

    if work.empty:
        st.info("No option trades match the current gatekeeper sliders. Loosen the spread, IM ratio, or skew filters.")
        return

    top_df = work[work["group"] == "top50"]
    ctrl_df = work[work["group"] == "control"]

    top_k = compute_option_kpis(top_df, ret_col, bet_size)
    ctrl_k = compute_option_kpis(ctrl_df, ret_col, bet_size)

    # ------------------------------------------------------------------
    # Top KPI Row (Top-50 vs. Control Group)
    # ------------------------------------------------------------------
    def _fmt_pct(v: float, signed: bool = False) -> str:
        if pd.isna(v):
            return "N/A"
        return f"{v:+.1f}%" if signed else f"{v:.1f}%"

    def _fmt_diff(a: float, b: float, suffix: str = "%") -> str | None:
        if pd.isna(a) or pd.isna(b):
            return None
        return f"{a - b:+.1f}{suffix} vs {b:+.1f}{suffix} ctrl" if suffix == "%" else f"{a - b:+,.0f}"

    m1, m2, m3, m4, m5 = st.columns(5)

    m1.metric(
        label="Qualifying Trades (Top-50)",
        value=f"{top_k['n']:,}",
        delta=f"vs {ctrl_k['n']:,} Control",
        delta_color="off",
    )
    m2.metric(
        label="Mean Return % (Top-50)",
        value=_fmt_pct(top_k["mean_ret_pct"], signed=True),
        delta=(
            f"{top_k['mean_ret_pct'] - ctrl_k['mean_ret_pct']:+.1f}% vs {ctrl_k['mean_ret_pct']:+.1f}% ctrl"
            if pd.notna(top_k["mean_ret_pct"]) and pd.notna(ctrl_k["mean_ret_pct"])
            else None
        ),
    )
    m3.metric(
        label="Win Rate % (> 0%)",
        value=_fmt_pct(top_k["win_rate"]),
        delta=(
            f"{top_k['win_rate'] - ctrl_k['win_rate']:+.1f}% vs {ctrl_k['win_rate']:.1f}% ctrl"
            if pd.notna(top_k["win_rate"]) and pd.notna(ctrl_k["win_rate"])
            else None
        ),
    )
    m4.metric(
        label="> +100% Multi-Bagger Rate",
        value=_fmt_pct(top_k["gt_100"]),
        delta=(
            f"{top_k['gt_100'] - ctrl_k['gt_100']:+.1f}% vs {ctrl_k['gt_100']:.1f}% ctrl"
            if pd.notna(top_k["gt_100"]) and pd.notna(ctrl_k["gt_100"])
            else None
        ),
    )
    m5.metric(
        label=f"Total Net P&L (${bet_size:,.0f}/trade)",
        value=f"${top_k['total_pnl']:+,.0f}",
        delta=f"${top_k['total_pnl'] - ctrl_k['total_pnl']:+,.0f} vs ${ctrl_k['total_pnl']:+,.0f} ctrl",
    )

    st.divider()

    # ------------------------------------------------------------------
    # Chart 1: Chronological Cumulative P&L Curve
    # ------------------------------------------------------------------
    st.subheader(
        f"1. Cumulative P&L Curve — {STRATEGY_OPTIONS[strategy_key]} | {SLIPPAGE_OPTIONS[slippage_key]}"
    )

    eq_top = build_equity_curve(top_df, "trade_pnl")
    eq_ctrl = build_equity_curve(ctrl_df, "trade_pnl")

    fig_eq = go.Figure()
    if not eq_top.empty:
        fig_eq.add_trace(
            go.Scatter(
                x=eq_top["exit_date"],
                y=eq_top["cum_pnl"],
                name=f"Top-50 (N={top_k['n']}, ${top_k['total_pnl']:+,.0f})",
                mode="lines+markers",
                line=dict(color=COLOR_TOP50, width=2.5),
                marker=dict(size=5),
                customdata=np.stack(
                    [eq_top["trades"], eq_top["daily_pnl"], eq_top["tickers"]], axis=-1
                ),
                hovertemplate=(
                    "<b>Top-50 | %{x|%Y-%m-%d}</b><br>"
                    "Cumulative P&L: $%{y:+,.0f}<br>"
                    "Day P&L: $%{customdata[1]:+,.0f} (%{customdata[0]} trades)<br>"
                    "Tickers: %{customdata[2]}<extra></extra>"
                ),
            )
        )
    if not eq_ctrl.empty:
        fig_eq.add_trace(
            go.Scatter(
                x=eq_ctrl["exit_date"],
                y=eq_ctrl["cum_pnl"],
                name=f"Control Group (N={ctrl_k['n']}, ${ctrl_k['total_pnl']:+,.0f})",
                mode="lines+markers",
                line=dict(color=COLOR_CONTROL, width=2.5),
                marker=dict(size=5),
                customdata=np.stack(
                    [eq_ctrl["trades"], eq_ctrl["daily_pnl"], eq_ctrl["tickers"]], axis=-1
                ),
                hovertemplate=(
                    "<b>Control | %{x|%Y-%m-%d}</b><br>"
                    "Cumulative P&L: $%{y:+,.0f}<br>"
                    "Day P&L: $%{customdata[1]:+,.0f} (%{customdata[0]} trades)<br>"
                    "Tickers: %{customdata[2]}<extra></extra>"
                ),
            )
        )

    fig_eq.add_hline(y=0, line_dash="dash", line_color="#64748b", opacity=0.7)
    fig_eq.update_layout(
        xaxis_title="Exit Date (2025Q1 – 2026Q3)",
        yaxis_title=f"Cumulative Net P&L ($, ${bet_size:,.0f} risk/trade)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=40, b=20),
        height=400,
    )
    st.plotly_chart(fig_eq, width="stretch")

    # ------------------------------------------------------------------
    # Chart 2 (Implied vs Realized Scatter) & Chart 3 (Return Distribution)
    # ------------------------------------------------------------------
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("2. Implied Move vs. Realized Stock Move (C2C %)")
        scat_df = work[work["implied_move_pct"].notna() & work["c2c_pct_pp"].notna()]

        fig_scat = go.Figure()
        for grp_key, grp_label, color in (
            ("control", "Control Group", COLOR_CONTROL),
            ("top50", "Top-50", COLOR_TOP50),
        ):
            sub = scat_df[scat_df["group"] == grp_key]
            if sub.empty:
                continue
            fig_scat.add_trace(
                go.Scatter(
                    x=sub["implied_move_pct"],
                    y=sub["c2c_pct_pp"],
                    name=grp_label,
                    mode="markers",
                    marker=dict(color=color, size=8, opacity=0.72, line=dict(width=0.5, color="#0f172a")),
                    customdata=np.stack(
                        [
                            sub["symbol"],
                            sub["earnings_date"].dt.strftime("%Y-%m-%d"),
                            sub["calendar_quarter"],
                            sub[ret_pct_col],
                            sub["strike_display"],
                        ],
                        axis=-1,
                    ),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> (%{customdata[2]} | %{customdata[1]})<br>"
                        "Implied Move: %{x:.1f}%<br>"
                        "Realized C2C: %{y:+.1f}%<br>"
                        "Option Return: %{customdata[3]:+.1f}% (Strike %{customdata[4]})"
                        "<extra></extra>"
                    ),
                )
            )

        if not scat_df.empty:
            max_im = float(scat_df["implied_move_pct"].max())
            ref_max = max(20.0, np.ceil(max_im * 1.08))
            fig_scat.add_trace(
                go.Scatter(
                    x=[0.0, ref_max],
                    y=[0.0, ref_max],
                    name="45° Line (Realized = +Implied)",
                    mode="lines",
                    line=dict(color="#10b981", dash="dash", width=2),
                    hoverinfo="skip",
                )
            )
            fig_scat.add_trace(
                go.Scatter(
                    x=[0.0, ref_max],
                    y=[0.0, -ref_max],
                    name="-Implied Move",
                    mode="lines",
                    line=dict(color="#ef4444", dash="dot", width=1.2),
                    hoverinfo="skip",
                )
            )

        fig_scat.add_hline(y=0, line_color="#64748b", line_width=1, opacity=0.5)
        fig_scat.update_layout(
            xaxis_title="Pre-Earnings ATM Straddle Implied Move (%)",
            yaxis_title="Realized Close-to-Close Stock Move (%)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=40, b=20),
            height=430,
        )
        st.plotly_chart(fig_scat, width="stretch")

        if not scat_df.empty:
            top_sc = scat_df[scat_df["group"] == "top50"]
            ctl_sc = scat_df[scat_df["group"] == "control"]
            top_beat = 100.0 * float((top_sc["c2c_pct_pp"] > top_sc["implied_move_pct"]).mean()) if not top_sc.empty else np.nan
            ctl_beat = 100.0 * float((ctl_sc["c2c_pct_pp"] > ctl_sc["implied_move_pct"]).mean()) if not ctl_sc.empty else np.nan
            st.caption(
                f"Upside breakouts above 45° line (`C2C > +Implied Move`): "
                f"**Top-50 = {_fmt_pct(top_beat)}** vs. **Control = {_fmt_pct(ctl_beat)}**"
            )

    with col_r:
        st.subheader("3. Option Trade Return Distribution (-100% to +500%+)")
        top_rets = top_df[ret_pct_col].clip(-100.0, 500.0)
        ctrl_rets = ctrl_df[ret_pct_col].clip(-100.0, 500.0)

        fig_hist = go.Figure()
        if not ctrl_rets.empty:
            fig_hist.add_trace(
                go.Histogram(
                    x=ctrl_rets,
                    name=f"Control (Med {ctrl_k['med_ret_pct']:+.0f}%)",
                    histnorm="percent",
                    xbins=dict(start=-100.0, end=525.0, size=25.0),
                    marker_color=COLOR_CONTROL,
                    opacity=0.50,
                )
            )
        if not top_rets.empty:
            fig_hist.add_trace(
                go.Histogram(
                    x=top_rets,
                    name=f"Top-50 (Med {top_k['med_ret_pct']:+.0f}%)",
                    histnorm="percent",
                    xbins=dict(start=-100.0, end=525.0, size=25.0),
                    marker_color=COLOR_TOP50,
                    opacity=0.60,
                )
            )

        fig_hist.add_vline(
            x=0.0,
            line_dash="dash",
            line_color="#64748b",
            annotation_text="0%",
            annotation_position="top right",
        )
        fig_hist.add_vline(
            x=100.0,
            line_dash="dash",
            line_color="#10b981",
            annotation_text="+100%",
            annotation_position="top right",
        )
        fig_hist.update_layout(
            barmode="overlay",
            xaxis_title="Option Trade Return % (clipped at +500% overflow bin)",
            yaxis_title="Share of Trades (%)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=40, b=20),
            height=430,
        )
        st.plotly_chart(fig_hist, width="stretch")
        n_overflow = int((work[ret_pct_col] > 500.0).sum())
        if n_overflow > 0:
            st.caption(f"Note: {n_overflow} trade(s) exceeded +500% and are grouped in the right-most bin.")

    # ------------------------------------------------------------------
    # Trade Ledger Table
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("4. Option Trade Ledger")

    lf1, lf2, lf3 = st.columns([1.5, 2, 2])
    with lf1:
        grp_filter = st.radio(
            "Group Filter",
            options=["All", "Top-50", "Control"],
            horizontal=True,
            key="p2_ledger_grp",
        )
    with lf2:
        ticker_q = st.text_input(
            "Filter by Ticker (comma-separated)",
            value="",
            key="p2_ledger_ticker",
        )
    with lf3:
        avail_q = sorted(work["calendar_quarter"].dropna().unique().tolist())
        q_filter = st.multiselect(
            "Filter by Calendar Quarter",
            options=avail_q,
            default=[],
            key="p2_ledger_quarter",
        )

    ledger = work.copy()
    if grp_filter == "Top-50":
        ledger = ledger[ledger["group"] == "top50"]
    elif grp_filter == "Control":
        ledger = ledger[ledger["group"] == "control"]

    if ticker_q.strip():
        wanted = {t.strip().upper() for t in ticker_q.split(",") if t.strip()}
        ledger = ledger[ledger["symbol"].isin(wanted)]

    if q_filter:
        ledger = ledger[ledger["calendar_quarter"].isin(q_filter)]

    ledger = ledger.sort_values(ret_pct_col, ascending=False).copy()
    ledger["group_label"] = ledger["group"].map({"top50": "Top-50", "control": "Control"})
    ledger["earnings_date_str"] = ledger["earnings_date"].dt.strftime("%Y-%m-%d")

    ledger_cols = [
        "symbol",
        "group_label",
        "calendar_quarter",
        "earnings_date_str",
        "timing",
        "strike_display",
        entry_px_col,
        exit_px_col,
        "entry_spread_pct_pp",
        "implied_move_pct",
        "im_to_median_ratio",
        "call_skew_25d_vp",
        "c2c_pct_pp",
        ret_pct_col,
        "trade_pnl",
    ]
    ledger_cols = [c for c in ledger_cols if c in ledger.columns]

    ledger_config = {
        "symbol": st.column_config.TextColumn("Ticker"),
        "group_label": st.column_config.TextColumn("Group"),
        "calendar_quarter": st.column_config.TextColumn("Quarter"),
        "earnings_date_str": st.column_config.TextColumn("Earnings Date"),
        "timing": st.column_config.TextColumn("Timing"),
        "strike_display": st.column_config.TextColumn("Strike"),
        entry_px_col: st.column_config.NumberColumn("Entry Px ($)", format="$%.2f"),
        exit_px_col: st.column_config.NumberColumn("Exit Px ($)", format="$%.2f"),
        "entry_spread_pct_pp": st.column_config.NumberColumn("Entry Spread", format="%.1f%%"),
        "implied_move_pct": st.column_config.NumberColumn("Implied Move", format="%.1f%%"),
        "im_to_median_ratio": st.column_config.NumberColumn("IM / 8Q Med", format="%.2fx"),
        "call_skew_25d_vp": st.column_config.NumberColumn("Call Skew 25d", format="%+.1f vp"),
        "c2c_pct_pp": st.column_config.NumberColumn("Realized C2C", format="%+.1f%%"),
        ret_pct_col: st.column_config.NumberColumn("Trade Return", format="%+.1f%%"),
        "trade_pnl": st.column_config.NumberColumn("Trade P&L", format="$%+,.0f"),
    }

    st.dataframe(
        ledger[ledger_cols],
        column_config=ledger_config,
        width="stretch",
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# App Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    st.title("📈 Post-Earnings Right-Tail Screener")
    st.caption(
        "Phase 1 stock-level right-tail validation & Phase 2 historical options backtest "
        "(ThetaData v3 EOD Greeks, realistic Ask-to-Bid slippage)."
    )

    try:
        raw_df = load_events(DEFAULT_EVENTS_PATH)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    phase1_cfg = render_phase1_sidebar(raw_df)

    tab_p1, tab_p2 = st.tabs(
        ["Phase 1: Stock Screener", "Phase 2: Options Backtest"]
    )

    with tab_p1:
        render_phase1_tab(raw_df, phase1_cfg)

    with tab_p2:
        render_phase2_tab(DEFAULT_OPTIONS_RESULTS_PATH)


if __name__ == "__main__":
    main()
