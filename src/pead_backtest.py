"""
Shares-Only Multi-Week Post-Earnings Announcement Drift (PEAD) Backtester.

Part 1: Event-study diagnostics (signal & horizon discovery, strict anti-lookahead).
Part 2: Daily-marked compounded portfolio simulator with SGOV idle cash yield,
        realistic slippage, exit bake-off, regime gating, IS/OOS splits,
        outlier sensitivity, and survivorship bias audit.

Run:
    python -m src.pead_backtest
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from tqdm import tqdm

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OHLCV_DIR = DATA_DIR / "raw" / "ohlcv"
DEFAULT_EVENTS_PATH = DATA_DIR / "events.parquet"
TRADES_OUT_PATH = DATA_DIR / "pead_trades.parquet"
EQUITY_OUT_PATH = DATA_DIR / "pead_equity.parquet"

HORIZONS = [5, 10, 20, 40, 60]
OOS_SPLIT_DATE = pd.Timestamp("2025-01-01")  # < 2025Q1 = IS, >= 2025Q1 = OOS


# ---------------------------------------------------------------------------
# Data Loading & Benchmark Caching
# ---------------------------------------------------------------------------

def load_or_fetch_benchmark(symbol: str, years: int = 6) -> pd.DataFrame:
    """Load benchmark OHLCV from local cache or fetch via yfinance if missing."""
    path = OHLCV_DIR / f"{symbol}.parquet"
    if path.exists():
        df = pd.read_parquet(path)
    else:
        logger.info("Benchmark %s not in local cache. Fetching via yfinance...", symbol)
        OHLCV_DIR.mkdir(parents=True, exist_ok=True)
        hist = yf.Ticker(symbol).history(period=f"{years}y", interval="1d", auto_adjust=True)
        if hist is None or hist.empty:
            raise RuntimeError(f"Failed to download benchmark {symbol} via yfinance.")
        df = hist.reset_index()
        df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
        df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None).dt.normalize()
        keep = [c for c in ["date", "open", "high", "low", "close", "volume"] if c in df.columns]
        df = df[keep].dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
        df["ticker"] = symbol
        df.to_parquet(path, index=False)

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    return df


def load_ohlcv_cache(tickers: List[str]) -> Dict[str, pd.DataFrame]:
    """Load cached daily OHLCV for required tickers and precompute SMA20 & 20d avg volume."""
    cache: Dict[str, pd.DataFrame] = {}
    for sym in tqdm(tickers, desc="Loading cached OHLCV", unit="ticker", leave=False):
        path = OHLCV_DIR / f"{sym}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        if df.empty or "date" not in df.columns or "close" not in df.columns:
            continue
        df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
        df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
        df["sma20"] = df["close"].astype(float).rolling(20, min_periods=15).mean()
        if "volume" in df.columns:
            df["adv_20d_shares"] = df["volume"].astype(float).shift(1).rolling(20, min_periods=15).mean()
        else:
            df["adv_20d_shares"] = np.nan
        cache[sym] = df.set_index("date", drop=False)
    return cache


# ---------------------------------------------------------------------------
# Part 1: Event-Study Diagnostics
# ---------------------------------------------------------------------------

def build_pead_event_table(
    events: pd.DataFrame,
    ohlcv_cache: Dict[str, pd.DataFrame],
    spy_df: pd.DataFrame,
    min_adv: float = 5_000_000.0,
    min_quarters: int = 4,
) -> pd.DataFrame:
    """
    Compute strict anti-lookahead PEAD features and forward returns (+5d..+60d)
    for both Close(post_date) and Open(post_date+1) entries, capped before next earnings.
    """
    df = events.copy()
    df["earnings_date"] = pd.to_datetime(df["earnings_date"]).astype("datetime64[ns]")
    df["pre_date"] = pd.to_datetime(df["pre_date"]).astype("datetime64[ns]")
    df["post_date"] = pd.to_datetime(df["post_date"]).astype("datetime64[ns]")

    # Compute next_earnings_pre_date BEFORE filtering so we never miss an upcoming binary event
    df = df.sort_values(["ticker", "earnings_date"]).reset_index(drop=True)
    df["next_earnings_pre_date"] = df.groupby("ticker")["pre_date"].shift(-1)

    # Apply Part 1 baseline filters
    mask = (
        (~df["timing_inferred"].fillna(True))
        & (df["prior_quarters_count"] >= min_quarters)
        & (df["adv_20d_dollar"] >= min_adv)
        & df["post_date"].notna()
        & df["open_post"].gt(0)
        & df["close_post"].gt(0)
    )
    df = df.loc[mask].copy().reset_index(drop=True)

    # Gap-held intraday metric (known at post_date close)
    df["o2c_post_pct"] = (df["close_post"] / df["open_post"]) - 1.0

    # Prepare SPY lookup for excess returns and regime filter (SPY > 200-SMA on post_date)
    spy = spy_df.copy().set_index("date")
    spy["sma200"] = spy["close"].rolling(200, min_periods=150).mean()
    spy["above_sma200"] = spy["close"] > spy["sma200"]
    spy_dates = spy.index.to_numpy()
    spy_close = spy["close"].to_numpy(dtype=float)
    spy_open = spy["open"].to_numpy(dtype=float)
    spy_above = spy["above_sma200"].to_numpy(dtype=bool)

    rel_vol_arr = np.full(len(df), np.nan, dtype=float)
    spy_regime_arr = np.full(len(df), False, dtype=bool)

    fwd_c = {h: np.full(len(df), np.nan, dtype=float) for h in HORIZONS}
    fwd_c_ex = {h: np.full(len(df), np.nan, dtype=float) for h in HORIZONS}
    fwd_o = {h: np.full(len(df), np.nan, dtype=float) for h in HORIZONS}
    fwd_o_ex = {h: np.full(len(df), np.nan, dtype=float) for h in HORIZONS}

    for i, row in enumerate(df.itertuples(index=False)):
        sym = row.ticker
        if sym not in ohlcv_cache:
            continue
        px = ohlcv_cache[sym]
        dates = px["date"].to_numpy()
        pdate = row.post_date.to_datetime64()
        idx = int(np.searchsorted(dates, pdate, side="left"))
        if idx >= len(dates) or dates[idx] != pdate:
            continue

        # Day-1 relative volume
        vol_today = px["volume"].iat[idx] if "volume" in px.columns else np.nan
        adv_sh = px["adv_20d_shares"].iat[idx]
        if pd.notna(vol_today) and pd.notna(adv_sh) and adv_sh > 0:
            rel_vol_arr[i] = float(vol_today / adv_sh)

        # SPY regime on post_date
        s_idx = int(np.searchsorted(spy_dates, pdate, side="left"))
        if s_idx < len(spy_dates) and spy_dates[s_idx] == pdate:
            spy_regime_arr[i] = bool(spy_above[s_idx])
        else:
            continue

        # Pre-next-earnings cap index
        next_pre = row.next_earnings_pre_date
        if pd.notna(next_pre):
            cap_idx = int(np.searchsorted(dates, next_pre.to_datetime64(), side="right")) - 1
        else:
            cap_idx = len(dates) - 1

        entry_close = float(px["close"].iat[idx])
        entry_open_next = float(px["open"].iat[idx + 1]) if (idx + 1) < len(dates) else np.nan
        spy_entry_close = spy_close[s_idx]
        spy_entry_open_next = spy_open[s_idx + 1] if (s_idx + 1) < len(spy_dates) else np.nan

        for h in HORIZONS:
            exit_idx = min(idx + h, cap_idx, len(dates) - 1)
            if exit_idx <= idx:
                continue
            exit_date = dates[exit_idx]
            exit_close = float(px["close"].iat[exit_idx])

            s_exit_idx = int(np.searchsorted(spy_dates, exit_date, side="left"))
            if s_exit_idx >= len(spy_dates) or spy_dates[s_exit_idx] != exit_date:
                continue
            spy_exit_close = spy_close[s_exit_idx]

            # Primary: Close(post_date) -> Close(exit)
            if entry_close > 0:
                ret_c = (exit_close / entry_close) - 1.0
                spy_ret_c = (spy_exit_close / spy_entry_close) - 1.0
                fwd_c[h][i] = ret_c
                fwd_c_ex[h][i] = ret_c - spy_ret_c

            # Conservative sensitivity: Open(post_date + 1) -> Close(exit)
            if exit_idx >= idx + 1 and pd.notna(entry_open_next) and entry_open_next > 0 and pd.notna(spy_entry_open_next):
                ret_o = (exit_close / entry_open_next) - 1.0
                spy_ret_o = (spy_exit_close / spy_entry_open_next) - 1.0
                fwd_o[h][i] = ret_o
                fwd_o_ex[h][i] = ret_o - spy_ret_o

    df["rel_vol_day1"] = rel_vol_arr
    df["spy_above_sma200"] = spy_regime_arr

    for h in HORIZONS:
        df[f"fwd_{h}d"] = fwd_c[h]
        df[f"fwd_{h}d_ex"] = fwd_c_ex[h]
        df[f"fwd_{h}d_open"] = fwd_o[h]
        df[f"fwd_{h}d_open_ex"] = fwd_o_ex[h]

    # Strictly expanding/trailing-quarter SUE cutoffs (no full-sample lookahead)
    df = df.sort_values("post_date").reset_index(drop=True)
    quarters = sorted(df["calendar_quarter"].unique())
    q80_map: Dict[str, float] = {}
    q90_map: Dict[str, float] = {}
    for idx_q, q in enumerate(quarters):
        prior_qs = quarters[max(0, idx_q - 4):idx_q]  # trailing 4 quarters
        if not prior_qs:
            q80_map[q] = np.nan
            q90_map[q] = np.nan
        else:
            hist_sue = df.loc[df["calendar_quarter"].isin(prior_qs), "eps_surprise_pct"].dropna()
            q80_map[q] = float(hist_sue.quantile(0.80)) if len(hist_sue) >= 50 else np.nan
            q90_map[q] = float(hist_sue.quantile(0.90)) if len(hist_sue) >= 50 else np.nan

    df["sue_q80_cutoff"] = df["calendar_quarter"].map(q80_map)
    df["sue_q90_cutoff"] = df["calendar_quarter"].map(q90_map)
    df["is_sue_top20"] = df["eps_surprise_pct"] >= df["sue_q80_cutoff"]
    df["is_sue_top10"] = df["eps_surprise_pct"] >= df["sue_q90_cutoff"]

    return df


def _summarize_cohort(sub: pd.DataFrame, name: str, suffix: str = "") -> dict:
    row = {"Cohort": name, "N": len(sub)}
    for h in HORIZONS:
        col = f"fwd_{h}d{suffix}"
        ex_col = f"fwd_{h}d{suffix}_ex"
        vals = sub[col].dropna()
        ex_vals = sub[ex_col].dropna()
        row[f"+{h}d Mean%"] = 100.0 * vals.mean() if len(vals) else np.nan
        row[f"+{h}d ExSPY%"] = 100.0 * ex_vals.mean() if len(ex_vals) else np.nan
    row["+40d Win%"] = 100.0 * (sub[f"fwd_40d{suffix}"].dropna() > 0).mean() if len(sub) else np.nan
    return row


def run_event_study(pead_df: pd.DataFrame) -> None:
    """Print Part 1 Signal Bake-Off, Next-Open Sensitivity, and ADV Stratification."""
    two_factor_5 = (
        (pead_df["eps_surprise_pct"] >= 5.0)
        & (pead_df["c2c_pct"] >= 0.05)
        & (pead_df["o2c_post_pct"] >= 0.0)
    )
    two_factor_10 = (
        (pead_df["eps_surprise_pct"] >= 10.0)
        & (pead_df["c2c_pct"] >= 0.08)
        & (pead_df["o2c_post_pct"] >= 0.0)
    )

    cohorts = [
        ("1. Baseline (All Qualifying)", pd.Series(True, index=pead_df.index)),
        ("2a. SUE Only (Trailing Top 20%)", pead_df["is_sue_top20"].fillna(False)),
        ("2b. SUE Only (Trailing Top 10%)", pead_df["is_sue_top10"].fillna(False)),
        ("3a. EAR Only (c2c >= +5%)", pead_df["c2c_pct"] >= 0.05),
        ("3b. EAR Only (c2c >= +10%)", pead_df["c2c_pct"] >= 0.10),
        ("4a. 2F PEAD (EPS>=5%, c2c>=5%, GapHeld)", two_factor_5),
        ("4b. 2F PEAD (EPS>=10%, c2c>=8%, GapHeld)", two_factor_10),
        ("5a. 2F PEAD(5/5) + Above 200-SMA", two_factor_5 & (pead_df["dist_sma200"] > 0)),
        ("5b. 2F PEAD(5/5) + Below 200-SMA", two_factor_5 & (pead_df["dist_sma200"] <= 0)),
        ("6.  2F PEAD(5/5) + Day1 RelVol >= 2.0x", two_factor_5 & (pead_df["rel_vol_day1"] >= 2.0)),
    ]

    print("\n" + "=" * 110)
    print("PART 1A: EVENT-STUDY SIGNAL BAKE-OFF (Entry: Close of post_date | Capped before next earnings)")
    print("=" * 110)
    rows_c = [_summarize_cohort(pead_df.loc[m], lbl, suffix="") for lbl, m in cohorts]
    print(pd.DataFrame(rows_c).set_index("Cohort").to_string(float_format=lambda x: f"{x:,.2f}"))

    print("\n" + "=" * 110)
    print("PART 1B: NEXT-DAY OPEN ENTRY SENSITIVITY (Entry: Open of post_date + 1)")
    print("=" * 110)
    rows_o = [_summarize_cohort(pead_df.loc[m], lbl, suffix="_open") for lbl, m in cohorts]
    print(pd.DataFrame(rows_o).set_index("Cohort").to_string(float_format=lambda x: f"{x:,.2f}"))

    print("\n" + "=" * 110)
    print("PART 1C: LIQUIDITY / SIZE STRATIFICATION — 2F PEAD(5/5) + Above 200-SMA")
    print("=" * 110)
    best_mask = two_factor_5 & (pead_df["dist_sma200"] > 0)
    adv_buckets = [
        ("$5M – $25M (Small/Mid)", best_mask & pead_df["adv_20d_dollar"].between(5e6, 25e6, inclusive="left")),
        ("$25M – $100M (Mid)", best_mask & pead_df["adv_20d_dollar"].between(25e6, 100e6, inclusive="left")),
        (">= $100M (Large/Mega)", best_mask & (pead_df["adv_20d_dollar"] >= 100e6)),
    ]
    rows_adv = [_summarize_cohort(pead_df.loc[m], lbl, suffix="") for lbl, m in adv_buckets]
    print(pd.DataFrame(rows_adv).set_index("Cohort").to_string(float_format=lambda x: f"{x:,.2f}"))


# ---------------------------------------------------------------------------
# Part 2: Realistic Daily Portfolio Simulator
# ---------------------------------------------------------------------------

@dataclass
class SimConfig:
    name: str
    max_positions: int = 10
    hold_days: int = 40
    slippage_bps_per_side: float = 10.0
    regime_gated: bool = True
    exit_mode: str = "fixed"  # "fixed", "trail_12", "sma20"
    min_eps_surprise: float = 5.0
    min_c2c_pct: float = 0.05
    require_above_sma200: bool = True
    min_adv_dollar: float = 5_000_000.0
    rank_by: str = "c2c_pct"
    initial_capital: float = 100_000.0


@dataclass
class Position:
    ticker: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: float
    planned_exit_date: pd.Timestamp
    next_earnings_pre_date: Optional[pd.Timestamp]
    peak_close: float
    hold_days: int = 0
    pending_open_exit: bool = False
    exit_reason: str = ""


def simulate_portfolio(
    pead_df: pd.DataFrame,
    ohlcv_cache: Dict[str, pd.DataFrame],
    spy_df: pd.DataFrame,
    sgov_df: pd.DataFrame,
    cfg: SimConfig,
    exclude_trade_keys: Optional[set] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Daily-marked compounded portfolio simulator.
    - Enters at Close(post_date) with slippage.
    - Idle cash earns daily SGOV total return.
    - Trailing stop (12%) & SMA20 exits trigger at EOD and execute at NEXT DAY OPEN.
    - Fixed time & pre-next-earnings exits execute at EOD close.
    """
    # Filter candidate signals
    sig_mask = (
        (pead_df["eps_surprise_pct"] >= cfg.min_eps_surprise)
        & (pead_df["c2c_pct"] >= cfg.min_c2c_pct)
        & (pead_df["o2c_post_pct"] >= 0.0)
        & (pead_df["adv_20d_dollar"] >= cfg.min_adv_dollar)
    )
    if cfg.require_above_sma200:
        sig_mask &= pead_df["dist_sma200"] > 0
    if cfg.regime_gated:
        sig_mask &= pead_df["spy_above_sma200"]

    signals = pead_df.loc[sig_mask].copy()
    if exclude_trade_keys:
        keys = list(zip(signals["ticker"], signals["post_date"]))
        signals = signals.loc[[k not in exclude_trade_keys for k in keys]].copy()

    # Group signals by post_date
    signals_by_date: Dict[pd.Timestamp, pd.DataFrame] = {
        dt: grp.sort_values(cfg.rank_by, ascending=False)
        for dt, grp in signals.groupby("post_date")
    }

    # Align trading calendar to SPY within events date span
    start_dt = pead_df["post_date"].min()
    end_dt = min(spy_df["date"].max(), sgov_df["date"].max())
    cal_dates = spy_df.loc[(spy_df["date"] >= start_dt) & (spy_df["date"] <= end_dt), "date"].tolist()

    sgov_ret_map = sgov_df.set_index("date")["close"].pct_change().fillna(0.0).to_dict()
    slip = cfg.slippage_bps_per_side / 10_000.0

    cash = cfg.initial_capital
    positions: Dict[str, Position] = {}
    trades_log: List[dict] = []
    equity_rows: List[dict] = []

    for dt in cal_dates:
        # 1. Idle cash earns daily SGOV return
        cash *= (1.0 + float(sgov_ret_map.get(dt, 0.0)))

        # 2. Execute any pending next-day-open exits (from prior EOD trailing stop / SMA20 trigger)
        for sym in list(positions.keys()):
            pos = positions[sym]
            if not pos.pending_open_exit:
                continue
            px = ohlcv_cache.get(sym)
            if px is None or dt not in px.index:
                continue
            exit_px = float(px.at[dt, "open"]) * (1.0 - slip)
            proceeds = pos.shares * exit_px
            cash += proceeds
            ret = (exit_px / pos.entry_price) - 1.0
            trades_log.append(
                {
                    "ticker": sym,
                    "entry_date": pos.entry_date,
                    "exit_date": dt,
                    "entry_price": pos.entry_price,
                    "exit_price": exit_px,
                    "net_return": ret,
                    "pnl_dollar": proceeds - (pos.shares * pos.entry_price),
                    "hold_days": pos.hold_days,
                    "exit_reason": pos.exit_reason,
                }
            )
            del positions[sym]

        # 3. EOD: increment hold_days, check EOD exits (pre-earnings, fixed time) & next-open triggers
        for sym in list(positions.keys()):
            pos = positions[sym]
            px = ohlcv_cache.get(sym)
            if px is None or dt not in px.index:
                continue

            pos.hold_days += 1
            close_px = float(px.at[dt, "close"])
            pos.peak_close = max(pos.peak_close, close_px)

            # Mandatory pre-next-earnings exit or fixed time exit -> execute at today's EOD close
            hit_pre_earn = pos.next_earnings_pre_date is not None and dt >= pos.next_earnings_pre_date
            hit_time = pos.hold_days >= cfg.hold_days

            if hit_pre_earn or hit_time:
                exit_px = close_px * (1.0 - slip)
                proceeds = pos.shares * exit_px
                cash += proceeds
                ret = (exit_px / pos.entry_price) - 1.0
                trades_log.append(
                    {
                        "ticker": sym,
                        "entry_date": pos.entry_date,
                        "exit_date": dt,
                        "entry_price": pos.entry_price,
                        "exit_price": exit_px,
                        "net_return": ret,
                        "pnl_dollar": proceeds - (pos.shares * pos.entry_price),
                        "hold_days": pos.hold_days,
                        "exit_reason": "pre_next_earnings" if hit_pre_earn else "time_exit",
                    }
                )
                del positions[sym]
                continue

            # Optional EOD triggers -> execute at NEXT trading day open
            if cfg.exit_mode == "trail_12" and close_px <= pos.peak_close * 0.88:
                pos.pending_open_exit = True
                pos.exit_reason = "trail_12_open"
            elif cfg.exit_mode == "sma20" and pos.hold_days >= 5:
                sma20 = px.at[dt, "sma20"]
                if pd.notna(sma20) and close_px < float(sma20):
                    pos.pending_open_exit = True
                    pos.exit_reason = "sma20_open"

        # 4. EOD: Enter new signals into open slots
        if dt in signals_by_date and len(positions) < cfg.max_positions:
            # Mark current equity for equal-weight slot sizing
            mkt_val = sum(
                pos.shares * float(ohlcv_cache[s].at[dt, "close"])
                for s, pos in positions.items()
                if s in ohlcv_cache and dt in ohlcv_cache[s].index
            )
            total_eq = cash + mkt_val
            slot_budget = total_eq / cfg.max_positions

            for srow in signals_by_date[dt].itertuples(index=False):
                if len(positions) >= cfg.max_positions:
                    break
                sym = srow.ticker
                if sym in positions or sym not in ohlcv_cache:
                    continue
                px = ohlcv_cache[sym]
                if dt not in px.index:
                    continue

                alloc = min(slot_budget, cash)
                if alloc < 100.0:
                    break

                entry_px = float(px.at[dt, "close"]) * (1.0 + slip)
                shares = alloc / entry_px
                cash -= alloc
                next_pre = srow.next_earnings_pre_date if pd.notna(srow.next_earnings_pre_date) else None

                positions[sym] = Position(
                    ticker=sym,
                    entry_date=dt,
                    entry_price=entry_px,
                    shares=shares,
                    planned_exit_date=dt,
                    next_earnings_pre_date=next_pre,
                    peak_close=float(px.at[dt, "close"]),
                    hold_days=0,
                )

        # 5. End-of-day mark-to-market
        pos_val = 0.0
        for s, pos in positions.items():
            px = ohlcv_cache.get(s)
            if px is not None and dt in px.index:
                pos_val += pos.shares * float(px.at[dt, "close"])
            else:
                pos_val += pos.shares * pos.entry_price

        total_equity = cash + pos_val
        equity_rows.append(
            {
                "date": dt,
                "equity": total_equity,
                "cash": cash,
                "cash_pct": cash / total_equity if total_equity > 0 else 1.0,
                "n_positions": len(positions),
            }
        )

    eq_df = pd.DataFrame(equity_rows)
    trades_df = pd.DataFrame(trades_log)
    return eq_df, trades_df


def compute_perf_stats(
    eq_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    start_dt: Optional[pd.Timestamp] = None,
    end_dt: Optional[pd.Timestamp] = None,
) -> dict:
    """Compute CAGR, MaxDD, Sharpe, Sortino, Win%, Avg Hold, Avg Cash%, Trades/Yr."""
    sub_eq = eq_df.copy()
    if start_dt is not None:
        sub_eq = sub_eq[sub_eq["date"] >= start_dt]
    if end_dt is not None:
        sub_eq = sub_eq[sub_eq["date"] < end_dt]

    if len(sub_eq) < 5:
        return {}

    rets = sub_eq["equity"].pct_change().dropna()
    n_days = len(sub_eq)
    years = max((sub_eq["date"].iloc[-1] - sub_eq["date"].iloc[0]).days / 365.25, 1e-6)
    total_ret = (sub_eq["equity"].iloc[-1] / sub_eq["equity"].iloc[0]) - 1.0
    cagr = (1.0 + total_ret) ** (1.0 / years) - 1.0

    roll_max = sub_eq["equity"].cummax()
    max_dd = float(((sub_eq["equity"] / roll_max) - 1.0).min())

    vol = float(rets.std() * np.sqrt(252.0))
    sharpe = float((rets.mean() * 252.0) / (rets.std() * np.sqrt(252.0))) if rets.std() > 0 else np.nan
    down_std = float(rets[rets < 0].std() * np.sqrt(252.0)) if (rets < 0).any() else np.nan
    sortino = float((rets.mean() * 252.0) / down_std) if pd.notna(down_std) and down_std > 0 else np.nan

    sub_tr = trades_df.copy()
    if not sub_tr.empty:
        if start_dt is not None:
            sub_tr = sub_tr[sub_tr["entry_date"] >= start_dt]
        if end_dt is not None:
            sub_tr = sub_tr[sub_tr["entry_date"] < end_dt]

    win_pct = 100.0 * float((sub_tr["net_return"] > 0).mean()) if not sub_tr.empty else np.nan
    avg_hold = float(sub_tr["hold_days"].mean()) if not sub_tr.empty else np.nan
    trades_yr = len(sub_tr) / years if years > 0 else 0.0
    avg_cash = 100.0 * float(sub_eq["cash_pct"].mean())

    return {
        "CAGR%": 100.0 * cagr,
        "MaxDD%": 100.0 * max_dd,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Win%": win_pct,
        "AvgHold": avg_hold,
        "AvgCash%": avg_cash,
        "Trades/Yr": trades_yr,
    }


def _benchmark_stats(bench_df: pd.DataFrame, start_dt: pd.Timestamp, end_dt: pd.Timestamp) -> dict:
    sub = bench_df[(bench_df["date"] >= start_dt) & (bench_df["date"] < end_dt)].copy()
    if len(sub) < 5:
        return {}
    sub["equity"] = sub["close"]
    sub["cash_pct"] = 0.0
    return compute_perf_stats(sub, pd.DataFrame())


def run_portfolio_bakeoff(
    pead_df: pd.DataFrame,
    ohlcv_cache: Dict[str, pd.DataFrame],
    spy_df: pd.DataFrame,
    qqq_df: pd.DataFrame,
    sgov_df: pd.DataFrame,
) -> None:
    """Run Part 2 portfolio bake-off, IS/OOS validation, year-by-year, and outlier checks."""
    configs = [
        SimConfig("Fixed 20d | 10 slots | Regime | 10bps", max_positions=10, hold_days=20, exit_mode="fixed", regime_gated=True),
        SimConfig("Fixed 40d | 10 slots | Regime | 10bps", max_positions=10, hold_days=40, exit_mode="fixed", regime_gated=True),
        SimConfig("Fixed 60d | 10 slots | Regime | 10bps", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=True),
        SimConfig("Fixed 40d | 15 slots | Regime | 10bps", max_positions=15, hold_days=40, exit_mode="fixed", regime_gated=True),
        SimConfig("Fixed 40d | 10 slots | Unfiltered",    max_positions=10, hold_days=40, exit_mode="fixed", regime_gated=False),
        SimConfig("Trail 12% | 10 slots | Regime | 10bps", max_positions=10, hold_days=60, exit_mode="trail_12", regime_gated=True),
        SimConfig("SMA20 >5d | 10 slots | Regime | 10bps", max_positions=10, hold_days=60, exit_mode="sma20", regime_gated=True),
        SimConfig("Fixed 40d | 10 slots | 25bps Stress",   max_positions=10, hold_days=40, exit_mode="fixed", regime_gated=True, slippage_bps_per_side=25.0),
    ]

    summary_rows = []
    results_map: Dict[str, Tuple[SimConfig, pd.DataFrame, pd.DataFrame]] = {}

    for cfg in configs:
        eq, tr = simulate_portfolio(pead_df, ohlcv_cache, spy_df, sgov_df, cfg)
        results_map[cfg.name] = (cfg, eq, tr)

        full_s = compute_perf_stats(eq, tr)
        is_s = compute_perf_stats(eq, tr, end_dt=OOS_SPLIT_DATE)
        oos_s = compute_perf_stats(eq, tr, start_dt=OOS_SPLIT_DATE)

        summary_rows.append(
            {
                "Strategy": cfg.name,
                "Full CAGR%": full_s.get("CAGR%", np.nan),
                "IS CAGR%": is_s.get("CAGR%", np.nan),
                "OOS CAGR%": oos_s.get("CAGR%", np.nan),
                "Full MaxDD%": full_s.get("MaxDD%", np.nan),
                "Full Sharpe": full_s.get("Sharpe", np.nan),
                "OOS Sharpe": oos_s.get("Sharpe", np.nan),
                "Win%": full_s.get("Win%", np.nan),
                "AvgCash%": full_s.get("AvgCash%", np.nan),
                "Trades/Yr": full_s.get("Trades/Yr", np.nan),
            }
        )

    # Add SPY & QQQ benchmarks over exact same date span
    sample_eq = next(iter(results_map.values()))[1]
    min_dt, max_dt = sample_eq["date"].min(), sample_eq["date"].max() + pd.Timedelta(days=1)

    for bname, bdf in [("Benchmark: SPY", spy_df), ("Benchmark: QQQ", qqq_df)]:
        bf = _benchmark_stats(bdf, min_dt, max_dt)
        bis = _benchmark_stats(bdf, min_dt, OOS_SPLIT_DATE)
        boos = _benchmark_stats(bdf, OOS_SPLIT_DATE, max_dt)
        summary_rows.append(
            {
                "Strategy": bname,
                "Full CAGR%": bf.get("CAGR%", np.nan),
                "IS CAGR%": bis.get("CAGR%", np.nan),
                "OOS CAGR%": boos.get("CAGR%", np.nan),
                "Full MaxDD%": bf.get("MaxDD%", np.nan),
                "Full Sharpe": bf.get("Sharpe", np.nan),
                "OOS Sharpe": boos.get("Sharpe", np.nan),
                "Win%": np.nan,
                "AvgCash%": 0.0,
                "Trades/Yr": 0.0,
            }
        )

    summary_df = pd.DataFrame(summary_rows).set_index("Strategy")
    print("\n" + "=" * 120)
    print("PART 2A: PORTFOLIO SIMULATOR BAKE-OFF (IS: < 2025-01-01 | OOS: >= 2025-01-01 | Idle Cash: SGOV)")
    print("=" * 120)
    print(summary_df.to_string(float_format=lambda x: f"{x:,.2f}"))

    # Select winning strategy (highest Full Sharpe among 10bps non-stress configs)
    candidates = [r for r in summary_rows if not r["Strategy"].startswith("Benchmark") and "25bps" not in r["Strategy"]]
    winner_name = max(candidates, key=lambda r: r["Full Sharpe"] if pd.notna(r["Full Sharpe"]) else -999)["Strategy"]
    win_cfg, win_eq, win_tr = results_map[winner_name]

    # Save winning ledger & equity curve
    win_tr.to_parquet(TRADES_OUT_PATH, index=False)
    win_eq.to_parquet(EQUITY_OUT_PATH, index=False)
    logger.info("Saved winning strategy (%s) to %s and %s", winner_name, TRADES_OUT_PATH, EQUITY_OUT_PATH)

    # Year-by-year breakdown
    print("\n" + "=" * 120)
    print(f"PART 2B: YEAR-BY-YEAR BREAKDOWN — WINNER: {winner_name}")
    print("=" * 120)
    years = sorted(win_eq["date"].dt.year.unique())
    y_rows = []
    for yr in years:
        y_start = pd.Timestamp(f"{yr}-01-01")
        y_end = pd.Timestamp(f"{yr + 1}-01-01")
        st_y = compute_perf_stats(win_eq, win_tr, start_dt=y_start, end_dt=y_end)
        spy_y = _benchmark_stats(spy_df, y_start, y_end)
        qqq_y = _benchmark_stats(qqq_df, y_start, y_end)
        if not st_y:
            continue
        y_rows.append(
            {
                "Year": yr,
                "PEAD CAGR%": st_y["CAGR%"],
                "SPY CAGR%": spy_y.get("CAGR%", np.nan),
                "QQQ CAGR%": qqq_y.get("CAGR%", np.nan),
                "PEAD MaxDD%": st_y["MaxDD%"],
                "PEAD Sharpe": st_y["Sharpe"],
                "PEAD Sortino": st_y["Sortino"],
                "Win%": st_y["Win%"],
                "AvgHold": st_y["AvgHold"],
                "AvgCash%": st_y["AvgCash%"],
                "Trades/Yr": st_y["Trades/Yr"],
            }
        )
    print(pd.DataFrame(y_rows).set_index("Year").to_string(float_format=lambda x: f"{x:,.2f}"))

    # Outlier Sensitivity (remove Top 3 and Top 5 winning trades)
    print("\n" + "=" * 120)
    print(f"PART 2C: OUTLIER SENSITIVITY — {winner_name}")
    print("=" * 120)
    top_trades = win_tr.sort_values("pnl_dollar", ascending=False)
    out_rows = [{"Variant": "Base Winner", **compute_perf_stats(win_eq, win_tr)}]
    for k in (3, 5):
        drop_keys = set(zip(top_trades.head(k)["ticker"], top_trades.head(k)["entry_date"]))
        eq_k, tr_k = simulate_portfolio(pead_df, ohlcv_cache, spy_df, sgov_df, win_cfg, exclude_trade_keys=drop_keys)
        out_rows.append({"Variant": f"Excl. Top {k} Winners", **compute_perf_stats(eq_k, tr_k)})
    print(pd.DataFrame(out_rows).set_index("Variant").to_string(float_format=lambda x: f"{x:,.2f}"))

    # Survivorship Bias Audit
    print("\n" + "=" * 120)
    print("PART 2D: SURVIVORSHIP BIAS & DATA COVERAGE AUDIT")
    print("=" * 120)
    print(f"  Date Coverage          : {min_dt.strftime('%Y-%m-%d')} to {sample_eq['date'].max().strftime('%Y-%m-%d')}")
    print(f"  Unique Tickers Cached  : {len(ohlcv_cache):,}")
    print("  Delisted Names Included: NO (Current S&P 1500 constituents scraped from Wikipedia)")
    print("  Estimated CAGR Haircut : Subtract ~1.5% to 3.0% / yr from raw CAGR to account for survivorship bias.")
    print("                           (Note: PEAD only buys positive-surprise winners above 200-SMA, so survivorship")
    print("                            bias is lower than in beaten-down value strategies, but still non-zero.)")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run Shares-Only PEAD Event Study & Portfolio Backtest.")
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS_PATH)
    parser.add_argument("--min-adv", type=float, default=5_000_000.0)
    parser.add_argument("--min-quarters", type=int, default=4)
    args = parser.parse_args()

    if not args.events.exists():
        raise FileNotFoundError(f"Events file not found: {args.events}. Run `python -m src.features` first.")

    events = pd.read_parquet(args.events)
    tickers = sorted(events["ticker"].dropna().unique().tolist())

    spy_df = load_or_fetch_benchmark("SPY")
    qqq_df = load_or_fetch_benchmark("QQQ")
    sgov_df = load_or_fetch_benchmark("SGOV")
    ohlcv_cache = load_ohlcv_cache(tickers)

    pead_df = build_pead_event_table(
        events=events,
        ohlcv_cache=ohlcv_cache,
        spy_df=spy_df,
        min_adv=args.min_adv,
        min_quarters=args.min_quarters,
    )

    run_event_study(pead_df)
    run_portfolio_bakeoff(pead_df, ohlcv_cache, spy_df, qqq_df, sgov_df)


if __name__ == "__main__":
    main()
