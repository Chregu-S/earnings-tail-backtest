"""
Shares-Only Multi-Week Post-Earnings Announcement Drift (PEAD) Backtester.

Part 1: Event-study diagnostics (signal & horizon discovery, strict anti-lookahead,
        ADV stratification for 5a, 5b Below 200-SMA, and 2b SUE Top 10%).
Part 2: Daily-marked compounded portfolio simulator testing Cohort 5b (Below 200-SMA)
        and Cohort 2b (SUE Top 10%) with configurable idle cash parking
        (SGOV, SPY, or lagged SPY/SGOV SMA200 switch), realistic slippage,
        exit bake-off, regime gating, IS/OOS splits, outlier sensitivity, and
        survivorship-bias audit.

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

    # Compute next_earnings_pre_date BEFORE filtering so we don't miss an upcoming binary event
    df = df.sort_values(["ticker", "earnings_date"]).reset_index(drop=True)
    df["next_earnings_pre_date"] = df.groupby("ticker")["pre_date"].shift(-1)

    mask = (
        (~df["timing_inferred"].fillna(True))
        & (df["prior_quarters_count"] >= min_quarters)
        & (df["adv_20d_dollar"] >= min_adv)
        & df["post_date"].notna()
        & df["open_post"].gt(0)
        & df["close_post"].gt(0)
    )
    df = df.loc[mask].copy().reset_index(drop=True)

    df["o2c_post_pct"] = (df["close_post"] / df["open_post"]) - 1.0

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

        vol_today = px["volume"].iat[idx] if "volume" in px.columns else np.nan
        adv_sh = px["adv_20d_shares"].iat[idx]
        if pd.notna(vol_today) and pd.notna(adv_sh) and adv_sh > 0:
            rel_vol_arr[i] = float(vol_today / adv_sh)

        s_idx = int(np.searchsorted(spy_dates, pdate, side="left"))
        if s_idx < len(spy_dates) and spy_dates[s_idx] == pdate:
            spy_regime_arr[i] = bool(spy_above[s_idx])
        else:
            continue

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

            if entry_close > 0:
                ret_c = (exit_close / entry_close) - 1.0
                spy_ret_c = (spy_exit_close / spy_entry_close) - 1.0
                fwd_c[h][i] = ret_c
                fwd_c_ex[h][i] = ret_c - spy_ret_c

            if (
                exit_idx >= idx + 1
                and pd.notna(entry_open_next)
                and entry_open_next > 0
                and pd.notna(spy_entry_open_next)
            ):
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

    # Trailing 4-quarter SUE cutoffs (strictly no full-sample lookahead)
    df = df.sort_values("post_date").reset_index(drop=True)
    quarters = sorted(df["calendar_quarter"].unique())
    q80_map: Dict[str, float] = {}
    q90_map: Dict[str, float] = {}
    for idx_q, q in enumerate(quarters):
        prior_qs = quarters[max(0, idx_q - 4):idx_q]
        if not prior_qs:
            q80_map[q] = np.nan
            q90_map[q] = np.nan
        else:
            hist_sue = df.loc[df["calendar_quarter"].isin(prior_qs), "eps_surprise_pct"].dropna()
            q80_map[q] = float(hist_sue.quantile(0.80)) if len(hist_sue) >= 50 else np.nan
            q90_map[q] = float(hist_sue.quantile(0.90)) if len(hist_sue) >= 50 else np.nan

    df["sue_q80_cutoff"] = df["calendar_quarter"].map(q80_map)
    df["sue_q90_cutoff"] = df["calendar_quarter"].map(q90_map)
    df["is_sue_top20"] = (df["eps_surprise_pct"] >= df["sue_q80_cutoff"]).astype(bool)
    df["is_sue_top10"] = (df["eps_surprise_pct"] >= df["sue_q90_cutoff"]).astype(bool)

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
    """Print Part 1 ADV Stratification for 5b (Below 200-SMA) and 2b (SUE Top 10%)."""
    two_factor_5 = (
        (pead_df["eps_surprise_pct"] >= 5.0)
        & (pead_df["c2c_pct"] >= 0.05)
        & (pead_df["o2c_post_pct"] >= 0.0)
    )
    mask_5b = two_factor_5 & (pead_df["dist_sma200"] <= 0)
    mask_2b = pead_df["is_sue_top10"]

    print("\n" + "=" * 110)
    print("PART 1A: LIQUIDITY / SIZE STRATIFICATION — 5b: 2F PEAD(5/5) + Below 200-SMA")
    print("=" * 110)
    adv_5b = [
        ("All (>= $5M)", mask_5b),
        ("$5M – $25M (Small/Mid)", mask_5b & pead_df["adv_20d_dollar"].between(5e6, 25e6, inclusive="left")),
        ("$25M – $100M (Mid)", mask_5b & pead_df["adv_20d_dollar"].between(25e6, 100e6, inclusive="left")),
        (">= $100M (Large/Mega)", mask_5b & (pead_df["adv_20d_dollar"] >= 100e6)),
    ]
    print(
        pd.DataFrame([_summarize_cohort(pead_df.loc[m], lbl) for lbl, m in adv_5b])
        .set_index("Cohort")
        .to_string(float_format=lambda x: f"{x:,.2f}")
    )

    print("\n" + "=" * 110)
    print("PART 1B: LIQUIDITY / SIZE STRATIFICATION — 2b: SUE Only (Trailing Top 10%)")
    print("=" * 110)
    adv_2b = [
        ("All (>= $5M)", mask_2b),
        ("$5M – $25M (Small/Mid)", mask_2b & pead_df["adv_20d_dollar"].between(5e6, 25e6, inclusive="left")),
        ("$25M – $100M (Mid)", mask_2b & pead_df["adv_20d_dollar"].between(25e6, 100e6, inclusive="left")),
        (">= $100M (Large/Mega)", mask_2b & (pead_df["adv_20d_dollar"] >= 100e6)),
    ]
    print(
        pd.DataFrame([_summarize_cohort(pead_df.loc[m], lbl) for lbl, m in adv_2b])
        .set_index("Cohort")
        .to_string(float_format=lambda x: f"{x:,.2f}")
    )

    print("\n" + "=" * 110)
    print("PART 1C: 2b (SUE Top 10%) SPLIT BY TREND REGIME (Above vs. Below 200-SMA)")
    print("=" * 110)
    trend_2b = [
        ("2b SUE Top10 + Above 200-SMA", mask_2b & (pead_df["dist_sma200"] > 0)),
        ("2b SUE Top10 + Below 200-SMA", mask_2b & (pead_df["dist_sma200"] <= 0)),
    ]
    print(
        pd.DataFrame([_summarize_cohort(pead_df.loc[m], lbl) for lbl, m in trend_2b])
        .set_index("Cohort")
        .to_string(float_format=lambda x: f"{x:,.2f}")
    )


# ---------------------------------------------------------------------------
# Part 2: Realistic Daily Portfolio Simulator
# ---------------------------------------------------------------------------

@dataclass
class SimConfig:
    name: str
    signal_mode: str = "two_factor_below_sma200"
    max_positions: int = 10
    hold_days: int = 60
    slippage_bps_per_side: float = 10.0
    regime_gated: bool = False
    exit_mode: str = "fixed"  # "fixed", "trail_12", "sma20"
    min_eps_surprise: float = 5.0
    min_c2c_pct: float = 0.05
    min_adv_dollar: float = 5_000_000.0
    rank_by: str = "c2c_pct"
    initial_capital: float = 100_000.0
    idle_mode: str = "sgov"         # "sgov", "spy", or "spy_sma200"
    idle_slippage_bps: float = 2.0  # ETF friction per side for SPY/SGOV switch & funding


@dataclass
class Position:
    ticker: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: float
    next_earnings_pre_date: Optional[pd.Timestamp]
    peak_close: float
    eps_surprise_pct: float = np.nan
    hold_days: int = 0
    pending_open_exit: bool = False
    exit_reason: str = ""


def _build_signal_mask(pead_df: pd.DataFrame, cfg: SimConfig) -> pd.Series:
    """Construct cohort selection mask for the requested signal_mode."""
    two_factor = (
        (pead_df["eps_surprise_pct"] >= cfg.min_eps_surprise)
        & (pead_df["c2c_pct"] >= cfg.min_c2c_pct)
        & (pead_df["o2c_post_pct"] >= 0.0)
    )

    if cfg.signal_mode == "two_factor_above_sma200":
        sig_mask = two_factor & (pead_df["dist_sma200"] > 0)
    elif cfg.signal_mode == "two_factor_below_sma200":
        sig_mask = two_factor & (pead_df["dist_sma200"] <= 0)
    elif cfg.signal_mode == "sue_top10":
        sig_mask = pead_df["is_sue_top10"]
    elif cfg.signal_mode == "sue_top10_below_sma200":
        sig_mask = pead_df["is_sue_top10"] & (pead_df["dist_sma200"] <= 0)
    elif cfg.signal_mode == "none":
        return pd.Series(False, index=pead_df.index)
    else:
        raise ValueError(f"Unknown signal_mode: {cfg.signal_mode}")

    sig_mask &= pead_df["adv_20d_dollar"] >= cfg.min_adv_dollar
    if cfg.regime_gated:
        sig_mask &= pead_df["spy_above_sma200"]
    return sig_mask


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
    - Idle cash earns SGOV, SPY, or strictly 1-day-lagged SPY/SGOV SMA200 switch return.
    - Trailing stop (12%) & SMA20 exits trigger at EOD and execute at NEXT DAY OPEN.
    - Fixed time & pre-next-earnings exits execute at EOD close.
    """
    sig_mask = _build_signal_mask(pead_df, cfg)
    signals = pead_df.loc[sig_mask].copy()

    if exclude_trade_keys:
        keys = list(zip(signals["ticker"], signals["post_date"]))
        signals = signals.loc[[k not in exclude_trade_keys for k in keys]].copy()

    signals_by_date: Dict[pd.Timestamp, pd.DataFrame] = {
        dt: grp.sort_values(cfg.rank_by, ascending=False, na_position="last")
        for dt, grp in signals.groupby("post_date")
    }

    start_dt = pead_df["post_date"].min()
    end_dt = min(spy_df["date"].max(), sgov_df["date"].max())
    cal_dates = spy_df.loc[(spy_df["date"] >= start_dt) & (spy_df["date"] <= end_dt), "date"].tolist()

    sgov_ret_map = sgov_df.set_index("date")["close"].pct_change().fillna(0.0).to_dict()
    spy_close_s = spy_df.set_index("date")["close"].astype(float)
    spy_ret_map = spy_close_s.pct_change().fillna(0.0).to_dict()
    # Strictly lagged by 1 trading day (no look-ahead): t-1 close vs. SMA200 governs day t idle return
    spy_sma200 = spy_close_s.rolling(200, min_periods=150).mean()
    spy_above_prev = (spy_close_s > spy_sma200).shift(1)
    spy_above_prev_map = {dt: bool(val) for dt, val in spy_above_prev.items() if pd.notna(val)}

    slip = cfg.slippage_bps_per_side / 10_000.0
    etf_slip = cfg.idle_slippage_bps / 10_000.0
    prev_idle_asset: Optional[str] = None

    cash = cfg.initial_capital
    positions: Dict[str, Position] = {}
    trades_log: List[dict] = []
    equity_rows: List[dict] = []

    for dt in cal_dates:
        # 1. Idle cash earns SGOV, SPY, or lagged SPY/SGOV SMA200 switch return
        if cfg.idle_mode == "sgov":
            target_idle = "SGOV"
            idle_ret = float(sgov_ret_map.get(dt, 0.0))
        elif cfg.idle_mode == "spy":
            target_idle = "SPY"
            idle_ret = float(spy_ret_map.get(dt, 0.0))
        elif cfg.idle_mode == "spy_sma200":
            if bool(spy_above_prev_map.get(dt, False)):
                target_idle = "SPY"
                idle_ret = float(spy_ret_map.get(dt, 0.0))
            else:
                target_idle = "SGOV"
                idle_ret = float(sgov_ret_map.get(dt, 0.0))
        else:
            raise ValueError(f"Unknown idle_mode: {cfg.idle_mode}")

        # Charge round-trip ETF switch cost when rotating SPY <-> SGOV
        if prev_idle_asset is not None and target_idle != prev_idle_asset:
            cash *= (1.0 - 2.0 * etf_slip)
        prev_idle_asset = target_idle

        cash *= (1.0 + idle_ret)

        # 2. Execute pending next-day-open exits (from prior EOD trailing stop / SMA20 trigger)
        for sym in list(positions.keys()):
            pos = positions[sym]
            if not pos.pending_open_exit:
                continue
            px = ohlcv_cache.get(sym)
            if px is None or dt not in px.index:
                continue
            exit_px = float(px.at[dt, "open"]) * (1.0 - slip)
            proceeds = pos.shares * exit_px
            cash += proceeds * (1.0 - etf_slip) if target_idle == "SPY" else proceeds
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
                    "eps_surprise_pct": pos.eps_surprise_pct,
                    "exit_reason": pos.exit_reason,
                }
            )
            del positions[sym]

        # 3. EOD: increment hold_days, check EOD exits & next-open triggers
        for sym in list(positions.keys()):
            pos = positions[sym]
            px = ohlcv_cache.get(sym)
            if px is None or dt not in px.index:
                continue

            pos.hold_days += 1
            close_px = float(px.at[dt, "close"])
            pos.peak_close = max(pos.peak_close, close_px)

            hit_pre_earn = pos.next_earnings_pre_date is not None and dt >= pos.next_earnings_pre_date
            hit_time = pos.hold_days >= cfg.hold_days

            if hit_pre_earn or hit_time:
                exit_px = close_px * (1.0 - slip)
                proceeds = pos.shares * exit_px
                cash += proceeds * (1.0 - etf_slip) if target_idle == "SPY" else proceeds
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
                        "eps_surprise_pct": pos.eps_surprise_pct,
                        "exit_reason": "pre_next_earnings" if hit_pre_earn else "time_exit",
                    }
                )
                del positions[sym]
                continue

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

                cost_mult = (1.0 + etf_slip) if target_idle == "SPY" else 1.0
                alloc = min(slot_budget, cash / cost_mult)
                if alloc < 100.0:
                    break

                entry_px = float(px.at[dt, "close"]) * (1.0 + slip)
                shares = alloc / entry_px
                cash -= alloc * cost_mult
                next_pre = srow.next_earnings_pre_date if pd.notna(srow.next_earnings_pre_date) else None
                eps_surp = float(srow.eps_surprise_pct) if pd.notna(srow.eps_surprise_pct) else np.nan

                positions[sym] = Position(
                    ticker=sym,
                    entry_date=dt,
                    entry_price=entry_px,
                    shares=shares,
                    next_earnings_pre_date=next_pre,
                    peak_close=float(px.at[dt, "close"]),
                    eps_surprise_pct=eps_surp,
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
    years = max((sub_eq["date"].iloc[-1] - sub_eq["date"].iloc[0]).days / 365.25, 1e-6)
    total_ret = (sub_eq["equity"].iloc[-1] / sub_eq["equity"].iloc[0]) - 1.0
    cagr = (1.0 + total_ret) ** (1.0 / years) - 1.0

    roll_max = sub_eq["equity"].cummax()
    max_dd = float(((sub_eq["equity"] / roll_max) - 1.0).min())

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
        "Days": len(sub_eq),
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
    """Run Part 2 portfolio bake-off focused on 5b, 2b, 2b+Below200, and idle-cash modes."""
    configs = [
        # --- Cohort 5b: 2F PEAD(5/5) + Below 200-SMA ---
        SimConfig("5b Below200 | 40d  | 10sl | Regime | 10bps", signal_mode="two_factor_below_sma200", max_positions=10, hold_days=40, exit_mode="fixed", regime_gated=True, rank_by="c2c_pct"),
        SimConfig("5b Below200 | 60d  | 10sl | Regime | 10bps", signal_mode="two_factor_below_sma200", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=True, rank_by="c2c_pct"),
        SimConfig("5b Below200 | 60d  | 10sl | Unfilt | 10bps", signal_mode="two_factor_below_sma200", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="c2c_pct"),
        SimConfig("5b Below200 | 60d  | 15sl | Unfilt | 10bps", signal_mode="two_factor_below_sma200", max_positions=15, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="c2c_pct"),
        SimConfig("5b Below200 | Tr12 | 10sl | Unfilt | 10bps", signal_mode="two_factor_below_sma200", max_positions=10, hold_days=60, exit_mode="trail_12", regime_gated=False, rank_by="c2c_pct"),
        SimConfig("5b Below200 | 60d  | 10sl | Unfilt | 25bps", signal_mode="two_factor_below_sma200", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="c2c_pct", slippage_bps_per_side=25.0),
        SimConfig("5b Below200 | 60d  | 10sl | Unfilt | $25M+", signal_mode="two_factor_below_sma200", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="c2c_pct", min_adv_dollar=25_000_000.0),

        # --- Cohort 2b: SUE Only (Trailing Top 10%) ---
        SimConfig("2b SUE10 (rk=SUE) | 40d  | 10sl | Regime", signal_mode="sue_top10", max_positions=10, hold_days=40, exit_mode="fixed", regime_gated=True, rank_by="eps_surprise_pct"),
        SimConfig("2b SUE10 (rk=SUE) | 60d  | 10sl | Regime", signal_mode="sue_top10", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=True, rank_by="eps_surprise_pct"),
        SimConfig("2b SUE10 (rk=SUE) | 60d  | 10sl | Unfilt", signal_mode="sue_top10", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="eps_surprise_pct"),
        SimConfig("2b SUE10 (rk=C2C) | 60d  | 10sl | Unfilt", signal_mode="sue_top10", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="c2c_pct"),
        SimConfig("2b SUE10 (rk=SUE) | 60d  | 15sl | Unfilt", signal_mode="sue_top10", max_positions=15, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="eps_surprise_pct"),
        SimConfig("2b SUE10 (rk=SUE) | Tr12 | 10sl | Unfilt", signal_mode="sue_top10", max_positions=10, hold_days=60, exit_mode="trail_12", regime_gated=False, rank_by="eps_surprise_pct"),
        SimConfig("2b SUE10 (rk=SUE) | 60d  | 10sl | 25bps",  signal_mode="sue_top10", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="eps_surprise_pct", slippage_bps_per_side=25.0),
        SimConfig("2b SUE10 (rk=SUE) | 60d  | 10sl | $25M+",  signal_mode="sue_top10", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="eps_surprise_pct", min_adv_dollar=25_000_000.0),

        # --- Reference: Previous 5a winner ---
        SimConfig("5a Above200 (ref) | Tr12 | 10sl | Regime", signal_mode="two_factor_above_sma200", max_positions=10, hold_days=60, exit_mode="trail_12", regime_gated=True, rank_by="c2c_pct"),

        # --- Untested Part 1C Winner: 2b (SUE Top 10%) + Below 200-SMA ---
        SimConfig("2b+Below200 (rk=C2C) | 40d | 10sl | Unfilt", signal_mode="sue_top10_below_sma200", max_positions=10, hold_days=40, exit_mode="fixed", regime_gated=False, rank_by="c2c_pct"),
        SimConfig("2b+Below200 (rk=C2C) | 60d | 10sl | Unfilt", signal_mode="sue_top10_below_sma200", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="c2c_pct"),
        SimConfig("2b+Below200 (rk=C2C) | 60d | 10sl | $25M+",  signal_mode="sue_top10_below_sma200", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="c2c_pct", min_adv_dollar=25_000_000.0),
        SimConfig("2b+Below200 (rk=C2C) | 60d | 15sl | $25M+",  signal_mode="sue_top10_below_sma200", max_positions=15, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="c2c_pct", min_adv_dollar=25_000_000.0),

        # --- Idle Cash Parking Tests: SGOV vs. SPY vs. SPY/SGOV SMA200 Switch ---
        SimConfig("5b Unfilt $25M+ | 60d | Idle: SGOV",    signal_mode="two_factor_below_sma200", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="c2c_pct", min_adv_dollar=25_000_000.0, idle_mode="sgov"),
        SimConfig("5b Unfilt $25M+ | 60d | Idle: SPY",     signal_mode="two_factor_below_sma200", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="c2c_pct", min_adv_dollar=25_000_000.0, idle_mode="spy"),
        SimConfig("5b Unfilt $25M+ | 60d | Idle: SPY/SMA", signal_mode="two_factor_below_sma200", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="c2c_pct", min_adv_dollar=25_000_000.0, idle_mode="spy_sma200"),

        SimConfig("5b Regime $25M+ | 60d | Idle: SGOV",    signal_mode="two_factor_below_sma200", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=True,  rank_by="c2c_pct", min_adv_dollar=25_000_000.0, idle_mode="sgov"),
        SimConfig("5b Regime $25M+ | 60d | Idle: SPY",     signal_mode="two_factor_below_sma200", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=True,  rank_by="c2c_pct", min_adv_dollar=25_000_000.0, idle_mode="spy"),
        SimConfig("5b Regime $25M+ | 60d | Idle: SPY/SMA", signal_mode="two_factor_below_sma200", max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=True,  rank_by="c2c_pct", min_adv_dollar=25_000_000.0, idle_mode="spy_sma200"),

        SimConfig("2b+Bel200 $25M+ | 60d | Idle: SGOV",    signal_mode="sue_top10_below_sma200",  max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="c2c_pct", min_adv_dollar=25_000_000.0, idle_mode="sgov"),
        SimConfig("2b+Bel200 $25M+ | 60d | Idle: SPY",     signal_mode="sue_top10_below_sma200",  max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="c2c_pct", min_adv_dollar=25_000_000.0, idle_mode="spy"),
        SimConfig("2b+Bel200 $25M+ | 60d | Idle: SPY/SMA", signal_mode="sue_top10_below_sma200",  max_positions=10, hold_days=60, exit_mode="fixed", regime_gated=False, rank_by="c2c_pct", min_adv_dollar=25_000_000.0, idle_mode="spy_sma200"),

        # --- 0-Trade Control: Pure SPY/SGOV SMA200 Switcher ---
        SimConfig("Bench: Pure SPY/SGOV SMA200 (0 tr)",    signal_mode="none", idle_mode="spy_sma200"),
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
    print("\n" + "=" * 124)
    print("PART 2A: PORTFOLIO SIMULATOR BAKE-OFF — 5b, 2b, 2b+Below200 & Idle Modes  [IS < 2025-01-01 | OOS >= 2025-01-01]")
    print("=" * 124)
    print(summary_df.to_string(float_format=lambda x: f"{x:,.2f}"))

    candidates = [
        r for r in summary_rows
        if not r["Strategy"].startswith(("Benchmark", "Bench:"))
        and "25bps" not in r["Strategy"]
        and "(ref)" not in r["Strategy"]
    ]
    winner_name = max(candidates, key=lambda r: r["Full Sharpe"] if pd.notna(r["Full Sharpe"]) else -999)["Strategy"]
    win_cfg, win_eq, win_tr = results_map[winner_name]

    win_tr.to_parquet(TRADES_OUT_PATH, index=False)
    win_eq.to_parquet(EQUITY_OUT_PATH, index=False)
    logger.info("Saved winning strategy (%s) to %s and %s", winner_name, TRADES_OUT_PATH, EQUITY_OUT_PATH)

    print("\n" + "=" * 124)
    print(f"PART 2B: YEAR-BY-YEAR BREAKDOWN — WINNER: {winner_name}")
    print("=" * 124)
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
                "Days": st_y["Days"],
                "PEAD CAGR%": st_y["CAGR%"],
                "SPY CAGR%": spy_y.get("CAGR%", np.nan),
                "QQQ CAGR%": qqq_y.get("CAGR%", np.nan),
                "PEAD MaxDD%": st_y["MaxDD%"],
                "PEAD Sharpe": st_y["Sharpe"],
                "Win%": st_y["Win%"],
                "AvgHold": st_y["AvgHold"],
                "AvgCash%": st_y["AvgCash%"],
                "Trades/Yr": st_y["Trades/Yr"],
            }
        )
    print(pd.DataFrame(y_rows).set_index("Year").to_string(float_format=lambda x: f"{x:,.2f}"))

    print("\n" + "=" * 124)
    print(f"PART 2C: OUTLIER SENSITIVITY & SUE DENOMINATOR CHECK — {winner_name}")
    print("=" * 124)
    if not win_tr.empty:
        top_trades = win_tr.sort_values("pnl_dollar", ascending=False)
        out_rows = [{"Variant": "Base Winner", **compute_perf_stats(win_eq, win_tr)}]
        for k in (3, 5):
            drop_keys = set(zip(top_trades.head(k)["ticker"], top_trades.head(k)["entry_date"]))
            eq_k, tr_k = simulate_portfolio(pead_df, ohlcv_cache, spy_df, sgov_df, win_cfg, exclude_trade_keys=drop_keys)
            out_rows.append({"Variant": f"Excl. Top {k} Winners", **compute_perf_stats(eq_k, tr_k)})
        print(pd.DataFrame(out_rows).set_index("Variant").to_string(float_format=lambda x: f"{x:,.2f}"))

        eps_s = win_tr["eps_surprise_pct"].dropna()
        if not eps_s.empty:
            print(
                f"\n  Trade EPS Surprise% — Median: {eps_s.median():,.1f}% | "
                f"95th pct: {eps_s.quantile(0.95):,.1f}% | Max: {eps_s.max():,.1f}%"
            )
            print(
                f"  Trade Net Return%   — Median: {100 * win_tr['net_return'].median():,.2f}% | "
                f"Best: {100 * win_tr['net_return'].max():,.2f}% | Worst: {100 * win_tr['net_return'].min():,.2f}%"
            )

    print("\n" + "=" * 124)
    print("PART 2D: SURVIVORSHIP BIAS & DATA COVERAGE AUDIT")
    print("=" * 124)
    print(f"  Date Coverage          : {min_dt.strftime('%Y-%m-%d')} to {sample_eq['date'].max().strftime('%Y-%m-%d')}")
    print(f"  Unique Tickers Cached  : {len(ohlcv_cache):,}")
    print("  Delisted Names Included: NO (Current S&P 1500 constituents scraped from Wikipedia)")
    print("  Note on 2022 Row       : Partial year (~7 trading days starting 2022-12-20); ignore annualized 2022 CAGR.")
    print("  Estimated CAGR Haircut : Roughly 1.5% to 3.0% / yr on raw CAGR for survivorship bias.")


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
