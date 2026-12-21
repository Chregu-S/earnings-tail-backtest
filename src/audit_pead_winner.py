"""
Forensic Audit for the PEAD 40d Winner: 2b+Below200 (rk=C2C) | 40d | 10sl | Unfilt.

Tests:
  1. Stress-test matrix: $25M+ / $100M+ ADV, 25 bps slippage, Next-Day Open entry,
     and 40d Idle Cash modes (SGOV vs. SPY vs. lagged SPY/SGOV SMA200).
  2. Year-by-year comparison: Base (SGOV) vs. Idle: SPY vs. $25M+ ADV vs. SPY.
  3. Trade ledger inspection: ADV breakdown, EPS-surprise denominator noise check,
     ticker concentration, and Top 10 Winners / Worst 10 Losers.

Run:
    python -m src.audit_pead_winner
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.pead_backtest import (
    DEFAULT_EVENTS_PATH,
    OOS_SPLIT_DATE,
    SimConfig,
    _benchmark_stats,
    _build_signal_mask,
    build_pead_event_table,
    compute_perf_stats,
    load_ohlcv_cache,
    load_or_fetch_benchmark,
    simulate_portfolio,
)

logger = logging.getLogger(__name__)


@dataclass
class OpenPosition:
    ticker: str
    signal_date: pd.Timestamp
    entry_date: pd.Timestamp
    entry_price: float
    shares: float
    next_earnings_pre_date: Optional[pd.Timestamp]
    eps_surprise_pct: float = np.nan
    hold_days: int = 0


def simulate_next_open_portfolio(
    pead_df: pd.DataFrame,
    ohlcv_cache: Dict[str, pd.DataFrame],
    spy_df: pd.DataFrame,
    sgov_df: pd.DataFrame,
    cfg: SimConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Conservative execution variant of simulate_portfolio:
    - Signal fires at EOD of post_date (t), entry executes at OPEN of next trading day (t+1).
    - Exits at EOD close of day (t + hold_days) or pre-next-earnings date.
    - Idle cash earns SGOV, SPY, or lagged SPY/SGOV SMA200 switch return.
    """
    sig_mask = _build_signal_mask(pead_df, cfg)
    signals = pead_df.loc[sig_mask].copy()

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
    spy_sma200 = spy_close_s.rolling(200, min_periods=150).mean()
    spy_above_prev = (spy_close_s > spy_sma200).shift(1)
    spy_above_prev_map = {dt: bool(val) for dt, val in spy_above_prev.items() if pd.notna(val)}

    slip = cfg.slippage_bps_per_side / 10_000.0
    etf_slip = cfg.idle_slippage_bps / 10_000.0
    prev_idle_asset: Optional[str] = None

    cash = cfg.initial_capital
    positions: Dict[str, OpenPosition] = {}
    pending_signals: Optional[pd.DataFrame] = None
    trades_log: List[dict] = []
    equity_rows: List[dict] = []

    for dt in cal_dates:
        # 1. Idle cash accrues daily return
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

        if prev_idle_asset is not None and target_idle != prev_idle_asset:
            cash *= (1.0 - 2.0 * etf_slip)
        prev_idle_asset = target_idle
        cash *= (1.0 + idle_ret)

        # 2. OPEN: Enter signals that fired at yesterday's post_date close
        if pending_signals is not None and len(positions) < cfg.max_positions:
            open_mkt_val = 0.0
            for s, pos in positions.items():
                px = ohlcv_cache.get(s)
                if px is not None and dt in px.index:
                    open_mkt_val += pos.shares * float(px.at[dt, "open"])
                else:
                    open_mkt_val += pos.shares * pos.entry_price
            slot_budget = (cash + open_mkt_val) / cfg.max_positions

            for srow in pending_signals.itertuples(index=False):
                if len(positions) >= cfg.max_positions:
                    break
                sym = srow.ticker
                if sym in positions or sym not in ohlcv_cache:
                    continue
                px = ohlcv_cache[sym]
                if dt not in px.index:
                    continue

                next_pre = srow.next_earnings_pre_date if pd.notna(srow.next_earnings_pre_date) else None
                if next_pre is not None and dt >= next_pre:
                    continue

                open_px = float(px.at[dt, "open"])
                if not np.isfinite(open_px) or open_px <= 0:
                    continue

                cost_mult = (1.0 + etf_slip) if target_idle == "SPY" else 1.0
                alloc = min(slot_budget, cash / cost_mult)
                if alloc < 100.0:
                    break

                entry_px = open_px * (1.0 + slip)
                shares = alloc / entry_px
                cash -= alloc * cost_mult
                eps_surp = float(srow.eps_surprise_pct) if pd.notna(srow.eps_surprise_pct) else np.nan

                positions[sym] = OpenPosition(
                    ticker=sym,
                    signal_date=srow.post_date,
                    entry_date=dt,
                    entry_price=entry_px,
                    shares=shares,
                    next_earnings_pre_date=next_pre,
                    eps_surprise_pct=eps_surp,
                    hold_days=0,
                )

        # 3. EOD: Increment hold_days and execute fixed-time or pre-earnings exits
        for sym in list(positions.keys()):
            pos = positions[sym]
            px = ohlcv_cache.get(sym)
            if px is None or dt not in px.index:
                continue

            pos.hold_days += 1
            hit_pre_earn = pos.next_earnings_pre_date is not None and dt >= pos.next_earnings_pre_date
            hit_time = pos.hold_days >= cfg.hold_days

            if hit_pre_earn or hit_time:
                exit_px = float(px.at[dt, "close"]) * (1.0 - slip)
                proceeds = pos.shares * exit_px
                cash += proceeds * (1.0 - etf_slip) if target_idle == "SPY" else proceeds
                ret = (exit_px / pos.entry_price) - 1.0
                trades_log.append(
                    {
                        "ticker": sym,
                        "signal_date": pos.signal_date,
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

        # 4. EOD: Queue today's post_date signals for tomorrow's open
        pending_signals = signals_by_date.get(dt, None)

        # 5. EOD mark-to-market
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

    return pd.DataFrame(equity_rows), pd.DataFrame(trades_log)


def run_audit(events_path: Path) -> None:
    if not events_path.exists():
        raise FileNotFoundError(f"Events file not found: {events_path}")

    events = pd.read_parquet(events_path)
    tickers = sorted(events["ticker"].dropna().unique().tolist())

    spy_df = load_or_fetch_benchmark("SPY")
    qqq_df = load_or_fetch_benchmark("QQQ")
    sgov_df = load_or_fetch_benchmark("SGOV")
    ohlcv_cache = load_ohlcv_cache(tickers)

    pead_df = build_pead_event_table(
        events=events,
        ohlcv_cache=ohlcv_cache,
        spy_df=spy_df,
        min_adv=5_000_000.0,
        min_quarters=4,
    )

    # ------------------------------------------------------------------
    # Audit 1: Stress-Test Matrix on 2b+Below200 | 40d | 10sl | Unfilt
    # ------------------------------------------------------------------
    specs = [
        ("1. Base Winner ($5M+ | 10bps | Close | SGOV)",       False, SimConfig("base",      signal_mode="sue_top10_below_sma200", max_positions=10, hold_days=40, slippage_bps_per_side=10.0, regime_gated=False, rank_by="c2c_pct", min_adv_dollar=5_000_000.0,   idle_mode="sgov")),
        ("2. Liquidity ($25M+ | 10bps | Close | SGOV)",        False, SimConfig("adv25",     signal_mode="sue_top10_below_sma200", max_positions=10, hold_days=40, slippage_bps_per_side=10.0, regime_gated=False, rank_by="c2c_pct", min_adv_dollar=25_000_000.0,  idle_mode="sgov")),
        ("3. Liquidity ($100M+ | 10bps | Close | SGOV)",       False, SimConfig("adv100",    signal_mode="sue_top10_below_sma200", max_positions=10, hold_days=40, slippage_bps_per_side=10.0, regime_gated=False, rank_by="c2c_pct", min_adv_dollar=100_000_000.0, idle_mode="sgov")),
        ("4. Slippage ($5M+ | 25bps | Close | SGOV)",          False, SimConfig("slip25",    signal_mode="sue_top10_below_sma200", max_positions=10, hold_days=40, slippage_bps_per_side=25.0, regime_gated=False, rank_by="c2c_pct", min_adv_dollar=5_000_000.0,   idle_mode="sgov")),
        ("5. Next-Day Open ($5M+ | 10bps | Open+1 | SGOV)",    True,  SimConfig("open5",     signal_mode="sue_top10_below_sma200", max_positions=10, hold_days=40, slippage_bps_per_side=10.0, regime_gated=False, rank_by="c2c_pct", min_adv_dollar=5_000_000.0,   idle_mode="sgov")),
        ("6. Harsh Stress ($25M+ | 25bps | Open+1 | SGOV)",    True,  SimConfig("harsh",     signal_mode="sue_top10_below_sma200", max_positions=10, hold_days=40, slippage_bps_per_side=25.0, regime_gated=False, rank_by="c2c_pct", min_adv_dollar=25_000_000.0,  idle_mode="sgov")),
        ("7. 40d Idle: SPY ($5M+ | 10bps | Close | SPY)",      False, SimConfig("idle_spy5", signal_mode="sue_top10_below_sma200", max_positions=10, hold_days=40, slippage_bps_per_side=10.0, regime_gated=False, rank_by="c2c_pct", min_adv_dollar=5_000_000.0,   idle_mode="spy")),
        ("8. 40d Idle: SPY/SMA ($5M+ | 10bps | Close)",        False, SimConfig("idle_sma5", signal_mode="sue_top10_below_sma200", max_positions=10, hold_days=40, slippage_bps_per_side=10.0, regime_gated=False, rank_by="c2c_pct", min_adv_dollar=5_000_000.0,   idle_mode="spy_sma200")),
        ("9. 40d Idle: SPY ($25M+ | 10bps | Close | SPY)",     False, SimConfig("idle_spy25",signal_mode="sue_top10_below_sma200", max_positions=10, hold_days=40, slippage_bps_per_side=10.0, regime_gated=False, rank_by="c2c_pct", min_adv_dollar=25_000_000.0,  idle_mode="spy")),
        ("10. 40d Idle: SPY/SMA ($25M+ | 10bps | Close)",      False, SimConfig("idle_sma25",signal_mode="sue_top10_below_sma200", max_positions=10, hold_days=40, slippage_bps_per_side=10.0, regime_gated=False, rank_by="c2c_pct", min_adv_dollar=25_000_000.0,  idle_mode="spy_sma200")),
        ("Bench: Pure SPY/SGOV SMA200 (0 trades)",             False, SimConfig("bench_sma", signal_mode="none", idle_mode="spy_sma200")),
    ]

    rows = []
    runs: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {}

    for label, use_open, cfg in specs:
        if use_open:
            eq, tr = simulate_next_open_portfolio(pead_df, ohlcv_cache, spy_df, sgov_df, cfg)
        else:
            eq, tr = simulate_portfolio(pead_df, ohlcv_cache, spy_df, sgov_df, cfg)
        runs[cfg.name] = (eq, tr)

        full_s = compute_perf_stats(eq, tr)
        is_s = compute_perf_stats(eq, tr, end_dt=OOS_SPLIT_DATE)
        oos_s = compute_perf_stats(eq, tr, start_dt=OOS_SPLIT_DATE)
        rows.append(
            {
                "Variant": label,
                "Full CAGR%": full_s.get("CAGR%", np.nan),
                "IS CAGR%": is_s.get("CAGR%", np.nan),
                "OOS CAGR%": oos_s.get("CAGR%", np.nan),
                "MaxDD%": full_s.get("MaxDD%", np.nan),
                "Full Sharpe": full_s.get("Sharpe", np.nan),
                "OOS Sharpe": oos_s.get("Sharpe", np.nan),
                "Win%": full_s.get("Win%", np.nan),
                "AvgIdle%": full_s.get("AvgCash%", np.nan),
                "Trades/Yr": full_s.get("Trades/Yr", np.nan),
            }
        )

    base_eq, base_tr = runs["base"]
    min_dt, max_dt = base_eq["date"].min(), base_eq["date"].max() + pd.Timedelta(days=1)

    for bname, bdf in [("Benchmark: SPY", spy_df), ("Benchmark: QQQ", qqq_df)]:
        bf = _benchmark_stats(bdf, min_dt, max_dt)
        bis = _benchmark_stats(bdf, min_dt, OOS_SPLIT_DATE)
        boos = _benchmark_stats(bdf, OOS_SPLIT_DATE, max_dt)
        rows.append(
            {
                "Variant": bname,
                "Full CAGR%": bf.get("CAGR%", np.nan),
                "IS CAGR%": bis.get("CAGR%", np.nan),
                "OOS CAGR%": boos.get("CAGR%", np.nan),
                "MaxDD%": bf.get("MaxDD%", np.nan),
                "Full Sharpe": bf.get("Sharpe", np.nan),
                "OOS Sharpe": boos.get("Sharpe", np.nan),
                "Win%": np.nan,
                "AvgIdle%": 0.0,
                "Trades/Yr": 0.0,
            }
        )

    print("\n" + "=" * 126)
    print("AUDIT 1: 40d WINNER STRESS-TEST MATRIX (2b SUE Top 10% + Below 200-SMA | rk=C2C | 10 Slots | Unfiltered)")
    print("=" * 126)
    print(pd.DataFrame(rows).set_index("Variant").to_string(float_format=lambda x: f"{x:,.2f}"))

    # ------------------------------------------------------------------
    # Audit 2: Year-by-Year Comparison (Base SGOV vs Idle:SPY vs $25M+ vs SPY)
    # ------------------------------------------------------------------
    print("\n" + "=" * 126)
    print("AUDIT 2: YEAR-BY-YEAR CAGR% & MAXDD% COMPARISON (2023–2026 Full Years)")
    print("=" * 126)
    y_rows = []
    for yr in [2023, 2024, 2025, 2026]:
        ys, ye = pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(f"{yr + 1}-01-01")
        s_base = compute_perf_stats(*runs["base"], start_dt=ys, end_dt=ye)
        s_spy5 = compute_perf_stats(*runs["idle_spy5"], start_dt=ys, end_dt=ye)
        s_a25 = compute_perf_stats(*runs["adv25"], start_dt=ys, end_dt=ye)
        s_spy25 = compute_perf_stats(*runs["idle_spy25"], start_dt=ys, end_dt=ye)
        s_bench = _benchmark_stats(spy_df, ys, ye)
        y_rows.append(
            {
                "Year": yr,
                "Base SGOV%": s_base.get("CAGR%", np.nan),
                "Idle SPY%": s_spy5.get("CAGR%", np.nan),
                "$25M+ SGOV%": s_a25.get("CAGR%", np.nan),
                "$25M+ SPY%": s_spy25.get("CAGR%", np.nan),
                "SPY Bench%": s_bench.get("CAGR%", np.nan),
                "Base DD%": s_base.get("MaxDD%", np.nan),
                "IdleSPY DD%": s_spy5.get("MaxDD%", np.nan),
                "SPY DD%": s_bench.get("MaxDD%", np.nan),
            }
        )
    print(pd.DataFrame(y_rows).set_index("Year").to_string(float_format=lambda x: f"{x:,.2f}"))

    # ------------------------------------------------------------------
    # Audit 3: Forensic Trade-Ledger Inspection (Base Winner)
    # ------------------------------------------------------------------
    meta_cols = pead_df[
        ["ticker", "post_date", "adv_20d_dollar", "c2c_pct", "dist_sma200", "drawdown_6m"]
    ].drop_duplicates(subset=["ticker", "post_date"])

    ledger = base_tr.merge(
        meta_cols,
        left_on=["ticker", "entry_date"],
        right_on=["ticker", "post_date"],
        how="left",
    )
    ledger["adv_m"] = ledger["adv_20d_dollar"] / 1e6
    ledger["ret_pct"] = ledger["net_return"] * 100.0
    ledger["c2c_pct_100"] = ledger["c2c_pct"] * 100.0
    ledger["dist_sma200_100"] = ledger["dist_sma200"] * 100.0

    print("\n" + "=" * 126)
    print("AUDIT 3A: EXECUTED TRADE LIQUIDITY & EPS-DENOMINATOR NOISE CHECK (Base Winner)")
    print("=" * 126)
    print(
        f"  Total Closed Trades : {len(ledger):,} across {ledger['ticker'].nunique():,} unique tickers "
        f"(Max repeats per ticker: {int(ledger['ticker'].value_counts().max())})"
    )
    print(
        f"  Executed Trade ADV  : Median ${ledger['adv_m'].median():,.1f}M | "
        f"25th pct ${ledger['adv_m'].quantile(0.25):,.1f}M | "
        f"75th pct ${ledger['adv_m'].quantile(0.75):,.1f}M"
    )

    adv_bins = [
        ("$5M – $25M (Small/Mid)", ledger["adv_m"].between(5, 25, inclusive="left")),
        ("$25M – $100M (Mid)",     ledger["adv_m"].between(25, 100, inclusive="left")),
        (">= $100M (Large/Mega)",  ledger["adv_m"] >= 100),
    ]
    adv_rows = []
    for lbl, m in adv_bins:
        sub = ledger.loc[m]
        adv_rows.append(
            {
                "ADV Bucket": lbl,
                "Trades": len(sub),
                "Share%": 100.0 * len(sub) / len(ledger) if len(ledger) else 0.0,
                "Mean Ret%": sub["ret_pct"].mean(),
                "Median Ret%": sub["ret_pct"].median(),
                "Win%": 100.0 * (sub["net_return"] > 0).mean() if len(sub) else np.nan,
                "Total PnL$": sub["pnl_dollar"].sum(),
            }
        )
    print("\n  Performance by Executed Trade Liquidity Bucket:")
    print(pd.DataFrame(adv_rows).set_index("ADV Bucket").to_string(float_format=lambda x: f"{x:,.2f}"))

    # Check whether extreme EPS surprise% (>200%, often tiny-denominator estimates) drives returns
    sue_bins = [
        ("Normal Beat (<= 200% EPS Surp)", ledger["eps_surprise_pct"] <= 200.0),
        ("Extreme Beat (> 200% EPS Surp)", ledger["eps_surprise_pct"] > 200.0),
    ]
    sue_rows = []
    for lbl, m in sue_bins:
        sub = ledger.loc[m]
        sue_rows.append(
            {
                "EPS Surprise Regime": lbl,
                "Trades": len(sub),
                "Share%": 100.0 * len(sub) / len(ledger) if len(ledger) else 0.0,
                "Mean Ret%": sub["ret_pct"].mean(),
                "Median Ret%": sub["ret_pct"].median(),
                "Win%": 100.0 * (sub["net_return"] > 0).mean() if len(sub) else np.nan,
                "Total PnL$": sub["pnl_dollar"].sum(),
            }
        )
    print("\n  Performance by EPS Surprise Denominator Regime:")
    print(pd.DataFrame(sue_rows).set_index("EPS Surprise Regime").to_string(float_format=lambda x: f"{x:,.2f}"))

    top_rep = ledger["ticker"].value_counts().head(8)
    print("\n  Most Frequently Traded Tickers:", ", ".join(f"{k} ({v}x)" for k, v in top_rep.items()))

    cols_show = [
        "ticker", "entry_date", "exit_date", "ret_pct", "pnl_dollar",
        "adv_m", "c2c_pct_100", "eps_surprise_pct", "dist_sma200_100", "exit_reason",
    ]
    rename_map = {
        "ret_pct": "NetRet%",
        "pnl_dollar": "PnL$",
        "adv_m": "ADV($M)",
        "c2c_pct_100": "Day1_C2C%",
        "eps_surprise_pct": "EPS_Surp%",
        "dist_sma200_100": "DistSMA200%",
    }

    print("\n" + "=" * 126)
    print("AUDIT 3B: TOP 10 WINNING TRADES (Base Winner)")
    print("=" * 126)
    top10 = ledger.sort_values("pnl_dollar", ascending=False).head(10)[cols_show].rename(columns=rename_map)
    print(top10.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    print("\n" + "=" * 126)
    print("AUDIT 3C: WORST 10 LOSING TRADES (Base Winner)")
    print("=" * 126)
    bot10 = ledger.sort_values("pnl_dollar", ascending=True).head(10)[cols_show].rename(columns=rename_map)
    print(bot10.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Forensic audit of the 40d PEAD winner.")
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS_PATH)
    args = parser.parse_args()
    run_audit(args.events)


if __name__ == "__main__":
    main()
