#!/usr/bin/env python3
"""Phase 2 Pivot Diagnostics: Go / No-Go evaluation across 3 data-backed pivots.

Runs directly on existing Parquet artifacts (no new ThetaData downloads):
  - Audit 0: Control-group long-call outlier sensitivity (strip top-K winners)
  - Pivot 1: Bull Put Credit Spreads (defined-risk short vol + bullish drift)
  - Pivot 2: Matched-Strike Put-Call IV Spread (options-implied informed flow)
  - Pivot 3: Full 2021-2026 Stock-Only Top-50 Audit (IS vs OOS + Day-1 post-gap drift)

Usage:
    python src/options_pivot_diag.py
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REALISTIC_SLIP_FRAC = 0.35
MIN_ADV_20D_DOLLAR = 25_000_000.0
MIN_PRIOR_QUARTERS = 4
TOP_K_PER_QUARTER = 50
OOS_START_QUARTER = "2025Q1"

PUT_SPREAD_SPECS: tuple[tuple[str, str, float, float], ...] = (
    ("P1_25_10d_put_spread", "P1: 25/10d Bull Put Spread", -0.25, -0.10),
    ("P2_30_15d_put_spread", "P2: 30/15d Bull Put Spread", -0.30, -0.15),
)
SLIPPAGE_MODES: tuple[str, ...] = ("mid_to_mid", "realistic", "worst_case")

LOG = logging.getLogger("options_pivot_diag")


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )


def atomic_write_parquet(df: pd.DataFrame, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.stem}.{uuid4().hex}.parquet.tmp"
    try:
        df.to_parquet(tmp_path, index=False, engine="pyarrow", compression="snappy")
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def safe_float(val: Any) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def fmt_num(val: float, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val:{fmt}}{suffix}"


def fmt_money(val: float) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val:+,.0f}"


def normalize_right(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip().str.upper()
    out = pd.Series(pd.NA, index=series.index, dtype="string")
    out = out.mask(s.str.startswith("C", na=False), "CALL")
    out = out.mask(s.str.startswith("P", na=False), "PUT")
    return out


def parse_date_str(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        dt = pd.to_datetime(series, errors="coerce")
        if dt.dt.tz is not None:
            dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
        return dt.dt.strftime("%Y-%m-%d").astype("string")

    s = series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    dt = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    compact = s.str.fullmatch(r"\d{8}").fillna(False).to_numpy(dtype=bool)
    if compact.any():
        dt.iloc[compact] = pd.to_datetime(s.iloc[compact], format="%Y%m%d", errors="coerce")
    other = (~compact) & s.notna().to_numpy(dtype=bool) & (s != "").fillna(False).to_numpy(dtype=bool)
    if other.any():
        parsed = pd.to_datetime(s.iloc[other], errors="coerce")
        if pd.api.types.is_datetime64_any_dtype(parsed) and parsed.dt.tz is not None:
            parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
        dt.iloc[other] = pd.to_datetime(parsed, errors="coerce")
    return dt.dt.strftime("%Y-%m-%d").astype("string")


def one_sample_t_stat(series: pd.Series) -> tuple[float, float]:
    """Return (t_stat, two_sided_p_approx) for H0: mean == 0."""
    x = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 3:
        return float("nan"), float("nan")
    sd = float(np.std(x, ddof=1))
    if sd <= 0.0:
        return float("nan"), float("nan")
    t_val = float(np.mean(x)) / (sd / math.sqrt(n))
    p_val = math.erfc(abs(t_val) / math.sqrt(2.0))
    return t_val, p_val


def welch_two_sample_t(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    """Return (welch_t_stat, two_sided_p_approx) for H0: mean(a) == mean(b)."""
    xa = pd.to_numeric(a, errors="coerce").dropna().to_numpy(dtype=float)
    xb = pd.to_numeric(b, errors="coerce").dropna().to_numpy(dtype=float)
    if len(xa) < 3 or len(xb) < 3:
        return float("nan"), float("nan")
    v1 = float(np.var(xa, ddof=1))
    v2 = float(np.var(xb, ddof=1))
    se = math.sqrt(v1 / len(xa) + v2 / len(xb))
    if se <= 0.0:
        return float("nan"), float("nan")
    t_val = float(np.mean(xa) - np.mean(xb)) / se
    p_val = math.erfc(abs(t_val) / math.sqrt(2.0))
    return t_val, p_val


def compute_spread_pct(bid: float, ask: float) -> float:
    if not (math.isfinite(bid) and math.isfinite(ask)):
        return float("nan")
    mid = 0.5 * (bid + ask)
    if mid <= 0.0:
        return float("inf")
    return (ask - bid) / mid


def contract_quote_ok(bid: float, ask: float, max_spread_pct: float) -> bool:
    if not (math.isfinite(bid) and math.isfinite(ask)):
        return False
    if bid <= 0.0 or ask <= 0.0 or ask < bid:
        return False
    sp = compute_spread_pct(bid, ask)
    return math.isfinite(sp) and (sp <= max_spread_pct)


def normalize_pct_series(series: pd.Series) -> pd.Series:
    """Return values in percentage points (e.g. +5.0 for +5%)."""
    num = pd.to_numeric(series, errors="coerce")
    clean = num.dropna()
    if clean.empty:
        return num
    scale = 100.0 if float(clean.abs().median()) < 1.0 else 1.0
    return num * scale


# ---------------------------------------------------------------------------
# Audit 0: Control Long-Call Outlier Sensitivity
# ---------------------------------------------------------------------------


def run_control_outlier_audit(results_path: Path, risk_per_trade: float) -> None:
    print("\n" + "=" * 106)
    print("AUDIT 0: CONTROL-GROUP LONG-CALL OUTLIER SENSITIVITY (IS THE CONTROL '+' REAL OR 2-3 LOTTERY TICKETS?)")
    print("=" * 106)

    if not results_path.exists():
        print(f"  Skipped: {results_path} not found.")
        return

    res = pd.read_parquet(results_path)
    for sp_cap in (0.25, 0.20):
        print(f"\n--- Liquidity Gate: bid>0, ask>0, entry_spread_pct <= {int(sp_cap*100)}% | REALISTIC execution ---")
        header = (
            f"{'Strategy':<18} {'Group':<8} {'N':>4} {'All Mean%':>10} {'Excl Top1':>10} "
            f"{'Excl Top2':>10} {'Excl Top3':>10} {'Top 3 Winners (Ticker: Ret%)'}"
        )
        print(header)
        print("-" * len(header))

        for strat_key, strat_lbl in (("A_25d_call", "A: 25d Call"), ("B_15d_call", "B: 15d Call")):
            sub_s = res.loc[
                (res["strategy"] == strat_key)
                & (res["entry_bid_long"] > 0.0)
                & (res["entry_ask_long"] > 0.0)
                & (res["entry_spread_pct"] <= sp_cap)
                & res["ret_pct_realistic"].notna()
            ]
            for grp_key, grp_lbl in (("top50", "Top-50"), ("control", "Control")):
                sub = sub_s.loc[sub_s["group"] == grp_key].sort_values(
                    "ret_pct_realistic", ascending=False
                )
                n = len(sub)
                if n == 0:
                    continue
                vals = sub["ret_pct_realistic"].to_numpy(dtype=float)
                m0 = float(np.mean(vals))
                m1 = float(np.mean(vals[1:])) if n > 1 else float("nan")
                m2 = float(np.mean(vals[2:])) if n > 2 else float("nan")
                m3 = float(np.mean(vals[3:])) if n > 3 else float("nan")

                top3 = [
                    f"{r['symbol']}({r['calendar_quarter']}):{r['ret_pct_realistic']:+.0f}%"
                    for _, r in sub.head(3).iterrows()
                ]
                print(
                    f"{strat_lbl:<18} {grp_lbl:<8} {n:>4d} {fmt_num(m0, '+.1f', '%'):>10} "
                    f"{fmt_num(m1, '+.1f', '%'):>10} {fmt_num(m2, '+.1f', '%'):>10} "
                    f"{fmt_num(m3, '+.1f', '%'):>10} {', '.join(top3)}"
                )


# ---------------------------------------------------------------------------
# Pivot 1: Bull Put Credit Spreads (Short Vol + Bullish Drift)
# ---------------------------------------------------------------------------


def select_put_by_delta(
    puts_entry: pd.DataFrame,
    target_delta: float,
    max_strike_exclusive: float | None = None,
) -> pd.Series | None:
    """Select put contract on entry_date closest to negative target_delta."""
    cand = puts_entry.loc[
        puts_entry["delta"].notna()
        & (puts_entry["delta"] < 0.0)
        & (puts_entry["delta"] > -1.0)
        & puts_entry["ask"].notna()
        & (puts_entry["ask"] > 0.0)
        & puts_entry["bid"].notna()
        & (puts_entry["bid"] >= 0.0)
    ].copy()
    if max_strike_exclusive is not None:
        cand = cand.loc[cand["strike_key"] < max_strike_exclusive]
    if cand.empty:
        return None

    cand["_delta_err"] = (cand["delta"] - target_delta).abs()
    cand["_spread_tmp"] = (cand["ask"] - cand["bid"]) / (0.5 * (cand["bid"] + cand["ask"]))
    cand = cand.sort_values(
        by=["_delta_err", "_spread_tmp", "strike_key"],
        ascending=[True, True, False],
    )
    return cand.iloc[0]


def value_put_on_exit(
    exit_lookup: dict[tuple[str, float], pd.Series],
    exp_key: str,
    strike_key: float,
    underlying_exit: float,
) -> dict[str, Any]:
    """Match exact (expiration, strike) on exit_date; fallback to put intrinsic max(0, K - S)."""
    intrinsic = (
        max(0.0, strike_key - underlying_exit)
        if math.isfinite(underlying_exit) and math.isfinite(strike_key)
        else float("nan")
    )

    row = exit_lookup.get((exp_key, strike_key))
    if row is None:
        return {
            "exit_bid": intrinsic,
            "exit_ask": intrinsic,
            "exit_mid": intrinsic,
            "exit_intrinsic": intrinsic,
            "exit_source": "intrinsic_missing_quote",
        }

    bid = safe_float(row["bid"])
    ask = safe_float(row["ask"])
    if not (math.isfinite(bid) and math.isfinite(ask)) or bid < 0.0 or ask <= 0.0 or ask < bid:
        return {
            "exit_bid": intrinsic,
            "exit_ask": intrinsic,
            "exit_mid": intrinsic,
            "exit_intrinsic": intrinsic,
            "exit_source": "intrinsic_zero_or_bad_quote",
        }

    if bid == 0.0 and math.isfinite(intrinsic) and intrinsic > 0.05:
        adj_bid = intrinsic
        adj_ask = max(ask, intrinsic)
        return {
            "exit_bid": adj_bid,
            "exit_ask": adj_ask,
            "exit_mid": 0.5 * (adj_bid + adj_ask),
            "exit_intrinsic": intrinsic,
            "exit_source": "quote_itm_bid_floor",
        }

    return {
        "exit_bid": bid,
        "exit_ask": ask,
        "exit_mid": 0.5 * (bid + ask),
        "exit_intrinsic": intrinsic,
        "exit_source": "matched_quote",
    }


def price_bull_put_spread(
    short_row: pd.Series,
    long_row: pd.Series,
    short_exit: dict[str, Any],
    long_exit: dict[str, Any],
    risk_per_trade: float,
) -> dict[str, Any]:
    """Price Sell Short Put (higher K) + Buy Long Put (lower K). Return is PnL / Max Risk."""
    s_eb, s_ea = float(short_row["bid"]), float(short_row["ask"])
    s_em = 0.5 * (s_eb + s_ea)
    s_sp = compute_spread_pct(s_eb, s_ea)

    l_eb, l_ea = float(long_row["bid"]), float(long_row["ask"])
    l_em = 0.5 * (l_eb + l_ea)
    l_sp = compute_spread_pct(l_eb, l_ea)

    s_xb, s_xa, s_xm = (
        float(short_exit["exit_bid"]),
        float(short_exit["exit_ask"]),
        float(short_exit["exit_mid"]),
    )
    l_xb, l_xa, l_xm = (
        float(long_exit["exit_bid"]),
        float(long_exit["exit_ask"]),
        float(long_exit["exit_mid"]),
    )

    width = float(short_row["strike_key"]) - float(long_row["strike_key"])

    # Net credit received on ENTRY (sell short put, buy long put)
    cred_mid = s_em - l_em
    cred_real = (s_em - REALISTIC_SLIP_FRAC * (s_em - s_eb)) - (
        l_em + REALISTIC_SLIP_FRAC * (l_ea - l_em)
    )
    cred_worst = s_eb - l_ea

    def _clamp_debit(val: float) -> float:
        if not math.isfinite(val):
            return float("nan")
        return min(width, max(0.0, val))

    # Net debit paid on EXIT (buy back short put, sell long put)
    deb_mid = _clamp_debit(s_xm - l_xm)
    deb_real = _clamp_debit(
        (s_xm + REALISTIC_SLIP_FRAC * (s_xa - s_xm))
        - (l_xm - REALISTIC_SLIP_FRAC * (l_xm - l_xb))
    )
    deb_worst = _clamp_debit(s_xa - l_xb)

    strict_liq = (
        contract_quote_ok(s_eb, s_ea, 0.25)
        and contract_quote_ok(l_eb, l_ea, 0.25)
        and (width > 0.0)
        and (cred_worst > 0.0)
        and (cred_mid < width)
    )
    practical_liq = (
        contract_quote_ok(s_eb, s_ea, 0.25)
        and contract_quote_ok(l_eb, l_ea, 0.50)
        and (width > 0.0)
        and (cred_worst > 0.0)
        and (cred_mid < width)
    )

    credits = {"mid_to_mid": cred_mid, "realistic": cred_real, "worst_case": cred_worst}
    debits = {"mid_to_mid": deb_mid, "realistic": deb_real, "worst_case": deb_worst}

    out: dict[str, Any] = {
        "strike_short": float(short_row["strike_key"]),
        "strike_long": float(long_row["strike_key"]),
        "spread_width": width,
        "entry_delta_short": safe_float(short_row["delta"]),
        "entry_delta_long": safe_float(long_row["delta"]),
        "entry_spread_pct_short": s_sp,
        "entry_spread_pct_long": l_sp,
        "exit_source_short": str(short_exit["exit_source"]),
        "exit_source_long": str(long_exit["exit_source"]),
        "is_strict_liquid": strict_liq,
        "is_practical_liquid": practical_liq,
    }

    for mode in SLIPPAGE_MODES:
        c = credits[mode]
        d = debits[mode]
        max_risk = width - c if (math.isfinite(c) and width > 0.0) else float("nan")
        if math.isfinite(c) and c > 0.0 and math.isfinite(max_risk) and max_risk > 0.0 and math.isfinite(d):
            ror = (c - d) / max_risk  # Return on Max Risk (capped upside = c / max_risk, max loss = -1.0)
        else:
            ror = float("nan")
        out[f"entry_credit_{mode}"] = c
        out[f"exit_debit_{mode}"] = d
        out[f"max_risk_{mode}"] = max_risk
        out[f"ror_pct_{mode}"] = ror * 100.0 if math.isfinite(ror) else float("nan")
        out[f"pnl_1k_{mode}"] = risk_per_trade * ror if math.isfinite(ror) else float("nan")

    return out


def summarize_credit_spreads(df: pd.DataFrame, mode: str, risk_per_trade: float) -> dict[str, float]:
    col = f"ror_pct_{mode}"
    pnl_col = f"pnl_1k_{mode}"
    valid = df.loc[df[col].notna()]
    n = len(valid)
    if n == 0:
        return {
            "n": 0,
            "win_rate": float("nan"),
            "crash_50": float("nan"),
            "mean_ror": float("nan"),
            "med_ror": float("nan"),
            "tot_pnl": float("nan"),
            "pf": float("nan"),
            "t_stat": float("nan"),
            "p_val": float("nan"),
        }
    r = valid[col].to_numpy(dtype=float)
    p = valid[pnl_col].to_numpy(dtype=float)
    gross_win = float(p[p > 0].sum())
    gross_loss = float(-p[p < 0].sum())
    pf = (gross_win / gross_loss) if gross_loss > 0 else float("inf")
    t_val, p_val = one_sample_t_stat(valid[col])
    return {
        "n": n,
        "win_rate": float((r > 0.0).mean() * 100.0),
        "crash_50": float((r <= -50.0).mean() * 100.0),
        "mean_ror": float(np.mean(r)),
        "med_ror": float(np.median(r)),
        "tot_pnl": float(np.sum(p)),
        "pf": pf,
        "t_stat": t_val,
        "p_val": p_val,
    }


def run_pivot1_bull_put_spreads(
    manifest: pd.DataFrame,
    chains_by_event: dict[str, pd.DataFrame],
    risk_per_trade: float,
    save_path: Path,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for mrow in manifest.to_dict(orient="records"):
        event_id = str(mrow["event_id"])
        ev = chains_by_event.get(event_id)
        if ev is None or ev.empty:
            continue
        entry_df = ev.loc[ev["leg"] == "entry"]
        exit_df = ev.loc[ev["leg"] == "exit"]
        if entry_df.empty:
            continue

        u_exit_s = exit_df["underlying_price"].dropna() if not exit_df.empty else pd.Series(dtype=float)
        u_exit_s = u_exit_s.loc[u_exit_s > 0.0]
        u_exit = float(u_exit_s.median()) if not u_exit_s.empty else safe_float(mrow.get("close_post"))

        puts_entry = entry_df.loc[entry_df["right_norm"] == "PUT"]
        puts_exit = exit_df.loc[exit_df["right_norm"] == "PUT"] if not exit_df.empty else pd.DataFrame()
        if puts_entry.empty:
            continue

        exit_lookup: dict[tuple[str, float], pd.Series] = {}
        if not puts_exit.empty:
            for _, xrow in puts_exit.iterrows():
                exit_lookup[(str(xrow["exp_key"]), float(xrow["strike_key"]))] = xrow

        base = {
            "event_id": event_id,
            "symbol": str(mrow["symbol"]),
            "calendar_quarter": str(mrow["calendar_quarter"]),
            "group": str(mrow["group"]),
            "earnings_date": pd.Timestamp(mrow["earnings_date"]).normalize(),
            "timing": str(mrow["timing"]),
            "underlying_exit": u_exit,
        }

        for strat_key, _, short_d, long_d in PUT_SPREAD_SPECS:
            short_put = select_put_by_delta(puts_entry, target_delta=short_d)
            if short_put is None:
                continue
            long_put = select_put_by_delta(
                puts_entry,
                target_delta=long_d,
                max_strike_exclusive=float(short_put["strike_key"]),
            )
            if long_put is None:
                continue

            x_short = value_put_on_exit(
                exit_lookup, str(short_put["exp_key"]), float(short_put["strike_key"]), u_exit
            )
            x_long = value_put_on_exit(
                exit_lookup, str(long_put["exp_key"]), float(long_put["strike_key"]), u_exit
            )
            priced = price_bull_put_spread(short_put, long_put, x_short, x_long, risk_per_trade)
            rows.append({**base, "strategy": strat_key, **priced})

    ps_df = pd.DataFrame(rows)
    if not ps_df.empty:
        atomic_write_parquet(ps_df, save_path)

    print("\n" + "=" * 106)
    print(f"PIVOT 1: BULL PUT CREDIT SPREADS (SHORT VOL + BULLISH DRIFT | ${risk_per_trade:,.0f} MAX RISK/TRADE)")
    print("=" * 106)
    if ps_df.empty:
        print("  No valid put spread trades generated.")
        return ps_df

    for liq_col, liq_label in (
        ("is_strict_liquid", "STRICT LIQUIDITY (both legs spread <= 25%, worst-case credit > 0)"),
        ("is_practical_liquid", "PRACTICAL LIQUIDITY (short <= 25%, long wing <= 50%, worst-case credit > 0)"),
    ):
        work = ps_df.loc[ps_df[liq_col]]
        print(f"\n=== {liq_label} ===")
        for mode in ("realistic", "worst_case", "mid_to_mid"):
            print(f"\n--- {mode.upper()} ---")
            header = (
                f"{'Strategy':<28} {'Group':<8} {'N':>4} {'Win%':>7} {'<=-50%':>7} "
                f"{'MeanRoR':>8} {'MedRoR':>8} {'TotPnL($)':>11} {'PF':>6} {'t-stat':>7} {'p-val':>7}"
            )
            print(header)
            print("-" * len(header))
            for strat_key, strat_lbl, _, _ in PUT_SPREAD_SPECS:
                for grp_key, grp_lbl in (("top50", "Top-50"), ("control", "Control")):
                    sub = work.loc[(work["strategy"] == strat_key) & (work["group"] == grp_key)]
                    s = summarize_credit_spreads(sub, mode, risk_per_trade)
                    print(
                        f"{strat_lbl:<28} {grp_lbl:<8} {s['n']:>4d} "
                        f"{fmt_num(s['win_rate'], '.1f', '%'):>7} "
                        f"{fmt_num(s['crash_50'], '.1f', '%'):>7} "
                        f"{fmt_num(s['mean_ror'], '+.1f', '%'):>8} "
                        f"{fmt_num(s['med_ror'], '+.1f', '%'):>8} "
                        f"{fmt_money(s['tot_pnl']):>11} "
                        f"{fmt_num(s['pf'], '.2f'):>6} "
                        f"{fmt_num(s['t_stat'], '+.2f'):>7} "
                        f"{fmt_num(s['p_val'], '.4f'):>7}"
                    )
                print("-" * len(header))

    # Quarter-by-quarter stability for P2 (30/15d) and P1 (25/10d) on Practical Liquidity, Realistic mode
    prac = ps_df.loc[ps_df["is_practical_liquid"]]
    print("\n--- Quarter-by-Quarter Stability (Top-50 | Practical Liquidity | REALISTIC) ---")
    q_header = (
        f"{'Quarter':<8} {'P1_N':>5} {'P1_Win%':>8} {'P1_Mean%':>9} {'P1_PnL($)':>10}  |  "
        f"{'P2_N':>5} {'P2_Win%':>8} {'P2_Mean%':>9} {'P2_PnL($)':>10}"
    )
    print(q_header)
    print("-" * len(q_header))
    for q in sorted(prac["calendar_quarter"].dropna().unique().tolist()):
        q_top = prac.loc[(prac["calendar_quarter"] == q) & (prac["group"] == "top50")]
        s1 = summarize_credit_spreads(q_top.loc[q_top["strategy"] == "P1_25_10d_put_spread"], "realistic", risk_per_trade)
        s2 = summarize_credit_spreads(q_top.loc[q_top["strategy"] == "P2_30_15d_put_spread"], "realistic", risk_per_trade)
        print(
            f"{q:<8} {s1['n']:>5d} {fmt_num(s1['win_rate'], '.1f', '%'):>8} "
            f"{fmt_num(s1['mean_ror'], '+.1f', '%'):>9} {fmt_money(s1['tot_pnl']):>10}  |  "
            f"{s2['n']:>5d} {fmt_num(s2['win_rate'], '.1f', '%'):>8} "
            f"{fmt_num(s2['mean_ror'], '+.1f', '%'):>9} {fmt_money(s2['tot_pnl']):>10}"
        )

    return ps_df


# ---------------------------------------------------------------------------
# Pivot 2: Matched-Strike Put-Call IV Spread (Informed Flow Signal)
# ---------------------------------------------------------------------------


def run_pivot2_pc_iv_spread(
    manifest: pd.DataFrame,
    chains_by_event: dict[str, pd.DataFrame],
    results_path: Path,
) -> pd.DataFrame:
    print("\n" + "=" * 106)
    print("PIVOT 2: MATCHED-STRIKE PUT-CALL IV SPREAD (INFORMED FLOW / OPTIONS SKEW PRESSURE ON entry_date)")
    print("=" * 106)

    # Optional join to liquid 25d call returns from Step 2
    call25_map: dict[str, tuple[float, bool]] = {}
    if results_path.exists():
        res = pd.read_parquet(results_path)
        c25 = res.loc[res["strategy"] == "A_25d_call"]
        for _, r in c25.iterrows():
            call25_map[str(r["event_id"])] = (safe_float(r["ret_pct_realistic"]), bool(r["is_liquid"]))

    records: list[dict[str, Any]] = []
    c2c_norm_map = dict(
        zip(
            manifest["event_id"].astype(str),
            normalize_pct_series(manifest["c2c_pct"]),
        )
    )

    for mrow in manifest.to_dict(orient="records"):
        event_id = str(mrow["event_id"])
        ev = chains_by_event.get(event_id)
        if ev is None or ev.empty:
            continue
        entry_df = ev.loc[ev["leg"] == "entry"]
        if entry_df.empty:
            continue

        u_vals = entry_df["underlying_price"].dropna()
        u_vals = u_vals.loc[u_vals > 0.0]
        if u_vals.empty:
            continue
        u_entry = float(u_vals.median())

        valid = entry_df.loc[
            entry_df["implied_vol"].notna()
            & (entry_df["implied_vol"] > 0.0)
            & entry_df["ask"].notna()
            & (entry_df["ask"] > 0.0)
            & entry_df["bid"].notna()
            & (entry_df["bid"] >= 0.0)
            & (entry_df["ask"] >= entry_df["bid"])
        ]
        calls = valid.loc[valid["right_norm"] == "CALL", ["strike_key", "implied_vol", "bid", "ask"]]
        puts = valid.loc[valid["right_norm"] == "PUT", ["strike_key", "implied_vol", "bid", "ask"]]
        paired = calls.merge(puts, on="strike_key", suffixes=("_c", "_p"))
        if paired.empty:
            continue

        # Put IV minus Call IV in vol points (negative = calls priced richer than puts)
        paired["pc_iv_vp"] = (paired["implied_vol_p"] - paired["implied_vol_c"]) * 100.0
        paired["rel_dist"] = (paired["strike_key"] - u_entry).abs() / u_entry

        # ATM strike pair
        atm_row = paired.sort_values("rel_dist").iloc[0]
        atm_pc_iv = float(atm_row["pc_iv_vp"])

        # Robust median across matched strikes within +/-10% of spot
        near = paired.loc[paired["rel_dist"] <= 0.10]
        near_pc_iv = float(near["pc_iv_vp"].median()) if not near.empty else atm_pc_iv

        c25_ret, c25_liq = call25_map.get(event_id, (float("nan"), False))
        records.append(
            {
                "event_id": event_id,
                "symbol": str(mrow["symbol"]),
                "calendar_quarter": str(mrow["calendar_quarter"]),
                "group": str(mrow["group"]),
                "c2c_pct_pp": safe_float(c2c_norm_map.get(event_id)),
                "atm_pc_iv_vp": atm_pc_iv,
                "near_pc_iv_vp": near_pc_iv,
                "n_paired_strikes": int(len(near)) if not near.empty else 1,
                "call25_ret_realistic": c25_ret if c25_liq else float("nan"),
            }
        )

    df = pd.DataFrame(records)
    if df.empty or len(df) < 25:
        print("  Insufficient matched call/put IV pairs to form quintiles.")
        return df

    # Filter out extreme synthetic/stale IV artifacts (> +/-50 vol pts at same strike)
    n_raw = len(df)
    clean = df.loc[df["near_pc_iv_vp"].abs() <= 50.0].copy()
    print(
        f"Matched-Strike Events: {len(clean)}/{n_raw} (dropped {n_raw - len(clean)} extreme |put_iv - call_iv| > 50 vp artifacts)"
    )
    print("Signal definition: Put_IV - Call_IV (Q1 = Lowest / Calls richest = bullish flow | Q5 = Highest / Puts richest)\n")

    clean["quintile"] = pd.qcut(
        clean["near_pc_iv_vp"].rank(method="first"),
        q=5,
        labels=["Q1 (Calls Rich)", "Q2", "Q3", "Q4", "Q5 (Puts Rich)"],
    )

    header = (
        f"{'Quintile':<17} {'N':>4} {'Med PC-IV':>10} {'Stock Mean':>11} {'Stock Med':>10} "
        f"{'>+10%':>7} {'<-10%':>7} {'25dCall N':>10} {'25dCall Mean':>13}"
    )
    print(header)
    print("-" * len(header))

    for q_lbl in ["Q1 (Calls Rich)", "Q2", "Q3", "Q4", "Q5 (Puts Rich)"]:
        sub = clean.loc[clean["quintile"] == q_lbl]
        c_sub = sub["call25_ret_realistic"].dropna()
        print(
            f"{q_lbl:<17} {len(sub):>4d} {fmt_num(float(sub['near_pc_iv_vp'].median()), '+.2f', ' vp'):>10} "
            f"{fmt_num(float(sub['c2c_pct_pp'].mean()), '+.2f', '%'):>11} "
            f"{fmt_num(float(sub['c2c_pct_pp'].median()), '+.2f', '%'):>10} "
            f"{fmt_num(float((sub['c2c_pct_pp'] > 10.0).mean() * 100.0), '.1f', '%'):>7} "
            f"{fmt_num(float((sub['c2c_pct_pp'] < -10.0).mean() * 100.0), '.1f', '%'):>7} "
            f"{len(c_sub):>10d} {fmt_num(float(c_sub.mean()) if len(c_sub) else float('nan'), '+.1f', '%'):>13}"
        )

    q1 = clean.loc[clean["quintile"] == "Q1 (Calls Rich)"]
    q5 = clean.loc[clean["quintile"] == "Q5 (Puts Rich)"]
    diff_stock = float(q1["c2c_pct_pp"].mean() - q5["c2c_pct_pp"].mean())
    t_st, p_st = welch_two_sample_t(q1["c2c_pct_pp"], q5["c2c_pct_pp"])
    t_c25, p_c25 = welch_two_sample_t(q1["call25_ret_realistic"], q5["call25_ret_realistic"])
    print("-" * len(header))
    print(
        f"Q1 - Q5 Stock Spread : {diff_stock:+.2f}% | Welch t = {fmt_num(t_st, '+.2f')} | p = {fmt_num(p_st, '.4f')}"
    )
    print(
        f"Q1 - Q5 25dCall Test : Welch t = {fmt_num(t_c25, '+.2f')} | p = {fmt_num(p_c25, '.4f')}"
    )
    return clean


# ---------------------------------------------------------------------------
# Pivot 3: Full 2021-2026 Stock-Only Edge & Intraday Post-Gap Continuation
# ---------------------------------------------------------------------------


def summarize_stock_slice(df: pd.DataFrame, col: str) -> dict[str, float]:
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    n = len(s)
    if n == 0:
        return {k: float("nan") for k in ("n", "mean", "trim_mean", "med", "win", "gt15", "lt_neg15", "t_stat", "p_val")}
    arr = np.sort(s.to_numpy(dtype=float))
    trim_k = max(1, int(0.01 * n)) if n >= 50 else 0
    trimmed = arr[trim_k : n - trim_k] if trim_k > 0 else arr
    t_val, p_val = one_sample_t_stat(s)
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "trim_mean": float(np.mean(trimmed)),
        "med": float(np.median(arr)),
        "win": float((arr > 0.0).mean() * 100.0),
        "gt15": float((arr > 15.0).mean() * 100.0),
        "lt_neg15": float((arr < -15.0).mean() * 100.0),
        "t_stat": t_val,
        "p_val": p_val,
    }


def run_pivot3_stock_and_pead_audit(events_path: Path) -> dict[str, Any]:
    print("\n" + "=" * 106)
    print("PIVOT 3: FULL 2021-2026 STOCK-ONLY EDGE (NO IV TAX) & DAY-1 POST-GAP CONTINUATION (PEAD PROXY)")
    print("=" * 106)

    if not events_path.exists():
        print(f"  Skipped: {events_path} not found.")
        return {}

    df = pd.read_parquet(events_path).copy()
    prior_col = "prior_quarters_count" if "prior_quarters_count" in df.columns else "prior_quarters"

    work = df.loc[
        (pd.to_numeric(df["adv_20d_dollar"], errors="coerce") >= MIN_ADV_20D_DOLLAR)
        & (pd.to_numeric(df[prior_col], errors="coerce") >= MIN_PRIOR_QUARTERS)
        & (df["timing_inferred"].fillna(True).eq(False))
    ].copy()

    score_cols = ["drawdown_6m", "upside_pop_count_8q", "eps_beat_count_4q"]
    for c in score_cols:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    work = work.dropna(subset=score_cols + ["calendar_quarter", "c2c_pct"]).copy()

    work["calendar_quarter"] = (
        work["calendar_quarter"].astype("string").str.strip().str.upper().str.replace("-Q", "Q", regex=False)
    )
    work["c2c_pp"] = normalize_pct_series(work["c2c_pct"])
    work["gap_pp"] = normalize_pct_series(work["gap_pct"]) if "gap_pct" in work.columns else np.nan

    # Compute exact Phase 1 winning composite score per quarter
    dd_asc = float(work["drawdown_6m"].median()) > 0.0  # False when negative
    grp = work.groupby("calendar_quarter", sort=True)
    work["composite_score"] = (
        0.40 * grp["drawdown_6m"].rank(pct=True, method="average", ascending=dd_asc)
        + 0.30 * grp["upside_pop_count_8q"].rank(pct=True, method="average", ascending=True)
        + 0.30 * grp["eps_beat_count_4q"].rank(pct=True, method="average", ascending=True)
    )

    work = work.sort_values(["calendar_quarter", "composite_score"], ascending=[True, False]).reset_index(drop=True)
    work["q_rank"] = work.groupby("calendar_quarter").cumcount() + 1
    work["is_top50"] = work["q_rank"] <= TOP_K_PER_QUARTER
    work["regime"] = np.where(work["calendar_quarter"] >= OOS_START_QUARTER, "OOS (2025Q1+)", "IS (<2025Q1)")

    print(
        f"Filtered Universe (ADV >= $25M, prior_q >= 4, exact timing): {len(work):,} events across "
        f"{work['calendar_quarter'].nunique()} quarters ({work['calendar_quarter'].min()} .. {work['calendar_quarter'].max()})\n"
    )

    # 3A: Stock-Only C2C Summary across Full / IS / OOS
    header = (
        f"{'Sample / Slice':<30} {'N':>6} {'Mean%':>8} {'Trim1%':>8} {'Med%':>8} "
        f"{'Win%':>7} {'>+15%':>7} {'<-15%':>7} {'t-stat':>7} {'p-val':>7}"
    )
    print("[3A] Stock-Only Close-to-Close Returns (Top-50 vs. Rest of Universe)")
    print(header)
    print("-" * len(header))

    slices = [
        ("ALL | Top-50", work.loc[work["is_top50"]]),
        ("ALL | Rest of Universe", work.loc[~work["is_top50"]]),
        ("IS (<2025Q1) | Top-50", work.loc[work["is_top50"] & (work["regime"] == "IS (<2025Q1)")]),
        ("IS (<2025Q1) | Rest", work.loc[(~work["is_top50"]) & (work["regime"] == "IS (<2025Q1)")]),
        ("OOS (2025Q1+) | Top-50", work.loc[work["is_top50"] & (work["regime"] == "OOS (2025Q1+)")]),
        ("OOS (2025Q1+) | Rest", work.loc[(~work["is_top50"]) & (work["regime"] == "OOS (2025Q1+)")]),
    ]
    summary_out: dict[str, Any] = {}
    for lbl, sub in slices:
        s = summarize_stock_slice(sub, "c2c_pp")
        summary_out[lbl] = s
        print(
            f"{lbl:<30} {int(s['n']):>6d} {fmt_num(s['mean'], '+.2f', '%'):>8} "
            f"{fmt_num(s['trim_mean'], '+.2f', '%'):>8} {fmt_num(s['med'], '+.2f', '%'):>8} "
            f"{fmt_num(s['win'], '.1f', '%'):>7} {fmt_num(s['gt15'], '.1f', '%'):>7} "
            f"{fmt_num(s['lt_neg15'], '.1f', '%'):>7} {fmt_num(s['t_stat'], '+.2f'):>7} "
            f"{fmt_num(s['p_val'], '.4f'):>7}"
        )

    # Welch alpha test (Top-50 minus Rest)
    for tag, mask_r in (
        ("ALL", pd.Series(True, index=work.index)),
        ("IS (<2025Q1)", work["regime"] == "IS (<2025Q1)"),
        ("OOS (2025Q1+)", work["regime"] == "OOS (2025Q1+)"),
    ):
        a = work.loc[mask_r & work["is_top50"], "c2c_pp"]
        b = work.loc[mask_r & (~work["is_top50"]), "c2c_pp"]
        diff = float(a.mean() - b.mean())
        t_v, p_v = welch_two_sample_t(a, b)
        print(f"  Alpha (Top-50 - Rest) [{tag:<13}]: {diff:+.2f}% | Welch t = {fmt_num(t_v, '+.2f')} | p = {fmt_num(p_v, '.4f')}")

    # 3B: Quarter-by-Quarter Consistency
    print("\n[3B] Quarter-by-Quarter Stock-Only Consistency (Top-50 vs. Rest)")
    qh = f"{'Quarter':<8} {'Regime':<5} {'TopN':>5} {'TopMean':>9} {'RestMean':>9} {'Alpha':>8} {'Top>15%':>8} {'Top<-15%':>9}"
    print(qh)
    print("-" * len(qh))
    q_pos = 0
    q_beat = 0
    q_total = 0
    for q in sorted(work["calendar_quarter"].unique().tolist()):
        q_df = work.loc[work["calendar_quarter"] == q]
        qt = q_df.loc[q_df["is_top50"]]
        qr = q_df.loc[~q_df["is_top50"]]
        if qt.empty or qr.empty:
            continue
        tm = float(qt["c2c_pp"].mean())
        rm = float(qr["c2c_pp"].mean())
        al = tm - rm
        q_total += 1
        if tm > 0:
            q_pos += 1
        if al > 0:
            q_beat += 1
        reg = "OOS" if q >= OOS_START_QUARTER else "IS"
        print(
            f"{q:<8} {reg:<5} {len(qt):>5d} {tm:>+8.2f}% {rm:>+8.2f}% {al:>+7.2f}% "
            f"{float((qt['c2c_pp'] > 15.0).mean() * 100.0):>7.1f}% "
            f"{float((qt['c2c_pp'] < -15.0).mean() * 100.0):>8.1f}%"
        )

    print(
        f"  Quarterly Hit Rates: Top-50 Mean > 0 in {q_pos}/{q_total} ({100.0*q_pos/max(q_total,1):.1f}%) quarters | "
        f"Beat Rest in {q_beat}/{q_total} ({100.0*q_beat/max(q_total,1):.1f}%) quarters"
    )
    summary_out["q_pos_pct"] = 100.0 * q_pos / max(q_total, 1)
    summary_out["q_beat_pct"] = 100.0 * q_beat / max(q_total, 1)

    # 3C: Post-Gap Intraday Continuation (Open-to-Close on post_date, zero overnight gap risk)
    if {"open_post", "close_post", "eps_surprise_pct"}.issubset(work.columns):
        op = pd.to_numeric(work["open_post"], errors="coerce")
        cp = pd.to_numeric(work["close_post"], errors="coerce")
        work["o2c_post_pp"] = np.where((op > 0) & (cp > 0), ((cp / op) - 1.0) * 100.0, np.nan)
        eps_s = pd.to_numeric(work["eps_surprise_pct"], errors="coerce")

        print("\n[3C] Post-Announcement Day-1 Open-to-Close Drift (Zero Overnight / IV Crush Risk)")
        ph = f"{'Post-Gap Cohort':<40} {'N':>6} {'O2C Mean':>9} {'O2C Med':>9} {'Win%':>7} {'t-stat':>7} {'p-val':>7}"
        print(ph)
        print("-" * len(ph))
        cohorts = [
            ("All Events (Baseline)", work),
            ("Gap Up >= +5% & EPS Beat", work.loc[(work["gap_pp"] >= 5.0) & (eps_s > 0)]),
            ("Gap Up >= +10% & EPS Beat", work.loc[(work["gap_pp"] >= 10.0) & (eps_s > 0)]),
            ("Top-50 & Gap Up >= +5% & EPS Beat", work.loc[work["is_top50"] & (work["gap_pp"] >= 5.0) & (eps_s > 0)]),
            ("Gap Down <= -5% & EPS Miss", work.loc[(work["gap_pp"] <= -5.0) & (eps_s < 0)]),
        ]
        for lbl, sub in cohorts:
            s = summarize_stock_slice(sub, "o2c_post_pp")
            print(
                f"{lbl:<40} {int(s['n']):>6d} {fmt_num(s['mean'], '+.2f', '%'):>9} "
                f"{fmt_num(s['med'], '+.2f', '%'):>9} {fmt_num(s['win'], '.1f', '%'):>7} "
                f"{fmt_num(s['t_stat'], '+.2f'):>7} {fmt_num(s['p_val'], '.4f'):>7}"
            )

    return summary_out


# ---------------------------------------------------------------------------
# Objective Go / No-Go Scorecard
# ---------------------------------------------------------------------------


def print_go_nogo_scorecard(
    ps_df: pd.DataFrame,
    pc_df: pd.DataFrame,
    stock_summary: dict[str, Any],
    risk_per_trade: float,
) -> None:
    print("\n" + "=" * 106)
    print("STOP / PIVOT DECISION SCORECARD")
    print("=" * 106)

    # 1. Bull Put Credit Spreads (Top-50, Practical Liquidity)
    best_ps_line = "NO DATA"
    if not ps_df.empty:
        prac_top = ps_df.loc[ps_df["is_practical_liquid"] & (ps_df["group"] == "top50")]
        best_s = None
        best_lbl = ""
        for strat_key, strat_lbl, _, _ in PUT_SPREAD_SPECS:
            s_real = summarize_credit_spreads(
                prac_top.loc[prac_top["strategy"] == strat_key], "realistic", risk_per_trade
            )
            s_worst = summarize_credit_spreads(
                prac_top.loc[prac_top["strategy"] == strat_key], "worst_case", risk_per_trade
            )
            if best_s is None or (
                math.isfinite(s_real["mean_ror"]) and s_real["mean_ror"] > best_s[0]["mean_ror"]
            ):
                best_s = (s_real, s_worst)
                best_lbl = strat_lbl
        if best_s is not None:
            sr, sw = best_s
            verdict = (
                "EXPLORE FURTHER"
                if (sr["n"] >= 30 and sr["mean_ror"] > 2.0 and sw["mean_ror"] > 0.0 and sr["t_stat"] >= 1.5)
                else ("BORDERLINE / THIN" if (sr["mean_ror"] > 0.0) else "KILL / SKIP")
            )
            best_ps_line = (
                f"{verdict} | Best={best_lbl} (N={int(sr['n'])}, Real={sr['mean_ror']:+.1f}%, "
                f"Worst={sw['mean_ror']:+.1f}%, t={sr['t_stat']:+.2f})"
            )

    # 2. Put-Call IV Spread
    pc_line = "NO DATA"
    if not pc_df.empty and "quintile" in pc_df.columns:
        q1 = pc_df.loc[pc_df["quintile"] == "Q1 (Calls Rich)", "c2c_pct_pp"]
        q5 = pc_df.loc[pc_df["quintile"] == "Q5 (Puts Rich)", "c2c_pct_pp"]
        diff = float(q1.mean() - q5.mean())
        t_v, p_v = welch_two_sample_t(q1, q5)
        verdict = "EXPLORE FURTHER" if (diff > 1.0 and p_v < 0.10) else "KILL / SKIP"
        pc_line = f"{verdict} | Q1-Q5 Stock Spread={diff:+.2f}% (t={t_v:+.2f}, p={p_v:.4f})"

    # 3. Stock-Only Top-50
    st_line = "NO DATA"
    if "ALL | Top-50" in stock_summary and "OOS (2025Q1+) | Top-50" in stock_summary:
        sa = stock_summary["ALL | Top-50"]
        so = stock_summary["OOS (2025Q1+) | Top-50"]
        q_beat = stock_summary.get("q_beat_pct", float("nan"))
        verdict = (
            "EXPLORE FURTHER (STOCKS / PEAD)"
            if (sa["mean"] > 0.5 and sa["t_stat"] >= 2.0 and so["mean"] > 0.5 and q_beat >= 55.0)
            else ("BORDERLINE" if (sa["mean"] > 0.3 and sa["t_stat"] >= 1.5) else "KILL / SKIP")
        )
        st_line = (
            f"{verdict} | ALL Mean={sa['mean']:+.2f}% (t={sa['t_stat']:+.2f}), "
            f"OOS Mean={so['mean']:+.2f}%, Beat-Rest Quarters={q_beat:.1f}%"
        )

    print(f"  1. Bull Put Credit Spreads : {best_ps_line}")
    print(f"  2. Put-Call IV Spread Flow : {pc_line}")
    print(f"  3. Stock-Only Top-50 Edge  : {st_line}")
    print("=" * 106 + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 3 pivot diagnostics on existing Phase 1 & Phase 2 Parquet files."
    )
    parser.add_argument("--events-path", type=Path, default=Path("data/events.parquet"))
    parser.add_argument("--manifest-path", type=Path, default=Path("data/options_manifest.parquet"))
    parser.add_argument("--chains-path", type=Path, default=Path("data/options_chains.parquet"))
    parser.add_argument("--results-path", type=Path, default=Path("data/options_results.parquet"))
    parser.add_argument(
        "--put-spread-out",
        type=Path,
        default=Path("data/pivot_put_spreads.parquet"),
        help="Optional trade-level Parquet output for Pivot 1 Bull Put Credit Spreads.",
    )
    parser.add_argument("--risk-per-trade", type=float, default=1000.0)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging(verbose=args.verbose)

    # Audit 0: Control outlier sensitivity
    run_control_outlier_audit(args.results_path, args.risk_per_trade)

    # Load chains + manifest once for Pivots 1 & 2
    manifest = pd.read_parquet(args.manifest_path)
    chains = pd.read_parquet(args.chains_path).copy()
    chains["right_norm"] = normalize_right(chains["right"])
    chains["exp_key"] = parse_date_str(chains["expiration"])
    chains["strike_key"] = pd.to_numeric(chains["strike"], errors="coerce").round(4)
    for col in ("bid", "ask", "delta", "implied_vol", "underlying_price"):
        if col in chains.columns:
            chains[col] = pd.to_numeric(chains[col], errors="coerce")

    sort_cols = ["event_id", "leg", "exp_key", "strike_key", "right_norm"]
    if "timestamp" in chains.columns:
        chains = chains.sort_values(sort_cols + ["timestamp"])
    chains = chains.drop_duplicates(subset=sort_cols, keep="last").reset_index(drop=True)
    chains_by_event = {str(eid): grp for eid, grp in chains.groupby("event_id", sort=False)}

    # Pivot 1: Bull Put Credit Spreads
    ps_df = run_pivot1_bull_put_spreads(
        manifest=manifest,
        chains_by_event=chains_by_event,
        risk_per_trade=args.risk_per_trade,
        save_path=args.put_spread_out,
    )

    # Pivot 2: Put-Call IV Spread
    pc_df = run_pivot2_pc_iv_spread(
        manifest=manifest,
        chains_by_event=chains_by_event,
        results_path=args.results_path,
    )

    # Pivot 3: Full 2021-2026 Stock-Only & Post-Gap Continuation
    stock_summary = run_pivot3_stock_and_pead_audit(args.events_path)

    # Objective Stop / Go Summary
    print_go_nogo_scorecard(ps_df, pc_df, stock_summary, args.risk_per_trade)
    return 0


if __name__ == "__main__":
    sys.exit(main())
