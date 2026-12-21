#!/usr/bin/env python3
"""Phase 2 (Step 2): Pre-earnings option pricing analysis & realistic Ask-to-Bid backtest.

Tests whether the Phase 1 Top-50 right-tail earnings signal is already priced into
the options chain, then compares 3 call structures across Top-50 vs. random Control
under mid-to-mid, realistic (35% slippage), and worst-case (Ask-to-Bid) execution.

Usage:
    python src/options_backtest.py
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

try:
    from scipy import stats as scipy_stats  # type: ignore[import-untyped]
except ImportError:
    scipy_stats = None

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

STRATEGIES: tuple[tuple[str, str], ...] = (
    ("A_25d_call", "A: 25d OTM Call"),
    ("B_15d_call", "B: 15d OTM Call"),
    ("C_25_10d_spread", "C: 25/10d Debit Spread"),
)
SLIPPAGE_MODES: tuple[str, ...] = ("mid_to_mid", "realistic", "worst_case")
REALISTIC_SLIP_FRAC = 0.35

LOG = logging.getLogger("options_backtest")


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


def normalize_right(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip().str.upper()
    out = pd.Series(pd.NA, index=series.index, dtype="string")
    out = out.mask(s.str.startswith("C", na=False), "CALL")
    out = out.mask(s.str.startswith("P", na=False), "PUT")
    return out


def parse_date_str(series: pd.Series) -> pd.Series:
    """Normalize expiration/date column to YYYY-MM-DD strings for exact matching."""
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


def detect_median_move_multiplier(series: pd.Series, mode: str) -> float:
    """Return 100.0 if median_abs_move_8q is stored as a decimal (e.g. 0.075), else 1.0."""
    if mode == "decimal":
        return 100.0
    if mode == "pct":
        return 1.0

    clean = pd.to_numeric(series, errors="coerce").dropna()
    clean = clean.loc[clean > 0]
    if clean.empty:
        return 1.0

    med = float(clean.median())
    p95 = float(clean.quantile(0.95))
    if med < 1.0 and p95 < 2.0:
        LOG.info(
            "median_abs_move_8q auto-detected as DECIMAL (med=%.4f, p95=%.4f) -> scaling x100 to pct points",
            med,
            p95,
        )
        return 100.0

    LOG.info(
        "median_abs_move_8q auto-detected as PERCENTAGE POINTS (med=%.4f, p95=%.4f) -> scaling x1",
        med,
        p95,
    )
    return 1.0


def safe_float(val: Any) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def compute_spread_pct(bid: float, ask: float) -> float:
    if not (math.isfinite(bid) and math.isfinite(ask)):
        return float("nan")
    mid = 0.5 * (bid + ask)
    if mid <= 0.0:
        return float("inf")
    return (ask - bid) / mid


def contract_is_illiquid(bid: float, ask: float, max_spread_pct: float) -> bool:
    if not (math.isfinite(bid) and math.isfinite(ask)):
        return True
    if bid <= 0.0 or ask <= 0.0 or ask < bid:
        return True
    sp = compute_spread_pct(bid, ask)
    return (not math.isfinite(sp)) or (sp > max_spread_pct)


def welch_or_mwu_pvalues(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    """Return (welch_t_p, mannwhitney_u_p). Falls back cleanly if scipy is absent."""
    xa = pd.to_numeric(a, errors="coerce").dropna().to_numpy(dtype=float)
    xb = pd.to_numeric(b, errors="coerce").dropna().to_numpy(dtype=float)
    if len(xa) < 3 or len(xb) < 3:
        return float("nan"), float("nan")

    if scipy_stats is not None:
        _, t_p = scipy_stats.ttest_ind(xa, xb, equal_var=False, nan_policy="omit")
        try:
            _, u_p = scipy_stats.mannwhitneyu(xa, xb, alternative="two-sided")
        except ValueError:
            u_p = float("nan")
        return float(t_p), float(u_p)

    # Normal-approximation Welch fallback when scipy is unavailable
    v1, v2 = np.var(xa, ddof=1), np.var(xb, ddof=1)
    se = math.sqrt(v1 / len(xa) + v2 / len(xb))
    if se <= 0:
        return float("nan"), float("nan")
    z = abs(float(np.mean(xa) - np.mean(xb))) / se
    t_p = math.erfc(z / math.sqrt(2.0))
    return t_p, float("nan")


# ---------------------------------------------------------------------------
# Pre-Earnings Pricing Metrics (Strictly entry_date)
# ---------------------------------------------------------------------------


def compute_entry_pricing_metrics(
    entry_df: pd.DataFrame,
    underlying_entry: float,
    median_abs_move_8q_pct: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "atm_strike": float("nan"),
        "atm_call_mid": float("nan"),
        "atm_put_mid": float("nan"),
        "atm_straddle_mid": float("nan"),
        "implied_move_pct": float("nan"),
        "im_to_median_ratio": float("nan"),
        "iv_atm_call": float("nan"),
        "iv_25d_call": float("nan"),
        "call_skew_25d": float("nan"),
    }
    if entry_df.empty or not (math.isfinite(underlying_entry) and underlying_entry > 0.0):
        return out

    calls = entry_df.loc[entry_df["right_norm"] == "CALL"].copy()
    puts = entry_df.loc[entry_df["right_norm"] == "PUT"].copy()

    # 1. ATM Straddle Implied Move
    valid_calls = calls.loc[
        (calls["ask"] > 0.0) & (calls["bid"] >= 0.0) & (calls["ask"] >= calls["bid"])
    ]
    valid_puts = puts.loc[
        (puts["ask"] > 0.0) & (puts["bid"] >= 0.0) & (puts["ask"] >= puts["bid"])
    ]

    common_strikes = sorted(
        set(valid_calls["strike_key"].dropna()).intersection(set(valid_puts["strike_key"].dropna()))
    )
    atm_strike = float("nan")
    if common_strikes:
        atm_strike = min(common_strikes, key=lambda k: (abs(k - underlying_entry), abs(k)))
        c_row = valid_calls.loc[valid_calls["strike_key"] == atm_strike].iloc[0]
        p_row = valid_puts.loc[valid_puts["strike_key"] == atm_strike].iloc[0]

        c_mid = 0.5 * (float(c_row["bid"]) + float(c_row["ask"]))
        p_mid = 0.5 * (float(p_row["bid"]) + float(p_row["ask"]))
        straddle_mid = c_mid + p_mid
        implied_move_pct = (straddle_mid / underlying_entry) * 100.0

        out["atm_strike"] = atm_strike
        out["atm_call_mid"] = c_mid
        out["atm_put_mid"] = p_mid
        out["atm_straddle_mid"] = straddle_mid
        out["implied_move_pct"] = implied_move_pct

        if math.isfinite(median_abs_move_8q_pct) and median_abs_move_8q_pct > 0.0:
            out["im_to_median_ratio"] = implied_move_pct / median_abs_move_8q_pct

        atm_iv = safe_float(c_row["implied_vol"])
        if math.isfinite(atm_iv) and atm_iv > 0.0:
            out["iv_atm_call"] = atm_iv

    # Fallback for ATM Call IV if ATM strike lacked positive IV
    iv_calls = calls.loc[
        calls["implied_vol"].notna()
        & (calls["implied_vol"] > 0.0)
        & calls["delta"].notna()
        & (calls["delta"] > 0.0)
        & (calls["delta"] < 1.0)
    ].copy()

    if not math.isfinite(out["iv_atm_call"]) and not iv_calls.empty:
        iv_calls["dist_u"] = (iv_calls["strike_key"] - underlying_entry).abs()
        out["iv_atm_call"] = float(iv_calls.sort_values("dist_u").iloc[0]["implied_vol"])

    # 2. 25-Delta Call IV & Skew (iv_25d_call - iv_atm_call)
    if not iv_calls.empty:
        iv_calls["dist_25d"] = (iv_calls["delta"] - 0.25).abs()
        out["iv_25d_call"] = float(
            iv_calls.sort_values(["dist_25d", "strike_key"]).iloc[0]["implied_vol"]
        )

    if math.isfinite(out["iv_25d_call"]) and math.isfinite(out["iv_atm_call"]):
        out["call_skew_25d"] = out["iv_25d_call"] - out["iv_atm_call"]

    return out


# ---------------------------------------------------------------------------
# Contract Selection & Exit Valuation
# ---------------------------------------------------------------------------


def select_call_by_delta(
    calls_entry: pd.DataFrame,
    target_delta: float,
    min_strike_exclusive: float | None = None,
) -> pd.Series | None:
    """Select the call contract on entry_date whose delta is closest to target_delta."""
    cand = calls_entry.loc[
        calls_entry["delta"].notna()
        & (calls_entry["delta"] > 0.0)
        & (calls_entry["delta"] < 1.0)
        & calls_entry["ask"].notna()
        & (calls_entry["ask"] > 0.0)
        & calls_entry["bid"].notna()
        & (calls_entry["bid"] >= 0.0)
    ].copy()
    if min_strike_exclusive is not None:
        cand = cand.loc[cand["strike_key"] > min_strike_exclusive]
    if cand.empty:
        return None

    cand["_delta_err"] = (cand["delta"] - target_delta).abs()
    cand["_spread_tmp"] = (cand["ask"] - cand["bid"]) / (0.5 * (cand["bid"] + cand["ask"]))
    cand = cand.sort_values(
        by=["_delta_err", "_spread_tmp", "strike_key"],
        ascending=[True, True, True],
    )
    return cand.iloc[0]


def value_leg_on_exit(
    exit_lookup: dict[tuple[str, float], pd.Series],
    exp_key: str,
    strike_key: float,
    underlying_exit: float,
) -> dict[str, Any]:
    """Match exact (expiration, strike) on exit_date; fallback to intrinsic if missing/worthless."""
    intrinsic = (
        max(0.0, underlying_exit - strike_key)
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

    # Missing, inverted, or both-zero (expired worthless / unquoted) -> intrinsic
    if not (math.isfinite(bid) and math.isfinite(ask)) or bid < 0.0 or ask <= 0.0 or ask < bid:
        return {
            "exit_bid": intrinsic,
            "exit_ask": intrinsic,
            "exit_mid": intrinsic,
            "exit_intrinsic": intrinsic,
            "exit_source": "intrinsic_zero_or_bad_quote",
        }

    # Guard against dead EOD bid=0.00 on a meaningfully ITM option (e.g. MM pulled bid post-move)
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


def price_single_call_trade(
    long_row: pd.Series,
    exit_vals: dict[str, Any],
    max_spread_pct: float,
    risk_per_trade: float,
) -> dict[str, Any]:
    e_bid = float(long_row["bid"])
    e_ask = float(long_row["ask"])
    e_mid = 0.5 * (e_bid + e_ask)
    e_sp = compute_spread_pct(e_bid, e_ask)
    long_illiquid = contract_is_illiquid(e_bid, e_ask, max_spread_pct)

    x_bid = float(exit_vals["exit_bid"])
    x_ask = float(exit_vals["exit_ask"])
    x_mid = float(exit_vals["exit_mid"])

    entry_prices = {
        "mid_to_mid": e_mid,
        "realistic": e_mid + REALISTIC_SLIP_FRAC * (e_ask - e_mid),
        "worst_case": e_ask,
    }
    exit_prices = {
        "mid_to_mid": x_mid,
        "realistic": x_mid - REALISTIC_SLIP_FRAC * (x_mid - x_bid),
        "worst_case": x_bid,
    }

    res: dict[str, Any] = {
        "strike_long": float(long_row["strike_key"]),
        "entry_delta_long": safe_float(long_row["delta"]),
        "entry_iv_long": safe_float(long_row["implied_vol"]),
        "entry_bid_long": e_bid,
        "entry_ask_long": e_ask,
        "entry_mid_long": e_mid,
        "entry_spread_pct_long": e_sp,
        "exit_bid_long": x_bid,
        "exit_ask_long": x_ask,
        "exit_mid_long": x_mid,
        "exit_intrinsic_long": float(exit_vals["exit_intrinsic"]),
        "exit_source_long": str(exit_vals["exit_source"]),
        "strike_short": float("nan"),
        "spread_width": float("nan"),
        "entry_delta_short": float("nan"),
        "entry_iv_short": float("nan"),
        "entry_bid_short": float("nan"),
        "entry_ask_short": float("nan"),
        "entry_mid_short": float("nan"),
        "entry_spread_pct_short": float("nan"),
        "exit_bid_short": float("nan"),
        "exit_ask_short": float("nan"),
        "exit_mid_short": float("nan"),
        "exit_intrinsic_short": float("nan"),
        "exit_source_short": None,
        "entry_spread_pct": e_sp,
        "net_entry_spread_pct": e_sp,
        "long_is_illiquid": long_illiquid,
        "short_is_illiquid": False,
        "is_illiquid": long_illiquid or (e_mid <= 0.0),
        "is_liquid": not (long_illiquid or (e_mid <= 0.0)),
    }

    for mode in SLIPPAGE_MODES:
        ep = entry_prices[mode]
        xp = max(0.0, exit_prices[mode]) if math.isfinite(exit_prices[mode]) else float("nan")
        ret = (xp - ep) / ep if (math.isfinite(ep) and ep > 0.0 and math.isfinite(xp)) else float("nan")
        res[f"entry_px_{mode}"] = ep
        res[f"exit_px_{mode}"] = xp
        res[f"ret_{mode}"] = ret
        res[f"ret_pct_{mode}"] = ret * 100.0 if math.isfinite(ret) else float("nan")
        res[f"pnl_1k_{mode}"] = risk_per_trade * ret if math.isfinite(ret) else float("nan")

    return res


def price_debit_spread_trade(
    long_row: pd.Series,
    short_row: pd.Series,
    long_exit: dict[str, Any],
    short_exit: dict[str, Any],
    max_spread_pct: float,
    risk_per_trade: float,
) -> dict[str, Any]:
    l_eb, l_ea = float(long_row["bid"]), float(long_row["ask"])
    l_em = 0.5 * (l_eb + l_ea)
    l_sp = compute_spread_pct(l_eb, l_ea)
    l_ill = contract_is_illiquid(l_eb, l_ea, max_spread_pct)

    s_eb, s_ea = float(short_row["bid"]), float(short_row["ask"])
    s_em = 0.5 * (s_eb + s_ea)
    s_sp = compute_spread_pct(s_eb, s_ea)
    s_ill = contract_is_illiquid(s_eb, s_ea, max_spread_pct)

    l_xb, l_xa, l_xm = (
        float(long_exit["exit_bid"]),
        float(long_exit["exit_ask"]),
        float(long_exit["exit_mid"]),
    )
    s_xb, s_xa, s_xm = (
        float(short_exit["exit_bid"]),
        float(short_exit["exit_ask"]),
        float(short_exit["exit_mid"]),
    )

    width = float(short_row["strike_key"]) - float(long_row["strike_key"])

    # Net debit to ENTER (buy long, sell short)
    net_e_mid = l_em - s_em
    net_e_real = (l_em + REALISTIC_SLIP_FRAC * (l_ea - l_em)) - (
        s_em - REALISTIC_SLIP_FRAC * (s_em - s_eb)
    )
    net_e_worst = l_ea - s_eb
    net_e_bid = l_eb - s_ea  # immediate liquidation value at entry
    net_sp = (net_e_worst - net_e_bid) / net_e_mid if net_e_mid > 0.0 else float("inf")

    # Net credit to EXIT (sell long, buy back short), bounded by [0, spread_width]
    def _clamp_exit(val: float) -> float:
        if not math.isfinite(val):
            return float("nan")
        return min(width, max(0.0, val))

    net_x_mid = _clamp_exit(l_xm - s_xm)
    net_x_real = _clamp_exit(
        (l_xm - REALISTIC_SLIP_FRAC * (l_xm - l_xb))
        - (s_xm + REALISTIC_SLIP_FRAC * (s_xa - s_xm))
    )
    net_x_worst = _clamp_exit(l_xb - s_xa)

    entry_prices = {
        "mid_to_mid": net_e_mid,
        "realistic": net_e_real,
        "worst_case": net_e_worst,
    }
    exit_prices = {
        "mid_to_mid": net_x_mid,
        "realistic": net_x_real,
        "worst_case": net_x_worst,
    }

    bad_debit = (
        (width <= 0.0)
        or (net_e_mid <= 0.0)
        or (net_e_real <= 0.0)
        or (net_e_worst <= 0.0)
        or (net_e_worst >= width)
    )
    is_illiquid = l_ill or s_ill or bad_debit

    res: dict[str, Any] = {
        "strike_long": float(long_row["strike_key"]),
        "entry_delta_long": safe_float(long_row["delta"]),
        "entry_iv_long": safe_float(long_row["implied_vol"]),
        "entry_bid_long": l_eb,
        "entry_ask_long": l_ea,
        "entry_mid_long": l_em,
        "entry_spread_pct_long": l_sp,
        "exit_bid_long": l_xb,
        "exit_ask_long": l_xa,
        "exit_mid_long": l_xm,
        "exit_intrinsic_long": float(long_exit["exit_intrinsic"]),
        "exit_source_long": str(long_exit["exit_source"]),
        "strike_short": float(short_row["strike_key"]),
        "spread_width": width,
        "entry_delta_short": safe_float(short_row["delta"]),
        "entry_iv_short": safe_float(short_row["implied_vol"]),
        "entry_bid_short": s_eb,
        "entry_ask_short": s_ea,
        "entry_mid_short": s_em,
        "entry_spread_pct_short": s_sp,
        "exit_bid_short": s_xb,
        "exit_ask_short": s_xa,
        "exit_mid_short": s_xm,
        "exit_intrinsic_short": float(short_exit["exit_intrinsic"]),
        "exit_source_short": str(short_exit["exit_source"]),
        "entry_spread_pct": max(l_sp, s_sp) if (math.isfinite(l_sp) and math.isfinite(s_sp)) else float("inf"),
        "net_entry_spread_pct": net_sp,
        "long_is_illiquid": l_ill,
        "short_is_illiquid": s_ill,
        "is_illiquid": is_illiquid,
        "is_liquid": not is_illiquid,
    }

    for mode in SLIPPAGE_MODES:
        ep = entry_prices[mode]
        xp = exit_prices[mode]
        ret = (xp - ep) / ep if (math.isfinite(ep) and ep > 0.0 and math.isfinite(xp)) else float("nan")
        res[f"entry_px_{mode}"] = ep
        res[f"exit_px_{mode}"] = xp
        res[f"ret_{mode}"] = ret
        res[f"ret_pct_{mode}"] = ret * 100.0 if math.isfinite(ret) else float("nan")
        res[f"pnl_1k_{mode}"] = risk_per_trade * ret if math.isfinite(ret) else float("nan")

    return res


# ---------------------------------------------------------------------------
# Backtest Engine
# ---------------------------------------------------------------------------


def run_backtest(
    manifest_path: Path,
    chains_path: Path,
    max_spread_pct: float = 0.25,
    im_threshold: float = 1.0,
    skew_threshold: float = 0.03,
    risk_per_trade: float = 1000.0,
    median_move_units: str = "auto",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if not chains_path.exists():
        raise FileNotFoundError(f"Chains file not found: {chains_path}")

    LOG.info("Loading manifest from %s", manifest_path)
    manifest = pd.read_parquet(manifest_path)
    LOG.info("Loading option chains from %s", chains_path)
    chains = pd.read_parquet(chains_path)
    LOG.info(
        "Loaded %d manifest events | %d chain rows across %d unique events",
        len(manifest),
        len(chains),
        int(chains["event_id"].nunique()),
    )

    # Normalize key chain columns
    chains = chains.copy()
    chains["right_norm"] = normalize_right(chains["right"])
    chains["exp_key"] = parse_date_str(chains["expiration"])
    chains["strike_key"] = pd.to_numeric(chains["strike"], errors="coerce").round(4)

    for col in ("bid", "ask", "delta", "implied_vol", "underlying_price", "volume"):
        if col in chains.columns:
            chains[col] = pd.to_numeric(chains[col], errors="coerce")

    # Deduplicate defensive safeguard: 1 row per (event_id, leg, exp_key, strike_key, right_norm)
    n_pre = len(chains)
    sort_cols = ["event_id", "leg", "exp_key", "strike_key", "right_norm"]
    if "timestamp" in chains.columns:
        chains = chains.sort_values(sort_cols + ["timestamp"])
    chains = chains.drop_duplicates(subset=sort_cols, keep="last").reset_index(drop=True)
    if len(chains) < n_pre:
        LOG.warning("Deduplicated %d duplicate contract-leg rows in options_chains", n_pre - len(chains))

    # Scale median_abs_move_8q to percentage points to match implied_move_pct
    mult = detect_median_move_multiplier(manifest["median_abs_move_8q"], median_move_units)
    manifest = manifest.copy()
    manifest["median_abs_move_8q_pct"] = pd.to_numeric(manifest["median_abs_move_8q"], errors="coerce") * mult

    # Group chains by event_id for O(N) single-pass processing
    chains_by_event: dict[str, pd.DataFrame] = {
        str(eid): grp for eid, grp in chains.groupby("event_id", sort=False)
    }

    event_summaries: list[dict[str, Any]] = []
    trade_records: list[dict[str, Any]] = []

    optional_manifest_cols = [
        "composite_score",
        "drawdown_6m",
        "upside_pop_count_8q",
        "eps_beat_count_4q",
        "adv_20d_dollar",
        "gap_pct",
        "c2c_pct",
        "eps_surprise_pct",
        "close_pre",
        "close_post",
    ]

    for mrow in manifest.to_dict(orient="records"):
        event_id = str(mrow["event_id"])
        ev_chain = chains_by_event.get(event_id)
        if ev_chain is None or ev_chain.empty:
            continue

        entry_df = ev_chain.loc[ev_chain["leg"] == "entry"]
        exit_df = ev_chain.loc[ev_chain["leg"] == "exit"]
        if entry_df.empty:
            continue

        # Underlying prices (chain primary, manifest close_pre/close_post fallback)
        u_entry_vals = entry_df["underlying_price"].dropna()
        u_entry_vals = u_entry_vals.loc[u_entry_vals > 0.0]
        underlying_entry = (
            float(u_entry_vals.median()) if not u_entry_vals.empty else safe_float(mrow.get("close_pre"))
        )

        u_exit_vals = exit_df["underlying_price"].dropna() if not exit_df.empty else pd.Series(dtype=float)
        u_exit_vals = u_exit_vals.loc[u_exit_vals > 0.0]
        underlying_exit = (
            float(u_exit_vals.median()) if not u_exit_vals.empty else safe_float(mrow.get("close_post"))
        )

        underlying_ret_pct = (
            ((underlying_exit / underlying_entry) - 1.0) * 100.0
            if (math.isfinite(underlying_entry) and underlying_entry > 0.0 and math.isfinite(underlying_exit))
            else float("nan")
        )

        entry_date = pd.Timestamp(mrow["entry_date"]).normalize()
        exit_date = pd.Timestamp(mrow["exit_date"]).normalize()
        earnings_exp = pd.Timestamp(entry_df["earnings_expiration"].iloc[0]).normalize()
        dte_entry = int((earnings_exp - entry_date).days)
        dte_exit = int((earnings_exp - exit_date).days)

        med_move_pct = safe_float(mrow.get("median_abs_move_8q_pct"))
        pricing = compute_entry_pricing_metrics(entry_df, underlying_entry, med_move_pct)

        im_ratio = pricing["im_to_median_ratio"]
        skew_25d = pricing["call_skew_25d"]
        pass_im = bool(math.isfinite(im_ratio) and im_ratio < im_threshold)
        pass_skew = bool(math.isfinite(skew_25d) and skew_25d <= skew_threshold)
        pass_both = pass_im and pass_skew

        base_meta: dict[str, Any] = {
            "event_id": event_id,
            "symbol": str(mrow["symbol"]),
            "calendar_quarter": str(mrow["calendar_quarter"]),
            "group": str(mrow["group"]),
            "earnings_date": pd.Timestamp(mrow["earnings_date"]).normalize(),
            "timing": str(mrow["timing"]),
            "entry_date": entry_date,
            "exit_date": exit_date,
            "earnings_expiration": earnings_exp,
            "dte_entry": dte_entry,
            "dte_exit": dte_exit,
            "median_abs_move_8q": safe_float(mrow.get("median_abs_move_8q")),
            "median_abs_move_8q_pct": med_move_pct,
            "underlying_entry": underlying_entry,
            "underlying_exit": underlying_exit,
            "underlying_ret_pct": underlying_ret_pct,
            **pricing,
            "pass_im_discount": pass_im,
            "pass_cheap_skew": pass_skew,
            "pass_both_filters": pass_both,
        }
        for c in optional_manifest_cols:
            if c in mrow:
                base_meta[c] = safe_float(mrow[c])

        event_summaries.append(base_meta)

        # Build fast O(1) exit lookup for CALLs keyed by (exp_key, strike_key)
        calls_entry = entry_df.loc[entry_df["right_norm"] == "CALL"]
        calls_exit = exit_df.loc[exit_df["right_norm"] == "CALL"] if not exit_df.empty else pd.DataFrame()
        exit_lookup: dict[tuple[str, float], pd.Series] = {}
        if not calls_exit.empty:
            for _, xrow in calls_exit.iterrows():
                ek = str(xrow["exp_key"])
                sk = float(xrow["strike_key"])
                exit_lookup[(ek, sk)] = xrow

        # Select target legs strictly on entry_date
        call_25d = select_call_by_delta(calls_entry, target_delta=0.25)
        call_15d = select_call_by_delta(calls_entry, target_delta=0.15)
        call_10d = (
            select_call_by_delta(
                calls_entry,
                target_delta=0.10,
                min_strike_exclusive=float(call_25d["strike_key"]),
            )
            if call_25d is not None
            else None
        )

        # Strategy A: 25-Delta OTM Call
        if call_25d is not None:
            x25 = value_leg_on_exit(
                exit_lookup,
                str(call_25d["exp_key"]),
                float(call_25d["strike_key"]),
                underlying_exit,
            )
            trade_a = {
                **base_meta,
                "strategy": "A_25d_call",
                **price_single_call_trade(call_25d, x25, max_spread_pct, risk_per_trade),
            }
            trade_records.append(trade_a)

        # Strategy B: 15-Delta OTM Call
        if call_15d is not None:
            x15 = value_leg_on_exit(
                exit_lookup,
                str(call_15d["exp_key"]),
                float(call_15d["strike_key"]),
                underlying_exit,
            )
            trade_b = {
                **base_meta,
                "strategy": "B_15d_call",
                **price_single_call_trade(call_15d, x15, max_spread_pct, risk_per_trade),
            }
            trade_records.append(trade_b)

        # Strategy C: 25/10-Delta Call Debit Spread
        if call_25d is not None and call_10d is not None:
            x25 = value_leg_on_exit(
                exit_lookup,
                str(call_25d["exp_key"]),
                float(call_25d["strike_key"]),
                underlying_exit,
            )
            x10 = value_leg_on_exit(
                exit_lookup,
                str(call_10d["exp_key"]),
                float(call_10d["strike_key"]),
                underlying_exit,
            )
            trade_c = {
                **base_meta,
                "strategy": "C_25_10d_spread",
                **price_debit_spread_trade(
                    call_25d, call_10d, x25, x10, max_spread_pct, risk_per_trade
                ),
            }
            trade_records.append(trade_c)

    events_df = pd.DataFrame(event_summaries)
    results_df = pd.DataFrame(trade_records)
    return events_df, results_df


# ---------------------------------------------------------------------------
# Reporting Helpers
# ---------------------------------------------------------------------------


def fmt_num(val: float, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val:{fmt}}{suffix}"


def fmt_money(val: float) -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return f"{val:+,.0f}"


def summarize_trades(df: pd.DataFrame, mode: str, risk_per_trade: float) -> dict[str, Any]:
    ret_col = f"ret_pct_{mode}"
    pnl_col = f"pnl_1k_{mode}"
    valid = df.loc[df[ret_col].notna()].copy()
    n = len(valid)
    if n == 0:
        return {
            "n": 0,
            "win_rate": float("nan"),
            "gt100": float("nan"),
            "gt200": float("nan"),
            "mean_ret": float("nan"),
            "med_ret": float("nan"),
            "tot_pnl": float("nan"),
            "tot_ret_pct": float("nan"),
        }

    r = valid[ret_col].to_numpy(dtype=float)
    tot_pnl = float(valid[pnl_col].sum())
    tot_risk = float(n * risk_per_trade)
    return {
        "n": n,
        "win_rate": float((r > 0.0).mean() * 100.0),
        "gt100": float((r > 100.0).mean() * 100.0),
        "gt200": float((r > 200.0).mean() * 100.0),
        "mean_ret": float(np.mean(r)),
        "med_ret": float(np.median(r)),
        "tot_pnl": tot_pnl,
        "tot_ret_pct": (tot_pnl / tot_risk) * 100.0 if tot_risk > 0 else float("nan"),
    }


def print_pricing_diagnostics(events_df: pd.DataFrame, im_threshold: float, skew_threshold: float) -> None:
    print("\n" + "=" * 104)
    print("SECTION 1: PRE-EARNINGS PRICING CHECK — IS THE TOP-50 SIGNAL ALREADY PRICED IN? (entry_date)")
    print("=" * 104)

    top = events_df.loc[events_df["group"] == "top50"]
    ctrl = events_df.loc[events_df["group"] == "control"]
    print(f"Populated Events: Top-50 = {len(top)} | Control = {len(ctrl)} | Total = {len(events_df)}\n")

    header = (
        f"{'Metric':<28} {'Top50 Med':>10} {'Ctrl Med':>10} {'Top50 Mean':>11} "
        f"{'Ctrl Mean':>10} {'Diff(Mean)':>11} {'Welch p':>9} {'MWU p':>9}"
    )
    print(header)
    print("-" * len(header))

    metrics = [
        ("implied_move_pct (%)", "implied_move_pct", 1.0),
        ("median_abs_move_8q (%)", "median_abs_move_8q_pct", 1.0),
        ("im_to_median_ratio", "im_to_median_ratio", 1.0),
        ("iv_atm_call (%)", "iv_atm_call", 100.0),
        ("iv_25d_call (%)", "iv_25d_call", 100.0),
        ("call_skew_25d (vol pts)", "call_skew_25d", 100.0),
        ("dte_entry (cal days)", "dte_entry", 1.0),
        ("realized_u_ret_pct (%)", "underlying_ret_pct", 1.0),
    ]
    for label, col, scale in metrics:
        s_t = pd.to_numeric(top[col], errors="coerce") * scale
        s_c = pd.to_numeric(ctrl[col], errors="coerce") * scale
        t_med, c_med = float(s_t.median()), float(s_c.median())
        t_mean, c_mean = float(s_t.mean()), float(s_c.mean())
        diff = t_mean - c_mean
        tp, up = welch_or_mwu_pvalues(s_t, s_c)
        print(
            f"{label:<28} {fmt_num(t_med):>10} {fmt_num(c_med):>10} {fmt_num(t_mean):>11} "
            f"{fmt_num(c_mean):>10} {fmt_num(diff, '+.2f'):>11} {fmt_num(tp, '.4f'):>9} {fmt_num(up, '.4f'):>9}"
        )

    print("\nPre-Earnings Filter Eligibility Rates:")
    for grp_name, sub in (("Top-50", top), ("Control", ctrl)):
        im_pct = 100.0 * float(sub["pass_im_discount"].mean())
        sk_pct = 100.0 * float(sub["pass_cheap_skew"].mean())
        both_pct = 100.0 * float(sub["pass_both_filters"].mean())
        print(
            f"  {grp_name:<8}: IM Discount (<{im_threshold:.2f}) = {im_pct:5.1f}% ({int(sub['pass_im_discount'].sum()):3d}) | "
            f"Cheap Skew (<={skew_threshold:.2f}) = {sk_pct:5.1f}% ({int(sub['pass_cheap_skew'].sum()):3d}) | "
            f"Both = {both_pct:5.1f}% ({int(sub['pass_both_filters'].sum()):3d})"
        )


def print_liquidity_and_exit_audit(results_df: pd.DataFrame, max_spread_pct: float) -> None:
    print("\n" + "=" * 104)
    print(f"SECTION 2: LIQUIDITY GATEKEEPER (bid>0, ask>0, spread<={max_spread_pct*100:.0f}%) & EXIT-MATCH AUDIT")
    print("=" * 104)

    header = (
        f"{'Strategy':<24} {'Total':>6} {'Liquid':>7} {'Pass%':>7} {'MedDelta':>9} "
        f"{'MedSprd%':>9} {'ExitQuote':>10} {'IntrFallback':>13} {'ITMFallback':>12}"
    )
    print(header)
    print("-" * len(header))

    for strat_key, strat_label in STRATEGIES:
        sub = results_df.loc[results_df["strategy"] == strat_key]
        n_tot = len(sub)
        n_liq = int(sub["is_liquid"].sum())
        pass_pct = (100.0 * n_liq / n_tot) if n_tot else float("nan")
        med_d = float(sub["entry_delta_long"].median()) if n_tot else float("nan")
        med_sp = float(sub["entry_spread_pct"].replace([np.inf, -np.inf], np.nan).median() * 100.0) if n_tot else float("nan")

        matched_q = int((sub["exit_source_long"] == "matched_quote").sum())
        fallback_mask = sub["exit_source_long"] != "matched_quote"
        n_fb = int(fallback_mask.sum())
        n_fb_itm = int((fallback_mask & (sub["exit_intrinsic_long"] > 0.0)).sum())

        print(
            f"{strat_label:<24} {n_tot:>6d} {n_liq:>7d} {fmt_num(pass_pct, '.1f', '%'):>7} "
            f"{fmt_num(med_d, '.3f'):>9} {fmt_num(med_sp, '.1f', '%'):>9} "
            f"{matched_q:>10d} {n_fb:>13d} {n_fb_itm:>12d}"
        )

    # Extra clarity on Strategy C short-leg spread bottleneck
    sub_c = results_df.loc[results_df["strategy"] == "C_25_10d_spread"]
    if not sub_c.empty:
        l_pass = int((~sub_c["long_is_illiquid"]).sum())
        s_pass = int((~sub_c["short_is_illiquid"]).sum())
        both_pass = int(sub_c["is_liquid"].sum())
        print(
            f"\n  Note (Strategy C legs): 25d long leg liquid = {l_pass}/{len(sub_c)} "
            f"({100.0*l_pass/len(sub_c):.1f}%) | 10d short leg liquid = {s_pass}/{len(sub_c)} "
            f"({100.0*s_pass/len(sub_c):.1f}%) | Both + valid debit = {both_pass}/{len(sub_c)} "
            f"({100.0*both_pass/len(sub_c):.1f}%)"
        )


def print_bakeoff_tables(
    results_df: pd.DataFrame,
    risk_per_trade: float,
    include_illiquid: bool,
) -> None:
    scope_label = "ALL TRADES (INCL. ILLIQUID)" if include_illiquid else "LIQUID TRADES ONLY"
    work = results_df if include_illiquid else results_df.loc[results_df["is_liquid"]].copy()

    print("\n" + "=" * 104)
    print(f"SECTION 3: STRATEGY BAKE-OFF — TOP-50 vs. CONTROL ({scope_label}, ${risk_per_trade:,.0f} RISK/TRADE)")
    print("=" * 104)

    header = (
        f"{'Strategy':<24} {'Group':<8} {'N':>5} {'Win%>0':>8} {'>+100%':>8} {'>+200%':>8} "
        f"{'Mean%':>9} {'Med%':>9} {'TotPnL($)':>12} {'TotRet%':>9}"
    )

    mode_titles = [
        ("realistic", "EXECUTION MODE: REALISTIC (Mid +/- 35% of half-spread)"),
        ("worst_case", "EXECUTION MODE: WORST_CASE (Full Ask-to-Bid)"),
        ("mid_to_mid", "EXECUTION MODE: MID_TO_MID (Theoretical Ceiling Reference)"),
    ]

    for mode, title in mode_titles:
        print(f"\n--- {title} ---")
        print(header)
        print("-" * len(header))
        for strat_key, strat_label in STRATEGIES:
            for grp_key, grp_label in (("top50", "Top-50"), ("control", "Control")):
                sub = work.loc[(work["strategy"] == strat_key) & (work["group"] == grp_key)]
                s = summarize_trades(sub, mode, risk_per_trade)
                print(
                    f"{strat_label:<24} {grp_label:<8} {s['n']:>5d} "
                    f"{fmt_num(s['win_rate'], '.1f', '%'):>8} "
                    f"{fmt_num(s['gt100'], '.1f', '%'):>8} "
                    f"{fmt_num(s['gt200'], '.1f', '%'):>8} "
                    f"{fmt_num(s['mean_ret'], '+.1f', '%'):>9} "
                    f"{fmt_num(s['med_ret'], '+.1f', '%'):>9} "
                    f"{fmt_money(s['tot_pnl']):>12} "
                    f"{fmt_num(s['tot_ret_pct'], '+.1f', '%'):>9}"
                )
            # Alpha delta line (Top-50 minus Control)
            s_top = summarize_trades(
                work.loc[(work["strategy"] == strat_key) & (work["group"] == "top50")],
                mode,
                risk_per_trade,
            )
            s_ctl = summarize_trades(
                work.loc[(work["strategy"] == strat_key) & (work["group"] == "control")],
                mode,
                risk_per_trade,
            )
            if s_top["n"] > 0 and s_ctl["n"] > 0:
                d_win = s_top["win_rate"] - s_ctl["win_rate"]
                d_100 = s_top["gt100"] - s_ctl["gt100"]
                d_200 = s_top["gt200"] - s_ctl["gt200"]
                d_mean = s_top["mean_ret"] - s_ctl["mean_ret"]
                d_med = s_top["med_ret"] - s_ctl["med_ret"]
                d_pnl = s_top["tot_pnl"] - s_ctl["tot_pnl"]
                print(
                    f"{'  -> Top50 - Control':<24} {'Delta':<8} {'':>5} "
                    f"{fmt_num(d_win, '+.1f', '%'):>8} "
                    f"{fmt_num(d_100, '+.1f', '%'):>8} "
                    f"{fmt_num(d_200, '+.1f', '%'):>8} "
                    f"{fmt_num(d_mean, '+.1f', '%'):>9} "
                    f"{fmt_num(d_med, '+.1f', '%'):>9} "
                    f"{fmt_money(d_pnl):>12} {'':>9}"
                )
            print("-" * len(header))


def print_filter_breakdown(
    results_df: pd.DataFrame,
    risk_per_trade: float,
    im_threshold: float,
    skew_threshold: float,
    include_illiquid: bool,
) -> None:
    scope_label = "ALL TRADES" if include_illiquid else "LIQUID TRADES"
    work = results_df if include_illiquid else results_df.loc[results_df["is_liquid"]].copy()

    print("\n" + "=" * 104)
    print(
        f"SECTION 4: FILTER ATTRIBUTION — IM DISCOUNT (<{im_threshold:.2f}) & "
        f"CHEAP SKEW (<={skew_threshold:.2f}) [{scope_label}]"
    )
    print("=" * 104)

    filter_defs = [
        ("Baseline (All)", pd.Series(True, index=work.index)),
        (f"IM Discount (<{im_threshold:.1f})", work["pass_im_discount"].fillna(False)),
        (f"Cheap Skew (<={skew_threshold:.2f})", work["pass_cheap_skew"].fillna(False)),
        ("Both Filters", work["pass_both_filters"].fillna(False)),
    ]

    header = (
        f"{'Strategy':<24} {'Filter':<22} {'N':>4} {'Win%>0':>8} {'>+100%':>8} {'>+200%':>8} "
        f"{'Mean%':>9} {'Med%':>9} {'TotPnL($)':>11}"
    )

    for grp_key, grp_title in (("top50", "TOP-50 GROUP"), ("control", "CONTROL GROUP")):
        for mode in ("realistic", "worst_case"):
            print(f"\n--- {grp_title} | {mode.upper()} ---")
            print(header)
            print("-" * len(header))
            grp_df = work.loc[work["group"] == grp_key]
            for strat_key, strat_label in STRATEGIES:
                strat_df = grp_df.loc[grp_df["strategy"] == strat_key]
                for idx, (fname, fmask) in enumerate(filter_defs):
                    sub = strat_df.loc[fmask.reindex(strat_df.index, fill_value=False)]
                    s = summarize_trades(sub, mode, risk_per_trade)
                    lbl = strat_label if idx == 0 else ""
                    print(
                        f"{lbl:<24} {fname:<22} {s['n']:>4d} "
                        f"{fmt_num(s['win_rate'], '.1f', '%'):>8} "
                        f"{fmt_num(s['gt100'], '.1f', '%'):>8} "
                        f"{fmt_num(s['gt200'], '.1f', '%'):>8} "
                        f"{fmt_num(s['mean_ret'], '+.1f', '%'):>9} "
                        f"{fmt_num(s['med_ret'], '+.1f', '%'):>9} "
                        f"{fmt_money(s['tot_pnl']):>11}"
                    )
                print("-" * len(header))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2 Step 2: Pre-earnings options pricing diagnostics & strategy backtest."
    )
    parser.add_argument("--manifest-path", type=Path, default=Path("data/options_manifest.parquet"))
    parser.add_argument("--chains-path", type=Path, default=Path("data/options_chains.parquet"))
    parser.add_argument("--output-path", type=Path, default=Path("data/options_results.parquet"))
    parser.add_argument(
        "--max-spread-pct",
        type=float,
        default=0.25,
        help="Maximum allowed entry (ask-bid)/mid before flagging contract illiquid (default: 0.25).",
    )
    parser.add_argument(
        "--im-threshold",
        type=float,
        default=1.0,
        help="Implied Move Discount filter cutoff: im_to_median_ratio < threshold (default: 1.0).",
    )
    parser.add_argument(
        "--skew-threshold",
        type=float,
        default=0.03,
        help="Cheap Skew filter cutoff: call_skew_25d <= threshold (default: 0.03).",
    )
    parser.add_argument(
        "--risk-per-trade",
        type=float,
        default=1000.0,
        help="Fixed dollar risk per trade for Total Return ($) calculation (default: 1000).",
    )
    parser.add_argument(
        "--median-move-units",
        choices=("auto", "decimal", "pct"),
        default="auto",
        help="Unit convention for median_abs_move_8q in options_manifest.parquet.",
    )
    parser.add_argument(
        "--include-illiquid",
        action="store_true",
        help="Include illiquid-flagged trades in terminal tables (results parquet always saves all trades).",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging(verbose=args.verbose)

    events_df, results_df = run_backtest(
        manifest_path=args.manifest_path,
        chains_path=args.chains_path,
        max_spread_pct=args.max_spread_pct,
        im_threshold=args.im_threshold,
        skew_threshold=args.skew_threshold,
        risk_per_trade=args.risk_per_trade,
        median_move_units=args.median_move_units,
    )

    if results_df.empty:
        LOG.error("No trades generated. Check manifest and chains files.")
        return 1

    atomic_write_parquet(results_df, args.output_path)
    size_kb = args.output_path.stat().st_size / 1024.0
    LOG.info(
        "Saved trade-level results -> %s | rows=%d | events=%d | size=%.1f KB",
        args.output_path,
        len(results_df),
        int(results_df["event_id"].nunique()),
        size_kb,
    )

    print_pricing_diagnostics(events_df, args.im_threshold, args.skew_threshold)
    print_liquidity_and_exit_audit(results_df, args.max_spread_pct)
    print_bakeoff_tables(results_df, args.risk_per_trade, include_illiquid=args.include_illiquid)
    print_filter_breakdown(
        results_df,
        risk_per_trade=args.risk_per_trade,
        im_threshold=args.im_threshold,
        skew_threshold=args.skew_threshold,
        include_illiquid=args.include_illiquid,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
