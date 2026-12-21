#!/usr/bin/env python3
"""Mega-Cap Earnings VRP Backtest (ThetaData Terminal v3).

Builds a zero-lookahead, survivorship-bias-free ultra-liquid universe by selecting
the Top-N events per quarter ranked by pre-earnings `adv_20d_dollar` from
`data/events.parquet`, ingests EOD option chains & Greeks from ThetaData v3 into
an isolated cache (`data/raw/options_megacap/`), and evaluates:
  - Pure ATM Straddle VRP (Implied Move vs. Realized |C2C|)
  - BPS_25_10  : 25/10-Delta Bull Put Credit Spread (defined risk, bullish + short vol)
  - IC_25_10   : 25/10-Delta Iron Condor (defined risk, neutral short vol)
  - IBF_ATM_15 : ATM / 15-Delta Iron Butterfly (defined risk, pure ATM IV crush)

Usage:
    python src/megacap_vrp.py --test
    python src/megacap_vrp.py --all
    python src/megacap_vrp.py --analyze --spread-cap 0.05
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import requests
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
)
from pandas.tseries.offsets import CustomBusinessDay
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

THETADATA_GREEKS_EOD_PATH = "/v3/option/history/greeks/eod"
NO_DATA_STATUS_CODES = frozenset({204, 404, 472})
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

TIMING_MAP: dict[str, str] = {
    "BMO": "BMO",
    "BEFORE OPEN": "BMO",
    "BEFORE_OPEN": "BMO",
    "BEFORE MARKET OPEN": "BMO",
    "PRE": "BMO",
    "PRE-MARKET": "BMO",
    "PREMARKET": "BMO",
    "AMC": "AMC",
    "AFTER CLOSE": "AMC",
    "AFTER_CLOSE": "AMC",
    "AFTER MARKET CLOSE": "AMC",
    "POST": "AMC",
    "POST-MARKET": "AMC",
    "POSTMARKET": "AMC",
}

STRATEGIES: tuple[tuple[str, str, int], ...] = (
    ("BPS_25_10", "Bull Put Spread 25/10d", 2),
    ("IC_25_10", "Iron Condor 25/10d", 4),
    ("IBF_ATM_15", "Iron Butterfly ATM/15d", 4),
)

# Execution modes: (key, label, half_spread_slip_fraction, charge_commission)
EXEC_MODES: tuple[tuple[str, str, float, bool], ...] = (
    ("mid_to_mid", "MID_TO_MID (Gross Ceiling)", 0.00, False),
    ("limit_20", "LIMIT_20 (Mid +/- 20% h-sprd, Net)", 0.20, True),
    ("realistic_35", "REALISTIC_35 (Mid +/- 35% h-sprd, Net)", 0.35, True),
    ("worst_case", "WORST_CASE (Full Ask-to-Bid, Net)", 1.00, True),
)

_THREAD_LOCAL = threading.local()
LOG = logging.getLogger("megacap_vrp")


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


def resolve_column(df: pd.DataFrame, candidates: list[str], logical_name: str) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    lower_map = {str(c).lower(): c for c in df.columns}
    for col in candidates:
        if col.lower() in lower_map:
            return lower_map[col.lower()]
    raise KeyError(
        f"Missing column for '{logical_name}'. Tried {candidates}. Available: {list(df.columns)}"
    )


def parse_date_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        dt = pd.to_datetime(series, errors="coerce")
        if dt.dt.tz is not None:
            dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
        return dt.dt.normalize().astype("datetime64[ns]")

    s = series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    compact = s.str.fullmatch(r"\d{8}").fillna(False).to_numpy(dtype=bool)
    if compact.any():
        out.iloc[compact] = pd.to_datetime(s.iloc[compact], format="%Y%m%d", errors="coerce").astype(
            "datetime64[ns]"
        )
    other = (~compact) & s.notna().to_numpy(dtype=bool) & (s != "").fillna(False).to_numpy(dtype=bool)
    if other.any():
        parsed = pd.to_datetime(s.iloc[other], errors="coerce")
        if pd.api.types.is_datetime64_any_dtype(parsed) and parsed.dt.tz is not None:
            parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
        out.iloc[other] = pd.to_datetime(parsed, errors="coerce").dt.normalize().astype("datetime64[ns]")
    return out


def parse_date_str(series: pd.Series) -> pd.Series:
    return parse_date_series(series).dt.strftime("%Y-%m-%d").astype("string")


def normalize_right(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip().str.upper()
    out = pd.Series(pd.NA, index=series.index, dtype="string")
    out = out.mask(s.str.startswith("C", na=False), "CALL")
    out = out.mask(s.str.startswith("P", na=False), "PUT")
    return out


def normalize_quarter(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.upper()
        .str.replace("-Q", "Q", regex=False)
        .str.replace(" ", "", regex=False)
    )


def normalize_pct_series(series: pd.Series) -> pd.Series:
    """Scale decimal returns/moves (e.g. 0.05) to percentage points (5.0)."""
    num = pd.to_numeric(series, errors="coerce")
    clean = num.dropna()
    if clean.empty:
        return num
    scale = 100.0 if float(clean.abs().median()) < 1.0 else 1.0
    return num * scale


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


def sanitize_token(token: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", token.strip())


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


def atomic_write_json(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.stem}.{uuid4().hex}.json.tmp"
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def one_sample_t_stat(vals: np.ndarray | pd.Series) -> tuple[float, float]:
    x = pd.to_numeric(pd.Series(vals), errors="coerce").dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 3:
        return float("nan"), float("nan")
    sd = float(np.std(x, ddof=1))
    if sd <= 0.0:
        return float("nan"), float("nan")
    t_val = float(np.mean(x)) / (sd / math.sqrt(n))
    p_val = math.erfc(abs(t_val) / math.sqrt(2.0))
    return t_val, p_val


def compute_spread_pct(bid: float, ask: float) -> float:
    if not (math.isfinite(bid) and math.isfinite(ask)):
        return float("nan")
    mid = 0.5 * (bid + ask)
    if mid <= 0.0:
        return float("inf")
    return (ask - bid) / mid


# ---------------------------------------------------------------------------
# NYSE Calendar & Alignment
# ---------------------------------------------------------------------------


class _NYSEFallbackCalendar(AbstractHolidayCalendar):
    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=nearest_workday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday(
            "Juneteenth National Independence Day",
            month=6,
            day=19,
            observance=nearest_workday,
            start_date="2022-01-01",
        ),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
        Holiday("National Day of Mourning (Carter)", year=2025, month=1, day=9),
    ]


def get_nyse_sessions(start_date: pd.Timestamp, end_date: pd.Timestamp) -> pd.DatetimeIndex:
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")
    try:
        import pandas_market_calendars as mcal  # type: ignore[import-untyped]

        nyse = mcal.get_calendar("NYSE")
        schedule = nyse.schedule(start_date=start_str, end_date=end_str)
        return pd.DatetimeIndex(schedule.index).tz_localize(None).normalize().sort_values()
    except ImportError:
        LOG.warning("pandas_market_calendars not installed; using built-in NYSE calendar fallback.")
        bday = CustomBusinessDay(calendar=_NYSEFallbackCalendar())
        return pd.date_range(start=start_date, end=end_date, freq=bday).normalize().sort_values()


def assign_trade_dates(df: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    session_vals = sessions.values.astype("datetime64[D]")
    event_vals = df["earnings_date"].values.astype("datetime64[D]")
    idx = np.searchsorted(session_vals, event_vals, side="left")

    safe_idx = np.minimum(idx, len(session_vals) - 1)
    is_trading_day = (idx < len(session_vals)) & (session_vals[safe_idx] == event_vals)
    is_amc = df["timing"].to_numpy() == "AMC"

    entry_idx = np.where(is_trading_day & is_amc, idx, idx - 1)
    exit_idx = np.where(is_trading_day & is_amc, idx + 1, idx)

    if (entry_idx < 0).any() or (exit_idx >= len(session_vals)).any():
        raise ValueError("NYSE session buffer does not cover all entry/exit dates.")

    out = df.copy()
    out["entry_date"] = pd.to_datetime(session_vals[entry_idx]).astype("datetime64[ns]")
    out["exit_date"] = pd.to_datetime(session_vals[exit_idx]).astype("datetime64[ns]")
    return out


# ---------------------------------------------------------------------------
# Step 1: Build Survivorship-Bias-Free Mega-Cap Manifest
# ---------------------------------------------------------------------------


def build_megacap_manifest(
    events_path: Path,
    start_quarter: str,
    end_quarter: str,
    top_n_per_quarter: int,
    min_prior_quarters: int = 4,
    min_adv_dollar: float = 100_000_000.0,
) -> pd.DataFrame:
    if not events_path.exists():
        raise FileNotFoundError(f"Phase 1 events file not found: {events_path}")

    LOG.info("Loading events from %s", events_path)
    df = pd.read_parquet(events_path)

    ticker_col = resolve_column(df, ["ticker", "symbol", "underlying"], "ticker")
    date_col = resolve_column(df, ["earnings_date", "report_date", "event_date", "date"], "earnings_date")
    timing_col = resolve_column(df, ["timing", "release_timing", "bmo_amc", "report_time"], "timing")
    prior_col = resolve_column(df, ["prior_quarters_count", "prior_quarters"], "prior_quarters_count")

    work = df.copy()
    work["symbol"] = work[ticker_col].astype("string").str.strip().str.upper()
    work["earnings_date"] = parse_date_series(work[date_col])
    work["timing"] = work[timing_col].astype("string").str.strip().str.upper().map(TIMING_MAP)
    work["calendar_quarter"] = normalize_quarter(work["calendar_quarter"])
    work["adv_20d_dollar"] = pd.to_numeric(work["adv_20d_dollar"], errors="coerce")
    work["prior_q"] = pd.to_numeric(work[prior_col], errors="coerce")

    start_q = start_quarter.strip().upper().replace("-Q", "Q")
    end_q = end_quarter.strip().upper().replace("-Q", "Q")

    work = work.loc[
        (work["calendar_quarter"] >= start_q)
        & (work["calendar_quarter"] <= end_q)
        & (work["adv_20d_dollar"] >= min_adv_dollar)
        & (work["prior_q"] >= min_prior_quarters)
        & (work["timing_inferred"].fillna(True).eq(False))
        & work["timing"].notna()
        & work["symbol"].notna()
        & (work["symbol"] != "")
        & work["earnings_date"].notna()
    ].copy()

    # Deduplicate deterministically on (symbol, earnings_date, timing)
    work = work.sort_values(
        by=["calendar_quarter", "symbol", "earnings_date", "timing", "adv_20d_dollar"],
        ascending=[True, True, True, True, False],
    ).drop_duplicates(subset=["symbol", "earnings_date", "timing"], keep="first")

    if work.empty:
        raise ValueError("No eligible mega-cap events after filtering.")

    # Align entry_date / exit_date and drop any incomplete/future event
    min_dt = work["earnings_date"].min() - pd.Timedelta(days=30)
    max_dt = work["earnings_date"].max() + pd.Timedelta(days=30)
    sessions = get_nyse_sessions(min_dt, max_dt)
    work = assign_trade_dates(work, sessions)

    # Guard against querying today's unfinished EOD or future dates
    yesterday_ny = pd.Timestamp.now(tz="America/New_York").normalize().tz_localize(None) - pd.Timedelta(days=1)
    n_pre_date = len(work)
    work = work.loc[work["exit_date"] <= yesterday_ny].copy()
    if len(work) < n_pre_date:
        LOG.info(
            "Dropped %d events with exit_date > %s (incomplete/future)",
            n_pre_date - len(work),
            yesterday_ny.strftime("%Y-%m-%d"),
        )

    # Rank strictly by pre-earnings adv_20d_dollar inside each calendar quarter
    parts: list[pd.DataFrame] = []
    LOG.info("Per-quarter Top-%d by pre-earnings ADV ($):", top_n_per_quarter)
    for q in sorted(work["calendar_quarter"].unique().tolist()):
        qdf = work.loc[work["calendar_quarter"] == q].sort_values(
            by=["adv_20d_dollar", "symbol"], ascending=[False, True]
        )
        pick = qdf.head(top_n_per_quarter).copy()
        pick["adv_rank"] = np.arange(1, len(pick) + 1)
        parts.append(pick)
        min_adv_m = float(pick["adv_20d_dollar"].min()) / 1e6
        med_adv_m = float(pick["adv_20d_dollar"].median()) / 1e6
        max_adv_m = float(pick["adv_20d_dollar"].max()) / 1e6
        LOG.info(
            "  %s: eligible=%4d | picked=%2d | ADV($M) min=%.0f, med=%.0f, max=%.0f",
            q,
            len(qdf),
            len(pick),
            min_adv_m,
            med_adv_m,
            max_adv_m,
        )

    manifest = pd.concat(parts, ignore_index=True)
    manifest["event_id"] = [
        f"{q}_{sanitize_token(sym)}_{ed.strftime('%Y%m%d')}_{t}"
        for q, sym, ed, t in zip(
            manifest["calendar_quarter"],
            manifest["symbol"],
            manifest["earnings_date"],
            manifest["timing"],
        )
    ]
    if not manifest["event_id"].is_unique:
        raise ValueError("Duplicate event_id detected in manifest.")

    manifest = manifest.sort_values(
        by=["calendar_quarter", "adv_rank", "symbol"], ascending=[True, True, True]
    ).reset_index(drop=True)
    LOG.info(
        "Mega-cap manifest ready: %d events across %d quarters (%d unique tickers)",
        len(manifest),
        int(manifest["calendar_quarter"].nunique()),
        int(manifest["symbol"].nunique()),
    )
    return manifest


# ---------------------------------------------------------------------------
# Step 2: ThetaData Terminal v3 Ingestion (Resumable Isolated Cache)
# ---------------------------------------------------------------------------


def get_thread_session() -> requests.Session:
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        _THREAD_LOCAL.session = session
    return session


def fetch_eod_greeks_csv(
    base_url: str,
    symbol: str,
    query_date: pd.Timestamp,
    max_dte: int,
    strike_range: int,
    max_retries: int = 3,
    backoff_base: float = 1.5,
    timeout: tuple[int, int] = (10, 60),
) -> tuple[str, pd.DataFrame, str | None, str]:
    url = f"{base_url.rstrip('/')}{THETADATA_GREEKS_EOD_PATH}"
    date_str = query_date.strftime("%Y%m%d")
    params = {
        "symbol": symbol,
        "expiration": "*",
        "start_date": date_str,
        "end_date": date_str,
        "max_dte": str(max_dte),
        "strike_range": str(strike_range),
        "option_use_nbbo": "true",
        "format": "csv",
    }
    session = get_thread_session()
    prepared_url = requests.Request("GET", url, params=params).prepare().url or url
    last_error: str | None = None

    for attempt in range(max_retries + 1):
        try:
            resp = session.get(url, params=params, timeout=timeout)
        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
        ) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(backoff_base * (2**attempt) + random.uniform(0.0, 0.5))
                continue
            return "error", pd.DataFrame(), last_error, prepared_url

        code = resp.status_code
        text = resp.text or ""
        if code == 200:
            stripped = text.strip()
            if not stripped:
                return "empty", pd.DataFrame(), None, prepared_url
            if stripped.startswith("{") or stripped.startswith("["):
                return "error", pd.DataFrame(), f"Unexpected JSON payload: {stripped[:250]}", prepared_url
            try:
                raw_df = pd.read_csv(io.StringIO(text))
            except Exception as exc:
                return "error", pd.DataFrame(), f"CSV parse error: {exc}", prepared_url
            raw_df.columns = [str(c).strip() for c in raw_df.columns]
            if raw_df.empty:
                return "empty", raw_df, None, prepared_url
            return "ok", raw_df, None, prepared_url

        if code in NO_DATA_STATUS_CODES:
            return "empty", pd.DataFrame(), f"HTTP {code}: {text.strip()[:160]}", prepared_url

        if code in RETRYABLE_STATUS_CODES:
            last_error = f"HTTP {code}: {text.strip()[:200]}"
            if attempt < max_retries:
                retry_after = resp.headers.get("Retry-After")
                sleep_s = (
                    float(retry_after) + random.uniform(0.0, 0.4)
                    if (retry_after and retry_after.replace(".", "", 1).isdigit())
                    else backoff_base * (2**attempt) + random.uniform(0.0, 0.5)
                )
                time.sleep(sleep_s)
                continue
            return "error", pd.DataFrame(), last_error, prepared_url

        return "error", pd.DataFrame(), f"HTTP {code}: {text.strip()[:250]}", prepared_url

    return "error", pd.DataFrame(), last_error or "Unknown failure", prepared_url


def filter_earnings_expiration(
    df: pd.DataFrame,
    earnings_date: pd.Timestamp,
    preferred_expiration: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    if df.empty:
        return df.copy(), None
    exp_col = resolve_column(df, ["expiration", "expiration_date", "exp"], "expiration")
    exp_dates = parse_date_series(df[exp_col])
    valid_exps = exp_dates.loc[exp_dates > earnings_date].dropna()
    if valid_exps.empty:
        return df.iloc[0:0].copy(), None
    target_exp = (
        preferred_expiration
        if (preferred_expiration is not None and (valid_exps == preferred_expiration).any())
        else valid_exps.min()
    )
    return df.loc[exp_dates == target_exp].copy(), target_exp


def cache_paths(cache_dir: Path, event_id: str) -> tuple[Path, Path]:
    return cache_dir / f"{event_id}.parquet", cache_dir / f"{event_id}.meta.json"


def ingest_single_event(
    row: dict[str, Any],
    cache_dir: Path,
    base_url: str,
    max_dte: int,
    strike_range: int,
    overwrite: bool,
    retry_empty: bool,
) -> dict[str, Any]:
    event_id = str(row["event_id"])
    symbol = str(row["symbol"])
    earnings_date = pd.Timestamp(row["earnings_date"]).normalize()
    entry_date = pd.Timestamp(row["entry_date"]).normalize()
    exit_date = pd.Timestamp(row["exit_date"]).normalize()
    parquet_path, meta_path = cache_paths(cache_dir, event_id)

    if not overwrite and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (meta.get("status") == "ok" and parquet_path.exists()) or (
                meta.get("status") == "empty" and not retry_empty
            ):
                meta["from_cache"] = True
                return meta
        except Exception:
            pass

    e_stat, e_raw, e_err, e_url = fetch_eod_greeks_csv(
        base_url, symbol, entry_date, max_dte, strike_range
    )
    x_stat, x_raw, x_err, x_url = fetch_eod_greeks_csv(
        base_url, symbol, exit_date, max_dte, strike_range
    )

    meta: dict[str, Any] = {
        "event_id": event_id,
        "symbol": symbol,
        "calendar_quarter": str(row["calendar_quarter"]),
        "timing": str(row["timing"]),
        "earnings_date": earnings_date.strftime("%Y-%m-%d"),
        "entry_date": entry_date.strftime("%Y-%m-%d"),
        "exit_date": exit_date.strftime("%Y-%m-%d"),
        "entry_status": e_stat,
        "exit_status": x_stat,
        "entry_rows": 0,
        "exit_rows": 0,
        "entry_expiration": None,
        "exit_expiration": None,
        "expiration_matched": False,
        "entry_url": e_url,
        "error": None,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "from_cache": False,
    }

    if e_stat == "error" or x_stat == "error":
        errs = []
        if e_stat == "error":
            errs.append(f"entry({entry_date:%Y-%m-%d}): {e_err}")
        if x_stat == "error":
            errs.append(f"exit({exit_date:%Y-%m-%d}): {x_err}")
        meta["status"] = "error"
        meta["error"] = " | ".join(errs)
        return meta

    parts: list[pd.DataFrame] = []
    e_exp: pd.Timestamp | None = None
    x_exp: pd.Timestamp | None = None
    try:
        if e_stat == "ok":
            e_filt, e_exp = filter_earnings_expiration(e_raw, earnings_date)
            if e_exp is not None and not e_filt.empty:
                e_filt["event_id"] = event_id
                e_filt["manifest_symbol"] = symbol
                e_filt["calendar_quarter"] = str(row["calendar_quarter"])
                e_filt["earnings_date"] = earnings_date
                e_filt["timing"] = str(row["timing"])
                e_filt["leg"] = "entry"
                e_filt["query_date"] = entry_date
                e_filt["earnings_expiration"] = e_exp
                parts.append(e_filt)
                meta["entry_rows"] = int(len(e_filt))
                meta["entry_expiration"] = e_exp.strftime("%Y-%m-%d")

        if x_stat == "ok":
            x_filt, x_exp = filter_earnings_expiration(
                x_raw, earnings_date, preferred_expiration=e_exp
            )
            if x_exp is not None and not x_filt.empty:
                x_filt["event_id"] = event_id
                x_filt["manifest_symbol"] = symbol
                x_filt["calendar_quarter"] = str(row["calendar_quarter"])
                x_filt["earnings_date"] = earnings_date
                x_filt["timing"] = str(row["timing"])
                x_filt["leg"] = "exit"
                x_filt["query_date"] = exit_date
                x_filt["earnings_expiration"] = x_exp
                parts.append(x_filt)
                meta["exit_rows"] = int(len(x_filt))
                meta["exit_expiration"] = x_exp.strftime("%Y-%m-%d")
    except Exception as exc:
        meta["status"] = "error"
        meta["error"] = f"Expiration filter error: {exc}"
        return meta

    meta["expiration_matched"] = e_exp is not None and x_exp is not None and e_exp == x_exp
    if parts:
        atomic_write_parquet(pd.concat(parts, ignore_index=True), parquet_path)
        meta["status"] = "ok"
    else:
        if parquet_path.exists():
            parquet_path.unlink(missing_ok=True)
        meta["status"] = "empty"

    atomic_write_json({k: v for k, v in meta.items() if k != "from_cache"}, meta_path)
    return meta


def run_ingestion(
    manifest: pd.DataFrame,
    cache_dir: Path,
    chains_path: Path,
    base_url: str,
    max_workers: int,
    max_dte: int,
    strike_range: int,
    overwrite: bool,
    retry_empty: bool,
    is_test: bool,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = manifest.to_dict(orient="records")
    results: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                ingest_single_event,
                row,
                cache_dir,
                base_url,
                max_dte,
                strike_range,
                overwrite,
                retry_empty,
            ): row["event_id"]
            for row in rows
        }
        try:
            for fut in tqdm(as_completed(futures), total=len(futures), desc="MegaCap VRP Ingest", unit="event"):
                results.append(fut.result())
        except KeyboardInterrupt:
            LOG.warning("Interrupted by user. Cached events are safe; re-run to resume.")
            executor.shutdown(wait=False, cancel_futures=True)
            raise

    n_ok = sum(1 for r in results if r["status"] == "ok")
    n_empty = sum(1 for r in results if r["status"] == "empty")
    n_err = sum(1 for r in results if r["status"] == "error")
    n_cached = sum(1 for r in results if r.get("from_cache"))
    n_match = sum(1 for r in results if r["status"] == "ok" and r["expiration_matched"])
    LOG.info(
        "Ingest complete: ok=%d (matched_exp=%d) | empty=%d | error=%d | from_cache=%d",
        n_ok,
        n_match,
        n_empty,
        n_err,
        n_cached,
    )
    if n_empty > 0:
        empties = [f"{r['symbol']}({r['earnings_date']})" for r in results if r["status"] == "empty"]
        LOG.info("Empty events (%d): %s", n_empty, ", ".join(empties[:20]))
    if n_err > 0:
        for r in [x for x in results if x["status"] == "error"][:5]:
            LOG.warning("Sample error [%s]: %s", r["event_id"], r["error"])

    # Combine cached parquet files for selected manifest
    frames: list[pd.DataFrame] = []
    for event_id in manifest["event_id"]:
        pq, mp = cache_paths(cache_dir, str(event_id))
        if pq.exists() and mp.exists():
            try:
                if json.loads(mp.read_text(encoding="utf-8")).get("status") == "ok":
                    frames.append(pd.read_parquet(pq))
            except Exception:
                continue

    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not combined.empty and not is_test:
        atomic_write_parquet(combined, chains_path)
        size_mb = chains_path.stat().st_size / (1024 * 1024)
        LOG.info(
            "Saved chains -> %s | rows=%d | events=%d | size=%.2f MB",
            chains_path,
            len(combined),
            int(combined["event_id"].nunique()),
            size_mb,
        )
    return results, combined


# ---------------------------------------------------------------------------
# Step 3: Pricing, Spread Execution & Pure VRP Analysis
# ---------------------------------------------------------------------------


def select_by_delta(
    df: pd.DataFrame,
    right: str,
    target_delta: float,
    min_strike_exclusive: float | None = None,
    max_strike_exclusive: float | None = None,
) -> pd.Series | None:
    cand = df.loc[
        (df["right_norm"] == right)
        & df["delta"].notna()
        & df["ask"].notna()
        & (df["ask"] > 0.0)
        & df["bid"].notna()
        & (df["bid"] >= 0.0)
        & (df["ask"] >= df["bid"])
    ].copy()
    if right == "CALL":
        cand = cand.loc[(cand["delta"] > 0.0) & (cand["delta"] < 1.0)]
    else:
        cand = cand.loc[(cand["delta"] < 0.0) & (cand["delta"] > -1.0)]

    if min_strike_exclusive is not None:
        cand = cand.loc[cand["strike_key"] > min_strike_exclusive]
    if max_strike_exclusive is not None:
        cand = cand.loc[cand["strike_key"] < max_strike_exclusive]
    if cand.empty:
        return None

    cand["_d_err"] = (cand["delta"] - target_delta).abs()
    cand["_sp_tmp"] = (cand["ask"] - cand["bid"]) / (0.5 * (cand["bid"] + cand["ask"]))
    return cand.sort_values(["_d_err", "_sp_tmp", "strike_key"]).iloc[0]


def select_atm_pair(entry_df: pd.DataFrame, underlying_entry: float) -> tuple[pd.Series, pd.Series] | None:
    valid = entry_df.loc[
        entry_df["bid"].notna()
        & entry_df["ask"].notna()
        & (entry_df["bid"] >= 0.0)
        & (entry_df["ask"] > 0.0)
        & (entry_df["ask"] >= entry_df["bid"])
    ]
    calls = valid.loc[valid["right_norm"] == "CALL"]
    puts = valid.loc[valid["right_norm"] == "PUT"]
    common = sorted(set(calls["strike_key"].dropna()).intersection(set(puts["strike_key"].dropna())))
    if not common:
        return None
    k_atm = min(common, key=lambda k: (abs(k - underlying_entry), abs(k)))
    return (
        calls.loc[calls["strike_key"] == k_atm].iloc[0],
        puts.loc[puts["strike_key"] == k_atm].iloc[0],
    )


def value_exit_leg(
    exit_lookup: dict[tuple[str, float, str], pd.Series],
    exp_key: str,
    strike_key: float,
    right: str,
    underlying_exit: float,
) -> tuple[float, float, float, str]:
    intrinsic = (
        max(0.0, underlying_exit - strike_key)
        if right == "CALL"
        else max(0.0, strike_key - underlying_exit)
    ) if (math.isfinite(underlying_exit) and math.isfinite(strike_key)) else float("nan")

    row = exit_lookup.get((exp_key, strike_key, right))
    if row is None:
        return intrinsic, intrinsic, intrinsic, "intrinsic_missing"

    bid = safe_float(row["bid"])
    ask = safe_float(row["ask"])
    if not (math.isfinite(bid) and math.isfinite(ask)) or bid < 0.0 or ask <= 0.0 or ask < bid:
        return intrinsic, intrinsic, intrinsic, "intrinsic_bad_quote"

    if bid == 0.0 and math.isfinite(intrinsic) and intrinsic > 0.05:
        adj_bid = intrinsic
        adj_ask = max(ask, intrinsic)
        return adj_bid, adj_ask, 0.5 * (adj_bid + adj_ask), "quote_itm_floor"

    return bid, ask, 0.5 * (bid + ask), "matched_quote"


def leg_fill_price(bid: float, ask: float, side: str, slip_frac: float) -> float:
    """side='buy' fills above mid; side='sell' fills below mid."""
    mid = 0.5 * (bid + ask)
    if side == "buy":
        return mid + slip_frac * (ask - mid)
    return mid - slip_frac * (mid - bid)


def evaluate_defined_risk_short(
    base_meta: dict[str, Any],
    strategy_key: str,
    short_legs: list[tuple[pd.Series, tuple[float, float, float, str]]],
    long_legs: list[tuple[pd.Series, tuple[float, float, float, str]]],
    max_width: float,
    put_width: float,
    call_width: float,
    comm_per_leg_side: float,
    risk_per_trade: float,
) -> dict[str, Any]:
    all_legs = [r for r, _ in short_legs] + [r for r, _ in long_legs]
    leg_spreads = [compute_spread_pct(float(r["bid"]), float(r["ask"])) for r in all_legs]
    quotes_ok = all(
        (float(r["bid"]) > 0.0 and float(r["ask"]) > 0.0 and float(r["ask"]) >= float(r["bid"]))
        for r in all_legs
    )
    max_leg_spread = max(leg_spreads) if leg_spreads else float("inf")
    mean_leg_spread = float(np.mean(leg_spreads)) if leg_spreads else float("inf")
    n_legs = len(all_legs)

    exit_sources = [x[3] for _, x in short_legs] + [x[3] for _, x in long_legs]
    any_missing_exit = any(s != "matched_quote" for s in exit_sources)

    out: dict[str, Any] = {
        **base_meta,
        "strategy": strategy_key,
        "n_legs": n_legs,
        "spread_width": max_width,
        "put_width": put_width,
        "call_width": call_width,
        "quotes_ok": quotes_ok and (max_width > 0.0),
        "max_leg_spread_pct": max_leg_spread,
        "mean_leg_spread_pct": mean_leg_spread,
        "any_exit_fallback": any_missing_exit,
    }

    for mode_key, _, slip_frac, charge_comm in EXEC_MODES:
        entry_short = sum(leg_fill_price(float(r["bid"]), float(r["ask"]), "sell", slip_frac) for r, _ in short_legs)
        entry_long = sum(leg_fill_price(float(r["bid"]), float(r["ask"]), "buy", slip_frac) for r, _ in long_legs)
        credit = entry_short - entry_long

        # Separate exit debit by put wing and call wing before clamping to wing widths
        put_deb = 0.0
        call_deb = 0.0
        for r, (xb, xa, _, _) in short_legs:
            px = leg_fill_price(xb, xa, "buy", slip_frac)
            if r["right_norm"] == "PUT":
                put_deb += px
            else:
                call_deb += px
        for r, (xb, xa, _, _) in long_legs:
            px = leg_fill_price(xb, xa, "sell", slip_frac)
            if r["right_norm"] == "PUT":
                put_deb -= px
            else:
                call_deb -= px

        if put_width > 0.0:
            put_deb = min(put_width, max(0.0, put_deb))
        if call_width > 0.0:
            call_deb = min(call_width, max(0.0, call_deb))
        exit_debit = min(max_width, max(0.0, put_deb + call_deb))

        max_risk = max_width - credit
        if math.isfinite(credit) and credit > 0.0 and math.isfinite(max_risk) and max_risk > 0.0 and math.isfinite(exit_debit):
            gross_ror = (credit - exit_debit) / max_risk
            # Round-trip commission per 1-lot spread / max risk per 1-lot spread
            comm_rt_dollars = n_legs * 2.0 * comm_per_leg_side
            comm_drag = (comm_rt_dollars / (max_risk * 100.0)) if charge_comm else 0.0
            net_ror = gross_ror - comm_drag
        else:
            gross_ror = float("nan")
            comm_drag = float("nan")
            net_ror = float("nan")

        out[f"credit_{mode_key}"] = credit
        out[f"exit_debit_{mode_key}"] = exit_debit
        out[f"max_risk_{mode_key}"] = max_risk
        out[f"comm_drag_pct_{mode_key}"] = comm_drag * 100.0 if math.isfinite(comm_drag) else float("nan")
        out[f"gross_ror_pct_{mode_key}"] = gross_ror * 100.0 if math.isfinite(gross_ror) else float("nan")
        out[f"ror_pct_{mode_key}"] = net_ror * 100.0 if math.isfinite(net_ror) else float("nan")
        out[f"pnl_1k_{mode_key}"] = risk_per_trade * net_ror if math.isfinite(net_ror) else float("nan")

    return out


def build_vrp_results(
    manifest: pd.DataFrame,
    chains: pd.DataFrame,
    comm_per_leg_side: float,
    risk_per_trade: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ch = chains.copy()
    ch["right_norm"] = normalize_right(ch["right"])
    ch["exp_key"] = parse_date_str(ch["expiration"])
    ch["strike_key"] = pd.to_numeric(ch["strike"], errors="coerce").round(4)
    for col in ("bid", "ask", "delta", "implied_vol", "underlying_price"):
        if col in ch.columns:
            ch[col] = pd.to_numeric(ch[col], errors="coerce")

    sort_cols = ["event_id", "leg", "exp_key", "strike_key", "right_norm"]
    if "timestamp" in ch.columns:
        ch = ch.sort_values(sort_cols + ["timestamp"])
    ch = ch.drop_duplicates(subset=sort_cols, keep="last").reset_index(drop=True)
    chains_by_event = {str(eid): grp for eid, grp in ch.groupby("event_id", sort=False)}

    straddle_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []

    c2c_norm_map = dict(zip(manifest["event_id"].astype(str), normalize_pct_series(manifest["c2c_pct"])))
    med_move_norm_map = dict(
        zip(manifest["event_id"].astype(str), normalize_pct_series(manifest["median_abs_move_8q"]))
    )

    for mrow in manifest.to_dict(orient="records"):
        event_id = str(mrow["event_id"])
        ev = chains_by_event.get(event_id)
        if ev is None or ev.empty:
            continue

        entry_df = ev.loc[ev["leg"] == "entry"]
        exit_df = ev.loc[ev["leg"] == "exit"]
        if entry_df.empty:
            continue

        u_e_vals = entry_df["underlying_price"].dropna()
        u_e_vals = u_e_vals.loc[u_e_vals > 0.0]
        u_entry = float(u_e_vals.median()) if not u_e_vals.empty else safe_float(mrow.get("close_pre"))
        if not (math.isfinite(u_entry) and u_entry > 0.0):
            continue

        u_x_vals = exit_df["underlying_price"].dropna() if not exit_df.empty else pd.Series(dtype=float)
        u_x_vals = u_x_vals.loc[u_x_vals > 0.0]
        u_exit = float(u_x_vals.median()) if not u_x_vals.empty else safe_float(mrow.get("close_post"))
        if not (math.isfinite(u_exit) and u_exit > 0.0):
            continue

        c2c_pct = ((u_exit / u_entry) - 1.0) * 100.0
        if not math.isfinite(c2c_pct):
            c2c_pct = safe_float(c2c_norm_map.get(event_id))

        entry_date = pd.Timestamp(mrow["entry_date"]).normalize()
        exit_date = pd.Timestamp(mrow["exit_date"]).normalize()
        earnings_exp = pd.Timestamp(entry_df["earnings_expiration"].iloc[0]).normalize()
        dte_entry = int((earnings_exp - entry_date).days)
        med_move_pct = safe_float(med_move_norm_map.get(event_id))

        exit_lookup: dict[tuple[str, float, str], pd.Series] = {}
        if not exit_df.empty:
            for _, xrow in exit_df.iterrows():
                exit_lookup[(str(xrow["exp_key"]), float(xrow["strike_key"]), str(xrow["right_norm"]))] = xrow

        # Pure ATM Straddle Reference
        atm_pair = select_atm_pair(entry_df, u_entry)
        implied_move_pct = float("nan")
        im_ratio = float("nan")
        atm_iv_pct = float("nan")
        if atm_pair is not None:
            atm_c, atm_p = atm_pair
            c_mid = 0.5 * (float(atm_c["bid"]) + float(atm_c["ask"]))
            p_mid = 0.5 * (float(atm_p["bid"]) + float(atm_p["ask"]))
            strad_mid = c_mid + p_mid
            implied_move_pct = (strad_mid / u_entry) * 100.0
            im_ratio = (implied_move_pct / med_move_pct) if (math.isfinite(med_move_pct) and med_move_pct > 0.0) else float("nan")
            atm_iv_pct = float(np.nanmean([safe_float(atm_c["implied_vol"]), safe_float(atm_p["implied_vol"])])) * 100.0

            xc = value_exit_leg(exit_lookup, str(atm_c["exp_key"]), float(atm_c["strike_key"]), "CALL", u_exit)
            xp = value_exit_leg(exit_lookup, str(atm_p["exp_key"]), float(atm_p["strike_key"]), "PUT", u_exit)
            strad_max_sp = max(
                compute_spread_pct(float(atm_c["bid"]), float(atm_c["ask"])),
                compute_spread_pct(float(atm_p["bid"]), float(atm_p["ask"])),
            )
            strad_quotes_ok = float(atm_c["bid"]) > 0.0 and float(atm_p["bid"]) > 0.0

            s_rec: dict[str, Any] = {
                "event_id": event_id,
                "symbol": str(mrow["symbol"]),
                "calendar_quarter": str(mrow["calendar_quarter"]),
                "earnings_date": pd.Timestamp(mrow["earnings_date"]).normalize(),
                "dte_entry": dte_entry,
                "atm_strike": float(atm_c["strike_key"]),
                "underlying_entry": u_entry,
                "underlying_exit": u_exit,
                "c2c_pct": c2c_pct,
                "abs_c2c_pct": abs(c2c_pct),
                "implied_move_pct": implied_move_pct,
                "vrp_pts": implied_move_pct - abs(c2c_pct),
                "inside_implied": bool(abs(c2c_pct) < implied_move_pct),
                "im_to_median_ratio": im_ratio,
                "atm_iv_pct": atm_iv_pct,
                "max_leg_spread_pct": strad_max_sp,
                "quotes_ok": strad_quotes_ok,
            }
            for mode_key, _, slip_frac, charge_comm in EXEC_MODES:
                cred = leg_fill_price(float(atm_c["bid"]), float(atm_c["ask"]), "sell", slip_frac) + leg_fill_price(
                    float(atm_p["bid"]), float(atm_p["ask"]), "sell", slip_frac
                )
                deb = leg_fill_price(xc[0], xc[1], "buy", slip_frac) + leg_fill_price(xp[0], xp[1], "buy", slip_frac)
                comm_ps = (4.0 * comm_per_leg_side / 100.0) if charge_comm else 0.0
                pnl_ps = (cred - deb) - comm_ps
                s_rec[f"pct_of_credit_{mode_key}"] = (pnl_ps / cred) * 100.0 if cred > 0.0 else float("nan")
                s_rec[f"pct_of_spot_{mode_key}"] = (pnl_ps / u_entry) * 100.0
            straddle_rows.append(s_rec)

        base_meta: dict[str, Any] = {
            "event_id": event_id,
            "symbol": str(mrow["symbol"]),
            "calendar_quarter": str(mrow["calendar_quarter"]),
            "adv_rank": int(mrow["adv_rank"]),
            "adv_20d_dollar": safe_float(mrow["adv_20d_dollar"]),
            "earnings_date": pd.Timestamp(mrow["earnings_date"]).normalize(),
            "timing": str(mrow["timing"]),
            "entry_date": entry_date,
            "exit_date": exit_date,
            "earnings_expiration": earnings_exp,
            "dte_entry": dte_entry,
            "underlying_entry": u_entry,
            "underlying_exit": u_exit,
            "c2c_pct": c2c_pct,
            "abs_c2c_pct": abs(c2c_pct),
            "implied_move_pct": implied_move_pct,
            "median_abs_move_8q_pct": med_move_pct,
            "im_to_median_ratio": im_ratio,
            "atm_iv_pct": atm_iv_pct,
        }

        sp_25 = select_by_delta(entry_df, "PUT", -0.25)
        lp_10 = (
            select_by_delta(entry_df, "PUT", -0.10, max_strike_exclusive=float(sp_25["strike_key"]))
            if sp_25 is not None
            else None
        )
        sc_25 = select_by_delta(entry_df, "CALL", 0.25)
        lc_10 = (
            select_by_delta(entry_df, "CALL", 0.10, min_strike_exclusive=float(sc_25["strike_key"]))
            if sc_25 is not None
            else None
        )

        # 1. Bull Put Spread 25/10d
        if sp_25 is not None and lp_10 is not None:
            pw = float(sp_25["strike_key"]) - float(lp_10["strike_key"])
            x_sp = value_exit_leg(exit_lookup, str(sp_25["exp_key"]), float(sp_25["strike_key"]), "PUT", u_exit)
            x_lp = value_exit_leg(exit_lookup, str(lp_10["exp_key"]), float(lp_10["strike_key"]), "PUT", u_exit)
            trade_rows.append(
                evaluate_defined_risk_short(
                    base_meta, "BPS_25_10", [(sp_25, x_sp)], [(lp_10, x_lp)], pw, pw, 0.0, comm_per_leg_side, risk_per_trade
                )
            )

        # 2. Iron Condor 25/10d (strictly non-overlapping short strikes)
        if (
            sp_25 is not None
            and lp_10 is not None
            and sc_25 is not None
            and lc_10 is not None
            and float(sp_25["strike_key"]) < float(sc_25["strike_key"])
        ):
            pw = float(sp_25["strike_key"]) - float(lp_10["strike_key"])
            cw = float(lc_10["strike_key"]) - float(sc_25["strike_key"])
            x_sp = value_exit_leg(exit_lookup, str(sp_25["exp_key"]), float(sp_25["strike_key"]), "PUT", u_exit)
            x_lp = value_exit_leg(exit_lookup, str(lp_10["exp_key"]), float(lp_10["strike_key"]), "PUT", u_exit)
            x_sc = value_exit_leg(exit_lookup, str(sc_25["exp_key"]), float(sc_25["strike_key"]), "CALL", u_exit)
            x_lc = value_exit_leg(exit_lookup, str(lc_10["exp_key"]), float(lc_10["strike_key"]), "CALL", u_exit)
            trade_rows.append(
                evaluate_defined_risk_short(
                    base_meta,
                    "IC_25_10",
                    [(sp_25, x_sp), (sc_25, x_sc)],
                    [(lp_10, x_lp), (lc_10, x_lc)],
                    max(pw, cw),
                    pw,
                    cw,
                    comm_per_leg_side,
                    risk_per_trade,
                )
            )

        # 3. Iron Butterfly ATM / 15d Wings
        if atm_pair is not None:
            atm_c, atm_p = atm_pair
            k_atm = float(atm_c["strike_key"])
            lp_15 = select_by_delta(entry_df, "PUT", -0.15, max_strike_exclusive=k_atm)
            lc_15 = select_by_delta(entry_df, "CALL", 0.15, min_strike_exclusive=k_atm)
            if lp_15 is not None and lc_15 is not None:
                pw = k_atm - float(lp_15["strike_key"])
                cw = float(lc_15["strike_key"]) - k_atm
                x_ap = value_exit_leg(exit_lookup, str(atm_p["exp_key"]), k_atm, "PUT", u_exit)
                x_ac = value_exit_leg(exit_lookup, str(atm_c["exp_key"]), k_atm, "CALL", u_exit)
                x_lp = value_exit_leg(exit_lookup, str(lp_15["exp_key"]), float(lp_15["strike_key"]), "PUT", u_exit)
                x_lc = value_exit_leg(exit_lookup, str(lc_15["exp_key"]), float(lc_15["strike_key"]), "CALL", u_exit)
                trade_rows.append(
                    evaluate_defined_risk_short(
                        base_meta,
                        "IBF_ATM_15",
                        [(atm_p, x_ap), (atm_c, x_ac)],
                        [(lp_15, x_lp), (lc_15, x_lc)],
                        max(pw, cw),
                        pw,
                        cw,
                        comm_per_leg_side,
                        risk_per_trade,
                    )
                )

    return pd.DataFrame(straddle_rows), pd.DataFrame(trade_rows)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def summarize_strategy(df: pd.DataFrame, mode_key: str, risk_per_trade: float) -> dict[str, float]:
    col = f"ror_pct_{mode_key}"
    pnl_col = f"pnl_1k_{mode_key}"
    comm_col = f"comm_drag_pct_{mode_key}"
    valid = df.loc[df[col].notna()].sort_values(["exit_date", "symbol"])
    n = len(valid)
    if n == 0:
        return {k: float("nan") for k in ("n", "win", "blowup", "mean", "med", "tot_pnl", "pf", "max_dd", "t_trade", "p_trade", "t_qtr", "p_qtr", "q_win_pct", "comm_med")}
    r = valid[col].to_numpy(dtype=float)
    p = valid[pnl_col].to_numpy(dtype=float)
    gross_win = float(p[p > 0].sum())
    gross_loss = float(-p[p < 0].sum())
    pf = (gross_win / gross_loss) if gross_loss > 0 else float("inf")

    # Daily equity curve Max Drawdown
    daily = valid.groupby("exit_date", as_index=False)[pnl_col].sum().sort_values("exit_date")
    cum = np.concatenate([[0.0], daily[pnl_col].cumsum().to_numpy(dtype=float)])
    peak = np.maximum.accumulate(cum)
    max_dd = float(np.min(cum - peak))

    t_tr, p_tr = one_sample_t_stat(r)
    q_means = valid.groupby("calendar_quarter")[col].mean()
    t_q, p_q = one_sample_t_stat(q_means)
    q_win_pct = float((q_means > 0.0).mean() * 100.0) if len(q_means) > 0 else float("nan")
    comm_med = float(valid[comm_col].median()) if comm_col in valid.columns else 0.0

    return {
        "n": n,
        "win": float((r > 0.0).mean() * 100.0),
        "blowup": float((r <= -50.0).mean() * 100.0),
        "mean": float(np.mean(r)),
        "med": float(np.median(r)),
        "tot_pnl": float(np.sum(p)),
        "pf": pf,
        "max_dd": max_dd,
        "t_trade": t_tr,
        "p_trade": p_tr,
        "t_qtr": t_q,
        "p_qtr": p_q,
        "q_win_pct": q_win_pct,
        "comm_med": comm_med,
    }


def print_full_report(
    straddle_df: pd.DataFrame,
    results_df: pd.DataFrame,
    spread_cap: float,
    comm_per_leg_side: float,
    risk_per_trade: float,
) -> None:
    print("\n" + "=" * 116)
    print("SECTION 1: PURE MEGA-CAP EARNINGS VRP (SHORT ATM STRADDLE REFERENCE — BEFORE WING DRAG)")
    print("=" * 116)
    st_valid = straddle_df.loc[straddle_df["quotes_ok"] & (straddle_df["max_leg_spread_pct"] <= max(spread_cap, 0.15))]
    if not st_valid.empty:
        t_vrp, p_vrp = one_sample_t_stat(st_valid["vrp_pts"])
        print(
            f"Events (ATM leg spread <= {int(max(spread_cap, 0.15)*100)}%): N={len(st_valid)} | "
            f"Implied Move Med/Mean = {st_valid['implied_move_pct'].median():.2f}% / {st_valid['implied_move_pct'].mean():.2f}% | "
            f"Realized |C2C| Med/Mean = {st_valid['abs_c2c_pct'].median():.2f}% / {st_valid['abs_c2c_pct'].mean():.2f}%"
        )
        print(
            f"Raw VRP (Implied - |Realized|): Mean = {st_valid['vrp_pts'].mean():+.2f} pts (t={t_vrp:+.2f}, p={p_vrp:.4f}) | "
            f"% Staying Inside Implied Move = {st_valid['inside_implied'].mean()*100:.1f}%\n"
        )
        sh = f"{'Execution Mode':<40} {'N':>5} {'Win%':>7} {'Mean%Cred':>10} {'Med%Cred':>9} {'Mean%Spot':>10} {'t-stat':>7}"
        print(sh)
        print("-" * len(sh))
        for mk, ml, _, _ in EXEC_MODES:
            c_col = f"pct_of_credit_{mk}"
            s_col = f"pct_of_spot_{mk}"
            vals = st_valid[c_col].dropna()
            tv, _ = one_sample_t_stat(vals)
            print(
                f"{ml:<40} {len(vals):>5d} {fmt_num(float((vals > 0).mean()*100), '.1f', '%'):>7} "
                f"{fmt_num(float(vals.mean()), '+.2f', '%'):>10} {fmt_num(float(vals.median()), '+.2f', '%'):>9} "
                f"{fmt_num(float(st_valid[s_col].mean()), '+.2f', '%'):>10} {fmt_num(tv, '+.2f'):>7}"
            )
    else:
        print("  No valid ATM straddle events found.")

    # Section 2: Defined-Risk Bake-Off at primary spread_cap
    print("\n" + "=" * 116)
    print(
        f"SECTION 2: DEFINED-RISK STRUCTURES (MAX LEG SPREAD <= {spread_cap*100:.0f}% | "
        f"COMM=${comm_per_leg_side:.2f}/leg/side | ${risk_per_trade:,.0f} MAX RISK/TRADE)"
    )
    print("=" * 116)
    primary = results_df.loc[results_df["quotes_ok"] & (results_df["max_leg_spread_pct"] <= spread_cap)]
    for mk, ml, _, _ in EXEC_MODES:
        print(f"\n--- {ml} ---")
        hh = (
            f"{'Strategy':<24} {'N':>5} {'Win%':>7} {'<=-50%':>7} {'MeanRoR':>8} {'MedRoR':>8} "
            f"{'TotPnL($)':>11} {'MaxDD($)':>10} {'PF':>6} {'t_trd':>6} {'t_qtr':>6} {'Q+ %':>6} {'Fee%':>6}"
        )
        print(hh)
        print("-" * len(hh))
        for sk, sl, _ in STRATEGIES:
            sub = primary.loc[primary["strategy"] == sk]
            s = summarize_strategy(sub, mk, risk_per_trade)
            print(
                f"{sl:<24} {int(s['n']) if math.isfinite(s['n']) else 0:>5d} "
                f"{fmt_num(s['win'], '.1f', '%'):>7} {fmt_num(s['blowup'], '.1f', '%'):>7} "
                f"{fmt_num(s['mean'], '+.2f', '%'):>8} {fmt_num(s['med'], '+.1f', '%'):>8} "
                f"{fmt_money(s['tot_pnl']):>11} {fmt_money(s['max_dd']):>10} "
                f"{fmt_num(s['pf'], '.2f'):>6} {fmt_num(s['t_trade'], '+.2f'):>6} "
                f"{fmt_num(s['t_qtr'], '+.2f'):>6} {fmt_num(s['q_win_pct'], '.0f', '%'):>6} "
                f"{fmt_num(s['comm_med'], '.2f', '%'):>6}"
            )

    # Section 3: Spread-Cap Sensitivity (REALISTIC_35)
    print("\n" + "=" * 116)
    print("SECTION 3: BID-ASK SPREAD SENSITIVITY (REALISTIC_35 NET OF COMMISSIONS)")
    print("=" * 116)
    sp_h = f"{'Strategy':<24} {'MaxLegSprd':>11} {'N':>5} {'Win%':>7} {'MeanRoR':>9} {'TotPnL($)':>11} {'PF':>6} {'t_trd':>6} {'t_qtr':>6}"
    print(sp_h)
    print("-" * len(sp_h))
    for sk, sl, _ in STRATEGIES:
        for cap in (0.05, 0.10, 0.15, 0.25):
            sub = results_df.loc[
                (results_df["strategy"] == sk)
                & results_df["quotes_ok"]
                & (results_df["max_leg_spread_pct"] <= cap)
            ]
            s = summarize_strategy(sub, "realistic_35", risk_per_trade)
            print(
                f"{sl if cap == 0.05 else '':<24} {f'<= {int(cap*100)}%':>11} "
                f"{int(s['n']) if math.isfinite(s['n']) else 0:>5d} "
                f"{fmt_num(s['win'], '.1f', '%'):>7} {fmt_num(s['mean'], '+.2f', '%'):>9} "
                f"{fmt_money(s['tot_pnl']):>11} {fmt_num(s['pf'], '.2f'):>6} "
                f"{fmt_num(s['t_trade'], '+.2f'):>6} {fmt_num(s['t_qtr'], '+.2f'):>6}"
            )
        print("-" * len(sp_h))

    # Section 4: Ex-Ante Regime Splits (DTE & Implied Move Richness) — REALISTIC_35 at spread_cap
    print("\n" + "=" * 116)
    print(f"SECTION 4: EX-ANTE FILTERS (SPREAD <= {spread_cap*100:.0f}% | REALISTIC_35 NET)")
    print("=" * 116)
    fh = f"{'Strategy':<24} {'Slice':<24} {'N':>5} {'Win%':>7} {'MeanRoR':>9} {'TotPnL($)':>11} {'t_trd':>6} {'t_qtr':>6}"
    print(fh)
    print("-" * len(fh))
    slices = [
        ("Weekly (DTE <= 7)", primary["dte_entry"] <= 7),
        ("Monthly (DTE >= 8)", primary["dte_entry"] >= 8),
        ("Rich IM/Med (>= 1.5x)", primary["im_to_median_ratio"] >= 1.5),
        ("Normal IM/Med (< 1.5x)", primary["im_to_median_ratio"] < 1.5),
    ]
    for sk, sl, _ in STRATEGIES:
        sdf = primary.loc[primary["strategy"] == sk]
        for idx, (flbl, fmask) in enumerate(slices):
            sub = sdf.loc[fmask.reindex(sdf.index, fill_value=False)]
            s = summarize_strategy(sub, "realistic_35", risk_per_trade)
            print(
                f"{sl if idx == 0 else '':<24} {flbl:<24} "
                f"{int(s['n']) if math.isfinite(s['n']) else 0:>5d} "
                f"{fmt_num(s['win'], '.1f', '%'):>7} {fmt_num(s['mean'], '+.2f', '%'):>9} "
                f"{fmt_money(s['tot_pnl']):>11} {fmt_num(s['t_trade'], '+.2f'):>6} {fmt_num(s['t_qtr'], '+.2f'):>6}"
            )
        print("-" * len(fh))

    # Section 5: Quarter-by-Quarter Breakdown (REALISTIC_35)
    print("\n" + "=" * 116)
    print(f"SECTION 5: QUARTER-BY-QUARTER STABILITY (SPREAD <= {spread_cap*100:.0f}% | REALISTIC_35 NET)")
    print("=" * 116)
    qh = (
        f"{'Quarter':<8} {'BPS_N':>5} {'BPS_Mean':>9} {'BPS_PnL':>9}  |  "
        f"{'IC_N':>5} {'IC_Mean':>9} {'IC_PnL':>9}  |  "
        f"{'IBF_N':>5} {'IBF_Mean':>9} {'IBF_PnL':>9}"
    )
    print(qh)
    print("-" * len(qh))
    for q in sorted(primary["calendar_quarter"].dropna().unique().tolist()):
        qdf = primary.loc[primary["calendar_quarter"] == q]
        s_bps = summarize_strategy(qdf.loc[qdf["strategy"] == "BPS_25_10"], "realistic_35", risk_per_trade)
        s_ic = summarize_strategy(qdf.loc[qdf["strategy"] == "IC_25_10"], "realistic_35", risk_per_trade)
        s_ibf = summarize_strategy(qdf.loc[qdf["strategy"] == "IBF_ATM_15"], "realistic_35", risk_per_trade)
        print(
            f"{q:<8} "
            f"{int(s_bps['n']) if math.isfinite(s_bps['n']) else 0:>5d} {fmt_num(s_bps['mean'], '+.1f', '%'):>9} {fmt_money(s_bps['tot_pnl']):>9}  |  "
            f"{int(s_ic['n']) if math.isfinite(s_ic['n']) else 0:>5d} {fmt_num(s_ic['mean'], '+.1f', '%'):>9} {fmt_money(s_ic['tot_pnl']):>9}  |  "
            f"{int(s_ibf['n']) if math.isfinite(s_ibf['n']) else 0:>5d} {fmt_num(s_ibf['mean'], '+.1f', '%'):>9} {fmt_money(s_ibf['tot_pnl']):>9}"
        )

    # Section 6: Go / No-Go Scorecard
    print("\n" + "=" * 116)
    print("GO / NO-GO VERDICT (CRITERIA: N>=150, REALISTIC_35>0, LIMIT_20>0, t_qtr>=1.8, Q+>=65%)")
    print("=" * 116)
    for sk, sl, _ in STRATEGIES:
        sub = primary.loc[primary["strategy"] == sk]
        sr = summarize_strategy(sub, "realistic_35", risk_per_trade)
        sl20 = summarize_strategy(sub, "limit_20", risk_per_trade)
        sw = summarize_strategy(sub, "worst_case", risk_per_trade)
        if not math.isfinite(sr["n"]) or sr["n"] < 30:
            verdict = "INSUFFICIENT SAMPLE"
        elif sr["n"] >= 150 and sr["mean"] > 0.0 and sl20["mean"] > 0.0 and sr["t_qtr"] >= 1.8 and sr["q_win_pct"] >= 65.0:
            verdict = "GO (PAPER-TRADE CANDIDATE)"
        elif sr["mean"] > 0.0 and sl20["mean"] > 1.0:
            verdict = "BORDERLINE (LIMIT-ORDER ONLY)"
        else:
            verdict = "NO-GO (SKIP EARNINGS OPTIONS)"
        print(
            f"  {sl:<24}: {verdict:<30} | N={int(sr['n']) if math.isfinite(sr['n']) else 0:>3d} | "
            f"Lim20={fmt_num(sl20['mean'], '+.2f', '%')} | Real35={fmt_num(sr['mean'], '+.2f', '%')} | "
            f"Worst={fmt_num(sw['mean'], '+.2f', '%')} | t_qtr={fmt_num(sr['t_qtr'], '+.2f')} | Q+={fmt_num(sr['q_win_pct'], '.0f', '%')}"
        )
    print("=" * 116 + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mega-Cap Earnings VRP Backtest (ThetaData v3).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", action="store_true", help="Ingest & verify 5 latest mega-cap events.")
    mode.add_argument("--ingest", action="store_true", help="Build manifest and ingest full mega-cap chains.")
    mode.add_argument("--analyze", action="store_true", help="Run analysis on already-saved megacap_chains.parquet.")
    mode.add_argument("--all", action="store_true", help="Run full ingest + full VRP backtest report.")

    parser.add_argument("--events-path", type=Path, default=Path("data/events.parquet"))
    parser.add_argument("--manifest-path", type=Path, default=Path("data/megacap_manifest.parquet"))
    parser.add_argument("--chains-path", type=Path, default=Path("data/megacap_chains.parquet"))
    parser.add_argument("--results-path", type=Path, default=Path("data/megacap_results.parquet"))
    parser.add_argument("--straddle-path", type=Path, default=Path("data/megacap_straddles.parquet"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/options_megacap"))

    parser.add_argument("--start-quarter", type=str, default="2023Q1")
    parser.add_argument("--end-quarter", type=str, default="2026Q4")
    parser.add_argument("--top-n", type=int, default=50, help="Top-N stocks by pre-earnings ADV per quarter.")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:25503")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--max-dte", type=int, default=45)
    parser.add_argument("--strike-range", type=int, default=20)
    parser.add_argument("--spread-cap", type=float, default=0.10, help="Primary max leg (ask-bid)/mid filter (default: 0.10).")
    parser.add_argument("--commission", type=float, default=0.65, help="Commission per contract per leg per side ($).")
    parser.add_argument("--risk-per-trade", type=float, default=1000.0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--retry-empty", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging(verbose=args.verbose)

    if args.analyze:
        if not args.manifest_path.exists() or not args.chains_path.exists():
            LOG.error("Missing %s or %s. Run --all or --ingest first.", args.manifest_path, args.chains_path)
            return 1
        manifest = pd.read_parquet(args.manifest_path)
        chains = pd.read_parquet(args.chains_path)
    else:
        manifest = build_megacap_manifest(
            events_path=args.events_path,
            start_quarter=args.start_quarter,
            end_quarter=args.end_quarter,
            top_n_per_quarter=args.top_n,
        )
        atomic_write_parquet(manifest, args.manifest_path)
        LOG.info("Saved manifest -> %s (%d rows)", args.manifest_path, len(manifest))

        if args.test:
            latest_q = manifest["calendar_quarter"].max()
            target_manifest = manifest.loc[manifest["calendar_quarter"] == latest_q].head(5).copy()
            LOG.info("Running --test on 5 mega-cap events from %s", latest_q)
        else:
            target_manifest = manifest

        _, chains = run_ingestion(
            manifest=target_manifest,
            cache_dir=args.cache_dir,
            chains_path=args.chains_path,
            base_url=args.base_url,
            max_workers=args.max_workers,
            max_dte=args.max_dte,
            strike_range=args.strike_range,
            overwrite=args.overwrite,
            retry_empty=args.retry_empty,
            is_test=args.test,
        )
        manifest = target_manifest

        if args.ingest:
            return 0 if not chains.empty else 1

    if chains.empty:
        LOG.error("No option rows available to analyze.")
        return 1

    straddle_df, results_df = build_vrp_results(
        manifest=manifest,
        chains=chains,
        comm_per_leg_side=args.commission,
        risk_per_trade=args.risk_per_trade,
    )

    if args.test:
        print("\n=== --TEST SANITY CHECK (5 MEGA-CAP EVENTS) ===")
        if not straddle_df.empty:
            cols = ["symbol", "earnings_date", "dte_entry", "implied_move_pct", "abs_c2c_pct", "vrp_pts", "max_leg_spread_pct"]
            print(straddle_df[cols].to_string(index=False))
        print(f"\nBuilt {len(results_df)} defined-risk trades across {results_df['event_id'].nunique() if not results_df.empty else 0} events.")
        if not results_df.empty:
            print(results_df[["symbol", "strategy", "max_leg_spread_pct", "credit_realistic_35", "ror_pct_realistic_35"]].head(12).to_string(index=False))
        return 0

    if not straddle_df.empty:
        atomic_write_parquet(straddle_df, args.straddle_path)
    if not results_df.empty:
        atomic_write_parquet(results_df, args.results_path)
        LOG.info("Saved trade ledger -> %s (%d rows)", args.results_path, len(results_df))

    print_full_report(
        straddle_df=straddle_df,
        results_df=results_df,
        spread_cap=args.spread_cap,
        comm_per_leg_side=args.commission,
        risk_per_trade=args.risk_per_trade,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
