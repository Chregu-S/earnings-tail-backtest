#!/usr/bin/env python3
"""Phase 2 (Step 1): Build target earnings manifest and ingest EOD option chains/Greeks
from a local ThetaData Terminal v3 server.

Usage:
    python src/options_ingest.py --test
    python src/options_ingest.py --full
"""

from __future__ import annotations

import argparse
import io
import json
import logging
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

TARGET_QUARTERS: tuple[str, ...] = (
    "2025Q1",
    "2025Q2",
    "2025Q3",
    "2025Q4",
    "2026Q1",
    "2026Q2",
    "2026Q3",
)
TOP_K_PER_QUARTER = 50
CONTROL_K_PER_QUARTER = 50
MIN_ADV_20D_DOLLAR = 25_000_000.0
MIN_PRIOR_QUARTERS = 4

THETADATA_GREEKS_EOD_PATH = "/v3/option/history/greeks/eod"
VERIFY_COLUMNS: tuple[str, ...] = (
    "bid",
    "ask",
    "delta",
    "implied_vol",
    "underlying_price",
)

# Status codes that typically indicate no historical data (do not retry).
# 472 is commonly returned by ThetaData when no data exists for the query.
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

_THREAD_LOCAL = threading.local()
LOG = logging.getLogger("options_ingest")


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


def resolve_column(
    df: pd.DataFrame, candidates: list[str], logical_name: str, required: bool = True
) -> str | None:
    """Find the first matching column name (case-insensitive fallback)."""
    for col in candidates:
        if col in df.columns:
            return col
    lower_map = {str(c).lower(): c for c in df.columns}
    for col in candidates:
        if col.lower() in lower_map:
            return lower_map[col.lower()]
    if required:
        raise KeyError(
            f"Could not find column for '{logical_name}'. "
            f"Tried {candidates}. Available columns: {list(df.columns)}"
        )
    return None


def parse_date_series(series: pd.Series) -> pd.Series:
    """Parse date-like Series (datetime, int YYYYMMDD, string YYYYMMDD/ISO) to tz-naive datetime64[ns]."""
    if pd.api.types.is_datetime64_any_dtype(series):
        dt = pd.to_datetime(series, errors="coerce")
        if dt.dt.tz is not None:
            dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
        return dt.dt.normalize().astype("datetime64[ns]")

    s = series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")

    compact_mask = s.str.fullmatch(r"\d{8}").fillna(False).to_numpy(dtype=bool)
    if compact_mask.any():
        out.iloc[compact_mask] = pd.to_datetime(
            s.iloc[compact_mask], format="%Y%m%d", errors="coerce"
        ).astype("datetime64[ns]")

    other_mask = (
        (~compact_mask)
        & s.notna().to_numpy(dtype=bool)
        & (s != "").fillna(False).to_numpy(dtype=bool)
    )
    if other_mask.any():
        parsed = pd.to_datetime(s.iloc[other_mask], errors="coerce")
        if pd.api.types.is_datetime64_any_dtype(parsed) and parsed.dt.tz is not None:
            parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
        out.iloc[other_mask] = pd.to_datetime(parsed, errors="coerce").dt.normalize().astype(
            "datetime64[ns]"
        )
    return out


def sanitize_filename_token(token: str) -> str:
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


# ---------------------------------------------------------------------------
# NYSE Trading Calendar & Entry/Exit Alignment
# ---------------------------------------------------------------------------


class _NYSEFallbackCalendar(AbstractHolidayCalendar):
    """Fallback NYSE holiday calendar used only if pandas_market_calendars is unavailable."""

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
    """Return sorted, tz-naive NYSE trading sessions covering [start_date, end_date]."""
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")

    try:
        import pandas_market_calendars as mcal  # type: ignore[import-untyped]

        nyse = mcal.get_calendar("NYSE")
        schedule = nyse.schedule(start_date=start_str, end_date=end_str)
        sessions = pd.DatetimeIndex(schedule.index).tz_localize(None).normalize()
        LOG.info("Using pandas_market_calendars (NYSE): %d sessions [%s .. %s]", len(sessions), start_str, end_str)
        return sessions.sort_values()
    except ImportError:
        LOG.warning(
            "pandas_market_calendars is not installed; falling back to built-in NYSE holiday calendar. "
            "Install pandas_market_calendars for full unscheduled-closure coverage."
        )
        bday = CustomBusinessDay(calendar=_NYSEFallbackCalendar())
        sessions = pd.date_range(start=start_date, end=end_date, freq=bday).normalize()
        return sessions.sort_values()


def assign_trade_dates(df: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Compute entry_date and exit_date using NYSE trading days and BMO/AMC alignment.

    Trading day t:
        - BMO -> entry_date = t - 1 trading day, exit_date = t
        - AMC -> entry_date = t,                 exit_date = t + 1 trading day
    Non-trading day t (weekend/holiday):
        - entry_date = last trading day before t, exit_date = first trading day after t
    """
    session_vals = sessions.values.astype("datetime64[D]")
    event_vals = df["earnings_date"].values.astype("datetime64[D]")
    idx = np.searchsorted(session_vals, event_vals, side="left")

    safe_idx = np.minimum(idx, len(session_vals) - 1)
    is_trading_day = (idx < len(session_vals)) & (session_vals[safe_idx] == event_vals)
    is_amc = df["timing"].to_numpy() == "AMC"

    entry_idx = np.where(is_trading_day & is_amc, idx, idx - 1)
    exit_idx = np.where(is_trading_day & is_amc, idx + 1, idx)

    if (entry_idx < 0).any() or (exit_idx >= len(session_vals)).any():
        raise ValueError(
            "NYSE session buffer does not cover all entry/exit dates. "
            "Check earnings_date values for outliers."
        )

    out = df.copy()
    out["entry_date"] = pd.to_datetime(session_vals[entry_idx]).astype("datetime64[ns]")
    out["exit_date"] = pd.to_datetime(session_vals[exit_idx]).astype("datetime64[ns]")
    out["earnings_on_trading_day"] = is_trading_day
    return out


# ---------------------------------------------------------------------------
# Manifest Construction
# ---------------------------------------------------------------------------


def normalize_quarter(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.upper()
        .str.replace("-Q", "Q", regex=False)
        .str.replace(" ", "", regex=False)
    )


def normalize_timing(series: pd.Series) -> pd.Series:
    raw = series.astype("string").str.strip().str.upper()
    return raw.map(TIMING_MAP)


def detect_drawdown_ascending(series: pd.Series, mode: str) -> bool:
    """Return True if larger raw drawdown_6m values indicate a deeper drawdown."""
    if mode == "negative":
        return False
    if mode == "positive":
        return True

    clean = series.dropna()
    if clean.empty:
        raise ValueError("drawdown_6m is completely empty after filtering.")
    neg_frac = float((clean < 0).mean())
    min_val, med_val, max_val = float(clean.min()), float(clean.median()), float(clean.max())

    if neg_frac >= 0.5 or max_val <= 1e-6:
        LOG.info(
            "drawdown_6m sign auto-detected as NEGATIVE (deeper=lower): "
            "min=%.4f, median=%.4f, max=%.4f -> ranking ascending=False",
            min_val,
            med_val,
            max_val,
        )
        return False
    if min_val >= -1e-6:
        LOG.info(
            "drawdown_6m sign auto-detected as POSITIVE magnitude (deeper=higher): "
            "min=%.4f, median=%.4f, max=%.4f -> ranking ascending=True",
            min_val,
            med_val,
            max_val,
        )
        return True

    LOG.warning(
        "drawdown_6m has mixed signs (min=%.4f, median=%.4f, max=%.4f, neg_frac=%.1f%%). "
        "Defaulting to standard NEGATIVE convention (ascending=False). Override with --dd-sign if needed.",
        min_val,
        med_val,
        max_val,
        100.0 * neg_frac,
    )
    return False


def build_manifest(
    events_path: Path,
    dd_sign_mode: str = "auto",
    random_state: int = 42,
) -> pd.DataFrame:
    if not events_path.exists():
        raise FileNotFoundError(f"Phase 1 events file not found: {events_path}")

    LOG.info("Loading Phase 1 events from %s", events_path)
    df = pd.read_parquet(events_path)
    LOG.info("Loaded %d rows, %d columns", len(df), len(df.columns))

    ticker_col = resolve_column(df, ["ticker", "symbol", "underlying"], "ticker")
    date_col = resolve_column(
        df,
        ["earnings_date", "report_date", "event_date", "announcement_date", "date"],
        "earnings_date",
    )
    timing_col = resolve_column(
        df,
        [
            "timing",
            "release_timing",
            "bmo_amc",
            "report_time",
            "session",
            "announcement_timing",
        ],
        "timing",
    )
    LOG.info(
        "Resolved schema aliases: ticker='%s', earnings_date='%s', timing='%s'",
        ticker_col,
        date_col,
        timing_col,
    )

    required_fields = [
        "calendar_quarter",
        "adv_20d_dollar",
        "prior_quarters_count",  # <-- was "prior_quarters"
        "timing_inferred",
        "drawdown_6m",
        "upside_pop_count_8q",
        "eps_beat_count_4q",
    ]
    missing = [c for c in required_fields if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing required columns in {events_path}: {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    work = df.copy()
    work["symbol"] = work[ticker_col].astype("string").str.strip().str.upper()
    work["earnings_date"] = parse_date_series(work[date_col])
    work["timing"] = normalize_timing(work[timing_col])
    work["calendar_quarter"] = normalize_quarter(work["calendar_quarter"])

    # Drop duplicate original alias columns only if they differ in name? Keep originals intact
    # unless identical, which are already overwritten cleanly above.

    # Universe filters
    n0 = len(work)
    work = work.loc[work["calendar_quarter"].isin(TARGET_QUARTERS)].copy()
    LOG.info("Filter calendar_quarter in %s..%s: %d -> %d", TARGET_QUARTERS[0], TARGET_QUARTERS[-1], n0, len(work))

    n1 = len(work)
    work = work.loc[pd.to_numeric(work["adv_20d_dollar"], errors="coerce") >= MIN_ADV_20D_DOLLAR].copy()
    LOG.info("Filter adv_20d_dollar >= %.0f: %d -> %d", MIN_ADV_20D_DOLLAR, n1, len(work))

    n2 = len(work)
    work = work.loc[
        pd.to_numeric(work["prior_quarters_count"], errors="coerce") >= MIN_PRIOR_QUARTERS
    ].copy()
    LOG.info("Filter prior_quarters_count >= %d: %d -> %d", MIN_PRIOR_QUARTERS, n2, len(work))

    n3 = len(work)
    work = work.loc[work["timing_inferred"].fillna(True).eq(False)].copy()
    LOG.info("Filter timing_inferred == False: %d -> %d", n3, len(work))

    # Validate parsed date, timing, and symbol
    invalid_timing = work["timing"].isna()
    if invalid_timing.any():
        bad_vals = sorted(work.loc[invalid_timing, timing_col].astype(str).unique().tolist())
        LOG.warning("Dropping %d rows with unrecognized timing values: %s", int(invalid_timing.sum()), bad_vals)
        work = work.loc[~invalid_timing].copy()

    invalid_meta = work["symbol"].isna() | (work["symbol"] == "") | work["earnings_date"].isna()
    if invalid_meta.any():
        LOG.warning("Dropping %d rows with missing symbol or earnings_date", int(invalid_meta.sum()))
        work = work.loc[~invalid_meta].copy()

    # Coerce score features to numeric and drop rows missing any composite component
    score_cols = ["drawdown_6m", "upside_pop_count_8q", "eps_beat_count_4q"]
    for col in score_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    missing_score = work[score_cols].isna().any(axis=1)
    if missing_score.any():
        LOG.warning("Dropping %d rows missing one or more composite score features", int(missing_score.sum()))
        work = work.loc[~missing_score].copy()

    # Deterministic deduplication on (symbol, earnings_date, timing)
    work = work.sort_values(
        by=["calendar_quarter", "symbol", "earnings_date", "timing", "adv_20d_dollar"],
        ascending=[True, True, True, True, False],
    )
    n_pre_dedup = len(work)
    work = work.drop_duplicates(subset=["symbol", "earnings_date", "timing"], keep="first").copy()
    if len(work) < n_pre_dedup:
        LOG.warning("Dropped %d duplicate (symbol, earnings_date, timing) rows", n_pre_dedup - len(work))

    if work.empty:
        raise ValueError("No eligible events remain after filtering.")

    # Cross-sectional percentile ranks within each calendar quarter
    dd_ascending = detect_drawdown_ascending(work["drawdown_6m"], dd_sign_mode)
    grp = work.groupby("calendar_quarter", sort=True)
    work["pct_drawdown_6m"] = grp["drawdown_6m"].rank(pct=True, method="average", ascending=dd_ascending)
    work["pct_upside_pop_count_8q"] = grp["upside_pop_count_8q"].rank(pct=True, method="average", ascending=True)
    work["pct_eps_beat_count_4q"] = grp["eps_beat_count_4q"].rank(pct=True, method="average", ascending=True)
    work["composite_score"] = (
        0.40 * work["pct_drawdown_6m"]
        + 0.30 * work["pct_upside_pop_count_8q"]
        + 0.30 * work["pct_eps_beat_count_4q"]
    )

    # Select Top 50 + Random 50 control per quarter
    sampled_parts: list[pd.DataFrame] = []
    LOG.info("Per-quarter selection summary:")
    for q in TARGET_QUARTERS:
        qdf = work.loc[work["calendar_quarter"] == q].copy()
        if qdf.empty:
            LOG.warning("  %s: 0 eligible events!", q)
            continue

        qdf = qdf.sort_values(
            by=["composite_score", "symbol", "earnings_date", "timing"],
            ascending=[False, True, True, True],
        )
        n_top = min(TOP_K_PER_QUARTER, len(qdf))
        top_df = qdf.iloc[:n_top].copy()
        top_df["group"] = "top50"

        remaining = qdf.iloc[n_top:]
        n_ctrl = min(CONTROL_K_PER_QUARTER, len(remaining))
        if n_ctrl > 0:
            ctrl_df = remaining.sample(n=n_ctrl, random_state=random_state).copy()
            ctrl_df["group"] = "control"
            sampled_parts.extend([top_df, ctrl_df])
        else:
            sampled_parts.append(top_df)

        if n_top < TOP_K_PER_QUARTER or n_ctrl < CONTROL_K_PER_QUARTER:
            LOG.warning(
                "  %s: eligible=%d | top50=%d (short) | control=%d (short)",
                q,
                len(qdf),
                n_top,
                n_ctrl,
            )
        else:
            LOG.info(
                "  %s: eligible=%d | top50=%d (score %.3f..%.3f) | control=%d (score %.3f..%.3f)",
                q,
                len(qdf),
                n_top,
                float(top_df["composite_score"].min()),
                float(top_df["composite_score"].max()),
                n_ctrl,
                float(ctrl_df["composite_score"].min()),
                float(ctrl_df["composite_score"].max()),
            )

    manifest = pd.concat(sampled_parts, ignore_index=True)

    # Align entry_date / exit_date using NYSE trading calendar
    min_dt = manifest["earnings_date"].min() - pd.Timedelta(days=30)
    max_dt = manifest["earnings_date"].max() + pd.Timedelta(days=30)
    sessions = get_nyse_sessions(min_dt, max_dt)
    manifest = assign_trade_dates(manifest, sessions)

    # Build deterministic filesystem-safe unique event_id
    manifest["event_id"] = [
        f"{q}_{sanitize_filename_token(sym)}_{ed.strftime('%Y%m%d')}_{t}"
        for q, sym, ed, t in zip(
            manifest["calendar_quarter"],
            manifest["symbol"],
            manifest["earnings_date"],
            manifest["timing"],
        )
    ]
    if not manifest["event_id"].is_unique:
        dups = manifest.loc[manifest["event_id"].duplicated(keep=False), "event_id"].tolist()
        raise ValueError(f"Non-unique event_id generated (check symbol sanitization): {dups[:10]}")

    manifest = manifest.sort_values(
        by=["calendar_quarter", "group", "composite_score", "symbol"],
        ascending=[True, False, False, True],
    ).reset_index(drop=True)

    LOG.info(
        "Manifest ready: %d total events (top50=%d, control=%d)",
        len(manifest),
        int((manifest["group"] == "top50").sum()),
        int((manifest["group"] == "control").sum()),
    )
    return manifest


# ---------------------------------------------------------------------------
# ThetaData Terminal v3 Client & Chain Filtering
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
    date_format: str,
    max_retries: int = 3,
    backoff_base: float = 1.5,
    timeout: tuple[int, int] = (10, 60),
) -> tuple[str, pd.DataFrame, str | None, str]:
    """Fetch a single day's EOD option greeks CSV from ThetaData v3.

    Returns (status, raw_df, error_message, prepared_url) where status is one of:
        'ok'    - non-empty DataFrame returned
        'empty' - server returned no data (non-retryable)
        'error' - request failed after retries or returned unexpected error payload
    """
    url = f"{base_url.rstrip('/')}{THETADATA_GREEKS_EOD_PATH}"
    date_str = query_date.strftime(date_format)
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
                sleep_s = backoff_base * (2**attempt) + random.uniform(0.0, 0.5)
                time.sleep(sleep_s)
                continue
            return "error", pd.DataFrame(), last_error, prepared_url

        code = resp.status_code
        text = resp.text or ""

        if code == 200:
            stripped = text.strip()
            if not stripped:
                return "empty", pd.DataFrame(), None, prepared_url

            # Guard against JSON error payloads returned with HTTP 200
            if stripped.startswith("{") or stripped.startswith("["):
                return "error", pd.DataFrame(), f"Unexpected JSON payload: {stripped[:300]}", prepared_url

            try:
                raw_df = pd.read_csv(io.StringIO(text))
            except Exception as exc:
                return "error", pd.DataFrame(), f"CSV parse error: {exc} | head={stripped[:200]}", prepared_url

            raw_df.columns = [str(c).strip() for c in raw_df.columns]
            if raw_df.empty:
                return "empty", raw_df, None, prepared_url
            return "ok", raw_df, None, prepared_url

        if code in NO_DATA_STATUS_CODES:
            return "empty", pd.DataFrame(), f"HTTP {code}: {text.strip()[:200]}", prepared_url

        if code in RETRYABLE_STATUS_CODES:
            last_error = f"HTTP {code}: {text.strip()[:250]}"
            if attempt < max_retries:
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.replace(".", "", 1).isdigit():
                    sleep_s = float(retry_after) + random.uniform(0.0, 0.4)
                else:
                    sleep_s = backoff_base * (2**attempt) + random.uniform(0.0, 0.5)
                time.sleep(sleep_s)
                continue
            return "error", pd.DataFrame(), last_error, prepared_url

        # Non-retryable client error (e.g., 400 Bad Request / parameter mismatch)
        return "error", pd.DataFrame(), f"HTTP {code}: {text.strip()[:300]}", prepared_url

    return "error", pd.DataFrame(), last_error or "Unknown failure", prepared_url


def filter_earnings_expiration(
    df: pd.DataFrame,
    earnings_date: pd.Timestamp,
    preferred_expiration: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    """Keep only rows matching the nearest expiration strictly after earnings_date.

    If preferred_expiration is provided (from the entry leg) and is present among
    expirations strictly after earnings_date, keep that exact expiration so entry
    and exit legs stay aligned on the same contract maturity.
    """
    if df.empty:
        return df.copy(), None

    exp_col = resolve_column(df, ["expiration", "expiration_date", "exp"], "expiration")
    assert exp_col is not None
    exp_dates = parse_date_series(df[exp_col])
    valid_exps = exp_dates.loc[exp_dates > earnings_date].dropna()
    if valid_exps.empty:
        return df.iloc[0:0].copy(), None

    if preferred_expiration is not None and (valid_exps == preferred_expiration).any():
        target_exp = preferred_expiration
    else:
        target_exp = valid_exps.min()

    return df.loc[exp_dates == target_exp].copy(), target_exp


def attach_event_metadata(
    chain_df: pd.DataFrame,
    row: dict[str, Any],
    leg: str,
    query_date: pd.Timestamp,
    selected_exp: pd.Timestamp,
) -> pd.DataFrame:
    out = chain_df.copy()
    out["event_id"] = str(row["event_id"])
    out["manifest_symbol"] = str(row["symbol"])
    out["calendar_quarter"] = str(row["calendar_quarter"])
    out["group"] = str(row["group"])
    out["earnings_date"] = pd.Timestamp(row["earnings_date"]).normalize()
    out["timing"] = str(row["timing"])
    out["leg"] = leg
    out["query_date"] = pd.Timestamp(query_date).normalize()
    out["earnings_expiration"] = pd.Timestamp(selected_exp).normalize()
    return out


# ---------------------------------------------------------------------------
# Per-Event Worker with Atomic Resumable Cache
# ---------------------------------------------------------------------------


def cache_paths(cache_dir: Path, event_id: str) -> tuple[Path, Path]:
    return cache_dir / f"{event_id}.parquet", cache_dir / f"{event_id}.meta.json"


def load_cached_meta(
    cache_dir: Path, event_id: str, overwrite: bool, retry_empty: bool
) -> dict[str, Any] | None:
    if overwrite:
        return None
    parquet_path, meta_path = cache_paths(cache_dir, event_id)
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    status = meta.get("status")
    if status == "ok" and parquet_path.exists():
        return meta
    if status == "empty" and not retry_empty:
        return meta
    return None


def ingest_single_event(
    row: dict[str, Any],
    cache_dir: Path,
    base_url: str,
    max_dte: int,
    strike_range: int,
    date_format: str,
    overwrite: bool,
    retry_empty: bool,
) -> dict[str, Any]:
    event_id = str(row["event_id"])
    symbol = str(row["symbol"])
    earnings_date = pd.Timestamp(row["earnings_date"]).normalize()
    entry_date = pd.Timestamp(row["entry_date"]).normalize()
    exit_date = pd.Timestamp(row["exit_date"]).normalize()

    cached = load_cached_meta(cache_dir, event_id, overwrite=overwrite, retry_empty=retry_empty)
    if cached is not None:
        cached_copy = dict(cached)
        cached_copy["from_cache"] = True
        return cached_copy

    t0 = time.perf_counter()
    parquet_path, meta_path = cache_paths(cache_dir, event_id)

    # Sequential requests per event keep total concurrent requests <= max_workers (4)
    entry_status, entry_raw, entry_err, entry_url = fetch_eod_greeks_csv(
        base_url=base_url,
        symbol=symbol,
        query_date=entry_date,
        max_dte=max_dte,
        strike_range=strike_range,
        date_format=date_format,
    )
    exit_status, exit_raw, exit_err, exit_url = fetch_eod_greeks_csv(
        base_url=base_url,
        symbol=symbol,
        query_date=exit_date,
        max_dte=max_dte,
        strike_range=strike_range,
        date_format=date_format,
    )

    raw_columns: list[str] = []
    if not entry_raw.empty:
        raw_columns = list(entry_raw.columns)
    elif not exit_raw.empty:
        raw_columns = list(exit_raw.columns)

    meta: dict[str, Any] = {
        "event_id": event_id,
        "symbol": symbol,
        "calendar_quarter": str(row["calendar_quarter"]),
        "group": str(row["group"]),
        "timing": str(row["timing"]),
        "earnings_date": earnings_date.strftime("%Y-%m-%d"),
        "entry_date": entry_date.strftime("%Y-%m-%d"),
        "exit_date": exit_date.strftime("%Y-%m-%d"),
        "entry_status": entry_status,
        "exit_status": exit_status,
        "entry_raw_rows": int(len(entry_raw)),
        "exit_raw_rows": int(len(exit_raw)),
        "entry_rows": 0,
        "exit_rows": 0,
        "entry_expiration": None,
        "exit_expiration": None,
        "expiration_matched": False,
        "raw_columns": raw_columns,
        "entry_url": entry_url,
        "exit_url": exit_url,
        "error": None,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "from_cache": False,
    }

    # If either leg hit a transient/hard error, do NOT cache final state so re-running resumes it.
    if entry_status == "error" or exit_status == "error":
        errs = []
        if entry_status == "error":
            errs.append(f"entry({entry_date.strftime('%Y-%m-%d')}): {entry_err}")
        if exit_status == "error":
            errs.append(f"exit({exit_date.strftime('%Y-%m-%d')}): {exit_err}")
        meta["status"] = "error"
        meta["error"] = " | ".join(errs)
        meta["elapsed_s"] = round(time.perf_counter() - t0, 3)
        return meta

    parts: list[pd.DataFrame] = []
    entry_exp: pd.Timestamp | None = None
    exit_exp: pd.Timestamp | None = None

    try:
        if entry_status == "ok":
            entry_filt, entry_exp = filter_earnings_expiration(entry_raw, earnings_date)
            if entry_exp is not None and not entry_filt.empty:
                parts.append(attach_event_metadata(entry_filt, row, "entry", entry_date, entry_exp))
                meta["entry_rows"] = int(len(entry_filt))
                meta["entry_expiration"] = entry_exp.strftime("%Y-%m-%d")

        if exit_status == "ok":
            exit_filt, exit_exp = filter_earnings_expiration(
                exit_raw, earnings_date, preferred_expiration=entry_exp
            )
            if exit_exp is not None and not exit_filt.empty:
                parts.append(attach_event_metadata(exit_filt, row, "exit", exit_date, exit_exp))
                meta["exit_rows"] = int(len(exit_filt))
                meta["exit_expiration"] = exit_exp.strftime("%Y-%m-%d")
    except Exception as exc:
        meta["status"] = "error"
        meta["error"] = f"Expiration filter error: {exc}"
        meta["elapsed_s"] = round(time.perf_counter() - t0, 3)
        return meta

    meta["expiration_matched"] = (
        entry_exp is not None and exit_exp is not None and entry_exp == exit_exp
    )
    meta["elapsed_s"] = round(time.perf_counter() - t0, 3)

    if parts:
        combined = pd.concat(parts, ignore_index=True)
        atomic_write_parquet(combined, parquet_path)
        meta["status"] = "ok"
    else:
        if parquet_path.exists():
            parquet_path.unlink(missing_ok=True)
        meta["status"] = "empty"

    # Write metadata sidecar strictly after parquet so interrupted runs never look complete.
    persist_meta = {k: v for k, v in meta.items() if k != "from_cache"}
    atomic_write_json(persist_meta, meta_path)
    return meta


# ---------------------------------------------------------------------------
# Combine & Reporting
# ---------------------------------------------------------------------------


def combine_cached_chains(manifest: pd.DataFrame, cache_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for event_id in manifest["event_id"]:
        parquet_path, meta_path = cache_paths(cache_dir, str(event_id))
        if not (parquet_path.exists() and meta_path.exists()):
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if meta.get("status") == "ok":
            frames.append(pd.read_parquet(parquet_path))

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def print_test_verification(
    results: list[dict[str, Any]],
    combined_df: pd.DataFrame,
) -> None:
    print("\n" + "=" * 88)
    print("THETADATA V3 --TEST VERIFICATION REPORT")
    print("=" * 88)

    # 1. Per-event fetch summary
    print("\n[1] Per-Event Results (5 top50 events)")
    header = (
        f"{'Symbol':<8} {'Qtr':<7} {'Timing':<6} {'EarnDate':<11} "
        f"{'Entry':<11} {'Exit':<11} {'Exp':<11} {'ERows':>5} {'XRows':>5} {'Match':<5} {'Status':<7}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        exp_str = r.get("entry_expiration") or r.get("exit_expiration") or "-"
        print(
            f"{r['symbol']:<8} {r['calendar_quarter']:<7} {r['timing']:<6} "
            f"{r['earnings_date']:<11} {r['entry_date']:<11} {r['exit_date']:<11} "
            f"{exp_str:<11} {r['entry_rows']:>5} {r['exit_rows']:>5} "
            f"{'YES' if r['expiration_matched'] else 'NO':<5} {r['status']:<7}"
        )
        if r.get("error"):
            print(f"    ERROR: {r['error']}")
            print(f"    URL  : {r.get('entry_url')}")

    # 2. Exact CSV columns returned by ThetaData v3
    first_with_cols = next((r for r in results if r.get("raw_columns")), None)
    print("\n[2] Exact CSV Columns Returned by ThetaData v3")
    if first_with_cols:
        raw_cols = first_with_cols["raw_columns"]
        print(f"  Count ({len(raw_cols)}): {raw_cols}")
        print(f"  Sample URL: {first_with_cols.get('entry_url')}")
        # Check if any other event returned a different column list
        for r in results:
            if r.get("raw_columns") and r["raw_columns"] != raw_cols:
                print(f"  NOTE: {r['symbol']} returned different columns: {r['raw_columns']}")
    else:
        print("  No non-empty CSV response received from ThetaData v3.")

    # 3. Required column population check
    print("\n[3] Required Field Population Check")
    if combined_df.empty:
        print("  FAIL: Combined test DataFrame is empty.")
        return

    meta_added = {
        "event_id",
        "manifest_symbol",
        "calendar_quarter",
        "group",
        "earnings_date",
        "timing",
        "leg",
        "query_date",
        "earnings_expiration",
    }
    raw_present_cols = [c for c in combined_df.columns if c not in meta_added]
    n_total = len(combined_df)
    print(f"  Total retained rows (earnings expiration only): {n_total}")

    for col in VERIFY_COLUMNS:
        if col not in combined_df.columns:
            # Show partial-match clues if ThetaData uses a slightly different name
            stem = col.split("_")[0]
            clues = [c for c in raw_present_cols if stem in c.lower() or c.lower() in col]
            if col == "implied_vol":
                clues = sorted(set(clues + [c for c in raw_present_cols if "iv" in c.lower() or "vol" in c.lower()]))
            if col == "underlying_price":
                clues = sorted(set(clues + [c for c in raw_present_cols if "under" in c.lower() or "px" in c.lower()]))
            print(f"  - {col:<18}: MISSING | close matches: {clues or 'none'}")
            continue

        num = pd.to_numeric(combined_df[col], errors="coerce")
        non_null = int(num.notna().sum())
        non_zero = int((num.fillna(0.0) != 0.0).sum())
        pct = 100.0 * non_null / n_total if n_total else 0.0
        status = "PASS" if (non_null > 0 and non_zero > 0) else "WARN"
        if non_null > 0:
            print(
                f"  - {col:<18}: {status} | non_null={non_null}/{n_total} ({pct:.1f}%) "
                f"| non_zero={non_zero} | min={num.min():.4f}, med={num.median():.4f}, max={num.max():.4f}"
            )
        else:
            print(f"  - {col:<18}: WARN | non_null=0/{n_total} (0.0%)")

    print("=" * 88 + "\n")


def run_batch(
    target_manifest: pd.DataFrame,
    cache_dir: Path,
    base_url: str,
    max_workers: int,
    max_dte: int,
    strike_range: int,
    date_format: str,
    overwrite: bool,
    retry_empty: bool,
) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = target_manifest.to_dict(orient="records")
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
                date_format,
                overwrite,
                retry_empty,
            ): row["event_id"]
            for row in rows
        }
        try:
            for fut in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="ThetaData EOD Greeks",
                unit="event",
            ):
                results.append(fut.result())
        except KeyboardInterrupt:
            LOG.warning("Interrupted by user. Cancelling pending futures; cached events are safe.")
            executor.shutdown(wait=False, cancel_futures=True)
            raise

    # Restore manifest order for clean logging
    order_map = {eid: i for i, eid in enumerate(target_manifest["event_id"].tolist())}
    results.sort(key=lambda r: order_map.get(r["event_id"], 10**9))
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2 Step 1: Build earnings manifest and ingest ThetaData v3 EOD option greeks."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--test",
        action="store_true",
        help="Run on 5 top50 events, print exact CSV columns, and verify core option/Greek fields.",
    )
    mode.add_argument(
        "--full",
        action="store_true",
        help="Run ingestion across all ~700 manifest events and write data/options_chains.parquet.",
    )

    parser.add_argument("--events-path", type=Path, default=Path("data/events.parquet"))
    parser.add_argument("--manifest-path", type=Path, default=Path("data/options_manifest.parquet"))
    parser.add_argument("--output-path", type=Path, default=Path("data/options_chains.parquet"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw/options"))
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:25503")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--max-dte", type=int, default=45)
    parser.add_argument("--strike-range", type=int, default=15)
    parser.add_argument(
        "--date-format",
        type=str,
        default="%Y%m%d",
        help="strftime format for start_date/end_date query params (e.g. %%Y%%m%%d or %%Y-%%m-%%d).",
    )
    parser.add_argument(
        "--dd-sign",
        choices=("auto", "negative", "positive"),
        default="auto",
        help="Sign convention for drawdown_6m (negative: deeper=lower; positive: deeper=higher).",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Ignore existing cache for selected events.")
    parser.add_argument(
        "--retry-empty",
        action="store_true",
        help="Re-query events previously cached with status='empty'.",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging(verbose=args.verbose)

    # 1. Build and persist target manifest (~700 events)
    manifest = build_manifest(
        events_path=args.events_path,
        dd_sign_mode=args.dd_sign,
        random_state=args.random_state,
    )
    atomic_write_parquet(manifest, args.manifest_path)
    LOG.info("Saved manifest -> %s (%d rows)", args.manifest_path, len(manifest))

    # 2. Select target batch
    if args.test:
        target_manifest = manifest.loc[manifest["group"] == "top50"].head(5).copy()
        LOG.info("Running --test mode on %d top50 events", len(target_manifest))
    else:
        target_manifest = manifest
        LOG.info("Running --full mode on %d events (max_workers=%d)", len(target_manifest), args.max_workers)

    # 3. Fetch EOD option chains & Greeks with resumable per-event caching
    results = run_batch(
        target_manifest=target_manifest,
        cache_dir=args.cache_dir,
        base_url=args.base_url,
        max_workers=args.max_workers,
        max_dte=args.max_dte,
        strike_range=args.strike_range,
        date_format=args.date_format,
        overwrite=args.overwrite,
        retry_empty=args.retry_empty,
    )

    n_ok = sum(1 for r in results if r["status"] == "ok")
    n_empty = sum(1 for r in results if r["status"] == "empty")
    n_err = sum(1 for r in results if r["status"] == "error")
    n_cached = sum(1 for r in results if r.get("from_cache"))
    n_matched = sum(1 for r in results if r["status"] == "ok" and r["expiration_matched"])
    LOG.info(
        "Batch complete: ok=%d (matched_exp=%d) | empty=%d | error=%d | from_cache=%d",
        n_ok,
        n_matched,
        n_empty,
        n_err,
        n_cached,
    )

    if n_err > 0:
        LOG.warning(
            "%d events failed and were NOT finalized in cache. Re-run the command to retry them.",
            n_err,
        )
        for r in results[:5]:
            if r["status"] == "error":
                LOG.warning("  Sample failure [%s]: %s", r["event_id"], r["error"])

    # 4. Combine retained rows and report
    combined_df = combine_cached_chains(target_manifest, args.cache_dir)

    if args.test:
        print_test_verification(results, combined_df)
        if not combined_df.empty:
            test_out = args.output_path.with_name(f"{args.output_path.stem}_test.parquet")
            atomic_write_parquet(combined_df, test_out)
            LOG.info("Saved --test chains -> %s (did not overwrite %s)", test_out, args.output_path)
        return 1 if n_ok == 0 else 0

    if combined_df.empty:
        LOG.error("No option rows collected; %s was not written.", args.output_path)
        return 1

    atomic_write_parquet(combined_df, args.output_path)
    size_mb = args.output_path.stat().st_size / (1024 * 1024)
    LOG.info(
        "Saved combined chains -> %s | rows=%d | events=%d | size=%.2f MB",
        args.output_path,
        len(combined_df),
        int(combined_df["event_id"].nunique()),
        size_mb,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
