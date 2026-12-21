"""
Data ingestion & local Parquet caching pipeline for post-earnings backtesting.

Downloads per-ticker:
  1. Daily OHLCV (3-5 years, split/dividend adjusted) -> data/raw/ohlcv/{ticker}.parquet
  2. Historical earnings dates & EPS surprise         -> data/raw/earnings/{ticker}.parquet
  3. Quarterly income statement (Revenue, Gross Prof) -> data/raw/financials/{ticker}.parquet
  4. Bi-monthly short interest (optional API)         -> data/raw/short_interest/{ticker}.parquet
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path
from typing import Callable, Optional, TypeVar

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv
from tqdm import tqdm

from src.universe import get_universe

load_dotenv()

logger = logging.getLogger(__name__)

T = TypeVar("T")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OHLCV_DIR = RAW_DIR / "ohlcv"
EARNINGS_DIR = RAW_DIR / "earnings"
FINANCIALS_DIR = RAW_DIR / "financials"
SHORT_INTEREST_DIR = RAW_DIR / "short_interest"

# Massive (formerly Polygon.io) short interest endpoint
MASSIVE_SI_URL = "https://api.polygon.io/stocks/v1/short-interest"


def _ensure_dirs() -> None:
    for d in (OHLCV_DIR, EARNINGS_DIR, FINANCIALS_DIR, SHORT_INTEREST_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _retry(
    fn: Callable[[], T],
    max_attempts: int = 3,
    base_delay: float = 1.5,
    context: str = "",
) -> Optional[T]:
    """Execute fn with exponential backoff; return None if all attempts fail."""
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt == max_attempts:
                logger.warning("Failed %s after %d attempts: %s", context, max_attempts, exc)
                return None
            sleep_s = base_delay * (2 ** (attempt - 1))
            logger.debug("Retry %d/%d for %s in %.1fs (%s)", attempt, max_attempts, context, sleep_s, exc)
            time.sleep(sleep_s)
    return None


def fetch_ohlcv(ticker_obj: yf.Ticker, symbol: str, years: int = 5) -> Optional[pd.DataFrame]:
    """Fetch daily adjusted OHLCV from yfinance."""
    def _call() -> pd.DataFrame:
        df = ticker_obj.history(period=f"{years}y", interval="1d", auto_adjust=True)
        if df is None or df.empty:
            return pd.DataFrame()

        df = df.reset_index()
        df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

        # Normalize date to tz-naive midnight datetime64[ns]
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None).dt.normalize()

        keep_cols = [c for c in ["date", "open", "high", "low", "close", "volume"] if c in df.columns]
        df = df[keep_cols].dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
        df["ticker"] = symbol
        return df

    return _retry(_call, context=f"OHLCV:{symbol}")


def fetch_earnings_dates(ticker_obj: yf.Ticker, symbol: str, limit: int = 24) -> Optional[pd.DataFrame]:
    """Fetch historical and upcoming earnings dates with EPS estimates/actuals."""
    def _call() -> pd.DataFrame:
        df = ticker_obj.get_earnings_dates(limit=limit)
        if df is None or df.empty:
            return pd.DataFrame()

        df = df.reset_index()
        rename_map = {
            "Earnings Date": "earnings_datetime",
            "EPS Estimate": "eps_estimate",
            "Reported EPS": "reported_eps",
            "Surprise(%)": "eps_surprise_pct",
        }
        df = df.rename(columns=rename_map)

        if "earnings_datetime" not in df.columns:
            return pd.DataFrame()

        # Preserve UTC timestamp for BMO/AMC classification in Step 2, plus tz-naive date
        dt_utc = pd.to_datetime(df["earnings_datetime"], utc=True, errors="coerce")
        df["earnings_datetime_utc"] = dt_utc
        df["earnings_date"] = dt_utc.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
        df["earnings_hour_et"] = dt_utc.dt.tz_convert("America/New_York").dt.hour

        for col in ("eps_estimate", "reported_eps", "eps_surprise_pct"):
            if col not in df.columns:
                df[col] = np.nan
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        keep_cols = [
            "earnings_date",
            "earnings_datetime_utc",
            "earnings_hour_et",
            "eps_estimate",
            "reported_eps",
            "eps_surprise_pct",
        ]
        df = (
            df[keep_cols]
            .dropna(subset=["earnings_date"])
            .drop_duplicates(subset=["earnings_date"], keep="first")
            .sort_values("earnings_date")
            .reset_index(drop=True)
        )
        df["ticker"] = symbol
        return df

    return _retry(_call, context=f"Earnings:{symbol}")


def fetch_quarterly_financials(ticker_obj: yf.Ticker, symbol: str) -> Optional[pd.DataFrame]:
    """Fetch quarterly Total Revenue and Gross Profit to compute Gross Margin."""
    def _call() -> pd.DataFrame:
        inc = ticker_obj.quarterly_income_stmt
        if inc is None or inc.empty:
            return pd.DataFrame()

        # Index = line items, Columns = fiscal period end dates
        idx_lower = {str(k).strip().lower(): k for k in inc.index}

        rev_key = idx_lower.get("total revenue") or idx_lower.get("operating revenue")
        gp_key = idx_lower.get("gross profit")

        if rev_key is None and gp_key is None:
            return pd.DataFrame()

        records = []
        for col_date in inc.columns:
            period_end = pd.to_datetime(col_date, errors="coerce")
            if pd.isna(period_end):
                continue

            revenue = pd.to_numeric(inc.loc[rev_key, col_date], errors="coerce") if rev_key else np.nan
            gross_profit = pd.to_numeric(inc.loc[gp_key, col_date], errors="coerce") if gp_key else np.nan

            if pd.notna(revenue) and revenue != 0 and pd.notna(gross_profit):
                gross_margin = float(gross_profit) / float(revenue)
            else:
                gross_margin = np.nan

            records.append(
                {
                    "ticker": symbol,
                    "period_end": period_end.tz_localize(None) if period_end.tzinfo else period_end,
                    "total_revenue": float(revenue) if pd.notna(revenue) else np.nan,
                    "gross_profit": float(gross_profit) if pd.notna(gross_profit) else np.nan,
                    "gross_margin": gross_margin,
                }
            )

        if not records:
            return pd.DataFrame()

        return pd.DataFrame(records).sort_values("period_end").reset_index(drop=True)

    return _retry(_call, context=f"Financials:{symbol}")


def fetch_short_interest_massive(
    symbol: str,
    api_key: Optional[str],
    years: int = 5,
) -> Optional[pd.DataFrame]:
    """
    Optional modular fetcher for FINRA / Massive (Polygon) bi-monthly short interest.
    Gracefully returns None if no API key is configured.
    """
    if not api_key:
        return None

    # Massive/Polygon uses dot notation for share classes (e.g., BRK.B), reverse of yfinance
    api_symbol = symbol.replace("-", ".")
    cutoff_date = (pd.Timestamp.utcnow() - pd.DateOffset(years=years)).strftime("%Y-%m-%d")

    def _call() -> pd.DataFrame:
        results = []
        url: Optional[str] = MASSIVE_SI_URL
        params = {
            "ticker": api_symbol,
            "settlement_date.gte": cutoff_date,
            "limit": 1000,
            "sort": "settlement_date.asc",
            "apiKey": api_key,
        }

        while url:
            resp = requests.get(url, params=params, timeout=20)
            if resp.status_code in (401, 403):
                logger.warning("Short interest API unauthorized/forbidden (%d) for %s.", resp.status_code, symbol)
                return pd.DataFrame()
            if resp.status_code == 429:
                raise RuntimeError("Rate limited (429) by Massive/Polygon API")
            resp.raise_for_status()

            payload = resp.json()
            results.extend(payload.get("results", []))

            next_url = payload.get("next_url")
            if next_url:
                url = f"{next_url}&apiKey={api_key}"
                params = None  # next_url already carries query params
            else:
                url = None

        if not results:
            return pd.DataFrame()

        df = pd.DataFrame(results)
        # Standardize expected columns; compute publication_date fallback if absent
        # FINRA publishes bi-monthly short interest ~8 business days after settlement_date
        df["settlement_date"] = pd.to_datetime(df.get("settlement_date"), errors="coerce")
        if "publication_date" in df.columns:
            df["publication_date"] = pd.to_datetime(df["publication_date"], errors="coerce")
        else:
            df["publication_date"] = df["settlement_date"] + pd.offsets.BDay(8)

        df["short_interest"] = pd.to_numeric(df.get("short_interest"), errors="coerce")
        df["days_to_cover"] = pd.to_numeric(df.get("days_to_cover"), errors="coerce")
        df["ticker"] = symbol

        keep_cols = ["ticker", "settlement_date", "publication_date", "short_interest", "days_to_cover"]
        return (
            df[keep_cols]
            .dropna(subset=["settlement_date"])
            .sort_values("settlement_date")
            .reset_index(drop=True)
        )

    return _retry(_call, context=f"ShortInterest:{symbol}")


def ingest_ticker(
    symbol: str,
    years: int = 5,
    refresh: bool = False,
    si_api_key: Optional[str] = None,
    delay: float = 0.25,
) -> dict[str, str]:
    """Ingest and cache all datasets for a single ticker."""
    paths = {
        "ohlcv": OHLCV_DIR / f"{symbol}.parquet",
        "earnings": EARNINGS_DIR / f"{symbol}.parquet",
        "financials": FINANCIALS_DIR / f"{symbol}.parquet",
        "short_interest": SHORT_INTEREST_DIR / f"{symbol}.parquet",
    }

    need_ohlcv = refresh or not paths["ohlcv"].exists()
    need_earnings = refresh or not paths["earnings"].exists()
    need_financials = refresh or not paths["financials"].exists()
    need_si = bool(si_api_key) and (refresh or not paths["short_interest"].exists())

    status = {k: "cached" for k in paths}
    if not si_api_key:
        status["short_interest"] = "skipped_no_key"

    if not any((need_ohlcv, need_earnings, need_financials, need_si)):
        return status

    ticker_obj = yf.Ticker(symbol) if any((need_ohlcv, need_earnings, need_financials)) else None

    if need_ohlcv and ticker_obj is not None:
        df = fetch_ohlcv(ticker_obj, symbol, years=years)
        if df is not None and not df.empty:
            df.to_parquet(paths["ohlcv"], index=False)
            status["ohlcv"] = "saved"
        else:
            status["ohlcv"] = "empty"

    if need_earnings and ticker_obj is not None:
        df = fetch_earnings_dates(ticker_obj, symbol)
        if df is not None and not df.empty:
            df.to_parquet(paths["earnings"], index=False)
            status["earnings"] = "saved"
        else:
            status["earnings"] = "empty"

    if need_financials and ticker_obj is not None:
        df = fetch_quarterly_financials(ticker_obj, symbol)
        if df is not None and not df.empty:
            df.to_parquet(paths["financials"], index=False)
            status["financials"] = "saved"
        else:
            status["financials"] = "empty"

    if need_si:
        df = fetch_short_interest_massive(symbol, api_key=si_api_key, years=years)
        if df is not None and not df.empty:
            df.to_parquet(paths["short_interest"], index=False)
            status["short_interest"] = "saved"
        else:
            status["short_interest"] = "empty"

    if delay > 0:
        time.sleep(delay)

    return status


def run_ingestion(
    test: bool = False,
    years: int = 5,
    refresh: bool = False,
    delay: float = 0.25,
) -> None:
    """Run the full ingestion pipeline across the target universe."""
    _ensure_dirs()
    tickers = get_universe(test=test)

    si_api_key = os.getenv("MASSIVE_API_KEY") or os.getenv("POLYGON_API_KEY")
    if si_api_key:
        logger.info("Short interest API key detected. Bi-monthly short interest will be fetched.")
    else:
        logger.info(
            "No MASSIVE_API_KEY / POLYGON_API_KEY set. Skipping short interest ingestion gracefully."
        )

    summary = {"saved": 0, "cached": 0, "empty": 0}

    pbar = tqdm(tickers, desc="Ingesting tickers", unit="ticker")
    for symbol in pbar:
        pbar.set_postfix_str(symbol)
        res = ingest_ticker(
            symbol=symbol,
            years=years,
            refresh=refresh,
            si_api_key=si_api_key,
            delay=delay,
        )
        # Track OHLCV as primary health indicator
        ohlcv_state = res["ohlcv"]
        if ohlcv_state in summary:
            summary[ohlcv_state] += 1

    logger.info(
        "Ingestion complete (%d tickers) | OHLCV saved: %d, cached: %d, empty/failed: %d",
        len(tickers),
        summary["saved"],
        summary["cached"],
        summary["empty"],
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Ingest OHLCV, earnings, financials, and short interest.")
    parser.add_argument("--test", action="store_true", help="Run on the 20-ticker test universe.")
    parser.add_argument("--years", type=int, default=5, help="Years of OHLCV history (default: 5).")
    parser.add_argument("--refresh", action="store_true", help="Overwrite existing cached Parquet files.")
    parser.add_argument(
        "--delay",
        type=float,
        default=0.25,
        help="Polite delay in seconds between uncached tickers (default: 0.25).",
    )
    args = parser.parse_args()

    run_ingestion(
        test=args.test,
        years=args.years,
        refresh=args.refresh,
        delay=args.delay,
    )


if __name__ == "__main__":
    main()
