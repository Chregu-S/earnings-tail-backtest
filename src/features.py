"""
Feature engineering & event-table builder (1 row = 1 historical earnings event).

Reads cached raw Parquet files from data/raw/ and writes data/events.parquet
with strict anti-lookahead bias enforcement.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
OHLCV_DIR = RAW_DIR / "ohlcv"
EARNINGS_DIR = RAW_DIR / "earnings"
FINANCIALS_DIR = RAW_DIR / "financials"
SHORT_INTEREST_DIR = RAW_DIR / "short_interest"
DEFAULT_OUTPUT_PATH = DATA_DIR / "events.parquet"


def _classify_timing(hour_et: float) -> tuple[str, bool]:
    """
    Classify earnings release timing from Eastern Time hour.

    Returns
    -------
    (timing, timing_inferred) : tuple[str, bool]
        timing is 'BMO' or 'AMC'.
        If timestamp is midnight (0) or intraday/ambiguous (12-15) or NaN,
        flags timing_inferred=True and falls back deterministically to 'AMC'
        (never uses post-event price action to avoid look-ahead bias).
    """
    if pd.isna(hour_et):
        return "AMC", True
    h = int(hour_et)
    if 1 <= h <= 11:
        return "BMO", False
    if 16 <= h <= 23:
        return "AMC", False
    # Midnight (0) or midday (12-15) -> ambiguous
    return "AMC", True


def _prepare_ohlcv_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly backward-looking daily price/volume features on OHLCV."""
    df = ohlcv.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    volume = df["volume"].astype(float)

    dollar_vol = close * volume
    df["adv_20d_dollar"] = dollar_vol.rolling(20, min_periods=15).mean()

    high_126d = high.rolling(126, min_periods=60).max()
    df["drawdown_6m"] = (close - high_126d) / high_126d

    sma_200 = close.rolling(200, min_periods=150).mean()
    df["dist_sma200"] = (close - sma_200) / sma_200

    df["ret_20d_pre"] = (close / close.shift(20)) - 1.0

    log_ret = np.log(close / close.shift(1))
    df["rv_20d_pre"] = log_ret.rolling(20, min_periods=15).std() * np.sqrt(252.0)
    df["rv_120d_pre"] = log_ret.rolling(120, min_periods=60).std() * np.sqrt(252.0)
    df["vol_compression_pre"] = np.where(
        df["rv_120d_pre"] > 0,
        df["rv_20d_pre"] / df["rv_120d_pre"],
        np.nan,
    )

    return df


def _build_ticker_events(symbol: str) -> Optional[pd.DataFrame]:
    """Build all historical earnings event rows for a single ticker."""
    ohlcv_path = OHLCV_DIR / f"{symbol}.parquet"
    earnings_path = EARNINGS_DIR / f"{symbol}.parquet"

    if not ohlcv_path.exists() or not earnings_path.exists():
        return None

    ohlcv_raw = pd.read_parquet(ohlcv_path)
    earnings = pd.read_parquet(earnings_path)

    if ohlcv_raw.empty or earnings.empty:
        return None

    ohlcv = _prepare_ohlcv_features(ohlcv_raw)
    dates = ohlcv["date"].to_numpy()
    n_days = len(dates)
    if n_days < 30:
        return None

    earnings = earnings.copy()
    earnings["earnings_date"] = pd.to_datetime(earnings["earnings_date"]).astype("datetime64[ns]")
    earnings = (
        earnings.dropna(subset=["earnings_date"])
        .drop_duplicates(subset=["earnings_date"], keep="first")
        .sort_values("earnings_date")
        .reset_index(drop=True)
    )

    rows = []
    for _, erow in earnings.iterrows():
        edate = erow["earnings_date"]
        timing, timing_inferred = _classify_timing(erow.get("earnings_hour_et", np.nan))

        idx = int(np.searchsorted(dates, edate.to_datetime64(), side="left"))

        # Skip future / beyond-OHLCV earnings
        if idx >= n_days:
            continue

        is_trading_day = dates[idx] == edate.to_datetime64()
        if is_trading_day:
            if timing == "BMO":
                pre_idx = idx - 1
                post_idx = idx
            else:  # AMC
                pre_idx = idx
                post_idx = idx + 1
        else:
            # Earnings reported on weekend/holiday -> reacts on next trading day (idx)
            pre_idx = idx - 1
            post_idx = idx

        if pre_idx < 0 or post_idx >= n_days:
            continue

        pre_row = ohlcv.iloc[pre_idx]
        post_row = ohlcv.iloc[post_idx]

        # Sanity check: reject stale gaps (> 10 calendar days between pre and post)
        if (post_row["date"] - pre_row["date"]).days > 10:
            continue

        close_pre = float(pre_row["close"])
        open_post = float(post_row["open"])
        high_post = float(post_row["high"])
        close_post = float(post_row["close"])

        if close_pre <= 0 or np.isnan(close_pre) or np.isnan(close_post):
            continue

        eps_surp = erow.get("eps_surprise_pct", np.nan)

        rows.append(
            {
                "ticker": symbol,
                "earnings_date": edate,
                "calendar_quarter": f"{edate.year}Q{edate.quarter}",
                "timing": timing,
                "timing_inferred": timing_inferred,
                "pre_date": pre_row["date"],
                "post_date": post_row["date"],
                "close_pre": close_pre,
                "open_post": open_post,
                "high_post": high_post,
                "close_post": close_post,
                # Pre-event OHLCV features (strictly <= pre_date)
                "adv_20d_dollar": float(pre_row["adv_20d_dollar"]) if pd.notna(pre_row["adv_20d_dollar"]) else np.nan,
                "drawdown_6m": float(pre_row["drawdown_6m"]) if pd.notna(pre_row["drawdown_6m"]) else np.nan,
                "dist_sma200": float(pre_row["dist_sma200"]) if pd.notna(pre_row["dist_sma200"]) else np.nan,
                "ret_20d_pre": float(pre_row["ret_20d_pre"]) if pd.notna(pre_row["ret_20d_pre"]) else np.nan,
                "rv_20d_pre": float(pre_row["rv_20d_pre"]) if pd.notna(pre_row["rv_20d_pre"]) else np.nan,
                "vol_compression_pre": (
                    float(pre_row["vol_compression_pre"]) if pd.notna(pre_row["vol_compression_pre"]) else np.nan
                ),
                # Post-event targets & actuals (never used as current-event features)
                "eps_surprise_pct": float(eps_surp) if pd.notna(eps_surp) else np.nan,
                "gap_pct": (open_post - close_pre) / close_pre,
                "c2c_pct": (close_post - close_pre) / close_pre,
                "max_intraday_pct": (high_post - close_pre) / close_pre,
            }
        )

    if not rows:
        return None

    ev = pd.DataFrame(rows).sort_values("earnings_date").reset_index(drop=True)

    # Strictly shifted historical earnings baselines (never includes current event)
    ev["prior_quarters_count"] = np.arange(len(ev), dtype=int)
    c2c_vals = ev["c2c_pct"].to_numpy(dtype=float)
    abs_c2c = np.abs(c2c_vals)
    eps_vals = ev["eps_surprise_pct"].to_numpy(dtype=float)

    med_abs_8q = np.full(len(ev), np.nan, dtype=float)
    upside_pops_8q = np.full(len(ev), np.nan, dtype=float)
    eps_beat_4q = np.full(len(ev), np.nan, dtype=float)

    for i in range(len(ev)):
        start_8 = max(0, i - 8)
        prior_abs = abs_c2c[start_8:i]
        prior_c2c = c2c_vals[start_8:i]
        if len(prior_abs) >= 4:
            med = float(np.nanmedian(prior_abs))
            med_abs_8q[i] = med
            if med > 0:
                upside_pops_8q[i] = float(np.sum(prior_c2c > (1.5 * med)))

        start_4 = max(0, i - 4)
        prior_eps = eps_vals[start_4:i]
        if np.sum(~np.isnan(prior_eps)) >= 2:
            eps_beat_4q[i] = float(np.nansum(prior_eps > 0.0))

    ev["median_abs_move_8q"] = med_abs_8q
    ev["upside_pop_count_8q"] = upside_pops_8q
    ev["eps_beat_count_4q"] = eps_beat_4q
    ev["tail_multiple"] = np.where(
        ev["median_abs_move_8q"] > 0,
        ev["c2c_pct"] / ev["median_abs_move_8q"],
        np.nan,
    )

    # Operating leverage proxy: quarterly gross margin lagged by >= 45 days
    fin_path = FINANCIALS_DIR / f"{symbol}.parquet"
    if fin_path.exists():
        fin = pd.read_parquet(fin_path)
        if not fin.empty and "period_end" in fin.columns and "gross_margin" in fin.columns:
            fin = fin[["period_end", "gross_margin"]].dropna(subset=["period_end"]).copy()
            fin["available_date"] = (
                pd.to_datetime(fin["period_end"]).astype("datetime64[ns]") + pd.Timedelta(days=45)
            )
            fin = fin.sort_values("available_date").drop_duplicates(subset=["available_date"], keep="last")
            ev = pd.merge_asof(
                ev,
                fin[["available_date", "gross_margin"]].rename(columns={"gross_margin": "gross_margin_pre"}),
                left_on="earnings_date",
                right_on="available_date",
                direction="backward",
                allow_exact_matches=False,
            ).drop(columns=["available_date"])
        else:
            ev["gross_margin_pre"] = np.nan
    else:
        ev["gross_margin_pre"] = np.nan

    # Short interest: strictly joined on publication_date < earnings_date
    si_path = SHORT_INTEREST_DIR / f"{symbol}.parquet"
    if si_path.exists():
        si = pd.read_parquet(si_path)
        if not si.empty and "publication_date" in si.columns and "days_to_cover" in si.columns:
            si = si[["publication_date", "days_to_cover"]].dropna(subset=["publication_date"]).copy()
            si["publication_date"] = pd.to_datetime(si["publication_date"]).astype("datetime64[ns]")
            si = si.sort_values("publication_date").drop_duplicates(subset=["publication_date"], keep="last")
            ev = pd.merge_asof(
                ev,
                si.rename(columns={"days_to_cover": "dtc_pre"}),
                left_on="earnings_date",
                right_on="publication_date",
                direction="backward",
                allow_exact_matches=False,
            ).drop(columns=["publication_date"])
        else:
            ev["dtc_pre"] = np.nan
    else:
        ev["dtc_pre"] = np.nan

    return ev


def build_events_dataset(output_path: Path = DEFAULT_OUTPUT_PATH) -> pd.DataFrame:
    """Process all cached tickers in data/raw/ohlcv/ and save data/events.parquet."""
    ohlcv_files = sorted(OHLCV_DIR.glob("*.parquet"))
    if not ohlcv_files:
        raise FileNotFoundError(
            f"No OHLCV parquet files found in {OHLCV_DIR}. Run `python -m src.ingest` first."
        )

    tickers = [p.stem for p in ohlcv_files]
    frames = []

    for symbol in tqdm(tickers, desc="Building event features", unit="ticker"):
        try:
            ev = _build_ticker_events(symbol)
            if ev is not None and not ev.empty:
                frames.append(ev)
        except Exception as exc:
            logger.warning("Skipping %s due to feature error: %s", symbol, exc)

    if not frames:
        raise RuntimeError("No valid earnings events could be constructed from cached data.")

    events_df = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["earnings_date", "ticker"])
        .reset_index(drop=True)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    events_df.to_parquet(output_path, index=False)

    inferred_pct = 100.0 * events_df["timing_inferred"].mean()
    logger.info(
        "Saved %d events across %d tickers to %s (%s to %s | timing_inferred: %.1f%%)",
        len(events_df),
        events_df["ticker"].nunique(),
        output_path,
        events_df["earnings_date"].min().strftime("%Y-%m-%d"),
        events_df["earnings_date"].max().strftime("%Y-%m-%d"),
        inferred_pct,
    )
    return events_df


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Build event-level Parquet dataset from raw cache.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output parquet path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    args = parser.parse_args()
    build_events_dataset(output_path=args.output)


if __name__ == "__main__":
    main()
