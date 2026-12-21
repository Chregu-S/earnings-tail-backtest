"""
Universe selection module for US liquid equities (S&P 500 + S&P 400 MidCap).
"""

from __future__ import annotations

import argparse
import io
import logging
from typing import List

import pandas as pd
import requests

logger = logging.getLogger(__name__)

WIKI_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
WIKI_SP400_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies"
WIKI_SP600_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies"

# Diverse 20-ticker test universe for rapid (<30s) pipeline validation
TEST_UNIVERSE: List[str] = [
    "AAPL", "MSFT", "NVDA", "META", "NFLX",   # Mega-cap Tech / Comm
    "CRWD", "DDOG", "SHOP", "DECK", "LULU",   # High-beta Growth / Consumer
    "CELH", "ELF",  "DUOL", "SMCI", "APP",    # Mid/Large high-vol earners
    "JPM",  "GS",   "CAT",  "LLY",  "XOM",    # Financials / Industrials / Pharma / Energy
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}


def _normalize_yf_ticker(symbol: str) -> str:
    """Convert exchange/Wikipedia ticker format to Yahoo Finance format."""
    return str(symbol).strip().upper().replace(".", "-")


def _fetch_wiki_tickers(url: str, table_index: int = 0) -> List[str]:
    """Fetch constituent ticker symbols from a Wikipedia index page."""
    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()

    tables = pd.read_html(io.StringIO(resp.text))
    if not tables or len(tables) <= table_index:
        raise ValueError(f"Expected table at index {table_index} not found at {url}")

    df = tables[table_index]
    # Handle slight column naming differences across Wikipedia tables
    symbol_col = next(
        (c for c in df.columns if str(c).strip().lower() in {"symbol", "ticker", "ticker symbol"}),
        None,
    )
    if symbol_col is None:
        raise ValueError(f"Could not locate ticker column in {url}. Columns: {list(df.columns)}")

    tickers = (
        df[symbol_col]
        .dropna()
        .astype(str)
        .map(_normalize_yf_ticker)
        .tolist()
    )
    return [t for t in tickers if t]


def get_universe(test: bool = False) -> List[str]:
    """
    Return a sorted, deduplicated list of US equity tickers.

    Parameters
    ----------
    test : bool
        If True, returns the hardcoded 20-ticker test universe.
    """
    if test:
        logger.info("Using hardcoded test universe (%d tickers).", len(TEST_UNIVERSE))
        return sorted(set(TEST_UNIVERSE))

    sp500 = _fetch_wiki_tickers(WIKI_SP500_URL, table_index=0)
    sp400 = _fetch_wiki_tickers(WIKI_SP400_URL, table_index=0)
    sp600 = _fetch_wiki_tickers(WIKI_SP600_URL, table_index=0)

    combined = sorted(set(sp500 + sp400 + sp600))
    logger.info(
        "Fetched universe: %d S&P 500 + %d S&P 400 + %d S&P 600 -> %d unique tickers.",
        len(sp500),
        len(sp400),
        len(sp600),
        len(combined),
    )
    return combined


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Fetch liquid US equity universe.")
    parser.add_argument(
        "--test",
        action="store_true",
        help="Return the 20-ticker test universe instead of scraping Wikipedia.",
    )
    args = parser.parse_args()

    tickers = get_universe(test=args.test)
    print(f"Total tickers: {len(tickers)}")
    print(", ".join(tickers[:30]) + (" ..." if len(tickers) > 30 else ""))


if __name__ == "__main__":
    main()
