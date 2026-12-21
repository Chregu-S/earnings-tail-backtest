"""
Two-tier right-tail scoring funnel & backtest evaluation module.

Tier 1: Configurable liquidity, history, volatility, and drawdown gatekeepers.
Tier 2: Cross-sectional percentile composite score (0-100) within each calendar quarter.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVENTS_PATH = PROJECT_ROOT / "data" / "events.parquet"


@dataclass
class GatekeeperConfig:
    min_adv_dollar: float = 5_000_000.0
    min_prior_quarters: int = 4
    min_rv_20d: Optional[float] = None
    max_rv_20d: Optional[float] = None
    min_drawdown_6m: Optional[float] = None
    max_drawdown_6m: Optional[float] = None
    exclude_inferred_timing: bool = False


@dataclass
class ScoreWeights:
    drawdown_6m: float = 0.25          # More negative -> higher score
    dist_sma200: float = 0.00          # More negative -> higher score
    gross_margin_pre: float = 0.00     # Higher -> higher score
    upside_pop_count_8q: float = 0.25  # Higher -> higher score
    eps_beat_count_4q: float = 0.20    # More prior EPS beats -> higher score
    vol_compression_pre: float = 0.15  # Lower (tighter coil) -> higher score
    ret_20d_pre: float = 0.15          # More negative (pre-earnings selloff) -> higher score
    dtc_pre: float = 0.00              # Higher -> higher score (auto-skipped if NaN)


# Feature direction: +1 means higher raw value -> higher score; -1 means lower/more negative -> higher score
FEATURE_DIRECTIONS: dict[str, int] = {
    "drawdown_6m": -1,
    "dist_sma200": -1,
    "gross_margin_pre": 1,
    "upside_pop_count_8q": 1,
    "eps_beat_count_4q": 1,
    "vol_compression_pre": -1,
    "ret_20d_pre": -1,
    "dtc_pre": 1,
}


def apply_gatekeepers(df: pd.DataFrame, cfg: GatekeeperConfig) -> pd.DataFrame:
    """Tier 1: Filter events by liquidity, prior history, and optional vol/drawdown bounds."""
    mask = pd.Series(True, index=df.index)

    mask &= df["adv_20d_dollar"].ge(cfg.min_adv_dollar)
    mask &= df["prior_quarters_count"].ge(cfg.min_prior_quarters)
    mask &= df["median_abs_move_8q"].gt(0)

    if cfg.min_rv_20d is not None:
        mask &= df["rv_20d_pre"].ge(cfg.min_rv_20d)
    if cfg.max_rv_20d is not None:
        mask &= df["rv_20d_pre"].le(cfg.max_rv_20d)
    if cfg.min_drawdown_6m is not None:
        mask &= df["drawdown_6m"].ge(cfg.min_drawdown_6m)
    if cfg.max_drawdown_6m is not None:
        mask &= df["drawdown_6m"].le(cfg.max_drawdown_6m)
    if cfg.exclude_inferred_timing:
        mask &= ~df["timing_inferred"]

    return df.loc[mask].copy()


def compute_composite_score(df: pd.DataFrame, weights: ScoreWeights) -> pd.DataFrame:
    """
    Tier 2: Cross-sectional percentile ranking within each calendar_quarter (0-100).
    Dynamically re-normalizes weights per row when optional features (e.g. dtc_pre) are NaN.
    """
    if df.empty:
        out = df.copy()
        out["composite_score"] = np.nan
        out["score_quintile"] = pd.Series(dtype="object")
        return out

    out = df.copy()
    weight_map = {
        "drawdown_6m": weights.drawdown_6m,
        "dist_sma200": weights.dist_sma200,
        "gross_margin_pre": weights.gross_margin_pre,
        "upside_pop_count_8q": weights.upside_pop_count_8q,
        "eps_beat_count_4q": weights.eps_beat_count_4q,
        "vol_compression_pre": weights.vol_compression_pre,
        "ret_20d_pre": weights.ret_20d_pre,
        "dtc_pre": weights.dtc_pre,
    }

    weighted_sum = pd.Series(0.0, index=out.index, dtype=float)
    active_weight = pd.Series(0.0, index=out.index, dtype=float)

    for col, w in weight_map.items():
        if w <= 0 or col not in out.columns:
            continue
        if out[col].notna().sum() == 0:
            continue

        direction = FEATURE_DIRECTIONS[col]
        oriented = out[col] * direction
        pct_rank = oriented.groupby(out["calendar_quarter"]).rank(pct=True, method="average")

        valid = pct_rank.notna()
        weighted_sum = weighted_sum + pct_rank.fillna(0.0) * w
        active_weight = active_weight + valid.astype(float) * w

    out["composite_score"] = np.where(
        active_weight > 0,
        100.0 * (weighted_sum / active_weight),
        np.nan,
    )

    q_pct = out.groupby("calendar_quarter")["composite_score"].rank(pct=True, method="first")
    out["score_quintile"] = pd.cut(
        q_pct,
        bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        labels=["Q1", "Q2", "Q3", "Q4", "Q5"],
        include_lowest=True,
    )

    return out


def _compute_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Compute right-tail hit rates and upside/downside asymmetry for a slice of events."""
    n = len(df)
    if n == 0:
        return {
            "n_events": 0,
            "mean_c2c_pct": np.nan,
            "median_c2c_pct": np.nan,
            "hit_gt_10pct": np.nan,
            "hit_gt_15pct": np.nan,
            "hit_gt_20pct": np.nan,
            "hit_gt_2x_med": np.nan,
            "count_gt_15pct": 0,
            "count_lt_neg15pct": 0,
            "asymmetry_ratio_15pct": np.nan,
        }

    c2c = df["c2c_pct"]
    gt_15 = int((c2c > 0.15).sum())
    lt_neg15 = int((c2c < -0.15).sum())

    if lt_neg15 > 0:
        asym = gt_15 / lt_neg15
    else:
        asym = float(gt_15) if gt_15 > 0 else np.nan

    return {
        "n_events": n,
        "mean_c2c_pct": 100.0 * float(c2c.mean()),
        "median_c2c_pct": 100.0 * float(c2c.median()),
        "hit_gt_10pct": 100.0 * float((c2c > 0.10).mean()),
        "hit_gt_15pct": 100.0 * float((c2c > 0.15).mean()),
        "hit_gt_20pct": 100.0 * float((c2c > 0.20).mean()),
        "hit_gt_2x_med": 100.0 * float((df["tail_multiple"] > 2.0).mean()),
        "count_gt_15pct": gt_15,
        "count_lt_neg15pct": lt_neg15,
        "asymmetry_ratio_15pct": asym,
    }


def evaluate_quintiles(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Return Q1-Q5 breakdown plus Universe (Filtered) baseline."""
    rows = []
    for q in ["Q1", "Q2", "Q3", "Q4", "Q5"]:
        sub = scored_df[scored_df["score_quintile"] == q]
        metrics = _compute_metrics(sub)
        metrics["bucket"] = q
        rows.append(metrics)

    all_metrics = _compute_metrics(scored_df)
    all_metrics["bucket"] = "Universe (Filtered)"
    rows.append(all_metrics)

    return pd.DataFrame(rows).set_index("bucket")


def evaluate_top_n(scored_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Compare Top N highest-scoring events per calendar quarter vs. Universe (Filtered)."""
    top_df = (
        scored_df.dropna(subset=["composite_score"])
        .sort_values(["calendar_quarter", "composite_score"], ascending=[True, False])
        .groupby("calendar_quarter", group_keys=False)
        .head(top_n)
    )

    rows = [
        {"bucket": f"Top {top_n} / Quarter", **_compute_metrics(top_df)},
        {"bucket": "Universe (Filtered)", **_compute_metrics(scored_df)},
    ]
    return pd.DataFrame(rows).set_index("bucket")


def run_scoring_pipeline(
    events_path: Path = DEFAULT_EVENTS_PATH,
    gatekeepers: Optional[GatekeeperConfig] = None,
    weights: Optional[ScoreWeights] = None,
    top_n: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load events.parquet, run Tier 1 + Tier 2, and return (scored_df, quintiles_df, top_n_df)."""
    if not events_path.exists():
        raise FileNotFoundError(f"Events file not found: {events_path}. Run `python -m src.features` first.")

    events = pd.read_parquet(events_path)
    gk = gatekeepers or GatekeeperConfig()
    wt = weights or ScoreWeights()

    filtered = apply_gatekeepers(events, gk)
    scored = compute_composite_score(filtered, wt)
    quintiles = evaluate_quintiles(scored)
    top_n_tbl = evaluate_top_n(scored, top_n=top_n)

    return scored, quintiles, top_n_tbl


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Score earnings events and evaluate right-tail hit rates.")
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS_PATH)
    parser.add_argument("--min-adv", type=float, default=5_000_000.0, help="Min 20d dollar ADV (default: 5M).")
    parser.add_argument("--min-quarters", type=int, default=4, help="Min prior earnings quarters (default: 4).")
    parser.add_argument("--top-n", type=int, default=10, help="Top N picks per quarter (default: 10).")
    args = parser.parse_args()

    gk = GatekeeperConfig(min_adv_dollar=args.min_adv, min_prior_quarters=args.min_quarters)
    _, quintiles, top_n_tbl = run_scoring_pipeline(
        events_path=args.events,
        gatekeepers=gk,
        top_n=args.top_n,
    )

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

    print("\n=== QUINTILE BREAKDOWN (Q1 = Lowest Score, Q5 = Highest Score) ===")
    print(quintiles)
    print(f"\n=== TOP {args.top_n} PER QUARTER VS. UNIVERSE ===")
    print(top_n_tbl)


if __name__ == "__main__":
    main()
