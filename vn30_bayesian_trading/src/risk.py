"""Risk filters and position sizing.

Deliberately simple -- the MVP does not use leverage or shorting. Vietnam HOSE
constraints make stop-loss execution unreliable on limit-down days, so stop-loss
is off by default in settings.yaml.
"""
from __future__ import annotations

import pandas as pd


def liquidity_ok(row: pd.Series, min_avg_volume: float) -> bool:
    """Reject if 20-day average traded volume is too thin."""
    v = row.get("avg_volume_20", row.get("volume", 0))
    return bool(pd.notna(v) and v >= min_avg_volume)


def volatility_ok(row: pd.Series, max_vol_ann: float) -> bool:
    v = row.get("vol_20")
    return bool(pd.notna(v) and v <= max_vol_ann)


def position_weights(picks: pd.DataFrame, max_positions: int,
                     max_weight: float) -> pd.DataFrame:
    """Equal-weight up to max_positions, capped at max_weight each.

    `picks` is expected to be ranked best-first (e.g. by posterior probability).
    """
    picks = picks.head(max_positions).copy()
    if picks.empty:
        return picks
    w = min(max_weight, 1.0 / len(picks))
    picks["weight"] = w
    return picks


def apply_hose_limit(prev_close: float, new_price: float, limit_pct: float = 0.07) -> float:
    """Cap a trade price within HOSE daily band. Used to keep simulated fills
    realistic on limit-up / limit-down days.
    """
    upper = prev_close * (1 + limit_pct)
    lower = prev_close * (1 - limit_pct)
    return float(min(max(new_price, lower), upper))
