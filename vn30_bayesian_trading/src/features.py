"""Feature engineering: returns, momentum, volatility, MA distances, volume.

All features are computed per-ticker using only past data (shift where needed)
so downstream signals do not leak future information.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import TRADING_DAYS_PER_YEAR, load_settings


def _per_ticker_features(g: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    g = g.sort_values("date").copy()
    close = g["close"]
    vol = g["volume"]

    # Returns
    g["ret_1"] = close.pct_change()
    g["logret_1"] = np.log(close / close.shift(1))

    # Multi-window cumulative returns (lookback, no leakage)
    for w in cfg["features"]["return_windows"]:
        g[f"ret_{w}"] = close.pct_change(w)

    # Rolling realised volatility (annualised) from daily log returns
    vw = cfg["features"]["vol_window"]
    g[f"vol_{vw}"] = g["logret_1"].rolling(vw).std() * np.sqrt(TRADING_DAYS_PER_YEAR)

    # Moving averages and distance from them (in %)
    for w in cfg["features"]["ma_windows"]:
        ma = close.rolling(w).mean()
        g[f"ma_{w}"] = ma
        g[f"dist_ma_{w}"] = close / ma - 1.0
        g[f"above_ma_{w}"] = (close > ma).astype(float)

    # Volume change vs rolling average
    vw_vol = cfg["features"]["volume_window"]
    avg_vol = vol.rolling(vw_vol).mean()
    g[f"avg_volume_{vw_vol}"] = avg_vol
    g["volume_ratio"] = vol / avg_vol

    # Technical-analysis features (always computed; gated at signal level).
    # All operations use only past data within this ticker.
    g = _per_ticker_technical_features(g)
    return g


def _per_ticker_technical_features(g: pd.DataFrame) -> pd.DataFrame:
    """Compute RSI, MACD, Bollinger Bands, and support/resistance levels.

    All rolling windows operate within this single ticker and use past data only.
    Cross-bar comparisons (e.g. MACD crossing its signal line) need the prior
    value, so we also persist `_prev_*` columns that are shift(1) of the
    underlying series -- this keeps `build_signals()` a pure thresholding step.
    """
    close = g["close"]
    high = g["high"] if "high" in g.columns else close
    low = g["low"] if "low" in g.columns else close

    # --- RSI(14) using Wilder's smoothing (EMA with alpha = 1/14) ---
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    # adjust=False reproduces Wilder's classic recursive average.
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    g["rsi_14"] = 100 - 100 / (1 + rs)
    g["rsi_14_prev"] = g["rsi_14"].shift(1)

    # --- MACD(12, 26, 9) ---
    ema_12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    g["ema_12"] = ema_12
    g["ema_26"] = ema_26
    g["macd"] = ema_12 - ema_26
    g["macd_signal"] = g["macd"].ewm(span=9, adjust=False, min_periods=9).mean()
    g["macd_prev"] = g["macd"].shift(1)
    g["macd_signal_prev"] = g["macd_signal"].shift(1)

    # --- Bollinger Bands(20, 2σ) ---
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    g["bb_mid"] = bb_mid
    g["bb_upper"] = bb_mid + 2.0 * bb_std
    g["bb_lower"] = bb_mid - 2.0 * bb_std
    g["bb_width"] = (g["bb_upper"] - g["bb_lower"]) / bb_mid
    # 60-day rolling median of BB width -- used to detect a "squeeze".
    g["bb_width_med60"] = g["bb_width"].rolling(60).median()
    # Need previous-day upper band for breakout signal (no look-ahead).
    g["bb_upper_prev"] = g["bb_upper"].shift(1)

    # --- Support / Resistance: previous-window highs/lows (shifted) ---
    # shift(1) ensures the level at date t uses ONLY data strictly before t.
    g["prev_20d_high"] = high.rolling(20).max().shift(1)
    g["prev_60d_high"] = high.rolling(60).max().shift(1)
    g["prev_20d_low"] = low.rolling(20).min().shift(1)

    return g


def build_features(df_long: pd.DataFrame, settings: dict | None = None) -> pd.DataFrame:
    """Add per-ticker features to a long-format OHLCV frame."""
    settings = settings or load_settings()
    frames = []
    for tk, g in df_long.groupby("ticker", sort=False):
        frames.append(_per_ticker_features(g, settings))
    out = pd.concat(frames, ignore_index=True)
    return out


def add_forward_return(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Add forward N-day return (label) and binary up indicator.

    fwd_ret_H is shifted so each row's label uses *future* prices only.
    """
    df = df.sort_values(["ticker", "date"]).copy()
    df["fwd_ret"] = df.groupby("ticker")["close"].pct_change(horizon).shift(-horizon)
    # IMPORTANT: keep NaN as NaN. `(NaN > 0)` is False, which would silently
    # mislabel unobserved future returns as "down" and bias the classifier.
    df["fwd_up"] = np.where(df["fwd_ret"].isna(), np.nan,
                            (df["fwd_ret"] > 0).astype(float))
    return df


def add_benchmark_trend(df: pd.DataFrame, benchmark: pd.Series,
                       ma_window: int = 50) -> pd.DataFrame:
    """Attach a market-trend flag using the benchmark's MA.

    benchmark: pd.Series of benchmark close prices, indexed by date.
    """
    bench = pd.DataFrame({"bench_close": benchmark})
    bench["bench_ma"] = bench["bench_close"].rolling(ma_window).mean()
    bench["bench_uptrend"] = (bench["bench_close"] > bench["bench_ma"]).astype(float)
    bench = bench.reset_index().rename(columns={bench.index.name or "index": "date"})
    if "date" not in bench.columns:
        bench = bench.rename(columns={bench.columns[0]: "date"})
    bench["date"] = pd.to_datetime(bench["date"])
    return df.merge(bench[["date", "bench_uptrend"]], on="date", how="left")
