"""Load daily OHLCV for VN30 tickers from vnstock or local CSV fallback.

Schema produced (long format):
    date (datetime), ticker (str), open, high, low, close, volume (float)
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd

from .utils import ensure_dir, get_logger, load_settings, project_root

# Force UTF-8 on Windows so vnstock's Vietnamese log strings don't crash cp1252.
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

log = get_logger("data_loader")

REQUIRED_COLS = ["date", "ticker", "open", "high", "low", "close", "volume"]


def _normalise(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Force columns to the standard schema. Robust to vnstock column naming changes."""
    df = df.copy()
    df.columns = [c.lower().strip() for c in df.columns]
    # vnstock variants seen in the wild
    rename_map = {"time": "date", "trading_date": "date", "tradingdate": "date"}
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    if "ticker" not in df.columns:
        df["ticker"] = ticker

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{ticker}: missing required columns {missing}; got {list(df.columns)}")

    df["date"] = pd.to_datetime(df["date"])
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date", "close"]).sort_values("date").reset_index(drop=True)
    return df[REQUIRED_COLS]


def _from_vnstock(ticker: str, start: str, end: str | None) -> pd.DataFrame:
    """Pull daily history via vnstock. Falls back gracefully if API changes."""
    # Silence vnstock's chatty stdout/stderr (Vietnamese strings break cp1252).
    buf_out, buf_err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            from vnstock import Vnstock  # vnstock >= 3
            stock = Vnstock().stock(symbol=ticker, source="VCI")
            df = stock.quote.history(start=start, end=end or "2099-12-31", interval="1D")
    except Exception as e:
        # Try TCBS as a secondary source before giving up.
        try:
            with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
                from vnstock import Vnstock
                stock = Vnstock().stock(symbol=ticker, source="TCBS")
                df = stock.quote.history(start=start, end=end or "2099-12-31", interval="1D")
        except Exception as e2:
            log.warning(f"vnstock failed for {ticker}: {e2}")
            return pd.DataFrame()
    return _normalise(df, ticker)


def _from_csv(ticker: str, raw_dir: Path) -> pd.DataFrame:
    p = raw_dir / f"{ticker}.csv"
    if not p.exists():
        return pd.DataFrame()
    return _normalise(pd.read_csv(p), ticker)


def load_ticker(ticker: str, settings: dict | None = None,
                source: str | None = None) -> pd.DataFrame:
    """Load one ticker. Tries configured source; falls back to CSV if vnstock fails."""
    settings = settings or load_settings()
    src = source or settings["data"]["source"]
    start = settings["data"]["start_date"]
    end = settings["data"]["end_date"]
    raw_dir = project_root() / settings["data"]["raw_dir"]
    ensure_dir(raw_dir)

    df = pd.DataFrame()
    if src == "vnstock":
        df = _from_vnstock(ticker, start, end)
        if df.empty:
            log.info(f"{ticker}: vnstock returned empty; trying CSV fallback at {raw_dir}")
            df = _from_csv(ticker, raw_dir)
    elif src == "csv":
        df = _from_csv(ticker, raw_dir)
    else:
        raise ValueError(f"Unknown data source: {src}")

    if df.empty:
        log.warning(f"{ticker}: no data loaded.")
        return df

    # Cache to processed dir for reproducibility
    if settings["data"].get("cache", True):
        out = project_root() / settings["data"]["processed_dir"]
        ensure_dir(out)
        df.to_csv(out / f"{ticker}.csv", index=False)
    return df


def load_universe(tickers: Iterable[str], settings: dict | None = None) -> pd.DataFrame:
    """Load all tickers into one long DataFrame."""
    frames = []
    for t in tickers:
        df = load_ticker(t, settings=settings)
        if not df.empty:
            frames.append(df)
    if not frames:
        raise RuntimeError("No data loaded for any ticker. Place CSV files in data/raw/ or check vnstock.")
    out = pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    log.info(f"Loaded {out['ticker'].nunique()} tickers, {len(out)} total rows.")
    return out


def to_wide(df_long: pd.DataFrame, field: str = "close") -> pd.DataFrame:
    """Pivot long -> wide (rows = date, cols = ticker)."""
    return df_long.pivot(index="date", columns="ticker", values=field).sort_index()
