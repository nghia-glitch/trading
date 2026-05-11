"""Loader + formatting helpers for the Streamlit dashboard.

The dashboard never recomputes the model itself -- it reads CSV/JSON outputs
produced by `python main.py`. The only "active" helper is `run_pipeline()`,
which shells out to main.py so app.py never needs to know about model internals.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from .utils import project_root


# --- paths -----------------------------------------------------------------

def reports_dir() -> Path:
    return project_root() / "outputs" / "reports"


def charts_dir() -> Path:
    return project_root() / "outputs" / "charts"


def _safe_read_csv(path: Path, **kwargs) -> pd.DataFrame:
    """Return an empty frame if the file is missing or unreadable so the
    dashboard never crashes on a fresh checkout.
    """
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, **kwargs)
    except Exception:
        return pd.DataFrame()
    return df


# --- output loaders --------------------------------------------------------

def load_decision_report() -> pd.DataFrame:
    return _safe_read_csv(reports_dir() / "decision_report.csv")


def load_backtest_metrics() -> dict[str, Any]:
    p = reports_dir() / "backtest_metrics.json"
    if not p.exists():
        return {}
    try:
        with open(p, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def _load_series_csv(path: Path, name: str) -> pd.Series:
    """Load a date-indexed series from a 2-column CSV. The CSV is written from
    an unnamed pd.Series, so the date column reads back as 'Unnamed: 0' --
    that colon then breaks Altair's `field:type` shorthand parsing in
    st.line_chart. We force the index name to 'date' to avoid it.
    """
    df = _safe_read_csv(path)
    if df.empty:
        return pd.Series(dtype=float)
    date_col, val_col = df.columns[0], df.columns[-1]
    idx = pd.to_datetime(df[date_col], errors="coerce")
    idx.name = "date"
    s = pd.Series(df[val_col].values, index=idx, name=name)
    return s.dropna()


def load_equity_curve() -> pd.Series:
    return _load_series_csv(reports_dir() / "equity_curve.csv", "strategy")


def load_benchmark_equity_curve() -> pd.Series:
    return _load_series_csv(reports_dir() / "benchmark_equity_curve.csv", "benchmark")


def load_yearly_performance() -> pd.DataFrame:
    df = _safe_read_csv(reports_dir() / "yearly_performance.csv")
    if df.empty:
        return df
    # First column is the year index in the CSV.
    df = df.rename(columns={df.columns[0]: "year"})
    return df


def load_cost_sensitivity() -> pd.DataFrame:
    return _safe_read_csv(reports_dir() / "cost_sensitivity.csv")


def load_trades() -> pd.DataFrame:
    return _safe_read_csv(reports_dir() / "trades.csv")


def load_experiments() -> pd.DataFrame:
    return _safe_read_csv(reports_dir() / "experiments.csv")


# --- formatting ------------------------------------------------------------

def format_percent(x: Any, digits: int = 2) -> str:
    """Format a number as a percent string. Returns '-' for NaN/None/bad values."""
    if x is None:
        return "-"
    try:
        if pd.isna(x):
            return "-"
    except Exception:
        pass
    try:
        return f"{float(x) * 100:.{digits}f}%"
    except Exception:
        return "-"


def format_number(x: Any, digits: int = 2) -> str:
    if x is None:
        return "-"
    try:
        if pd.isna(x):
            return "-"
        return f"{float(x):,.{digits}f}"
    except Exception:
        return "-"


# --- pipeline runner -------------------------------------------------------

def run_pipeline(full_universe: bool = False, skip_backtest: bool = False,
                 benchmark_type: str | None = None,
                 timeout_sec: int = 900) -> tuple[bool, str]:
    """Run `python main.py [...]` in a subprocess. Returns (success, log_text).

    `benchmark_type`, if provided, is passed to main.py via the BENCHMARK_TYPE
    env var so the user can flip benchmarks from the dashboard without
    touching settings.yaml.

    A subprocess is the safest integration point: Streamlit's session state
    stays clean, vnstock's noisy stdout doesn't leak into the UI, and any crash
    in main.py is surfaced as a non-zero exit code rather than killing the app.
    """
    import os as _os
    cmd = [sys.executable, "main.py"]
    if full_universe:
        cmd.append("--full")
    if skip_backtest:
        cmd.append("--skip-backtest")
    env = {**_os.environ, "PYTHONIOENCODING": "utf-8"}
    if benchmark_type in ("equal_weight_loaded", "official_index"):
        env["BENCHMARK_TYPE"] = benchmark_type
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(project_root()),
            capture_output=True, text=True,
            timeout=timeout_sec,
            env=env,
        )
        ok = proc.returncode == 0
        out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        if not ok:
            out = f"[exit code {proc.returncode}]\n" + out
        return ok, out
    except subprocess.TimeoutExpired:
        return False, f"Pipeline timed out after {timeout_sec} seconds."
    except Exception as e:
        return False, f"Failed to launch pipeline: {e}"
