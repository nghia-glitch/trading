"""Sanity checks for the MVP. Run before trusting any backtest number.

Checks performed:
  1. fwd_up is NaN exactly where fwd_ret is NaN (no silent "down" mislabelling).
  2. fwd_ret at date t depends only on prices strictly *after* t.
  3. Features at date t do not change when future rows are perturbed
     (look-ahead leakage detector).
  4. Binary signals at date t do not change when future rows are perturbed.

Exit code: 0 if all checks pass, 1 otherwise.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.backtester import select_benchmark
from src.bayesian_model import (ALL_TECHNICAL_SIGNAL_COLS, SIGNAL_COLS,
                                  build_signals)
from src.data_loader import load_universe, to_wide
from src.features import (add_benchmark_trend, add_forward_return,
                          build_features)
from src.utils import get_logger, load_settings, load_tickers

VALID_BENCHMARK_TYPES = {"equal_weight_loaded", "official_index"}

log = get_logger("validate")


def _fail(msg: str) -> None:
    log.error("FAIL: " + msg)


def check_fwd_label_nan(df: pd.DataFrame) -> bool:
    """fwd_up must be NaN exactly where fwd_ret is NaN."""
    nan_ret = df["fwd_ret"].isna()
    nan_up = df["fwd_up"].isna()
    ok = bool((nan_ret == nan_up).all())
    if not ok:
        n_bad = int((nan_ret != nan_up).sum())
        _fail(f"fwd_up NaN mask disagrees with fwd_ret on {n_bad} rows.")
    else:
        log.info(f"[1] fwd_up NaN aligned with fwd_ret ({int(nan_ret.sum())} NaN rows).")
    return ok


def check_fwd_uses_future_only(df: pd.DataFrame, horizon: int) -> bool:
    """For each ticker, fwd_ret[t] must equal close[t+H]/close[t] - 1."""
    ok = True
    for tk, g in df.groupby("ticker"):
        g = g.sort_values("date").reset_index(drop=True)
        expected = g["close"].shift(-horizon) / g["close"] - 1
        # Compare on rows where both are defined.
        mask = ~(expected.isna() | g["fwd_ret"].isna())
        diff = (expected[mask] - g["fwd_ret"][mask]).abs()
        if (diff > 1e-10).any():
            _fail(f"{tk}: fwd_ret disagrees with close[t+H]/close[t]-1 "
                  f"(max diff {float(diff.max()):.2e}).")
            ok = False
    if ok:
        log.info(f"[2] fwd_ret = close[t+{horizon}]/close[t]-1 verified per ticker.")
    return ok


def check_no_feature_leakage(df_long: pd.DataFrame, settings: dict) -> bool:
    """Perturb the *last 30 rows* of one ticker and confirm earlier features
    are unchanged. If a feature peeks at future data, it'll move.
    """
    ticker = df_long["ticker"].iloc[0]
    base = df_long.copy()
    perturbed = df_long.copy()
    mask = perturbed["ticker"] == ticker
    # Take the latest 30 dates of this ticker
    tk_dates = perturbed.loc[mask, "date"].sort_values().tail(30).tolist()
    pmask = mask & perturbed["date"].isin(tk_dates)
    perturbed.loc[pmask, ["open", "high", "low", "close"]] *= 10
    perturbed.loc[pmask, "volume"] *= 50

    f_base = build_features(base, settings)
    f_pert = build_features(perturbed, settings)

    cutoff = min(tk_dates)
    past_base = f_base[(f_base["ticker"] == ticker) & (f_base["date"] < cutoff)]
    past_pert = f_pert[(f_pert["ticker"] == ticker) & (f_pert["date"] < cutoff)]

    feat_cols = [c for c in past_base.columns
                 if c not in ("ticker", "date", "open", "high", "low", "close", "volume")]
    diffs = []
    for c in feat_cols:
        a = past_base[c].reset_index(drop=True).fillna(-9e9)
        b = past_pert[c].reset_index(drop=True).fillna(-9e9)
        if not np.allclose(a, b, equal_nan=False):
            diffs.append(c)
    if diffs:
        _fail(f"Look-ahead leakage in features: {diffs}")
        return False
    log.info(f"[3] No feature leakage (perturbing last 30 rows of {ticker} "
             f"left {len(feat_cols)} feature columns unchanged on past rows).")
    return True


def check_no_signal_leakage(df_long: pd.DataFrame, settings: dict) -> bool:
    """Same perturbation idea, applied to the binary signal columns."""
    ticker = df_long["ticker"].iloc[0]
    base = df_long.copy()
    pert = df_long.copy()
    mask = pert["ticker"] == ticker
    tk_dates = pert.loc[mask, "date"].sort_values().tail(30).tolist()
    pmask = mask & pert["date"].isin(tk_dates)
    pert.loc[pmask, ["open", "high", "low", "close"]] *= 10
    pert.loc[pmask, "volume"] *= 50

    sb = build_signals(build_features(base, settings), settings=settings)
    sp = build_signals(build_features(pert, settings), settings=settings)
    cutoff = min(tk_dates)
    sb_past = sb[(sb["ticker"] == ticker) & (sb["date"] < cutoff)]
    sp_past = sp[(sp["ticker"] == ticker) & (sp["date"] < cutoff)]
    # Check baseline signals AND all technical-analysis signals -- we want to
    # know if any of the new RSI/MACD/BB/S-R signals leak even if they're not
    # currently enabled in settings.
    all_sigs = list(SIGNAL_COLS) + list(ALL_TECHNICAL_SIGNAL_COLS)
    diffs = []
    for c in all_sigs:
        if c not in sb_past.columns or c not in sp_past.columns:
            continue
        a = sb_past[c].reset_index(drop=True).fillna(-1)
        b = sp_past[c].reset_index(drop=True).fillna(-1)
        if not (a == b).all():
            diffs.append(c)
    if diffs:
        _fail(f"Look-ahead leakage in signals: {diffs}")
        return False
    log.info(f"[4] No signal leakage on {len(all_sigs)} signal columns "
             f"(baseline + technical).")
    return True


def check_benchmark_config(settings: dict, df: pd.DataFrame) -> bool:
    """Benchmark settings sanity checks:
      - type is one of the allowed values
      - if `official_index`: file exists and has date,close columns
      - the resolved benchmark equity curve is non-empty
      - benchmark dates overlap at least 80% of the loaded data's date range
    """
    bcfg = settings.get("benchmark", {}) or {}
    btype = (bcfg.get("type") or "equal_weight_loaded").strip()
    if btype not in VALID_BENCHMARK_TYPES:
        _fail(f"benchmark.type='{btype}' not in {sorted(VALID_BENCHMARK_TYPES)}.")
        return False

    daily_ret_wide = to_wide(df, "close").pct_change()
    initial = float(settings["backtest"]["initial_capital"])
    eq, type_used, label, warning = select_benchmark(settings, daily_ret_wide, initial)

    if btype == "official_index" and type_used != "official_index":
        _fail(f"benchmark.type='official_index' selected but resolver fell back: {warning}")
        return False

    if eq.empty:
        _fail("Resolved benchmark equity curve is empty.")
        return False

    # Coverage check: benchmark should cover most of the strategy date range.
    strat_dates = pd.to_datetime(df["date"].unique())
    strat_dates = pd.DatetimeIndex(strat_dates).sort_values()
    bench_dates = pd.DatetimeIndex(pd.to_datetime(eq.index)).sort_values()
    overlap = bench_dates.intersection(strat_dates)
    coverage = len(overlap) / max(len(strat_dates), 1)
    if coverage < 0.80:
        _fail(f"Benchmark dates overlap only {coverage:.1%} of strategy dates "
              f"(expected >=80%).")
        return False

    log.info(f"[5] benchmark type='{type_used}', label='{label}', "
             f"{len(eq)} rows, coverage={coverage:.1%}.")
    if warning:
        log.warning(warning)
    return True


def main() -> int:
    settings = load_settings()
    tickers = load_tickers()["mvp_subset"]
    log.info(f"Validating on {len(tickers)} tickers (MVP subset).")
    df = load_universe(tickers, settings=settings)
    feats = build_features(df, settings=settings)
    bench = df.pivot(index="date", columns="ticker", values="close").mean(axis=1)
    bench.name = "bench_close"
    feats = add_benchmark_trend(feats, bench,
                                ma_window=settings.get("signals", {}).get("bench_ma_window", 50))
    horizon = settings["bayesian"]["horizon_days"]
    feats = add_forward_return(feats, horizon=horizon)

    results = [
        check_fwd_label_nan(feats),
        check_fwd_uses_future_only(feats, horizon),
        check_no_feature_leakage(df, settings),
        check_no_signal_leakage(df, settings),
        check_benchmark_config(settings, df),
    ]
    if all(results):
        log.info("All validation checks PASSED.")
        return 0
    log.error("Validation FAILED.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
