"""Ablation experiments for technical-analysis signal groups.

Builds the data + features ONCE, then runs a walk-forward backtest for each
variant by toggling `technical_signals.use_*` flags in a copy of settings.

Variants:
    - baseline_v1                (baseline 7 signals, no TA)
    - baseline_plus_rsi          (+ RSI signals)
    - baseline_plus_macd         (+ MACD signals)
    - baseline_plus_bollinger    (+ Bollinger Band signals)
    - baseline_plus_sr           (+ support / resistance signals)
    - technical_signals_v2       (baseline + ALL TA signal groups)

For each variant we report total/annualised return, Sharpe, max drawdown,
turnover, excess return vs the configured benchmark, excess Sharpe, years
beating benchmark, and a calibration error score (mean absolute calibration
error -- lower is better). Results go to:

    outputs/reports/experiments.csv
"""
from __future__ import annotations

import copy
import json
import sys

import numpy as np
import pandas as pd

from src.backtester import (compare_to_benchmark, equity_metrics,
                             select_benchmark, walk_forward_backtest,
                             yearly_performance)
from src.calibration import calibration_table
from src.data_loader import load_universe, to_wide
from src.features import (add_benchmark_trend, add_forward_return,
                          build_features)
from src.utils import (TRADING_DAYS_PER_YEAR, ensure_dir, get_logger,
                       load_settings, load_tickers, project_root)

log = get_logger("experiments")


# Each variant is a list of TA groups to enable on top of the 7 baseline signals.
VARIANTS = [
    ("baseline_v1",             []),
    ("baseline_plus_rsi",       ["use_rsi"]),
    ("baseline_plus_macd",      ["use_macd"]),
    ("baseline_plus_bollinger", ["use_bollinger"]),
    ("baseline_plus_sr",        ["use_support_resistance"]),
    ("technical_signals_v2",    ["use_rsi", "use_macd", "use_bollinger",
                                  "use_support_resistance"]),
]


def _variant_settings(base: dict, flags: list[str]) -> dict:
    """Return a deep-copied settings dict with the given TA flags enabled."""
    cfg = copy.deepcopy(base)
    tcfg = cfg.setdefault("technical_signals", {})
    if not flags:
        tcfg["enabled"] = False
        for k in ("use_rsi", "use_macd", "use_bollinger", "use_support_resistance"):
            tcfg[k] = False
        return cfg
    tcfg["enabled"] = True
    for k in ("use_rsi", "use_macd", "use_bollinger", "use_support_resistance"):
        tcfg[k] = (k in flags)
    return cfg


def _calibration_error(calib: pd.DataFrame) -> float:
    """Mean absolute calibration error across populated buckets (lower = better).

    A perfectly calibrated model has |midpoint - realised_p_up| == 0 in every
    bucket. We weight by the number of observations so sparsely populated
    extreme buckets don't dominate.
    """
    if calib.empty or "realised_p_up" not in calib.columns:
        return float("nan")
    c = calib.dropna(subset=["realised_p_up"])
    if c.empty:
        return float("nan")
    err = (c["midpoint"] - c["realised_p_up"]).abs()
    w = c["n_obs"].clip(lower=1)
    return float((err * w).sum() / w.sum())


def run_one_variant(variant_name: str,
                    flags: list[str],
                    feats: pd.DataFrame,
                    base_settings: dict,
                    bench_eq_aligned: pd.Series,
                    run_calibration: bool = True) -> dict:
    """Run the backtest for a single variant and return a metrics row."""
    cfg = _variant_settings(base_settings, flags)
    log.info(f"--- Running variant: {variant_name} "
             f"(TA enabled={cfg['technical_signals']['enabled']}, flags={flags}) ---")

    result = walk_forward_backtest(feats, cfg)
    yearly = yearly_performance(result.equity_curve, bench_eq_aligned)
    bench_metrics = equity_metrics(
        bench_eq_aligned.reindex(result.equity_curve.index).ffill(), label="")
    cmp_ = compare_to_benchmark(result.equity_curve, bench_eq_aligned)

    calib_err = float("nan")
    if run_calibration:
        try:
            calib = calibration_table(feats, cfg, refit_every_days=252)
            calib_err = _calibration_error(calib)
        except Exception as e:
            log.warning(f"{variant_name}: calibration failed ({e}); skipping.")

    m = result.metrics
    return {
        "variant": variant_name,
        "ta_enabled": cfg["technical_signals"]["enabled"],
        "flags": ",".join(flags) if flags else "",
        "total_return": m.get("total_return"),
        "annualised_return": m.get("annualised_return"),
        "sharpe": m.get("sharpe"),
        "max_drawdown": m.get("max_drawdown"),
        "turnover": m.get("turnover"),
        "win_rate": m.get("win_rate"),
        "total_cost_paid": m.get("total_cost_paid"),
        "avg_gross_exposure": m.get("avg_gross_exposure"),
        "excess_return_vs_benchmark": cmp_.get("excess_return"),
        "excess_annualised_return": cmp_.get("excess_annualised_return"),
        "excess_sharpe": (m.get("sharpe") - bench_metrics.get("sharpe"))
                           if m.get("sharpe") is not None
                              and bench_metrics.get("sharpe") is not None
                           else None,
        "n_years_total": int(len(yearly)),
        "n_years_beating_benchmark": int((yearly["excess_return"] > 0).sum())
                                       if "excess_return" in yearly.columns else 0,
        "calibration_mae": calib_err,
    }


def main(skip_calibration: bool = False) -> int:
    settings = load_settings()
    tickers = load_tickers()["mvp_subset"]
    log.info(f"Loading data for {len(tickers)} tickers (MVP subset)...")
    df = load_universe(tickers, settings=settings)

    log.info("Building features (baseline + technical) once for all variants...")
    feats = build_features(df, settings=settings)
    bench_series = to_wide(df, "close").mean(axis=1)
    bench_series.name = "bench_close"
    feats = add_benchmark_trend(
        feats, bench_series,
        ma_window=settings.get("signals", {}).get("bench_ma_window", 50),
    )
    feats = add_forward_return(feats, horizon=settings["bayesian"]["horizon_days"])

    # Benchmark used for excess-return comparisons across all variants.
    daily_ret_wide = to_wide(df, "close").pct_change()
    bench_eq_raw, bench_type, bench_label, _ = select_benchmark(
        settings, daily_ret_wide, settings["backtest"]["initial_capital"])
    log.info(f"Benchmark for comparisons: {bench_label} ({bench_type})")

    # Rebase to a common starting capital so excess-return numbers are meaningful.
    first_valid = bench_eq_raw.first_valid_index()
    if first_valid is not None and float(bench_eq_raw[first_valid]) != 0:
        bench_eq = bench_eq_raw / float(bench_eq_raw[first_valid]) \
                   * settings["backtest"]["initial_capital"]
    else:
        bench_eq = bench_eq_raw
    bench_eq.name = "benchmark"
    bench_eq.index.name = "date"

    rows = []
    for name, flags in VARIANTS:
        rows.append(run_one_variant(
            name, flags, feats, settings, bench_eq,
            run_calibration=not skip_calibration,
        ))

    out = pd.DataFrame(rows)
    reports_dir = ensure_dir(project_root() / settings["output"]["reports_dir"])
    out_path = reports_dir / "experiments.csv"
    out.to_csv(out_path, index=False)
    log.info(f"Experiments saved -> {out_path}")
    log.info("Summary:\n" + out[[
        "variant", "total_return", "sharpe", "max_drawdown", "turnover",
        "excess_return_vs_benchmark", "excess_sharpe",
        "n_years_beating_benchmark", "n_years_total", "calibration_mae",
    ]].to_string(index=False))

    # Quick "which group helped most" verdict (vs baseline_v1).
    baseline = out[out["variant"] == "baseline_v1"].iloc[0]
    deltas = out.copy()
    deltas["d_total_return"] = deltas["total_return"] - baseline["total_return"]
    deltas["d_sharpe"] = deltas["sharpe"] - baseline["sharpe"]
    deltas["d_turnover"] = deltas["turnover"] - baseline["turnover"]
    deltas["d_calibration_mae"] = deltas["calibration_mae"] - baseline["calibration_mae"]
    log.info("Deltas vs baseline_v1:\n" + deltas[[
        "variant", "d_total_return", "d_sharpe", "d_turnover", "d_calibration_mae",
    ]].to_string(index=False))

    return 0


if __name__ == "__main__":
    skip = "--skip-calibration" in sys.argv
    sys.exit(main(skip_calibration=skip))
