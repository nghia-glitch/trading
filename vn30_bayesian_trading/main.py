"""End-to-end MVP entrypoint.

Steps:
  1. Load configured tickers from config/tickers.yaml (MVP subset by default).
  2. Pull daily OHLCV via vnstock, or fall back to CSV files in data/raw/.
  3. Build features and forward-return labels.
  4. Score every ticker today -> decision_report.csv
  5. Run walk-forward backtest -> equity & drawdown chart + metrics.json

Run:
    python main.py             # MVP subset
    python main.py --full      # full VN30 list
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from src.backtester import (build_metrics_payload, cost_sensitivity,
                             parameter_sweep, select_benchmark,
                             walk_forward_backtest, yearly_performance)
from src.calibration import calibration_table, plot_calibration_curve
from src.data_loader import load_universe, to_wide
from src.features import (add_benchmark_trend, add_forward_return,
                          build_features)
from src.report import (build_decision_table, plot_equity_and_drawdown,
                        save_decision_report)
from src.utils import (ensure_dir, get_logger, load_settings, load_tickers,
                       project_root)

log = get_logger("main")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true",
                   help="Use full VN30 list instead of MVP subset.")
    p.add_argument("--skip-backtest", action="store_true")
    p.add_argument("--sweep", action="store_true",
                   help="Run parameter sweep over rebal_days x threshold x max_positions.")
    p.add_argument("--calibration", action="store_true",
                   help="Run out-of-sample probability calibration analysis.")
    p.add_argument("--compare-threshold-vs-ranking", action="store_true",
                   help="Run both threshold-only and ranking-based strategies side by side.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_settings()
    # Allow the dashboard to override the benchmark type per-run without
    # editing settings.yaml. Only accepts the values the resolver knows about.
    bench_env = os.environ.get("BENCHMARK_TYPE", "").strip()
    if bench_env in ("equal_weight_loaded", "official_index"):
        settings.setdefault("benchmark", {})["type"] = bench_env
        log.info(f"BENCHMARK_TYPE env override -> benchmark.type='{bench_env}'")
    tickers_cfg = load_tickers()
    tickers = tickers_cfg["tickers"] if args.full else tickers_cfg["mvp_subset"]
    log.info(f"Using {len(tickers)} tickers: {tickers}")

    # 1. Load data
    df = load_universe(tickers, settings=settings)

    # 2. Features + benchmark trend + labels
    feats = build_features(df, settings=settings)
    # Equal-weight composite of loaded tickers as a market proxy. Computed only
    # from past+contemporaneous closes -- no future leakage.
    bench_series = to_wide(df, "close").mean(axis=1)
    bench_series.name = "bench_close"
    feats = add_benchmark_trend(
        feats, bench_series,
        ma_window=settings.get("signals", {}).get("bench_ma_window", 50),
    )
    feats = add_forward_return(feats, horizon=settings["bayesian"]["horizon_days"])

    # 3. Decision table for the latest date
    table = build_decision_table(feats, settings)
    out_csv = save_decision_report(table, project_root() / settings["output"]["reports_dir"])
    log.info(f"Decision report written: {out_csv}")
    log.info("\n" + table[["ticker", "close", "posterior_up", "vol_annualised",
                          "decision", "confidence"]].to_string(index=False))

    if args.skip_backtest:
        return

    # 4. Backtest
    log.info("Running walk-forward backtest...")
    result = walk_forward_backtest(feats, settings)

    # 5. Benchmark selection (official VN30 if configured & file present;
    #    otherwise equal-weight buy-and-hold of the loaded tickers)
    daily_ret_wide = to_wide(df, "close").pct_change()
    bench_eq_raw, bench_type, bench_label, bench_warning = select_benchmark(
        settings, daily_ret_wide, settings["backtest"]["initial_capital"])
    # Align benchmark to the strategy's date grid.
    # ffill propagates forward from the benchmark's first available date, so any
    # strategy dates *before* that date (e.g. 2009-2011 when using the official
    # VN30 index that only starts in 2012) remain NaN -- that is intentional.
    bench_eq_aligned = bench_eq_raw.reindex(result.equity_curve.index).ffill()
    # Rebase at the benchmark's first *valid* date (not necessarily iloc[0]).
    # Scale so that at that date the benchmark equals the strategy's equity,
    # giving a meaningful visual comparison even when they start at different times.
    first_valid_bench = bench_eq_aligned.first_valid_index()
    if first_valid_bench is not None and float(bench_eq_aligned[first_valid_bench]) != 0:
        strat_anchor = float(result.equity_curve.loc[first_valid_bench])
        bench_eq_aligned = (bench_eq_aligned
                            / float(bench_eq_aligned[first_valid_bench])
                            * strat_anchor)
    bench_eq_aligned.name = "benchmark"
    bench_eq_aligned.index.name = "date"

    all_metrics = build_metrics_payload(
        strategy_metrics=result.metrics,
        strategy_equity=result.equity_curve,
        benchmark_equity=bench_eq_aligned,
        benchmark_type=bench_type,
        benchmark_label=bench_label,
        benchmark_warning=bench_warning,
    )

    reports_dir = ensure_dir(project_root() / settings["output"]["reports_dir"])
    with open(reports_dir / "backtest_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    result.equity_curve.to_csv(reports_dir / "equity_curve.csv")
    bench_eq_aligned.to_csv(reports_dir / "benchmark_equity_curve.csv")
    result.trades.to_csv(reports_dir / "trades.csv", index=False)

    # If the chosen benchmark was the official index, also persist the unaligned
    # raw curve so downstream tools can see the original series.
    if bench_type == "official_index":
        bench_eq_raw.to_csv(reports_dir / "official_benchmark_equity_curve.csv")

    log.info(f"Benchmark used   : {bench_label} (type={bench_type})")
    if bench_warning:
        log.warning(bench_warning)
    log.info(f"Strategy metrics : {result.metrics}")
    log.info(f"Benchmark metrics: {all_metrics['benchmark']}")
    log.info(f"Comparison       : {all_metrics['comparison']}")

    # Yearly performance table (strategy vs benchmark, with excess return).
    # Clip both curves to the shared date range so years where only one series
    # has data (e.g. 2009-2011 before the official VN30 index starts) are excluded
    # rather than showing NaN benchmark values.
    bench_valid_start = bench_eq_aligned.first_valid_index()
    if bench_valid_start is not None:
        strat_for_yearly = result.equity_curve[result.equity_curve.index >= bench_valid_start]
        bench_for_yearly = bench_eq_aligned[bench_eq_aligned.index >= bench_valid_start]
    else:
        strat_for_yearly, bench_for_yearly = result.equity_curve, bench_eq_aligned
    yearly = yearly_performance(strat_for_yearly, bench_for_yearly)
    yearly.to_csv(reports_dir / "yearly_performance.csv")
    log.info("Yearly performance:\n" + yearly.to_string())

    # Cost sensitivity sweep -- helps tell whether the edge survives realistic
    # trading frictions. Re-uses the same features so it doesn't refit data.
    log.info("Running cost-sensitivity sweep...")
    sweep = cost_sensitivity(feats, settings, cost_bps_list=[0, 10, 25, 50, 100])
    sweep.to_csv(reports_dir / "cost_sensitivity.csv", index=False)
    log.info("Cost sensitivity (total bps -> Sharpe / total return):\n" +
             sweep[["cost_bps_total", "sharpe", "total_return",
                    "max_drawdown", "win_rate"]].to_string(index=False))

    chart = plot_equity_and_drawdown(
        result.equity_curve, bench_eq_aligned,
        project_root() / settings["output"]["charts_dir"])
    log.info(f"Chart saved: {chart}")

    # Optional: parameter sweep for robustness
    if args.sweep:
        log.info("Running parameter sweep (rebal_days x buy_threshold x max_positions)...")
        sweep_df = parameter_sweep(
            feats, settings, benchmark_equity=bench_eq_aligned,
            rebalance_days_list=[5, 10, 20, 40],
            buy_threshold_list=[0.55, 0.60, 0.65, 0.70],
            max_positions_list=[3, 5, 10],
        )
        sweep_df.to_csv(reports_dir / "parameter_sweep.csv", index=False)
        # Rank robustness: prefer combos with positive excess, decent Sharpe,
        # moderate drawdown, low turnover, AND >= half the years beating bench.
        ranked = sweep_df.copy()
        ranked["beat_ratio"] = ranked["n_years_beating_benchmark"] / ranked["n_years_total"].replace(0, 1)
        ranked = ranked.sort_values(
            ["excess_return", "sharpe", "beat_ratio", "max_drawdown"],
            ascending=[False, False, False, False])
        log.info("Top 10 sweep combos by excess_return + Sharpe:\n" +
                 ranked[["rebalance_days", "buy_threshold", "max_positions",
                         "total_return", "sharpe", "max_drawdown", "turnover",
                         "total_cost_paid", "excess_return",
                         "n_years_beating_benchmark", "n_years_total"]]
                 .head(10).to_string(index=False))

    # Optional: threshold-only vs ranking-based head-to-head
    if args.compare_threshold_vs_ranking:
        log.info("Comparing threshold-only vs ranking strategy...")
        # Threshold-only: turn the regime layer off entirely.
        cfg_th = {**settings, "regime": {**settings.get("regime", {}), "enabled": False}}
        # Ranking-based: regime layer on (it already uses ranking in bull markets).
        cfg_rk = {**settings, "regime": {**settings.get("regime", {}), "enabled": True}}
        res_th = walk_forward_backtest(feats, cfg_th)
        res_rk = walk_forward_backtest(feats, cfg_rk)
        comp_rows = []
        for name, res in [("threshold_only", res_th), ("ranking_regime", res_rk)]:
            m = res.metrics
            yearly = yearly_performance(res.equity_curve, bench_eq_aligned)
            comp_rows.append({
                "variant": name,
                "total_return": m.get("total_return"),
                "annualised_return": m.get("annualised_return"),
                "sharpe": m.get("sharpe"),
                "max_drawdown": m.get("max_drawdown"),
                "turnover": m.get("turnover"),
                "total_cost_paid": m.get("total_cost_paid"),
                "avg_gross_exposure": m.get("avg_gross_exposure"),
                "win_rate": m.get("win_rate"),
                "n_years_beating_benchmark": int((yearly["excess_return"] > 0).sum()),
                "n_years_total": int(len(yearly)),
            })
        comp_df = pd.DataFrame(comp_rows)
        comp_df.to_csv(reports_dir / "threshold_vs_ranking.csv", index=False)
        log.info("Threshold vs Ranking:\n" + comp_df.to_string(index=False))

    # Optional: probability calibration
    if args.calibration:
        log.info("Running calibration analysis (walk-forward, refit annually)...")
        calib = calibration_table(feats, settings, refit_every_days=252)
        calib.to_csv(reports_dir / "probability_calibration.csv", index=False)
        log.info("Calibration table:\n" + calib.to_string(index=False))
        chart2 = plot_calibration_curve(calib, project_root() / settings["output"]["charts_dir"])
        log.info(f"Calibration chart saved: {chart2}")

    log.info("Done. This is research output only -- NOT financial advice.")


if __name__ == "__main__":
    main()
