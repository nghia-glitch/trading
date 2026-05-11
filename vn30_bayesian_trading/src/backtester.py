"""Walk-forward backtest with transaction costs and HOSE-style constraints.

Mechanics:
- Time loop runs over rebalance dates.
- At each rebalance date `t`:
    * fit the Bayesian model on data ending strictly before `t` (no leakage)
    * score all tickers using *t-1 close* features
    * pick top-K by posterior P(up), subject to risk/liquidity filters
    * rebalance to equal-weight (capped) at the next day's open or close
- Returns between rebalances are realised, costs applied on turnover.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .bayesian_model import (SIGNAL_COLS, NaiveBayesUp, active_signal_cols,
                              build_signals)
from .features import add_forward_return
from .risk import liquidity_ok, position_weights, volatility_ok
from .stochastic_models import annualised_vol
from .utils import TRADING_DAYS_PER_YEAR, get_logger

log = get_logger("backtester")


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trades: pd.DataFrame
    metrics: dict


def _metrics(equity: pd.Series, trades: pd.DataFrame) -> dict:
    eq = equity.dropna()
    if len(eq) < 2:
        return {}
    rets = eq.pct_change().dropna()
    total = float(eq.iloc[-1] / eq.iloc[0] - 1)
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    ann = float((1 + total) ** (1 / years) - 1)
    vol = float(rets.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
    sharpe = float(ann / vol) if vol > 0 else float("nan")
    dd = float((eq / eq.cummax() - 1).min())
    # Win rate is computed from each *position's* realised holding-period return,
    # not from a single end-of-period pnl, so e.g. holding 3 tickers over the
    # same window counts as 3 separate observations.
    if not trades.empty and "period_return" in trades.columns:
        win_rate = float((trades["period_return"] > 0).mean())
    else:
        win_rate = float("nan")
    return {
        "total_return": total,
        "annualised_return": ann,
        "volatility": vol,
        "sharpe": sharpe,
        "max_drawdown": dd,
        "n_positions": int(len(trades)),  # count of position-periods, not orders
        "win_rate": win_rate,
        "turnover": float(trades["delta_weight"].abs().sum()) if not trades.empty else 0.0,
        "avg_position_return": float(trades["period_return"].mean()) if not trades.empty else float("nan"),
    }


def _select_picks(snapshot: pd.DataFrame, model: NaiveBayesUp,
                  cfg: dict, *,
                  threshold_override: float | None = None,
                  ranking_mode: bool = False,
                  max_positions_override: int | None = None,
                  max_gross_exposure: float = 1.0) -> pd.DataFrame:
    """Apply Bayesian scoring + risk filters and return ranked picks with weights.

    Two modes:
      * threshold-only (default): require posterior_up >= threshold.
      * ranking_mode=True: always pick top K eligible names regardless of
        threshold (still subject to liquidity & volatility filters). Used by
        the regime layer in bull markets to avoid sitting in cash.

    `max_gross_exposure` lets the regime layer scale total weight down (e.g.
    0.4 in bear markets) so the strategy holds cash instead of being fully
    invested. Weights are scaled *after* sizing.
    """
    if snapshot.empty:
        return snapshot
    snapshot = snapshot.copy()
    snapshot["posterior_up"] = model.predict_proba(snapshot).values
    thr = (cfg["decision"]["buy_threshold"] if threshold_override is None
           else threshold_override)
    max_pos = (cfg["backtest"]["max_positions"] if max_positions_override is None
               else max_positions_override)

    keep = []
    for _, row in snapshot.iterrows():
        if not liquidity_ok(row, cfg["decision"]["min_avg_volume"]):
            continue
        if not volatility_ok(row, cfg["decision"]["max_vol_annualised"]):
            continue
        if not ranking_mode and row["posterior_up"] < thr:
            continue
        keep.append(row)
    if not keep:
        return pd.DataFrame(columns=snapshot.columns)
    picks = (pd.DataFrame(keep)
                 .sort_values("posterior_up", ascending=False))
    sized = position_weights(picks,
                             max_positions=max_pos,
                             max_weight=cfg["backtest"]["max_weight_per_stock"])
    if not sized.empty and max_gross_exposure < 1.0:
        sized = sized.copy()
        sized["weight"] = sized["weight"] * max_gross_exposure
    return sized


def _resolve_regime_params(cfg: dict, bench_uptrend: float | None) -> dict:
    """Translate the (uptrend? yes/no) flag at date t into the effective
    selection parameters used at this rebalance. If `regime` is disabled in
    settings, returns the plain defaults so behaviour is unchanged.
    """
    regime = cfg.get("regime", {}) or {}
    if not regime.get("enabled", False) or bench_uptrend is None:
        return {
            "threshold_override": None,
            "ranking_mode": False,
            "max_positions_override": None,
            "max_gross_exposure": 1.0,
            "regime_label": "off",
        }
    if bench_uptrend >= 0.5:  # uptrend
        return {
            "threshold_override": regime.get("bull_threshold", 0.55),
            "ranking_mode": bool(regime.get("bull_ranking", True)),
            "max_positions_override": regime.get("bull_max_positions"),
            "max_gross_exposure": float(regime.get("bull_max_exposure", 1.0)),
            "regime_label": "bull",
        }
    return {
        "threshold_override": regime.get("bear_threshold", 0.65),
        "ranking_mode": bool(regime.get("bear_ranking", False)),
        "max_positions_override": regime.get("bear_max_positions"),
        "max_gross_exposure": float(regime.get("bear_max_exposure", 0.4)),
        "regime_label": "bear",
    }


def _apply_persistence(
    new_weights: pd.Series,
    current_weights: pd.Series,
    entry_dates: dict,
    posteriors: pd.Series,
    t: pd.Timestamp,
    cfg: dict,
) -> pd.Series:
    """Reduce turnover churn via two mechanisms:

    1. Lock-in: keep positions held < min_holding_days (calendar) if the signal
       is still positive (posterior >= hold_lower). Prevents the model from
       selling a position just because a marginally better pick appeared.

    2. Hysteresis: only replace a current holding if a new candidate's posterior
       exceeds the current holding's posterior by >= position_replacement_min_edge.
       Stops A→B swaps where A=0.61 and B=0.62.

    Returns adjusted equal-weight Series (same interface as _select_picks output).
    """
    min_hold = int(cfg["backtest"].get("min_holding_days", 0))
    min_edge = float(cfg["backtest"].get("position_replacement_min_edge", 0.0))
    if min_hold == 0 and min_edge == 0.0:
        return new_weights

    hold_lower = float(cfg["decision"].get("hold_lower", 0.45))
    max_pos = int(cfg["backtest"]["max_positions"])
    max_w = float(cfg["backtest"]["max_weight_per_stock"])

    def post(tk: str) -> float:
        return float(posteriors.get(tk, 0.0))

    # --- Lock-in rule ---
    # Force-keep positions that are too young to exit (unless signal collapsed).
    locked: set[str] = set()
    for tk in current_weights.index:
        if post(tk) < hold_lower:
            continue  # signal clearly deteriorated; allow exit
        days = (t - pd.Timestamp(entry_dates.get(tk, t))).days
        if days < min_hold:
            locked.add(tk)

    # --- Hysteresis rule ---
    # Keep non-locked current holdings unless a new pick clearly beats them.
    kept: set[str] = set()
    if min_edge > 0:
        for tk in current_weights.index:
            if tk in locked:
                continue
            if post(tk) < hold_lower:
                continue  # clear sell signal
            best_new = max(
                (post(nk) for nk in new_weights.index
                 if nk not in locked and nk not in kept and nk != tk),
                default=0.0,
            )
            if best_new - post(tk) < min_edge:
                kept.add(tk)

    # --- Build final portfolio ---
    final: list[str] = list(locked) + [tk for tk in kept if tk not in locked]
    slots = max_pos - len(final)
    for tk in sorted(new_weights.index, key=lambda x: -post(x)):
        if slots <= 0:
            break
        if tk in locked or tk in kept:
            continue
        final.append(tk)
        slots -= 1

    if not final:
        return new_weights  # safety fallback

    eq_w = min(1.0 / len(final), max_w)
    return pd.Series({tk: eq_w for tk in final})


def walk_forward_backtest(features_df: pd.DataFrame, cfg: dict) -> BacktestResult:
    """Run a walk-forward backtest. features_df must include OHLCV + features
    + binary signals + forward-return label.

    Implementation note: we rebalance every `rebalance_days` business days.
    Between rebalances, portfolio return = sum(weight * realised daily return).
    Transaction costs are charged on the change in weights at each rebalance.
    """
    df = features_df.sort_values(["date", "ticker"]).copy()
    # Build signals once -- columns are needed for both fitting and scoring.
    df = build_signals(df, settings=cfg)

    dates = sorted(df["date"].unique())
    if not dates:
        raise ValueError("No data to backtest.")

    train_days = cfg["backtest"]["train_years"] * TRADING_DAYS_PER_YEAR
    rebal_step = cfg["backtest"]["rebalance_days"]
    cost_bps = cfg["backtest"]["transaction_cost_bps"] + cfg["backtest"]["slippage_bps"]
    cost_rate = cost_bps / 10_000.0

    start_idx = train_days
    if start_idx >= len(dates):
        raise ValueError(f"Not enough history: have {len(dates)} days, need {train_days}.")

    daily_returns = (df.pivot(index="date", columns="ticker", values="ret_1")
                       .sort_index().fillna(0))

    equity = pd.Series(dtype=float)
    cur_equity = float(cfg["backtest"]["initial_capital"])
    weights = pd.Series(dtype=float)   # ticker -> weight
    entry_dates: dict[str, pd.Timestamp] = {}  # ticker -> rebalance date first entered
    trade_log = []
    total_cost_paid = 0.0
    regime_log = []  # one row per rebalance: regime label + exposure used

    # If a benchmark uptrend flag is present, build a date -> uptrend map.
    if "bench_uptrend" in df.columns:
        bench_flag = (df.groupby("date")["bench_uptrend"].first()
                      .reindex(dates).astype(float))
    else:
        bench_flag = pd.Series(index=dates, dtype=float)

    rebal_dates = dates[start_idx::rebal_step]
    for i, t in enumerate(rebal_dates):
        # Fit on data strictly before t to avoid look-ahead.
        train = df[df["date"] < t]
        snap = df[df["date"] == t]
        # We need the forward-return label to train. add_forward_return was applied
        # by the caller; rows near `t` will have NaN labels and get dropped.
        model = NaiveBayesUp(
            alpha=cfg["bayesian"]["laplace_smoothing"],
            signal_cols=active_signal_cols(cfg),
        ).fit(train)

        regime_params = _resolve_regime_params(
            cfg, bench_flag.get(t, None) if not pd.isna(bench_flag.get(t, None)) else None)
        picks = _select_picks(
            snap, model, cfg,
            threshold_override=regime_params["threshold_override"],
            ranking_mode=regime_params["ranking_mode"],
            max_positions_override=regime_params["max_positions_override"],
            max_gross_exposure=regime_params["max_gross_exposure"],
        )
        new_weights = (picks.set_index("ticker")["weight"]
                       if not picks.empty else pd.Series(dtype=float))

        # Score ALL tickers in the snapshot so persistence rules can compare
        # current holdings vs new candidates even when the holding fell below
        # the buy threshold (it might still deserve to stay via lock-in/hysteresis).
        if not snap.empty:
            snap_all = snap.copy()
            snap_all["posterior_up"] = model.predict_proba(snap_all).values
            posteriors = snap_all.set_index("ticker")["posterior_up"]
        else:
            posteriors = pd.Series(dtype=float)

        new_weights = _apply_persistence(
            new_weights, weights, entry_dates, posteriors,
            pd.Timestamp(t), cfg,
        )
        regime_log.append({
            "date": t, "regime": regime_params["regime_label"],
            "gross_exposure": float(new_weights.sum()),
            "n_holdings": int(len(new_weights)),
        })

        # Charge cost on |delta weights|
        all_tickers = weights.index.union(new_weights.index)
        delta = (new_weights.reindex(all_tickers, fill_value=0)
                 - weights.reindex(all_tickers, fill_value=0)).abs()
        cost = float(delta.sum() * cost_rate * cur_equity)
        total_cost_paid += cost
        equity_before_period = cur_equity - cost
        cur_equity = equity_before_period

        # Realise returns from t to next rebalance date.
        next_t = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else dates[-1]
        period = daily_returns.loc[(daily_returns.index > t) & (daily_returns.index <= next_t)]
        for d, row in period.iterrows():
            port_ret = float((row.reindex(new_weights.index, fill_value=0) * new_weights).sum())
            cur_equity *= (1 + port_ret)
            equity.loc[d] = cur_equity

        # Trade log: one row per holding *position* (a ticker held over the
        # rebalance period). period_return is the realised compounded return
        # of that single ticker between t and next_t; pnl is computed from
        # the capital actually allocated to it at the start of the period.
        for tk, w in new_weights.items():
            prev_w = float(weights.get(tk, 0.0))
            tk_rets = period.get(tk)
            if tk_rets is None or len(tk_rets) == 0:
                period_ret = 0.0
            else:
                period_ret = float((1.0 + tk_rets).prod() - 1.0)
            capital_alloc = float(w * equity_before_period)
            trade_log.append({
                "entry_date": t,
                "exit_date": next_t,
                "ticker": tk,
                "weight": float(w),
                "delta_weight": float(w - prev_w),
                "capital_allocated": capital_alloc,
                "period_return": period_ret,
                "pnl": float(capital_alloc * period_ret),
                "n_days_held": int(len(tk_rets)) if tk_rets is not None else 0,
            })
        # Preserve entry date for held positions; set today for new ones.
        entry_dates = {tk: entry_dates.get(tk, pd.Timestamp(t))
                       for tk in new_weights.index}
        weights = new_weights

    equity = equity.sort_index()
    trades = pd.DataFrame(trade_log)
    metrics = _metrics(equity, trades)
    metrics["total_cost_paid"] = float(total_cost_paid)
    metrics["avg_gross_exposure"] = (
        float(pd.DataFrame(regime_log)["gross_exposure"].mean()) if regime_log else 0.0)
    return BacktestResult(equity_curve=equity, trades=trades, metrics=metrics)


def parameter_sweep(features_df: pd.DataFrame, base_cfg: dict,
                    benchmark_equity: pd.Series,
                    rebalance_days_list: list[int],
                    buy_threshold_list: list[float],
                    max_positions_list: list[int]) -> pd.DataFrame:
    """Grid search over (rebalance_days, buy_threshold, max_positions).

    For each combo, reports the metrics requested for ranking *robustness*,
    not just raw return:
      - total/annualised return, Sharpe, max drawdown
      - turnover, total_cost_paid (so we can see what costs are doing)
      - excess return over benchmark
      - n_years_beating_benchmark, total_years (yearly excess > 0 count)
    """
    rows = []
    for rd in rebalance_days_list:
        for thr in buy_threshold_list:
            for mp in max_positions_list:
                cfg = {
                    **base_cfg,
                    "backtest": {**base_cfg["backtest"],
                                 "rebalance_days": int(rd),
                                 "max_positions": int(mp)},
                    "decision": {**base_cfg["decision"],
                                 "buy_threshold": float(thr)},
                }
                try:
                    res = walk_forward_backtest(features_df, cfg)
                except Exception as e:  # don't let one combo kill the sweep
                    log.warning(f"sweep skipped rd={rd},thr={thr},mp={mp}: {e}")
                    continue
                yearly = yearly_performance(res.equity_curve, benchmark_equity)
                n_years = int(len(yearly))
                n_beat = int((yearly["excess_return"] > 0).sum()) if n_years else 0
                bench_aligned = benchmark_equity.reindex(res.equity_curve.index).ffill()
                bench_total = (float(bench_aligned.iloc[-1] / bench_aligned.iloc[0] - 1)
                               if len(bench_aligned.dropna()) >= 2 else float("nan"))
                m = res.metrics
                rows.append({
                    "rebalance_days": rd,
                    "buy_threshold": thr,
                    "max_positions": mp,
                    "total_return": m.get("total_return"),
                    "annualised_return": m.get("annualised_return"),
                    "sharpe": m.get("sharpe"),
                    "max_drawdown": m.get("max_drawdown"),
                    "turnover": m.get("turnover"),
                    "total_cost_paid": m.get("total_cost_paid"),
                    "win_rate": m.get("win_rate"),
                    "avg_gross_exposure": m.get("avg_gross_exposure"),
                    "benchmark_total_return": bench_total,
                    "excess_return": (m.get("total_return") - bench_total)
                                       if (m.get("total_return") is not None
                                           and bench_total == bench_total) else float("nan"),
                    "n_years_total": n_years,
                    "n_years_beating_benchmark": n_beat,
                })
    return pd.DataFrame(rows)


def cost_sensitivity(features_df: pd.DataFrame, base_cfg: dict,
                     cost_bps_list: list[int] | None = None) -> pd.DataFrame:
    """Run the backtest across several round-trip cost assumptions.

    Costs are interpreted as *total* bps applied to |delta weights| per
    rebalance (transaction + slippage combined). The original split between
    `transaction_cost_bps` and `slippage_bps` is preserved here only as a
    convention -- what actually matters is the total.
    """
    cost_bps_list = cost_bps_list or [0, 10, 25, 50, 100]
    rows = []
    for total_bps in cost_bps_list:
        cfg = {**base_cfg, "backtest": {**base_cfg["backtest"]}}
        # Put it all on transaction_cost_bps so slippage doesn't double-count.
        cfg["backtest"]["transaction_cost_bps"] = int(total_bps)
        cfg["backtest"]["slippage_bps"] = 0
        res = walk_forward_backtest(features_df, cfg)
        m = res.metrics
        rows.append({
            "cost_bps_total": total_bps,
            "total_return": m.get("total_return"),
            "annualised_return": m.get("annualised_return"),
            "volatility": m.get("volatility"),
            "sharpe": m.get("sharpe"),
            "max_drawdown": m.get("max_drawdown"),
            "win_rate": m.get("win_rate"),
            "turnover": m.get("turnover"),
            "n_positions": m.get("n_positions"),
        })
    return pd.DataFrame(rows)


def buy_and_hold_benchmark(daily_returns: pd.DataFrame,
                           initial_capital: float = 1_000_000_000) -> pd.Series:
    """Equal-weight buy-and-hold across all tickers for comparison."""
    rets = daily_returns.fillna(0).mean(axis=1)  # equal-weight portfolio
    eq = (1 + rets).cumprod() * initial_capital
    return eq


def load_official_benchmark(path: str | Path) -> pd.Series:
    """Load an official benchmark index (e.g. VN30, VN-Index) from a CSV with
    at least `date` and `close` columns. Returns a Series indexed by date.

    Returns an empty Series if the file is missing or malformed -- callers
    should treat that as "fall back to equal-weight loaded".
    """
    p = Path(path)
    if not p.is_absolute():
        from .utils import project_root
        p = project_root() / p
    if not p.exists():
        return pd.Series(dtype=float)
    try:
        df = pd.read_csv(p)
    except Exception as e:
        log.warning(f"Could not read benchmark CSV {p}: {e}")
        return pd.Series(dtype=float)
    df.columns = [c.lower().strip() for c in df.columns]
    if "date" not in df.columns or "close" not in df.columns:
        log.warning(f"Benchmark CSV {p} missing required columns 'date,close'. "
                    f"Got: {list(df.columns)}")
        return pd.Series(dtype=float)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["date", "close"]).sort_values("date")
    if df.empty:
        return pd.Series(dtype=float)
    s = pd.Series(df["close"].values, index=df["date"].values, name="benchmark")
    s.index.name = "date"
    return s


def select_benchmark(cfg: dict, daily_returns_wide: pd.DataFrame,
                     initial_capital: float) -> tuple[pd.Series, str, str, str | None]:
    """Resolve the configured benchmark to an equity curve.

    Returns:
        (equity_series, type_used, label, warning_or_none)

    type_used is the *effective* type after fallback. If the user asked for
    `official_index` but the file is missing, type_used falls back to
    `equal_weight_loaded` and a warning string is returned so the caller can
    surface it to the dashboard.
    """
    bcfg = cfg.get("benchmark", {}) or {}
    requested = (bcfg.get("type") or "equal_weight_loaded").strip()
    warning = None

    if requested == "official_index":
        official_path = bcfg.get("official_file", "")
        official = load_official_benchmark(official_path) if official_path else pd.Series(dtype=float)
        if not official.empty:
            # Rebase so the chart starts at `initial_capital` like the strategy.
            base = float(official.iloc[0])
            eq = (official / base) * initial_capital
            eq.name = "benchmark"
            eq.index.name = "date"
            return eq, "official_index", "Official VN30 / VN-Index", None
        warning = (f"Configured benchmark type 'official_index' but file "
                   f"'{official_path}' was not found or was malformed. "
                   f"Falling back to equal-weight loaded benchmark.")
        log.warning(warning)

    # Default / fallback path -- equal-weight buy-and-hold of loaded tickers.
    eq = buy_and_hold_benchmark(daily_returns_wide, initial_capital=initial_capital)
    eq.name = "benchmark"
    eq.index.name = "date"
    label = "Equal-weight loaded ticker benchmark"
    return eq, "equal_weight_loaded", label, warning


def build_metrics_payload(strategy_metrics: dict,
                          strategy_equity: pd.Series,
                          benchmark_equity: pd.Series,
                          benchmark_type: str,
                          benchmark_label: str,
                          benchmark_warning: str | None = None) -> dict:
    """Compose the structured metrics dict written to backtest_metrics.json.

    Emits both the new nested form (`strategy`, `benchmark`, `comparison`) and
    the legacy flat keys the dashboard already reads, so older outputs keep
    working without a version bump.
    """
    b_eq = benchmark_equity.reindex(strategy_equity.index).ffill()
    if not b_eq.empty and pd.notna(b_eq.iloc[0]) and b_eq.iloc[0] != 0:
        b_eq = b_eq / b_eq.iloc[0] * strategy_equity.iloc[0]
    bench_metrics_flat = equity_metrics(b_eq, label="benchmark")
    bench_metrics_clean = equity_metrics(b_eq, label="")  # un-prefixed
    cmp_flat = compare_to_benchmark(strategy_equity, b_eq)

    strategy_block = {
        k: strategy_metrics.get(k) for k in
        ("total_return", "annualised_return", "volatility", "sharpe",
         "max_drawdown", "win_rate", "turnover", "total_cost_paid",
         "avg_position_return", "avg_gross_exposure", "n_positions")
        if k in strategy_metrics
    }
    benchmark_block = {
        "type": benchmark_type,
        "label": benchmark_label,
        "is_official": benchmark_type == "official_index",
        "warning": benchmark_warning,
        **bench_metrics_clean,
    }
    comparison_block = {
        "excess_total_return": cmp_flat.get("excess_return"),
        "excess_annualised_return": cmp_flat.get("excess_annualised_return"),
        "excess_sharpe": (strategy_block.get("sharpe", float("nan"))
                          - bench_metrics_clean.get("sharpe", float("nan"))
                          if strategy_block.get("sharpe") is not None
                             and bench_metrics_clean.get("sharpe") is not None
                          else None),
        "drawdown_difference": cmp_flat.get("drawdown_gap"),
        "max_relative_drawdown_vs_benchmark": cmp_flat.get("max_relative_drawdown_vs_benchmark"),
    }
    return {
        # Nested form (new)
        "strategy": strategy_block,
        "benchmark": benchmark_block,
        "comparison": comparison_block,
        # Legacy flat keys kept for backward compatibility with the dashboard.
        **strategy_metrics,
        **bench_metrics_flat,
        **{k: v for k, v in cmp_flat.items()},
    }


def yearly_performance(strategy_equity: pd.Series,
                       benchmark_equity: pd.Series) -> pd.DataFrame:
    """Per-calendar-year total return for strategy, benchmark, and excess.

    Year return is computed as last-of-year / first-of-year - 1 from each
    equity curve (so partial first/last years are handled honestly).
    """
    def by_year(eq: pd.Series) -> pd.Series:
        eq = eq.dropna()
        if eq.empty:
            return pd.Series(dtype=float)
        eq.index = pd.to_datetime(eq.index)
        first = eq.groupby(eq.index.year).first()
        last = eq.groupby(eq.index.year).last()
        return last / first - 1

    s = by_year(strategy_equity).rename("strategy_return")
    b = by_year(benchmark_equity).rename("benchmark_return")
    out = pd.concat([s, b], axis=1).sort_index()
    # Drop years where either series has no data (e.g. benchmark starts later).
    out = out.dropna(how="any")
    out["excess_return"] = out["strategy_return"] - out["benchmark_return"]
    out["beat_benchmark"] = out["excess_return"] > 0
    out.index.name = "year"
    return out


def equity_metrics(equity: pd.Series, label: str = "") -> dict:
    """Compute total/annualised return, vol, Sharpe, max drawdown for any equity
    curve. Keyed with an optional label prefix so strategy and benchmark stats
    can sit side by side in the same JSON.
    """
    eq = equity.dropna()
    pref = f"{label}_" if label else ""
    if len(eq) < 2:
        return {pref + k: float("nan") for k in
                ("total_return", "annualised_return", "volatility",
                 "sharpe", "max_drawdown")}
    rets = eq.pct_change().dropna()
    total = float(eq.iloc[-1] / eq.iloc[0] - 1)
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    ann = float((1 + total) ** (1 / years) - 1)
    vol = float(rets.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
    sharpe = float(ann / vol) if vol > 0 else float("nan")
    dd = float((eq / eq.cummax() - 1).min())
    return {
        pref + "total_return": total,
        pref + "annualised_return": ann,
        pref + "volatility": vol,
        pref + "sharpe": sharpe,
        pref + "max_drawdown": dd,
    }


def compare_to_benchmark(strategy_equity: pd.Series,
                         benchmark_equity: pd.Series) -> dict:
    """Align strategy & benchmark on shared dates, then report comparison stats:
        excess_return        = strategy total return - benchmark total return
        excess_ann_return    = strategy annualised - benchmark annualised
        drawdown_gap         = strategy max DD - benchmark max DD  (more negative = worse)
        max_relative_drawdown = worst point of (strategy/benchmark) ratio drawdown
    """
    s = strategy_equity.dropna()
    b = benchmark_equity.reindex(s.index).ffill().dropna()
    s = s.reindex(b.index)
    if len(s) < 2 or len(b) < 2:
        return {}
    smet = equity_metrics(s, "")
    bmet = equity_metrics(b, "")
    # Drawdown of the strategy *relative to* the benchmark.
    ratio = s / s.iloc[0] / (b / b.iloc[0])
    rel_dd = float((ratio / ratio.cummax() - 1).min())
    return {
        "excess_return": smet["total_return"] - bmet["total_return"],
        "excess_annualised_return": smet["annualised_return"] - bmet["annualised_return"],
        "drawdown_gap": smet["max_drawdown"] - bmet["max_drawdown"],
        "max_relative_drawdown_vs_benchmark": rel_dd,
    }
