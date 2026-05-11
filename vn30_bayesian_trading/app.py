"""Streamlit dashboard for the VN30 Bayesian Trading Decision Assistant.

This is a *read-only research dashboard*. It does not place orders, does not
talk to a broker, and does not contain any model logic of its own -- it loads
artifacts produced by `python main.py` and lets the user re-run that pipeline
via a button.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.dashboard_helpers import (charts_dir, format_number, format_percent,
                                    load_backtest_metrics,
                                    load_benchmark_equity_curve,
                                    load_cost_sensitivity,
                                    load_decision_report, load_equity_curve,
                                    load_experiments, load_trades,
                                    load_yearly_performance, reports_dir,
                                    run_pipeline)

st.set_page_config(page_title="VN30 Bayesian Trading Assistant",
                   page_icon=None, layout="wide")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("VN30 Bayesian Trading Decision Assistant")
st.caption("Research dashboard for stochastic / Bayesian decision support.")
st.warning(
    "**Not financial advice. No real orders are placed.** "
    "This is a research and decision-support tool. All output reflects "
    "historical data and a simple Bayesian model -- it is not a recommendation "
    "to trade."
)


# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
st.sidebar.header("Controls")

full_universe = st.sidebar.checkbox("Use full VN30 universe", value=False)
skip_backtest = st.sidebar.checkbox("Skip backtest (faster)", value=False)

# Benchmark selector. Only offer "Official VN30 index" if the CSV is present;
# otherwise the run would fall back anyway and the warning would be misleading.
from src.utils import project_root  # local import to keep top of file tidy
official_csv = project_root() / "data" / "raw" / "VN30_INDEX.csv"
official_available = official_csv.exists()
bench_labels = ["Equal-weight loaded ticker benchmark"]
if official_available:
    bench_labels.append("Official VN30 index")
bench_choice = st.sidebar.radio(
    "Benchmark for next run",
    bench_labels,
    index=(1 if official_available else 0),
    help=("Official VN30 needs data/raw/VN30_INDEX.csv. "
          "Run `python fetch_official_benchmark.py` from the terminal to create it.")
    if not official_available else None,
)
benchmark_type_choice = ("official_index"
                         if bench_choice == "Official VN30 index"
                         else "equal_weight_loaded")
if not official_available:
    st.sidebar.caption(
        "Official VN30 CSV not found. Run "
        "`python fetch_official_benchmark.py` to enable that option."
    )

run_clicked = st.sidebar.button("Run latest scan", type="primary",
                                use_container_width=True)
refresh_clicked = st.sidebar.button("Refresh outputs",
                                    use_container_width=True)

st.sidebar.divider()
st.sidebar.subheader("Decision filters")
decision_filter = st.sidebar.selectbox(
    "Decision", ["All", "BUY", "HOLD", "AVOID", "REDUCE_RISK"], index=0)
min_posterior = st.sidebar.slider("Minimum posterior P(up)",
                                  0.0, 1.0, 0.0, 0.01)
max_vol = st.sidebar.slider("Maximum annualised volatility",
                            0.0, 2.0, 2.0, 0.05)
warnings_only = st.sidebar.checkbox("Show warning rows only", value=False)


# ---------------------------------------------------------------------------
# Run pipeline (if requested)
# ---------------------------------------------------------------------------
if run_clicked:
    with st.spinner(f"Running pipeline against `{benchmark_type_choice}` -- "
                    "this can take 1-3 minutes..."):
        ok, log_text = run_pipeline(full_universe=full_universe,
                                    skip_backtest=skip_backtest,
                                    benchmark_type=benchmark_type_choice)
    if ok:
        st.success("Pipeline finished successfully.")
        # Clear Streamlit's cache so the new files show up.
        st.cache_data.clear()
    else:
        st.error("Pipeline failed -- see log below.")
    with st.expander("Pipeline log", expanded=not ok):
        st.code(log_text or "(no output)", language="text")

if refresh_clicked:
    st.cache_data.clear()
    st.toast("Cached outputs cleared.")


# ---------------------------------------------------------------------------
# Cached loaders -- so flipping filters doesn't re-read CSV every time.
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _decisions() -> pd.DataFrame: return load_decision_report()
@st.cache_data(show_spinner=False)
def _metrics() -> dict: return load_backtest_metrics()
@st.cache_data(show_spinner=False)
def _equity(): return load_equity_curve()
@st.cache_data(show_spinner=False)
def _bench_equity(): return load_benchmark_equity_curve()
@st.cache_data(show_spinner=False)
def _yearly(): return load_yearly_performance()
@st.cache_data(show_spinner=False)
def _costs(): return load_cost_sensitivity()
@st.cache_data(show_spinner=False)
def _trades(): return load_trades()
@st.cache_data(show_spinner=False)
def _experiments(): return load_experiments()


decisions = _decisions()
metrics = _metrics()


# ---------------------------------------------------------------------------
# Summary cards (decision counts + averages)
# ---------------------------------------------------------------------------
st.header("Latest scan summary")
if decisions.empty:
    st.info("No decision report found. Click **Run latest scan** in the "
            "sidebar to generate one.")
else:
    counts = decisions["decision"].value_counts().to_dict() if "decision" in decisions.columns else {}
    cols = st.columns(7)
    cols[0].metric("BUY", counts.get("BUY", 0))
    cols[1].metric("HOLD", counts.get("HOLD", 0))
    cols[2].metric("AVOID", counts.get("AVOID", 0))
    cols[3].metric("REDUCE_RISK", counts.get("REDUCE_RISK", 0))
    if "posterior_up" in decisions.columns and not decisions.empty:
        top = decisions.sort_values("posterior_up", ascending=False).iloc[0]
        cols[4].metric("Top posterior", top["ticker"],
                       format_percent(top["posterior_up"]))
        cols[5].metric("Avg posterior",
                       format_percent(decisions["posterior_up"].mean()))
    if "vol_annualised" in decisions.columns:
        cols[6].metric("Avg vol (ann.)",
                       format_percent(decisions["vol_annualised"].mean()))


# ---------------------------------------------------------------------------
# Latest decision table (filtered)
# ---------------------------------------------------------------------------
st.header("Latest decisions")
if decisions.empty:
    st.info("Decision report is empty.")
else:
    view = decisions.copy()
    if decision_filter != "All" and "decision" in view.columns:
        view = view[view["decision"] == decision_filter]
    if "posterior_up" in view.columns:
        view = view[view["posterior_up"].fillna(0) >= min_posterior]
    if "vol_annualised" in view.columns:
        view = view[view["vol_annualised"].fillna(0) <= max_vol]
    if warnings_only and "warnings" in view.columns:
        view = view[view["warnings"].fillna("").astype(str).str.len() > 0]

    show_cols = [c for c in [
        "ticker", "date", "close", "expected_return_H", "posterior_up",
        "vol_annualised", "decision", "confidence", "top_reasons", "warnings"
    ] if c in view.columns]
    view = view[show_cols].sort_values("posterior_up", ascending=False) \
        if "posterior_up" in view.columns else view[show_cols]

    pct_cols = {c: "{:.2%}".format for c in
                ["expected_return_H", "posterior_up", "vol_annualised", "confidence"]
                if c in view.columns}
    st.dataframe(view.style.format(pct_cols), use_container_width=True)
    st.caption(f"{len(view)} of {len(decisions)} rows shown after filters.")


# ---------------------------------------------------------------------------
# Backtest metrics
# ---------------------------------------------------------------------------
st.header("Backtest performance")
if not metrics:
    st.info("No backtest metrics found. Run the pipeline without "
            "**Skip backtest** checked.")
else:
    strat_cols = st.columns(7)
    strat_cols[0].metric("Total return", format_percent(metrics.get("total_return")))
    strat_cols[1].metric("Annualised", format_percent(metrics.get("annualised_return")))
    strat_cols[2].metric("Volatility", format_percent(metrics.get("volatility")))
    strat_cols[3].metric("Sharpe", format_number(metrics.get("sharpe")))
    strat_cols[4].metric("Max drawdown", format_percent(metrics.get("max_drawdown")))
    strat_cols[5].metric("Win rate", format_percent(metrics.get("win_rate")))
    strat_cols[6].metric("Turnover", format_number(metrics.get("turnover"), digits=1))

    # Benchmark + comparison. Prefer the new nested form, fall back to flat
    # legacy keys so older backtest_metrics.json files still render.
    bench = metrics.get("benchmark", {}) or {}
    cmp_ = metrics.get("comparison", {}) or {}
    bench_total = bench.get("total_return", metrics.get("benchmark_total_return"))
    bench_ann = bench.get("annualised_return", metrics.get("benchmark_annualised_return"))
    bench_sharpe = bench.get("sharpe", metrics.get("benchmark_sharpe"))
    bench_dd = bench.get("max_drawdown", metrics.get("benchmark_max_drawdown"))
    excess_total = cmp_.get("excess_total_return", metrics.get("excess_return"))
    excess_ann = cmp_.get("excess_annualised_return",
                          metrics.get("excess_annualised_return"))

    if any(v is not None for v in (bench_total, bench_ann, bench_sharpe, bench_dd)):
        bench_label = bench.get("label", "Equal-weight loaded ticker benchmark")
        bench_type = bench.get("type", "equal_weight_loaded")
        bench_warn = bench.get("warning")

        st.subheader(f"vs {bench_label}")
        if bench_type == "equal_weight_loaded":
            st.info(
                "This benchmark is an equal-weight buy-and-hold portfolio of "
                "the **loaded tickers** -- it is **not the official VN30 "
                "index** and may contain survivorship bias if the current "
                "ticker list is used historically. To use an official index, "
                "drop a `date,close` CSV into `data/raw/VN30_INDEX.csv` and "
                "set `benchmark.type: official_index` in `config/settings.yaml`."
            )
        else:
            st.success("Benchmark: official index loaded from `data/raw/`.")
        if bench_warn:
            st.warning(bench_warn)

        b = st.columns(6)
        b[0].metric("Benchmark return", format_percent(bench_total))
        b[1].metric("Benchmark annualised", format_percent(bench_ann))
        b[2].metric("Benchmark Sharpe", format_number(bench_sharpe))
        b[3].metric("Benchmark max DD", format_percent(bench_dd))
        b[4].metric("Excess return", format_percent(excess_total))
        b[5].metric("Excess annualised", format_percent(excess_ann))


# ---------------------------------------------------------------------------
# Equity curve + drawdown
# ---------------------------------------------------------------------------
st.header("Equity curve")
equity = _equity()
bench_eq = _bench_equity()
if equity.empty:
    st.info("No equity curve available. Run the backtest first.")
else:
    bench_label_chart = (metrics.get("benchmark", {}) or {}).get(
        "label", "Equal-weight loaded ticker benchmark")
    eq_df = pd.DataFrame({"Strategy": equity})
    if not bench_eq.empty:
        aligned = bench_eq.reindex(equity.index).ffill()
        if not aligned.empty and pd.notna(aligned.iloc[0]) and aligned.iloc[0] != 0:
            aligned = aligned / aligned.iloc[0] * equity.iloc[0]
            eq_df[bench_label_chart] = aligned
    # Force clean names so Streamlit/Altair never re-interprets "Unnamed: 0"
    # (from an unnamed-series CSV round-trip) as a `field:type` shorthand.
    eq_df.index.name = "date"
    eq_df.columns = [str(c) for c in eq_df.columns]
    st.line_chart(eq_df)

    st.subheader("Drawdown")
    dd = equity / equity.cummax() - 1
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.fill_between(dd.index, dd.values, 0, color="red", alpha=0.35)
    ax.set_ylabel("Drawdown")
    ax.grid(alpha=0.3)
    st.pyplot(fig)


# ---------------------------------------------------------------------------
# Yearly performance
# ---------------------------------------------------------------------------
st.header("Yearly performance")
yearly = _yearly()
if yearly.empty:
    st.info("No yearly performance file found.")
else:
    HOLDOUT_YEAR = 2021  # years >= this are out-of-sample (never used for tuning)

    pct_cols = {c: "{:.2%}".format for c in
                ["strategy_return", "benchmark_return", "excess_return"]
                if c in yearly.columns}

    if "year" in yearly.columns:
        tuning = yearly[yearly["year"] < HOLDOUT_YEAR]
        holdout = yearly[yearly["year"] >= HOLDOUT_YEAR]
    else:
        tuning = yearly[yearly.index < HOLDOUT_YEAR]
        holdout = yearly[yearly.index >= HOLDOUT_YEAR]

    beat_col = "beat_benchmark" if "beat_benchmark" in yearly.columns else None

    def _beat_rate(df: pd.DataFrame) -> str:
        if beat_col and beat_col in df.columns and len(df):
            n = int(df[beat_col].sum())
            return f"{n}/{len(df)} years beat benchmark"
        return ""

    st.caption(
        "Years shown only where both strategy and benchmark have full-year data. "
        f"**Tuning period** (pre-{HOLDOUT_YEAR}): used for model design choices. "
        f"**Holdout period** ({HOLDOUT_YEAR}+): never seen during tuning — "
        "use this to judge whether the edge is real."
    )

    if not tuning.empty:
        st.subheader(f"Tuning period (pre-{HOLDOUT_YEAR})  —  {_beat_rate(tuning)}")
        st.dataframe(tuning.style.format(pct_cols), use_container_width=True)

    if not holdout.empty:
        st.subheader(f"Holdout period ({HOLDOUT_YEAR}+)  —  {_beat_rate(holdout)}")
        st.dataframe(holdout.style.format(pct_cols), use_container_width=True)

    if "excess_return" in yearly.columns and "year" in yearly.columns:
        bar = yearly.set_index("year")["excess_return"]
        st.bar_chart(bar)


# ---------------------------------------------------------------------------
# Cost sensitivity
# ---------------------------------------------------------------------------
st.header("Cost sensitivity")
costs = _costs()
if costs.empty:
    st.info("No cost sensitivity file found.")
else:
    keep = [c for c in ["cost_bps_total", "total_return", "sharpe",
                        "max_drawdown", "turnover", "win_rate"]
            if c in costs.columns]
    fmt = {}
    for c in ["total_return", "max_drawdown", "win_rate"]:
        if c in keep:
            fmt[c] = "{:.2%}".format
    for c in ["sharpe", "turnover"]:
        if c in keep:
            fmt[c] = "{:.2f}".format
    st.dataframe(costs[keep].style.format(fmt), use_container_width=True)
    if "cost_bps_total" in costs.columns and "sharpe" in costs.columns:
        chart_df = costs.set_index("cost_bps_total")[["sharpe"]]
        st.line_chart(chart_df)


# ---------------------------------------------------------------------------
# Model Experiments (TA signal-group ablations)
# ---------------------------------------------------------------------------
st.header("Model experiments")
experiments = _experiments()
if experiments.empty:
    st.info("No experiments file found. Run `python experiments.py` to compare "
            "baseline_v1 against variants that add RSI / MACD / Bollinger Bands / "
            "support-resistance signal groups.")
else:
    st.caption(
        "Each row is an independent walk-forward backtest. **baseline_v1** uses "
        "the 7 baseline signals; the other variants add one or more technical-"
        "analysis signal groups. **Technical indicators are treated as "
        "statistical signals for Bayesian testing, not as guaranteed buy/sell "
        "rules.**"
    )
    fmt = {}
    for c in ["total_return", "annualised_return", "max_drawdown",
              "win_rate", "excess_return_vs_benchmark",
              "excess_annualised_return"]:
        if c in experiments.columns:
            fmt[c] = "{:.2%}".format
    for c in ["sharpe", "excess_sharpe", "turnover", "calibration_mae",
              "avg_gross_exposure"]:
        if c in experiments.columns:
            fmt[c] = "{:.3f}".format

    show_cols = [c for c in [
        "variant", "total_return", "sharpe", "max_drawdown", "turnover",
        "excess_return_vs_benchmark", "excess_sharpe",
        "n_years_beating_benchmark", "n_years_total", "calibration_mae",
    ] if c in experiments.columns]
    st.dataframe(experiments[show_cols].style.format(fmt),
                 use_container_width=True)

    # Delta-vs-baseline view: which group actually helped?
    if "baseline_v1" in experiments["variant"].values:
        baseline_row = experiments[experiments["variant"] == "baseline_v1"].iloc[0]
        deltas = experiments.copy()
        for col in ["total_return", "sharpe", "max_drawdown", "turnover",
                    "excess_return_vs_benchmark", "calibration_mae"]:
            if col in deltas.columns:
                deltas[f"Δ_{col}"] = deltas[col] - baseline_row[col]
        st.subheader("Deltas vs baseline_v1")
        st.caption("Positive Δ in return/sharpe = improvement. "
                   "Negative Δ in turnover/calibration_mae/max_drawdown = improvement.")
        delta_cols = ["variant"] + [c for c in deltas.columns if c.startswith("Δ_")]
        delta_fmt = {}
        for c in delta_cols:
            if c.startswith("Δ_"):
                base = c[2:]
                if base in ("total_return", "max_drawdown",
                            "excess_return_vs_benchmark"):
                    delta_fmt[c] = "{:+.2%}".format
                else:
                    delta_fmt[c] = "{:+.3f}".format
        st.dataframe(deltas[delta_cols].style.format(delta_fmt),
                     use_container_width=True)


# ---------------------------------------------------------------------------
# Trades / positions
# ---------------------------------------------------------------------------
st.header("Recent positions")
trades = _trades()
if trades.empty:
    st.info("No trades file found.")
else:
    ticker_options = ["All"] + sorted(trades["ticker"].dropna().unique().tolist()) \
        if "ticker" in trades.columns else ["All"]
    sel_ticker = st.selectbox("Filter by ticker", ticker_options, index=0)
    view_tr = trades.copy()
    if sel_ticker != "All" and "ticker" in view_tr.columns:
        view_tr = view_tr[view_tr["ticker"] == sel_ticker]
    sort_col = "exit_date" if "exit_date" in view_tr.columns else view_tr.columns[0]
    view_tr = view_tr.sort_values(sort_col, ascending=False).head(200)
    fmt_tr = {}
    for c in ["period_return", "weight", "delta_weight"]:
        if c in view_tr.columns:
            fmt_tr[c] = "{:.2%}".format
    for c in ["pnl", "capital_allocated"]:
        if c in view_tr.columns:
            fmt_tr[c] = "{:,.0f}".format
    st.dataframe(view_tr.style.format(fmt_tr), use_container_width=True)


# ---------------------------------------------------------------------------
# Ticker detail
# ---------------------------------------------------------------------------
st.header("Ticker detail")
if decisions.empty or "ticker" not in decisions.columns:
    st.info("Run a scan to populate ticker details.")
else:
    sel = st.selectbox("Select ticker",
                       sorted(decisions["ticker"].dropna().unique().tolist()))
    row = decisions[decisions["ticker"] == sel].iloc[0].to_dict() if sel else {}
    c1, c2, c3 = st.columns(3)
    c1.metric("Decision", row.get("decision", "-"))
    c1.metric("Latest close", format_number(row.get("close"), digits=2))
    c2.metric("Posterior P(up)", format_percent(row.get("posterior_up")))
    c2.metric("Expected return (H)", format_percent(row.get("expected_return_H")))
    c3.metric("Volatility (ann.)", format_percent(row.get("vol_annualised")))
    c3.metric("Confidence", format_percent(row.get("confidence")))
    reasons = row.get("top_reasons") or ""
    warns = row.get("warnings") or ""
    if reasons:
        st.markdown("**Top supporting signals:** " + str(reasons))
    if warns:
        st.markdown("**Warnings:** " + str(warns))
    # Show this ticker's trade history.
    if not trades.empty and "ticker" in trades.columns:
        st.subheader("Position history")
        tk_trades = trades[trades["ticker"] == sel].copy()
        if tk_trades.empty:
            st.caption("No trade records for this ticker.")
        else:
            sort_col = "exit_date" if "exit_date" in tk_trades.columns else tk_trades.columns[0]
            tk_trades = tk_trades.sort_values(sort_col, ascending=False).head(50)
            fmt_tr = {}
            for c in ["period_return", "weight"]:
                if c in tk_trades.columns:
                    fmt_tr[c] = "{:.2%}".format
            for c in ["pnl", "capital_allocated"]:
                if c in tk_trades.columns:
                    fmt_tr[c] = "{:,.0f}".format
            st.dataframe(tk_trades.style.format(fmt_tr), use_container_width=True)


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    f"Reports directory: `{reports_dir()}` -- Charts directory: `{charts_dir()}`. "
    "Click **Run latest scan** to regenerate outputs."
)
