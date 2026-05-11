# VN30 Bayesian Trading Decision Assistant

A **research / backtesting tool** for Vietnam's VN30 universe. It studies historical daily OHLCV data and outputs probabilistic decision support (Buy / Hold / Avoid / Reduce Risk) per ticker, with the reasoning and risk numbers behind each call.

> **This is NOT an auto-trading bot. It does not place real orders. It is not financial advice.**

## What it does

For every ticker in the configured universe, on the latest available day, the system estimates:

1. **Expected short-term return** (over `horizon_days`, default 5 trading days).
2. **Posterior probability of a positive return** `P(up | signals)` using a Naive Bayes model fit on each stock's history.
3. **Predicted volatility / risk** via GARCH(1,1), with rolling-vol fallback.
4. **Bayesian-updated confidence score** (how far the posterior moves from 50/50).
5. **Decision label**: BUY / HOLD / AVOID / REDUCE_RISK, plus the top signals supporting it and any warning flags.

A walk-forward backtest then evaluates how the decision rule would have performed historically, with transaction costs, slippage, position-size caps and the HOSE +/-7% daily price band assumption.

## Data

* **Primary source:** [`vnstock`](https://pypi.org/project/vnstock/) (HOSE daily OHLCV).
* **Fallback:** drop CSV files into `data/raw/<TICKER>.csv` with columns `date,ticker,open,high,low,close,volume`. The loader auto-detects them when vnstock is unavailable.
* **Benchmark:** equal-weighted VN30 buy-and-hold (using the same loaded tickers) -- swap in the official VN30 index if you have it.

The VN30 ticker list lives in [`config/tickers.yaml`](config/tickers.yaml). It is **not** hardcoded -- edit that file when HOSE rebalances the index.

## Quickstart

```bash
cd vn30_bayesian_trading
pip install -r requirements.txt
python main.py             # 10-ticker MVP subset
python main.py --full      # full VN30 list (slower)
```

Outputs land in:

* `outputs/reports/decision_report.csv` -- today's decision table.
* `outputs/reports/backtest_metrics.json` -- total return, Sharpe, max drawdown, win rate, etc.
* `outputs/reports/equity_curve.csv`, `trades.csv` -- raw backtest history.
* `outputs/charts/equity_drawdown.png` -- equity curve + drawdown chart.

## Benchmark

The strategy is compared against a configurable benchmark. Pick the type in `config/settings.yaml`:

```yaml
benchmark:
  type: "equal_weight_loaded"          # or "official_index"
  official_file: "data/raw/VN30_INDEX.csv"
```

**`equal_weight_loaded` (default)** — an equal-weight buy-and-hold portfolio of the *loaded* tickers. Useful as a sanity check ("could I have just held the same names?"), but:

- It is **not the official VN30 index**.
- It is equal-weighted, while VN30 is float-adjusted market-cap weighted.
- It can contain **survivorship bias** if the current `config/tickers.yaml` list (today's VN30 composition) is applied historically. Names that were in VN30 in the past but were demoted, and names that joined later, will be over- or under-represented.

**`official_index`** — drop a CSV at the configured path with at least `date` and `close` columns (other columns are ignored). The dashboard and reports then use that series. If the file is missing or malformed, the pipeline falls back to `equal_weight_loaded` and logs a warning that also surfaces in the dashboard.

A stricter, survivorship-clean comparison should use real VN30 / VN-Index history together with point-in-time index membership.

## Local Dashboard

A read-only Streamlit dashboard is included for browsing model outputs without going back into the terminal. It does not run trades, does not call brokers, and does not contain any new model logic -- it loads the same CSV/JSON files `main.py` produces.

1. Install requirements (includes Streamlit):

   ```bash
   pip install -r requirements.txt
   ```

2. Run the model normally at least once so outputs exist:

   ```bash
   python main.py
   ```

3. Open the dashboard:

   ```bash
   streamlit run app.py
   ```

   On Windows you can also double-click `run_dashboard.bat`.

4. Inside the dashboard:
   - **Run latest scan** in the sidebar re-runs `python main.py` and refreshes the displayed outputs.
   - Filter the decision table by decision label, posterior threshold, volatility cap, or warnings-only.
   - Inspect backtest metrics, equity curve vs benchmark, drawdown, yearly performance, cost sensitivity, and per-ticker history.

The dashboard reads files from `outputs/reports/` and `outputs/charts/`. If a file is missing, the relevant section shows a "run the latest scan first" hint instead of crashing.

> The dashboard is research and decision support. **It is not financial advice and it does not place real orders.**

## Project structure

```
vn30_bayesian_trading/
  README.md
  requirements.txt
  main.py
  config/
    tickers.yaml      # editable VN30 list + MVP subset
    settings.yaml     # data range, model + backtest hyperparameters
  data/
    raw/              # drop CSV files here as fallback
    processed/        # cached parquet files
  notebooks/          # exploration + model tinkering
  src/
    data_loader.py     # vnstock + CSV loader, normalises schema
    features.py        # returns, momentum, vol, MA distances, volume
    stochastic_models.py  # random walk, ARIMA, rolling vol, GARCH
    bayesian_model.py  # Naive Bayes over binary signals
    risk.py            # liquidity / volatility filters, HOSE band, sizing
    backtester.py      # walk-forward backtest with costs
    report.py          # decision table + charts
    utils.py           # config / paths / logging
  outputs/
    reports/, charts/
```

## What each model component means

* **Stochastic baselines (`stochastic_models.py`).** Random walk with drift and ARIMA(1,0,1) on daily returns are intentionally weak baselines. If the Bayesian decision rule cannot beat random-walk + buy-and-hold, the model is **not** adding value -- we report this honestly rather than dressing it up.
* **Naive Bayes posterior (`bayesian_model.py`).** Each of seven binary signals contributes a log-likelihood ratio to a per-stock prior. The prior is the smoothed historical fraction of positive H-day forward returns; the likelihoods come from training data only. Every decision can be traced back to its signal contributions (see `top_reasons` in the report).
* **Signals used:**
  * `sig_mom_20`, `sig_mom_60` -- 20/60-day momentum positive
  * `sig_high_volume` -- 20-day volume ratio above 1.2x
  * `sig_above_ma50`, `sig_above_ma200` -- price above MAs
  * `sig_low_vol` -- annualised 20-day vol below `max_vol_annualised`
  * `sig_bench_up` -- market benchmark above its 50-day MA
* **Volatility model.** GARCH(1,1) on daily returns produces the horizon-scaled vol used in the decision rule. Falls back to rolling-std volatility if the GARCH fit fails (small samples, non-convergence).
* **Decision rule.** Configurable in `config/settings.yaml`:
  * `posterior_up >= 0.60` and vol acceptable -> BUY
  * `0.50 <= posterior_up < 0.60` -> HOLD
  * `posterior_up < 0.50` -> AVOID
  * `posterior_up >= 0.60` but vol too high -> REDUCE_RISK

## Backtest design

* **Walk-forward.** At each rebalance date `t`, the Naive Bayes model is refit on data strictly before `t`. Scoring uses only features observable at `t-1`. There is **no future leakage** in either the labels or the features.
* **Train/test split.** The first `train_years` (default 3) of history are used to warm up; testing happens out-of-sample on everything after.
* **Costs.** Round-trip transaction cost (~25 bps) plus slippage (~10 bps) charged on absolute change in weights at every rebalance.
* **HOSE constraints.** Daily +/-7% price limit is exposed via `risk.apply_hose_limit` for any future fill-price simulation.
* **Metrics.** Total return, annualised return, volatility, Sharpe, max drawdown, win rate, number of trades, turnover. Comparison: equal-weight VN30 buy-and-hold.

## Risk controls (MVP)

* Max `max_positions` holdings (default 5), capped at `max_weight_per_stock` (default 25%).
* Liquidity filter using 20-day average volume.
* Annualised volatility filter (`max_vol_annualised`, default 60%).
* **No leverage. No short selling.** Stop-loss is **off by default**: HOSE daily price limits mean a stop-loss order is not guaranteed to fill on limit-down days, so backtests using it tend to overstate realism. Re-enable in `settings.yaml` if you want to study its behaviour.

## Known limitations

* Daily equity returns are close to white noise. Expect modest predictive edge at best; some VN30 names will show **no statistical signal** and the system should (and will) say "AVOID" or report low confidence.
* The signal set is intentionally small and explainable. It will miss patterns that more complex models (gradient boosting, sequence models) might catch -- by design for the MVP.
* `vnstock` is an unofficial wrapper; column names and availability can shift between versions. The loader normalises common variants and falls back to local CSVs.
* The benchmark in the MVP is equal-weight VN30 across the *loaded* tickers, not the official VN30 index. Plug in `VN30` index data for a stricter comparison.
* Survivorship bias: the VN30 list in `config/tickers.yaml` reflects today's composition, not the historically-rebalanced one. If you want true point-in-time membership, you must supply it.
* Overfitting risk: the decision thresholds and signal definitions are hand-picked. Treat the backtest numbers as **upper bounds**, not expected live performance.

## Next improvements

* Proper VN30 point-in-time membership (eliminate survivorship bias).
* Bayesian logistic regression with priors (PyMC) instead of Naive Bayes, to capture signal correlation.
* Replace fixed signal thresholds with rolling-quantile cutoffs.
* Hierarchical model that shares information across stocks (partial pooling).
* Sector / cluster-aware position limits.
* Live paper-trading harness with cooldowns and circuit breakers -- still no real orders.

## Disclaimer

This repository is for research and education. The output is **not** investment advice. Past performance in a backtest does not predict future returns. Real trading involves costs, frictions and behavioural risks not fully modelled here. Use at your own discretion.
