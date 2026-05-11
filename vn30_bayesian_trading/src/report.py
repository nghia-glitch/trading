"""Build the per-ticker decision table and the equity / drawdown charts."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .bayesian_model import (NaiveBayesUp, SIGNAL_COLS, active_signal_cols,
                              build_signals)
from .stochastic_models import (annualised_vol, garch_vol_forecast,
                                random_walk_forecast)
from .utils import ensure_dir


def _decide(p_up: float, vol: float, cfg: dict) -> tuple[str, list[str]]:
    """Translate posterior + volatility into a decision label and warnings."""
    warnings_ = []
    buy_thr = cfg["decision"]["buy_threshold"]
    hold_lo = cfg["decision"]["hold_lower"]
    max_vol = cfg["decision"]["max_vol_annualised"]

    if vol > max_vol:
        warnings_.append(f"high_volatility ({vol:.2f} > {max_vol:.2f})")
    if p_up >= buy_thr and vol <= max_vol:
        return "BUY", warnings_
    if p_up >= buy_thr and vol > max_vol:
        return "REDUCE_RISK", warnings_
    if hold_lo <= p_up < buy_thr:
        return "HOLD", warnings_
    return "AVOID", warnings_


def _top_reasons(model: NaiveBayesUp, row: pd.Series, k: int = 3) -> list[str]:
    """Return the k signals with the largest positive log-odds contribution."""
    contrib = model.signal_contributions(row)
    contrib.pop("prior_log_odds", None)
    ranked = sorted(contrib.items(), key=lambda kv: kv[1], reverse=True)
    return [f"{name}(+{v:.2f})" if v >= 0 else f"{name}({v:.2f})"
            for name, v in ranked[:k]]


def build_decision_table(features_df: pd.DataFrame, cfg: dict,
                         as_of_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Score every ticker on the latest available date and produce a decision row.

    The model is fit on *all data before as_of_date* (no leakage), then scored
    on the as_of snapshot.
    """
    df = build_signals(features_df, settings=cfg).sort_values(["date", "ticker"]).copy()
    if as_of_date is None:
        as_of_date = df["date"].max()
    train = df[df["date"] < as_of_date]
    snap = df[df["date"] == as_of_date].copy()

    model = NaiveBayesUp(
        alpha=cfg["bayesian"]["laplace_smoothing"],
        signal_cols=active_signal_cols(cfg),
    ).fit(train)
    snap["posterior_up"] = model.predict_proba(snap).values

    rows = []
    horizon = cfg["bayesian"]["horizon_days"]
    for _, r in snap.iterrows():
        tk = r["ticker"]
        hist = (features_df[features_df["ticker"] == tk]
                .sort_values("date")["ret_1"])
        rw = random_walk_forecast(hist, horizon=horizon)
        vol_h = garch_vol_forecast(hist, horizon=horizon)
        vol_ann = annualised_vol(hist)
        decision, warns = _decide(float(r["posterior_up"]), vol_ann, cfg)
        rows.append({
            "ticker": tk,
            "date": r["date"],
            "close": r["close"],
            "expected_return_H": rw["expected_return"],
            "posterior_up": r["posterior_up"],
            "vol_horizon": vol_h,
            "vol_annualised": vol_ann,
            "decision": decision,
            "confidence": abs(r["posterior_up"] - 0.5) * 2,  # 0..1
            "top_reasons": "; ".join(_top_reasons(model, r)),
            "warnings": "; ".join(warns) if warns else "",
        })
    out = pd.DataFrame(rows).sort_values("posterior_up", ascending=False)
    return out.reset_index(drop=True)


def save_decision_report(table: pd.DataFrame, out_dir: str | Path) -> Path:
    out = ensure_dir(out_dir) / "decision_report.csv"
    table.to_csv(out, index=False)
    return out


def plot_equity_and_drawdown(equity: pd.Series, benchmark: pd.Series | None,
                             out_dir: str | Path) -> Path:
    out_dir = ensure_dir(out_dir)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(equity.index, equity.values, label="Strategy")
    if benchmark is not None and not benchmark.empty:
        bm = benchmark.reindex(equity.index).ffill()
        bm = bm / bm.iloc[0] * equity.iloc[0]
        axes[0].plot(bm.index, bm.values, label="Buy & Hold (VN30 eq-weight)", alpha=0.7)
    axes[0].set_title("Equity curve")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    dd = equity / equity.cummax() - 1
    axes[1].fill_between(dd.index, dd.values, 0, color="red", alpha=0.3)
    axes[1].set_title("Drawdown")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    p = Path(out_dir) / "equity_drawdown.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p
