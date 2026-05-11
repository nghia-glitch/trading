"""Probability calibration analysis.

The Bayesian model outputs a posterior P(up over next H days | signals). The
question this module answers is: when the model says "60%", does that
actually happen ~60% of the time in held-out data?

We score the model out-of-sample using a walk-forward scheme (refit annually)
and then bucket posteriors. For each bucket we report:
  - n_obs           : number of (ticker, date) observations
  - realised_p_up   : fraction of observations with fwd_ret > 0
  - mean_fwd_ret    : average realised H-day return
  - median_fwd_ret  : median realised H-day return
  - vol_fwd_ret     : std of realised H-day returns
  - hit_rate        : same as realised_p_up (kept for clarity in the CSV)

A well-calibrated model should have realised_p_up tracking the bucket midpoint
along the y=x line. Heavy deviation means the model is overconfident or
underconfident at that probability level -- which matters more than raw Sharpe
for a Bayesian decision system.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .bayesian_model import NaiveBayesUp, active_signal_cols, build_signals
from .utils import TRADING_DAYS_PER_YEAR, ensure_dir, get_logger

log = get_logger("calibration")

DEFAULT_BUCKETS = [
    (0.40, 0.45),
    (0.45, 0.50),
    (0.50, 0.55),
    (0.55, 0.60),
    (0.60, 0.65),
    (0.65, 0.70),
    (0.70, 1.01),
]


def _walk_forward_scores(features_df: pd.DataFrame, cfg: dict,
                         refit_every_days: int = 252) -> pd.DataFrame:
    """Produce out-of-sample posterior scores for every (ticker, date) past
    the initial training window. The model is refit periodically on past data
    only (no leakage).
    """
    df = build_signals(features_df, settings=cfg).sort_values(["date", "ticker"]).copy()
    dates = sorted(df["date"].unique())
    train_days = cfg["backtest"]["train_years"] * TRADING_DAYS_PER_YEAR
    if train_days >= len(dates):
        raise ValueError(f"Not enough history for calibration "
                         f"(need {train_days}, have {len(dates)}).")

    scored_frames = []
    model = None
    next_refit_idx = train_days
    for i in range(train_days, len(dates)):
        t = dates[i]
        if model is None or i >= next_refit_idx:
            train = df[df["date"] < t]
            model = NaiveBayesUp(
                alpha=cfg["bayesian"]["laplace_smoothing"],
                signal_cols=active_signal_cols(cfg),
            ).fit(train)
            next_refit_idx = i + refit_every_days
        snap = df[df["date"] == t].copy()
        if snap.empty:
            continue
        snap["posterior_up"] = model.predict_proba(snap).values
        scored_frames.append(snap[["date", "ticker", "posterior_up",
                                   "fwd_ret", "fwd_up"]])
    return pd.concat(scored_frames, ignore_index=True) if scored_frames else pd.DataFrame()


def calibration_table(features_df: pd.DataFrame, cfg: dict,
                      buckets: list[tuple[float, float]] | None = None,
                      refit_every_days: int = 252) -> pd.DataFrame:
    """Out-of-sample calibration table by posterior bucket."""
    buckets = buckets or DEFAULT_BUCKETS
    scored = _walk_forward_scores(features_df, cfg, refit_every_days=refit_every_days)
    scored = scored.dropna(subset=["posterior_up", "fwd_ret", "fwd_up"])
    rows = []
    for lo, hi in buckets:
        m = (scored["posterior_up"] >= lo) & (scored["posterior_up"] < hi)
        sub = scored[m]
        if sub.empty:
            rows.append({"bucket": f"[{lo:.2f},{hi:.2f})",
                         "lo": lo, "hi": hi, "midpoint": (lo + hi) / 2,
                         "n_obs": 0, "realised_p_up": np.nan,
                         "mean_fwd_ret": np.nan, "median_fwd_ret": np.nan,
                         "vol_fwd_ret": np.nan, "hit_rate": np.nan})
            continue
        rows.append({
            "bucket": f"[{lo:.2f},{hi:.2f})",
            "lo": lo, "hi": hi, "midpoint": (lo + hi) / 2,
            "n_obs": int(len(sub)),
            "realised_p_up": float(sub["fwd_up"].mean()),
            "mean_fwd_ret": float(sub["fwd_ret"].mean()),
            "median_fwd_ret": float(sub["fwd_ret"].median()),
            "vol_fwd_ret": float(sub["fwd_ret"].std()),
            "hit_rate": float((sub["fwd_ret"] > 0).mean()),
        })
    return pd.DataFrame(rows)


def plot_calibration_curve(table: pd.DataFrame, out_dir: str | Path) -> Path:
    out_dir = ensure_dir(out_dir)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="perfectly calibrated")
    ok = table.dropna(subset=["realised_p_up"])
    sizes = (ok["n_obs"] / max(ok["n_obs"].max(), 1)) * 200 + 20
    ax.scatter(ok["midpoint"], ok["realised_p_up"], s=sizes, alpha=0.7,
               label="bucket (size = #obs)")
    for _, r in ok.iterrows():
        ax.annotate(f"n={int(r['n_obs'])}",
                    (r["midpoint"], r["realised_p_up"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlim(0.35, 0.85)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Predicted P(up)")
    ax.set_ylabel("Realised P(up)")
    ax.set_title("Posterior probability calibration")
    ax.legend()
    ax.grid(alpha=0.3)
    p = Path(out_dir) / "calibration_curve.png"
    fig.tight_layout()
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return p
