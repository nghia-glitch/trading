"""Bayesian decision model for P(up over next H days | signals).

Two equivalent ways of looking at this MVP:

1. *Naive Bayes with binary evidence.* Each signal s_i contributes a likelihood
   ratio LR_i = P(s_i | up) / P(s_i | down), estimated from training data with
   Laplace smoothing. Posterior odds = prior odds * Product(LR_i). This is
   transparent: every signal's contribution can be inspected.

2. *Bayesian logistic regression.* Optional alternative trained with sklearn;
   it captures correlation between signals at the cost of being less directly
   interpretable. Kept here so the user can compare.

The classifier is *fit on the training window only*, then used to score the
test window -- this is what the backtester needs to avoid look-ahead bias.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SIGNAL_COLS = [
    "sig_mom_20",
    "sig_mom_60",
    "sig_high_volume",
    "sig_above_ma50",
    "sig_above_ma200",
    "sig_low_vol",
    "sig_bench_up",
]

# Optional technical-analysis signal groups. NOT used by default -- enabled via
# settings.technical_signals.enabled. Treated as *statistical evidence* by the
# Naive Bayes classifier, not as hard buy/sell rules.
RSI_SIGNAL_COLS = ["sig_rsi_not_overbought", "sig_rsi_rebound"]
MACD_SIGNAL_COLS = ["sig_macd_bullish", "sig_macd_cross_up"]
BB_SIGNAL_COLS = ["sig_bb_squeeze", "sig_bb_breakout", "sig_bb_oversold"]
SR_SIGNAL_COLS = ["sig_breakout_20", "sig_breakout_60", "sig_near_support_20"]

ALL_TECHNICAL_SIGNAL_COLS = (RSI_SIGNAL_COLS + MACD_SIGNAL_COLS
                             + BB_SIGNAL_COLS + SR_SIGNAL_COLS)


def active_signal_cols(settings: dict | None) -> list[str]:
    """Return the signal column list the Bayesian model should actually use,
    given the `technical_signals` section of settings. Defaults to baseline only.
    """
    cols = list(SIGNAL_COLS)
    tcfg = (settings or {}).get("technical_signals", {}) or {}
    if not tcfg.get("enabled", False):
        return cols
    if tcfg.get("use_rsi", False):
        cols += RSI_SIGNAL_COLS
    if tcfg.get("use_macd", False):
        cols += MACD_SIGNAL_COLS
    if tcfg.get("use_bollinger", False):
        cols += BB_SIGNAL_COLS
    if tcfg.get("use_support_resistance", False):
        cols += SR_SIGNAL_COLS
    return cols


def build_signals(df: pd.DataFrame, settings: dict | None = None,
                  vol_threshold: float | None = None,
                  volume_ratio_thresh: float | None = None) -> pd.DataFrame:
    """Materialise binary {0,1} signal columns from engineered features.

    Each signal is a simple, *explainable* yes/no condition. Thresholds come
    from config/settings.yaml (signals.* section) unless overridden by caller.
    Technical-analysis signals (RSI/MACD/BB/S-R) are materialised here too when
    the corresponding feature columns are available; whether the *classifier*
    actually uses them is decided by `active_signal_cols(settings)`.
    """
    # Pull defaults from settings to keep the model end-to-end configurable.
    if settings is None:
        try:
            from .utils import load_settings
            settings = load_settings()
        except Exception:
            settings = {}
    sig_cfg = (settings or {}).get("signals", {})
    if vol_threshold is None:
        vol_threshold = sig_cfg.get("vol_threshold",
                                    (settings or {}).get("decision", {})
                                                    .get("max_vol_annualised", 0.40))
    if volume_ratio_thresh is None:
        volume_ratio_thresh = sig_cfg.get("volume_ratio_thresh", 1.2)
    df = df.copy()

    # --- Baseline binary signals (always built) ---
    df["sig_mom_20"] = (df.get("ret_20", 0) > 0).astype(float)
    df["sig_mom_60"] = (df.get("ret_60", 0) > 0).astype(float)
    df["sig_high_volume"] = (df.get("volume_ratio", 0) > volume_ratio_thresh).astype(float)
    df["sig_above_ma50"] = df.get("above_ma_50", 0).astype(float)
    df["sig_above_ma200"] = df.get("above_ma_200", 0).astype(float)
    # "low vol" means annualised rolling vol below threshold -- avoid wild stocks.
    df["sig_low_vol"] = (df.get("vol_20", np.nan) < vol_threshold).astype(float)
    if "bench_uptrend" in df.columns:
        df["sig_bench_up"] = df["bench_uptrend"].fillna(0).astype(float)
    else:
        df["sig_bench_up"] = 0.0

    # --- Technical-analysis signals (materialised only if features present) ---
    # RSI
    if "rsi_14" in df.columns:
        df["sig_rsi_not_overbought"] = (df["rsi_14"] < 70).astype(float)
        # "Rebound": prior bar was oversold (<30), today crossed back above 30.
        prev_rsi = df["rsi_14_prev"] if "rsi_14_prev" in df.columns else df["rsi_14"].shift(1)
        df["sig_rsi_rebound"] = ((prev_rsi < 30) & (df["rsi_14"] >= 30)).astype(float)
    else:
        df["sig_rsi_not_overbought"] = 0.0
        df["sig_rsi_rebound"] = 0.0

    # MACD
    if "macd" in df.columns and "macd_signal" in df.columns:
        df["sig_macd_bullish"] = (df["macd"] > df["macd_signal"]).astype(float)
        prev_macd = df.get("macd_prev", df["macd"].shift(1))
        prev_sig = df.get("macd_signal_prev", df["macd_signal"].shift(1))
        df["sig_macd_cross_up"] = ((prev_macd <= prev_sig)
                                   & (df["macd"] > df["macd_signal"])).astype(float)
    else:
        df["sig_macd_bullish"] = 0.0
        df["sig_macd_cross_up"] = 0.0

    # Bollinger Bands
    if "bb_width" in df.columns and "bb_upper" in df.columns:
        med60 = df.get("bb_width_med60")
        if med60 is None:
            med60 = df["bb_width"].rolling(60).median()
        df["sig_bb_squeeze"] = (df["bb_width"] < med60).astype(float)
        prev_upper = df.get("bb_upper_prev", df["bb_upper"].shift(1))
        df["sig_bb_breakout"] = (
            (df["close"] > prev_upper) & (df.get("volume_ratio", 0) > 1.5)
        ).astype(float)
        df["sig_bb_oversold"] = (df["close"] < df["bb_lower"]).astype(float)
    else:
        df["sig_bb_squeeze"] = 0.0
        df["sig_bb_breakout"] = 0.0
        df["sig_bb_oversold"] = 0.0

    # Support / Resistance
    if "prev_20d_high" in df.columns:
        df["sig_breakout_20"] = (df["close"] > df["prev_20d_high"]).astype(float)
        df["sig_breakout_60"] = (df["close"] > df["prev_60d_high"]).astype(float)
        # "near support" = close above the previous 20-day low but within 3%.
        df["sig_near_support_20"] = (
            (df["close"] >= df["prev_20d_low"])
            & (df["close"] <= df["prev_20d_low"] * 1.03)
        ).astype(float)
    else:
        df["sig_breakout_20"] = 0.0
        df["sig_breakout_60"] = 0.0
        df["sig_near_support_20"] = 0.0

    return df


@dataclass
class NaiveBayesUp:
    """Naive Bayes over binary signals for P(up | signals).

    With Laplace smoothing this is well-defined even on small training sets.
    """
    alpha: float = 1.0  # Laplace smoothing
    prior_up: float = 0.5
    p_sig_given_up: dict = field(default_factory=dict)
    p_sig_given_down: dict = field(default_factory=dict)
    signal_cols: list = field(default_factory=lambda: list(SIGNAL_COLS))

    def fit(self, df: pd.DataFrame, label_col: str = "fwd_up") -> "NaiveBayesUp":
        d = df.dropna(subset=[label_col] + self.signal_cols)
        if len(d) == 0:
            # degenerate -- keep uniform prior, neutral likelihoods
            self.prior_up = 0.5
            for c in self.signal_cols:
                self.p_sig_given_up[c] = 0.5
                self.p_sig_given_down[c] = 0.5
            return self

        up = d[d[label_col] == 1]
        down = d[d[label_col] == 0]
        n_up, n_down = len(up), len(down)
        # Smoothed prior. Clipped away from 0/1 for numerical safety.
        self.prior_up = float(np.clip((n_up + self.alpha) / (n_up + n_down + 2 * self.alpha),
                                      1e-4, 1 - 1e-4))
        for c in self.signal_cols:
            # P(sig=1 | up), P(sig=1 | down) with Laplace smoothing.
            p_up = (up[c].sum() + self.alpha) / (n_up + 2 * self.alpha)
            p_dn = (down[c].sum() + self.alpha) / (n_down + 2 * self.alpha)
            self.p_sig_given_up[c] = float(np.clip(p_up, 1e-4, 1 - 1e-4))
            self.p_sig_given_down[c] = float(np.clip(p_dn, 1e-4, 1 - 1e-4))
        return self

    def predict_proba(self, df: pd.DataFrame) -> pd.Series:
        """Return posterior P(up | signals) in [0,1]."""
        # Work in log-odds for numerical stability.
        log_prior = np.log(self.prior_up / (1 - self.prior_up))
        logit = pd.Series(log_prior, index=df.index, dtype=float)
        for c in self.signal_cols:
            s = df[c].fillna(0).astype(float)
            p1u, p1d = self.p_sig_given_up[c], self.p_sig_given_down[c]
            # contribution when signal=1 vs signal=0
            ll1 = np.log(p1u / p1d)
            ll0 = np.log((1 - p1u) / (1 - p1d))
            logit = logit + s * ll1 + (1 - s) * ll0
        prob = 1.0 / (1.0 + np.exp(-logit))
        return prob

    def signal_contributions(self, row: pd.Series) -> dict:
        """Per-signal log-odds contribution for *this* observation. Used for
        building human-readable 'reasons' in the decision report.
        """
        out = {"prior_log_odds": float(np.log(self.prior_up / (1 - self.prior_up)))}
        for c in self.signal_cols:
            v = float(row.get(c, 0) or 0)
            p1u, p1d = self.p_sig_given_up[c], self.p_sig_given_down[c]
            ll = np.log(p1u / p1d) if v >= 0.5 else np.log((1 - p1u) / (1 - p1d))
            out[c] = float(ll)
        return out


def historical_up_rate(returns: pd.Series, horizon: int) -> float:
    """Stock-specific prior: empirical fraction of positive H-day forward returns."""
    fwd = returns.rolling(horizon).sum().shift(-horizon)
    fwd = fwd.dropna()
    if len(fwd) == 0:
        return 0.5
    return float((fwd > 0).mean())
