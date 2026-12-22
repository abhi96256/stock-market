"""Candle feature engineering and forward-return labeling (zero lookahead)."""

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "body_pct",
    "range_pct",
    "upper_wick_pct",
    "lower_wick_pct",
    "close_pos",
    "ret_1",
    "ret_3",
    "ret_6",
    "ret_12",
    "ema_gap_10",
    "ema_gap_20",
    "rsi_14",
    "vwap_gap_20",
    "atr_pct",
    "vol_ratio",
    "trend_ema_slope",
    "vol_regime",
    "adx_proxy",
    "vix_level",
    "vix_chg_3",
    "bank_rel_ret_3",
    "hour_of_day",
    "day_of_week",
]


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 1.0 - (1.0 / (1.0 + rs))
    return rsi.fillna(0.5)


def build_features(
    df: pd.DataFrame,
    context: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Transform raw OHLCV candles (+ optional VIX/BankNifty context) into numeric features."""
    out = pd.DataFrame(index=df.index)
    context = context or {}
    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]

    # 1. Candle shape
    out["body_pct"] = (c - o) / o
    out["range_pct"] = (h - l) / o
    out["upper_wick_pct"] = (h - np.maximum(o, c)) / o
    out["lower_wick_pct"] = (np.minimum(o, c) - l) / o
    out["close_pos"] = (c - l) / (h - l + 1e-9)

    # 2. Momentum & mean reversion
    for lag in (1, 3, 6, 12):
        out[f"ret_{lag}"] = c.pct_change(lag)

    ema10 = c.ewm(span=10, adjust=False).mean()
    ema20 = c.ewm(span=20, adjust=False).mean()
    out["ema_gap_10"] = (c - ema10) / ema10
    out["ema_gap_20"] = (c - ema20) / ema20
    out["rsi_14"] = _compute_rsi(c, period=14)

    # 3. Rolling VWAP (gracefully falls back to typical price SMA for zero-volume indices)
    typical_price = (h + l + c) / 3.0
    has_volume = (v > 0).sum() > 20
    if has_volume:
        pv = (typical_price * v).rolling(20).sum()
        v_sum = v.rolling(20).sum().replace(0.0, np.nan)
        vwap_20 = (pv / v_sum).fillna(typical_price.rolling(20).mean())
        vol_mean = v.rolling(20).mean().replace(0.0, np.nan)
        out["vol_ratio"] = (v / vol_mean).fillna(1.0)
    else:
        vwap_20 = typical_price.rolling(20).mean()
        out["vol_ratio"] = 1.0

    out["vwap_gap_20"] = (c - vwap_20) / vwap_20

    # 4. Volatility (ATR%)
    prev_close = c.shift(1)
    tr = pd.concat(
        [h - l, (h - prev_close).abs(), (l - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    out["atr_pct"] = atr14 / c

    # 5. Regime & trend-strength features
    out["trend_ema_slope"] = ema20.pct_change(5).fillna(0.0)
    atr_ma = out["atr_pct"].rolling(50).mean().replace(0.0, np.nan)
    out["vol_regime"] = (out["atr_pct"] / atr_ma).fillna(1.0)
    out["adx_proxy"] = ((ema10 - ema20).abs() / (atr14 + 1e-9)).fillna(0.0)

    # 6. Market context features (India VIX & BankNifty divergence)
    if "vix" in context:
        vix_close = context["vix"]["Close"].reindex(df.index).ffill()
        out["vix_level"] = (vix_close / 20.0).fillna(0.75)
        out["vix_chg_3"] = vix_close.pct_change(3).fillna(0.0)
    else:
        out["vix_level"] = 0.75
        out["vix_chg_3"] = 0.0

    if "banknifty" in context:
        bank_close = context["banknifty"]["Close"].reindex(df.index).ffill()
        out["bank_rel_ret_3"] = (bank_close.pct_change(3) - out["ret_3"]).fillna(0.0)
    else:
        out["bank_rel_ret_3"] = 0.0

    # 7. Time context
    out["hour_of_day"] = df.index.hour + df.index.minute / 60.0
    out["day_of_week"] = df.index.dayofweek.astype(float)

    return out[FEATURE_COLUMNS]


def prepare_dataset(
    df: pd.DataFrame,
    horizon_bars: int = 1,
    min_target_move: float = 0.0010,
    context: dict[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build labeled historical dataset (both UP and DOWN targets) and latest-bar features."""
    features = build_features(df, context=context)
    valid_mask = features.notna().all(axis=1)
    features_valid = features.loc[valid_mask].copy()

    latest_features = features_valid.tail(1).copy()

    fwd_return = df["Close"].shift(-horizon_bars) / df["Close"] - 1.0
    labeled = features_valid.copy()
    labeled["fwd_return"] = fwd_return.reindex(labeled.index)
    labeled["target_up"] = (labeled["fwd_return"] > min_target_move).astype(float)
    labeled["target_down"] = (labeled["fwd_return"] < -min_target_move).astype(float)
    labeled["Close"] = df["Close"].reindex(labeled.index)
    labeled["High"] = df["High"].reindex(labeled.index)
    labeled["Low"] = df["Low"].reindex(labeled.index)
    labeled["fwd_high"] = df["High"].shift(-horizon_bars).reindex(labeled.index)
    labeled["fwd_low"] = df["Low"].shift(-horizon_bars).reindex(labeled.index)

    labeled = labeled.dropna(subset=["fwd_return"]).copy()
    labeled["target_up"] = labeled["target_up"].astype(int)
    labeled["target_down"] = labeled["target_down"].astype(int)
    return labeled, latest_features
