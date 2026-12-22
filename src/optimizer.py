"""Automatic walk-forward Strategy Optimizer & Condition Finder (LONG & SHORT)."""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from src.data_loader import resample_ohlcv


@dataclass
class CandidateResult:
    """Evaluated strategy with Train vs Out-of-Sample (unseen) metrics."""

    name: str
    side: str
    timeframe: str
    conditions_text: str
    sl_points: float
    target_points: float
    train_trades: int
    train_pnl_pct: float
    oos_trades: int
    oos_win_rate_pct: float
    oos_pnl_pct: float
    oos_profit_factor: float
    oos_max_dd_pct: float
    avg_win_pct: float
    avg_loss_pct: float
    verdict: str


def _prep_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    c, h, l, v = out["Close"], out["High"], out["Low"], out["Volume"]

    out["ema9"] = c.ewm(span=9, adjust=False).mean()
    out["ema21"] = c.ewm(span=21, adjust=False).mean()
    out["ema50"] = c.ewm(span=50, adjust=False).mean()
    out["macd"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    out["macd_sig"] = out["macd"].ewm(span=9, adjust=False).mean()

    delta = c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["rsi14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    out["bb_low"] = sma20 - 2.0 * std20
    out["bb_high"] = sma20 + 2.0 * std20

    vol_ma = v.rolling(20).mean().replace(0.0, np.nan)
    out["vol_ratio"] = (v / vol_ma).fillna(1.0)

    tp = (h + l + c) / 3.0
    if (v > 0).sum() > 0:
        day = out.index.normalize()
        cum_pv = (tp * v).groupby(day).cumsum()
        cum_v = v.groupby(day).cumsum().replace(0.0, np.nan)
        out["vwap"] = (cum_pv / cum_v).fillna(tp)
    else:
        out["vwap"] = tp.rolling(20).mean().fillna(tp)

    return out


def _simulate_slice(
    ind: pd.DataFrame,
    signal_mask: np.ndarray,
    direction: int,
    sl_points: float,
    target_points: float,
    round_trip_cost: float,
) -> dict:
    closes = ind["Close"].to_numpy(dtype=float)
    highs = ind["High"].to_numpy(dtype=float)
    lows = ind["Low"].to_numpy(dtype=float)
    dates = ind.index.normalize().to_numpy()
    n = len(ind)

    nets: list[float] = []
    in_pos = False
    entry = 0.0

    for i in range(1, n):
        if not in_pos:
            if signal_mask[i]:
                in_pos = True
                entry = closes[i]
            continue

        is_eod = (i == n - 1) or (dates[i + 1] != dates[i])
        exit_p = None

        if direction == 1:
            sl_p = entry - sl_points
            tgt_p = entry + target_points
            if lows[i] <= sl_p:
                exit_p = sl_p
            elif highs[i] >= tgt_p:
                exit_p = tgt_p
            elif is_eod:
                exit_p = closes[i]
            if exit_p is not None:
                nets.append((exit_p - entry) / entry - round_trip_cost)
                in_pos = False
        else:
            sl_p = entry + sl_points
            tgt_p = entry - target_points
            if highs[i] >= sl_p:
                exit_p = sl_p
            elif lows[i] <= tgt_p:
                exit_p = tgt_p
            elif is_eod:
                exit_p = closes[i]
            if exit_p is not None:
                nets.append((entry - exit_p) / entry - round_trip_cost)
                in_pos = False

    if not nets:
        return {"trades": 0, "win_rate": 0.0, "pnl_pct": 0.0, "pf": 0.0, "dd_pct": 0.0, "avg_win": 0.0, "avg_loss": 0.0}

    arr = np.array(nets, dtype=float)
    eq = np.cumprod(1.0 + arr)
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / peak

    wins = arr[arr > 0]
    losses = arr[arr < 0]
    sum_w = float(wins.sum())
    sum_l = float((-losses).sum())
    pf = (sum_w / sum_l) if sum_l > 0 else 99.0

    return {
        "trades": len(arr),
        "win_rate": round(float((arr > 0).mean() * 100.0), 2),
        "pnl_pct": round(float((eq[-1] - 1.0) * 100.0), 2),
        "pf": round(float(pf), 3),
        "dd_pct": round(float(abs(dd.min()) * 100.0), 2),
        "avg_win": round(float(wins.mean() * 100.0), 3) if len(wins) else 0.0,
        "avg_loss": round(float(losses.mean() * 100.0), 3) if len(losses) else 0.0,
    }


def _build_strategy_masks(frame: pd.DataFrame, side_filter: str) -> list[tuple[str, str, int, str, np.ndarray]]:
    c = frame["Close"]
    e9, e21, e50 = frame["ema9"], frame["ema21"], frame["ema50"]
    vwap, macd, macd_sig, rsi = frame["vwap"], frame["macd"], frame["macd_sig"], frame["rsi14"]
    vol_r, bb_low, bb_high = frame["vol_ratio"], frame["bb_low"], frame["bb_high"]

    cross_up = (e9 > e21) & (e9.shift(1) <= e21.shift(1))
    cross_dn = (e9 < e21) & (e9.shift(1) >= e21.shift(1))
    macd_up = (macd > macd_sig) & (macd.shift(1) <= macd_sig.shift(1))
    macd_dn = (macd < macd_sig) & (macd.shift(1) >= macd_sig.shift(1))

    all_strats = [
        ("EMA9/21 Cross + VWAP + MACD>0", "LONG", 1, "EMA(9) crosses above EMA(21) AND Close > VWAP AND MACD > 0", (cross_up & (c > vwap) & (macd > 0)).to_numpy()),
        ("EMA9/21 Cross + VWAP + MACD>10", "LONG", 1, "EMA(9) crosses above EMA(21) AND Close > VWAP AND MACD > 10", (cross_up & (c > vwap) & (macd > 10)).to_numpy()),
        ("MACD Signal Cross + Trend", "LONG", 1, "MACD crosses above Signal AND EMA(21) > EMA(50) AND Close > VWAP", (macd_up & (e21 > e50) & (c > vwap)).to_numpy()),
        ("Trend Pullback (RSI 40-55)", "LONG", 1, "EMA(21) > EMA(50) AND Close > VWAP AND RSI(14) 40-55", ((e21 > e50) & (c > vwap) & (rsi >= 40) & (rsi <= 55)).to_numpy()),
        ("Volume Breakout + VWAP", "LONG", 1, "Close > Prev High AND Volume > 1.5x Avg AND Close > VWAP", ((c > frame["High"].shift(1)) & (vol_r > 1.5) & (c > vwap)).to_numpy()),
        ("Oversold Bounce (RSI<30 + BB)", "LONG", 1, "RSI(14) < 30 AND Close < Lower Bollinger Band(20, 2)", ((rsi < 30) & (c < bb_low)).to_numpy()),
        ("EMA9/21 Bear Cross + Below VWAP", "SHORT", -1, "EMA(9) crosses below EMA(21) AND Close < VWAP AND MACD < 0", (cross_dn & (c < vwap) & (macd < 0)).to_numpy()),
        ("MACD Bear Cross + Downtrend", "SHORT", -1, "MACD crosses below Signal AND EMA(21) < EMA(50) AND Close < VWAP", (macd_dn & (e21 < e50) & (c < vwap)).to_numpy()),
        ("Volume Breakdown + Below VWAP", "SHORT", -1, "Close < Prev Low AND Volume > 1.5x Avg AND Close < VWAP", ((c < frame["Low"].shift(1)) & (vol_r > 1.5) & (c < vwap)).to_numpy()),
        ("Overbought Rejection (RSI>70 + BB)", "SHORT", -1, "RSI(14) > 70 AND Close > Upper Bollinger Band(20, 2)", ((rsi > 70) & (c > bb_high)).to_numpy()),
    ]
    if side_filter == "long":
        return [s for s in all_strats if s[1] == "LONG"]
    if side_filter == "short":
        return [s for s in all_strats if s[1] == "SHORT"]
    return all_strats


def optimize_strategies(
    df_raw: pd.DataFrame,
    round_trip_cost: float = 0.0005,
    timeframes: tuple[str, ...] = ("5min", "15min", "1h"),
    side_filter: str = "both",
    risk_style: str = "balanced",
    min_oos_trades: int = 15,
) -> list[CandidateResult]:
    """Search 10 LONG/SHORT condition families and rank by unseen (Out-of-Sample) performance."""
    risk_grids = {
        "scalp": [(15.0, 30.0), (20.0, 40.0), (25.0, 50.0)],
        "balanced": [(25.0, 50.0), (35.0, 75.0), (50.0, 120.0)],
        "swing": [(50.0, 100.0), (75.0, 150.0), (100.0, 220.0)],
    }
    sl_tgt_grid = risk_grids.get(risk_style, risk_grids["balanced"])

    results: list[CandidateResult] = []
    for tf in timeframes:
        df = resample_ohlcv(df_raw, tf)
        if len(df) < 300:
            continue

        ind = _prep_indicators(df)
        split = int(len(ind) * 0.6)
        train_ind = ind.iloc[:split]
        oos_ind = ind.iloc[split:]

        train_masks = _build_strategy_masks(train_ind, side_filter)
        oos_masks = _build_strategy_masks(oos_ind, side_filter)

        for (name, side, direction, cond_text, tr_mask), (_, _, _, _, oos_mask) in zip(train_masks, oos_masks):
            for sl_pts, tgt_pts in sl_tgt_grid:
                tr_stat = _simulate_slice(train_ind, tr_mask, direction, sl_pts, tgt_pts, round_trip_cost)
                oos_stat = _simulate_slice(oos_ind, oos_mask, direction, sl_pts, tgt_pts, round_trip_cost)

                if oos_stat["trades"] < min_oos_trades:
                    continue

                if oos_stat["pf"] >= 1.25 and oos_stat["pnl_pct"] > 0 and tr_stat["pnl_pct"] > 0:
                    verdict = "STRONG_EDGE"
                elif oos_stat["pf"] > 1.0 and oos_stat["pnl_pct"] > 0:
                    verdict = "MILD_EDGE"
                else:
                    verdict = "NO_EDGE"

                results.append(
                    CandidateResult(
                        name=name,
                        side=side,
                        timeframe=tf,
                        conditions_text=cond_text,
                        sl_points=sl_pts,
                        target_points=tgt_pts,
                        train_trades=tr_stat["trades"],
                        train_pnl_pct=tr_stat["pnl_pct"],
                        oos_trades=oos_stat["trades"],
                        oos_win_rate_pct=oos_stat["win_rate"],
                        oos_pnl_pct=oos_stat["pnl_pct"],
                        oos_profit_factor=oos_stat["pf"],
                        oos_max_dd_pct=oos_stat["dd_pct"],
                        avg_win_pct=oos_stat["avg_win"],
                        avg_loss_pct=oos_stat["avg_loss"],
                        verdict=verdict,
                    )
                )

    results.sort(key=lambda r: (r.oos_profit_factor, r.oos_pnl_pct), reverse=True)
    return results[:15]
