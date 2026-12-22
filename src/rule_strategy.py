"""Rule-based intraday strategy backtester: EMA(9/21) Cross + VWAP + MACD."""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class RuleBacktestResult:
    """Summary and trade log for the 3-condition rule strategy."""

    timeframe: str
    total_bars: int
    total_trades: int
    winning_trades: int
    win_rate_pct: float
    total_net_return_pct: float
    profit_factor: float
    max_drawdown_pct: float
    latest_values: dict[str, float]
    equity_curve: list[dict]
    recent_trades: list[dict]


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute EMA(9), EMA(21), intraday session VWAP, and MACD(12, 26)."""
    out = df.copy()
    c, h, l, v = out["Close"], out["High"], out["Low"], out["Volume"]

    out["ema9"] = c.ewm(span=9, adjust=False).mean()
    out["ema21"] = c.ewm(span=21, adjust=False).mean()
    out["macd"] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()

    typical_price = (h + l + c) / 3.0
    if (v > 0).sum() > 0:
        day = out.index.normalize()
        cum_pv = (typical_price * v).groupby(day).cumsum()
        cum_v = v.groupby(day).cumsum().replace(0.0, np.nan)
        out["vwap"] = (cum_pv / cum_v).fillna(typical_price)
    else:
        out["vwap"] = typical_price.rolling(20).mean().fillna(typical_price)

    return out


def run_rule_backtest(
    df: pd.DataFrame,
    timeframe: str = "5min",
    macd_min: float = 10.0,
    stop_loss_val: float = 0.004,
    target_val: float = 0.008,
    sl_tgt_unit: str = "pct",
    round_trip_cost: float = 0.0005,
    exit_on_cross_down: bool = True,
) -> RuleBacktestResult:
    """Run the 3-condition LONG rule strategy on OHLCV data.

    Entry conditions (all 3 required):
      1. EMA(9) crosses above EMA(21)
      2. Close > VWAP
      3. MACD > macd_min
    Exit: Stop-Loss, Target, EMA(9) cross below EMA(21) (optional), or end-of-day.
    """
    ind = compute_indicators(df)

    closes = ind["Close"].to_numpy(dtype=float)
    highs = ind["High"].to_numpy(dtype=float)
    lows = ind["Low"].to_numpy(dtype=float)
    ema9 = ind["ema9"].to_numpy(dtype=float)
    ema21 = ind["ema21"].to_numpy(dtype=float)
    vwap = ind["vwap"].to_numpy(dtype=float)
    macd = ind["macd"].to_numpy(dtype=float)
    times = ind.index.to_numpy()
    dates = ind.index.normalize().to_numpy()

    n = len(ind)
    trades: list[dict] = []
    in_pos = False
    entry_price = 0.0
    entry_time = None
    entry_ema9 = 0.0
    entry_ema21 = 0.0
    entry_vwap = 0.0
    entry_macd = 0.0

    for i in range(1, n):
        if not in_pos:
            cross_up = ema9[i] > ema21[i] and ema9[i - 1] <= ema21[i - 1]
            if cross_up and closes[i] > vwap[i] and macd[i] > macd_min:
                in_pos = True
                entry_price = closes[i]
                entry_time = times[i]
                entry_ema9 = ema9[i]
                entry_ema21 = ema21[i]
                entry_vwap = vwap[i]
                entry_macd = macd[i]
            continue

        # Check intra-bar Stop-Loss and Target (supports both 'points' and 'pct')
        if sl_tgt_unit == "points":
            sl_price = entry_price - stop_loss_val
            tgt_price = entry_price + target_val
        else:
            sl_price = entry_price * (1.0 - stop_loss_val)
            tgt_price = entry_price * (1.0 + target_val)
        cross_down = ema9[i] < ema21[i] and ema9[i - 1] >= ema21[i - 1]
        is_eod = (i == n - 1) or (dates[i + 1] != dates[i])

        exit_reason = None
        exit_price = closes[i]

        if lows[i] <= sl_price:
            exit_reason = "SL"
            exit_price = sl_price
        elif highs[i] >= tgt_price:
            exit_reason = "TARGET"
            exit_price = tgt_price
        elif exit_on_cross_down and cross_down:
            exit_reason = "EMA_CROSS"
            exit_price = closes[i]
        elif is_eod:
            exit_reason = "EOD"
            exit_price = closes[i]

        if exit_reason is not None:
            net_ret = (exit_price - entry_price) / entry_price - round_trip_cost
            trades.append(
                {
                    "entry_time": str(entry_time)[:19].replace("T", " "),
                    "exit_time": str(times[i])[:19].replace("T", " "),
                    "entry_price": round(float(entry_price), 2),
                    "exit_price": round(float(exit_price), 2),
                    "ema9": round(float(entry_ema9), 2),
                    "ema21": round(float(entry_ema21), 2),
                    "vwap": round(float(entry_vwap), 2),
                    "macd": round(float(entry_macd), 2),
                    "reason": exit_reason,
                    "net_return_pct": round(float(net_ret * 100.0), 3),
                }
            )
            in_pos = False

    last_idx = n - 1
    latest_values = {
        "close": round(float(closes[last_idx]), 2),
        "ema9": round(float(ema9[last_idx]), 2),
        "ema21": round(float(ema21[last_idx]), 2),
        "vwap": round(float(vwap[last_idx]), 2),
        "macd": round(float(macd[last_idx]), 2),
    }

    if not trades:
        return RuleBacktestResult(
            timeframe=timeframe,
            total_bars=n,
            total_trades=0,
            winning_trades=0,
            win_rate_pct=0.0,
            total_net_return_pct=0.0,
            profit_factor=0.0,
            max_drawdown_pct=0.0,
            latest_values=latest_values,
            equity_curve=[],
            recent_trades=[],
        )

    nets = np.array([t["net_return_pct"] / 100.0 for t in trades], dtype=float)
    equity = np.cumprod(1.0 + nets)
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak

    wins = float(nets[nets > 0].sum())
    losses = float((-nets[nets < 0]).sum())
    pf = (wins / losses) if losses > 0 else 99.0

    # Downsample equity curve to max 120 points for smooth UI rendering
    step = max(1, len(equity) // 120)
    curve = [
        {"trade": idx + 1, "equity_pct": round(float((equity[idx] - 1.0) * 100.0), 2)}
        for idx in range(0, len(equity), step)
    ]

    return RuleBacktestResult(
        timeframe=timeframe,
        total_bars=n,
        total_trades=len(trades),
        winning_trades=int((nets > 0).sum()),
        win_rate_pct=round(float((nets > 0).mean() * 100.0), 2),
        total_net_return_pct=round(float((equity[-1] - 1.0) * 100.0), 2),
        profit_factor=round(float(pf), 3),
        max_drawdown_pct=round(float(abs(dd.min()) * 100.0), 2),
        latest_values=latest_values,
        equity_curve=curve,
        recent_trades=list(reversed(trades[-30:])),
    )
