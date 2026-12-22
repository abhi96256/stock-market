"""Net-of-cost backtesting engine for out-of-sample probability signals."""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from src.config import TradingConfig
from src.costs import BreakevenReport, calculate_breakeven_accuracy


@dataclass
class BacktestSummary:
    """Performance metrics after deducting brokerage, STT, and slippage."""

    breakeven: BreakevenReport
    total_bars: int
    total_trades: int
    long_trades: int
    short_trades: int
    win_rate: float
    avg_gross_pct: float
    avg_net_pct: float
    total_net_return_pct: float
    profit_factor: float
    max_drawdown_pct: float
    trades_df: pd.DataFrame


def run_backtest(
    labeled_df: pd.DataFrame,
    oos_p_up: pd.Series,
    oos_p_down: pd.Series,
    config: TradingConfig,
) -> BacktestSummary:
    """Simulate trades on out-of-sample bars with dual models, regime filter, and cost deduction."""
    eval_df = labeled_df.loc[oos_p_up.index].copy()
    eval_df["p_up"] = oos_p_up
    eval_df["p_down"] = oos_p_down

    typical_move = float(eval_df["fwd_return"].abs().median())
    breakeven = calculate_breakeven_accuracy(
        typical_move=max(typical_move, 1e-4),
        round_trip_cost=config.round_trip_cost,
        edge_buffer=config.edge_buffer,
    )

    thresh = breakeven.recommended_threshold

    records: list[dict] = []
    idx = 0
    n_rows = len(eval_df)
    timestamps = eval_df.index.to_numpy()
    p_ups = eval_df["p_up"].to_numpy(dtype=float)
    p_downs = eval_df["p_down"].to_numpy(dtype=float)
    adx_vals = eval_df["adx_proxy"].to_numpy(dtype=float)
    closes = eval_df["Close"].to_numpy(dtype=float)
    fwd_rets = eval_df["fwd_return"].to_numpy(dtype=float)
    fwd_highs = eval_df["fwd_high"].to_numpy(dtype=float)
    fwd_lows = eval_df["fwd_low"].to_numpy(dtype=float)

    while idx < n_rows:
        p_up = p_ups[idx]
        p_down = p_downs[idx]
        trend_ok = adx_vals[idx] >= config.min_trend_strength

        direction = 0
        if trend_ok:
            if p_up >= thresh and p_up > p_down:
                direction = 1
            elif config.allow_short and p_down >= thresh and p_down > p_up:
                direction = -1

        if direction == 0:
            idx += 1
            continue

        entry_price = closes[idx]
        raw_ret = fwd_rets[idx] * direction

        # Conservative intra-bar stop-loss check
        if direction == 1:
            adverse_move = (fwd_lows[idx] - entry_price) / entry_price
        else:
            adverse_move = (entry_price - fwd_highs[idx]) / entry_price

        stopped_out = bool(adverse_move <= -config.stop_loss_pct)
        gross_ret = -config.stop_loss_pct if stopped_out else raw_ret
        net_ret = gross_ret - config.round_trip_cost

        records.append(
            {
                "timestamp": timestamps[idx],
                "side": "LONG" if direction == 1 else "SHORT",
                "entry_price": float(entry_price),
                "p_up": float(p_up),
                "stopped_out": stopped_out,
                "gross_return": float(gross_ret),
                "net_return": float(net_ret),
            }
        )
        idx += config.horizon_bars  # Non-overlapping holding period

    trades_df = pd.DataFrame(records)
    if trades_df.empty:
        return BacktestSummary(
            breakeven=breakeven,
            total_bars=len(eval_df),
            total_trades=0,
            long_trades=0,
            short_trades=0,
            win_rate=0.0,
            avg_gross_pct=0.0,
            avg_net_pct=0.0,
            total_net_return_pct=0.0,
            profit_factor=0.0,
            max_drawdown_pct=0.0,
            trades_df=trades_df,
        )

    net = trades_df["net_return"]
    equity = (1.0 + net).cumprod()
    running_peak = equity.cummax()
    drawdown = (equity - running_peak) / running_peak

    gross_wins = float(net[net > 0].sum())
    gross_losses = float((-net[net < 0]).sum())
    profit_factor = (gross_wins / gross_losses) if gross_losses > 0 else float("inf")

    return BacktestSummary(
        breakeven=breakeven,
        total_bars=len(eval_df),
        total_trades=len(trades_df),
        long_trades=int((trades_df["side"] == "LONG").sum()),
        short_trades=int((trades_df["side"] == "SHORT").sum()),
        win_rate=float((net > 0).mean()),
        avg_gross_pct=float(trades_df["gross_return"].mean() * 100.0),
        avg_net_pct=float(net.mean() * 100.0),
        total_net_return_pct=float((equity.iloc[-1] - 1.0) * 100.0),
        profit_factor=profit_factor,
        max_drawdown_pct=float(drawdown.min() * 100.0),
        trades_df=trades_df,
    )
