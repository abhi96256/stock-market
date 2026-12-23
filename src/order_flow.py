"""Order Flow indicator computation (Buy/Sell Qty, Delta, CVD, Imbalance) and backtester."""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from src.data_loader import resample_ohlcv


@dataclass
class OrderFlowBacktestResult:
    """Summary, indicator snapshot, equity curve, and trade log for Order Flow."""

    timeframe: str
    strategy_name: str
    side: str
    has_true_orderbook: bool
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


def compute_order_flow_indicators(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Compute Order Flow metrics from true orderbook columns (if present) or OHLCV proxy."""
    out = df.copy()
    c, o, h, l, v = out["Close"], out["Open"], out["High"], out["Low"], out["Volume"]

    cols_lower = {col.strip().lower(): col for col in out.columns}
    has_true = "buy_qty" in cols_lower and "sell_qty" in cols_lower

    if has_true:
        out["buy_qty"] = pd.to_numeric(out[cols_lower["buy_qty"]], errors="coerce").fillna(0.0)
        out["sell_qty"] = pd.to_numeric(out[cols_lower["sell_qty"]], errors="coerce").fillna(0.0)
    else:
        # Allocate candle volume into aggressive Buy Qty vs Sell Qty using intra-bar close position
        hl_range = (h - l).replace(0.0, np.nan)
        buy_share = ((c - l) / hl_range).clip(0.0, 1.0).fillna(0.5)
        out["buy_qty"] = v * buy_share
        out["sell_qty"] = v * (1.0 - buy_share)

    out["delta"] = out["buy_qty"] - out["sell_qty"]
    total_qty = (out["buy_qty"] + out["sell_qty"]).replace(0.0, np.nan)
    out["imbalance_pct"] = ((out["delta"] / total_qty) * 100.0).fillna(0.0)

    day = out.index.normalize()
    out["cvd"] = out["delta"].groupby(day).cumsum()

    vol_ma = v.rolling(20).mean().replace(0.0, np.nan)
    out["vol_ratio"] = (v / vol_ma).fillna(1.0)

    tp = (h + l + c) / 3.0
    if (v > 0).sum() > 0:
        cum_pv = (tp * v).groupby(day).cumsum()
        cum_v = v.groupby(day).cumsum().replace(0.0, np.nan)
        out["vwap"] = (cum_pv / cum_v).fillna(tp)
    else:
        out["vwap"] = tp.rolling(20).mean().fillna(tp)

    return out, has_true


def run_order_flow_backtest(
    df: pd.DataFrame,
    timeframe: str = "15min",
    condition: str = "pos_delta_vwap",
    min_imbalance_pct: float = 35.0,
    min_vol_ratio: float = 1.3,
    stop_loss_val: float = 50.0,
    target_val: float = 100.0,
    sl_tgt_unit: str = "points",
    round_trip_cost: float = 0.0005,
) -> OrderFlowBacktestResult:
    """Backtest Order Flow conditions with Stop-Loss, Target, and EOD exit."""
    ind, has_true = compute_order_flow_indicators(df)

    c = ind["Close"]
    o = ind["Open"]
    vwap = ind["vwap"]
    imb = ind["imbalance_pct"]
    vol_r = ind["vol_ratio"]
    cvd = ind["cvd"]

    condition_map = {
        "pos_delta_vwap": (
            "Positive Delta + Imbalance + Above VWAP",
            "LONG",
            1,
            (imb >= min_imbalance_pct) & (vol_r >= min_vol_ratio) & (c > vwap),
        ),
        "cvd_absorption_long": (
            "CVD Bullish Absorption",
            "LONG",
            1,
            (vol_r >= max(1.5, min_vol_ratio)) & (imb > 20.0) & (c > o) & (cvd > cvd.shift(1)),
        ),
        "neg_delta_vwap": (
            "Negative Delta + Imbalance + Below VWAP",
            "SHORT",
            -1,
            (imb <= -min_imbalance_pct) & (vol_r >= min_vol_ratio) & (c < vwap),
        ),
        "supply_absorption_short": (
            "Supply Absorption Rejection",
            "SHORT",
            -1,
            (vol_r >= max(1.5, min_vol_ratio)) & (imb < -20.0) & (c < o) & (cvd < cvd.shift(1)),
        ),
    }

    strat_name, side, direction, mask = condition_map.get(condition, condition_map["pos_delta_vwap"])
    sig_mask = mask.fillna(False).to_numpy()

    closes = c.to_numpy(dtype=float)
    highs = ind["High"].to_numpy(dtype=float)
    lows = ind["Low"].to_numpy(dtype=float)
    buy_qtys = ind["buy_qty"].to_numpy(dtype=float)
    sell_qtys = ind["sell_qty"].to_numpy(dtype=float)
    deltas = ind["delta"].to_numpy(dtype=float)
    cvds = cvd.to_numpy(dtype=float)
    imbs = imb.to_numpy(dtype=float)
    vol_rs = vol_r.to_numpy(dtype=float)
    times = ind.index.to_numpy()
    dates = ind.index.normalize().to_numpy()

    n = len(ind)
    trades: list[dict] = []
    in_pos = False
    entry_price = 0.0
    entry_time = None
    entry_stats: dict[str, float] = {}

    for i in range(1, n):
        if not in_pos:
            if sig_mask[i]:
                in_pos = True
                entry_price = closes[i]
                entry_time = times[i]
                entry_stats = {
                    "buy_qty": round(float(buy_qtys[i]), 0),
                    "sell_qty": round(float(sell_qtys[i]), 0),
                    "delta": round(float(deltas[i]), 0),
                    "cvd": round(float(cvds[i]), 0),
                    "imbalance_pct": round(float(imbs[i]), 1),
                    "vol_ratio": round(float(vol_rs[i]), 2),
                }
            continue

        is_eod = (i == n - 1) or (dates[i + 1] != dates[i])
        exit_reason = None
        exit_price = closes[i]

        if direction == 1:
            sl_p = entry_price - stop_loss_val if sl_tgt_unit == "points" else entry_price * (1.0 - stop_loss_val)
            tgt_p = entry_price + target_val if sl_tgt_unit == "points" else entry_price * (1.0 + target_val)
            if lows[i] <= sl_p:
                exit_reason, exit_price = "SL", sl_p
            elif highs[i] >= tgt_p:
                exit_reason, exit_price = "TARGET", tgt_p
            elif is_eod:
                exit_reason, exit_price = "EOD", closes[i]
            if exit_reason is not None:
                net_ret = (exit_price - entry_price) / entry_price - round_trip_cost
        else:
            sl_p = entry_price + stop_loss_val if sl_tgt_unit == "points" else entry_price * (1.0 + stop_loss_val)
            tgt_p = entry_price - target_val if sl_tgt_unit == "points" else entry_price * (1.0 - target_val)
            if highs[i] >= sl_p:
                exit_reason, exit_price = "SL", sl_p
            elif lows[i] <= tgt_p:
                exit_reason, exit_price = "TARGET", tgt_p
            elif is_eod:
                exit_reason, exit_price = "EOD", closes[i]
            if exit_reason is not None:
                net_ret = (entry_price - exit_price) / entry_price - round_trip_cost

        if exit_reason is not None:
            trades.append(
                {
                    "entry_time": str(entry_time)[:19].replace("T", " "),
                    "exit_time": str(times[i])[:19].replace("T", " "),
                    "entry_price": round(float(entry_price), 2),
                    "exit_price": round(float(exit_price), 2),
                    "buy_qty": entry_stats["buy_qty"],
                    "sell_qty": entry_stats["sell_qty"],
                    "delta": entry_stats["delta"],
                    "cvd": entry_stats["cvd"],
                    "imbalance_pct": entry_stats["imbalance_pct"],
                    "reason": exit_reason,
                    "net_return_pct": round(float(net_ret * 100.0), 3),
                }
            )
            in_pos = False

    last_idx = n - 1
    latest_values = {
        "close": round(float(closes[last_idx]), 2),
        "buy_qty": round(float(buy_qtys[last_idx]), 0),
        "sell_qty": round(float(sell_qtys[last_idx]), 0),
        "delta": round(float(deltas[last_idx]), 0),
        "cvd": round(float(cvds[last_idx]), 0),
        "imbalance_pct": round(float(imbs[last_idx]), 1),
        "vol_ratio": round(float(vol_rs[last_idx]), 2),
    }

    if not trades:
        return OrderFlowBacktestResult(
            timeframe=timeframe,
            strategy_name=strat_name,
            side=side,
            has_true_orderbook=has_true,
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

    step = max(1, len(equity) // 120)
    curve = [
        {"trade": idx + 1, "equity_pct": round(float((equity[idx] - 1.0) * 100.0), 2)}
        for idx in range(0, len(equity), step)
    ]

    return OrderFlowBacktestResult(
        timeframe=timeframe,
        strategy_name=strat_name,
        side=side,
        has_true_orderbook=has_true,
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


@dataclass
class OrderFlowCandidate:
    """Ranked Order Flow configuration evaluated on Train vs Out-of-Sample Test."""

    condition: str
    strategy_name: str
    side: str
    timeframe: str
    min_imbalance_pct: float
    min_vol_ratio: float
    sl_points: float
    target_points: float
    rule_text: str
    train_pnl_pct: float
    oos_trades: int
    oos_win_rate_pct: float
    oos_pnl_pct: float
    oos_profit_factor: float
    oos_max_dd_pct: float
    verdict: str
    pine_script: str = ""


def build_order_flow_pine_script(
    strategy_name: str,
    condition: str,
    side: str,
    timeframe: str,
    imb_min: float,
    vol_min: float,
    sl_pts: float,
    tgt_pts: float,
) -> str:
    """Generate ready-to-paste TradingView Pine Script v5 for an Order Flow setup."""
    dir_enum = "strategy.long" if side == "LONG" else "strategy.short"
    if condition == "pos_delta_vwap":
        cond_expr = f"imbalancePct >= {imb_min:.1f} and volRatio >= {vol_min:.2f} and close > vwapVal"
    elif condition == "cvd_absorption_long":
        cond_expr = f"volRatio >= {vol_min:.2f} and imbalancePct > 20.0 and close > open and cvd > cvd[1]"
    elif condition == "neg_delta_vwap":
        cond_expr = f"imbalancePct <= -{imb_min:.1f} and volRatio >= {vol_min:.2f} and close < vwapVal"
    else:
        cond_expr = f"volRatio >= {vol_min:.2f} and imbalancePct < -20.0 and close < open and cvd < cvd[1]"

    return (
        f'//@version=5\n'
        f'strategy("AlgoCRM OrderFlow: {strategy_name} ({timeframe})", overlay=true, '
        f'commission_type=strategy.commission.percent, commission_value=0.025)\n\n'
        f'slPts  = input.float({sl_pts:.1f}, "Stop Loss (Points)")\n'
        f'tgtPts = input.float({tgt_pts:.1f}, "Target (Points)")\n\n'
        f'vwapVal = ta.vwap(hlc3)\n'
        f'hlRng = math.max(high - low, syminfo.mintick)\n'
        f'buyShare = math.min(math.max((close - low) / hlRng, 0.0), 1.0)\n'
        f'buyQty = volume * buyShare\n'
        f'sellQty = volume * (1.0 - buyShare)\n'
        f'delta = buyQty - sellQty\n'
        f'imbalancePct = volume > 0 ? (delta / volume) * 100.0 : 0.0\n'
        f'volRatio = volume / ta.sma(volume, 20)\n'
        f'var float cvd = 0.0\n'
        f'if ta.change(time("D")) != 0\n'
        f'    cvd := delta\n'
        f'else\n'
        f'    cvd += delta\n\n'
        f'plot(vwapVal, "VWAP", color=color.blue, linewidth=2)\n\n'
        f'entryCond = {cond_expr}\n'
        f'if (entryCond and strategy.position_size == 0)\n'
        f'    strategy.entry("{side}", {dir_enum})\n\n'
        f'strategy.exit("SL/TGT", from_entry="{side}", loss=slPts / syminfo.mintick, profit=tgtPts / syminfo.mintick)\n'
    )


def _eval_of_slice(
    ind: pd.DataFrame,
    sig_mask: np.ndarray,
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
            if sig_mask[i]:
                in_pos = True
                entry = closes[i]
            continue

        is_eod = (i == n - 1) or (dates[i + 1] != dates[i])
        exit_p = None
        if direction == 1:
            if lows[i] <= entry - sl_points:
                exit_p = entry - sl_points
            elif highs[i] >= entry + target_points:
                exit_p = entry + target_points
            elif is_eod:
                exit_p = closes[i]
            if exit_p is not None:
                nets.append((exit_p - entry) / entry - round_trip_cost)
                in_pos = False
        else:
            if highs[i] >= entry + sl_points:
                exit_p = entry + sl_points
            elif lows[i] <= entry - target_points:
                exit_p = entry - target_points
            elif is_eod:
                exit_p = closes[i]
            if exit_p is not None:
                nets.append((entry - exit_p) / entry - round_trip_cost)
                in_pos = False

    if not nets:
        return {"trades": 0, "win_rate": 0.0, "pnl_pct": 0.0, "pf": 0.0, "dd_pct": 0.0}

    arr = np.array(nets, dtype=float)
    eq = np.cumprod(1.0 + arr)
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / peak
    wins = float(arr[arr > 0].sum())
    losses = float((-arr[arr < 0]).sum())
    pf = (wins / losses) if losses > 0 else 99.0

    return {
        "trades": len(arr),
        "win_rate": round(float((arr > 0).mean() * 100.0), 2),
        "pnl_pct": round(float((eq[-1] - 1.0) * 100.0), 2),
        "pf": round(float(pf), 3),
        "dd_pct": round(float(abs(dd.min()) * 100.0), 2),
    }


def optimize_order_flow(
    df_raw: pd.DataFrame,
    round_trip_cost: float = 0.0005,
    timeframes: tuple[str, ...] = ("3min", "5min", "15min", "30min", "1h"),
    condition_filter: str = "all",
    min_oos_trades: int = 25,
) -> list[OrderFlowCandidate]:
    """Search Order Flow parameters across timeframes/conditions and rank by Out-of-Sample PF."""
    results: list[OrderFlowCandidate] = []

    for tf in timeframes:
        df = resample_ohlcv(df_raw, tf)
        if len(df) < 300:
            continue

        ind, _ = compute_order_flow_indicators(df)
        split = int(len(ind) * 0.6)
        tr_ind, oos_ind = ind.iloc[:split], ind.iloc[split:]

        for imb_min in (40.0, 60.0):
            for vol_min in (1.5, 2.0):
                for cond, name, side, direction, rule_desc in (
                    (
                        "pos_delta_vwap",
                        "Positive Delta + Imbalance + Above VWAP",
                        "LONG",
                        1,
                        f"Buy Imbalance >= +{int(imb_min)}% AND Volume >= {vol_min}x Avg AND Close > VWAP",
                    ),
                    (
                        "cvd_absorption_long",
                        "CVD Bullish Absorption",
                        "LONG",
                        1,
                        f"Volume >= {vol_min}x Avg AND Buy Imbalance > 20% AND Rising CVD AND Green Candle",
                    ),
                    (
                        "neg_delta_vwap",
                        "Negative Delta + Imbalance + Below VWAP",
                        "SHORT",
                        -1,
                        f"Sell Imbalance <= -{int(imb_min)}% AND Volume >= {vol_min}x Avg AND Close < VWAP",
                    ),
                    (
                        "supply_absorption_short",
                        "Supply Absorption Rejection",
                        "SHORT",
                        -1,
                        f"Volume >= {vol_min}x Avg AND Sell Imbalance < -20% AND Falling CVD AND Red Candle",
                    ),
                ):
                    if condition_filter != "all" and cond != condition_filter:
                        continue
                    def _mask(f: pd.DataFrame) -> np.ndarray:
                        if cond == "pos_delta_vwap":
                            m = (f["imbalance_pct"] >= imb_min) & (f["vol_ratio"] >= vol_min) & (f["Close"] > f["vwap"])
                        elif cond == "cvd_absorption_long":
                            m = (f["vol_ratio"] >= vol_min) & (f["imbalance_pct"] > 20.0) & (f["Close"] > f["Open"]) & (f["cvd"] > f["cvd"].shift(1))
                        elif cond == "neg_delta_vwap":
                            m = (f["imbalance_pct"] <= -imb_min) & (f["vol_ratio"] >= vol_min) & (f["Close"] < f["vwap"])
                        else:
                            m = (f["vol_ratio"] >= vol_min) & (f["imbalance_pct"] < -20.0) & (f["Close"] < f["Open"]) & (f["cvd"] < f["cvd"].shift(1))
                        return m.fillna(False).to_numpy()

                    tr_mask = _mask(tr_ind)
                    oos_mask = _mask(oos_ind)

                    for sl_pts, tgt_pts in ((50.0, 120.0), (60.0, 80.0)):
                        tr_stat = _eval_of_slice(tr_ind, tr_mask, direction, sl_pts, tgt_pts, round_trip_cost)
                        oos_stat = _eval_of_slice(oos_ind, oos_mask, direction, sl_pts, tgt_pts, round_trip_cost)

                        if oos_stat["trades"] < min_oos_trades:
                            continue

                        if oos_stat["pf"] >= 1.25 and oos_stat["pnl_pct"] > 0 and tr_stat["pnl_pct"] > 0:
                            verdict = "STRONG_EDGE"
                        elif oos_stat["pf"] > 1.0 and oos_stat["pnl_pct"] > 0:
                            verdict = "MILD_EDGE"
                        else:
                            verdict = "NO_EDGE"

                        results.append(
                            OrderFlowCandidate(
                                condition=cond,
                                strategy_name=name,
                                side=side,
                                timeframe=tf,
                                min_imbalance_pct=imb_min,
                                min_vol_ratio=vol_min,
                                sl_points=sl_pts,
                                target_points=tgt_pts,
                                rule_text=rule_desc,
                                train_pnl_pct=tr_stat["pnl_pct"],
                                oos_trades=oos_stat["trades"],
                                oos_win_rate_pct=oos_stat["win_rate"],
                                oos_pnl_pct=oos_stat["pnl_pct"],
                                oos_profit_factor=oos_stat["pf"],
                                oos_max_dd_pct=oos_stat["dd_pct"],
                                verdict=verdict,
                                pine_script=build_order_flow_pine_script(
                                    name, cond, side, tf, imb_min, vol_min, sl_pts, tgt_pts
                                ),
                            )
                        )

    results.sort(key=lambda r: (r.oos_profit_factor, r.oos_pnl_pct), reverse=True)
    return results[:12]
