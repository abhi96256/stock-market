"""FastAPI backend for the Personal Trading CRM Dashboard."""

from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pandas as pd

from src.config import TradingConfig
from src.costs import calculate_breakeven_accuracy
from src.data_loader import load_market_data, parse_csv_ohlcv
from src.engine import evaluate_dataframe, evaluate_symbol, scan_watchlist
from src.optimizer import optimize_strategies
from src.order_flow import optimize_order_flow, run_order_flow_backtest
from src.paper_logger import log_paper_signal
from src.rule_strategy import run_rule_backtest

app = FastAPI(title="Personal Trading CRM")
BASE_CFG = TradingConfig()
WEB_INDEX = Path("web/index.html")


class ScanRequest(BaseModel):
    timeframe: str = "4h"
    cost: float = 0.0005
    source: str = "auto"
    watchlist: str = ""


class SymbolRequest(BaseModel):
    symbol: str = "^NSEI"
    timeframe: str = "4h"
    cost: float = 0.0005
    source: str = "auto"


class OutcomeUpdateRequest(BaseModel):
    row_index: int
    outcome: str  # "WIN", "LOSS", or "PENDING"


class CsvBacktestRequest(BaseModel):
    filename: str = "uploaded.csv"
    csv_text: str
    timeframe: str = "as_is"
    cost: float = 0.0005
    stop_loss_pct: float = 0.008


class RuleBacktestRequest(BaseModel):
    symbol: str = "^NSEI"
    timeframe: str = "5min"
    macd_min: float = 10.0
    stop_loss_val: float = 20.0
    target_val: float = 40.0
    sl_tgt_unit: str = "points"  # "points" or "pct"
    brokerage_pct: float = 0.03  # 0.03% round-trip brokerage + taxes
    slippage_pct: float = 0.02   # 0.02% round-trip slippage
    csv_text: str = ""
    filename: str = ""


class OptimizeRequest(BaseModel):
    symbol: str = "^NSEI"
    timeframe: str = "all"  # "all", "3min", "5min", "15min", "30min", "1h", "4h"
    side: str = "both"  # "both", "long", "short"
    risk_style: str = "balanced"  # "scalp", "balanced", "swing"
    brokerage_pct: float = 0.03
    slippage_pct: float = 0.02
    min_oos_trades: int = 30
    csv_text: str = ""
    filename: str = ""


class OrderFlowRequest(BaseModel):
    symbol: str = "^NSEI"
    timeframe: str = "15min"
    condition: str = "pos_delta_vwap"
    min_imbalance_pct: float = 35.0
    min_vol_ratio: float = 1.3
    stop_loss_val: float = 50.0
    target_val: float = 100.0
    sl_tgt_unit: str = "points"
    brokerage_pct: float = 0.03
    slippage_pct: float = 0.02
    csv_text: str = ""
    filename: str = ""


@app.get("/")
def serve_ui() -> FileResponse:
    return FileResponse(WEB_INDEX)


@app.get("/api/config")
def get_config() -> dict:
    return {
        "default_symbol": BASE_CFG.symbol,
        "default_timeframe": "4h",
        "default_cost": BASE_CFG.round_trip_cost,
        "watchlist": list(BASE_CFG.default_watchlist),
    }


@app.get("/api/breakeven")
def api_breakeven(move: float = 0.0028, cost: float = 0.0005) -> dict:
    rep = calculate_breakeven_accuracy(max(move, 1e-5), max(cost, 0.0), BASE_CFG.edge_buffer)
    return {
        "typical_move_pct": round(rep.typical_move_pct, 3),
        "cost_pct": round(rep.round_trip_cost_pct, 3),
        "cost_share_pct": round(rep.cost_share_pct, 1),
        "breakeven_pct": round(rep.breakeven_accuracy * 100.0, 2),
        "threshold_pct": round(rep.recommended_threshold * 100.0, 2),
    }


@app.post("/api/scan")
def api_scan(req: ScanRequest) -> dict:
    cfg = TradingConfig(timeframe=req.timeframe, round_trip_cost=req.cost)
    symbols = (
        tuple(s.strip() for s in req.watchlist.split(",") if s.strip())
        if req.watchlist.strip()
        else cfg.default_watchlist
    )
    rows, errors = scan_watchlist(cfg, symbols, source=req.source)
    items = []
    for _, summary, sig in rows:
        items.append(
            {
                "symbol": sig.symbol,
                "candle_time": sig.candle_time,
                "action": sig.action,
                "entry": round(sig.close_price, 2),
                "sl": round(sig.stop_loss_price, 2) if sig.stop_loss_price else None,
                "target": round(sig.target_price, 2) if sig.target_price else None,
                "p_up_pct": round(sig.p_up * 100.0, 1),
                "p_down_pct": round(sig.p_down * 100.0, 1),
                "req_pct": round(sig.threshold_used * 100.0, 1),
                "profit_factor": round(summary.profit_factor, 2) if summary.profit_factor != float("inf") else 99.0,
                "net_return_pct": round(summary.total_net_return_pct, 2),
            }
        )
    return {"items": items, "errors": errors, "timeframe": req.timeframe}


def _format_backtest_response(
    cfg: TradingConfig,
    source_used: str,
    summary,
    signal,
    top_features: list[tuple[str, float]],
) -> dict:
    trades = []
    if not summary.trades_df.empty:
        tail_trades = summary.trades_df.tail(25).iloc[::-1]
        for _, r in tail_trades.iterrows():
            trades.append(
                {
                    "timestamp": str(r["timestamp"]),
                    "side": r["side"],
                    "entry_price": round(float(r["entry_price"]), 2),
                    "p_up_pct": round(float(r["p_up"]) * 100.0, 1),
                    "stopped_out": bool(r["stopped_out"]),
                    "net_return_pct": round(float(r["net_return"]) * 100.0, 3),
                }
            )
    return {
        "symbol": cfg.symbol,
        "timeframe": cfg.timeframe,
        "source": source_used,
        "typical_move_pct": round(summary.breakeven.typical_move_pct, 3),
        "cost_share_pct": round(summary.breakeven.cost_share_pct, 1),
        "breakeven_pct": round(summary.breakeven.breakeven_accuracy * 100.0, 2),
        "threshold_pct": round(summary.breakeven.recommended_threshold * 100.0, 2),
        "total_bars": summary.total_bars,
        "total_trades": summary.total_trades,
        "long_trades": summary.long_trades,
        "short_trades": summary.short_trades,
        "win_rate_pct": round(summary.win_rate * 100.0, 2),
        "avg_gross_pct": round(summary.avg_gross_pct, 4),
        "avg_net_pct": round(summary.avg_net_pct, 4),
        "total_net_return_pct": round(summary.total_net_return_pct, 2),
        "profit_factor": round(summary.profit_factor, 2) if summary.profit_factor != float("inf") else 99.0,
        "max_drawdown_pct": round(summary.max_drawdown_pct, 2),
        "top_features": [{"name": k, "importance": int(v)} for k, v in top_features],
        "recent_trades": trades,
        "latest_signal": {
            "candle_time": signal.candle_time,
            "action": signal.action,
            "entry": round(signal.close_price, 2),
            "sl": round(signal.stop_loss_price, 2) if signal.stop_loss_price else None,
            "target": round(signal.target_price, 2) if signal.target_price else None,
            "p_up_pct": round(signal.p_up * 100.0, 2),
            "p_down_pct": round(signal.p_down * 100.0, 2),
        },
    }


@app.post("/api/backtest")
def api_backtest(req: SymbolRequest) -> dict:
    cfg = TradingConfig(symbol=req.symbol, timeframe=req.timeframe, round_trip_cost=req.cost)
    source_used, summary, signal, top_features = evaluate_symbol(cfg, source=req.source)
    return _format_backtest_response(cfg, source_used, summary, signal, top_features)


@app.post("/api/backtest-csv")
def api_backtest_csv(req: CsvBacktestRequest) -> dict:
    df = parse_csv_ohlcv(req.csv_text, resample_to=req.timeframe)
    cfg = TradingConfig(
        symbol=req.filename,
        timeframe=req.timeframe,
        round_trip_cost=req.cost,
        stop_loss_pct=req.stop_loss_pct,
    )
    source_used, summary, signal, top_features = evaluate_dataframe(df, cfg, source_used="csv_upload")
    return _format_backtest_response(cfg, source_used, summary, signal, top_features)


@app.post("/api/rule-backtest")
def api_rule_backtest(req: RuleBacktestRequest) -> dict:
    if req.csv_text.strip():
        df = parse_csv_ohlcv(req.csv_text, resample_to=req.timeframe)
        label = req.filename or "uploaded.csv"
    else:
        tf = req.timeframe if req.timeframe in ("1h", "4h", "1d") else "1h"
        df, _ = load_market_data(req.symbol, period="730d", timeframe=tf, source="auto")
        label = req.symbol

    total_cost_frac = max(0.0, (req.brokerage_pct + req.slippage_pct) / 100.0)
    res = run_rule_backtest(
        df=df,
        timeframe=req.timeframe,
        macd_min=req.macd_min,
        stop_loss_val=req.stop_loss_val,
        target_val=req.target_val,
        sl_tgt_unit=req.sl_tgt_unit,
        round_trip_cost=total_cost_frac,
    )
    return {
        "symbol": label,
        "timeframe": res.timeframe,
        "total_bars": res.total_bars,
        "total_trades": res.total_trades,
        "winning_trades": res.winning_trades,
        "win_rate_pct": res.win_rate_pct,
        "total_net_return_pct": res.total_net_return_pct,
        "profit_factor": res.profit_factor,
        "max_drawdown_pct": res.max_drawdown_pct,
        "latest_values": res.latest_values,
        "equity_curve": res.equity_curve,
        "recent_trades": res.recent_trades,
    }


class OrderFlowOptimizeRequest(BaseModel):
    symbol: str = "^NSEI"
    timeframe: str = "all"
    condition: str = "all"
    brokerage_pct: float = 0.03
    slippage_pct: float = 0.02
    csv_text: str = ""
    filename: str = ""


@app.post("/api/order-flow-optimize")
def api_order_flow_optimize(req: OrderFlowOptimizeRequest) -> dict:
    if req.csv_text.strip():
        df = parse_csv_ohlcv(req.csv_text, resample_to="as_is")
        label = req.filename or "uploaded.csv"
        tfs = ("3min", "5min", "15min", "30min", "1h") if req.timeframe == "all" else (req.timeframe,)
    else:
        df, _ = load_market_data(req.symbol, period="730d", timeframe="1h", source="auto")
        label = req.symbol
        tfs = ("1h", "4h") if req.timeframe == "all" else (req.timeframe if req.timeframe in ("1h", "4h", "1d") else "1h",)

    total_cost_frac = max(0.0, (req.brokerage_pct + req.slippage_pct) / 100.0)
    candidates = optimize_order_flow(
        df_raw=df,
        round_trip_cost=total_cost_frac,
        timeframes=tfs,
        condition_filter=req.condition,
    )
    return {
        "symbol": label,
        "cost_pct": round(total_cost_frac * 100.0, 3),
        "candidates": [
            {
                "condition": c.condition,
                "strategy_name": c.strategy_name,
                "side": c.side,
                "timeframe": c.timeframe,
                "min_imbalance_pct": c.min_imbalance_pct,
                "min_vol_ratio": c.min_vol_ratio,
                "sl_points": c.sl_points,
                "target_points": c.target_points,
                "rule_text": c.rule_text,
                "train_pnl_pct": c.train_pnl_pct,
                "oos_trades": c.oos_trades,
                "oos_win_rate_pct": c.oos_win_rate_pct,
                "oos_pnl_pct": c.oos_pnl_pct,
                "oos_profit_factor": c.oos_profit_factor,
                "oos_max_dd_pct": c.oos_max_dd_pct,
                "verdict": c.verdict,
                "pine_script": c.pine_script,
            }
            for c in candidates
        ],
    }


@app.post("/api/optimize")
def api_optimize(req: OptimizeRequest) -> dict:
    if req.csv_text.strip():
        df = parse_csv_ohlcv(req.csv_text, resample_to="as_is")
        label = req.filename or "uploaded.csv"
        tfs = ("3min", "5min", "15min", "30min", "1h") if req.timeframe == "all" else (req.timeframe,)
    else:
        df, _ = load_market_data(req.symbol, period="730d", timeframe="1h", source="auto")
        label = req.symbol
        tfs = ("1h", "4h") if req.timeframe == "all" else (req.timeframe if req.timeframe in ("1h", "4h", "1d") else "1h",)

    total_cost_frac = max(0.0, (req.brokerage_pct + req.slippage_pct) / 100.0)
    candidates = optimize_strategies(
        df_raw=df,
        round_trip_cost=total_cost_frac,
        timeframes=tfs,
        side_filter=req.side,
        risk_style=req.risk_style,
        min_oos_trades=req.min_oos_trades,
    )
    return {
        "symbol": label,
        "cost_pct": round(total_cost_frac * 100.0, 3),
        "candidates": [
            {
                "name": c.name,
                "side": c.side,
                "timeframe": c.timeframe,
                "conditions_text": c.conditions_text,
                "sl_points": c.sl_points,
                "target_points": c.target_points,
                "train_trades": c.train_trades,
                "train_pnl_pct": c.train_pnl_pct,
                "oos_trades": c.oos_trades,
                "oos_win_rate_pct": c.oos_win_rate_pct,
                "oos_pnl_pct": c.oos_pnl_pct,
                "oos_profit_factor": c.oos_profit_factor,
                "oos_max_dd_pct": c.oos_max_dd_pct,
                "avg_win_pct": c.avg_win_pct,
                "avg_loss_pct": c.avg_loss_pct,
                "verdict": c.verdict,
                "pine_script": c.pine_script,
            }
            for c in candidates
        ],
    }


@app.post("/api/order-flow-backtest")
def api_order_flow_backtest(req: OrderFlowRequest) -> dict:
    if req.csv_text.strip():
        df = parse_csv_ohlcv(req.csv_text, resample_to=req.timeframe)
        label = req.filename or "uploaded.csv"
    else:
        tf = req.timeframe if req.timeframe in ("1h", "4h", "1d") else "1h"
        df, _ = load_market_data(req.symbol, period="730d", timeframe=tf, source="auto")
        label = req.symbol

    total_cost_frac = max(0.0, (req.brokerage_pct + req.slippage_pct) / 100.0)
    res = run_order_flow_backtest(
        df=df,
        timeframe=req.timeframe,
        condition=req.condition,
        min_imbalance_pct=req.min_imbalance_pct,
        min_vol_ratio=req.min_vol_ratio,
        stop_loss_val=req.stop_loss_val,
        target_val=req.target_val,
        sl_tgt_unit=req.sl_tgt_unit,
        round_trip_cost=total_cost_frac,
    )
    return {
        "symbol": label,
        "timeframe": res.timeframe,
        "strategy_name": res.strategy_name,
        "side": res.side,
        "has_true_orderbook": res.has_true_orderbook,
        "total_bars": res.total_bars,
        "total_trades": res.total_trades,
        "winning_trades": res.winning_trades,
        "win_rate_pct": res.win_rate_pct,
        "total_net_return_pct": res.total_net_return_pct,
        "profit_factor": res.profit_factor,
        "max_drawdown_pct": res.max_drawdown_pct,
        "latest_values": res.latest_values,
        "equity_curve": res.equity_curve,
        "recent_trades": res.recent_trades,
    }


class OrderFlowOptimizeRequest(BaseModel):
    symbol: str = "^NSEI"
    timeframe: str = "all"
    condition: str = "all"
    brokerage_pct: float = 0.03
    slippage_pct: float = 0.02
    csv_text: str = ""
    filename: str = ""


@app.post("/api/order-flow-optimize")
def api_order_flow_optimize(req: OrderFlowOptimizeRequest) -> dict:
    if req.csv_text.strip():
        df = parse_csv_ohlcv(req.csv_text, resample_to="as_is")
        label = req.filename or "uploaded.csv"
        tfs = ("3min", "5min", "15min", "30min", "1h") if req.timeframe == "all" else (req.timeframe,)
    else:
        df, _ = load_market_data(req.symbol, period="730d", timeframe="1h", source="auto")
        label = req.symbol
        tfs = ("1h", "4h") if req.timeframe == "all" else (req.timeframe if req.timeframe in ("1h", "4h", "1d") else "1h",)

    total_cost_frac = max(0.0, (req.brokerage_pct + req.slippage_pct) / 100.0)
    candidates = optimize_order_flow(
        df_raw=df,
        round_trip_cost=total_cost_frac,
        timeframes=tfs,
        condition_filter=req.condition,
    )
    return {
        "symbol": label,
        "cost_pct": round(total_cost_frac * 100.0, 3),
        "candidates": [
            {
                "condition": c.condition,
                "strategy_name": c.strategy_name,
                "side": c.side,
                "timeframe": c.timeframe,
                "min_imbalance_pct": c.min_imbalance_pct,
                "min_vol_ratio": c.min_vol_ratio,
                "sl_points": c.sl_points,
                "target_points": c.target_points,
                "rule_text": c.rule_text,
                "train_pnl_pct": c.train_pnl_pct,
                "oos_trades": c.oos_trades,
                "oos_win_rate_pct": c.oos_win_rate_pct,
                "oos_pnl_pct": c.oos_pnl_pct,
                "oos_profit_factor": c.oos_profit_factor,
                "oos_max_dd_pct": c.oos_max_dd_pct,
                "verdict": c.verdict,
                "pine_script": c.pine_script,
            }
            for c in candidates
        ],
    }


@app.post("/api/signal")
def api_signal(req: SymbolRequest) -> dict:
    cfg = TradingConfig(symbol=req.symbol, timeframe=req.timeframe, round_trip_cost=req.cost)
    source_used, summary, signal, _ = evaluate_symbol(cfg, source=req.source)
    log_paper_signal(signal, cfg.log_path)
    return {
        "symbol": signal.symbol,
        "timeframe": signal.timeframe,
        "source": source_used,
        "candle_time": signal.candle_time,
        "action": signal.action,
        "entry": round(signal.close_price, 2),
        "sl": round(signal.stop_loss_price, 2) if signal.stop_loss_price else None,
        "target": round(signal.target_price, 2) if signal.target_price else None,
        "p_up_pct": round(signal.p_up * 100.0, 2),
        "p_down_pct": round(signal.p_down * 100.0, 2),
        "threshold_pct": round(signal.threshold_used * 100.0, 2),
        "profit_factor": round(summary.profit_factor, 2) if summary.profit_factor != float("inf") else 99.0,
    }


@app.get("/api/logs")
def api_logs() -> dict:
    if not BASE_CFG.log_path.exists():
        return {"rows": []}
    df = pd.read_csv(BASE_CFG.log_path)
    df = df.fillna("")
    rows = []
    for idx in range(len(df) - 1, -1, -1):
        row = df.iloc[idx].to_dict()
        row["row_index"] = idx
        rows.append(row)
    return {"rows": rows[:100]}


@app.post("/api/logs/outcome")
def api_update_outcome(req: OutcomeUpdateRequest) -> dict:
    if not BASE_CFG.log_path.exists():
        return {"ok": False, "error": "Log file not found."}
    df = pd.read_csv(BASE_CFG.log_path)
    if req.row_index < 0 or req.row_index >= len(df):
        return {"ok": False, "error": "Invalid row index."}
    df.loc[req.row_index, "actual_outcome"] = req.outcome
    df.to_csv(BASE_CFG.log_path, index=False)
    return {"ok": True}
