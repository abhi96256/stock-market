"""CSV logger for paper-trading signals so predictions can be verified against reality."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import pandas as pd


@dataclass(frozen=True)
class PaperSignal:
    """Single paper-trade decision generated from the latest closed candle."""

    candle_time: str
    symbol: str
    timeframe: str
    horizon_bars: int
    close_price: float
    p_up: float
    p_down: float
    breakeven_accuracy: float
    threshold_used: float
    action: str  # "LONG", "SHORT", or "NO_TRADE"
    stop_loss_price: float | None
    target_price: float | None = None


def log_paper_signal(signal: PaperSignal, log_path: Path) -> Path:
    """Append a paper signal row to CSV, creating parent directories if needed."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "logged_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "candle_time": signal.candle_time,
        "symbol": signal.symbol,
        "timeframe": signal.timeframe,
        "horizon_bars": signal.horizon_bars,
        "close_price": round(signal.close_price, 2),
        "p_up_pct": round(signal.p_up * 100.0, 2),
        "p_down_pct": round(signal.p_down * 100.0, 2),
        "breakeven_pct": round(signal.breakeven_accuracy * 100.0, 2),
        "threshold_pct": round(signal.threshold_used * 100.0, 2),
        "action": signal.action,
        "stop_loss_price": round(signal.stop_loss_price, 2) if signal.stop_loss_price else "",
        "target_price": round(signal.target_price, 2) if signal.target_price else "",
        "actual_outcome": "PENDING",
    }
    df_row = pd.DataFrame([row])
    if log_path.exists():
        existing = pd.read_csv(log_path, on_bad_lines="skip")
        if list(existing.columns) != list(df_row.columns):
            combined = pd.concat([existing, df_row], ignore_index=True)
            combined.to_csv(log_path, index=False)
            return log_path
        df_row.to_csv(log_path, mode="a", header=False, index=False)
    else:
        df_row.to_csv(log_path, index=False)
    return log_path
