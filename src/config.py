"""Central configuration for data, costs, features, and walk-forward training."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TradingConfig:
    """Immutable configuration for the trading pipeline."""

    # Instrument & timeframe
    symbol: str = "^NSEI"  # Yahoo Finance ticker (e.g., ^NSEI, RELIANCE.NS)
    period: str = "730d"  # Max ~730d for 1h data on Yahoo Finance
    timeframe: str = "1h"  # "1h" or "4h" (4h is resampled from 1h)
    horizon_bars: int = 1  # Predict N bars ahead (1 = next 1h or next 4h candle)

    # Transaction costs (round-trip = entry + exit)
    round_trip_cost: float = 0.0005  # 0.05% (brokerage + STT + exchange + slippage)
    min_target_move: float = 0.0010  # Label=1 only if forward return > cost + buffer

    # Signal & risk thresholds
    edge_buffer: float = 0.015  # Require P >= breakeven + 1.5% margin of safety
    allow_short: bool = True  # Also take SHORT when P(down) >= threshold
    min_trend_strength: float = 0.25  # Regime filter: skip choppy/sideways bars
    stop_loss_pct: float = 0.008  # 0.8% hard stop-loss per trade (simulated on High/Low)
    target_pct: float = 0.010  # 1.0% reference target price for live signal output

    # Default liquid Nifty watchlist for --mode scan
    default_watchlist: tuple[str, ...] = (
        "^NSEI",
        "^NSEBANK",
        "RELIANCE.NS",
        "HDFCBANK.NS",
        "ICICIBANK.NS",
        "SBIN.NS",
        "INFY.NS",
        "TCS.NS",
        "LT.NS",
        "BHARTIARTL.NS",
        "AXISBANK.NS",
        "ITC.NS",
    )

    # Walk-forward ML settings
    train_bars: int = 1500  # Minimum bars in initial training window
    step_bars: int = 250  # Retrain every N bars (walk-forward step)
    random_state: int = 42

    # Paths
    log_path: Path = Path("logs/paper_signals.csv")
