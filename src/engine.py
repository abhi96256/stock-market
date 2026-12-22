"""Shared evaluation engine reused by both CLI (main.py) and Web CRM (app.py)."""

from dataclasses import replace
import pandas as pd

from src.backtester import BacktestSummary, run_backtest
from src.config import TradingConfig
from src.data_loader import load_context_data, load_market_data
from src.features import FEATURE_COLUMNS, prepare_dataset
from src.model import walk_forward_predict
from src.paper_logger import PaperSignal, log_paper_signal


def generate_latest_signal(
    config: TradingConfig,
    latest_features,
    latest_close: float,
    final_up_model,
    final_down_model,
    breakeven_acc: float,
    threshold: float,
) -> PaperSignal:
    """Compute latest actionable signal with Entry, SL, and Target."""
    p_up = float(final_up_model.predict_proba(latest_features[FEATURE_COLUMNS])[:, 1][0])
    p_down = float(final_down_model.predict_proba(latest_features[FEATURE_COLUMNS])[:, 1][0])
    trend_ok = float(latest_features["adx_proxy"].iloc[0]) >= config.min_trend_strength

    if trend_ok and p_up >= threshold and p_up > p_down:
        action = "LONG"
        sl_price = latest_close * (1.0 - config.stop_loss_pct)
        target_price = latest_close * (1.0 + config.target_pct)
    elif trend_ok and config.allow_short and p_down >= threshold and p_down > p_up:
        action = "SHORT"
        sl_price = latest_close * (1.0 + config.stop_loss_pct)
        target_price = latest_close * (1.0 - config.target_pct)
    else:
        action = "NO_TRADE"
        sl_price = None
        target_price = None

    return PaperSignal(
        candle_time=str(latest_features.index[0]),
        symbol=config.symbol,
        timeframe=config.timeframe,
        horizon_bars=config.horizon_bars,
        close_price=latest_close,
        p_up=p_up,
        p_down=p_down,
        breakeven_accuracy=breakeven_acc,
        threshold_used=threshold,
        action=action,
        stop_loss_price=sl_price,
        target_price=target_price,
    )


def evaluate_dataframe(
    df: pd.DataFrame,
    config: TradingConfig,
    source_used: str,
    context: dict | None = None,
) -> tuple[str, BacktestSummary, PaperSignal, list[tuple[str, float]]]:
    """Run features, walk-forward LightGBM, backtest, and latest signal on an OHLCV DataFrame."""
    labeled_df, latest_features = prepare_dataset(
        df,
        horizon_bars=config.horizon_bars,
        min_target_move=config.min_target_move,
        context=context,
    )
    wf_result = walk_forward_predict(
        labeled_df=labeled_df,
        feature_cols=FEATURE_COLUMNS,
        train_bars=config.train_bars,
        step_bars=config.step_bars,
        horizon_bars=config.horizon_bars,
        random_state=config.random_state,
    )
    summary = run_backtest(
        labeled_df,
        wf_result.oos_p_up,
        wf_result.oos_p_down,
        config,
    )
    latest_close = float(df["Close"].loc[latest_features.index[0]])
    signal = generate_latest_signal(
        config=config,
        latest_features=latest_features,
        latest_close=latest_close,
        final_up_model=wf_result.final_up_model,
        final_down_model=wf_result.final_down_model,
        breakeven_acc=summary.breakeven.breakeven_accuracy,
        threshold=summary.breakeven.recommended_threshold,
    )
    return source_used, summary, signal, wf_result.top_features


def evaluate_symbol(
    config: TradingConfig,
    source: str = "auto",
    shared_context: dict | None = None,
) -> tuple[str, BacktestSummary, PaperSignal, list[tuple[str, float]]]:
    """Run data load, features, walk-forward LightGBM, backtest, and latest signal."""
    df, source_used = load_market_data(
        symbol=config.symbol,
        period=config.period,
        timeframe=config.timeframe,
        source=source,
    )
    context = shared_context
    if context is None:
        context = load_context_data(
            primary_index=df.index,
            period=config.period,
            timeframe=config.timeframe,
            source=source,
        )
    return evaluate_dataframe(df, config, source_used, context=context)


def scan_watchlist(
    config: TradingConfig,
    symbols: tuple[str, ...],
    source: str = "auto",
) -> tuple[list[tuple[float, BacktestSummary, PaperSignal]], list[str]]:
    """Scan all symbols in watchlist and return sorted results + skipped errors."""
    base_df, _ = load_market_data(symbols[0], config.period, config.timeframe, source=source)
    shared_context = load_context_data(base_df.index, config.period, config.timeframe, source=source)

    rows: list[tuple[float, BacktestSummary, PaperSignal]] = []
    errors: list[str] = []
    for sym in symbols:
        sym_cfg = replace(config, symbol=sym)
        try:
            _, summary, signal, _ = evaluate_symbol(
                sym_cfg, source=source, shared_context=shared_context
            )
            edge_margin = max(signal.p_up, signal.p_down) - signal.threshold_used
            if signal.action != "NO_TRADE":
                log_paper_signal(signal, config.log_path)
            rows.append((edge_margin, summary, signal))
        except Exception as exc:
            errors.append(f"{sym}: {exc}")

    rows.sort(key=lambda item: (item[2].action != "NO_TRADE", item[0]), reverse=True)
    return rows, errors
