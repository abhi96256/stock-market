"""CLI entrypoint for the personal 1H/4H intraday algo trading starter."""

import argparse

from src.backtester import BacktestSummary
from src.config import TradingConfig
from src.costs import calculate_breakeven_accuracy
from src.engine import evaluate_symbol, scan_watchlist
from src.paper_logger import PaperSignal, log_paper_signal


def _print_backtest_report(
    config: TradingConfig,
    source_used: str,
    summary: BacktestSummary,
    top_features: list[tuple[str, float]],
) -> None:
    be = summary.breakeven
    print("\n" + "=" * 62)
    print(f"  ALGO STARTER REPORT | {config.symbol} | {config.timeframe} (horizon={config.horizon_bars}) | src={source_used}")
    print("=" * 62)
    print(f"  Typical Move (median) : {be.typical_move_pct:.3f}%")
    print(f"  Round-Trip Cost       : {be.round_trip_cost_pct:.3f}%  (Cost share: {be.cost_share_pct:.1f}%)")
    print(f"  Breakeven Accuracy    : {be.breakeven_accuracy * 100:.2f}%")
    print(f"  Trade Threshold       : {be.recommended_threshold * 100:.2f}% (Breakeven + edge buffer)")
    print("-" * 62)
    print(f"  OOS Bars Evaluated    : {summary.total_bars}")
    print(f"  Trades Taken          : {summary.total_trades} (LONG: {summary.long_trades}, SHORT: {summary.short_trades})")
    print(f"  Win Rate (Net > 0)    : {summary.win_rate * 100:.2f}%")
    print(f"  Avg Gross / Trade     : {summary.avg_gross_pct:+.4f}%")
    print(f"  Avg Net / Trade       : {summary.avg_net_pct:+.4f}%")
    print(f"  Total Net Return      : {summary.total_net_return_pct:+.2f}%")
    print(f"  Profit Factor         : {summary.profit_factor:.2f}")
    print(f"  Max Drawdown          : {summary.max_drawdown_pct:.2f}%")
    print("-" * 62)
    print("  Top Model Features    : " + ", ".join(f"{k}({int(v)})" for k, v in top_features))
    print("=" * 62)


def _print_signal_block(signal: PaperSignal, saved_to) -> None:
    print(f"\n[LATEST SIGNAL] {signal.candle_time} | {signal.symbol} @ {signal.close_price:.2f}")
    print(
        f"  P(UP)={signal.p_up*100:.2f}% | P(DOWN)={signal.p_down*100:.2f}% | "
        f"Required>={signal.threshold_used*100:.2f}% -> ACTION: {signal.action}"
    )
    if signal.action != "NO_TRADE" and signal.stop_loss_price and signal.target_price:
        print(
            f"  ENTRY: {signal.close_price:.2f} | SL: {signal.stop_loss_price:.2f} | "
            f"TARGET: {signal.target_price:.2f} | TIME EXIT: Next {signal.timeframe} candle close"
        )
    print(f"  Logged to: {saved_to}\n")


def _run_watchlist_scan(config: TradingConfig, symbols: tuple[str, ...], source: str) -> None:
    print(f"\nScanning {len(symbols)} symbols ({config.timeframe}, cost={config.round_trip_cost*100:.2f}%)...")
    rows, errors = scan_watchlist(config, symbols, source=source)
    for err in errors:
        print(f"  [SKIP] {err}")

    print("\n" + "=" * 92)
    print(f"  WATCHLIST SCANNER | {config.timeframe} | Exit: SL/Target or Next {config.timeframe} Candle Close")
    print("=" * 92)
    print(
        f"  {'SYMBOL':<14} {'ACTION':<9} {'ENTRY':>9} {'SL':>9} {'TARGET':>9} "
        f"{'P(UP)':>7} {'P(DN)':>7} {'REQ':>7} {'PF':>5}"
    )
    print("-" * 92)
    for _, summary, sig in rows:
        sl_str = f"{sig.stop_loss_price:.2f}" if sig.stop_loss_price else "-"
        tgt_str = f"{sig.target_price:.2f}" if sig.target_price else "-"
        print(
            f"  {sig.symbol:<14} {sig.action:<9} {sig.close_price:>9.2f} {sl_str:>9} {tgt_str:>9} "
            f"{sig.p_up*100:>6.1f}% {sig.p_down*100:>6.1f}% {sig.threshold_used*100:>6.1f}% "
            f"{summary.profit_factor:>5.2f}"
        )
    print("=" * 92)
    actionable = [sig for _, _, sig in rows if sig.action != "NO_TRADE"]
    if actionable:
        print(f"  {len(actionable)} actionable signal(s) logged to {config.log_path}\n")
    else:
        print("  No high-probability setups right now (all NO_TRADE). Cash is also a position.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Personal 1H/4H Intraday Algo Starter")
    parser.add_argument("--mode", choices=["backtest", "signal", "scan", "breakeven"], default="backtest")
    parser.add_argument("--symbol", default="^NSEI", help="Ticker symbol (e.g., ^NSEI, RELIANCE.NS)")
    parser.add_argument("--watchlist", default="", help="Comma-separated symbols for --mode scan")
    parser.add_argument("--timeframe", choices=["1h", "4h"], default="1h")
    parser.add_argument("--horizon", type=int, default=1, help="Forward bars to predict")
    parser.add_argument("--source", choices=["auto", "yfinance", "synthetic"], default="auto")
    parser.add_argument("--cost", type=float, default=0.0005, help="Round-trip cost fraction (0.0005 = 0.05%)")
    parser.add_argument("--move", type=float, default=0.0028, help="Typical move for breakeven mode")
    args = parser.parse_args()

    config = TradingConfig(
        symbol=args.symbol,
        timeframe=args.timeframe,
        horizon_bars=args.horizon,
        round_trip_cost=args.cost,
    )

    if args.mode == "breakeven":
        report = calculate_breakeven_accuracy(args.move, config.round_trip_cost, config.edge_buffer)
        print(f"\nMove: {report.typical_move_pct:.2f}% | Cost: {report.round_trip_cost_pct:.3f}%")
        print(f"Cost Share: {report.cost_share_pct:.1f}% | Breakeven: {report.breakeven_accuracy*100:.2f}%")
        print(f"Recommended Trade Threshold: {report.recommended_threshold*100:.2f}%\n")
        return

    if args.mode == "scan":
        symbols = (
            tuple(s.strip() for s in args.watchlist.split(",") if s.strip())
            if args.watchlist
            else config.default_watchlist
        )
        _run_watchlist_scan(config, symbols, source=args.source)
        return

    source_used, summary, signal, top_features = evaluate_symbol(config, source=args.source)
    if args.mode == "backtest":
        _print_backtest_report(config, source_used, summary, top_features)

    saved_to = log_paper_signal(signal, config.log_path)
    _print_signal_block(signal, saved_to)


if __name__ == "__main__":
    main()
