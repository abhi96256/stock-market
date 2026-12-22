# Personal 1H / 4H Intraday Trading Starter

Clean, modular Python starter for **personal backtesting & paper trading** (zero capital risk).

## Project Structure

```text
stock market/
├── main.py                # CLI entrypoint (backtest, signal, breakeven)
├── requirements.txt       # Dependencies
├── logs/
│   └── paper_signals.csv  # Auto-generated paper trade log
└── src/
    ├── config.py          # Central TradingConfig (symbol, timeframe, costs, SL, ML params)
    ├── costs.py           # Breakeven accuracy & cost-share math
    ├── data_loader.py     # DataProvider interface (YFinanceProvider, SyntheticProvider)
    ├── features.py        # Candle shape, momentum, EMA/VWAP gap, ATR, volume, time features
    ├── model.py           # Purged walk-forward LightGBM trainer & predictor
    ├── backtester.py      # Net-of-cost backtest engine (with stop-loss & drawdown)
    └── paper_logger.py    # Logs live/paper signals to CSV for verification
```

## Quick Start

### Option A: Trading CRM Web Dashboard (Click & Use, No Terminal Needed)
Double-click **`start_crm.bat`** (or run once):
```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
Then open **http://127.0.0.1:8000** in your browser. It has 5 modules:
- **Watchlist Scanner** (1-click scan across all Nifty stocks)
- **Backtest Lab** (KPIs + recent OOS trades)
- **Live Signal** (Entry, SL, Target, Max Exit card)
- **Paper Trade Journal** (Track & mark WIN/LOSS)
- **Breakeven Math** (Instant calculator)

### Option B: CLI Commands

1. **Run Walk-Forward Backtest (Nifty 1-Hour, real Yahoo Finance data):**
   ```bash
   python main.py --mode backtest --symbol ^NSEI --timeframe 1h
   ```

2. **Test 4-Hour Horizon (1h candles resampled to 4h):**
   ```bash
   python main.py --mode backtest --symbol ^NSEI --timeframe 4h
   ```

3. **Scan All Watchlist Stocks (Find Highest-Probability Setup):**
   ```bash
   python main.py --mode scan --timeframe 4h
   ```

4. **Generate & Log Latest Paper Signal (Single Symbol):**
   ```bash
   python main.py --mode signal --symbol ^NSEI --timeframe 1h
   ```

5. **Check Breakeven Math Only:**
   ```bash
   python main.py --mode breakeven --move 0.0028 --cost 0.0005
   ```

6. **Run Offline on Synthetic Data:**
   ```bash
   python main.py --mode backtest --source synthetic
   ```

## Plugging in Groww API Later

When you are ready to move from paper trading to live Groww data/execution:
1. Subclass `DataProvider` in `src/data_loader.py` as `GrowwDataProvider` using `growwapi`.
2. Keep the rest of the pipeline (`features.py`, `model.py`, `backtester.py`, `paper_logger.py`) unchanged.
