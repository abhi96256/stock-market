"""Data providers for fetching and resampling OHLCV candles."""

from abc import ABC, abstractmethod
import io
import numpy as np
import pandas as pd
import yfinance as yf


REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


class DataProvider(ABC):
    """Abstract base class for market data sources (YFinance, Groww, Synthetic)."""

    @abstractmethod
    def fetch_ohlcv(self, symbol: str, period: str, timeframe: str) -> pd.DataFrame:
        """Return OHLCV DataFrame indexed by DatetimeIndex."""


def resample_ohlcv(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Resample OHLCV candles to the target timeframe ('3min', '5min', '15min', '30min', '1h', '4h', '1d')."""
    rule_map = {
        "3min": "3min",
        "5min": "5min",
        "15min": "15min",
        "30min": "30min",
        "1h": "1h",
        "4h": "4h",
        "1d": "1D",
    }
    if timeframe not in rule_map:
        raise ValueError(f"Unsupported timeframe '{timeframe}'.")

    if timeframe == "1h" and len(df) > 2:
        median_mins = df.index.to_series().diff().dt.total_seconds().median() / 60.0
        if 45.0 <= median_mins <= 75.0:
            return df

    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    resampled = df.resample(rule_map[timeframe], origin="start_day").agg(agg)
    return resampled.dropna(subset=["Open", "Close"])


class YFinanceProvider(DataProvider):
    """Free historical & recent OHLCV provider powered by Yahoo Finance."""

    def fetch_ohlcv(self, symbol: str, period: str = "730d", timeframe: str = "1h") -> pd.DataFrame:
        raw = yf.download(
            tickers=symbol,
            period=period,
            interval="1h",
            auto_adjust=True,
            progress=False,
        )
        if raw is None or raw.empty:
            raise RuntimeError(f"No data returned from Yahoo Finance for '{symbol}'.")

        # Handle MultiIndex columns returned by newer yfinance versions
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        df = raw[REQUIRED_COLUMNS].copy()
        df = df.dropna(subset=["Open", "High", "Low", "Close"])

        if df.index.tz is not None:
            df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)

        df = df.sort_index()
        df = df[~df.index.duplicated(keep="last")]
        return resample_ohlcv(df, timeframe)


class SyntheticProvider(DataProvider):
    """Deterministic synthetic intraday generator for offline testing."""

    def __init__(self, seed: int = 42, n_days: int = 450) -> None:
        self.seed = seed
        self.n_days = n_days

    def fetch_ohlcv(self, symbol: str, period: str = "730d", timeframe: str = "1h") -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        trading_days = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=self.n_days)
        hours = [9, 10, 11, 12, 13, 14, 15]
        timestamps = [
            day + pd.Timedelta(hours=h, minutes=15)
            for day in trading_days
            for h in hours
        ]

        n = len(timestamps)
        # Regime-switching drift + slight momentum autocorrelation so ML has real signal to discover
        vol = np.where(np.sin(np.arange(n) / 140.0) > 0, 0.0028, 0.0018)
        eps = rng.normal(0.0, 1.0, size=n)
        returns = np.zeros(n)
        for i in range(1, n):
            returns[i] = 0.08 * returns[i - 1] + vol[i] * eps[i]

        close = 24000.0 * np.exp(np.cumsum(returns))
        open_ = np.roll(close, 1)
        open_[0] = 24000.0
        spread = np.abs(rng.normal(0.0015, 0.0006, size=n)) * close
        high = np.maximum(open_, close) + spread * 0.6
        low = np.minimum(open_, close) - spread * 0.6
        volume = rng.integers(500_000, 2_500_000, size=n).astype(float)

        df = pd.DataFrame(
            {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
            index=pd.DatetimeIndex(timestamps, name="Datetime"),
        )
        return resample_ohlcv(df, timeframe)


def load_market_data(
    symbol: str,
    period: str = "730d",
    timeframe: str = "1h",
    source: str = "auto",
) -> tuple[pd.DataFrame, str]:
    """Load market data using the requested source ('auto', 'yfinance', 'synthetic')."""
    if source == "synthetic":
        return SyntheticProvider().fetch_ohlcv(symbol, period, timeframe), "synthetic"

    if source == "yfinance":
        return YFinanceProvider().fetch_ohlcv(symbol, period, timeframe), "yfinance"

    try:
        df = YFinanceProvider().fetch_ohlcv(symbol, period, timeframe)
        return df, "yfinance"
    except Exception as exc:
        print(f"[WARN] Yahoo Finance fetch failed ({exc}). Falling back to synthetic data.")
        return SyntheticProvider().fetch_ohlcv(symbol, period, timeframe), "synthetic"


def load_context_data(
    primary_index: pd.DatetimeIndex,
    period: str = "730d",
    timeframe: str = "1h",
    source: str = "auto",
) -> dict[str, pd.DataFrame]:
    """Load optional market context series (India VIX, BankNifty) aligned to primary_index."""
    if source == "synthetic":
        return {}

    context: dict[str, pd.DataFrame] = {}
    provider = YFinanceProvider()
    for name, ticker in (("vix", "^INDIAVIX"), ("banknifty", "^NSEBANK")):
        try:
            ctx_df = provider.fetch_ohlcv(ticker, period=period, timeframe=timeframe)
            # Forward-fill only past/current bars onto primary index (no lookahead)
            aligned = ctx_df.reindex(primary_index, method="ffill")
            if aligned["Close"].notna().sum() > 50:
                context[name] = aligned
        except Exception:
            continue
    return context


def parse_csv_ohlcv(csv_text: str, resample_to: str | None = None) -> pd.DataFrame:
    """Parse user-uploaded CSV text into a clean OHLCV DataFrame."""
    df = pd.read_csv(io.StringIO(csv_text))
    col_map = {c.strip().lower(): c for c in df.columns}

    time_col = next((col_map[k] for k in ("datetime", "date", "time", "timestamp") if k in col_map), None)
    if time_col is None:
        raise ValueError("CSV must contain a Date/Time column (e.g. Date, Datetime, Timestamp).")

    rename = {}
    for std_name in ("Open", "High", "Low", "Close", "Volume"):
        key = std_name.lower()
        if key in col_map:
            rename[col_map[key]] = std_name
    df = df.rename(columns=rename)

    missing = [c for c in ("Open", "High", "Low", "Close") if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    df[time_col] = pd.to_datetime(df[time_col])
    df = df.set_index(time_col).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df[REQUIRED_COLUMNS].apply(pd.to_numeric, errors="coerce").dropna(subset=["Open", "High", "Low", "Close"])

    if resample_to and resample_to != "as_is":
        df = resample_ohlcv(df, resample_to)
    return df
