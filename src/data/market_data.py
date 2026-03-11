"""
Market data fetching via Alpaca API.

Credentials are read from environment variables:
    ALPACA_API_KEY, ALPACA_API_SECRET

Set these in a .env file (see .env.example) or export them in your shell.
"""

import os
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv
from alpaca.data import StockHistoricalDataClient, StockBarsRequest, TimeFrame

load_dotenv()


def fetch_prices(symbol: str, start: str, end: str) -> pd.DataFrame:
    """
    Fetch daily OHLCV bars for *symbol* over [start, end].

    Returns a DataFrame with DatetimeIndex and columns:
        Open, High, Low, Close, Volume
    """
    api_key = os.environ.get("ALPACA_API_KEY")
    api_secret = os.environ.get("ALPACA_API_SECRET")
    if not api_key or not api_secret:
        raise RuntimeError(
            "Alpaca credentials not found. "
            "Copy .env.example to .env and fill in your keys."
        )

    client = StockHistoricalDataClient(api_key, api_secret)
    request = StockBarsRequest(
        symbol_or_symbols=[symbol],
        timeframe=TimeFrame.Day,
        start=datetime.fromisoformat(start),
        end=datetime.fromisoformat(end),
        limit=10_000,
    )

    bars = client.get_stock_bars(request)
    df = bars.df.xs(symbol).sort_index()
    df = df[["open", "high", "low", "close", "volume"]].copy()
    df.columns = ["Open", "High", "Low", "Close", "Volume"]
    df.index = pd.to_datetime(df.index.date)  # strip timezone, keep date
    return df
