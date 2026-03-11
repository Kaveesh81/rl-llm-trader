"""
Technical indicator computation.

All functions operate on a DataFrame with columns: Open, High, Low, Close, Volume.
Returns the same DataFrame with indicator columns appended.
"""

import numpy as np
import pandas as pd


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append a curated set of technical indicators to *df*.

    Indicators added
    ----------------
    - Return          : daily close-to-close return
    - RSI_14          : Relative Strength Index (14-day)
    - MACD            : MACD line (12/26 EMA diff)
    - MACD_Signal     : 9-day EMA of MACD
    - BB_Pct          : Bollinger Band position  (Close - lower) / (upper - lower)
    - ATR_14_Norm     : ATR(14) normalised by Close
    - Volume_Change   : daily volume rate-of-change
    - OBV_Norm        : On-Balance Volume normalised by its rolling std
    """
    df = df.copy()
    close = df["Close"]

    # --- Returns ---
    df["Return"] = close.pct_change()

    # --- RSI (14) ---
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI_14"] = 100 - 100 / (1 + rs)

    # --- MACD ---
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # --- Bollinger Band % position ---
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    upper = sma20 + 2 * std20
    lower = sma20 - 2 * std20
    band_width = (upper - lower).replace(0, np.nan)
    df["BB_Pct"] = (close - lower) / band_width

    # --- ATR (14), normalised ---
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - close.shift()).abs(),
            (df["Low"] - close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["ATR_14_Norm"] = tr.rolling(14).mean() / close

    # --- Volume Change ---
    df["Volume_Change"] = df["Volume"].pct_change()

    # --- OBV, normalised ---
    direction = np.sign(close.diff()).fillna(0)
    obv = (direction * df["Volume"]).cumsum()
    obv_std = obv.rolling(20).std().replace(0, np.nan)
    df["OBV_Norm"] = obv / obv_std

    # Drop rows with NaN introduced by rolling windows
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


# Columns used as RL state features (excluding OHLCV which are raw prices)
FEATURE_COLS = [
    "Return",
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "BB_Pct",
    "ATR_14_Norm",
    "Volume_Change",
    "OBV_Norm",
]
