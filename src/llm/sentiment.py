"""
FinBERT-based sentiment feature extraction for financial news.

Workflow
--------
1. Fetch news headlines for a ticker from Yahoo Finance.
2. Run each headline through ProsusAI/finbert (a BERT model fine-tuned
   on financial phrases from the Financial PhraseBank dataset).
3. Aggregate per-week: mean positive / negative / neutral probabilities
   become additional state features for the RL agent.

FinBERT reference
-----------------
Araci, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained
Language Models. https://arxiv.org/abs/1908.10063

Note on historical coverage
---------------------------
Yahoo Finance's free news API returns the most recent ~25 articles per ticker.
For richer historical coverage use the Alpaca News API or a paid news provider.
Weeks without headlines fall back to neutral sentiment (0.33 / 0.33 / 0.33).
"""

import warnings
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Model loading (lazy — only downloaded on first call)
# ---------------------------------------------------------------------------

_pipeline = None


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        try:
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
                pipeline,
            )
        except ImportError as e:
            raise ImportError(
                "transformers and torch are required for sentiment features. "
                "Run:  pip install transformers torch"
            ) from e

        print("Loading FinBERT (ProsusAI/finbert) — downloading on first run...")
        tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
        _pipeline = pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            top_k=None,
            truncation=True,
            max_length=512,
        )
    return _pipeline


# ---------------------------------------------------------------------------
# News fetching
# ---------------------------------------------------------------------------


def fetch_headlines(ticker: str) -> pd.DataFrame:
    """
    Fetch recent news headlines for *ticker* via yfinance.

    Returns a DataFrame with columns: date (datetime), title (str).
    """
    stock = yf.Ticker(ticker)
    news = stock.news or []

    records = []
    for item in news:
        pub_ts = item.get("content", {}).get("pubDate") or item.get("providerPublishTime")
        title = (
            item.get("content", {}).get("title")
            or item.get("title", "")
        )
        if not title:
            continue
        if isinstance(pub_ts, (int, float)):
            from datetime import datetime
            pub_date = datetime.fromtimestamp(pub_ts)
        elif isinstance(pub_ts, str):
            pub_date = pd.to_datetime(pub_ts)
        else:
            continue
        records.append({"date": pub_date, "title": title})

    if not records:
        return pd.DataFrame(columns=["date", "title"])

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    return df.sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _score_headlines(headlines: list) -> np.ndarray:
    """
    Run FinBERT on a list of headline strings.

    Returns np.ndarray([positive, negative, neutral]) — mean across headlines.
    """
    neutral = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float32)
    if not headlines:
        return neutral

    finbert = _get_pipeline()
    results = finbert(headlines)

    pos_scores, neg_scores, neu_scores = [], [], []
    for scores in results:
        for s in scores:
            lbl = s["label"].lower()
            if lbl == "positive":
                pos_scores.append(s["score"])
            elif lbl == "negative":
                neg_scores.append(s["score"])
            else:
                neu_scores.append(s["score"])

    return np.array(
        [
            np.mean(pos_scores) if pos_scores else 1 / 3,
            np.mean(neg_scores) if neg_scores else 1 / 3,
            np.mean(neu_scores) if neu_scores else 1 / 3,
        ],
        dtype=np.float32,
    )


# ---------------------------------------------------------------------------
# Weekly alignment
# ---------------------------------------------------------------------------


def build_sentiment_array(
    ticker: str,
    price_index: pd.DatetimeIndex,
    lookback_days: int,
    days_per_week: int = 5,
    verbose: bool = True,
) -> np.ndarray:
    """
    Build a sentiment array aligned to the tradeable weeks in *price_index*.

    Parameters
    ----------
    ticker        : stock symbol (e.g. "SPY")
    price_index   : full DatetimeIndex of the price DataFrame
    lookback_days : number of lookback days used in the env (to skip initial rows)
    days_per_week : step size in days (default 5)
    verbose       : print progress

    Returns
    -------
    np.ndarray of shape (n_weeks, 3) — [positive, negative, neutral]
    """
    if verbose:
        print(f"  Fetching headlines for {ticker}...")
    news_df = fetch_headlines(ticker)

    # Determine week start indices (mirrors WeeklyTradingEnv._week_starts)
    week_start_indices = list(
        range(lookback_days, len(price_index) - days_per_week, days_per_week)
    )
    n_weeks = len(week_start_indices)

    sentiment = np.zeros((n_weeks, 3), dtype=np.float32)

    if verbose:
        print(f"  Scoring sentiment for {n_weeks} weeks...")

    for i, t in enumerate(week_start_indices):
        week_start = price_index[t]
        week_end = price_index[min(t + days_per_week - 1, len(price_index) - 1)]

        if len(news_df) > 0:
            mask = (news_df["date"] >= week_start) & (news_df["date"] <= week_end)
            headlines = news_df.loc[mask, "title"].tolist()
        else:
            headlines = []

        sentiment[i] = _score_headlines(headlines)

    coverage = np.sum(sentiment[:, 0] != 1 / 3)  # weeks with real data
    if verbose:
        print(f"  Sentiment coverage: {coverage}/{n_weeks} weeks have headlines")

    return sentiment
