"""
Weekly trading environment for reinforcement learning.

Design
------
- Timestep : one trading week (5 business days)
- Episode  : one calendar year of trading weeks (~52 steps)
- State    : flattened lookback window of daily technical features
             + optional FinBERT sentiment vector for the current week
             + binary position flag (0 = flat, 1 = long)
- Actions  : 0 = hold current position
             1 = go long  (buy at Friday close, hold through next week)
             2 = go flat  (close / stay in cash)
- Reward   : (equity_end_of_week - equity_start_of_week) / initial_cash
             A small transaction cost is deducted on position changes.
"""

from typing import Optional

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

DAYS_PER_WEEK = 5


class WeeklyTradingEnv(gym.Env):
    """
    Parameters
    ----------
    price_df : pd.DataFrame
        Daily DataFrame with feature columns (output of indicators.add_indicators).
        Must have a DatetimeIndex sorted in ascending order.
    feature_cols : list[str]
        Column names to include in the observation window.
    sentiment_arr : np.ndarray, optional
        Shape (n_weeks, 3) — [positive, negative, neutral] FinBERT scores,
        one row per tradeable week.  Pass None to disable sentiment features.
    lookback_weeks : int
        Number of historical weeks the agent observes (default 4 → 20 days).
    initial_cash : float
        Starting portfolio cash in USD.
    transaction_cost : float
        Fractional cost applied to portfolio equity on each position change.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        price_df: pd.DataFrame,
        feature_cols: list,
        sentiment_arr: Optional[np.ndarray] = None,
        lookback_weeks: int = 4,
        initial_cash: float = 10_000.0,
        transaction_cost: float = 0.001,
    ):
        super().__init__()

        self.feature_cols = feature_cols
        self.lookback = lookback_weeks * DAYS_PER_WEEK
        self.initial_cash = initial_cash
        self.transaction_cost = transaction_cost

        # Normalise feature matrix (z-score, fit on full series)
        raw = price_df[feature_cols].values.astype(np.float32)
        self._mu = np.nanmean(raw, axis=0)
        self._sigma = np.nanstd(raw, axis=0) + 1e-8
        self._features = np.nan_to_num((raw - self._mu) / self._sigma).astype(np.float32)

        # Close prices for P&L calculation
        self._closes = price_df["Close"].values.astype(np.float32)

        # Week start indices: the first day of each tradeable week
        # (the lookback window must fit before it)
        self._week_starts = list(
            range(self.lookback, len(self._features) - DAYS_PER_WEEK, DAYS_PER_WEEK)
        )
        self._n_weeks = len(self._week_starts)

        # Sentiment: pre-aligned array (n_weeks, 3) or None
        self._sentiment = sentiment_arr
        self._n_sent = 3 if sentiment_arr is not None else 0

        # Observation space
        obs_dim = self.lookback * len(feature_cols) + self._n_sent + 1  # +1 position
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)

        self._week_idx = 0
        self.position = 0
        self.cash = initial_cash
        self.shares = 0.0

    # ------------------------------------------------------------------
    # Gym interface
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._week_idx = 0
        self.position = 0
        self.cash = self.initial_cash
        self.shares = 0.0
        return self._obs(), {}

    def step(self, action: int):
        t = self._week_starts[self._week_idx]

        # Prices at the week boundary
        price_entry = float(self._closes[t])                       # week open (Mon)
        price_exit = float(self._closes[t + DAYS_PER_WEEK - 1])   # week close (Fri)

        equity_before = self._equity(price_entry)
        prev_position = self.position

        # Update position
        if action == 1:
            self.position = 1
        elif action == 2:
            self.position = 0
        # action == 0 → no change

        # Deduct transaction cost on position change
        if self.position != prev_position:
            self.cash -= equity_before * self.transaction_cost

        # Execute trade at week open
        if self.position == 1 and self.shares == 0.0:
            if price_entry > 0:
                self.shares = self.cash / price_entry
                self.cash = 0.0
        elif self.position == 0 and self.shares > 0.0:
            self.cash += self.shares * price_exit
            self.shares = 0.0

        equity_after = self._equity(price_exit)
        reward = float((equity_after - equity_before) / self.initial_cash)

        self._week_idx += 1
        terminated = self._week_idx >= self._n_weeks
        if terminated:
            self._week_idx = self._n_weeks - 1  # clamp for final obs

        return self._obs(), reward, terminated, False, {"equity": equity_after}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _equity(self, price: float) -> float:
        return self.cash + self.shares * price

    def _obs(self) -> np.ndarray:
        t = self._week_starts[self._week_idx]
        window = self._features[t - self.lookback : t].flatten()

        if self._sentiment is not None and self._week_idx < len(self._sentiment):
            sent = self._sentiment[self._week_idx].astype(np.float32)
        else:
            sent = np.zeros(self._n_sent, dtype=np.float32)

        return np.concatenate([window, sent, [self.position]]).astype(np.float32)
