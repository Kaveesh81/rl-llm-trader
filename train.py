"""
train.py — Main training script.

Trains two PPO agents side-by-side:
  1. Baseline    — state = price/indicator features only
  2. LLM-Aug     — state = price/indicator features + FinBERT sentiment

Usage
-----
    python train.py                        # full run with sentiment
    python train.py --no-sentiment         # baseline only, skip FinBERT
    python train.py --timesteps 20000      # quick smoke-test
    python train.py --config config.yaml   # explicit config path
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe on headless machines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from src.data.indicators import FEATURE_COLS, add_indicators
from src.data.market_data import fetch_prices
from src.environment.trading_env import DAYS_PER_WEEK, WeeklyTradingEnv
from src.llm.sentiment import build_sentiment_array

load_dotenv()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def prepare_prices(cfg: dict) -> pd.DataFrame:
    symbol = cfg["data"]["symbol"]
    start = cfg["data"]["train_start"]
    end = cfg["data"]["train_end"]
    print(f"Fetching {symbol} daily bars {start} → {end}...")
    prices = fetch_prices(symbol, start, end)
    prices = add_indicators(prices).dropna()
    print(f"  {len(prices)} trading days after indicator warm-up")
    return prices


def make_env(prices: pd.DataFrame, sentiment_arr, cfg: dict) -> WeeklyTradingEnv:
    return WeeklyTradingEnv(
        price_df=prices,
        feature_cols=FEATURE_COLS,
        sentiment_arr=sentiment_arr,
        lookback_weeks=cfg["environment"]["lookback_weeks"],
        initial_cash=cfg["environment"]["initial_cash"],
        transaction_cost=cfg["environment"]["transaction_cost"],
    )


def train_agent(env: WeeklyTradingEnv, cfg: dict, timesteps: int) -> PPO:
    model = PPO(
        "MlpPolicy",
        Monitor(env),
        learning_rate=cfg["training"]["learning_rate"],
        gamma=cfg["training"]["gamma"],
        n_steps=cfg["training"]["n_steps"],
        batch_size=cfg["training"]["batch_size"],
        seed=cfg["training"]["seed"],
        verbose=0,
    )
    model.learn(total_timesteps=timesteps)
    return model


def evaluate(model: PPO, env: WeeklyTradingEnv, n_episodes: int = 10):
    """Run *n_episodes* deterministic rollouts; return list of equity curves."""
    equity_curves = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        curve = [env.initial_cash]
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(int(action))
            curve.append(info["equity"])
            done = terminated or truncated
        equity_curves.append(curve)
    return equity_curves


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_comparison(
    baseline_curves,
    augmented_curves,
    initial_cash: float,
    save_dir: str = "results/figures",
):
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("PPO Trading Agent — Baseline vs. LLM-Augmented", fontsize=13, y=1.02)

    # --- Equity curves ---
    ax = axes[0]
    for curve in baseline_curves:
        ax.plot(curve, color="steelblue", alpha=0.35, linewidth=1)
    for curve in augmented_curves:
        ax.plot(curve, color="darkorange", alpha=0.35, linewidth=1)
    ax.axhline(initial_cash, color="grey", linestyle="--", linewidth=0.8, label="Initial cash")
    ax.plot([], [], color="steelblue", label="Baseline (price only)")
    ax.plot([], [], color="darkorange", label="LLM-Augmented (+ FinBERT)")
    ax.set_title("Equity Curves — Evaluation Episodes")
    ax.set_xlabel("Week")
    ax.set_ylabel("Portfolio Value ($)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- Final equity bar chart ---
    ax = axes[1]
    b_finals = [c[-1] for c in baseline_curves]
    a_finals = [c[-1] for c in augmented_curves]
    means = [np.mean(b_finals), np.mean(a_finals)]
    stds = [np.std(b_finals), np.std(a_finals)]
    colors = ["steelblue", "darkorange"]
    bars = ax.bar(
        ["Baseline", "LLM-Augmented"],
        means,
        yerr=stds,
        color=colors,
        alpha=0.85,
        edgecolor="black",
        capsize=5,
    )
    ax.axhline(initial_cash, color="grey", linestyle="--", linewidth=0.8)
    ax.set_title("Mean Final Portfolio Value (± std)")
    ax.set_ylabel("Portfolio Value ($)")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    out_path = os.path.join(save_dir, "comparison.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved → {out_path}")
    plt.close()


def plot_sentiment_sample(sentiment_arr: np.ndarray, save_dir: str = "results/figures"):
    """Visualise the weekly sentiment signal over time."""
    os.makedirs(save_dir, exist_ok=True)
    weeks = np.arange(len(sentiment_arr))
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.stackplot(
        weeks,
        sentiment_arr[:, 0],
        sentiment_arr[:, 1],
        sentiment_arr[:, 2],
        labels=["Positive", "Negative", "Neutral"],
        colors=["#2ecc71", "#e74c3c", "#95a5a6"],
        alpha=0.8,
    )
    ax.set_title("Weekly FinBERT Sentiment — Stacked Proportions")
    ax.set_xlabel("Week")
    ax.set_ylabel("Proportion")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(save_dir, "sentiment.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Sentiment plot saved → {path}")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Train RL + LLM trading agents")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--timesteps", type=int, default=None,
                        help="Override training timesteps (useful for quick tests)")
    parser.add_argument("--no-sentiment", action="store_true",
                        help="Skip FinBERT; train baseline agent only")
    args = parser.parse_args()

    cfg = load_config(args.config)
    timesteps = args.timesteps or cfg["training"]["total_timesteps"]
    initial_cash = cfg["environment"]["initial_cash"]
    n_eval = cfg["training"]["n_eval_episodes"]
    lookback_days = cfg["environment"]["lookback_weeks"] * DAYS_PER_WEEK

    # --- Data ---
    prices = prepare_prices(cfg)

    # --- Sentiment (FinBERT) ---
    sentiment_arr = None
    if not args.no_sentiment:
        print("\n=== Building FinBERT Sentiment Features ===")
        sentiment_arr = build_sentiment_array(
            ticker=cfg["data"]["symbol"],
            price_index=prices.index,
            lookback_days=lookback_days,
        )
        plot_sentiment_sample(sentiment_arr)

    # --- Train baseline ---
    print(f"\n=== Training Baseline Agent ({timesteps:,} timesteps) ===")
    baseline_env = make_env(prices, None, cfg)
    baseline_model = train_agent(baseline_env, cfg, timesteps)
    baseline_model.save("results/models/baseline_ppo")

    # --- Train LLM-augmented ---
    print(f"\n=== Training LLM-Augmented Agent ({timesteps:,} timesteps) ===")
    aug_env = make_env(prices, sentiment_arr, cfg)
    aug_model = train_agent(aug_env, cfg, timesteps)
    aug_model.save("results/models/augmented_ppo")

    # --- Evaluate ---
    print(f"\n=== Evaluating ({n_eval} episodes each) ===")
    baseline_curves = evaluate(baseline_model, make_env(prices, None, cfg), n_eval)
    aug_curves = evaluate(aug_model, make_env(prices, sentiment_arr, cfg), n_eval)

    b_mean = np.mean([c[-1] for c in baseline_curves])
    a_mean = np.mean([c[-1] for c in aug_curves])

    print(f"\n{'=' * 45}")
    print(f"  Initial cash:       ${initial_cash:,.2f}")
    print(f"  Baseline mean P&L:  ${b_mean - initial_cash:+,.2f}  (final ${b_mean:,.2f})")
    print(f"  Augmented mean P&L: ${a_mean - initial_cash:+,.2f}  (final ${a_mean:,.2f})")
    print(f"{'=' * 45}")

    plot_comparison(baseline_curves, aug_curves, initial_cash)
    print("\nDone. Models saved to results/models/")


if __name__ == "__main__":
    main()
