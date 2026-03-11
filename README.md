# RL + LLM Trading System

A reinforcement learning agent that learns weekly trading decisions from market price series, augmented with sentiment and narrative features derived from financial news via **FinBERT** — a BERT model fine-tuned on financial text.

The project tests a core hypothesis: *does grounding an RL policy in LLM-extracted market sentiment improve trading decisions compared to price-based features alone?*

---

## Overview

| Component | Description |
|---|---|
| **RL Agent** | PPO (Proximal Policy Optimization) via Stable-Baselines3 |
| **Environment** | Custom Gymnasium env — weekly timestep, episodic P&L reward |
| **Price Features** | RSI, MACD, Bollinger Band position, ATR, OBV, volume change |
| **Sentiment Features** | Weekly FinBERT scores (positive / negative / neutral) from news headlines |
| **Data** | Alpaca Markets API — daily OHLCV bars |
| **Experiment** | Ablation: Baseline (price only) vs. LLM-Augmented (price + sentiment) |

---

## Architecture

```
                    ┌─────────────────────────────────────┐
  News headlines    │          LLM Feature Extractor       │
  (yfinance)  ───►  │  ProsusAI/FinBERT  →  [pos, neg, neu] │
                    └──────────────────┬──────────────────┘
                                       │  weekly sentiment vector
                                       ▼
  Alpaca API  ──► OHLCV  ──► Technical  ──► State = [ lookback window  ]
  (daily bars)             Indicators        [ × 8 indicator features  ]
                                             [ + 3 sentiment features  ] ← optional
                                             [ + 1 position flag       ]
                                       │
                                       ▼
                            ┌──────────────────┐
                            │   PPO Agent      │
                            │  MLP Policy      │
                            │  γ = 0.99        │
                            └────────┬─────────┘
                                     │  action ∈ {hold, long, flat}
                                     ▼
                            ┌──────────────────┐
                            │  WeeklyTradingEnv│
                            │  step = 1 week   │
                            │  reward = ΔP&L   │
                            └──────────────────┘
```

---

## Environment Design

The `WeeklyTradingEnv` advances by **one trading week (5 business days)** per step. At each step the agent:

1. **Observes** a 4-week lookback window of normalised daily technical features, the current week's FinBERT sentiment vector, and a binary position flag.
2. **Decides** one of three actions:
   - `0` — hold current position
   - `1` — go long (buy at week open)
   - `2` — go flat (close / stay in cash)
3. **Receives** a reward equal to the normalised equity change over the week. A transaction cost of 0.1% is deducted on position changes to penalise overtrading.

Episodes span the full training period; the agent is evaluated on a held-out test year.

---

## FinBERT Sentiment

[ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) is a BERT model fine-tuned on ~5,000 financial news sentences from the Financial PhraseBank (Malo et al., 2014). For each trading week the system:

1. Fetches recent news headlines for the ticker (Yahoo Finance).
2. Runs each headline through FinBERT to obtain `(positive, negative, neutral)` probabilities.
3. Averages across the week's headlines to produce a 3-dimensional sentiment vector.
4. Appends this vector to the agent's state representation.

Weeks without available headlines fall back to neutral sentiment `(0.33, 0.33, 0.33)`.

> **Note on historical coverage:** Yahoo Finance's free API returns recent articles only. For comprehensive historical sentiment, consider the Alpaca News API or a paid news provider.

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/Kaveesh81/rl-llm-trader.git
cd rl-llm-trader
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

> FinBERT (~440 MB) is downloaded automatically from Hugging Face on first run.

### 2. Configure API keys

```bash
cp .env.example .env
# Edit .env and add your Alpaca paper trading keys
# Get free keys at https://alpaca.markets
```

---

## Usage

### Train both agents

```bash
python train.py
```

This trains the **Baseline** (price features only) and **LLM-Augmented** (+ FinBERT) PPO agents, evaluates them on the test period, and saves results to `results/`.

### Options

```bash
python train.py --timesteps 10000     # quick test run
python train.py --no-sentiment        # baseline only, skips FinBERT
python train.py --config config.yaml  # explicit config path
```

### Notebooks

```bash
jupyter lab
```

| Notebook | Content |
|---|---|
| `notebooks/01_data_and_features.ipynb` | Market data EDA, indicator visualisation, FinBERT demo |
| `notebooks/02_results.ipynb` | Load trained models, equity curves, return distributions |

---

## Configuration

All hyperparameters live in `config.yaml`:

```yaml
data:
  symbol: "SPY"
  train_start: "2022-01-01"
  train_end:   "2023-12-31"
  test_start:  "2024-01-01"
  test_end:    "2024-12-31"

environment:
  lookback_weeks: 4        # weeks of history in state
  initial_cash: 10000.0
  transaction_cost: 0.001  # 0.1% per trade

training:
  total_timesteps: 50000
  learning_rate: 0.0003
  gamma: 0.99
```

---

## Project Structure

```
rl-llm-trader/
├── train.py                          # Main entry point
├── config.yaml                       # Hyperparameters
├── requirements.txt
├── .env.example                      # API key template
│
├── src/
│   ├── data/
│   │   ├── market_data.py            # Alpaca OHLCV fetcher
│   │   └── indicators.py             # Technical indicator pipeline
│   ├── environment/
│   │   └── trading_env.py            # WeeklyTradingEnv (Gymnasium)
│   └── llm/
│       └── sentiment.py              # FinBERT news sentiment extractor
│
├── notebooks/
│   ├── 01_data_and_features.ipynb
│   └── 02_results.ipynb
│
└── results/
    ├── figures/                      # Generated plots
    └── models/                       # Saved PPO checkpoints
```

---

## References

- Araci, D. (2019). [FinBERT: Financial Sentiment Analysis with Pre-trained Language Models](https://arxiv.org/abs/1908.10063)
- Schulman, J. et al. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- Malo, P. et al. (2014). [Good debt or bad debt: Detecting semantic orientations in economic texts](https://doi.org/10.1002/asi.23062)

---

## Disclaimer

This project is for research and educational purposes only. It does not constitute financial advice. Past performance of any trading strategy does not guarantee future results.
