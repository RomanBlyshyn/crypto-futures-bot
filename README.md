# crypto-futures-bot

Trading bot for USDT perpetual futures on BingX. It scans the market, opens and
manages positions on the exchange and sends everything to Telegram, where I can
also control it with buttons.

The strategy itself, its parameters (`config.py`) and the research behind it are
not in this repo, so you can't run it as is. What's here is the rest of the system.

## Why

Trading by hand means sitting in front of charts, entering late, sizing by feel
and forgetting to move stops. Most signal bots just post a message and leave
the trade to you. I wanted something that does the whole loop and keeps a
journal, so I can see if the strategy actually makes money.

## What it does

- scans all BingX perpetuals on a timer, checks candle data quality, calculates indicators
- scores each coin and runs it through risk filters: max open positions, daily loss
  limit, cooldown after a stop-loss, no trading on weekends, no duplicate signals
- optional second opinion from an LLM (OpenAI, Anthropic or OpenRouter), rejected
  trades are logged with the reason
- places orders on BingX: leverage limits per coin, quantity rounding, stop-loss and
  split take-profits, retries when the exchange rejects an order
- manages open trades: break-even stop, partial take-profits, trailing exit,
  timeout around funding, emergency stop; syncs the journal with the exchange so
  manual closes are picked up too
- Telegram: trade messages, buttons to open/close, pause/resume, stats commands
- paper trading: every signal is also simulated in a separate demo book
- keeps per-coin history and stop-loss post-mortems for reports

## Backtest results

Current strategy, simulated on daily data from January 2018 to December 2026.
Trend-following on 8 large coins (BTC, ETH, BNB, XRP, LTC, ADA, SOL, DOGE),
long and short, position size scaled by volatility. Costs included: 0.05% fee,
real BingX spread, funding payments (funding data from Nov 2022).

| | |
|---|---|
| average per year | +27% |
| worst drawdown | -35% |
| profitable years | 9 of 9 |
| profitable months | 58% |
| $1000 at start | about $8,600 at the end |

By year:

| 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|
| +8% | +43% | +55% | +93% | -1% | +8% | +12% | +8% | +45% |

Risk can be set higher or lower, same logic:

| risk level | per year | worst drawdown |
|---|---|---|
| low | +19% | -24% |
| medium (default) | +27% | -35% |
| high | +41% | -50% |

Some things to keep in mind:

- profit comes in bursts when the market trends; over a week or a month it's basically
  50/50, over 6 months about 70-75% of periods were positive
- the 8 coins were picked today, in 2018 nobody knew which ones would survive
- it's a backtest, not a promise

Before this one I tested around 45 other ideas (indicator setups, ML models,
pumps, new listings, order flow, funding carry). None of them made money after
fees, so they were dropped. Every test used walk-forward splits, a random-entry
control and full costs.

## Stack

Python, pandas, numpy, `ta`, BingX REST API, Telegram Bot API, OpenAI / Anthropic /
OpenRouter, unittest (780+ tests in the full project)

## Files

| what | where |
|---|---|
| main loop | `main.py` |
| exchange | `bingx.py`, `trade_executor.py` |
| market scan | `scanner.py`, `indicators.py` |
| LLM review | `ai.py`, `ai_recommendations.py` |
| trade journal | `trade_manager.py`, `real_trading_state.py`, `signal_manager.py` |
| paper trading | `demo_engine.py`, `demo_trade_manager.py`, `breakout_shadow_manager.py` |
| Telegram | `telegram_bot.py` |
| history / observers | `learning_engine.py`, `research_*.py`, `btc_*_observer.py`, `correlation_engine.py` |
| reports | `trade_report.py`, `pattern_report.py`, `score_audit.py`, `maintenance.py` |

## Setup

Keys go into `.env`, see `.env.example`. Use BingX API keys without withdrawal
permission.

Not financial advice. Futures with leverage can lose you money fast.
