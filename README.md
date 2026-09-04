# regime-trader

**HMM-based regime detection trading system with walk-forward validation and risk controls**

Python 3.9+ | Alpaca Paper/Live | MIT License

---

## Quick Start

```bash
# 1. Clone and install
cd "AI Trading Bot/regime-trader"
pip install -r requirements.txt

# 2. Set credentials
cp config/credentials.yaml.example config/credentials.yaml
# Edit credentials.yaml with your Alpaca API key/secret

# 3. Train the model
python main.py --mode train-only

# 4. Run dry-run (full pipeline, no orders)
python main.py --mode dry-run

# 5. Web dashboard
streamlit run streamlit_app.py

# 6. Paper trading
python main.py --mode live  # paper_trading: true in settings.yaml
```

---

## Modes Reference

| Mode | Command | Description |
|------|---------|-------------|
| status | `python main.py --mode status` | Show last snapshot — no broker connection needed |
| dry-run | `python main.py --mode dry-run` | Full pipeline, regime detection, no orders submitted |
| live | `python main.py --mode live` | Paper or live trading via WebSocket bar feed |
| backtest | `python main.py --mode backtest` | Walk-forward backtest with HTML performance report |
| train-only | `python main.py --mode train-only` | Train and save HMM model, print regime summary |
| compare | `python main.py --mode compare` | Strategy vs SPY buy-and-hold, 60/40, equal-weight |
| stress-test | `python main.py --mode stress-test` | 2008 GFC, 2020 COVID, 2022 rate-hike periods |
| dashboard | `python main.py --mode dashboard` | Terminal dashboard — requires a running live session |

---

## System Requirements

- Python 3.9+
- Alpaca Markets account (paper or live; [alpaca.markets](https://alpaca.markets))
- ~500 MB RAM for HMM training (more n_candidates = more RAM during selection)
- ~100 MB disk for log rotation (30 rotated files at 10 MB each)

---

## Configuration

| File | Purpose |
|------|---------|
| `config/settings.yaml` | All runtime parameters — edit before running |
| `config/credentials.yaml` | Alpaca API key/secret and optional alert credentials — **never commit** |

`credentials.yaml` is listed in `.gitignore`. Copy from `credentials.yaml.example` to create it.

### Key settings in settings.yaml

```yaml
broker:
  paper_trading: true           # IMPORTANT: set false only for live trading
  symbols: [SPY, QQQ, AAPL, …] # Trading universe (first symbol drives bar events)
  limit_order_offset_pct: 0.001 # 0.1% offset on limit orders from mid-price
  order_timeout_seconds: 30     # Cancel unfilled limits after this many seconds
  default_rr_ratio: 2.0         # Take-profit = entry + 2 × |entry - stop|

hmm:
  n_candidates: [3, 4, 5, 6, 7] # State counts evaluated during BIC model selection
  stability_bars: 3              # Consecutive bars before a regime change is confirmed
  min_confidence: 0.55           # Minimum posterior probability to act on a signal

risk:
  max_risk_per_trade: 0.01       # Max % of equity risked per trade
  max_exposure: 0.80             # Max % of equity deployed simultaneously
  max_leverage: 1.25             # Hard leverage ceiling
  daily_dd_halt: 0.03            # Daily drawdown that halts all new trades
  max_dd_from_peak: 0.10         # Peak drawdown that triggers HALTED_PEAK + lock file

backtest:
  train_window: 252              # In-sample window (bars)
  test_window: 126               # Out-of-sample window (bars)
  initial_capital: 100000        # Starting capital in USD

system:
  dry_run: false                 # Full pipeline but suppress all order submission
  model_max_age_days: 7          # Retrain HMM if model file is older than this
  retrain_day: "Monday"          # Day of week for weekly background retrain
```

---

## Running Tests

```bash
# All unit and integration tests (no broker connection needed)
pytest tests/ -v

# Slow backtest tests only
pytest tests/ -m slow -v

# Paper trading integration tests (requires .env with real credentials)
pytest tests/test_paper_trading.py -m paper -v
```

Test coverage includes: HMM training and inference, no-look-ahead validation, risk manager all 15 steps, circuit breaker state machine, order lifecycle, strategy orchestration, and monitoring.

---

## Web Dashboard

```bash
streamlit run streamlit_app.py
# Opens at http://localhost:8501
# Auto-refreshes every 5 seconds
# Reads from state_snapshot.json — no API calls required
```

The Streamlit dashboard reads `state_snapshot.json` written by the live session. It does not connect to Alpaca directly. You can run it on a separate machine if `state_snapshot.json` is shared (e.g., via a mounted volume or network share).

---

## File Structure

```
regime-trader/
├── main.py                 # CLI entry point — all logic delegates to Orchestrator
├── streamlit_app.py        # Web dashboard (reads state_snapshot.json)
├── config/
│   ├── settings.yaml       # All runtime configuration
│   └── credentials.yaml    # API keys — gitignored, copy from .example
├── core/
│   ├── orchestrator.py     # Central coordinator and live trading loop
│   ├── hmm_engine.py       # HMM training, BIC selection, forward algorithm
│   ├── feature_engineering.py  # 14 OHLCV features, 252-bar rolling z-score
│   ├── regime_strategies.py    # 3 strategy tiers mapped by volatility rank
│   ├── risk_manager.py     # 15-step validation chain + CircuitBreaker
│   ├── order_executor.py   # Limit/bracket orders, timeout-cancel-retry
│   ├── position_tracker.py # REST sync + WebSocket fill updates
│   ├── alpaca_client.py    # Alpaca REST + WebSocket wrapper
│   ├── market_data.py      # Bar subscription and historical data fetch
│   ├── backtester.py       # Walk-forward backtester (IS=252, OOS=126 bars)
│   ├── performance.py      # Sharpe, Sortino, Calmar, HTML report generator
│   ├── stress_test.py      # Crisis-period historical backtests
│   ├── logger.py           # 4 rotating JSON log files + Rich console output
│   ├── alerts.py           # Rate-limited alerts: console, email, webhook
│   ├── dashboard.py        # Rich terminal dashboard (live session)
│   └── monitoring.py       # Monitoring coordinator
├── tests/
│   ├── test_integration.py
│   ├── test_paper_trading.py
│   ├── test_recovery.py
│   ├── test_hmm.py
│   ├── test_risks.py
│   ├── test_strategies.py
│   ├── test_orders.py
│   ├── test_monitoring.py
│   └── test_look_ahead.py  # Critical: verifies zero look-ahead bias
├── logs/                   # Rotating JSON logs (main, trades, alerts, regime)
├── models/                 # Saved HMM model (hmm_model.pkl)
└── state_snapshot.json     # Latest bot state — written atomically each bar
```

---

## Safety Features

**Paper trading mode (default)**
`paper_trading: true` is the default in `settings.yaml`. The startup banner displays PAPER in green or LIVE in red. Never change to `false` without understanding the implications and having validated the strategy via backtests and paper trading.

**Circuit breaker — 6-state machine**
Escalates through CLEAR → REDUCED_DAILY → HALTED_DAILY → REDUCED_WEEKLY → HALTED_WEEKLY → HALTED_PEAK based on daily, weekly, and all-time-peak drawdown thresholds. Severity only escalates; it never de-escalates within the same period. Daily and weekly states reset at market open.

**Lock file**
When `HALTED_PEAK` is triggered (drawdown exceeds `max_dd_from_peak`, default 10%), the file `trading_halted.lock` is written to disk. The system will refuse to start a new live session until you manually delete this file. This is intentional — it requires human review before trading resumes.

**Dry run**
`python main.py --mode dry-run` runs the full pipeline including regime detection, strategy generation, and risk validation, but does not submit any orders to Alpaca. Use this to verify the system before going live.

**PID file**
`regime_trader.pid` is written when a live session starts and deleted on clean shutdown. If it already exists when you try to start a new live session, startup is aborted with an error. This prevents accidentally running duplicate live sessions.

**Atomic snapshots**
`state_snapshot.json` is written by first writing to a `.tmp` file and then atomically renaming it into place. A crash between write and rename leaves the previous good snapshot intact — the file is never partially written.

---

## Risk Warning

This software is for educational and research purposes. Past performance does not guarantee future results. Always start with paper trading and validate thoroughly with backtests before deploying real capital. Never risk money you cannot afford to lose. The authors accept no responsibility for financial losses arising from use of this software.

---

## License

MIT
