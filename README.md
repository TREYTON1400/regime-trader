# regime-trader

**HMM-based equities regime detection with walk-forward validation, risk controls, and Alpaca integration**

Python 3.9.6 · Alpaca paper/live · MIT License

A Hidden Markov Model classifies the current market regime from engineered OHLCV
features. Regimes map to strategy tiers, every candidate trade passes a risk
validation chain and circuit breaker, and orders route to Alpaca. Backtests use
walk-forward validation (in-sample 252 bars, out-of-sample 126) with an explicit
no-look-ahead test in the suite.

---

## Quick Start

```bash
# 1. Clone
mkdir -p ~/Developer
cd ~/Developer
git clone https://github.com/TREYTON1400/regime-trader.git
cd regime-trader

# 2. Create the environment (Python 3.9.6)
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt

# 3. Set credentials
cp .env.example .env
# Edit .env and fill in your Alpaca key and secret

# 4. Verify the install — no broker connection, no orders
.venv/bin/pytest -q -m "not paper"

# 5. Train the model
.venv/bin/python main.py --mode train-only

# 6. Dry run — full pipeline, no broker mutations
.venv/bin/python main.py --mode dry-run
```

On this machine the working copy lives at `~/Developer/regime-trader`. That is a
local convention, not a requirement — clone anywhere you like.

---

## Python Environment

Verified on **Python 3.9.6** (macOS Command Line Tools). Other 3.9.x versions
should work; newer interpreters are untested and some pinned versions publish no
wheels above 3.12.

Two dependency files, and the difference matters:

| File | Contents | Use |
|------|----------|-----|
| `requirements.lock.txt` | **74 packages, exact versions** | **Use this.** Reproduces the verified environment. |
| `requirements.txt` | 13 package names, **no versions pinned** | Historical top-level declaration. Incomplete. |

`requirements.txt` does not list every runtime dependency (Streamlit and Plotly,
among others, are missing) and pins nothing, so installing from it produces a
different and possibly non-working environment. `requirements.lock.txt` was
captured from a working install and is the reproducible source of truth.

Activation is optional — the examples here call `.venv/bin/...` directly. If you
prefer an activated shell:

```bash
source .venv/bin/activate
```

---

## Credentials

Alpaca credentials are read from **environment variables**, loaded from a local
`.env` file at the project root. Copy `.env.example` and fill it in:

```bash
cp .env.example .env
```

```
ALPACA_API_KEY=your_key_here
ALPACA_SECRET_KEY=your_secret_here
ALPACA_PAPER=true
```

`.env` is listed in `.gitignore` and is never committed.

**`ALPACA_PAPER` is not an override.** It and `broker.paper_trading` in
`config/settings.yaml` are **two independent safety inputs, and neither wins over
the other.** If both express an opinion and they disagree, startup is **refused** —
the system will not guess which one you meant:

| `broker.paper_trading` | `ALPACA_PAPER` | Result |
|---|---|---|
| `true` | `true` | PAPER |
| `true` | unset / empty | PAPER |
| `true` | `false` | **REFUSED** — conflicting mode configuration |
| `false` | `true` | **REFUSED** — conflicting mode configuration |
| `false` | `false` | LIVE request → TTY + typed confirmation required |
| `false` | unset / empty | LIVE request → TTY + typed confirmation required |
| any | anything else | **REFUSED** — unrecognized value |

Accepted spellings are `true` / `1` / `yes` / `on` and `false` / `0` / `no` /
`off`, case-insensitive. Any other non-empty value refuses startup, and the
offending value is **not** echoed back, in case a credential was pasted into the
wrong variable. Unset or empty means "no environment opinion" and defers to
`settings.yaml`.

A live request is refused before any client is constructed unless stdin is an
interactive TTY — so `cron`, `nohup`, `systemd`, CI, and piped input cannot reach
live mode — and then requires the exact typed phrase. A known key-prefix mismatch
(`PK…` paper key in live mode, or `AK…` live key in paper mode) also refuses.

Full procedure and the readiness caveat: `docs/FAQ.md` §1 and §1a.

`config/credentials.yaml` is **not** where Alpaca keys go. It holds optional
email/webhook alert credentials only, read by `core/alerts.py`, and is ignored
entirely if absent. It is gitignored. Copy from `credentials.yaml.example` only
if you want email or webhook alerts.

---

## Running

`--mode` defaults to `status` if omitted.

| Mode | Command | Description |
|------|---------|-------------|
| status | `--mode status` | Print the last snapshot. Reads `state_snapshot.json` only — no broker connection |
| train-only | `--mode train-only` | Train and save the HMM model, print a regime summary |
| backtest | `--mode backtest` | Walk-forward backtest, writes an HTML performance report |
| compare | `--mode compare` | Strategy vs SPY buy-and-hold, 60/40, and equal-weight |
| stress-test | `--mode stress-test` | 2008 GFC, 2020 COVID, and 2022 rate-hike periods |
| dry-run | `--mode dry-run` | Full pipeline with **no broker mutations** — see below |
| dashboard | `--mode dashboard` | Terminal dashboard; requires a running live session |
| **live** | `--mode live` | **Submits real orders.** See the warning below |

Additional options:

| Option | Effect |
|--------|--------|
| `--config PATH` | Alternate settings file (default `config/settings.yaml`) |
| `--symbols SYM [SYM ...]` | Override the trading universe from `settings.yaml` |
| `--no-dashboard` | Suppress the terminal dashboard |

### Dry run

`--mode dry-run` runs the complete pipeline — market data, regime detection,
signal generation, risk validation — and **performs no broker mutations**. Every
call site that would submit, modify, cancel, or close is guarded and logs what it
*would* have done instead. This is verified by `tests/test_dry_run_safety.py`,
which includes a static audit that fails if any unguarded mutating call is
introduced.

Dry run still reads from the broker (account state, positions, market data) and
still advances in-memory state, so the simulation stays faithful.

### ⚠️ Live trading

`--mode live` **submits real orders to Alpaca.** With
`broker.paper_trading: true` those orders go to a paper account. Reaching a
**live account with real money** requires `broker.paper_trading: false` *and*
`ALPACA_PAPER` either set to `false` or removed — setting only one of them is a
conflict and refuses startup. See the resolution matrix under Credentials above.

Before ever running live: validate with `--mode backtest`, then `--mode
stress-test`, then `--mode dry-run`, then an extended period against a paper
account. Read the Risk Warning at the end of this file.

### Web dashboard

```bash
.venv/bin/streamlit run streamlit_app.py     # http://localhost:8501
```

Reads `state_snapshot.json` written by the live session. It does not connect to
Alpaca directly.

---

## Crypto

**Crypto is enabled by default.** `broker.crypto_symbols` lists `BTC/USD`,
`ETH/USD`, and `SOL/USD`, sized at `crypto_allocation_scale: 0.5` relative to the
stock allocation, and a live session subscribes a separate 24/7 `CryptoDataStream`
alongside the equity bar feed. Set `crypto_symbols: []` to disable it.

**The regime driving those positions is borrowed, not derived.** The HMM is
trained on daily **SPY** equity bars, and the crypto path reuses the last known
stock-market regime to choose its target allocation — there is no crypto-specific
model. That borrowed regime is freshness-gated, so a stale equity label cannot
authorise new crypto exposure, but the underlying question of whether crypto
should borrow an equity regime at all remains an open architectural decision. See
`docs/ARCHITECTURE.md` for the crypto-specific spread bounds, quote-age
semantics, venue minimum quantities, and symbol-identity handling.

---

## Testing

```bash
# Safety suites — nullable account handling and dry-run guarantees
.venv/bin/pytest tests/test_account_null_safety.py tests/test_dry_run_safety.py -v

# Everything except the live paper-account tests
.venv/bin/pytest -q -m "not paper"

# Paper integration tests — CONNECTS TO YOUR ALPACA PAPER ACCOUNT
.venv/bin/pytest -q -m "paper"
```

Two markers are registered: `paper` (requires paper-trading credentials) and
`slow`.

**The `paper` tests make real API calls** to the Alpaca paper account in your
`.env`. They read account state, market status, and positions; they do not place
orders. The module skips itself entirely when `ALPACA_API_KEY` or
`ALPACA_SECRET_KEY` is absent.

**A bare `pytest` does not run them.** `pytest.ini` sets
`addopts = -m "not paper"`, so the paper suite is deselected by default and
requires an explicit `-m paper` to run. The default invocation is fully offline
and makes no broker call.

Coverage includes HMM training and inference, no-look-ahead validation, the risk
manager chain, circuit breaker state machine, order lifecycle, recovery,
orchestration, monitoring, and the two safety suites above.

---

## Safety Behavior

**Nullable broker fields are handled explicitly.** alpaca-py declares most
`TradeAccount` fields as `Optional`, so the account response can legitimately
contain `None`. `get_account()` handles each field by risk class rather than
coercing blindly:

- Money fields (`equity`, `cash`, `buying_power`, `portfolio_value`) fall back to
  `0.0` — zero usable capital rather than a crash or an invented balance.
- `daytrade_count` is `Optional[int]`; `None` is preserved, never fabricated as `0`.
- `pattern_day_trader` records `None` as `False`. This is an informational flag
  only and is not used as trading-safety clearance anywhere.

**Unknown block state fails closed.** If `trading_blocked` or `account_blocked`
comes back `None`, it is treated as **`True`** — blocked. `bool(None)` would
evaluate to `False` and silently report an account as tradable that the broker
never cleared. Every `None` is logged by field name.

**Dry run does not mutate broker state.** No order is submitted, modified,
cancelled, or closed under `--mode dry-run`. Enforced at every call site and
covered by a static audit test.

**Circuit breaker — 6 states.** Escalates CLEAR → REDUCED_DAILY → HALTED_DAILY →
REDUCED_WEEKLY → HALTED_WEEKLY → HALTED_PEAK on daily, weekly, and peak
drawdown. Severity only escalates within a period; daily and weekly states reset
at market open.

**Lock file.** `HALTED_PEAK` writes `trading_halted.lock`. The system refuses to
start a new live session until it is deleted by hand — deliberate, so a human
reviews before trading resumes.

**PID file.** `regime_trader.pid` is written on live start and removed on clean
shutdown, preventing duplicate live sessions.

**Atomic snapshots.** `state_snapshot.json` is written to a `.tmp` file and
renamed into place, so a crash never leaves a partially written snapshot.

**Secrets and runtime state stay out of Git** — see below.

---

## Repository Hygiene

These exist locally and are gitignored. They are never committed and are not on
GitHub:

| Path | Contents |
|------|----------|
| `.env` | Alpaca credentials |
| `config/credentials.yaml` | Optional alert credentials |
| `.venv/` | Virtual environment — rebuild from `requirements.lock.txt` |
| `data/` | Cached OHLCV parquet files |
| `logs/` | Rotating JSON logs |
| `models/` | Trained HMM model (`hmm_model.pkl`) |
| `state_snapshot.json` | Live session state |
| `regime_trader.pid` | Live session PID |

A fresh clone contains no credentials, no market data, and no runtime state. Add
`.env` and train a model before running.

---

## Configuration

| File | Purpose |
|------|---------|
| `config/settings.yaml` | All runtime parameters — review before running |
| `config/credentials.yaml` | Optional alert credentials only — **gitignored** |

### Key settings

```yaml
broker:
  paper_trading: true            # true = paper, false = live (dangerous)
  symbols: [SPY, QQQ, AAPL, …]  # Trading universe (first symbol drives bar events)
  limit_order_offset_pct: 0.001  # 0.1% offset on limit orders from mid-price
  order_timeout_seconds: 30      # Cancel unfilled limits after this many seconds
  default_rr_ratio: 2.0          # Take-profit = entry + 2 × |entry - stop|

hmm:
  n_candidates: [3, 4, 5, 6, 7]  # State counts evaluated during BIC selection
  stability_bars: 3              # Consecutive bars before a regime change is confirmed
  min_confidence: 0.55           # Minimum posterior probability to act on a signal

risk:
  max_risk_per_trade: 0.01       # Max % of equity risked per trade
  max_exposure: 0.80             # Max % of equity deployed simultaneously
  max_leverage: 1.25             # Hard leverage ceiling
  daily_dd_halt: 0.03            # Daily drawdown that halts new trades
  max_dd_from_peak: 0.10         # Peak drawdown that triggers HALTED_PEAK + lock file

backtest:
  train_window: 252              # In-sample window (bars)
  test_window: 126               # Out-of-sample window (bars)
  initial_capital: 100000        # Starting capital in USD

system:
  dry_run: false                 # Full pipeline but suppress all order submission
  model_max_age_days: 7          # Retrain HMM if the model file is older than this
  retrain_day: "Monday"          # Day of week for the weekly background retrain
```

---

## System Requirements

- Python 3.9.6
- Alpaca Markets account, paper or live ([alpaca.markets](https://alpaca.markets))
- ~500 MB RAM for HMM training (more `n_candidates` = more RAM during selection)
- ~100 MB disk for log rotation (30 rotated files at 10 MB each)

---

## Project Structure

```
regime-trader/
├── main.py                     # CLI entry point — delegates to Orchestrator
├── streamlit_app.py            # Web dashboard (reads state_snapshot.json)
├── requirements.lock.txt       # Exact 74-package environment — use this
├── requirements.txt            # Unpinned top-level list (historical)
├── .env.example                # Credential template
├── config/
│   ├── settings.yaml           # All runtime configuration
│   └── credentials.yaml.example# Optional alert credentials template
├── core/
│   ├── orchestrator.py         # Central coordinator and live trading loop
│   ├── hmm_engine.py           # HMM training, BIC selection, forward algorithm
│   ├── feature_engineering.py  # 14 OHLCV features, 252-bar rolling z-score
│   ├── regime_strategies.py    # Strategy tiers mapped by volatility rank
│   ├── risk_manager.py         # Validation chain + CircuitBreaker
│   ├── order_executor.py       # Protected limit-order submit, timeout-cancel-retry
│   ├── position_tracker.py     # REST sync + WebSocket fill updates
│   ├── alpaca_client.py        # Alpaca REST + WebSocket wrapper
│   ├── market_data.py          # Bar subscription and historical fetch
│   ├── backtester.py           # Walk-forward backtester (IS=252, OOS=126)
│   ├── performance.py          # Sharpe, Sortino, Calmar, HTML report
│   ├── stress_test.py          # Crisis-period historical backtests
│   ├── logger.py               # Rotating JSON logs + Rich console output
│   ├── alerts.py               # Rate-limited console/email/webhook alerts
│   ├── dashboard.py            # Rich terminal dashboard
│   └── monitoring.py           # Monitoring coordinator
├── tests/
│   ├── test_account_null_safety.py  # Nullable broker fields, fail-closed blocks
│   ├── test_dry_run_safety.py       # Dry run performs no broker mutations
│   ├── test_look_ahead.py           # Critical: verifies zero look-ahead bias
│   ├── test_paper_trading.py        # Live paper-account integration (marker: paper)
│   ├── test_integration.py, test_recovery.py, test_hmm.py,
│   ├── test_risks.py, test_strategies.py, test_orders.py,
│   └── test_monitoring.py, test_orchestrator.py
└── docs/
    ├── ARCHITECTURE.md
    ├── RUNBOOK.md
    └── FAQ.md
```

**This listing is representative, not exhaustive.** `core/` now holds **22
modules** and `tests/` holds **33 files**; the tree above names the ones most
useful for orientation. Modules not listed include `data_freshness.py`,
`spread_policy.py`, `symbol_policy.py`, `quantity_policy.py`, and
`trading_calendar.py`, which carry the execution-quote gate, spread policy,
symbol canonicalization, venue quantity rules, and the NYSE session calendar.
`docs/ARCHITECTURE.md` is the authoritative component reference; run
`ls core/ tests/` for the current contents.

---

## Known Technical Debt

Deliberately not addressed during the migration to this repository. Recorded here
so the decisions are visible rather than forgotten:

- **Python 3.9.6 is an older runtime.** It is what the verified environment uses.
  Upgrading requires re-validating every pinned dependency.
- **urllib3 emits a LibreSSL compatibility warning.** The Command Line Tools
  Python links against LibreSSL 2.8.3 while urllib3 v2 expects OpenSSL 1.1.1+.
  Cosmetic in practice; an OpenSSL-linked Python would clear it.
- **The HMM and scikit-learn paths emit numerical warnings** — divide-by-zero,
  overflow, invalid value — during fitting. Common in EM, but in a
  regime-detection system they can indicate a collapsing state and deserve
  investigation rather than suppression.
- **`requirements.txt` is stale and unpinned.** It omits several runtime
  dependencies and still lists `alpaca-trade-api`, the deprecated SDK, which the
  code does not import. `requirements.lock.txt` is authoritative.
- **Dependency modernization is future work.**

---

## Risk Warning

This software is for educational and research purposes. Past performance does not
guarantee future results. Always start with paper trading and validate thoroughly
with backtests before deploying real capital. Never risk money you cannot afford
to lose. The authors accept no responsibility for financial losses arising from
use of this software.

---

## License

MIT
