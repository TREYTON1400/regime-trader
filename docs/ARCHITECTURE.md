# regime-trader Architecture

Target audience: developer maintaining or extending this codebase.

---

## Overview

regime-trader is a fully automated equity trading system driven by a Hidden Markov Model (HMM) that classifies the market into volatility regimes. The regime classification feeds a three-tier strategy layer that adjusts allocation and leverage. Every proposed trade passes through a 15-step risk validation chain before reaching the broker. A walk-forward backtester with strict no-look-ahead controls validates the strategy offline.

The system is long-only by design. The edge is in avoiding large drawdowns by reducing equity exposure during high-volatility regimes, not in predicting price direction or going short.

---

## System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                          Orchestrator                            │
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────┐    │
│  │  MarketData  │  │  HMMEngine   │  │  FeatureEngineer   │    │
│  │  (WebSocket  │→ │  (Forward    │→ │  (14 features,     │    │
│  │   bar feed)  │  │   Algorithm) │  │   252-bar z-score) │    │
│  └──────────────┘  └──────────────┘  └────────────────────┘    │
│         │                 │                                      │
│         ↓                 ↓                                      │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │               StrategyOrchestrator                        │   │
│  │   LowVolBull  │  MidVolCautious  │  HighVolDefensive      │   │
│  │   (vol ≤ 33%) │  (vol 33–67%)   │  (vol ≥ 67%)          │   │
│  └──────────────────────────────────────────────────────────┘   │
│         │                                                        │
│         ↓                                                        │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              RiskManager (15-step chain)                  │   │
│  │  Lock → CB → Stop → Power → Spread → Dup → Trades →      │   │
│  │  Concurrent → Size → Cap → Exposure → Sector →            │   │
│  │  Leverage → Correlation → Overnight Gap                   │   │
│  └──────────────────────────────────────────────────────────┘   │
│         │                                                        │
│         ↓                                                        │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────┐    │
│  │OrderExecutor │  │PositionTrack │  │   CircuitBreaker   │    │
│  │ (protected   │  │ (WebSocket   │  │  (6-state machine) │    │
│  │ limit submit)│  │  fill feed)  │  │                    │    │
│  └──────────────┘  └──────────────┘  └────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
           ↕                                     ↕
    ┌─────────────┐                    ┌──────────────────────┐
    │ Alpaca REST │                    │     Monitoring       │
    │ + WebSocket │                    │  TradeLogger /       │
    └─────────────┘                    │  AlertManager /      │
                                       │  TerminalDashboard / │
                                       │  Streamlit Web UI    │
                                       └──────────────────────┘
```

---

## Component Details

### 1. HMMEngine (`core/hmm_engine.py`)

The HMM classifies market volatility environments — it does not predict price direction. States are learned unsupervised and then labeled by sorting on mean 1-period log return (ascending), so the lowest-return state receives the most bearish label.

**Model selection.** During `fit()`, the engine tests each candidate in `n_candidates` (default `[3, 4, 5, 6, 7]`) with `n_init` random restarts each. The candidate with the lowest BIC is selected:

```
BIC = -2 × log_likelihood + n_params × log(n_samples)
```

`n_params` is computed exactly for the chosen `covariance_type` (start probabilities + transition matrix + means + covariances).

**Forward algorithm (no look-ahead).** `predict_regime_filtered()` implements the forward recursion:

```
α_t(k) ∝ P(obs_t | state_k) × Σ_j [ α_{t-1}(j) × P(state_k | state_j) ]
```

Each α_t uses only observations up to time t. This is fundamentally different from Viterbi, which revises past states using the full sequence. Using Viterbi in a backtest introduces look-ahead bias; this engine never calls `model.predict()`.

**Stability filter.** A raw regime change is only promoted to "confirmed" after persisting for `stability_bars` (default 3) consecutive bars. During transition the previous confirmed regime is reported and position sizes are reduced by 25%. If the number of regime transitions within `flicker_window` bars exceeds `flicker_threshold`, uncertainty mode is forced regardless of the stability filter state.

**Output.** `predict_regime()` returns a `RegimeState` dataclass containing: label, state_id, probability (posterior of the effective state), full posterior vector, is_confirmed flag, consecutive_bars count, is_flickering flag, and transition probability row.

**Persistence.** `save()` / `load()` serialize the fitted model, regime labels, regime info,
BIC, training date, config, feature count, and **schema-v1 training provenance** via pickle.
Stability state is always reset after loading so that live predictions start fresh. Saves are
atomic and loads enforce provenance — see [Model Artifact Provenance](#model-artifact-provenance).

---

### 2. FeatureEngineer (`core/feature_engineering.py`)

Transforms raw OHLCV data into 14 normalized features for HMM input.

**The 14 features (canonical order):**

| Index | Name | Description |
|-------|------|-------------|
| 0 | `ret_1` | 1-period log return — used to sort regimes by expected return |
| 1 | `ret_5` | 5-period log return |
| 2 | `ret_20` | 20-period log return |
| 3 | `realized_vol_20` | 20-period annualized realized volatility — used to rank regimes by vol |
| 4 | `vol_ratio` | Short/long vol ratio (5-bar std / 20-bar std) — vol expansion signal |
| 5 | `volume_zscore` | Volume z-score vs 50-bar rolling mean |
| 6 | `volume_trend` | Relative OLS slope of 10-bar volume SMA (scale-invariant) |
| 7 | `adx_14` | 14-period ADX trend strength (via `ta` library) |
| 8 | `sma50_slope` | Relative OLS slope of 50-bar SMA normalized by SMA level |
| 9 | `rsi_zscore` | Rolling z-score of RSI(14) over a 252-bar window |
| 10 | `dist_200sma` | (close - SMA200) / SMA200 — fractional distance from trend |
| 11 | `roc_10` | 10-period rate of change |
| 12 | `roc_20` | 20-period rate of change |
| 13 | `norm_atr` | 14-period ATR divided by close price |

**Normalization.** Every feature (except `rsi_zscore`, which is pre-z-scored) is standardized with a 252-bar rolling z-score using `min_periods=window`. This removes non-stationarity and keeps all features on a comparable scale regardless of price level or market era. The rolling window is strictly backward-looking — no future bars are used.

**No look-ahead.** Computing z-scores on the full dataset produces identical values to computing them bar-by-bar, because the rolling window only ever looks back. This is verified in `tests/test_look_ahead.py`.

**Leading NaN removal.** The 200-bar SMA warmup dominates. Approximately 450 bars are dropped before the first valid feature row. The caller must supply enough history (2000 bars recommended).

---

### 3. StrategyOrchestrator (`core/regime_strategies.py`)

Maps HMM regime states to one of three strategy tiers based on each state's expected volatility rank, not its label.

**Why volatility rank, not label?** Regime labels (BULL, BEAR, CRASH, etc.) are assigned by sorting states on expected return (feature index 0). A state labeled BULL may or may not have low volatility — the two sorts are independent. The strategy layer sorts `regime_infos` by `expected_volatility` (feature index 3) to get the correct mapping.

**Three strategy tiers:**

| Tier | vol_rank | Allocation | Leverage | Stop |
|------|----------|-----------|---------|------|
| LowVolBull | rank ≤ 0.33 | 95% equity | 1.25× | max(price − 3×ATR, EMA50 − 0.5×ATR) — tighter of two |
| MidVolCautious | rank 0.33–0.67 | 95% if price > EMA50, else 60% | 1.0× | EMA50 − 0.5×ATR |
| HighVolDefensive | rank ≥ 0.67 | 60% equity | 1.0× | EMA50 − 1.0×ATR (wider, avoids whipsaw) |

**The table above is live behaviour, and it comes from hardcoded class constants — not from
configuration.** `BaseStrategy` takes no config; the values are `_TOTAL_ALLOC` / `_LEVERAGE` /
`_ALLOC_TREND_*` on the three tier classes (`core/regime_strategies.py:279-281, 315-317, 351-352`).

⚠ **`settings.yaml` carries different numbers, and only the backtester reads them.**
`strategy.low_vol_allocation: 0.85` and `strategy.high_vol_allocation: 0.40` are consumed solely by
`WalkForwardBacktester._target_allocation` (`core/backtester.py:507-518`), so a backtest allocates
**85% / 40%** where live allocates **95% / 60%**. `strategy.low_vol_leverage` has no reader at all.
Editing any of these keys does not change what the bot trades. Open finding, recorded but not
resolved here — see [Still out of scope](#still-out-of-scope).

The system is always long. Shorting was tested in walk-forward backtests and consistently destroyed returns due to: market upward drift, V-shaped recoveries that outpace the HMM's 2-3 bar confirmation lag, and short-side losses during rebounds.

**Uncertainty mode.** Triggered when any of the following are true: regime probability < `min_confidence`, `is_flickering == True`, or `is_confirmed == False`. Effect: all per-symbol position sizes are halved and leverage is forced to 1.0×. Signal reasoning strings include the uncertainty cause.

**Rebalance guard.** Signals are marked `Direction.FLAT` if the current portfolio weight for that symbol is already within `rebalance_threshold` (3 percentage points as shipped; the code fallback is 10) of the target. This prevents noise-driven churn from minor probability fluctuations each bar.

**Strategy mapping rebuild.** `update_regime_infos()` must be called after every HMM retrain so the vol-rank mapping reflects the new model's regime count and volatility ordering. The orchestrator calls this automatically.

---

### 4. RiskManager (`core/risk_manager.py`)

A sequential 15-step gate that validates every proposed trade signal. Returns on the first rejection, so earlier steps are cheaper to fail.

**The 15 steps in order:**

1. **Lock file check** — refuse if `trading_halted.lock` exists on disk
2. **Circuit breaker halt** — refuse if CB status is any HALTED state
3. **Stop-loss sanity** — for buys: `stop_loss < entry_price`; for sells: `stop_loss > entry_price`
4. **Buying power** — proposed order value must not exceed `portfolio.buying_power`
5. **Execution-quote gate** (BUY / new exposure only) — fetch exactly one execution quote and run it through structure → provenance → age → width: `assert_quote_usable` proves the book is finite, positive and uncrossed and within its asset-class age bound (`equity_quote_max_age_seconds` / `crypto_quote_max_age_seconds`), then `spread_policy.assess_spread` measures width against `equity_max_spread_bps` / per-symbol `crypto_max_spread_bps`. SELL bypasses the gate entirely. See [Execution-Quote Gate](#execution-quote-gate)
6. **Duplicate signal** — same symbol not seen within `duplicate_window_seconds` (60s)
7. **Max daily trades** — `trades_today < max_daily_trades` (20)
8. **Max concurrent positions** — new buy must not push open position count above `max_concurrent` (5)
9. **Position sizing** — compute shares via risk formula (see below); reject if result is below `min_position_dollars`
10. **Single-position cap** — `(shares × entry) / equity` must not exceed `max_single_position` (15%)
11. **Total exposure** — total portfolio deployment including the new position must not exceed `max_exposure` (80%)
12. **Sector exposure** — symbol's sector must not exceed `max_sector_exposure` (30%) after the trade — **INERT, see the note below**
13. **Leverage** — gross exposure (sum of absolute position values / equity) including the new position must not exceed `max_leverage`
14. **Correlation** — if `market_data` is available, correlation of the new symbol against all existing positions is checked; reduce if > 0.70, reject if > 0.85
15. **Overnight gap risk** — position value must not exceed the overnight gap-adjusted cap (`overnight_gap_multiplier × overnight_gap_portfolio_pct × equity` / `max_single_position`)

> **Step 12 is inert: `max_sector_exposure` cannot reject anything today.**
>
> The check itself (`risk_manager.py:558-562`) is correct. Nothing supplies it with evidence:
>
> - `Orchestrator._signal_to_trade_signal` hardcodes `sector="unknown"` (`orchestrator.py:1731`)
> - `Orchestrator._build_portfolio_state` hardcodes `sector_exposure={}` (`orchestrator.py:1757`)
> - `PositionTracker.get_portfolio_state` hardcodes `sector_exposure={}` (`position_tracker.py:904`)
>
> So `portfolio.sector_exposure.get("unknown", 0.0)` always returns `0.0`, and the step reduces to
> "reject a single order exceeding 30% of equity" — which step 10 already blocks at
> `max_single_position: 0.15`. **`max_sector_exposure: 0.30` has no effect on any decision.**
>
> This is not an oversight in the check; it is the absence of a data source, recorded in-code at
> `position_tracker.py:904` as `# no sector feed without additional data source`. No sector
> classification is fetched, cached, or configured anywhere in this repository.
>
> Whether to retire the key or acquire a sector feed is an open decision — see
> [Still out of scope](#still-out-of-scope). Note that a *working* 30% cap over the current
> universe would refuse nearly every trade, since all ten configured equities are mega-cap US
> tech/index, so "implement it" is not the obviously correct branch.

**Position sizing formula:**

```
risk_dollars = equity × max_risk_per_trade
raw_shares = risk_dollars / |entry_price - stop_loss|
cap_shares = cb_multiplier × max_single_position × equity × gap_adj / entry_price
shares = min(raw_shares, cap_shares)
```

`cb_multiplier` is 1.0 (CLEAR), 0.5 (REDUCED), or 0.0 (HALTED) depending on circuit breaker state.

**Leverage gate.** `get_permitted_leverage()` returns 1.0 (no leverage) if `regime_confidence < leverage_min_confidence` or `flicker_rate > leverage_max_flicker_rate`. This prevents leverage in ambiguous market conditions.

---

### 5. CircuitBreaker (`core/risk_manager.py`)

A six-state severity machine integrated into `RiskManager`. Severity can only escalate within a period — it never de-escalates until an explicit daily or weekly reset.

**The six states:**

| State | Trigger | Effect |
|-------|---------|--------|
| CLEAR | No breach | Normal operation, size multiplier = 1.0 |
| REDUCED_DAILY | Daily drawdown ≥ `daily_dd_reduce` (2%) | Size multiplier = 0.5 |
| HALTED_DAILY | Daily drawdown ≥ `daily_dd_halt` (2.5%) | No new trades, size multiplier = 0.0 |
| REDUCED_WEEKLY | Weekly drawdown ≥ `weekly_dd_reduce` (5%) | Size multiplier = 0.5 |
| HALTED_WEEKLY | Weekly drawdown ≥ `weekly_dd_halt` (6%) | No new trades, size multiplier = 0.0 |
| HALTED_PEAK | Peak drawdown ≥ `max_dd_from_peak` (8%) | No new trades + writes `trading_halted.lock` |

**Lock file.** `HALTED_PEAK` writes `trading_halted.lock` to disk. This file must be manually deleted before any future live session can start. The CB state machine does not delete it — human intervention is required.

**Daily/weekly reset.** `reset_daily()` clears REDUCED_DAILY and HALTED_DAILY at market open each day. `reset_weekly()` clears REDUCED_WEEKLY and HALTED_WEEKLY at Monday open. HALTED_PEAK is never automatically cleared.

**HMM fault detection.** If `HALTED_PEAK` is triggered while the regime label is bullish (contains "bull" or "bullish"), `was_hmm_wrong` is set to True. This flag is included in snapshots and logs for post-mortem review.

---

### 6. OrderExecutor (`core/order_executor.py`)

Handles protected order submission, retry reconciliation with protected cancellation, and local trailing-stop bookkeeping; legacy routes are retired (see *Retired executor routes* below). Only receives signals pre-approved by `RiskManager`.

**Limit order flow.** Orders are submitted as limit orders. The two sides are priced from
**different evidence**, and since R2-B4 that asymmetry is deliberate:

| Path | Initial limit price | Evidence |
|---|---|---|
| **Production BUY** (`submit_order`) | `signal.ask`, **verbatim** | The B1/B2-validated **decision-time quote** |
| **Production SELL** (`submit_order`) | `entry_price × (1 - limit_order_offset_pct)` | The daily **bar close** |

`limit_order_offset_pct` (0.1%) therefore no longer prices production BUYs. If the order is not
filled within `order_timeout_seconds` (30s) it is cancelled, order state is reconciled (R2-B3a), and
at most **one** bounded retry follows — priced from a **new** validated quote for BUY (R2-B3b), or
as a market order for SELL.

**No bracket orders.** Production entries are plain limit orders sent through the protected
`submit_order` path. No venue stop-loss or take-profit leg is placed. The former
`submit_bracket_order` route is retired (see *Retired executor routes* below).

**Trailing stop management.** The orchestrator calls `modify_stop()` each bar to tighten trailing stops. The new stop is accepted only if it is strictly higher than the current one (tighten-only invariant); widening is never allowed. Since the trailing-stop replacement was retired, `modify_stop()` updates the **local order record only** — it sends no broker modification, so the stop is not broker-enforced and does not survive a restart.

**Order record lifecycle.** Each order is tracked in an `OrderRecord` dataclass with fields: order_id, symbol, side, qty, status, submitted_at, filled_at, filled_avg_price, error. Status transitions: PENDING → SUBMITTED → FILLED / CANCELLED / FAILED.

**Retired executor routes (as of 2026-10-22).** These `OrderExecutor` methods keep their
signatures but refuse immediately, in every mode (dry-run, paper, live; allowed or revoked
authority). They read no position, submit nothing, poll nothing, cancel nothing, and do not
reroute to `submit_order` or to any protected boundary.

| Executor method | Raises | Retired in |
|---|---|---|
| `submit_bracket_order`, `submit_market_order`, `submit_limit_order`, `execute_rebalance` | `LegacySubmissionRefused` | F17 legacy-submission containment (`531a9d2`) |
| `close_position` (per-position close) | `LegacySubmissionRefused` | F17 close-position containment (`df2721c`) |
| `close_all_positions` (bulk liquidation wrapper) | `LegacyLiquidationRefused` | circuit-breaker L2-D2B |
| `cancel_all_orders`, `cancel_all` (bulk cancellation) | `LegacyBulkCancellationRefused` | D8-A |
| `cancel_order`, `cancel_order_by_id` (raw individual cancellation) | `LegacyCancellationRefused` | F17 raw-cancel containment |

This is about the **executor** methods only. The similarly named SDK and client methods
(`TradingClient.close_position`, `TradingClient.close_all_positions`,
`AlpacaClient.cancel_all_orders`, `AlpacaClient.liquidate_all`) still exist; the executor no
longer calls them. `AlpacaClient.liquidate_all` is reached only through the protected
`LiquidationBoundary`, which has no production caller.

What remains supported is the protected `submit_order` path, with its protected retries and
protected individual cancellation during retry reconciliation. Consequences for operators:

- **No supported executor per-position close exists.** `IntentKind.CLOSE` remains in the order
  identity vocabulary so historical journals keep decoding and a future protected close can use
  it; its presence does **not** mean a protected close is implemented.
- **Positions are not closed automatically** — not on a circuit-breaker halt and not on shutdown.
- **Shutdown admission is contained, not cancellation.** Step 1 closes ordinary admission (from the shutdown request, OD-PS1) and liquidation admission; admitted flows and an admitted liquidation may finish within one shared 30 s budget; otherwise the process enters a terminal operator hold that retains the runtime and journal. This contains supported in-process callers only (not direct boundary calls, the raw client or standalone executors) and cancels nothing.
- **D8 shutdown pass (implemented; D8 remains OPEN; not operationally approved).** On a D8-capable,
  non-dry-run runtime (`core/d8_shutdown.py`), after the drain, one journaled pass selects only
  orders this process's epoch (opened durably at startup step 7a) journaled as acknowledged, and for
  each makes one exact read and at most one DELETE request after a durable `d8_cancel_prepared_v1`.
  It never resends and never closes positions. Without a D8-capable runtime (dry run, no mutation
  runtime, or no D8 coordinator) shutdown makes no broker mutation. Working orders may remain at the
  broker and may fill after any shutdown.
- **D8 debt is replayed and blocks startup.** Replay folds every D8 record; each durable D8
  `PREPARED` — whatever outcome follows it — is D8 cancellation debt (`d8_cancel_reconciliation`), and
  the startup gate reads it directly and refuses (R-33) **before** any legacy cancellation
  reconciliation. Nothing discharges it. A reconciler result or a replay verdict never restores
  mutation authority by itself.
- **Liquidation and recovery are not wired into production.**

---

### 7. PositionTracker (`core/position_tracker.py`)

The single source of truth for portfolio state, combining REST polling with WebSocket real-time updates.

**Startup sequence.** `start()` begins the WebSocket fills stream. `sync()` polls the REST API to fetch all open positions and account equity. `reconcile()` cross-checks REST positions against the internal `TrackedPosition` dict and resolves discrepancies.

**TrackedPosition fields.** Each open position tracks: symbol, side, qty, entry_price, entry_time, current_price, stop_loss, take_profit, unrealized P&L (absolute and percent), holding period in hours, regime at entry, current regime, regime_changed flag, trade_id, and portfolio weight.

**WebSocket updates.** Fill events from the WebSocket stream update the position in real time without waiting for the next REST poll. This keeps the risk calculations in `_build_portfolio_state()` current within milliseconds of a fill.

**Peak equity tracking.** `get_peak_equity()` returns the all-time high of portfolio value, used by the circuit breaker to compute peak drawdown. Peak is updated on every REST sync.

**Thread safety.** All mutations to the internal position dict are protected by a threading.Lock. The WebSocket callback and the main trading loop can both write safely.

---

### 8. WalkForwardBacktester (`core/backtester.py`)

Implements expanding or rolling walk-forward validation with strict temporal separation between training and test data.

**Window parameters (from settings.yaml `backtest` section):**
- `train_window`: 252 bars (one trading year) — in-sample HMM training window
- `test_window`: 126 bars (half year) — out-of-sample evaluation window
- `step_size`: 126 bars — how far forward each fold advances

**Fold structure.** For each fold: features are computed on the full history up to the train end date, HMM is trained on the IS slice, `batch_predict()` runs the forward algorithm on IS+OOS combined (the OOS positions are never used to fit the model), and portfolio simulation runs on the OOS slice.

**Execution simulation.** Signal generated at bar N → fill assumed at bar N+1 open price. This 1-bar delay models the real-world latency between signal generation and order fill and prevents any bar-N close-price look-ahead in the fill price.

**Slippage.** A flat `slippage_pct` (default 0.05%) is subtracted from every fill price on buys and added on sells.

**No look-ahead guarantee.** Four controls prevent data leakage:
1. Rolling z-score windows are backward-looking with `min_periods=window`
2. `batch_predict()` uses the forward algorithm (not Viterbi) — each bar's posterior uses only past observations
3. Signal-to-fill delay of 1 bar
4. No StandardScaler fitted on OOS data

`tests/test_look_ahead.py` verifies that feature values computed on 450 bars are identical to those computed on 500 bars for the shared prefix — confirming no future data bleeds into earlier bars.

**Output.** `BacktestResult` contains: list of `BacktestFold` objects, concatenated OOS equity curve, buy-and-hold benchmark curve, and a `metrics` dict with Sharpe, Sortino, Calmar, CAGR, max drawdown, win rate, and benchmark comparison. The orchestrator generates an HTML report via `PerformanceAnalyzer`.

---

### 9. Monitoring (`core/logger.py`, `core/alerts.py`, `core/dashboard.py`, `streamlit_app.py`)

**Structured JSON logs.** `TradeLogger` maintains four rotating log files, each capped at 10 MB with 30 rotated backups kept on disk (~300 MB max):

| File | Content |
|------|---------|
| `logs/main.log` | System events, startup, shutdown, errors |
| `logs/trades.log` | Every order, fill, rejection, and modification |
| `logs/alerts.log` | All alert events with severity level |
| `logs/regime.log` | Regime changes, HMM predictions, flicker events |

Every log entry is a single-line JSON object with timestamp, level, module, and a `details` dict. Console output uses Rich for human-readable formatting with color-coded severity.

**Rate-limited alerts.** `AlertManager` enforces a minimum of `alert_rate_limit_minutes` (default 15) between repeated alerts of the same type. CRITICAL alerts bypass rate limiting. Alert types: REGIME_CHANGE, CIRCUIT_BREAKER, TRADING_HALTED_LOCK, LARGE_PNL_LOSS, LARGE_PNL_GAIN, DATA_FEED_DOWN, DATA_FEED_RESTORED, API_LOST, HMM_RETRAINED. Delivery channels: console (always on), email (SMTP, optional), webhook (Slack/Discord, optional).

**Terminal dashboard.** `TerminalDashboard` runs in a daemon thread during live sessions, refreshing a Rich table every `dashboard_refresh_seconds` (default 5) seconds. Displays: regime, confidence, circuit breaker status, equity, daily P&L, weekly P&L, open positions, and recent trades.

**Streamlit web dashboard.** `streamlit_app.py` reads `state_snapshot.json` and renders a web UI at `http://localhost:8501`. Auto-refreshes every 5 seconds. Makes no API calls — safe to run anywhere with access to the snapshot file.

---

## Data Flow: Live Trading Cycle

Each iteration is triggered by a WebSocket bar event for the primary symbol. All other symbols' bars are buffered but do not trigger a full cycle.

1. WebSocket delivers a new bar for the primary symbol (`_on_bar` callback)
2. Fetch the last 1500 bars via REST (`get_latest_bars`) — strict upper bound prevents future data
3. Compute all 14 features via `FeatureEngineer.compute_features()`
4. Run the forward algorithm via `HMMEngine.predict_regime()` — returns `RegimeState`
5. `StrategyOrchestrator.compute_allocation()` maps regime to target weights
6. For each symbol with weight drift > `rebalance_threshold`: build a `TradeSignal`, run all 15 risk checks, submit approved orders via `OrderExecutor`
7. Update trailing stops via `_update_trailing_stops()` — tighten-only, ATR multiplier varies by regime vol tier
8. Report a circuit-breaker halt once (observation only). The risk-off worker is the sole breaker evaluator; a halt blocks new strategy exposure, and **no positions are closed** — there is no automatic liquidation in this build
9. If today is `retrain_day` and not already retrained today: start background retrain thread
10. Write atomic snapshot to `state_snapshot.json` (write-to-.tmp then rename)
11. Push updated state to `TerminalDashboard`

---

## State Persistence

| File | Written by | Read by | Purpose |
|------|-----------|---------|---------|
| `state_snapshot.json` | Orchestrator every bar | Streamlit, `--mode status`, `--mode dashboard` | 13-field bot state snapshot |
| `models/hmm_model.pkl` | `HMMEngine.save()` | `HMMEngine.load()` at startup | Trained HMM model |
| `logs/*.log` | TradeLogger | Operator / debugging | Rotating JSON event logs |
| `trading_halted.lock` | CircuitBreaker on HALTED_PEAK | Orchestrator startup, RiskManager step 1 | Manual intervention marker |
| `regime_trader.pid` | main.py on live startup | main.py startup check | Duplicate session prevention |

**Snapshot fields (13 total):** `current_regime`, `regime_confidence`, `hmm_model_path`, `last_bar_time`, `session_start_equity`, `peak_equity`, `circuit_breaker_status`, `trades_today`, `weekly_pnl`, `weekly_pnl_pct`, `positions_at_close`, `session_id`, `snapshot_time`.

**Atomic write pattern:**
```python
tmp_path = snap_path.with_suffix(".tmp")
json.dump(snapshot, tmp_path.open("w"))
tmp_path.replace(snap_path)   # atomic on POSIX
```

---

## Strategy Timeframe

**The strategy, the model, and the backtests are daily.** This is not incidental:

- `system.bar_timeframe` is `1Day`, and the live loop's decision bars come from that setting.
- All three persisted-model training paths (`_train_hmm`, `_retrain_background`,
  `run_train_only`) fetch `1Day` bars explicitly.
- `run_backtest`, `run_compare`, and the stress test are daily; the stress test hardcodes `1Day`.
- `core/performance.py` annualizes with `TRADING_DAYS = 252`, `sqrt(252)`, and a daily
  risk-free rate. Every reported Sharpe, Sortino, alpha, and volatility figure assumes daily bars.
- The feature windows are daily by construction: a 252-bar rolling z-score (one trading year),
  a 200-bar SMA distance, EMA50, RSI/ADX/ATR(14), and `realized_vol × sqrt(252)`, which is
  annualization *from daily returns*.
- `hmm.min_train_bars: 252` and the backtest `train_window: 252` / `test_window: 126` are
  documented as one trading year and half a year — true only at daily frequency.

**Unsupported timeframes fail closed.** `core/market_data.resolve_timeframe()` raises
`ValueError` naming the offending value and the supported set. It does **not** substitute a
different frequency. Both `get_latest_bars()` and `get_historical_bars()` resolve through it
before any cache read, rate-limit call, or API request, so a refused call performs no client
work at all.

`TF_MAP` supports three frequencies with four aliases each — `1Day`/`1day`/`day`/`Day`,
`1Hour`/`1hour`/`hour`/`Hour`, `1Min`/`1min`/`min`/`Min`.
`canonicalize_timeframe()` collapses each group to one persisted string (`1Day`, `1Hour`,
`1Min`) so a timeframe can be stored as metadata and compared later. Alpaca `TimeFrame`
objects are never compared with `==` or `is`: they implement no `__eq__` and `TimeFrame.Day`
returns a fresh instance on each access.

**There is no five-minute strategy.** `5Min` is not in `TF_MAP` and is rejected. Supporting it
would require intraday training data, recalibrated feature windows, and different annualization
constants — none of which exist here.

### Trigger frequency is not model frequency

The bar stream wakes the system more often than the model's data frequency. `StockDataStream`
delivers at Alpaca's default subscription granularity (roughly one minute) and the crypto
stream delivers one-minute bars; `_on_bar` uses that event only as a **trigger** and then
re-fetches daily bars over REST for the actual decision.

A faster trigger does **not** make the HMM an intraday model. The regime, the allocation, and
the order price all derive from daily bars regardless of how often the loop wakes.

This trigger/data split is **not** a designed intraday execution architecture — the code
contains no intraday execution pricing, and the order price is the latest daily close. It is a
known architectural decision still open, recorded here so the split is not mistaken for either
a bug or a finished design.

---

## Model Artifact Provenance

`models/hmm_model.pkl` records what it was trained on, and loads enforce it.

### Schema v1

| Field | Purpose |
|-------|---------|
| `artifact_schema_version` | `1`. Absent ⇒ a **legacy** artifact predating provenance tracking |
| `training_timeframe` | Canonical timeframe string, currently `"1Day"` |
| `training_symbol` | Symbol whose bars produced the training features |
| `n_features` | Feature-vector width; pre-existing field, now **validated** on load |

All previously persisted fields are retained: `model`, `n_regimes`, `regime_labels`,
`regime_info`, `bic`, `training_date`, `config`, `n_features`.

**Provenance describes the actual training operation, not an intended setting.** Each
persisted-training path passes one `TRAINING_TIMEFRAME` value to *both* the data request and
the artifact tag, and one `training_symbol` variable to both. There is no second place for the
fetch and the tag to diverge, so a model cannot be labelled `1Day` while having been fitted on
something else. Provenance is deliberately **not** read from `system.bar_timeframe` at save
time: that would record the intent rather than the fact.

`training_timeframe` is canonicalized before storage, so `fit(timeframe="day")` persists
`"1Day"`.

Feature *names* and a feature-schema version are **not** recorded. Only the count is validated,
so a reordering of `FEATURE_NAMES` that preserved its length would not be detected. That
remains deferred.

### Load-time refusal

`HMMEngine.load()` takes three **required** keyword arguments — `expected_timeframe`,
`expected_symbol`, `expected_n_features` — supplied by the caller, never read from config
inside `load()`. A model cannot be loaded without stating what it is expected to be. Validation
runs before any instance state is written, so a refused artifact leaves the engine untouched.

`ModelProvenanceError` is raised when:

| Condition | |
|-----------|--|
| `artifact_schema_version` absent | legacy artifact |
| version `> 1`, `< 1`, non-integer, or boolean | unsupported / malformed |
| `training_timeframe` missing, malformed, or not a supported timeframe | |
| `training_timeframe` frequency ≠ runtime frequency | either direction |
| `training_symbol` missing, malformed, or different | exact comparison; no aliasing, no case folding |
| `n_features` missing, malformed, or ≠ `len(FEATURE_NAMES)` | |

Timeframes are compared as canonical strings, so an artifact recorded as `1Day` matches a
runtime configured as `day`, while a `1Hour` artifact against a `1Day` runtime is refused.

**A provenance refusal is not automatically recovered.** `ModelProvenanceError` is its own
exception type, deliberately not a `ValueError`, so the orchestrator catches it *before* the
broad handler that retrains on load failure. On refusal, startup:

- aborts, logging `CRITICAL`
- fetches **no** market data
- **does not** overwrite or delete the artifact

Retraining automatically would fetch data and overwrite the very artifact whose provenance was
in question — silently, and destroying the evidence. Recovery is an explicit operator action
(`--mode train-only`; see the RUNBOOK).

Ordinary corruption is different and remains recoverable: a non-provenance unpickling failure
still falls through to the existing retrain path, and a missing artifact still trains from
scratch.

### Provenance is checked before staleness

Order matters, and it is not the obvious one:

```
no model file            → train from scratch
a model file exists      → validate PROVENANCE first
  provenance refused     → abort (no retrain, no fetch, no overwrite)
  ordinary load failure  → retrain
provenance valid, stale  → retrain (model_max_age_days policy)
provenance valid, fresh  → use the loaded model
```

The staleness check previously ran *first*, so a stale artifact was retrained without ever
being read and its provenance was never inspected. **Model age cannot bypass provenance
validation:** a legacy or mismatched artifact is refused whether it is fresh or stale, while a
valid artifact that is merely stale still retrains under the existing policy.

### Atomic saves

`HMMEngine.save()` writes to a temporary file in the destination's own directory, completes
serialization, then moves it into place with `Path.replace()` — atomic on the same filesystem,
and the same pattern `Orchestrator._save_snapshot` uses. A previously saved model therefore
survives a failed serialization instead of being truncated by an in-place overwrite, and the
temporary file is removed on both success and failure.

This is not a backup or versioning system. Exactly one artifact exists at
`system.model_save_path`; the guarantee is only that a failed write leaves the previous one
intact.

---

## No-Look-Ahead Guarantees

**Rolling z-score.** All 14 features are standardized with `pandas.Series.rolling(window, min_periods=window)`. The `min_periods=window` argument means partial windows produce NaN rather than a distorted value. The rolling operation only touches bars up to and including time t. Computing on 450 bars vs. 500 bars produces identical values for the shared prefix — verified in `tests/test_look_ahead.py`.

**Forward algorithm.** `predict_regime_filtered()` computes `P(state_t | obs_1 ... obs_t)` via the forward recursion. It never calls `model.predict()` (Viterbi), which would revise past state assignments using future observations. The backtest uses `batch_predict()`, which wraps the same forward algorithm and explicitly documents that it does not mutate instance state.

**1-bar fill delay.** In `WalkForwardBacktester._run_fold()`, signals generated at bar N are filled at bar N+1 open price. This models real-world execution latency and ensures the fill price cannot be the bar-N close (which would require knowing the close before trading it).

**No OOS scaler.** The backtester uses only the rolling z-score normalization, which is computed on the entire available history up to each fold boundary. No separate `StandardScaler` is fitted on OOS data. The `fit_scaler()` / `normalize()` methods on `FeatureEngineer` are available for cross-asset inference pipelines but are not used in the backtester.

---

## Configuration Reference

All values below are defaults from `config/settings.yaml`. Override by editing the file before starting the bot.

| Key | Default | Effect |
|-----|---------|--------|
| `broker.paper_trading` | `true` | `false` enables live order submission — change with extreme caution |
| `broker.symbols` | SPY, QQQ, AAPL... (10) | Trading universe; first symbol drives bar events |
| `broker.limit_order_offset_pct` | `0.001` | Offsets a **bar-derived** limit by 0.1%. Used by production **SELL** and the bracket path only — production BUYs are priced at the validated ask (R2-B4) |
| `broker.order_timeout_seconds` | `30` | Unfilled limits are cancelled after this; market retry if `retry_as_market: true` |
| `broker.default_rr_ratio` | `2.0` | Take-profit placed at 2R from entry; higher ratio improves expectancy at cost of fill rate |
| `hmm.n_candidates` | `[3,4,5,6,7]` | Regime counts evaluated via BIC; wider range = longer training time |
| `hmm.n_init` | `10` | Random restarts per candidate; more = more stable but slower |
| `hmm.stability_bars` | `3` | Bars before regime confirmation; higher reduces false transitions but increases lag |
| `hmm.flicker_window` | `20` | Lookback bars for flicker rate calculation |
| `hmm.flicker_threshold` | `4` | Max transitions in flicker_window; exceeded → uncertainty mode forced |
| `hmm.min_confidence` | `0.55` | Posterior probability threshold to act; higher = more conservative |
| `strategy.rebalance_threshold` | `0.03` | Min weight drift (3 pp) before rebalancing; lower = more churn. The *code* fallback when the key is absent is `0.10` — the shipped file is what applies |
| `risk.max_risk_per_trade` | `0.01` | 1% of equity risked per trade; drives position sizing |
| `risk.max_exposure` | `0.80` | 80% max deployment; 20% kept as buffer |
| `risk.max_leverage` | `1.25` | Hard ceiling; 1.25× only allowed in low-vol regime with high confidence |
| `risk.max_concurrent` | `5` | Max open positions; prevents over-diversification diluting returns |
| `risk.daily_dd_reduce` | `0.02` | 2% daily loss → halve position sizes |
| `risk.daily_dd_halt` | `0.025` | 2.5% daily loss → halt new trades until next day (code fallback is `0.03`) |
| `risk.weekly_dd_halt` | `0.06` | 6% weekly loss → halt new trades until Monday (code fallback is `0.07`) |
| `risk.max_dd_from_peak` | `0.08` | 8% from equity peak → HALTED_PEAK + lock file (code fallback is `0.10`) |
| `risk.correlation_reject_threshold` | `0.85` | New symbol corr > 85% vs existing positions → reject |
| `backtest.slippage_pct` | `0.0005` | 0.05% per-trade slippage assumption |
| `backtest.initial_capital` | `100000` | Starting USD capital for backtest simulation |
| `backtest.train_window` | `252` | IS training window in bars (1 trading year) |
| `backtest.test_window` | `126` | OOS evaluation window per fold (half year) |
| `monitoring.log_max_bytes` | `10485760` | 10 MB per log file before rotation |
| `monitoring.log_backup_count` | `30` | Rotated files retained (30 days at 1 file/day) |
| `monitoring.alert_rate_limit_minutes` | `15` | Minimum gap between identical alert types |
| `system.model_max_age_days` | `7` | Retrain HMM if model file is older than 7 days |
| `system.retrain_day` | `Monday` | Day of week to check for background retrain |
| `system.bar_timeframe` | `1Day` | Decision-bar size for the live loop. Must be a supported value (`1Day` / `1Hour` / `1Min` and case aliases); anything else raises rather than falling back to daily |
| `system.max_bars_without_data` | `3` | Consecutive equity market-data freshness failures before the feed is declared degraded (escalation threshold, **not** where blocking begins) |
| `risk.equity_quote_max_age_seconds` | `15` | Max age of an equity execution quote. An **execution-recency** bound. Read on every gated BUY by `risk_manager._quote_and_spread_gate` (activated in R2-B2b, `38ffd34`) and re-applied to the B3b retry quote. Value remains **provisional** — see the calibration note above |
| `risk.crypto_quote_max_age_seconds` | `300` | Max age of a crypto execution quote. Only a **coarse feed-outage / gross-staleness backstop**, *not* a recency guarantee. Read on the same path as the equity bound (R2-B2b). Value remains **provisional**; overnight and weekend quiescence are unmeasured |

### Execution-quote age: two bounds, two different claims

Bar freshness (R2-A1) is session-aware; quote freshness is plain elapsed time, `now - quote_asof`.
But the two quote bounds do not assert the same thing, and conflating them is what made the
original crypto value wrong.

- **Equity — an execution-recency bound.** An equity book updates continuously during regular
  hours, so a quote that has stopped advancing has genuinely stopped tracking the market. Age is
  a direct proxy for how current the price is.
- **Crypto — a coarse outage / gross-staleness backstop.** The provider timestamps the last time
  the *book changed*, so on a quiet pair `now - quote_asof` measures **quiescence, not failure**.
  A two-minute-old timestamp on a quiet pair is ordinary and the quote is still the current
  market. This bound says only "no plausible working feed is this far behind."

**Quote age alone cannot distinguish a quiet crypto book from a dead feed.** Both present as an
old timestamp on a structurally perfect quote. Separating them requires a corroborating signal
(comparison against recent trade prints, or a feed sequence/heartbeat counter) that does not
exist in this repository yet.

#### Live calibration, 2026-09-08

Read-only observation against the paper account, roughly 11:29–11:39 ET, 45 samples per symbol.
Worst **legitimate** observed quote age:

| Symbol | Max observed age | Distinct quotes / 45 samples | Refused at the former 60 s crypto bound |
|---|---|---|---|
| SPY (IEX) | ~0.68 s | 45 | — (equity bound is 15 s) |
| BTC/USD | ~45 s | 35 | 0 |
| ETH/USD | ~105 s | 8 | 12 |
| SOL/USD | ~169 s | 7 | 16 |

Across all 180 samples there was no outage, no fetch failure, no backwards timestamp, no crossed
book and no malformed quote. One SOL book stayed byte-identical — both prices and both sizes —
for ~100 consecutive seconds, and the widest gap between two distinct SOL quotes was ~170 s.

This falsified the original justification for 60 s ("matches the one-minute crypto bar cadence,
so the quote is never older than the bar that triggered the cycle") and showed that 60 s refused
healthy data on the thinner pairs. **R2-B1.1 raised the crypto bound to 300 s** — ~1.8× headroom
over the ~169 s worst case — and rewrote it as an outage backstop rather than a recency claim.
The equity bound was left at 15 s, which carries ~22× headroom over its measured worst case.

**Both values remain provisional.** The sample is short: a single ~10-minute midday window.
**Overnight and weekend crypto quiescence were not measured** and may well exceed 300 s, so the
crypto bound is expected to move again. Equity was sampled on SPY only, on single-venue IEX
(this account has no SIP entitlement — an explicit recent-SIP request is refused outright), and
not at the open or the close, where equity spreads and update cadence both degrade.

---

## Execution Spread Policy

Defined and validated in **R2-B2a** (`core/spread_policy.py`) and **activated for BUY / new
exposure in R2-B2b**. See *Execution-Quote Gate* below for the production flow.

`core/data_freshness.py` owns *temporal* validity — is this observation recent enough to act on?
`core/spread_policy.py` owns *execution-market-width* policy — given a quote already proven
structurally valid and fresh, is the market too wide to cross? The modules are kept separate
because those are different questions with different failure modes.

### The arithmetic

```
spread_usd = ask - bid
mid        = (ask + bid) / 2
spread_bps = spread_usd / mid * 10_000
```

The threshold applies to the **full bid/ask spread** and is **symmetric**. There is deliberately no
side-specific half-spread rule, and that is algebra rather than an omission: because `mid` is the
midpoint, slippage from mid is `spread_bps / 2` on *both* sides, identically. A "side-aware"
threshold would be this rule with every number halved.

Side *will* matter in R2-B2b, but only for **whether the gate applies** — BUY / new exposure is
gated, SELL / reduction bypasses it, so bad market data can never trap the bot in a position. This
follows the precedent already set by the R2-A3 backstop in `OrderExecutor.submit_order`, which is
likewise BUY-only (and by `execute_rebalance`, which dropped buy legs and kept sell legs before it
was retired). Side never changes what the threshold *is*.

### Two asset classes, two different kinds of claim

The same asymmetry R2-B1.1 established for quote age, and for a related reason.

| | Claim | Why |
|---|---|---|
| `risk.equity_max_spread_bps: 100` | **Provisional gross-dislocation backstop** | Only a single-venue IEX book is available; its inflation over consolidated is 1.4×–30.8× and symbol-dependent |
| `risk.crypto_max_spread_bps` (per symbol) | **Real execution-spread policy** | Alpaca's single `us` crypto feed *is* the book the order crosses — no proxy problem |

**The equity threshold is not an execution-cost limit**, is not an NBBO spread, and 100 bps is not a
claim that 100 bps is an acceptable cost of crossing a book. It is the width beyond which an equity
quote is treated as dislocated or broken.

### Equity calibration, 2026-09-08

Read-only, paper account, ~11:56–12:18 ET, 14 synchronized snapshots of the full configured
10-symbol universe, on the real-time IEX feed:

| symbol | bps p50 | bps p90 | bps max |
|---|---|---|---|
| SPY | 0.39 | 1.43 | 1.43 |
| QQQ | 0.56 | 0.83 | 1.39 |
| NVDA | 0.88 | 1.77 | 1.77 |
| AAPL | 1.90 | 7.90 | 8.22 |
| AMZN | 2.73 | 4.67 | 4.67 |
| GOOGL | 5.02 | 15.37 | 15.37 |
| MSFT | 10.35 | 19.67 | 20.48 |
| TSLA | 23.68 | 75.60 | **75.60** |
| AMD | 24.35 | 28.68 | 29.07 |
| META | 27.85 | 43.10 | 43.10 |

**SPY is the tightest name in its own universe and is badly unrepresentative of it.** A 10 bps
threshold — which earlier SPY-only sampling had suggested — would refuse 53 of 140 samples (38%),
and would refuse META, AMD and TSLA on essentially every cycle.

Those widths are largely a **venue artifact, not a market state**. Paired snapshots against the
delayed consolidated feed — used strictly as an offline calibration reference, never in the
execution path — put the consolidated spread of every one of those names at ≤ 5.31 bps:

| symbol | IEX bps p50 | consolidated bps p50 | ratio |
|---|---|---|---|
| AMZN | 2.73 | 1.94 | 1.4× |
| QQQ | 0.42 | 0.28 | 1.5× |
| NVDA | 1.33 | 0.88 | 1.5× |
| SPY | 0.52 | 0.26 | 2.0× |
| GOOGL | 2.36 | 1.18 | 2.0× |
| AAPL | 4.43 | 1.26 | 3.5× |
| MSFT | 10.55 | 1.83 | 5.8× |
| AMD | 25.73 | 3.92 | 6.6× |
| META | 43.10 | 2.11 | **20.4×** |
| TSLA | 75.60 | 2.46 | **30.8×** |

IEX was **never narrower** than consolidated in 60 paired observations, so it is a directionally
conservative proxy — but an inflation factor that varies twenty-fold across the symbols being gated
cannot be calibrated away by picking a better number. Setting the threshold where the data alone
would suggest (~3–5 bps, the true consolidated width) would refuse almost every cycle on a feed
artifact. That is exactly the error R2-B1.1 corrected for crypto quote age: a bound calibrated
against a quantity that does not measure what its name claims.

**100 bps** is ~1.3× the worst legitimate IEX observation and refuses 0 of the 140 measured samples,
while still catching a book an order of magnitude beyond anything observed.

**A real equity execution-cost gate would require suitable current consolidated market data.**
Recent SIP is refused outright on this account. Delayed consolidated data exists but is 15 minutes
behind and **must never enter the execution path** — a 15-minute-old spread authorising an order is
the stale-price failure R2-A1 and R2-B1.1 exist to prevent.

**No absolute-dollar bypass exists and none should be added.** Every configured equity trades above
$200, where one tick ($0.01) is ≤ 0.5 bps. A `$0.02` floor would grant 20 bps at a $10 price —
double the protection it was meant to supplement — and is strictly non-binding above $20, so its
only reachable effect is to weaken the gate on a hypothetical cheap symbol.

### Crypto calibration, 2026-09-08

| symbol | max observed | threshold | headroom |
|---|---|---|---|
| BTC/USD | ~3.98 bps | 15 | ~3.8× |
| ETH/USD | ~3.34 bps | 15 | ~4.5× |
| SOL/USD | ~11.02 bps | 25 | ~2.3× |

Per-symbol rather than one shared number because the gradient is structural and reproduced across
both sampling windows: SOL's median is ~2.5× BTC's, so a single bound loose enough for SOL would be
~6× looser than BTC needs.

**Provisional.** Measured over two short daytime windows only. **Overnight and weekend behaviour is
unmeasured.**

### Fail-closed configuration

There is **no crypto default**, at either the policy or the per-symbol level, and a `default` key is
**rejected explicitly**. An unknown pair must never inherit another pair's bound or the equity
backstop: it may be far less liquid than the three measured pairs, and the only symptom of a wrong
inherited bound is bad fills.

`main.load_config` calls `core.spread_policy.validate_spread_policy`, so a malformed policy
**refuses startup** while an operator is watching, rather than surfacing inside a WebSocket callback
on the first cycle that wanted to trade. Refused at startup:

| Condition | Why |
|---|---|
| `crypto_max_spread_bps` absent | No default; a policy with no crypto bounds enforces nothing |
| `crypto_max_spread_bps` not a mapping | A scalar read as a shared bound *is* the silent inheritance this refuses |
| A `default` key present | Explicit catch-all refusal |
| A pair in `broker.crypto_symbols` with no threshold | Would otherwise fail at execution time |
| A threshold for a pair *not* in `broker.crypto_symbols` | Likely drift: a removed pair, or a `BTCUSD`/`BTC/USD` typo that would leave the real pair unconfigured while the file looks complete |
| Any threshold not a positive finite number | bool, string, `None`, NaN, inf all refused; nothing coerced or clamped |

`equity_max_spread_bps` may be omitted, falling back to the module default — safe only because
`settings.yaml` carries the same 100, so an omitted key enforces the documented bound rather than a
hidden different one. Present-but-malformed is always refused.

The retired `risk.max_spread_pct: 0.005` is **gone, not deprecated** — no alias, no fallback, no
compatibility path. Two sources of truth for one threshold is how the previous inert check survived
unnoticed. R2-B2b removed the last trace: `RiskManager._max_spread_pct` no longer exists, and
`check_spread` now takes a `QuoteVerdict` and delegates to `spread_policy.assess_spread`. There is
exactly one spread threshold and one spread formula in the repository.


---

## Execution-Quote Gate

Activated in **R2-B2b**. Every BUY / new-exposure decision must present one fresh, structurally
valid quote inside its spread bound; SELL / reduction decisions bypass the gate entirely.

```
Orchestrator._on_bar / _on_crypto_bar
  → _signal_to_trade_signal            (bid/ask still 0.0/0.0 — no fabricated evidence)
  → RiskManager.validate_signal
       step 1-4  lock file, circuit breaker, stop-loss, buying power
       step 5    EXECUTION-QUOTE GATE, BUY ONLY
                   ├─ classify asset class      (MarketData._is_crypto)
                   ├─ policy + age bounds resolved?  else SPREAD_THRESHOLD_MISSING
                   ├─ fetcher injected?              else QUOTE_UNAVAILABLE
                   ├─ fetch ONCE                     raises/None → QUOTE_UNAVAILABLE
                   ├─ assert_quote_usable  (R2-B1)   → QUOTE_INVALID / QUOTE_STALE
                   ├─ assess_spread        (R2-B2)   → SPREAD_TOO_WIDE
                   └─ attach validated bid/ask to the TradeSignal
       step 6-15 duplicate, trade counts, sizing, exposure, leverage, correlation, gap
  → _record_quote_gate_outcome         (counter + one alert at 3)
  → OrderExecutor.submit_order         only if approved
```

### Evidence acquisition is separate from risk evaluation

`RiskManager` never constructs a `MarketData` or a broker client. It receives a narrow injected
callable — `symbol → Quote` — from the Orchestrator:

```python
self.risk_manager = RiskManager(
    self.config, ...,
    quote_fetcher=self.market_data.get_latest_quote,
)
```

The Orchestrator is the only place that names `get_latest_quote`; `RiskManager` holds an opaque
callable. That keeps the risk layer testable with a plain offline function and keeps the gate in
**one** place rather than duplicated across the equity and crypto bar handlers.

**An absent fetcher fails closed** — every gated BUY refuses with `QUOTE_UNAVAILABLE`. It does not
skip the gate: silently proceeding when the evidence source is missing is exactly the hole B2b
closes.

### One quote, one fetch

The fetcher is invoked **exactly once** per BUY decision, and the same evidence flows through
structural validation, freshness validation and spread assessment. Fetching a second quote for the
spread stage would mean validating quote A and judging quote B.

`check_spread` now takes a `QuoteVerdict` rather than a `TradeSignal`, which makes the ordering
unforgeable: a `QuoteVerdict` can only be produced by `assert_quote_usable`, so it is impossible to
assess spread on an unvalidated quote. This matters because **a crossed book has a negative spread
and `negative <= bound` is True** — a width test running first would wave it through as narrow.

### Precedence

Structure, then provenance, then age, then width. The earlier fault is the one reported, because it
is the one an operator must act on:

| Quote | Reported |
|---|---|
| crossed **and** wide | `QUOTE_INVALID` |
| stale **and** wide | `QUOTE_STALE` |
| zero prices **and** ancient | `QUOTE_INVALID` |
| fetch failed | `QUOTE_UNAVAILABLE` (nothing else can be evaluated) |

### BUY gated, SELL bypassed

| Path | Gated? |
|---|---|
| BUY / new or increased exposure | **Yes** |
| SELL / reduction | No — and no quote is fetched at all |
| Trailing-stop tightening (`modify_stop`) | No — never routes through the risk chain |
| `close_position` / `close_all_positions` | Not applicable — both executor routes are retired and refuse before any contact |
| Circuit-breaker liquidation | Not applicable — no automatic liquidation runs; the protected boundary has no production caller |
| `execute_rebalance` | Not applicable — retired; refuses before any contact |

Sound **only** because the strategy is long-only: `regime_strategies.Direction` has `LONG` and
`FLAT` and no `SHORT`, so `side == "sell"` can never be opening a position. That assumption is
pinned by `tests/test_quote_gate.py::TestNoShortAssumption` — **if a SHORT direction is ever added,
the SELL bypass must be revisited before it ships**, because a sell would then be ambiguous between
a reduction and new exposure.

### Rejection reasons

Five distinct reasons rather than one generic refusal, because they demand different operator
actions:

| Reason | Cause |
|---|---|
| `QUOTE_UNAVAILABLE` | Fetch raised, provider failed, no quote returned, or no fetcher wired |
| `QUOTE_INVALID` | Structurally impossible — zero/negative/NaN/inf price, crossed book, missing/naive/future timestamp |
| `QUOTE_STALE` | Structurally valid but past its asset-class age bound |
| `SPREAD_TOO_WIDE` | Valid and fresh, but wider than the configured bound |
| `SPREAD_THRESHOLD_MISSING` | No applicable threshold — unconfigured crypto pair, unclassifiable symbol, or malformed policy |

### Rejection observability

Counted per **(symbol, reason)**, session-scoped, never persisted and not in the snapshot schema —
the same pattern as the R2-A4 feed-health state, so a restart re-earns degraded status from
observation. One WARNING and one `ORDER_REJECTED` alert at 3 consecutive refusals, latched so 4+
does not repeat. Symbols and reasons are independent; `QUOTE_STALE` and `SPREAD_TOO_WIDE` never
share a counter.

**Reset:** one successful BUY gate passage clears **all** quote/spread counters and latches for
that symbol. A quote that is fresh and narrow means every quote fault for that symbol has cleared,
and an approved decision cannot identify which individual reason recovered — so a per-reason
success signal would have to be invented, and a stale counter left alive would eventually alert on
a fault that was already over. A SELL clears nothing.

Individual refusals are always recorded via `TradeLogger.log_rejection`, so a single refusal leaves
durable evidence even though it raises no alert.

### What B2 does not guarantee

**B2 guarantees quote and spread quality at `RiskDecision` time only.** It makes no claim about
conditions 30 seconds later. **R2-B3 closes that gap at the execution boundary** — see *Retry
Safety* below.

---

## Retry Safety

When an initial limit order times out, the retry is reconciled (**R2-B3a**) and then dispatched by
side (**R2-B3b**).

### Reconciliation first (R2-B3a)

```
poll timeout
  → re-read the broker order
  → if still open: CANCEL first, then re-read to CONFIRM
  → remaining = max(qty − filled_qty, 0)     ← broker values, never local
  → SELL: clamp to the current long position
```

A retry happens only when the order is **confirmed dead**, the remaining quantity is
broker-confirmed and positive, and (for SELL) it cannot cross through zero. A cancel *exception* is
evidence rather than a verdict — Alpaca returns 422 for an already-filled order, which is the
signal of a late fill — and a successful cancel API return is **not** proof the order cannot still
fill. At most one retry per logical trade; total submissions ≤ 2.

### Dispatch (R2-B3b)

| Side | Retry | Price |
|---|---|---|
| **BUY** / new exposure | `_submit_bounded_retry` | `LimitOrderRequest` at the **validated ask, verbatim** |
| **SELL** / reduction | `_submit_market_retry` | unpriced `MarketOrderRequest` |

**A BUY retry has no market fallback.** Every failure refuses the retry outright — no market
order, no `signal.entry_price`, no reuse of the original limit, no rounded ask.

```
BUY retry:
  dry-run refusal
  → R2-A3 provenance, re-evaluated NOW (before spending a quote fetch)
  → fetch exactly ONE execution-time quote
  → R2-B1 structural + freshness validation
  → R2-B2 spread assessment, via RiskManager.check_spread
  → limit_price = verdict.ask
  → ONE LimitOrderRequest, then stop
```

`_submit_market_retry` **refuses a BUY side**, so a future caller cannot route new exposure through
an unpriced order.

### Why the price is the ask, unrounded

The ask is the venue's own published offer and has already passed structural, freshness and spread
validation. Quantizing it cannot make it more valid, and rounding is actively harmful:

- Alpaca reports a **1e-09** `price_increment` for BTC/USD, ETH/USD and SOL/USD — a 3-decimal
  crypto ask is six orders of magnitude inside a valid increment.
- Equity `price_increment` is **`None`** in Alpaca's asset metadata, so there is no broker-supplied
  tick to quantize to; observed equity quotes never exceeded 2 decimals across 290 samples.
- Measured on 2026-09-08, `round(ask, 2)` moved **34 of 165** crypto asks **below** the ask — worst
  case SOL/USD `103.534 → 103.53`, 0.39 bps short — leaving the limit unable to execute against the
  offer that was just validated.

**No slippage buffer, and none is needed.** The quote passed the B2 spread gate, so buying at the
ask is bounded relative to mid by half the accepted full spread: ≤ 50 bps equity, ≤ 7.5 bps
BTC/ETH, ≤ 12.5 bps SOL. The spread policy *is* the slippage bound.

**Bounded is not guaranteed to fill.** A limit at the ask executes against the *displayed* size. A
larger remainder may partly fill and rest until this order times out — and then stop, since a retry
is never retried. An unfilled remainder costs a fill; an unpriced order costs an unbounded price.

### Evidence acquisition

`OrderExecutor` receives the same narrow `symbol → Quote` callable that `RiskManager` does, injected
by the Orchestrator. It never constructs a `MarketData`, a data client, or a second spread policy,
and never calls `get_asset`. Spread policy is consumed as *behaviour* via
`RiskManager.check_spread(verdict)`, so there remains exactly one spread-policy authority. Quote-age
bounds come from `RiskManager.quote_age_bounds()` rather than a second config ingestion.

**An absent fetcher fails closed** — the BUY retry refuses rather than falling back to market.

### Initial BUY pricing (R2-B4)

The production initial BUY limit is the **B1/B2-validated decision-time ask, verbatim**:

```
initial BUY limit = signal.ask
```

**Why not the bar close.** `signal.entry_price` is a *daily* bar close whose R2-A3 admissibility
bound is 7 days for equities and 26 hours for crypto, while `bid`/`ask` are bounded at 15 and 300
seconds. Pricing new exposure from the older evidence when the newer evidence has already been
fetched and validated was the defect B4 removed.

**What was actually wrong, measured.** On 2026-09-08 across 80 equity samples with the market open,
the previous `entry_price × 1.001` rule landed **below the live ask in 22% of cycles**. The cause was
*not* mainly staleness — during RTH the daily bar updates live and tracked mid within ±15 bps. The
dominant term was the **half-spread**: a fixed 10 bps offset covers half-spreads up to 10 bps, and
IEX half-spreads ranged **0.20 bps (SPY) to 25.75 bps (AMD)** on one afternoon. The failure was
per-name and deterministic — AMD 0/8 executable, TSLA 1/8, META 5/8, the other seven 8/8. GOOGL
survived a 20.07 bps spread only because its bar close happened to sit 6.97 bps *above* mid, which
is luck rather than protection.

**Exact ask, no transformation.** No offset, buffer, `round()`, `ceil`, `floor`, `quantize`, or tick
lookup. `round(ask, 2)` was measured to land *below* the ask for 3-decimal crypto asks
(`78586.271 → 78586.27`; SOL `103.534 → 103.53`), which would under-price the very offer that was
just validated. No authoritative tick contract exists — the SDK declares `price_increment` and
documents nothing about it.

**Same economic rule as the B3b retry, different evidence.** Both price at a validated ask. The
initial order uses the B2 **decision-time** quote; the retry fetches a **new execution-time** quote
and prices from `verdict.ask`. The retry must never read `signal.ask`: after a 30-second timeout and
a confirmed cancellation the decision-time quote is dead evidence.

**No re-fetch, no age re-check.** B2 fetched exactly one quote and the executor consumes that one —
fetching again would recreate the "validate quote A, submit from quote B" hazard. Measured
intra-decision latency from the B2 fetch to submission is **~1.2 s**, dominated by the step-14
correlation work (`1 + N_positions` uncached `get_latest_bars` calls), so the stored quote can be
~16.2 s old at submission against a 15 s equity bound. That is accepted because **a limit order caps
price**: if the market moved up in that window the failure mode is a **non-fill**, after which B3a
reconciles and B3b obtains fresh evidence. A stale ask cannot cause a bad fill here, only no fill.
An age re-check is also not currently possible — `TradeSignal` carries `bid`/`ask` but deliberately
**no `quote_asof`**, and B4 does not add one.

**Fail closed, never fall back.** If the stored evidence is absent or unusable the BUY is refused
with **zero** submissions and a `FAILED` record. It is never priced from `entry_price`, a bar close,
the offset, a market order, a fresh fetch, or a guess.

| Stored evidence | Reason | Severity |
|---|---|---|
| `bid`/`ask` absent or `None`; both still the untouched `0.0/0.0` default | `quote_evidence_missing` | CRITICAL + alert |
| non-numeric (string, bool), NaN, ±inf, `<= 0` | `quote_evidence_invalid` | CRITICAL + alert |
| `bid > ask` (crossed; locked `bid == ask` is fine) | `quote_evidence_crossed` | CRITICAL + alert |

These are **internal invariant violations, not market conditions** — B2 proves every one of these
properties for an approved BUY, so reaching one means approved evidence was lost, overwritten,
bypassed, or a `RiskDecision` was constructed by hand. They route through
`_log_execution_incident` to `AlertManager.system_error` (CRITICAL, not rate limited) and
deliberately **not** through B2b's `order_rejected` counter, which is a decision-time tally gated on
three consecutive occurrences.

The checks are not redundant with B2: `alpaca-py` validates **nothing** about `limit_price` —
`LimitOrderRequest(limit_price=0.0)` and `-1.0` both construct and send — so if the executor does
not refuse an unusable price, nothing between it and the venue will.

**Equity IEX caveat.** The equity BUY limit is the real-time **IEX** ask, and this account has no SIP
entitlement. It is **not** an NBBO execution-cost guarantee. Because the NBBO best offer is the
*minimum* offer across venues and IEX is a single venue, `NBBO ask <= IEX ask` **by construction**,
so the IEX ask is a conservative price *ceiling* and a marketable limit executes at NBBO-or-better
rather than at the limit. But the ceiling may be **loose**: measured IEX inflation ran 1.4×–30.8× and
varies by symbol, so a limit at the IEX ask can sit ~37.8 bps above mid on TSLA where consolidated
was ≤ 5.31 bps. The equity spread gate remains a **provisional** 100 bps IEX gross-dislocation
backstop. **Do not** claim the realised fill price equals the IEX ask, and **never** use delayed SIP
anywhere in the execution path.

**What B4 does and does not buy.** It removes a *pricing* reason for the retry path to fire: the
initial limit is now at or above the displayed offer at validation time in 100% of measured samples
versus 78% before. It does **not** guarantee a fill, and no fill-rate improvement is claimed — there
is no fill data, and `Quote` carries no `bid_size`/`ask_size`, so displayed **depth is unknown**. A
limit at the ask can still partially fill or not fill if displayed size is below our quantity or the
quote moves before submission. That is precisely why B3a/B3b/B3c remain.

### Correlation self-exclusion (R2-B5) — complete

Portfolio correlation protection applies only to symbols **distinct** from the candidate.

**Before.** `validate_signal` step 14 passed `portfolio.positions.keys()` straight into
`check_correlation`, and that mapping includes the candidate whenever it is already held. The loop
therefore computed `corr(SPY, SPY) = 1.0`.

That was not a redundant rejection. `max_corr` takes the **maximum** over holdings, so a self term of
1.0 **saturates** the statistic and discards every other measurement — every add-to-position BUY was
refused regardless of the portfolio's genuine diversification, and the ~1.2 s of bar fetches that
produced the real evidence was thrown away.

**After.** The candidate is filtered out **inside `check_correlation`, before any bar fetch**.

| Case | Before | After |
|---|---|---|
| `SPY` vs `["SPY"]` | `reject` | **`ok`** — and **zero** bar fetches |
| `SPY` vs `["SPY", "QQQ"]` (QQQ genuinely 0.94) | `reject` | `reject` — now on the *genuine* correlation |
| `SPY` vs `["SPY", <0.01-correlated holding>]` | `reject` | **`ok`** — the legitimate result |
| `SPY` vs `["SPY", "SPY", "QQQ"]` | `reject` | `reject` via QQQ; every self occurrence removed |
| `SPY` vs `[]` | `ok` | `ok`, unchanged |

**Why the callee, not the caller.** `check_correlation` is public, and its own contract is
cross-symbol by definition. A caller that must remember to pre-filter is a contract the callee failed
to express, and the next caller would re-arm the trap. Step 14 still passes the raw keys; there is
exactly **one** enforcement point.

**Empty comparison set passes.** Filtering happens *before* the pre-existing empty-set guard, so the
only-self case reuses a path that was already there and already correct. "No distinct holding to
correlate against" is the *absence* of evidence, not evidence of concentration — nothing is fetched,
no zero correlation is fabricated, and it is not an error. A concentrated single holding is bounded by
steps 10–13, not by this.

**Self means exact string equality.** No uppercasing, slash stripping, aliasing, or normalization
layer — every producer of these strings already emits the canonical uppercase ticker for equities.

Unchanged by B5: thresholds (`0.85` reject / `0.70` reduce), lookback (`60`, requested as `+5`),
`pct_change().dropna()`, positional alignment, `np.corrcoef`, `abs()`, maximum-over-holdings, the
`len < 10` skip, per-pair and whole-call fail-open behaviour, the dormant `"reduce"` result, and the
`TOTAL_EXPOSURE` rejection reason. A genuine `-0.95` still counts as `0.95` and still rejects.

### Correlation evidence correctness (R2-B6) — complete

B6 fixed the **evidence** fed to the correlation formula. The formula, thresholds and fail-open
semantics are untouched.

#### Alpaca's asset-vs-pair distinction

This is deliberate venue semantics, not malformed legacy data:

| | Representation | Used by |
|---|---|---|
| **HELD ASSET** | `BTCUSD`, `ETHUSD`, `SOLUSD` | `GET /v2/positions`, `PositionTracker` |
| **TRADABLE PAIR** | `BTC/USD`, `ETH/USD`, `SOL/USD` | orders, market data, spread policy, quantity policy |

Alpaca's documentation states the positions list shows `BTCUSD` "to denote you hold BTC asset", while
an order for `BTC/USD` expresses "exchanging USD with BTC". One names what you **own**, the other
what you **trade**. `alpaca-py` translates neither direction — `Position.symbol` is a bare `str` with
no alias and no validator — so the broker's form reaches the domain untouched.

Neither form works at both boundaries, which is why a canonical form must be *chosen*:

```
GET /v2/positions/BTCUSD    -> {"code":40410000,"message":"position does not exist"}
GET /v2/positions/BTC/USD   -> bare 404 (the slash adds a path segment)
crypto bars "BTCUSD"        -> invalid symbol: does not match ^[A-Z]+x?/[A-Z]+$
crypto bars "BTC/USD"       -> data
```

#### `core/symbol_policy.py` — the canonical authority

`broker.crypto_symbols` **defines the canonical tradable representation**, and the mapping is
**derived by inverting that configured set**, never by string surgery. Canonical → broker is
mechanical (drop the slash); broker → canonical is not, because recovering `BTC/USD` from `BTCUSD`
means deciding where the slash belongs and `B/TCUSD` is equally consistent with the characters. A
guess would silently name a **different instrument**.

- Configured pairs map both ways: `BTCUSD → BTC/USD` and `BTC/USD → BTC/USD` (identity).
- **Unknown symbols pass through unchanged.** `AAPL` stays `AAPL`; `DOGEUSD` stays `DOGEUSD` unless
  `DOGE/USD` is configured. No slash is inserted, no case folded, no separator guessed.
- **Ambiguous configured sets are refused at construction** — two pairs collapsing to one broker key
  raise rather than resolve by configuration order.

#### Correlation canonicalizes at its own boundary

`check_correlation` canonicalizes holdings **first**, then applies the R2-B5 self-filter, then the
empty-set guard, then fetches. So a `BTCUSD` holding is recognised as the `BTC/USD` candidate and
excluded with **zero** bar fetches, while an `ETHUSD` holding becomes `ETH/USD` and remains a genuine
distinct comparison — fetched from the **crypto** endpoint, because it now carries the slash.
`MarketData._is_crypto` is unchanged: the classifier was correct, the boundary upstream was wrong.

#### Common-grid closes, sampled before differencing

Closes keep their `DatetimeIndex`, normalized to UTC calendar date. Both series are **sampled onto
their common date grid**, and returns are computed **only after sampling**:

```
grid  = candidate_close.index ∩ holding_close.index          (sorted)
r     = candidate_close.reindex(grid).pct_change().dropna()
o     = holding_close.reindex(grid).pct_change().dropna()
```

**Why the index must survive.** The pre-B6 construction was `pd.Series(bars["close"].values)`, which
discarded the index and left `align(join="inner")` joining by **row position**. Measured at the
production lookback, `SPY` returned 65 bars spanning 95 calendar days and `BTC/USD` 65 spanning 64 —
the same *count* over windows a month apart. `BTC/USD` vs `SPY` read **−0.1401** positionally against
**+0.3581** correctly aligned: the wrong **sign**, not an imprecise estimate.

**Why normalized date and not raw timestamp.** Equity daily bars are stamped 00:00
America/New_York expressed in UTC — **04:00** under EDT, **05:00** under EST — and crypto at **00:00
UTC**, so the exact-timestamp intersection is **zero**. A "date-aware" fix that preserved the index
and aligned on timestamps would drop every cross-asset pair below the 10-return minimum: the same
invisibility as before B6, reached differently and much harder to notice. Normalizing gives 46 common
dates on the same data, and was verified across a DST boundary to equal the ET session date for all
400 sampled bars.

**Why sampling must precede differencing.** An equity Friday→Monday return spans three calendar days.
Differencing first and selecting equity dates second yields the crypto **Sunday→Monday** return — one
day — and silently discards the weekend move. Measured on 2026-05-15/18:

| | Return |
|---|---|
| equity Friday→Monday | −0.0703% |
| crypto Friday→Monday (**sample-then-difference**) | **−2.6759%** |
| crypto Sunday→Monday (difference-then-sample) | −0.5907% |
| crypto Friday→Sunday, silently discarded by the wrong order | −2.0976% |

A market holiday behaves identically: it is absent from the equity index, so it leaves the grid, and
both sides then measure the return across the longer gap. **No exchange-calendar dependency is
required — the equity bar index itself defines the session grid.**

#### What the cross-asset statistic means

A crypto-versus-equity correlation is a **session-to-session return correlation**: the only common
ground the two calendars have at daily frequency. It is not the same statistic as a crypto 24/7 daily
correlation. Weekend and holiday movement is *incorporated* into the longer crypto return between
equity session endpoints, not dropped.

**Same-class results are unchanged**, verified bit-identical to pre-B6 (`0.9161387590` SPY/QQQ,
`0.8727563585` BTC/ETH, `0.8128549546` ETH/SOL), because each of those pairs already shares one
contiguous grid.

#### Lookback means comparable return observations

`correlation_lookback_days: 60` now means **60 comparable return observations**. The key keeps its
name for compatibility; `_days` is historical naming. Source history is asset-aware and **derived**:

```
required_dates = L + 1                                    N returns need N+1 dates
equity  = L + EQUITY_SOURCE_MARGIN_BARS                   60 -> 65   (unchanged)
crypto  = ceil(required_dates * 7 / 5) + HOLIDAY_MARGIN   60 -> 93
```

Measured common equity-session dates by crypto request length: 65 → 46 dates (45 returns), 85 → 58,
90 → 61 (60 returns), 95 → 64. So the pre-B6 universal 65 delivered ~45 of the configured 60 — a 25%
shortfall. The longer window is requested for crypto **unconditionally**: one API call either way,
only the payload differs.

#### Failure semantics unchanged

Fewer than 10 comparable returns, or zero overlapping dates, skips that pair — fail-open, as before,
and no positional pairs are fabricated. The skip is now logged at **DEBUG** with the comparable-return
and common-date counts, so "no comparable history" is distinguishable from "low correlation". No new
rejection reason was added.

### Application position identity (R2-B7) — complete

**The domain invariant.** Inside regime-trader's trading logic a position's `symbol` is **always the
canonical tradable representation** — the same string used by config, strategies, `TradeSignal`,
market data, order submission, spread policy, quantity policy, `OrderRecord` and B6 correlation.

| Field | Representation | Example |
|---|---|---|
| `TrackedPosition.symbol` | **canonical tradable** (domain) | `BTC/USD`, `SPY` |
| `TrackedPosition.broker_symbol` | **broker held-asset** (boundary metadata) | `BTCUSD`, `SPY` |

**`BTCUSD` is not malformed, and `BTC/USD` is not a replacement for it.** Alpaca names the *held
asset* `BTCUSD` and the *tradable pair* `BTC/USD` deliberately: the positions list says what you
**own**, an order says what you **exchange**. Neither string is valid at the other's boundary —
`/v2/positions/BTC/USD` 404s because the SDK interpolates the identifier raw into the URL path, and
the crypto bars endpoint rejects `BTCUSD` against `^[A-Z]+x?/[A-Z]+$`. B7 does not pick a winner; it
puts each representation where it belongs.

**Canonicalization happens once, at position ingest.** `PositionTracker._canonical_broker_view()`
builds a `{canonical_symbol: BrokerPosition}` view, and **both** `sync()` and `reconcile()` derive
everything from it — the write key, the broker-symbol set, `broker_map`, the stale-removal set
arithmetic, mismatch detection and `TrackedPosition.symbol`. Canonicalizing only the *write* key
would be destructive: `sync()` deletes any tracked key absent from the broker set, so a canonical key
would be created and removed in the **same call**, and that failure is invisible until a *second*
consecutive sync.

**The broker lookup translates back.** `OrderExecutor._clamp_sell_retry_qty` converts the canonical
signal symbol to the held-asset identifier via `symbol_policy.broker_symbol` before
`/v2/positions/{id}`. Before B7 it sent `SOL/USD`, producing a bare 404 whose message contains
neither `"404"` nor `"position does not exist"` — so `AlpacaClient.get_position` re-raised and
`_with_retry` treated it as retryable: **ten attempts, ~1023 s = 17.05 minutes** of blocking, then a
CRITICAL alert. The clamp failed *closed*, so no oversell was possible, but a **risk-reducing crypto
SELL retry could never execute**. `_with_retry` itself was untouched by B7; audit **F15** (`ea1a2a7`) later made permanent statuses — 404 included — fail fast, so that stall figure is historical.

**What B7 fixes, precisely:**

| | Before | After |
|---|---|---|
| `current_weights.get("BTC/USD")` for a 10%-weighted holding | **0.00%** → `needs_rebalance` takes its "I hold nothing" branch on **every** crypto bar | 10.00% → no false rebalance |
| Crypto trailing stops | `get_latest_bars("BTCUSD")` → equity endpoint → empty frame → could never tighten | `BTC/USD` → crypto endpoint |
| `modify_stop(pos.symbol)` | `"BTCUSD"` matched no `OrderRecord` | matches the already-canonical record |
| Crypto SELL retry clamp | 8.5-minute stall, then refuse | resolves the position via `BTCUSD` |
| Risk **step 8** membership | `BTC/USD` looked like a NEW position | recognised as already held |

**What B7 does not fix, and is not credited with.** Risk **steps 11 and 13** sum position *values*
and never look up a key, so crypto exposure and gross leverage were **always** counted — their
numerical totals are unchanged, and a test asserts that. Only step 8's membership test and step 14's
symbol matching were key-dependent.

**Unknown broker positions remain visible and unmanaged.** A symbol that is in neither
`broker.symbols` nor `broker.crypto_symbols` (in either representation) is **retained under its own
symbol**, warned about **once**, and keeps contributing to the position count, total exposure and
gross leverage. No pair is guessed for it — inventing `DOGE/USD` would name a *different*
instrument — and the refresh is never refused, because losing sight of all positions over one
unrecognised holding would be strictly worse.

**Symbol-policy failure degrades, never blinds.** If the configured map is ambiguous,
`PositionTracker` logs **CRITICAL** and falls back to the identity mapping: keys revert to
pre-B7 broker form, crypto weights and trailing stops mis-read, but **every position stays visible**
and equities are unaffected. B6's correlation guard fails independently.

**B6 correlation canonicalization stays as defense-in-depth.** After B7 normal configured crypto
positions arrive canonical, so B6's guard is redundant for them — which is what defense-in-depth
means. It is retained because `check_correlation` is **public**, because it is the only guard if the
tracker's map falls back, and because the two layers fail independently.

**Snapshots do not restore position identity.** `positions_at_close` is written from `pos.symbol` and
read only by the dashboard and `print_status`. `_restore_snapshot` restores regime, equity counters
and circuit-breaker state and **never** touches positions — asserted by an AST test. Positions come
only from `tracker.sync()` against the broker. New snapshots may show `BTC/USD` where an old one
showed `BTCUSD`; that is cosmetic, needs no migration, and cannot influence restored trading state.

`symbol_policy` now has **three consumers** — `risk_manager` (correlation, B6), `position_tracker`
(ingest, B7) and `order_executor` (broker lookup, B7). One authority, several boundaries; a test
pins that there is no fourth.

### Still out of scope

- **Live and backtest allocations disagree — open finding, logged 2026-09-08 for later review.**
  The three strategy tiers hardcode their allocations as class constants (95% / 1.25× low-vol,
  60% high-vol), while `WalkForwardBacktester._target_allocation` reads
  `strategy.low_vol_allocation` (`0.85`) and `strategy.high_vol_allocation` (`0.40`) from
  `settings.yaml`. **The walk-forward backtest therefore validates an allocation the live path
  never uses**, and `strategy.low_vol_leverage` has no reader anywhere. This is a
  code/config divergence, **not** documentation drift: the doc describes live behaviour correctly
  and the config describes backtest behaviour correctly — they simply disagree with each other.
  Whether to make the tiers config-driven or to align the config to the constants is a strategy
  decision, and neither production code nor config was changed to reconcile it. See the tier table
  under [StrategyOrchestrator](#3-strategyorchestrator-coreregime_strategiespy).
- **`max_sector_exposure` — chain step 12 is inert.** There is no sector data source in this
  repository. `Orchestrator` hardcodes `sector="unknown"` (`orchestrator.py:1731`) and
  `sector_exposure={}` (`orchestrator.py:1757`), and `PositionTracker.get_portfolio_state` does the
  same (`position_tracker.py:904`, commented `# no sector feed without additional data source`).
  The check at `risk_manager.py:558-562` is correct and is deliberately left in place; only its
  evidence is missing, so the configured `0.30` cannot reject anything. Acquiring a feed is not the
  obviously correct fix: all ten configured equities are mega-cap US tech/index, so a *working* 30%
  cap would refuse nearly every trade. Retiring the key or sourcing sector data is an open
  decision, recorded here rather than left to read as an active control. See the step-12 note under
  [RiskManager](#4-riskmanager-corerisk_managerpy).
- **`_on_trade_update` key form.** The trade-update handler keys by the *order* symbol, which for
  crypto is the canonical pair submitted to the venue, while `sync()` keys by the *position* symbol.
  Before B7 those disagreed, so the same crypto holding could exist under two keys and the next
  `sync()` would delete the fill-created one as stale. Canonicalizing at ingest makes both agree, and
  the next sync/reconcile converges the tracker onto the canonical key either way — but the premise
  that the order resource echoes the slash-bearing symbol is **not** directly verified (it would
  require a crypto order), so no transformation logic was invented for that path.
- **`asset_id` plumbing.** `BrokerPosition` discards Alpaca's `Position.asset_id`, and
  `/v2/positions/{asset_uuid}` was verified to work and to avoid the slash-path problem entirely. It
  is the better long-term key, but `broker_symbol` needs no new plumbing and B7 stayed minimal.
- **`_with_retry` 404 classification — CLOSED by F15 (`ea1a2a7`), not by B7.** B7 removed the crypto
  SELL stall by fixing the **symbol form**, which was the actual defect, and left retry classification
  deferred: at the time a genuine 404 on any endpoint cost ~1023 s = 17.05 minutes. F15 now fails
  **400, 401, 403, 404 and 422** fast from the structured `APIError.status_code` — one call, no sleep.
  Generic exhaustion for the classes that still retry is **511 s ≈ 8.52 minutes** of repo-level wait
  (9 sleeps, no dead final sleep), excluding alpaca-py's own internal retry of 429 and 504. **Still
  deferred, as audit F17:** whether repeating a *mutation* after an ambiguous 5xx or read timeout is
  safe — those classes are deliberately unchanged.
- **`AlpacaClient.get_position`'s `"404" in str(exc)` test**, which is why a bare `Not Found`
  re-raised instead of becoming `None`.
- **SELL pricing** remains bar-derived.
- **`"reduce"` is dormant**, and **`abs(corr)`** still treats a hedge as concentration.
- **SELL pricing** remains bar-derived. Improving it would require a quote dependency on a
  risk-reducing path, where a dead feed must never impede an exit — a different decision with a
  different precondition.
- **`"reduce"` is dormant.** `check_correlation` computes it against `correlation_reduce_threshold`,
  but the only production caller acts on `"reject"` alone, so the `0.70` threshold has no effect on
  any decision today. Neither B5 nor B6 wired it up.
- **`abs(corr)`** treats a genuine hedge as concentration. Unchanged by B5 and B6.
- **`_with_retry` retries a 404** ten times with exponential backoff. The correlation path never
  calls `get_position` and market-data endpoints pass symbols as request **params** rather than URL
  path segments, so B6 cannot trigger it.
- **SELL pricing** remains bar-derived. Improving it would require a quote dependency on a
  risk-reducing path, where a dead feed must never impede an exit — a different decision with a
  different precondition.
- **`"reduce"` is dormant.** `check_correlation` computes it against `correlation_reduce_threshold`,
  but the only production caller acts on `"reject"` alone, so the `0.70` threshold has no effect on
  any decision today. B5 did not wire it up.
### Venue quantity admissibility (R2-B3c)

Every **qty-based crypto BUY** — the initial order and the bounded retry alike — is checked against
the broker-resolved `min_order_size` **before submission**, through one shared boundary
(`_crypto_quantity_refusal`). An inadmissible order produces **zero** submissions rather than being
left for the broker to reject.

| | Behaviour |
|---|---|
| crypto BUY, `qty >= min_order_size` | proceeds, quantity **unchanged** |
| crypto BUY, `qty < min_order_size` | refused — `quantity_below_minimum` |
| crypto BUY, rules unresolved | refused — `quantity_rules_unavailable` |
| crypto BUY, rules malformed | refused — `quantity_rules_invalid` |
| crypto SELL, sub-minimum | **attempted**, with a `[CRYPTO DUST]` warning |
| equity, any quantity | unaffected |

**Minimums are metadata-derived, never hardcoded.** `AlpacaClient.get_asset_quantity_rules` reads
them (read-only `GET /v2/assets/{symbol}`); `core/quantity_policy.py` validates them. The values
observed on 2026-09-08 (BTC/USD ~1.2593e-05, ETH/USD ~4.00272e-04, SOL/USD ~9.594166e-03) appear
only in tests and documentation — a hardcoded table would diverge from the venue the first time a
listing changed.

The comparison is **exact and inclusive**: a quantity equal to the minimum is admissible, with no
epsilon. **Quantity is never rounded** — growing a BUY to reach a minimum would manufacture
exposure nobody sized, and shrinking one would alter a broker-confirmed remainder.

**Rules are cached for the process lifetime**, warmed by a best-effort prefetch at startup. Only
successes are cached: a transient failure is not remembered, because a later cycle may resolve it.
Metadata unavailability **fails closed for a crypto BUY only** — it does not stop startup, does not
affect equities, and does not block risk-reducing SELLs. This gap is far less severe than the
R2-B3a double-fill paths, so a global availability dependency would be a worse trade than the gap.

**SELL dust is attempted, warned, and never auto-liquidated.** Refusing a reduction would guarantee
a residual position; attempting it costs at most a broker rejection. B3c does not switch to a
position-liquidation endpoint and does not alter intended position state — dust cleanup is a
deliberate operator action.

**`min_trade_increment` is not enforced.** It is 1e-09 for every configured pair, so it is
non-binding; and `min_order_size / min_trade_increment` is an exact integer in *decimal* but not in
*float* for BTC/USD and SOL/USD, so a naive check would refuse the exact broker minimum. Any future
enforcement must be decimal-safe and rest on authoritative broker semantics — the SDK documents
none of these fields.

- **Equities have no metadata-derived quantity minimum.** Alpaca reports `min_order_size` as `None`
  for every configured equity, and B3c invents nothing.

---

## In-Process Outstanding-Order Containment (F17 AUTH-1 + RC-1)

An acknowledged order whose disposition this process cannot establish must not have new exposure
created beside it. The containment is **in-process only** and has two layers.

### Authority linearisation (AUTH-1, `core/mutation_authority.py`)

- **Linearisation point (LP).** `MutationAuthority.revoke()` closes admission at its **first
  instruction**: the store of a one-way instance latch, before any lock, lookup, call or allocation.
  `require_allowed()` refuses on the latch without taking the authority lock, and so do the lease
  admission and the three liquidation-permit checks that call it.
- **G-AUTH.** On the supported runtime (CPython 3.9 with the GIL), once that instruction has run,
  every later admission on every thread refuses. Nothing later in `revoke()` — an interrupt, an
  allocation failure, a hostile diagnostic, a lock left held — can re-open admission. A lease
  admitted **before** the LP may complete its send.
- **U1 (accepted residual).** A failure delivered before the first instruction (an asynchronous
  exception at the call boundary or frame entry, or allocation of the call machinery) leaves
  authority ALLOWED. It propagates as an exception and is never reported as success.
- **N-9 (accepted residual).** `state` reports the latch; `snapshot()` is the lock-published record
  and may lag it. A lock left held by an interrupted `with` can block `snapshot()` and a later
  `revoke()`'s publication, never admission refusal.

### Executor containment (RC-1, `core/order_executor.py`)

| Trigger | Where | Reason constant |
|---|---|---|
| T-1/T-2 | `_reconcile_for_retry` post-timeout pre-read unreadable, or not this order | `REVOKE_REASON_SUBMISSION_UNPROVEN` |
| T-3/T-4/T-5 | Bounded / market retry poll returned anything but FILLED | `REVOKE_REASON_RETRY_UNPROVEN` |
| T-6/T-7 | Any exception escaping the initial or retry post-acknowledgement region | the region's reason |

- **Revoke first.** At each trigger the first statement is `_revoke_for_unproven_submission`: one
  visible `authority.revoke(...)` call, with no retry, `except` or state read. Only then come at most
  one diagnostic read (retry triggers only), the record update, the alerting incident and the result.
  An ordinary failure in those steps is reported as "diagnostics incomplete"; an interrupt is
  re-raised unchanged with a bare `raise`.
- **The pre-existing cancel-path exits** (unreadable post-read, unusable quantities,
  `filled_qty > qty`, still open) now revoke **before** their incident log, whose alert can be
  synchronous network I/O.
- **Exact read identity.** A broker read counts only when its id **matches** the requested one
  (exact text or canonical UUID; for the retry diagnostic read, also the exact client order id).
  `_read_order` returns a field-less marker for any other answer, `_poll_for_fill` ignores it like
  a failed read, and the public `get_order_status` / `wait_for_fill` return the existing
  error-shaped `OrderResult` with `error="identity_<CLASS>"` instead of another order's fields.
  These read helpers never revoke and never take a lease.
- **Truthful status, no invented accounting.** Unproven exits record `PENDING` with fixed text. They
  never write `filled_qty`, `filled_avg_price` or `filled_at`, and never call `_finalize_fill` or
  `log_trade`. Nothing is cancelled, retried or resent, and nothing restores authority.

### What it does not do

- **Restart (K1).** Revocation is not persisted, and an ACKNOWLEDGED submission still does not block
  the replay verdict. The separate K1 startup assessment (below) reads such orders and refuses the
  start unless each is dead with a reported zero fill; it is refusal-only containment, not an owner.
- **The order itself.** The order that triggered containment may still fill at the venue.
- **Stage-2 release** and operational authorisation are separate and unauthorised.

### Fill accounting on FILLED paths (RC-2, `_finalize_fill`)

`_finalize_fill` is the only place a FILLED outcome is accounted for. It is called from four sites,
each inside an RC-1 post-acknowledgement region: F-1 (poll saw FILLED), F-2 (reconciliation proved
the order already filled), F-3 (bounded BUY retry), F-4 (market SELL retry). Production finalizes
each record at most once; a retry finalizes the **same** `OrderRecord` object as the original.

**Evidence — all from ONE identity-checked broker read** (`get_order_by_id(alpaca_id)`, no retry):

| Check | Requirement | On failure |
|---|---|---|
| E-0 | the read returns | Unproven `finalize_read_unreadable:<Class>` |
| E-1 | `_order_identity_class` is `MATCH` (broker id) | Unproven `finalize_read_identity_<CLASS>` |
| E-2 | status (enum `.value` or `str`) is `filled` | Unproven `fill_status_not_filled` |
| E-3 / E-4 | `filled_qty` ≥ 0 and `qty` > 0 parse under the strict grammar | Unproven `fill_qty_invalid` / `order_qty_invalid` |
| E-5 | `filled_qty == qty` exactly (Decimal) | Unproven `fill_qty_inconsistent` |
| E-6 | `filled_avg_price` parses, > 0, finite as float | Unproven `fill_price_invalid` |
| E-P | `prior_filled` parses, ≥ 0 | Unproven `prior_qty_invalid` |
| E-A | `prior + filled` is exact (100 digits) and finite as float | Unproven `aggregate_qty_unrepresentable` |
| E-S | the submitted quantity is an exact finite `float` > 0 | Quantity-mismatch `submitted_qty_invalid` |
| E-7 | `qty == Decimal(float.__repr__(submitted))` | Quantity-mismatch `fill_qty_mismatch` |

**Strict grammar (`_exact_quantity`).** A `str` must match `\A[0-9]+(?:\.[0-9]+)?\Z`; an exact `int` is
taken as is; an exact finite `float` as the decimal text of its repr. Whitespace, signs, exponents,
underscores, non-ASCII digits, `"10."`, `".5"`, `"NaN"`, `"Infinity"`, `bool`, `Decimal`, numpy
scalars and mocks are not evidence.

**Exact quantity binding.** Requested = what the strategy asked for; submitted = the `qty` attribute of
the request object that was drift-checked and sent (F-4: the in-lease clamped quantity); returned =
the read's `qty`. The returned quantity must equal the submitted one exactly as decimals — no
tolerance, no rounding, no direction. Any difference (including venue-side normalisation) is the
Quantity-mismatch outcome. Direct calls without `submitted_qty` exist only in tests.

**Outcomes.**

| Outcome | Revoke | Publication (one call, `status` last) | Status | Trade log | Alert | `success` |
|---|---|---|---|---|---|---|
| Proven | no | `filled_qty, filled_avg_price, filled_at, status` | `FILLED` | once | no | True |
| Quantity-mismatch | **first** | `filled_qty, filled_avg_price, filled_at, error, status` | `FILLED` (broker-reported) | once, `qty_basis="broker_reported_mismatch"`, `submitted_qty` | yes, exact text | False |
| Unproven | **first**, then diagnostics | `error, status` | `PENDING` | never | yes | False |
| Second caller | no | none | unchanged | never | only if the attempt is in progress or failed | False |

Unproven is revoke → diagnostics → one publication, so a diagnostics failure is carried in the same
publication (`_DIAGNOSTICS_INCOMPLETE`). Mismatch incidents print exact decimal text (`submitted 10.0,
returned 10.000000001`), never `:g`-rounded. Nothing in finalize cancels, retries, resends, takes the
mutation lease or restores authority; the revocation reason is the caller's existing constant.

**Pricing (Rule TP: a published price describes exactly the quantity it is paired with).**
- **T-2.** Reconciliation keeps the original leg's price only when the same read's `filled_avg_price`
  parses under the strict grammar, is > 0 and finite, **and** its `filled_qty` parses under the strict
  grammar and equals the recorded `filled` exactly as `Decimal(float.__repr__(filled))` (G-1(a)).
  Otherwise the price stays `0.0`. When both legs are proven the retry finalization publishes the VWAP.
- **T-1 fallback.** If either leg's price is not proven: the record shows `filled_qty = q₁ + q₂` with
  `filled_avg_price = 0.0`, meaning "aggregate price not proven" (zero-as-unknown on a `FILLED`
  record); the trade-log line is the retry leg only (`q₂ @ p₂`, `price_basis="retry_leg"`,
  `aggregate_qty`, `prior_qty`); the message ends `"; aggregate price not proven"`. The dashboard's
  entry price is then the retry-leg price, not the position VWAP, and recent trades show only `q₂`.
  Accepted RC-2 presentation limitation.

**Exact arithmetic.** Quantities and prices are `Decimal`. The aggregate is `prior + filled` in a
100-digit context with `Inexact` trapped; the VWAP numerator and denominator are exact and the
quotient is rounded once to 50 significant digits (half-even). Every operation uses a **fresh copy**
of a module template context (`_EXACT_CTX`, `_QUOT_CTX`), so no thread shares a context or its sticky
flags. Record fields stay `float`: `float(Decimal)` is the nearest double. The published VWAP is
faithfully rounded (one of the two doubles adjacent to the exact quotient; error < 1 ulp) and equals
the correctly rounded double except when the exact quotient lies within 10⁻⁵⁰ relative of a binary64
rounding midpoint. Binary64 rounding of published values is retained for compatibility.

**Finalization lifecycle.** Each executor holds `_finalize_claim_lock` (a plain `threading.Lock`) and
`_finalize_claims`, keyed by `id(record)`. Under the lock, with only dict operations, a caller inserts
a `_FinalizeClaim` (strong record reference, `phase`, `failed`) if none exists and the record is not
already decided (`FILLED`, or `PENDING` with `fill_unaccounted:`). Insertion is the commitment:
finalization is **at most once after claim commitment** — no other call in this process will read,
publish, revoke or log for that record. A claim-allocation failure before insertion leaves no claim
and nothing read or published. Claims are **never removed**, so any failed attempt is terminal for the
record. Phases (`claimed`, `reading`, `revoking`, `diagnosing`, `publishing`, `published`, `logging`,
`reporting`, `done`) and the `failed` flag are diagnostic only.

| Failure (phase) | Authority | Record | Trade log |
|---|---|---|---|
| interrupt in the read (`reading`) | the RC-1 region revokes | unchanged (`SUBMITTED`) | none |
| revocation raises / interrupted before `revoke()` starts (`revoking`) | refused loudly / may stay `ALLOWED` (AUTH-1 U1; the region's revoke is the backstop) | unchanged | none |
| diagnostics `Exception` / interrupt (`diagnosing`) | revoked | one `PENDING` publication with `_DIAGNOSTICS_INCOMPLETE` / unchanged | none |
| publication raises (`publishing`) | Proven: region revokes; others already revoked | **partial**: earlier fields applied, `status` unchanged | none |
| interrupt after publication (`published`) | region revokes | complete | **none, ever** |
| `log_trade` `Exception` / interrupt (`logging`) | unchanged / region revokes | complete | attempted once, never re-attempted |
| mismatch incident fails (`reporting`) | revoked | complete | once |

**One attempt is not complete or atomic accounting.** A failed attempt can leave the record unaccounted
or partially published for the rest of the process, and nothing repairs it (no repair write). In
particular a `SUBMITTED` record left by a failure still looks active to `_find_active_record`
(local-only stop modification), and a partial proven publication can set `filled_at` on a `SUBMITTED`
record, which `get_fills_today` (no production caller) would report. Operators see the failure through
the revocation, the incident trail (a later refusal of a failed claim alerts), and K1 at restart.

**Claim identity is the record object.** Two different records under one broker id finalize
independently; production must keep passing the same `OrderRecord` object for a logical trade. A
replacement record would be a new identity.

**Publication (P-1).** `_publish_record` is the single writer of `filled_qty`, `filled_avg_price`,
`filled_at`, `status` and `error` inside finalize: plain per-field assignment in a fixed order with
`status` last. Readers are not locked: an un-locked reader can observe intermediate fields during an
ordinary publication. The only production reader, `modify_stop` via `_find_active_record`, decides on
`status` (written last; `SUBMITTED` and `FILLED` are both active), `symbol` and `submitted_at`, so a
torn read is equivalent to a read just before publication. The claim serialises finalizers, not
readers.

**Logging.** `log_trade` failures are swallowed inside the logger; the executor cannot observe a failed
write. `success=True` means "broker fill proven against the submitted quantity and record published;
trade-log write not confirmed". An ordinary exception from `log_trade` is warned, not revoked.
Logging is not durable, exactly-once or crash-safe. Single-order Proven lines are unchanged (no
extras); combined lines add `price_basis`, `aggregate_qty`, `prior_qty`.

**Memory.** Each finalized record retains a small claim (one slotted object, a dict entry and an int
key, roughly 120 bytes on CPython 3.9) for the process lifetime. This is bounded retained claim
metadata proportional to finalized records; records themselves already live in `_order_log`, which is
never pruned. If pruning is ever introduced, claim retention must be revisited.

**Limitations.** The finalize read is a second read after the poll; no per-read account identity; a
proven snapshot is evidence, not account state (later broker corrections are not seen). A transient
read failure, any venue quantity normalisation or any failed attempt revokes, with no automatic
restoration. A broker `qty` returned as a JSON number has already lost digits beyond double precision.
**OBS-1:** reconciliation still derives the original leg's quantity (`filled`, later `prior_filled`)
with the loose `_safe_qty` parser; only the original-leg **price** capture is strict. Claims are
in-memory; a crash loses them and restart goes through replay and K1, which still refuses FILLED and
dead-partial history. RC-2 establishes no account reconciliation, position attribution or restart
clearance.

---

## Restart Containment: Acknowledged-Order Assessment (F17 K1)

`core/acknowledged_restart_assessment.py`, called once from `Orchestrator._assess_acknowledged_orders`.
Refusal-only containment: it is **not** an order owner and grants nothing.

**Startup sequence (`Orchestrator._startup`).**

1. Broker client constructed (health check); `trading_halted.lock` refusal; market hours (non-dry-run).
2. The bootstrap epoch is consumed; `bootstrap_mutation_runtime` resumes the journal under its
   exclusive `flock`. The runtime constructs `MutationAuthority` / `MutationLeaseManager` iff SAFE
   (unchanged). Cancellation debt gets one read-only pass, a release and a fresh replay from disk.
3. Inside the single guarded block (`except BaseException` → `_release_mutation_runtime()`):
   1. **K1** — `_assess_acknowledged_orders()`, the first statement;
   2. `_declare_liquidation_policy()`;
   3. `_startup_components()` — risk worker, tracker, `OrderExecutor` (the first consumer of the
      lease manager), worker/tracker start.
4. `run_live` then starts the dashboard and bar streams.

The authority object already exists when K1 runs, but no mutation-capable consumer can reach it
until step 3.3; a K1 refusal releases the runtime with that authority unused. Replay, the gate and
the meaning of SAFE are unchanged: K1 is an **additional** startup requirement, in every mode
including dry run. LIVE is refused earlier by the bootstrap; K1 re-checks PAPER on the client and
the journal header.

**What it reads.** Exactly `replay.acknowledged` (sorted), from the held session's in-memory replay —
no second session and no lock handoff. Pre-read checks with zero broker reads: malformed replay,
non-PAPER, over the cap (100), duplicate broker ids, malformed broker ids, notional intents. Then one
`AlpacaClient.lookup_order_evidence_by_client_order_id` per intent (the additive evidence read,
which keeps `filled_qty_present` and the lineage facts). No retry at K1 level; the first refusal
stops the pass.

**What admits.** Only `dead_zero_fill`: same client id and canonical broker UUID, exact
symbol/side/type/time-in-force/qty/limit price, a simple order with no replacement or legs, a dead
status, and an explicitly reported fill of exactly zero. Working, `pending_cancel`, replaced, filled,
dead-partial, absent, inconclusive, unknown and malformed evidence all refuse (closed literal status
and token vocabularies; owner policy KD-3 (b)).

**Guarantees.** The module imports only `core.alpaca_client` and the standard library, receives no
runtime, writer, lease or authority, and its only client call is the evidence lookup: zero journal
writes, zero broker mutations. A refusal raises `AcknowledgedOrderAssessmentRefused` (a
`RuntimeError`) carrying a bounded report with the exception class name only, never broker text.

**Limits.**
- **Cooperative deadline only.** The 300 s deadline and the shutdown flag are checked before each
  lookup. A lookup in flight runs under the client's retry policy (up to ten attempts, back-off,
  rate-limit waits; a trickled response is unbounded) and is not interrupted. No startup time bound
  and no Ctrl-C responsiveness beyond the next boundary is provided.
- **History only grows.** No production writer closes an acknowledged intent, so every start
  re-reads lifetime history. A filled or partially filled order, more acknowledged orders than the
  cap, or an old order read as absent makes every later start refuse. There is no exemption,
  retirement or bypass (K2 is not designed).
- **Coverage.** Orders the journal does not name (manual, other process/account, pre-journal) are
  never read; no open-orders listing is used. A terminal read is not account or position
  reconciliation and attributes no fill. Terminal-status stability, retention and several broker
  field forms are unverified and fail closed.
- **Not Stage 2.** K1 does not satisfy the restart-owner requirement; Stage-2 release and
  operational use remain unauthorised.

---

## Submission Determinations (F17 S1 Stage 1) — check-only evidence

A **submission determination** is a durable, **non-discharging, check-only** journal record
(`record_type: "submission_determination"`). It records that one exact, same-session broker read
reported a consistent, simple, unreplaced, leg-less order in a dead-terminal status
(`canceled`/`cancelled`/`expired`/`rejected`) with a **reported** cumulative fill of exactly zero.

| Piece | Where |
|---|---|
| Record, pure checks P2–P10 (incl. P8b), apply, suitability | `core/mutation_journal_record.py` |
| One atomic append; hydration | `core/mutation_journal.py` (`append_submission_determination_at_next_seq`) |
| Fold; `ReplayResult.submission_determinations` | `core/mutation_journal_replay.py` |
| Additive evidence read | `core/alpaca_client.py` (`lookup_order_evidence_by_client_order_id`) |
| Eligibility and the pass | `core/submission_determination.py` |
| PAPER command (not authorised for operational use) | `core/submission_determination_command.py` |

**What it never does.** It never changes an intent's state, a debt tuple, the replay gate's
inputs, HALT, or `MutationAuthority`. It is never an ownership claim: the broker UUID is stored
only as `candidate_broker_order_id`, and it never enters the transition holders or the
observation owners/reservations. Existing transition, observation, cancellation and liquidation
writers and folds do **not** consult it, so it prohibits no later record; a later record can only
make it **stale**, a derived classification that is never written and never invalidates history.

**Release is absent.** There is no release record, `JournalState` member, constant, API or command
(staging option A). A release-shaped record is refused by every current reader as an unknown
`record_type`. Discharge, admission, authority restoration, HALT clearance and re-arm stay
separate concepts; none is implemented here.

**Pre-append checks** (writer and replay run the same pure function):
- journal context;
- PREPARED binding and blocking state;
- the existing ownership rule, `broker_ownership_error`, applied unchanged to the candidate;
- liquidation-created order ids;
- candidate collisions across intents and changes within one intent, in both determination and
  observation history;
- the cancellation-reference snapshot;
- the liquidation-sweep disclosure.

A failure writes nothing and leaves the writer usable.

**IDX-a.** The observation family keeps a grow-only `candidates` history (UUID → client order
ids) of every INCONSISTENT-observation candidate, because its `latest` summary forgets superseded
reads. It is rebuilt by replay, hydrated into the writer, and published only after a durable
append. No existing accept/refuse rule reads it.

**Bounds.** At most 16 referencing cancellation ids per record. The complete framed line is
≤ 1587 bytes, re-derived from the field domains in tests. Over-limit input is refused before
writing and never truncated.

**Retry topology.** The additive read is the 22nd `_with_retry` site. It is read-only, and every
retry-topology census names it explicitly. `lookup_order_by_client_order_id` and `_order_to_dict`
are byte-unchanged.

## Journal Writer Failure Containment (F17 R-W1)

The mutation journal writer (`core/mutation_journal.py`) has 16 append entry points, all of which
run one critical section under the writer lock.

### Arm, publish, commit (OD-2)

| Step | Where | If interrupted after this step |
|---|---|---|
| validate (sequence, framing, family preconditions) | before the arm | nothing written; writer stays **READY** |
| **arm**: `WriterState.ARMED` | last statement before the first byte | writer stays **ARMED** |
| write, durability barrier, sequence advance | `_append_payload_locked` | **ARMED** (or **POISONED** if the handler completes) |
| publish the family state (maps, fields) | each append method | **ARMED** |
| **commit**: `_commit_locked(seq)` → READY | last statement of the section | — |

`_commit_locked` is the only store of READY after construction. It poisons instead if the writer is
not ARMED or the sequence did not advance by exactly one. `_require_ready` refuses ARMED and
POISONED with `JournalPoisonedError`, so a failed armed append refuses every later journal-backed
mutation, including protective cancellation and liquidation, until a restart and fresh verified
replay. No handler is load-bearing: the arm happens before the first byte, so an interrupt inside
`_poison` cannot leave a usable writer. `close()` never turns ARMED or POISONED into CLOSED.

### Locked reads (OD-1)

`state` and `durability_unresolved` (ARMED or POISONED) read under the writer lock. A successful
append is ARMED only while it holds the lock, so these reads never see a transient ARMED; an ARMED
they do see is an abandoned append. The cost is a contract: they wait for any append in progress,
including its durability barrier, without bound on hung storage, and no lease or authorisation
timeout covers that wait. The writer lock is a plain, non-reentrant `threading.Lock`; no code in
the module reads a locked property while holding it, and no supported caller holds it. `next_seq`
stays a lock-free diagnostic.

### Reporting (OD-3)

The observation recorder and the determination pass report `PRIOR_APPEND_UNCERTAIN` when their next
append is refused at entry (`JournalPoisonedError`: this record did not start) or the writer is
unresolved, and never finish RECORDED/EVALUATED over an unresolved writer. Both commands map it to
`prior_append_uncertain`, exit 4.

### Input boundary B-SNAPSHOT with C-DT (OD-4)

Before the writer lock is taken, every record is replaced by an exact-typed snapshot
(`_rw1_canonical_record`; `_rw1_canonical_payload` for `_append_payload`). Only base-type C slot
copies (`str.__str__`, `int.__int__`, `float.__float__`) and exact `NamedTuple._make` rebuilds are
used, so no caller-defined method runs during the snapshot or under the lock (and none can re-enter
the lock). Exact library values pass unchanged; an all-exact record keeps its identity.

A subclass is converted only where the explicit allowlist says today's validators accept it.
Everything else that is not an exact library type is refused before the lock with
`JournalInputTypeError` (a subclass of both `MutationJournalError` and `JournalRecordError`;
pre-write, non-poisoning). **C-DT:** `datetime`/`date` subclasses and any tzinfo that is not
exactly `datetime.timezone` are always refused.

### Allowlist maintenance

The allowlist is explicit and versioned (`_RW1_ALLOWLIST_VERSION`, currently 1):

- `_RW1_CANON_FIELDS`: 54 `(record type, field path)` pairs;
- `_RW1_CANON_CONTAINERS`: 6 record types whose subclass is rebuilt;
- `_RW1_RECORD_TYPES`: 20 exact record types;
- `_RW1_ENUM_TYPES`: 22 exact enum types.

Nothing is discovered at import time. Adding a record type, enum, field or accepted subclass path is
a reviewed change. It must:

1. bump `_RW1_ALLOWLIST_VERSION`;
2. re-run the acceptance and producer census for the affected records;
3. update the pinned expectations and accept table in `tests/test_journal_input_snapshot.py`, whose
   drift test fails until a new record or enum type is listed.

`tests/test_journal_producer_compatibility.py` checks that today's production producers emit exact
types (no conversion needed). That is finite evidence: a new producer or an injected clock must be
added there.

### Tests

| File | Covers |
|---|---|
| `tests/test_journal_failure_containment.py` | structure census; all 16 sites × 4 fault windows; restart; commit checks |
| `tests/test_journal_failure_containment_callers.py` | submission, cancellation, liquidation and executor callers with broker counters |
| `tests/test_journal_locked_state.py` | locked reads, waiting contract, lock order, re-entry |
| `tests/test_journal_input_snapshot.py` | allowlist pin, drift, accept table, C-DT, purity |
| `tests/test_journal_producer_compatibility.py` | production producers emit exact types |
| `tests/test_journal_unresolved_reporting.py` | `PRIOR_APPEND_UNCERTAIN` and exit mapping |

Shared fault helpers are in `tests/journal_fault_injection.py`.
