# Regime-Trader FAQ

**Audience:** Operators and developers  
**System:** HMM-based regime-detection trading bot  
**Last Updated:** 2026-09-06

---

## 1. How do I switch from paper to live trading?

> **Read this first.** Completing the configuration below makes the code
> *mechanically capable of requesting* live mode. It is **not** approval, and it
> is **not** evidence that this bot is ready for real capital. Readiness
> criteria are defined in **`docs/GO-LIVE.md`**, and they have **not** been met.
> See §1a below.

### Credential source

Alpaca credentials come from **`.env`** in the project root — *not* from
`config/credentials.yaml`. That file holds only optional alert credentials
(SMTP and webhook) and has nothing to do with broker authentication.

```
ALPACA_API_KEY=<your key id>
ALPACA_SECRET_KEY=<your secret>
ALPACA_PAPER=<true | false | omit the line>
```

Keep `.env` at mode `600` and never commit it. It is gitignored.

### The two mode inputs must agree

The trading destination is decided by **two independent safety inputs**:

| Input | Location |
|---|---|
| `broker.paper_trading` | `config/settings.yaml` |
| `ALPACA_PAPER` | environment or `.env` |

Neither overrides the other. If both express an opinion and they **disagree,
startup is refused** — the system will not guess which one you meant.

| `paper_trading` | `ALPACA_PAPER` | Result |
|---|---|---|
| `true` | `true` | PAPER |
| `true` | unset / empty | PAPER |
| `true` | `false` | **REFUSED — conflicting mode configuration** |
| `false` | `true` | **REFUSED — conflicting mode configuration** |
| `false` | `false` | LIVE request → typed confirmation required |
| `false` | unset / empty | LIVE request → typed confirmation required |
| any | anything else | **REFUSED — unrecognized `ALPACA_PAPER` value** |

Accepted spellings are `true` / `1` / `yes` / `on` and `false` / `0` / `no` /
`off`, case-insensitive. Any other non-empty value is refused rather than
guessed. Unset or empty means "no environment opinion" and defers to
`settings.yaml`.

### Mechanical steps to request live mode

1. Set `broker.paper_trading: false` in `config/settings.yaml`.
2. Either set `ALPACA_PAPER=false` in `.env`, **or remove that line entirely.**
   Leaving it at `true` produces a conflict refusal.
3. Place live Alpaca credentials in `.env`.
4. Decide `system.dry_run` deliberately — see §1b.
5. Start from an **interactive terminal**.

On startup you are prompted:

```
  Type 'YES I UNDERSTAND THE RISKS' to confirm:
```

The phrase must match exactly, though surrounding whitespace is trimmed.
Anything else — an empty line, EOF, or Ctrl-C — refuses startup.

### What refuses startup

Every case below is rejected **before any Alpaca client is constructed**, so a
refused session never authenticates and never places an order:

- `paper_trading` and `ALPACA_PAPER` explicitly disagree.
- `ALPACA_PAPER` holds an unrecognized value. The offending value is **not**
  echoed back, in case a credential was pasted into the wrong variable.
- **Noninteractive live request.** If live mode is requested and stdin is not
  an interactive TTY, startup is refused. `cron`, `nohup`, `systemd`, CI, and
  piped input therefore cannot reach live mode.
- **Known key/mode mismatch.** Alpaca key IDs are conventionally prefixed by
  environment: `PK…` for paper, `AK…` for live. Paper mode holding an
  `AK`-prefixed key, or live mode holding a `PK`-prefixed key, is refused.
  This is a *diagnostic* — Alpaca would reject the pairing at its own endpoint
  regardless, so the check turns an opaque authentication failure into an
  actionable message.
- The wrong confirmation phrase, or no confirmation.
- `trading_halted.lock` exists (see §2), or another instance is already running.

An **unrecognized** key prefix produces a warning only, never a refusal, and is
**not** treated as proof of which environment a key belongs to. The prefix
convention is Alpaca's, not a contract, and may change.

### 1a. Is the mechanical configuration the same as being ready?

**No.**

Satisfying every step above means only that the code will *accept* a live-mode
request. It says nothing about whether the strategy, the risk controls, or the
operator are ready for real capital.

Go-live criteria **are now defined**, in **`docs/GO-LIVE.md`** — a minimum paper
observation window, operational-reliability conditions, risk-limit compliance,
performance thresholds, backtest/production equivalence, execution-safety
finding disposition, test and repository requirements, and a dated operator
sign-off block.

That document is marked **DRAFT — NOT APPROVED FOR LIVE TRADING**, its criteria
are themselves marked provisional and have not been ratified, and they have
**not** been met. Two known findings bear directly on it: **F14** (the crypto BUY
path cannot place an order at its own quantity minimum — Alpaca's $10 notional
floor is not enforced locally; scoped to orders under ~$10 notional) and **F12**
(the backtester validates a different allocation than the live strategy trades,
so backtest results do not describe live behaviour). Which findings must be
resolved before any live decision is an operator judgement, not a determination
made by these documents.

Satisfying the checklist still does not authorize anything. `docs/GO-LIVE.md`
§15 requires a **separate, dated operator decision**, and §1 of that document
explicitly rejects "an AI assistant recommends it" as grounds. Nothing in this
FAQ constitutes authorization.

### 1b. Does dry-run affect this?

`system.dry_run` and the paper/live setting are **separate safety axes**:

| Axis | Controlled by | Governs |
|---|---|---|
| Destination | `paper_trading` + `ALPACA_PAPER` | *which account* orders would reach |
| Mutation | `system.dry_run` + `--mode dry-run` | *whether orders are sent at all* |

`system.dry_run: true` is a **non-overridable safety floor**:

```
effective dry-run = (--mode dry-run) OR (system.dry_run)
```

An input can only *add* suppression, never clear it. In particular,
**`--mode live` does not clear `system.dry_run: true`** — broker mutations stay
suppressed and a `CRITICAL` line is logged saying so.

Dry-run does **not** force a paper connection. With live configuration and
`system.dry_run: true` the system still resolves to live, still requires the
typed confirmation, and still authenticates against the live account. It simply
submits, modifies, cancels, and closes nothing.

---

## 2. Why is `trading_halted.lock` present?

The system detected that drawdown from the equity peak exceeded `max_dd_from_peak` (default: 10%). This is a **hard stop** that requires deliberate human intervention to clear.

The file is created automatically by the risk manager when the threshold is breached. It persists across restarts. The bot will not place any orders while this file exists, regardless of regime or signal.

**Do NOT delete the file until you have:**
1. Reviewed `logs/main.log` to identify when and why the loss occurred
2. Reviewed `logs/trades.log` to see which positions caused the drawdown
3. Reviewed `logs/alerts.log` for any preceding warning events
4. Decided whether the cause was a model issue, a market anomaly, or a configuration problem
5. Made any necessary adjustments to configuration or the model

**To resume after investigation:**
```bash
rm trading_halted.lock
python main.py --mode live
```

---

## 3. What does the HMM regime output mean?

The Hidden Markov Model is trained to identify distinct market regimes based on volatility and return characteristics in the historical data. It outputs one of N discrete states (configurable via `hmm.n_components`, typically 3–7).

After training, states are **automatically labeled** by sorting their expected volatility from low to high. Labels such as `low_vol`, `medium_vol`, `high_vol` are descriptive — they characterize the market conditions the model associates with that state.

**Important:** The label is a description of current conditions, not a prediction of future direction. A `high_vol` regime does not mean the market will go up or down — it means the model recognizes a volatility pattern consistent with that state.

The current regime is visible in:
```bash
python main.py --mode status
grep regime_change logs/regime.log | tail -5
```

---

## 4. Why does the backtest show different results each run?

HMM training uses random initialization. The algorithm runs `hmm.n_init` independent fits and keeps the best result by log-likelihood, but "best" can vary between runs due to different random seeds.

**To improve stability:**

| Setting | Default | Recommendation |
|---------|---------|----------------|
| `hmm.n_init` | 5 | Set to 10 or higher |
| `hmm.n_iter` | 100 | Increase if not converging |
| `hmm.n_candidates` range | varies | Wider range improves robustness |

With `n_init: 10+` and sufficient iterations, results should be consistent within a small tolerance. If you need fully reproducible results for reporting, set a fixed random seed in the training configuration.

---

## 5. How does the 15-step risk chain work?

Every trading signal passes through 15 checks in strict sequential order. **The first failed check rejects the signal immediately** — subsequent checks are not evaluated.

| Step | Check |
|------|-------|
| 1 | Lock file (`trading_halted.lock`) — hard stop |
| 2 | Circuit breaker state — HALTED_DAILY / HALTED_WEEKLY / HALTED_PEAK |
| 3 | Stop loss — price has not already breached the stop |
| 4 | Buying power — sufficient cash available |
| 5 | Spread — bid/ask spread within acceptable bounds |
| 6 | Duplicate detection — no identical order already pending |
| 7 | Trade count — daily trade limit not exceeded |
| 8 | Concurrent positions — max simultaneous positions not exceeded |
| 9 | Position sizing — calculated size is above minimum viable size |
| 10 | Single-position cap — no single position exceeds its allocation cap |
| 11 | Total exposure — aggregate portfolio exposure within limits |
| 12 | Sector exposure — sector concentration within limits |
| 13 | Leverage — leverage ratio within allowed bounds |
| 14 | Correlation — new position does not increase portfolio correlation past threshold |
| 15 | Overnight gap risk — position not opened too close to market close if gap risk is elevated |

Each rejection is logged with the specific step number and reason. To diagnose rejected signals:
```bash
grep "risk_check\|signal_rejected" logs/main.log | tail -20
```

---

## 6. How does the circuit breaker reset?

The circuit breaker has four states with different reset behaviors:

| State | Trigger | Reset |
|-------|---------|-------|
| `REDUCED_DAILY` | Moderate intraday loss | Next calendar day (midnight ET) |
| `HALTED_DAILY` | Severe intraday loss | Next calendar day (midnight ET) |
| `REDUCED_WEEKLY` | Moderate weekly loss | Week start — Monday midnight ET |
| `HALTED_WEEKLY` | Severe weekly loss | Week start — Monday midnight ET |
| `HALTED_PEAK` | Drawdown from peak exceeds `max_dd_from_peak` | Manual: `rm trading_halted.lock` |

During `REDUCED_*` states the bot continues trading but with reduced position sizes. During `HALTED_*` states no new orders are placed. `HALTED_PEAK` is the only state that requires manual intervention — it does not auto-reset.

Check current CB state:
```bash
python main.py --mode status
grep circuit_breaker logs/main.log | tail -5
```

---

## 7. Why are signals paused even though the market is open?

Several conditions can pause signal generation while the market is open:

| Condition | Check |
|-----------|-------|
| `max_bars_without_data` consecutive market-data freshness failures | The equity feed has stopped advancing. Note this counts **stale** windows, not missing bars: the WebSocket can be delivering normally while the fetched window is old — that is exactly the failure that returned data ending 2024-02-26 in September 2026. Check the newest bar date in the log first, then feed connectivity |
| `hmm.min_confidence` threshold not met | Regime probability too low — model uncertain |
| Circuit breaker HALTED state | CB tripped — check CB status |
| `trading_halted.lock` exists | Peak DD halt — requires manual clearance |
| Flicker / uncertainty mode active | Regime changing too rapidly — system self-throttles |

Diagnose:
```bash
python main.py --mode status
grep "signal_paused\|no_signal\|confidence" logs/main.log | tail -10
```

---

## 8. What is the "stability filter" in the HMM?

A raw regime change is not acted upon immediately. The new regime must persist for `stability_bars` consecutive bars (default: 3) before it is considered "confirmed."

**During a transition (unconfirmed change):**
- The previous regime is still reported as the active regime
- Position sizes are reduced by 25% as a precaution
- No new full-size entries are opened

**After confirmation:**
- The new regime becomes active
- Normal position sizing resumes
- A `regime_change` event is written to `logs/regime.log`

This filter prevents the system from acting on transient noise — a single anomalous bar that briefly resembles a different regime will not trigger a strategy shift.

To tune: increase `stability_bars` for more confirmation (slower response, less noise); decrease for faster response (more noise).

---

## 9. How do I add a new symbol?

Add the symbol to `broker.symbols` in `config/settings.yaml`:

```yaml
broker:
  symbols:
    - SPY    # primary — drives regime detection
    - QQQ    # secondary
    - IWM    # new addition
```

Then restart the bot:
```bash
kill -TERM $(cat regime_trader.pid)
python main.py --mode live
```

On startup the bot will fetch historical bars for the new symbol to populate its feature windows.

**Things to be aware of:**
- The **first symbol** in the list is the primary symbol used for HMM regime detection
- All symbols receive trading signals, but strategy allocation weights apply per-symbol
- Correlation checks compare all symbols against each other — adding a highly correlated symbol will restrict position sizing across the portfolio
- `risk.max_concurrent` limits total simultaneous positions regardless of symbol count

---

## 10. What is "flicker" and why does it matter?

Flicker refers to rapid, repeated regime changes within a short window. If the number of regime changes exceeds `flicker_threshold` within `flicker_window` bars, the system enters **uncertainty mode**.

**In uncertainty mode:**
- Position sizes are halved
- Leverage is disabled
- No new positions are opened in uncertain regimes
- Existing positions are maintained but not added to

**Why this matters:** Rapid flicker typically indicates a market transition period where the HMM is genuinely uncertain about the regime. Taking full-size positions during such periods adds risk without a reliable signal edge. The system self-throttles until the regime stabilizes.

Uncertainty mode clears automatically when the flicker rate drops below the threshold. Monitor via:
```bash
grep "flicker\|uncertainty_mode" logs/main.log | tail -10
```

---

## 11. How does the Streamlit dashboard differ from the terminal dashboard?

| Feature | Streamlit (`streamlit_app.py`) | Terminal (`--mode dashboard`) |
|---------|-------------------------------|------------------------------|
| Interface | Web browser (port 8501) | Rich terminal UI |
| Data source | Local files (`state_snapshot.json`, log files) | Live WebSocket data from running session |
| Alpaca API calls | None — reads files only | Yes — real-time price data |
| Remote access | Yes — accessible via browser if port forwarded | No — requires local terminal |
| Requires live session | No — works standalone | Yes — live session must be running |
| Refresh rate | File poll interval (seconds) | Real-time (sub-second) |

**Use Streamlit** for: monitoring from another machine, sharing a dashboard view, checking status when the bot is not running.

**Use the terminal dashboard** for: real-time monitoring during active trading sessions, lowest-latency view of current positions and prices.

---

## 12. How does the walk-forward backtest prevent look-ahead bias?

Three distinct controls are applied:

**1. Feature engineering — backward-looking windows only**  
All features (rolling means, standard deviations, momentum) use only data available at the time of the bar. No future data is referenced in window calculations.

**2. HMM inference — forward algorithm, not Viterbi**  
During backtest inference, the forward algorithm is used: P(state_t | observations_1...t). This computes state probabilities using only observations up to and including the current bar. Viterbi — which uses the full sequence and would see future observations — is NOT used during backtest.

**3. Execution — signal at bar N fills at bar N+1 open**  
A signal generated at the close of bar N is not executed until bar N+1's opening price. This models realistic execution latency and prevents acting on prices that are not yet available.

The test suite includes explicit look-ahead bias regression tests:
```bash
python -m pytest tests/test_integration.py -k "lookahead" -v
```

---

## 13. What happens if the process crashes mid-trade?

The system is designed to recover gracefully:

| Component | Crash behavior | Recovery |
|-----------|---------------|----------|
| PID file | Not deleted (stale PID remains) | Next startup detects stale PID; operator verifies no duplicate before proceeding |
| Snapshot | May reflect state from last completed bar save | Atomic write (`rename()`) minimizes corruption; worst case: one bar of state lost |
| Open positions | Alpaca holds positions regardless of bot state | `tracker.reconcile()` runs on startup; compares internal state vs Alpaca actual state |
| Pending orders | Remain open in Alpaca (a crash runs no shutdown code) | A graceful shutdown on a non-D8-capable path cancels nothing. On a D8-capable runtime it may make at most one protected, journaled DELETE request per order this process acknowledged; an acknowledged request does not prove the order is terminal, and an unknown outcome leaves broker state unknown and the debt unresolved. D8 remains OPEN. Orders may remain working and may fill after any shutdown |

**On restart after a crash:**
1. The stale PID file will be detected — verify no duplicate process is running before proceeding
2. Reconciliation runs automatically and logs any discrepancies
3. Review `logs/main.log` for the crash cause (look for `CRITICAL` or `EXCEPTION` entries)
4. Review open orders and positions in the Alpaca dashboard and cancel any stale orders if needed — after a crash **and** after any graceful shutdown. No shutdown, termination or restart proves an order terminal, clears D8 debt or restores authority. If startup refuses with D8 cancellation debt, follow RUNBOOK §3b (P-1) instead: broker reads or actions there are OA-4 and unavailable until operational approval

---

## 14. How are log files rotated?

Log rotation uses Python's `RotatingFileHandler`:

| Setting | Default | Description |
|---------|---------|-------------|
| `system.log_max_bytes` | 10 MB | Maximum size before rotation |
| `system.log_backup_count` | 30 | Number of rotated files kept per log |

Four log files are maintained, each rotating independently:

| Log file | Content | Approx. retention |
|----------|---------|-------------------|
| `logs/main.log` | All system events | ~30 days at moderate activity |
| `logs/trades.log` | All trade executions | ~30 days depending on trade frequency |
| `logs/alerts.log` | Alert events | ~30 days |
| `logs/regime.log` | Regime change events | Months (regime changes are infrequent) |

Rotated files are named `main.log.1`, `main.log.2`, etc. The `.1` file is the most recent rotation. To search across rotated files:
```bash
cat logs/main.log logs/main.log.1 logs/main.log.2 | grep "event_type" | python -m json.tool
```

---

## 15. Can I run multiple symbols simultaneously?

Yes. `broker.symbols` accepts a list of any length:

```yaml
broker:
  symbols:
    - SPY
    - QQQ
    - GLD
    - TLT
```

**How multi-symbol operation works:**

- The **first symbol** in the list is the primary symbol. HMM regime detection is driven by this symbol's data. All other symbols receive the regime classification from the primary.
- All symbols receive trading signals from the strategy, weighted by their allocation percentages
- Position count across all symbols is bounded by `risk.max_concurrent`
- Correlation checks compare all active positions against each other — adding many correlated symbols will restrict total portfolio exposure
- Sector exposure checks apply if symbols are mapped to sectors in configuration

**Performance note:** Each additional symbol adds WebSocket subscription overhead and increases the time required for data fetching on startup. For most use cases, 3–6 symbols is practical.

---

## 16. Why does startup refuse my HMM model?

`--mode live` and `--mode dry-run` abort with a `CRITICAL` log line and a
`ModelProvenanceError` when the persisted model cannot prove it matches the runtime. This is a
deliberate refusal, not a crash.

### What is being checked

A saved model records what it was trained on — schema version, training timeframe, training
symbol — and its feature count. Startup refuses when any of these is absent, malformed, or
disagrees with what the runtime expects:

| Cause | Meaning |
|---|---|
| **Legacy artifact** | Saved before provenance tracking; carries no `artifact_schema_version`, so its training frequency and symbol cannot be established |
| Timeframe mismatch | Fitted on one frequency, runtime configured for another. Compared canonically, so `1Day` and `day` match; `1Hour` against `1Day` does not |
| Symbol mismatch | Fitted on a different symbol than the runtime's primary. Compared exactly — no ticker aliasing, no case folding |
| Feature-count mismatch | The feature set changed since the model was fitted |
| Malformed or future schema version | Unreadable, or written by newer code |

A model fitted at one frequency must not drive inference at another: the feature windows and
volatility scale differ by roughly an order of magnitude, and the model would produce
confident-looking nonsense rather than failing visibly.

### Why it is not retrained automatically

Retraining on a provenance failure would fetch market data and **overwrite the very artifact
whose provenance was in question** — silently, and destroying the evidence of what went wrong.
So `ModelProvenanceError` is its own exception type, excluded from the automatic recovery path.
On refusal, startup aborts, fetches no data, and leaves the artifact untouched.

Ordinary corruption is treated differently. A model file that fails to unpickle at all still
triggers the existing automatic retrain, because there is nothing ambiguous to preserve.

Model *age* cannot bypass this. Provenance is validated before the staleness check, so a legacy
or mismatched artifact is refused whether fresh or stale. A **valid** model that is merely older
than `system.model_max_age_days` still retrains automatically as before.

### Recovery

```bash
python main.py --mode train-only
```

That path does not load the refused artifact, trains on daily bars with explicit provenance,
and saves a schema-v1 artifact atomically. Then validate with `--mode dry-run` before
`--mode live`. The full procedure, including keeping a copy of the old artifact first, is in
**RUNBOOK §8a**.

### Recovery is not readiness

Completing this makes the code willing to start. It says nothing about whether the strategy, the
risk controls, or the operator are ready for real capital. No go-live criteria are defined in
this repository — see **§1a**.
