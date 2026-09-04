# Regime-Trader FAQ

**Audience:** Operators and developers  
**System:** HMM-based regime-detection trading bot  
**Last Updated:** 2026-05-11

---

## 1. How do I switch from paper to live trading?

Set `paper_trading: false` in `config/settings.yaml`:

```yaml
broker:
  paper_trading: false
```

On the next startup the bot will prompt:

```
Type "YES I UNDERSTAND THE RISKS" to confirm live trading:
```

You must type the phrase exactly. If you do not confirm, the bot exits without connecting.

**Prerequisites before switching:**
- Run paper trading for at least 2–4 weeks in current market conditions
- Run `python main.py --mode backtest` and `--mode stress-test` and review results
- Set `risk.max_risk_per_trade` to a conservative value (1–2%)
- Confirm `max_dd_from_peak` is set appropriately (10% is the default hard stop)
- Verify credentials in `config/credentials.yaml` point to a live (non-paper) Alpaca account

> **Never run live trading without a thorough paper trading validation period. The peak drawdown halt is your last line of defense.**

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
| `max_bars_without_data` consecutive bars missed | Data feed issue — check WebSocket connectivity |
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
| Pending orders | Remain open in Alpaca | `cancel_all_orders()` is called during graceful shutdown; crash may leave orders open |

**On restart after a crash:**
1. The stale PID file will be detected — verify no duplicate process is running before proceeding
2. Reconciliation runs automatically and logs any discrepancies
3. Review `logs/main.log` for the crash cause (look for `CRITICAL` or `EXCEPTION` entries)
4. Review open orders in Alpaca dashboard and cancel any stale orders if needed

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
