# Regime-Trader Operations Runbook

**Audience:** On-call operator  
**System:** HMM-based regime-detection trading bot (paper or live)  
**Last Updated:** 2026-05-11

---

## 1. Daily Operations Checklist

### Before Market Open (08:30–09:25 ET)

- [ ] **Snapshot staleness** — confirm `state_snapshot.json` modified within the last hour
  ```bash
  python main.py --mode status
  ```
- [ ] **Lock file absent** — no `trading_halted.lock` in project root
  ```bash
  ls -la trading_halted.lock 2>/dev/null && echo "HALT ACTIVE" || echo "OK"
  ```
- [ ] **PID file valid** — process is actually running
  ```bash
  PID=$(cat regime_trader.pid 2>/dev/null) && kill -0 "$PID" 2>/dev/null && echo "Running PID $PID" || echo "NOT RUNNING"
  ```
- [ ] **Log / disk space** — ensure at least 1 GB free
  ```bash
  df -h .
  ls -lh logs/*.log
  ```

### After Market Close (16:00–17:00 ET)

- [ ] **Daily summary** — review `daily_summary` entry in main log
  ```bash
  grep daily_summary logs/main.log | tail -1 | python -m json.tool
  ```
- [ ] **Drawdown metrics** — confirm `max_dd_from_peak` not near threshold
  ```bash
  python main.py --mode status | grep -i drawdown
  ```
- [ ] **Circuit breaker status** — check CB state is not HALTED
  ```bash
  grep circuit_breaker logs/main.log | tail -5
  ```

---

## 2. Starting the Bot

Run these commands from the project root: `/Applications/AI Trading Bot/regime-trader/`

```bash
# Step 1 — Train first if model is missing or older than 7 days
python main.py --mode train-only

# Step 2 — Dry-run to verify the full pipeline before committing
python main.py --mode dry-run

# Step 3 — Start paper trading (default: paper_trading: true in settings.yaml)
python main.py --mode live

# Step 4 — Start web dashboard in a separate terminal
streamlit run streamlit_app.py
# Available at http://localhost:8501

# Check status at any time
python main.py --mode status
```

> **Note:** Never skip the dry-run step on first startup after configuration changes. The dry-run validates data feed connectivity, model load, and the full risk chain without placing any orders.

---

## 3. Stopping the Bot

```bash
# Graceful shutdown — sends SIGTERM, triggers snapshot save + order cleanup
kill -TERM $(cat regime_trader.pid)

# Wait ~5–10 seconds, then verify
python main.py --mode status   # should report "no snapshot" or show stale timestamp
```

> **Do NOT use `kill -9`.** SIGKILL bypasses the shutdown handler. The snapshot may be incomplete and open orders will not be cancelled. If SIGTERM hangs after 30 seconds, investigate the logs before forcing.

---

## 4. Emergency Procedures

### Circuit Breaker Halt — HALTED_DAILY or HALTED_WEEKLY

The circuit breaker tripped due to intraday or weekly loss thresholds.

**Action:**
- No manual intervention required — auto-resets on the next calendar day (DAILY) or Monday (WEEKLY)
- Inspect to understand the cause:
  ```bash
  python main.py --mode status
  tail -f logs/main.log | python -m json.tool
  ```
- The bot continues running but issues no new orders while halted

---

### Peak Drawdown Halt — HALTED_PEAK (most severe)

Drawdown from equity peak exceeded `max_dd_from_peak` (default 10%). This is a hard stop requiring **human sign-off**.

```bash
# 1. Understand what happened — read logs thoroughly
grep -i "halt\|drawdown\|peak" logs/main.log | tail -50 | python -m json.tool

# 2. Review the last known state
python main.py --mode status

# 3. Review recent trades
tail -30 logs/trades.log | python -c "import sys,json; [print(json.dumps(json.loads(l),indent=2)) for l in sys.stdin if l.strip()]"

# 4. ONLY after investigation — remove lock and restart
rm trading_halted.lock
python main.py --mode live
```

> **WARNING:** Do not reflexively delete `trading_halted.lock`. This file exists because the system lost a meaningful percentage of capital. Understand why before resuming.

---

### Data Feed Down

**Symptoms:** `data_feed_down` event in `logs/alerts.log`; regime shows "unknown"; no new signals.

**Action:**
1. Check alerts log:
   ```bash
   grep data_feed_down logs/alerts.log | tail -5
   ```
2. The bot pauses signals after `max_bars_without_data` consecutive missed bars (configurable in `settings.yaml`). Existing positions are held but no new entries are made.
3. Verify Alpaca WebSocket status at https://status.alpaca.markets
4. Restart the bot — WebSocket reconnects automatically on startup:
   ```bash
   kill -TERM $(cat regime_trader.pid)
   python main.py --mode live
   ```

---

### API Connection Lost

**Symptoms:** Repeated `api_retry` log entries; eventual `api_failure_shutdown`.

**Behavior:** Automatic exponential backoff with 10 retry attempts. On final failure the bot performs a graceful shutdown (snapshot saved, open orders cancelled).

**Action:**
1. Check Alpaca status: https://status.alpaca.markets
2. Wait for service restoration
3. Restart:
   ```bash
   python main.py --mode live
   ```
4. Verify reconciliation ran on startup:
   ```bash
   grep reconcile logs/main.log | tail -5
   ```

---

## 5. Monitoring

### Web Dashboard

```bash
streamlit run streamlit_app.py
# http://localhost:8501
```

Reads from local files only — never calls the Alpaca API. Safe to run alongside the live session or independently. Accessible remotely if port 8501 is forwarded.

---

### Terminal Dashboard (requires live session running)

```bash
python main.py --mode dashboard
```

Uses WebSocket data from the live session. Displays real-time prices, regime, positions, P&L, and circuit breaker state.

---

### Log Files

```bash
# Last 20 trades — formatted JSON
tail -20 logs/trades.log | python -c "import sys,json; [print(json.dumps(json.loads(l),indent=2)) for l in sys.stdin if l.strip()]"

# Recent alerts — message field only
tail -10 logs/alerts.log | python -c "import sys,json; [print(json.loads(l)['message']) for l in sys.stdin if l.strip()]"

# Regime changes
grep regime_change logs/regime.log | tail -5

# Follow main log in real time with pretty-print
tail -f logs/main.log | python -m json.tool
```

---

## 6. Weekly Maintenance

| Task | When | Command |
|------|------|---------|
| HMM auto-retrain | Every Monday (configurable: `system.retrain_day`) | Automatic |
| Review backtest results | Monday after retrain | `python main.py --mode backtest` |
| Archive / verify log rotation | Monday | `ls -lh logs/` — rotates at 10 MB, 30 files kept |
| Review weekly P&L | End of week | `grep weekly_pnl logs/main.log \| tail -1` |

If Monday retrain did not run (check `grep retrain logs/main.log`), run manually:
```bash
python main.py --mode train-only
```

---

## 7. Configuration Changes

All configuration lives in `config/settings.yaml`. Credentials are in `config/credentials.yaml`.

**Procedure for any config change:**
1. Edit the relevant file
2. Kill the running bot gracefully
3. Restart

```bash
kill -TERM $(cat regime_trader.pid)
python main.py --mode live
```

**Changes that require model retraining** (run `train-only` before restarting live):

| Parameter | Location |
|-----------|----------|
| `hmm.n_components` | `settings.yaml` |
| `hmm.n_iter` | `settings.yaml` |
| `hmm.n_init` | `settings.yaml` |
| `hmm.covariance_type` | `settings.yaml` |
| Any feature engineering parameter | `settings.yaml` |

**Changes that do NOT require retraining** (restart only):

| Parameter | Effect |
|-----------|--------|
| `risk.max_risk_per_trade` | Position sizing |
| `risk.max_dd_from_peak` | Peak halt threshold |
| `strategy.*` allocation percentages | Signal weights |
| `broker.symbols` | Symbol list |
| `system.log_level` | Log verbosity |

---

## 8. Model Retraining

```bash
# Manual retrain — fetches fresh data, trains HMM, saves model
python main.py --mode train-only
# Model saved to path specified in system.model_save_path (default: models/hmm_model.pkl)
# Next live start loads the new model automatically
```

After retraining, validate before going live:
```bash
python main.py --mode backtest
python main.py --mode dry-run
```

---

## 9. Credential Rotation

1. Update `config/credentials.yaml` with new Alpaca API key and secret
2. Restart the bot:
   ```bash
   kill -TERM $(cat regime_trader.pid)
   python main.py --mode live
   ```
3. The old session terminates cleanly; new session authenticates with new credentials
4. The PID file ensures no duplicate sessions start simultaneously

> **Security note:** `config/credentials.yaml` should be mode `600` and excluded from version control. Verify `.gitignore` includes `config/credentials.yaml`.

---

## 10. Backtest Before Go-Live

Run the full evaluation suite before enabling live (real-money) trading:

```bash
# Walk-forward backtest on recent data
python main.py --mode backtest

# Compare vs benchmarks (SPY B&H, 60/40, equal-weight)
python main.py --mode compare

# Stress test against known crisis periods (COVID 2020, Rate Hike 2022, GFC 2008)
python main.py --mode stress-test
```

Review all three outputs. Do not proceed to live trading if the stress test shows ruin-level drawdowns or if the walk-forward Sharpe ratio is below 0.5.

---

## 11. Troubleshooting Table

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| `trading_halted.lock` exists | Peak drawdown breach | Investigate → `rm trading_halted.lock` → restart |
| No snapshot after shutdown | Process crashed before save | Check `logs/main.log` for `CRITICAL` entries |
| Regime stuck on "unknown" | HMM model not fitted or missing | Run `python main.py --mode train-only` |
| All orders rejected | CB halted or lock file present | Run `python main.py --mode status` |
| WebSocket disconnecting repeatedly | Network instability | Bot auto-reconnects (10 attempts); check ISP/VPN |
| Model older than 7 days | Missed Monday auto-retrain | Run `python main.py --mode train-only` manually |
| Streamlit shows stale data | Bot not running | Check PID file: `kill -0 $(cat regime_trader.pid)` |
| Signals paused, market open | `max_bars_without_data` exceeded or `hmm.min_confidence` not met | Check status; verify data feed |
| Flicker mode active | Rapid regime changes detected | Wait — system auto-recovers when regime stabilizes |
| Duplicate PID file on startup | Previous crash; stale PID | Verify no process running, delete PID file, restart |

---

## 12. Key File Locations

| File | Purpose |
|------|---------|
| `regime_trader.pid` | Process ID of the running live session |
| `trading_halted.lock` | Hard stop; manual deletion required to resume |
| `state_snapshot.json` | Last known bot state (positions, equity, CB state) |
| `models/hmm_model.pkl` | Trained HMM model file |
| `config/settings.yaml` | All system configuration |
| `config/credentials.yaml` | Alpaca API credentials (keep secret) |
| `logs/main.log` | System events, errors, daily summary |
| `logs/trades.log` | All trade executions |
| `logs/alerts.log` | All alert events |
| `logs/regime.log` | Regime detection changes |
