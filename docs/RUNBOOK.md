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

Run these commands from the project root.

```bash
cd ~/Developer/regime-trader

# Step 1 — Train first if model is missing or older than 7 days
python main.py --mode train-only

# Step 2 — Dry-run to verify the full pipeline before committing
python main.py --mode dry-run

# Step 3 — Start trading. Destination comes from broker.paper_trading in
#          settings.yaml AND ALPACA_PAPER in .env, which must not disagree.
#          Default configuration is PAPER. See §9a before changing it.
python main.py --mode live

# Step 4 — Start web dashboard in a separate terminal
streamlit run streamlit_app.py
# Available at http://localhost:8501

# Check status at any time
python main.py --mode status
```

> **Note:** Never skip the dry-run step on first startup after configuration changes.
> The dry-run validates data feed connectivity, model load, and the full risk chain
> without placing any orders.
>
> Dry-run and paper/live are **separate safety axes.** `--mode dry-run` and
> `system.dry_run` suppress broker *mutations*; `broker.paper_trading` and
> `ALPACA_PAPER` decide the *destination account*. Dry-run does **not** force a
> paper connection.
>
> `system.dry_run: true` is a **non-overridable floor** — effective dry-run is
> `(--mode dry-run) OR (system.dry_run)`, so **`--mode live` cannot clear it.**
> With it set, no order is submitted, modified, cancelled, or closed even under
> `--mode live`, and a `CRITICAL` line is logged saying so.

---

## 3. Stopping the Bot

```bash
# Graceful shutdown — sends SIGTERM, triggers snapshot save and local cleanup
kill -TERM $(cat regime_trader.pid)

# Wait ~5–10 seconds, then verify
python main.py --mode status   # should report "no snapshot" or show stale timestamp
```

> **What shutdown does with orders depends on whether the run is D8-capable.**
> D8 remains **OPEN** (finding not closed; no operational approval; see §3a).
>
> **Without a D8-capable runtime** (dry run, no mutation runtime, or no D8
> coordinator): Shutdown does NOT cancel orders or close positions. A non-dry-run
> shutdown on this path logs a `WARNING` beginning:
>
> `SHUTDOWN: automatic broker cancellation was NOT performed`
>
> **With a D8-capable runtime** that legacy warning is not logged. Instead, after
> admission is closed and admitted work has drained, the process runs **at most one**
> journaled, protected D8 cancellation pass (§3a) and logs one
> `D8 SHUTDOWN REPORT: state=…` line. The pass cancels only orders this process
> journaled as acknowledged during its own run, makes at most one DELETE request per
> such order, never resends, and never closes positions.
>
> Keep four things apart; none implies another:
>
> 1. **Local shutdown completion** (`System offline`) means local cleanup finished.
>    It says nothing about the broker.
> 2. **Cancellation acknowledgement** (a D8 outcome `acknowledged`) means the broker
>    accepted the DELETE request. It does **not** prove the order is terminal; it may
>    still fill.
> 3. **Target evidence** (a D8 skip such as `terminal` or `absent`) is what one exact
>    read returned at that moment. It is not proof that the order can never fill.
> 4. **Unresolved debt**: any durable D8 `PREPARED` blocks every later start
>    (P-1), whatever its recorded outcome.
>
> After **every** live or paper shutdown, on either path:
>
> 1. Assume working orders may remain at the broker and may fill after the bot stops.
> 2. Existing positions were not closed.
> 3. Check open orders and positions in the Alpaca dashboard, and decide there
>    what to cancel or close. The bot does not verify broker state at shutdown.
>    (If a D8 report or startup refusal names D8 debt, broker reads or actions are
>    governed by P-1/P-2 and OA-4 instead; see §3b.)
>
> A dry-run shutdown never mutates the broker, and it does not check live broker
> state either.

> **How shutdown proceeds, and when it is finished.** `SIGTERM` / `Ctrl-C`
> only *request* shutdown; the bot stops admitting work at once and its main
> thread runs the cleanup. If cleanup cannot finish yet — the risk-off worker
> is still running (an account read may be in flight), a protected liquidation
> is still executing (an enforced guard; liquidation is not wired into
> production today, so this case does not arise in normal operation), or a
> component did not stop — the process **stays up**,
> logs `CRITICAL SHUTDOWN INCOMPLETE … retrying every 5s`, keeps its journal and
> its PID file (live mode; dry-run writes none), and retries until cleanup completes. That can take
> indefinitely long: account reads have no proven time bound. Sending
> `SIGTERM` again does not force an exit and does not delete the PID file.
>
> Shutdown is finished only when `System offline` is logged; the PID file is
> then removed (only if it still names this process) and the process exits 0.
>
> **Terminal operator hold.** If shutdown cannot prove that ordinary admission is closed, or admitted work is still running when the 30 s shutdown budget expires, the process logs `SHUTDOWN OPERATOR HOLD for session <session>: reason=<reason>; closure=<closure> …` (CRITICAL) and then holds: it keeps its journal and mutation runtime, admits no new submit, cancel or liquidation, and never retries or releases. Repeated SIGTERM/Ctrl-C and in-process interruptions are recorded and do not end the hold. Only forced termination ends it, and that requires operator approval (P-2, OA-2); it cancels nothing and clears nothing, and the next start's replay decides.
>
> If the session ended because of a fatal error, the process still exits
> **nonzero** after cleanup. A PID file left behind therefore means cleanup
> was not confirmed — check `logs/main.log` and the broker.

> **Do NOT use `kill -9` except as the approved last step of P-2 (OA-2).** SIGKILL (or
> any forced process death) runs no shutdown code: the snapshot may be stale,
> in-memory state is lost, and the PID file is left behind. The next start
> treats that file as **stale** when its PID is no longer running (a reused PID
> can make it look live — verify by hand). The journal's lock is released by
> the OS, and the next start's journal verification decides what is
> outstanding. Forced termination cancels no order, clears no debt and completes
> no D8 pass. If cleanup keeps logging
> `SHUTDOWN INCOMPLETE`, read the reason it gives before forcing anything.

> **The next start may refuse (F17 K1).** Every start — paper and dry run alike — reads each
> order the journal records as acknowledged, and refuses unless every one is dead with a reported
> fill of exactly zero. An order left working, or one that filled, makes the next start refuse.
> See §8f.

### 3a. The D8 shutdown cancellation pass (implemented; not authorised for operational use)

**Status:** implemented in this build; D8 remains **OPEN** and no operational approval has been
given (G4 pending). This section describes behaviour; it is not approval to trade.

- **Startup step 7a.** Before any order-capable component exists, the process durably records its
  own process epoch at exactly the sequence the verified startup replay ended on. If that record
  cannot be written, the process revokes its mutation authority and does not start trading. A dry
  run writes no epoch (`epoch write skipped (dry-run); D8 local-only`).
- **When the pass runs.** Once per process, only on a D8-capable, non-dry-run runtime, after shutdown
  has closed admission and admitted work has drained within the shared 30 s budget, and only if the
  risk-off worker is quiescent. It is bounded by the **same** original shutdown deadline (never reset).
- **What it selects.** Journal-only: orders this process's epoch journaled as acknowledged and that
  have no legacy cancellation record, no conflicting liquidation and no other holder. At most 64.
  Orders acknowledged by an earlier process are never selected. No broker listing is used.
- **Per selected order.** One exact read. If the order is not working, a durable skip is recorded and
  nothing is sent. If it is working: a durable D8 `PREPARED` record is written first, then at most one
  DELETE request, then its outcome (`acknowledged`, `rejected`, `ambiguous`) is recorded if the
  journal allows. No resend, no second DELETE, no position close.
- **If the outcome is unknown** (ambiguous, or the outcome could not be recorded after the DELETE may
  have been sent), mutation authority is revoked before the lease is released, and the send latch
  stays armed: the runtime cannot be closed and shutdown enters the terminal hold
  `reason=d8_send_unresolved` (R-32 below). A leaked pass scope enters `reason=d8_pass_scope_leaked`.
- **If the drain budget expires first**, the process records `d8_pass_not_run` (`drain_incomplete` or
  `liquidation_active`) when the journal allows, then enters the operator hold; no order is examined.
- **Next start.** Every durable D8 `PREPARED` — whatever outcome follows it — refuses every later
  start (R-33). There is no discharge, adoption, replay relaxation or authority restoration (P-1).

**D8 report lines (approved C-5 wording; exact).**

| Row | Exact text | When |
|---|---|---|
| R-29 | revocation `"confirmed"`, `"not required"`, `"revocation not confirmed"` | field of every D8 report; never "not required" while a DELETE was entered with the latch armed |
| R-30 | `containment_class: "lifecycle-scoped (not global lease blocking)"` | field of every D8 report |
| R-31 | `Mutation lease release did not complete; mutation serialization may be wedged; mutation safety is unproven.` | the attempt lease could not be released; diagnostic only — no zero-mutation or liveness claim |
| R-32 | `shutdown cannot complete: a D8 cancellation outcome is unresolved; process termination requires operator approval and cancels nothing; the next start's replay decides` | `D8SendUnresolvedError` observed at close: terminal `OPERATOR_HOLD`, never retried |
| R-33 | `Startup refused: D8 cancellation debt for attempt(s) <ids>. Nothing was cancelled, cleared, adopted or written. Broker state is unknown. No supported procedure discharges this debt: preserve the journal and escalate.` | a durable D8 `PREPARED` exists. "Nothing was cancelled…" refers only to that startup check's own actions; it does not prove an earlier process sent nothing |
| R-34 | `no DELETE sent by this process` | per admitted attempt: the token was never consumed and the DELETE was never entered |
| R-34 | `PREPARED; DELETE entry unknown` | per admitted attempt: the token was consumed after a durable `PREPARED`, and the DELETE was not entered |
| R-34 | `DELETE may have been sent; authority revocation not confirmed` | per admitted attempt: the DELETE was entered, its latch was not cleared by a durable acknowledged/rejected outcome, and revocation was not confirmed |
| R-34 | `SENT_OUTCOME_UNRECORDED` | per admitted attempt: the DELETE was entered and no outcome was durably recorded |
| R-34 | `journal uncertain; no pass; replay decides` | the selection snapshot was refused (writer not READY); no pass began |
| R-34 | `D8 not run: <reason>; no order examined; broker state not observed` | a not-run decision (R-20 family) |
| R-34 | `exact read attempted` | the exact lookup was called and its outcome is unknown (skip record note) |
| R-34 | `epoch with no D8 activity: <n>` | startup count of earlier epochs with no D8 activity (log only; OD-B3) |
| R-34 | `epoch write skipped (dry-run); D8 local-only` | dry run at startup step 7a |

None of these implies broker terminality or absence. The `d8_send_unresolved` hold name is **not**
evidence that a DELETE was sent; only the per-attempt statements above say what happened.

The pass state is logged as `D8 SHUTDOWN REPORT: state=<P-state>; <detail>; {report}`. The report's
`attempts` list carries one of the per-attempt R-34 statements above for every admitted attempt, or
the attempt's recorded outcome (`acknowledged`, `rejected`, `ambiguous`) when none of them applies.
`append_gate` (`open`, `uncertain`, `unavailable`) states the journal's own condition. A closed pass
reads `closed(<result>, <reason>)` using the journal's close values. `<reason>` in the not-run family
is one of `drain_incomplete`, `authority_revoked_before_pass`, `no_eligible_targets`,
`conflicting_liquidation_debt`, `budget_expired_before_selection`,
`lease_unavailable_before_selection`, `target_set_over_limit`, `liquidation_active`; or an
in-memory-only reason that is never persisted: `epoch_not_opened` or `admission refused: <REASON>`.
A not-run decision whose record was refused before write keeps the same line, with state `P7`
instead of `P5`.

**Append gate not OPEN (U-3).** When the append gate is not OPEN — the append was suppressed, or a
failed append left its durability unknown (`uncertain`) or the journal unavailable
(`unavailable`) — no further D8 record is written and the pass is `P7` with exactly
`journal uncertain; replay decides`. This covers a selection-time abort on a gate that is not OPEN,
a not-run decision whose record was suppressed or failed with durability unknown, a pass-opened
append that failed that way, and a pass whose skip or close append was suppressed or failed that
way. It never says "no pass", because the pass-opened record may be durable. The separately
approved `journal uncertain; no pass; replay decides` is used only when the selection snapshot was
refused.

**Pass-level lines (owner-approved; each only at its exact trigger, all `P7`):**

| Exact text | When |
|---|---|
| `D8 not run: selection failed before pass opening (in-memory outcome only; not persisted)` | an unexpected failure after the selection lease was requested and before pass opening was called; the gate is OPEN and no decision had been reached |
| `D8 not run: pass opening refused before write (in-memory outcome only; not persisted)` | the pass-opened append was refused before write (the gate is back OPEN, which proves nothing was written) |
| `pass ended before close; per-attempt statements stand; replay decides` | the pass-opened record was written, the gate is OPEN, and the pass ended before its close append was reached |
| `pass close refused before write; per-attempt statements stand; replay decides` | this pass's close append was refused before write (the gate is back OPEN) |
| `D8 outcome not classified; replay decides` | any other unexpected end that none of the lines above proves (for example, a failure after a decision had been reached, or a skip refused before write so the close was never attempted) |

None of these lines says whether a DELETE was sent or what the broker holds; the per-attempt
statements above remain the only record of what each admitted attempt did.

### 3b. Operator procedures P-1 and P-2 (design text; every OA-n unavailable until G4)

> **No operational action below is authorised.** OA-1…OA-4 each need a separate, explicit owner
> operational approval (G4), which has not been given. Until then they are **unavailable**.
> **OA-4 scope (narrow):** OA-4 governs broker reads or broker actions undertaken as part of P-1
> permanent D8 PREPARED-debt handling or P-2 stuck-D8-shutdown handling. It does not silently rewrite
> unrelated existing HEAD RUNBOOK guidance for ordinary non-D8 shutdown or the pre-existing R-W1
> journal halt. Any D8-build RUNBOOK text that could be read to authorize those actions must mark them
> OA-4 and remain unavailable until G4 operational approval.

**P-1 — Permanent D8 PREPARED debt (terminal).** Detection: the R-33 startup refusal; possibly a last
shutdown report with `send_unresolved: True` or `revocation not confirmed`. Once any D8 attempt reaches
`PREPARED`, that journal can never start a trading process again under the approved policy.

| # | Step | Approval |
|---|---|---|
| P1-1 | Record the refusal line verbatim, its timestamp, the build commit and the attempt ids it names. | none (read-only) |
| P1-2 | **Stop starting.** Every start, dry run included, makes K1 broker reads (§8f) and may run the legacy cancellation reconciliation pass (§8b). Any further start attempt is **OA-1**. | **[OA-1 — unavailable]** |
| P1-3 | Preserve the journal, its lock file, `logs/main.log`, the snapshot and the PID file exactly as found; record the journal's SHA-256 and size in place, only after confirming no regime-trader process is alive. | none (read-only) |
| P1-4 | Diagnose with read-only tools only: `python main.py --mode status` (local snapshot only), log greps, process/lock checks. | none |
| P1-5 | Escalate to the owner with the P1-1 record, the attempt ids, the last shutdown report lines, journal hash/size and logs. | none |
| P1-6 | Broker state stays unknown to the system. Viewing or acting in the broker's own interface is outside the system; it never discharges the debt and the next start still refuses. | **[OA-4 — unavailable]** |

Never permitted: editing, truncating, moving, renaming or deleting the journal or its lock; resending
or retrying the DELETE; presenting a manual broker action as D8 completion; provisioning a fresh
journal or re-pointing the journal path; starting an older build; declaring the debt discharged;
restoring mutation authority. §8c/§8d (submission evidence) do not apply to D8 debt.

**P-2 — Stuck shutdown (including LW-3).** Three questions stay separate: A. local liveness (is the
process alive but unable to finish?); B. unresolved broker state (could orders still work or fill, or
a DELETE have been sent with an unknown result? — applies after **every** shutdown and is never
resolved by termination); C. process ownership (PID file, journal lock).

| Class A cause | What the operator sees |
|---|---|
| Terminal operator hold (admission not provably closed, drain budget expired, `d8_send_unresolved`, `d8_pass_scope_leaked`) | `SHUTDOWN OPERATOR HOLD for session <session>: reason=<reason>; closure=<closure> …` then periodic `OPERATOR HOLD continues: …` — terminal (D-1); signals and in-process interruptions are recorded and absorbed (H-5, D-2); only forced termination (OA-2) ends it; the runtime and journal stay owned until then |
| `WorkerNotQuiescentError`, `LiquidationRuntimeBusyError` | `CRITICAL SHUTDOWN INCOMPLETE … retrying every 5s` |
| LW-3 (lease owner lock leaked) | no further progress lines; the process stays alive; not bounded by the 30 s budget. A liveness limitation only — no mutation-safety claim |

| # | Step | Approval |
|---|---|---|
| P2-1 | Record first: the last 200 log lines, every D8 report line, the hold reason line and the last `OPERATOR HOLD continues` report, `ps`/`lsof` for the PID and journal. The in-memory report is lost at process death. | none |
| P2-2 | Classify A/B/C. State class B explicitly in the record, every time. | none |
| P2-3 | Wait; do not escalate the signal. A second SIGTERM/SIGINT is recorded and does not end a hold. Do not rerun anything, force lease release or attempt a second DELETE. | none |
| P2-4 | Forced termination: runs no shutdown code; the OS releases the journal lock; the PID file stays; the D8 report is lost. It does **not** cancel any order, clear any debt, resolve the latch, complete or rerun the pass, confirm a revocation, or say whether an in-flight DELETE reached the broker. | **[OA-2 — unavailable]** |
| P2-5 | Do not restart to "retry the pass". A restart is a new process with a new pass only if replay is SAFE; it also makes K1 broker reads. If a D8 `PREPARED` is durable, go to P-1. | **[OA-3 — unavailable]** |
| P2-6 | Broker-side checks or actions are outside the system and are never D8 completion. | **[OA-4 — unavailable]** |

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
- **Positions are not closed automatically.** A halt performs no liquidation in this build; existing
  positions and any working orders stay as they are. Review them in the Alpaca dashboard.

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
2. New entries stop at the **first** stale market-data cycle, not at a threshold — the market-data freshness gate refuses the cycle immediately (R2-A1). After `max_bars_without_data` **consecutive** freshness failures (configurable in `settings.yaml`, default 3) the equity feed is additionally declared **degraded**: a `CRITICAL` is logged once and a `DATA_FEED_DOWN` alert fires once. The threshold changes what you are told, not what is blocked. Existing positions are held throughout, and stop tightening, cancellation, closing and liquidation all remain available. One fresh cycle clears the state and fires `DATA_FEED_RESTORED` with the downtime; processing resumes in that same cycle. The counter tracks equity freshness failures only — crypto cycles and stale regimes do not increment it — and it is not persisted across a restart.
3. Verify Alpaca WebSocket status at https://status.alpaca.markets
4. Restart the bot — WebSocket reconnects automatically on startup:
   ```bash
   kill -TERM $(cat regime_trader.pid)
   python main.py --mode live
   ```

---

### API Connection Lost

**Symptoms:** Repeated `api_retry` log entries; eventual `api_failure_shutdown`.

**Behavior:** Automatic exponential backoff with 10 retry attempts. On final failure the bot performs a graceful shutdown (snapshot saved). **Open orders are NOT cancelled and positions are not closed** (D8-A containment, see §3) — check the broker separately once it is reachable.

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

All runtime configuration lives in `config/settings.yaml`.

**Credentials are split by purpose:**

| What | Where | Loaded by |
|------|-------|-----------|
| Alpaca broker credentials — `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, `ALPACA_PAPER` | project-root `.env` | `core/alpaca_client.py`, from the environment |
| Optional alert credentials — SMTP, Slack/Discord webhooks | `config/credentials.yaml` | `core/alerts.py` |

`config/credentials.yaml` is **not** the Alpaca credential source. No broker key
is ever read from it.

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
# Manual retrain — fetches fresh daily data, trains HMM, saves model
python main.py --mode train-only
# Model saved to path specified in system.model_save_path (default: models/hmm_model.pkl)
# Next live start loads the new model automatically
```

After retraining, validate before going live:
```bash
python main.py --mode backtest
python main.py --mode dry-run
```

**What `--mode train-only` does.** It is also the recovery path in §8a, so its properties
matter:

- It does **not** load the existing persisted artifact first. It builds a fresh engine, fits,
  and saves. A refused or corrupt model therefore does not block retraining.
- It trains on **daily** bars, explicitly. The same value supplies the data request and the
  artifact's recorded provenance, so the two cannot disagree.
- It records the training symbol — the first entry in `broker.symbols`.
- It writes a **schema-v1** artifact: `artifact_schema_version`, `training_timeframe`,
  `training_symbol`, plus the model, regime metadata, BIC, training date, config, and feature
  count.
- It saves **atomically** — a temporary file in the same directory, then an atomic replace. A
  failed serialization leaves the previous artifact intact. There is no versioned backup; keep
  your own copy first if you want one.

---

## 8a. Startup Refuses the Model (Provenance)

Startup can abort with a `CRITICAL` log line and a `ModelProvenanceError` naming
`models/hmm_model.pkl`. This is a deliberate refusal, not a crash.

**Why it happens.** A persisted model records the timeframe and symbol it was trained on. If
that record is absent, malformed, or disagrees with what the runtime expects, the model is
refused rather than used. Causes:

| Cause | Meaning |
|---|---|
| **Legacy artifact** | Trained before provenance tracking; has no `artifact_schema_version`, so what it was trained on cannot be established |
| Timeframe mismatch | Model fitted on one frequency, runtime configured for another |
| Symbol mismatch | Model fitted on a different symbol than `broker.symbols[0]` |
| Feature-count mismatch | The feature set changed since the model was fitted |
| Malformed or future schema version | Artifact unreadable or written by newer code |

**What the refusal does NOT do.** It does not retrain, does not fetch market data, and does not
modify or delete the artifact. Automatic retraining here would overwrite the very file whose
provenance was in question — silently, and destroying the evidence. The decision is yours.

Note this is independent of model *age*: provenance is validated before the staleness check, so
a legacy or mismatched artifact is refused whether it is fresh or stale. A **valid** model that
is merely older than `system.model_max_age_days` still retrains automatically as before.

**Recovery:**

```bash
# 1. Read the refusal — it names the specific reason
grep -i provenance logs/main.log | tail -5

# 2. Optional: keep a copy of the current artifact before replacing it
cp models/hmm_model.pkl models/hmm_model.pkl.bak

# 3. Retrain explicitly. This does not load the refused artifact.
python main.py --mode train-only

# 4. Validate, then resume
python main.py --mode dry-run
python main.py --mode live
```

> **Ordinary corruption is different.** A model file that fails to unpickle at all — as opposed
> to failing its provenance check — still triggers the existing automatic retrain on startup.
> Only provenance failures abort.

> Completing this recovery makes the code willing to start. It is **not** evidence that the
> strategy or the operator is ready for real capital — see FAQ §1a.

### Local state note

The `models/hmm_model.pkl` currently on this machine predates provenance tracking and is
therefore classified **legacy**. `--mode live` and `--mode dry-run` will refuse it until it is
retrained explicitly with the procedure above. `--mode backtest`, `--mode compare`, and
`--mode stress-test` are unaffected: they fit their own in-memory models and never load the
persisted artifact. The artifact has deliberately not been tagged or retrained on your behalf —
writing provenance into it would record an assumption as if it were a fact.

---

## 8b. Startup Refuses the Mutation Journal (Compatibility)

Startup can abort with a `JournalIntegrityError` naming an **unknown `record_type`** —
`cancel_prepared` or `cancel_transition` — and a byte offset in the mutation journal. Like §8a
this is a deliberate refusal, not a crash, and not a sign that anything is broken.

**Why it happens.** The mutation journal is the durable record of every broker mutation this
system commits to. Cancellation records were added to it at checkpoint `de60e8a`. A binary
older than that checkpoint does not know those record types, and a journal it cannot read in
full is a journal whose unfinished business it cannot see — so it refuses to resume rather than
guess. You will see this after starting an older build against a journal written by a newer one.

**This is a compatibility refusal. It does not mean the journal is corrupt.** The bytes are
intact and the checksums pass. A newer build reads the same file without complaint. Genuine
corruption reports differently — a checksum mismatch, a sequence break, or a torn final record —
and replay never repairs or rewrites the file in either case.

**Recovery: use a build that understands the records.**

```bash
# 1. Confirm the refusal names an unknown record_type, not a checksum or sequence failure
grep -i "record_type\|JournalIntegrityError" logs/main.log | tail -5

# 2. Return to a build at or after the checkpoint that added cancellation records
git log --oneline de60e8a -1

# 3. Start again with that build. The journal is read as-is; nothing is migrated.
python main.py --mode dry-run
```

> **Do NOT delete the journal. Do NOT re-provision, truncate, or move it aside** to get past
> the refusal. It is the only record of which broker mutations were committed to and never
> confirmed. Removing it does not resolve anything — it destroys the evidence any reconciliation
> would need, and converts a recoverable situation into an unknown broker position.

**A separate refusal you may see instead.** A journal holding an **unresolved** cancellation —
one prepared but never confirmed, ambiguous, or explicitly unresolved — blocks mutation
authority at startup by design, on a build that reads it perfectly well. That refusal names the
outstanding identities rather than an unknown record type. **Automatic clearance of outstanding
debt is not implemented**, with one narrow exception for cancellations only.
- **The exception.** Startup makes exactly **one** cancellation reconciliation pass. It is
  read-only toward the broker: no cancel is resent. It records a cancellation as resolved
  **only** when the target order reads back filled or dead-terminal, and startup then decides
  from a fresh replay.
- **What still blocks.** Anything that pass cannot establish keeps blocking. **Submission** debt
  has no automatic clearance of any kind; the commands in §8c and §8d record evidence only.
- **No manual procedure.** There is **no supported manual procedure** that clears outstanding
  cancellation or submission debt. The same rule applies: the journal is preserved, never
  deleted, never hand-edited. Escalate rather than improvise.

---

## 8c. Recording Broker Observations for Unresolved Submissions (PAPER, evidence only)

When startup refuses because the journal owes **submission** reconciliation, this optional,
explicitly run command records what the broker currently says about each outstanding
submission. **It is evidence only.** Every obligation stays blocking afterwards, startup still
refuses, and nothing is resolved, cleared, admitted, restored or re-armed. It is never run
automatically, and startup does not call it.

```bash
# Stop the trading process first. The command refuses while anything else holds the journal.
python -m core.submission_observation_command \
    --expected-account <ACCOUNT_ID> \
    --deadline-seconds <SECONDS> \
    --max-obligations <N>
# Optional: --config <path to settings.yaml>   (same default as main.py)
python -m core.submission_observation_command --help
```

All three arguments are required, and none has a default:

- `--expected-account`: the broker account the journal is bound to. It is checked against
  the journal header after the journal is locked, then against the broker's own answer. It is
  never printed.
- `--deadline-seconds`: positive and finite. See the deadline limits below.
- `--max-obligations`: a positive whole number. If more submissions are outstanding than this,
  the **whole pass is refused before any order lookup**. The pass is never truncated.

**What it touches.**

- **The broker:** reads only. That is one account/health check, then up to one order lookup per
  outstanding submission. It places, cancels and closes nothing.
- **The local PAPER journal:** when the pass records, one durable, non-resolving observation
  record per outstanding submission.

It works only on PAPER and only on an **existing** journal. It never creates, provisions,
repairs, truncates or deletes one. A missing journal is refused.

**Order of operations (lock first).**

1. The command refuses unless Ctrl-C works, meaning SIGINT is Python's default handler. A
   process started with SIGINT ignored is refused.
2. It refuses LIVE before building any broker client.
3. It opens and **exclusively locks** the existing journal, and checks that it is bound to the
   stated account. **No broker contact happens before this point.** A journal held by a
   running trading process is refused, with no broker contact.
4. It builds the broker client **while holding the lock**. This is the one account/health read.
   It then requires PAPER and the stated account.
5. It applies the obligation limit. It then makes one observation pass, closes the journal and
   exits.

While the command runs, a trading start will refuse with a lock conflict. Let it finish first.

**The deadline is cooperative, not a time limit.** It is checked only when the pass starts and
after each completed order lookup. It cannot stop an order lookup already in progress (that
lookup's own retries and back-off apply), the account check, the recording step or cleanup.
When it fires, **nothing is recorded.** Use Ctrl-C to stop the command. There is no promise of
a maximum total running time.

**Reading the output.** The output gives counts, the reason, at most one client order id where
one is needed, the broker contact made, and the exit code. It never prints account ids,
fingerprints, credentials or raw broker messages.

| Exit | Meaning | What to do |
|---|---|---|
| 0 | No outstanding submissions, or all observed and recorded | Debt is still blocking. There is **no supported procedure** that resolves it yet; do not edit the journal (§8d) |
| 2 | Refused before any order lookup (arguments, Ctrl-C precondition, config, LIVE, journal missing or locked or wrong account, broker client or identity, the obligation limit, or a recorder refusal) | Read the reason. Nothing was recorded |
| 3 | Not recorded, or stopped after a **definite** recorded prefix, or the deadline was reached. Includes `ownership_conflict`: a broker order id conflicts with a **reservation** made by an earlier recorded observation (another submission reserved that id, or this one reserved a different id) | The report says how many were recorded. With `ownership_conflict`, nothing was recorded |
| 4 | One record's outcome is **UNCERTAIN** | Only a fresh journal replay decides. Start (or rerun) to replay; a damaged final record will be refused |
| 5 | Observation aborted (for example `broker_id_conflict`: a broker order id conflicts with one in the journal's submission records themselves, not an observation, or two submissions in this pass returned the same id), an internal defect, or an unexpected failure | Investigate manually. Nothing was recorded, unless the report says 'Reporting a returned pass failed' or reports an unrecognised status after a pass returned; in either case, the journal may hold this pass's records, and only a fresh verified replay decides. |
| 6 | The pass result is shown, but **cleanup failed** | See below |

**Cleanup never proves the lock was released.** The command attempts to close the journal
exactly once. A normal return does not prove release, because operating-system errors during
unlock and close are suppressed by the journal writer. The report says so on its own line.
Process exit releases the lock at the operating-system level. If a later start reports a lock
conflict, look for a surviving process before anything else. There is no forced release,
retry, watchdog or automatic repair.

If the command is interrupted (Ctrl-C), the interrupt is re-raised after cleanup. In-memory
progress is then unknown, and the journal holds between zero and all of this pass's records.
The next start's fresh replay decides. **Do not delete, re-provision or edit the journal** to
get past any of these outcomes.

---

## 8d. Submission Determinations (PAPER, check-only) — NOT AUTHORISED FOR OPERATIONAL USE

> **Do not run this against a real journal yet.** The command exists and is tested offline, but
> operational use stays blocked until the operator-guidance prerequisite (contract item C22) is
> accepted and use is **separately authorised**.
>
> The startup refusal (`core/orchestrator.py`) no longer suggests manual resolution. It now says:
> - the outstanding debt keeps the process from trading;
> - apart from the single startup **cancellation** reconciliation pass, automatic reconciliation
>   is not implemented. That pass reads target orders from the broker without resending
>   anything, and writes only local journal records;
> - no supported procedure clears outstanding **submission** debt;
> - recorded submission observations or determinations do not clear it or restore mutation
>   authority.
>
> **No supported manual resolution procedure exists.**

`python -m core.submission_determination_command` records **check-only evidence**. For each
outstanding submission it makes one exact read of the broker order and, only if that read reports
a consistent, simple, unreplaced, leg-less order that is `canceled`, `cancelled`, `expired` or
`rejected` with a **reported** fill of exactly zero, appends one `submission_determination`
record. That is all it does.

- **It resolves nothing.** Every obligation stays blocking, startup still refuses, and no state,
  debt, admission, HALT or authority input changes. There is no release, clearance, force,
  override or recovery option, and none exists anywhere in this build.
- **It is not proof.** One read can't establish finality, corrected or busted fills, identity
  reuse over time, or position reconciliation.
- **It owns nothing.** The broker order id is recorded only as a check-only candidate. Later
  records may make a determination *stale*; staleness is derived and never rewrites history.

**Arguments, order and exits are the observation command's (§8c):** `--expected-account`,
`--deadline-seconds`, `--max-obligations`, optional `--config`; lock first, client under the
lock, cap before any lookup; exit codes 0 / 2 / 3 / 4 / 5 / 6, interrupts re-raised after cleanup.
Exit 0 means every obligation was **evaluated** — some may have been refused or found
insufficient — never that anything was resolved.

**Per-obligation output:** `<client_order_id> <recorded|refused|insufficient|not_attempted>
<reason|-> <current|stale|none>`. Reasons come from a closed list (for example
`status_not_dead`, `fill_not_reported`, `identity_ambiguous_at_venue`). Account ids, fingerprints,
credentials, broker order ids, raw broker messages and exception messages are never printed.

**Compatibility.** A build at or before `f566447` refuses any journal containing a
`submission_determination` record ("unknown record_type"), and so does startup on that build.
Recovery is to run the build that wrote it. Nothing is converted, skipped or repaired.

---

## 8e. In-Process Mutation Halt: A Submitted Order Is Unproven (F17 RC-1)

While the bot runs, the executor **revokes this process's mutation authority** when an order it
submitted can no longer be accounted for. From that moment every later submission, retry or
protected cancellation in this process is refused immediately with `MutationHaltError`, which the
bar callbacks log. Reads (positions, quotes, order status) keep working. Nothing restores authority
in-process.

The authority's revocation reason is one of these two fixed texts:

| Reason (exact text) | What triggered it |
|---|---|
| "a submitted order's state could not be established after its fill timeout; it may still fill and no further exposure may be created by this process" | After the initial limit order's fill timeout, the re-read failed or answered about a different order, **or** the post-acknowledgement assessment was interrupted (for example Ctrl-C during polling) |
| "a retry order did not fill within its timeout and its disposition is unproven; it may still fill and no further exposure may be created by this process" | A bounded BUY or market SELL retry was acknowledged but not seen filled — timed out, or the venue reported any non-filled status, including `pending_cancel` — or its assessment was interrupted |

**What it means:**
- **The order may still fill.** Nothing was cancelled, retried, adopted or resent by this halt.
- The order record shows `PENDING` with an explanatory error, never `CANCELLED` or `FILLED`. For a
  retry, one diagnostic read is quoted as text (venue status, reported quantities, the prior
  order's fill) and is **not** accounted.
- The `[EXECUTION INCIDENT]` log line and alert are emitted **after** authority is already revoked,
  so the alert cannot delay the halt. The existing "a cancellation attempt did not prove its target
  order terminal" halt now follows the same revoke-first order.

**Restart does not make it safe.** In-process revocation is not persisted. An ACKNOWLEDGED
submission still does not block the journal's replay verdict. Startup now also runs the K1
assessment (§8f), which reads this order and **refuses** the start unless it is dead with a reported
zero fill. K1 does not adopt, cancel or reconcile the order: a refused start stays refused, and an
admitted start has proven only that the journal-named orders were dead and unfilled when read.

**No supported procedure clears this.** Stop, preserve the journal and logs, and escalate. Compare
the broker's open orders and positions with intent before any further trading decision. Do not
delete, re-provision or edit the journal.

---

## 8f. Startup Refuses: Acknowledged Orders Not Established (F17 K1)

**Status: implemented, not authorised for operational use.** Operational use requires **both**
(1) C22 owner acceptance of this text and of the refusal vocabulary, **and** (2) a separate,
explicit operational authorisation. Neither has been given. C22 acceptance on its own does not
authorise operational use, and an operational authorisation cannot be given before C22
acceptance. This section describes behaviour; it is not approval to trade.

**What happens at every start.** After the journal replays SAFE (and after any cancellation pass
and its fresh replay), and **before** the liquidation policy is declared or any order-capable
component exists, the bot reads — once each, by exact `client_order_id`, in sorted order — every
order the journal records as **ACKNOWLEDGED**. This applies to **PAPER and dry run alike**: a dry
run makes the same broker reads and can refuse. LIVE is refused earlier by the bootstrap.

Startup continues only if **every** read shows the same order (client id and broker UUID), with the
journal's exact symbol, side, type, time-in-force, quantity and limit price, a simple order with no
replacement or legs, a dead status (`canceled`, `cancelled`, `expired`, `rejected`) and an
**explicitly reported** fill of exactly zero. Anything else refuses. The first refusal stops the
pass.

**What it does not do.** It writes nothing to the journal and sends nothing to the broker: no
order is cancelled, closed, adopted or cleared, no debt is discharged and no authority is restored.
It attributes no fill and does not reconcile positions or the account. It sees only orders the
journal names — manual orders, orders from another process or account, and pre-journal orders are
never read. A dead read can still be followed by a broker correction.

**The refusal.** `Startup failed: F17 K1 startup refusal: <token> for client_order_id <id> (<n> of
<m> acknowledged order(s) admitted before the stop, <k> not assessed). Nothing was cancelled,
closed, adopted, cleared or written. The named order may still be working or filling. No supported
procedure ends or adopts it: escalate. A restart repeats the same broker reads.`

| Token | Meaning |
|---|---|
| `k1_replay_malformed` | The journal replay is not the shape a verified journal has (never treated as "no history") |
| `k1_mode_mismatch` | The client or the journal is not PAPER |
| `k1_over_cap` | More acknowledged orders than the cap (default 100); refused before any read |
| `k1_duplicate_broker_order_id` | Two journal intents name one broker order |
| `k1_broker_order_id_malformed` | A journal broker id is missing or not a UUID |
| `k1_prepared_unsupported` | A notional (dollar-amount) intent; no exact quantity to compare |
| `k1_shutdown_requested` | Ctrl-C / SIGTERM was seen at a lookup boundary |
| `k1_deadline` | The cooperative deadline (default 300 s) had passed before the next lookup |
| `k1_lookup_identity_mismatch` | The venue answered about a different order |
| `k1_lookup_argument_invalid` | The client id was rejected locally |
| `k1_lookup_exception:<Class>` | The lookup raised; only the exception class is shown |
| `k1_absent` | The venue says the order does not exist (old orders may no longer be retained) |
| `k1_inconclusive` / `k1_permanent_failure` | The read established nothing (network, rate limit, credentials) |
| `k1_unrecognised_outcome` | An outcome this build does not know |
| `k1_broker_id_mismatch` | The returned broker UUID is not the journal's |
| `k1_field_conflict:<field>` | symbol, side, type, time_in_force, qty or limit_price differs |
| `k1_lineage_present` | Not a simple order, or replaced / replacing / with legs |
| `k1_unknown_status` | A status outside the known list |
| `k1_working:<status>` | Still working or not final (includes `pending_cancel`, `partially_filled`, `done_for_day`) |
| `k1_replaced` | Replaced; its successor is not journal-named |
| `k1_fill_not_reported` | No fill quantity was reported (a shown `0` is not proof) |
| `k1_fill_unparseable` / `k1_fill_inconsistent` | The reported fill is unusable or contradicts the status |
| `k1_filled` | The order filled completely |
| `k1_dead_partial` | The order is dead after a partial fill |

**Filled orders refuse restart, and history only grows.** The journal never closes an acknowledged
intent, so every start re-reads every acknowledged order ever placed. Consequently, until a
separately designed and authorised mechanism exists, the next start refuses permanently once:
any acknowledged order has filled (fully or partially), more acknowledged orders exist than the cap,
or an old order reads absent. **There is no supported automatic recovery, exemption, retirement or
bypass.** Do not edit, delete or re-provision the journal, and do not raise the cap to get past a
refusal. Stop, preserve the journal and logs, and escalate.

**Time and interrupts.** The cap bounds the number of lookups, not the time. The deadline is
**cooperative**: it is checked before each lookup and never interrupts one in flight. One lookup can
take many minutes (up to ten retried attempts with back-off and rate-limit waits; a slowly
trickling response is not bounded). With the bot's signal handlers installed, Ctrl-C and SIGTERM
only set a flag that is seen at the next lookup boundary; a second Ctrl-C is also only a flag. There
is no startup time limit. Killing the process is not a routine way to end a slow start; it is safe
with respect to K1 (K1 writes nothing and the OS releases the journal lock), but it does not make
the rest of startup transactional.

**Settings** (`broker` in `config/settings.yaml`): `acknowledged_assessment_cap` (100) and
`acknowledged_assessment_deadline_seconds` (300). A missing key means these values. `null`, a
true/false value, a non-number, a non-finite number or a value of zero or below **refuses startup**
rather than falling back. No setting disables the assessment.

**Not certified.** Broker semantics K1 relies on — terminal-status stability, retention of old
orders, the crypto symbol form returned for orders, the `order_class` value for simple orders, and
read-after-acknowledgement consistency — are unverified; each fails closed. K1 is containment, not
order ownership, and does not satisfy the Stage-2 restart-owner requirement.

---

## 8g. Fill Accounting Incidents (F17 RC-2)

When a limit order or retry is seen FILLED, the executor re-reads that one order and accounts for the
fill only if the read proves it exactly. These are the incidents it can raise. None of them cancels,
retries or resends anything, and none restores authority.

| Text in the record error / incident | What happened | Authority | Record |
|---|---|---|---|
| `fill_unaccounted:<token>` | The fill could not be proven from the re-read (unreadable, another order, not `filled`, quantities or price unparseable or inconsistent, invalid prior quantity, or an inexact aggregate) | **revoked** | `PENDING`; earlier fields untouched; no trade-log line |
| `fill_qty_mismatch` | The venue reports a filled quantity different from the quantity this process **sent** (any difference, including rounding) | **revoked** | `FILLED` with the **broker-reported** quantity and price; one trade-log line with `qty_basis="broker_reported_mismatch"` and `submitted_qty` |
| `submitted_qty_invalid` | The sent quantity itself was not a valid finite positive number | **revoked** | as for `fill_qty_mismatch` |
| `second finalization refused (<phase>[ after failure])` | A finalize attempt for this record failed or was still in progress, and another caller was refused. The record is terminal in this process and may be **stale or partially published** (for example `filled_at` set while status is still `SUBMITTED`) | already revoked by the failing path or its caller | never repaired |

**What to do.** Treat every one of these as "exposure not accounted by this process". Inspect the
broker's order (by its broker id), positions and fills directly. For a mismatch, compare `submitted`
with `returned` in the incident text — they are exact decimals. The trade log is not proof of a
write: logger failures are swallowed, and a log line interrupted mid-write is never retried. A line
with `price_basis="retry_leg"` describes **only the retry leg**; the record's `filled_avg_price = 0.0`
means "aggregate price not proven", and the dashboard entry price and recent-trades quantity show the
retry leg only.

**Restart does not clear it.** Revocation is in-memory. On restart, K1 (§8f) still refuses FILLED and
dead-partial history; no supported procedure clears these incidents. Stop, preserve the journal and
logs, and escalate.

---

## 8h. In-Process Journal Halt: An Append Did Not Finish (F17 R-W1)

Every journal append arms the writer before its first byte and returns it to ready only after the
record is written, made durable and recorded in memory. If anything interrupts an append part-way
(a storage error, an interrupt, a fault inside the append), the writer stays **ARMED** (or
**POISONED** after a write or durability failure). From then on, in this process:

| Refused | How it shows |
|---|---|
| Every journal-backed broker mutation: new orders, retries, **protective cancellations** and **liquidation** | `JournalPoisonedError` naming the journal writer as ARMED or POISONED |
| Every other journal record (risk baselines, trips, observations, determinations) | the same error |

This is deliberate. The record that was being written may or may not be on disk, and the process's
in-memory view of the journal can no longer be trusted. Nothing re-enables the writer in-process,
and no authority is restored.

**What to do.**

```bash
# 1. Stop the process (Ctrl-C once; let shutdown finish). Do not retry orders by hand.
# 2. Keep the journal and logs exactly as they are:
grep -i "ARMED\|POISONED\|prior_append_uncertain" logs/main.log | tail -20
# 3. Start again. Startup replays the journal from disk; that fresh, verified replay is what
#    decides whether the interrupted record exists, and startup refuses (§8b–§8f) if it owes
#    reconciliation.
```

> **Do NOT delete, edit, truncate or move the journal.** A torn final record is reported by startup
> and preserved for inspection; it is never repaired automatically.

**Protective actions are unavailable until restart.** While the writer is ARMED, the process cannot
cancel or liquidate through the journal. If exposure must be reduced before a restart is possible,
use the broker's own interface, and treat the journal as owing reconciliation on the next start.

**Evidence commands (§8c, §8d).** Outcome `prior_append_uncertain`, **exit 4**, means: the command's
next record did not start, and an earlier append in the same journal is unresolved. It is not a
broker rejection and not a clean partial run. Every obligation remains blocking; restart and let the
fresh replay decide.

**Storage waits are not bounded by timeouts.** Reads of the writer's state wait for any append that
is in progress, including its durability barrier. On slow or hung storage they wait without bound,
and lease or authorisation timeouts do not cover that wait (`LiquidationAuthorizer.authorize`'s
`timeout` bounds only the lease wait). A process that appears stuck in such a read is waiting on
the disk: check storage health before anything else.

**Journal input refusals.** `JournalInputTypeError` means a caller handed the journal a value that
is not an exact library type and could not be copied safely (for example a `datetime` subclass, or
a time zone object other than `datetime.timezone`). Nothing was written and the writer stays ready.
It indicates a code defect in the caller, not a journal fault: report it; do not work around it.

---

## 9. Credential Rotation

Alpaca broker credentials live in the **project-root `.env`** file, not in
`config/credentials.yaml`. Rotating them means editing `.env`.

1. Issue new credentials in the Alpaca dashboard.
2. Update the values in project-root `.env`:
   ```
   ALPACA_API_KEY=<new key id>
   ALPACA_SECRET_KEY=<new secret>
   ```
   Leave `ALPACA_PAPER` alone unless you are deliberately changing the trading
   destination — see §9a. Never paste a credential into `ALPACA_PAPER`.
3. Confirm the new key matches the configured mode. Alpaca key IDs are
   conventionally prefixed by environment (`PK…` paper, `AK…` live), and a known
   mismatch — paper mode with an `AK` key, or live mode with a `PK` key — refuses
   startup before any client is constructed. An *unrecognized* prefix only warns
   and is not treated as proof of environment.
4. Restart the bot:
   ```bash
   kill -TERM $(cat regime_trader.pid)
   python main.py --mode live
   ```
5. The old session terminates cleanly; the new session authenticates with the new
   credentials. The PID file prevents duplicate sessions starting simultaneously.
6. Verify in `logs/main.log` that the health check passed and that the logged
   trading mode is the one you intended.

> **Security note.** Keep project-root `.env` owner-only:
>
> ```bash
> chmod 600 .env
> ```
>
> Git does **not** track file permissions for this file — `.env` is gitignored and
> untracked, so the mode exists only on this filesystem. It must be re-established
> by hand on a fresh machine or a fresh clone. Verify `.gitignore` still lists
> `.env`, and never commit it.
>
> `config/credentials.yaml` (optional alert credentials only) should also be mode
> `600` and gitignored, but rotating Alpaca keys does not involve it.

---

## 9a. Changing the Trading Destination (paper / live)

`broker.paper_trading` in `settings.yaml` and `ALPACA_PAPER` in `.env` are
**independent safety inputs**. Neither overrides the other:

- If both are set and they **disagree, startup is refused** rather than silently
  resolved.
- A **malformed** `ALPACA_PAPER` value refuses startup; the offending value is not
  echoed back.
- Omitting `ALPACA_PAPER` means "no environment opinion" and defers to
  `settings.yaml`.
- A **known `PK`/`AK` key-prefix mismatch** refuses startup.
- Live mode requires an **interactive TTY** and the exact typed confirmation
  phrase. A noninteractive session — `cron`, `nohup`, `systemd`, CI, piped
  stdin — is refused before any client is constructed.

> Being **mechanically able to request live mode is not authorization** and is not
> evidence that the system is ready for real capital.

Full procedure and the complete resolution matrix: **FAQ §1**, with the
readiness boundary in **FAQ §1a**.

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

Review all three outputs before considering live trading.

> **Go-live criteria are defined in `docs/GO-LIVE.md`, not here.** That document
> records the minimum paper observation window, operational-reliability
> conditions, risk-limit compliance, performance thresholds, backtest/production
> equivalence, execution-safety finding disposition, test and repository
> requirements, and a dated operator sign-off block.
>
> It is marked **DRAFT — NOT APPROVED FOR LIVE TRADING** and its criteria have
> **not** been met. Running these three commands is an evaluation step, not an
> approval gate — `docs/GO-LIVE.md` §9 requires a green full suite and §5
> requires paper and backtest results reported **separately**, so a good backtest
> here satisfies neither. See also **FAQ §1a**.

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
| Startup aborts: model provenance refused | Legacy artifact, or the model's timeframe/symbol/feature count disagrees with the runtime | See §8a. Retrain explicitly: `python main.py --mode train-only`. Nothing was fetched or overwritten |
| Startup aborts: unsupported timeframe | `system.bar_timeframe` is not a supported value | Set it to `1Day` (or another `TF_MAP` value). Unsupported values raise rather than defaulting to daily |
| Streamlit shows stale data | Bot not running | Check PID file: `kill -0 $(cat regime_trader.pid)` |
| No new entries, market open, `STALE MARKET DATA` in the log | Market-data freshness refused the cycle (R2-A1) — refused from the **first** stale cycle, regardless of `max_bars_without_data` | Compare the newest bar date in the log against the latest completed NYSE session; verify the data feed |
| `EQUITY MARKET-DATA FEED DEGRADED` + `DATA_FEED_DOWN` alert | `max_bars_without_data` consecutive freshness failures reached — the feed has stopped advancing, not just one bad reading | Investigate the feed. Exposure was already blocked from failure #1; exits remain available |
| `EQUITY MARKET-DATA FEED RESTORED` + `DATA_FEED_RESTORED` alert | A fresh cycle returned; state cleared and normal processing resumed in that cycle | Informational — no action |
| No new entries, market open, no staleness in the log | `hmm.min_confidence` not met, or a risk check rejected the signal | Check status and the risk-rejection reason |
| No new BUYs, `quote_unavailable` in the log | The execution-quote gate could not obtain a quote — fetch error, provider failure, or no quote returned (R2-B2b) | Verify market-data connectivity. **Reductions, stop tightening, closing and liquidation all remain available** |
| No new BUYs, `quote_invalid` | The feed returned a structurally impossible quote — zero/negative/NaN price, crossed book, or missing/naive/future timestamp | The feed is internally inconsistent, not merely slow. Investigate the provider before resuming new exposure |
| No new BUYs, `quote_stale` | The quote was older than its asset-class bound (equity 15 s, crypto 300 s) | The feed works but is behind. Check connectivity and clock skew |
| No new BUYs, `spread_too_wide` | The market is wider than the configured bound (equity 100 bps, crypto per-symbol) | Usually a genuine market condition. For equities see the IEX caveat below before assuming a real dislocation |
| No new BUYs, `spread_threshold_missing` | No spread threshold applies — an unconfigured crypto pair, or a malformed policy | Should be unreachable: startup validates the policy. Add the missing `risk.crypto_max_spread_bps` entry and restart |
| `EXECUTION-QUOTE GATE` warning + `ORDER_REJECTED` alert | 3 consecutive BUY refusals for the same symbol *and* reason | New exposure was blocked from refusal #1; this is the persistence threshold. One successful BUY clears the state |
| Flicker mode active | Rapid regime changes detected | Wait — system auto-recovers when regime stabilizes |
| Duplicate PID file on startup | Previous crash; stale PID | Verify no process running, delete PID file, restart |
| `WARNING Order not submitted (shutdown closed mutation admission): <sym> <side> weight=<w>` (equity) or `WARNING Crypto order not submitted (shutdown closed mutation admission): <sym> <side> weight=<w>` (OD-C1) | Shutdown closed ordinary mutation admission after the flow was admitted and before its send (D-7). The order result reads `order not submitted (shutdown closed mutation admission)`; nothing was recorded or sent | Informational. Not a broker failure; no order exists for it |
| Order result `market retry refused (ordinary_mutation_closed); remainder <qty> not sent` (or `bounded BUY retry …`); record error `<label> refused (ordinary_mutation_closed): filled <f> of <q>; remainder <qty> not sent` (C-4) | Shutdown closed ordinary mutation admission before a retry was admitted. The original order's exposure evidence is kept exactly as reconciled | The remainder was not sent. The original order's fill (if any) stands; check it in the Alpaca dashboard. No claim is made about order terminality |

---

## 12. Key File Locations

| File | Purpose |
|------|---------|
| `regime_trader.pid` | Process ID of the running live session |
| `trading_halted.lock` | Hard stop; manual deletion required to resume |
| `state_snapshot.json` | Last known bot state (positions, equity, CB state) |
| `models/hmm_model.pkl` | Trained HMM model file |
| `config/settings.yaml` | All system configuration |
| `.env` | **Alpaca broker credentials** — keep mode `600`, gitignored |
| `config/credentials.yaml` | Optional alert credentials only (SMTP, webhooks) — *not* Alpaca keys |
| `logs/main.log` | System events, errors, daily summary |
| `logs/trades.log` | All trade executions |
| `logs/alerts.log` | All alert events |
| `logs/regime.log` | Regime detection changes |


---

## 13. Execution-Quote Gate (R2-B2b)

Every **BUY / new-exposure** decision must present one fresh, structurally valid quote whose
spread is inside the configured bound. **SELL / reduction decisions bypass the gate entirely.**

```
BUY:   one decision-time quote → structural validation → freshness validation
       → spread assessment → RiskDecision → execution may proceed
SELL:  no quote fetched, no gate, no network
```

The SELL bypass is a safety property, not a shortcut: **a bad feed or a wide market must never
trap the system in exposure it is trying to reduce.** It is sound only because the strategy is
long-only (`Direction` is `LONG` or `FLAT`), so a sell can never be opening a position. It matches
the R2-A3 backstop, which is likewise BUY-only.

Also outside the gate: trailing-stop tightening, which is local bookkeeping only and sends no broker
order. The executor routes `close_position`, `close_all_positions` and `execute_rebalance` are
**retired** — they refuse immediately (`LegacySubmissionRefused` / `LegacyLiquidationRefused`) and
never reach the broker — and no automatic circuit-breaker liquidation runs in this build. There is
currently **no supported in-app way to close a position**; do not improvise one through
`submit_order`. Close positions, if needed, in the Alpaca dashboard.

### Thresholds

| | Bound | What it means |
|---|---|---|
| Equity spread | **100 bps** | A **provisional IEX gross-dislocation backstop** — *not* an execution-cost limit |
| Crypto spread | **BTC/USD 15, ETH/USD 15, SOL/USD 25 bps** | Per-symbol execution-cost gates |
| Equity quote age | 15 s | Execution-recency bound |
| Crypto quote age | 300 s | Coarse feed-outage backstop |

**Why equity is only a backstop.** This account has no SIP entitlement, so the only real-time
equity book available is single-venue IEX. Measured 2026-09-08, IEX spread ran 1.4×–30.8× wider
than the consolidated book, *varying by symbol* (TSLA showed 75.6 bps on IEX against 2.5 bps
consolidated). No single bps number read on that book can express execution cost, so 100 bps is set
to catch a genuinely broken or dislocated quote and nothing finer. **A `spread_too_wide` refusal on
an equity therefore means "this IEX book looks dislocated", not "this trade is too expensive."**
Crypto has no such problem — Alpaca's single `us` feed *is* the book the order crosses — so crypto
thresholds are real cost gates.

An unconfigured crypto pair is **refused**, never given a default: an unknown pair may be far less
liquid than the measured three, and the only symptom of a wrong inherited bound is bad fills.

### Repeated refusals

Refusals are counted per **(symbol, reason)**, session-scoped and never persisted. At **3**
consecutive refusals a single `EXECUTION-QUOTE GATE` WARNING and one `ORDER_REJECTED` alert fire;
they do **not** repeat at 4, 5, 6. Reasons and symbols are independent — a wide SOL book will not
silence a stale BTC feed, and a stale quote is never counted together with a wide one.

**One successful BUY gate passage clears all quote/spread degradation state for that symbol** —
counters and the alert latch. A quote that is fresh *and* narrow means every quote fault for that
symbol has cleared, and an approved decision cannot report which individual reason recovered. A
SELL clears nothing, so routine reductions cannot hide a persistently unusable feed.

Every individual refusal is recorded durably via `log_rejection` (symbol, side, reason, proposed
weight, regime) even when no alert fires.

### What the gate does NOT guarantee

**B2 guarantees quote and spread quality at RiskDecision time only.** Execution-time protection is
R2-B3 — see §14 below.

---

## 14. Retry Behaviour (R2-B3)

An initial limit order that does not fill within `order_timeout_seconds` (30 s) is **reconciled
against the broker** before any retry, then retried at most **once**.

### What you will see in the log

| Log line | Meaning | Action |
|---|---|---|
| `Bounded BUY retry submitted: … limit=<ask>` | Normal. A fresh quote was validated and a bounded limit order went out at the validated ask | None |
| `bounded BUY retry refused (quote_unavailable)` | No execution-time quote could be obtained | Check market-data connectivity. **The initial order was already cancelled; no exposure was added** |
| `bounded BUY retry refused (quote_invalid)` | The retry quote was structurally impossible — zero/NaN price, crossed book, bad timestamp | Investigate the feed before resuming |
| `bounded BUY retry refused (quote_stale)` | The retry quote was past its age bound (equity 15 s, crypto 300 s) | Feed is behind; check connectivity and clock skew |
| `bounded BUY retry refused (spread_too_wide)` | The market was wider than the bound at retry time | Usually genuine. For equities remember the IEX caveat above |
| `bounded BUY retry refused (spread_threshold_missing)` | No threshold applied — unconfigured crypto pair, or policy unavailable | Should be unreachable; add the missing `risk.crypto_max_spread_bps` entry |
| `market retry refused: unpriced retries are SELL-only` | A BUY was routed to the unpriced path | **A code defect.** New exposure must never be unpriced — investigate |
| `[EXECUTION INCIDENT] …` + `SYSTEM_ERROR` alert | Broker position may not match intent — unconfirmed cancellation, impossible quantities, or an abandoned partial remainder | **Compare the broker position against intent now** |

### The rules

- **BUY retries are always priced.** There is no market fallback: a BUY retry either goes out as a
  limit order at a freshly validated ask, or it does not go out at all.
- **SELL retries stay unpriced.** A reduction crosses at market, because failing to exit is worse
  than accepting slippage. SELL fetches no quote and is subject to no spread gate — but its quantity
  is clamped to the current long position so it can never sell through zero into a short.
- **Retry price = the validated ask, exactly.** No rounding. Rounding to 2 decimals was measured to
  push 34 of 165 crypto asks *below* the ask, which would make the limit unable to fill.
- **A bounded retry is not a guaranteed fill.** It executes against the displayed size; a larger
  remainder may rest and then time out. There is no second retry.
- **At most one retry per trade**, so at most two broker submissions.
- **Correlation self-comparison is FIXED (R2-B5).** A candidate is excluded from its own
  cross-position correlation check before any bar is fetched, so holding a symbol no longer blocks
  adding to it. If a held-symbol BUY **still** rejects for correlation, that is now a real result:
  inspect the **distinct** holdings and the `correlation_reject_threshold` (0.85), not the
  self-comparison.
- **Correlation evidence is now correct (R2-B6).** Holdings are canonicalized at the correlation
  boundary, so a broker-reported `BTCUSD` position is recognised as the configured `BTC/USD` pair;
  and returns are computed on **common normalized-date grids**, sampling closes *before*
  differencing, so an equity Friday→Monday return is compared against the crypto Friday→Monday
  return rather than the Sunday→Monday one. A cross-asset correlation is a **session-to-session**
  statistic; weekend and holiday movement is carried inside the longer crypto return between equity
  session endpoints.
- **Correlation still fails open.** Fewer than 10 comparable returns, or no overlapping dates, skips
  that pair. That skip is logged at DEBUG with the comparable-return and common-date counts, so
  "no comparable history" is distinguishable from "low correlation" in the logs.
- **Position identity is now canonical throughout (R2-B7).** A held crypto position is tracked as
  `BTC/USD` (the tradable pair) with the broker's held-asset form `BTCUSD` retained alongside it. So
  crypto rebalance weights, trailing stops, step-8 membership and correlation all now see the
  position. The broker's positions endpoint is the one place the held-asset form is used, and the
  crypto SELL retry clamp translates back to it — which also removed an ~8.5-minute stall on that
  path.

**`UNMAPPED broker position` (WARNING).** The broker reports a position whose symbol is in neither
`broker.symbols` nor `broker.crypto_symbols`. The bot **retains** it, counts it toward the position
count, total exposure and gross leverage, and warns **once** — but will not manage or trade it, and
deliberately does not guess a tradable pair for it.

- Usual causes: a manual trade, a symbol removed from config while the holding remained, or a venue
  listing change.
- Action: decide whether to add the symbol to config (so the bot manages it) or close it manually.
  Nothing is urgent — the position is visible and counted, just unmanaged.

**`canonical symbol map unavailable` (CRITICAL, PositionTracker).** `broker.crypto_symbols` contains
an ambiguous set — two pairs that reduce to the same broker form, e.g. `BTC/USD` and `BTCUSD`
together. The tracker falls back to **broker-form keys**: every position stays visible and equities
are unaffected, but crypto rebalance weights, crypto trailing stops and correlation will mis-read
crypto holdings until the config is fixed.

- Action: correct `broker.crypto_symbols` to list each pair once, in slash-bearing form only, then
  restart. Do **not** treat crypto position state as trustworthy while this CRITICAL is present.
- The same message from **OrderExecutor** means crypto SELL retries will refuse (failing closed, so
  no oversell) until the config is fixed.

### Initial BUY quote-evidence invariant (R2-B4)

The production initial BUY limit is the **validated decision-time ask, verbatim** (`signal.ask`).
Production **SELL** still uses `entry_price × (1 - limit_order_offset_pct)`; the offset no longer
prices BUYs. (The bracket path that also used it is retired.)

If an approved BUY reaches the executor with unusable stored quote evidence, it is **refused with
zero submissions**. These are **internal invariant violations, not market conditions** — B2 proves
every one of these properties before approving a BUY, so seeing one means the evidence was lost,
overwritten, bypassed, or a decision was constructed by hand.

| Log line | Meaning | Action |
|---|---|---|
| `[QUOTE EVIDENCE] quote_evidence_missing` | `bid`/`ask` absent, `None`, or still the untouched `0.0/0.0` default — this BUY never passed the B2 gate | **Investigate a bypass.** Nothing was sent. Do not restart expecting it to clear |
| `[QUOTE EVIDENCE] quote_evidence_invalid` | A stored price is non-numeric, NaN, ±inf, or `<= 0` | **Investigate.** Something overwrote validated evidence |
| `[QUOTE EVIDENCE] quote_evidence_crossed` | Stored `bid > ask`; B2 refuses crossed books, so this cannot have come from a real gate passage | **Investigate** |

All three log **CRITICAL** and raise a `SYSTEM_ERROR` alert immediately. They are deliberately **not**
counted by the R2-B2b consecutive `order_rejected` counter — that counter is for decision-time market
refusals and is gated on three occurrences, which would delay this alert and make one count mean two
different things.

**These are never expected in normal operation.** A wide spread, a stale quote or a dead feed produce
B2 *decision-time* refusals (`spread_too_wide`, `quote_stale`, `quote_unavailable`) — not these. If
you see a `[QUOTE EVIDENCE]` line, treat it as a code or deployment fault, not a market event.

**The initial BUY never re-fetches a quote.** Measured latency from the B2 fetch to submission is
~1.2 s (dominated by the correlation step), so the stored quote can be marginally past its 15 s
equity bound at submission. This is safe by design: a limit order caps price, so the failure mode is
a **non-fill**, after which the retry obtains fresh evidence. Do not "fix" a non-fill by loosening
quote-age bounds.

**Equity limits use the IEX ask, not NBBO.** It is a conservative *ceiling* (`NBBO ask <= IEX ask`),
but a possibly loose one — IEX inflation ran 1.4×–30.8× by symbol. Do not expect the realised fill
price to equal the limit.

### Crypto minimum order size (R2-B3c)

Alpaca enforces a per-pair minimum quantity, and **crypto BUYs are now checked against it before
submission**. The minimum is read from broker metadata at startup and cached, not hardcoded.

| Log line | Meaning | Action |
|---|---|---|
| `order not submitted (quantity_below_minimum)` | A crypto BUY quantity — usually a retry remainder after a >99% fill — is below the venue minimum | Normal. Nothing was sent; the quantity is deliberately **not** rounded up |
| `bounded BUY retry refused (quantity_below_minimum)` | Same, on the retry path | Normal |
| `… (quantity_rules_unavailable)` | Venue minimum could not be resolved for that pair | Transient. Equities and SELLs are unaffected; a later cycle may resolve. Check market-data/API reachability if it persists |
| `… (quantity_rules_invalid)` | The broker returned metadata that cannot be a minimum | **Investigate** before resuming crypto BUYs |
| `startup: venue quantity rules unavailable for <pair>` | Best-effort prefetch failed | The bot starts anyway. Crypto BUYs for that pair refuse until resolved |
| `[CRYPTO DUST] … below the venue minimum … Attempting anyway` | A crypto **SELL** remainder is sub-minimum | It is attempted, because refusing would guarantee a residual. If the broker rejects it, a small residual remains — **liquidate it deliberately**; the bot does not auto-liquidate |

**Metadata unavailability never disables risk-reducing operation.** It fails closed for crypto BUY
only — startup still completes, equities are untouched, and SELL reductions remain available.

**Equities are unaffected**: Alpaca reports no authoritative minimum for them, so none is applied.

**`min_trade_increment` is not enforced** — it is 1e-09 for every configured pair and a float-based
check would refuse the exact broker minimum. Do not read a `quantity_below_minimum` refusal as an
increment problem.
