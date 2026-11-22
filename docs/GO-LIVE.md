# Regime-Trader Go-Live Criteria

Status: DRAFT — NOT APPROVED FOR LIVE TRADING

This document defines the minimum evidence required before a future
decision about live trading may even be considered.

Meeting these criteria does NOT automatically authorize live trading.

Live trading requires a separate, dated operator decision.

---

## 1. Governing Principle

Paper success is necessary but not sufficient for live deployment.

No live deployment may occur because:

- the bot has been stable for a few days
- a backtest is profitable
- the latest trades performed well
- the test suite is green
- an AI assistant recommends it

Every section of this document must be reviewed explicitly.

---

## 2. Required Paper-Trading Observation Period

PROVISIONAL CRITERIA — operator approval required.

The bot must complete at least:

- 60 consecutive calendar days of paper operation
- at least 40 U.S. equity trading sessions
- at least 100 completed logical trade/order lifecycles

The observation window begins only after the most recent MATERIAL
execution, risk, sizing, strategy-allocation, or portfolio-state change.

A material change resets the observation window unless explicitly
documented otherwise.

Documentation-only changes do not reset the window.

---

## 3. Operational Reliability

During the qualifying paper period:

- no duplicate logical orders
- no unintended short positions
- no quantity overshoots
- no unresolved late-fill races
- no order retry beyond the documented retry cap
- no BUY market fallback
- no unexplained broker/account-state divergence
- no silent position loss from internal state
- no credentials or secrets exposed in logs
- no unexplained process hangs affecting trading decisions

Every material execution incident must have:

- timestamp
- symbol
- operation
- root cause
- impact
- resolution
- regression test where applicable

Any unresolved safety-critical execution incident blocks go-live review.

---

## 4. Risk-Limit Compliance

Current configured risk boundaries must be verified against the live
repository before sign-off.

At minimum, the qualifying paper period must not breach the approved:

- daily drawdown halt
- weekly drawdown halt
- maximum drawdown from peak
- leverage limits
- position/concentration limits
- correlation limits

Based on the currently reported configuration:

- daily drawdown halt: 2.5%
- weekly drawdown halt: 6%
- maximum drawdown from peak: 8%

These values MUST be re-read from the current repository before any
future sign-off.

A risk-limit breach requires explicit review and normally resets the
qualifying observation period.

---

## 5. Performance Evidence

PROVISIONAL THRESHOLDS — these must be deliberately approved before
becoming policy.

The qualifying paper period should demonstrate:

- positive total return after estimated trading costs
- positive realized trade expectancy
- profit factor >= 1.10
- maximum observed drawdown <= the configured maximum drawdown limit
- no single symbol or isolated period accounting for an unreasonable
  share of total profitability

Performance must be reviewed:

- overall
- by regime
- equities vs crypto
- by symbol where sample size permits

Backtest performance and paper performance must be reported separately.

A profitable backtest does not substitute for qualifying paper results.

---

## 6. Backtest / Production Equivalence

Before go-live review:

- regime allocations used by the backtester must match production
  portfolio behavior
- leverage assumptions must match production
- sizing rules must match production
- transaction-cost assumptions must be documented
- slippage assumptions must be documented
- execution assumptions must be documented
- any intentional live/backtest divergence must be listed explicitly

Known allocation divergence F12 must be resolved before this section can
pass.

---

## 7. Execution-Safety Findings

The following categories must have explicit disposition before go-live:

- venue minimum quantity
- venue minimum notional
- retry exception classification
- timeout reconciliation
- partial fills
- late fills
- broker-state reconciliation
- crypto position identity
- order/update symbol identity
- stale quote protection
- spread protection
- dry-run mutation boundaries

Open findings may be classified as:

BLOCKING
ACCEPTED WITH RATIONALE
NOT APPLICABLE

No safety-critical finding may remain merely "TODO".

---

## 8. Known Findings Required for Resolution

This section must be updated from the current repository/audit state
before sign-off.

Current known findings, by their identifiers in `docs/AUDIT-2026-09-08.md`:

- F14 (Medium) — crypto minimum cost-basis / notional enforcement
- ~~F15 — `_with_retry` permanent-4xx classification~~ — **RESOLVED** `ea1a2a7`
- F17 (Medium, provisional) — broker mutation retries lack idempotency protection
- F12 (Medium) — backtest / live allocation equivalence
- F13 (Medium, latent) — `close_position` crypto symbol form. The executor route was retired in
  `df2721c` (it now refuses immediately), so the defect is unreachable but **not repaired**; F13
  remains OPEN, and no supported executor per-position close exists
- ~~F16 — `get_order_history` returns open orders, not history~~ — **RESOLVED** `3387b38`
  (historical query semantics only; the deferred startup sweep below and F17's reconciliation
  dependency are unaffected)
- Unnumbered, deferred — `_on_trade_update` crypto order-symbol verification
- Unnumbered, deferred — startup sweep for resting GTC crypto orders

Severities above are recorded from the audit, not set here. Which of these must
be resolved rather than accepted is an operator decision and is not settled by
this document. Additional findings discovered later must be added rather than
omitted.

---

## 9. Automated Test Requirements

Immediately before any go-live review:

- all targeted safety suites pass
- full test suite passes
- zero unexpected failures
- zero unexplained deselections/skips
- deterministic offline tests remain network-independent
- proven network-isolation guard passes where applicable
- no paper/live mutation occurs during verification

The exact expected test count must be read from the current repository
at review time rather than permanently hardcoded here.

A failing suite blocks approval.

---

## 10. Repository Integrity

Before review:

- production branch identified
- HEAD recorded
- origin/main recorded
- ahead/behind recorded
- working tree reviewed
- unrelated changes excluded
- reviewed commit range identified
- architecture/runbook/config consistent with production behavior

The exact approved commit SHA becomes the candidate release checkpoint.

---

## 11. Broker / Account Verification

READ ONLY before sign-off.

Confirm:

- intended Alpaca environment
- account status
- trading permissions
- supported assets
- position state
- open-order state
- buying-power assumptions
- crypto permissions
- fractional-order behavior

Never include credentials or secret values in this document.

---

## 12. Monitoring / Kill Controls

Before any future live decision, verify the operator can:

- stop new order creation
- cancel outstanding orders safely
- observe current positions
- observe broker/account state
- identify system errors
- identify rejected orders
- identify stale market data
- identify broker connectivity failure

Document the emergency shutdown procedure in the RUNBOOK.

Current state (2026-10-22), recorded so this checklist is not read as already satisfied: the
application has **no** supported in-app way to cancel outstanding orders in bulk or to close
positions. The executor's bulk-cancellation, per-position close and liquidation routes are retired
and refuse; positions are not closed automatically; and liquidation/recovery are not wired into
production. The build contains the D8 shutdown cancellation pass (RUNBOOK §3a): on a D8-capable
runtime it may make at most one protected, journaled DELETE request per order the process itself
acknowledged; otherwise shutdown cancels nothing. Working orders may remain and fill after any
shutdown. This is implementation evidence only: D8 remains OPEN, and it carries no operational
approval and does not satisfy this checklist item.

---

## 13. Deferred / Accepted Risk

Every accepted limitation must include:

- description
- risk
- reason for acceptance
- mitigation
- owner
- review date

"Known issue" without an explicit disposition is not sufficient.

---

## 14. Final Review Checklist

All must be checked manually:

- [ ] Required paper period completed
- [ ] Required trade/event sample completed
- [ ] Performance criteria met
- [ ] Drawdown criteria met
- [ ] No unresolved execution-safety blocker
- [ ] F12 resolved
- [ ] F14 resolved
- [ ] retry classification reviewed
- [ ] backtest/live behavior reconciled
- [ ] full suite green
- [ ] network-isolation verification passes
- [ ] architecture documentation current
- [ ] RUNBOOK current
- [ ] emergency shutdown procedure verified
- [ ] candidate commit SHA recorded
- [ ] operator reviewed all accepted risks

---

## 15. Operator Sign-Off

Meeting the checklist does NOT automatically enable live trading.

A separate explicit operator authorization is required.

Date:

YYYY-MM-DD

Candidate commit:

<full SHA>

Paper observation window:

YYYY-MM-DD → YYYY-MM-DD

Paper sessions:

<count>

Completed logical trades:

<count>

Paper return:

<value>

Maximum drawdown:

<value>

Open accepted risks:

<list or NONE>

Blocking findings:

NONE

Decision:

[ ] NOT APPROVED
[ ] APPROVED FOR A SEPARATE CONTROLLED LIVE-DEPLOYMENT PLAN

Operator:

Trey Tona

Signature / explicit approval record:

________________________________

Notes:

________________________________
