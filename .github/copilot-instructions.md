# Regime-Trader — GitHub Copilot Instructions

Regime-Trader is safety-critical trading infrastructure.

These instructions apply to all Copilot interactions in this repository.

## Default operating posture

Prefer analysis, review, testing, and narrowly scoped implementation.

Do not make broad or opportunistic changes.

Do not treat a green test suite as sufficient proof of safety.

Do not assume task-description claims are true when repository evidence can verify them.

## Authority order

When evidence conflicts, use:

1. Current Git state
2. Production code
3. Tests
4. docs/ARCHITECTURE.md
5. docs/RUNBOOK.md
6. docs/AUDIT-2026-09-08.md
7. docs/GO-LIVE.md
8. Config
9. Git history
10. Runtime evidence
11. Task description

## Git safety

Before changing anything:

- inspect branch
- inspect HEAD
- inspect origin/main
- inspect ahead/behind
- inspect staged changes
- inspect unstaged changes
- inspect untracked files
- identify the exact authorized scope

Do not stage, commit, push, amend, rebase, squash, reset, restore, stash, cherry-pick, or force-push unless the task explicitly authorizes that action.

Never use:

- `git add .`
- `git add -A`
- `git add -u`
- `git commit -a`
- `git reset --hard`
- force push
- force-with-lease

When staging is explicitly authorized, use exact pathspecs only.

Never silently clean, revert, or hide unrelated work.

## Broker safety

Do not call Alpaca or another live/paper broker unless the task explicitly authorizes broker interaction.

Do not create or modify a production mutation journal unless explicitly authorized.

Do not enable live trading.

Preserve:

`GO-LIVE: DRAFT — NOT APPROVED FOR LIVE TRADING`

unless a separate explicit reviewed decision changes it.

## Core safety invariants

Treat these as first-class invariants unless production evidence proves they were intentionally changed:

- Deterministic `client_order_id` provides correlation, not broker idempotency.
- Never blind-resend a broker mutation after an ambiguous outcome.
- `MutationAuthority` is fail-closed and one-way in-process: `ALLOWED -> REVOKED`.
- Unknown authority states fail closed.
- Protected mutation sequences must preserve mutation-spanning serialization.
- Durable `PREPARED` state must precede broker mutation where required.
- Unresolved submission or cancellation debt must block unsafe future mutation.
- Fresh journal replay is final startup mutation authority after reconciliation.
- Cancellation `ACKNOWLEDGED` does not prove the target broker order is terminal.
- Cancellation `REJECTED` does not prove the target broker order is terminal.
- `ABSENT` broker lookup does not, by itself, prove a target can never fill.
- Cancellation reconciliation uses the authoritative broker order UUID.
- Reconciliation must not issue a second DELETE unless explicitly redesigned and reviewed.
- Account and mode provenance must be checked before broker reconciliation reads.
- Journal writer current-state integrity must prevent forged predecessor transitions.
- Unknown or unsupported states/outcomes fail closed.
- If target terminality remains unproven in-process, future protected submission must remain blocked.

## Scope discipline

When a task gives an authorized file list:

- edit only those files;
- do not add a new file unless explicitly allowed;
- do not widen scope without stopping and reporting why;
- do not refactor unrelated code;
- do not clean up unrelated prose;
- do not rename unrelated symbols;
- do not change adjacent behavior “while you are there.”

If required work falls outside scope:

STOP and report the dependency.

## Production vs tests

Do not change production semantics merely to satisfy a failing test.

Tests should reflect the intended architecture.

If a test exposes a production defect, report the defect unless production implementation is explicitly authorized.

If production code is frozen, treat it as read-only.

## Test quality

Prefer behavioral safety tests over structural-only checks when practical.

Watch for:

- vacuous assertions
- permissive mocks
- fake signatures that differ from production
- exception assertions satisfied by the wrong failure
- parameterization that hides important state differences
- missing or silently deleted test nodes
- weak subset assertions where exact equality is required
- green tests caused by unreachable code

When changing tests, reconcile node additions/removals.

## Mutation testing

Run destructive mutation experiments only in isolated scratch copies.

Do not mutate the real repository for sensitivity testing.

For each mutant:

- verify the mutation is effective;
- run the relevant test;
- identify the exact killing node;
- do not count environment or collection failures as kills;
- restore the scratch file;
- verify restoration by hash.

Report unsafe survivors prominently.

## Broker mutation surfaces

When touching code that can mutate broker state, identify the affected surface and its protection.

Relevant protection may include:

- `MutationAuthority`
- mutation lease
- durable journal
- permit / boundary
- same-process reconciliation
- restart reconciliation

Do not assume all broker mutations have identical safety policy.

Exposure-increasing, exposure-reducing, mixed, and shutdown-only mutations may require different treatment.

## Startup and restart

For startup/reconciliation work, preserve this model unless intentionally redesigned:

bootstrap
→ replay
→ gate
→ reconciliation if required
→ release old runtime
→ fresh bootstrap/replay
→ fresh gate decides mutation authority

A reconciler result itself must not directly grant authority.

## Crash safety

When changing mutation or journal behavior, consider crash windows around:

- before durable intent
- after durable intent
- before broker mutation
- after broker mutation
- before durable outcome
- after durable outcome
- before reconciliation append
- after reconciliation append
- before fresh replay
- torn journal writes
- corrupted journal tails

No crash window should create an unsafe `SAFE` result.

## Known carry-forward debt

Do not opportunistically fix unrelated debt unless explicitly requested.

Known categories include:

- F12 allocation divergence
- F13 `close_position` crypto canonical-symbol defect
- F14 broker minimum-order / rejection boundary
- F17 remaining closure work
- D8 shutdown cancellation durability
- PAPER ABSENT
- cross-thread pre-read residual
- future `CancelDisposition` interception seam
- broker terminal-status semantic verification
- mutation-surface certification
- PAPER recovery certification

## Final reporting

After meaningful work, report:

- exact scope
- files changed
- tests run
- results
- safety implications
- staged/unstaged/untracked state
- whether anything unexpected occurred
- whether the next gate is review, commit, push, or further correction

Never claim a commit or push occurred unless it actually did.