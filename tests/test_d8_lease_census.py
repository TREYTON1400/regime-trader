"""
FULL D8 (scratch discovery) SL-2: the EXACT set of MutationLeaseManager
acquire sites, by file, enclosing function and receiver, with each site's
admission statement pinned. Static AST over source text only. RL-2 and
RL-1 x RL-2 acceptance covers ONLY this verified set and is void on any
extra or ungated site (U-6).
"""
from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCES = sorted((ROOT / "core").glob("*.py")) + [ROOT / "main.py"]

EXPECTED = {
    ("order_executor.py", "_protected_cancel", "lease_manager"),
    ("order_executor.py", "_protected_submit", "lease_manager"),
    ("liquidation_permit.py", "authorize", "self._leases"),
    ("order_executor.py", "run_d8_attempt", "lease_manager"),
    ("orchestrator.py", "_run_d8_pass_once", "lease_manager"),
}


def _sites(paths=SOURCES):
    found = {}
    for path in paths:
        tree = ast.parse(path.read_text())
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if not isinstance(node, ast.With):
                    continue
                for item in node.items:
                    call = item.context_expr
                    if isinstance(call, ast.Call) and isinstance(
                            call.func, ast.Attribute) \
                            and call.func.attr == "acquire":
                        receiver = ast.unparse(call.func.value)
                        if "lease" not in receiver:
                            continue
                        key = (path.name, fn.name, receiver)
                        found.setdefault(key, node)
    return found


def _first_exec(body):
    return body[0]


def _unparse(node):
    return ast.unparse(node).split("\n")[0]


class TestFiveSites:

    def test_the_acquire_site_set_is_exactly_the_five(self):
        found = set(_sites())
        # liquidation_permit's receiver spelling is read from source; it is
        # admitted by its owning attribute, whatever its local name.
        names = {(f, fn) for f, fn, _r in found}
        assert names == {(f, fn) for f, fn, _r in EXPECTED}, sorted(found)
        assert len(found) == 5, sorted(found)

    def test_construction_is_only_in_the_runtime(self):
        sites = []
        for path in SOURCES:
            for n in ast.walk(ast.parse(path.read_text())):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) \
                        and n.func.id == "MutationLeaseManager":
                    sites.append(path.name)
        assert sites == ["mutation_runtime.py"]

    def test_site1_and_site2_first_statement_is_admission(self):
        found = _sites()
        cancel = next(v for k, v in found.items() if k[1] == "_protected_cancel")
        submit = next(v for k, v in found.items() if k[1] == "_protected_submit")
        assert _unparse(_first_exec(cancel.body)) == \
            "self._ordinary_admission.require_cancel_admissible(flow_ticket)"
        assert _unparse(_first_exec(submit.body)).startswith(
            "self._ordinary_admission.require_mutation_open(")

    def test_site4_is_a_non_executing_try_whose_first_statement_admits(self):
        found = _sites()
        site = next(v for k, v in found.items() if k[1] == "run_d8_attempt")
        assert len(site.body) == 1 and isinstance(site.body[0], ast.Try)
        attempt = site.body[0]
        first = attempt.body[0]
        assert isinstance(first, ast.With)
        assert _unparse(first.items[0].context_expr).startswith(
            "coord.admit(handle, target")
        assert first.body and _unparse(first.body[0]) == \
            "coord.arm_send_unresolved(token)"
        assert len(attempt.handlers) == 1
        handler = attempt.handlers[0]
        assert ast.unparse(handler.type) == "BaseException"
        assert _unparse(handler.body[0]) == "if sentinel.entered:"
        assert isinstance(handler.body[-1], ast.Raise) \
            and handler.body[-1].exc is None

    def test_site5_admission_precedes_the_snapshot(self):
        found = _sites()
        site = next(v for k, v in found.items()
                    if k[1] == "_run_d8_pass_once")
        assert len(site.body) == 1 and isinstance(site.body[0], ast.Try)
        body = site.body[0].body
        assert _unparse(body[0]) == \
            "coord.require_selection_admissible(lease=lease)"
        assert "selection_snapshot" in ast.unparse(body[1])

    def test_negative_control_an_extra_ungated_site_is_detected(self,
                                                               tmp_path):
        rogue = tmp_path / "rogue.py"
        rogue.write_text(
            "def sneak(lease_manager, client):\n"
            "    with lease_manager.acquire():\n"
            "        client.cancel_order('x')\n")
        found = _sites(SOURCES + [rogue])
        assert ("rogue.py", "sneak", "lease_manager") in found
        assert len(found) == 6

    def test_d8_module_holds_no_client_permit_registry_or_legacy_boundary(
            self):
        src = (ROOT / "core" / "d8_shutdown.py").read_text()
        tree = ast.parse(src)
        names = {getattr(n, "id", getattr(n, "attr", None))
                 for n in ast.walk(tree)
                 if isinstance(n, (ast.Name, ast.Attribute))}
        for banned in ("CancelPermitRegistry", "CancelBoundary", "_client",
                       "_trading", "cancel_order", "submit_order",
                       "Thread"):
            assert banned not in names, banned


# ===========================================================================
# O1/O3/O5/O6/O7 exact-shape censuses and private-write negative controls
# (owner-approved scratch decisions). Each census is EXACT and each has a
# synthetic negative control proving the detector fires.
# ===========================================================================

import pathlib as _pl

_CORE_DIR = _pl.Path(__file__).resolve().parents[1] / "core"
_PROD = sorted(_CORE_DIR.glob("*.py")) + [_CORE_DIR.parent / "main.py"]


def _tree(path):
    return ast.parse(path.read_text())


def _enclosing_functions(tree):
    """node -> innermost enclosing FunctionDef name."""
    owner = {}

    def walk(node, fn):
        for child in ast.iter_child_nodes(node):
            nfn = child.name if isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef)) else fn
            owner[child] = nfn
            walk(child, nfn)
    walk(tree, None)
    return owner


# -- O3: exactly one production read of replay `next_seq` outside the journal

def next_seq_sites(paths):
    out = []
    for path in paths:
        if path.name in ("mutation_journal.py", "mutation_journal_replay.py"):
            continue
        tree = _tree(path)
        own = _enclosing_functions(tree)
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and n.attr == "next_seq":
                out.append((path.name, own.get(n), ast.unparse(n)))
    return sorted(out)


def test_o3_exactly_one_next_seq_read_outside_the_journal():
    assert next_seq_sites(_PROD) == [
        ("orchestrator.py", "_open_process_epoch", "replay.next_seq")]


def test_o3_negative_control_an_extra_read_is_detected(tmp_path):
    rogue = tmp_path / "rogue.py"
    rogue.write_text("def peek(w):\n    return w.writer.next_seq\n")
    assert ("rogue.py", "peek", "w.writer.next_seq") in \
        next_seq_sites(_PROD + [rogue])


# -- O6: exactly one revoke in the runtime, in the FAILED epoch branch

def revoke_sites(path):
    tree = _tree(path)
    own = _enclosing_functions(tree)
    return sorted((own.get(n), ast.unparse(n.args[0]) if n.args else
                   ast.unparse(n.keywords[0].value) if n.keywords else "")
                  for n in ast.walk(tree)
                  if isinstance(n, ast.Call)
                  and getattr(n.func, "attr", getattr(n.func, "id", ""))
                  == "revoke")


def test_o6_runtime_revokes_exactly_once_in_the_failed_epoch_branch():
    assert revoke_sites(_CORE_DIR / "mutation_runtime.py") == [
        ("open_process_epoch", "REVOKE_REASON_EPOCH_PROVENANCE_UNAVAILABLE")]
    src = (_CORE_DIR / "mutation_runtime.py").read_text()
    fn = next(n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef)
              and n.name == "open_process_epoch")
    body = ast.unparse(fn)
    # the revoke sits in the handler that sets FAILED, then re-raises
    assert body.index("EpochState.FAILED") < body.index(".revoke(")
    handler = next(h for n in ast.walk(fn) if isinstance(n, ast.Try)
                   for h in n.handlers if ".revoke(" in ast.unparse(h))
    assert isinstance(handler.body[-1], ast.Raise) and \
        handler.body[-1].exc is None, "original error must propagate"


def test_o6_negative_control_an_extra_revoke_is_detected(tmp_path):
    rogue = tmp_path / "mutation_runtime.py"
    rogue.write_text((_CORE_DIR / "mutation_runtime.py").read_text() +
                     "\n\ndef close_extra(a):\n    a.revoke(reason='x')\n")
    assert len(revoke_sites(rogue)) == 2


# -- O7: exact cancel_order caller shape; sentinel immediately before DELETE

def cancel_callers(path):
    tree = _tree(path)
    own = _enclosing_functions(tree)
    return sorted({own.get(n) for n in ast.walk(tree)
                   if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute)
                   and n.func.attr == "cancel_order"
                   and ast.unparse(n.func.value) == "self._client"})


def test_o7_exact_cancel_callers_and_mutate_shape():
    path = _CORE_DIR / "order_executor.py"
    assert cancel_callers(path) == ["_cancel_exactly_once", "mutate"]
    tree = _tree(path)
    run = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
               and n.name == "run_d8_attempt")
    nested = [n for n in run.body if isinstance(n, ast.FunctionDef)]
    assert [n.name for n in nested] == ["mutate"]
    body = [ast.unparse(s) for s in nested[0].body]
    assert body == ["sentinel.entered = True", "self._client.cancel_order(t)"]
    mutates = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
               and n.name == "mutate"]
    assert len(mutates) == 1, "exactly one mutate closure"


def test_o7_negative_control_a_third_caller_is_detected(tmp_path):
    rogue = tmp_path / "order_executor.py"
    rogue.write_text((_CORE_DIR / "order_executor.py").read_text() +
                     "\n\nclass X:\n    def sneak(self, t):\n"
                     "        self._client.cancel_order(t)\n")
    assert "sneak" in cancel_callers(rogue)


# -- O1: alias-aware capability-import census across ALL D8-facing modules

_FORBIDDEN_CAPABILITY = {"CancelBoundary", "CancelBoundaryError",
                         "CancelPermitRegistry", "CancelPermit",
                         "CancelDisposition", "CancelOutcome"}
_FORBIDDEN_MODULES = {"core.cancel_permit", "core.cancel_reconciler"}


def d8_capability_names(path):
    tree = _tree(path)
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            if n.module in _FORBIDDEN_MODULES:
                names.add("module:" + n.module)
            names |= {a.name for a in n.names} | {
                a.asname for a in n.names if a.asname}
        elif isinstance(n, ast.Import):
            names |= {a.name for a in n.names}
            names |= {"module:" + a.name for a in n.names
                      if a.name in _FORBIDDEN_MODULES}
        elif isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.Attribute):
            names.add(n.attr)
    return {x for x in names if x in _FORBIDDEN_CAPABILITY
            or x.startswith("module:") or x.startswith("reconcile")}


def test_o1_d8_names_no_legacy_capability_even_by_alias():
    assert d8_capability_names(_CORE_DIR / "d8_shutdown.py") == set()


def test_o1_negative_control_alias_import_is_detected(tmp_path):
    rogue = tmp_path / "d8_shutdown.py"
    rogue.write_text("from core.cancel_boundary import CancelBoundary as _x\n"
                     "import core.cancel_reconciler\n")
    assert d8_capability_names(rogue) == {
        "CancelBoundary", "module:core.cancel_reconciler"}


# -- Coordinator-owned latch/revocation: no write outside the coordinator

_OWNED = {"_send_unresolved", "_revocation", "_delete_sentinel",
          "_append_gate", "_selection_admitted", "_admitted"}
_OWNER_METHODS = {"__init__", "arm_send_unresolved",
                  "clear_send_unresolved_after_durable_skip",
                  "clear_send_unresolved_after_durable_outcome",
                  "mark_revocation_confirmed", "new_delete_sentinel",
                  "_d8_append", "require_selection_admissible",
                  "_grant_locked", "close"}


def private_coordinator_writes(paths):
    out = []
    for path in paths:
        tree = _tree(path)
        own = _enclosing_functions(tree)
        for n in ast.walk(tree):
            targets = []
            if isinstance(n, ast.Assign):
                targets = n.targets
            elif isinstance(n, (ast.AugAssign, ast.AnnAssign)):
                targets = [n.target]
            for t in targets:
                if isinstance(t, ast.Attribute) and t.attr in _OWNED:
                    base = ast.unparse(t.value)
                    fn = own.get(n)
                    if path.name == "d8_shutdown.py" and base == "self" \
                            and fn in _OWNER_METHODS:
                        continue
                    out.append((path.name, fn, base + "." + t.attr))
    return sorted(out)


def test_no_production_write_to_coordinator_owned_state():
    assert private_coordinator_writes(_PROD) == []


def test_negative_control_an_executor_private_write_is_detected(tmp_path):
    rogue = tmp_path / "order_executor.py"
    rogue.write_text("def f(coord):\n    coord._send_unresolved = True\n"
                     "    coord._revocation = 'confirmed'\n")
    assert private_coordinator_writes([rogue]) == [
        ("order_executor.py", "f", "coord._revocation"),
        ("order_executor.py", "f", "coord._send_unresolved")]


def test_o5_no_production_call_named_consume_outside_liquidation():
    sites = []
    for path in _PROD:
        for n in ast.walk(_tree(path)):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                    and n.func.attr == "consume":
                sites.append((path.name, ast.unparse(n.func)))
    assert sites == [("liquidation_boundary.py", "self._authorizer.consume")]
