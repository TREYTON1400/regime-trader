"""
f17_tripwire.py

Shared structural vocabulary for the F17 mutation-safety tripwires.

WHY THIS EXISTS AT ALL. Six suites -- authority, lease, replay gate,
submission boundary, submission permit and journal session -- each pin part
of the same safety model, and until now each carried its own private copy of
the AST walk that enforces it. That was tolerable while every answer was the
same word ("nobody"). It stopped being tolerable the moment the model gained
a category: ONE named module is now allowed to compose these primitives, and
a literal filename repeated in six files is six places for it to drift. The
repository already states the principle, in `mutation_replay_gate`: there is
one list, and it lives where the thing is defined.

THE THREE CATEGORIES.

    A. PRIMITIVE MODULE       -- defines one isolated safety primitive.
                                 `mutation_authority`, `mutation_lease`,
                                 `submission_permit`, `submission_boundary`,
                                 `mutation_replay_gate`,
                                 `mutation_journal_session`.

    B. UNWIRED COMPOSITION ROOT -- exactly `core/mutation_runtime.py`. It may
                                 import and construct the primitives, and
                                 nothing else in production may. It is still
                                 unwired: zero production consumers, zero
                                 production construction sites.

    C. RUNTIME WIRING         -- `orchestrator`, `order_executor`,
                                 `alpaca_client`, `main`, `streamlit_app`.
                                 Still forbidden from touching any of it,
                                 and that is what a later, separately
                                 authorised unit changes.

WHAT MOVED, AND WHAT DID NOT. The proof did not get weaker; it moved up one
level. Before, dormancy was "no core module composes these primitives".
Now it is "exactly one reviewed core module composes them, and nothing calls
that module". Both statements have the same consequence -- no broker
mutation can be admitted by anything that runs -- but only the second one
admits the architecture that was reviewed.

WHY THE MATCHERS ARE WIDER THAN `ast.Name`. The stopped implementation unit
found that every tripwire in this layer matched bare names only, so

    import core.mutation_authority as _m
    _m.MutationAuthority(evidence=...)

would have satisfied all ten of them while doing precisely what they forbid.
A guard something can be routed around is worse than no guard, because it
reports green. So `construction_sites` and `referenced_names` match an
`ast.Attribute` by its final attribute name as well as an `ast.Name` by its
id, and `imports_module` inspects both `Import` and `ImportFrom`. The
matching is deliberately coarse: `anything.MutationAuthority(...)` is
flagged without asking what `anything` is, because a tripwire that has to
resolve aliases correctly is a tripwire with a bug in it.

WHY MODULE MATCHING IS EXACT, NOT SUBSTRING. The old walks asked
`"mutation_journal" in module`, which is also true of
`core.mutation_journal_session` -- two different primitives with two
different permissions. Matching whole dotted SEGMENTS keeps them apart.

THE PACKAGE FORM IS RESOLVED AGAINST THE FILESYSTEM, and it has to be.
`from core import mutation_authority as ma` names a MODULE, but the AST
records only `core` as `node.module`; an independent review found that this
form was invisible to every import census here, so a module could take a
dependency the censuses never saw. `ast` alone cannot tell that apart from
`from core import SOME_CONSTANT`, because both are `ImportFrom("core")` with
one alias -- so the alias is promoted to a dotted module only when
`core/<alias>.py` actually exists. Guessing either way without looking would
be wrong: promoting always would classify every imported CONSTANT as a
module, and promoting never leaves the hole the review found.

NOT PRODUCTION CODE. Nothing here is imported by anything under `core/`.
"""
from __future__ import annotations

import ast
import pathlib

# ---------------------------------------------------------------------------
# The model's pinned vocabulary
# ---------------------------------------------------------------------------

#: The ONE reviewed unwired composition root. A LITERAL, deliberately: not a
#: pattern, not a prefix, not a suffix, and never discovered by scanning the
#: tree. `"any *_runtime.py"` or "any module that imports two primitives"
#: would re-admit exactly what the category exists to bound, and would do it
#: silently, because a new file would grant itself the exemption. Adding a
#: second composition root is a decision about the safety model and belongs
#: in a review -- which is what the meta-tests refuse to let happen quietly.
COMPOSITION_ROOT = "mutation_runtime.py"

#: The same module, as a repository-relative path.
COMPOSITION_ROOT_REL = "core/" + COMPOSITION_ROOT

#: The ONE reviewed first-run provisioning module, on the same terms as the
#: composition root above: a LITERAL, never discovered by scanning the tree.
#:
#: WHY IT NEEDS A NAME HERE AT ALL. It is a DELIBERATE consumer of both the
#: journal writer and the journal session -- it must name `JournalMode`,
#: `default_journal_path` and `account_fingerprint` to resolve a path and
#: check a binding, and `open_journal_session` to create one. Several
#: censuses in this layer pin the EXACT set of such consumers, and a fifth
#: arriving unnoticed is precisely what they exist to catch. Admitting it
#: CONDITIONALLY, from one constant, is what keeps those censuses honest
#: about the leaf shape both before and after this module was authored,
#: without any of them hard-coding the name.
#:
#: BEING NAMED HERE GRANTS NOTHING ELSE. It is not a composition root and it
#: gains no exemption from category C: it may not be imported by ordinary
#: startup, may not construct a mutation primitive, and may not reach a
#: broker mutation. Those are asserted in
#: `tests/test_mutation_journal_provisioning.py`, not here.
PROVISIONING_MODULE = "mutation_journal_provisioning.py"

#: The same module, as a repository-relative path.
PROVISIONING_MODULE_REL = "core/" + PROVISIONING_MODULE

#: The ONE reviewed startup-bootstrap helper, on the same terms as the two
#: modules above: a LITERAL, never discovered by scanning.
#:
#: WHY IT NEEDS A NAME HERE. It is the FIRST sanctioned consumer of the
#: composition root. `MutationRuntime` cannot obtain its own session -- that
#: is the whole point of the category-B contract -- so something must open an
#: existing journal and hand one over, and that something is necessarily a
#: module that imports and constructs `MutationRuntime`. Until now the
#: censuses said ZERO consumers; admitting exactly one, by name and only once
#: it exists, is the same deliberate widening `COMPOSITION_ROOT` itself was.
#:
#: WHAT IT DOES NOT BUY. Being named here admits the bootstrap helper as a
#: consumer of the runtime and of the journal session. It grants nothing
#: else: the helper may not be imported by ordinary startup, may not create a
#: journal, may not construct a mutation primitive directly, may not classify
#: replay, and may not reach a broker mutation. Those remain asserted in
#: `tests/test_mutation_bootstrap.py`, and the census of the helper's OWN
#: consumers stays at zero until a reviewed wiring slice changes it.
BOOTSTRAP_MODULE = "mutation_bootstrap.py"

#: The same module, as a repository-relative path.
BOOTSTRAP_MODULE_REL = "core/" + BOOTSTRAP_MODULE

#: The ONE production module permitted to CONSUME the bootstrap helper, and
#: therefore to own a `MutationRuntime` for a process's lifetime.
#:
#: WHY THE ORCHESTRATOR AND NOTHING ELSE. The runtime holds an exclusive
#: `flock` on the journal for as long as it lives, so its owner must outlive
#: every component that could produce a broker mutation and must be reachable
#: from shutdown. That is the startup/lifecycle object, not execution logic:
#: `OrderExecutor` is deliberately NOT permitted here, and admitting it later
#: would be a decision about where journal lifetime lives, not a detail.
#:
#: WHAT BEING NAMED HERE DOES NOT BUY. The orchestrator may call the helper,
#: hold the returned runtime, read its verdict enum and close it. It may not
#: open a journal, pass `allow_create`, name `JournalSession`, call
#: provisioning, construct a `MutationRuntime`, or construct any mutation
#: primitive -- every one of those remains asserted against it.
LIFECYCLE_OWNER = "orchestrator.py"

#: The same module, as a repository-relative path.
LIFECYCLE_OWNER_REL = "core/" + LIFECYCLE_OWNER

#: The ONE production module permitted to PERFORM a protected broker
#: mutation -- to hold a `SubmissionBoundary` and a `MutationLeaseManager`
#: and drive them around a broker send.
#:
#: WHY THE EXECUTOR AND NOTHING ELSE. The protected shape is only correct
#: where the fully-normalised broker request already exists: the record must
#: describe the request that is actually sent, and the one attempt must be
#: the one the executor was going to make anyway. A caller further up holds a
#: signal, not a request, and would have to rebuild one -- which is the
#: divergence the boundary's drift check exists to catch. A layer further
#: down is the broker client, which must stay unaware of journals entirely.
#:
#: WHAT BEING NAMED HERE DOES NOT BUY. The executor may hold both injected
#: capabilities, call `submit`, read the outcome, and revoke through
#: `lease_manager.authority`. It may not construct either capability, own a
#: `MutationRuntime`, open or create a journal, pass `allow_create`, reach a
#: writer, replay, provision, or stamp a `client_order_id` -- every one of
#: those remains asserted against it.
PROTECTED_SUBMIT_OWNER = "order_executor.py"

#: The same module, as a repository-relative path.
PROTECTED_SUBMIT_OWNER_REL = "core/" + PROTECTED_SUBMIT_OWNER


def code_only(src: str) -> str:
    """
    *src* with every docstring removed and every comment dropped.

    THE MODULES UNDER CENSUS DELIBERATELY NAME WHAT THEY MUST NOT DO. Prose
    that says "no `SubmissionPermitRegistry` is held here" is exactly the
    documentation a reviewer wants and exactly the string a substring ban
    trips over. Unparsing the AST keeps the executable meaning and discards
    both -- comments never survive a parse, and docstrings are removed here.
    """
    import ast as _ast

    tree = _ast.parse(src)
    for node in _ast.walk(tree):
        if isinstance(node, (_ast.Module, _ast.ClassDef, _ast.FunctionDef,
                             _ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (isinstance(first, _ast.Expr)
                    and isinstance(first.value, _ast.Constant)
                    and isinstance(first.value.value, str)):
                node.body.pop(0)
                if not node.body:
                    node.body.append(_ast.Pass())
    return _ast.unparse(_ast.fix_missing_locations(tree))


def assert_never_stamps_client_order_id(src: str, where: str = "") -> None:
    """
    Refuse any assignment of a `client_order_id` attribute in *src*.

    WHY THIS REPLACED THE SUBSTRING BAN (F17-6). Several censuses used to
    assert `"client_order_id=" not in src`, which worked only while NO
    production module had any reason to name the keyword. The protected
    submit owner now names it once -- passing the identity the BOUNDARY
    stamped to `MutationAuthority.revoke` as correlation evidence -- so the
    substring ban would have to be either deleted or worked around, and
    working around it would be a naming game rather than a safety property.

    What those bans were really protecting is that NO module outside
    `SubmissionBoundary` may decide what identity goes on the wire. That is
    an assignment, not a mention, so this checks assignments: passing the
    value to a diagnostic is allowed, writing it onto a request is not.
    """
    import ast as _ast

    for node in _ast.walk(_ast.parse(src)):
        targets = []
        if isinstance(node, _ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, (_ast.AugAssign, _ast.AnnAssign)):
            targets = [node.target]
        for target in targets:
            assert not (isinstance(target, _ast.Attribute)
                        and target.attr == "client_order_id"), (
                "%s must never stamp a client_order_id; SubmissionBoundary is "
                "the only component permitted to (line %d)"
                % (where or "this module", node.lineno))

#: Category C. Named individually so that editing any one of them fires a
#: tripwire, rather than relying on a rule about where files live.
RUNTIME_WIRING_MODULES = (
    "core/orchestrator.py",
    "core/order_executor.py",
    "core/alpaca_client.py",
    "main.py",
    "streamlit_app.py",
)

#: Entry points, checked separately from `core/` because they are not in it.
ENTRY_POINTS = ("main.py", "streamlit_app.py")

#: Every production surface that can PRODUCE a `JournalSession` or the writer
#: inside one. Matched as CALLS only, so the composition root keeps the one
#: thing it genuinely needs -- the ability to name `JournalSession` in an
#: annotation and in `type(session) is JournalSession`.
#:
#: WHY THIS EXISTS. `core.mutation_journal_session` is the one journal module
#: the composition root MUST be able to import, because it needs the type. An
#: independent review showed what that costs if left unbounded: a root that
#: receives a genuine session carrying an unresolved PREPARED intent can call
#: `JournalSession.created(session.writer)` -- a fabricated CREATED session
#: carries `replay=None`, the gate reads that as an empty journal, and
#: `SAFE_TO_MUTATE` comes back for a journal that owes reconciliation. One
#: line, only allowlisted imports, and an ALLOWED `MutationAuthority` at the
#: end of it. That is the exact invariant the container exists to make
#: structural, so the factories are closed by name.
#:
#: The list is the CENSUS of production, not the three forms the review
#: happened to demonstrate: `open_journal_session` and `resume_journal` are
#: the functions that return one, `created`/`resumed` the classmethods that
#: build one, `JournalSession` the NamedTuple constructor itself, and
#: `ResumedJournal`/`_adopt`/`create` the writer-level equivalents that a
#: session could then be wrapped around.
FORBIDDEN_SESSION_FACTORIES = (
    "JournalSession",
    "created",
    "resumed",
    "ResumedJournal",
    "_adopt",
    "open_journal_session",
    "resume_journal",
)

#: Attribute-call names that REBUILD or CLONE an object, forbidden on ANY
#: receiver inside the composition root.
#:
#: WHY A SECOND GROUP EXISTS AT ALL. `FORBIDDEN_SESSION_FACTORIES` above is
#: rooted in NAMES -- `JournalSession(...)`, `JournalSession.created(...)`,
#: `mjs.JournalSession._make(...)`. An independent re-review showed that the
#: sharpest forgery names none of them:
#:
#:     session._replace(origin=JournalOrigin.CREATED, replay=None)
#:
#: That is a method call on the object the container was legitimately
#: HANDED. `JournalSession` appears nowhere in the expression, so no
#: name-rooted or import-rooted guard can see it -- and it returns a session
#: whose `replay` is None, which the gate reads as an empty journal and
#: answers SAFE_TO_MUTATE for a journal that owes reconciliation.
#:
#: THE CENSUS THAT FOUND THESE WAS A RUNTIME ONE, NOT A SOURCE ONE, and that
#: is the actual lesson. `JournalSession` is a `typing.NamedTuple`, so a
#: large part of its callable surface is INHERITED and appears in no
#: production file. Two successive source-only censuses missed it. These
#: names come from `dir(JournalSession)` plus an executed check of which
#: ones actually yield a session -- every entry below was demonstrated to
#: flip a real unresolved journal to SAFE_TO_MUTATE.
#:
#: THE BAN IS SCOPED TO THIS ONE MODULE. Tuple cloning, `_asdict`, pickle
#: reduction and `copy` are ordinary Python used all over this repository;
#: nothing else is held to this list. A composition root that receives one
#: object and must use THAT object has no legitimate call for any of them.
FORBIDDEN_SESSION_MUTATOR_METHODS = (
    "_replace",
    "_make",
    "__new__",
    "__class__",
    "_asdict",
    "__getnewargs__",
    "__reduce__",
    "__reduce_ex__",
    "copy",
    "deepcopy",
    "replace",
    "loads",
    "dumps",
)

#: Modules whose whole purpose is to reproduce an object. Import-level, so a
#: `copy.replace(...)`-style API added by a future Python cannot arrive
#: unnoticed through a module this root never needed.
FORBIDDEN_RECONSTRUCTION_IMPORTS = ("copy", "pickle", "copyreg", "marshal")

#: The members of `JournalSession` that a runtime census identified as able
#: to produce or reproduce a session. Pinned so that a future Python or
#: `typing` release adding another one forces a review rather than silently
#: widening the surface -- `test_78` asserts each of these still exists on
#: the type AND is covered by one of the two policy groups above.
SESSION_RECONSTRUCTION_MEMBERS = (
    "__new__",
    "_make",
    "_replace",
    "_asdict",
    "__getnewargs__",
    "__reduce__",
    "__reduce_ex__",
    "__class__",
)

#: The ONLY class the composition root may define. A LITERAL, pinned set.
#:
#: WHY THE AXIS CHANGED. The subclass guard below enumerates dangerous BASE
#: expressions and resolves aliases to reach them. Three independent reviews
#: walked that enumeration forward -- direct base, import alias, module
#: alias, package alias, one-hop assignment, two-hop assignment -- and the
#: fourth found `(_B,) = (JournalSession,)`, a tuple-unpack binding the
#: resolver does not read. That is not a bug in the resolver; it is the
#: shape of the problem. Python offers unbounded ways to bind a name:
#: starred targets, `for` targets, walrus, comprehensions, `globals()`.
#: An enumeration has no last entry.
#:
#: The architecture supplies a frontier the enumeration lacks. The
#: composition root is an infrastructure container that assembles six
#: reviewed primitives; it needs exactly ONE class and no helper types, no
#: local value types, no private exceptions. So the question stops being
#: "is this base a JournalSession?" -- which requires dataflow -- and
#: becomes "is this class MutationRuntime?", which requires only a name.
#:
#: That single rule closes every subclass binding form at once, including
#: the ones nobody has thought of yet. `FORBIDDEN_BASE_TYPES` below is KEPT
#: as defence in depth: it states the semantic intent, and it would still
#: object if this allowlist were ever widened to admit a second class.
COMPOSITION_ROOT_ALLOWED_CLASSES = ("MutationRuntime",)

#: Types the composition root may never SUBCLASS.
#:
#: A DIFFERENT THREAT FROM EVERY GUARD ABOVE, and an independent re-review
#: found it after the factory census was complete. The factories answer
#: "what can build a JournalSession?"; this answers "what will the replay
#: gate ACCEPT as one?". `classify_replay_eligibility` checks provenance
#: with `isinstance`, so a subclass is admitted -- and
#:
#:     class F(JournalSession): pass
#:     classify_replay_eligibility(F(session.writer, CREATED, None))
#:
#: returns SAFE_TO_MUTATE for a journal owing reconciliation. No factory is
#: called: `F` is a new type that INHERITS one, so a perfect factory census
#: could never have seen it. The subclass is removed before it can exist.
#:
#: The root has no legitimate reason to define one, and a repository-wide
#: census found no `JournalSession` subclass anywhere in `core/`, `tests/`
#: or the entry points -- so this forbids nothing that is in use.
FORBIDDEN_BASE_TYPES = ("JournalSession",)

#: Dynamic loading and reflection. A composition root's dependency graph is
#: six imports long and entirely static; anything that resolves a dependency
#: from a STRING at run time defeats every import census in this file at
#: once, and no legitimate reviewed behaviour needs it.
FORBIDDEN_DYNAMIC_IMPORT_NAMES = (
    "importlib",
    "import_module",
    "__import__",
    "load_module",
    "exec_module",
    "getattr",
    "globals",
    "vars",
    "eval",
    "exec",
)


# ---------------------------------------------------------------------------
# Locating production source
# ---------------------------------------------------------------------------

def repo_root() -> pathlib.Path:
    """The repository root, from this file's own location."""
    return pathlib.Path(__file__).resolve().parent.parent


def source(relpath: str) -> str:
    """The text of one repository-relative file."""
    return (repo_root() / relpath).read_text()


def core_modules():
    """Every `core/*.py`, sorted. Non-recursive, matching the packaging."""
    return sorted((repo_root() / "core").glob("*.py"))


def production_paths():
    """Every `core/*.py` plus the two entry points that exist."""
    paths = list(core_modules())
    for name in ENTRY_POINTS:
        path = repo_root() / name
        if path.exists():
            paths.append(path)
    return paths


def parse(path) -> ast.Module:
    """Parse one file into an AST."""
    return ast.parse(pathlib.Path(path).read_text())


def composition_root_path() -> pathlib.Path:
    """Where the composition root lives, whether or not it exists yet."""
    return repo_root() / COMPOSITION_ROOT_REL


def composition_root_exists() -> bool:
    """
    Whether the reviewed composition root has been authored.

    THE MODEL IS PINNED BEFORE THE FILE EXISTS, AND THAT IS THE POINT. The
    tripwires that describe what `mutation_runtime.py` may do are reviewed
    and landed first; they inspect the module only once there is one. What
    they must never do is quietly vacate their own policy in the meantime --
    so every expected set below is pinned by value by a meta-test that does
    not depend on the file being present.
    """
    return composition_root_path().is_file()


def composition_root_tree():
    """The composition root's AST, or None while it does not exist."""
    if not composition_root_exists():
        return None
    return parse(composition_root_path())


def provisioning_module_path() -> pathlib.Path:
    """Where the provisioning module lives, whether or not it exists yet."""
    return repo_root() / PROVISIONING_MODULE_REL


def provisioning_module_exists() -> bool:
    """
    Whether the reviewed first-run provisioning module has been authored.

    SAME DISCIPLINE AS `composition_root_exists`. The consumer censuses that
    name it are pinned by value by meta-tests that do not depend on the file
    being present, so this may only ADD a known consumer to a known set --
    it can never be used to empty one.
    """
    return provisioning_module_path().is_file()


def bootstrap_module_path() -> pathlib.Path:
    """Where the bootstrap helper lives, whether or not it exists yet."""
    return repo_root() / BOOTSTRAP_MODULE_REL


def bootstrap_module_exists() -> bool:
    """
    Whether the reviewed startup-bootstrap helper has been authored.

    SAME DISCIPLINE AS THE TWO ABOVE: it may only ADD one known module to a
    known set, never empty one. The LITERAL it admits is pinned by value by
    a meta-test in `tests/test_mutation_authority.py`, so repointing this
    constant at another module cannot quietly sanction that module.

    NOT EVERY SET IT WIDENS IS ITSELF PINNED BY VALUE -- some expected sets
    are built inline at their use site. Those are covered by independent
    censuses rather than by a meta-test, which is why more than one tripwire
    fires when an unsanctioned consumer appears.
    """
    return bootstrap_module_path().is_file()


# ---------------------------------------------------------------------------
# Structural matchers
# ---------------------------------------------------------------------------

def _is_repo_module(dotted: str) -> bool:
    """Whether *dotted* names a real module file or package in this repo."""
    base = repo_root().joinpath(*dotted.split("."))
    return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file()


def _dotted_modules(tree: ast.Module):
    """
    Every module named by an import, with its line number.

    THREE FORMS, AND THE THIRD WAS THE HOLE.

        from core.x import Y            ->  core.x
        import core.x [as alias]        ->  core.x
        from core import x [as alias]   ->  core  AND  core.x

    The first two were always handled. The third -- the PACKAGE FORM -- was
    not, and an independent review found that every import census in this
    file was blind to it: `from core import mutation_authority as ma` records
    only `core` in `node.module`, so a module could take a dependency on a
    primitive without a single census noticing. Actual USE was still caught
    by the call and reference matchers, but a dependency that has not been
    used yet is exactly what an import census is for.

    `node.module` IS STILL RECORDED UNCHANGED, and the child is ADDED beside
    it rather than replacing it. Replacing would break the ordinary symbol
    form: `from core.mutation_authority import MutationAuthority` must keep
    yielding `core.mutation_authority`, never
    `core.mutation_authority.MutationAuthority`, or a module-dependency
    census would stop matching the module it is asking about.

    THE FILESYSTEM DECIDES WHICH ALIASES ARE MODULES, because the AST cannot.
    `from core import mutation_authority` and `from core import SOME_CONSTANT`
    are structurally identical, so an alias is promoted to a dotted module
    only when the corresponding file exists. Promoting unconditionally would
    classify every imported constant, class and function as a module; not
    promoting at all leaves the hole. Relative imports (`node.level > 0`) are
    not resolved -- production uses absolute imports throughout, and guessing
    at a package-relative path would be a second way to be wrong.
    """
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if not node.module:
                continue
            found.append((node.module, node.lineno))
            if node.level:
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                child = "%s.%s" % (node.module, alias.name)
                if _is_repo_module(child):
                    found.append((child, node.lineno))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                found.append((alias.name, node.lineno))
    return found


def module_matches(dotted: str, target: str) -> bool:
    """
    Whether *dotted* names the module *target*, by whole segment.

    SEGMENTS, NOT SUBSTRINGS. `"mutation_journal" in "core.mutation_journal_
    session"` is true and wrong: those are two primitives with two different
    sets of permissions, and conflating them would make one test enforce the
    other's policy.
    """
    return target in dotted.split(".")


def imports_module(tree: ast.Module, target: str):
    """Line numbers at which *tree* imports the module *target*."""
    return [lineno for dotted, lineno in _dotted_modules(tree)
            if module_matches(dotted, target)]


def imported_core_modules(tree: ast.Module):
    """
    Every `core.*` MODULE the tree imports, as dotted strings.

    THE BARE PACKAGE IS NOT A DEPENDENCY. `from core import mutation_authority`
    records both `core` and `core.mutation_authority`, because the walk keeps
    `node.module` as well as the resolved child. Only the child says what was
    actually depended upon; `core` on its own would otherwise show up as an
    unapproved import and fail the composition root for using a package-form
    import of a module it is explicitly allowed to use.
    """
    return {dotted for dotted, _ in _dotted_modules(tree)
            if dotted.split(".")[0] == "core" and "." in dotted}


def imported_top_levels(tree: ast.Module):
    """The first dotted segment of every import, e.g. `core`, `requests`."""
    return {dotted.split(".")[0] for dotted, _ in _dotted_modules(tree)}


def construction_sites(tree: ast.Module, *names: str):
    """
    Line numbers where *tree* CALLS any of *names*.

    MATCHES THE QUALIFIED FORM TOO. `MutationAuthority(...)` is an
    `ast.Name`; `_m.MutationAuthority(...)` and
    `core.mutation_authority.MutationAuthority(...)` are `ast.Attribute`
    whose `attr` is the same string. Only the first was ever checked, so the
    other two were an open door. Nothing here tries to resolve what the
    attribute is an attribute OF: the name alone is the signal, and a
    matcher that had to be right about aliases would be a matcher with a bug
    in it.
    """
    wanted = frozenset(names)
    sites = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in wanted:
            sites.append(node.lineno)
        elif isinstance(func, ast.Attribute) and func.attr in wanted:
            sites.append(node.lineno)
    return sorted(sites)


def indirect_construction_sites(tree: ast.Module):
    """
    Line numbers where the tree CALLS THE RESULT OF A CALL.

    `type(session)(session.writer, JournalOrigin.CREATED, None)` builds a
    JournalSession while naming neither the class nor any forbidden method:
    the outer call's `func` is itself an `ast.Call`, which no name-based or
    attribute-based matcher can see. A runtime census demonstrated it forges
    a SAFE_TO_MUTATE verdict exactly like `_replace` does.

    `type(session) is JournalSession` is UNAFFECTED and stays legal -- that
    is a comparison, not a call of a call, which is the distinction this
    matcher is built on.
    """
    return sorted({node.lineno for node in ast.walk(tree)
                   if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Call)})


def class_definition_names(tree: ast.Module):
    """
    Every class NAME defined anywhere in the tree, nested ones included.

    `ast.walk` descends into class bodies, so a helper hidden inside the
    container -- `class MutationRuntime:` with a `class Helper:` inside it
    -- is counted like any other. That matters: a nested class is still a
    new type, and a new type is still something the replay gate's
    `isinstance` might accept.

    Returns a sorted list rather than a set so a duplicate definition (two
    classes of the same name, the second silently shadowing the first) is
    visible to the caller instead of being collapsed away.
    """
    return sorted(node.name for node in ast.walk(tree)
                  if isinstance(node, ast.ClassDef))


def _type_aliases(tree: ast.Module, wanted):
    """
    Every local name that refers to one of *wanted*, however it was bound.

    Covers the four import spellings the repository actually uses --
    `from m import T`, `from m import T as A`, `import m as a` (so
    `a.T` resolves), `from pkg import m as a` -- plus ONE level of plain
    assignment aliasing, `Base = JournalSession`, which is the obvious way
    to launder a base class past a name check. Deeper dataflow is not
    attempted: this is a tripwire, not an analyser, and `test_63d` also
    matches any ATTRIBUTE whose final name is the type, which covers the
    qualified forms without needing to resolve what the receiver is.
    """
    wanted = frozenset(wanted)
    aliases = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in wanted:
                    aliases.add(alias.asname or alias.name)
    # One level of `X = <known alias>`.
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Name)
                and node.value.id in aliases):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    aliases.add(target.id)
    return aliases


def subclass_sites(tree: ast.Module, *names: str):
    """
    Line numbers of every class definition that INHERITS one of *names*.

    An `ast.ClassDef`'s base is a `Name` or an `Attribute`, never a `Call`,
    so no construction matcher in this file can see it -- which is exactly
    why the subclass route survived a complete factory census.

    BOTH SPELLINGS OF THE BASE ARE MATCHED: a bare name resolved through the
    module's own import aliases (`JournalSession`, `JS`, or an assigned
    `Base`), and any attribute whose final component is the type name
    (`mjs.JournalSession`, `core.mutation_journal_session.JournalSession`).
    The attribute form is matched by name alone, on the same reasoning as
    every other matcher here: a tripwire that has to resolve receivers
    correctly is a tripwire with a bug in it.
    """
    wanted = frozenset(names)
    aliases = _type_aliases(tree, wanted) | wanted
    sites = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for base in node.bases:
            if isinstance(base, ast.Name) and base.id in aliases:
                sites.append(node.lineno)
            elif isinstance(base, ast.Attribute) and base.attr in wanted:
                sites.append(node.lineno)
    return sorted(set(sites))


def dynamic_class_factory_sites(tree: ast.Module):
    """
    Line numbers where a class is built at RUN TIME rather than declared.

        type("F", (JournalSession,), {})
        types.new_class("F", (JournalSession,))

    both produce a subclass with no `ast.ClassDef` for `subclass_sites` to
    find. The composition root declares no classes of its own beyond the
    container, so dynamic class creation has no legitimate use here.

    THE ONE-ARGUMENT FORM IS DELIBERATELY UNTOUCHED. `type(session) is
    JournalSession` is the EXACT-PROVENANCE CHECK the root is required to
    perform; only the three-argument class-factory shape is refused, so the
    guard cannot forbid the very thing it exists to protect.
    """
    sites = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "attr", getattr(node.func, "id", ""))
        if name == "type" and len(node.args) == 3:
            sites.append(node.lineno)
        elif name == "new_class":
            sites.append(node.lineno)
    return sorted(set(sites))


def referenced_names(tree: ast.Module, *names: str):
    """
    Line numbers where *tree* MENTIONS any of *names* at all.

    Wider than `construction_sites`: a bare type annotation, a default
    argument or an `isinstance` check all count. Some tripwires want that
    breadth -- naming a type is how a module starts depending on it -- and
    some deliberately do not, which is why the two matchers are separate.
    """
    wanted = frozenset(names)
    sites = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in wanted:
            sites.append(node.lineno)
        elif isinstance(node, ast.Attribute) and node.attr in wanted:
            sites.append(node.lineno)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in wanted:
                    sites.append(node.lineno)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[-1] in wanted:
                    sites.append(node.lineno)
    return sorted(set(sites))


def called_names(tree: ast.Module):
    """Every function or method name the tree actually calls."""
    called = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                called.add(func.id)
            elif isinstance(func, ast.Attribute):
                called.add(func.attr)
    return called


# ---------------------------------------------------------------------------
# Census helpers shared by the six suites
# ---------------------------------------------------------------------------

def offending_importers(target: str, allowed):
    """
    Production modules importing *target* that are not in *allowed*.

    *allowed* is a set of BASE FILENAMES. Entry points are included in the
    sweep, so an import from `main.py` is caught by the same call that
    catches one from `core/orchestrator.py`.
    """
    allowed = frozenset(allowed)
    offenders = []
    for path in production_paths():
        if path.name in allowed:
            continue
        for lineno in imports_module(parse(path), target):
            offenders.append("%s:%d" % (path.name, lineno))
    return sorted(offenders)


def offending_construction_sites(allowed, *names: str):
    """
    Production modules CALLING any of *names* that are not in *allowed*.

    The allowlist is by base filename, and it is expected to be a set of at
    most one entry -- the composition root. A construction site anywhere
    else is the thing every one of these censuses exists to refuse.
    """
    allowed = frozenset(allowed)
    offenders = []
    for path in production_paths():
        if path.name in allowed:
            continue
        for lineno in construction_sites(parse(path), *names):
            offenders.append("%s:%d" % (path.name, lineno))
    return sorted(offenders)


def offending_references(allowed, *names: str):
    """Production modules MENTIONING any of *names*, outside *allowed*."""
    allowed = frozenset(allowed)
    offenders = []
    for path in production_paths():
        if path.name in allowed:
            continue
        for lineno in referenced_names(parse(path), *names):
            offenders.append("%s:%d" % (path.name, lineno))
    return sorted(offenders)
