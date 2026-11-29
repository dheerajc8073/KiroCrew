"""A stall refusal names the resolver branch that refused, and the floor's audit row keeps it.

The text a stall refusal shows the agent is pinned by ``test_path_stall_reason.py`` and is
unchanged. Pinned here is what travels beside it: every raise of ``PathResolutionStalled``
names its branch, the anchor resolvers keep the inner branch and name their own stage,
``_stall_refusal`` carries ``<stage>.<cause>`` and the stall's prefix on the refusal, and the
transport floor's security-log row records both. Each branch is reached through the real
resolver with a stub pool, as ``test_security_path_gate_under_load.py`` reaches them, so no
clock, sleep or thread decides which one fires.
"""

from __future__ import annotations

import ast
import asyncio
import copy
import itertools
import os
import re
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from kiro_crew import permission_floor, security
from kiro_crew.acp.types import EVENT_PERMISSION_REQUEST, AcpEvent
from kiro_crew.security import paths, paths_resolver
from kiro_crew.security.paths_resolver import StallCause, StallStage
from kiro_crew.subprocess_pool import SubprocessPoolTimeout, SubprocessPoolUnavailable, pack_strings

#: A syscall sample; which branch it selects is pinned by patching the classifier.
_SYSCALL_SAMPLE = b"6"

#: The resolver's clock, frozen: cooldowns and allowance windows are set relative to it.
_NOW = 1_000_000.0


@pytest.fixture(autouse=True)
def _fresh_resolver_books(_floor_monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Empty stall, load-probe and allowance books, no fault streak, a frozen clock and a
    home under *tmp_path*, so no branch is decided by what an earlier test left behind."""
    _floor_monkeypatch.setattr(paths, "_path_resolve_clock", lambda: _NOW)
    _floor_monkeypatch.setattr(paths, "_path_resolve_degraded", {})
    _floor_monkeypatch.setattr(paths, "_path_resolve_load_probes", {})
    _floor_monkeypatch.setattr(paths, "_path_resolve_thread_waits", {})
    _floor_monkeypatch.setattr(paths, "_child_fault_streak", 0)
    _floor_monkeypatch.setattr(paths, "_child_fault_warned", False)
    # The cannot-spawn arm warns once per process; this file is not that warning's test.
    _floor_monkeypatch.setattr(paths, "_child_fallback_warned", True)
    home = tmp_path / "home"
    home.mkdir()
    _floor_monkeypatch.setenv("HOME", str(home))
    _floor_monkeypatch.setenv("USERPROFILE", str(home))
    security._home_targets_cache.clear()
    yield
    security._home_targets_cache.clear()


class _NeverDone:
    """A pool future that has not finished, whatever the wait: a deadline missed at once."""

    def done(self) -> bool:
        return False

    def result(self, timeout: float | None = None) -> Any:
        raise FuturesTimeoutError


class _StubPool:
    """A resolver pool whose child requests fail as *failure* builds, or answer *answer*,
    and whose threads never finish what they are given."""

    def __init__(
        self,
        failure: Callable[[], BaseException] | None = None,
        answer: bytes | None = None,
    ) -> None:
        self.failure = failure
        self.answer = answer

    def call_op(self, op: int, payload: bytes, timeout: float | None = None) -> bytes:
        if self.failure is not None:
            raise self.failure()
        assert self.answer is not None, "the stub pool was asked for an answer it has none for"
        return self.answer

    def submit(self, fn: Callable[[], Any]) -> _NeverDone:
        return _NeverDone()


def _unprobed() -> BaseException:
    # Raised, not asserted: the resolver swallows a stray exception from its pool.
    return RuntimeError("the resolver probed a path this branch refuses without a probe")


def _candidate(tmp_path: Path) -> str:
    target = tmp_path / "ws" / "notes.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("hello", encoding="utf-8")
    return str(target)


def _stall_of(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> paths.PathResolutionStalled:
    with pytest.raises(paths.PathResolutionStalled) as raised:
        fn(*args, **kwargs)
    return raised.value


# ── every raise names its branch ─────────────────────────────────────────────


def _stall_raises(module: str) -> list[ast.Call]:
    source = (Path(paths_resolver.__file__).parent / module).read_text(encoding="utf-8")
    return [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "PathResolutionStalled"
    ]


def test_every_raise_names_its_branch_and_every_anchor_raise_its_stage() -> None:
    resolver, targets = _stall_raises("paths_resolver.py"), _stall_raises("paths_targets.py")
    assert resolver and targets, "the scan found no raise to check"
    unnamed = [
        ast.unparse(call)
        for call in resolver + targets
        if "cause" not in {keyword.arg for keyword in call.keywords}
    ]
    unstaged = [
        ast.unparse(call)
        for call in targets
        if "stage" not in {keyword.arg for keyword in call.keywords}
    ]
    assert unnamed == [] and unstaged == []


def test_the_branch_ids_are_distinct_log_identifiers() -> None:
    for namespace in (StallCause, StallStage):
        ids = [value for name, value in vars(namespace).items() if name.isupper()]
        assert ids and len(set(ids)) == len(ids)
        assert all(re.fullmatch(r"[a-z]+(-[a-z]+)*", value) for value in ids), ids


# ── the agent's own path ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("failure", "in_filesystem", "cause"),
    [
        pytest.param(
            lambda: TimeoutError("no child free"),
            True,
            StallCause.POOL_SATURATED,
            id="pool-saturated",
        ),
        pytest.param(
            lambda: SubprocessPoolTimeout("late", child_syscall=_SYSCALL_SAMPLE),
            True,
            StallCause.FILESYSTEM_STALL,
            id="filesystem-stall",
        ),
        pytest.param(
            lambda: SubprocessPoolTimeout("late", child_syscall=_SYSCALL_SAMPLE),
            False,
            StallCause.UNDER_LOAD,
            id="under-load",
        ),
        pytest.param(
            lambda: SubprocessPoolUnavailable("child died"),
            True,
            StallCause.CHILD_FAULT,
            id="child-fault",
        ),
        pytest.param(
            lambda: OSError("cannot spawn"),
            True,
            StallCause.INLINE_TIMEOUT,
            id="inline-timeout",
        ),
    ],
)
def test_a_candidate_stall_names_the_pool_branch_that_refused_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: Callable[[], BaseException],
    in_filesystem: bool,
    cause: str,
) -> None:
    target = _candidate(tmp_path)
    monkeypatch.setattr(paths, "path_resolve_executor", lambda: _StubPool(failure))
    monkeypatch.setattr(paths, "_child_blocked_in_filesystem", lambda sampled: in_filesystem)

    stall = _stall_of(paths._resolved_forms_bounded, target)

    assert (stall.stage, stall.cause) == (StallStage.CANDIDATE, cause)
    assert stall.prefix == paths._stall_prefix(target)
    charged = stall.prefix in paths._path_resolve_degraded
    assert charged is (cause == StallCause.FILESYSTEM_STALL)


def test_the_miss_that_charges_once_the_load_allowance_is_gone_is_named_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Misses with the child off the filesystem refuse uncharged until the prefix's load
    allowance is used up; the miss that then charges is not reported as a filesystem stall."""
    target = _candidate(tmp_path)
    monkeypatch.setattr(
        paths,
        "path_resolve_executor",
        lambda: _StubPool(lambda: SubprocessPoolTimeout("late", child_syscall=_SYSCALL_SAMPLE)),
    )
    monkeypatch.setattr(paths, "_child_blocked_in_filesystem", lambda sampled: False)
    allowance = paths._PATH_RESOLVE_LOAD_MAX_PROBES

    causes = [_stall_of(paths._resolved_forms_bounded, target).cause for _ in range(allowance + 1)]

    assert causes == [StallCause.UNDER_LOAD] * allowance + [StallCause.LOAD_BUDGET_SPENT]
    assert paths._stall_prefix(target) in paths._path_resolve_degraded


def _cooldown_open(target: str, monkeypatch: pytest.MonkeyPatch) -> paths.PathResolutionStalled:
    paths._path_resolve_degraded[paths._stall_prefix(target)] = (_NOW + 60.0, 1)
    return _stall_of(paths._resolved_forms_bounded, target)


def _reprobe_held(target: str, monkeypatch: pytest.MonkeyPatch) -> paths.PathResolutionStalled:
    # A cooldown that has lapsed: the prefix is due a re-probe, but one child is left.
    paths._path_resolve_degraded[paths._stall_prefix(target)] = (_NOW - 1.0, 1)
    monkeypatch.setattr(paths, "_pool_down_to_last_child", lambda: True)
    return _stall_of(paths._resolved_forms_bounded, target)


def _judgment_spent(target: str, monkeypatch: pytest.MonkeyPatch) -> paths.PathResolutionStalled:
    with paths.bounded_judgment():
        paths._judgment_budget.left = 0.0
        return _stall_of(paths._resolved_forms_bounded, target)


def _allowance_spent(target: str, monkeypatch: pytest.MonkeyPatch) -> paths.PathResolutionStalled:
    paths._path_resolve_thread_waits[threading.get_ident()] = (
        _NOW + 100.0,
        paths._PATH_RESOLVE_WAIT_CAP_SECS + 1.0,
    )

    # The allowance binds only a thread that is running an event loop.
    async def on_loop() -> paths.PathResolutionStalled:
        return _stall_of(paths._resolved_forms_bounded, target)

    return asyncio.run(on_loop())


def _grace_clamped(target: str, monkeypatch: pytest.MonkeyPatch) -> paths.PathResolutionStalled:
    monkeypatch.setattr(
        paths,
        "path_resolve_executor",
        lambda: _StubPool(lambda: SubprocessPoolTimeout("late", child_syscall=_SYSCALL_SAMPLE)),
    )
    monkeypatch.setattr(paths, "_child_blocked_in_filesystem", lambda sampled: True)
    with paths.bounded_judgment():
        paths._judgment_budget.left = 0.01  # less than the budget: the wait is clamped
        return _stall_of(paths._resolved_forms_bounded, target)


@pytest.mark.parametrize(
    ("refuse", "cause"),
    [
        pytest.param(_cooldown_open, StallCause.COOLDOWN_OPEN, id="cooldown-open"),
        pytest.param(_reprobe_held, StallCause.REPROBE_DEFERRED, id="reprobe-deferred"),
        pytest.param(_judgment_spent, StallCause.JUDGMENT_BUDGET_SPENT, id="judgment-spent"),
        pytest.param(_allowance_spent, StallCause.WAIT_ALLOWANCE_SPENT, id="allowance-spent"),
        pytest.param(_grace_clamped, StallCause.GRACE_CLAMPED, id="grace-clamped"),
    ],
)
def test_a_candidate_stall_names_the_budget_or_cooldown_branch_that_refused_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    refuse: Callable[[str, pytest.MonkeyPatch], paths.PathResolutionStalled],
    cause: str,
) -> None:
    target = _candidate(tmp_path)
    monkeypatch.setattr(paths, "path_resolve_executor", lambda: _StubPool(_unprobed))

    stall = refuse(target, monkeypatch)

    assert (stall.stage, stall.cause) == (StallStage.CANDIDATE, cause)
    assert stall.prefix == paths._stall_prefix(target)


# ── the fence's own anchors ──────────────────────────────────────────────────


def test_a_root_anchor_stall_keeps_the_branch_the_child_raised(monkeypatch) -> None:
    # One answer for a request carrying every root: the child's batch went wrong.
    one_answer = pack_strings([os.fsencode(os.path.expanduser("~"))])
    monkeypatch.setattr(paths, "path_resolve_executor", lambda: _StubPool(answer=one_answer))

    stall = _stall_of(paths._resolved_root_key)

    assert (stall.stage, stall.cause) == (StallStage.ROOTS, StallCause.ANSWER_MISMATCH)
    assert stall.prefix == paths._stall_prefix(str(Path.home()))


@pytest.mark.parametrize(
    ("inner", "cause"),
    [
        pytest.param(StallCause.POOL_SATURATED, StallCause.POOL_SATURATED, id="stalled"),
        pytest.param(None, StallCause.RESOLUTION_FAILED, id="failed"),
    ],
)
def test_the_anchor_resolvers_keep_the_inner_branch_and_name_their_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inner: str | None, cause: str
) -> None:
    def resolve(expanded: str, worker: Any, **kwargs: Any) -> Any:
        if inner is None:
            return None
        raise paths.PathResolutionStalled(expanded, paths._stall_prefix(expanded), cause=inner)

    monkeypatch.setattr(paths, "_run_resolution_bounded", resolve)
    home = str(tmp_path / "home")

    roots = _stall_of(paths._resolved_root_key)
    targets = _stall_of(paths._rebuild_targets_bounded, [".ssh"], SimpleNamespace(home=home))

    assert (roots.stage, roots.cause) == (StallStage.ROOTS, cause)
    assert (targets.stage, targets.cause, targets.prefix) == (
        StallStage.TARGETS,
        cause,
        paths._stall_prefix(home),
    )


def _rows_listing() -> Any:
    return paths._AppRowsListing("rows", lambda: ("row",), reuse_off_loop=False)


def test_an_app_row_listing_names_its_missed_deadline_then_the_listing_still_running(
    monkeypatch,
) -> None:
    monkeypatch.setattr(paths, "path_resolve_executor", lambda: _StubPool(_unprobed))
    monkeypatch.setattr(paths, "_declarations_generation", lambda: 0)
    listing = _rows_listing()

    first = _stall_of(paths._listed_rows, listing)
    second = _stall_of(paths._listed_rows, listing)

    assert [(stall.stage, stall.cause) for stall in (first, second)] == [
        (StallStage.APP_ROWS, StallCause.LISTING_TIMEOUT),
        (StallStage.APP_ROWS, StallCause.LISTING_IN_FLIGHT),
    ]


def test_an_app_row_listing_overtaken_twice_names_it(monkeypatch) -> None:
    generations = itertools.count()
    monkeypatch.setattr(paths, "_declarations_generation", lambda: next(generations))

    stall = _stall_of(paths._listed_rows, _rows_listing(), inline=True)

    assert (stall.stage, stall.cause) == (StallStage.APP_ROWS, StallCause.LISTING_OVERTAKEN)


def test_a_listing_for_a_data_home_no_longer_current_names_it(tmp_path, monkeypatch) -> None:
    submitted_for = str(tmp_path / "then")
    monkeypatch.setenv("KIROCREW_HOME", str(tmp_path / "now"))

    stall = _stall_of(paths._list_for_home, lambda: (), submitted_for)

    assert (stall.stage, stall.cause, stall.prefix) == (
        StallStage.APP_ROWS,
        StallCause.HOME_CHANGED,
        paths._stall_prefix(submitted_for),
    )


# ── the refusal and the floor's audit row ────────────────────────────────────


def test_the_refusal_carries_the_branch_and_prefix_beside_unchanged_text() -> None:
    stall = paths.PathResolutionStalled("/w/x/f", "/w/x", cause=StallCause.POOL_SATURATED)

    refusal = paths._stall_refusal(stall, "/w/x/f")

    assert security.is_unverifiable_path_refusal(refusal)
    assert (refusal.resolver_branch, refusal.stalled_prefix) == ("candidate.pool-saturated", "/w/x")
    unnamed = paths._stall_refusal(paths.PathResolutionStalled("/w/x/f", "/w/x"), "/w/x/f")
    assert str(refusal) == str(unnamed), "the branch changed what the agent is shown"
    assert repr("/w/x") not in refusal, "a stall that charged nothing named its prefix"
    # The SEL deep-copies the event it hashes, and a copy rebuilds a str from its text.
    clone = copy.deepcopy(refusal)
    assert clone == refusal
    assert (clone.resolver_branch, clone.stalled_prefix) == ("candidate.pool-saturated", "/w/x")


def test_the_floor_audit_row_records_the_branch_and_prefix_of_a_stall_only(monkeypatch) -> None:
    audit = MagicMock()
    monkeypatch.setattr(permission_floor.sel_mod, "sel", lambda: audit)
    event = SimpleNamespace(title="Write File", tool_kind="edit", request_id="req-stall")
    stall = paths.PathResolutionStalled("/w/x/f", "/w/x", cause=StallCause.UNDER_LOAD)

    permission_floor.audit_refusal(event, paths._stall_refusal(stall, "/w/x/f"))
    permission_floor.audit_refusal(event, "Blocked: access to sensitive path: /w/x/f")

    stalled, matched = (
        call.kwargs["metadata"] for call in audit.log_tool_invocation.call_args_list
    )
    assert security.is_unverifiable_path_refusal(stalled["reason"])
    assert (stalled["resolver_branch"], stalled["stalled_prefix"]) == (
        "candidate.under-load",
        "/w/x",
    )
    assert set(matched) == {"reason", "mechanism"}


@pytest.mark.asyncio
async def test_a_floor_refusal_under_a_saturated_pool_records_its_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The live shape: an edit approved through ``AcpClient`` while no resolver child is
    free is refused by the transport floor, and its audit row says why."""
    from kiro_crew.acp.client import AcpClient

    target = _candidate(tmp_path)
    audit = MagicMock()
    monkeypatch.setattr("kiro_crew.sel.sel", lambda: audit)
    monkeypatch.setattr(
        paths, "path_resolve_executor", lambda: _StubPool(lambda: TimeoutError("no child free"))
    )
    client = AcpClient(work_dir=tmp_path)
    client._send_response = AsyncMock()
    client._send_error = AsyncMock()
    client._permission_gate_events[31] = AcpEvent(
        kind=EVENT_PERMISSION_REQUEST,
        request_id=31,
        title=target,
        tool_kind="edit",
        raw_tool_params={"path": target},
        diff_path=target,
    )

    assert await client.approve_tool(31) is False

    rows = [
        call.kwargs
        for call in audit.log_tool_invocation.call_args_list
        if call.kwargs.get("outcome") == permission_floor.OUTCOME_REJECTED_TRANSPORT_FLOOR
    ]
    assert len(rows) == 1
    metadata = rows[0]["metadata"]
    assert security.is_unverifiable_path_refusal(metadata["reason"])
    assert metadata["resolver_branch"] == "candidate.pool-saturated"
    assert metadata["stalled_prefix"] == paths._stall_prefix(target)
