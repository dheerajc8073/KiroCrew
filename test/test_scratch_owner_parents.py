"""An owner row written for a binding the index could not take keeps its spawn parent.

A dedicated subagent shares its parent's scratch directory. When the index refuses
the subagent's binding, the owner file records it instead; once its run record is
pruned and the gateway restarts, the parent's resume places the subagent by the
parent that row carries, so the parent's own directory is not quarantined.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from test_subagent_scratch_tree_index import isolated_tree_bindings  # noqa: F401
from test_subagent_scratch_tree_index import scratch_root_fixture  # noqa: F401
from test_subagent_scratch_tree_ownership import (
    TestAResumeNeverRemountsAnotherTreesDirectory as _Ownership,
)

from kiro_crew import agent_scratch_trees as trees

CHAT, WORKER = "dashboard:chat-1-1790000000", "subagent:worker"
_real_reader = _Ownership._real_reader


def _restart(monkeypatch) -> None:
    """A gateway restart: every process-local binding and guard starts empty."""
    for name, empty in (
        ("_TREE_INDEX_LIVE", {}),
        ("_TREE_INDEX_LIVE_PARENTS", {}),
        ("_TREE_INDEX_TICKETS", {}),
        ("_TREE_INDEX_UNPERSISTED", set()),
        ("_TREE_INDEX_RETIRED_TICKET", -1),
        ("_TREE_INDEX_DISK_SNAPSHOT", None),
    ):
        monkeypatch.setattr(trees, name, empty, raising=False)


def _owner() -> SimpleNamespace:
    return SimpleNamespace(_deps=SimpleNamespace(logger=MagicMock()))


async def _subagent_refused_by_the_index(scratch_root: Path, monkeypatch, records: dict) -> Path:
    """CHAT owns D in the index; WORKER joins D for CHAT while the index is at its cap."""
    from kiro_crew import subagent_persistence
    from kiro_crew.session_allocation_parts import get_or_create

    _real_reader(None, monkeypatch, {"chat-1-1790000000": ""})
    monkeypatch.setattr(subagent_persistence, "read_state", records.get)
    scratch_root.mkdir(parents=True)
    tree = scratch_root / "dashboard-chat-1-abcdef01"
    tree.mkdir()
    (tree / "staged.txt").write_text("chat-1's file")
    assert trees.record_tree(CHAT, tree)
    monkeypatch.setattr(trees, "_TREE_INDEX_MAX_ENTRIES", 1)  # the index is at its cap
    result = await get_or_create._record_scratch_tree(_owner(), WORKER, tree, CHAT)
    assert result == "retire" and WORKER in trees.keys_on_tree(tree)
    monkeypatch.setattr(trees, "_TREE_INDEX_MAX_ENTRIES", 4096)
    return tree


@pytest.mark.asyncio
async def test_a_parent_keeps_its_directory_after_its_capped_subagents_record_is_pruned(
    scratch_root: Path, monkeypatch
) -> None:
    from kiro_crew.session_allocation_parts import scratch_ownership

    tree = await _subagent_refused_by_the_index(scratch_root, monkeypatch, {})  # pruned
    _restart(monkeypatch)
    found = await scratch_ownership._recorded_tree_of_own_session_tree(CHAT, MagicMock())
    assert trees.quarantined_keys(tree) is None
    assert found == tree
    assert trees.recorded_parent(WORKER) == CHAT
    assert (tree / "staged.txt").read_text() == "chat-1's file"


@pytest.mark.asyncio
async def test_a_backfill_writes_the_parent_to_the_owner_row(
    scratch_root: Path, monkeypatch
) -> None:
    """An owner row written with no parent gets the one the live run record names."""
    from kiro_crew.session_allocation_parts import scratch_ownership

    records = {"worker": {"parent_session": CHAT}}
    tree = await _subagent_refused_by_the_index(scratch_root, monkeypatch, records)
    path = scratch_root / trees.OWNERS_FILENAME
    doc = json.loads(path.read_text())
    doc.pop("parents", None)  # as this PR's earlier head wrote it
    path.write_text(json.dumps(doc))
    assert trees.recorded_parent(WORKER) is None
    _restart(monkeypatch)
    assert await scratch_ownership._recorded_tree_of_own_session_tree(CHAT, MagicMock()) == tree
    assert trees.recorded_parent(WORKER) == CHAT  # backfilled while the record existed
    records.clear()  # the run record is pruned
    _restart(monkeypatch)
    assert await scratch_ownership._recorded_tree_of_own_session_tree(CHAT, MagicMock()) == tree
    assert trees.quarantined_keys(tree) is None


@pytest.mark.asyncio
async def test_an_owner_row_without_a_parent_still_reads_as_before(
    scratch_root: Path, monkeypatch
) -> None:
    """A file with no ``parents`` section names the same owners and no parent, so
    a pruned subagent with no parent still quarantines, as on the earlier head."""
    from kiro_crew.session_allocation_parts import scratch_ownership

    tree = await _subagent_refused_by_the_index(scratch_root, monkeypatch, {})
    path = scratch_root / trees.OWNERS_FILENAME
    doc = json.loads(path.read_text())
    doc.pop("parents", None)
    path.write_text(json.dumps(doc))
    assert trees._read_owners(scratch_root)["owner"][tree.name] == frozenset({WORKER})
    assert trees.recorded_parent(WORKER) is None
    _restart(monkeypatch)
    assert await scratch_ownership._recorded_tree_of_own_session_tree(CHAT, MagicMock()) is None
    assert trees.quarantined_keys(tree) is not None


def test_a_live_only_co_owner_is_recorded_with_its_parent(scratch_root: Path) -> None:
    """A subagent bound only in memory keeps its parent when a later join records it."""
    scratch_root.mkdir(parents=True)
    tree = scratch_root / "dashboard-chat-1-abcdef01"
    tree.mkdir()
    trees._TREE_INDEX_LIVE[WORKER] = tree  # its index write failed
    trees._TREE_INDEX_LIVE_PARENTS[WORKER] = CHAT
    assert trees.record_live_co_owners("dashboard:chat-2-1790000000", tree)
    assert trees._read_owners(scratch_root)["owner"][tree.name] == frozenset({WORKER})
    trees._TREE_INDEX_LIVE.clear()
    trees._TREE_INDEX_LIVE_PARENTS.clear()
    assert trees.recorded_parent(WORKER) == CHAT


@pytest.mark.asyncio
async def test_an_owner_row_parent_in_another_tree_still_quarantines(
    scratch_root: Path, monkeypatch
) -> None:
    """The owner file's parent is a claim like the index's: one naming another tree
    does not place the subagent with CHAT, so CHAT's directory is quarantined."""
    from kiro_crew.session_allocation_parts import scratch_ownership

    other = "dashboard:chat-2-1790000000"
    tree = await _subagent_refused_by_the_index(scratch_root, monkeypatch, {})
    _real_reader(None, monkeypatch, {"chat-1-1790000000": "", "chat-2-1790000000": ""})
    path = scratch_root / trees.OWNERS_FILENAME
    doc = json.loads(path.read_text())
    doc["parents"] = {WORKER: other}
    path.write_text(json.dumps(doc))
    _restart(monkeypatch)
    assert trees.recorded_parent(WORKER) == other
    assert await scratch_ownership._recorded_tree_of_own_session_tree(CHAT, MagicMock()) is None
    assert trees.quarantined_keys(tree) is not None
