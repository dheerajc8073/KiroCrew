"""A Dev Fleet pod starts only from a registered checkout and a venv Provision built.

Every Dev Fleet start (dashboard Up and Restart, the ``pod_up`` / ``pod_restart``
tools) reaches ``worktree_ops_pods._pod_up_locked``, so these tests drive
``worktree_ops._pod_up`` with the CLI stubbed and real files on disk: a main
checkout, a worktree with a ``.venv`` and an isolated data home holding the sealed
``host-exec-grants/`` record. The two refusal tests import nothing new, so they run
red on a base without the gate.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from kiro_crew import platform_compat
from kiro_crew.apps.builtins.dev_fleet import fleet_state, repository, runtime, worktree_ops
from kiro_crew.pod import provision as prov

_POSIX_ONLY = pytest.mark.skipif(
    platform_compat.IS_WINDOWS, reason="creating a symlink needs a privilege on Windows"
)


def _make_venv(checkout: Path, *, link: bool = True) -> None:
    bindir = prov.venv_bin_dir(checkout)
    bindir.mkdir(parents=True)
    entry = prov.venv_bin(checkout)
    entry.write_text("#!python\nfrom kiro_crew.cli import main\nmain()\n", encoding="utf-8")
    entry.chmod(0o755)
    (checkout / ".venv" / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    py = bindir / ("python.exe" if platform_compat.IS_WINDOWS else "python")
    if link:
        py.symlink_to(sys.executable)
    else:
        py.write_bytes(b"launcher")


@pytest.fixture
def fleet(tmp_path, monkeypatch):
    """A main checkout, worktree ``wt`` with a venv, a data home, and a stubbed CLI."""
    home = tmp_path / "home"
    monkeypatch.setenv("KIROCREW_HOME", str(home))
    main = tmp_path / "main"
    main.mkdir()
    wt = tmp_path / "wt"
    wt.mkdir()
    _make_venv(wt, link=not platform_compat.IS_WINDOWS)
    monkeypatch.setattr(repository, "_repo", lambda: str(main))
    monkeypatch.setattr(repository, "MAIN_REPO_INFERRED", True)
    monkeypatch.setattr(repository, "_own_source_checkout", lambda: None)
    monkeypatch.setattr(
        repository, "_find_worktree", AsyncMock(return_value=({"path": str(wt)}, None))
    )
    monkeypatch.setattr(
        repository,
        "_discover_worktrees",
        AsyncMock(return_value=[{"path": str(main)}, {"path": str(wt)}]),
    )
    monkeypatch.setattr(repository, "ensure_main_repo_discovered", AsyncMock())
    monkeypatch.setattr(worktree_ops, "_pod_checkout_guard", AsyncMock(return_value=None))
    monkeypatch.setattr(worktree_ops, "_WT_LOCKS", {})
    monkeypatch.setattr(worktree_ops, "_pod_env", lambda: {})
    monkeypatch.setattr(runtime, "_warm_build_path", AsyncMock())
    monkeypatch.setattr(runtime, "_find_cli", lambda: ["kirocrew"])
    monkeypatch.setattr(runtime, "_load_cfg", lambda: None)
    monkeypatch.setattr(runtime, "_POD_AVAILABLE", False)
    cli = AsyncMock(return_value=(0, '{"port": 9999}', ""))
    monkeypatch.setattr(runtime, "_run_cmd", cli)
    return {"home": home, "main": main, "wt": wt, "cli": cli}


def _grant(home: Path) -> None:
    grants = home / "host-exec-grants"
    grants.mkdir(parents=True, exist_ok=True)
    (grants / "dev-fleet").write_text("", encoding="utf-8")


@pytest.mark.asyncio
async def test_a_discovered_checkout_nobody_registered_is_refused(fleet):
    result = await worktree_ops._pod_up("wt")

    assert result["ok"] is False
    assert "not one you registered" in result["error"]
    fleet["cli"].assert_not_awaited()


@pytest.mark.asyncio
async def test_a_venv_the_gateway_did_not_record_is_refused(fleet, monkeypatch):
    # The owner set dev_fleet.repo_path, so the checkout is registered.
    monkeypatch.setattr(repository, "MAIN_REPO_INFERRED", False)

    result = await worktree_ops._pod_up("wt")

    assert result["ok"] is False
    assert "not built by Dev Fleet's Provision" in result["error"]
    fleet["cli"].assert_not_awaited()


@pytest.mark.asyncio
async def test_a_registered_checkout_and_a_provisioned_venv_still_start(fleet, monkeypatch):
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    monkeypatch.setattr(repository, "MAIN_REPO_INFERRED", False)
    assert await pod_trust.record_venv("wt") == (True, "")

    result = await worktree_ops._pod_up("wt")

    assert result == {"ok": True, "port": 9999}
    fleet["cli"].assert_awaited_once()


@pytest.mark.asyncio
async def test_a_venv_changed_after_provision_is_refused(fleet, monkeypatch):
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    monkeypatch.setattr(repository, "MAIN_REPO_INFERRED", False)
    assert await pod_trust.record_venv("wt") == (True, "")
    prov.venv_bin(fleet["wt"]).write_text("#!/bin/sh\necho other\n", encoding="utf-8")

    result = await worktree_ops._pod_up("wt")

    assert result["ok"] is False
    assert "changed after it" in result["error"]
    fleet["cli"].assert_not_awaited()


@pytest.mark.asyncio
async def test_an_upgraded_install_keeps_its_checkout_and_venvs(fleet):
    """With the owner's grant and no record yet, the first gateway call adopts today's
    state, so a pod that started before the upgrade starts after it with no step."""
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    _grant(fleet["home"])
    await pod_trust.adopt_existing()

    assert (await worktree_ops._pod_up("wt"))["ok"] is True
    # Adoption happens once: a venv replaced afterwards is not adopted again.
    prov.venv_bin(fleet["wt"]).write_text("#!/bin/sh\necho other\n", encoding="utf-8")
    await pod_trust.adopt_existing()
    assert (await worktree_ops._pod_up("wt"))["ok"] is False


@pytest.mark.asyncio
async def test_without_the_owner_grant_nothing_is_adopted(fleet):
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    await pod_trust.adopt_existing()

    assert not (fleet["home"] / "host-exec-grants" / "dev-fleet.pod-trust.json").exists()


@pytest.mark.asyncio
async def test_the_checkout_the_gateway_runs_from_is_registered(fleet, monkeypatch):
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    monkeypatch.setattr(repository, "_own_source_checkout", lambda: str(fleet["main"]))
    monkeypatch.setattr(repository, "_resolve_primary_checkout", lambda path: path)
    assert await pod_trust.record_venv("wt") == (True, "")

    assert (await worktree_ops._pod_up("wt"))["ok"] is True


@pytest.mark.asyncio
async def test_an_unregistered_checkout_records_no_venv(fleet):
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    ok, why = await pod_trust.record_venv("wt")

    assert ok is False and "not registered" in why


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_code, recorded", [(0, True), (1, False)])
async def test_a_gateway_provision_records_only_a_success(fleet, monkeypatch, exit_code, recorded):
    from kiro_crew.apps.builtins.dev_fleet import pod_trust, worktree_ops_pods

    monkeypatch.setattr(repository, "MAIN_REPO_INFERRED", False)
    monkeypatch.setattr(fleet_state, "_PROVISION_INFLIGHT", {"wt": "rid-1"})
    monkeypatch.setattr(runtime, "_RUNS", {"rid-1": {"status": "done", "exit_code": exit_code}})

    await worktree_ops_pods._on_provisioned("wt")

    refusal = await pod_trust.start_refusal("wt")
    assert (refusal is None) is recorded


@_POSIX_ONLY
def test_identity_follows_a_linked_interpreter_by_its_target(tmp_path):
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    _make_venv(tmp_path, link=True)
    before = pod_trust.venv_identity(str(tmp_path))
    py = prov.venv_bin_dir(tmp_path) / "python"
    py.unlink()
    py.symlink_to(os.path.realpath("/bin/sh"))

    assert before is not None and pod_trust.venv_identity(str(tmp_path)) != before


def test_identity_follows_a_copied_interpreter_by_its_content(tmp_path):
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    _make_venv(tmp_path, link=False)
    before = pod_trust.venv_identity(str(tmp_path))
    py = prov.venv_bin_dir(tmp_path) / ("python.exe" if platform_compat.IS_WINDOWS else "python")
    py.write_bytes(b"another launcher")

    assert before is not None and pod_trust.venv_identity(str(tmp_path)) != before


@pytest.mark.asyncio
async def test_a_provision_rebuilds_a_launcher_it_did_not_record(fleet, monkeypatch):
    """A no-op Provision must not certify a launcher swapped in since the last one."""
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    monkeypatch.setattr(repository, "MAIN_REPO_INFERRED", False)
    assert await pod_trust.record_venv("wt") == (True, "")
    entry = prov.venv_bin(fleet["wt"])

    assert await pod_trust.prepare_provision("wt") is None
    assert entry.exists(), "a launcher matching its record is left for Provision to reuse"

    entry.write_text("#!/bin/sh\necho other\n", encoding="utf-8")
    assert await pod_trust.prepare_provision("wt") is None
    assert not entry.exists()
    assert not (fleet["wt"] / ".venv" / "pyvenv.cfg").exists()


@pytest.mark.asyncio
async def test_an_oversized_launcher_is_refused_unread(fleet, monkeypatch):
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    monkeypatch.setattr(repository, "MAIN_REPO_INFERRED", False)
    assert await pod_trust.record_venv("wt") == (True, "")
    with prov.venv_bin(fleet["wt"]).open("r+b") as fh:
        fh.truncate(pod_trust._MAX_IDENTITY_FILE + 1)

    assert pod_trust.venv_identity(str(fleet["wt"])) is None
    assert (await worktree_ops._pod_up("wt"))["ok"] is False
    fleet["cli"].assert_not_awaited()


@_POSIX_ONLY
def test_identity_survives_a_move_past_the_first_link(tmp_path):
    """A Homebrew ``opt/`` link moves to a new Cellar path on a patch upgrade."""
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    cellar = tmp_path / "cellar"
    cellar.mkdir()
    (cellar / "3.12.7").write_bytes(b"old")
    (cellar / "3.12.8").write_bytes(b"new")
    opt = tmp_path / "opt-python"
    opt.symlink_to(cellar / "3.12.7")
    checkout = tmp_path / "wt"
    checkout.mkdir()
    _make_venv(checkout, link=False)
    py = prov.venv_bin_dir(checkout) / "python"
    py.unlink()
    py.symlink_to(opt)
    before = pod_trust.venv_identity(str(checkout))
    opt.unlink()
    opt.symlink_to(cellar / "3.12.8")

    assert before is not None and pod_trust.venv_identity(str(checkout)) == before


@pytest.mark.asyncio
async def test_the_start_pins_the_checkout_the_gate_checked(fleet, monkeypatch):
    """With no pin the CLI resolves the name through git, where another worktree's
    branch can answer to it, so the start pins the checked path first."""
    from kiro_crew.apps.builtins.dev_fleet import live, pod_trust

    pinned: list[tuple[str, str]] = []
    monkeypatch.setattr(repository, "MAIN_REPO_INFERRED", False)
    assert await pod_trust.record_venv("wt") == (True, "")
    monkeypatch.setattr(runtime, "_load_cfg", lambda: object())
    monkeypatch.setattr(live, "running_in_backend", lambda: True)
    monkeypatch.setattr(
        runtime.rt, "pin_checkout", lambda cfg, name, path: pinned.append((name, str(path)))
    )

    assert (await worktree_ops._pod_up("wt"))["ok"] is True
    assert pinned == [("wt", str(fleet["wt"]))]
    fleet["cli"].assert_awaited_once()


@pytest.mark.asyncio
async def test_a_fresh_enable_adopts_nothing_already_on_disk(fleet):
    """Dev Fleet turned on while this gateway runs is not an upgrade: a venv and a
    discovered checkout already on disk are not trusted by default."""
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    pod_trust.mark_fresh_baseline()  # a gateway start before Dev Fleet was on
    _grant(fleet["home"])
    await pod_trust.adopt_existing()

    result = await worktree_ops._pod_up("wt")
    assert result["ok"] is False and "not one you registered" in result["error"]


@pytest.mark.asyncio
async def test_a_venv_changed_after_its_provision_finished_is_not_recorded(fleet, monkeypatch):
    """The page reports a backend Provision later; the venv must still be what it saw."""
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    monkeypatch.setattr(repository, "MAIN_REPO_INFERRED", False)
    seen = pod_trust.venv_identity(str(fleet["wt"]))
    prov.venv_bin(fleet["wt"]).write_text("#!/bin/sh\necho other\n", encoding="utf-8")

    ok, why = await pod_trust.record_venv("wt", seen)

    assert ok is False and "changed after its Provision finished" in why
    assert (await worktree_ops._pod_up("wt"))["ok"] is False


@pytest.mark.asyncio
async def test_a_backend_provision_notes_the_identity_on_its_run(fleet, monkeypatch):
    from kiro_crew.apps.builtins.dev_fleet import live, pod_trust, worktree_ops_pods

    monkeypatch.setattr(live, "running_in_backend", lambda: True)
    monkeypatch.setattr(fleet_state, "_PROVISION_INFLIGHT", {"wt": "rid-1"})
    monkeypatch.setattr(runtime, "_RUNS", {"rid-1": {"status": "done", "exit_code": 0}})

    await worktree_ops_pods._on_provisioned("wt")

    assert runtime._RUNS["rid-1"]["venv_identity"] == pod_trust.venv_identity(str(fleet["wt"]))
    assert not (fleet["home"] / "host-exec-grants" / "dev-fleet.pod-trust.json").exists()


@_POSIX_ONLY
def test_a_fifo_in_the_venv_is_refused_without_blocking(tmp_path):
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    _make_venv(tmp_path)
    cfg = tmp_path / ".venv" / "pyvenv.cfg"
    cfg.unlink()
    os.mkfifo(cfg)

    assert pod_trust.venv_identity(str(tmp_path)) is None


@_POSIX_ONLY
def test_identity_follows_links_inside_the_venv_to_the_file(tmp_path):
    """``bin/python`` -> ``python3.12`` in the venv: replacing that file changes it."""
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    _make_venv(tmp_path, link=False)
    bindir = prov.venv_bin_dir(tmp_path)
    (bindir / "python").unlink()
    (bindir / "python3.12").write_bytes(b"interpreter")
    (bindir / "python").symlink_to("python3.12")
    before = pod_trust.venv_identity(str(tmp_path))
    (bindir / "python3.12").write_bytes(b"replaced")

    assert before is not None and pod_trust.venv_identity(str(tmp_path)) != before


@_POSIX_ONLY
def test_identity_covers_the_interpreter_the_entry_point_names(tmp_path):
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    _make_venv(tmp_path)
    bindir = prov.venv_bin_dir(tmp_path)
    named = bindir / "python3.12"
    named.write_bytes(b"interpreter")
    prov.venv_bin(tmp_path).write_text(f"#!{named}\nimport sys\n", encoding="utf-8")
    before = pod_trust.venv_identity(str(tmp_path))
    named.write_bytes(b"replaced")

    assert before is not None and pod_trust.venv_identity(str(tmp_path)) != before


@pytest.mark.asyncio
async def test_a_provision_pins_the_checkout_it_clears(fleet, monkeypatch):
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    pinned: list[tuple[str, str]] = []
    monkeypatch.setattr(runtime, "_load_cfg", lambda: object())
    monkeypatch.setattr(
        runtime.rt, "pin_checkout", lambda cfg, name, path: pinned.append((name, str(path)))
    )

    assert await pod_trust.prepare_provision("wt") is None
    assert pinned == [("wt", str(fleet["wt"]))]
    assert not prov.venv_bin(fleet["wt"]).exists()


def test_an_upgraded_host_gets_no_empty_baseline_at_start(fleet):
    """With Dev Fleet already on, the start leaves the record to adoption."""
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    _grant(fleet["home"])
    pod_trust.mark_fresh_baseline()

    assert not (fleet["home"] / "host-exec-grants" / "dev-fleet.pod-trust.json").exists()


@_POSIX_ONLY
@pytest.mark.asyncio
async def test_clearing_never_follows_a_link_out_of_the_venv(fleet, tmp_path):
    """A directory link inside the venv must not let cleanup delete a file outside."""
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "security_policy.json"
    victim.write_text("{}", encoding="utf-8")
    venv = fleet["wt"] / ".venv"
    (venv / "evil").symlink_to(outside)
    py = prov.venv_bin_dir(fleet["wt"]) / "python"
    py.unlink()
    py.symlink_to("../evil/security_policy.json")

    assert await pod_trust.prepare_provision("wt") is None

    assert victim.read_text(encoding="utf-8") == "{}"
    assert not py.is_symlink() and not py.exists(), "the bin-level link itself is cleared"


@_POSIX_ONLY
@pytest.mark.asyncio
async def test_a_linked_venv_directory_is_refused_not_followed(fleet, tmp_path):
    from kiro_crew.apps.builtins.dev_fleet import pod_trust

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "pyvenv.cfg").write_text("keep", encoding="utf-8")
    venv = fleet["wt"] / ".venv"
    venv.rename(fleet["wt"] / "old-venv")
    venv.symlink_to(elsewhere)

    refusal = await pod_trust.prepare_provision("wt")

    assert refusal is not None and "cannot clear" in refusal
    assert (elsewhere / "pyvenv.cfg").read_text(encoding="utf-8") == "keep"
