"""Which checkout and which venv a Dev Fleet pod start may boot.

A pod runs its worktree's ``.venv/bin/kirocrew`` outside the agent sandbox. So every
Dev Fleet start (the dashboard's Up and Restart, the agent ``pod_up`` and
``pod_restart`` tools) passes :func:`start_refusal` first, which asks two things:

* Is the main checkout one the owner registered? A checkout set by
  ``KIROCREW_DEVFLEET_REPO`` or ``dev_fleet.repo_path`` is registered by the owner's
  own setting, and the checkout this gateway runs from is too. A checkout Dev Fleet
  only DISCOVERED is registered when the gateway recorded it (see below).
* Was the worktree's venv built by Dev Fleet's own Provision? Its identity is
  recorded when a Provision run succeeds and compared at start.

Both records live in one file under the sealed ``host-exec-grants/`` crew-home
directory (``apps/host_exec_grants.py``): read-only in every sandbox, including the
Dev Fleet backend's, and written only by the gateway process. App names are kebab
case, so the dotted file name never reads as an app's grant marker.

Recording happens in the gateway on three paths: a Provision the gateway runs (the
``pod_provision_start`` tool), the owner's dashboard after a Provision the backend ran
(``POST /api/apps/dev-fleet/pod-venv-record``, owner-only), and once, when the file
does not exist yet, :func:`adopt_existing` records the checkout and the venvs already
on disk so an upgraded install keeps working with nothing to do.

shortcut: the check runs at start; a file swapped inside the worktree after it, or
code the worktree's editable install imports, is not covered. That code is
agent-writable by design (the app's own description says so). A boot-time check would
need the unit to exec a trusted launcher instead of the worktree's binary.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import stat
import sys
import threading
from pathlib import Path
from typing import Any

from kiro_crew import platform_compat
from kiro_crew.apps.builtins.dev_fleet import repository, runtime
from kiro_crew.apps.host_exec_grants import GRANTS_LEAF, host_exec_granted
from kiro_crew.atomic_write import atomic_write
from kiro_crew.config.paths import config_dir
from kiro_crew.executors import subprocess_executor
from kiro_crew.pod import provision as prov

logger = logging.getLogger("kirocrew.app.dev-fleet.pod-trust")

APP_NAME = "dev-fleet"
_STORE_NAME = f"{APP_NAME}.pod-trust.json"
#: One writer process (the gateway), several threads: provision callbacks, the owner
#: route and adoption may land together, and each is a read-modify-write.
_WRITE_LOCK = threading.Lock()


def _store_path() -> Path:
    return config_dir() / GRANTS_LEAF / _STORE_NAME


def _read_store() -> dict[str, Any] | None:
    """The record, ``{}`` when it is unreadable, or None when there is none yet."""
    try:
        raw = _store_path().read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError:
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _write_store(data: dict[str, Any]) -> None:
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(data, sort_keys=True, indent=1))


def _real(path: str) -> str:
    return os.path.realpath(path)


#: Largest file the identity reads. The files it hashes are a script, a small config
#: and an interpreter launcher; anything bigger is refused unread, because the
#: worktree that owns it is agent-writable and the gateway must not read it whole.
_MAX_IDENTITY_FILE = 64 * 1024 * 1024


#: Links followed inside the venv before the identity gives up on a chain.
_MAX_LINK_HOPS = 8


def _digest(path: Path, head: list[bytes] | None = None) -> str:
    """SHA-256 of the regular file at *path*; *head*, when given, receives its first chunk.

    Opened non-blocking and checked as a regular file before any read, so a FIFO or
    device planted in the agent-writable worktree is refused instead of stalling an
    executor thread.
    """
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"{path} is not a regular file")
        # The size check refuses a big file unread; the count still bounds one that grows.
        if st.st_size > _MAX_IDENTITY_FILE:
            raise OSError(f"{path} is too large to be a venv launcher")
        h = hashlib.sha256()
        read = 0
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            if head is not None and not read:
                head.append(chunk)
            read += len(chunk)
            if read > _MAX_IDENTITY_FILE:
                raise OSError(f"{path} is too large to be a venv launcher")
            h.update(chunk)
    return h.hexdigest()


def _within(path: Path, real_venv: str) -> bool:
    """Whether *path*'s directory, with every link in it resolved, is in the venv.

    Lexical checks are not enough: the venv is agent-writable, so a directory inside
    it can be a link to anywhere. The leaf itself is not resolved here; a caller that
    follows it checks the next hop the same way.
    """
    here = os.path.realpath(path.parent)
    return here == real_venv or here.startswith(real_venv + os.sep)


def _interpreter(start: Path, real_venv: str, files: list[Path]) -> list[str]:
    """Identity parts of the interpreter at *start*: each link's text while the chain
    stays inside the venv, then the bytes of a file inside it. A link that leaves the
    venv ends the chain by its text alone, so a patch update of the system or
    Homebrew Python behind it does not void the identity. *files* receives every
    path inside the venv the chain passed through.
    """
    parts: list[str] = []
    path = start
    for _ in range(_MAX_LINK_HOPS):
        files.append(path)
        if not path.is_symlink():
            parts.append(_digest(path))
            return parts
        text = os.readlink(path)
        parts.append("link:" + text)
        nxt = Path(text) if os.path.isabs(text) else path.parent / text
        if not _within(nxt, real_venv):
            return parts
        path = nxt
    raise OSError(f"{start} links on too far inside the venv")


def _shebang(head: list[bytes]) -> Path | None:
    first = head[0].split(b"\n", 1)[0] if head else b""
    if not first.startswith(b"#!"):
        return None
    words = first[2:].strip().split()
    return Path(os.fsdecode(words[0])) if words else None


def _identity(checkout: str) -> tuple[str | None, list[Path]]:
    """:func:`venv_identity`, and the venv files it covers (for clearing)."""
    root = Path(checkout)
    venv = root / ".venv"
    real_venv = os.path.realpath(venv)
    entry = prov.venv_bin(root)
    cfg = venv / "pyvenv.cfg"
    py = prov.venv_bin_dir(root) / ("python.exe" if platform_compat.IS_WINDOWS else "python")
    files = [entry, cfg]
    try:
        head: list[bytes] = []
        parts = [_digest(entry, head), _digest(cfg)]
        parts += _interpreter(py, real_venv, files)
        # The entry point names its interpreter itself; follow that one too when it
        # is another file in the venv (``python3.12``, say).
        named = _shebang(head)
        if named is not None and named != py and _within(named, real_venv):
            parts += _interpreter(named, real_venv, files)
    except OSError:
        return None, files + [py]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest(), files


def venv_identity(checkout: str) -> str | None:
    """A digest of what booting *checkout*'s pod executes first, or None when absent.

    The ``kirocrew`` entry point, ``pyvenv.cfg`` (its ``home`` picks the base
    interpreter), and the venv's ``python`` plus the interpreter the entry point names,
    each followed through its links inside the venv (see :func:`_interpreter`). On
    Windows the copied ``python.exe`` launcher counts by its bytes.
    """
    return _identity(checkout)[0]


def _unlink_at(dir_fd: int, name: str) -> None:
    try:
        os.unlink(name, dir_fd=dir_fd)
    except FileNotFoundError:
        pass


def _unlink_venv_leaves(root: Path, bin_names: set[str]) -> None:
    """Delete ``.venv/pyvenv.cfg`` and *bin_names* in the venv's bin directory, and
    nothing else.

    Names, never paths: each is unlinked in a directory descended from the checkout
    with ``O_NOFOLLOW``, so a link planted for ``.venv`` or its bin directory is
    refused (``ELOOP``) rather than followed out of the worktree, and ``unlink`` never
    follows the leaf. Windows has no ``dir_fd``; there a linked or junctioned
    ``.venv`` or bin directory is refused before deleting by path.
    """
    bin_leaf = prov.venv_bin_dir(root).name
    if os.unlink in os.supports_dir_fd and os.open in os.supports_dir_fd:
        dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        root_fd = os.open(root, dir_flags)
        try:
            try:
                venv_fd = os.open(".venv", dir_flags | os.O_NOFOLLOW, dir_fd=root_fd)
            except FileNotFoundError:
                return
            try:
                _unlink_at(venv_fd, "pyvenv.cfg")
                try:
                    bin_fd = os.open(bin_leaf, dir_flags | os.O_NOFOLLOW, dir_fd=venv_fd)
                except FileNotFoundError:
                    return
                try:
                    for name in bin_names:
                        _unlink_at(bin_fd, name)
                finally:
                    os.close(bin_fd)
            finally:
                os.close(venv_fd)
        finally:
            os.close(root_fd)
        return
    venv = root / ".venv"
    bindir = venv / bin_leaf
    is_junction = getattr(os.path, "isjunction", lambda _p: False)
    for directory in (venv, bindir):
        if os.path.islink(directory) or is_junction(directory):
            raise OSError(f"{directory} is a link; delete it and run Provision again")
    for path in (venv / "pyvenv.cfg", *(bindir / name for name in bin_names)):
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def clear_unrecorded_launcher(checkout: str) -> None:
    """Before a Dev Fleet Provision: delete the venv files the identity covers unless
    they match the record, so the run rebuilds them rather than leaving them as found.

    ``ensure_venv`` skips a venv that looks current, and a Provision that ends with
    exit 0 is recorded, so without this a launcher swapped in after the last
    Provision would be recorded as Provision's own. Only ``pyvenv.cfg`` and names in
    the bin directory are deleted (:func:`_unlink_venv_leaves`); ``python -m venv``
    and the editable install recreate them, and a chain starting there is rebuilt
    from its first link. The venv this process runs from is never touched. Raises
    ``OSError`` when a file cannot be removed, so the caller refuses the run instead
    of recording what is left.
    """
    root = Path(checkout)
    try:
        if Path(sys.prefix).resolve() == (root / ".venv").resolve():
            return
    except OSError:
        return
    store = _read_store() or {}
    venvs = store.get("venvs")
    want = venvs.get(_real(checkout)) if isinstance(venvs, dict) else None
    identity, files = _identity(checkout)
    if want and identity == want:
        return
    bindir = prov.venv_bin_dir(root)
    _unlink_venv_leaves(root, {path.name for path in files if path.parent == bindir})


async def prepare_provision(name: str) -> str | None:
    """Run :func:`clear_unrecorded_launcher` for worktree *name*; why not, or None."""
    target, err = await repository._find_worktree(name)
    if target is None:
        return err or f"unknown worktree: {name!r}"
    # Pin first, so ``pod provision`` builds the checkout cleared here rather than
    # one another worktree's branch resolves the name to.
    cfg = runtime._load_cfg()
    if cfg is not None:
        pin_error = await pin_checked_checkout(cfg, name, target["path"])
        if pin_error:
            return pin_error
    try:
        await asyncio.get_running_loop().run_in_executor(
            subprocess_executor(), clear_unrecorded_launcher, target["path"]
        )
    except OSError as exc:
        return f"cannot clear the old .venv launcher of {name!r}: {exc}"
    return None


def _own_primary_checkout() -> str:
    own = repository._own_source_checkout()
    return repository._resolve_primary_checkout(own) if own else ""


def _checkout_registered(main_repo: str, inferred: bool, store: dict[str, Any]) -> bool:
    if not inferred:
        return True
    real = _real(main_repo)
    recorded = store.get("checkout")
    if isinstance(recorded, str) and recorded and _real(recorded) == real:
        return True
    own = _own_primary_checkout()
    return bool(own) and _real(own) == real


def _refusal_sync(main_repo: str, inferred: bool, name: str, checkout: str) -> str | None:
    store = _read_store() or {}
    if not _checkout_registered(main_repo, inferred, store):
        return (
            f"Can't start {name!r}: Dev Fleet found the checkout {main_repo} "
            "by discovery and it is not one you registered. Set dev_fleet.repo_path "
            "in config.json to it, then start the pod again."
        )
    if not prov.has_venv(Path(checkout)):
        return (
            f"Can't start {name!r}: its .venv is missing or out of date. "
            "Run Provision for it on the Dev Fleet page (or pod_provision_start), "
            "then start it again."
        )
    venvs = store.get("venvs")
    want = venvs.get(_real(checkout)) if isinstance(venvs, dict) else None
    if not want or venv_identity(checkout) != want:
        return (
            f"Can't start {name!r}: its .venv was not built by Dev Fleet's "
            "Provision, or changed after it. Run Provision for it on the Dev Fleet "
            "page (or pod_provision_start), then start it again."
        )
    return None


async def start_refusal(name: str) -> str | None:
    """Why the pod for worktree *name* must not start, or None when it may."""
    target, err = await repository._find_worktree(name)
    if target is None:
        return err or f"unknown worktree: {name!r}"
    return await asyncio.get_running_loop().run_in_executor(
        subprocess_executor(),
        _refusal_sync,
        repository._repo(),
        repository.MAIN_REPO_INFERRED,
        name,
        target["path"],
    )


async def pin_checked_checkout(cfg: Any, name: str, checkout: str) -> str | None:
    """Pin the checkout :func:`start_refusal` checked, so ``pod up`` boots that one.

    With no pin the CLI resolves *name* through ``git worktree list``, where another
    worktree's branch can answer to the same name. Why not, or None.

    shortcut: the pin file sits in the agent-writable pods directory and the pod's
    boot reads it again; rewriting it between this start and a later re-exec is the
    same residual as the worktree's own files (see the module docstring).
    """
    from kiro_crew.pod import runtime as rt

    try:
        await asyncio.get_running_loop().run_in_executor(
            subprocess_executor(), rt.pin_checkout, cfg, name, Path(checkout)
        )
    except (OSError, rt.PodError) as exc:
        return f"cannot pin the checkout of {name!r}: {exc}"
    return None


def _record_venv_sync(checkout: str, expected: str | None) -> str:
    """Record *checkout*'s venv; ``""`` on success, else why not."""
    if not prov.has_venv(Path(checkout)):
        return "has no current .venv to record"
    identity = venv_identity(checkout)
    if identity is None:
        return "has no current .venv to record"
    if expected is not None and identity != expected:
        return "has a .venv that changed after its Provision finished"
    with _WRITE_LOCK:
        store = _read_store() or {}
        venvs = store.get("venvs")
        if not isinstance(venvs, dict):
            venvs = store["venvs"] = {}
        venvs[_real(checkout)] = identity
        try:
            _write_store(store)
        except OSError:
            logger.warning("could not record the provisioned venv of %s", checkout, exc_info=True)
            return "could not be recorded"
    return ""


async def current_identity(name: str) -> str | None:
    """Worktree *name*'s venv identity now, or None. The backend notes it on a run."""
    target, _err = await repository._find_worktree(name)
    if target is None:
        return None
    return await asyncio.get_running_loop().run_in_executor(
        subprocess_executor(), venv_identity, target["path"]
    )


async def record_venv(name: str, expected: str | None = None) -> tuple[bool, str]:
    """Record worktree *name*'s venv as provisioned. GATEWAY ONLY.

    Only a caller that saw a Provision succeed calls this. *expected* is the identity
    seen when that run finished, when the caller is not the process that ran it: the
    venv is recorded only if it still matches, so a file swapped in after the run is
    not certified. ``(False, why)`` when the worktree is unknown, its checkout is
    unregistered, or its venv is missing, stale or changed.
    """
    target, err = await repository._find_worktree(name)
    if target is None:
        return False, err or f"unknown worktree: {name!r}"
    # A first record must not stand in for the baseline: once the file exists,
    # adoption never runs, and the other worktrees' venvs would go unrecorded.
    await adopt_existing()
    loop = asyncio.get_running_loop()
    main_repo, inferred = repository._repo(), repository.MAIN_REPO_INFERRED
    store = await loop.run_in_executor(subprocess_executor(), _read_store)
    registered = await loop.run_in_executor(
        subprocess_executor(), _checkout_registered, main_repo, inferred, store or {}
    )
    if not registered:
        return False, f"the checkout {main_repo} is not registered"
    why = await loop.run_in_executor(
        subprocess_executor(), _record_venv_sync, target["path"], expected
    )
    if why:
        return False, f"{name!r} {why}"
    return True, ""


def mark_fresh_baseline() -> None:
    """At gateway start: with no owner grant yet, write an empty record.

    This is what tells a later first enable from an upgrade, durably. A host that
    starts this version without Dev Fleet on gets the empty record now, so turning
    Dev Fleet on afterwards (from the dashboard or ``kirocrew app enable`` while the
    gateway is stopped) finds a record and adopts nothing already on disk. A host
    that already had Dev Fleet on has the grant and no record, which is the upgrade
    :func:`adopt_existing` is for. Called from ``gateway_routes.register_routes``;
    a stat, and one small write the first time. Never raises.

    shortcut: a host upgraded and then enabled while stopped, before this version's
    gateway ever started, still reads as an upgrade; that first start is the window.
    """
    try:
        if _store_path().exists() or host_exec_granted(APP_NAME):
            return
        with _WRITE_LOCK:
            if _read_store() is None:
                _write_store({"venvs": {}})
    except OSError:
        logger.warning("could not record the Dev Fleet pod trust baseline", exc_info=True)


def _adopt_sync(main_repo: str, paths: list[str]) -> None:
    with _WRITE_LOCK:
        if _read_store() is not None:
            return
        venvs = {}
        for path in paths:
            identity = venv_identity(path)
            if identity is not None:
                venvs[_real(path)] = identity
        try:
            _write_store({"checkout": _real(main_repo), "venvs": venvs})
        except OSError:
            logger.warning("could not record the Dev Fleet pod trust baseline", exc_info=True)


async def adopt_existing() -> None:
    """Record today's checkout and venvs once, so an upgraded install keeps working.

    GATEWAY ONLY. Runs only while Dev Fleet holds its owner-enable grant and no record
    exists yet. A host that started this version before Dev Fleet was turned on
    already has an empty record (:func:`mark_fresh_baseline`), so only an install that
    had Dev Fleet on before the upgrade reaches here, and what the owner already ran
    is adopted. After the first write this is a single stat. Never raises.
    """
    try:
        loop = asyncio.get_running_loop()
        store_exists = await loop.run_in_executor(
            subprocess_executor(), lambda: _store_path().exists()
        )
        if store_exists or not await asyncio.to_thread(host_exec_granted, APP_NAME):
            return
        await repository.ensure_main_repo_discovered()
        main_repo = repository._repo()
        paths = [w["path"] for w in await repository._discover_worktrees()]
        await loop.run_in_executor(subprocess_executor(), _adopt_sync, main_repo, paths)
    except repository.RepoUnavailable:
        return  # no checkout yet; the next call tries again
    except Exception:  # noqa: BLE001 - adoption is best-effort; the start gate decides
        logger.warning("dev-fleet: pod trust adoption skipped", exc_info=True)
