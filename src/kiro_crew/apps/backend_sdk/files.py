"""File helpers with the gateway's own refusals: the path gate, no-follow reads, atomic writes.

The gateway's owner-only creation helpers (an opener, a directory chain, a SQLite
database) and its tolerant JSON read are here too (seam level 22).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kiro_crew import atomic_write as _atomic_write
from kiro_crew import hooks, owner_only_files

#: Raised by :func:`read_bytes_nofollow` when the file is over its byte cap. The
#: gateway's own class, so ``except FileTooLargeError`` catches what it raises.
FileTooLargeError = hooks.FileTooLargeError


def canonical_file_path(path: str) -> str | None:
    """The canonical path of *path*, or ``None`` when the gateway's file path gate refuses it.

    ``kiro_crew.hooks.validate_file_path``, the gate the gateway's own file surfaces
    ask: ``None`` for an empty or unrepresentable path, a Windows UNC path outside
    the trusted roots (refused BEFORE any resolution, because resolving one is
    itself the outbound SMB probe), a Windows link the link screen refuses, and a
    path whose resolved target is on the sensitive-path list. Otherwise the
    ``realpath``, every link followed. Seam level 14 (``_EXPORT_LEVELS``).

    The answer judges a NAME, and what the name points at can change before it is
    opened. Read the bytes through :func:`read_bytes_nofollow` or a
    descriptor-pinned open, never a plain ``open`` of the result. Blocking (it
    resolves the path and asks the sensitive-path list): call it off the event loop.
    """
    # One positional argument: the gate's own default, so no other check is chosen.
    return hooks.validate_file_path(path)


def read_bytes_nofollow(
    path: str,
    *,
    within_root: str | None = None,
    max_bytes: int | None = None,
    within_root_is_canonical: bool = False,
) -> bytes | None:
    """The bytes of *path*, or ``None`` when the gateway's read gate refuses it.

    ``kiro_crew.hooks.safe_read_file_bytes_nolink``: the open refuses a link at
    the final component, then the opened descriptor is checked, so the inode that
    is validated is the inode that is read. ``None`` for a sensitive path, a
    hardlinked or non-regular file, a descriptor whose real path escapes
    *within_root* (or cannot be determined), or an unreadable file. Over
    *max_bytes* (the gateway's general cap when ``None``) it raises
    :data:`FileTooLargeError`. ``within_root_is_canonical`` keeps an
    already-resolved root literal, so replacing that directory with a link cannot
    redefine it.
    """
    return hooks.safe_read_file_bytes_nolink(
        path,
        within_root,
        max_bytes=max_bytes,
        within_root_is_canonical=within_root_is_canonical,
    )


def atomic_write(
    path: Path | str,
    content: str | bytes,
    *,
    fsync: bool = False,
    mode: int | None = None,
    newline: str | None = None,
    restrict_to_owner: bool = False,
) -> None:
    """Write *content* to *path* through a unique temp file and one rename.

    ``kiro_crew.atomic_write.atomic_write``: a reader sees the old file or the new
    one, never a torn write, and a failed write leaves no temp behind. *mode*
    sets the new file's permission bits; ``restrict_to_owner`` makes it owner-only
    on every platform and raises when that cannot be applied.
    """
    _atomic_write.atomic_write(
        path,
        content,
        fsync=fsync,
        mode=mode,
        newline=newline,
        restrict_to_owner=restrict_to_owner,
    )


def ensure_owner_only_dir(path: str | os.PathLike[str]) -> None:
    """``mkdir -p`` that is owner-only (``0700``) inside the data home.

    ``kiro_crew.owner_only_files.ensure_directory``: outside the data home it is a
    plain ``mkdir -p``, so a user's own directory never gets a mode it did not ask
    for.
    """
    owner_only_files.ensure_directory(path)


def mkdirs_owner_only(path: str | os.PathLike[str]) -> None:
    """``mkdir -p`` where every directory it creates is ``0700``, wherever it is (level 22).

    ``kiro_crew.owner_only_files.mkdirs_owner_only``, looked up at call time.
    ``os.makedirs`` applies its mode to the last component only, so a fresh
    ``a/b/c`` gets an owner-only leaf under readable parents; this creates each
    missing component owner-only. An existing directory is left as it is. Raises
    like ``Path.mkdir(parents=True, exist_ok=True)``. On Windows it is a plain
    ``mkdir -p``, since a ``0o700`` mode there cuts the folder off from the data
    home's inherited owner grant.
    """
    owner_only_files.mkdirs_owner_only(path)


def owner_only_opener_for(path: str | os.PathLike[str]) -> Callable[[str, int], int] | None:
    """An ``opener`` that creates *path* ``0600``, or ``None`` outside the data home (level 22).

    ``kiro_crew.owner_only_files.owner_only_opener_for``, looked up at call time, for
    ``open(path, "a", opener=owner_only_opener_for(path))``: inside the data home a
    new file is born owner-only and a link at the final name raises ``OSError``;
    anywhere else the answer is ``None``, which is ``open``'s own default, so a
    file outside the home is created exactly as a plain ``open`` creates it.
    """
    return owner_only_files.owner_only_opener_for(path)


def prepare_owner_only_sqlite(db_path: str | os.PathLike[str]) -> None:
    """Make SQLite open *db_path* owner-only; call it right before ``connect`` (level 22).

    ``kiro_crew.owner_only_files.prepare_owner_only_sqlite``, looked up at call time.
    A missing database is created empty and ``0600``, so SQLite gives the database and
    every sidecar it creates (``-wal``, ``-shm``, ``-journal``) the owner-only mode;
    an existing one and its sidecars lose their group and other bits. A link at the
    name, a ``..`` component and an in-memory or URI name are left alone. It creates
    the file, so do not call it for a read-only open. Never raises; a no-op on
    Windows.
    """
    owner_only_files.prepare_owner_only_sqlite(db_path)


def read_json_or(
    path: Path | str,
    default: Any,
    *,
    logger: logging.Logger,
    what: str | None = None,
) -> Any:
    """``json.loads`` a small file, or *default*, with one warning on a read fault (level 22).

    ``kiro_crew.atomic_write.read_json_or``, looked up at call time. An absent file and
    a malformed one answer *default* silently. Any other ``OSError`` answers *default*
    and logs one warning on *logger*, naming the exception class and *what* (a short,
    non-sensitive noun for the document), never the path or the bytes. The read
    retries the Windows sharing-violation window first, off the event loop only.
    """
    return _atomic_write.read_json_or(path, default, logger=logger, what=what)
