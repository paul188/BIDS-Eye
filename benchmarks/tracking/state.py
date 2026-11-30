"""Read the code and database state a run is measured against."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from .schema import CodeState, DatabaseState

if TYPE_CHECKING:
    from sqlalchemy.engine import Connection

REPO = Path(__file__).resolve().parents[2]


class StateError(RuntimeError):
    """The code or database state could not be read."""


def _git(root: Path, *args: str) -> str:
    try:
        done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise StateError(f"git {' '.join(args)} failed in {root}: {exc}") from exc
    return done.stdout


def code_state(root: Path = REPO) -> CodeState:
    """HEAD, and the tracked files that differ from it.

    Untracked files do not count: the shared tree always has some (notes,
    logs). A new module that is not added yet is therefore not seen.
    """
    commit = _git(root, "rev-parse", "HEAD").strip()
    changed = tuple(sorted(line[3:] for line in
                           _git(root, "status", "--porcelain", "--untracked-files=no").splitlines()))
    diff = hashlib.sha256(_git(root, "diff", "HEAD").encode()).hexdigest() if changed else None
    return CodeState(commit=commit, dirty=bool(changed), changed=changed, diff_sha256=diff)


_DATABASE_SQL = """
SELECT count(*),
       max(files_indexed_at),
       md5(coalesce(string_agg(coalesce(accession_id, id::text) || '@' || coalesce(snapshot_tag, ''),
                               ',' ORDER BY coalesce(accession_id, id::text)), ''))
FROM bids_datasets
"""


def database_state(connection: "Connection") -> DatabaseState:
    """The catalogue behind *connection* (a sync SQLAlchemy connection;
    from async code: ``await conn.run_sync(database_state)``)."""
    from sqlalchemy import text
    from sqlalchemy.exc import SQLAlchemyError

    try:
        datasets, last_indexed, fingerprint = connection.execute(text(_DATABASE_SQL)).one()
    except SQLAlchemyError as exc:
        raise StateError(f"could not read bids_datasets: {exc}") from exc
    return DatabaseState(revision=_revision(connection), datasets=datasets,
                         last_indexed=last_indexed.isoformat() if last_indexed else None,
                         fingerprint=fingerprint)


def _revision(connection: "Connection") -> Optional[str]:
    from sqlalchemy import text
    from sqlalchemy.exc import SQLAlchemyError

    # A savepoint, so a database without Alembic leaves the transaction usable.
    try:
        with connection.begin_nested():
            return connection.execute(text("SELECT version_num FROM alembic_version")).scalar()
    except SQLAlchemyError:
        return None
