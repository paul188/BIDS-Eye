"""One format for every benchmark run: a run record and its item rows.

A run scores one component on one split of one dataset. The run record says
what was measured (code, data, database, model) and the totals; the item rows
say what each case gave, so two runs can be compared case by case.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

SCHEMA_VERSION = 1


class SchemaError(ValueError):
    """A log line this code cannot read."""


class Split(str, Enum):
    """dev: look at it while building. validation: tune against it.
    test: score rarely, each run logged."""

    DEV = "dev"
    VALIDATION = "validation"
    TEST = "test"


class LlmMode(str, Enum):
    """LIVE: the model was called. REPLAYED: answers came from a recording."""

    LIVE = "live"
    REPLAYED = "replayed"


@dataclass(frozen=True)
class HashSplit:
    """Split by a hash of the item id: adding items never moves old ones.

    Shares in percent; *salt* gives a dataset its own assignment.
    """

    dev: int = 60
    validation: int = 20
    test: int = 20
    salt: str = ""

    def __post_init__(self) -> None:
        if self.dev + self.validation + self.test != 100 or min(self.dev, self.validation, self.test) < 0:
            raise ValueError(f"split shares must be >= 0 and add up to 100: {self}")

    def of(self, item_id: str) -> Split:
        bucket = int(hashlib.sha256(f"{self.salt}:{item_id}".encode()).hexdigest(), 16) % 100
        if bucket < self.dev:
            return Split.DEV
        if bucket < self.dev + self.validation:
            return Split.VALIDATION
        return Split.TEST


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class CodeState:
    """The commit, and whether the tree had changes it does not contain."""

    commit: str
    dirty: bool
    changed: Tuple[str, ...] = ()      # tracked files that differ from the commit
    diff_sha256: Optional[str] = None  # tells two dirty runs apart


@dataclass(frozen=True)
class DataState:
    """The gold file and the split that was scored."""

    path: str          # relative to the repository root
    sha256: str
    split: Split
    items: int         # items of that split


@dataclass(frozen=True)
class DatabaseState:
    """The catalogue a run searched; a score can change with a new crawl."""

    revision: Optional[str]          # Alembic revision
    datasets: int
    last_indexed: Optional[str]      # latest files_indexed_at, ISO
    fingerprint: str                 # hash of every dataset's accession and snapshot


@dataclass(frozen=True)
class Recording:
    path: str
    sha256: str


@dataclass(frozen=True)
class LlmState:
    mode: LlmMode
    model: str
    prompt_version: Optional[str] = None
    recording: Optional[Recording] = None   # set when mode is REPLAYED


@dataclass(frozen=True)
class Item:
    """One case of a run. ok is the verdict; score the partial result
    ("found 7 of 9" → 0.78) where a case is not yes or no."""

    id: str
    ok: bool
    result: Any = None
    expected: Any = None
    score: Optional[float] = None


def new_run_id(now: Optional[datetime] = None) -> str:
    now = now or datetime.now(timezone.utc)
    return f"{now:%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"


@dataclass(frozen=True)
class Run:
    component: str
    code: CodeState
    data: DataState
    metrics: Mapping[str, float]
    started: str
    finished: str
    items: int
    items_ok: int
    run_id: str = field(default_factory=new_run_id)
    database: Optional[DatabaseState] = None
    llm: Optional[LlmState] = None
    switches: Mapping[str, Any] = field(default_factory=dict)
    label: Optional[str] = None
    schema_version: int = SCHEMA_VERSION

    def to_json(self) -> Dict[str, Any]:
        return _plain(asdict(self))

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "Run":
        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise SchemaError(f"run {data.get('run_id')!r}: schema version {version!r}, "
                              f"this code reads {SCHEMA_VERSION}")
        try:
            values = dict(data)
            values["code"] = CodeState(**{**data["code"], "changed": tuple(data["code"]["changed"])})
            values["data"] = DataState(**{**data["data"], "split": Split(data["data"]["split"])})
            if data.get("database") is not None:
                values["database"] = DatabaseState(**data["database"])
            if data.get("llm") is not None:
                llm = dict(data["llm"])
                llm["mode"] = LlmMode(llm["mode"])
                if llm.get("recording") is not None:
                    llm["recording"] = Recording(**llm["recording"])
                values["llm"] = LlmState(**llm)
            return cls(**values)
        except (KeyError, TypeError, ValueError) as exc:
            raise SchemaError(f"run {data.get('run_id')!r}: {exc}") from exc


def item_to_json(item: Item) -> Dict[str, Any]:
    return _plain(asdict(item))


def item_from_json(data: Mapping[str, Any]) -> Item:
    try:
        return Item(**data)
    except TypeError as exc:
        raise SchemaError(f"item {data.get('id')!r}: {exc}") from exc


def _plain(value: Any) -> Any:
    """Enums as their values, tuples as lists: what json.dumps writes."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value
