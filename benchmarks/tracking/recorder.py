"""Collect one benchmark run: pick the split's cases, take the item rows,
build the run record, compare it with the baseline and, when asked, log it.

    rec = Recorder("word_forms.lookup", data=QUESTIONS, split=Split.DEV,
                   splitter=HashSplit(salt="word_forms.questions"))
    for question in rec.select(questions, key=lambda q: q["id"]):
        rec.add(Item(question["id"], ok=..., result=..., expected=...))
    outcome = rec.finish({"found": 0.98})
    if outcome.comparison.regressed:          # a case broke or scored lower
        pytest.fail(outcome.comparison.summary(), pytrace=False)

benchmarks/conftest.py hands a test one of these through the ``record``
fixture, set from the command line (--split, --record, --label).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, List, Mapping, Optional, TypeVar

from .compare import Comparison, compare
from .log import RunLog
from .schema import CodeState, DatabaseState, DataState, HashSplit, Item, LlmState, Run, Split, file_sha256
from .state import REPO, code_state

T = TypeVar("T")


@dataclass(frozen=True)
class Outcome:
    run: Run
    comparison: Comparison
    logged: bool


class Recorder:
    def __init__(self, component: str, *, data: Path, split: Split, splitter: HashSplit,
                 log: Optional[RunLog] = None, keep: bool = False, label: Optional[str] = None,
                 switches: Optional[Mapping[str, Any]] = None, llm: Optional[LlmState] = None,
                 database: Optional[DatabaseState] = None, code: Optional[CodeState] = None,
                 root: Path = REPO) -> None:
        self.component = component
        self.data = Path(data)
        self.split = split
        self.splitter = splitter
        self.log = log or RunLog()
        self.keep = keep
        self.label = label
        self.switches = dict(switches or {})
        self.llm = llm
        self.database = database
        self.code = code   # given when the run happened elsewhere (the server); else this checkout
        self.root = root
        self.items: List[Item] = []
        self.outcome: Optional[Outcome] = None
        self._started = _now()

    def select(self, cases: Iterable[T], key: Callable[[T], str]) -> List[T]:
        """The cases of this run's split. Split by the case's id, so the rows
        a case gives (several per question, say) stay together."""
        return [case for case in cases if self.splitter.of(key(case)) is self.split]

    def add(self, item: Item) -> None:
        self.items.append(item)

    def finish(self, metrics: Mapping[str, float]) -> Outcome:
        if self.outcome is not None:
            raise RuntimeError(f"{self.component}: run already finished")
        seen = set()
        for item in self.items:
            if item.id in seen:
                raise ValueError(f"{self.component}: item id {item.id!r} given twice")
            seen.add(item.id)
        run = Run(
            component=self.component,
            code=self.code or code_state(self.root),
            data=DataState(path=_relative(self.data, self.root), sha256=file_sha256(self.data),
                           split=self.split, items=len(self.items)),
            metrics=dict(metrics),
            started=self._started,
            finished=_now(),
            items=len(self.items),
            items_ok=sum(item.ok for item in self.items),
            database=self.database,
            llm=self.llm,
            switches=self.switches,
            label=self.label,
        )
        baseline = self.log.baseline(run)
        notes = []
        if baseline is not None and baseline.data.sha256 != run.data.sha256:
            notes.append("gold file changed since the baseline")
        if baseline is not None and _catalogue(baseline) != _catalogue(run):
            notes.append("catalogue changed since the baseline")
        comparison = compare(baseline, self.log.items(baseline.run_id) if baseline else (),
                             self.items, tuple(notes))
        if self.keep:
            self.log.append(run, self.items)
        self.outcome = Outcome(run, comparison, self.keep)
        return self.outcome


def _catalogue(run: Run) -> Optional[str]:
    return run.database.fingerprint if run.database else None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)
