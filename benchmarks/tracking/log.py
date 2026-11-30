"""The run log: runs.jsonl, one run record per line, and items/<run_id>.jsonl.

Append only. The item file is written before the run line, so a run in the
log always has its items.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator, List, Optional

from .schema import Item, Run, item_from_json, item_to_json

RUNS = Path(__file__).resolve().parents[1] / "runs"


class RunLog:
    def __init__(self, root: Path = RUNS) -> None:
        self.root = Path(root)

    @property
    def runs_file(self) -> Path:
        return self.root / "runs.jsonl"

    def items_file(self, run_id: str) -> Path:
        return self.root / "items" / f"{run_id}.jsonl"

    def append(self, run: Run, items: Iterable[Item]) -> None:
        path = self.items_file(run.run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as out:   # a run id is written once
            for item in items:
                out.write(json.dumps(item_to_json(item), ensure_ascii=False) + "\n")
        with self.runs_file.open("a") as out:
            out.write(json.dumps(run.to_json(), ensure_ascii=False) + "\n")

    def runs(self, component: Optional[str] = None) -> Iterator[Run]:
        """Runs in the order they were logged."""
        if not self.runs_file.exists():
            return
        with self.runs_file.open() as lines:
            for line in lines:
                if line.strip():
                    run = Run.from_json(json.loads(line))
                    if component is None or run.component == component:
                        yield run

    def has_items(self, run_id: str) -> bool:
        return self.items_file(run_id).exists()

    def baseline(self, run: Run) -> Optional[Run]:
        """The latest logged run *run* can be compared with case by case: same
        component, split, switches and model, and its item rows at hand (they
        are not in git, so a fresh checkout has none)."""
        def same(old: Run) -> bool:
            return (old.run_id != run.run_id and old.data.split == run.data.split
                    and dict(old.switches) == dict(run.switches) and _model(old) == _model(run))
        found = None
        for old in self.runs(run.component):
            if same(old) and self.has_items(old.run_id):
                found = old
        return found

    def items(self, run_id: str) -> List[Item]:
        with self.items_file(run_id).open() as lines:
            return [item_from_json(json.loads(line)) for line in lines if line.strip()]


def _model(run: Run) -> Optional[tuple]:
    return (run.llm.mode, run.llm.model, run.llm.prompt_version) if run.llm else None
