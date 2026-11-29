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

    def items(self, run_id: str) -> List[Item]:
        with self.items_file(run_id).open() as lines:
            return [item_from_json(json.loads(line)) for line in lines if line.strip()]
