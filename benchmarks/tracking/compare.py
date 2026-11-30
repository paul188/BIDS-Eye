"""Compare a run with an earlier one, case by case.

A total can stay the same while cases trade places ("fixed 3, broke 3"); the
item rows show which. Only cases with the same id and the same expected
answer are compared; a case whose gold answer changed is listed apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Tuple

from .schema import Item, Run


@dataclass(frozen=True)
class Comparison:
    baseline: Optional[Run]
    broken: Tuple[str, ...] = ()        # ok before, not ok now
    fixed: Tuple[str, ...] = ()         # not ok before, ok now
    lower: Tuple[str, ...] = ()         # same verdict, lower score
    higher: Tuple[str, ...] = ()        # same verdict, higher score
    other_result: Tuple[str, ...] = ()  # same verdict and score, another result
    new: Tuple[str, ...] = ()           # not in the baseline
    gone: Tuple[str, ...] = ()          # only in the baseline
    gold_changed: Tuple[str, ...] = ()  # expected answer differs: not compared
    notes: Tuple[str, ...] = field(default=())

    @property
    def regressed(self) -> bool:
        """A case went from right to wrong, or its score dropped."""
        return bool(self.broken or self.lower)

    def summary(self) -> str:
        if self.baseline is None:
            return "no baseline" + "".join(f"; {n}" for n in self.notes)
        parts = [f"against {self.baseline.run_id} ({self.baseline.code.commit[:9]})"]
        for name in ("broken", "fixed", "lower", "higher", "other_result", "new", "gone",
                     "gold_changed"):
            ids = getattr(self, name)
            if ids:
                shown = ", ".join(ids[:5]) + (f" … +{len(ids) - 5}" if len(ids) > 5 else "")
                parts.append(f"{name.replace('_', ' ')} {len(ids)}: {shown}")
        if len(parts) == 1:
            parts.append("no case changed")
        parts.extend(self.notes)
        return "; ".join(parts)


def compare(baseline: Optional[Run], before: Iterable[Item], now: Iterable[Item],
            notes: Tuple[str, ...] = ()) -> Comparison:
    if baseline is None:
        return Comparison(None, notes=notes)
    old = {item.id: item for item in before}
    new = {item.id: item for item in now}
    lists: dict = {k: [] for k in ("broken", "fixed", "lower", "higher", "other_result",
                                   "gold_changed")}
    for item_id in sorted(old.keys() & new.keys()):
        a, b = old[item_id], new[item_id]
        if a.expected != b.expected:
            lists["gold_changed"].append(item_id)
        elif a.ok and not b.ok:
            lists["broken"].append(item_id)
        elif b.ok and not a.ok:
            lists["fixed"].append(item_id)
        elif a.score is not None and b.score is not None and a.score != b.score:
            lists["lower" if b.score < a.score else "higher"].append(item_id)
        elif a.result != b.result:
            lists["other_result"].append(item_id)
    return Comparison(
        baseline,
        new=tuple(sorted(new.keys() - old.keys())),
        gone=tuple(sorted(old.keys() - new.keys())),
        notes=notes,
        **{k: tuple(v) for k, v in lists.items()},
    )
