"""
search_pipeline/compile/filter_refs.py
--------------------------------------
The SQL model's filter_line('F2') calls, replaced by the conditions of the
filter lines they name (preprocess/filters.py, Filters.named).

With switch FILTER_REFS the SQL model sees each resolved filter line by a
name instead of its SQL, and writes filter_line('F2') where the condition
belongs. Copying the SQL by hand went wrong: codes misspelt or invented
(value_check.py), parts of a line left out. This is the rewriter's first step
(sql_rewriter.py), so every later step sees what an exact copy would have
given.

A name no line has is taken out of the query: left out of an AND or an OR
(the other side decides), with its NOT if it has one. A query that copies the
SQL instead of naming the line passes unchanged.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional

from sqlglot import exp

from preprocess.filters import REFERENCE_FUNCTION, Filters
from services import sql_tree

log = logging.getLogger(__name__)

_CALL_RE = re.compile(rf"\b{REFERENCE_FUNCTION}\s*\(\s*'([^']*)'\s*\)", re.IGNORECASE)


@dataclass
class Expanded:
    """The SQL with each named line's condition in place, and what was named."""
    sql: str
    used: List[str] = field(default_factory=list)       # names replaced, in order
    unknown: List[str] = field(default_factory=list)    # names no line has: taken out
    unused: List[str] = field(default_factory=list)     # lines the SQL did not name


def expand(sql: str, filters: Optional[Filters]) -> Expanded:
    """*sql* with every filter_line('Fn') replaced by ( <condition of Fn> )."""
    if not _CALL_RE.search(sql):
        return Expanded(sql=sql)
    named = (filters or Filters()).named()
    used: List[str] = []
    unknown: List[str] = []

    def condition(match: "re.Match[str]") -> str:
        name = match.group(1).strip().upper()
        line = named.get(name)
        if line is None:
            unknown.append(name)
            return match.group(0)
        used.append(name)
        return f"({line.sql()})"

    sql = _CALL_RE.sub(condition, sql)
    if unknown:
        sql = _without_unknown_calls(sql)
    unused = [name for name in named if name not in used]
    result = Expanded(sql=sql, used=list(dict.fromkeys(used)), unknown=list(dict.fromkeys(unknown)),
                      unused=unused)
    log.info("filter lines named: %s; unknown names taken out: %s; lines not named: %s",
             ", ".join(result.used) or "none", ", ".join(result.unknown) or "none",
             ", ".join(result.unused) or "none")
    return result


def _without_unknown_calls(sql: str) -> str:
    """*sql* without the filter_line() calls still in it (names no line has)."""
    tree = sql_tree.parse(sql)
    if tree is None:     # unreadable: the query guard refuses it later
        return sql
    calls = [node for node in tree.find_all(exp.Anonymous)
             if str(node.this).lower() == REFERENCE_FUNCTION]
    for call in calls:
        _take_out(call)
    return tree.sql(dialect="postgres")


def _take_out(call: Any) -> None:
    """Remove the condition *call* stands for, with the parentheses and NOTs
    around it: the AND or OR it stands in keeps its other side, a WHERE or
    HAVING of it alone goes; anywhere else it becomes TRUE."""
    target = call
    while isinstance(target.parent, (exp.Paren, exp.Not)):
        target = target.parent
    parent = target.parent
    if isinstance(parent, (exp.And, exp.Or)):
        parent.replace(parent.right if parent.left is target else parent.left)
    elif isinstance(parent, (exp.Where, exp.Having)):
        parent.pop()
    else:
        target.replace(exp.true())
