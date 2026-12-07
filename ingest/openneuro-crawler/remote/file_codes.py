"""
remote/file_codes.py
--------------------
Data types, suffixes, task names and diagnoses as the vocabulary's standard codes.

BIDS-SQL stores what the files say: datatype 'func', suffix 'bold', task
'rest', diagnosis 'hc'. The search compares standard codes ('functional_mri',
'fmri_bold', 'resting_state', 'healthy_control'), so this rewrites each value
the vocabulary lists to the standard code of its entry in
backend/vocabulary/lists/value_mappings.yaml (the sections named in COLUMNS).

The rules are those of the one-off DB Preprocessing/Normalize_DB/
apply_canonical_codes.py, which coded the catalogue before the crawler
existed (removed in fdf4ec1):
  - an entry is any mapping with a `standard_code`, at any depth of the
    section; its `codes` are the values it rewrites;
  - values match ignoring case, and a spelling that differs from its code
    only in case ('MP2RAGE' for 'mp2rage') is rewritten too;
  - a value listed under two entries goes to the first;
  - a value the vocabulary does not list stays as typed.
`dataset_codes` (spellings that mean the code only in named datasets) are not
applied: they were written for datasets already coded.

A crawl writes the typed values again; post_crawl.py runs this first after
each cycle, before the steps that summarise the file table.

    python -m remote.file_codes ds004504           # dry run: counts per column
    python -m remote.file_codes ds004504 --apply   # write
"""

from __future__ import annotations

import asyncio
import logging
import sys
from functools import lru_cache
from typing import Any, Dict, Iterator, List, NamedTuple, Sequence

from remote.participant_codes import _vocabulary

log = logging.getLogger(__name__)


class Column(NamedTuple):
    section: str   # of value_mappings.yaml
    table: str
    column: str


COLUMNS = (
    Column("datatype", "bids_objects", "datatype"),
    Column("suffix", "bids_objects", "suffix"),
    Column("task", "bids_objects", "task"),
    Column("diagnosis", "bids_participants", "diagnosis"),
)

# Keys of an entry that hold values, not child entries.
_ENTRY_KEYS = {"label", "description", "codes", "synonyms", "standard_code",
               "extra_codes", "dataset_codes"}


def _entries(node: Any) -> Iterator[dict]:
    """Every mapping with a standard_code under *node*, in file order."""
    if not isinstance(node, dict):
        return
    if "standard_code" in node:
        yield node
    for key, child in node.items():
        if key not in _ENTRY_KEYS and isinstance(child, dict):
            yield from _entries(child)


def rewrites_of(section: Any) -> Dict[str, str]:
    """{value in lower case: standard code} for the values a section's
    entries list. A value equal to its code ignoring case stays in: the
    statements skip rows that already hold the code exactly."""
    table: Dict[str, str] = {}
    for entry in _entries(section):
        code = str(entry["standard_code"])
        for value in entry.get("codes") or ():
            table.setdefault(str(value).lower(), code)
    return table


@lru_cache(maxsize=None)
def rewrites(section: str) -> Dict[str, str]:
    return rewrites_of(_vocabulary().get(section))


# {table} and {column} come from COLUMNS, never from outside.
_WRITE = """
UPDATE {table} t SET {column} = m.code
FROM unnest(CAST(:raw AS text[]), CAST(:code AS text[])) AS m(raw, code),
     bids_datasets d
WHERE d.id = t.dataset_id AND d.accession_id = ANY(:acc)
  AND lower(t.{column}) = m.raw AND t.{column} IS DISTINCT FROM m.code
"""
_COUNT = """
SELECT count(*)
FROM {table} t JOIN bids_datasets d ON d.id = t.dataset_id,
     unnest(CAST(:raw AS text[]), CAST(:code AS text[])) AS m(raw, code)
WHERE d.accession_id = ANY(:acc)
  AND lower(t.{column}) = m.raw AND t.{column} IS DISTINCT FROM m.code
"""


async def run(conn, accessions: Sequence[str], apply: bool = False,
              columns: Sequence[Column] = COLUMNS) -> Dict[str, int]:
    """{column: rows rewritten (or that would be, without *apply*)} for the
    datasets of *accessions*."""
    from sqlalchemy import text

    accessions = [a for a in accessions if a]
    counts: Dict[str, int] = {}
    if not accessions:
        return counts
    for col in columns:
        table = rewrites(col.section)
        raw: List[str] = list(table)
        params = {"acc": accessions, "raw": raw, "code": [table[r] for r in raw]}
        sql = (_WRITE if apply else _COUNT).format(table=col.table, column=col.column)
        result = await conn.execute(text(sql), params)
        counts[col.column] = result.rowcount if apply else int(result.scalar() or 0)
    return counts


async def _main(argv: List[str]) -> int:
    from db.db import engine

    apply = "--apply" in argv
    accessions = [a for a in argv if not a.startswith("--")]
    if not accessions:
        print(__doc__)
        return 2
    async with engine.begin() as conn:
        counts = await run(conn, accessions, apply=apply)
    print(("rewritten: " if apply else "would rewrite: ") + str(counts))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(asyncio.run(_main(sys.argv[1:])))
