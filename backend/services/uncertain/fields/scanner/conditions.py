"""
services/uncertain/fields/scanner/conditions.py
---------------------------------------------------
How a scanner condition of the generated SQL reads: which sidecar key it
asks of the files, and the parts of each EXISTS on bids_objects (the
sidecar comparison, the file part such as "fMRI files").
"""

from __future__ import annotations

from typing import List, Optional, Tuple

try:  # sqlglot is a backend dependency; keep the module importable without it
    from sqlglot import exp
except ImportError:  # pragma: no cover
    exp = None  # type: ignore[assignment]

from services import asked, sql_tree
from services.schema.tables import objects as _objects
from services.schema.value_types import FIELD_STRENGTH


# Sidecar keys a README states as often as the sidecars do ("acquired on a
# 3T Siemens Prisma"). Of 1,210 datasets with MRI files on 2026-11-18, 299
# record no field strength; 52 of them name one in their text. 26 without a
# recorded manufacturer name it. Echo and repetition times are not here: a
# README states them in too many forms to read reliably.
# Lower case → as stored; both model spellings → the BIDS key.
TEXT_SIDECAR_KEYS = {"magneticfieldstrength": FIELD_STRENGTH.key,
                     "manufacturer": "Manufacturer",
                     **{spelling.lower(): asked.SCANNER_MODEL_KEYS[0] for spelling in asked.SCANNER_MODEL_KEYS}}


def asked_key(node) -> Optional[str]:
    """The one sidecar key of TEXT_SIDECAR_KEYS the condition compares (the
    rewriter's COALESCE of both model spellings is one); None when it
    compares another or several."""
    keys = {TEXT_SIDECAR_KEYS.get(k.lower()) for k in sql_tree.json_keys(node)}
    if len(keys) != 1 or None in keys:
        return None
    return next(iter(keys))


def exists_selects(node) -> Optional[list]:
    """The EXISTS subqueries an OR of them is made of; None for another shape."""
    branches = sql_tree.or_branches(node)
    if not all(isinstance(b, exp.Exists) and isinstance(b.this, exp.Select) for b in branches):
        return None
    return [b.this for b in branches]


def file_rows(select, alias: str) -> Optional[Tuple[str, List[exp.Expr], List[exp.Expr], set]]:
    """(inner alias, sidecar parts, file parts, file columns) of
    EXISTS(SELECT 1 FROM bids_objects x WHERE x.dataset_id = alias.id AND …);
    None for another shape (a join, a second correlation such as
    o_high.subject = o_low.subject)."""
    tables = list(select.find_all(exp.Table))
    if len(tables) != 1 or tables[0].name.lower() != _objects.name:
        return None
    if select.args.get("joins") or select.args.get("group") or select.args.get("having"):
        return None
    inner = tables[0].alias_or_name
    where = select.args.get("where")
    if where is None:
        return None
    sidecar: List[exp.Expr] = []
    files: List[exp.Expr] = []
    file_columns: set[str] = set()
    correlated = False
    for part in sql_tree.and_parts(where.this):
        columns = list(part.find_all(exp.Column))
        if (isinstance(part, exp.EQ) and {c.table for c in columns} == {inner, alias}
                and {c.name.lower() for c in columns} == {"dataset_id", "id"}):
            correlated = True
            continue
        if any(c.table not in (inner, "") for c in columns):
            return None
        if sql_tree.json_keys(part):
            sidecar.append(part.copy())
        else:
            files.append(part.copy())
            file_columns.update(c.name.lower() for c in columns)
    if not correlated or not sidecar:
        return None
    return inner, sidecar, files, file_columns
