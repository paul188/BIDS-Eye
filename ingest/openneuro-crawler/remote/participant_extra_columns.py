"""
remote/participant_extra_columns.py
-----------------------------------
Move ages, sexes, handedness and diagnoses that an older import left in
bids_participants.extra into their columns.

Until 2026-12-04 the participants.tsv import matched column names exactly,
so "Age", "AGE", "Gender", "Sex" and "Handedness" stayed in `extra` and the
columns were empty: on the live database the ages of 108 datasets. The
import now matches them whatever their case (BIDS-SQL participant_columns.py);
this writes the rows it imported before, with the same rule.

Ages are converted to years by the unit participants.json gives
("Units": "months"), as on import. Only empty columns are filled; the key that filled one leaves `extra`, as the
import does. A value longer than its column stays in `extra`, as on import. Sex and handedness arrive as typed ("F", "Female"): run
remote/participant_codes.py on the same datasets afterwards (--apply does).

    python -m remote.participant_extra_columns                  # dry run, all datasets
    python -m remote.participant_extra_columns --apply          # write, then the codes
    python -m remote.participant_extra_columns ds004584 --apply # some datasets
"""

from __future__ import annotations

import json
import logging
import sys
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from participant_columns import ParticipantColumn, age_unit, age_value, column_of, split_row

from remote.participant_groups import fetch_sidecar

log = logging.getLogger(__name__)

# Rows of datasets whose extra holds a key the import now reads into a column.
_ROWS = """
SELECT p.id, d.accession_id, p.age, p.sex, p.handedness, p.diagnosis, p.extra::text
FROM bids_participants p
JOIN bids_datasets d ON d.id = p.dataset_id
WHERE json_typeof(p.extra) = 'object'
  AND EXISTS (SELECT 1 FROM json_object_keys(p.extra) k
              WHERE lower(trim(k)) IN ('age', 'sex', 'gender', 'handedness', 'diagnosis', 'pathology'))
"""

_WRITE = """
UPDATE bids_participants
SET age = COALESCE(age, CAST(:age AS double precision)),
    sex = COALESCE(sex, CAST(:sex AS text)),
    handedness = COALESCE(handedness, CAST(:handedness AS text)),
    diagnosis = COALESCE(diagnosis, CAST(:diagnosis AS text)),
    extra = CAST(:extra AS json)
WHERE id = :id
"""


def _max_length(column: ParticipantColumn) -> Optional[int]:
    """The length bids_participants declares for a text column (None: no limit)."""
    from db.models import BIDSParticipant
    return getattr(BIDSParticipant.__table__.c[column.value].type, "length", None)


def plan_row(stored: Dict[ParticipantColumn, object], extra: Dict[str, object],
             years_per_unit: Optional[float] = 1.0
             ) -> Tuple[Dict[ParticipantColumn, object], Dict[str, object]]:
    """(the values to write into empty columns, the extra that is left).

    *stored* holds the row's current column values. A key leaves extra only
    when its column was empty and the key gave it a value. *years_per_unit*:
    age_unit() of the dataset's participants.json ("Units": "months").
    """
    values, _ = split_row(extra)
    written: Dict[ParticipantColumn, object] = {}
    for column, text in values.items():
        if stored.get(column) is not None or text is None:
            continue
        if column is ParticipantColumn.AGE:
            age = age_value(text, years_per_unit)
            if age is not None:
                written[column] = age
        elif column is ParticipantColumn.DIAGNOSIS:
            written[column] = text.lower()
        else:
            written[column] = text
        value = written.get(column)
        limit = _max_length(column)
        if isinstance(value, str) and limit and len(value) > limit:
            del written[column]
    if not written:
        return {}, extra

    def used(key: str, value: object) -> bool:
        column = column_of(key)
        if column not in written:
            return False
        cell = str(value).strip()
        expected = written[column]
        if column is ParticipantColumn.AGE:
            return age_value(cell, years_per_unit) == expected
        if column is ParticipantColumn.DIAGNOSIS:
            return cell.lower() == expected
        return cell == expected

    left = {key: value for key, value in extra.items() if not used(key, value)}
    return written, left


async def run(conn, accessions: Optional[Sequence[str]] = None, apply: bool = False) -> Dict[str, Counter]:
    """Plan (and with *apply*, write) the moves; per dataset, the columns filled and their rows.

    Runs in the caller's transaction.
    """
    from sqlalchemy import text

    sql = _ROWS + ("" if accessions is None else " AND d.accession_id = ANY(:accessions)")
    params = {} if accessions is None else {"accessions": list(accessions)}
    rows = (await conn.execute(text(sql), params)).all()
    report: Dict[str, Counter] = {}
    updates: List[dict] = []
    units: Dict[str, Optional[float]] = {}
    for row_id, accession, age, sex, handedness, diagnosis, extra_text in rows:
        extra = json.loads(extra_text)
        if accession not in units:
            sidecar = fetch_sidecar(accession)
            units[accession] = age_unit(sidecar if isinstance(sidecar, dict) else {})
        stored = {ParticipantColumn.AGE: age, ParticipantColumn.SEX: sex,
                  ParticipantColumn.HANDEDNESS: handedness, ParticipantColumn.DIAGNOSIS: diagnosis}
        written, left = plan_row(stored, extra, units[accession])
        if not written:
            continue
        report.setdefault(accession, Counter()).update(column.value for column in written)
        updates.append({
            "id": row_id,
            "age": written.get(ParticipantColumn.AGE),
            "sex": written.get(ParticipantColumn.SEX),
            "handedness": written.get(ParticipantColumn.HANDEDNESS),
            "diagnosis": written.get(ParticipantColumn.DIAGNOSIS),
            "extra": json.dumps(left, ensure_ascii=False),
        })
    if apply and updates:
        await conn.execute(text(_WRITE), updates)
    return report


if __name__ == "__main__":  # pragma: no cover
    import asyncio

    async def _main() -> int:
        from db.db import engine
        from sqlalchemy import text

        args = [a for a in sys.argv[1:] if not a.startswith("--")]
        apply = "--apply" in sys.argv
        async with (engine.begin() if apply else engine.connect()) as conn:
            if not apply:
                await conn.execute(text("SET TRANSACTION READ ONLY"))
            report = await run(conn, args or None, apply=apply)
            totals: Counter = Counter()
            for counts in report.values():
                totals.update(counts)
            for accession, counts in sorted(report.items()):
                print(accession, dict(counts))
            print(f"{'written' if apply else 'would write'}: {len(report)} datasets, {dict(totals)}")
            if apply and report:
                from remote import participant_codes
                codes = await participant_codes.run(conn, sorted(report), apply=True)
                print(f"participant codes: {sum(r['written'] for r in codes)} rows rewritten")
        return 0

    sys.exit(asyncio.run(_main()))
