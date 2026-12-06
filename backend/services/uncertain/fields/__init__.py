"""The fields a dataset may not record, one folder each (one file for diagnosis).

  base.py        SoftField: what a field says about itself
  age/           participant ages; the text names the age group
  diagnosis.py   diagnosis; no text form of its own
  sex/           participant sex; the text names participants of that sex
  scanner/       field strength, make and model; the text names the value

A field's folder splits how a text names a value (patterns.py), how its
condition reads (conditions.py, where it has one) and the evidence built
from both (evidence.py).

A condition on age, diagnosis or sex is uncertain for a dataset that does not record
the field (classify.soft_kind decides, classify.classify builds the states).
Scanner values are no SoftField: they are recorded with the files, not as a
column, and need their own lookup (scanner/evidence.sidecar).

To add a field: write its folder with a FIELD in evidence.py and list it in
FIELDS below; stores/saved_sql hashes these folders. The words its text form looks for
belong in backend/vocabulary/lists/value_mappings.yaml (backend/vocabulary/concepts/text_evidence.py reads them).
Where it looks for them is a module in services/sources/.
"""

from __future__ import annotations

from typing import Dict, Tuple

from services.uncertain.fields import diagnosis
from services.uncertain.fields.age import evidence as age
from services.uncertain.fields.base import SoftField
from services.uncertain.fields.sex import evidence as sex

FIELDS: Tuple[SoftField, ...] = (age.FIELD, diagnosis.FIELD, sex.FIELD)

BY_KIND: Dict[str, SoftField] = {field.kind: field for field in FIELDS}
# column → the kind of the field it belongs to.
KIND_OF_COLUMN: Dict[str, str] = {column: field.kind for field in FIELDS for column in field.columns}
