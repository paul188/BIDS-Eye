"""
services/uncertain/fields/sex/evidence.py
---------------------------------------------
Participant sex as a field a dataset may not record (FIELD, at the end).

Its text form: the dataset's own text names participants of the asked sex
("22 women", "all-female sample"; the words and regexes: patterns.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from services import asked
from services.evidence.possible import PossibleNotRecordedEvidence
from services.evidence.probable import ProbableNamedInTextEvidence
from services.sources import dataset_text, query
from services.uncertain.fields.base import SoftField, participant_rows_record
from services.uncertain.fields.sex.conditions import only_one_sex
from services.uncertain.fields.sex.patterns import participants_regex, sex_tsquery, text_words


LABEL = "participant sex"   # how a result card names the field


@dataclass(frozen=True)
class ProbableSexNamedEvidence(ProbableNamedInTextEvidence):
    """Probable, for sex: sex not recorded, and the dataset's own text names
    participants of *sex*; with *only*, it says all of them are."""
    sex: str = ""
    only: bool = False

    def sql(self) -> Optional[str]:
        # The indexed words first: the regex then reads about 150 texts. No
        # apostrophe after it: "a woman's voice" names an owner, not a participant.
        return query.sql(dataset_text.matches_pattern(participants_regex(self.sex, self.only),
                                                      sex_tsquery(self.sex), ignore_case=True,
                                                      whole_words=True, not_before="'’", alias=self.alias))

    def reason(self) -> str:
        not_recorded = PossibleNotRecordedEvidence(LABEL).reason()
        if self.only:
            return f"{not_recorded}; the title, description or README says all participants are {self.sex}"
        return f"{not_recorded}; the title, description or README names {self.sex} participants"


def sex_named(node, alias: str) -> Optional[ProbableSexNamedEvidence]:
    """The sex a condition asks for, as a text would name it; None if the
    condition does not ask for one sex."""
    sex = asked.sex(node)
    if sex is None or not text_words(sex):
        return None
    return ProbableSexNamedEvidence(sex=sex, only=only_one_sex(node), alias=alias)


FIELD = SoftField(
    kind="sex",
    label=LABEL,
    columns=("sex",),
    recorded=participant_rows_record("sex"),
    named_in_text=sex_named,
)
