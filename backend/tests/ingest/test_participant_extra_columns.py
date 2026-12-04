"""Columns an older import left in extra (remote/participant_extra_columns.py)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
_CRAWLER = ROOT / "ingest" / "openneuro-crawler"
if str(_CRAWLER) not in sys.path:
    sys.path.insert(0, str(_CRAWLER))

from participant_columns import ParticipantColumn  # noqa: E402  (BIDS-SQL)
from remote.participant_extra_columns import plan_row  # noqa: E402

AGE, SEX, HANDEDNESS, DIAGNOSIS = (ParticipantColumn.AGE, ParticipantColumn.SEX,
                                   ParticipantColumn.HANDEDNESS, ParticipantColumn.DIAGNOSIS)
EMPTY = {AGE: None, SEX: None, HANDEDNESS: None, DIAGNOSIS: None}


def test_capitalised_columns_move_out_of_extra():
    written, left = plan_row(EMPTY, {"Age": "63", "Gender": "F", "Handedness": "R", "UPDRS": "12"})
    assert written == {AGE: 63.0, SEX: "F", HANDEDNESS: "R"}
    assert left == {"UPDRS": "12"}


def test_a_filled_column_is_not_overwritten():
    written, left = plan_row({**EMPTY, AGE: 40.0}, {"Age": "63", "Sex": "M"})
    assert written == {SEX: "M"}
    assert left == {"Age": "63"}


def test_an_age_that_is_no_number_stays_in_extra():
    written, left = plan_row(EMPTY, {"Age": "60-65"})
    assert written == {}
    assert left == {"Age": "60-65"}


def test_group_written_so_is_no_diagnosis():
    written, left = plan_row(EMPTY, {"Group": "PD", "_source": "openneuro_graphql"})
    assert written == {}
    assert left == {"Group": "PD", "_source": "openneuro_graphql"}


def test_a_diagnosis_column_is_lower_cased_as_on_import():
    written, _ = plan_row(EMPTY, {"Diagnosis": "PD"})
    assert written == {DIAGNOSIS: "pd"}


def test_a_value_longer_than_its_column_stays_in_extra():
    long_gender = "A gender that is neither exclusively male or exclusively female"
    extra = {"Gender": long_gender, "Age": "20"}
    written, left = plan_row({}, extra)
    assert written == {ParticipantColumn.AGE: 20.0}
    assert left == {"Gender": long_gender}


def test_ages_in_months_become_years():
    # ds005343: "Age": {"Units": "months"}, infants of 5 to 10 months.
    written, left = plan_row({}, {"Age": "9.0", "Gender": "F"}, 1 / 12)
    assert written[ParticipantColumn.AGE] == 0.75
    assert left == {}


def test_an_unknown_age_unit_leaves_the_age_in_extra():
    written, left = plan_row({}, {"Age": "3"}, None)
    assert written == {}
    assert left == {"Age": "3"}
