"""Line labels: every term in a label goes through fields.base.quoted, so the
readers of the lines (participant_query_compiler) find where a label ends."""

from __future__ import annotations

from preprocess.augment import _build_augmented_question
from preprocess.plan import PlanAnswer, RAGField, ResolvedTerms, ResolvedTopic, ScanRequirement, Topic
from services.translate.participant_query_compiler import _SCAN_LINE_RE

ANAT = ResolvedTerms(field=RAGField.DATATYPE, term_to_codes={'"MPRAGE" scans': ["anat"]})
EEG = ResolvedTerms(field=RAGField.DATATYPE, term_to_codes={"Kid's EEG": ["eeg"]})


def _lines(augmented: str, start: str) -> list:
    return [line for line in augmented.splitlines() if line.startswith(start)]


def test_a_double_quote_in_a_scan_term_does_not_end_its_label() -> None:
    plan = PlanAnswer(natural_language_summary="q",
                      scan_requirements=[ScanRequirement(scan_terms=['"MPRAGE" scans'])])
    (line,) = _lines(_build_augmented_question(plan, [ANAT]), "  scan")
    assert line.startswith('''  scan "'MPRAGE' scans": EXISTS''')
    assert _SCAN_LINE_RE.match(line)


def test_alternatives_are_labelled_the_same_way() -> None:
    plan = PlanAnswer(natural_language_summary="q", scan_requirements=[
        ScanRequirement(scan_terms=['"MPRAGE" scans', "Kid's EEG"], any_of=True)])
    (line,) = _lines(_build_augmented_question(plan, [ANAT, EEG]), "  scan")
    assert line.startswith('''  scan any of "'MPRAGE' scans", "Kid's EEG" (alternatives''')
    assert _SCAN_LINE_RE.match(line)


def test_a_topic_keeps_its_apostrophe() -> None:
    topic = Topic(phrase='Theory of Mind\'s "false belief"', head="belief")
    resolved = ResolvedTopic(topic=topic, condition="text_match('false belief', 'near')")
    plan = PlanAnswer(natural_language_summary="q", topics=[topic])
    (line,) = _lines(_build_augmented_question(plan, [], topics=[resolved]), "  topic")
    assert line == '''  topic "Theory of Mind's 'false belief'": text_match('false belief', 'near')'''
