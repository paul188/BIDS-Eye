"""Line labels: every term in a label goes through filters._quoted, so a
double quote in a term does not end the label early."""

from preprocess import FilterKind

from tests.filter_helpers import line


def test_a_double_quote_in_a_scan_term_does_not_end_its_label() -> None:
    assert line(FilterKind.SCAN, "", '"MPRAGE" scans').label() == '''scan "'MPRAGE' scans"'''


def test_alternatives_are_labelled_the_same_way() -> None:
    label = line(FilterKind.SCAN_ANY_OF, "", '"MPRAGE" scans', "Kid's EEG").label()
    assert label == '''scan any of "'MPRAGE' scans", "Kid's EEG" (alternatives, one is enough)'''


def test_a_topic_keeps_its_apostrophe() -> None:
    label = line(FilterKind.TOPIC, "", 'Theory of Mind\'s "false belief"').label()
    assert label == '''topic "Theory of Mind's 'false belief'"'''
