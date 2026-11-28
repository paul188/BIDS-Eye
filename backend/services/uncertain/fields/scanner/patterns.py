"""
services/uncertain/fields/scanner/patterns.py
-------------------------------------------------
How a dataset's text names a scanner value: a field strength ("7T",
"3 Tesla") as a regex with its indexed-word prefilter, a make or model as a
tsquery (the make phrases come from the vocabulary).
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Sequence, Tuple

import text_evidence  # backend/vocabulary/ is on the path wherever the backend runs


def _tesla_number(value: float) -> str:
    """The pattern of one strength's number: 7 also as "7.0", 1.5 also as "1,5"."""
    whole, _, fraction = f"{value:g}".partition(".")
    if not fraction:
        return rf"{whole}(?:\.0+)?"
    return rf"{whole}[.,]{fraction}0*"


def field_strength_regex(strengths: Iterable[float], postgres: bool = False) -> Optional[str]:
    """Where a text names one of *strengths*: "7T", "7 T", "7-Tesla", "7.0T".

    Not inside another number ("17T", "0.7T"), a BIDS label ("ses-7T"), a
    word starting with T ("7 T1w images", "3 The") or a gradient spec
    ("200 T/m/s"). Spaces include the thin ones some READMEs use.

    Python's re by default (highlights.field_strength_pattern marks it in
    excerpts); *postgres*: for Postgres's ~ (POSIX classes, no backslashes),
    which this tier runs over the dataset's text. Both forms are checked
    against each other on a real database
    (tests/test_scanner_sex_venues_postgres.py).

    The Postgres form has plain groups, never "(?:": the query runs through
    SQLAlchemy's text(), which reads ":7" or ":T" after "?" as a bind
    parameter and fails the search.
    """
    numbers = [_tesla_number(v) for v in sorted(set(strengths), reverse=True)]
    if not numbers:
        return None
    space = "[ \u00a0\u2009\u202f]?"
    word = "[[:alnum:]_" if postgres else r"[\w"
    body = "|".join(numbers)
    group = "(?:"
    if postgres:
        body = body.replace(r"\.", "[.]").replace("(?:", "(")
        group = "("
    return (rf"(?<!{word}.,/-]){group}{body}){space}-?{space}"
            rf"{group}T|[Tt]esla|TESLA)(?!{word}/])")


def strength_tsquery(strengths: Sequence[float]) -> str:
    """Indexed words that every text field_strength_regex matches has: the
    english parser keeps "7T", "7Tesla", "7.0T" as one word and splits "7 T"
    and "7-Tesla" into the bare number. A prefilter only: the regex decides.
    Checked against the regex on Postgres (tests/test_scanner_sex_venues_postgres.py)."""
    words: List[str] = []
    for value in strengths:
        number = f"{value:g}"
        forms = [number, f"{value:.1f}"]
        if "." in number:
            forms.append(number.replace(".", ","))
        for form in dict.fromkeys(forms):
            words.extend((form, f"{form}t", f"{form}tesla"))
    return " | ".join(dict.fromkeys(words))


def _make_phrases(key: str, value: str) -> Tuple[str, ...]:
    """The phrases a README names a Manufacturer *value* with ('GE' → 'ge
    healthcare', 'signa', …; backend/vocabulary/value_mappings.yaml,
    text_evidence.scanner_makes); none for a model or an unlisted make."""
    return text_evidence.scanner_makes().get(value.lower(), ()) if key == "Manufacturer" else ()


def sidecar_words(key: str, values: Sequence[str]) -> List[str]:
    """Words of a manufacturer or model a README would name ('GE' → 'ge healthcare' …)."""
    words: List[str] = []
    for value in values:
        words.extend(_make_phrases(key, value) or (re.sub(r"[_-]+", " ", value).strip(),))
    return [w for w in dict.fromkeys(words) if w]


def value_tsquery(key: str, values: Sequence[str]) -> Optional[str]:
    parts = []
    for value in values:
        phrases = _make_phrases(key, value)
        if phrases:
            query = " | ".join(f"({' <-> '.join(p.split())})" if " " in p else p for p in phrases)
        else:
            tokens = re.findall(r"[a-z0-9]+", value.lower())
            if not tokens or (len(tokens) == 1 and len(tokens[0]) < 3):
                return None   # "GE"-like fragments of unknown makes are no evidence
            query = " <-> ".join(tokens)
        parts.append(f"({query})")
    return " | ".join(parts) or None
