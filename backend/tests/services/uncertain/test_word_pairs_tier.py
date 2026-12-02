"""The second tier for the words of a paired term (backend/llm/preprocess/word_pairs.py).

Gold run of 2026-12-02 (PR #135): searching "brain tumor" with its words close
together lost a pituitary adenoma dataset that never says "brain" (an
all-words search could drop a word in the tier, a 'near' one could not), and
"Structural and effective brain connectivity" (ds005448), whose words are
apart and which met another condition only in part: the tier lets one
condition be unconfirmed per dataset.
"""

from __future__ import annotations

import pytest

sqlglot = pytest.importorskip("sqlglot")

from services import sql_tree  # noqa: E402
from services.evidence.probable import ProbableWordsApartEvidence, Weakening  # noqa: E402
from services.fulltext import word_frequencies  # noqa: E402
from services.fulltext.text_search import Clause  # noqa: E402
from services.uncertain import text as tier_text, tier as ut  # noqa: E402

BRAIN_TUMOR = ("(brain <1> (tumor | tumour) | brain <2> (tumor | tumour) | "
               "(tumor | tumour) <1> brain | (tumor | tumour) <2> brain)")
SOCIAL_CONFLICT = ("(social <1> conflict | social <2> conflict | "
                   "conflict <1> social | conflict <2> social)")
BASE = ("SELECT d.id, d.name FROM bids_datasets AS d WHERE "
        "EXISTS(SELECT 1 FROM bids_objects AS o2 WHERE o2.dataset_id = d.id "
        "AND o2.datatype = 'anatomical_mri') AND {where} GROUP BY d.id")


def _search(query: str) -> str:
    return f"d.search_tsv @@ TO_TSQUERY('bidseye_english', '{query}')"


@pytest.fixture(autouse=True)
def _counts(monkeypatch):
    counts = {"brain": 900, "(tumor | tumour)": 12, "social": 400, "conflict": 60}
    monkeypatch.setattr(word_frequencies, "_lookup_counts", lambda qs: [counts.get(q, 1000) for q in qs])


# ── A word may be dropped ────────────────────────────────────────────────────

def test_a_paired_term_may_lose_a_word_like_any_search() -> None:
    assert tier_text.shorten_near(BRAIN_TUMOR) == "(tumor | tumour)"
    # Other alternatives of the search stay as they are.
    assert tier_text.shorten_near(f"{BRAIN_TUMOR} | glioma") == "(tumor | tumour) | glioma"


def test_a_common_remainder_is_no_evidence(monkeypatch) -> None:
    """"imagery" alone is in 42 datasets: no longer evidence of "motor imagery".
    ("brain" is a general word and always may go: text_terms.NEVER_ALONE_WORDS.)"""
    monkeypatch.setattr(word_frequencies, "_lookup_counts",
                        lambda qs: [{"motor": 300, "imagery": 42}.get(q, 1000) for q in qs])
    motor_imagery = ("(motor <1> imagery | motor <2> imagery | imagery <1> motor | imagery <2> motor)")
    assert tier_text.shorten_near(motor_imagery) is None


def test_a_topic_keeps_its_qualifier() -> None:
    """"conflict" has senses (senses.yaml): "social" is what the question asked."""
    assert tier_text.has_senses(SOCIAL_CONFLICT)
    assert tier_text.shorten_near(SOCIAL_CONFLICT) is None


def test_the_weaker_forms_of_a_pair_are_two_pieces() -> None:
    pieces = tier_text.text_evidence(Clause.read(sql_tree.parse(_search(BRAIN_TUMOR))), "d")
    apart, missing = pieces
    assert isinstance(apart, ProbableWordsApartEvidence) and not apart.counts_as_unsure
    assert "'(brain & (tumor | tumour))'" in apart.sql()
    assert apart.reason() == "the words brain, tumor, tumour occur, but not together"
    assert [s.weakening for s in missing.searches] == [Weakening.WORDS_MISSING]
    assert missing.counts_as_unsure
    assert missing.reason() == "matches only part of the search; missing: brain"


def test_a_topic_has_only_its_words_apart() -> None:
    pieces = tier_text.text_evidence(Clause.read(sql_tree.parse(_search(SOCIAL_CONFLICT))), "d")
    assert len(pieces) == 1 and isinstance(pieces[0], ProbableWordsApartEvidence)


# ── Words apart use up no unconfirmed condition ──────────────────────────────

def test_words_apart_do_not_count_as_an_unconfirmed_condition() -> None:
    where = f"{_search(BRAIN_TUMOR)} AND {_search('graph | phenotype')}"
    tiered = ut.apply(BASE.format(where=where), papers=False)
    sqlglot.parse_one(tiered, read="postgres")
    kept = tiered.rsplit("WHERE ", 1)[1]
    # Condition 0 (the pair): not counted when it is probable through its words apart.
    assert "evidence.u0 > 0 AND NOT (evidence.u0 = 1 AND (evidence.text_0))" in kept
    # Condition 1 (no pair): counted as before.
    assert "(CASE WHEN evidence.u1 > 0 THEN 1 ELSE 0 END)" in kept


def test_a_search_without_pairs_is_counted_as_before() -> None:
    tiered = ut.apply(BASE.format(where=_search("young & children")), papers=False)
    assert "(CASE WHEN evidence.u0 > 0 THEN 1 ELSE 0 END)" in tiered
    assert "NOT (evidence.u0 = 1" not in tiered
