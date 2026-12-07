"""Request words and species words come from the vocabulary, not from code lists."""
from __future__ import annotations

import pytest

import preprocess.resolve.augment as augment
from vocabulary.conditions.criteria import species_words
from vocabulary.words.request_words import words


def test_wish_phrases_match_with_space_or_hyphen() -> None:
    pattern = words().wish_phrases
    assert pattern is not None
    assert pattern.sub("", "machine-learning ready").strip() == "ready"
    assert pattern.sub("", "Publicly Available data").strip() == "data"


def test_each_around_list_holds_the_shared_words() -> None:
    listed = words()
    assert {"datasets", "from", "the"} <= listed.around_age_group & listed.around_species
    assert "aged" in listed.around_age_group and "aged" not in listed.around_species
    assert "models" in listed.around_species and "models" not in listed.around_age_group


@pytest.mark.parametrize("text", [
    "mice", "Data from rats", "datasets that contain monkeys", "non-human primates",
    "zebra finches", "Homo sapiens", "capuchin, cynomolgus", "mouse models",
])
def test_species_only_texts(text: str) -> None:
    assert augment._names_only_species(text)


@pytest.mark.parametrize("text", ["", "C57BL/6 mice", "aged mice", "lemurs", "mouse hippocampus"])
def test_texts_with_more_than_a_species(text: str) -> None:
    assert not augment._names_only_species(text)


def test_species_words_cover_the_former_code_list() -> None:
    # The regex these replace (augment.py until 2026-12-06), without "lemur":
    # no species filter answers it, so it is searched as text.
    former = """non-human nonhuman human humans homo-sapiens animal animals rodent rodents rat rats
        mouse mice murine monkey monkeys macaque macaques macaca rhesus baboon baboons marmoset
        marmosets capuchin capuchins cynomolgus primate primates nhp nhps pig pigs swine sheep dog
        dogs canine cat cats ferret ferrets bat bats bird birds pigeon pigeons songbird songbirds
        zebra-finch zebra-finches zebrafish""".split()
    assert [w for w in former if w.replace("-", " ") not in species_words()] == []
