"""Search criteria: how each kind of filter a user asks for is decided.

One entry per criterion. Each records how people phrase it, which evidence
answers it (strongest first), what does not count as evidence, its
vocabulary, and what happens when a dataset does not record the value. The
planner (backend/llm/preprocess/) fills a PlanAnswer field per
criterion; the condition is built here, so the SQL model copies one fixed
line instead of choosing a filter itself.

Species is the first entry. Before it, "animal studies done at Harvard"
became the text search 'animal & studies' in some runs and a d.species filter
in others: the README/paper tier then returned two human studies whose papers
mention "animal studies".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from sqlglot import exp

from services.schema.value_types import AGE
from services.sources import participants  # backend/ is on the path wherever RAG runs
from services.sources.expressions import literal
from services.sources.grammar import compare, is_not_null, is_null, matches, negate, not_matches, or_value
from services.sources.query import written
from text_terms import MODE_ALL, MODE_SHORT, text_match_condition


@dataclass(frozen=True)
class Criterion:
    name: str
    phrasings: Tuple[str, ...]      # how users ask for it
    evidence: Tuple[str, ...]       # what answers it, strongest first
    not_evidence: Tuple[str, ...]   # what must not count
    when_missing: str               # behaviour when the dataset does not record it
    # The general rule needs no entry: a value counts only when something
    # states it, so a dataset that states nothing does not have it. It fails
    # a request for the value and passes a request without it, for every
    # diagnosis, institution, task or scan alike. A default is named only
    # where the unstated case is itself a value people ask for (species:
    # human), and only when the unlabelled datasets are measured to be it.
    default: Optional[str] = None


# ── Species ──────────────────────────────────────────────────────────────────

SPECIES = Criterion(
    name="species",
    phrasings=("mouse datasets", "rat fMRI", "animal studies", "non-human primates",
               "monkeys", "rodents", "data from rats", "3xTg Alzheimer mice"),
    evidence=(
        "d.species: the species the uploader picked on OpenNeuro",
        "the dataset name and description, when the label says nothing",
        "the README, for primate words only, when the label says nothing",
    ),
    not_evidence=(
        "README or paper text for mouse/rat/animal words: human studies say 'mouse click', "
        "'compared with animal studies'",
        "a label naming another species: a 'Human' dataset is not a mouse dataset because its "
        "README mentions mice",
    ),
    when_missing="NULL, empty, 'Other', 'n/a' and 'unknown' say nothing: the dataset is "
                 "assumed human unless its name or description names an animal species; "
                 "for an animal question that text decides",
    default="human",
)

# A label that says nothing about the species.
_UNKNOWN_LABEL = r"^\s*(other|n/?a|unknown)?\s*$"


def _dataset(column: str) -> exp.Column:
    """A column of the dataset row d."""
    return exp.column(column, table="d")


def _paren_or(terms: Sequence[exp.Expr]) -> exp.Expr:
    """(a OR b ...), parenthesised also for one term."""
    return exp.paren(exp.or_(*terms) if len(terms) > 1 else terms[0], copy=False)


def _paren_and(terms: Sequence[exp.Expr]) -> exp.Expr:
    """(a AND b ...), parenthesised also for one term."""
    return exp.paren(exp.and_(*terms) if len(terms) > 1 else terms[0], copy=False)


def species_unknown() -> exp.Expr:
    """The dataset's species label says nothing: NULL, empty, 'Other', 'n/a', 'unknown'."""
    species = _dataset("species")
    return _paren_or([is_null(species), matches(species, _UNKNOWN_LABEL)])

# Anchored: "Non-Human Primates" and "Phantom Human" contain "human".
_HUMAN_LABEL = r"^\s*(humans?|homo sapiens)\s*$"
HUMAN = "human"


@dataclass(frozen=True)
class SpeciesGroup:
    code: str
    label: str                  # Postgres regex over d.species (case-insensitive)
    words: Tuple[str, ...]      # text fallback for unlabelled datasets
    mode: str = MODE_SHORT      # where the fallback looks
    ncbi_taxon: Optional[int] = None   # for the harmonised code stored later


# Labels seen on OpenNeuro (2026-11-14): Human, Mouse, mouse, 'Mice B6/129P', Rat,
# rat, Macaque, Monkey, Non-Human Primates, 'Nonhunam primates (Macaca mulatta)',
# baboon, 'Sus scrofa domesticus', Sheep, canine, Bat, Pigeon, Other, phantoms.
SPECIES_GROUPS: Dict[str, SpeciesGroup] = {g.code: g for g in (
    SpeciesGroup("mouse", r"\m(mouse|mice|mus)\M", ("mouse", "mice", "murine"), ncbi_taxon=10090),
    SpeciesGroup("rat", r"\m(rats?|rattus)\M", ("rat", "rats", "rattus"), ncbi_taxon=10116),
    # Primate words are rare in human READMEs, so the fallback reads the whole text.
    SpeciesGroup("primate", r"(macaque|macaca|monkey|primate|baboon|marmoset|rhesus|capuchin|cynomolgus)",
                 ("macaque", "macaca", "monkey", "monkeys", "rhesus", "marmoset", "baboon"),
                 mode=MODE_ALL, ncbi_taxon=9443),
    SpeciesGroup("pig", r"(\mpigs?\M|piglet|swine|sus scrofa|porcine)", ("pig", "piglet", "swine", "porcine"),
                 ncbi_taxon=9823),
    SpeciesGroup("sheep", r"(sheep|\movis\M|ovine)", ("sheep", "ovine"), ncbi_taxon=9940),
    SpeciesGroup("dog", r"(\mdogs?\M|canine|canis)", ("dog", "dogs", "canine"), ncbi_taxon=9615),
    SpeciesGroup("cat", r"(\mcats?\M|feline|felis)", ("cat", "cats", "feline"), ncbi_taxon=9685),
    SpeciesGroup("ferret", r"(ferret|mustela)", ("ferret", "ferrets"), ncbi_taxon=9669),
    SpeciesGroup("bat", r"\mbats?\M", ("bat", "bats"), ncbi_taxon=9397),
    SpeciesGroup("bird", r"(bird|pigeon|columba|finch|songbird|taeniopygia)",
                 ("bird", "birds", "pigeon", "songbird", "finch"), ncbi_taxon=8782),
    SpeciesGroup("zebrafish", r"(zebrafish|danio)", ("zebrafish",), ncbi_taxon=7955),
)}

# Any non-human animal: a label that is neither human nor a phantom, or an
# unlabelled dataset whose name or description names an animal.
_NOT_ANIMAL_LABEL = r"(human|homo sapiens|phantom|synthetic|printed)"
_ANY_ANIMAL_WORDS = ("animal", "animals", "mouse", "mice", "rat", "rats", "rodent",
                     "macaque", "monkey", "primate", "nonhuman")
ANY_ANIMAL = "any_animal"

SPECIES_CODES = (HUMAN, ANY_ANIMAL) + tuple(SPECIES_GROUPS)

# The default: a dataset without a species label is human, unless its name or
# description names an animal species. Of 670 unlabelled datasets on the live
# database (2026-11-18), these words named 13, all of them animal studies
# (Mouse_rest_*, Rat_rest_STZ, TheVirtualBrain Macaque, the pig ischemia
# model). Not "animal": it shares the stem 'anim' with "animated", and
# ds000228 (children watching an animated film) is human. Not cat, bat, bird
# or dog: "CAT snacks", "CAT Faces" are human studies.
_ANIMAL_NAME_WORDS = tuple(word for code in ("mouse", "rat", "primate", "pig")
                           for word in SPECIES_GROUPS[code].words)


def species_assumed_human() -> exp.Expr:
    """No species label and no animal named in the name or description."""
    return _paren_and([species_unknown(), negate(_text(_ANIMAL_NAME_WORDS, MODE_SHORT))])


def human_species() -> exp.Expr:
    """Human by label, or by default."""
    return _paren_or([matches(_dataset("species"), _HUMAN_LABEL), species_assumed_human()])

# What the planner may write instead of a code.
_SYNONYMS = {
    "mice": "mouse", "murine": "mouse", "rats": "rat", "rodent": None, "rodents": None,
    "monkey": "primate", "monkeys": "primate", "macaque": "primate", "macaques": "primate",
    "nonhuman_primate": "primate", "non-human primate": "primate", "nhp": "primate",
    "primates": "primate", "marmoset": "primate", "baboon": "primate", "rhesus": "primate",
    "pigs": "pig", "swine": "pig", "dogs": "dog", "canine": "dog", "cats": "cat",
    "bats": "bat", "birds": "bird", "pigeon": "bird", "songbird": "bird",
    "animal": ANY_ANIMAL, "animals": ANY_ANIMAL, "non-human": ANY_ANIMAL,
    "nonhuman": ANY_ANIMAL, "any animal": ANY_ANIMAL,
    "humans": HUMAN, "homo sapiens": HUMAN,
}


def normalise_species(values: Iterable[str]) -> List[str]:
    """The planner's species values as codes, unknown ones dropped, order kept."""
    out: List[str] = []
    for value in values or ():
        key = str(value).strip().lower().replace("_", " ") if value else ""
        key = key.replace(" ", "_") if key.replace(" ", "_") in SPECIES_CODES else key
        if key in ("rodent", "rodents"):
            codes = ["mouse", "rat"]
        elif key in SPECIES_CODES:
            codes = [key]
        elif synonym := _SYNONYMS.get(key):
            codes = [synonym]
        else:
            codes = []
        out.extend(c for c in codes if c not in out)
    if ANY_ANIMAL in out:
        # Covers every other animal, not humans.
        return [c for c in out if c in (HUMAN, ANY_ANIMAL)]
    return out


def _text(words: Sequence[str], mode: str) -> exp.Expr:
    match = text_match_condition(list(words), mode)
    assert match is not None, words
    return match


def species_condition(codes: Sequence[str], has_column: bool = True) -> Optional[exp.Expr]:
    """One condition for the species asked for (OR between them).

    With the column: the uploader's label decides; a dataset whose label says
    nothing counts when its text names the species. Without it: text only.

    Human is the default (human_species): a dataset without a label counts
    unless its name or description names an animal. Without the column
    every dataset counts as human, so asking for humans is no condition.
    """
    codes = normalise_species(codes)
    if not codes or (HUMAN in codes and not has_column):
        return None
    species = _dataset("species")
    terms: List[exp.Expr] = []
    for code in codes:
        if code == HUMAN:
            terms.append(human_species())
            continue
        if code == ANY_ANIMAL:
            text = _text(_ANY_ANIMAL_WORDS, MODE_SHORT)
            labelled = _paren_and([not_matches(species, _NOT_ANIMAL_LABEL), not_matches(species, _UNKNOWN_LABEL)])
        else:
            group = SPECIES_GROUPS[code]
            text = _text(group.words, group.mode)
            labelled = matches(species, group.label)
        if not has_column:
            terms.append(text)
            continue
        terms.extend([labelled, _paren_and([species_unknown(), text])])
    return _paren_or(terms)


# The species the SQL model is shown a condition for, for a question whose
# plan carries no species (the species line of the augmented question is the
# normal route). Rarer species follow the same shape.
_PROMPT_SPECIES = (("mice", "mouse"), ("rats", "rat"),
                   ("monkeys / non-human primates (NHP)", "primate"), ("any animal", ANY_ANIMAL))


def species_prompt_lines() -> Tuple[str, ...]:
    """One "  <asked for>: <condition>" line per common species, for the schema
    shown to the SQL model (backend/services/translate/prompt/schema_ddl.py).
    Built by species_condition, so the model's own filter is the one the
    planner's species line carries."""
    lines = []
    for asked, code in _PROMPT_SPECIES:
        condition = species_condition([code])
        assert condition is not None, code
        lines.append(f"  {asked}: {written(condition)}")
    return tuple(lines)


# ── Age group ────────────────────────────────────────────────────────────────

AGE_GROUP = Criterion(
    name="age_group",
    phrasings=("children", "kids", "pediatric", "youth", "adolescents", "teenagers",
               "infants", "toddlers", "preschoolers", "elderly", "older adults"),
    evidence=(
        "recorded ages: bids_participants.age, then d.age_min / d.age_max; a dataset counts "
        "when any of its ages fall in the group",
        "the short fields (name, description, study fields) naming the group, when no age is recorded",
        "the README naming the group, when no age is recorded: probably relevant only "
        "(services/uncertain/tier.py)",
    ),
    not_evidence=(
        "a group word in a dataset whose recorded ages lie outside the group: adult datasets "
        "say 'child' in example phenotype files, 'Child Mind Institute', 'parent-child'",
        "'juvenile': used for animals ('juvenile rats')",
    ),
    when_missing="no recorded age: the group's words in the short fields decide; "
                 "in the README only, the dataset is probably relevant",
)

# Before this, "impulse control in children" searched the word "children"
# (2026-11-15): Postgres stems it to "children", not "child", so "youth",
# "adolescents" and "pediatric" were missed and recorded ages were never read.


@dataclass(frozen=True)
class AgeGroup:
    code: str
    low: float                  # inclusive
    high: Optional[float]       # exclusive; None = no upper bound
    words: Tuple[str, ...]      # short-field fallback when no age is recorded


_ADOLESCENT_WORDS = ("adolescent", "adolescents", "adolescence", "teen", "teens",
                     "teenager", "teenagers", "youth", "youths")

# "children" includes adolescents (Paul, 2026-11-17): a request for children
# wants every dataset with participants under 18.
AGE_GROUPS: Dict[str, AgeGroup] = {g.code: g for g in (
    AgeGroup("infants", 0, 3, ("infant", "infants", "newborn", "newborns", "neonate", "neonates",
                               "neonatal", "toddler", "toddlers", "baby", "babies")),
    AgeGroup("children", 0, 18, ("child", "children", "kids", "pediatric", "paediatric",
                                 "preschool", "preschoolers", "school-age", "schoolchildren",
                                 "preadolescent", "preadolescents", "minors") + _ADOLESCENT_WORDS),
    # Below 18: with 19, every adult study of 18-year-old students counted (401 datasets).
    AgeGroup("adolescents", 12, 18, _ADOLESCENT_WORDS),
    AgeGroup("older_adults", 60, None, ("elderly", "older-adults", "older-adult", "older-participants",
                                        "older-people", "geriatric", "seniors", "old-age")),
)}

AGE_GROUP_CODES = tuple(AGE_GROUPS)

# A group that contains another: asking for both means the wider one.
_AGE_COVERS = {"children": ("infants", "adolescents")}

_AGE_SYNONYMS = {
    "child": "children", "kids": "children", "kid": "children", "pediatric": "children",
    "paediatric": "children", "youth": "children", "youths": "children", "minors": "children",
    "young people": "children", "school age": "children", "school-age": "children",
    "schoolchildren": "children", "preschoolers": "children", "preschool": "children",
    "preadolescents": "children",
    "adolescent": "adolescents", "adolescence": "adolescents", "teens": "adolescents",
    "teen": "adolescents", "teenagers": "adolescents", "teenager": "adolescents",
    "infant": "infants", "babies": "infants", "baby": "infants", "newborns": "infants",
    "newborn": "infants", "neonates": "infants", "neonatal": "infants", "toddlers": "infants",
    "toddler": "infants",
    "elderly": "older_adults", "older adults": "older_adults", "older adult": "older_adults",
    "seniors": "older_adults", "geriatric": "older_adults", "older people": "older_adults",
    "aged": "older_adults", "old age": "older_adults",
}


def normalise_age_groups(values: Iterable[str]) -> List[str]:
    """The planner's age-group values as codes, unknown ones dropped, order kept."""
    out: List[str] = []
    for value in values or ():
        key = str(value).strip().lower().replace("_", " ") if value else ""
        code = key.replace(" ", "_") if key.replace(" ", "_") in AGE_GROUPS else _AGE_SYNONYMS.get(key)
        if code and code not in out:
            out.append(code)
    covered = {c for code in out for c in _AGE_COVERS.get(code, ())}
    return [code for code in out if code not in covered]


def _recorded_age_in(low: float, high: Optional[float]) -> List[exp.Expr]:
    """Recorded ages that overlap [low, high): a participant row, or the
    dataset's range (two OR terms).

    d.age_min / d.age_max complement the participant rows; some datasets have
    only one of the two bounds. AGE.not_recorded (0) never counts as a recorded age.
    """
    unknown = AGE.not_recorded
    age = exp.column("age", table="pa")
    bounds = [compare(age, ">=", low) if AGE.recorded(low) else compare(age, ">", unknown)]
    if high is not None:
        bounds.append(compare(age, "<", high))
    rows = participants.has_row(exp.and_(*bounds), row="pa", alias="d")
    age_min, age_max = _dataset("age_min"), _dataset("age_max")
    if high is None:
        dataset = _paren_or([compare(age_max, ">=", low), compare(age_min, ">=", low)])
    elif not AGE.recorded(low):
        dataset = _paren_or([_paren_and([compare(age_min, ">", unknown), compare(age_min, "<", high)]),
                             _paren_and([compare(age_max, ">", unknown), compare(age_max, "<", high)])])
    else:
        dataset = _paren_or([
            _paren_and([compare(age_min, ">", unknown), compare(age_min, "<", high), compare(age_max, ">=", low)]),
            _paren_and([is_null(age_max), compare(age_min, ">=", low), compare(age_min, "<", high)]),
            _paren_and([_paren_or([is_null(age_min), compare(age_min, "<=", unknown)]),
                        compare(age_max, ">=", low), compare(age_max, "<", high)]),
        ])
    return [rows, dataset]


def age_unknown() -> exp.Expr:
    """No age above 0 anywhere (see _recorded_age_in)."""
    unknown = AGE.not_recorded
    above = compare(exp.column("age", table="pa"), ">", unknown)
    return _paren_and([compare(or_value(_dataset("age_min"), unknown), "<=", unknown),
                       compare(or_value(_dataset("age_max"), unknown), "<=", unknown),
                       negate(participants.has_row(above, row="pa", alias="d"))])


# Animal ages are in days or weeks: a non-human dataset is never a human age
# group (ds004819, pigs aged 0-14). The species default decides for datasets
# without a label (human_species).


def age_condition(codes: Sequence[str], has_species_column: bool = True) -> Optional[exp.Expr]:
    """One condition for the age groups asked for (OR between them).

    Recorded ages decide. A dataset without any recorded age counts when its
    short fields name the group; the uncertain tier adds those whose README
    names it as probably relevant. The species guard is a separate AND
    term, so the uncertain tier still sees the age part as an age condition.
    """
    codes = normalise_age_groups(codes)
    if not codes:
        return None
    terms: List[exp.Expr] = []
    for code in codes:
        group = AGE_GROUPS[code]
        terms.extend(_recorded_age_in(group.low, group.high))
        terms.append(_paren_and([age_unknown(), _text(group.words, MODE_SHORT)]))
    ages = _paren_or(terms)
    return _paren_and([ages, human_species()]) if has_species_column else ages


def age_group_label(codes: Sequence[str]) -> str:
    """"children", "children or older adults": for the filter line."""
    return " or ".join(code.replace("_", " ") for code in normalise_age_groups(codes))


# ── Diagnosis ────────────────────────────────────────────────────────────────

DIAGNOSIS = Criterion(
    name="diagnosis",
    phrasings=("Parkinson's patients", "people with epilepsy", "depression and controls",
               "without epilepsy patients", "no stroke patients", "excluding schizophrenia"),
    evidence=(
        "bids_participants.diagnosis: a participant coded with the diagnosis",
        "the short fields naming it: name, description, study fields and the "
        "uploader's dx_status",
    ),
    not_evidence=(
        "nothing recorded, as a sign of health: it only says the dataset does not have the "
        "diagnosis asked about, never that its participants are healthy",
        "the README alone, when a diagnosis is excluded: READMEs name diseases in "
        "citations and comparisons",
    ),
    when_missing="a dataset that states no diagnosis does not have the one asked about: "
                 "it fails a request for the diagnosis and passes a request without it "
                 "(the general rule, see Criterion.default)",
)

# The general rule, measured for diagnoses. Live database, 2026-11-23: of the 586 datasets with a dx_status, 23
# name epilepsy, the most common disease (4%); of the 965 datasets with no
# dx_status and no coded participant, 3 name epilepsy in their name or
# description, 3 Parkinson's, 0 Huntington's. "Healthy" is no such default:
# 464 of the 586 are healthy/control only (79%), so an empty field is healthy
# in about four of five cases, not nearly always.


def without_diagnosis(stated: exp.Expr) -> exp.Expr:
    """The condition for datasets that do not have a diagnosis.

    *stated* is the condition that finds the datasets stating it, the one a
    request for the diagnosis uses. Its negation keeps every dataset that
    states nothing.
    """
    return negate(exp.paren(stated.copy(), copy=False))


def diagnosis_unknown(alias: str = "d") -> exp.Expr:
    """True for a dataset that records no diagnosis at all: no coded
    participant and no dx_status. An excluded diagnosis is absent there
    because nothing is stated, not by a record (the result card says so)."""
    coded = participants.has_row(is_not_null(exp.column("diagnosis", table="dx_any")), row="dx_any", alias=alias)
    status = or_value(exp.Anonymous(this="BTRIM", expressions=[exp.column("dx_status", table=alias)]), "")
    return _paren_and([negate(coded), compare(status, "=", literal(""))])
