"""
backend/vocabulary/text_search/irregular_forms.py
-------------------------------------------------
Irregular word forms that the stemmer cannot join with their base word.

PostgreSQL's English stemmer cuts endings off by rule (Porter's algorithm, as
Snowball). A rule cannot know that "mice" is the plural of "mouse" or that
"stimuli" is the plural of "stimulus": it stores 'mice' and 'mous',
'stimuli' and 'stimulus', and a search for one never finds the other. A
lemmatizer would know, from a full vocabulary and the word's part of speech
(Manning, Raghavan & Schütze, Introduction to Information Retrieval, §2.2.4),
but it also guesses wrong: on our READMEs spaCy turned "color coded" into
'cod' and gave "T1-weighted" and "diffusion-weighted" different lemmas in one
sentence. So the search keeps the stemmer and adds this short list in front of
it.

FORMS maps each irregular form to its base word. PostgreSQL reads the list as
a synonym dictionary, deploy/postgres/bidseye_irregular.syn (mounted into the
database server's tsearch_data directory by the compose files, copied there by
CI, deploy/backup/restore_test.sh and tests/postgres.py): one line per
form, the form and the STEM of its base word ('mice mous'), because a synonym
dictionary's output does not pass through the stemmer again. The dictionary
matches the exact word only (any case), so "cortices" becomes 'cortex' while
"cortical", which shares the stem of "cortices", is left alone.
tests/vocabulary/test_irregular_forms.py checks the file against FORMS
(the stems with PostgreSQL); its failure message prints the file to write.

The dictionary sits in front of the stemmer in the stemmed configurations
(migration 0014), so it applies to the stored text and to the questions alike.
The exact vectors ('bidseye_simple') keep every word as written.

A form goes in only when the stemmer gives it a stem other than its base
word's (the Latin plurals in -ae need nothing: Snowball already stores
"vertebrae" as 'vertebra') and when it means nothing else in a dataset
description. LEFT_OUT names the forms left out for that reason.

Changing the list: edit FORMS, write the file the test prints, and add a
migration that refreshes the stored vectors (UPDATE bids_datasets SET
name = name, as 0014 does). The database server reads the file once per
connection; recreate the postgres container after the file changes.
"""

from __future__ import annotations

FORMS: dict[str, str] = {
    # Plurals that change the word
    "mice": "mouse", "children": "child", "men": "man", "women": "woman",
    "people": "person", "feet": "foot", "teeth": "tooth",
    "halves": "half", "calves": "calf", "selves": "self",
    # Greek -is / -es
    "analyses": "analysis", "hypotheses": "hypothesis", "diagnoses": "diagnosis",
    "prognoses": "prognosis", "syntheses": "synthesis", "psychoses": "psychosis",
    "neuroses": "neurosis", "crises": "crisis", "metastases": "metastasis",
    "stenoses": "stenosis", "paralyses": "paralysis", "axes": "axis",
    # Latin -us / -i and -us / -ora
    "stimuli": "stimulus", "nuclei": "nucleus", "hippocampi": "hippocampus",
    "thalami": "thalamus", "gyri": "gyrus", "sulci": "sulcus", "foci": "focus",
    "loci": "locus", "radii": "radius", "colliculi": "colliculus",
    "fasciculi": "fasciculus", "emboli": "embolus", "thrombi": "thrombus",
    "corpora": "corpus",
    # Latin and Greek -um / -on / -a
    "criteria": "criterion", "phenomena": "phenomenon", "spectra": "spectrum",
    "strata": "stratum", "septa": "septum", "atria": "atrium",
    "maxima": "maximum", "minima": "minimum", "optima": "optimum",
    "consortia": "consortium", "ganglia": "ganglion", "mitochondria": "mitochondrion",
    # Latin -ex / -ix / -ices
    "indices": "index", "cortices": "cortex", "vertices": "vertex",
    "matrices": "matrix", "apices": "apex", "appendices": "appendix",
    # Irregular past tenses and participles
    "ran": "run", "slept": "sleep", "woke": "wake", "woken": "wake",
    "dreamt": "dream", "forgot": "forget", "forgotten": "forget",
    "chose": "choose", "chosen": "choose", "spoke": "speak", "spoken": "speak",
    "heard": "hear", "seen": "see", "wrote": "write", "written": "write",
    "drawn": "draw", "eaten": "eat", "drank": "drink", "drunk": "drink",
    "took": "take", "taken": "take", "felt": "feel", "lost": "lose",
    "held": "hold", "fell": "fall", "fallen": "fall", "grew": "grow",
    "grown": "grow", "taught": "teach", "understood": "understand",
    "knew": "know", "known": "know", "swam": "swim", "swum": "swim",
    "sang": "sing", "sung": "sing", "stood": "stand", "learnt": "learn",
    "spelt": "spell",
}

# Irregular forms that also mean something else here. Mapped, they would
# join words that a search must keep apart.
LEFT_OUT: dict[str, str] = {
    "saw": "also the tool (the book's example)",
    "left": "left hemisphere, left hand",
    "led": "an EEG lead; the metal",
    "met": "MET, metabolic equivalent",
    "meant": "the statistical mean",
    "went": "Go/No-Go tasks",
    "hidden": "hidden Markov models",
    "driven": "data-driven",
    "born": "preterm-born: birth, not bearing",
    "thought": "the noun (thought suppression)",
    "found": "also 'to found'",
    "ate": "ATE, average treatment effect",
    "drew": "a first name",
    "sat": "the SAT test",
    "won": "the currency; a surname",
    "flew": "fly also names Drosophila",
    "lives": "the verb 'lives'",
    "leaves": "the verb 'leaves'",
    "wound": "an injury",
    "better": "best practice, better than: not a search for 'good'",
    "best": "best practice",
    "worse": "a comparison, not a search for 'bad'",
    "worst": "a comparison, not a search for 'bad'",
    "theses": "its stem is the stop word 'these'",
    "bases": "plural of base or of basis",
    "data": "'datum' is another word",
    "media": "culture media, social media",
}


def synonym_file_text(stems: dict[str, str]) -> str:
    """The synonym file for FORMS, given the stem of each base word."""
    return "".join(f"{form} {stems[base]}\n" for form, base in FORMS.items())
