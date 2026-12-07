"""Reading the question's words before the planning model sees them.

The question goes to the model as typed (initial_plan.py). Next to it go facts
the catalogue holds about its words, so the model does not have to guess them.
Each kind of fact is one class with a key in the prompt's input JSON (FIELD),
an instruction (INSTRUCTION) and its value for one question (prompt_value):

  Shorthands      the abbreviations of the question with what the listings
                  say they stand for
  StemCollisions  full-text search matches by stem, and some stems merge
                  different words ("ageing" with "age"); the catalogue's forms
                  with their dataset counts go to the model, which names the
                  forms to keep. backend/vocabulary/text_search/stem_collisions.py decides
                  from reviewed pairs; only unreviewed ones are asked. Unlike
                  shorthands this one also reads the model's answer back.

PlannerInput.of() puts the facts of one question into one prompt.
"""
from __future__ import annotations

import functools
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Tuple, Type

from pydantic import BaseModel, ValidationError, create_model

from .. import service_layer_imports as _services

log = logging.getLogger("preprocess")


@dataclass
class PlannerInput:
    """The extra input of one planning prompt, beside the question itself."""
    fields: Dict[str, Any] = field(default_factory=dict)   # added to the input JSON
    instructions: List[str] = field(default_factory=list)  # appended after it, in order

    @classmethod
    def of(cls, shorthands: Shorthands, stems: StemCollisions) -> PlannerInput:
        """The facts of one question for its planning prompt.

        Without any the result is empty and the prompt is the question alone.
        The orders are the ones the prompts were benchmarked with: in the JSON
        the stem collisions come first, among the instructions the shorthands.
        """
        extra = cls()
        if stems.prompt_value():
            extra.fields[stems.FIELD] = stems.prompt_value()
        if shorthands.prompt_value():
            extra.fields[shorthands.FIELD] = shorthands.prompt_value()
            extra.instructions.append(shorthands.INSTRUCTION)
        if stems.prompt_value():
            extra.instructions.append(stems.INSTRUCTION)
        return extra


# ── Shorthands ──────────────────────────────────────────────────────────────

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*")


@dataclass
class Shorthands:
    """The abbreviations of a question with what the listings say they stand for.

    The language model gets these instead of interpreting the letters itself:
    it read "APT" as "Arterial Perfusion Tagging" (2026-11-23).
    """
    FIELD: ClassVar[str] = "shorthands"
    INSTRUCTION: ClassVar[str] = """\
## Shorthands
`shorthands` lists what each abbreviation in the query stands for in the
catalogue (several entries = several possible meanings).
- Write each abbreviation exactly as typed in every field, including
  natural_language_summary. Do not expand it or pick one meaning.
- Use the list only to decide which field it belongs in and which other words
  describe it."""

    meanings: Dict[str, List[str]] = field(default_factory=dict)  # {"ERP": ["event-related potential"]}

    @classmethod
    def of(cls, query: str) -> Shorthands:
        """The listed shorthands of *query*.

        Empty when it has none that a listing explains besides the plain scan
        abbreviations, or the vocabulary is not importable.
        """
        try:
            from vocabulary.words.recording_terms import terms as recording_terms
            from vocabulary.lookup.retriever import is_shorthand, shorthand_meanings
            from vocabulary.text_search.text_terms import POSTGRES_STOPWORDS
        except ImportError as exc:
            log.warning("Shorthands left out of the prompt (%s)", exc)
            return cls()
        found: Dict[str, List[str]] = {}
        for token in _TOKEN_RE.findall(query or ""):
            if token in found or token.lower() in POSTGRES_STOPWORDS or not is_shorthand(token):
                continue
            if token.lower() in recording_terms().modality_terms:
                # "fMRI", "EEG", "MRI": the model knows them and 60 of the 70 gold
                # requests carry one. Listing them changed plans that were right
                # ("MRI" became "functional MRI", "M/EEG" two required scans):
                # recall 72% -> 65% (2026-11-23).
                continue
            meanings = shorthand_meanings(token)
            if meanings:
                # One no listing explains ("TR", "GB", "JSON", a dataset's name)
                # is left to the model as before; the other words it proposes
                # for such a term are dropped (topics._checked_alternatives).
                found[token] = meanings
        return cls(found)

    def prompt_value(self) -> Dict[str, List[str]]:
        return self.meanings


# ── Stem collisions ─────────────────────────────────────────────────────────

# (word, forms to keep), as the model answered.
Answers = List[Tuple[str, List[str]]]


class KeptForms(BaseModel):
    """The model's answer for one word whose stem collides: the forms that mean
    what the user means (stem_collisions.decide)."""
    word: str
    forms: List[str]


@functools.lru_cache(maxsize=None)
def with_kept_forms(base: Type[BaseModel]) -> Type[BaseModel]:
    """*base* plus a required "kept_forms" list: the answer asked for when
    the prompt lists colliding words. kept_forms is not part of the plan
    itself, so the plan's schema stays as it is."""
    return create_model(f"{base.__name__}WithKeptForms", __base__=base,
                        kept_forms=(List[KeptForms], ...))


_TEXT_MATCH_WORDS_RE = re.compile(r"text_match\(\s*'([^']*)'", re.IGNORECASE)


@dataclass(frozen=True)
class StemCollisions:
    """The question's words whose stem also matches unrelated words.

    look_up() before the planning call; read_answer() takes the model's
    kept forms out of its answer, and decide() turns them into the forms
    each word must match. The object itself does not change.
    """
    FIELD: ClassVar[str] = "catalogue_stem_collisions"
    # The examples are not benchmark words.
    INSTRUCTION: ClassVar[str] = """\
For these words, add a top-level key "kept_forms": a list of
{"word": "<the word>", "forms": ["<form>", ...]} with the forms a dataset must
use to match what the user means. Drop forms that are a different word with
the same stem ("organ" for "organization", "universe" for "university").
If every form fits, list them all."""

    counts: Dict[str, Any] = field(default_factory=dict)  # word → StemCounts

    @classmethod
    def look_up(cls, query: str) -> StemCollisions:
        """The catalogue's forms of *query*'s words.

        Empty when the exact-form search is off (TEXT_SEARCH_EXACT), outside
        the backend, or when the lookup fails: the search then works by stem,
        as before.
        """
        try:
            stem_collisions = _services.stem_collisions()
            vectors = _services.vectors()  # backend/services
            word_form_counts = _services.word_form_counts()
        except ImportError:  # outside the backend
            return cls()
        if not vectors.exact_enabled():
            return cls()
        # {} when the catalogue cannot answer (word_form_counts.lookup catches that).
        return cls(word_form_counts.lookup(stem_collisions.question_words(query)))

    @functools.cached_property
    def _open_lines(self) -> str:
        if not self.counts:
            return ""
        try:
            stem_collisions = _services.stem_collisions()
        except ImportError as exc:
            log.warning("Stem collisions left out of the prompt (%s)", exc)
            return ""
        return stem_collisions.prompt_block(stem_collisions.needs_decision(self.counts))

    def prompt_value(self) -> str:
        """The lines showing the forms nobody reviewed; "" for none."""
        return self._open_lines

    @property
    def asks_model(self) -> bool:
        """The prompt asks for "kept_forms", so the answer carries it."""
        return bool(self.prompt_value())

    def answer_model(self, base: Type[BaseModel]) -> Type[BaseModel]:
        """The answer type: with_kept_forms(*base*) when the model is
        asked, else *base* itself."""
        return with_kept_forms(base) if self.asks_model else base

    def read_answer(self, raw: str) -> Tuple[str, Answers]:
        """The raw answer without its "kept_forms" key, and the kept forms it held.

        Each entry is read as a KeptForms on its own: one the model got wrong is
        dropped, and its word is then searched by stem, without losing the rest
        of the answer or the other words.
        """
        answers: Answers = []
        if not self.asks_model:
            return raw, answers
        try:
            data = json.loads(raw)
        except ValueError:
            return raw, answers   # the caller's own validation reports the broken JSON
        if not isinstance(data, dict) or "kept_forms" not in data:
            return raw, answers
        entries = data.pop("kept_forms")
        if isinstance(entries, list):
            for entry in entries:
                try:
                    read = KeptForms.model_validate(entry)
                except ValidationError:
                    log.info("kept_forms entry dropped: %r", entry)
                    continue
                answers.append((read.word, read.forms))
        return json.dumps(data), answers

    def decide(self, answers: Answers) -> Dict[str, List[str]]:
        """The forms each colliding word must match in ({} for none), from the
        reviewed pairs and the model's *answers* (read_answer)."""
        if not self.counts:
            return {}
        try:
            stem_collisions = _services.stem_collisions()
        except ImportError as exc:
            log.warning("Allowed forms not decided (%s) — searching by stem", exc)
            return {}
        decided = {word: list(forms)
                   for word, forms in stem_collisions.decide(self.counts, answers).items()}
        if decided:
            log.info("Allowed forms: %s", decided)
        return decided

    def log_undecided_words(self, augmented_question: str, decided: Dict[str, List[str]]) -> None:
        """Log searched words with colliding forms nobody judged against them.

        These come from the vocabulary or from the model's own wording, not from
        the question, so the model was not asked about them. They are searched by
        stem. The log is the material for backend/vocabulary/lists/stem_collisions.yaml.
        """
        if not self.counts:
            return
        try:
            stem_collisions = _services.stem_collisions()
            word_form_counts = _services.word_form_counts()
        except ImportError:  # outside the backend
            return
        searched = list(dict.fromkeys(
            word for terms in _TEXT_MATCH_WORDS_RE.findall(augmented_question)
            for word in re.findall(r"[a-z]+", terms.lower())))
        open_words = [w for w in searched if w not in decided]
        # {} when the catalogue cannot answer (lookup catches that).
        undecided = [e for e in word_form_counts.lookup(open_words).values()
                     if stem_collisions.open_forms(e)]
        for item in undecided:
            log.info("Searched by stem although it collides: %s (%d datasets; own forms %d; "
                     "nobody judged %s)",
                     item.word, item.stem_docs, stem_collisions.family_docs(item),
                     ", ".join(f"{form} {item.count(form)}"
                               for form in stem_collisions.open_forms(item)[:5]))
