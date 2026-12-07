"""Scans: the recordings and tasks a dataset must have ("resting-state fMRI", "EEG or MEG").

A scan term resolves to codes in three columns of one table: datatype,
suffix and task. Each term becomes one or two lines:
    scan "fMRI": EXISTS (... o2.datatype = 'func' OR o2.suffix = 'bold')
    scan "resting state": (EXISTS (... o2.task IN (...)) OR text_match(...))
A list of alternatives ("EEG, MEG or iEEG", ScanRequirement.any_of) becomes
one line joined with OR. A BIDS filename entity ("dir-AP"), file-name
ending ("_eeg.edf") or file format (".bvec") is a condition on the files
(bids_entities.file_condition). An excluded scan has a line of its own.

Not a SearchField (base.py): one term can give two lines, a list joins
several terms into one, and a list takes in the unknown terms of other
fields too. lines() writes them all at once.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Collection, Dict, List, Sequence, Set, Tuple

from vocabulary.words.bids_entities import file_condition
from vocabulary.words.recording_terms import terms as recording_terms
from vocabulary.lookup.retriever import is_listed
from sqlglot import exp
from vocabulary.text_search.text_terms import MODE_ALSO, MODE_LOOSE, MODE_SHORT

from ... import service_layer_imports as _services
from ...filters import FilterKind, FilterLine
from ...plan import CatalogueField, CodesByField, PlanAnswer, RagResults
from ..sql_writer import Condition, SqlWriter
from .base import term_key

log = logging.getLogger("preprocess")

# The fields a scan term is looked up in, in the order its conditions are written.
FIELD_ORDER = tuple(CatalogueField(f.value) for f in _services.fields().FileField)
SCAN_FIELD_NAMES = frozenset(f.value for f in FIELD_ORDER)

CodesByTerm = Dict[str, Dict[CatalogueField, List[str]]]


def _names_only_recordings(term: str) -> bool:
    """True for a term made only of modality words ("fMRI", "task fMRI", "EEG data")."""
    listed = recording_terms()
    words = [w for w in re.findall(r"[a-z0-9*]+", term.lower()) if w not in listed.around_recording]
    return bool(words) and all(w in listed.recording_kinds for w in words)


def _excluded_codes(term: str, field_codes: Dict[CatalogueField, List[str]]) -> Dict[CatalogueField, List[str]]:
    """The codes that state an excluded scan term: its tasks, else its suffixes, else its datatypes.

    "MP2RAGE" resolves to its suffix and to the anatomical datatype it belongs
    to. Excluding the datatype would remove every anatomical scan ("MPRAGE,
    not MP2RAGE" found nothing), so a datatype counts only without a suffix.
    Empty for a term that may be a file type or a task ("attention" is the
    suffix att and tasks, "physio" a suffix and meditation tasks): a request
    for it accepts either, but excluding both would remove too much. Also
    empty for a suffix or datatype the vocabulary does not list the term under:
    "structural scan" is the anatomical datatype and only similar to T2w.
    """
    if (field_codes.get(CatalogueField.SUFFIX) and field_codes.get(CatalogueField.TASK)
            and not field_codes.get(CatalogueField.DATATYPE) and not _names_only_recordings(term)):
        return {}
    fields = [CatalogueField.SUFFIX, CatalogueField.DATATYPE]
    fields.insert(len(fields) if _names_only_recordings(term) else 0, CatalogueField.TASK)
    for field in fields:
        if field_codes.get(field):
            return {field: field_codes[field]} if field == CatalogueField.TASK or _names_codes(term, field) else {}
    return {}


def _names_codes(term: str, field: CatalogueField) -> bool:
    """True when the vocabulary lists the term in *field*, as typed or without filler ("T1w images")."""
    bare = " ".join(w for w in term.split() if w.lower() not in recording_terms().around_recording)
    return any(is_listed(field.value, form) for form in (term, bare) if form)


def _place_in_lists(term_conditions: List[Tuple[str, exp.Expr]], any_of_lists: List[List[str]],
                    sql: SqlWriter) -> Tuple[List[FilterLine], Dict[int, Dict[str, exp.Expr]]]:
    """The scan lines of the terms in no list of alternatives, and per list
    the condition of each listed term (term_key → condition)."""
    any_of_index = {term_key(term): i for i, terms in enumerate(any_of_lists) for term in terms}
    lines: List[FilterLine] = []
    held_by_list: Dict[int, Dict[str, exp.Expr]] = {}
    for term, condition in term_conditions:
        index = any_of_index.get(term_key(term))
        if index is None:
            lines.append(FilterLine(kind=FilterKind.SCAN, terms=[term], condition=condition))
            continue
        held = held_by_list.setdefault(index, {})
        key = term_key(term)
        # A term with a modality and a task condition matches on either.
        held[key] = sql.widen(held[key], condition) if key in held else condition
    return lines, held_by_list


@dataclass
class ScanLines:
    """What lines() writes."""
    asked: List[FilterLine]
    excluded: List[FilterLine]
    # Every field's unresolved terms still left for the VOCABULARY MISS block.
    unresolved: Dict[str, List[str]]


class Scans:

    def excluded_keys(self, plan: PlanAnswer) -> Set[str]:
        """The scan terms the dataset must not have, as term_key. A term another
        requirement asks for stays asked, as with Diagnoses.excluded_keys."""
        asked = {term_key(t) for r in plan.scan_requirements if r.required for t in r.scan_terms}
        return {term_key(t) for r in plan.scan_requirements if not r.required
                for t in r.scan_terms if t and t.strip()} - asked

    @staticmethod
    def codes_by_term(resolved: CodesByField) -> CodesByTerm:
        """term → {datatype/suffix/task: codes}, every resolved scan term."""
        by_term: CodesByTerm = {}
        for field, term_to_codes in resolved.items():
            if field in FIELD_ORDER:
                for term, codes in term_to_codes.items():
                    if codes:
                        by_term.setdefault(term, {})[field] = codes
        return by_term

    def asked_codes(self, plan: PlanAnswer, resolved: CodesByField) -> CodesByTerm:
        """codes_by_term without the excluded terms."""
        excluded = self.excluded_keys(plan)
        return {t: c for t, c in self.codes_by_term(resolved).items() if term_key(t) not in excluded}

    @staticmethod
    def with_alternatives(plan: PlanAnswer, term: str, text: Condition, sql: SqlWriter) -> Condition:
        """*text* OR a search for the other words of a scan term.

        The other words (scan_term_alternatives, checked against the catalogue
        by check_scan_term_alternatives): an ERP study that says only
        "oddball" or "P300". A dataset that has only them ranks after those
        with the user's words.
        """
        alternatives = {term_key(e.term): e.alternatives
                        for e in plan.scan_term_alternatives if e.alternatives}.get(term_key(term))
        return sql.any_of([text, sql.text(alternatives, MODE_ALSO) if alternatives else None])

    def lines(self, plan: PlanAnswer, resolved: CodesByField,
              unresolved: Dict[str, List[str]], sql: SqlWriter,
              skip_fields: Collection[str] = ()) -> ScanLines:
        """The asked and excluded scan lines.

        *unresolved* holds every field's unresolved terms; a list of
        alternatives takes in those of any field but *skip_fields*.
        """
        excluded_scans = self.excluded_keys(plan)
        scan_by_term = self.codes_by_term(resolved)
        # Excluded scans have lines of their own (excluded_lines), and are
        # not searched for by the VOCABULARY MISS block.
        excluded_by_term = {t: scan_by_term.pop(t) for t in list(scan_by_term) if term_key(t) in excluded_scans}
        unresolved = {field: list(terms) for field, terms in unresolved.items()}
        unknown_scans = unresolved.pop(RagResults.SCAN, [])
        excluded_unknown = [t for t in unknown_scans if term_key(t) in excluded_scans]
        if len(unknown_scans) > len(excluded_unknown):
            unresolved[RagResults.SCAN] = [t for t in unknown_scans if t not in excluded_unknown]

        def with_alternatives(term: str, text: Condition) -> Condition:
            return self.with_alternatives(plan, term, text, sql)

        # Alternatives ("X, Y or Z", ScanRequirement.any_of): the conditions of
        # the listed terms become ONE line joined with OR, so the SQL model copies
        # the "or" instead of deciding between AND and OR itself. A negated list
        # has its own lines (excluded_lines).
        any_of_lists: List[List[str]] = [
            list(dict.fromkeys(t for t in req.scan_terms if t and t.strip()))
            for req in plan.scan_requirements
            if req.any_of and req.required and not req.same_subject
        ]
        # "EEG during sleep or anesthesia" sometimes comes back as one list of
        # EEG, sleep and anesthesia (1 of 3 runs, 2026-11-15). Read as written,
        # that returns every EEG dataset. One modality next to two or more tasks
        # is the modality the tasks belong to: it leaves the list and is required.
        # (Two modalities, "EEG or MEG", and one of each, "EEG or sleep", stay.)
        task_terms = {term_key(t) for t, codes in scan_by_term.items() if CatalogueField.TASK in codes}
        resolved_terms = {term_key(t) for t in scan_by_term}
        for terms in any_of_lists:
            modalities = [t for t in terms
                          if term_key(t) in resolved_terms and term_key(t) not in task_terms]
            if len(modalities) == 1 and len(terms) - 1 >= 2:
                terms.remove(modalities[0])
        any_of_lists = [terms for terms in any_of_lists if len(terms) > 1]

        # A scan term that is a BIDS filename entity ("dir-AP", "acq-highres"), a
        # file-name ending ("_desc-preproc_bold.nii.gz") or a file format (".bvec")
        # is a property of the files (backend/vocabulary/words/bids_entities.py), not a
        # word of the README: as text, "dir-AP and dir-PA" found 1 of 58 datasets.
        # build_rag_requests does not look such terms up.
        entity_terms = self.file_terms(plan, excluded_scans)
        unknown_scans = unresolved.get(RagResults.SCAN, [])
        if entity_terms and unknown_scans:
            unresolved[RagResults.SCAN] = [t for t in unknown_scans if t not in entity_terms]
            if not unresolved[RagResults.SCAN]:
                del unresolved[RagResults.SCAN]

        term_conditions: List[Tuple[str, exp.Expr]] = list(entity_terms.items()) + [
            (term, condition) for term, field_codes in scan_by_term.items()
            for condition in self._term_conditions(term, field_codes, with_alternatives, sql)]
        lines, any_of_conditions = _place_in_lists(term_conditions, any_of_lists, sql)

        # One line per list of alternatives. A listed term the vocabulary does not
        # know joins the OR as a text search and leaves the VOCABULARY MISS note,
        # whose text filters are required one by one.
        for index, terms in enumerate(any_of_lists):
            held = any_of_conditions.get(index, {})
            for term in terms:
                if term_key(term) in held:
                    continue
                for field_name, missed in unresolved.items():
                    if field_name not in skip_fields and any(term_key(m) == term_key(term) for m in missed):
                        text_only = with_alternatives(term, sql.text([term], MODE_LOOSE))
                        if text_only:
                            held[term_key(term)] = text_only
                            unresolved[field_name] = [m for m in missed if term_key(m) != term_key(term)]
                        break
            listed = [term for term in terms if term_key(term) in held]
            if len(listed) > 1:
                joined = sql.any_of(held[term_key(term)] for term in listed)
                lines.append(FilterLine(kind=FilterKind.SCAN_ANY_OF, terms=listed, condition=joined))
            elif listed:
                lines.append(FilterLine(kind=FilterKind.SCAN, terms=listed, condition=held[term_key(listed[0])]))
        unresolved = {field: terms for field, terms in unresolved.items() if terms}
        return ScanLines(
            asked=lines,
            excluded=self.excluded_lines(plan, excluded_by_term, scan_by_term, excluded_unknown, sql),
            unresolved=unresolved,
        )

    @staticmethod
    def file_terms(plan: PlanAnswer, excluded_keys: Set[str]) -> Dict[str, exp.Exists]:
        """term → its condition on the files, for each asked scan term that names files."""
        objects_table = CatalogueField.SUFFIX.stored.table
        return {term: condition for r in plan.scan_requirements for term in r.scan_terms
                if term and term_key(term) not in excluded_keys
                and (condition := file_condition(term, objects_table)) is not None}

    @staticmethod
    def _term_conditions(term: str, field_codes: Dict[CatalogueField, List[str]],
                         with_alternatives, sql: SqlWriter) -> List[exp.Expr]:
        """The conditions of one resolved scan term: one, or a recording and a task.

        Modality (datatype + suffix) uses OR — a file qualifies if it matches
        the modality by EITHER its folder (datatype) OR its file suffix.
        Task gets a separate EXISTS so compound terms like "resting state fMRI"
        correctly emit both a modality filter and a task filter.
        datatype, suffix and task are columns of one table, so the codes of one
        term can share an EXISTS (sql.exists() checks that their .stored agree).
        """
        modality_conds: List[exp.Expr] = []   # datatype + suffix codes
        task_conds: List[exp.Expr] = []       # task codes

        for field in FIELD_ORDER:
            if field not in field_codes:
                continue
            cond = sql.is_one_of(sql.stored(field), field_codes[field])
            if field == CatalogueField.TASK:
                task_conds.append(cond)
            else:
                modality_conds.append(cond)

        # If a term resolves to BOTH modality codes AND task codes, combine
        # everything into one OR EXISTS — matching any of the codes increases
        # confidence that the term is present, so OR is correct within a term.
        # Example: "attention" → (suffix='att' OR task IN (attention_tasks))
        #
        # If the term resolved to ONLY modality codes (e.g. "fMRI", "EEG"),
        # emit a single modality EXISTS with OR between datatype and suffix.
        # If the term resolved to ONLY task codes (e.g. "resting state",
        # "working memory"), emit a separate task EXISTS.
        # A term that names a task ("resting state") must not be satisfied by
        # a data type it merely resembles: "resting state" fuzzy-matches the
        # datatype synonyms "resting state fMRI" / "resting-state EEG", and
        # (datatype IN (fMRI, EEG) OR task IN (rest ...)) is true for every
        # fMRI and EEG dataset. With task codes present, datatype codes are
        # dropped; suffix codes stay only when no datatype matched (the
        # "attention" -> suffix 'att' OR attention tasks case).
        # A term made only of modality words ("fMRI", "task fMRI", "EEG data")
        # is the opposite case: it names a data type, and the generic task
        # code it also matches ('bold_acquisition_general') must not replace it.
        if task_conds and CatalogueField.DATATYPE in field_codes:
            if _names_only_recordings(term):
                task_conds = []
            else:
                modality_conds = []
        if modality_conds and task_conds:
            # Single OR EXISTS across all fields for this term
            coded = sql.exists(FIELD_ORDER, sql.any_of(modality_conds + task_conds))
            return [sql.widen(coded, with_alternatives(term, sql.task_text([term])))]
        conditions: List[exp.Expr] = []
        # Modality EXISTS: OR between datatype and suffix so partially-annotated
        # files still match (e.g. file has suffix=fmri_bold but no explicit datatype).
        if modality_conds:
            conditions.append(sql.exists(FIELD_ORDER, sql.any_of(modality_conds)))
        # Task EXISTS: separate from modality so both constraints apply independently.
        # e.g. "resting state fMRI" → fMRI modality EXISTS AND resting_state task EXISTS
        if task_conds:
            coded = sql.exists([CatalogueField.TASK], sql.any_of(task_conds))
            conditions.append(sql.widen(coded, with_alternatives(term, sql.task_text([term]))))
        return conditions

    def excluded_lines(self, plan: PlanAnswer, excluded: CodesByTerm, asked: CodesByTerm,
                       unresolved: Sequence[str], sql: SqlWriter) -> List[FilterLine]:
        """One line per scan the dataset must not have (ScanRequirement.required = False).

        A task is stated by its codes or by its words in the name, description or
        study fields; a README mention alone does not exclude (as for
        Diagnoses.excluded_lines). Terms the vocabulary does not know are
        excluded by those words. Terms of one kind are excluded one by one ("no
        EEG or MEG"); a recording with its task ("no resting-state fMRI") only
        where the dataset has both.

        No line, so that the compiler leaves the plan to the SQL model: "not both
        in one subject", an exclusion whose codes a required term has too, and a
        term without codes to exclude (_excluded_codes).
        """
        excluded_codes = {term_key(t): _excluded_codes(t, codes) for t, codes in excluded.items()}
        unknown = {term_key(t) for t in unresolved}
        # A required sequence does not ask for the whole datatype either.
        asked_codes = {(field, code) for term, field_codes in asked.items()
                       for field, codes in _excluded_codes(term, field_codes).items() for code in codes}

        objects_table = CatalogueField.SUFFIX.stored.table

        def stated(term: str) -> Condition:
            on_files = file_condition(term, objects_table)
            if on_files is not None:
                return on_files
            field_codes = excluded_codes.get(term_key(term), {})
            if not field_codes:
                return sql.text([term], MODE_SHORT) if term_key(term) in unknown else None
            (field, codes), = field_codes.items()
            if any((field, code) in asked_codes for code in codes):
                log.info("Excluded scan %r shares codes with a required one: no filter line", term)
                return None
            coded = sql.exists([field], sql.is_one_of(sql.stored(field), codes))
            return sql.widen(coded, sql.task_text([term]) if field == CatalogueField.TASK else None)

        keys = self.excluded_keys(plan)
        lines: Dict[str, FilterLine] = {}   # by its text: a line once
        for requirement in plan.scan_requirements:
            if requirement.required or requirement.same_subject:
                continue
            terms = [t for t in dict.fromkeys(requirement.scan_terms) if term_key(t) in keys]
            recordings = [t for t in terms if term_key(t) not in unknown
                          and CatalogueField.TASK not in excluded_codes.get(term_key(t), {})]
            together = not requirement.any_of and 0 < len(recordings) < len(terms)
            for group in ([terms] if together else [[t] for t in terms]):
                found = [c for c in map(stated, group) if c]
                if len(found) < len(group):
                    continue
                line = FilterLine(kind=FilterKind.NOT_SCAN, terms=group, condition=sql.not_all_of(found))
                lines.setdefault(line.render(), line)
        return list(lines.values())
