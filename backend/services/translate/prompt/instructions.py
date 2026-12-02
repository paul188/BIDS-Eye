"""
The instructions of the two SQL prompts, and how a generation request is put
together.

  system_prompt()      the rules the SQL model writes a query by
  user_prompt()        schema, examples and the request, within the size guard
  correction_prompt()  the request to repair a query PostgreSQL rejected

The schema text comes from schema_ddl.py and the examples from examples.py;
text_to_sql.py sends the prompts.
"""

from __future__ import annotations

import logging
from typing import List

from services.translate.prompt.examples import format_examples

log = logging.getLogger(__name__)

# Whole prompt character guard, including system policy and generated schema.
# This is deliberately a conservative growth safeguard, not a token counter.
SQL_PROMPT_CHAR_BUDGET = 48_000


def system_prompt(long_text_phrase: str) -> str:
    """The rules of SQL generation.

    *long_text_phrase* names the long text columns the database has
    ("d.description_text or d.readme_text"): the model is told not to search
    them with ILIKE.
    """
    instructions = (
        "## 1. The resolved filters\n"
        "The request comes with [Resolved DB filters]: each line is a complete condition. "
        "Copy each one VERBATIM into WHERE and AND them together; never shorten, merge or "
        "rewrite them.\n"
        "- A 'diagnosis:' line pairs the EXISTS on bids_participants with a text fallback, "
        "because most datasets about a disease have no diagnosis rows: "
        "(EXISTS (SELECT 1 FROM bids_participants p2 WHERE p2.dataset_id = d.id "
        "AND p2.diagnosis IN ('...')) OR text_match('...', 'short')). Keep the whole "
        "parenthesised expression, every term inside text_match, and an AND text_match(...) "
        "that some lines add after it. Add a diagnosis filter only from such a line.\n"
        "- 'scan X:' and 'scan task X:' for the same term are two separate EXISTS: keep both.\n"
        "- A 'participant sex:', 'participant age:' or 'participant sex and age:' line is its "
        "own condition: write no other condition on sex or age, and never combine sex, age and "
        "diagnosis in one EXISTS (that demands one participants row with all three, and most "
        "datasets record only some of them).\n"
        "- A 'subject count: HAVING ...' line is the HAVING clause after GROUP BY d.id.\n"
        "- [VOCABULARY MISS] lists terms without a code: use only the text_match(...) it shows, "
        "never a condition on o.task, o.datatype, o.suffix or p.diagnosis.\n"
        "## 2. Words that add no condition\n"
        "- 'patients', 'participants', 'subjects' mean the study participants, not a diagnosis: "
        "never write `p.diagnosis != 'healthy_volunteer'` for them.\n"
        "- 'healthy', 'normal', 'controls': no diagnosis filter and no text_match. Most datasets "
        "include healthy participants and few record it.\n"
        "- Words about the request rather than the data: what the asker wants to do with it "
        "('for machine learning', 'for classification', 'to test my pipeline'); wishes about "
        "quality, difficulty or documentation ('standard', 'simple', 'non-trivial', 'well "
        "documented', 'labeled', 'complete', 'sufficient sample size', 'images included'); file "
        "formats; what a publication reports; a dataset named only as an example or comparison "
        "('like ABIDE', 'similar to DEAP'), and a modality named only in such a comparison "
        "('EEG data, similar to the fMRI collection X' asks for EEG). A condition on them "
        "returns nothing.\n"
        "## 3. Code columns\n"
        "diagnosis, task, datatype and suffix hold normalized codes, never text_match or ILIKE. "
        "For datatype and suffix use ONLY the codes the schema lists, never raw BIDS values "
        "such as 'T1w', 'T2w', 'bold', 'dwi', 'anat', 'func', 'eeg'/'meg' as datatype, 'beh', "
        "'ieeg', 'fmap', 'perf', 'nirs'. Filter a modality by datatype ONLY: do NOT add a "
        "suffix IN list for the same modality (structural MRI → just "
        "`datatype = 'anatomical_mri'`).\n"
        "## 4. Text search\n"
        "text_match('<keyword>') is a search macro that the system expands into a full-text "
        "predicate over the dataset's name, description, study fields and README. It is a "
        "boolean condition and combines with AND / OR / NOT. Use it only for a subject the DATA "
        "must be about and that no resolved filter line covers.\n"
        "- Use the single most distinctive keyword (for 'drinking alcohol' write "
        "text_match('alcohol')): several words in one term must ALL occur, so add words only "
        "when each one is essential.\n"
        "- Separate alternatives with ' | ': text_match('anaesthesia | anesthesia'). Word forms "
        "are matched automatically ('depression' also finds 'depressive').\n"
        f"- Never write ILIKE on {long_text_phrase} to look for a word; the one exception is "
        "a URL fragment such as '%doi.org%', which text_match cannot find. "
        "d.name ILIKE '%word%' only when the question asks for a word in the dataset name or "
        "title. ILIKE is right for short fields: d.license, unnest(d.paper_references), "
        "scanner strings in other_entities.\n"
        "## 5. And, or\n"
        "Data types or groups listed as options ('fMRI, EEG or fNIRS', 'brain signals (fMRI, "
        "EEG, fNIRS)', 'MI, ERP and SSVEP paradigms' as kinds of dataset) mean ANY of them: "
        "join their conditions with OR. Use AND only when one dataset must contain all of them "
        "('simultaneous EEG and fMRI', 'T1w and BOLD for every subject').\n"
        "## 6. Query shape\n"
        "Follow the query conventions at the end of the schema. No LIMIT unless the question "
        "asks for 'top N'.\n"
    )

    return ("You generate PostgreSQL queries for the BIDS-Eye neuroimaging dataset catalog.\n\n"
            f"{instructions}"
            "Return only the SQL query, with no explanation or markdown fences.\n")


def user_prompt(schema_ddl: str, augmented_question: str, examples: List[dict],
                system_prompt: str) -> str:
    """The user message of SQL generation: schema, examples, then the request."""
    # Keep live context together in the user message, with the actionable request
    # last. Drop complete lower-ranked examples if the full request grows beyond
    # the character guard; never truncate an SQL example mid-statement.
    schema_section = (
        '<database_schema authority="only available tables and columns">\n'
        f"{schema_ddl}\n</database_schema>"
    )
    request_section = f"<current_request>\n{augmented_question}\n</current_request>"
    base_prompt = f"{schema_section}\n{request_section}"
    # "Illustrative only" made the model drop parts of a matching example
    # (the text fallback of "7 Tesla" in 2 of 4 live runs, 2026-11-15).
    examples_open = ('<examples purpose="correct SQL for similar requests; when one matches '
                     'the current request, keep every part of its WHERE clause">\n')
    examples_close = "\n</examples>\n"
    example_budget = max(
        0,
        SQL_PROMPT_CHAR_BUDGET - len(system_prompt) - len(base_prompt)
        - len(examples_open) - len(examples_close),
    )
    examples_block = format_examples(examples, max_chars=example_budget)
    examples_section = (
        f"{examples_open}{examples_block}{examples_close}" if examples_block else ""
    )
    prompt = f"{schema_section}\n{examples_section}{request_section}"
    if len(system_prompt) + len(prompt) > SQL_PROMPT_CHAR_BUDGET:
        log.warning(
            "SQL prompt exceeds %d-character guard before examples (system=%d, user=%d)",
            SQL_PROMPT_CHAR_BUDGET, len(system_prompt), len(prompt),
        )
    return prompt


def correction_prompt(question: str, schema_ddl: str, sql: str, db_error: str) -> str:
    """The request to fix *sql*, which PostgreSQL rejected with *db_error*."""
    return (
        "A PostgreSQL query failed. Fix it and return ONLY the corrected SQL — "
        "no explanation, no markdown fences. Change only what the error requires; "
        "keep the SELECT list and the rest of the query as they are.\n\n"
        f"Original question:\n{question}\n\n"
        f"Database schema:\n{schema_ddl}\n\n"
        f"Failed SQL:\n{sql}\n\n"
        f"PostgreSQL error:\n{db_error}"
    )
