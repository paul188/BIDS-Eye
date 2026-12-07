"""The vocabulary lookup of one term, the way a search does it.

A diagnosis term goes in as a participant group's diagnosis, a scan term as
a scan requirement; preprocess.resolve.rag.build_rag_requests() decides what is
looked up (it drops "patients", "healthy controls" and the like), and the
retriever is called as preprocess/pipeline.py calls it. Left out: the
database back-check that drops codes no dataset has (it needs the database,
and a code the vocabulary gives wrongly is wrong either way).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List

REPO = Path(__file__).resolve().parents[2]
for path in ("backend", "backend/llm", "backend/vocabulary", "BIDS-SQL"):
    if str(REPO / path) not in sys.path:
        sys.path.insert(0, str(REPO / path))
# BIDS-SQL reads these at import; nothing here connects to a database.
for name in ("METADATA_DB_HOST", "METADATA_DB_USER", "METADATA_DB_PASSWORD", "METADATA_DB_NAME"):
    os.environ.setdefault(name, "unused")

FIELDS = ("diagnosis", "scan")
SCAN_FIELDS = ("datatype", "suffix", "task")

_retriever = None


def retriever():
    global _retriever
    if _retriever is None:
        try:
            from vocabulary.lookup.retriever import NAME_INDEX_PATH, MetadataRetriever
        except ImportError:  # before the vocabulary folders
            from retriever import NAME_INDEX_PATH, MetadataRetriever
        _retriever = MetadataRetriever(str(NAME_INDEX_PATH))
    return _retriever


def plan_for(field: str, term: str):
    from preprocess.plan import PlanAnswer
    if field == "diagnosis":
        return PlanAnswer(natural_language_summary="",
                         groups=[{"group_name": "patients",
                                  "criteria": [{"attribute": "diagnosis", "terms": [term]}]}])
    if field == "scan":
        return PlanAnswer(natural_language_summary="", scan_requirements=[{"scan_terms": [term]}])
    raise ValueError(f"unknown field {field!r}")


def resolve(field: str, term: str) -> Dict[str, List[str]]:
    """{column: [codes]} for *term*; an empty dict when nothing is looked up
    or nothing is found. Columns: diagnosis, or datatype/suffix/task."""
    try:
        from preprocess.resolve.rag import build_rag_requests
    except ImportError:  # before preprocess/understand/ and resolve/
        from preprocess.rag import build_rag_requests

    found: Dict[str, List[str]] = {}
    for request in build_rag_requests(plan_for(field, term)):
        if request.field is None:
            scored = retriever().retrieve_scan_terms_scored(request.terms)
            for column, by_term in scored.items():
                for pairs in by_term.values():
                    found.setdefault(column, []).extend(c for c, _ in pairs)
        else:
            scored = retriever().retrieve_for_field_multi_scored(request.field.value, request.terms)
            for pairs in scored.values():
                found.setdefault(request.field.value, []).extend(c for c, _ in pairs)
    return {column: list(dict.fromkeys(codes)) for column, codes in found.items() if codes}
