"""
backend/llm/preprocess/
----------------------------
Stage 1 of the Text-to-SQL pipeline.

Flow:
  User query
      │
      ▼
  create_query_plan()          ← understand/initial_plan.py
      │  returns PlanAnswer (the model's answer, wording rules applied)
      │
      ▼
  relation, describing, name, topic and alternative checks   ← pipeline.py
      │  each returns a changed copy; check_plan() returns CheckedPlan
      │
      ▼
  RAG  (backend/vocabulary/lookup/retriever.py MetadataRetriever)
      │  receives build_rag_requests(CheckedPlan)
      │  returns resolved canonical codes per term
      │  scan terms are searched across datatype + suffix + task simultaneously
      │
      ▼
  augment_with_rag()          ← resolve/augment.py
      │  returns AugmentedQueryPlan with canonical codes filled in
      │
      ▼
  SQL generation LLM (profile sql, in backend/search_pipeline/compile/text_to_sql.py)

The LLM's job is STRUCTURAL ONLY:
  - Identify which terms are scan-related (put in ScanRequirement.scan_terms)
  - Identify participant filters (diagnosis, sex, age, handedness)
  - Identify dataset-level filters (author, funding, license, DOI)
  - Identify sidecar / JSONB filters (RepetitionTime > 2.0)

The RAG layer handles ALL cardinality decisions using threshold-based fuzzy
matching.  The LLM never sets expected code counts or classifies scan terms
into datatype vs suffix vs task.

Models and keys: profile initial_plan in backend/llm/llm_config.yaml (llm_client.py);
the env var that holds each provider's key is named there.

Two stages (STAGES.md); resolve/ may import understand/, never the reverse:
  understand/  the question read into a CheckedPlan: initial_plan.py (the model call,
               prompt.py, query_string_processing.py), wording.py, describing.py, topics.py
  resolve/     its terms looked up and written as filter lines: rag.py, fields/,
               topic_lookup.py, related.py, cohorts.py, sql_writer.py, augment.py
What both pass on and read:
  plan.py      The plan the model returns (PlanAnswer), after the checks (CheckedPlan) and after RAG (AugmentedQueryPlan).
  filters.py   The filter lines and notes augment.py writes (Filters); the SQL model gets them as text.
  service_layer_imports.py  the only imports from backend/services; ImportError outside the backend
  settings.py  the environment variables it reads (settings_obj), typed
pipeline.py runs both: question → PlanAnswer → CheckedPlan → RAG → AugmentedQueryPlan (run_pipeline).
"""
from __future__ import annotations

# The names other code uses. Tests import private helpers from their module.
from .filters import (  # noqa: F401
    ContradictionNote,
    DbMissNote,
    FilterKind,
    FilterLine,
    Filters,
    MissedTerm,
    VocabularyMissNote,
)
from .plan import (  # noqa: F401
    CodesByField,
    AugmentedQueryPlan,
    CheckedPlan,
    MetadataFilter,
    Ordering,
    ParticipantAttribute,
    ParticipantCriterion,
    ParticipantGroup,
    PlanAnswer,
    RAGRequest,
    RagResults,
    ResolvedTopic,
    ScanRequirement,
    ScoredFilter,
    SortKey,
    TermAlternatives,
    Topic,
)
from .understand.query_string_processing import (  # noqa: F401
    Shorthands,
    StemCollisions,
    PlannerInput,
)
from .understand.initial_plan import (  # noqa: F401
    create_query_plan,
    plan_with_kept_forms,
)
from .resolve.rag import (  # noqa: F401
    build_rag_requests,
    is_healthy_term,
)
from .understand.topics import (  # noqa: F401
    check_description_alternatives,
    check_plan,
    check_scan_term_alternatives,
)
from .resolve.topic_lookup import (  # noqa: F401
    resolve_topic,
    resolve_topics,
)
from .resolve.augment import (  # noqa: F401
    augment_with_rag,
)
from .pipeline import (  # noqa: F401
    run_pipeline,
)
