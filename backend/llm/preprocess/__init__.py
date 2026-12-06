"""
backend/llm/preprocess/
----------------------------
Stage 1 of the Text-to-SQL pipeline.

Flow:
  User query
      │
      ▼
  create_query_plan()          ← initial_plan.py
      │  returns PlanAnswer (the model's answer, wording rules applied)
      │
      ▼
  relation, describing, name, topic and alternative checks   ← pipeline.py
      │  each returns a changed copy; check_plan() returns CheckedPlan
      │
      ▼
  RAG  (backend/vocabulary/retriever.py MetadataRetriever)
      │  receives build_rag_requests(CheckedPlan)
      │  returns resolved canonical codes per term
      │  scan terms are searched across datatype + suffix + task simultaneously
      │
      ▼
  augment_with_rag()          ← augment.py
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

Modules, in import order (each uses only those before it):
  filters.py   The filter lines and notes augment.py writes (Filters); the SQL model gets them as text.
  plan.py      The plan the model returns (PlanAnswer), after the checks (CheckedPlan) and after RAG (AugmentedQueryPlan).
  prompt.py    The system prompt of the planning call.
  query_string_processing.py  The question's words for the model: shorthands, stem collisions (shown, answer read, decided).
  initial_plan.py  The model call: a question in, the model's PlanAnswer out (create_query_plan,
                   plan_with_kept_forms).
  rag.py       What to look up in the vocabulary for a plan, and the scored filters that come back.
  topics.py    Topics: a qualified subject, searched as one unit; description alternatives.
  augment.py   The plan with RAG results: filter lines and the augmented question (augment_with_rag).
  pipeline.py  The full pipeline: question → PlanAnswer → CheckedPlan → RAG → AugmentedQueryPlan (run_pipeline).
  service_layer_imports.py  the only imports from backend/services; ImportError outside the backend
  settings.py  the environment variables it reads (settings_obj), typed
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
from .query_string_processing import (  # noqa: F401
    Shorthands,
    StemCollisions,
    PlannerInput,
)
from .initial_plan import (  # noqa: F401
    create_query_plan,
    plan_with_kept_forms,
)
from .rag import (  # noqa: F401
    build_rag_requests,
    is_healthy_term,
)
from .topics import (  # noqa: F401
    check_description_alternatives,
    check_plan,
    check_scan_term_alternatives,
)
from .topic_lookup import (  # noqa: F401
    resolve_topic,
    resolve_topics,
)
from .augment import (  # noqa: F401
    augment_with_rag,
)
from .pipeline import (  # noqa: F401
    run_pipeline,
)
