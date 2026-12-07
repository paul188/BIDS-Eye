"""Smoke test: python -m preprocess "a question" (from backend/llm/)."""
from preprocess import create_query_plan

import sys

_EXAMPLE = "Find datasets with at least 15 male ambidextrous participants diagnosed with schizophrenia"

query = sys.argv[1] if len(sys.argv) > 1 else _EXAMPLE
print(f"Query: {query}\n")

result = create_query_plan(query)
print(result.model_dump_json(indent=2))
