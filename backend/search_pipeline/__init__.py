"""The stages of one search, one subpackage each (STAGES.md).

retrieve/, rank/, rerank/ and present/ are here; the others still live in
llm/preprocess (understand, resolve) and services/translate (compile).
services/stores (the records a search keeps) and services/query_guard.py (the
check every SQL passes) stay in services/: more than one stage uses them.
"""
