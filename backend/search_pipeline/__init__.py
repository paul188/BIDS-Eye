"""The stages of one search, one subpackage each (STAGES.md).

compile/, retrieve/, rank/, rerank/ and present/ are here; understand and
resolve are llm/preprocess/understand and llm/preprocess/resolve (installed
on their own). services/stores (the records a search
keeps), services/query_guard.py (the check every SQL passes) and
services/uncertain (how sure a match is) stay in services/: more than one
stage uses them.
"""
