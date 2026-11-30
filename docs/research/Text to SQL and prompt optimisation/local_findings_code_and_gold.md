# Local findings: code review of merged-line and failure analysis of the gold runs (2026-11-17)

Source: two read-only reviews done in this session. Not literature; these are measurements and code reading on BIDS-Eye itself. Scratch files of the failure analysis: /tmp/claude-1002/<project>/cfa0502f-ba18-4619-8165-81cdd4f4e445/scratchpad/failures/

## Gold-set state (runs cand6a / cand6b, commit b970547, 70 real requests)

| Run | Recall | R@20 | Precision | Empty |
|---|---|---|---|---|
| cand6a | 67% | 66% | 62% | 6 |
| cand6b | 69% | 67% | 59% | 6 |

43 requests fail (recall or precision < 60%) in at least one run (49 at the older 5f91230).

## Causes of remaining failures (primary cause per request, cand6a; "points" = mean-over-requests gain if fully fixed)

| Cause | Requests | Recall pts | Precision pts |
|---|---|---|---|
| A. Wish/redundant word required as README text on top of correct facts | qx06, qx01, qf26, qf29, qf07 | 7.1 | 0 |
| B. Recorded fact searched as text ("preprocessed" instead of bids_derivatives; dir/desc entities; channel types) | qf18, qf25, qf23, qx11, qx08, qf41 | 5.7 | 4.5 |
| C. Free-text concept needs exact word combination / no synonyms | qf19, qp07, qf42, qp11, qf30, qf13 | 6.9 | 4.6 |
| D. Concept-to-task list wrong/incomplete (language list holds gambling tasks; BCI lacks oddball/P300) | qf17, qp06, qp13, qf43 | 3.1 | 3.7 |
| E. Loose single word / any mention matches (`'syndrome'`, `'eating'`, `anxiety|fear|threat`) | qf01, qf10, qf14, qf33, qf28, qp08, qp09, qf38, qf36 | 0 | 11.0 |
| F. Condition built wrongly (session IS NULL, PET as CT, negated mask, MP2RAGE negation, `dir` key) | qp05, qf40, qf37, qf27, qf23 | 2.9 | 2.7 |
| G. Required condition silently dropped | qf03, qp10(B), qf34(B) | 0 | 1.5 |
| H. Relaxation drops the core requirement | qf31, qf32 | 1.5 | 3.1 |
| I. Participant facts loose or required where unrecorded | qp03, qf39 | 1.0 | 1.8 |
| J. Fallback 200-sample or text matching nothing | qf12, qf27 | 1.5 | 1.6 |
| K. Alternatives required together | qf16 | 1.5 | 0 |

Mechanism behind many false positives in C/D/B: `uncertain_tier.relax_tsquery` keeps "the rarer half" of a phrase in tier 1 (`emotional & state` → `emotional`, also `isolated`, `imagery`, `recognition`, `cortex`, `block`).

Variance: 47/70 requests had byte-identical SQL in both runs (cache); 23 differ, 9 change the score (qp10 precision 85%→40% when the paper condition is dropped; qf12/qf27 fallback vs empty). cand5b used the derivatives fact for qf25 and scored 77% recall / 96% precision — the cause-B fix works when the model happens to pick it.

Ranking: re-ranker off; order = matched codes + ts_rank. In large result sets top-20 precision ≈ overall precision (ordering adds nothing). Where a concept was dropped, relevant items sit low (qf03: 0/9 in top 20, median rank 111; qf39 AUC 0.16).

## Code review of merged-line (5b5dafd), confirmed defects

1. Self-correction re-rewrites already-tiered SQL with the raw question → invalid SQL → 200-dataset fallback (`routers/query.py:228-247`, `text_to_sql.py:546`, `sql_rewriter.py:537-555`). qf27b, qf12. ~½ day.
2. A rare description phrase (<3 matches) drops the whole text line including validated alternatives → no condition → whole catalogue (`preprocess.py:2215-2227`). Likely qf03. ~1 h.
3. Diagnosis text fallback strips "disorder": "eating disorders" → `eating:AB` (`RAG/text_terms.py:215-222,276-277`). qp08. ~1 h.
4. `_loose_core` keeps a generic word alone ("syndrome") (`services/text_search.py:404-439`); guard exists only in uncertain_tier. qf01. ~1 h.
5. Term resolving to datatype+suffix becomes `(datatype='anatomical_mri' OR suffix='mp2rage')` → any anatomical scan; negated → empty (`preprocess.py:2119-2128`). qf27. ~2 h.
6. Fuzzy vocabulary lookup (WRatio partial) maps short terms into long labels ("task-based" → release_from_suppression task) and makes it a hard EXISTS (`RAG/retriever.py:699-752`). qf29 empty. ~½ day.
7. Uncertain tier promotes any README/paper mention (drops `:AB` scope) — Alzheimer's tier-1 9/16 wrong, ADHD 5/5 wrong (`uncertain_tier.py:270-291,584-597`). Probably the largest single precision cost on "diagnosis + modality" searches. ~½ day + gold run.
8. Relaxed fallback drops only plain text conditions, never `(EXISTS task OR text)` → empty pages stay (`sql_rewriter.py:1242-1282`). ~1 day.
9. `_content_words` removes single words (deep, learning, quality) from real concepts: "deep brain stimulation" → "brain stimulation" (`preprocess.py:1758-1768`). ~1 h.
10. Few-shot pool (319 examples) contradicts SQL prompt rules: 24 diagnosis filters without text fallback, 13 filter healthy, 11 HAVING counts, 8 diagnosis+sex/age in one row; prompt says "keep every part of its WHERE clause". ~½ day + lint test.
11. relevance_score sums all matched codes; "MRI" (13 codes) swamps the diagnosis and text rank (`sql_rewriter.py:1532-1537`). ~1 h.
12. Interpretation cache stores relaxed/self-corrected/one-result translations forever; version hash misses participant_query_compiler.py, criteria.py, cohort_count.py, senses.yaml, word_forms.yaml (`interpretation_store.py:40-54`). ~1 h.

Suspected: "X patients and healthy controls" never compiles (control group stripped, compiler declines) → model path, more variance; no seed passed to Gemini and fallback models in the cascade; "CT" resolves to PET via PET-CT synonyms (qf40).

Reviewer's top 3 by gain/effort: (#2 + #4), (#1), (#3 + #5); then measure #7.
