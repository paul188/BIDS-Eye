# How Bids-Eye search scores, tiers and orders results: the implicit mathematics (code reading, 2026-11-13)

Reading notes for this file:

- **All benchmark figures are development-set figures.** The 60 held-out questions (ids starting with "h", listed in `benchmarks/recall/held_out_questions.txt`) were skipped in every computation. No per-question held-out result, label or SQL was read.
- **Code version.** Line numbers refer to commit `2b46e3e` (2026-11-13 21:13:06). `backend/services/uncertain_tier.py` changed twice while I read it:
  - 21:05 read: `UNCERTAIN_POSSIBLE` defaulted to `true`, and the weaker form of a text condition was the whole condition with its tsqueries relaxed.
  - 21:07:56 (this is what `2b46e3e` contains): `UNCERTAIN_POSSIBLE` defaults to `false`, and the weaker form is only the relaxed text searches, ORed.
  - 21:16:15, commit `3b86d92`: paper text may also count as state 1. I did not analyse that commit and no saved output measures it.
- **"Computed"** means a read-only Python script over saved files, run from the session scratchpad `/tmp/claude-1002/<project>/401e23c4-0f2f-4eae-a898-fcd1bc2c58e8/scratchpad/` (`base_rates.py`, `tiers.py`, `tiers2.py`, `rag_scores.py`, `probe.py`). No database was queried and no LLM was called. The scripts are not in the repository.
- **Tier outputs are another session's work.** The files in `benchmarks/recall/work/uncertain/` were produced by applying the tier to the stored SQL of run C and executing it with psql on the evaluation copy. They are not runs through the API path, so the order inside a tier is not recorded.
- **PostgreSQL internals** (`ts_rank_cd`) are written from memory of the documentation and of `tsrank.c`; neither was re-fetched in this session.
- Links are relative to this file (`../../` is the repository root).

## 1. What is the full ordering key of a result page?

### Takeaway
The page order is a lexicographic tuple whose first element is the uncertain level, then (if the re-ranker ran) the LLM grade bucket, then the unweighted sum `relevance_score + text_rank`, then subject count, then id. With both switches off (the default), the outer page query has no ORDER BY at all and relies on the inner subquery's order, which has no id tie-break.

### Cited Findings
Notation for a dataset `d` in the result set:

| Symbol | Meaning | Values |
|---|---|---|
| `u(d)` | `uncertain_level` | 0, 1, (2) |
| `b(d)` | re-rank bucket | 0 = judged 1 to 3, 1 = not judged, 2 = judged 0 |
| `p(d)` | position in the judged list, sorted by (grade descending, SQL position) | integer, NULL when not judged above 0 |
| `R(d)` | `relevance_score` | ≥ 0 |
| `T(d)` | `text_rank` | [0, 1) |
| `n(d)` | `subject_count` | integer or NULL |

The four cases of `build_page_sql`:

| Case | Condition | Sort key (ascending unless marked) |
|---|---|---|
| A | tier on, no re-rank | `( u, −(R+T), −n NULLS LAST, id )` |
| B | re-rank ran | `( [u if tiered], b, p, −(R+T), −n NULLS LAST, id )` |
| C | no tier, no re-rank (default) | inner subquery only: `( −(R+T), −n NULLS LAST )`, no id |
| D | user asked for an order or a top N (`apply_relevance = False`) | the LLM's own ORDER BY; with the tier on it becomes `( u, −n NULLS LAST, id )` |

- Cases A and B: [sql_rewriter.py:263-283](../../backend/services/sql_rewriter.py).
- Case C: `order_clause` stays `""` unless tiered or re-ranked ([sql_rewriter.py:265-270](../../backend/services/sql_rewriter.py)); the inner order is `ORDER BY ranked.relevance_score + ranked.text_rank DESC, ranked.subject_count DESC NULLS LAST` ([sql_rewriter.py:738-739](../../backend/services/sql_rewriter.py)).
- In case C, when a question has neither scored codes nor a rank query, `_inject_relevance_cte` returns the SQL unchanged and the page has no ORDER BY anywhere — [sql_rewriter.py:693-695](../../backend/services/sql_rewriter.py). Confirmed by generating the page SQL offline (`probe.py`); not executed on a database.
- Case D: `apply_relevance = plan.result_limit is None and plan.order_by is None` — [text_to_sql.py:391](../../backend/services/text_to_sql.py). With the tier on, the outer clause is `ORDER BY uncertain_level, subject_count DESC NULLS LAST, id` ([sql_rewriter.py:266-269](../../backend/services/sql_rewriter.py)), which replaces the order the user asked for. Confirmed by generating the SQL offline (`probe.py`).
- In `R + T DESC` the terms that are absent are 0: `relevance_expr = "0"` without scored codes, `text_rank_expr = "0"` without a safe rank query — [sql_rewriter.py:699, 720](../../backend/services/sql_rewriter.py).
- Re-rank order: judged 3, 2, 1 sorted by `(−grade, SQL position)`, judged 0 last, unjudged in between — [rerank.py:214-222](../../backend/services/rerank.py), [sql_rewriter.py:278-282](../../backend/services/sql_rewriter.py).
- The re-ranker judges the first `RERANK_CANDIDATES = 40` rows of the case-A order, so with the tier on the candidates are filled from level 0 first — [query.py:187-190](../../backend/routers/query.py), [rerank.py:119](../../backend/services/rerank.py).
- Both switches default to off: `UNCERTAIN_TIER` ([uncertain_tier.py:109](../../backend/services/uncertain_tier.py)), `RERANK_ENABLED` ([rerank.py:116](../../backend/services/rerank.py)).
- Default page size 20, maximum 100 — [query.py:82-83](../../backend/routers/query.py).

### Inferences
- The tier is a strict primary key. No amount of code match, text rank or LLM grade lifts a level-1 dataset above a level-0 dataset. A level-1 dataset graded 3 by the re-ranker stays below a level-0 dataset graded 0.
- In case C, ties in `(R+T, n)` have no defined order, and SQL does not guarantee that a subquery's ORDER BY survives an outer `SELECT … LIMIT … OFFSET`. PostgreSQL keeps it in practice for this query shape; that is behaviour, not a guarantee. Paging with OFFSET over tied rows can repeat or skip datasets.
- `n` (subject count) as the tie-break is an implicit prior that larger datasets are more relevant. Nothing in the repository measures that.

### Gaps
- I did not execute any page query against a database, so the order is read from the generated SQL, not observed.
- No saved run has the re-ranker on (run labels say "rerank off"), so nothing here measures case B.

## 2. What is each component's range and distribution, and what does relevance_score measure?

### Takeaway
`relevance_score` is in practice a count of how many of the question's resolved vocabulary codes a dataset carries: almost every code weight is exactly 1.0. It measures neither the confidence that a query term means a code nor the probability that the dataset is relevant. `text_rank` lies in [0, 1), so whenever weights are 1.0 the sum behaves like the lexicographic pair (number of matched codes, text rank).

### Cited Findings
Definition:

```
R(d) = Σ over (f,c) in F of  w(f,c) · 1[ d has a row with field f = code c ]
F    = distinct (field, code) pairs resolved for the question, field ∈ {diagnosis, task, datatype, suffix}
w(f,c) = max over the question's terms of the resolver score of c   (default 1.0)
```

- SQL: `SUM(mc.score)` over a `matched_codes` VALUES list with one EXISTS per field — [sql_rewriter.py:656-718](../../backend/services/sql_rewriter.py).
- Fields: `_SCORABLE_FIELDS` — [sql_rewriter.py:89](../../backend/services/sql_rewriter.py), [preprocess.py:697](../../LLM_preprocessor/preprocess.py).
- Max over terms: [preprocess.py:1181-1185](../../LLM_preprocessor/preprocess.py). Default 1.0: [preprocess.py:726](../../LLM_preprocessor/preprocess.py).
- The docstring calls it "how well they match the query" — [preprocess.py:353-360](../../LLM_preprocessor/preprocess.py).

Where the weights `w` come from (`_match_yaml_term`):

| Resolution path | Weight | Line |
|---|---|---|
| Exact group name (all descendant codes) | 1.0 each | [retriever.py:618, 627](../../RAG/retriever.py) |
| Task term: label, synonym, group, scaffold, exact construct | 1.0 each | [retriever.py:405, 416-422](../../RAG/retriever.py) |
| Exact leaf listed under k concepts | 1/k each ("structural prior") | [retriever.py:434-440](../../RAG/retriever.py) |
| Fuzzy, WRatio = 100 | 1.0 | [retriever.py:691-695](../../RAG/retriever.py) |
| Fuzzy, one best label | WRatio/100, so in [0.88, 1.0) | [retriever.py:716](../../RAG/retriever.py), cutoff [retriever.py:166, 677](../../RAG/retriever.py) |
| Fuzzy, several tied labels | (share of tied labels leading to the code) × WRatio/100 | [retriever.py:722-727](../../RAG/retriever.py) |
| Fuzzy construct match | WRatio/100 for every linked task code | [retriever.py:536, 558](../../RAG/retriever.py) |
| Embedding fallback | cosine, ≥ 0.75 (BioLORD) or ≥ 0.65 (SapBERT) | [retriever.py:238-286](../../RAG/retriever.py) |

Observed values (computed, `rag_scores.py`: the local resolver on 23 sample terms, embedding fallback stubbed out):

| Term (field) | Codes | Weights | Max R |
|---|---|---|---|
| fMRI (datatype + suffix) | 2 | 1.0, 1.0 | 2 |
| working memory (task) | 35 | all 1.0 | 35 |
| decision making (task) | 46 | all 1.0 | 46 |
| resting state (task) | 24 | all 1.0 | 24 |
| epilepsy (diagnosis) | 13 | all 1.0 | 13 |
| healthy controls (diagnosis) | 11 | all 1.0 | 11 |
| autism spectrum (diagnosis) | 1 | 0.9 | 0.9 |
| trauma (diagnosis) | 6 | 0.6, 0.5, 0.3, 0.15 ×3 | 1.85 |

- Of the 23 sample terms, 21 gave only weights of exactly 1.0 — computed, `rag_scores.py` over [RAG/retriever.py](../../RAG/retriever.py).
- Number of scored codes per question in the paired text-rank run (148 usable development questions): median 4, mean 13.6, maximum 205; 10 questions have none — computed from [rank_on.json](../../benchmarks/recall/results/2026-11-13_main_01230a5_rankfix_rank_on.json), field `scored_filters`.
- In the same run 129 of 148 questions have a rank query, 120 have both a rank query and scored codes, 1 has neither — computed from the same file.
- Share of returned rows with `text_rank > 0`, over the 91 questions with a rank query and a non-empty result: mean 0.80, median 1.0; all rows positive in 53 questions, none in 5 — computed from the same file, field `text_rank_positive`.
- Result-set sizes in run C (164 development questions that did not fall back): 45 return nothing, 85 return 1 to 20 datasets, 34 return more than 20; median 4 — computed from [run C](../../benchmarks/recall/results/2026-11-13_167q_C_main_ranked_bad24b1.json).
- Uncertain level under the committed defaults (output `tier_v3_out.txt`): 7,204 rows at level 0 and 1,497 at level 1 over the development questions; 90 of 159 questions with relevant datasets get level-1 rows — computed from [tier_v3_out.txt](../../benchmarks/recall/work/uncertain/tier_v3_out.txt).

### Inferences
- **Two different quantities are conflated.** `w(f,c)` answers "how sure is the resolver that the user's term means code c" (a property of the query). Relevance of a dataset is a property of the pair (query, dataset). `R` multiplies the first by a 0/1 indicator and sums over codes, so its size is driven by how many codes a term expands to and how many of them one dataset happens to carry.
- A dataset with three of the 35 working-memory task codes scores 3, one with a single code scores 1. Both satisfy "has a working-memory task" equally. `R` rewards variety of task codes inside one dataset.
- If the codes of one term are alternative readings joined by OR, the probability that the term applies to `d` is a noisy-OR, `1 − Π over matched codes of (1 − w)`, which is already 1 after one exact code. Across terms joined by AND it is a product. The implemented sum is neither.
- Codes that a filter requires add the same constant to every row (every fMRI result gets +2 for `functional_mri` and `fmri_bold`), so they do not change the order within the set.
- Since `T < 1` and most weights are 1.0, one extra matched code outweighs any text evidence. `T` only decides among datasets with the same code count. The exception is fractional weights (0.88 to 0.99, or 1/k shares), where the addition does trade a code against text: 0.9 + 0.5 beats 1.0 + 0.3.
- Ranking matters on the first page for at most 34 of 164 questions (those with more than 20 results) while the tier is off. For the 45 empty and 85 short result sets the order is irrelevant to recall@20.

### Gaps
- The actual distributions of `R` and `T` over result rows cannot be computed from saved files: the result JSONs keep dataset ids and a count of positive text ranks, not the scores. It needs a database run that logs both columns.
- `F` contains every resolved code, whether or not the generated SQL uses it and whether or not it sits under a NOT. I did not check how often that happens.

## 3. What does ts_rank_cd with these weights and normalisation 32 compute, and what does adding it to relevance_score assume?

### Takeaway
`text_rank` is cover-density ranking: a weighted count of query matches, damped by distance for AND queries, squashed by `x/(1+x)`. It uses no document frequency and no length normalisation. Adding it to `relevance_score` assumes that one unit of "codes matched" equals one unit of squashed text score, which nothing in the code or the benchmark establishes.

### Cited Findings
- Expression: `COALESCE(ts_rank_cd('{0.05, 0.4, 0.6, 1.0}', ft.search_tsv, to_tsquery('english', q), 32), 0)` — [text_search.py:522-529](../../backend/services/text_search.py).
- Weights are in the order {D, C, B, A}: README 0.05, LLM profile 0.4, short fields 0.6, name 1.0 — [text_search.py:83-85](../../backend/services/text_search.py); field-to-label assignment in [migrate_add_search_tsv.sql:41-52](../../crawlers/migrate_add_search_tsv.sql).
- The comment gives the reason for flag 32: "scales the rank into 0..1 (rank / (rank + 1)), the range RAG scores use" — [text_search.py:86-87](../../backend/services/text_search.py).
- The rank is always computed on `search_tsv`, never on the paper column — [text_search.py:36-39](../../backend/services/text_search.py), [sql_rewriter.py:723-726](../../backend/services/sql_rewriter.py).
- What PostgreSQL computes (from memory of [the documentation](https://www.postgresql.org/docs/current/textsearch-controls.html#TEXTSEARCH-RANKING) and [tsrank.c](https://github.com/postgres/postgres/blob/master/src/backend/utils/adt/tsrank.c), function `calc_rank_cd`; method of Clarke, Cormack and Tudhope, "Relevance ranking for one to three term queries", 2000):

```
A cover e is a shortest stretch of the document that satisfies the query.
Cpos(e)  = |e| / Σ over matched positions p in e of 1/weight(label(p))     (harmonic mean of the weights)
noise(e) = number of positions inside e that are not query matches
W(d)     = Σ over covers e of  Cpos(e) / (1 + noise(e))
T(d)     = W / (1 + W)                                                      (flag 32)
```

- The documentation states that these ranking functions use no global information, and that flag 32 "is just a cosmetic change; it will not affect the ordering" — [PostgreSQL documentation, 12.3.3](https://www.postgresql.org/docs/current/textsearch-controls.html#TEXTSEARCH-RANKING) (from memory).
- Flags 1 and 2 (divide by document length) and 8 and 16 (divide by unique words) are not set; only 32 is — [text_search.py:87](../../backend/services/text_search.py).
- How the rank query is built — [text_search.py:310-320, 482-490](../../backend/services/text_search.py):
  - a normal term: all its words joined by AND;
  - a loose term: every word of the term joined by OR, including the common ones;
  - alternatives and separate text conditions: joined by OR;
  - negated terms: left out;
  - a requested title word: added with label A.

### Inferences
- **OR queries reduce to a weighted term count.** For a query that is an OR of single words every matching position is its own cover with no noise, so `W = 1.0·tf_A + 0.6·tf_B + 0.4·tf_C + 0.05·tf_D` and `T = W/(1+W)`. One hit gives:

| One match in | W | T |
|---|---|---|
| name (A) | 1.0 | 0.500 |
| short fields (B) | 0.6 | 0.375 |
| LLM profile (C) | 0.4 | 0.286 |
| README (D) | 0.05 | 0.048 |

- Twenty README occurrences equal one name hit. The 20:8:12:1 ratios are hand-set.
- **No IDF.** "brain" (662 datasets) and "chronotype" (2 datasets) add the same amount per occurrence. Counts from [counts_out.txt](../../benchmarks/recall/work/uncertain/counts_out.txt).
- **No length normalisation and no per-term saturation.** A long README that repeats a word accumulates `W` linearly; the only saturation is the final `x/(1+x)` on the whole sum. BM25 saturates each term separately and divides by relative document length (Manning, Raghavan and Schütze, *Introduction to Information Retrieval*, section 11.4.3).
- **AND terms are proximity scores.** For "working & memory" a cover spans from one word to the other; with `k` other words in between the contribution is divided by `1 + k`. Words in different fields form covers across the field boundary, weighted by the harmonic mean of the two labels.
- **Flag 32 is not cosmetic here.** It is monotone, so it does not change an order by `T` alone. Once `T` is added to `R` it sets the exchange rate: the whole text signal is compressed into less than one code match.
- **What the addition assumes.** For `R + T` to be a sensible score both would have to be on one additive scale, for instance log-odds of relevance, with independent evidence. `R` is a count of codes and `T` a squashed weighted term count; neither is a log-odds, and no weight between them was fitted.
- **Loose terms in the rank.** The filter of a loose term requires its rarest words, but the rank query ORs all its words with equal weight ([text_search.py:316-317](../../backend/services/text_search.py)). In "sickle cell disease" the common word "disease" then contributes most of `W`.
- **Level-1 text rows get no text signal.** A dataset is at level 1 because it fails the full AND of a term. The rank query for that term is the same AND, so it has no cover and that term adds 0 to `T`. Inside tier 1 the order falls back to `R`, then subject count.

### Gaps
- I did not re-fetch the PostgreSQL source in this session. The cover formula above should be checked against `tsrank.c` before it is quoted in a report.
- tsvector positions are capped (16,383) and so are positions per word (256); for the longest READMEs this bounds `W`. I did not measure how many datasets reach the caps.
- No offline comparison of `ts_rank_cd` against BM25 exists in the repository.

## 4. What does the uncertain tier correspond to as a probability model?

### Takeaway
The tier assigns each soft condition one of four ordinal states and keeps a dataset when at most one condition is unconfirmed and none is contradicted. Read as probabilities it sets confirmed to 1, contradicted to 0, and leaves "probable" and "possible" as two unspecified values that are the same for every kind of condition and every question. The data show that the kind of condition matters more than the state: "diagnosis not recorded" is right in about 3% of judged cases, "ages not recorded" in about 29%, both at level 2.

### Cited Findings
The rule as implemented (commit `2b46e3e`):

```
Conditions: the top-level AND parts c_1..c_k of the generated WHERE clause.
Hard conditions H (must hold): negations, conditions on the outer join's rows, conditions that mix
  two of {age, diagnosis, sex}, and anything with no age/diagnosis/sex column and no relaxable text search.
Soft conditions get a state s_i(d) ∈ {0, 1, 2, 9}:

  text       0 if c_i holds;  1 if the relaxed text search holds;  9 otherwise
  diagnosis  0 if c_i holds;  1 if the relaxed text search holds (even when other diagnoses are coded);
             2 if the dataset has no coded diagnosis at all [only with UNCERTAIN_POSSIBLE];  9 otherwise
  age, sex   0 if c_i holds;  if the field is not recorded: 1 if the README names the asked age group,
             else 2 [only with UNCERTAIN_POSSIBLE];  9 if the field is recorded and does not fit

Keep d  ⇔  H(d)  ∧  max_i s_i < 9  ∧  #{i : s_i > 0} ≤ MAX_UNSURE  ∧  ∃ i : s_i ≤ 1
u(d)    =  max_i s_i
```

- States: [uncertain_tier.py:273-289](../../backend/services/uncertain_tier.py). Classification: [uncertain_tier.py:309-351](../../backend/services/uncertain_tier.py). Keep rule and level: [uncertain_tier.py:413-415, 438](../../backend/services/uncertain_tier.py).
- `MAX_UNSURE = 1` — [uncertain_tier.py:63](../../backend/services/uncertain_tier.py). `UNCERTAIN_POSSIBLE` defaults to `false`, so state 2 becomes 9 — [uncertain_tier.py:66-70, 275](../../backend/services/uncertain_tier.py).
- Relaxed text search: drop the scope labels (`:AB`), then keep the rarer half of the AND parts, rounded up, by document frequency — [uncertain_tier.py:131-166](../../backend/services/uncertain_tier.py).
- Age-group hint: README words of every age group that overlaps the asked range by more than one year — [uncertain_tier.py:89-98, 222-232](../../backend/services/uncertain_tier.py).
- "Recorded" means: any age on the dataset row or a participant row; any non-null participant diagnosis; any non-null participant sex — [uncertain_tier.py:243-255](../../backend/services/uncertain_tier.py).
- The module docstring still describes level 2 and says these exclusions "are most of what the search misses" — [uncertain_tier.py:7-12, 35](../../backend/services/uncertain_tier.py).

Base rates of missing fields (computed, `base_rates.py`, from the snapshot of 2026-11-13, 1,721 datasets, [snapshot.jsonl](../../benchmarks/recall/work/snapshot.jsonl) built by [snapshot.sql](../../benchmarks/recall/snapshot.sql)):

| Field | Recorded | Not recorded |
|---|---|---|
| Age (dataset row or any participant) | 905 (52.6%) | 816 (47.4%) |
| Coded diagnosis (any participant) | 231 (13.4%) | 1,490 (86.6%) |
| Both | 178 (10.3%) | neither: 763 (44.3%) |
| README text | 1,463 (85.0%) | 258 (15.0%) |

- Of the 231 datasets with a coded diagnosis, 141 carry `healthy_control`; the most frequent patient code, `major_depressive_disorder`, is on 8 — computed from the same snapshot.
- If age and diagnosis recording were independent, 7.1% would have both; 10.3% do — computed from the same snapshot.

How often a condition holds where the truth is known (computed, `base_rates.py`, the 905 datasets with recorded ages; README words matched as literal words by regular expression, not with the PostgreSQL stemmer):

| Condition | Base rate | If the text has a group word | If it has none |
|---|---|---|---|
| Some participant aged ≤ 12 | 92/905 = 10.2% | 41/49 = 83.7% | 51/856 = 6.0% |
| Some participant aged ≥ 60 | 147/905 = 16.2% | 34/55 = 61.8% | 113/850 = 13.3% |
| All participants within 18 to 65 | 666/905 = 73.6% | not computed | not computed |

- Share of datasets whose text matches a condition's words anywhere, from [counts_out.txt](../../benchmarks/recall/work/uncertain/counts_out.txt) (1,721 datasets): depression terms 46 (2.7%), epilepsy terms 48 (2.8%), Parkinson terms 32 (1.9%), schizophrenia or psychosis terms 24 (1.4%), Alzheimer terms 19 (1.1%), ADHD terms 14 (0.8%).

Measured P(relevant | state), development questions, judged rows only (full table in section 6):

| State and reason | Judged rows | Relevant | Share (Wilson 95%) |
|---|---|---|---|
| 0, every condition confirmed | 3,850 | 3,313 | 86.1% (84.9–87.1) |
| 1, text matches only some words | 555 | 176 | 31.7% (28–36) |
| 1, ages not recorded, README names the group | 92 | 42 | 45.7% (36–56) |
| 2, ages not recorded | 21 | 6 | 28.6% (14–50) |
| 2, diagnosis not recorded | 95 | 3 | 3.2% (1–9) |

### Inferences
**Mapping to probabilities.** Let `p_i(d) = P(c_i holds for d | what the dataset records)`. If relevance means that every condition holds, and the conditions are independent given the evidence, then `P(relevant | d) = q0 · Π_i p_i(d)`, where `q0` is the chance that a dataset meeting every condition is really relevant (measured: 0.86). The implemented rule corresponds to:

| Implemented | Probabilistic reading |
|---|---|
| state 0 | `p_i = 1` (measured: all-confirmed rows are relevant in 86% of judged cases, not 100%) |
| state 9 | `p_i = 0` |
| state 1, state 2 | `p_i = π1`, `π2` with only `π1 > π2` assumed; same value for text, age, diagnosis and sex and for every question |
| `u = max_i s_i` | `min_i p_i` (the minimum, not the product) |
| `#unsure ≤ MAX_UNSURE` | a cap on the count of factors below 1, not a threshold on the product |
| `∃ i : s_i ≤ 1` | at least one factor is `1` or `π1` |
| order by `u` first | `min_i p_i` is a strict primary key over every other signal |

**With `MAX_UNSURE = 1` the minimum and the product coincide.** At most one factor differs from 1, so `min = Π`. The choice of `GREATEST` only matters if the cap is raised. Under the committed defaults (`MAX_UNSURE = 1`, state 2 off) the kept set is exactly: all conditions confirmed, or all but one confirmed and that one "probable". The `has_evidence` test can then never fail.

**What a product would do differently.** Divide each measured tier precision by `q0 = 0.861` to get the per-condition factor:

| Unconfirmed condition | Factor `p` |
|---|---|
| text matches some words | 0.317 / 0.861 = 0.37 |
| ages not recorded, README names the group | 0.457 / 0.861 = 0.53 |
| ages not recorded, no hint | 0.286 / 0.861 = 0.33 |
| diagnosis not recorded, no hint | 0.032 / 0.861 = 0.04 |

- Dataset X, one unconfirmed condition "diagnosis not recorded": `P ≈ 0.03`. Kept at level 2 when `UNCERTAIN_POSSIBLE` is on.
- Dataset Y, two unconfirmed conditions "some words" and "README names the age group": `P ≈ 0.861 · 0.37 · 0.53 = 0.17`. Dropped by `MAX_UNSURE = 1`.
- A threshold on the product (say keep when `P ≥ 0.1`) would keep Y and drop X; the count cap does the opposite. The value for Y assumes independence and has not been measured: no saved output has two unconfirmed conditions.
- Within level 2, "ages not recorded" (0.29) and "diagnosis not recorded" (0.03) share a tier, and "ages not recorded" sits below the level-1 "some words" rows (0.32) that it roughly equals.

**Why the two missing fields differ: base rates.** If a field is missing at random, `P(c | not recorded)` equals the base rate of `c` among datasets that record it:
- an "adults only" age filter: about 0.74;
- "includes children up to 12": about 0.10;
- one specific diagnosis: about 0.01 to 0.03.

The same state "2 possible" therefore stands for probabilities between roughly 0.01 and 0.74, depending on what the question asks.

**"Diagnosis not recorded" is not missing at random.** State 2 for a diagnosis is reached only when no code matches and the relaxed text search also fails, i.e. the whole README never mentions the condition. That silence is evidence against. Example (development question `b11_rest_fmri_depression`, 6 relevant datasets, all already confirmed): level 2 added 806 rows, 11 of them judged, none relevant.

**What a log-odds sum would do differently.** In the binary independence form,

```
logit P(relevant | d) = logit(prior) + Σ_i log [ P(e_i | relevant) / P(e_i | not relevant) ]
```

where `e_i` is the observed state of condition `i`. Each (kind, state) pair gets its own weight, estimated from judged data:
- "not recorded" gets a weight near 0 when missingness is uninformative, leaving the base rate;
- "recorded and does not fit" gets a large negative weight rather than minus infinity, since coded fields are incomplete (the code says so for diagnoses at [uncertain_tier.py:280-281](../../backend/services/uncertain_tier.py));
- the README hint gets its measured likelihood ratio. For the children words, on datasets with recorded ages: `P(word | has ≤12) / P(word | has none) = (41/92) / (8/813) ≈ 45`; absence of the word gives `(51/92) / (805/813) ≈ 0.56`.

The result is one number per dataset that can be sorted together with text evidence, instead of a tier that overrides it.

### Gaps
- The share of datasets without recorded sex is not in the snapshot (`snapshot.sql` does not export it). It needs one count on the database.
- `P(c | state)` per kind for two simultaneous unconfirmed conditions needs a run with `UNCERTAIN_MAX_UNSURE=2`.
- The base-rate argument assumes datasets without ages resemble those with ages. A weak check: age-group words appear slightly less often in age-unknown datasets (child words 4.3% against 5.4%, "adult(s)" 8.5% against 14.4%). A proper check needs hand labels on a sample of age-unknown datasets.
- The README-hint figures use literal words; the production query uses the English stemmer, which matches more (see weakness 12 in section 7).

## 5. Which numbers are hand-set constants and which are measured from data?

### Takeaway
Every weight, threshold and probability stand-in in the scoring path is a hand-set constant. The only quantities read from data at query time are document frequencies of words (to choose which words to require) and whether a code has any row in the database. One default (`UNCERTAIN_POSSIBLE = false`) was chosen from a development-set measurement.

### Cited Findings
Hand-set constants (line numbers at commit `2b46e3e`):

| Constant | Value | Where |
|---|---|---|
| State codes confirmed / probable / possible / contradicted | 0 / 1 / 2 / 9 | [uncertain_tier.py:273-289](../../backend/services/uncertain_tier.py) |
| `MAX_UNSURE` (env `UNCERTAIN_MAX_UNSURE`) | 1 | [uncertain_tier.py:63](../../backend/services/uncertain_tier.py) |
| `UNCERTAIN_POSSIBLE` default | false | [uncertain_tier.py:70](../../backend/services/uncertain_tier.py) |
| `UNCERTAIN_TIER` default | false | [uncertain_tier.py:109](../../backend/services/uncertain_tier.py) |
| Share of AND parts kept when relaxing | rarer half, rounded up | [uncertain_tier.py:137](../../backend/services/uncertain_tier.py) |
| Age groups and their README words | 0–3, 3–12, 12–19, 18–65, 60–120 | [uncertain_tier.py:89-98](../../backend/services/uncertain_tier.py) |
| Default asked age range | 0 to 120 | [uncertain_tier.py:208](../../backend/services/uncertain_tier.py) |
| Overlap needed to count an age group | more than 1 year | [uncertain_tier.py:230](../../backend/services/uncertain_tier.py) |
| `RANK_WEIGHTS` {D, C, B, A} | {0.05, 0.4, 0.6, 1.0} | [text_search.py:85](../../backend/services/text_search.py) |
| `RANK_NORMALIZATION` | 32 | [text_search.py:87](../../backend/services/text_search.py) |
| `LOOSE_MIN_MATCHES` | 3 datasets | [text_search.py:247](../../backend/services/text_search.py) |
| `FREQUENCY_TIMEOUT_SECONDS` (then: longest word) | 3.0 | [text_search.py:123](../../backend/services/text_search.py) |
| Keyword fallback: words used | first 12 | [text_search.py:513](../../backend/services/text_search.py) |
| Weight between `R` and `T` | 1 : 1 (plain sum) | [sql_rewriter.py:738](../../backend/services/sql_rewriter.py) |
| Fields that count toward `R` | diagnosis, task, datatype, suffix | [sql_rewriter.py:89](../../backend/services/sql_rewriter.py) |
| Re-rank bucket codes | 0 / 1 / 2 | [sql_rewriter.py:278-280](../../backend/services/sql_rewriter.py) |
| Fallback sample size | 200 | [sql_rewriter.py:68](../../backend/services/sql_rewriter.py) |
| LLM grades | 0, 1, 2, 3 | [rerank.py:71](../../backend/services/rerank.py) |
| `RERANK_CANDIDATES` / `RERANK_BATCH` / timeout | 40 / 20 / 20 s | [rerank.py:119-121](../../backend/services/rerank.py) |
| README excerpt for the judge | 700 characters | [rerank.py:60](../../backend/services/rerank.py) |
| Fuzzy threshold, general / task | 80 / 88 | [retriever.py:116, 124](../../RAG/retriever.py) |
| `_MIN_FUZZY_SCORE` (effective floor for both) | 88 | [retriever.py:166](../../RAG/retriever.py) |
| Name-field threshold | 60 | [retriever.py:188](../../RAG/retriever.py) |
| Embedding thresholds BioLORD / SapBERT | 0.75 / 0.65 | [retriever.py:192, 196](../../RAG/retriever.py) |
| Shortest label in the fuzzy pool | 3 characters | [retriever.py:641](../../RAG/retriever.py) |
| Fuzzy labels considered | top 20 | [retriever.py:682](../../RAG/retriever.py) |
| Exact-match weight | 1.0 | [retriever.py:405, 618, 695](../../RAG/retriever.py) |
| Ambiguity share | 1/k | [retriever.py:440, 725](../../RAG/retriever.py) |
| Fuzzy weight | WRatio / 100 | [retriever.py:536, 716, 727](../../RAG/retriever.py) |
| Default weight when none recorded | 1.0 | [preprocess.py:726](../../LLM_preprocessor/preprocess.py) |
| Page size default / maximum | 20 / 100 | [query.py:82-83](../../backend/routers/query.py) |
| Benchmark: first page, nDCG depth | 20, 10 | [eval_recall.py:52-53](../../benchmarks/recall/eval_recall.py) |
| Benchmark: gain relevant / partial / other | 1 / 0.5 / 0 | [eval_recall.py:74](../../benchmarks/recall/eval_recall.py) |

Read from data at query time:
- Document frequency of each word or word group (`count(*)` of datasets matching a tsquery) — [text_search.py:125-130](../../backend/services/text_search.py). Used to choose the required words of a loose term ([text_search.py:264-297](../../backend/services/text_search.py)) and the rarer half when relaxing ([uncertain_tier.py:139-149](../../backend/services/uncertain_tier.py)).
- Whether a resolved code has at least one row in the database — [retriever.py:773-816](../../RAG/retriever.py).
- The per-synonym weights in `value_mappings.yaml` are counts from paper abstracts and are deliberately not used — [retriever.py:582-587](../../RAG/retriever.py).

Chosen from a benchmark measurement:
- `UNCERTAIN_POSSIBLE = false`, justified in a comment: "this level added 2,211 rows for 0.4 points of recall, 11% of the judged ones relevant" — [uncertain_tier.py:68-69](../../backend/services/uncertain_tier.py).

### Inferences
- Document frequency enters only as a hard selection (which words become mandatory), never as a weight in a score.
- My recomputation of the comment's figures gives 2,267 level-2 rows over all 167 development questions, +0.4 points of macro recall, and 11 relevant of 118 judged, which is 9.3%. The "11%" in the comment may be the count 11; I could not reproduce it as a percentage.
- That default was chosen on the development questions, so its effect on the held-out set is still unmeasured.

### Gaps
- I did not check the frontend or the Docker environment files for overrides of these defaults in a deployment.

## 6. What do the benchmark results say about the uncertain tier and the text rank, overall and per tier?

### Takeaway
On the development questions the tier under its committed defaults raises macro recall from 46.4% to 57.1% and adds 21% more rows. The empirical P(relevant | tier) among judged rows is 86% at level 0, 34% at level 1 and 9% at level 2. About half of the tier-1 rows were never judged, so the level-1 figure lies between 15% and 34%. Missing fields explain about 1% of the misses in the failure analysis; text conditions that are too strict explain most.

### Cited Findings
Source of the tier figures: another session applied the tier to the stored SQL of run C and executed it on the evaluation database copy ([build.py](../../benchmarks/recall/work/uncertain/build.py)). I scored the three outputs against `ground_truth.json` with the held-out ids removed (`tiers.py`, `tiers2.py`). Run C is `2026-11-13_167q_C_main_ranked_bad24b1.json`, re-ranker off.

| Output file | Code version | `UNCERTAIN_POSSIBLE` |
|---|---|---|
| [tier_possible_true_out.txt](../../benchmarks/recall/work/uncertain/tier_possible_true_out.txt) | about 20:52, before the last edit | true |
| [tier_possible_false_out.txt](../../benchmarks/recall/work/uncertain/tier_possible_false_out.txt) | about 20:52 | false |
| [tier_v3_out.txt](../../benchmarks/recall/work/uncertain/tier_v3_out.txt) | 21:07:56, equal to commit `2b46e3e` | false (default) |

Overall effect (159 development questions with at least one relevant dataset; 4,384 relevant datasets in total):

| | Run C | possible = true | possible = false | v3 (committed defaults) |
|---|---|---|---|---|
| Macro recall | 46.4% | 57.5% | 57.1% | 57.1% |
| Micro recall | 75.6% | 80.8% | 80.5% | 80.5% |
| Rows returned (all 167 questions) | 7,204 | 10,777 (×1.50) | 8,510 (×1.18) | 8,701 (×1.21) |
| Macro precision, judged rows | 73.2% (118 q) | 61.0% (136 q) | 64.6% (132 q) | 64.6% (132 q) |
| Macro recall@20, tier rows appended after confirmed rows | 43.9% | 50.3–52.7% | 50.0–52.3% | 50.0–52.3% |

- The recall@20 range is worst to best order inside a tier, since the outputs do not record that order.
- In v3, 71 questions have free first-page slots that tier rows fill.
- The confirmed rows equal run C's result in 108 of 110 changed questions; in two (`p04_naturalistic`, `p10_sleep`) one dataset differs. I did not find the cause.

**Empirical P(relevant | tier)**, micro over development questions:

| Level | Output | Rows | Judged | Relevant | P(rel \| judged), Wilson 95% | Partially relevant | P(rel) if unjudged = not relevant |
|---|---|---|---|---|---|---|---|
| 0 | all | 7,204 | 3,850 | 3,313 | 86.1% (84.9–87.1) | 56 | 46.0% |
| 1 | v3 | 1,497 | 647 | 218 | 33.7% (30.2–37.4) | 10 | 14.6% |
| 1 | possible = true | 1,306 | 644 | 218 | 33.9% (30.3–37.6) | 10 | 16.7% |
| 2 | possible = true | 2,267 | 118 | 11 | 9.3% (5.3–15.9) | 36 | 0.5% |

By reason:

| Level and reason | Output | Rows | Judged | Relevant | P(rel \| judged), Wilson 95% |
|---|---|---|---|---|---|
| 1, matches only some words | v3 | 1,293 | 555 | 176 | 31.7% (28–36) |
| 1, ages not recorded, README names the group | v3 | 204 | 92 | 42 | 45.7% (36–56) |
| 2, diagnosis not recorded | possible = true | 2,203 | 95 | 3 | 3.2% (1–9); 30 partially relevant |
| 2, ages not recorded | possible = true | 62 | 21 | 6 | 28.6% (14–50); 6 partially relevant |
| 2, sex not recorded | possible = true | 2 | 2 | 2 | too few to state |

Per question (macro):
- Level 1 (v3) appears in 90 questions. Over the 81 with judged level-1 rows the mean P(rel | judged) is 42.3%, the median 33.3%, and 21 questions have no relevant level-1 row.
- Level 2 (possible = true) appears in 22 questions. Over the 20 with judged rows the mean is 28.6%, the median 0%, and 14 have none relevant.
- 1,848 of the 2,203 "diagnosis not recorded" rows come from three depression questions: `b11_rest_fmri_depression` 806, `g10_depression_youth` 670, `p05_depression_eeg` 372.

Text rank, paired run (one translation per question, ordered with and without `rank_tsquery`; 150 development questions recorded, 140 scorable; scored with [compare_pair.py](../../benchmarks/recall/compare_pair.py) on [rank_on](../../benchmarks/recall/results/2026-11-13_main_01230a5_rankfix_rank_on.json) and [rank_off](../../benchmarks/recall/results/2026-11-13_main_01230a5_rankfix_rank_off.json)):

| Subset | Questions | recall@20 off → on (95% bootstrap of the difference) | nDCG@20 off → on |
|---|---|---|---|
| All scorable | 140 | 0.449 → 0.456 (+0.002 to +0.015) | 0.448 → 0.460 (+0.005 to +0.021) |
| With a rank query and more than 20 results | 14 | 0.488 → 0.565 (+0.023 to +0.133) | 0.503 → 0.590 (+0.048 to +0.126) |

- Result sets are identical in both orderings for 142 of 142 questions; the first page changed in 54 — same output.
- The paired run stopped by hand at question 151 of 167 — `meta.note` in [rank_on.json](../../benchmarks/recall/results/2026-11-13_main_01230a5_rankfix_rank_on.json).

Does the order inside level 0 carry signal? (computed from run C, 21 pooled development questions with more than 20 results and judged rows on both sides):
- macro P(rel | judged) on the first 20 is 68.2%, on ranks 21 and later 64.1%; the first page is better in 13 questions and worse in 6.

Run history on the 167 development questions (159 scorable), from the score files [A](../../benchmarks/recall/results/2026-11-13_167q_A_old_live_3bd18c0.txt), [B](../../benchmarks/recall/results/2026-11-13_167q_B_fts_only_cff3801.txt), [C](../../benchmarks/recall/results/2026-11-13_167q_C_main_ranked_bad24b1.txt):

| Run | Recall | R@20 | Precision | Found none | Fallbacks |
|---|---|---|---|---|---|
| A, old live code | 34% | 33% | 69% | 79 | 6 |
| B, full-text only | 39% | 38% | 72% | 56 | 1 |
| C, main with text rank | 46% | 44% | 73% | 52 | 3 |

Causes of misses in run C (80 failed questions of 159, 870 relevant datasets missed; one main cause per question) — [failures.md](../../benchmarks/recall/work/failure_analysis/failures.md), method in [classify.py](../../benchmarks/recall/work/failure_analysis/classify.py) and [decompose.py](../../benchmarks/recall/work/failure_analysis/decompose.py):

| Cause | Questions | Missed relevant | Share of 870 |
|---|---|---|---|
| One topic split into two required conditions | 27 | 226 | 26.0% |
| Multi-word term too strict (all words required) | 20 | 204 | 23.4% |
| Words not in the dataset's text | 14 | 187 | 21.5% |
| Fallback to a 200-dataset sample | 3 | 186 | 21.4% |
| Task code list incomplete or wrong | 2 | 24 | 2.8% |
| Task code missing and text fallback fails | 4 | 14 | 1.6% |
| Modality or suffix filter | 3 | 13 | 1.5% |
| Age filter, dataset has no ages | 5 | 9 | 1.0% |
| No filter, ordering or limit only | 1 | 6 | 0.7% |
| Sex or diagnosis not recorded | 1 | 1 | 0.1% |

How the metrics are computed — [eval_recall.py:209-233](../../benchmarks/recall/eval_recall.py):
- recall = relevant returned / relevant; lenient recall also counts partially relevant on both sides;
- recall@20 = relevant in the first 20 / min(relevant, 20);
- precision = relevant returned / returned rows that were judged (unjudged rows are left out);
- nDCG@10 with gains 1 (relevant), 0.5 (partially relevant), 0 (anything else, including never judged) — [eval_recall.py:65-77](../../benchmarks/recall/eval_recall.py);
- labels come from an LLM judge over pooled candidates; datasets outside the pool count as not relevant — [README.md](../../benchmarks/recall/README.md).

### Inferences
- The recall gain comes almost entirely from level 1: 218 relevant datasets, of which 176 through relaxed text and 42 through the age-group hint. Level 2 adds 11 relevant datasets for 2,267 rows.
- The tier recovers about a fifth of what run C missed (about 1,070 relevant datasets missed, about 215 recovered) and costs about 7 added rows per relevant dataset gained under the committed defaults.
- Missing fields are the stated motive of the tier, but in the failure analysis they are the main cause for 10 of 870 missed datasets (1.1%). Text conditions (split topic, strict multi-word terms, vocabulary gaps) account for 617 of 870 (71%). The tier's "probable" state for text is what addresses these.
- The per-tier precisions are not sharp: 57% of level-1 rows in v3 are unjudged. If unjudged rows are as relevant as judged ones, P(rel | level 1) is 34%; if none is, 15%. Pools were built from keyword and embedding signals, so unjudged rows are probably less relevant than judged ones.
- One global value per level fits poorly: the per-question level-1 precision has a median of 33%, a mean of 42% and is zero for a quarter of the questions.
- The sum `R + T` discriminates weakly inside level 0 (68% against 64% beyond the first page). The text rank helps only where more than 20 results exist: 14 questions in the paired run.

### Gaps
- No run compares the tier on and off through the API path. `paired_uncertain_run.py`, named in the module docstring ([uncertain_tier.py:40-41](../../backend/services/uncertain_tier.py)), does not exist in `benchmarks/recall/`, and no file in `benchmarks/recall/results/` has the tier on.
- The order inside a tier, and therefore nDCG with the tier on, cannot be computed from the saved outputs.
- In the two "possible" outputs one statement hit the 120-second timeout (psql line 2093); that question is counted as unchanged. The v3 output has no error.
- Labels are from an LLM judge. The README reports a blind second judge disagreeing on 3.7% of 383 "not relevant" labels and a review of 150 labels with 94% agreement on relevant-versus-not; neither covers the tier rows specifically.
- Judging the 850 unjudged level-1 rows would turn the 15–34% band into a number.

## 7. Which mathematical weaknesses does the implementation have, each tied to a file and line?

### Takeaway
The weaknesses fall into four groups: the tier uses ordinal states where the data show tenfold differences in probability; the two scores that are added are on unrelated scales; the text score ignores term rarity and length; and several hand-set rules (rarer half, age-group words, count cap) behave differently from what their comments describe.

### Cited Findings
Line numbers at commit `2b46e3e`. Each item cites the code; the measured evidence is in sections 2, 4 and 6.

**Tiering**

1. **One value per state for unlike conditions.** States are assigned without regard to the kind of condition or the question — [uncertain_tier.py:273-289](../../backend/services/uncertain_tier.py). Measured within level 2: 3.2% (diagnosis) against 28.6% (age). Within level 1: 31.7% (text) against 45.7% (age hint).
2. **The tier is a strict primary sort key.** `uncertain_level` precedes every other term — [sql_rewriter.py:263-269, 278](../../backend/services/sql_rewriter.py). A level-0 row with a weak match (14% of judged level-0 rows are not relevant) always precedes a level-1 row, and an LLM grade cannot cross the boundary.
3. **A count cap, not a probability threshold.** `n_unsure <= MAX_UNSURE` — [uncertain_tier.py:63, 413, 438](../../backend/services/uncertain_tier.py). It drops two-condition cases with an estimated probability of 0.17 and, with level 2 on, keeps single-condition cases at 0.03.
4. **Minimum instead of product.** `GREATEST(...)` — [uncertain_tier.py:415](../../backend/services/uncertain_tier.py). Harmless while `MAX_UNSURE = 1`; if the cap is raised, a dataset with two "probable" conditions ties with one that has a single one.
5. **Confirmed treated as certain, contradicted as impossible.** `THEN 0` and `ELSE 9` — [uncertain_tier.py:278, 283, 289](../../backend/services/uncertain_tier.py). Confirmed rows are relevant in 86% of judged cases. For age and sex a recorded value that does not fit removes the dataset whatever the README says ([uncertain_tier.py:284-289](../../backend/services/uncertain_tier.py)), although the same file notes that coded diagnoses "are often incomplete" ([uncertain_tier.py:280-281](../../backend/services/uncertain_tier.py)).
6. **"Possible" ignores negative evidence.** For a diagnosis, state 2 is reached only after the relaxed text search has failed — [uncertain_tier.py:279-283](../../backend/services/uncertain_tier.py). The README's silence is evidence against the condition. Off by default since `2b46e3e` ([uncertain_tier.py:70](../../backend/services/uncertain_tier.py)), still switchable.
7. **`has_evidence` is met by conditions that do not discriminate.** Any confirmed soft condition counts — [uncertain_tier.py:414](../../backend/services/uncertain_tier.py). In `b11_rest_fmri_depression` the "resting state" condition is an OR over modality and task codes and holds for every fMRI or EEG dataset; that sufficed to admit 806 level-2 rows. Under the committed defaults the test can never fail (section 4).
8. **OR within a term is described as raising confidence.** "matching any of the codes increases confidence that the term is present, so OR is correct within a term" — [preprocess.py:995-997](../../LLM_preprocessor/preprocess.py). A disjunction enlarges the matched set; it does not raise the probability that a given dataset has the term. When one branch is a modality code that most datasets have, the condition says almost nothing.
9. **Rarer half as a proxy for importance.** `keep = (len(parts) + 1) // 2`, ordered by document frequency — [uncertain_tier.py:137, 147](../../backend/services/uncertain_tier.py). In `g30_fmri_children_motion` ("fMRI in young children") the query `young & children` relaxes to `young` (54 datasets) and not `children` (63). Its 31 level-1 rows contain no relevant dataset among the 3 judged. The docstring gives this example with the opposite outcome ([uncertain_tier.py:157](../../backend/services/uncertain_tier.py)). A difference of 9 datasets decides.
10. **Level-1 text rows have no text rank for the relaxed term.** The rank query keeps the full AND ([text_search.py:319](../../backend/services/text_search.py)); a dataset that fails that AND has no cover, so the term adds 0. The ordering inside tier 1 is by code count and subject count.
11. **Top-N and user-ordered questions.** The inner query keeps the LLM's ORDER BY and LIMIT while its WHERE is softened (`inner = tree.copy()`, [uncertain_tier.py:406-408](../../backend/services/uncertain_tier.py)), and the tier filter is applied after that LIMIT ([uncertain_tier.py:438](../../backend/services/uncertain_tier.py)). The outer order then replaces the requested one with `(uncertain_level, subject_count, id)` ([sql_rewriter.py:266-269](../../backend/services/sql_rewriter.py)). Confirmed by generating the SQL offline for a "top 10" query (`probe.py`); not executed on a database.
12. **Age-group words.**
    - A filter "60 and over" overlaps the adult group (18–65) by 5 years, so "adult" and "adults" (199 datasets) count as naming the asked group — [uncertain_tier.py:96, 230](../../backend/services/uncertain_tier.py).
    - "aging", "ageing" and "aged" ([uncertain_tier.py:97](../../backend/services/uncertain_tier.py)) all reduce to the stem "age" under the English configuration. The saved count for `ageing` is 291 datasets against 25 for `older` ([counts_out.txt](../../benchmarks/recall/work/uncertain/counts_out.txt)), which fits a match on any occurrence of "age".

**Scores**

13. **`relevance_score` sums query-side confidences over codes.** `SUM(mc.score)` — [sql_rewriter.py:713-717](../../backend/services/sql_rewriter.py). It is unbounded (up to 205 codes in one question), counts task variety inside a dataset, and is neither a noisy-OR within a term nor a product across terms.
14. **String similarity used as probability.** `WRatio / 100` — [retriever.py:716, 727](../../RAG/retriever.py). The usable range is 0.88 to 1.0 ([retriever.py:166](../../RAG/retriever.py)), so the values barely differ; they were never calibrated against correct and incorrect resolutions.
15. **Uniform 1/k for ambiguous terms.** [retriever.py:434-440, 722-727](../../RAG/retriever.py). The prior ignores how common each reading is in the catalogue. The shares of one term need not sum to 1 ("trauma" sums to 1.85).
16. **Maximum over terms.** [preprocess.py:1184](../../LLM_preprocessor/preprocess.py). A code reached by two independent terms scores the same as a code reached by one.
17. **Unweighted sum of unlike scales.** `relevance_score + text_rank` — [sql_rewriter.py:738](../../backend/services/sql_rewriter.py), repeated at [sql_rewriter.py:268, 274](../../backend/services/sql_rewriter.py). With weights of 1.0 this is lexicographic (codes, then text). The squashing by flag 32 fixes the exchange rate without having been chosen for that purpose ([text_search.py:86-87](../../backend/services/text_search.py)).
18. **`ts_rank_cd` has no IDF, no length normalisation and no per-term saturation.** [text_search.py:85-87, 527-528](../../backend/services/text_search.py). Field weights with a 20:1 spread between name and README are hand-set.
19. **Loose terms: rarity selects, then is forgotten.** The filter requires the rarest words above a threshold of 3 datasets ([text_search.py:247, 291-297](../../backend/services/text_search.py)); the rank query ORs every word with equal weight ([text_search.py:316-317](../../backend/services/text_search.py)).
20. **Hard switch at a document frequency of zero.** If any word of a loose term occurs in no dataset, every word becomes mandatory and the term matches nothing — [text_search.py:285-286](../../backend/services/text_search.py). One typo turns a soft term into an empty result.

**Ordering and re-ranking**

21. **No ORDER BY and no stable tie-break in the default case.** [sql_rewriter.py:265-270, 693-695, 738-739](../../backend/services/sql_rewriter.py). Ties are frequent because `R` is integer-valued and `T` is 0 for a fifth of rows on average.
22. **Subject count as tie-break.** [sql_rewriter.py:269, 276, 739](../../backend/services/sql_rewriter.py). An unmeasured prior that larger datasets are more relevant.
23. **LLM grades used as ordinal buckets below the tier.** [sql_rewriter.py:278-282](../../backend/services/sql_rewriter.py), [rerank.py:214-222](../../backend/services/rerank.py). The grade is the most direct estimate of relevance in the system, yet it cannot outrank the tier, and unjudged rows are placed between grade 1 and grade 0 without a measurement of where they belong.
24. **The re-rank window follows the tier order.** The first 40 rows of the tiered order are judged ([query.py:187-190](../../backend/routers/query.py), [rerank.py:119](../../backend/services/rerank.py)). With 40 or more confirmed rows, no tier-1 row is ever read by the judge.

**Measurement**

25. **Precision leaves unjudged rows out.** [eval_recall.py:229](../../benchmarks/recall/eval_recall.py). Tier precision is therefore known only as a band (15% to 34% at level 1), and adding rows that nobody judged cannot lower the reported precision.
26. **Docstring claim not supported by the cited analysis.** "these exclusions are most of what the search misses" — [uncertain_tier.py:7-12](../../backend/services/uncertain_tier.py). In [failures.md](../../benchmarks/recall/work/failure_analysis/failures.md) missing fields are the main cause for 1.1% of missed datasets; strict text conditions for about half.

### Inferences
- Items 1 to 6 share one remedy: replace the state codes with per-(kind, state) weights estimated from judged rows, and combine them with the text and code evidence in one score. Section 6 already contains first estimates for five (kind, state) pairs.
- Items 13 to 19 share another: put code evidence and text evidence on one scale (log-odds or a calibrated probability) before adding.
- Items 9, 11 and 12 are defects of rule design that a probabilistic model would not fix by itself; they need their own corrections.

### Gaps
- Items 11 and 21 are read from generated SQL. Their effect on real result pages was not observed.
- Item 12's stemming claim rests on the saved count for `ageing` and on knowledge of the Snowball English stemmer; I did not run `to_tsquery` to confirm it.
- No weakness here was tested on the held-out questions.

## 8. Where has the code changed since the earlier setup notes?

### Takeaway
The earlier notes (`research_notes/Search advances and Bids Eye gaps/current_bids_eye_setup.md`, read around 16:10 to 16:30) describe a search without a working text rank, without the uncertain tier and with a 35-plus-132-question benchmark. All three have changed.

### Cited Findings
- **Text rank now reaches the API path.** The earlier notes found that `rank_tsquery` was not passed on. Commit `9d76ad7` (20:16) passes it — [text_to_sql.py:402-405](../../backend/services/text_to_sql.py).
- **The uncertain tier is new.** Commit `2b46e3e` (21:13) adds [uncertain_tier.py](../../backend/services/uncertain_tier.py), calls it from the rewriter ([sql_rewriter.py:222-225](../../backend/services/sql_rewriter.py)) and exposes `uncertain_level` and `uncertain_reasons` to the frontend ([schemas.py:43-47](../../backend/schemas.py)). The earlier notes said no score or reason reached the result card.
- **The page query has an explicit outer ORDER BY in the tiered and re-ranked cases**, with `id` as last key — [sql_rewriter.py:262-283](../../backend/services/sql_rewriter.py). The earlier notes give only `ORDER BY relevance_score + text_rank DESC, subject_count DESC NULLS LAST`.
- **Paper text.** `search_tsv_papers` widens positive text filters when `TEXT_SEARCH_PAPERS` is on and never enters the rank — [text_search.py:31-44](../../backend/services/text_search.py) (commit `33a33e1`). Commit `3b86d92` (21:16) makes paper matches state-1 evidence when the tier is on; not analysed here.
- **Loose terms.** A word that no dataset contains now makes every word mandatory — [text_search.py:285-286](../../backend/services/text_search.py) (commit `cd0c32d`).
- **Keyword fallback.** When no LLM answers, the search runs an OR of up to 12 question words ranked by `text_rank` — [text_to_sql.py:411-435](../../backend/services/text_to_sql.py), [text_search.py:504-514](../../backend/services/text_search.py).
- **Benchmark.** 167 development questions plus 60 held-out ones (227 in `ground_truth.json`), nDCG@10 added (commit `df81bf4`) — [README.md](../../benchmarks/recall/README.md), [held_out_questions.txt](../../benchmarks/recall/held_out_questions.txt).
- **Line numbers moved.** `RANK_WEIGHTS` is now at [text_search.py:85](../../backend/services/text_search.py) (earlier notes: 65–69), `text_rank_expression` at 522–529 (earlier: 405–412), `_inject_relevance_cte` at [sql_rewriter.py:656-740](../../backend/services/sql_rewriter.py) (earlier: 586–648).

### Inferences
- The earlier notes do not mention the 1/k share for ambiguous terms ([retriever.py:434-440](../../RAG/retriever.py)); I could not tell whether it is newer than those notes or was left out.
- The earlier report's statement that Postgres ranking is not BM25 still holds unchanged.

### Gaps
- `uncertain_tier.py` was edited at least three times between 20:54 and 21:16 on 2026-11-13 (file times 20:54:58, 21:07:56, 21:15:02). Any later reader should check `git log -- backend/services/uncertain_tier.py` before relying on the line numbers above.
