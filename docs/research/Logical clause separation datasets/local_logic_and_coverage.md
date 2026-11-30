# Local logic and coverage: how Bids-Eye separates a request into logical clauses, and what our questions and tests cover

Read on 2026-11-25 at commit efaa59a (main) plus the working tree. Of the files cited for the plan stage only `plan.py` differs from HEAD (an unused helper `codes_for` removed at the end; line numbers unaffected). `backend/services/uncertain/*` and `backend/services/evidence/*` are being edited by another session; they were internally consistent, and 189 tests in six affected test files passed in this tree (`test_text_formula`, `test_scan_alternatives`, `test_criteria`, `test_participant_query_compiler`, `test_uncertain_tier`, `test_request_words`). No model call, no database, no server. "Probe" = the deterministic code (`_build_augmented_question`, `compile_plan`, `parse_formula`, `_detach_topic_terms`) run locally on hand-written plans.

Held-out rules read (`benchmarks/recall/held_out_questions.txt:1-20`, `benchmarks/demand/held_out_ids.txt:1-2`): every id in the two lists and every id starting with "h" was filtered out before counting, quoting or scoring.

## Pipeline: which steps turn the text into clauses?

### Takeaway
One model call writes a flat `QueryPlan`; code turns most fields into one text line each and these lines are ANDed. A second model call is used only when the compiler declines the plan, and that model sees only the filter lines plus the one-sentence `natural_language_summary`, not the plan and not the user's question. So for several plan fields the logic reaches SQL only through the free-text summary.

### Cited Findings
- Step 1, intent: `preprocess_query` sends `{"user_query": ...}` with the system prompt, temperature 0, JSON schema of `QueryPlan`, and validates the answer — [intent.py:150-205](LLM_preprocessor/preprocess/intent.py), [intent.py:40-70](LLM_preprocessor/preprocess/intent.py)
- The plan is a fixed set of fields, not a tree: `groups` + `group_operator`, `excluded_diagnosis_terms`, `scan_requirements` (`scan_terms`, `required`, `same_subject`, `any_of`), `topics`, `description_search` (a formula string), `author_names`, `institution_terms`, `excluded_institution_terms`, `location_terms`, `metadata_filters`, size, sessions, `species`, `age_groups`, `doi_required`, `license_search`, `funding_terms`, `request_wishes` — [plan.py:85-395](LLM_preprocessor/preprocess/plan.py)
- Prompt rules for logic: plain list of conditions = one group, any of them; separate groups only for "both / all of / together with / comorbid / compared with / X and controls" — [prompt.py:104-113](LLM_preprocessor/preprocess/prompt.py). Excluded condition → `excluded_diagnosis_terms`; "no patients", "non-clinical", "healthy only" name none and stay out — [prompt.py:114-123](LLM_preprocessor/preprocess/prompt.py). "and / both" between distinct scans = separate requirements — [prompt.py:172-189](LLM_preprocessor/preprocess/prompt.py). "or / either / such as" = one requirement with `any_of` — [prompt.py:191-210](LLM_preprocessor/preprocess/prompt.py). Description formula with OR / AND NOT / parentheses — [prompt.py:368-379](LLM_preprocessor/preprocess/prompt.py). Wishes are listed and not searched — [prompt.py:322-338](LLM_preprocessor/preprocess/prompt.py)
- The prompt has NO example for a negated scan requirement (`required: false`): neither section 1.3 nor any other shows it; only the schema description does ("True = dataset MUST contain matching files; False = must NOT contain them") — [prompt.py:150-245](LLM_preprocessor/preprocess/prompt.py), [plan.py:145-148](LLM_preprocessor/preprocess/plan.py)
- Step 2, plan edits in code before lookup: names that are diseases move from `author_names` to groups or scans; topics that are neither ambiguous nor abbreviated become a positive `ScanRequirement`; scan terms / description covered by a topic are removed — [pipeline.py:155-166](LLM_preprocessor/preprocess/pipeline.py), [topics.py:93-125](LLM_preprocessor/preprocess/topics.py)
- Step 3, lookup: all scan terms of all requirements are flattened into one list (the requirement they belong to, and its polarity, are not passed on); asked and excluded diagnoses are merged into one lookup — [rag.py:151-176](LLM_preprocessor/preprocess/rag.py)
- Step 4, filter lines: `_build_augmented_question` writes one line per scan term, one OR line per `any_of` list, diagnosis lines per required group, `not diagnosis`, `not institution`, topic, location, species, age, size, design, dataset text, subject count — [augment.py:532-1038](LLM_preprocessor/preprocess/augment.py)
- The formula parser is deterministic: phrases, OR, AND, NOT, parentheses; NOT binds tightest, then AND, then OR; words or / and / not / but / except / excluding / neither / nor / and/or are operators, "either" and "both" are dropped, "without" is deliberately not an operator; a comma or semicolon is OR only if an OR stands at the same bracket level, else nothing — [text_formula.py:13-39](RAG/text_formula.py), [text_formula.py:77-133](RAG/text_formula.py)
- Step 5, SQL: `compile_plan` builds SQL when every plan field is known to it, ANDing all lines (groups joined with `group_operator`); otherwise it declines with a reason — [participant_query_compiler.py:407-469](backend/services/translate/participant_query_compiler.py). Declined: any non-default author, licence, funding, institution, excluded institution, metadata filter, count comparison, result limit, order — [participant_query_compiler.py:50-77](backend/services/translate/participant_query_compiler.py); group handedness / task_terms / extra fields — [:81-83](backend/services/translate/participant_query_compiler.py); any negated or same-subject scan — [:429-433](backend/services/translate/participant_query_compiler.py)
- On decline the SQL model gets schema + examples + `augmented_question`; `question` is used only to pick examples — [text_to_sql.py:754-760](backend/services/translate/text_to_sql.py), [text_to_sql.py:663-690](backend/services/translate/text_to_sql.py). Its instruction: copy each line verbatim and "AND them together" — [text_to_sql.py:603-607](backend/services/translate/text_to_sql.py); options listed as alternatives mean OR — [text_to_sql.py:630-635](backend/services/translate/text_to_sql.py)
- `metadata_filters`, `license_search`, `doi_required`, `min_sessions`, `handedness`, `count_comparison`, `result_limit`, `order_by`, `same_subject` and `required=False` produce NO filter line (a grep finds no use in `preprocess/`, apart from the any_of exclusion test on `required` / `same_subject`); in the model path they exist only in the summary sentence — [augment.py:677-681](LLM_preprocessor/preprocess/augment.py)
- Step 6, rewriting: ~25 ordered edits of the SQL — [sql_rewriter.py:268-329](backend/services/translate/sql_rewriter.py). Step 7: top-level ANDs are split by three separate `_flatten_and` functions: the rewriter's ([sql_rewriter.py:735](backend/services/translate/sql_rewriter.py)), the filter chips' ([query_filters.py:830-838](backend/services/results/query_filters.py)) and the uncertain tier's ([tier.py:128-143](backend/services/uncertain/tier.py)). OR branches of a condition are split by [match_reasons.py:82-88](backend/services/results/match_reasons.py)
- The uncertain tier classifies each top-level condition as hard or soft; anything with a top-level NOT is hard; an OR over two soft fields (diagnosis OR age) is hard — [classify.py:87-124](backend/services/uncertain/classify.py)

### Inferences
- There are three places where "the clauses" of a query exist: the plan, the filter lines, and the SQL's top-level AND parts. Only the first is close to what outside clause data would annotate; the other two contain codes, synonyms and fallbacks.
- The three `_flatten_and` functions differ (the tier's unwraps any bracket depth, the chips' one level only), so a bracketed AND could be one chip but two tier conditions.

### Gaps
- How often each path (compiled or model) is taken today is unknown; the last local figure is 18 of 70 compiled on 2026-11-15 — [WORKLOG.md, "2026-11-15 — Claude: gold run of the working tree"](WORKLOG.md), before the compiler was widened on 2026-11-17.

## What logic can the plan represent, and what can it not?

### Takeaway
AND between fields, OR inside one field, and NOT on scans, diagnoses, institutions and free text are representable. Any OR across different fields, any OR of bundles, and NOT on age, sex, species, handedness, author, licence (positive-only fields), and upper bounds on counts are not. Where the plan has no slot, the engine ANDs, drops, or relies on the summary sentence.

### Cited Findings

| Logic | Plan | Field / what the engine does instead |
|---|---|---|
| AND between different fields | yes | implicit: all lines are ANDed — [participant_query_compiler.py:412-413](backend/services/translate/participant_query_compiler.py) |
| OR between scans, tasks, modalities | yes | `ScanRequirement.any_of` → one line "scan any of … (alternatives, one is enough): (… OR …)" — [augment.py:673-706, 793-816](LLM_preprocessor/preprocess/augment.py). One modality next to ≥2 tasks is pulled out and required — [augment.py:682-693](LLM_preprocessor/preprocess/augment.py) |
| OR between diagnoses | yes | several `diagnosis_terms` in one group, or `group_operator: "OR"` — [plan.py:211-215](LLM_preprocessor/preprocess/plan.py) |
| AND between diagnoses / patients AND controls (same dataset) | yes | several groups, `group_operator: "AND"`; one line per group — [augment.py:435-459](LLM_preprocessor/preprocess/augment.py). But healthy/control terms add no condition — [participant_query_compiler.py:163-167](backend/services/translate/participant_query_compiler.py), [rag.py:18-39](LLM_preprocessor/preprocess/rag.py): "patients AND healthy controls" = "patients" in SQL |
| Comorbidity in one person (A AND B in the same participant) | no | groups are dataset-level EXISTS; prompt routes "comorbid X and Y" to two groups — [prompt.py:106-108](LLM_preprocessor/preprocess/prompt.py) |
| OR across different fields (diagnosis OR task) | no | nothing joins groups with scans. Probe: one group "epilepsy" + scan "n-back" with `group_operator: "OR"` compiles to epilepsy AND n-back. Only possible if the model writes both into the `description_search` formula as text |
| OR between two scan requirements / bundles with different exclusions ("EEG without MRI or MEG without EEG") | no | requirements are always ANDed; no operator between them — [plan.py:224-227](LLM_preprocessor/preprocess/plan.py) |
| Nested (A AND B) OR C | partly | only inside `description_search`: probe `A and B or C` → `(A AND B) OR C`; test-pinned `dreams or (memory and not sleep)`. Not across typed fields |
| (A OR B) AND (C OR D) | yes, same field type | two any_of requirements. Limit: a term in both lists is kept only in the last (probe: lists [fMRI, EEG] and [EEG, n-back] → fMRI required alone + EEG OR n-back), because the index is keyed by term — [augment.py:695](LLM_preprocessor/preprocess/augment.py) |
| NOT scan / task / modality | yes in the plan, weak after | `required: False`. The filter line is identical to the positive one: probe printed `scan "resting state": (EXISTS … OR text_match('resting state', 'short'))` under "copy verbatim"; the compiler declines ("scan requirement is negated or per subject"), so the NOT depends on the SQL model reading the summary |
| NOT of several scans | ambiguous | `required: False` with two terms: lines stay separate (NOT A AND NOT B intended) — test `test_a_negated_list_keeps_one_line_per_term`; the plan cannot say NOT (A AND B) |
| NOT diagnosis | yes | `excluded_diagnosis_terms` → complete `NOT (…)` line; unstated counts as absent; README alone does not exclude — [augment.py:499-529](LLM_preprocessor/preprocess/augment.py) |
| Exception inside a class ("epilepsy except temporal lobe epilepsy") | partly | asked group + excluded term; probe compiles to NOT (TLE codes OR words) AND epilepsy. It is dataset-level: a dataset with both TLE and other epilepsy patients is removed. A term both asked and excluded (after case / whitespace folding only) is silently asked — [augment.py:490-496](LLM_preprocessor/preprocess/augment.py) |
| NOT healthy / "patients only" / "no patients" / "healthy only" | no | excluded healthy terms are dropped — test `test_excluding_healthy_people_is_no_condition`; prompt: "name none and stay out" — [prompt.py:122-123](LLM_preprocessor/preprocess/prompt.py). On the SQL-model path a NOT healthy the model writes is kept — [sql_rewriter.py:1302-1303](backend/services/translate/sql_rewriter.py) |
| "Only" / all participants | partly | sex only, and triggered by the word in the summary, not by a field: `_ONLY_RE` on `natural_language_summary` — [rag.py:45, 99-104](LLM_preprocessor/preprocess/rag.py) |
| NOT institution | yes | `excluded_institution_terms` → `NOT COALESCE(…)` line — [augment.py:150-160](LLM_preprocessor/preprocess/augment.py); compiler declines, SQL model copies it |
| NOT location | no | `location_terms` only, positive |
| Several locations / institutions ("Germany or France") | no operator | one line per term, lines ANDed; locations compile that way — [augment.py:215-239](LLM_preprocessor/preprocess/augment.py), [:162-189](LLM_preprocessor/preprocess/augment.py) (code reading, no probe) |
| NOT age / age-group | no | `age_min` / `age_max` and `age_groups` positive; "not children" needs `age_min: 18` |
| NOT sex | no | `sex` list positive; two sexes → no condition — [rag.py:67-71, 96](LLM_preprocessor/preprocess/rag.py) |
| NOT handedness | no in plan | `handedness` positive, no line; the rewriter keeps a NOT the SQL model writes (tests `test_negation_kept`, `test_negated_pattern`) |
| NOT species | no / partly | `species` positive; "non-human" → `any_animal` — [plan.py:334-342](LLM_preprocessor/preprocess/plan.py); several species are ORed — [criteria.py:167-199](RAG/criteria.py) |
| NOT author, funding, licence | no | positive fields without operator; compiler declines. Few-shot examples exist ("not authored by Arnaud Delorme", "NOT licensed under CC-BY-SA 4.0", not funded by …), so SQL can express it if the summary says it — `backend/few_shot_examples.json` |
| DOI absent | plan yes, lost | `doi_required: False` is accepted as known, but `_fixed_conditions` only acts on True. Probe: fMRI + `doi_required=False` compiled with no DOI condition — [participant_query_compiler.py:62, 390-394](backend/services/translate/participant_query_compiler.py) |
| NOT sidecar value / field absent | plan yes, no line | `MetadataFilter.operator` has `!=` and `not_exists` — [plan.py:78](LLM_preprocessor/preprocess/plan.py); no line, only the summary |
| OR between sidecar values ("GE or Philips") | no | two `metadata_filters` without operator; recorded plan of qx04 was two `=` filters, SQL wrote OR from the summary (recording 2026-11-15; SQL 2026-11-17) |
| NOT topic / OR between topics | no | each topic is one required positive line — [augment.py:818-822](LLM_preprocessor/preprocess/augment.py). Probe: a topic that also stands in an any_of list is removed from the list, leaving both required; a topic that repeats a `required: False` scan deletes the negated scan and becomes a positive condition — [topics.py:106-125](LLM_preprocessor/preprocess/topics.py) |
| Different ages or sexes per group | no | bounds are merged over groups (min of lows, max of highs). Probe: "epilepsy ≤12" OR/AND "depression ≥65" gives `p2.age >= 65 AND p2.age <= 12`, which no participant row can satisfy; different sexes drop the sex condition — [rag.py:75-125](LLM_preprocessor/preprocess/rag.py) |
| Mixed and / or across groups | no | one `group_operator` for all groups |
| At least n of m ("two of these three tasks") | no | no field. `min_subjects` counts patients per group only — [plan.py:116-119](LLM_preprocessor/preprocess/plan.py) |
| Upper bound on participants ("fewer than 10") | no | only `min_subjects`; recorded plan for "datasets with fewer than 10 participants" had an empty group, "between 20 and 50" kept only 20 (easy recording 2026-11-15) |
| "Either … or … or both" | inclusive OR only | any_of; no exclusive or |
| Same-subject co-occurrence | plan yes, no line | `same_subject`; declines the compiler; summary only |
| Implicit operator by comma / semicolon | partly | left to the intent model for typed fields; in the formula OR only with an explicit OR, else the phrases merge and all words are required (pinned: `AUDIT, ADS` → `text_match('audit ads')`; probe: `music, dance but not theatre` → `music dance` AND NOT `theatre`) |
| Hidden negation words | no | probe: formula parser keeps "drug-naive", "non-smokers", "memory other than working memory", "memory without sleep" as plain phrases; "not only memory but also sleep" → NOT "only memory" AND "also sleep"; "memory excluding sleep or dreams" → (memory AND NOT sleep) OR dreams. Only the intent model can read them |
| Preference vs requirement | partly | `request_wishes` (not searched); no "nice to have" that only ranks |

### Inferences
- The plan is a conjunction of per-field atoms: an implicit top-level AND, small OR-lists inside fields, NOT on four field kinds, and one embedded Boolean mini-language restricted to free text. Outside datasets with cross-field OR or nested trees mostly map to "not representable" rather than to wrong plans.
- Modifier attachment is representable only by co-location: terms in one `ScanRequirement` (still ANDed at dataset level, one EXISTS per term, so "resting-state fMRI" = has rest AND has fMRI, not the same file), terms in one group, topic head + qualifiers.

### Gaps
- Whether the live intent model fills `required: False`, `excluded_institution_terms`, multi-requirement negation or formulas correctly is unmeasured (see benchmark section).
- Pydantic ignores unknown keys by default, so logic the model tries to add in a new key would vanish; not tested.

## Where is the logic checked or lost after the plan?

### Takeaway
Dropped alternatives and restored NOTs are guarded; a flipped polarity on a scan is not. Negations are never softened by the tier; positive free-text conditions may be dropped wholesale when fewer than three datasets match.

### Cited Findings
- Alternatives dropped: repeats, none in catalogue, in more than 90 datasets, one word left; unexplained shorthand guesses — [topics.py:149-196](LLM_preprocessor/preprocess/topics.py); for topics — [topics.py:386-420](LLM_preprocessor/preprocess/topics.py). These are synonyms, not user alternatives
- Formula parts that fewer than 3 datasets match are dropped when another filter exists and are named in the explanation; NOT parts stay — [augment.py:900-916](LLM_preprocessor/preprocess/augment.py), [text_to_sql.py:728-735](backend/services/translate/text_to_sql.py)
- `description_alternatives` are ignored when the formula has a NOT or mixed AND/OR — [augment.py:884-892](LLM_preprocessor/preprocess/augment.py)
- `request_wishes` phrases are cut out of the formula by string match before parsing — [augment.py:862-863, 302-306](LLM_preprocessor/preprocess/augment.py); request words ("which", "standard", "raw" …) are removed word by word — [augment.py:255-268, 348-366](LLM_preprocessor/preprocess/augment.py)
- Unresolved scan terms become loose text searches, ANDed one by one — [augment.py:984-1009](LLM_preprocessor/preprocess/augment.py); no polarity is kept there, so an unresolved negated scan term becomes a positive suggested search (code reading)
- Rewriter safety nets: invented text-only filters dropped (negated stay) — [sql_rewriter.py:1446-1503](backend/services/translate/sql_rewriter.py); missing vocabulary-miss and topic lines ANDed in — [:1527-1576](backend/services/translate/sql_rewriter.py); left-out NOT parts of the formula put back, positive parts not — [:1617-1655](backend/services/translate/sql_rewriter.py); healthy filters removed except under NOT — [:1274-1350](backend/services/translate/sql_rewriter.py). `_inject_vocab_miss` and `_restore_*` have no counterpart for `required: False`, `not diagnosis`, `not institution`
- Unknown code values: dropped as a required condition, removed from an OR, kept under NOT ("without X holds for every dataset when no dataset has X") — [value_check.py:18-27, 141-160](backend/services/translate/value_check.py)
- `MAX_UNSURE` = 1: a dataset is kept if no condition is contradicted, at most one is not confirmed, and at least one soft condition is confirmed or probable — [tier.py:39-44, 89](backend/services/uncertain/tier.py), [conditions.py:322-332](backend/services/uncertain/conditions.py). So how clauses are split changes results: splitting one clause into two makes a two-unsure dataset fall out; merging two lets any part stand in (the "spatiotemporal epilepsy" bug)
- Empty-page fallback: fewer than 3 results → re-run without ALL positive text-only conjuncts if that gives more and ≤300 — [search_runner.py:43-45, 92-118](backend/services/search_runner.py), [sql_rewriter.py:1404-1444](backend/services/translate/sql_rewriter.py). NOT text stays (pinned by `test_the_fallback_for_an_empty_result_keeps_the_negation`)
- No condition at all → keyword search over the question, which matches ANY content word — [text_to_sql.py:778-786, 832-856](backend/services/translate/text_to_sql.py)
- Contradiction notes between asked codes only; excluded diagnoses are left out of the check — [augment.py:650-671](LLM_preprocessor/preprocess/augment.py)

### Inferences
- The largest unguarded loss is `required: False`: the positive line, the "copy verbatim" instruction and a summary sentence with "without" compete.

### Gaps
- No stored metric says how often the summary contradicts or omits a plan field. One recorded case: qp04 on 2026-11-15 lost "without … vNavs" from plan and summary (see next section).

## Which of our own questions contain explicit or hidden logic?

### Takeaway
Development questions that are not held out: 167 recall, 70 requests, 262 easy, 830 demand (415 keyword "short" + 415 sentence "need"). Real explicit exclusions are rare: 9 recall, 3 requests, 0 easy, about 4–6 demand needs. None of the sets has gold clauses; all have gold datasets or fact rules only.

### Cited Findings
Files: `benchmarks/recall/queries.yaml`, `benchmarks/demand/requests.yaml`, `benchmarks/demand/demand_queries.yaml` (its 70 `form: request` entries are the requests again and are not recounted), `benchmarks/easy/easy_searches.yaml`.

**Counting rules (regex, case-insensitive, a question counts once per column)**
- AND: `\b(and|both|as well as|together with|combined with|also have|also|plus|vs|versus|with and without)\b` or `&`
- OR: `\b(or|either)\b` not followed by higher / more / older / younger / lower / above / less / over / fewer / later / earlier
- NOT: `\b(not|no|without|except|excluding|exclude[sd]?|neither|nor|lack(s|ing)?)\b` or `\bnon[- ]\w+`
- Hidden: unmedicated / untreated / un- words, drug-naive, medication-free, healthy, typically developing, neurotypical, (cognitively) normal, other than, rather than, only, exclusively, never, off medication, intact, right-handed, blind, deaf
- Comma / semicolon: the character occurs anywhere

| Regex counts | recall 167 | requests 70 | easy 262 | demand short 415 | demand need 415 |
|---|---|---|---|---|---|
| AND words | 34 | 16 | 11 | 47 | 340 |
| OR words | 34 | 8 | 2 | 0 | 35 |
| NOT words | 13 | 5 | 3 | 0 | 20 |
| Hidden words | 15 | 9 | 9 | 138 | 254 |
| Comma or semicolon | 15 | 22 | 0 | 0 | 243 |
| Semicolon alone | 0 | 3 | 0 | 0 | not counted separately |

Most demand hidden hits are the one word "healthy" (251 need, 128 short); the engine does not filter on it.

**Hand-checked (one reader, 2026-11-25; judgement calls)**

| Hand-checked | recall 167 | requests 70 | easy 262 |
|---|---|---|---|
| Required alternatives (OR) | 33 of 34 hits (d05 is a wish: "ideally … stories or movies") | 7 of 8 hits (qf30 "raw or processed" = no constraint) + 4 without the word: qf16 list in brackets, qf20 "PNG/JPG", qf36 list in brackets, qx07 "M/EEG" | 2 (e_mm_eeg_or_meg, e_des_intervention) |
| "And / both / also" = all needed together | 15: u04, u17, l03, l06, l08, l09, g64, g66, d01, d03, d06, d08, d11, d12, d13 | at least 9: qf02, qf09, qf14, qf17, qf21, qf23, qf40, qp01, qp05 (the rest not checked) | 10 (six e_mm_*, e_c_fmri_size, e_sex_both, e_c_scz_controls, e_c_pd_controls) |
| "And" that means union | 5: g06, g10, g11, g18, g27 | not checked | 0 |
| Real exclusion | 9: l01, l02, l05, l11, l12, l14, l15, l17, l20 | 3: qf07, qf27, qp04 | 0 |
| NOT-word without exclusion | 4: u17 "no larger than", d13 "non-musicians" (comparison group), g75 "non-human", g78 "non-invasive" | 2: qf12 "does not matter", qf34 "without copyright restrictions" | 3: go/no-go, non-human, "no larger than" |
| Hidden exclusion or exclusivity | 3: l12 and l19 "only", d15 "over several days rather than within one session"; plus "healthy" as a sample property in 12 (u19 misspelt) | 3: qx09 "only female", qp12 "made up only of healthy", qf05 (its `criteria` field lists `exclusion`: a task other than rest) | 3: e_dx_healthy_vol, e_sex_female_only, e_sex_male_only |
| Three or more clauses | 46: u17, u19, p05, l09, l12, l19, l20; 12 of b01–b15 (not b07, b14, b15); all d01–d15; g33, g34, g38, g43, g45, g48, g50, g51, g52, g59, g70, g72 | 41 with ≥3 names in the `criteria` field (an annotation count, not a reading) | 5: e_c_fmri_size, e_c_rest_scz, e_c_rest_older, e_cnt_ad50, e_cnt_epi20 |

- Demand needs, NOT hits read in context (20): true exclusion 4 (qr_pmc10919484_1_n, qr_pmc12290868_1_n "no psychiatric or neurological history"; qr_pmc11461260_1_n "Parkinson's disease without cognitive impairment"; qr_pmc12007544_1_n "with no task"); 2 borderline (qr_pmc8048089_1_n "no fat suppression", qr_pmc13505883_2_n "not used in pretraining"); 4 groups defined by absence (qr_pmc12907518_1_n "women without chronic pain", qr_pmc12061635_1_n "non-users", qr_pmc10454346_1_n "non-depressed", qr_pmc11274763_1_n "patients without it"); 5 "with and without X" (union: qr_pmc10272181_1_n, qr_pmc12441600_1_n, qr_pmc12926773_1_n, qr_pmc13590734_1_n, qr_pmc8455948_1_n); the remaining 5 exclude nothing (non-pharmacological, non-vocal, non-fluent, "including non-Siemens", scanners "it has not seen"). The 35 OR hits were read only as snippets and not adjudicated
- Demand clause counts by annotation: `requirements` lists hold ≥3 strings in 411 of 415 needs (2: 4, 3: 90, 4: 200, 5: 111, 6: 10; half of the 830-entry tally)
- Example texts: l12 "Working memory fMRI in healthy adults only, no patient groups"; l11 "Schizophrenia datasets that do not include bipolar disorder patients"; l20 "Sleep EEG recordings, but not sleep deprivation studies"; l19 "Language tasks recorded with fMRI or MEG, adults only"; l16 "Stroke or traumatic brain injury patients with diffusion MRI"; b15 "Find fMRI data on smoking, alcohol or drug cue reactivity"; qf27 "… with anatomical images acquired using MP-RAGE, not MP2-RAGE"; qp04 "… without prospective motion correction such as vNavs"; qf32 "… related to consciousness research such as disorders of consciousness, sleep or mindfulness meditation"; qx04 "fMRI datasets acquired on a GE or Philips scanner"
- All three semicolons in the requests introduce a wish or a non-constraint: qf12 "; the type of task does not matter", qf19 "; the longer the better", qf23 "; a smaller dataset is preferable"
- Comma as a clause break with implicit AND: l12 ", no patient groups", l19 ", adults only", qf07 (four comma-separated constraints). Comma as implicit OR: qf16 "(fMRI, EEG, fNIRS)", qf36 "(malignant, benign, pituitary adenoma)"
- Recall gold: 12 `kind: structural` questions have machine-readable rules (`datatypes_all / any / none`, `tasks_any`, `max_size_gb`): u04, u07, u17, l01–l09. These are the nearest thing to gold clauses (they encode AND, OR, NOT on modality). The other 155 have prose `relevant_if` and judged datasets only. 20 carry a logic type label: logic_not 9, logic_or 6, logic_and 5 — `benchmarks/recall/queries.yaml`
- Requests gold: `requests_gold.yaml` has `relevant_if`, `partially_if`, `method`, `counts`, `relevant` per request (70 of 70 with `relevant_if`, 43 with `partially_if`); 17 requests are decided by an exact rule in Python (`gold/pipeline/spec.py`), not as clauses — [gold/README.md](benchmarks/demand/gold/README.md)
- Easy: `check` gives a label rule for 177 of 262 (56 `strict`); `modality_all` 6 (AND), `modality: [eeg, meg]` (OR); no negation key — `benchmarks/easy/easy_searches.yaml`
- Demand: gold is the paper's dataset (`known_items`); plus a flat list `requirements` of free strings (1,693 in the 415 needs; 32 contain "or", 23 a negation word such as "no neurological history"), without operator or polarity — `benchmarks/demand/demand_queries.yaml`; "written by an LLM and not reviewed" — [demand/README.md](benchmarks/demand/README.md)
- The SQL few-shot pool (319 examples) has 49 questions with a NOT word and 43 with or / either (regex); it trains the SQL model only and contains no plans — `backend/few_shot_examples.json`

### Inferences
- The 415 `requirements` lists and the 70 `criteria` lists are cheap starting points for gold clauses, but operator, polarity and attachment must be added by hand.
- Easily testable now with existing gold: modality AND/OR/NOT. Nearly untested: negated task (2 items: qf07, l20), negated acquisition (qf27, qp04), negated age/sex/species/handedness/author/licence (0), cross-field OR (0 found), mixed AND/OR across groups (0 found), n-of-m (0), formula negation in real questions (l20 only).

### Gaps
- Demand OR hits and the AND column of requests and demand were not adjudicated; clause counts of demand rest on the LLM-written lists.
- One reader, no second judgement; the border between "property" and "hidden negation" (healthy, non-X) is a choice.

## What do existing benchmarks measure about clause separation?

### Takeaway
They measure returned datasets, not plans. Only two intent-only checks look at the plan, for one field each (`any_of`, `age_groups`); no benchmark measures negation or grouping in the plan.

### Cited Findings
- `eval_recall.py` scores recall, precision, recall@20, nDCG@10 and groups questions by `logic: AND / NOT / OR` (from the type label) — [eval_recall.py:324-330](benchmarks/recall/eval_recall.py). The run stores SQL and explanation, not the plan
- Offline re-score (by me) of the last local dev-167 run, [2026-11-15_dev167_alternatives_rank_on.json](benchmarks/recall/results/2026-11-15_dev167_alternatives_rank_on.json) (17:13 UTC; its stored SQL shows no any_of line and no excluded-diagnosis line): logic AND 5 questions recall 94%, precision 70%; NOT 9: recall 86%, precision 59%; OR 6: recall 77%, precision 64%
- Same file, single cases: l18 "music or speech" 0 results (stored SQL ANDs music listening AND speech listening); l09 "rest and at least one task" 990 returned, precision 18%; l11 "schizophrenia … not bipolar" SQL has no exclusion at all, 35 returned, precision 26%; l20 423 returned, precision 33% ("sleep EEG" became EEG OR sleep in one condition, and the NOT covered the whole sleep-task list); l14, l15, l17 carry a NOT in SQL
- Recall barely sees a missed exclusion: l11 and l15 both have recall 100% although l11's exclusion is absent from the SQL; only precision moves, and unjudged rows are left out of it (l17: 92 unjudged, l20: 411)
- `score_known_item.py` measures whether the paper's dataset is found (found, top 20, top 5, MRR), "not precision" — [score_known_item.py:1-16](benchmarks/demand/score_known_item.py)
- `score_easy.py` compares results with the datasets' labels (missed / wrong) — [score_easy.py:1-16](benchmarks/easy/score_easy.py); e_mm_eeg_or_meg: 469 results, 0 missed, 4 wrong, although the recorded plan held two required requirements — [easy score, 2026-11-15](benchmarks/easy/results/2026-11-15_easy_score.txt), [easy recording](benchmarks/easy/results/2026-11-15_easy_recording.json)
- `check_any_of.py` runs only the intent step: 14 "or" phrasings (with the required modality that must stay outside the list) and 5 "and/both" controls; result 56 of 57 runs right — [check_any_of.py:29-50, 57-74](benchmarks/easy/check_any_of.py), [2026-11-15_any_of_check.txt](benchmarks/easy/results/2026-11-15_any_of_check.txt). `check_age_groups.py` does the same for 14 age-group phrasings
- `record_run.py` can record the full plan of each question — [record_run.py:1-15](benchmarks/demand/record_run.py). Two recordings with plans exist locally: 70 requests and 262 easy searches, both 2026-11-15 before any_of (no plan has any_of; the easy one has `group_operator: "OR"` in 38 single-group or no-group plans, i.e. noise)
- Recorded plans of logic requests (2026-11-15, older prompt): qf07 and qf27 use `required: false` correctly; qp04 has no trace of the exclusion; qf08 "TOF or SWI" = two required requirements; qf16 = three required modalities; qp13 = one list of four terms; qf32 = four required requirements; qx04 = two Manufacturer filters — [gold recording](benchmarks/demand/results/2026-11-15_gold_recording_worktree_steps1-4.json)
- Re-scored on 2026-11-17 (livemerge a/b, commit 4f49468): qf08 recall 88% precision 93%, qx04 97/98, qp04 100/58 (SQL has `NOT … 'vnavs'`), qp13 44/51, qf07 5/100, qf27 0 results, qf32 0 results, qf16 1 result and 0 correct, qf01 100% recall with precision 17% — [2026-11-17_livemergea_4f49468.json](benchmarks/demand/results/2026-11-17_livemergea_4f49468.json)
- Tests that pin logic:
  - Formula: OR, AND, NOT, nesting, precedence, commas, either / both / neither / except / excluding, "with and without" is no negation, unbalanced brackets, stray operators; NOT survives rewrite, tier and fallback; left-out NOT restored, wrongly positive copy corrected, left-out positive part not restored; OR is one chip and has no weaker form; `request_wishes` cut out — [test_text_formula.py:24-56, 89-199, 209-236, 281-366](backend/tests/test_text_formula.py)
  - any_of: one OR line; unknown alternative joins as text; miss outside the list stays required; negated list keeps one line per term; modality next to ≥2 tasks is required; modality + one task, and two modalities with tasks, stay alternatives; the rewriter keeps the OR; the compiler takes the line as one condition — [test_scan_alternatives.py](backend/tests/test_scan_alternatives.py)
  - Diagnosis exclusion: negation of the positive condition; unstated = absent; asked and excluded separate; unknown term by its words; excluding healthy = no condition; compiles — [test_criteria.py:169-227](backend/tests/test_criteria.py)
  - Groups: two groups = two requirements; operator kept; diagnoses in one group are alternatives; healthy groups add no condition; per-group diagnosis lines; negated or per-subject scan is declined with a reason; unknown plan fields must be default (bool, number and string probes; lists and Literals skipped) — [test_participant_query_compiler.py:42-68, 85-115, 138-215, 232-260](backend/tests/test_participant_query_compiler.py)
  - Species alternatives, human + animal alternatives — [test_criteria.py:61, 92](backend/tests/test_criteria.py); age groups — `test_age_groups.py`; excluded institution keeps unrecorded — [test_institution_index.py:192](backend/tests/test_institution_index.py); handedness negation in SQL — [test_handedness.py](backend/tests/test_handedness.py); topic "not meant" demotes and does not remove — [test_topics.py:192](backend/tests/test_topics.py); a negated condition is a negated chip and gets no reason — [test_query_filters.py:103](backend/tests/test_query_filters.py), [test_match_reasons.py:96](backend/tests/test_match_reasons.py); negated queries untouched by the tier; nested AND split; guarded pair stays whole — [test_uncertain_tier.py:83, 218, 233](backend/tests/test_uncertain_tier.py); healthy never filters, "only one sex means every participant" — `test_request_words.py`; a search with no condition becomes a keyword search — `test_empty_filter.py`
  - `test_prompt_schema.py` has no logic test (schema columns, examples, prompt budget, size line)

### Inferences
- All tests start from hand-written plans or SQL; only `check_any_of.py` and `check_age_groups.py` check text → plan for logic, and only on request with a model key.
- No test pins: `required: False` ending as NOT in SQL, `doi_required: False`, per-group ages or sexes, the topic / any_of collision, a term in two any_of lists, several locations.

### Gaps
- No dev-167 or easy run after 2026-11-15 and no gold run after 2026-11-17 is in the working tree, so the effect of any_of on l18 and qp13 and of excluded_diagnosis_terms (2026-11-23) on l11 is unmeasured here.
- Plans were not recorded for the recall set in any local file.

## What do our notes record about wrong grouping, dropped qualifiers or bad exclusions?

### Takeaway
Each class has at least one recorded real case, mostly fixed in code after the case; the open ones are weak evidence that the same class can recur.

### Cited Findings
- 2026-11-14, WORKLOG "Investigating broad README highlights": `build_rag_requests()` flattens diagnosis terms over groups; preprocessing "does not enforce" AND of patients and controls — [WORKLOG.md:85](WORKLOG.md)
- 2026-11-15, failure causes of 5f91230: "Two required groups are merged into one 'any of' list" (qf14); "qf27: 'not MP2RAGE' is written as NOT (anatomical OR suffix = 'mp2rage'), which removes every dataset with an anatomical image" — [2026-11-15_failure_causes_5f91230.md:39, 89](benchmarks/demand/results/2026-11-15_failure_causes_5f91230.md). Still open in [SEARCH_TODO.md item 2](SEARCH_TODO.md) (2026-11-17); the 4f49468 SQL of 2026-11-17 still has it
- 2026-11-15, WORKLOG review: intent leaves "healthy controls" out of the control group in 5 of 6 runs; "fMRI datasets with schizophrenia patients and healthy controls" 3 instead of 13 datasets — [WORKLOG.md:197-198](WORKLOG.md)
- 2026-11-15, WORKLOG gold run: qp13 "motor imagery, ERP or SSVEP" 35 → 0 results: "The alternatives sit in one scan requirement and the SQL ANDs their lines" — [WORKLOG.md:286](WORKLOG.md); "The plan could not say 'any of'" — [WORKLOG.md:335](WORKLOG.md); "EEG during sleep or anesthesia" 1 of 3 runs put EEG inside the list, "read as written returns every EEG dataset" — [WORKLOG.md:358](WORKLOG.md); "Still open, Paul's decision: whether an 'and' list of diagnoses requires all groups" — [WORKLOG.md:341](WORKLOG.md), later settled in the prompt as any of them
- 2026-11-17, commit 99d4c31: "datasets related to drawings or art" searched drawings AND art; "memory but not sleep" searched for sleep — [text_formula.py:6-11](RAG/text_formula.py), `git log 99d4c31`
- 2026-11-20/21, LIVE_SEARCH_TODO "Broken", item 12 "spatiotemporal epilepsy": two ANDed conditions read as one → 73 results, all "probable"; "(2026-11-20 tick was wrong…)"; original cause noted as "'spatiotemporal' OR-ed in as an alternative" — [LIVE_SEARCH_TODO.md:18-19](LIVE_SEARCH_TODO.md); fixed e245cc6, live 2026-11-21
- LIVE_SEARCH_TODO "Qualifier dropped or widened" (review 2026-11-20, updates 2026-11-21): item 9 "immune-mediated temporal lobe epilepsy" → 61 generic epilepsy datasets, qualifier dropped; item 7 "structural temporal lobe epilepsy" "temporal lobe" ignored; item 30 "20 patients with TLE" widened to all epilepsy; item 34 (open) "resting-state fMRI in adults with ADHD": "Adults" not applied; item 28 "'patients' in '20 patients all left handed' is not applied" (open) — [LIVE_SEARCH_TODO.md:9, 33-38](LIVE_SEARCH_TODO.md)
- LIVE_SEARCH_TODO 2026-11-21 (open): "hypoxia": search silently OR-ed in "ischemia"; "physical exercise": "physical" dropped from the filter (fix built, in the working tree: `classify.loose_term`) — [LIVE_SEARCH_TODO.md:71-72](LIVE_SEARCH_TODO.md)
- LIVE_SEARCH_TODO item 18 "datasets containing brain trauma": "ds000030 confirmed through an exclusion criterion ('history of head injury')": the evidence, not the request, held the negation — [LIVE_SEARCH_TODO.md:27](LIVE_SEARCH_TODO.md)
- 2026-11-23, WORKLOG: live case for `excluded_diagnosis_terms`: "fMRI datasets without epilepsy patients"; check by 3 live translations, no benchmark; "34 of 1,721 excluded, 962 of the rest record no diagnosis" — [WORKLOG.md:597-604](WORKLOG.md)
- Reports: "Users also state exclusions and co-occurrence constraints, and a flat facet cannot express either" — [reports/Neuroimaging dataset search criteria.md:58](reports/Neuroimaging%20dataset%20search%20criteria.md); relaxation should never relax protected constraints and negations stay hard — [reports/Text to SQL and prompt optimisation.md:38-40](reports/Text%20to%20SQL%20and%20prompt%20optimisation.md); voting should be on plans, field-wise — [same report:46](reports/Text%20to%20SQL%20and%20prompt%20optimisation.md)

### Inferences
- Recorded logic failures: AND read as OR (qf14), OR read as AND (qp13, l18, drawings or art), NOT lost (memory but not sleep, qp04 in one recording, l11 SQL), NOT too wide (qf27, l20), qualifier dropped (TLE items), clause merged (spatiotemporal epilepsy), modality pulled into the list (sleep or anesthesia). No recorded case of cross-field OR, n-of-m or negated demographics; absence from 52 reviewed live searches says little.

### Gaps
- The review covered 52 typed searches (2026-11-15 to 11-20) plus some of 2026-11-21; most are 1–3 clauses. Counts by type are not in the notes.
- LIVE_SEARCH_TODO.md, SEARCH_TODO.md and WORKLOG.md are untracked files, so no commit dates; dates above are those written in them.

## Which plan fields must a gold clause format contain?

### Takeaway
Compare a canonical conjunction of atoms derived from the plan, with operator, polarity and attachment, and keep "representable by our plan" as a separate flag so data the plan cannot hold is not scored as a model error.

### Cited Findings
- The fields that carry logic: `groups[].diagnosis_terms / sex / handedness / age_min / age_max / min_subjects`, `group_operator`, `excluded_diagnosis_terms`, `scan_requirements[].scan_terms / required / any_of / same_subject`, `topics[].phrase`, `description_search`, `author_names`, `license_search`, `funding_terms`, `institution_terms`, `excluded_institution_terms`, `location_terms`, `metadata_filters`, `doi_required`, sizes, `min_sessions`, `study_structure`, `species`, `age_groups`, `count_comparison`, `name_search`, `request_wishes` — [plan.py:204-388](LLM_preprocessor/preprocess/plan.py)
- A deterministic normaliser already exists for two parts: formula parsing (`parse_formula`, `render`, `conjuncts`) — [text_formula.py:220-284, 347-358](RAG/text_formula.py) — and species / age codes — [plan.py:344-370](LLM_preprocessor/preprocess/plan.py)
- A scorer pattern for one field exists: `check_any_of.judge_or` (normalised substring match of alternatives, modality must be outside) — [check_any_of.py:53-74](benchmarks/easy/check_any_of.py)

### Inferences
Proposal (supported by what the code can do):
- **Gold clause record**: `id`, `field` (one of diagnosis, scan, topic/text, age, sex, handedness, species, count, institution, location, author, licence, funding, sidecar, size, sessions, design, DOI), `values` (list of accepted strings, plus resolved codes where known), `op` inside the clause (`any` | `all`), `polarity` (`+` | `-`), `attach` (dataset | participant group id | same scan | same subject), `strength` (must | wish), `words` (the user's span).
- **Operator tree above it**: `AND` root; children are clauses, `OR(clauses)` or `NOT(clause)`. For the plan the tree is always a depth-1 AND of atoms (each atom possibly an OR-list or NOT) plus the formula's tree. A gold tree of other shape gets `representable: no`.
- **Plan → canonical mapping**: one atom per `ScanRequirement` (`any_of` → `any`, else `all`; `required: False` → polarity −; several terms with `required: False` = several − atoms); one atom per group (its diagnoses `any`; `group_operator` only when ≥2 groups have a diagnosis term that is not a healthy term); each `excluded_*` term its own − atom; `description_search` through `parse_formula`, its conjuncts as atoms; topics as + atoms (compare with scan terms on the phrase); species / age_groups as `any` atoms; wishes as `strength: wish`.
- **Normalise first**: ignore `query_family`, the summary, `group_operator` with fewer than two effective groups, alternatives lists, healthy terms (report separately), duplicated atoms, case and plural; treat a lone modality inside an any_of list with ≥2 tasks as the code does (required).
- **Scores**: clause precision / recall / F1 (field + values + polarity), operator accuracy on matched multi-value clauses, polarity accuracy on gold − clauses, attachment accuracy (same atom vs different atoms), and exact match of the tree. Report exact match separately for `representable: yes` and `no`.
- **Two checkpoints**: the raw plan (model only) and the plan after `_names_that_are_conditions`, `_keep_ambiguity_topics`, `_detach_topic_terms` (code changes, e.g. the topic / any_of collision). A third, separate check: does `natural_language_summary` state every clause that has no filter line (`required: False`, licence, sidecar, handedness, sessions)?
- **Minimum new test areas, from the table above**: negated scan (task and modality), two negated scans, exception inside a class, cross-field OR (expect "not representable"), different ages per group, comma lists without "or", "and" = union, hidden negation (healthy only, patients only, unmedicated), n-of-m, upper bound on participants, several locations.

### Gaps
- No accepted answer exists for ambiguous items (is "depression and bipolar" union or both?); the prompt sets one convention (a plain list = any), so outside data may disagree by design.
- Which value spellings count as equal (abbreviations, "T1w" vs "structural MRI") is not defined; using resolved codes needs the vocabulary, i.e. code, not labels.
