# No ready dataset tests clause separation

**No, our search found no public dataset for exactly this:** short, noisy search requests with gold clause boundaries, operators, polarity and scope, hidden negation included. Five research passes on 2026-11-25 found sets that each carry part of it. The closest combination is **Chia** (real trial criteria with commas, semicolons, OR groups, scope spans and negation; CC BY 4.0) plus **QUEST** (human-worded searches with marked conditions and the operator between them) plus a hand-labelled **ExcluIR** sample (many wordings of exclusion), with OverpassNL and ATIS for mixed AND/OR. None can be used as a finished gold standard, because each contains wrong or missing gold, and none is written for a dataset catalogue. The core must therefore be our own: about 180 seed requests with gold clauses, meaning-preserving noise variants, and a mark for logic our plan cannot hold (proposal below). Published results say this is worth measuring. Detecting that an "or" exists is nearly solved, but GPT-4 recovered complete eligibility logic at F1 0.30 to 0.48 (paper, 2023), and human judges accepted 85 to 87% of Llama3-70b's rewrites into Boolean form (paper). In our own engine, probes on hand-written plans already show code that loses logic even when the plan is right. How often the model writes the wrong plan is unmeasured, apart from one check of "or" phrasings (56 of 57 runs right).

**How to read the numbers.** *Own count*: counted by our researchers on the downloaded file, mostly by regular expression, so approximate. *Paper* and *preprint*: read in the publication. *Snippet*: seen only in a search-result summary. "Opened" means a researcher read rows. Absence always means "not found in this search". Local claims come from the [local notes](../research_notes/Logical%20clause%20separation%20datasets/local_logic_and_coverage.md), written at commit efaa59a. I checked that the plan, formula and translation code has no committed change up to 5cfcbc5. No benchmark file was opened for this report, and held-out questions were excluded from the notes.

## Research measures pieces of the problem, never the whole

**Finding the operator is easier than rebuilding the logic.** On trial criteria, Claude Haiku 4.5 reached precision 0.970 and corpus-weighted recall 0.926 for the yes/no question "is there a disjunction?" on a 160-line gold set, but nesting depth against Chia scope reached only F1 0.47 (preprint, [Turaev et al.](https://www.researchsquare.com/article/rs-11090054/v1)). In oncology criteria, GPT-4 with three examples found the entities at F1 64.8 and 72.5 but the complete match logic at **48.0 (histology), 38.4 (biomarker) and 29.6 (both)** (paper, [Wong et al.](https://arxiv.org/pdf/2308.02180)). That score counts a whole conjunction as wrong for one wrong attribute. The closest figure to ours is more favourable: humans judged Llama3-70b's rewrites of questions into Boolean queries faithful in 85.1 to 87.3% of cases, and the printed errors are operator and scope errors, such as "not specifically focused on cancer prevention or targeted towards men" becoming NOT … OR NOT … (paper, [ITLR](https://arxiv.org/pdf/2503.17860)). The two results do not conflict. One is a lenient human verdict on three-term questions, the other an exact score on dense clinical text.

**Many scores that look relevant measure vocabulary.** Jackal, whose gold joins clauses with AND only, gives 99.3% on literal wording and 22.7% on paraphrased wording for the best model (paper, [Jackal](https://arxiv.org/html/2509.23579v1)). That gap can hardly come from confusing AND with OR. A clause test must therefore align the conditions first and score the logic separately. CondaQA and NevIR mix negation with reading comprehension in the same way: GPT-4o reached 72.9% few-shot on CondaQA ([Wang et al.](https://aclanthology.org/2026.findings-acl.578.pdf)) and 70.1% on NevIR, where chance is 25% ([van den Elsen et al.](https://arxiv.org/pdf/2502.13506)).

**Dropped conditions outnumber invented ones in clean text-to-SQL.** NL2SQL-BUGs annotates 118 missing explicit conditions, 29 invented ones and 16 wrong logical operators (own count, [data](https://github.com/HKUSTDial/NL2SQL-Bugs-Benchmark)). Its operator cases include missing parentheses around an OR and "opened after 1991 or closed before 2000" turned into AND. These questions are clean. Noisy requests with a background story may reverse the ratio; our search found no study of that.

**Ambiguity is part of the task.** Annotators agreed on 88% of conjunct spans in flat noun phrases, and their disputes were about shared modifiers, as in "luxury airline and casino company" (paper, [Ficler & Goldberg](https://arxiv.org/abs/1606.02529)). Models do not hold the second reading: on AMBROSIA's attachment questions, recall of the readings was 12.7%, and Llama3-70B chose the high attachment in more than 97% of cases (paper, [AMBROSIA](https://arxiv.org/html/2406.19073)). Negation over a list is also read in two ways by dataset authors. NL-RX codes "without a letter, number, or character" as ~(A\|B\|C) and "without a small letter, character or vowel" as ~(A&B&C) ([targets](https://raw.githubusercontent.com/nicholaslocascio/deep-regex/HEAD/datasets/NL-RX-Turk/targ.txt)).

**Noise has recipes but no clause gold.** Dr.Spider pairs each question with human-reviewed paraphrases under the same gold SQL ([repository](https://github.com/awslabs/diagnostic-robustness-text-to-sql)). Its filters still let ambiguity through: "in both 2014 and 2015" became "in 2014 and 2015" with unchanged gold. Simulated noise can mislead. Removing hedges gave +25.4% NDCG on LLM-simulated queries and +2.7% (not significant) on human ones (abstract, [TREC ToT](https://trec.nist.gov/pubs/trec34/papers/UAmsterdam.tot.pdf)). Metamorphic testing, which checks how results change after a known edit, is an established method, but the published text-to-SQL relation sets we found contain no AND/OR swap, separator swap, De Morgan or added negation ([MT-Teql](https://arxiv.org/abs/2012.11163), [SQLHD](https://arxiv.org/html/2512.22250v1)).

## Chia, QUEST and ExcluIR come closest together

| Set | Gold: boundary / operator / polarity / scope | Text and size | Licence | What it covers for us | Known gold errors | Opened? |
|---|---|---|---|---|---|---|
| **Chia**, with-scope files ([record](https://figshare.com/articles/dataset/Chia_Annotated_Datasets/11855817)) | entities yes / OR groups and AND links / negation plus inclusion or exclusion file / scope spans. No Boolean expression per line | Trial criteria, median 9 words; 12,409 lines; 4,964 OR groups; 735 lines with negation, 374 of them with OR; 185 with an inner semicolon; 598 comma-style ORs without an "or" word (own counts) | CC BY 4.0 | Noisy separators, "and" meaning OR, negated lists, exceptions, polarity carried only by a header | OR missed; "adequate hematological, hepatic, and renal function" marked OR; three annotations for one exception form; no operator between unlinked pieces in 1,283 of 9,619 queryable lines (own count) | Yes, about 100 rows read |
| **LCT** ([file](https://ndownloader.figshare.com/files/36053381)) | entities / Or chains, And / Negates, Except / no scope spans | Trial criteria; 10,933 lines; Or 2,554 lines, Except 124, inner semicolon 89 (own counts) | CC BY 4.0 | Exception and if-then, which Chia lacks as types | Relation agreement 60.9% exact (paper); "No A or B" negates A only, so the reader must distribute it | Yes |
| **QUEST** ([test](https://storage.googleapis.com/gresearch/quest/test.jsonl), [paper](https://arxiv.org/pdf/2305.11694)) | marked conditions / operator words / A not B / flat only | Crowd paraphrases of Wikipedia category searches; 3,357 queries, seven templates, at most three conditions | Code and models Apache 2.0; data not stated upstream, an [HF mirror](https://huggingface.co/datasets/cmalaviya/quest) says apache-2.0 | Implicit AND (562 of 1,001 AND queries), comma OR, shared heads, exclusions without "not" (302 of 892) (own counts) | "both the Zhou dynasty and … Henan" has gold OR; a "not" lost; the paraphrase sometimes no longer says the template. No mixed AND/OR, no semicolon | Yes, all splits |
| **ExcluIR** ([HF copy](https://huggingface.co/datasets/joey234/ExcluIR)) | none / none / documents only / none | Exclusion questions; 3,452; mean 21.6 words (paper) | None found | Variety of cues: without, besides, aside from, other than, leaving out, unrelated to; about 189 with and/or after the cue (own regex) | 736 use additive wording ("in addition to X, who else"), wrong as an exclusion for us (own regex); document gold only | Yes (HF copy, not the official Drive folder) |
| **OverpassNL** ([repo](https://github.com/raphael-sch/OverpassNL)) | from code: union, difference, != / nested | Student-written requests for real map queries; 8,352; 376 with "or" and a negation, 281 with "and" and "or", 1,619 commas, 15 semicolons (own counts) | None found for the data | Mixed AND/OR, NOT over comma lists, "and" as union | "isn't manual or a beam pump" coded NOT A OR NOT B, unlike a sister row | Yes, all splits |
| **ATIS / Advising** ([repo](https://github.com/jkkummerfeld/text2sql-data)) | bracketed SQL, to be converted | Travel and course questions; 5,280 and 4,387; only 47 ATIS questions say "or" (own count) | Not conclusive in README | Nested OR under AND; "Fall and Winter electives" = OR | Advising SQL adds ORs the user never said | Yes |
| **NegConstraint** ([repo](https://github.com/xgl-git/NS-IR-main)) | three set forms described in the paper, **not in the released file** | GPT-4o queries on Wikipedia; 366 | None found | How far an exclusion reaches: (A−a)∪B | Low cue variety (295 of 366 say "excluding", own count) | Yes |
| **NegEx test kit** ([repo](https://github.com/chapmanbe/negex)) | one concept per row / none / per list member / per item | Clinical reports; 2,376 rows; 308 negated rows with list-like text (own count) | Code licence only; no data licence seen | Negation distributed over a list, with a label for each member | No audit done; pseudo-negations in the trigger list | Yes |
| **BioScope** ([zip](https://rgai.inf.u-szeged.hu/sites/rgai.inf.u-szeged.hu/files/bioscope.zip)) | none / none / cue / scope span | Biomedical sentences; 14,541; 2,134 negation scopes, 527 with comma, and, or, nor (own counts) | Free for research; an [HF loader](https://huggingface.co/datasets/bigbio/bioscope) says CC BY 2.0 | Lists and "rather than", "with the exception of" | One suspect scope seen that swallows "and controls"; practically no affixal cues | Yes |
| **RECEEM** ([repo](https://github.com/chiyuan1126/RECEEM)) | conjuncts and shared head / no AND-OR label | Medical noun phrases; 2,658 | None found | "T1 and T2 weighted" shapes | "degeneration and premature cell death …" wrongly expanded | Yes |
| **Petcu sets** ([free](https://huggingface.co/datasets/RoxanaMaria/gpt4o-negation-free), [paper](https://aclanthology.org/2025.findings-emnlp.839.pdf)) | none / none / negation type / deliberately none | GPT-4o-mini pairs; 310 and 305 test rows | CC BY-SA 4.0 | Implicit and affixal cue recognition | Unnatural rows; affixal labelled as antonym | Yes, test splits |
| **AMBROSIA** ([site](https://ambrosia-benchmark.github.io)) | both readings as SQL | Template-like questions; 362 attachment items (paper) | CC BY 4.0; password printed on the page; authors ask not to re-host | Design for "A and B with P" | No annotator agreement reported | **No**, interface data and paper only |
| **LLF** ([paper](https://arxiv.org/pdf/2304.06203)) | nested union / intersect forms | 2,000 criteria lines (paper) | Not applicable | Would be the best conversion source for nested logic | Surviving relative (2,012 pairs) is often logically wrong | Paper only; the named [repository](https://github.com/ndobb/clinical-trials-seq2seq-annotation) holds only a README |

For noise material, use the Microsoft [Tip-of-the-Tongue](https://github.com/microsoft/Tip-of-the-Tongue-Known-Item-Retrieval-Dataset-for-Movie-Identification) sentences (CC BY-SA 4.0; 864 social and 118 previous-search sentences, own count), [Disfl-QA](https://github.com/google-research-datasets/Disfl-QA) self-corrections (CC BY 4.0) and [DL-Typo](https://github.com/ielab/CharacterBERT-DR/tree/main/data/dl-typo) (Apache-2.0, 60 real typos). All three were opened. [NaN-NLI](https://github.com/joey234/nan-nli) (258 rows, opened, no licence found) supplies "not only" and "not unattractive" traps. ComLQ, BREAK, BoolQuestions, TOPv2, KQA Pro, Spider and the systematic-review Boolean sets rank lower: they carry labels without clauses, code far from the wording, or Boolean queries that add synonyms ([notes](../research_notes/Logical%20clause%20separation%20datasets/boolean_query_datasets.md)).

### Where the notes disagree

| Point | The notes say | Decision |
|---|---|---|
| QUEST or Chia first | The Boolean note ranks QUEST 1; the clinical note calls Chia "the only realistic base" | **Chia first for this question**, because noisy separators, hidden polarity and negated lists are in Chia and mostly not in QUEST. QUEST first only as the cheap operator test, since its operator can be read by machine. Chia's annotation serves as a draft, never as gold: on a 2,482-line check, 88% of 246 apparent false positives were, by the authors' count, genuine ORs that Chia had missed (preprint, [Turaev et al.](https://www.researchsquare.com/article/rs-11090054/v1)) |
| Semicolons | Two notes say no set supplies them; the clinical note counts 185 lines in Chia and 89 in LCT | Both hold within their scope. Search-request sets have almost none (QUEST 0, OverpassNL 15). Clinical sets have them, but Chia's semicolon OR is sometimes unmarked, and the text is not a request |
| ExcluIR or NegConstraint | The negation note ranks NegConstraint first in its takeaway and ExcluIR first in its table | ExcluIR for **which words exclude**, NegConstraint for **how far the exclusion reaches**. ExcluIR enters first, since its cues are broader and NegConstraint's forms are missing from the file and must be re-read by hand |
| ExcluIR purity | A classifier called more than 81% exclusionary (paper); our regex finds 736 (21%) additive | Not the same measurement, so the two shares must not be added up. Both warn that "besides X" has another meaning in our search. Use 30 additive rows as traps |
| AMBROSIA | One note ranks it tenth ("borrow / convert"), one calls it exactly the attachment problem; recall is given as 30.7% and 12.7% | The figures differ in scope: 30.7% is the overall best, 12.7% is attachment. **Borrow the design** (several readings, AllFound) and do not convert: unopened, template-like, its gold unites rows, while one dataset of ours can hold both groups. Its rows must never enter our repository |
| Chia counts | The paper has 3,679 AND, our with-scope count 2,666, the without-scope count 3,715 | Use the with-scope files for structure and cross-check AND in the other variant |

## Our known faults sit after the plan; model errors are unmeasured

The planner writes a flat `QueryPlan`: AND between fields, small OR lists inside fields, NOT on scans, diagnoses, institutions and free text, plus one Boolean formula for free text. Code turns most of it into filter lines. A compiler builds the SQL, or declines, and then a second model sees only the filter lines and a one-sentence summary. The test must separate three stages: **text to plan (model), plan to lines and SQL (code), SQL model on declined plans.**

### Probes on hand-written plans show code losing logic

| Probe (no model involved) | Outcome | Place |
|---|---|---|
| Group "epilepsy" OR scan "n-back", `group_operator: "OR"` | Compiles to epilepsy **AND** n-back; `group_operator` joins groups only | `participant_query_compiler.py` |
| Scan with `required: false` | Line identical to the positive one; compiler declines; the NOT survives only if the SQL model takes it from the summary sentence | `augment.py`, `participant_query_compiler.py:429-433` |
| `doi_required: false` | Compiled with no condition | `_fixed_conditions` |
| A term in two `any_of` lists | Kept in the last list only, so (A OR B) AND (B OR C) becomes A AND (B OR C) | `augment.py:695` |
| A topic that repeats a `required: false` scan | The negated scan is deleted and the topic is searched positively | `topics.py:106-125` |
| "epilepsy ≤12" and "depression ≥65" in two groups | Merged to age ≥65 AND ≤12, which no participant satisfies | `rag.py`, `augment.py` age lines |
| Formula "not only memory but also sleep" | NOT "only memory" AND "also sleep" | `text_formula.py` |
| Formula "memory excluding sleep or dreams" | (memory AND NOT sleep) OR dreams | `text_formula.py` |
| Formula "music; dance" | One phrase, "music dance" | `text_formula.py` |
| Formula "drug-naive", "memory without sleep", "memory other than working memory" | Kept as plain phrases | `text_formula.py` |

I re-ran the formula probes on the working tree at 5cfcbc5 with the same results, including "music; dance", which is new here. The other rows rest on the notes' probes; I checked by reading the code that the DOI and `required: false` handling, the `any_of` index and the topic removal are as described. Two qualifications matter. The formula parser receives text the model wrote, so the last four rows are faults only if the model passes the user's wording through; "without" is left out on purpose. And the age rule has a second branch on dataset-level bounds, so a dataset spanning ages 12 to 65 can still match.

By code reading, not by probe: several locations are ANDed, so "Germany or France" wants both, and an unresolved negated scan becomes a positive suggested text search. Sidecar filters, licence, handedness and `same_subject` have no line of their own.

### Some logic has no slot, so it is a design limit

The plan cannot state OR across different fields, OR of bundles, n of m, comorbidity in one person, different ages per group, an upper bound on participants, NOT on location, sex, age, author, funding or licence, and "patients only" or "no healthy". "Patients and healthy controls" reduces to "patients", because healthy terms add no condition. These cases need the flag `representable: no`, not a model error.

### Recorded searches hint at model errors without giving a rate

Recordings of 2026-11-15 use an older prompt, and several causes were fixed later. The plans for qf07 and qf27 had `required: false` right, yet the SQL for qf27 excluded every dataset with an anatomical image, still so on 2026-11-17 with 0 results: **right plan, wrong SQL**. Plan and summary for qp04 had lost "without … vNavs" in that recording. qp13 put alternatives in one requirement before `any_of` existed and returned no datasets. l11 carried no exclusion in its SQL and still scored 100% recall, so **recall cannot see a lost exclusion**; only precision moves. Two checks test text to plan: `any_of` phrasings, 56 of 57 runs, and 14 age-group phrasings. The Wilson interval of 90.7 to 99.7% for the first is too narrow, since the runs repeat a few phrasings. No check tests negation, grouping or attachment in the plan. The effect of `any_of` and `excluded_diagnosis_terms` on these benchmark cases is unmeasured in the local files.

Our development questions also hold little of it. Hand-checked real exclusions are **9 of 167 recall questions, 3 of 70 requests, 0 of 262 easy searches** and 4 to 6 of 415 demand needs (own count, one reader). Cross-field OR and n-of-m were not found there. A negation-heavy test is therefore a stress test, and its score says nothing about average user satisfaction. All three semicolons in the requests introduce a wish or a non-constraint ("; the longer the better"). Real separators are often not operators at all. In UQV100, of 10,835 crowd queries, 53 contain "or", 178 a comma and one a semicolon, which is a typo (own count, [UQV100](https://figshare.com/articles/_/3180694)).

## What no set covers, and the test to build (proposal)

No set found covers catalogue wording with modalities, dataset-level facts and participant facts in one request. None mixes inclusion, exclusion, wish and background story in one request. Semicolons and line breaks as operators exist only in clinical criteria. Hidden negation over coordinated lists, and cohort words ("drug-naive", "non-smokers", "MRI-negative") with a fixed polarity, were not found in any set; NegEx and BioScope come nearest for lists. We also found no agreement figure for annotating operators in short search requests. Everything in this section is **proposal**; sizes are choices, not measurements.

### Size and composition: 180 own seeds, 390 outside items

| Block | Items | Content |
|---|---|---|
| Explicit exclusion | 25 | negated scan, task and acquisition; two negated scans; diagnosis; exception inside a class |
| Hidden negation | 50 | 30 single (unmedicated, drug-naive, free of, rather than, apart from, healthy only); 20 over lists ("free of depression, anxiety or substance use") |
| Traps | 20 | not only, with and without, besides, no larger than, non-invasive, go/no-go, "type of task does not matter" |
| Operators | 25 | comma, slash, bracket lists; "and" as union; "and" as both in one dataset |
| Attachment and ellipsis | 15 | "T1 and T2 weighted", "resting-state fMRI and EEG in adults" |
| Mixed requests | 30 | at least three clauses with OR and NOT; wish, background story, places already searched |
| Not representable | 15 | cross-field OR, n of m, ages per group, upper bounds, several locations |
| **Own seeds** | **180** | 120 for development, 60 frozen and looked at only for releases |
| Outside, first stage | 390 | 150 Chia/LCT lines, 140 QUEST (20 per template), 100 ExcluIR (70 cues, 30 additive traps), each corrected by hand |
| Outside, second stage | about 250 | 100 OverpassNL, 30 ATIS, 45 NegConstraint, 50 NegEx list sentences, 25 BioScope |

The 150 clinical lines follow the clinical note's split: 40 OR lists, 25 comma or "and" lists, 25 negation over a list, 20 exceptions, 15 "and/or" or semicolon, 25 attachments. Separators need no block of their own, because they are a variant of every multi-clause seed. Hidden negation gets 50 seeds, since 16 to 25 items reveal only total failure. At least a third of the seeds should start from real wording: the recorded real exclusions among the development questions, rephrased NeuroStars requests (the posts are [CC BY-NC-SA 3.0](https://neurostars.org/tos)) and anonymous live searches. Seeds written by someone who has not read the prompt avoid testing our own vocabulary. Development questions that already guided tuning stay out of the frozen 60.

Outside text cannot run through the planner unchanged, because its fields are neuroimaging fields. Two harnesses solve this. **Harness N** asks the same model for the gold record in a domain-neutral form on verbatim outside items. **Harness P** runs our planner on own seeds and on about 70 QUEST shapes refilled with modality, task and diagnosis. High N with low P points at the prompt or the plan schema; low N points at the model. Refilled items and joined Chia lines are marked as derived. QUEST is public and old enough to be in training data (inference), so its scores count as optimistic.

### Variants keep the gold or change it by one step

Six invariant variants per seed, where they apply: comma ↔ semicolon ↔ line break ↔ "and" between top-level clauses; lower case without punctuation, as in voice; politeness plus previous search ("I checked OpenNeuro, no success"); a background sentence that names a catalogue value; typos (filler words first, terms as a separate level); clause order and De Morgan forms. Two directional edits: flip one operator, insert or delete one negation. A person reviews every variant, because removing a separator can create a real ambiguity. Directional checks fail silently when both results are empty, so they require a non-empty result, are compared without result caps, and are run per match tier. Missing values make A and not-A incomplete, so only disjointness is tested for a strict NOT.

### Gold record: the local format with readings

```json
{"id": "hn-017",
 "text": "Depression and bipolar patients, unmedicated; T1w or resting fMRI, ideally 3T",
 "clauses": [
  {"id": "c1", "field": "diagnosis", "values": ["depression", "bipolar disorder"],
   "op": "any", "polarity": "+", "attach": "group:1", "strength": "must",
   "words": "Depression and bipolar patients"},
  {"id": "c2", "field": "topic/text", "values": ["unmedicated", "medication-free"],
   "op": "any", "polarity": "+", "attach": "group:1", "strength": "must",
   "words": "unmedicated"},
  {"id": "c3", "field": "scan", "values": ["T1w", "resting-state fMRI"],
   "op": "any", "polarity": "+", "attach": "dataset", "strength": "must",
   "words": "T1w or resting fMRI"},
  {"id": "c4", "field": "sidecar", "values": ["3T"], "op": "any", "polarity": "+",
   "attach": "dataset", "strength": "wish", "words": "ideally 3T"}],
 "readings": [
  {"tree": {"AND": ["c1", "c2", "c3"]}, "representable": "yes"},
  {"tree": {"AND": ["c1:all", "c2", "c3"]}, "representable": "yes"}]}
```

`field` is one of the local notes' list: diagnosis, scan, topic/text, age, sex, handedness, species, count, institution, location, author, licence, funding, sidecar, size, sessions, design, DOI. `c1:all` marks the reading in which one dataset holds both diagnoses. A tree may contain AND, OR and NOT. `representable` belongs to each reading, because one reading of a sentence can fit the plan while another does not. `attach` is dataset, group, same scan or same subject. A group is not a person: the engine ties conditions to one participant only for sex with age and, as a plan field without a filter line, for scans (`same_subject`). Under an exclusion header or "no A or B", NOT (A OR B) and NOT A AND NOT B count as equal. "Same scan" is kept in gold but reported apart, because the plan ANDs scan terms at dataset level.

Normalise before comparing, as the local notes list: ignore `query_family`, the summary and alternatives lists, `group_operator` with fewer than two effective groups, duplicates, case and plural; report healthy terms separately. A seed with more than one accepted reading carries the label `ambiguous: true`; it is scored in a column of its own (any accepted reading counts) and not in the headline, and the report says whether the engine told the user which reading it took. Take **three checkpoints**: the raw plan, the plan after the code edits, and the SQL. Add one check that the summary names every clause without a filter line.

### Metrics: one headline, errors counted apart

| Level | Metric | Why |
|---|---|---|
| Headline | Exact logical equivalence by truth table over matched clauses, on `representable: yes` seeds with one accepted reading; ambiguous seeds are a separate figure, where matching any accepted reading counts | Correct under De Morgan and distribution; 12 clauses need only 4,096 rows |
| Clauses | Dropped and invented separately, plus F1 | A dropped clause widens results; an invented one empties them |
| Polarity | Accuracy on gold − clauses; false negations on traps | The owner's question |
| Grouping | For each pair of matched clauses, is the lowest joint operator AND or OR | Names the error direction; our own construction, similar to Smatch triples |
| Attachment | Same clause group or a different one | Only where gold fixes it |
| Unsupported logic | Share of `representable: no` readings where the engine says so | A notice is the right answer, not an imitation |
| Robustness | Violation rate over variants minus the same-prompt disagreement rate | Outputs vary between runs even at temperature 0 ([R-NL2SQL](https://arxiv.org/html/2603.17017v1)) |
| SQL | Execution on a synthetic catalogue, one dataset per truth-table row plus missing values | Finds right plan, wrong SQL |

Do not use tree edit distance or partial truth-table credit as a headline: a plan that drops a clause can keep most false rows right. Use Wilson or Beta intervals, not normal approximations ([Bowyer et al.](https://arxiv.org/abs/2503.01747)), and bootstrap by seed, since variants of one seed are not independent ([Miller](https://arxiv.org/html/2411.00640v1)). With five runs on every seed and three per variant, the full test needs up to 180 × 5 + 180 × 8 × 3 = **5,220 planner calls**.

What these sizes resolve (own Wilson calculation, 95%, as if each seed were scored once): 144 of 180 right gives 73.6 to 85.2%, 48 of 60 gives 68.2 to 88.2%, 40 of 50 gives 67.0 to 88.8%, 20 of 25 gives 60.9 to 91.1%. Comparing two versions needs about 6 to 0 or 10 to 2 discordant seeds in an exact McNemar test (own calculation in the notes). Categories other than hidden negation are exploratory.

**Annotation.** Double-label 45 own seeds and 50 outside lines without seeing each other's labels. Report clause F1, operator kappa and exact equivalence, and turn disputes into accepted readings; plan for about 10% such items, by analogy with the 88% span agreement. The clinical note estimates 5 to 10 hours for 150 Chia lines for one person, plus half that for the overlap (estimate). Start with 40 own seeds and the first 40 Chia lines, fix the guide, then label the rest.

**Order of work.** First pin the probe failures in tests, because they need no new data and no model. Then label the pilot, then run harness P on the raw plan. The outside sets come after that.

## Decisions for the owner

| # | Decision | Recommendation |
|---|---|---|
| 1 | "drug-naive", "unmedicated", "medication-free": wanted phrase or exclusion? | **Wanted phrase**, with the other wordings as alternatives. An exclusion would count unstated as absent: in the recorded epilepsy search, 962 of the remaining datasets recorded no diagnosis. Medication has no slot of its own. Second-reader suggestion (2026-11-25): keep datasets that say nothing, below the ones that state it. Today a text condition has no "not recorded" state, so a dataset that never mentions the word is dropped (code reading, `uncertain/tier.py`). A pure ranking boost would also keep datasets that state the opposite, so a "possible" state with a visible reason fits better than a boost |
| 2 | "non-smokers", "non-musicians": wanted group or exclusion? | **Wanted phrase** when it names a group, as in comparison groups; exclusion for "no smokers" or "exclude smokers" |
| 3 | "MRI-negative" | **Wanted phrase**: it names a patient subtype, and an exclusion of MRI would be wrong |
| 4 | "Healthy only", "patients only", "no patients" | Mark as exclusions in gold with `representable: no` until a slot exists; today healthy filters nothing |
| 5 | A plain list of diagnoses joined by "and" | Keep the prompt's rule (any of them) as the accepted first reading; list "both in one dataset" as the second |
| 6 | "Children and adults", "patients and controls" | Decide per field whether one dataset can hold both. The database rule "an impossible AND means OR" does not carry over, because a dataset holds many people |
| 7 | Exclusion level | Decide whether "epilepsy except temporal lobe" removes datasets that hold both. Today it does |
| 8 | Unstated values | Decide whether a strict exclusion keeps datasets that record nothing. Today it does for diagnoses |
| 9 | "Besides fMRI also EEG", "currently using HCP" | Addition, and no filter; accept "not HCP" as a soft second reading |
| 10 | Logic with no slot | A visible notice plus the nearest supported search, or a refusal |
| 11 | Order of repair | `required: false` first: the notes rate it the largest unguarded loss, and a negated filter line of its own would remove it |
| 12 | Outside data | Keep sets without a licence (RECEEM, ExcluIR, NegConstraint, OverpassNL, NL2SQL-BUGs) local, and commit no AMBROSIA rows. Chia and LCT (CC BY 4.0) can be built on now with attribution; clarify QUEST's data licence before publishing anything derived from it. Local copies are in `benchmarks/clauses/work/` (ignored by git), without AMBROSIA |

Items 1 to 3 have no answer in the sources. The words are real: Europe PMC returned 520 abstract hits for drug-naive, 526 for unmedicated, 228 for MRI-negative and 101 for non-smokers together with fMRI or EEG (own query, order of magnitude, [REST API](https://www.ebi.ac.uk/europepmc/webservices/rest/search)). Those are author wordings; we found no study of how searchers negate in dataset requests.

## Conclusion

The missing dataset is mostly a missing decision about what the gold should be. Public sets disagree with each other on the cases that matter to us, such as "not A or B" and "besides X", so adopting any one of them would adopt its convention and report the difference as a model error. A gold format with several accepted readings and a per-reading "representable" flag turns that into data, and it separates three questions that a single accuracy figure hides: did the model understand, can the plan say it, does the SQL keep it.

The cheapest progress needs no dataset. The probes already name faults that any correct plan would run into, so a clause benchmark run before they are fixed would partly measure the compiler. And because exclusions are rare in our recorded questions, the new test should decide whether the engine is safe on rare wording, not whether it improves for the typical search.
