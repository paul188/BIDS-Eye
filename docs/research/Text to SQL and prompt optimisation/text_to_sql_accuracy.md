# Raising accuracy and consistency of LLM text-to-SQL / semantic parsing (2023 – Nov 2026), judged for BIDS-Eye

Setting reminder: about 10 tables, a domain vocabulary (diagnoses, tasks, modalities, age groups), 70 gold requests, recall ~68% and precision ~56%. Current pipeline: the LLM produces a QueryPlan, a second LLM writes the SQL, and code validates and rewrites it. Failure classes: wish/quality words searched as README text, recorded facts searched as text instead of the column, wrong AND/OR structure, invented values, and run-to-run variation at temperature 0.

Research budget note: about 17 tool calls. Numbers marked "(fetched)" were read from the primary page in this session. Numbers marked "(search summary)" come from a search-engine summary of the primary source and were not read in full text. Anything recalled from prior knowledge without a fetch is listed under Gaps, not under Cited Findings.

## 1. Intermediate representation / DSL / structured output, then code compiles SQL, versus LLM writes SQL

### Takeaway
The 2026 evidence consistently favours "LLM fills a constrained representation, deterministic code compiles SQL" whenever the representation covers the question space. Measured gains run from +4.4 pp EX on open-domain Spider up to +8 to +40 pp on small enterprise/insurance schemas. The cost is coverage: questions outside the representation fail with a refusal or error instead of a wrong answer. Constrained JSON decoding by itself is not the risk. The risk is forcing the model to reason inside the JSON; the fix is to let it reason (or plan) first and fill the schema second.

### Cited Findings
- **SQLStructEval (arXiv 2604.06736, 2026), Spider dev, 1,034 questions, GPT-5-mini, 10 samples per question at T=1.0 (fetched).** In the compile-style pipeline the LLM emits JSON with `select/from/joins/where/group_by/having/order_by/limit/distinct`, and a deterministic compiler builds an AST and then SQL. Table 3 EX: Direct SQL 0.742, DIN-SQL 0.736, Compile-style 0.785 (+4.3 pp over direct). AST similarity among correct outputs: 0.552 direct vs 0.632 compile-style. Pipeline validity: JSON valid 0.998, compilable 0.971, end-to-end success 0.959. The prose gives 0.7864 vs 0.7412, slightly different from the tables. The authors note that a deterministic translation cannot fix a wrong table or ordering choice already present in the representation. — [SQLStructEval](https://arxiv.org/html/2604.06736v1)
- **SQLStructEval caveat (fetched).** "Distinct structures (all)" was *higher* for compile-style (2.527) than for direct SQL (1.908) under T=1 sampling. Compile-style raised correctness and the agreement among correct outputs, but did not by itself remove sampling diversity. Under paraphrase, compile-style showed "improved structural consistency … although some degree of variance remains" (no numbers given). Run-to-run structural variance for direct SQL was large: GPT-5-mini paraphrase-sensitive fraction 0.900 vs Gemini-3-Pro 0.195, and schema-perturbation sensitive fraction 0.640. No temperature-0 experiments were run. — [SQLStructEval](https://arxiv.org/html/2604.06736v1)
- **dbt Labs semantic-layer vs text-to-SQL benchmark, April 2026 (fetched).** ACME Insurance dataset (15 tables, from Sequeda et al.), 11 questions, 20 runs per model. On the modeled project: Claude Sonnet 4.6 scored 90.0% text-to-SQL vs 98.2% semantic layer, and GPT-5.3-Codex scored 84.1% vs 100%. Across 16 model and reasoning-effort combinations before modeling, the semantic layer scored 87.2–100% and text-to-SQL 50–65%. On the unmodeled schema, questions inside semantic-layer coverage ("not too many hops") scored 100% semantic layer vs 62.5% / 51.2% text-to-SQL. Questions outside coverage scored 0% semantic layer, which returned an error instead of wrong data, vs 70–100% text-to-SQL. In 2023 with GPT-4, text-to-SQL scored 32.7% and the semantic layer 60.5%. Text-to-SQL failures were "plausible but wrong numbers". dbt's recommendation: use the semantic layer where it covers the question and fall back to text-to-SQL for ad hoc questions. — [dbt blog](https://docs.getdbt.com/blog/semantic-layer-vs-text-to-sql-2026)
- **Sequeda, Allemang & Jacob (2023/2024), insurance enterprise schema (search summary).** Zero-shot GPT-4 scored 16% over the raw SQL schema vs 54% over a knowledge-graph representation of the same database. — [dbt blog / search summary](https://docs.getdbt.com/blog/semantic-layer-vs-text-to-sql-2026); [PREreview](https://prereview.org/reviews/17993725)
- **"Bounded Semantic Planning and Deterministic Compilation for Reliable Enterprise Text-to-SQL" (Yi Ai, arXiv 2608.16663, Aug 2026) (search summary; PDF not decodable).** On an insurance benchmark it was adjudicated correct on 37/38 questions (97.4%), vs 21/38 (55.3%) for direct DDL-to-SQL generation. Architecture details were not verified. — [arXiv 2608.16663](https://arxiv.org/pdf/2608.16663)
- **Semantic-layer-mediated agent (arXiv 2606.31041, 2026) (search summary).** The LLM emits a compact "Semantic Model Query" that a deterministic engine compiles to SQL. It reports 94.15% EX on Spider2-snow (547 tasks). This is a full system and does not isolate the IR's contribution. — [arXiv 2606.31041](https://arxiv.org/html/2606.31041v1)
- **PlanCompiler (arXiv 2604.13092, 2026) (search summary).** On a 300-task multi-step pipeline benchmark (not pure text-to-SQL), the compiled system scored 92.67% vs 67% for direct GPT-4.1 code generation and 62.33% for Claude Sonnet 4.6. Claude matched or beat the compiler on the SQL-roundtrip subset. — [PlanCompiler](https://arxiv.org/html/2604.13092)
- **NatSQL (2021, pre-LLM baseline for the idea).** It is a SQL IR that removes GROUP BY, HAVING, JOIN ON and other clauses that are hard to map from question wording, and it reported state-of-the-art Spider EX at the time. — [NatSQL](https://arxiv.org/pdf/2109.05153)
- **DIN-SQL (2023)** uses NatSQL as the IR for medium and hard questions only. Easy questions go straight to few-shot SQL because intermediate steps can hurt simple cases. — [DIN-SQL](https://arxiv.org/pdf/2304.11015)
- **Constrained decoding / JSON mode and accuracy.** "Let Me Speak Freely?" (Tam et al., EMNLP Industry 2024) found reasoning drops under format restrictions, worst for JSON-mode, then format-restricting instructions, then NL-to-format; unrestricted output was best. Structured formats were competitive or better on classification tasks. — [arXiv 2408.02442](https://arxiv.org/html/2408.02442v3); [ACL Anthology](https://aclanthology.org/2024.emnlp-industry.91)
- **Rebuttal.** dottxt argues the study confused JSON-mode with structured generation and used different prompts for the two arms; with matched prompts, structured generation did not hurt. — [dottxt "Say What You Mean"](https://blog.dottxt.ai/say-what-you-mean.html)
- **Independent replication.** Structured output was as good or better for LLaMA3-8B, but the result did not hold for GPT-4o-mini. Effects are model- and task-dependent. — [Dylan Castillo](https://dylancastillo.co/posts/say-what-you-mean-sometimes.html)

### Inferences
- BIDS-Eye is the favourable case for compile-style: about 10 tables, a closed set of filter kinds (diagnosis, task, modality, age group, counts, free-text topic), and a vocabulary that can be enumerated. That matches the "covered by the semantic layer" subset where dbt saw 100% vs 51–62%, and the small-schema insurance studies (+40 pp, +16 to +42 pp). The current two-LLM design (QueryPlan, then SQL) already has the IR. The second LLM call re-opens every failure the QueryPlan had already resolved: text vs column, AND vs OR, invented values. Compiling SQL from the QueryPlan removes three of the five known failure classes by construction.
  - Recorded facts are always compiled to columns.
  - The logic tree is explicit in the plan.
  - Values are checked against the catalogue before compile.
- The remaining errors move into the plan, i.e. how the question is understood. These errors are visible and testable as JSON diffs against gold plans, which makes the benchmark diagnosable per field.
- Keep a fallback for out-of-coverage questions, as dbt recommends. Either refuse or ask for clarification, or route those questions to free SQL with a flag. Logging how often the fallback fires measures coverage.
- To avoid the "Let Me Speak Freely" penalty, let the model write a short free-text reading of the question, or a reasoning field placed first in the schema, before the structured fields. Keep field descriptions explicit. Reasoning models with native structured output appear less affected (Castillo; dbt saw no gain from higher reasoning effort).
- Compile-style alone does not guarantee identical output: SQLStructEval saw more distinct structures under T=1 sampling. Determinism must also come from canonicalising the plan (sorted sets, normalised values) and from caching (see Q7).

### Gaps
- No study found that runs compile-style vs direct SQL at temperature 0 and measures exact-repeat rate.
- 2608.16663 and 2606.31041 numbers come from search summaries; I could not read either full text. Both are single-author or vendor-adjacent preprints, not peer-reviewed.
- No study found that measures function-calling into a query builder specifically, as opposed to JSON IR. These are mechanically the same thing.

## 2. Schema linking and value linking (CHESS, CodeS, RESDSQL, DIN-SQL, MAC-SQL, LSH/embedding value retrieval)

### Takeaway
Value retrieval, i.e. finding the actual stored value the question refers to, is one of the highest-yield single components. In CHASE-SQL, removing LSH value retrieval cost 2.9 pp EX on BIRD. For a 10-table catalogue, schema linking (choosing tables and columns) matters little. Value linking from user words to catalogue values (diagnosis synonyms, task names, modality codes) matters a lot, because it is exactly the "invented values" failure.

### Cited Findings
- **CHASE-SQL ablation, BIRD dev, Gemini 1.5 Pro (fetched).** Full system 73.01% EX; without LSH value retrieval 70.09% (−2.92). — [CHASE-SQL](https://arxiv.org/html/2410.01943v1)
- **BIRD leaderboard snapshot in the CHASE-SQL paper (fetched).** Test EX: CHESS 66.69 (dev 65.00), MCS-SQL+GPT-4 65.45, Distillery+GPT-4o 71.83. CHESS's core contribution is retrieval of entities and values plus schema pruning. — [CHASE-SQL Table 2](https://arxiv.org/html/2410.01943v1)
- **LitE-SQL (2025).** Uses vector-based schema linking plus execution-guided self-correction as a lightweight pipeline. — [LitE-SQL](https://arxiv.org/pdf/2510.09014)
- **Real-database gap.** Commentary on BIRD stresses that "dirty" values and the need to match stored value formats are a major source of error on real databases. — [beancount research log](https://beancount.io/bean-labs/research-logs/2026/06/06/bird-benchmark-text-to-sql-real-database-gap)
- **Spider 2.0 (enterprise scale).** About 812 columns per database on average in Spider 2.0-Snow, where column exploration is a core agent step (ReFoRCE). — [ReFoRCE](https://arxiv.org/pdf/2502.00675v5)

### Inferences
- Transfers to BIDS-Eye: value linking. Build a deterministic resolver from user words to catalogue values (exact, then synonym table, then trigram or embedding nearest neighbour above a threshold, then "unresolved"). Give the LLM only the resolved candidates, or let it choose among the top-k candidates via an enum in the JSON schema. This is LSH/embedding value retrieval scaled to a small catalogue. Enum-constrained fields make invented values impossible.
- Enterprise-only: column pruning, schema filtering and column exploration agents (CHESS schema selection, RESDSQL ranking, MAC-SQL selector, ReFoRCE column exploration). With about 10 tables the full schema fits in context. Pruning brings little benefit and risks dropping needed columns.

### Gaps
- I did not fetch CHESS, CodeS, RESDSQL or MAC-SQL papers in this session, so their own ablation numbers are not recorded here. I recall that CHESS reported large gains from entity and value retrieval, but have not verified the figure.

## 3. Multiple candidates plus selection (CHASE-SQL, XiYan-SQL, MCS-SQL, execution-based self-consistency, pairwise selectors)

### Takeaway
Generating several diverse candidates and selecting among them is the single largest gain in top BIRD systems. In CHASE-SQL, self-consistency added +5.8 pp and a trained pairwise selector added about 6 pp more, with an oracle ceiling about 20 pp above a single query. It costs about 20× the generation calls. Majority voting by execution result also reduces run-to-run variation because the output is the modal answer. For BIDS-Eye, voting over QueryPlans (or over result sets) is cheaper and more useful than voting over SQL.

### Cited Findings
- **CHASE-SQL, BIRD dev, Gemini 1.5 Pro (Table 1, fetched).** Single query 63.01; self-consistency 68.84 (+5.84); upper bound 82.79 (+19.78). Test: 73.0% EX, first on BIRD at submission (ICLR 2025). — [CHASE-SQL](https://arxiv.org/html/2410.01943v1); [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/974ff7b5bf08dbf9400b5d599a39c77f-Abstract-Conference.html)
- **CHASE-SQL candidate pool (fetched).** Three generators × 7 candidates = 21. Going beyond about 20 candidates gave no significant gain.
- **Selection agent vs self-consistency per generator (Table 6, fetched).** For example, the query-plan generator at T=0.5: self-consistency 65.78 vs selection agent 71.7. The divide-and-conquer generator: 66.43 vs 71.31. The paper reports roughly +6 pp from selection.
- **Binary selection accuracy (Table 5, fetched).** Untuned Claude-3.5-Sonnet 60.21, Gemini-1.5-Pro 63.98, fine-tuned Gemini-1.5-Flash 71.01. Untuned LLMs are weak judges of which SQL is correct. — [CHASE-SQL](https://arxiv.org/html/2410.01943v1)
- **Ablation (Table 7, fetched).** Replacing the selector with self-consistency costs −4.17 pp. Using only a ranker agent costs −7.5 pp. — [CHASE-SQL](https://arxiv.org/html/2410.01943v1)
- **Limits of voting, quoted from CHASE-SQL.** "The most consistent answers would not always be the correct ones"; consistency "can inadvertently exclude correct queries that are less frequent." — [CHASE-SQL](https://arxiv.org/html/2410.01943v1)
- **DAIL-SQL (search summary of repo).** 86.2 Spider test EX without voting, 86.6 with self-consistency, i.e. voting added only +0.4 pp there. — [DAIL-SQL GitHub](https://github.com/beachwang/dail-sql)
- **Survey (2024).** Self-consistency raises accuracy but "significantly increase[s] inference cost and time". — [Text-to-SQL survey, arXiv 2408.05109](https://arxiv.org/pdf/2408.05109)
- **Confidence estimation (2025).** Uses agreement among sampled SQL, judged by execution results, as a confidence signal. Sampling "can yield significantly different answers". — [arXiv 2508.14056](https://arxiv.org/pdf/2508.14056)
- **CSC-SQL (2025).** Combines self-consistency with an RL-trained merge/revision model, and notes that without RL training the correction step often degrades performance. — [CSC-SQL](https://arxiv.org/pdf/2505.13271)

### Inferences
- In BIDS-Eye, N samples of the QueryPlan (e.g. 3–5) with field-wise majority vote give two things.
  - Accuracy: roughly the self-consistency gain.
  - Stability: the modal plan is far more stable run-to-run than a single sample.
- Field-wise voting works on diagnoses, tasks, modalities, logic structure and counts. Because SQL is then compiled deterministically, equal plans give equal SQL. Disagreement among samples is a free ambiguity detector: show a clarification or a "we read this as X" note.
- Learned pairwise selectors need training data (CHASE fine-tuned on BIRD train). With 70 gold requests this is not feasible. An untuned LLM judge was only 60–64% accurate in CHASE.

### Gaps
- XiYan-SQL and MCS-SQL ablation numbers were not fetched in this session.
- I found no study quantifying how much self-consistency reduces run-to-run variance, as distinct from raising accuracy.

## 4. Execution-guided repair and self-correction

### Takeaway
Execution-guided fixing (syntax error or empty result, then repair) gives a reliable +2 to +4 pp. Generic "check your answer" self-correction without an execution signal or a trained corrector is unreliable and can degrade results. Empty-result retry is risky in a search setting, where an empty result can be the correct answer and "fixing" it loosens the user's constraints.

### Cited Findings
- **CHASE-SQL query fixer (fetched).** Removing it costs −3.78 pp (73.01 → 69.23). Per generator, adding the fixer gives +1 to +3.8 pp (baseline 57.75 → 61.58). The fixer is triggered by syntax errors or empty results. — [CHASE-SQL Tables 4 and 7](https://arxiv.org/html/2410.01943v1)
- **LitE-SQL (2025).** Self-correction reduced all error categories across model scales; the *first* correction pass gave the largest gain on BIRD (diminishing returns). — [LitE-SQL](https://arxiv.org/pdf/2510.09014)
- **CSC-SQL (2025).** The correction model without GRPO training "often results in degraded performance". — [CSC-SQL](https://arxiv.org/pdf/2505.13271)
- **Error study of ICL text-to-SQL on BIRD.** 47.8% of 6,136 generated queries contain at least one true error, and about 15.4% are flagged with "not-an-error" problems. Error judgments themselves are unreliable, which undermines correction loops that rely on an LLM judging correctness. — [arXiv 2501.09310](https://arxiv.org/pdf/2501.09310)
- **MAGIC (2024).** Generates self-correction guidelines from the agent's own failure history instead of generic correction prompts. It is motivated by generic self-correction being unreliable. — [MAGIC](https://arxiv.org/pdf/2406.12692)
- **Recent repair-focused systems (not read in full).** ErrorLLM (2026) models SQL error types for targeted refinement; "SQL Query Engine: A Self-Healing LLM Pipeline for … PostgreSQL" (2026). — [ErrorLLM](https://arxiv.org/pdf/2603.03742); [Self-healing pipeline](https://arxiv.org/pdf/2604.16511)

### Inferences
- With deterministic compile, syntax errors largely disappear; the compiler guarantees valid SQL. Repair then shifts to plan validation.
  - Unknown value: resolve via the catalogue, or ask.
  - Contradictory filters, e.g. age group "children" and min age 40: flag.
- Do not auto-relax on empty results. Instead, report which single condition eliminated everything (run drop-one counts deterministically) and offer the relaxed query as a suggestion. This keeps precision, which is the weaker metric at 56%.

### Gaps
- I did not get exact DIN-SQL self-correction ablation numbers (the "generic" vs "gentle" correction prompts). I recall that DIN-SQL found a generic correction prompt could hurt stronger models, but did not verify this in this session.

## 5. Few-shot example selection (DAIL-SQL etc.) and the negative effect of static examples

### Takeaway
Retrieving examples similar to the question beats random or static examples by about 1–4 pp on Spider. Masking domain words before retrieval and matching on SQL skeleton help further. Instance-specific synthetic examples were the strongest single generator in CHASE-SQL (+9.3 pp). Static few-shot examples bias the model toward their patterns. That is consistent with BIDS-Eye's "wish words as README text" failure, though I found no paper that measures this harm directly.

### Cited Findings
- **DAIL-SQL ablation, GPT-4 Spider EX (search summary of repo table; column alignment uncertain).** 1-shot: random about 77.4, question similarity 78.8, masked-question similarity 79.1, DAIL selection (masked question plus SQL skeleton similarity) 80.2. 3-shot: question similarity 79.2, masked 81.5, DAIL 81.7. For GPT-3.5 at 1-shot, masking moved 74.3 to 76.0. — [DAIL-SQL GitHub](https://github.com/beachwang/dail-sql); [paper arXiv 2308.15363](https://arxiv.org/pdf/2308.15363v3)
- **CHASE-SQL "online synthetic" examples (fetched).** Per question, the LLM generates examples covering the relevant schema and SQL features. As a single-candidate generator: 57.75 → 67.09 (+9.34 pp). The guideline variants were +7.7 (R_f, feature-based) and +9.0 (R_t, table-based). — [CHASE-SQL Tables 4 and 8](https://arxiv.org/html/2410.01943v1)
- **Metadata-agnostic example selection (2024).** Learns representations for example selection that do not depend on schema metadata. — [arXiv 2410.14049](https://ar5iv.labs.arxiv.org/html/2410.14049)

### Inferences
- In a compile-style design, few-shot examples should be question → QueryPlan JSON pairs, not question → SQL. Retrieve the k nearest gold requests from a growing curated bank. The 70 gold requests are the starting bank, but hold some out for evaluation to avoid leakage.
- Include negative-pattern examples. Example: "well-documented datasets with good quality" → no README text filter, `quality_hint` ignored or logged. Example: "with fMRI" → modality column, not text. These target the observed failure classes.
- Mask domain values when computing similarity (DAIL masking), so "children with ADHD doing a Stroop task" retrieves structurally similar plans rather than only ADHD questions.

### Gaps
- I found no paper that quantifies the harm of static examples that teach wrong patterns. This is plausible from the retrieval-vs-random gap, but not measured directly.
- Effect of the number of examples beyond 3–5 was not verified in this session.

## 6. Decomposition, query-plan chain of thought, and AND/OR (conjunction/disjunction) errors

### Takeaway
Decomposition-style CoT (divide-and-conquer, query-plan CoT) improves a single candidate by about +6 pp on BIRD. DIN-SQL shows that decomposition helps hard queries but can hurt easy ones. I found no paper that isolates AND/OR logic errors with numbers. The most robust fix for wrong logic is to make the logical structure an explicit field of the IR (a tree of groups with explicit `any_of` / `all_of`) and validate it in code.

### Cited Findings
- **CHASE-SQL single-candidate gains, BIRD dev (fetched).** Query-plan CoT 63.62 (+5.87 over 57.75), divide-and-conquer CoT 63.92 (+6.17). — [CHASE-SQL Table 4](https://arxiv.org/html/2410.01943v1)
- **DIN-SQL.** Decomposition, classification by difficulty and NatSQL IR for medium and hard queries. Easy queries are routed to plain few-shot because intermediate steps can hurt simple tasks. — [DIN-SQL](https://arxiv.org/pdf/2304.11015)
- **SQLStructEval paraphrase sensitivity (fetched).** For GPT-5-mini, 90% of questions changed SQL structure under paraphrase (AST similarity 0.328). Structure, including WHERE logic, is fragile to wording in direct SQL generation. — [SQLStructEval](https://arxiv.org/html/2604.06736v1)

### Inferences
- The BIDS-Eye failures "alternatives ANDed" and "two groups merged into one OR list" are structural. Represent conditions as `criteria_groups: [{role: "patients", all_of: [...], any_of: [...]}, {role: "controls", ...}]`. Then compile with fixed rules: within-field alternatives become OR, across fields become AND, and separate groups become separate EXISTS clauses. Add plan-level validators, e.g. two diagnoses joined by "or" in the question must not both be ANDed.
- Prompt the model to first list the sub-conditions in words (query-plan CoT) and only then fill the JSON. This matches the +6 pp CoT effect and the "reason before format" lesson from Q1.

### Gaps
- No primary study found with numbers specifically on conjunction/disjunction scope errors in LLM semantic parsing.

## 7. Nondeterminism at temperature 0 and getting the same answer for the same question

### Takeaway
Temperature 0 is not deterministic on hosted APIs, mainly because inference kernels are not batch-invariant: a request's numerics depend on what else is in the batch. Clients cannot fix this on hosted endpoints. Practical determinism for BIDS-Eye has to come from the system layer:
- normalise the question and cache the interpretation (already deployed);
- canonicalise the plan (sorted, deduplicated, catalogue-resolved values);
- compile SQL deterministically;
- optionally, use majority vote over N plan samples.

### Cited Findings
- **Thinking Machines (Horace He et al., Sept 2025) (fetched).** Qwen3-235B-A22B-Instruct-2507 at T=0 produced 1,000 completions of one prompt with **80 unique outputs**; the most common appeared 78 times. All outputs were identical for the first 102 tokens and diverged at token 103 (992 "Queens, New York" vs 8 "New York City"). With batch-invariant kernels, all 1,000 were identical. — [Thinking Machines blog](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- **Root cause and cost (fetched).** Lack of batch invariance means server load changes batch size, which changes numerics. This is not primarily floating-point atomics. Cost on Qwen3-8B, 1,000 sequences: default vLLM 26 s, deterministic unoptimised 55 s, deterministic with improved attention 42 s (about 1.6×). The fix is only available to whoever runs the inference stack. — [Thinking Machines blog](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- **Applies beyond GPUs (search summary).** CPU- and TPU-served endpoints are affected too. — [Simon Willison link post](https://simonwillison.net/2025/Sep/11/defeating-nondeterminism)
- **IBM preprint on LLM output drift (search summary).** Some models gave 100% output consistency at T=0, while GPT-OSS-120B gave only 12.5%. Consistency is model- and serving-dependent. — [arXiv 2511.07585](https://arxiv.org/pdf/2511.07585v1)
- **Practitioner reports.** Users report the same NL question producing different SQL at T=0 with no prompt changes. — [OpenAI forum](https://community.openai.com/t/how-to-get-consistent-sql-queries-from-gpt-40-for-the-same-input/980971)
- **Determinism does not imply correctness (practitioner blog).** Greedy decoding over an ambiguous schema "reliably picks the same wrong join every time". — [DEV Community](https://dev.to/harshit_colrows/the-text-to-sql-accuracy-cliff-why-deterministic-compilers-beat-llm-guessing-2860)

### Inferences
- Divergence happens at near-tie tokens. In a JSON plan these are exactly the ambiguous decisions, such as whether "ADHD or autism" is OR or two groups. Small, enum-constrained decisions with fewer free tokens should reduce the number of near-tie points compared with free SQL. Not measured; this is an inference.
- Ranked options for "same question, same answer":
  1. Exact-match cache on the normalised question, then the plan. The interpretation cache is already live.
  2. Canonicalise the plan before compile, so that cosmetically different plans become one plan, then one SQL.
  3. Field-wise majority vote over 3–5 samples for uncached questions.
  4. Deterministic compile.
  5. Pin the model version.
  - Self-hosting with batch-invariant kernels is the only route to bitwise determinism and is probably not worth it for this setting.
- Evaluate stability as a metric: run each gold request K times and report the exact-plan agreement rate and the result-set Jaccard, alongside recall and precision.

### Gaps
- No study found that measures SQL-level repeat rate at T=0 for hosted frontier APIs on text-to-SQL specifically.
- Whether Anthropic/OpenAI hosted endpoints offer batch-invariant serving as of Nov 2026: not found.

## 8. Leaderboard state (BIRD, Spider 2.0) and shared techniques of top systems

### Takeaway
BIRD test EX at the top is now about 80–82%, vs 92.96% for humans. Spider 2.0 (enterprise, about 800 columns per database) was in the 30s% for agent systems in 2025. Semantic-layer-mediated systems now report much higher Spider2-snow numbers in 2026 preprints. The techniques top systems share are value/schema retrieval, multiple diverse generators, a selection model, an execution-guided fixer, and increasingly RL fine-tuning on verified data.

### Cited Findings
- **Huawei DataGallery-Text2SQL (self-reported).** First on BIRD as of 9 Sept 2026 with 82.39% EX and R-VES 77.64; track unclear. — [Technology Magazine](https://technologymagazine.com/news/huawei-datagallery-tops-benchmark-for-enterprise-text2sql-ai)
- **Google Gemini-SQL2 (Gemini 3.1 Pro).** 80.04% EX on the BIRD single-model track; no technical report as of June 2026. Human performance 92.96%. These are secondary sources; I could not verify them against bird-bench.github.io. — [AI Weekly](https://aiweekly.co/alerts/googles-gemini-sql2-tops-bird-text-to-sql-at-8004)
- **ReViSQL ("Human-Level Text-to-SQL via RL on Verified Data, Without Pipeline Engineering", arXiv 2603.20004).** 93.2% on an expert-verified BIRD Mini-Dev set, a different, smaller, cleaned set and not comparable to the leaderboard. Its point is that BIRD label noise caps measured EX and that RL on verified data can replace pipeline engineering. — [arXiv 2603.20004](https://arxiv.org/html/2603.20004v2)
- **2024 BIRD state (fetched from CHASE-SQL).** CHASE-SQL 73.0 test, Distillery 71.83, CHESS 66.69, MCS-SQL 65.45. — [CHASE-SQL](https://arxiv.org/html/2410.01943v1)
- **Spider 2.0.** ReFoRCE (self-refinement, consensus enforcement, column exploration) scored 35.83 on Spider 2.0-Snow and 36.56 on Lite, first at the time. An earlier version scored 31.26/30.35, and Spider-Agent's baseline was 20.29. Spider 2.0-Snow has 547 tasks, 152 databases and about 812 columns per database. — [ReFoRCE](https://arxiv.org/pdf/2502.00675v5); [Emergent Mind](https://www.emergentmind.com/topics/spider-2-0-benchmark)
- **Semantic-layer agent on Spider2-snow:** 94.15% (2026 preprint, see Q1). — [arXiv 2606.31041](https://arxiv.org/html/2606.31041v1)

### Inferences
- What transfers to BIDS-Eye:
  - value retrieval;
  - multiple samples with voting;
  - execution/validation-driven fixing;
  - retrieved few-shot examples;
  - plan-first CoT;
  - per-question evaluation with a verified gold set (ReViSQL's lesson: gold-label quality caps measured accuracy, so keep auditing the 70 gold requests).
- Enterprise-only: schema pruning, column exploration agents, multi-dialect handling, and very long context management.
- Leaderboard techniques optimise for open-ended SQL over unknown schemas. BIDS-Eye has a fixed schema and a closed intent space, the case where 2026 evidence (dbt, SQLStructEval, the semantic-layer papers) shows constrained-IR-plus-compiler beating free SQL.

### Gaps
- I could not verify current BIRD and Spider 2.0 rankings directly on bird-bench.github.io or the Spider 2.0 site. The Huawei and Gemini-SQL2 numbers are press and secondary sources.
- XiYan-SQL's reported numbers and ensemble design were not fetched in this session.
