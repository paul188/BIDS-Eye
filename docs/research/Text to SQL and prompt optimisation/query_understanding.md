# LLM query understanding for structured / faceted search: hard filters, soft preferences, vocabulary linking (2023 to Nov 2026)

Scope note: about 20 tool calls. Several arXiv PDFs (MACS, LEAPS) could not be parsed as PDFs but were read through their arXiv HTML versions. Some numbers come from secondary summaries; these are marked "(secondary)". Newest sources first within each section.

## 1. Hard vs soft constraint classification and query relaxation in LLM-driven faceted / e-commerce search

### Takeaway
Production systems do not let the LLM decide freely which constraints are required. They use (a) a small, fixed class of constraints that are never relaxed (price ceilings, brand exclusions, dietary restrictions), (b) everything else as optional (SHOULD), dropped in a fixed order when results run thin, and (c) in the strongest system (Taobao LEAPS), search yield plus a relevance verifier decide empirically which attributes to keep. Gains are large on multi-constraint queries: on queries with 4 or more constraints, F1@20 rose from 0.32 to 0.70.

### Cited Findings
- **MACS (Huang, Clay, Beygi, Sarda, Golrezaei, Saberi; arXiv 2608.14068, Aug 2026), conversational e-commerce over a limited catalogue:**
  - Extracted slots go into SQL WHERE clauses as hard filters. The hard constraints are brand exclusions, price ceilings and minimum specs. Other spec preferences are optional. — [MACS](https://arxiv.org/html/2608.14068)
  - Relaxation fires when hard constraints return fewer than 3 results. It drops "the least-critical optional specification constraint first". "Price ceilings and brand exclusions, however, are never relaxed." It never returns an empty set and discloses which constraints were loosened. — [MACS](https://arxiv.org/html/2608.14068)
  - Single-turn, 140 queries: MACS pass rate 87.1%, avg 0.681, filter score 0.970. GPT+Catalog: 72.1% pass, 0.639. Gemini+Catalog: 68.6%, 0.662. Disclosure of loosened constraints on catalogue-impossible queries: MACS 0.925, GPT 0.588, Gemini 0.550. — [MACS](https://arxiv.org/html/2608.14068)
  - Ablation (225 queries): removing SQL enforcement of hard constraints dropped the average from 0.681 to 0.628 and the pass rate from 85.3% to 81.3%. On 19 brand-constrained queries the brand score fell from 1.000 to 0.684, so the LLM alone violates exclusions. — [MACS](https://arxiv.org/html/2608.14068)
  - The paper does not describe how products with missing attribute values are treated. — [MACS](https://arxiv.org/html/2608.14068)
- **LEAPS (Wang, Wu, Wang, Li; Taobao AI Search; arXiv 2601.05513, Jan 2026):**
  - The query is split into a core product term plus an attribute set. No classifier labels attributes as hard or soft. Instead, candidate rewrites (attribute subsets) are run against the search engine, and the subsets that yield the most verifier-confirmed relevant items become training targets (posterior-knowledge SFT, top-k=4). GRPO RL with a set-level "Effective Relevance" reward then keeps the rewrites diverse. The Expander is built on Qwen3-14B. — [LEAPS](https://arxiv.org/html/2601.05513)
  - The relevance verifier is binary with a rationale. Its inputs are OCR text, reviews, price, sales and brand. It was trained on about 800K labelled query-item pairs. It agrees with annotators about 95% of the time (κ=0.88), lowest on the heavy-constraint bucket (0.82). — [LEAPS](https://arxiv.org/html/2601.05513)
  - Offline F1@20 on Taobao: raw retrieval 0.60, Query2Doc 0.59, ICL LLM pipeline 0.69, Claude Opus 4 rewriting 0.72, LEAPS 0.81. On ESCI: 0.53, then 0.62 (ICL), 0.66 (Opus 4), 0.73 (LEAPS). — [LEAPS](https://arxiv.org/html/2601.05513)
  - F1@20 by number of constraints, raw retrieval → LEAPS: 1 constraint 0.79→0.86; 2: 0.64→0.82; 3: 0.47→0.77; ≥4: 0.32→0.70. — [LEAPS](https://arxiv.org/html/2601.05513)
  - Ablation: Expander only 0.61, Verifier only 0.56, full system 0.81. Relaxation and verification are complementary, and neither works alone. — [LEAPS](https://arxiv.org/html/2601.05513)
  - Online A/B (July 2025): CTR 9.4%→11.9% (+27.1%). "Sufficient Result Rate" (≥10 relevant items) 77.0%→91.4%. A fully compliant first page on multi-constraint queries: 41%→84%. — [LEAPS](https://arxiv.org/html/2601.05513)
- **DoorDash (2024–2025 engineering work; secondary summaries):** LLM query segmentation plus entity linking constrained to the knowledge-graph taxonomy. Dietary restrictions become MUST and flavours become SHOULD. Example: "small no-milk vanilla ice cream" gives Dairy-Free as MUST and vanilla as SHOULD. The rationale: a user accepts a vegan sandwich as a substitute but rejects a non-vegan one. Structured outputs reportedly cut hallucinations below 1%. — [Aktagon summary](https://signals.aktagon.com/articles/2025/12/how-doordash-leverages-llms-for-better-search-retrieval/); [ZenML summary](https://www.zenml.io/llmops-database/llms-for-enhanced-search-retrieval-and-query-understanding) (secondary; original DoorDash post not retrieved)
- **Hint-Augmented Re-ranking (Zhu, Vedula, Malmasi; Amazon; arXiv 2511.13994, Nov 2025):**
  - This paper does not use hard filters. Claude 3.5 Sonnet decomposes "superlative" queries offline into hints: brands, key features and reformulations. The hints are appended to the input of a small pointwise reranker. — [arXiv 2511.13994](https://arxiv.org/html/2511.13994v1)
  - Qwen2.5-3B pointwise: MAP 44.42→50.24, MRR 68.82→74.74, P@1 58.15→64.39 with hints. BM25 baseline MAP 24.79. LLM query expansion into multiple BM25 queries (QE-BM25): MAP 35.74. Small pointwise rerankers beat 72B and R1 listwise rerankers (DeepSeek-R1 listwise MAP 31.32). Latency cost of hints is +6.8%. Human eval: hints won 51 vs 27 (ties excluded). Caveat: Claude both generates the hints and judges. — [arXiv 2511.13994](https://arxiv.org/html/2511.13994v1)
- **Other:** Flan-T5-small fine-tuned to extract filter constraints (price, rating, review count) from conversational queries. — [arXiv 2601.16492](https://arxiv.org/pdf/2601.16492). LLM-refined query attribute extraction (WWW 2024). — [arXiv 2312.06684](https://arxiv.org/pdf/2312.06684). Not read in full.

### Inferences
- The consistent design across MACS, DoorDash and LEAPS: only a small, explicitly enumerated set of attribute types can be hard (exclusions, numeric thresholds the user states, categorical constraints whose violation makes an item useless). Everything else is a SHOULD or ranking signal. For BIDS-Eye, that means modality, datatype, diagnosis, an explicit "at least N" and "not X" can be hard. Wish and quality words ("simple", "standard", "suitable for ML", "preprocessed" when not tied to a derivatives column) belong in ranking or verification, never in a WHERE clause. This maps directly onto BIDS-Eye's largest failure class.
- The MACS rule (relax when fewer than 3 results, drop optional constraints one at a time, never drop protected ones, disclose what was dropped) is cheap to apply at about 1,000 documents. Every relaxation level can be run in the same request.
- The LEAPS idea of letting yield decide what to keep fits BIDS-Eye, because the whole catalogue fits in one round of SQL. Run each subset of the soft constraints and keep the most specific subset that still returns enough candidates that pass verification.

### Gaps
- No Amazon, eBay or Etsy paper with a published hard/soft classifier accuracy was found. The Instacart "Intent Engine" blog redirected to a page with no content. A secondary summary says rewrite coverage was above 95% at above 90% precision, with retrieve-top-K-categories followed by LLM rerank, but I could not verify this on the primary page ([Instacart blog](https://company.instacart.com/tech-innovation/building-the-intent-engine-how-instacart-is-revamping-query-understanding-with-llms)).
- No paper reports how accurately an LLM labels query terms as hard or soft against human labels.

## 2. Handling missing attribute values (unknown ≠ false)

### Takeaway
I found no 2023–2026 LLM search paper that evaluates three-valued filtering. The industry guidance is old and descriptive: hard facet filters silently drop records whose value is missing. The fix is to make "unknown" an explicit, filterable state, or to treat unknown as a soft (ranking) signal.

### Cited Findings
- Algolia does not support filtering on null or missing attributes. A record missing the attribute drops out of filtered results. Its guidance is to add an explicit tag or boolean, for example "unrated", so users can include unknowns. — [Algolia docs](https://www.algolia.com/doc/guides/managing-results/refine-results/filtering/how-to/filter-by-null-or-missing-attributes/); [Algolia support](https://support.algolia.com/hc/en-us/articles/11200057104785-Can-a-record-have-a-null-value)
- When a colour value is missing from product metadata, a shopper filtering on that colour never sees the product. The authors argue for explicit missing-value tagging and for extracting the value from text. — [arXiv 1608.04670](https://arxiv.org/pdf/1608.04670) (2016, outside the date window, cited for the mechanism only)
- Attribute extraction tends toward high precision and low recall on list or matrix-style fields, so a "missing" value often means not extracted rather than absent. — [IndustryBench-MIPU, arXiv 2606.14383](https://arxiv.org/pdf/2606.14383)
- MACS relaxes optional constraints when results run thin but does not discuss missing values. — [MACS](https://arxiv.org/html/2608.14068)

### Inferences
- In BIDS-Eye, age and sex are "unknown" for many datasets. The established pattern is three-valued: `confirmed match` > `unknown` > `confirmed mismatch`. Exclude only confirmed mismatches, and sort or tier unknowns below confirmed matches. In SQL this is `WHERE (col IS NULL OR col satisfies)` plus `ORDER BY (col IS NOT NULL AND satisfies) DESC`.
- Missing values should be split into "not recorded in metadata" and "extraction failed". At about 1,000 datasets, an LLM can fill unknowns offline from README or participants.tsv, as the extraction literature does. This shrinks the unknown tier.

### Gaps
- No quantitative study found of three-valued filtering vs strict filtering for recall and precision in LLM-driven search. This is a real literature gap, not a search miss I could close within budget.

## 3. Linking query terms to ontologies / controlled vocabularies with LLMs + retrieval

### Takeaway
The evidence consistently favours retrieve-then-select over generate-then-match. LLMs generating codes from memory are poor: GPT-4 reaches about 34–50% exact match on ICD/CPT. Grounding against a retrieved candidate list or catalogue adds 8–20 points. "Retrieve and rerank" is the dominant architecture: 43% of clinical entity-linking papers in a 2025 survey, against 32% for plain retrieval.

### Cited Findings
- **DoorDash agentic grounding (arXiv 2603.01486, Mar 2026):** maps queries to business categories using a staged catalogue-entity retrieval and an agentic web search for cold-start queries. It outputs an ordered set of intents, and a separate rule-based layer resolves ambiguity. Long-tail accuracy rises from about 77.7% for the ungrounded LLM to 90.7%: catalogue grounding +8.3 pp, web search +3.2 pp, dual-intent disambiguation +1.5 pp. Overall +10.9 pp over the ungrounded LLM and +4.6 pp over the legacy system. It serves over 95% of daily search impressions. — [arXiv 2603.01486](https://arxiv.org/abs/2603.01486)
- **DoorDash entity linking:** the LLM is prompted to choose from taxonomy candidates (dish types, dietary preferences) supplied by retrieval, so it only outputs valid labels. LLM segmentation beat PMI/n-gram segmentation. — [ZenML summary](https://www.zenml.io/llmops-database/llms-for-enhanced-search-retrieval-and-query-understanding) (secondary)
- **Survey of multilingual clinical entity linking (2025):** 43% of papers use retrieve-and-rerank and 32% use plain retrieval. GPT-3.5 reranking SapBERT candidates improves overall performance (Vassileva et al.). — [Springer survey](https://link.springer.com/chapter/10.1007/978-3-032-30153-6_3) (via search snippet)
- **BioELX (arXiv 2605.27380, 2026), cross-lingual biomedical linking:** the retriever goes from 50.3 (SapBERT-multi) to 53.3, and the full retrieve plus LLM-rerank system reaches 60.1. Not an English UMLS benchmark. — [BioELX](https://arxiv.org/html/2605.27380)
- **BioNNE-L 2025:** a SapBERT retriever with a cross-encoder reranker on dev and a multi-agent LLM reranker at test time. — [CEUR Vol-4038](https://ceur-ws.org/Vol-4038/paper_35.pdf)
- **SPIRES / OntoGPT (Caufield et al., Bioinformatics 2024):** zero-shot schema-driven extraction. Each extracted term is grounded by lexical grounders (OntoPortal, Gilda, OGER), not by asking the LLM for IDs. The abstract says this "greatly surpasses an LLM's native capability of grounding entities with unique identifiers". Secondary figures: 98/100/97 correct out of 100 for GO, EMAPA and MONDO terms; BC5CDR relation F1 0.438 vs 0.570 for the best BioCreative system. — [arXiv 2304.02711](https://arxiv.org/html/2304.02711v2); figures (secondary, unverified) via [emergentmind](https://www.emergentmind.com/topics/structured-prompt-interrogation-and-recursive-extraction-of-semantics-spires)
- **Generate-from-memory is weak for codes:** GPT-4 prompted to output codes reached 46% exact match on ICD-9, 34% on ICD-10 and 50% on CPT. Adding UMLS as a RAG source raised ICD-10-CM from 45% to 64%. Vendor blog summarising a study; primary not identified. — [IMO Health](https://www.imohealth.com/resources/can-llms-excel-in-medical-coding-yes-with-rich-semantics-and-clinical-ai/)
- **Severance Hospital, local terms to SNOMED CT with GPT-4:** the RAG variant reached a 96.2% valid-term rate but only 57.6% exact match. — [JoVE/Severance](https://visualize.jove.com/40380580)
- **GPT-4o metadata annotation of neuroimaging papers (NeuroBridge, Frontiers Neuroinformatics 2025):** zero-shot agreement with gold of 0.91–0.97, comparable to trained human annotators. — [PMC12405296](https://pmc.ncbi.nlm.nih.gov/articles/PMC12405296/)

### Inferences
- For BIDS-Eye's mapping of values to vocabularies (Cognitive Atlas tasks, diagnoses, BIDS datatypes), the evidence supports replacing or augmenting synonym lists with retrieve-then-select. Embed all vocabulary terms with SapBERT or a general embedder, retrieve the top-k for each extracted phrase, and let the LLM pick one, several, or none. The "none" option matters: when nothing matches, the phrase stays a soft free-text term instead of becoming a required exact phrase. This targets the "concept only free text carries is required as one exact phrase" failure.
- DoorDash's ordered multi-intent output plus a deterministic resolver suits ambiguous terms such as "memory" (a task family vs a diagnosis). Keep the alternatives and OR them, which also targets the "alternatives get ANDed" failure.
- The vocabularies here are small: Cognitive Atlas has roughly 800 tasks, plus a few hundred diagnoses and datatypes. The full candidate list for a facet can therefore often go straight into the prompt, avoiding retrieval errors altogether.

### Gaps
- No paper found on LLM linking to Cognitive Atlas or NeuroLex specifically.
- No clean head-to-head on English UMLS benchmarks (e.g. MedMentions) of an LLM reranker vs a trained cross-encoder within budget.

## 4. Dataset search specifically

### Takeaway
Dataset-search research is thin and mostly pre-LLM. DataFinder (ACL 2023) is the main benchmark for retrieving datasets from natural-language descriptions. I found no published LLM search system over OpenNeuro. Adjacent neuro work focuses on LLM metadata extraction (which works well), not on query understanding.

### Cited Findings
- **DataFinder (Viswanathan, Gao, Wu, Liu, Neubig; ACL 2023):** recommends datasets from a short description of a research idea. 17,495 auto-built training queries and 392 expert-annotated test queries, built from paper abstracts. A trained bi-encoder beat third-party dataset search engines. — [ACL 2023](https://aclanthology.org/2023.acl-long.573.pdf); [arXiv 2305.16636](https://arxiv.org/abs/2305.16636)
- A 2026 follow-up criticises DataFinder for ranking single datasets rather than composing a dataset set. — [FINALLY, arXiv 2609.08941](https://arxiv.org/pdf/2609.08941)
- **Google Dataset Search by the Numbers (2020, pre-window, for context):** almost 30M schema.org dataset descriptions, only 34% with licence info, high URL turnover. Medicine dominated queries during early COVID-19. — [arXiv 2006.06894](https://arxiv.org/abs/2006.06894); [Google blog](https://ai.googleblog.com/2020/08/an-analysis-of-online-datasets-using.html)
- **Croissant Baker (arXiv 2605.15079, 2026):** LLM-assisted metadata generation for discoverability, evaluated on 51 OpenNeuro BIDS datasets. — [arXiv 2605.15079](https://arxiv.org/pdf/2605.15079)
- **QUEST (Malaviya et al., ACL 2023):** 3,357 queries with implicit set operations ("shorebirds that are not sandpipers"). BM25 and dual encoders struggle, worst on negation and intersection. Answer sets are capped at 20. — [arXiv 2305.11694](https://arxiv.org/pdf/2305.11694)

### Inferences
- Requests to BIDS-Eye are "research-idea" style, like DataFinder queries, but also contain constraints, like QUEST: AND, OR and NOT across modality, diagnosis and task. QUEST suggests that embedding retrieval alone fails on intersections and negation. Explicit structure plus per-criterion verification is the fix (see section 5).

### Gaps
- No 2024–2026 query-log analysis of what attributes people put in dataset searches (modality, population, size, etc.).
- No published NeuroQuery-style or OpenNeuro natural-language dataset search evaluation found.

## 5. Criterion-by-criterion LLM verification of candidates (semantic operators, multi-condition reranking)

### Takeaway
LLM verification of each candidate is the component that turns relaxed, high-recall retrieval into precise results. In LEAPS, the verifier plus relaxation gives F1 0.81 against 0.61 for relaxation alone and 0.56 for the verifier alone. Semantic-operator systems (LOTUS, Palimpzest) industrialise "LLM filter over every row". Their optimisations (cascades) matter at millions of rows. At about 1,000 datasets, an exhaustive check with a strong model is affordable.

### Cited Findings
- **LEAPS verifier:** a binary relevance verifier over multi-source item metadata, about 95% agreement with annotators. In production it runs at about 150 QPS peak and about 290 ms P99 with INT8 and batching. Expander plus Verifier is needed together: 0.81 vs 0.61/0.56. Removing chain-of-thought rationales lowers F1 to 0.72; removing multi-source features lowers it to 0.71. — [LEAPS](https://arxiv.org/html/2601.05513)
- **LOTUS semantic operators (Patel et al.; arXiv 2407.11418 v3 Mar 2025; PVLDB vol. 18):** `sem_filter`, `sem_join`, `sem_topk` and others are defined against a "gold" algorithm (the LLM run on every row). The optimiser guarantees accuracy relative to gold and reports up to 1,000× speedups. Quality matches or exceeds prior LLM pipelines, by up to 170%. Filter cascades use a cheap proxy model and send uncertain rows to the oracle LLM. — [arXiv 2407.11418](https://arxiv.org/abs/2407.11418); [LOTUS cascades docs](https://lotus-ai.readthedocs.io/en/latest/_sources/approximation_cascades.rst.txt); [PVLDB](https://www.vldb.org/pvldb/vol18/p4171-patel.pdf)
- **Palimpzest (CIDR 2025):** a cost-based optimiser that trades runtime, dollars and quality. Its plans reached F1 near the GPT-4 baseline at much lower cost on legal discovery, real-estate search and medical schema matching. — [Palimpzest CIDR 2025](https://vldb.org/cidrdb/2025/palimpzest-optimizing-ai-powered-analytics-with-declarative-query-processing.html); [arXiv 2405.14696](https://arxiv.org/pdf/2405.14696)
- **SemBench:** benchmarks LOTUS, Palimpzest and ThalamusDB on semantic filter, join, map, rank and classify, measuring quality, time and LLM fees. An aggregator reports a LOTUS `sem_filter` F1 of about 0.82 on a movie scenario (unverified). — [SemBench GitHub](https://github.com/SemBench/SemBench/)
- **MACS:** SQL enforcement of hard constraints, with the LLM handling only quality and ranking, beats the LLM-only approach on constraint satisfaction (brand 1.000 vs 0.684). Verification of hard constraints belongs in SQL when a column exists. — [MACS](https://arxiv.org/html/2608.14068)
- **Hint-augmented pointwise reranking:** passing the decomposed query hints to a small pointwise reranker gave +5.8 MAP, and pointwise beat listwise LLM reranking. — [arXiv 2511.13994](https://arxiv.org/html/2511.13994v1)

### Inferences
- Rough cost estimate for BIDS-Eye (my own estimate, not from a source): 1,000 datasets × about 1.5k tokens of metadata and README summary ≈ 1.5M input tokens per query for a full scan. That is too much per query with a frontier model, but fine for (a) the 50–200 candidates left after relaxed SQL and embedding recall, or (b) a cheap model as the first cascade stage (LOTUS-style), escalating uncertain cases.
- Recommended split: hard constraints with a column go in SQL. Soft, wish and quality criteria ("simple task", "suitable for ML") go to the LLM verifier per candidate, returning one verdict per criterion: met, unmet or unknown. Rank by the number of criteria met, with unknown between met and unmet. This also gives a natural three-valued treatment for age and sex (section 2), and per-criterion explanations for the UI.
- Pointwise per-candidate checks are cheaper and, per the Amazon results, more accurate than listwise reranking of long lists.

### Gaps
- No paper found that reports a precision/recall gain specifically from decomposing a query into per-criterion checks versus one holistic relevance judgement. SemBench per-operator numbers were not verified.

## 6. Interactive clarification vs silent assumption

### Takeaway
Benchmarks from 2024–2026 show that LLMs mostly assume rather than ask. Detecting ambiguity and asking a good question are only weakly correlated. Production systems use simple rules, for example MACS asks only when the query has no hard constraint and fewer than 4 words, and allow at most one question.

### Cited Findings
- MACS asks one targeted follow-up only if the query has no hard constraint and fewer than 4 words. Otherwise it searches directly and infers hints, e.g. "for my son" maps to a school use case. — [MACS](https://arxiv.org/html/2608.14068)
- ClarifyMT-Bench (Dec 2025): 6,120 multi-turn dialogues. Its main metric is accuracy of the decision to ask or answer. — [arXiv 2512.21120](https://arxiv.org/html/2512.21120v1)
- Zhang et al. (ICLR 2025): state-of-the-art LLMs often do not ask clarifying questions on ambiguous requests and instead assume the user's intent. They train asking with double-turn preferences. — [arXiv 2410.13788](https://arxiv.org/html/2410.13788v2)
- DiscoBench (2026, deep-search agents): ambiguity detection and question quality are not strongly correlated. Some models rarely ask, others over-ask. — via [emergentmind](https://www.emergentmind.com/papers/2606.27669) (snippet only)
- DoorDash resolves ambiguity without asking: it returns ordered multiple intents, and a rule layer picks among them. — [arXiv 2603.01486](https://arxiv.org/abs/2603.01486)

### Inferences
- In BIDS-Eye the requests come from forum posts and papers, often non-interactive, so silent assumption is unavoidable. The better pattern is to keep alternatives (OR the readings), rank them, and show which interpretation and which relaxations were applied (MACS-style disclosure). An offer to refine can follow, rather than a blocking question.

### Gaps
- No ask-or-assume result specific to faceted or dataset search with numbers found. The benchmark numbers above (beyond dataset sizes) were not read in full.
