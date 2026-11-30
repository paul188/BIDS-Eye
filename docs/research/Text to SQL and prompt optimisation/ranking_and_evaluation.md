# Ranking, recall safety nets and evaluation for Bids-Eye: evidence beyond the earlier report (2024 to November 2026)

Scope note: these notes deliberately skip what "Search advances and Bids Eye gaps.md" already covers (LIMIT, tuned fusion vs RRF, ts_rank vs BM25 / pg_textsearch, Qwen3/Ettin rerankers, "Don't Overthink", sub-query reranking 2606.08577, LLM query expansion on BM25, LLM-judge bias, incremental pooling, Doc2Query++, contextual retrieval, the 2611.11480 calibrated cut-off, TrialGPT 2.0, DeepGEOSearch). Newest sources first within each list. Items marked "(snippet only)" were seen in search results or abstracts, not read in full.

Research budget: about 20 searches/fetches. Two PDFs (2509.24086 as PDF, AF-Retriever 2505.09246) would not decode; the HTML version of 2509.24086 was read instead; AF-Retriever numbers are missing.

## 1. Recall safety nets when structured filters fail: filter + semantic union legs, soft filtering, merging without losing precision

### Takeaway
The published evidence on "LLM-written filters plus a semantic leg" is thin and mostly comes from filter-then-rank designs (hard filter first, embeddings rank inside it), not union designs. Where measured, the semantic part mostly improves top-rank precision. The filter itself is rarely the error source when the attribute vocabulary is closed. For a "filter missed, fall back" union there are only industry patterns (query relaxation, vector fallback, category guardrails), no controlled study. Bids-Eye would have to measure the union leg on its own gold set.

### Cited Findings
- **CascadeFilter (5 Nov 2026, HKUST et al.)** builds its cheap stage from evidence that BM25, dense retrieval and a reranker (Qwen3-Embedding-4B, Qwen3-Reranker-0.6B) extract from each record. Removing that evidence-extraction stage (Stage 1) raises cost 1.88×, and removing "neighbour support" (similar records' labels) raises it about 2.27×. So the lexical and dense signals are used as evidence for a per-record decision, not as a hard cut. — [arXiv 2611.08367](https://arxiv.org/html/2611.08367)
- **HyST (Aug 2025, EARL workshop)**: GPT-4o extracts structured constraints (brand, category) as metadata filters, and text-embedding-3-small ranks the rest of the query inside the filtered set. On 76 STaRK-Amazon queries over 3,335 products: P@1 0.921, P@5 0.835, P@10 0.802, R@20 0.806, MRR 0.927. The best non-filtered semantic baseline (linearised table + embeddings) scores P@5 0.695, P@10 0.597, R@20 0.802; BM25+embeddings scores R@20 0.804 and BM25 alone 0.696. **So filtering added +14 points P@5 but almost nothing to R@20.** Filter extraction was rarely wrong (one hallucinated attribute); most errors came from the semantic stage. There is no filter-only ablation and no analysis of missing or wrong filters. — [HyST, arXiv 2508.18048](https://arxiv.org/html/2508.18048v1)
- HyST ablation: dropping the LLM "query refinement" step (which strips filter terms from the semantic query) raised P@5 from 0.835 to 0.859 and P@10 from 0.802 to 0.817, while R@20 fell from 0.806 to 0.805. The authors say refinement throws away useful cues when the text already contains the structured terms. **Implication: keep the filtered terms in the text/semantic query too.** — [HyST](https://arxiv.org/html/2508.18048v1)
- On STaRK (textual plus relational knowledge bases; product, paper and precision-medicine search, NeurIPS 2024), GPT-4 reranking reaches only about 18% Hit@1 on STaRK-Prime and Recall@20 stays below 60% on all three datasets (34% on Prime). BM25 beat dense retrievers on STaRK-Amazon (snippet only, via a review page). Hybrid structural+textual systems such as AF-Retriever (2025) and GRASP (2026) claim state of the art, but their numbers were not verified. — [STaRK review](https://liner.com/review/stark-benchmarking-llm-retrieval-on-textual-and-relational-knowledge-bases); [AF-Retriever arXiv 2505.09246](https://arxiv.org/pdf/2505.09246v2); [GRASP arXiv 2605.30237](https://www.alphaxiv.org/abs/2605.30237.md)
- **FusedANN (Sep 2025 preprint)** turns hard attribute filters into weighted penalties in a joint attribute-vector space. Under high selectivity it reduces to exact filtering, and when exact matches are too few it "gracefully relaxes to semantically nearest attributes". This is the formal version of "soft filtering". It is a vector-index method, not needed at 1,000 documents, and no effect sizes were read (snippet only). — [FusedANN arXiv 2509.19767](https://arxiv.org/pdf/2509.19767)
- Industry patterns (vendor/blog, not controlled studies):
  - OpenSearch proposes "vector query relaxing": first relax the lexical query (drop filters such as brand or price), then use vector search as a semantic fallback, while "a small percentage of searches still yield zero results". — [OpenSearch blog](https://opensearch.org/blog/no-more-zero-results-with-vector-query-relaxing-in-opensearch/)
  - Bloomreach claims "40–50% fewer" zero-result queries from relaxation (vendor claim). — [Bloomreach query relaxation](https://documentation.bloomreach.com/discovery/docs/query-relaxation)
  - OpenSource Connections recommends using the LLM-identified product class as a **guardrail filter on vector-retrieved results**, to protect precision. — [OSC 2024](https://opensourceconnections.com/blog/2024/02/20/what-do-you-actually-mean-query-understanding-with-llms/)
  - Haystack (2019, outside the window but the canonical statement) warns that dropping a term changes query intent. — [Haystack](https://archive.haystackconf.com/2019/query-relaxation/)
- A production hybrid-search write-up found that **"the hybrid improvement on recall was the BM25 component pulling in exact-term matches the dense model had ranked too low"**; reranking did not improve recall (practitioner, snippet only). — [Towards Data Science](https://towardsdatascience.com/hybrid-search-and-re-ranking-in-production-rag/)

### Inferences
- No source measured the exact Bids-Eye design (a union of an SQL-filtered set and a semantic set). The closest evidence (HyST, OSC guardrail, OpenSearch) supports this merge rule:
  - **hard filters stay hard for exact attributes** (modality, counts, ages);
  - **topical predicates get a semantic OR-alternative**;
  - semantic-only hits are kept **inside the hard-attribute constraints** (the guardrail) and placed in a lower tier, like Bids-Eye's existing "uncertain" tier, so they cannot displace filter-matched results at the top. This protects precision@k while recovering recall.
- HyST's R@20 being flat across hybrid and semantic variants (0.80 to 0.81) suggests the semantic leg's main contribution is ordering. Recall gains depend on whether the filter was the failure point. In Bids-Eye the filter is the failure point (zero-recall questions), so the gain there should be larger than in HyST. This needs measurement.
- Because CascadeFilter's ablation shows lexical and dense evidence is worth about 1.9× in cost as an aid to a per-document LLM decision, at ~1,000 documents the "safety net" can also be an LLM verifier over the union, rather than a second ranking signal (see section 2).

### Gaps
- No paper found that measures recall or precision of "text-to-SQL result ∪ vector top-k" against either leg alone, or that studies how to tier or merge them.
- AF-Retriever's union/fusion details and ablations could not be read (the PDF did not decode).
- No evidence on how often LLM-written filters are wrong for open vocabularies (diagnoses, tasks), which is Bids-Eye's actual failure mode. HyST's "rarely wrong" result holds for brand/category on Amazon only.

## 2. Exhaustive LLM scoring of a small corpus, set selection and cut-offs

### Takeaway
For a corpus of ~1,000 documents, running a cheap LLM over every document per query is technically and financially plausible. The 2025–2026 database literature on "semantic filters" (LOTUS, Palimpzest/Abacus, Task Cascades, CascadeFilter, CSV) treats it as the reference ("oracle") plan and works on cutting its cost by 36% to 355× while holding about 90% oracle-relative accuracy. In IR, scoring *more* documents with cross-encoder rerankers often hurts, while LLM listwise reranking kept improving up to 1,000 documents. Set selection (choosing a variable-size relevant set) beat top-k reranking on precision with fewer items.

### Cited Findings
- **CascadeFilter (Nov 2026)**: three-stage cascade (small LM on extracted evidence → small LM on full document → frontier oracle) for a per-record yes/no semantic predicate.
  - Models: Qwen3-4B-Instruct (nominal $0.2/M tokens) as the cheap model; GPT-5.5 ($5 in / $30 out per M) as the oracle.
  - Scale: 13 settings, 9.4K to 362K records, about 1.9M predicate–record instances.
  - Average accuracy / macro-F1:

    | Method | Accuracy | Macro-F1 |
    |---|---|---|
    | CascadeFilter | 0.938 | 0.887 |
    | Task Cascades | 0.900 | 0.830 |
    | BARGAIN | 0.894 | 0.817 |
    | LOTUS | 0.816 | 0.739 |
    | Small model alone | 0.716 | 0.630 |

  - Mean nominal cost $2.97×10⁻⁴ per predicate–record; 14.6% of records routed to the oracle (range 2.5–31.2%).
  - Guarantee: oracle-relative accuracy τ=0.9 at δ=0.05, **relative to the oracle, not to ground truth**. No latency figures. The authors flag that their cost accounting is unaudited and that one violation count is inconsistent. — [arXiv 2611.08367](https://arxiv.org/html/2611.08367)
- **Small model alone is weak**: in the same paper, running only the 4B model on every record gives 0.716 accuracy against 0.938 for the cascade. **Exhaustive scoring with a very small model is not a safe substitute for a strong judge.** — [arXiv 2611.08367](https://arxiv.org/html/2611.08367)
- **Task Cascades (Shankar, Zeighami, Parameswaran; Jan 2026, SIGMOD 2026)**: an LLM agent generates simplified or decomposed sub-tasks and selects document portions; the cascade is assembled from them. At a 90% target accuracy it cuts cost on average **36% vs plain model cascades** over eight real tasks, with an optional statistical guarantee. — [arXiv 2601.05536](https://arxiv.org/abs/2601.05536)
- **CSV, "Beyond Linear LLM Invocation" (Mar 2026)**: embed rows, cluster them, LLM-label a sample per cluster, and infer the rest by (similarity-weighted) voting. Reports **1.28× to 355× fewer LLM calls** than prior methods at "comparable" accuracy/F1, with claimed error guarantees. Datasets and models are not named in the abstract. — [arXiv 2603.04799](https://arxiv.org/abs/2603.04799)
- **LOTUS** sem_filter uses a proxy model plus oracle with sampled threshold tuning (SUPG-style), with precision/recall guarantees relative to the oracle (snippet only). Abacus (Palimpzest's optimizer, May 2025) adds explicit cost/latency constraints that LOTUS does not optimise. Streaming Model Cascades (Apr 2026) reports beating LOTUS's SUPG cascade at cost-sensitive operating points (snippet only). — [LOTUS arXiv 2407.11418](https://arxiv.org/html/2407.11418); [Abacus arXiv 2505.14661](https://arxiv.org/html/2505.14661v1); [Streaming cascades arXiv 2604.00660](https://arxiv.org/html/2604.00660v1); [SemBench arXiv 2511.01716](https://arxiv.org/pdf/2511.01716)
- **"Drowning in Documents" (Jacob, Lindgren, Zaharia, Carbin, Khattab, Drozdov; ReNeuIR @ SIGIR 2025)**:
  - Cross-encoder rerankers (bge-reranker-v2-m3, jina-v2, Cohere v3, voyage-rerank-1) improve Recall@10 at some K in 85–89% of experiments.
  - At the largest K, Recall@10 is *below the retriever alone* in 53% (academic) and 44% (enterprise) of experiments. The largest K was best in only 3.3% and 14.8% of cases.
  - Failure mode: "phantom hits", irrelevant documents scored high with no lexical or semantic overlap.
  - By contrast, **gpt-4o-mini listwise reranking (window 20, stride 10) kept improving Recall@10 as K grew to 50, 100, 500 and 1,000 documents**. About 5% of windows failed to parse at K=100, mostly when nothing was relevant. The authors call it high-latency, a proof of existence, not a deployment recipe.
  - **Directly relevant to "score all ~1,000 Bids-Eye datasets": LLM scoring scaled where cross-encoders broke.** — [arXiv 2411.11767](https://arxiv.org/html/2411.11767v2)
- **SetR (Lee et al., ACL 2025)**: chain-of-thought lists the query's information requirements, then a distilled model selects a variable-size *set* of passages (the prompt says the number is "unlimited").
  - Over bge top-20 it selected **2.6–3.4 passages on average vs a fixed 5**.
  - MultiHopRAG Prec@5 0.219–0.227 vs 0.180 for RankGPT (GPT-4o listwise) and 0.162–0.168 for pointwise rerankers. Recall@5 0.355–0.367 vs 0.360 RankGPT.
  - MRR@10 is *lower* (0.553–0.574 vs 0.636 RankGPT): **set selection buys precision and coverage, not top-1 ordering.**
  - Hit@k rose from 48.9% to 69.9%; information coverage from 19.3% to 36.5%.
  - There is no explicit stopping rule: the set size is learned from teacher labels, and adaptive size is listed as future work. — [arXiv 2507.06838](https://arxiv.org/html/2507.06838v2)
- Cost comparison (snippet only, one benchmark): reranking a top-100 shortlist cost $10–30 per benchmark vs $154 to read the full corpus in context. — [The Embedder's Dilemma, arXiv 2608.12875](https://arxiv.org/pdf/2608.12875)

### Inferences
- Bids-Eye arithmetic (my estimate, not from a source):
  - Input per query: 1,000 datasets × (~350 tokens of README/profile excerpt + ~150 tokens of query and rubric) ≈ 0.5M input tokens.
  - At CascadeFilter's nominal small-model price ($0.2/M) that is ≈ $0.10 per query; Gemini flash-lite-class prices are of the same order (no price verified here).
  - Latency is set by parallelism: 1,000 calls (or ~50 batched calls of 20 docs) run in parallel can finish within a few seconds, but rate limits and parse failures are the real risk (5% window parse failures in Drowning in Documents).
  - Exhaustive scoring is therefore affordable for evaluation (full-corpus judging of the 70 gold queries ≈ 70 × 0.5M = 35M tokens) and borderline for live traffic.
- The cascade literature suggests a cheaper live design: use the SQL filters, full-text match and (later) embeddings as a *proxy* that decides confidently for most datasets, and send only the ambiguous band (e.g. the "uncertain" tier plus near-misses) to the LLM. At ~1,000 documents, the per-query sample-and-calibrate machinery of LOTUS/CascadeFilter is overkill; thresholds can be fixed offline on the 70 gold queries.
- Do not use a tiny model as the exhaustive scorer without checking it on the gold set: 4B-alone accuracy was 0.72 against 0.94 for the cascade.
- For "return all relevant, not top-k", SetR plus the earlier report's calibrated expected-F1 cut-off (2611.11480) point the same way: a per-query, variable-size set judged against the query's requirements beats a fixed k on precision. Expect lower MRR/nDCG, which is why the evaluation metric should be set-based (section 5).

### Gaps
- No study found that compares "LLM scores every document" against "retrieve then rerank" on recall *at the 1,000-document scale with a cheap model and real latency*. Drowning in Documents is the closest (K up to 1,000, gpt-4o-mini) but reports no latency.
- CSV's datasets and models are unknown (abstract only).
- No source verified current per-token prices of Gemini flash-lite or Haiku-class models; the arithmetic above uses CascadeFilter's nominal price.

## 3. Listwise vs pointwise vs setwise LLM reranking (2025–2026) and criterion-wise (rubric) scoring

### Takeaway
The 2025 consensus is: listwise is most effective, pointwise is cheapest and most robust to order, and setwise sits between them with the best efficiency/effectiveness trade-off for zero-shot models. Criterion-wise (rubric-decomposed) scoring improves agreement with human *system* rankings, not per-label accuracy. It is lenient, and it costs about 5× the calls of a single prompt.

### Cited Findings
- **Broad empirical study ("How Good are LLM-based Rerankers?", Aug 2025, EMNLP Findings)**: 22 methods, 40 variants. Listwise (e.g. RankZephyr-7B) leads effectiveness, pointwise (MonoT5-3B) generalises well and efficiently, setwise is the balanced option, and listwise is more sensitive to input order (snippet only; the earlier report already cites this paper's 11–14 point loss on novel queries). — [arXiv 2508.16757](https://arxiv.org/pdf/2508.16757)
- **Setwise Insertion (SIGIR 2025 reproducibility)**: uses the initial ranking as a prior. **31% less query time and 23% fewer model inferences** than the original setwise method, with a slight effectiveness gain (snippet only). — [arXiv 2504.10509](https://arxiv.org/html/2504.10509v1)
- **Reference-document zero-shot ranking (Jun 2025)**: in its comparison, Setwise-Heapsort used far fewer tokens and less latency than listwise and scored higher NDCG@10 with Flan-T5 and Llama; pointwise was cheapest and least accurate (snippet only). — [arXiv 2506.11452](https://arxiv.org/pdf/2506.11452)
- **Pointwise with post-aggregated global context (Jun 2025)**: claims efficiency close to setwise and effectiveness above setwise-heapsort, by giving the pointwise scorer corpus-level context (snippet only). — [arXiv 2506.10859](https://arxiv.org/html/2506.10859v1)
- **Rank-K (May 2025)**: reasoning listwise reranker, +23% over RankZephyr on BM25 candidates and better than the pointwise reasoning reranker Rank1 at similar size (snippet only). It does not contradict the earlier report's finding that reasoning hurts *pointwise* graded scores; the setting is listwise. — [arXiv 2505.14432](https://arxiv.org/pdf/2505.14432)
- **SetR (ACL 2025)** compared on the same candidates: listwise GPT-4o (RankGPT) had the best MRR@10 (0.636). Open listwise models (RankZephyr 0.533, FirstMistral) were *worse* than pointwise RankLlama (0.631) and bge-reranker-large (0.602). **Open listwise rerankers are not reliably better than pointwise ones.** — [arXiv 2507.06838](https://arxiv.org/html/2507.06838v2)
- **Criteria-Based LLM Relevance Judgments (Farzi & Dietz, Jul 2025, ICTIR 2025 per the ACM DOI)**:
  - Method: four criteria (Exactness, Coverage, Topicality, Contextual Fit), each graded 0–3, then aggregated by prompt or by summed thresholds.
  - With LLaMA-3-8B: Spearman 0.994 / Kendall 0.952 against human system rankings, vs 0.987 / 0.915 for the direct-prompt baseline (Thomas et al.); first on Spearman in the LLMJudge challenge.
  - **Per-label agreement stays poor**: 39% exact match with humans, 38% off by one; kappa about 0.3 for label 0 vs rest. Of 1,009 labels off by two or more levels, **92.2% were too lenient**.
  - Using all four criteria was most reliable (behind in only 2 of 12 experiments). "Topicality is essential but not by itself sufficient."
  - Cost: **5.4× slower** than UMBRELA with the 8B model. — [arXiv 2507.09488](https://arxiv.org/html/2507.09488); [ACM DL](https://dl.acm.org/doi/abs/10.1145/3731120.3744591)
- **Learning to rank with multi-criteria LLM-judge annotations (Farzi et al., 2026)**: uses the criterion grades as *features* of a learned reranker rather than as one label, and reports that they make effective ranking features (snippet only, no numbers read). — [UNH PDF](https://www.cs.unh.edu/~dietz/papers/farzi2026learning.pdf)
- **Multi-criteria reranking for RAG ("Relevance Isn't All You Need", LeVine & Varjavand, ICLR 2025 workshop / Mar 2025)**: adds secondary criteria with fixed 0.5 weights to a GPT-4o reranker prompt. The one-turn variant adds criteria "without significant extra inference time"; the two-turn variant gives the best answer quality at extra cost. Results are shown only in a figure, with no numeric effect sizes in the text. Small setup: 423 papers, 107 QA pairs, 10 runs per technique. — [arXiv 2504.07104](https://arxiv.org/html/2504.07104v1)
- "Re-Rankers as Relevance Judges" (Jan 2026) and an App Store LLM-judgment study (Feb 2026) exist (snippet only, not read). — [arXiv 2601.04455](https://arxiv.org/pdf/2601.04455); [arXiv 2602.23234](https://arxiv.org/pdf/2602.23234)

### Inferences
- For Bids-Eye's re-ranker over at most a few hundred candidates, the evidence favours **pointwise per-requirement verdicts** (already recommended as direction 6 in the earlier report). They are order-insensitive, parallelisable, reusable across k, and the per-criterion form gives explanations. Listwise is only clearly better with frontier models, and it must be redone for every candidate window.
- The Farzi & Dietz numbers show that rubric decomposition raises *system-level* agreement but leaves labels lenient (92% of large errors too lenient). As a reranker, a rubric scorer will over-include. Pair it with a calibrated threshold (2611.11480) or a "requirements met = all" rule for the top tier.
- Rubric scoring with four criteria cost 5.4× a single prompt with an 8B model. Bids-Eye's requirements come from the parsed query (typically 2–4), so one prompt returning all criterion verdicts as JSON avoids the multiplier. This is untested in the sources: the paper graded criteria in separate prompts.

### Gaps
- No 2025–2026 head-to-head of listwise vs pointwise vs setwise *with current cheap API models* (Gemini flash-lite, Haiku-class, GPT-5-mini) was found; most comparisons use Flan-T5, Llama or Zephyr.
- No numbers for multi-criteria reranking gains over single-relevance reranking (LeVine only shows a figure).

## 4. Document enrichment: LLM-generated structured metadata, summaries and questions; long-tail recall

### Takeaway
Newer enrichment results (beyond Doc2Query++ and contextual retrieval in the earlier report) are modest and mostly self-reported. Recent figures are about +2 to +3 points Recall@5 from LLM-written context summaries, and "consistently better than content-only" claims for LLM metadata, evaluated against silver labels. No source measured long-tail or rare-concept recall specifically.

### Cited Findings
- **Text-and-table financial retrieval benchmark (Apr 2026)**: prepending an LLM-written context summary (key entities, period, metrics) at index time gave about **+2.8 points Recall@5 for dense and +2.2 points for hybrid** retrieval (snippet only). — [arXiv 2604.01733](https://arxiv.org/html/2604.01733v1)
- **LLM-generated metadata for enterprise RAG (Mishra et al., Dec 2025 / Mar 2026, IEEE CAI 2026)**: metadata-enriched variants "consistently outperform content-only baselines"; the best configurations reach 82.5% precision and NDCG 0.813, with P95 retrieval under 30 ms.
  - **Caveat: the ground truth is "silver-standard" generated by cross-encoder reranking.** Baseline values and per-enrichment-type gains are not in the abstract. Bonferroni-corrected paired t-tests were used. — [arXiv 2512.05411](https://arxiv.org/abs/2512.05411)
- **On the Merits of LLM-Based Corpus Enrichment (Zur et al., Jun 2025)**: argues for generating or modifying documents to make the corpus more retrievable; proof of concept only (snippet only). — [arXiv 2506.06015](https://arxiv.org/html/2506.06015v1)
- **Metadata Enrichment of long documents (ETDs, ASIS&T 2025)**: LLM keyword extraction and summaries for theses, quality checked by manual review of a 10% sample; no retrieval effect size (snippet only). — [arXiv 2506.20918](https://arxiv.org/pdf/2506.20918)
- **SemEval-2025 Task 5 (LLMs4Subjects)**: LLM subject tagging against a library's controlled vocabulary. It is the closest shared task to "assign closed-vocabulary codes from free text" (snippet only, no numbers read). — [arXiv 2504.07199](https://arxiv.org/pdf/2504.07199)
- Enrichment used *inside* the decision rather than in the index: CascadeFilter's evidence-extraction stage (BM25 + dense + reranker selects compact evidence for the small model) halves cost (1.88× more without it). Compact, query-relevant evidence works better for cheap models than whole documents. — [arXiv 2611.08367](https://arxiv.org/html/2611.08367)

### Inferences
- Combined with the earlier report (Doc2Query++: separate index fused > appended text; contextual retrieval: 5.7% → 3.7% failures), the expected effect of enrichment on Bids-Eye is single-digit recall points on average. It could be larger on vocabulary-gap concepts, because the README profile maps free text to codes that the SQL filter can hit. That is a structured gain, not a ranking gain, and no paper measures it.
- To test long-tail recall, tag the 70 gold queries by whether their key concept appears literally in the README. Report recall separately for the "concept only paraphrased" subset, because that is where enrichment and dense legs should help and where averages hide the effect.
- Silver-label evaluations (cross-encoder-made ground truth) favour enrichment that resembles the labeller. Do not rely on them, and do not let the enrichment LLM also be the gold judge (section 5).

### Gaps
- No 2024–2026 study found that isolates long-tail or rare-concept recall gains from doc2query or LLM summaries.
- No per-enrichment-type (summary vs keywords vs generated questions vs entities) ablation with numbers was read.

## 5. Evaluating nondeterministic LLM pipelines on ~70 queries

### Takeaway
Treat queries as the unit of analysis. Average the repeated runs *per query* first, then run a paired test (randomization/permutation or paired t-test, or a paired bootstrap CI) across the 70 queries. Two to three repeats remove most rank-order flips but barely shrink standard errors, because between-query variance dominates. With 70 queries only fairly large differences (several recall points) are resolvable. Report set metrics (recall, precision, F1) as the primary metrics for an "all relevant" retrieval task, with a rank metric secondary.

### Cited Findings
- **"Do Repetitions Matter?" (Alvarado Gonzalez et al., Sep 2025)**: 8 LLMs, 105 items, 3 runs.
  - 10 of 12 slices (83%) had at least one pairwise rank inversion between a single run and the three-run aggregate; **two runs remove about 83% of the inversions**.
  - Mean standard error fell only from 0.0288 (1 run) to 0.0285 (2) to 0.0273 (3), about 5%.
  - Pairwise significance never flipped (large effects). Run-to-run ICC 0.48–0.86, mean 0.68.
  - Recommendation: **at least two repetitions under stochastic decoding**, a third optional. — [arXiv 2509.24086](https://arxiv.org/html/2509.24086)
- Repeats of the same items are not independent samples. "If the reruns are effectively identical, adding more reruns clearly does not increase the statistical significance". Aggregate at item level (snippet only, from the "When LLMs get significantly worse" paper). — [arXiv 2602.10144](https://arxiv.org/pdf/2602.10144)
- Temperature 0 does not guarantee determinism: gpt-4o-mini produced distinct outputs in about 24% of exact repeats at temperature 0.0 (snippet only). — [arXiv 2601.19934](https://arxiv.org/html/2601.19934v1)
- **Resolution Diagnostics for Paired LLM Evaluation (Kotawala, May 2026, ICML 2026 workshop)**:
  - Computes the required N* for a paired test at α=0.05, power 0.8, and reports q = N/N*.
  - 11 of 40 Open-LLM-Leaderboard pairs and 4 of 9 adjacent MMLU-Pro pairs are unresolved; 6 of 9 once subject clustering is modelled.
  - **The common unpaired shortcut (Cohen's h × (1−ρ)) misestimates N* by about 2× for close comparisons.** Three of five standard calculators (G*Power, R pwr, Cohen tables) inherit this error when used that way.
  - Recommendation: model the paired design and clustering. — [arXiv 2605.30315](https://arxiv.org/abs/2605.30315)
- Classic IR significance-testing guidance (pre-2024, still the reference):
  - Randomization, bootstrap and paired t-test agree closely on TREC data, and Wilcoxon and sign tests have poor power (Smucker, Allan, Carterette, CIKM 2007).
  - **As topics decrease, the tests disagree more, and the bootstrap is biased towards smaller p-values; the randomization test is recommended and the t-test is acceptable even with few topics** (SIGIR 2009). — [Smucker et al. CIKM 2007](https://dl.acm.org/doi/10.1145/1321440.1321528); [SIGIR 2009](https://dl.acm.org/doi/10.1145/1571941.1572050)
- A Turing Institute note on benchmark uncertainty: repeats plus prediction intervals; larger benchmarks reach narrow intervals after fewer repeats than small ones (snippet only). — [Turing Institute](https://www.turing.ac.uk/sites/default/files/2025-11/towards_reproducible_llm_evaluation.pdf)
- Practitioner guidance: 3–10 rollouts per prompt, report mean and variance (vendor blog). — [FutureAGI](https://futureagi.com/blog/non-deterministic-llm-prompts-2025/); [arXiv 2506.13023](https://arxiv.org/pdf/2506.13023)
- Judge-in-the-loop guidance:
  - LeVine & Varjavand deliberately graded with GPT-4 while the pipeline used GPT-4o, "to avoid one model grading its own outputs". — [arXiv 2504.07104](https://arxiv.org/html/2504.07104v1)
  - The enterprise-metadata paper's silver labels come from a cross-encoder, which also sits close to the system under test. — [arXiv 2512.05411](https://arxiv.org/abs/2512.05411)
  - Criterion-based judges are uniformly lenient, so system *rankings* hold while absolute values shift. — [arXiv 2507.09488](https://arxiv.org/html/2507.09488)
- Set retrieval metrics: SetR reports Prec@5/Recall@5 and coverage alongside MRR/nDCG, and shows that set selection raises precision while lowering MRR (0.57 vs 0.64). **The metric choice decides which system "wins".** — [arXiv 2507.06838](https://arxiv.org/html/2507.06838v2)

### Inferences
- Concrete protocol for the 70-query gold set (derived from the sources above, not prescribed by any one of them):
  1. Run each configuration R = 3 times. Per query, compute mean recall, precision and F1 over the runs, plus the per-query run-to-run SD, which measures translation instability and is worth tracking as its own metric.
  2. Compare configurations with a **paired randomization (sign-flip) test on the 70 per-query mean differences**, and report a **95% paired bootstrap CI** of the mean difference (bootstrap over queries, not over runs). With few topics, prefer the randomization p-value because the bootstrap's p-values are biased low.
  3. Do not pool the 210 query-runs as independent samples.
  4. Rough resolution, my arithmetic: if per-query recall differences have SD ≈ 0.20 (plausible for 0/1-heavy per-query recall), the standard error of the mean difference over 70 queries is ≈ 0.024, so only differences of about ±5 recall points reach p < 0.05. Smaller changes need more queries, or must be reported as "not resolved". Compute the actual SD from existing runs (e.g. the 2026-11-15 repeat files) before trusting this.
  5. Optionally freeze the query translation (cache the parse) for component tests, so that retrieval or ranking changes are measured without translation noise. Separately, measure end-to-end with live translation.
- Metric choice: Bids-Eye returns a set split into tiers and users want "all matching datasets", so **set recall, precision and F1 per query (macro-averaged) should be primary**. Add recall@20 and nDCG@20 only for ordering changes. A change like SetR-style selection or a cut-off will move F1 and nDCG in opposite directions.
- Judge-in-the-loop: if an LLM reranker or exhaustive LLM scorer is turned on, it must not share a model family or prompt with the gold-list judge. Otherwise the earlier report's Clarke & Dietz inflation (0.95 vs 0.68–0.72) applies. Gold lists judged before the reranker existed are safer than re-judging new hits with the same model. New hits should be judged by a different model family and spot-checked by a human.

### Gaps
- No IR-specific 2024–2026 paper was found that prescribes repeat counts for LLM-in-the-loop retrieval pipelines (as opposed to LLM QA benchmarks).
- No published guidance on minimum detectable effect for set recall/precision with about 70 topics; the ±5-point figure above is my estimate and must be recomputed from Bids-Eye's own per-query variance.
- Not searched within budget: TREC 2024–2025 RAG, Product Search and BioGen track overviews. Their findings on nugget-based evaluation and track-level variance were not collected.
