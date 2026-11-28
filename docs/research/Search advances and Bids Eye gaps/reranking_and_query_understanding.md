# Re-ranking, LLM query understanding and agentic search: state of the art 2025 to November 2026

Notes compiled 2026-11-13. Conventions used throughout:

- "Vendor" means the number was published by the company that sells the model.
- "[unverified]" means I could not confirm the figure at a primary source (only a search snippet, an aggregator, or a secondary write-up).
- "[conflict]" means two sources disagree; both are given.
- Scores are nDCG@10 on a 0 to 100 scale unless stated otherwise. Scores from different tables are NOT comparable with each other, because first-stage retriever, candidate depth and dataset subset differ.

## 1. Re-rankers: which cross-encoder and LLM re-rankers lead now

### Takeaway
The open-weight field is now dominated by decoder-LLM-based rerankers of 0.6B to 8B parameters (Qwen3-Reranker, jina-reranker-v3/v3.5, mxbai-rerank-v2, zerank, Contextual AI v2) that score 61 to 63 nDCG@10 on BEIR, about 5 to 6 points above the 2024 baseline bge-reranker-v2-m3 (about 56.5); the strongest small models with a clean commercial licence are Qwen3-Reranker (Apache 2.0) and the distilled Ettin cross-encoders (Apache 2.0, 17M to 1B, CPU-capable). Among APIs, zerank-2, Cohere Rerank 4 Pro and Voyage rerank-2.5 are close to each other; no independent benchmark puts all of them on BEIR in one table, and vendor claims conflict.

### Cited Findings

**Open-weight models (specs and licences)**

- Qwen3-Reranker (Alibaba, paper submitted 2025-06-05): sizes 0.6B, 4B, 8B; Apache 2.0; 32K context; instruction-aware (authors say a task instruction typically changes results by 1 to 5%). Authors' own table, reranking top-100 from Qwen3-Embedding-0.6B: MTEB-R 65.80 / 69.76 / 69.02 (0.6B / 4B / 8B); MMTEB-R 66.36 / 72.74 / 72.94; MLDR 67.28 / 69.97 / 70.19; MTEB-Code 73.42 / 81.20 / 81.22; FollowIR 5.41 / 14.84 / 8.05. Baselines in the same table: BGE-reranker-v2-m3 (0.6B) MTEB-R 57.03, MMTEB-R 58.36, FollowIR -0.01; Jina-multilingual-reranker-v2-base (0.3B) MTEB-R 58.22, FollowIR -0.68; gte-multilingual-reranker-base (0.3B) MTEB-R 59.51, FollowIR -1.64 — [Qwen3-Reranker-8B model card](https://huggingface.co/Qwen/Qwen3-Reranker-8B); [Qwen3 Embedding paper, arXiv 2506.05176](https://arxiv.org/abs/2506.05176)
- Note that the 4B model equals or beats the 8B model on English MTEB-R (69.76 vs 69.02) and on FollowIR (14.84 vs 8.05) in the authors' own table — [Qwen3-Reranker-8B model card](https://huggingface.co/Qwen/Qwen3-Reranker-8B)
- jina-reranker-v3 (Jina AI, paper 2025-09-29, "Last but Not Late Interaction"): 0.6B, listwise (all candidates in one context window; scores from last-token embeddings), 131K context, up to 64 documents per call, CC BY-NC 4.0. Vendor table: BEIR 61.94, MIRACL 66.83, MKQA 67.92, CoIR 70.64. Same table: jina-reranker-v2 (0.3B) BEIR 57.06; bge-reranker-v2-m3 (0.6B) BEIR 56.51, CoIR 36.28; mxbai-rerank-base-v2 (0.5B) BEIR 58.40; mxbai-rerank-large-v2 (1.5B) BEIR 61.44; Qwen3-Reranker-0.6B BEIR 56.28; Qwen3-Reranker-4B BEIR 61.16, CoIR 73.91 — [jina-reranker-v3 model card](https://huggingface.co/jinaai/jina-reranker-v3); [arXiv 2509.25085](https://arxiv.org/abs/2509.25085v3)
- jina-reranker-v3.5 (Jina AI, announced 2026-08-03 per the release post; a search summary said "July 2026" [conflict]): 0.6B, Qwen3-0.6B base, hybrid local/global attention with a 1,024-token sliding window, non-commercial licence (CC BY-NC 4.0). Vendor table, reranking top-100 from jina-embeddings-v5-text-small (first stage BEIR 56.26): BEIR 63.20, MIRACL 74.11, RTEB 70.95, Struct-IR 48.3. Same table: jina-reranker-v3 BEIR 62.10; Qwen3-Reranker-4B BEIR 62.28, MIRACL 76.56, RTEB 77.68, Struct-IR 55.6; Qwen3-Reranker-0.6B BEIR 56.94; mxbai-rerank-large-v2 BEIR 62.45; mxbai-rerank-base-v2 BEIR 59.58. Latency on one A100, batch 1, top-100 listwise: 305 ms mean on short documents (about 146 tokens each; v3 was 371 ms), 10.3 s on long documents (about 1,904 tokens each; v3 was 16.1 s) — [Jina v3.5 release post](https://jina.ai/news/jina-reranker-v3-5-faster-listwise-reranking-hybrid-attention-self-distillation)
- mxbai-rerank-v2 (Mixedbread, 2025): Qwen-2.5 base trained with reinforcement learning; base 0.5B and large 1.5B; vendor BEIR average 55.57 (base) and 57.49 (large). Jina's tables give the same models 58.40 to 59.58 and 61.44 to 62.45, which shows how much BEIR numbers move with the first-stage retriever — [Mixedbread blog](https://www.mixedbread.com/blog/mxbai-rerank-v2); [Jina v3.5 release post](https://jina.ai/news/jina-reranker-v3-5-faster-listwise-reranking-hybrid-attention-self-distillation)
- gte-reranker-modernbert-base (Alibaba, 150M encoder): model card BEIR 56.19; an IBM Granite paper measured 54.8 under its own setup — [model card](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base); [Granite Embedding R2, arXiv 2508.21085](https://arxiv.org/pdf/2508.21085)
- Ettin reranker v1 family (Hugging Face / Sentence Transformers, 2026-05-19): six ModernBERT-style cross-encoders, 17.6M to 1.00B, Apache 2.0, 8,192-token context, distilled from mxbai-rerank-large-v2 with pointwise MSE on about 143M (query, document, teacher score) triples. Mean nDCG@10 on MTEB(eng, v2) Retrieval averaged over six embedders: 17M 0.5576; 32M 0.5779; 68M 0.5915; 150M 0.5994; 400M 0.6091; 1B 0.6114; teacher mxbai-rerank-large-v2 (1.54B) 0.6115; Qwen3-Reranker-4B 0.6367 (best in table); Qwen3-Reranker-0.6B 0.5940; gte-reranker-modernbert-base 0.5843; bge-reranker-v2-m3 0.5526; ms-marco-MiniLM-L12-v2 0.5066 — [Ettin reranker blog](https://huggingface.co/blog/ettin-reranker)
- Ettin throughput (pairs per second, max length 512): on H100 the 17M model does 7,517, the 150M does 3,237, the 1B does 928, the teacher 387, bge-reranker-v2-m3 1,569; on an Intel i7-13700K CPU the 17M does 267.4, 32M 92.5, 68M 31.2, 150M 14.0, 400M 5.2, 1B 2.1 — [Ettin reranker blog](https://huggingface.co/blog/ettin-reranker)
- zerank-2 (ZeroEntropy; technical report zELO arXiv 2509.12541 of 2025-09-16; release date of zerank-2 itself not confirmed): 4B, Qwen3-4B base, 32,768-token context, trained from pairwise LLM-judge comparisons converted to Elo scores. Vendor table, reranking top-100 from OpenAI text-embedding-3-small: average nDCG@10 0.6714 (zerank-2), 0.6456 (zerank-1), 0.5999 (Gemini 2.5 Flash listwise), 0.5847 (Cohere rerank-3.5), 0.4509 (embeddings only); by domain zerank-2 scores STEM and Logic 0.6521, Biomedical 0.7217, Code 0.6528 — [zerank-2 model card](https://huggingface.co/zeroentropy/zerank-2)
- zerank-2 licence [conflict]: the Agentset leaderboard and one read of the official Hugging Face README list CC-BY-NC-4.0; another read of the model card returned Apache-2.0. zerank-1-small is listed as Apache 2.0. Check the repository before any commercial use — [Agentset leaderboard](https://agentset.ai/rerankers); [zerank-2 README](https://huggingface.co/zeroentropy/zerank-2/blob/main/README.md); [zerank-2 model card](https://huggingface.co/zeroentropy/zerank-2)
- Contextual AI Reranker v2 (open-sourced 2025): instruction-following, sizes 1B, 2B, 6B plus quantised versions, licence CC BY-NC-SA 4.0; vendor says it matches the largest Qwen3-Reranker on MMTEB English v2 and BEIR (no exact figures found) — [Contextual AI blog](https://contextual.ai/blog/rerank-v2); [model card](https://huggingface.co/ContextualAI/ctxl-rerank-v2-instruct-multilingual-1b-fp8)
- Querit-Reranker (arXiv 2606.19037, June 2026) reports BEIR averages of 61.81 for Qwen3-Reranker-8B, 59.92 for Qwen3-Reranker-4B, 48.09 for Qwen3-Reranker-0.6B, and 62.29 for its own 4B model [unverified: read from a search snippet, paper not opened] — [arXiv 2606.19037](https://arxiv.org/pdf/2606.19037)

**API rerankers**

- Cohere Rerank 4 (released 2025-12-11): `rerank-v4.0-pro` (quality) and `rerank-v4.0-fast` (latency); 32K context (four times Rerank 3.5); multilingual; reranks semi-structured JSON — [Cohere changelog](https://docs.cohere.com/changelog/rerank-v4.0)
- Cohere Rerank 4 is described as Cohere's first reranker with "self-learning", adapting to domain terminology and relevance preferences without annotated data; press coverage says Cohere claims it beats Qwen, Jina and MongoDB (Voyage) rerankers in finance, healthcare and manufacturing, but I found no published numbers [unverified] — [VentureBeat](https://venturebeat.com/ai/coheres-rerank-4-quadruples-the-context-window-to-cut-agent-errors-and-boost); [Oracle docs](https://docs.oracle.com/iaas/Content/generative-ai/cohere-rerank-4-0.htm)
- Cohere Rerank 4 Pro price: $2.50 per 1,000 searches (one search = one query with up to 100 documents), per several price trackers citing Cohere's pricing page; one tracker says $2.00. A blog claim of a per-token "Rerank 5" released October 2026 could not be corroborated [unverified] — [Vercel AI Gateway](https://vercel.com/ai-gateway/models/rerank-v4-pro); [AI Index](https://ai.gotry.io/models/rerank-v4-0-pro)
- Voyage rerank-2.5 and rerank-2.5-lite (2025-08-11): instruction-following; 32K tokens per query-document pair (up to 8K for the query); same per-token price as rerank-2. Vendor claims: +7.94% (2.5) and +7.16% (lite) over Cohere Rerank v3.5 on 93 retrieval datasets; +2.25% and +1.47% over Qwen3-Reranker-8B; +1.85% over rerank-2; no latency figures published — [Voyage / MongoDB release post](https://mongodb.com/company/blog/product-release-announcements/rerank-2-5-and-rerank-2-5-lite-instruction-following-rerankers)
- Google Vertex AI Ranking API (`semantic-ranker-default-004`): Google claims it "leads in accuracy among competitive standalone reranking API services" on BEIR (nDCG@5 chart; numbers not extracted); third-party trackers list about $0.001 per query [unverified against Google's pricing page] — [Google Cloud blog](https://cloud.google.com/blog/products/ai-machine-learning/launching-our-new-state-of-the-art-vertex-ai-ranking-api); [cloudprice](https://cloudprice.net/models/google-semantic-ranker-default)

**Independent head-to-head (Agentset leaderboard, last updated 2026-02-15)**

Method: every reranker reorders the same FAISS top-50 on FiQA, SciFact and a long-form essay set; GPT-5 judges pairs of ranked lists to produce an Elo — [Agentset leaderboard](https://agentset.ai/rerankers)

| Model | Elo | Latency (ms) | Price per 1M tokens | Licence |
|---|---|---|---|---|
| Zerank 2 | 1638 | 265 | $0.025 | CC-BY-NC-4.0 |
| Cohere Rerank 4 Pro | 1629 | 614 | $0.050 | Proprietary |
| Zerank 1 | 1573 | 266 | $0.025 | CC-BY-NC-4.0 |
| Voyage Rerank 2.5 | 1544 | 613 | $0.050 | Proprietary |
| Zerank 1 Small | 1539 | 248 | $0.025 | Apache 2.0 |
| Voyage Rerank 2.5 Lite | 1520 | 616 | $0.020 | Proprietary |
| Cohere Rerank 4 Fast | 1510 | 447 | $0.050 | Proprietary |
| Qwen3 Reranker 8B | 1473 | 4687 | $0.050 | Apache 2.0 |
| Contextual AI Rerank v2 Instruct | 1469 | 3333 | $0.050 | CC-BY-NC-4.0 |
| Cohere Rerank 3.5 | 1451 | 392 | $0.050 | Proprietary |

- The same page's nDCG@10 column orders the models differently from Elo (Contextual AI v2 and Voyage 2.5 highest, Zerank 2 lowest of the ten), and the page's prose about which model is fastest contradicts its own table; treat the ordering as indicative only — [Agentset leaderboard](https://agentset.ai/rerankers)

**Shared-task evidence**

- TREC 2025 RAGTIME (multilingual retrieval, 46 runs): top run `hltime-qwen-jina` (nDCG@20 0.661) fused three first-stage retrievers (PLAID-X, learned sparse, Qwen3 embeddings) and reranked with Qwen3 and Jina rerankers; the overview says the Qwen3 reranker was substantially more effective than the alternatives. The best recall (R@1000 0.801) came from a fused first stage with pseudo-relevance feedback, not from the best nDCG run — [RAGTIME overview, arXiv 2602.10024](https://arxiv.org/html/2602.10024)
- TREC 2025 RAG track organiser baseline: RRF of SPLADE-v3 and Arctic-Embed-L (top 1,000 each), then RankLLM with RankQwen3-32B listwise reranking down to top 100 — [TREC 2025 RAG overview, arXiv 2603.09891](https://arxiv.org/html/2603.09891v1)

**Out-of-distribution caution**

- "How Good are LLM-based Rerankers?" (Findings of EMNLP 2025; 22 methods, 40 variants): on a new set of queries about events after model training (FutureQueryEval, 148 queries), the best models drop 11 to 14 points from their DL19 scores (MonoT5-3B 71.83 to 60.75; RankZephyr-7B 74.22 to 62.65); listwise methods degrade least (about 8% on average) versus about 12% pointwise and 15% pairwise; ListT5-3B collapsed to 9.72 — [arXiv 2508.16757](https://arxiv.org/html/2508.16757)
- A 2026 paper found off-the-shelf MS MARCO cross-encoders (ms-marco-MiniLM, BGE-reranker-base) lowered nDCG on its technical and scientific corpora [unverified: search snippet only] — [vstash, arXiv 2604.15484](https://arxiv.org/pdf/2604.15484)

### Inferences
- For a small engine reranking a few dozen candidates per query, API cost is negligible at any of these price points: 50 candidates of about 500 tokens is 25K tokens, which is about $0.0006 at $0.025/M (zerank) or $0.00125 at $0.05/M (Voyage), versus $0.0025 flat per search for Cohere Rerank 4 Pro. A general LLM used as the reranker over the same 25K tokens costs more by one to two orders of magnitude depending on the model.
- Licence is the real discriminator among open models: Qwen3-Reranker and Ettin are Apache 2.0; jina v3/v3.5, Contextual AI v2 and (probably) zerank-2 are non-commercial.
- Without a GPU, only the small Ettin models are realistic: at 267 pairs/s on a desktop CPU the 17M model reranks 50 candidates in about 0.2 s, the 150M model (14 pairs/s) needs about 3.5 s. Qwen3-Reranker-0.6B and larger need a GPU for interactive use.
- Public BEIR numbers are not a reliable guide for a scientific-dataset corpus: the same model moves 2 to 5 points between tables, and all rerankers lose 11 to 14 points on genuinely novel queries. An in-domain evaluation set matters more than which leaderboard a model tops.

### Gaps
- No single independent source compares zerank-2, Cohere Rerank 4, Voyage rerank-2.5, Qwen3-Reranker and jina-reranker-v3.5 on BEIR or TREC DL under one protocol.
- Cohere publishes no benchmark numbers for Rerank 4 that I could find; Google's BEIR figures for the ranking API were not retrievable as numbers.
- Release date and licence of zerank-2 not confirmed at a primary source; "Rerank 5" rumour unconfirmed.
- I did not find 2025 to 2026 TREC DL numbers for the commercial APIs, nor BRIGHT numbers for any of them.

## 2. Pointwise vs pairwise vs listwise vs setwise; frontier LLMs as rerankers; reasoning rerankers

### Takeaway
Listwise ranking gives the best quality from a general LLM and degrades least on novel queries, but it is order-sensitive and inconsistent; pointwise scoring is order-independent and calibratable but weaker zero-shot. Specialised rerankers match or beat small frontier LLMs at a fraction of the cost on ordinary relevance, while explicit "thinking" helps only on reasoning-heavy queries (BRIGHT) and actually hurts pointwise rerankers on ordinary ones.

### Cited Findings

**Full-list vs sliding window**

- "Sliding Windows Are Not the End" (ACL 2025): zero-shot, ranking all 100 passages in one prompt is usually worse than a sliding window (GPT-4o BEIR average 50.78 full vs 53.09 sliding; GPT-4o-mini 48.98 vs 51.16; Qwen-2.5-7B 40.66 vs 49.37), though for GPT-4o on TREC DL it is roughly level (DL19 73.94 vs 74.78; DL20 70.03 vs 69.52) — [arXiv 2412.14574](https://arxiv.org/html/2412.14574)
- Same paper: full ranking cuts API cost by about 50% and latency by 42 to 65%; when only the top-10 IDs are output, 3.8 s vs 29.9 s (about 8 times faster). After fine-tuning for full ranking, the full-list model beats the sliding-window model (RankMistral100 vs RankMistral20 with GPT-4o labels: DL19 72.55 vs 70.34, BEIR 52.40 vs 51.85) — [arXiv 2412.14574](https://arxiv.org/html/2412.14574); [ACL Anthology](https://aclanthology.org/2025.acl-long.8/)
- CoRank (2025, scientific retrieval): compact document features let more candidates fit in one listwise pass; reports +1.4 nDCG@10 while using 40% of the sliding-window token budget [unverified: search snippet] — [arXiv 2505.13757](https://arxiv.org/pdf/2505.13757)

**Position bias and consistency**

- RecSys 2026 paper: in listwise LLM reranking, input order changes scores, pairwise preferences and final rankings; preference instability can remain even when exposure across positions is flattened and effectiveness looks fine ("reducing marginal exposure skew is insufficient to establish ranking-function validity") — [arXiv 2608.03091](https://arxiv.org/abs/2608.03091)
- InvariRank (SIGIR 2026): zero-shot and bootstrapped listwise rankers show strong position bias; fine-tuning reduces but does not remove it; the authors argue for permutation-invariant architectures [unverified: search snippet] — [arXiv 2604.27599](https://arxiv.org/abs/2604.27599)
- Known mitigations listed in a 2026 de-biasing paper: sliding windows and tournament sorting (shorter contexts), and permutation self-consistency (average over shuffled inputs) [unverified: search snippet] — [arXiv 2604.10150](https://arxiv.org/pdf/2604.10150)
- Pointwise scoring avoids order bias but gives up cross-document comparison and needs one pass per candidate [unverified: search snippet] — [arXiv 2607.24869](https://arxiv.org/html/2607.24869)

**Setwise and efficiency**

- Setwise reproducibility study (2025): confirms the original setwise trade-off; "Setwise Insertion" (start from the initial ranking) cuts query time by 31% and model inferences by 23% with slightly better effectiveness [unverified: search snippet] — [arXiv 2504.10509](https://arxiv.org/html/2504.10509v1)
- E2R-FLOPs (2025) proposes FLOPs-normalised metrics for comparing LLM rerankers across families [unverified: search snippet] — [arXiv 2507.06223](https://arxiv.org/html/2507.06223v2)
- No 2026 head-to-head of setwise against full-list listwise was found.

**Family comparison on standard and novel queries**

- EMNLP 2025 Findings study: best listwise is RankGPT with GPT-4 (DL19 75.59, DL20 70.56, TREC-COVID 85.51); RankZephyr-7B is close (74.22, 70.21, 80.70); best pointwise InRanker-3B / TWOLAR-XL / MonoT5-3B around 72 to 73.5 on DL19; best pairwise PRP-FLAN-UL2 72.65. The paper notes internal inconsistencies between its text and tables — [arXiv 2508.16757](https://arxiv.org/html/2508.16757)
- CIKM 2026 reproducibility study of anchor-based pointwise LLM reranking: a re-implementation from the paper text alone reached 0.24 nDCG@10 versus the reported 0.66 until eight undocumented details were added; pointwise relevance scores helped over BM25 but gave "little or no benefit when the first-stage retriever is a stronger dense model such as E5" — [arXiv 2608.10528](https://arxiv.org/abs/2608.10528)

**General frontier LLMs versus specialised rerankers**

- ZeroEntropy (vendor, 2025-09-05), 17 datasets, LLMs used listwise with a 50K-token cap: average nDCG@10 gpt-5-mini 0.698, gpt-5-nano 0.712, zerank-1 0.777; p50 latency on a 75 KB input 2,180 ms (gpt-5-mini), 1,520 ms (gpt-5-nano), 129.7 ms (zerank-1); input price $0.25, $0.05 and $0.025 per 1M tokens. The post reports qualitative LLM failure modes: omitted documents, invalid IDs, extra text, all-equal scores — [ZeroEntropy blog](https://www.zeroentropy.dev/articles/should-you-use-llms-for-reranking-a-deep-dive-into-pointwise-listwise-and-cross-encoders/)
- ZeroEntropy model card (vendor): Gemini 2.5 Flash listwise averages 0.5999 vs zerank-2 0.6714 and Cohere rerank-3.5 0.5847; Gemini wins one domain (finance, 0.7694 vs 0.7600) — [zerank-2 model card](https://huggingface.co/zeroentropy/zerank-2)
- Medical procedure reranking (arXiv 2608.09650, 2026): a fine-tuned 109M MedCPT cross-encoder with a listwise loss reached 0.961 nDCG@3 and beat a prompt-optimised 4B Qwen3 reranker on all metrics [unverified: search snippet] — [arXiv 2608.09650](https://arxiv.org/html/2608.09650)
- "Rerank Before You Reason" (Findings of ACL 2026), inside a search agent on BrowseComp-Plus: a 0.6B cross-encoder (Qwen3-Reranker-0.6B) at depth 50 gave 52.91% answer accuracy versus 55.97% for a zero-shot listwise 20B LLM reranker, at about a third of the compute (relative FLOPs 0.32) — [arXiv 2601.14224](https://arxiv.org/html/2601.14224v2)
- DecisionRank (arXiv 2610.42128, 2026-10-30): a first-token "decision" scorer distilled on-policy from a 27B generative listwise teacher; the 1.7B student reportedly surpasses the teacher on TREC DL19 to 23, and the 8B student is 24.5 times faster on TREC DL and 16.7 times faster on BRIGHT than its generative listwise counterpart; no absolute scores in the abstract and no weights link found — [arXiv 2610.42128](https://arxiv.org/abs/2610.42128)
- Other 2026 listwise methods (read from search snippets only [unverified]): BracketRank (ACL 2026) 77.90 nDCG@5 on DL19 and 54.66 average nDCG@10 on BEIR; ResRank average 0.5448 with sliding window, above RankGPT-4 in its table — [BracketRank](https://aclanthology.org/2026.acl-long.153.pdf); [ResRank, arXiv 2604.22180](https://arxiv.org/pdf/2604.22180)

**Reasoning ("thinking") rerankers and BRIGHT**

- ReasonRank (Aug 2025; Qwen2.5-7B and 32B; trained on about 13K synthetic reasoning-intensive examples with SFT then RL), reranking ReasonIR top-100, BRIGHT average nDCG@10: ReasonRank-32B 38.03; ReasonRank-7B 35.74; Rank-K-32B 32.61; Rearank-7B 31.75; ReasonIR retriever alone 30.59; Rank-R1-14B 29.66; Rank1-32B 28.34; Rank1-7B 27.23; RankZephyr-7B 22.64; rankT5-3B 16.60. With a RaDeR+BM25 hybrid first stage it scored 40.6 on the leaderboard (40.8 as listed) — [arXiv 2508.07050](https://arxiv.org/html/2508.07050v3); [BRIGHT leaderboard](https://brightbenchmark.github.io/)
- Same paper on BEIR (7 datasets, BM25 top-100): ReasonRank-32B 55.44, 7B 54.35, RankZephyr 54.14, Rank1-32B 50.99, Rank-K-32B 48.34, so reasoning rerankers bring almost nothing on ordinary queries and some are worse. ReasonRank-7B (listwise) is 2 to 2.7 times faster than Rank1-7B (pointwise with reasoning). Ablation: training on MS MARCO only drops BRIGHT from 35.74 to 30.08; a non-reasoning variant scores 33.60 — [arXiv 2508.07050](https://arxiv.org/html/2508.07050v3)
- Rank-K (May 2025, listwise with test-time reasoning): +23% over RankZephyr when reranking BM25 and +19% when reranking SPLADE-v3 — [arXiv 2505.14432](https://arxiv.org/abs/2505.14432)
- "Don't Overthink Passage Reranking" (2025): with identical training data, a pointwise reranker without reasoning beats the reasoning version at every size. MS MARCO/TREC DL average 61.3 / 61.5 / 62.4 without reasoning vs 55.9 / 57.8 / 57.4 with (1.5B / 3B / 7B); BRIGHT 19.0 / 24.6 / 31.0 vs 15.6 / 23.6 / 27.8. Cause: reasoning polarises scores to 0 or 1 and destroys partial-relevance gradation (a passage the model called "somewhat relevant" scored 0.999). Recommendation: default to the non-reasoning reranker — [arXiv 2505.16886](https://arxiv.org/html/2505.16886)
- Rank-R1 (SIGIR 2026) reports state-of-the-art BRIGHT performance with a 32B backbone and better first-stage retrieval [unverified: search snippet] — [Rank-R1 PDF](https://cs.uwaterloo.ca/~jimmylin/publications/Zhuang_etal_SIGIR2026_RankR1.pdf)
- BRIGHT leaderboard top entries as of 2026-11 (self-submitted): GRAIL 69.4 (2026-11-10, individual submitter, no description found); Mira-Reasoning-Retrieval 66.9 (Forward AI Labs, 2026-04-22; an LLM query rewriter trained with GRPO plus a reasoning retriever); INF-X-Retriever 63.4 (INF, 2025-12-20; a "query aligner" that rewrites the query plus a 7B retriever); RakanEmbed4B 52.4; NVIDIA NeMo agentic retrieval 50.9; DIVER-v3-GroupRank 46.8; BGE-Reasoner 46.4; ReasonRank 40.8; original 2024 best 24.3 (later baseline entries up to 30.4); BM25 14.5 — [BRIGHT leaderboard](https://brightbenchmark.github.io/); [Mira project page](https://wanggz.github.io/mira-reasoning-retrieval); [INF-X-Retriever page](https://yaoyichen.github.io/INF-X-Retriever); [inf-query-aligner model card](https://huggingface.co/infly/inf-query-aligner)
- DIVER (Ant Group, 2025 to 2026): document cleaning and chunking, iterative LLM query expansion using retrieved evidence, a reasoning-tuned retriever, then pointwise plus listwise reranking; BRIGHT 46.8 overall, 31.9 on original (unexpanded) queries — [arXiv 2508.07995](https://arxiv.org/abs/2508.07995)
- A 2026 survey of reasoning-intensive retrieval warns that chaining several reasoning modules causes redundant "overthinking" and drift, that top methods carry high inference cost, and that specialised reasoning retrievers often underperform strong general embedding models outside these benchmarks — [arXiv 2605.00063](https://arxiv.org/html/2605.00063)

### Inferences
- The top three BRIGHT entries all get their lead from LLM query rewriting in front of the retriever rather than from the reranker; the best pure reranker gain (ReasonRank over ReasonIR) is about 7 points, while query rewriting plus a tuned retriever accounts for 20 to 30. BRIGHT queries are long StackExchange posts and puzzles, so this does not transfer directly to short dataset-search queries.
- For ordinary topical relevance, reasoning in the reranker is wasted latency (BEIR gains under 1.5 points) and for pointwise scoring it is harmful. Reasoning effort is justified only for queries that state multi-part conditions or require inference.
- If a general LLM is kept as the reranker: use one full-list pass when the candidate set fits (cheaper, 8 times faster, roughly equal quality for strong models) rather than sliding windows; emit only the top IDs; and guard against order sensitivity (shuffle, or run two permutations and aggregate) because first-stage order leaks into the output.
- A specialised reranker is the cheaper route to the same or better ordering; a general LLM's remaining advantages are instruction-following, explanations, and judging multi-criteria matches.

### Gaps
- No 2026 peer-reviewed study was found that benchmarks GPT-5-class, Claude and Gemini 3-class models as zero-shot rerankers against Qwen3-Reranker / zerank / Cohere 4 under one protocol; the only GPT-5-family numbers are from a reranker vendor and cover mini and nano only. No Claude-specific reranking numbers were found.
- What GRAIL (BRIGHT 69.4) is could not be determined.
- The ECIR 2026 paper "LLM-Based Listwise Reranking Under the Effect of Positional Bias" was located but its findings were not accessible ([Springer](https://link.springer.com/chapter/10.1007/978-3-032-21289-4_9)).
- Per-query latency in seconds for ReasonRank and Rank1 is only in a figure and was not extracted.

## 3. Instruction-following and "promptable" rerankers and retrievers

### Takeaway
Instruction-following is now a standard feature of rerankers (Voyage rerank-2.5, zerank-2, Contextual AI v2, Qwen3-Reranker) and gives vendor-reported gains of roughly 8 to 12% when a useful instruction exists, but measured instruction sensitivity on academic benchmarks is still small in absolute terms and unreliable for negation and relational constraints. It works best for static, application-level steering (what counts as relevant here), less well for per-query logical conditions.

### Cited Findings
- Voyage rerank-2.5 (vendor): adding instructions raises accuracy by 8.13% on average across 24 in-house datasets in 7 domains (7.55% for lite) and by 11.48% on three real-world instruction datasets; on the MAIR instructed-retrieval benchmark it beats Cohere Rerank v3.5 by 12.70% and rerank-2 by 4.90%. Instructions are appended or prepended to the query in natural language. Vendor examples: "Prioritize the title and ignore the abstract"; "Retrieve regulatory documents and legal statutes, not court cases"; "This is an e-commerce application about cars" — [Voyage / MongoDB release post](https://mongodb.com/company/blog/product-release-announcements/rerank-2-5-and-rerank-2-5-lite-instruction-following-rerankers)
- Qwen3-Reranker FollowIR scores (p-MRR-style, authors' table): 5.41 (0.6B), 14.84 (4B), 8.05 (8B); pre-2025 cross-encoders score about zero or negative (bge-reranker-v2-m3 -0.01, jina v2 -0.68, gte-multilingual -1.64), meaning they ignore instructions — [Qwen3-Reranker-8B model card](https://huggingface.co/Qwen/Qwen3-Reranker-8B)
- Promptriever (2024 baseline, instruction-trained bi-encoder): +14.3 p-MRR and +3.1 nDCG/MAP on FollowIR over prior bi-encoders [unverified: secondary summary] — [alphaXiv summary of arXiv 2409.11136](https://www.alphaxiv.org/abs/2409.11136)
- "Dual-View Training for Instruction-Following IR" (EMNLP 2026): replacing part of a Promptriever-style recipe with polarity-reversed examples raises FollowIR p-MRR from 5.27 to 8.30 on a 305M encoder at a matched 880K-example budget [unverified: search snippet] — [ACL Anthology](https://aclanthology.org/2026.emnlp-main.571/)
- "When Direction Matters" (arXiv, November 2026): Promptriever has the highest FollowIR p-MRR but zero consistency on a relational-flip test, while E5-Mistral and GritLM have near-zero p-MRR but higher relational-flip consistency; different instruction-following diagnostics rank models differently [unverified: search snippet] — [arXiv 2611.15417](https://arxiv.org/html/2611.15417)
- Contextual AI released its v2 instruction-following rerankers with three test datasets for instruction-following (for example, recency or source preferences) — [Contextual AI blog](https://contextual.ai/blog/rerank-v2)
- Ai2 Paper Finder's builders list negated criteria, numeric ranges and criteria spread across a document as known weak spots even with an LLM relevance judge — [Ai2 Paper Finder blog](https://allenai.org/blog/paper-finder)

### Inferences
- A FollowIR p-MRR of 5 to 15 on a scale where perfect instruction-following is 100 means even the best instructed rerankers change their ranking only modestly in response to instructions; the vendor "+8 to 12%" figures come from instructions that add missing context, not from logical constraints.
- Sensible use in a dataset search engine: a fixed instruction describing the corpus and what relevance means (for example, prefer datasets that contain the measured variable over papers that merely mention it), plus disambiguating context. Hard constraints (year, organism, modality, licence) should remain structured filters, not reranker instructions.

### Gaps
- No 2025 to 2026 mFollowIR results were found.
- No independent benchmark of instruction-following across the commercial rerankers (Voyage 2.5, zerank-2, Cohere 4, Contextual v2) was found; all gains quoted are vendor numbers.
- I did not verify the Promptriever and Dual-View numbers in the papers themselves.

## 4. Distilling an expensive LLM re-ranker into a cheap cross-encoder or into the embedding model

### Takeaway
Distillation works and is now routine: a small cross-encoder trained on teacher scores reaches the teacher's quality at a fraction of the cost (Ettin 1B within 0.0001 nDCG of its 1.5B teacher at 2.4 times the speed; a 68M student matches Qwen3-Reranker-0.6B). But a controlled 2026 study shows that the training objective and the quality of hard negatives matter more than having an expensive LLM teacher.

### Cited Findings
- Ettin rerankers (2026-05-19): pointwise MSE on raw teacher logits from mxbai-rerank-large-v2, about 143M triples, one epoch. The 1B student scores 0.6114 vs teacher 0.6115 on MTEB(eng, v2) retrieval and runs 928 vs 387 pairs/s on H100; the 68M student scores 0.5915 vs 0.5940 for Qwen3-Reranker-0.6B with about one ninth of the parameters; the 17M student (0.5576) beats ms-marco-MiniLM-L12-v2 (0.5066) and bge-reranker-v2-m3 (0.5526) — [Ettin reranker blog](https://huggingface.co/blog/ettin-reranker)
- "Building Better Encoder-only Cross-Encoders" (CIKM 2026; 9 backbones, 6 objectives, 3 seeds, 162 runs on MS MARCO): InfoNCE (average rank 1.57) and MarginMSE (2.80) are the best objectives; plain BCE is significantly worst (5.59); listwise distillation from RankZephyr (DistillRankNet, ADR-MSE) trails InfoNCE and MarginMSE for most backbones. With matched hard negatives from ColBERTv2 top-500, a simple pairwise hinge loss matches LLM-teacher distillation in-domain and beats it out of domain (about 0.56 vs 0.53 on Ettin-150M). InfoNCE collapses when negatives are drawn from the top-50, which is full of false negatives. Best scores: DL19 0.754 (Ettin-150M, InfoNCE); BEIR-13 0.527 (Ettin-150M, MarginMSE). MiniLM-L12 (33M) with a strong objective is statistically tied with much larger backbones — [arXiv 2603.03010](https://arxiv.org/html/2603.03010)
- "Sliding Windows Are Not the End": a 7B student fine-tuned on GPT-4o-mini full-list rankings scores DL19 73.17 and DL20 70.16, above the zero-shot teacher's full-list scores (68.80 / 63.02). Label cost for 1,000 queries: about $15.7 with GPT-4o-mini and $261 with GPT-4o for full-list labels; $1.7 and $29 for sliding-window labels — [arXiv 2412.14574](https://arxiv.org/html/2412.14574)
- DecisionRank (2026-10): on-policy distillation, where the teacher critiques the ranking produced by the student's own scores rather than only supplying offline labels; the 1.7B student reportedly surpasses its 27B teacher on TREC DL19 to 23 — [arXiv 2610.42128](https://arxiv.org/abs/2610.42128)
- zerank / zELO (2025): training signal built from pairwise LLM-judge comparisons (several LLMs) aggregated into Elo ratings per query-document pair, then regressed by a pointwise reranker; no human labels — [zerank-2 model card](https://huggingface.co/zeroentropy/zerank-2); [zELO, arXiv 2509.12541](https://arxiv.org/abs/2509.12541)
- ReasonRank: about 13K LLM-labelled reasoning-intensive training examples were enough to lift a 7B reranker from 30.08 (MS MARCO data only) to 35.74 on BRIGHT — [arXiv 2508.07050](https://arxiv.org/html/2508.07050v3)
- Cohere Rerank 4 "self-learning" is marketed as domain adaptation without annotated data; mechanism not published — [VentureBeat](https://venturebeat.com/ai/coheres-rerank-4-quadruples-the-context-window-to-cut-agent-errors-and-boost)
- Perplexity says its embedding and ranking models are trained on "AI-driven evaluations" (LLM judgements) and live user feedback — [Perplexity blog](https://www.perplexity.ai/hub/blog/architecting-and-evaluating-an-ai-first-search-api)
- Rationale-guided distillation for e-commerce relevance (COLING 2025 industry track): LLM-generated rationales guide smaller cross-encoders for production [unverified: search snippet] — [ACL Anthology](https://aclanthology.org/2025.coling-industry.12.pdf)
- NVIDIA states its plan to distil its Opus-4.5-driven agentic retrieval loop into smaller open-weight models — [NVIDIA / Hugging Face blog](https://huggingface.co/blog/nvidia/nemo-retriever-agentic-retrieval)

### Inferences
- A workable recipe for a small engine that already has an LLM reranker in production: log (query, candidate, LLM score or rank) from real and synthetic queries; mine negatives from a moderately deep pool (ranks beyond the top 50, since the top 50 holds many unlabelled positives); train a 30M to 150M encoder with MarginMSE on the LLM's scores or InfoNCE on its top picks; avoid BCE. Label cost at the cited prices is tens of dollars per thousand queries with a small LLM.
- Tens of thousands of in-domain examples are plausibly enough to adapt an existing reranker (ReasonRank used 13K), far fewer than the 143M triples used to train Ettin from scratch.
- The same LLM labels can be reused to fine-tune the embedding model, but I found no 2025 to 2026 study quantifying reranker-to-embedder distillation at small-corpus scale.

### Gaps
- No direct 2025 to 2026 result was found for distilling a frontier LLM reranker into a domain-specific cross-encoder on a scientific corpus with cost-per-query figures.
- arXiv 2607.11933 (LLM-to-cross-encoder distillation for RAG) and arXiv 2510.01229 (synthetic data plus LLM supervision for rerankers) were located but their results could not be read.
- No quantified evidence found on distilling reranker scores into the first-stage embedding model in this period.

## 5. Score calibration and thresholding: where to cut the result list

### Takeaway
Raw reranker and LLM relevance probabilities are badly overconfident, but a two-parameter Platt scaling fitted on a small labelled set roughly halves calibration error without changing the ranking, and a per-query "expected F1" cut-off on calibrated probabilities then beats both fixed top-k and a tuned global threshold. Fixed top-k is the weakest option measured.

### Cited Findings
- "Beyond Ranking: Are Decision Models Calibrated Relevance Scorers?" (Zhuang, Petri, Ma, Lin; arXiv 2611.11480, 2026-11-08). Models: FLAN-UL2, three recent decision-style LLM scorers named Jev, Clef-flash (9B) and pplx-decider-v1.1 (27B), and cross-encoders MiniLM-L6, bge-reranker-v2-m3, monoT5-3B; Platt scaling fitted on TREC DL19, tested on DL21. I could not independently identify the three decision models — [arXiv 2611.11480](https://arxiv.org/html/2611.11480)
- Overconfidence: of DL21 pairs scored above 0.9, only 66% (Jev), 64% (FLAN-UL2) and 42% (MiniLM) are actually relevant — [arXiv 2611.11480](https://arxiv.org/html/2611.11480)
- Platt scaling on DL21, expected calibration error native to calibrated: Jev 0.211 to 0.100; pplx-decider 0.212 to 0.094; FLAN-UL2 0.248 to 0.124; Clef-flash 0.212 to 0.115; MiniLM-L6 0.503 to 0.108 — [arXiv 2611.11480](https://arxiv.org/html/2611.11480)
- Truncation, mean F1 on DL21 (fixed k=10 / DL19-tuned threshold / expected-F1 on native scores / expected-F1 on Platt-calibrated scores / oracle): Jev 0.506 / 0.630 / 0.618 / 0.638 / 0.778; pplx-decider 0.503 / 0.643 / 0.614 / 0.658 / 0.790; FLAN-UL2 0.439 / 0.561 / 0.548 / 0.567 / 0.725. The calibrated expected-F1 rule matches or beats the tuned threshold for five of seven models (it loses for MiniLM-L6 and monoT5-3B); cross-encoders reach at most 0.566 — [arXiv 2611.11480](https://arxiv.org/html/2611.11480)
- Transfer: the DL19-fitted map holds across TREC years but is mixed across BEIR domains (log loss improves, Brier and ECE worsen on average for one model). Prompt wording changes native probabilities but, after calibration, Brier score varies by at most 0.006 — [arXiv 2611.11480](https://arxiv.org/html/2611.11480)
- Dynamic truncation with an LLM-generated pivot (arXiv 2604.09492, April 2026): an LLM writes a "moderately relevant" reference document for the query; the first-stage retriever scores it and only candidates ranked above it are sent to the reranker. With a calibration-averaged cut-off (BM25 then mono-T5 on DL19): nDCG@10 0.685 versus 0.642 to 0.665 for prior truncation methods (Greedy-k, BiCut, Choppy, AttnCut, MtCut), with 35 to 66% fewer reranker inferences in-domain and 53 to 65% out of domain. The purely per-query variant "significantly degrades performance" — [arXiv 2604.09492](https://arxiv.org/html/2604.09492v1)
- TMP Adapter (Findings of ACL 2025): calibrates ranking scores for truncation with a threshold-margin-penalty loss [unverified: abstract-level only] — [ACL Anthology](https://aclanthology.org/2025.findings-acl.402/)
- BGE-reranker scores are extremely left-skewed (most near 0.00), which makes fixed thresholds hard to set [unverified: search snippet] — [MemReranker, arXiv 2605.06132](https://arxiv.org/html/2605.06132v2)
- Reasoning before scoring destroys graded scores: a reasoning pointwise reranker puts almost nothing in the partial-relevance range and about 29% of scores in the top bin — [arXiv 2505.16886](https://arxiv.org/html/2505.16886)
- LLM graded relevance labels are still unreliable at the single-document level: in the TREC 2025 RAG Relevance Judgment task (36 runs) the best agreement with human assessors was 0.34 (Cohen's kappa 0.21), although automatic judging tracks human judging well at the system-ranking level — [TREC 2025 RAG overview](https://arxiv.org/html/2603.09891v1)
- Production practice: Ai2 Paper Finder shows graded labels (Perfectly Relevant / Relevant / Somewhat Relevant) from an LLM judge that scores each sub-criterion of the query separately before combining, and stops a search round when enough highly relevant items are found or too many candidates have been scanned — [Ai2 Paper Finder blog](https://allenai.org/blog/paper-finder); [Asta guide](https://allenai.org/papers/asta-guide)
- zerank-2 is marketed as producing calibrated scores usable for cut-off thresholds [unverified vendor claim; the model card itself only describes raw logits with an optional sigmoid] — [ZeroEntropy rerankers page](https://zeroentropy.dev/rerankers/); [zerank-2 model card](https://huggingface.co/zeroentropy/zerank-2)

### Inferences
- A practical cut-off recipe supported by the evidence: obtain a probability-like score per candidate (yes/no token likelihood from the reranker, not a reasoned verdict); fit Platt scaling on a few hundred labelled in-domain pairs; choose the cut per query by maximising expected F1, or show graded bands instead of a hard cut. Re-fit on the target domain because calibration does not transfer reliably across domains.
- The ceiling is discrimination, not calibration: the gap to the oracle (0.64 vs 0.78 F1) remains large, so a better scorer helps more than a cleverer threshold.
- LLM-assigned labels are safe for ranking systems against each other and for coarse bands, but a single LLM "relevant / not relevant" verdict on one document is noisy (kappa about 0.2 against humans on TREC narratives).

### Gaps
- No study of calibration or truncation on dataset-search or scientific-metadata corpora was found.
- The calibration paper's decision models are unfamiliar and its results are single runs; independent replication not found.
- No published evidence was found on how commercial APIs (Cohere, Voyage) calibrate their relevance scores.

## 6. Query understanding with LLMs

### Takeaway
LLM query expansion (HyDE, query2doc and relatives) still gives large gains over BM25 but little or negative gain over strong learned retrievers, and it fails when the LLM does not know the topic or the query is ambiguous; decomposition hurts first-stage recall but helps when applied at the reranking stage. For structured search, the reliable pattern is: let the LLM extract candidate constraints, then validate them against the real vocabulary with retrieve-then-rerank entity linking, since schema-constrained output guarantees a valid value, not the right one.

### Cited Findings

**Expansion and rewriting**

- Reproducibility study of ten LLM reformulation methods (arXiv 2604.27421, 2026; GPT-4.1, GPT-4.1-nano, Qwen2.5; BM25, SPLADE++, BGE-base; TREC DL 2019/2020, DL-HARD, six BEIR sets). With GPT-4.1, BM25 gains are large: DL19 0.506 to 0.695 (MUGI); DL20 0.480 to 0.675 (few-shot query2doc); BEIR average 0.421 to 0.526; classical RM3 lowers BEIR to 0.412 — [arXiv 2604.27421](https://arxiv.org/html/2604.27421)
- Same study, SPLADE++: expansion helps nowhere except +0.003 on DL19; every method is below the unexpanded query on DL20 (0.720 vs best 0.688), DL-HARD (0.385 vs 0.377) and BEIR (0.539 vs about 0.521). BGE-base: gains on DL19 (+0.053) and DL20 (+0.062) and a very large gain on hard queries (DL-HARD 0.178 to 0.414); keyword-style expansion lowers DL20 to 0.642. The summary flags inconsistencies in the paper's BGE tables. Larger LLMs do not uniformly help; method choice explains 54.5 to 75.7% of variance. Conclusion: "reformulation effectiveness is strongly conditioned on the retriever's representational assumptions" — [arXiv 2604.27421](https://arxiv.org/html/2604.27421)
- "LLM-based Query Expansion Fails for Unfamiliar and Ambiguous Queries" (SIGIR 2025; Llama-3-8B and GPT-3.5; BM25, Contriever, E5): with a dense retriever, query2doc changes nDCG@10 by -14.10 on MS MARCO and -10.02 on BioASQ when the LLM lacks knowledge of the answer, versus -8.24 and -1.89 when it has it; on NQ the change is -2.34 (unknown) vs +2.52 (known). With BM25 on MS MARCO: -1.13 (unknown) vs +4.00 (known). For highly ambiguous queries, expansion lowers Recall@100 (TREC Web, BM25 + query2doc: -13.90 high-ambiguity vs -5.37 low) because the LLM favours the popular interpretation. Question rewriting (GaQR) is more robust than generating pseudo-answers or keywords — [arXiv 2505.12694](https://arxiv.org/html/2505.12694)
- Systematic study of pseudo-relevance feedback with LLMs (Jedidi and Lin, arXiv 2603.11008, 2026; Qwen3-14B; 13 low-resource BEIR sets; nDCG@20): BM25 36.5 to 44.5 with HyDE (eight hypothetical documents, Rocchio update) and 45.2 when HyDE is combined with LLM-judged corpus feedback; Contriever 30.4 to 37.1 with HyDE+Rocchio (only 32.7 with plain vector averaging) and 39.5 combined; Contriever-MSMARCO 40.4 to 43.4 and 44.6. HyDE is the cost-effective default; corpus feedback only catches up by judging about 40 candidates. How the feedback is folded into the query (Rocchio, keeping weight on the original query) matters as much as where it comes from — [arXiv 2603.11008](https://arxiv.org/html/2603.11008)
- On BRIGHT, all three leading systems place a trained query rewriter in front of the retriever (Mira's MQR-A1, INF's query aligner, DIVER's iterative expansion); DIVER scores 46.8 with expansion and 31.9 on original queries — [BRIGHT leaderboard](https://brightbenchmark.github.io/); [DIVER, arXiv 2508.07995](https://arxiv.org/abs/2508.07995)

**Decomposition**

- "When Should Queries Be Decomposed?" (arXiv 2606.08577, 2026; multi-condition retrieval; BGE-large and Qwen3-Embedding 0.6B/4B/8B; bge-reranker-v2-m3 and Qwen3-Reranker 0.6B/4B/8B): decomposing into sub-queries for first-stage retrieval lowers nDCG@10 by 1.6 to 4.3 points on complex queries (BGE-large 68.2 to 63.9) and Recall@50 by 1 to 3 points (99.5 to 96.5), attributed to "semantic dilution". Applying sub-queries only at reranking and merging the scores gains 3.9 to 7.6 points over standard reranking (Qwen3-Reranker-8B: 79.8 vs 73.9 standard vs 68.2 no reranking), at 2.0 to 2.2 times the reranking time. Standard reranking of multi-condition queries can be worse than no reranking (Qwen3-Reranker-0.6B is 4.1 points below baseline). The search summary says it was accepted to Findings of EMNLP 2026; the arXiv page lists no venue [conflict] — [arXiv 2606.08577](https://arxiv.org/html/2606.08577)
- Counter-evidence for multi-hop question answering: DeCoR (2026) reports that removing decomposition was the most damaging ablation [unverified: search snippet] — [arXiv 2603.21024](https://arxiv.org/html/2603.21024)
- Ai2 Paper Finder: the single improvement its builders single out for relevance judging was decomposing the query's criteria into sub-criteria that are each verified separately against the candidate — [Ai2 Paper Finder blog](https://allenai.org/blog/paper-finder)

**Intent classification and routing**

- Ai2 Paper Finder's query analyser extracts: whether the user wants a set or one known item; metadata constraints (authors, venue, years); the semantic criteria; and qualifiers ("recent", "central", "classic"). A planner then routes to one of four flows: known-item lookup, semantic search with optional metadata constraints, pure metadata query, or author query. Qualifiers shift ranking weight toward recency or citation count. The builders say metadata queries were harder than expected and remain "rough around the edges" — [Ai2 Paper Finder blog](https://allenai.org/blog/paper-finder)
- Its known-item flow runs three strategies in parallel: title search, search over citation contexts, and an LLM-suggested title verified against the catalogue — [Ai2 Paper Finder blog](https://allenai.org/blog/paper-finder)
- Google AI Mode's fan-out is triggered only for nuanced queries; simple lookups bypass it. Azure's agentic retrieval exposes a "minimal" reasoning effort that skips LLM query planning entirely [both unverified: secondary sources] — [Aleyda Solis on fan-out](https://www.aleydasolis.com/en/ai-search/google-query-fan-out/); [m365.fm on agentic RAG cost](https://www.m365.fm/blog/cost-latency-trade-offs-agentic-rag-vs-traditional-retrieval/)

**Filter extraction (self-query) and entity linking**

- HyST (arXiv 2508.18048, 2025): LLM extracts attribute filters executed as vector-database metadata filters, with the rest of the query going to semantic search; reports only one observed instance of a hallucinated non-existent attribute [unverified: search snippet] — [arXiv 2508.18048](https://arxiv.org/html/2508.18048v1)
- Conversational e-commerce search (arXiv 2601.16492, 2026): a fine-tuned sequence-to-sequence model extracts numeric and categorical filters applied before retrieval [unverified: search snippet] — [arXiv 2601.16492](https://arxiv.org/pdf/2601.16492)
- A 2025 Frontiers study evaluates search query parsers with an LLM judge on whether each filter is explicitly stated or strongly implied by the query and whether fields are left empty when unsupported; it notes the judge sometimes misses cases where the parser infers meaning the query does not support [unverified: search snippet] — [Frontiers in Big Data 2025](https://www.frontiersin.org/journals/big-data/articles/10.3389/fdata.2025.1611389/full)
- Constrained decoding guarantees schema-valid output (field names, types, enum membership), not correct values [practitioner sources] — [GMI Cloud blog](https://www.gmicloud.ai/en/blog/structured-output-for-llm-inference-json-schema-enforcement-constrained-decoding-and-parse-failure-rates)
- Entity linking to controlled vocabularies: a survey of 2023 to 2025 clinical entity-linking papers finds retrieve-then-rerank is the dominant design (43% of papers; retrieval-only 32%), with LLMs used mainly to rerank and validate candidate concepts; it suggests constraining LLM output to the ontology to limit hallucination [unverified: search snippet] — [Springer survey](https://link.springer.com/chapter/10.1007/978-3-032-30153-6_3)
- Related systems: OntologyAligner (arXiv 2609.10055, 2026) pairs ontology-aligned retrieval with hierarchy-guided LLM reranking; an ALTA 2025 paper fuses lexical and semantic candidate retrieval before LLM reranking for MedDRA normalisation; arXiv 2609.00228 (2026) targets zero-shot scientific entity linking with LLM assistance [all unverified: titles and snippets only, no accuracy numbers read] — [OntologyAligner](https://arxiv.org/pdf/2609.10055); [ALTA 2025](https://aclanthology.org/2025.alta-main.18.pdf); [arXiv 2609.00228](https://arxiv.org/pdf/2609.00228)

**Text-to-SQL**

- BIRD leaderboard (test execution accuracy) as of late October 2026: AskData (AT&T) 83.40 (2026-10-22); GrainSQL 82.95; DataGallery-Text2SQL (Huawei) 82.39; SiriusAI-SQL (Tencent) 82.28; Agentar-Scale-SQL (Ant Group, 2025-09) 81.67; human performance 92.96. Single-trained-model track: Gemini-SQL2 (Google, 2026-06) 80.04 with self-consistency over many candidates — [BIRD leaderboard](https://bird-bench.github.io/)
- Harder, more realistic variants remain far from solved: BIRD-Interact c-Interact 24.4% success (o3-mini, June 2025), with later notes of 8.67% and 17.00% for GPT-5 on two interactive settings and 16.33% best on BIRD-Interact-Full; LiveSQLBench Base-Lite 44.81% (o3-mini), Base-Full-V1 28.67 to 35.67 (Gemini 2.5 Pro) — [BIRD leaderboard](https://bird-bench.github.io/)
- Spider 2.0 (enterprise-scale schemas): aggregators list about 40.4 for Spider-Agent-Extended + GPT-5 on the full benchmark and about 50 to 53 on Spider 2.0-Lite (Interfaze 52.9 self-reported; Claude Sonnet 5 50.6) [unverified: aggregator snapshots, mutually inconsistent] — [benchmarklist](https://benchmarklist.com/benchmarks/spider_2_0/); [Interfaze leaderboard](https://interfaze.ai/leaderboards/spider-2-lite)

### Inferences
- With a hybrid or strong dense first stage, blanket HyDE-style expansion is not worth its latency and carries real downside for queries naming entities the LLM has never seen (new dataset names, instrument acronyms, cohort identifiers), which are exactly the queries a dataset search engine gets. Safer variants: apply expansion only to the lexical leg; rewrite rather than answer; combine the original query with expansions using a weighted update; or expand only when first-pass results look weak.
- For multi-condition queries ("single-cell RNA-seq of mouse cortex after 2020 with open licence"), keep the whole query for retrieval, turn hard conditions into filters, and use the decomposed conditions at the reranking or judging stage, where each can be checked separately. This is both the academic finding and what Paper Finder does.
- Filter extraction should end in a lookup, not in the LLM's own string: generate the mention, retrieve candidate vocabulary entries lexically and semantically, and let the LLM (or exact match) choose among real entries or abstain. This matches the project's recent "institution names into exact institution filters" work.
- Text-to-SQL at about 83% on BIRD and under 55% on enterprise-scale Spider 2.0 is not reliable enough to expose raw generated SQL to end users of a faceted search; a narrow filter schema with validated values is a much easier problem than open SQL and should stay the interface.

### Gaps
- No public benchmark was found that measures natural-language-to-metadata-filter accuracy (precision and recall of extracted filters, over-inference rate) for dataset or scholarly search.
- No quantitative 2025 to 2026 accuracy figures were read for LLM entity linking to scientific vocabularies; the located papers were not opened.
- No study was found of intent-routing accuracy (structured vs free-text) in vertical search engines; evidence is from system descriptions.
- Official Spider 2.0 leaderboard not read directly.

## 7. Agentic and deep-research search

### Takeaway
Agent loops that search, read and re-query clearly beat one-shot retrieval on hard, multi-constraint or reasoning-heavy questions, but at 10 to 150 seconds and hundreds of thousands of tokens per query; and inside such loops the retriever and reranker still dominate the outcome, to the point that adding a reranker is a cheaper way to gain accuracy than adding agent reasoning. For simple lookups an agent adds cost and no benefit, so production systems route.

### Cited Findings

**BrowseComp-Plus (fixed 100,195-document corpus, 830 queries; ACL 2026)**

- Answer accuracy with BM25 vs Qwen3-Embedding-8B as the search tool: GPT-5 55.90% vs 70.12% (search calls 23.23 vs 21.74); o3 49.28% vs 63.49%; GPT-4.1 14.58% vs 35.42%; Claude Opus 4 15.54% vs 36.14%; Claude Sonnet 4 14.34% vs 36.75%; Gemini 2.5 Pro 19.04% vs 28.67%; gpt-oss-120B (high reasoning) 28.67% vs 42.89%; Qwen3-32B 3.49% vs 10.36%; Search-R1-32B 3.86% vs 10.36% — [arXiv 2508.06600](https://arxiv.org/html/2508.06600); [ACL Anthology](https://aclanthology.org/2026.acl-long.1023/)
- With oracle retrieval (all gold evidence supplied), GPT-4.1 reaches 93.49% and Qwen3-32B 83.25%, so retrieval, not reasoning, is the bottleneck. Retrieval-only quality on these queries is very low: BM25 nDCG@10 1.6 and Recall@1000 13.7; Qwen3-Embedding-8B nDCG@10 20.3 and Recall@1000 76.7; ReasonIR-8B 16.8 and 73.9 — [arXiv 2508.06600](https://arxiv.org/html/2508.06600)
- A Mixedbread-hosted leaderboard lists GPT-5 + Qwen3-Embed-8B at 71.69% (tested March 2026); a Baidu Baike entry claims 80% for an openJiuwen-based system in February 2026 [both unverified] — [Mixedbread evals](https://www.mixedbread.com/evals/browsecomp-plus); [Baidu Baike](https://baike.baidu.com/en/item/BrowseComp-Plus/6652937)
- A 2026 follow-up that projects the benchmark onto a larger, more realistic corpus reports lower accuracy for all models and argues the curated corpus makes retrieval artificially easy [unverified: search snippet] — [arXiv 2608.20317](https://arxiv.org/pdf/2608.20317)

**Reranking inside the agent loop ("Rerank Before You Reason", Findings of ACL 2026)**

- Setup: gpt-oss-20b and gpt-oss-120b agents; Qwen3-Embedding-8B retriever returning top-5 per search; listwise LLM reranker at depth 0, 10, 20 or 50 — [arXiv 2601.14224](https://arxiv.org/html/2601.14224v2)
- gpt-oss-120b, accuracy without reranking vs with depth-50 reranking: low reasoning 28.17% vs 42.65%; medium 40.43% vs 57.97%; high 51.20% vs 63.35%. Medium reasoning with depth-20 reranking (53.96%) beats high reasoning with no reranking (51.20%) at lower token cost and far lower latency (16.3 s vs 184.7 s per query). Run-to-run spread is about ±1.45 points — [arXiv 2601.14224](https://arxiv.org/html/2601.14224v2)
- One-shot retrieval quality: reranking top-50 raises nDCG@5 from 19.72 to 46.05. Search calls barely change with reranking (for example 11.22 to 10.16 at medium). Latency at medium reasoning: 9.0 s (no rerank), 16.3 s (depth 20), 60.0 s (depth 50) — [arXiv 2601.14224](https://arxiv.org/html/2601.14224v2)
- RubricRanker (arXiv 2608.03527, 2026) trains a reranker on "search rubrics" for deep-research agents and reports fewer search calls (2.9 vs 3.2 to 3.4 on one benchmark) [unverified: search snippet] — [arXiv 2608.03527](https://arxiv.org/pdf/2608.03527)

**Agentic retrieval as a ranking method (returns a ranked list, not an answer)**

- NVIDIA NeMo Retriever agentic pipeline (2026-03-13): ReAct loop with tools `think`, `retrieve(query, top_k)`, `final_results`; falls back to reciprocal rank fusion over all retrieval attempts when the step or context limit is hit. BRIGHT nDCG@10 50.90 with Claude Opus 4.5 vs 38.28 for the same embedder alone (11.8 retrieval calls, 148.2 s per query); with gpt-oss-120b 41.27 (4.5 calls, 92.8 s). ViDoRe v3: 69.22 agentic vs 64.36 dense (9.2 calls, 136.3 s per query, about 760K input and 6.3K output tokens per query); with gpt-oss-120b 66.38 (2.4 calls, 78.6 s) — [NVIDIA / Hugging Face blog](https://huggingface.co/blog/nvidia/nemo-retriever-agentic-retrieval)
- The authors position it for high-stakes complex queries only and note the frontier model matters much more on the reasoning-heavy benchmark (BRIGHT: -9.6 points with the open model) than on ViDoRe (-2.8) — [NVIDIA / Hugging Face blog](https://huggingface.co/blog/nvidia/nemo-retriever-agentic-retrieval)
- On the same BRIGHT leaderboard, non-agentic "rewrite once, then retrieve" systems score higher than the agent: INF-X-Retriever 63.4 and Mira 66.9 vs 50.9 — [BRIGHT leaderboard](https://brightbenchmark.github.io/)
- BRIGHT-Pro (ACL 2026) argues BRIGHT's narrow gold sets and retriever-in-isolation protocol miss what agents need (complementary evidence across rounds), adds multi-aspect gold evidence and an agentic evaluation protocol, and releases RTriever-4B (LoRA on Qwen3-Embedding-4B) — [arXiv 2605.04018](https://arxiv.org/abs/2605.04018)

**Cost and latency comparisons with fixed pipelines**

- AgenticRAG for enterprise knowledge bases (arXiv 2605.05538, 2026): 52.3K tokens per query vs 20.4K for single-shot search (2.6 times), with recall@1 of 49.6% vs 8.41% [unverified: search snippet] — [arXiv 2605.05538](https://arxiv.org/pdf/2605.05538)
- Blog-level estimates range from 2 to 10 times to about 36 times the per-query cost of single-shot RAG, with nearly 5 times the time to first token [unverified, origin unclear] — [m365.fm](https://www.m365.fm/blog/cost-latency-trade-offs-agentic-rag-vs-traditional-retrieval/); [seekora blog](https://seekora.ai/blog/agentic-retrieval-vs-single-shot-rag)
- Exa's published tiers illustrate the trade-off: instant search under 200 ms; "deep" 4 to 12 s at $12 per 1,000 requests; "deep-reasoning" 12 to 50 s at $15 per 1,000 [tier prices from a secondary source, unverified] — [Exa changelog](https://exa.ai/docs/changelog/instant-search-launch.md); [StartupHub](https://www.startuphub.ai/ai-news/artificial-intelligence/2026/exa-deep-search-agents-get-smarter)
- Ai2 Paper Finder: fast mode (no reformulation, no iteration) finds a perfectly relevant paper for 85% of LitSearch queries and a highly relevant one for 97%; exhaustive mode (reformulations, citation following, iterative rounds, 2 to 3 minutes) reaches 89% and 98% — [Ai2 Paper Finder blog](https://allenai.org/blog/paper-finder)

**TREC 2025**

- TREC 2025 RAG track (105 long multi-sentence "narrative" queries on MS MARCO V2.1; 46 retrieval runs): top retrieval runs were `4method_merge` (UTokyo; nDCG@30 0.6934, nDCG@100 0.6134) and `lucerank` (0.6805), both labelled "generation-in-the-loop" pipelines, ahead of a multi-stage pointwise pipeline `hltcoe-searcher` (0.6565) — [TREC 2025 RAG overview, arXiv 2603.09891](https://arxiv.org/html/2603.09891v1)
- End-to-end, an agentic system (`LAS-agentic-RAG-agent`, strict vital nugget score 0.53) did not beat simpler retrieve-rerank-generate runs (UTokyo 0.55; organisers' Qwen3-reranked baseline 0.54) — [TREC 2025 RAG overview](https://arxiv.org/html/2603.09891v1)
- TREC 2025 RAGTIME: the best long-report run was `hltime-gpt5.searcher` (Auto-ARGUE F1 0.694), but on short multilingual reports the organisers' plain `extractive_rag` baseline was top (F1 0.562); citation support is "largely solved", nugget coverage is not (human-assessed coverage peaks at 0.227) — [RAGTIME overview, arXiv 2602.10024](https://arxiv.org/html/2602.10024)

**BrowseComp (open web)**

- OpenAI's Deep Research scored 51.5% at the benchmark's release (2025). Aggregator leaderboards in 2026 list frontier models at 84 to 92% (for example GPT-5.5 Pro 90.1% in mid-2026) and describe the benchmark as near saturation; a vendor (Parallel) reports 94% for its own deep-research tier [all unverified: aggregators and vendor pages; several model names could not be cross-checked] — [BenchLM](https://www.benchlm.ai/benchmarks/browsecomp); [Parallel](https://parallel.ai/articles/browsecomp-benchmark)
- Perplexity's own evaluation of search APIs feeding one agent: BrowseComp 0.371 (Perplexity), 0.348 (SERP-based), 0.265 (Exa), 0.221 (Brave), showing the search backend alone moves agent accuracy by 15 points (vendor) — [Perplexity blog](https://www.perplexity.ai/hub/blog/architecting-and-evaluating-an-ai-first-search-api)

### Inferences
- When an agent loop beats a fixed pipeline: questions whose relevant items cannot be reached by similarity to the query text (multi-constraint, multi-hop, "find a dataset that would let me test X"), where each round reveals vocabulary for the next. When it does not: head queries, known-item lookups, topical queries where the first-stage recall is already high. The Paper Finder numbers (85 to 89%, 97 to 98%) show how small the gain from iteration is when the fast pipeline is already good.
- Order of investment suggested by the evidence: (1) first-stage recall, (2) reranking depth, (3) query rewriting, and only then (4) an agent loop. A reranker at depth 20 to 50 bought more accuracy than tripling agent reasoning.
- Cost check on the NVIDIA figures, my own arithmetic assuming Opus 4.5 list prices of $5 per million input tokens and $25 per million output tokens (prices from memory, not verified here): 760K input and 6.3K output tokens is about $3.96 per query without caching. A third-party estimate of $11.90 per query appears to rest on garbled prices. Either way this is three to four orders of magnitude above a rerank API call.
- A bounded "deep" mode (one LLM rewrite or 2 to 3 searches, RRF over all attempts, one rerank) captures the documented pattern at seconds rather than minutes, and is the tier most production systems expose between instant search and full deep research.
- Agentic search benefits from a tool that is itself good: the same agent gains 14 to 22 points just from swapping BM25 for a strong embedder. If the search engine is exposed to external agents (for example as an MCP tool), ordinary retrieval quality is what those agents will feel.

### Gaps
- No controlled 2026 study was found that compares an agent loop with a tuned retrieve-then-rerank pipeline at matched cost on a scholarly or dataset-search task.
- The BrowseComp-Plus paper's reranker appendix could not be read; one snippet (35.42% to 43.61% accuracy with search calls rising from 8.67 to 10.03) could not be tied to a configuration.
- The TREC 2025 RAG overview does not describe the "generation-in-the-loop" retrieval pipelines in detail.
- A claim that an agentic loop is Pareto-dominated by budgeted reranking, attributed in a search summary to BoundaryMORPH (arXiv 2609.27213), is not in that paper's abstract and could not be confirmed.
- Current official BrowseComp and BrowseComp-Plus leaderboards were not read directly.

## 8. Generative retrieval and other alternatives (DSI, semantic IDs)

### Takeaway
Nothing published in 2025 to 2026 makes generative retrieval attractive for a small text corpus: active work is concentrated in recommender and e-commerce systems at industrial scale, the academic line is still sorting out reproducibility on a roughly 110K-document benchmark, and the method requires retraining the model to add documents. Dense plus lexical retrieval with reranking remains the practical choice.

### Cited Findings
- ReDSI (arXiv 2609.08860, 2026-09): first open-source differentiable-search-index implementation supporting all three original identifier types; T5-Base reaches Hits@1 of about 62 to 63% on NQ320K variants (about 109K documents). Atomic identifiers (one token per document) beat naive and semantic identifiers at every scale tested (a 44M model with atomic IDs gets MRR@10 62.2 vs 60.1 and 59.7 for 220M models with naive and semantic IDs) and train far faster (6.8 hours vs still improving after 74.5 hours). Constrained decoding gives no consistent gain over post-filtering. The authors say earlier DSI baselines are not comparable with each other and that scalability of atomic IDs to millions of documents is untested — [arXiv 2609.08860](https://arxiv.org/html/2609.08860v1)
- 2026 semantic-ID work on the same benchmark reports NQ320K Recall@1 moving from 55.8% to 59.3% by evolving the ID construction [unverified: search snippet] — [awesomepapers entry for arXiv 2610.28568](https://awesomepapers.io/information-retrieval/papers/2610.28568)
- Recent applied papers are about e-commerce search and recommendation (semantic cluster IDs with RL; category-tree identifiers; semantic-ID staleness in recommenders) [unverified: titles and snippets] — [arXiv 2605.14434](https://arxiv.org/pdf/2605.14434); [arXiv 2511.01461](https://arxiv.org/pdf/2511.01461); [arXiv 2604.13273](https://arxiv.org/pdf/2604.13273)
- Earlier analysis (2023, baseline) argues generative retrieval can be viewed as a form of dense retrieval — [arXiv 2306.11397](https://arxiv.org/pdf/2306.11397)

### Inferences
- The best-performing DSI variant (atomic IDs) is in effect a learned classifier over documents, with one output per document; it offers no advantage over an embedding index for a corpus that changes, and every corpus update means further training.
- More relevant "alternatives" for a small corpus, all seen in the systems above, are cheap index-side enrichment (LLM-written profiles or summaries per record), late-interaction or multi-vector retrieval, and fusion of several first-stage retrievers; the survey of reasoning-intensive retrieval points to offline index enrichment as a way to avoid repeated online LLM calls ([arXiv 2605.00063](https://arxiv.org/html/2605.00063)).

### Gaps
- No 2025 to 2026 controlled comparison of generative retrieval against dense retrieval across corpus sizes was found.
- No evidence was found of generative retrieval deployed for scholarly or dataset search.

## 9. What production search systems have published about LLMs in ranking

### Takeaway
Public detail is thin, but the disclosed designs converge: hybrid lexical plus semantic candidate generation, a cheap scorer, then a cross-encoder or LLM relevance judge; an LLM in front that analyses the query into intent, metadata constraints and several reformulations (fan-out) only when the query warrants it; and LLM judgements used offline as training and evaluation signal. Scholarly tools add per-criterion LLM relevance judging with a shown rationale, and citation chasing.

### Cited Findings
- Perplexity Search API (blog, 2025-09-25): hybrid lexical and semantic candidate generation prioritising recall; heuristic prefilters; staged ranking with lexical and embedding scorers first and cross-encoder rerankers last; scoring at document and sub-document (span) level, so the smallest useful unit is returned; ranking and embedding models trained on LLM-based evaluations and live user feedback; an LLM-driven loop that grades parsing output for completeness and quality and proposes parser-rule changes. Reported latency p50 358 ms and p95 763 ms (vs Exa p50 1,375 ms, Brave 513 ms); 200 million queries per day; over 200 billion URLs. Self-reported scores: SimpleQA 0.930, FRAMES 0.453, BrowseComp 0.371, HLE 0.288 — [Perplexity blog](https://www.perplexity.ai/hub/blog/architecting-and-evaluating-an-ai-first-search-api)
- Perplexity (September 2026) described a three-layer serving stack for embedding and ranking models (request preparation, batching, model execution) without production benchmarks [unverified: paywalled secondary article; primary source not located] — [RuntimeWire](https://runtimewire.com/article/perplexity-ivy-tulip-rose-embedding-ranking-serving-stack)
- Google AI Mode "query fan-out" (2025): Google's description is "breaking down your question into subtopics and issuing a multitude of queries simultaneously on your behalf"; it is used in AI Mode, Deep Search and some AI Overviews; simple queries bypass it; follow-up waves of sub-queries can be issued when gaps remain; Google does not disclose the number of sub-queries or show them to the user [secondary reporting of Google statements and interviews] — [Search Engine Journal](https://www.searchenginejournal.com/query-fan-out-technique-in-ai-mode-new-details-from-google/); [Aleyda Solis](https://www.aleydasolis.com/en/ai-search/google-query-fan-out/)
- Google Scholar Labs (announced 2025-11-18): analyses the question "to identify its key topics, aspects and relationships", searches Scholar for all of them, evaluates the results to find papers that answer the overall question, and shows a short explanation of why each paper is relevant; returns a ranked list, not a synthesised answer; the relevance-judging method is not disclosed; reviewers note the absence of citation-count-style filters — [Google blog](https://blog.google/outreach-initiatives/education/google-scholar-labs/); [Aaron Tay review](https://aarontay.substack.com/p/scholar-labs-early-review-google)
- Ai2 Asta Paper Finder (2025; open-source frozen snapshot released): LLM query analyser and planner with four flows; several LLM reformulations sent to three dense indices plus the Semantic Scholar keyword API; papers cited by many retrieved snippets are added; forward and backward citation tracking from the best hits; an LLM judges each candidate (title, abstract, matching snippets) against separately scored sub-criteria; a batched multi-armed bandit learns per query which candidate source is yielding relevant items and samples from it preferentially, reducing LLM judging calls; rounds stop on enough highly relevant items or too many scanned — [Ai2 Paper Finder blog](https://allenai.org/blog/paper-finder)
- Paper Finder results: on LitSearch searched against several million Semantic Scholar papers, 89% of queries get a perfectly relevant paper and 98% a highly relevant one (fast mode 85% and 97%); in AstaBench it scores over double a ReAct agent on PaperFindingBench — [Ai2 Paper Finder blog](https://allenai.org/blog/paper-finder); [AstaBench blog](https://allenai.org/blog/astabench); [AstaBench paper, arXiv 2510.21652](https://arxiv.org/pdf/2510.21652)
- Elicit's documented methodology: embedding-based semantic retrieval, then a transformer relevance classifier scores candidates, the top 500 go forward, then screening against inclusion and exclusion criteria — [Elicit support article](https://support.elicit.com/en/articles/14757952-citing-elicit-search-methodology-and-using-elicit-s-content-in-your-own-work)
- Undermind (third-party description): blends keyword and semantic search with citation chaining, sends candidates to an LLM for a relevance decision, evaluates about 150 results per search on average; the model used is undisclosed [unverified: commentary, not vendor documentation] — [Aaron Tay comparison](https://aarontay.substack.com/p/google-scholar-vs-other-ai-search-tools)
- Consensus (third-party description): reranks by query relevance and "research strength"; corpus not publicly disclosed [unverified] — [Aaron Tay deep dive](https://aarontay.substack.com/p/a-2025-deep-dive-of-consensus-promises)
- Exa: proprietary neural search; "Instant" tier under 200 ms (the changelog also says under 150 ms [conflict within the source]); "Deep" combines instant search with LLM reasoning — [Exa changelog](https://exa.ai/docs/changelog/instant-search-launch.md); [StartupHub](https://www.startuphub.ai/ai-news/artificial-intelligence/2026/exa-deep-search-agents-get-smarter)
- OpenAI Deep Research: 51.5% on BrowseComp at release; OpenAI notes the model was trained on data that teaches BrowseComp-style tasks [unverified: secondary summary] — [Parallel summary](https://parallel.ai/articles/browsecomp-benchmark)
- Shared-task practice mirrors production: the best TREC 2025 retrieval runs fuse several first-stage retrievers and rerank with Qwen3-family models, and LLM assessors are now used for evaluation because they track human system rankings well even though per-document agreement is low — [RAGTIME overview](https://arxiv.org/html/2602.10024); [TREC 2025 RAG overview](https://arxiv.org/html/2603.09891v1)

### Inferences
- Techniques that transfer to a small vertical engine, in rough order of evidence: (1) a query analyser that separates known-item intent, metadata constraints, semantic criteria and qualifiers, and routes accordingly; (2) per-criterion relevance judging with a short displayed rationale and graded labels; (3) conditional fan-out, with several reformulations fused by RRF only for complex queries; (4) following explicit links between records (citations for papers; for datasets, the papers, repositories or collections that reference them) to add candidates the text match misses; (5) LLM judgements logged as training data for cheaper rankers and as the evaluation signal; (6) retrieving and judging at sub-document granularity when records are long.
- The bandit over candidate sources in Paper Finder is a cheap way to cap LLM judging cost when several retrieval legs exist: spend judging calls on whichever leg is producing relevant items for this query.
- None of the large systems describe a general frontier LLM reordering the whole candidate list at query time for ordinary queries; LLM calls appear at query analysis, at relevance judging of a bounded candidate set in "deep" modes, and offline.

### Gaps
- No primary technical description was found for Exa's ranking models, Semantic Scholar's current ranker, Consensus, Undermind, Bing or OpenAI's search stack in 2025 to 2026; what exists is marketing text or third-party commentary.
- Google has not published the fan-out mechanism beyond the one-sentence description and patents interpreted by SEO writers.
- The promised detailed Paper Finder technical report and the judging model it uses were not located.
- Elicit's corpus size, candidate counts before the top-500 cut and whether screening uses an LLM are not stated in the cited article.
