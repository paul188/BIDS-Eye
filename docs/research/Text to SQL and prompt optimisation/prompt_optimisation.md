# Automatic prompt optimisation and small-data tuning for two-stage LLM pipelines (2023 to Nov 2026)

Scope note: newest evidence first within each section. Numbers are given with task, base model and baseline where the source states them. "Vendor/blog" marks claims that are not peer-reviewed. Several 2026 items are arXiv preprints, not yet peer-reviewed. Some numbers came from search-result summaries and were not checked against the full paper text; those are marked "(summary, not verified against full text)".

## 1. Optimisers (DSPy MIPROv2 / BootstrapFewShot / COPRO / SIMBA, GEPA, TextGrad, OPRO, APE, PromptBreeder, ProTeGi, EvoPrompt): reported gains, tasks, data sizes, cost, head-to-head

### Takeaway
Gains in the original papers are real but task-dependent: +4 to +13 points is typical on QA, classification and reasoning, and the largest claims (+25 to +50%) come from BBH-style tasks with weak seed prompts. Independent and critical studies from 2024 to 2026 find that with strong modern models and small training sets (20 to 30 examples), optimisers often fail to beat a good hand-written prompt (49% of runs below zero-shot in one study), and GEPA overfit a 30-example train set badly in one study. GEPA (ICLR 2026 Oral) is currently the strongest published optimiser, beating MIPROv2 by over 10% and GRPO by 6% on average, with far fewer rollouts.

### Cited Findings
**GEPA (Agrawal et al., arXiv Jul 2025, v2 Feb 2026, ICLR 2026 Oral)**
- GEPA reflects in natural language on sampled trajectories (reasoning, tool calls, outputs), proposes prompt edits, and combines lessons from the Pareto frontier of its own attempts. Across six tasks it beats GRPO (RL fine-tuning) by 6% on average and up to 20%, with up to 35x fewer rollouts. It beats MIPROv2 by over 10%, including +12% on AIME-2025. — [arXiv abs 2507.19457](https://arxiv.org/abs/2507.19457)
- Main task model: Qwen3 8B. On IFBench, GEPA scores 38.61% test vs GRPO 35.88%. GEPA reaches its best test score after 678 rollouts; GRPO uses 24,000. On AIME-2025, GRPO (38.00) beats GEPA (32.00). — [alphaXiv overview](https://www.alphaxiv.org/overview/2507.19457v2) (summary, not verified against full text)
- Ablation of candidate selection (4 tasks, Qwen3 8B), aggregate gain over baseline: Pareto-based selection +12.44 points; always picking the best candidate +6.05; beam search +5.11. — [alphaXiv overview](https://www.alphaxiv.org/overview/2507.19457v2) (summary)
- GEPA prompts are reported up to 9.2x shorter than MIPROv2's. — secondary review via [search summary of GEPA reviews](https://liner.com/review/gepa-reflective-prompt-evolution-can-outperform-reinforcement-learning) (secondary; not checked)
- DSPy implementation: the trainset drives reflective mutations and the valset tracks Pareto scores (valset defaults to trainset). `auto` = light/medium/heavy maps to 6/12/18 candidates, and the metric-call budget is derived from valset size; `max_full_evals` gives max_metric_calls = max_full_evals × (|train| + |val|). The docs recommend a stronger reflection LM than the task LM. With gpt-4o reflecting and gpt-4o-mini executing, reflection often costs more than evaluation. — [DSPy GEPA API docs](https://dspy.ai/api/optimizers/GEPA/overview/); [DSPy GEPA in depth](https://dspy.ai/diving-deeper/gepa-in-depth/)

**MIPRO / MIPROv2 (Opsahl-Ong et al., EMNLP 2024)**
- Jointly optimises instructions and few-shot demonstrations per module, using a Bayesian (TPE) surrogate over minibatch evaluations. It beat baseline optimisers on 5 of 7 multi-stage programs, by up to 13% accuracy. Task model: Llama-3-8B. Proposer: GPT-3.5, or GPT-4 for some tasks. — [arXiv 2406.11695](https://arxiv.org/abs/2406.11695); [EMNLP 2024 PDF](https://aclanthology.org/2024.emnlp-main.525.pdf)
- Data sizes: HotPotQA 500 train / 500 dev / 2,000 test; HoVer 500/500/1,520; ScoNe 500/500/1,200; HotPotQA-Conditional 500/200/200; Iris 75 train / 75 test; Heart Disease 120/183. Budget: 20 to 50 full-evaluation trials (about 300 minibatch trials for HotPotQA and ScoNe). 5 runs per method; Wilcoxon signed-rank tests. — [arXiv 2406.11695v2 HTML](https://arxiv.org/html/2406.11695v2)
- Test results (Llama-3-8B): ScoNe: instruction-only (0-shot MIPRO) 71.5, demos-only (Bootstrap RS) 75.4, MIPRO 79.4. HotPotQA: 36.8 / 45.8 / 46.4. HoVer Recall@21: 33.1 / 37.2 / 39.0. HotPotQA-Conditional: 14.6 / 10.4 / 23.3. Iris-Typo: 56.7 / 58.7 / 68.7. Heart Disease: 25.8 / 79.2 / 74.2. Iris: 36.4 / 94.1 / 88.6. MIPRO lost to demos-only on Heart Disease and Iris. — [arXiv 2406.11695v2 HTML](https://arxiv.org/html/2406.11695v2)
- Train/test gap example: MIPRO scores 98.4 on Iris train and 88.6 on test. Variance across sampled demo sets is high. — [arXiv 2406.11695v2 HTML](https://arxiv.org/html/2406.11695v2)

**TextGrad (Yuksekgonul et al., Jun 2024)**
- Backpropagates LLM-written textual feedback to the components of a compound system. Zero-shot GPT-4o on GPQA rose from 51% to 55%; one summary says this used 3 iterations plus majority voting. LeetCode-Hard improved by 20% relative. — [arXiv 2406.07496](https://arxiv.org/abs/2406.07496); [Stanford HAI](https://hai.stanford.edu/news/textgrad-autograd-text)
- Absolute LeetCode-Hard numbers conflict between secondary sources (23% to 36%, vs a ~30% baseline). A claim that TextGrad was published in Nature could not be confirmed in this session. — [morphllm summary](https://www.morphllm.com/textgrad) (secondary)

**OPRO, EvoPrompt, ProTeGi, APE, PromptBreeder (2023-era)**
- OPRO (Yang et al., Google DeepMind) uses an LLM as the optimiser over a scored history of prompts. The paper reports optimised prompts beating human-designed prompts by up to 8% on GSM8K and up to 50% on Big-Bench Hard tasks. OPRO's authors also report that EvoPrompt degraded GSM8K performance without good task-specific seed prompts. — [arXiv 2309.03409](https://arxiv.org/pdf/2309.03409)
- EvoPrompt (Guo et al., ICLR 2024) runs GA/DE evolution with LLM operators. The paper reports beating human prompts and APE in its own re-implementation (Alpaca-7b, GPT-3.5). These comparisons are self-reported. — [arXiv 2309.08532](https://arxiv.org/pdf/2309.08532)
- Unified re-implementation ("Are LLMs Good Prompt Optimizers?", 2024): a simple iterative APE was competitive with reflection-based methods and generally beat OPRO. The authors read this as evidence that the optimiser LLM struggles to tell what makes a prompt better. — [arXiv 2402.02101](https://arxiv.org/pdf/2402.02101)
- Cost-aware comparison (2025): ProTeGi gave the best performance and lower API cost than OPRO, but took longer to run. — [arXiv 2507.15884](https://arxiv.org/pdf/2507.15884) (search snippet)
- Exact headline numbers for PromptBreeder and APE were not verified in this session (see Gaps).

**Critical / replication studies (newest first)**
- MAGE (Singh, arXiv Jul 2026, single author, preprint). Setup: gpt-4o-mini at temperature 0, N_train = 30, N_test = 50, 5 seeds.
  - GSM8K-Hard: the unoptimised seed prompt scores 62.4 ± 2.7%, but GEPA-optimised prompts score 34.0 ± 7.0% (a −28.4-point regression). The author attributes this to overfitting on 30 training examples, each worth 3.3% of the signal, where clustered failures pull the prompt toward a narrow strategy.
  - OPRO returned the seed prompt unchanged on every seed. Self-Refine first dropped train accuracy from 33.3% to 16.7%, then reverted.
  - DSPy MIPROv2 + CoT: 71.1% before optimisation, 68.9 ± 11.3% after (−2.2). A fixed hand-written "CoT-math" prompt scored 70.0 ± 2.5% at zero optimisation cost.
  - Conclusion: with N_train ≤ 30, "scaffold choice dominates optimizer choice". The author recommends at least 5 seeds and reporting mean ± std.
  - On Llama 3.1 8B (N_train = 12, N_test = 30), GEPA and MAGE converged to the identical prompt on one seed, and the remaining differences were consistent with sampling noise. Total API cost was under $2.
  - [arXiv 2607.11944](https://arxiv.org/pdf/2607.11944)
- "Prompt Optimization Is a Coin Flip" (Zhang et al., AWS GenAI Innovation Center + HSBC, arXiv v2 May 2026). Setup: APE, OPRO, EvoPrompt, PromptBreeder, a DSPy-style bootstrap and the authors' PROSE, run on Claude Haiku 4.5 and Amazon Nova Lite, with 20 training questions, 100 held-out test questions, 3 repeats, and a Claude Sonnet 4.6 judge (0 to 100).
  - Of 72 Haiku runs, 49% scored below zero-shot (binomial p = 0.91).
  - Best gains over zero-shot (Haiku): HelpSteer2 +6.8 (68.0 → 74.8); Feedback-Bench +1.1; WildBench +0.7; XSum +0.6.
  - On Nova Lite, 14 of 24 method × task means fell below zero-shot.
  - Iterative methods showed train-test gaps of up to +5.6 points; non-iterative APE showed none.
  - Proposed diagnosis: optimisation helps when the task has "exploitable output structure", meaning a format the model can produce but does not default to.
  - [arXiv 2604.14585](https://arxiv.org/html/2604.14585)
- The DSPy docs list COPRO (coordinate-ascent instruction search), SIMBA (stochastic minibatch self-reflection) and BootstrapFinetune as optimisers. No peer-reviewed head-to-head numbers for SIMBA or COPRO were found (see Gaps). — [DSPy GEPA API docs](https://dspy.ai/api/optimizers/GEPA/overview/)

**Text-to-SQL specifically (all vendor/blog)**
- Agentics Labs (blog): GEPA via DSPy raised a text-to-SQL agent on their own dataset from 5.7% (simple baseline prompt) to over 41%. The blog also cites Databricks saying prompt optimisation can match SFT gains at about 20% lower serving cost. This is a vendor blog with a weak baseline. — [Amity/Agentics Labs blog](https://www.amity.co/ai-labs/gepa-text-to-sql)
- Fireworks AI (blog): GEPA on Text2SQL with DeepSeek V3 gave about +10% test accuracy. On a synthetic OpenFlights-style database, accuracy went from 26.7% to 43.3% with GEPA, and to 51.6% with GEPA plus reinforcement fine-tuning. Vendor blog; self-built evals. — [Fireworks blog](https://fireworks.ai/blog/self-improving-agent); [Fireworks eval-protocol](https://fireworks.ai/blog/self-improving-agents-eval-protocol)
- Academic: "Effectiveness of Prompt Optimization in NL2SQL Systems" (Megagon/Adobe, May 2025) proposes a Proposer + SQL-generator loop on BIRD-MULTI, which adds an execution-latency objective. — [arXiv 2505.20591](https://arxiv.org/html/2505.20591v1)

### Inferences
- The papers with big gains (MIPRO, GEPA) used 100 to 500 training examples, an 8B task model and fairly weak seeds. BIDS-Eye has a frontier-class model (probably), a heavily hand-tuned seed, and 70 gold plus ~167 dev questions. That setting is closer to MAGE and "Coin Flip", where gains shrink to noise or turn negative. Realistic expectations are a few points, not double digits, and the gain must be confirmed on held-out data.
- GEPA is the best fit if anything is run, because it consumes textual feedback such as SQL errors, missing dataset IDs, and the diff between the extracted intent and the gold answer. Its Pareto selection also resists collapsing onto a few failure clusters. The MAGE result shows it can still overfit at N ≈ 30, so give it the larger dev pool (~167) as trainset and a separate valset.
- Rough budget: a GEPA "light" run with ~100 train + ~70 val questions on a 2-stage pipeline is several full-eval equivalents, i.e. likely 1,000 to 3,000 task-LM calls plus tens of reflection calls. That is about 5 to 15× one current full run, so tolerable.

### Gaps
- Per-task train/val/test sizes and baseline/MIPROv2/GEPA scores for each GEPA task (HotpotQA, HoVer, IFBench, PUPA, etc.) were not retrieved from the full paper. The arXiv HTML fetch timed out.
- No peer-reviewed numbers were found for DSPy SIMBA or COPRO; they are documented only in DSPy materials.
- Exact headline numbers for APE (2022/ICLR 2023) and PromptBreeder (2023) were not re-verified in this session.
- No peer-reviewed GEPA or MIPROv2 result on BIRD or Spider was found. The text-to-SQL evidence is vendor-only.

## 2. Optimising multi-stage pipelines: credit assignment; intermediate vs end metric

### Takeaway
MIPRO handles credit assignment by searching jointly over per-module candidates with a surrogate model. The authors found that greedy one-module-at-a-time search was no better and cost more. "Coin Flip" (2026) found no interaction between two agents' prompts, so optimising each stage independently matched joint optimisation. No source compared directly an intermediate-stage metric against an end-to-end metric.

### Cited Findings
- MIPRO tried three credit-assignment strategies. Greedy single-stage changes were no more effective and much more costly, so they were dropped. A surrogate (Optuna TPE over instruction × demo choices per module) was kept. History-based assignment (OPRO-style, where the proposer infers credit from scored history) was kept only at module level; program-level and "CA-OPRO" variants were dropped for complexity without clear gains. — [arXiv 2406.11695v2](https://arxiv.org/html/2406.11695v2)
- MIPRO only needs the program, an end metric and training inputs; it does not need labels for intermediate modules. Bootstrapped demos for each module come from traces of runs that scored well on the end metric. — [arXiv 2406.11695](https://arxiv.org/abs/2406.11695)
- GEPA reads module-level inputs and outputs from execution traces and can use textual feedback from the metric. It also has a "system-aware merge" that combines modules from different lineages on the Pareto front; merge results were described as mixed. — [alphaXiv overview](https://www.alphaxiv.org/overview/2507.19457v2); [DSPy GEPA in depth](https://dspy.ai/diving-deeper/gepa-in-depth/)
- "Coin Flip" ran a 10×10 grid over prompts for agent A and agent B in 2-agent pipelines (HotpotQA, MBPP, XSum; 30 questions):
  - The A×B interaction was never significant (all F < 1.0, p > 0.52).
  - Joint and independent optima differed by 0.0 to 3.3 points, and budget-matched simulations showed independent search matched joint search.
  - The main effects identify the bottleneck agent, and which agent it is depends on the model.
  - Recommendation: run this ANOVA grid (about $80, one day) before choosing joint optimisation, and a cheap "headroom test" (10 to 20 candidate prompts; if the best is less than ~2 points above zero-shot, do not bother).
  - [arXiv 2604.14585](https://arxiv.org/html/2604.14585)
- MAGE: when several stochastic optimisation components are combined in a closed loop, their variance is not additive ("coupling effect"). Reporting only the mean is misleading. — [arXiv 2607.11944](https://arxiv.org/pdf/2607.11944)

### Inferences
- In BIDS-Eye, stage 1 (structured intent) has a natural intermediate label: the intent the gold answer implies, such as modality, task, and population filters. An intermediate metric gives much denser, lower-variance signal than end recall/precision over dataset lists. It also isolates stage 1 from SQL-stage noise.
- Practical scheme: (a) build a per-field intent-accuracy metric for stage 1 and optimise it on dev; (b) freeze stage 1 and optimise stage 2 on end metrics; (c) always accept a change only if the end metric on held-out data does not regress. This follows the "independent is sufficient" finding but guards against proxy mis-specification.
- GEPA's textual-feedback metric fits this well. The feedback string can name which stage was wrong, e.g. "intent missed population=children" vs "SQL dropped the join on participants".

### Gaps
- No controlled study was found that compares intermediate-stage metrics against end-to-end metrics for prompt optimisation. The recommendation above is inference.
- The "Coin Flip" coupling result used 30 questions and LLM-judge scores on generic tasks. Whether it holds for a tightly coupled intent→SQL pipeline, where stage 2 consumes stage 1's schema-shaped output, is untested.

## 3. Overfitting and selection bias with small dev sets; variance; statistical tests

### Takeaway
At N ≈ 20 to 50, single-seed optimiser results are mostly noise. Train-test gaps of 5 to 28 points have been reported. Use a held-out set the optimiser never sees, repeated runs (≥3 to 5), and paired, question-level tests (paired bootstrap or permutation). Paired standard errors are about one-third of unpaired ones.

### Cited Findings
- MAGE: GEPA with N_train = 30 regressed from 62.4% (seed) to 34.0% on 50 held-out questions. 5-seed std was ±7.0% for GEPA and ±11.3% for MIPROv2 + CoT. A single variable (candidate pool size 3 → 5) raised the mean by 21.6 points while multiplying variance 3.7×. Recommendation: at least 5 seeds, report mean ± std, and use a one-sided bootstrap with 10,000 resamples (Berg-Kirkpatrick et al. 2012). — [arXiv 2607.11944](https://arxiv.org/pdf/2607.11944)
- "Coin Flip": iterative optimisers had train-test gaps of up to +5.6 points; non-iterative APE had none. Results were 20 train / 100 test, 3 repeats. — [arXiv 2604.14585](https://arxiv.org/html/2604.14585)
- SPO (Findings of EMNLP 2025): too few samples lead to overfitting in prompt optimisation, and more iterations can cause question-specific overfitting that degrades overall performance. — [ACL Anthology 2025.findings-emnlp.479](https://aclanthology.org/2025.findings-emnlp.479.pdf) (search snippet)
- Hyperband prompt-selection paper (Dec 2024): small random validation subsets inflate the variance of the validation estimate, which leads to wrong selection decisions and poor test generalisation. — [arXiv 2412.07820](https://arxiv.org/pdf/2412.07820) (search snippet)
- Contrary result: a contrastive-prompt optimiser reported no train/validation bias-variance trade-off and no clear overfitting in its setup. — [arXiv 2409.15199](https://arxiv.org/pdf/2409.15199) (search snippet)
- MIPRO used 5 runs per method and Wilcoxon signed-rank tests at p < .05. It reports high variance across sampled demo sets. — [arXiv 2406.11695v2](https://arxiv.org/html/2406.11695v2)
- "Measuring all the noises of LLM evals" (Sida Wang, Meta FAIR, Dec 2025): paired standard errors are roughly one-third of unpaired ones, and the paired bootstrap gives meaningful error bars. Pairing against a fixed leaderboard baseline is criticised as not generally meaningful. — [arXiv 2512.21326](https://arxiv.org/pdf/2512.21326)
- Anthropic's "Adding Error Bars to Evals" (Miller, Nov 2024) recommends inference on question-level paired differences rather than on population summary statistics, plus clustered standard errors and resampling answers to reduce within-question variance. This was reached only secondhand in this session. — [arXiv 2411.00640](https://arxiv.org/abs/2411.00640); [secondary summary](https://futureagi.com/blog/statistical-significance-llm-evals/)
- Example of combining repeats with paired tests: a medical LLM benchmark averaged 3 runs per model, then used a paired bootstrap with Holm-Bonferroni correction. — [arXiv 2507.23486](https://arxiv.org/pdf/2507.23486)
- Tooling: `abeval` provides paired sign-flip permutation, paired t, McNemar and Wilson intervals. — [GitHub abeval](https://github.com/mohammadi-hadi/abeval)

### Inferences
- Arithmetic for BIDS-Eye. These numbers treat per-question recall as roughly a proportion; this is my inference, not a sourced figure.
  - With 70 gold questions, one question moves the macro mean by about 1.4 points.
  - The binomial-style SE of a ~0.6 score is about √(0.6·0.4/70) ≈ 5.9 points for one run.
  - A paired comparison of two variants on the same 70 questions will usually have a much smaller SE, around 2 to 3 points if one-third-ish holds, but that depends on correlation.
  - Under this rough model, reliably detecting differences below ~4 to 5 points needs pooling 70 gold + 60 held-out + repeats.
- Recommended protocol:
  1. Freeze the 60 old held-out questions plus a random ~20 of the 70 gold as a lockbox. Evaluate on it only at the end of a cycle.
  2. Optimise (GEPA trainset) on the ~167 dev questions plus ~50 gold. Use the remaining gold as GEPA valset for Pareto selection.
  3. Run each final candidate 3× on the lockbox and the baseline 3× too. Average per question across repeats, then run a paired bootstrap or sign-flip permutation on per-question differences.
  4. Treat a gain as real only if the 95% CI excludes 0 and the gain holds on both gold and old held-out questions.
- Hand-patching after each failure is itself selection on the gold set. The ~68% recall is likely already optimistic for unseen requests. Collecting fresh real requests (from query_log) for a new lockbox is the cleanest fix.

### Gaps
- No source gave a validated minimum N for when reflective optimisers reliably beat a strong hand-written prompt. MAGE flags this explicitly as open, at N_train = 30 vs higher.
- No study was found that quantifies run-to-run variance of optimisers specifically on text-to-SQL.

## 4. Prompt length / instruction bloat

### Takeaway
Instruction-following degrades as the number of simultaneous constraints grows, and reasoning degrades with input length well below the context limit. One study found the drop at ~3,000 tokens. Middle-positioned information is used worse. Optimisers such as GEPA tend to produce shorter prompts than MIPROv2. No study was found that directly measures "pruning hand-added rules" in a production prompt.

### Cited Findings
- IFScale ("How Many Instructions Can LLMs Follow at Once?", NeurIPS 2025): 500 keyword-inclusion instructions in a report-writing task, tested at densities from 10 to 500 on 20 models from 7 providers, 5 seeds each.
  - Even the best frontier models reached only about 68% accuracy at 500 instructions.
  - Model size and reasoning ability correlate with 3 distinct degradation patterns.
  - Models show a bias toward earlier instructions.
  - [arXiv 2507.11538](https://arxiv.org/abs/2507.11538); [NeurIPS 2025](https://neurips.cc/virtual/2025/122417)
- "When Instructions Multiply" (Harada et al., Sep 2025) coins the "curse of instructions". On ManyIFEval (up to 10 instructions) and StyleMBPP (up to 6), the probability of satisfying all constraints falls sharply as instruction count rises, across 10 LLMs. A logistic model on instruction count predicts performance with about 10% error. — [arXiv 2509.21051](https://arxiv.org/pdf/2509.21051)
- Vendor blog (Arize, 2026): frontier models a year earlier lost track around 200 to 300 simultaneous constraints; now some hold up near 2,000. Not peer-reviewed. — [Arize blog](https://arize.com/blog/llm-instruction-following-benchmark-2026/)
- RIFT (Jan 2026) tests sensitivity to instruction reordering. — [arXiv 2601.18924](https://arxiv.org/html/2601.18924) (not read in detail)
- "Same Task, More Tokens" (Levy, Jacoby, Goldberg, ACL 2024): reasoning accuracy degrades at about 3,000 tokens of input, far below technical limits, even with irrelevant or duplicated padding. Perplexity does not predict this; CoT does not remove it. — [arXiv 2402.14848](https://arxiv.org/html/2402.14848v2)
- "Lost in the Middle" (Liu et al., TACL 2024): U-shaped accuracy, best when relevant information is first or last. In 20 to 30 document settings, GPT-3.5's middle-position accuracy falls below its closed-book score (56.1%). The ~20-point best-vs-worst gap comes from secondary summaries. — [TACL 2024 PDF](https://aclanthology.org/2024.tacl-1.9.pdf); [arXiv 2307.03172](https://arxiv.org/pdf/2307.03172)
- GEPA's optimised prompts are reported up to 9.2× shorter than MIPROv2's while scoring higher. — [secondary review](https://liner.com/review/gepa-reflective-prompt-evolution-can-outperform-reinforcement-learning)
- MIPRO: instruction optimisation fixed a deliberately misspelled seed on Iris-Typo (56.7 → 68.7 with MIPRO), so bad or noisy instructions do cost accuracy. — [arXiv 2406.11695v2](https://arxiv.org/html/2406.11695v2)

### Inferences
- A prompt built by appending one rule per observed failure is the regime these studies describe: many co-active constraints, some contradictory, with the middle ones under-used. Every new rule can quietly cost some accuracy on other questions.
- Drop-one ablation is the cheap direct test, i.e. remove each rule or rule-group and re-score. The repo already holds `benchmarks/demand/blame/drop_one.json`. Rules whose removal does not hurt, under the paired test and repeats, should be deleted.
- Moving per-case rules into retrieved few-shot examples (dynamic demos selected by similarity to the request) keeps the static instruction block short.
- Put the most important rules first and last, given the primacy bias in IFScale and the U-shape in Lost in the Middle.

### Gaps
- No controlled study was found on pruning accumulated production rules, i.e. accuracy before vs after deleting rules from a hand-grown system prompt.
- Prompt-compression methods (LLMLingua etc.) were not researched in this session.

## 5. Few-shot demonstrations vs instructions

### Takeaway
In the main ablation (MIPRO, Llama-3-8B), optimising bootstrapped demonstrations beat optimising instructions in all but one case, and joint optimisation was best on 5 of 7 tasks. Instructions mattered most for tasks with conditional rules. GEPA (2025) argues the opposite for modern instruction-tuned models: instruction-only reflective evolution beat MIPROv2's joint optimisation.

### Cited Findings
- MIPRO results:
  - Demos-only (Bootstrap Random Search) beat the best instruction-only method in all but one case.
  - Joint optimisation was best on 5 of 7 tasks.
  - On HotPotQA-Conditional, instruction-only (14.6) beat demos-only (10.4); joint reached 23.3.
  - Heart Disease: demos 79.2 vs instructions 25.8.
  - HotPotQA: 45.8 vs 36.8.
  - "Grounding" the proposer with dataset/program summaries helped HotPotQA and HoVer but hurt ScoNe.
  - [arXiv 2406.11695v2](https://arxiv.org/html/2406.11695v2)
- GEPA optimises instructions only and reports beating MIPROv2 (instructions + demos) by over 10%. — [arXiv 2507.19457](https://arxiv.org/abs/2507.19457)
- MAGE: on gpt-4o-mini, the CoT scaffold rather than optimised demos/instructions drove the gains (MIPROv2 optimisation −2.2 points on top of CoT). — [arXiv 2607.11944](https://arxiv.org/pdf/2607.11944)

### Inferences
- The two BIDS-Eye stages likely differ:
  - The intent extractor is a slot-filling task. Labelled input→intent demos, ideally retrieved by similarity, are probably worth more than more rules, as in MIPRO's classification and QA results.
  - The SQL stage has conditional rules ("if population is mentioned, join participants..."), where MIPRO found instructions matter.
- An easy experiment: replace the static few-shot SQL examples with k demos retrieved from a pool of verified (question, SQL) pairs drawn from dev. That pool can come from bootstrapping, i.e. keeping traces that scored well, as DSPy does.

### Gaps
- No head-to-head of demos vs instructions was found specifically on text-to-SQL with frontier models in 2025 to 2026.

## 6. Fine-tuning small models for the extraction step vs prompting a frontier model

### Takeaway
Fine-tuned small models (0.3B to 8B, LoRA) can match or beat large prompted models on narrow extraction and classification tasks. Strong results usually use thousands of examples, though distillation with rationales cuts data needs. Evidence at exactly "a few hundred examples" is thin and mostly hobby-scale or vendor-reported. Prompt optimisation plus RL fine-tuning can stack (vendor claim).

### Cited Findings
- Mastercard merchant-extraction study (arXiv Jun 2026): LoRA on models from 270M to 8B for structured fields from noisy transaction strings. Rank-8 LLaMA reached 96.75% F1 and a 0.8B Qwen 94.75% F1. Non-adapter baselines trailed by 20.8 to 92.1 F1 points. There was no GPT-4 comparison. — [arXiv 2606.08051](https://arxiv.org/html/2606.08051v1)
- GEPA paper: prompt optimisation of Qwen3-8B beat GRPO weight training on 5 of 6 tasks with up to 35× fewer rollouts. AIME was the exception, where weight updates won. — [arXiv 2507.19457](https://arxiv.org/abs/2507.19457)
- Fireworks (vendor): Text2SQL on DeepSeek V3: GEPA 26.7 → 43.3%; GEPA + reinforcement fine-tuning 51.6%. — [Fireworks blog](https://fireworks.ai/blog/self-improving-agent)
- Databricks (cited second-hand in a vendor blog): prompt optimisation can match or exceed SFT gains at about 20% lower serving cost. — [Agentics Labs blog](https://www.amity.co/ai-labs/gepa-text-to-sql) (vendor; original not checked)
- LoRA Land (Predibase, 2024): 310 LoRA fine-tunes; fine-tuned 7B models beat GPT-4 on most of 31 tasks. GPT-4 kept the lead on 6 broader or more complex tasks. Gains were clearest on narrow, classification-like tasks. This is a vendor technical report. — [arXiv 2405.00732](https://arxiv.org/pdf/2405.00732)
- SemEval-2024 Task 2 (Edinburgh): fine-tuning improved every small model, but none matched GPT-4 on faithfulness/consistency. Title: "Fine-tune your model unless you have access to GPT-4". — [arXiv 2404.00484](https://arxiv.org/pdf/2404.00484)
- Distilling step-by-step (Hsieh et al., Google, ACL 2023):
  - Training a small model on LLM-generated rationales plus labels let a 770M T5 beat few-shot 540B PaLM on ANLI using 80% of the data; standard fine-tuning could not match PaLM even with 100%.
  - A 220M T5 beat PaLM on e-SNLI.
  - [arXiv 2305.02301](https://arxiv.org/html/2305.02301v2); [Google Research blog](https://research.google/blog/distilling-step-by-step-outperforming-larger-language-models-with-less-training-data-and-smaller-model-sizes/)
- Hobby-scale: a 1.5B model LoRA-tuned on 640 examples approached GPT-4-class quality on product extraction. There is no rigorous baseline. — [GitHub TinyExtract](https://github.com/rkrjha02/TinyExtract)
- DSPy includes BootstrapFinetune, which distils a prompted program's successful traces into fine-tuning data for a smaller model. — [DSPy GEPA API docs](https://dspy.ai/api/optimizers/GEPA/overview/) (listed among optimisers)

### Inferences
- For BIDS-Eye, fine-tuning the intent extractor is plausible only after its output schema stops changing. Each schema change invalidates the training set.
- With ~230 labelled questions, fine-tuning would need distilled or synthetic expansion to the low thousands, generated by the frontier model and filtered by a checker. That is a larger project than prompt optimisation, and the main payoff is latency and cost, not necessarily accuracy.
- Prompt optimisation first; fine-tuning only if serving cost or latency becomes the constraint.

### Gaps
- No peer-reviewed study was found on slot-filling or semantic-parsing distillation with ~200 to 500 examples vs a 2025 to 2026 frontier model.
- No study was found comparing small fine-tuned text-to-SQL models (e.g. OmniSQL, CodeS) with frontier prompting on a custom schema. The search returned nothing.

## 7. Synthetic training/eval data for search queries and its pitfalls

### Takeaway
LLM-generated queries and judgments can rank systems roughly correctly. However, systems score higher on synthetic queries than on real ones, so absolute numbers are inflated, and LLM judges are more lenient than humans. Use synthetic data to expand training or optimisation pools, not to replace real held-out requests.

### Cited Findings
- Rahmani et al. (SIGIR 2024): fully synthetic IR test collections (LLM queries + LLM judgments) can be used reliably for retrieval evaluation, with little or no measured bias toward systems built on the same LLM. — [Microsoft Research](https://www.microsoft.com/en-us/research/?p=1038099) (details via secondary summaries)
- Follow-up (arXiv 2506.10301, 2025; TREC DL 2023 with human vs GPT-4/T5 queries and judgments):
  - Systems generally score higher on synthetic queries than on real ones, i.e. performance is overestimated.
  - GPT-4 judges assign more "weakly relevant" labels where humans assign "irrelevant".
  - Bias matters for absolute scores, less for relative comparisons.
  - [arXiv 2506.10301](https://arxiv.org/abs/2506.10301v2)

### Inferences
- Synthetic requests written by the same model that runs the pipeline are probably easier and closer to the model's own phrasing than real user requests, which are more vague, mixed-language and full of jargon.
- If synthetic questions are used to give GEPA a larger trainset, generate them from catalogue facts (sample datasets, then ask for requests those datasets should satisfy), so the gold answers are known by construction. Keep all held-out and lockbox evaluation on real requests from query_log.
- The prompt being optimised can overfit to the generator's style, so mix in paraphrases and noisy, underspecified variants.

### Gaps
- No study was found specifically on synthetic NL-to-SQL or faceted-search request generation for domain catalogues and its bias.
- The search did not cover the text-to-SQL synthetic-data literature (e.g. SQL-to-question back-translation pipelines).
