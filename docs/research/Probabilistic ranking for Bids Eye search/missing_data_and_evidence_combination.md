# Missing or uncertain fields in search and matching: turning partial evidence into a probability that a record satisfies a query

Research date: 13 November 2026.

Source-status tags used on every finding:
- **[opened]** — I opened the page or PDF and read the passage.
- **[snippet]** — I saw only a search-result summary of the source; treat wording and numbers as unverified.
- **[memory]** — standard result recalled from memory; the linked source was not opened in this session.

Notation used throughout. For one query condition c (e.g. "age ≤ 12") and one dataset d: T = 1 if the condition is truly satisfied by d; s ∈ {confirmed, probable, possible, contradicted} is the observed evidence state (tiers 0, 1, 2, 9 in the target system). A query is a conjunction of K conditions; R = 1 if d satisfies all of them.

---

## 1. Fellegi–Sunter record linkage: m/u probabilities, match weights, partial agreement, MISSING comparisons, EM; Splink and fastLink

### Takeaway
Fellegi–Sunter (FS) is a naive-Bayes mixture over ordinal comparison levels, and it is a close formal analogue of confirmed / probable / possible / contradicted: exact agreement, partial agreement, null and disagreement levels each carry a log-likelihood-ratio weight log2(m/u). The dominant modern treatment of a missing comparison (Splink default, fastLink, Sadinle 2017) is weight 0, which is correct only if missingness is independent of the comparison outcome given match status — the assumption that most plausibly fails in the target catalogue.

### Cited Findings

**The model and its weights**
- m = Pr(observation | records match), u = Pr(observation | records do not match); the Bayes factor is K = m/u; the match weight is log2 K; the prior is λ = Pr(two random records match). — [Splink theory guide](https://moj-analytical-services.github.io/splink/topic_guides/theory/fellegi_sunter.html) [opened]
- Assuming comparisons are independent given match status, weights add: M_obs = log2(λ/(1−λ)) + Σ_i log2(m_i/u_i), and Pr(match | observation) = 2^M_obs / (1 + 2^M_obs) = 1 − [1 + (λ/(1−λ)) Π_i (m_i/u_i)]^(−1). — [Splink theory guide](https://moj-analytical-services.github.io/splink/topic_guides/theory/fellegi_sunter.html) [opened]
- fastLink writes the same model as a finite mixture: γ_k(i,j) | M_ij = m ~ Discrete(π_km), M_ij ~ Bernoulli(λ), where γ_k is the agreement level of field k (e.g. different / similar / nearly identical for names, using Jaro–Winkler thresholds) and π_km is the vector of level probabilities given match (m=1) or non-match (m=0). — [Enamorado, Fifield & Imai 2019, APSR](https://imai.fas.harvard.edu/research/files/linkage.pdf) [opened]
- Partial agreement is handled by binning a similarity score into L_f ordinal levels and giving each level its own pair m_fl = P(Γ_f = l | match), u_fl = P(Γ_f = l | non-match); the composite weight is Σ_f Σ_l log(m_fl/u_fl)·1{γ_f = l} (Winkler's composite weight for partial agreements). — [Sadinle 2017, arXiv 1601.06630](https://ar5iv.labs.arxiv.org/html/1601.06630) [opened]
- The original decision rule compares the likelihood ratio m(γ)/u(γ) with two thresholds set from tolerated false-link and false-non-link rates: above the upper threshold → link, below the lower → non-link, in between → "possible link" sent to clerical review; the rule minimises the size of the middle region for given error rates. — [Fellegi & Sunter 1969, JASA 64(328):1183–1210](https://doi.org/10.1080/01621459.1969.10501049) [memory]
- Splink's term-frequency adjustment replaces the average u for an exact-match level with the relative frequency of the specific value, so K is "inversely proportional to the term frequency"; the adjustment is an additive term independent of m; `tf_adjustment_weight` scales it (0 = off) and `tf_minimum_u_value` floors the frequency (example given: 0.001). The exact formula is in an image I could not read; from memory it is an extra weight of log2(u_average / tf_value). — [Splink term-frequency guide](https://moj-analytical-services.github.io/splink/topic_guides/comparisons/term-frequency.html) [opened; formula from memory]

**How MISSING comparisons are scored**
- Splink: a null level is declared with the SQL condition `"x_l" IS NULL OR "x_r" IS NULL` and `is_null_level: True`. — [Splink customising comparisons](https://moj-analytical-services.github.io/splink/topic_guides/comparisons/customising_comparisons.html) [opened]
- Splink maintainer (Robin Linacre): null levels get comparison-vector value −1, are excluded from parameter estimation, and "Splink treats comparison vector values of -1 as zero-weight"; but "it's totally possible/allowable to estimate match weights for one or more null levels (or omit any null levels)", with the caveat "I'm not saying this is a good idea". A user's workaround of a separate estimated level for one-sided nulls was called "sensible". — [Splink discussion #2093](https://github.com/moj-analytical-services/splink/discussions/2093) [opened]
- fastLink defines a missingness indicator δ_k(i,j) = 1 if either record lacks field k, assumes "data are missing at random (MAR) conditional on the latent variable M_ij", i.e. δ_k(i,j) ⟂ γ_k(i,j) | M_ij, and then "we can simply ignore missing data". Observed-data likelihood: L_obs(λ, π | δ, γ) ∝ Π_i Π_j { Σ_{m=0}^{1} λ^m (1−λ)^(1−m) Π_k [ Π_ℓ π_kmℓ^{1{γ_k(i,j)=ℓ}} ]^{1−δ_k(i,j)} }. — [Enamorado, Fifield & Imai 2019](https://imai.fas.harvard.edu/research/files/linkage.pdf) [opened]
- fastLink worked example with two binary fields: the match probability for pattern (1, NA) is λπ_111 / {λπ_111 + (1−λ)π_101} (the missing field simply drops out), and "if all comparison values are missing, e.g., (NA, NA), then we set the match probability to λ" (the prior). — [Enamorado, Fifield & Imai 2019](https://imai.fas.harvard.edu/research/files/linkage.pdf) [opened]
- Sadinle 2017 makes the same assumption ("A simple way to deal with this situation is to assume that the missing comparisons occur at random") and writes the weight as w_ij = Σ_f I_obs(γ_ij^f) Σ_l log(m_fl/u_fl)·1{γ_ij^f = l}: a field contributes only if its comparison is observed. He notes that with missing data "the sampling distribution of the comparison vectors changes with each missingness pattern, and therefore so do the thresholds" in the classical FS rule. — [Sadinle 2017](https://ar5iv.labs.arxiv.org/html/1601.06630) [opened]
- Treating missing as disagreement is called "problematic because a true match can contain missing values"; fastLink's footnote 6 records that Goldstein & Harron (2015) suggested treating a missing comparison "as a separate agreement value" but Sariyar, Borg & Pommerening (2012) found this "does not outperform the standard method of treating missing values as disagreements". — [Enamorado, Fifield & Imai 2019](https://imai.fas.harvard.edu/research/files/linkage.pdf) [opened]
- Li, Xu & Grannis 2022 compared missing-as-disagreement (MAD) with MAR in four real linkage tasks. F1 (expert-chosen fields / data-driven fields): INPC 0.976/0.729 (MAD) vs 0.980/0.979 (MAR); SSA 0.873/0.873 vs 0.875/0.875; NBS 0.837/0.845 vs 0.872/0.874; MCHD 0.963/0.754 vs 0.963/0.967. They describe, but do not evaluate, missing-as-own-category, citing prior work that "including missing data by adding a category 'missing' causes serious biases". — [Li, Xu & Grannis 2022, JMIR 24(9):e33775](https://pmc.ncbi.nlm.nih.gov/articles/PMC9562057) [opened]
- fastLink simulations (two files of 100,000 records, 10% missing per field, MCAR / MAR / MNAR): fastLink "gives lower FDR and FNR than the same algorithm that treats missing values as a disagreement"; in the downstream estimate fastLink's absolute error stayed "less than 1.5 percentage points even under MNAR" while two deterministic methods exceeded 7.5 points under MAR and MNAR; performance "worsens as ... the missing data mechanism becomes less random". — [Enamorado, Fifield & Imai 2019](https://imai.fas.harvard.edu/research/files/linkage.pdf) [opened]

**Estimating m and u without labels**
- fastLink estimates λ and π by EM on the observed-data likelihood; the E-step computes the match probability ξ_ij = Pr(M_ij = 1 | δ(i,j), γ(i,j)) for each realised agreement pattern (patterns, not pairs, are the unit — far fewer). — [Enamorado, Fifield & Imai 2019](https://imai.fas.harvard.edu/research/files/linkage.pdf) [opened]
- Sadinle's Bayesian version puts Dirichlet priors on the level probabilities, m_f ~ Dirichlet(α_f0..α_fL), u_f ~ Dirichlet(β_f0..β_fL), and updates them with counts a_fl(Z), b_fl(Z) of observed level-l comparisons among current matches / non-matches. — [Sadinle 2017](https://ar5iv.labs.arxiv.org/html/1601.06630) [opened]
- Conditional independence across fields is an assumption whose violation is reported to give "unsatisfactory performance" in several studies (Belin & Rubin 1995; Larsen & Rubin 2001; Winkler & Yancey 2006, as cited). Labelled pairs are rare in record linkage, so labels are usually not used; approaches that do incorporate labels are cited (Larsen & Rubin 2001; Feigenbaum 2016; Enamorado 2018). — [Enamorado, Fifield & Imai 2019](https://imai.fas.harvard.edu/research/files/linkage.pdf) [opened]

### Inferences

**Precise mapping to the four tiers (my mapping; no source states it).** Read each (query condition, dataset) pair as one FS "field comparison", with latent T (condition truly holds) in the place of "records match":

| Target-system state | FS comparison level | Weight in FS | What the current rule does |
|---|---|---|---|
| 0 confirmed (field recorded and fits) | top agreement level | log2(m_0/u_0) > 0, large | treated as certain |
| 1 probable (weaker form holds: README says "children"; some words match) | partial-agreement level (e.g. Jaro–Winkler "similar") | log2(m_1/u_1), usually positive but smaller; sign is an empirical matter | counts as "unconfirmed", ranked second |
| 2 possible (field not recorded, no hint) | null level | 0 by default (Splink, fastLink, Sadinle); or an estimated log2(m_null/u_null) if `is_null_level` is removed | counts as "unconfirmed", ranked third |
| 9 contradicted (field recorded, does not fit) | disagreement / "else" level | log2(m_dis/u_dis) < 0, finite | hard veto (weight −∞) |

Where the analogy holds and where it breaks:
1. **Ordinal levels with per-level likelihood ratios** — exact. The tier is exactly an FS comparison vector; the "weakest state" ordering is a coarse stand-in for the summed weight.
2. **Veto vs finite penalty.** FS never vetoes: a disagreement is a finite negative weight that strong agreement elsewhere can outweigh. The current hard veto equals FS with m_dis = 0, i.e. "a recorded field is never wrong and the condition was never mis-parsed". That is a testable claim: label some contradicted pairs. With zero relevant items among n contradicted pairs, the 95% upper bound on P(T=1 | contradicted) is about 3/n (own calculation: (1−p)^n = 0.05), so about 60 judged contradicted pairs are needed to support "below 0.05".
3. **Three-way output.** FS's link / possible link / non-link with a clerical-review band is the same shape as "show as confirmed / show in an uncertain tier / drop". The target system's uncertain tier is the clerical-review band.
4. **Count cap has no FS counterpart.** "At most one unconfirmed condition" is a rule on the number of non-top levels, not on total weight. FS would instead threshold Σ weights (see section 5 for when the two coincide).
5. **Missing = weight 0 is the "possible" tier with likelihood ratio 1.** fastLink's result for the all-missing pattern (posterior = prior λ) says: with no evidence, the answer is the base rate of the condition — not 0 (SQL), and not a fixed "tier 2" constant. The base rate differs by condition value (autism is rare, healthy adult is common), which is the search analogue of Splink's term-frequency adjustment.
6. **The MAR-given-status assumption is the weak point for this catalogue.** fastLink's likelihood drops P(δ | M) altogether, which is harmless only when the chance of a field being missing is the same for matches and non-matches. If "no diagnosis column" is much more common among datasets that do not contain patients, then P(missing | T=1) ≠ P(missing | T=0) and the null level deserves a non-zero weight log2[P(missing | T=1)/P(missing | T=0)]. The record-linkage literature's warning against a "missing" category concerns settings where missingness is noise; it does not transfer to a setting where missingness is a signal. (Section 2 gives the model.)
7. **Different latent variable, same algebra.** FS compares two records symmetrically; search compares a query with a record. The query-side version of the same log-odds sum is the Binary Independence Model / Robertson–Spärck Jones weight, and Fuhr's 1990 model (section 3) is the explicit database version with null values. So FS is the best-documented analogue, not the only one.

**Fit for 1,721 records and a few hundred labels.**
- *Structure (levels, log-odds addition, prior + weights → probability):* fits well and costs nothing to adopt.
- *Label-free EM as in FS:* poor fit as-is. FS EM works because there are millions of pairs, a handful of shared parameters and a strongly bimodal mixture. Here the parameters differ per field (and per value), the number of (query, dataset) pairs with informative patterns is small, and nothing guarantees that the two EM clusters correspond to "condition true / false". EM is usable in a different form: a latent-class model per attribute with several noisy indicators of the same truth (structured column, README mention, paper-text mention, LLM extraction), i.e. a Dawid–Skene / Hui–Walter model, which is identifiable with three or more conditionally independent indicators and needs no labels. That is my suggestion, not something I found evaluated for dataset catalogues.
- *Supervised estimation of the level weights from the few hundred labels:* feasible and preferable (section 6), because labels exist here whereas they usually do not in record linkage.

### Gaps
- I did not open Fellegi & Sunter (1969), Winkler (1988, EM for FS weights) or Herzog, Scheuren & Winkler, *Data Quality and Record Linkage Techniques* (Springer 2007); the decision-rule description above is from memory and the book is not cited for any specific claim.
- The Splink term-frequency formula is in an image on the docs page; the log2(u_average/tf) form is from memory.
- The fastLink M-step formulas are in the Online SI (S2), which I did not open.
- I found no record-linkage study that estimates a separate weight for the null level under *informative* missingness and compares it against weight 0; Sariyar et al. 2012 (not opened) and the Li et al. citation are negative on a "missing" category but for non-informative settings.

---

## 2. Naive Bayes and log-odds evidence combination; weights of evidence; missing observations and informative missingness (MCAR / MAR / MNAR)

### Takeaway
Posterior log-odds = prior log-odds + sum of weights of evidence; a missing observation contributes weight 0 only when missingness is independent of the truth given what is observed. When it is not (the likely case here), missingness must enter as evidence in its own right — a "missing" level with its own likelihood ratio, or a model fitted directly on the missing cases — and the quantity P(value | field missing) cannot be learned from the records where the field is present.

### Cited Findings

**Weights of evidence**
- Good's weight of evidence: woe(h : e) = log[O(h | e)/O(h)] = log[P(e | h)/P(e | h̄)], with O(h) = P(h)/P(h̄). Posterior log-odds = prior log-odds + woe: log[P(h | e)/P(h′ | e)] = log[P(h)/P(h′)] + log[P(e | h)/P(e | h′)]. Sources cited there: Good 1950 *Probability and the Weighing of Evidence*; Good 1968; Good 1985 "Weight of evidence: a brief survey"; the idea is traced to Peirce 1878. — [Alvarez-Melis et al. 2021, arXiv 2104.13299](https://ar5iv.labs.arxiv.org/html/2104.13299) [opened]
- Chain rule: woe(h/h′ : e) = Σ_i log[P(e_i | e_{i−1},…,e_1, h)/P(e_i | e_{i−1},…,e_1, h′)]; under conditional independence it reduces to the naive Bayes sum woe(Y=1 : X) = Σ_i log[P(X_i | Y=1)/P(X_i | Y=0)]. — [Alvarez-Melis et al. 2021](https://ar5iv.labs.arxiv.org/html/2104.13299) [opened]
- In naive Bayes a missing feature can be skipped: "the best guess is equal evidence for all options", i.e. a multiplier of 1.0 (weight 0). — [MTU course notes on naive Bayes](https://pages.mtu.edu/~shanem/psy5220/daily/Day14/NaiveBayes.html) [snippet]
- Credit-scoring practice bins each variable and gives missing its own bin with its own WoE, so that one can "seamlessly handle missing values without imputation" and "assess the predictive power of missing values". — [Stitch Fix, weight of evidence and information value](https://multithreaded.stitchfix.com/blog/2015/08/13/weight-of-evidence/) [snippet]
- The Robertson–Spärck Jones relevance weight in IR is the same object: w = log[p(1−q)/(q(1−p))] with p = P(term present | relevant), q = P(term present | non-relevant), estimated with +0.5 added to each cell count; documents are ranked by the sum (the probability ranking principle, Robertson 1977). — [Robertson & Spärck Jones 1976, JASIS 27(3)](https://doi.org/10.1002/asi.4630270302) [memory]

**Rubin's taxonomy**
- With R the response indicator and ψ the parameters of the missingness process: MCAR: Pr(R=0 | Y_obs, Y_mis, ψ) = Pr(R=0 | ψ); MAR: Pr(R=0 | Y_obs, Y_mis, ψ) = Pr(R=0 | Y_obs, ψ); MNAR: the expression does not simplify — missingness depends on the unobserved value itself. — [van Buuren, *Flexible Imputation of Missing Data*, §2.2.4](https://stefvanbuuren.name/fimd/sec-idconcepts.html) [opened]
- Ignorability (after Little & Rubin) requires MAR plus distinctness of the data parameters θ and missingness parameters ψ. If ignorable, P(Y | Y_obs, R=1) = P(Y | Y_obs, R=0), so a model fitted on observed cases can be used for the missing ones. If nonignorable, P(Y | Y_obs, R=1) ≠ P(Y | Y_obs, R=0), "R should be incorporated" in the model, and P(Y | Y_obs, R=0) "cannot be estimated from the data and must be specified using external assumptions". Two strategies are given: expand the data with variables that predict missingness so that MAR becomes plausible, or specify a different model for the nonrespondents. — [van Buuren, FIMD §2.2.5–2.2.6](https://stefvanbuuren.name/fimd/sec-idconcepts.html) [opened]
- Original definitions: Rubin, "Inference and missing data", Biometrika 63(3):581–592, 1976; textbook treatment in Little & Rubin, *Statistical Analysis with Missing Data*. — [Rubin 1976](https://doi.org/10.1093/biomet/63.3.581) [memory]

**Missingness as a feature (prediction setting)**
- The missing-indicator method (append a 0/1 "was missing" feature) "encodes the signal in missing values when the missingness is informative, thus increasing prediction performance", and does not degrade performance asymptotically when missingness is uninformative (shown for linear regression); in high dimensions extra uninformative indicators can overfit, motivating a selective variant that keeps only indicators passing a significance test; improvements reported on clinical tasks. — [Van Ness, Bosschieter, Halpin-Gregorio & Udell, KDD 2023, arXiv 2211.09259](https://arxiv.org/pdf/2211.09259) [snippet]
- Simple imputation can still give Bayes-optimal predictions if paired with a suitable predictor (Josse et al. 2019; Le Morvan et al. 2021, as cited by Van Ness et al.); Le Morvan & Varoquaux report indicators help in some cases but "can be harmful when missingness is dependent on the outcome". — [Van Ness et al.](https://arxiv.org/pdf/2211.09259); [Le Morvan & Varoquaux, arXiv 2206.14254](https://arxiv.org/abs/2206.14254) [both snippet]

### Inferences

**The team's example quantity, written out.** For condition c = "dataset contains children", among datasets whose age column is missing (M = 1), with text feature x = "README mentions children":

- Generative (FS / weight-of-evidence) form:
  odds(T=1 | M=1, x) = odds(T=1) × [P(M=1 | T=1)/P(M=1 | T=0)] × [P(x | T=1, M=1)/P(x | T=0, M=1)].
  The first ratio is the *missingness weight* (it is 1, and vanishes, exactly when missingness is uninformative); the second is the *hint weight*, and it must be estimated among missing-field datasets, because a README of a dataset with no age column may be written differently from one that has it.
- Direct (pattern-mixture / discriminative) form: estimate θ = P(T=1 | M=1, x) as a proportion among labelled datasets in that cell, θ̂ = (k + a)/(n + a + b) (section 6). With one binary hint per condition the two forms are the same number; the direct form needs no independence assumption.

**Why missingness is probably MNAR here, and how to model it.**
- "No diagnosis column" depends on the true diagnosis mix (healthy-volunteer studies have no reason to record it): that is missingness depending on the unobserved value → MNAR with respect to the column alone.
- Consequence 1: the likelihood ratio of "missing" is *value-dependent*. For c = "diagnosis = autism", P(column missing | has autism participants) is small and P(column missing | no autism participants) is large, so the weight is negative; for c = "healthy controls only", the same missingness carries a positive weight. A single constant for tier 2 across all values of a field cannot be right for both. Parameterise at least as: field × {query value is the field's default/majority class, query value is a minority class}.
- Consequence 2: a classifier or frequency table trained only on datasets where the column is present estimates P(T | x, R=1), which under MNAR is not P(T | x, R=0). Following van Buuren's first strategy, conditioning on rich text (README, linked paper) may restore approximate MAR ("given the text, whether the column exists tells nothing more"); this is checkable with a small labelled sample of missing-column datasets: compare the predicted rate with the labelled rate.
- Consequence 3: the base-rate-only answer (fastLink's "posterior = prior λ" for an all-missing pattern) should use the base rate *among missing-field datasets*, P(T=1 | M=1), not the catalogue-wide rate.
- Three implementable options, in increasing cost: (a) missing as its own level with an estimated, value-class-specific weight; (b) direct Beta-binomial estimate of P(T=1 | field, state, value-class) from labelled pairs, which absorbs informative missingness automatically; (c) impute the attribute from text for every dataset with a calibrated probability (section 4) and treat "missing" as merely the lowest-information case of that predictor.

**Fit.** The log-odds bookkeeping fits and is cheap. Option (b) is the natural match for a few hundred labels; option (a) is the same numbers expressed as weights. The naive "missing ⇒ weight 0" rule is not justified for diagnosis and is doubtful for age.

### Gaps
- I did not open Little & Rubin or Rubin (1976); definitions are from van Buuren's open textbook.
- Selection-model and pattern-mixture factorisations (FIMD §3.8) were not on the page I opened; the "pattern-mixture" label above is my use of the standard term.
- The Van Ness et al. and Le Morvan & Varoquaux claims are from search summaries only.
- I found no published estimate of how informative metadata missingness is in open neuroimaging catalogues (e.g. the share of datasets without a diagnosis column that are healthy-volunteer only); this has to be measured locally.

---

## 3. Probabilistic databases and queries over incomplete data: possible worlds, certain vs possible answers, three-valued logic, top-k on uncertain data

### Takeaway
SQL's three-valued logic keeps only rows whose filter is TRUE, so a NULL silently becomes "no"; the database-theory alternatives are certain answers (true in every completion), possible answers (true in some), and probabilistic databases, which rank by the probability of being an answer. Fuhr's 1990 VLDB model already does what the team wants — replace a null by a distribution, score each condition by a probability, rank — and derives the same ordering as the current tiers.

### Cited Findings

**NULLs, three-valued logic, certain answers**
- SQL evaluation "disregards the standard notion of correctness on incomplete databases, certain answers, due to its high complexity", and so query evaluation on databases with nulls "may produce answers that are just plain wrong"; SQL evaluation can be modified, at least for relational algebra, to approximate certain answers. — [Guagliardo & Libkin, SIGMOD Record 2017](https://sigmodrecord.org/publications/sigmodRecord/1709/pdfs/03_principles_Guagliardo.pdf) [snippet]
- SQL's three-valued logic and certain answers "could be totally unrelated"; a slight modification of the three-valued semantics gives certainty guarantees, classifying answers as certainly true, certainly false, or unknown. — [Libkin, ICDT 2015](https://drops.dagstuhl.de/storage/00lipics/lipics-vol031-icdt2015/LIPIcs.ICDT.2015.94/LIPIcs.ICDT.2015.94.pdf) [snippet]
- A survey covers deterministic and probabilistic approximation schemes for certain answers and the role of three-valued logic in SQL. — [Console, Guagliardo, Libkin & Toussaint, "Coping with Incomplete Data", 2020](https://iris.uniroma1.it/retrieve/e3835315-a300-15e8-e053-a505fe0a3de9/Console_preprint_Coping_2020.pdf) [snippet]
- Libkin (PODS 2018) refines certain answers with a *measure of certainty*: the probability that the query is true under a random interpretation of the missing values, defined asymptotically as in 0–1 laws. Secondary summary of the main result: almost-certainly-true answers coincide with naive evaluation (nulls treated as fresh distinct values), and with constraints the measure is a computable rational number. A KR 2026 follow-up (Liu, Libkin, Ternovska) replaces certainty by asymptotic probability 1 to avoid intractability. — [Libkin, "Certain Answers Meet Zero-One Laws"](https://core.ac.uk/download/195267455.pdf); [KR 2026 paper](https://proceedings.kr.org/2026/46/) [both snippet]
- Background: nulls with three-valued logic in the relational model come from Codd (1979); certain answers and representation systems for incomplete relations from Imieliński & Lipski (1984). — [Codd 1979, TODS 4(4)](https://doi.org/10.1145/320107.320109); [Imieliński & Lipski 1984, JACM 31(4)](https://doi.org/10.1145/1634.1886) [memory]

**Probabilistic databases**
- A probabilistic database is a distribution over database instances (possible worlds); for each possible answer tuple the system computes the probability that it belongs to the answer and sorts by it. Under tuple independence, intermediate results can be correlated, so a naive plan can give wrong probabilities (paper's example: 0.636 from a naive plan vs the correct 0.54). — [Dalvi & Suciu, VLDB Journal 2007](https://www.cs.ubc.ca/~laks/cpsc504/dalvi-suciu-vldbjour.pdf) [snippet]
- Dichotomy: every conjunctive query on a tuple-independent database is either PTIME or #P-complete to evaluate, and "safe" queries are the PTIME ones. — [Dalvi & Suciu, "The Dichotomy of Conjunctive Queries on Probabilistic Structures"](https://arxiv.org/pdf/cs/0612102v1) [snippet]
- Attribute-level uncertainty is modelled by block-independent-disjoint (BID) tables: each record has a set of mutually exclusive alternative values with probabilities, independent across records. — [Suciu, Olteanu, Ré & Koch, *Probabilistic Databases*, 2011](https://doi.org/10.2200/S00362ED1V01Y201105DTM016) [memory]

**Fuhr 1990: nulls as distributions, ranking instead of filtering**
- The paper "describes a probabilistic learning model for vague queries and missing or imprecise information in databases. Instead of retrieving only a set of answers", it ranks objects; the probabilistic foundation lets "imprecise or missing attribute values" be handled even for predicates from two-valued logic. — [Fuhr, VLDB 1990, pp. 696–707](https://www.vldb.org/conf/1990/P696.PDF) [opened; text is OCR of a scan]
- Missing data: "an appropriate probability distribution has to be assumed, e.g. by taking the distribution of the corresponding attribute values from similar objects or from the whole database. In most applications, an unknown attribute value does not mean that nothing at all is known about this value... we regard missing values as a variant of imprecise data." — [Fuhr 1990](https://www.vldb.org/conf/1990/P696.PDF) [opened]
- An imprecise value is a set of (value z_j, probability p_j) pairs, optionally with a probability α that a value exists at all; the weight of a condition for such a value is the expectation of the precise-value weight, α · Σ_j p_j · P(C | x(c_i, z_j)), where C is the event "object is a correct answer to this condition". (The formula is partly garbled in the scan; this is my reconstruction from the readable fragments.) — [Fuhr 1990](https://www.vldb.org/conf/1990/P696.PDF) [opened]
- Resulting order: for the condition a = z_1, an object with value {(z_1, α), (z_2, 1−α)} "will be ranked ahead of all objects with null values, which in turn are ranked ahead of objects with different attribute values." — [Fuhr 1990](https://www.vldb.org/conf/1990/P696.PDF) [opened]
- Condition-level "correctness" labels can be derived from query-level relevance judgements: "If the pair is relevant, then the object is correct with respect to all query conditions. In the opposite case, the object is not a correct answer for any of the query conditions" (the binary independence indexing model). An attribute may appear in at most one condition "due to the independence assumptions", and Boolean structure is not modelled because it "would lead to rather complex probabilistic formulas, with parameters that could not be estimated in most cases". — [Fuhr 1990](https://www.vldb.org/conf/1990/P696.PDF) [opened]
- Fuhr & Rölleke later generalised this into a probabilistic relational algebra with imprecise attribute values and vague predicates returning weights rather than Booleans. — [Fuhr & Rölleke 1997, ACM TOIS](https://www.cs.cornell.edu/courses/cs732/2003sp/papers/Fuhr1997.pdf) [snippet]

**Top-k on uncertain data**
- U-Topk returns the k-tuple vector with the highest total probability of being the top-k across possible worlds; U-kRanks returns, for each rank i, the tuple most likely to occupy rank i. — [Soliman, Ilyas & Chang, ICDE 2007](https://cs.uwaterloo.ca/~ilyas/papers/SolimanICDE2007.pdf) [snippet]
- Cormode, Li & Yi list five properties that ranking on certain data satisfies: exact-k (the top-k has exactly k items), containment (top-(k+1) contains top-k), unique ranking (each item gets one rank), value invariance (only the order of scores matters), stability (making an item more likely or higher-scoring cannot remove it from the top-k). Their assessment: U-Topk violates containment (the top-k "can be completely disjoint from the top-(k+1)") and may not return k tuples; U-kRanks "fails on unique ranking, as one tuple may dominate multiple ranks", and fails stability; PT-k (all tuples whose top-k probability exceeds a user threshold p) violates exact-k and has only weak containment, and "user has to specify the threshold p which greatly affects the result"; Global-Topk fails containment; expected score violates value invariance (one very large, very unlikely score dominates). — [Cormode, Li & Yi, ICDE 2009](https://home.cse.ust.hk/~yike/icde09.pdf) [opened]
- Expected rank: rank_W(t_i) = |{t_j ∈ W : v_j > v_i}| (and = |W| if t_i ∉ W); r(t_i) = Σ_W Pr[W]·rank_W(t_i); return the k tuples with the smallest r. Theorem 1: "Expected rank satisfies exact-k, containment, unique ranking, value invariance, and stability." Computable in O(N log N) for N tuples in both the attribute-level and tuple-level models. A journal version (Jestes, Cormode, Li, Yi, TKDE 2011) shows median and quantile ranks share the properties. — [Cormode, Li & Yi, ICDE 2009](https://home.cse.ust.hk/~yike/icde09.pdf) [opened]; [TKDE 2011 listing](https://dimacs.rutgers.edu/~graham/pubs/html/CormodeJestesLiYi11.html) [snippet]

### Inferences
- **Where the tier rule sits between the classical semantics.** A strict SQL filter returns (a subset of) the certain answers. "Keep everything not contradicted" returns the possible answers. The current keep rule is in between: certain answers ⊆ kept set ⊆ possible answers. Probabilistic ranking replaces the two cut-offs by one number per dataset.
- **Complexity is a non-issue here.** The hardness results come from joins and self-joins across tuples. A conjunction of selections on one table with one record per dataset and per-attribute uncertainty is the simplest safe case: P(R=1 | d) = Π_c P(T_c = 1 | evidence), if conditions are independent within a dataset. With 1,721 records it can be computed exhaustively per query.
- **Independence within a record is the real modelling risk,** not across records: "age ≤ 12" and "diagnosis = autism" are positively associated across datasets, so the product understates the joint probability when both are uncertain. Because the current rule admits at most one unconfirmed condition, this matters only if the cap is relaxed.
- **Fuhr 1990 is the closest prior art for the whole design**: null → distribution borrowed from "similar objects or the whole database"; condition weight = expected correctness; ranking order confirmed-partial > null > different value is exactly tiers 1 > 2 > 9 (with 0 on top). It also supplies the label-attribution rule used in section 6.
- **When expected rank or PT-k matter.** If results are ordered by a relevance score (e.g. a text-rank score) *and* membership is uncertain, ranking is a two-quantity problem and the Cormode et al. critique applies: multiplying score × probability (expected score) is sensitive to the score scale. Two robust choices: rank by probability first and break ties by score, or use expected rank. If the probability is the only ordering signal, ranking by probability is the probability ranking principle and none of this machinery is needed.
- **Fit.** Possible-worlds semantics is useful as vocabulary and as justification for "rank by probability"; the systems (MystiQ, Trio, MayBMS and successors) are unnecessary at this scale.

### Gaps
- The Libkin, Guagliardo, Console and Dalvi–Suciu items are from search summaries; I did not read the theorems. The Suciu et al. monograph was not opened.
- The property table in Cormode et al. did not extract cleanly; the per-method failures above are taken from the paper's prose (which also says U-Topk satisfies unique ranking, value invariance and stability), and I could not confirm every table cell.
- The exact equations in Fuhr 1990 (Definitions 10–13) are illegible in the scan's text layer.

---

## 4. Imputing or predicting the missing attribute from text; attribute extraction; how product search, dataset search and biomedical repositories deal with absent metadata

### Takeaway
Every neighbouring field solves missing structured attributes the same way: predict the attribute from free text offline, store it as a normalised value, then filter on it. Reported accuracies are high for coarse categorical fields (species, disease: about 0.9–0.97) and markedly lower for age; almost none of this work reports calibrated probabilities, so calibration has to be done locally on a labelled sample.

### Cited Findings

**Biomedical sample and dataset metadata**
- Klie et al. trained a recurrent network on about 44 million BioSample attribute–value pairs to predict missing metadata from sample titles: about 95% accuracy for genus/species and for condition/disease, 82% for strain, but 36.67% for platform and 47.32% for age (their Table 1). — [Klie et al. 2021, Database](https://pmc.ncbi.nlm.nih.gov/articles/PMC8083811) [snippet]
- MetaSRA normalises human SRA sample metadata to ontologies using graph-based reasoning with handling of misspellings and abbreviations, in a schema inspired by ENCODE (Bernstein, Doan & Dewey 2017, not opened). — [as described in Klie et al. 2021 and search summaries](https://pmc.ncbi.nlm.nih.gov/articles/PMC8083811) [snippet]
- Sundaram et al.: on 200 human lung-cancer BioSample records, field-level adherence to the data dictionary rose from 79% (original records) to 97% when GPT-4 was given a CEDAR metadata template (p < 0.01); GPT-4 alone gave no significant improvement (p = 0.2) with error rates near 20%, including an invented tissue value "lung (afflicted with cancer)". — [Sundaram et al. 2024, arXiv 2404.05893](https://arxiv.org/pdf/2404.05893) [snippet]
- A follow-up measured retrieval: average recall of dataset retrieval rose from 17.65% with raw metadata to 62.87% after GPT-4 + CEDAR standardisation. — ["Toward Total Recall", arXiv 2504.05307](https://arxiv.org/pdf/2504.05307) [snippet]
- bioCADDIE 2016 dataset retrieval challenge (DataMed): about 795,000 datasets from 19–20 repositories with heterogeneous schemas, 15 queries, evaluated by infNDCG, infAP and P@10; participants worked around heterogeneous or absent fields by query expansion (MeSH terms, word embeddings) and query reformulation rather than by imputing fields; reported gains were small (+5.0% infAP, +3.4% infNDCG for one team; best post-challenge infNDCG 0.4539) and teams cautioned the assessment set was too small to be conclusive. — [OHSU at bioCADDIE](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5737054/); [Poznan at bioCADDIE](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5846287/); [arXiv 1709.03061](https://arxiv.org/pdf/1709.03061) [all snippet]

**General dataset search**
- Google Dataset Search corpus as of March 2020: 28 million datasets from more than 3,700 sites; records lacking title or description are dropped before indexing; only 34% of datasets specify a licence and only 44% specify download information. — [Benjelloun, Chen & Noy, "Google Dataset Search by the Numbers"](https://arxiv.org/pdf/2006.06894); [Google Research blog](https://research.google/blog/an-analysis-of-online-datasets-using-dataset-search-published-in-part-as-a-dataset/) [snippet]

**Neuroimaging**
- Neurobagel annotates and queries a core set of subject-level attributes — age, sex, diagnosis, assessment availability — by mapping columns of a BIDS participants table to controlled terms; columns may be left empty for missing phenotypic values, but every subject must have an ID. — [Neurobagel annotation tool](https://neurobagel.github.io/pages/annotation-tool.html) [snippet]
- A Neurobagel bulk-annotation repository lists 790 OpenNeuro datasets of which 450 had a participants.tsv with more than a participant_id column (snapshot of unknown date). — [neurobagel/bulk_annotations (mirror)](https://github.imc.re/neurobagel/bulk_annotations) [snippet]
- Neurosynth Compose (June 2025): GPT-4 zero-shot extraction of participant demographics from full-text neuroimaging articles; on 220 articles participant counts had under 15% error, and diagnosis extraction scored above 0.8 F1 (BERTScore) on a 100-study subset. No separate figure for age. — [Neurosynth Compose blog](https://neurostuff.github.io/compose-docs/blog/2025/6/20/ai-review) [snippet]
- Dockès et al. (eLife 2025), pubget/pubextract: rule-based demographics extraction validated on 100 hand-annotated papers, with GPT-3.5 as a comparison; diagnosis is left "Unknown" when patients and controls cannot be told apart. — [Mining the neuroimaging literature, eLife](https://elifesciences.org/articles/94909/figures) [snippet]
- Turner et al. (2025): GPT-4o zero-shot annotation of neuroimaging-paper metadata reached 0.91–0.97, "similar to humans". — [Frontiers in Neuroinformatics 2025](https://www.frontiersin.org/journals/neuroinformatics/articles/10.3389/fninf.2025.1609077/pdf) [snippet]

**Product search / e-commerce**
- The problem is stated the same way as in the target system: a product with no colour value disappears when the shopper selects that colour facet, although it is the right product; attribute extraction from titles is the remedy. — [More 2016, "Attribute Extraction from Product Titles in eCommerce"](https://arxiv.org/pdf/1608.04670) [snippet]
- OpenTag is a BiLSTM-CRF tagger with active learning; SU-OpenTag encodes the target attribute and the title with BERT. GPT-4 outperformed the fine-tuned extractors SU-OpenTag, AVEQA and MAVEQA by about 10 points, reaching 91% F1 (WDC-PAVE: 1,420 offers from 87 sites, 24,583 verified attribute–value pairs); fine-tuned GPT-3.5 matched GPT-4 but generalised worse. — [Brinkmann, Shraga & Bizer, ExtractGPT](https://arxiv.org/abs/2310.12537); [Brinkmann, Baumann & Bizer, arXiv 2403.02130](https://arxiv.org/abs/2403.02130) [snippet]
- TACLR treats "no value" as a first-class outcome by adding learnable null values for product–attribute pairs without a value. — [TACLR, arXiv 2501.03835](https://arxiv.org/pdf/2501.03835) [snippet]
- PatternRAG (Amazon, EMNLP 2025 industry track) guides an LLM with existing listings to predict missing structured attributes, reporting up to 34% higher recall on test sets across three stores (recall of attribute filling, not of search). — [PatternRAG](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-industry.18.pdf) [snippet]

**Confidence of LLM extractions**
- Verbalised confidence from LLMs is typically overconfident; asking for several candidate answers before scoring improves calibration; raw token probabilities are also too sharp and are usually post-processed with temperature scaling; verbalised and token-level confidence often disagree. — [Tian et al. 2023, arXiv 2305.14975](https://arxiv.org/pdf/2305.14975v1); [arXiv 2412.14737](https://arxiv.org/pdf/2412.14737); [DiNCo, arXiv 2509.25532](https://arxiv.org/html/2509.25532v2); [arXiv 2608.04899 (Aug 2026)](https://arxiv.org/pdf/2608.04899) [all snippet]
- For extraction specifically, repeating the extraction and using agreement across runs as the confidence signal is proposed, with human checking focused on inconsistent values and on attributes the LLM did not find. — [Kyyrö & Fränti 2026, Applied Computing and Intelligence](https://www.aimspress.com/aimspress-data/aci/2026/2/PDF/aci-06-02-010.pdf) [snippet]

### Inferences
- **The "probable" tier is an uncalibrated one-feature imputer.** "README says children" is a hand-written classifier for age group with unknown precision. The literature's pattern is to make that explicit: for each dataset and each field, store a predicted value distribution (e.g. P(any participant under 13), P(contains a clinical group), P(contains autism)) from README + linked paper, produced offline once. 1,721 datasets × a handful of fields is a few thousand extraction calls in total, done once, not per query.
- **Expect field-dependent quality.** Diagnosis presence/category should be extractable with accuracy near the 0.8–0.97 range reported above; numeric age ranges are the hard case (47% in Klie et al. from titles alone; no age figure in the Neurosynth work). A coarse age-group target (infant / child / adolescent / adult / older adult) is more realistic than exact bounds.
- **Absence in text is itself graded evidence.** A paper that describes "healthy adult volunteers" contradicts "children" even with no age column; a README with no participant description is the true "possible" case. An extractor with an explicit "not stated" output (as in TACLR's null values) separates these, which the current tier 2 does not.
- **Calibrate locally; do not trust the model's own number.** Map the extractor's output (or agreement across repeated runs) to a probability with a small labelled set (section 6). With a few hundred labels, calibrate a coarse score — three or four confidence bins or a Platt fit — not a fine-grained curve.
- **Beware of training/validating only where the field exists** (section 2): accuracy measured on datasets that have an age column says little about datasets that do not; the labelled validation sample must include missing-field datasets.
- **Fit.** High. This is the standard remedy, and the catalogue is small enough to run a strong model over everything and hand-check a sample.

### Gaps
- I found no description of how OpenNeuro's own search or NEMAR treat datasets lacking age or diagnosis in filters, and no completeness statistics for those catalogues beyond the Neurobagel snapshot.
- No paper was found that measures the *search-recall* cost of missing facet values in product search or that evaluates "soft facets"/null-facet UI treatments; evidence there is a problem statement plus attribute-filling results.
- No study was found that calibrates LLM confidence specifically for field-level metadata extraction from dataset descriptions.
- All findings in this section are from search summaries; numbers should be checked against the papers before quoting.
- OpenTag (Zheng et al., KDD 2018) was not opened; it is described via the Brinkmann et al. papers.

---

## 5. Soft Boolean / fuzzy query models for conjunctions with uncertain conditions

### Takeaway
"Order by the weakest state" is the min (Gödel) t-norm and "at most one unconfirmed condition" is a weak-AND with unit weights and threshold K−1; with at most one uncertain condition, min and product give identical orders, so the two rules only disagree with a probabilistic model once two or more conditions are uncertain or once fields have different reliabilities. Averaging models (p-norm with small p, geometric mean) dilute a weak condition as the conjunction grows and are a poor fit for filter-like conditions.

### Cited Findings
- p-norm extended Boolean model (Salton, Fox & Wu 1983): for term weights w_1..w_t ∈ [0,1], sim(q_or, d) = [(w_1^p + … + w_t^p)/t]^(1/p) and sim(q_and, d) = 1 − [((1−w_1)^p + … + (1−w_t)^p)/t]^(1/p), 1 ≤ p ≤ ∞; the two-term Euclidean case is sim_and = 1 − sqrt(((1−w_1)² + (1−w_2)²)/2). — [Extended Boolean model, Wikipedia, citing CACM 26(11):1022–1036](https://en.wikipedia.org/wiki/Extended_Boolean_model) [opened; secondary]
- At p = 1 the AND and OR formulas coincide (a plain average, vector-space-like behaviour) and as p → ∞ AND tends to min and OR to max (strict Boolean/fuzzy behaviour). — [Salton, Fox & Wu 1983](https://doi.org/10.1145/182.358466) [memory; the Wikipedia page gives the range of p but not the limits]
- Lee & Fox reported p-norm average-precision gains of 79%, 106% and 210% over standard Boolean retrieval on three collections; the model is computationally expensive. — [Extended Boolean model, Wikipedia](https://en.wikipedia.org/wiki/Extended_Boolean_model) [snippet]
- Fuhr's caution: in text retrieval there was "no experimental evidence that the consideration of a Boolean query structure yields any improvement over a pure linear structure", and "many proposals for ranking in combination with Boolean queries yield significantly worse retrieval results than ranking for linear queries". — [Fuhr 1990](https://www.vldb.org/conf/1990/P696.PDF) [opened]
- Fagin: when graded answers from several subsystems are combined, min is the standard fuzzy conjunction; his algorithm's upper bound needs only that the aggregation function is monotone, and the matching lower bound that it is strict; the bounds hold "under almost any reasonable rule (including the standard min rule of fuzzy logic)". — [Fagin, "Combining Fuzzy Information from Multiple Systems", JCSS 1999](https://www.fi.muni.cz/~xkohout7/Research/clanky_cizi/ranking/Fagin99.pdf) [snippet]
- WAND (weak AND / weighted AND; Broder, Carmel, Herscovici, Soffer & Zien, CIKM 2003): WAND(X_1, w_1, …, X_k, w_k, θ) is true iff Σ_i x_i w_i ≥ θ; AND(X_1..X_k) ≡ WAND(X_1,1,…,X_k,1,k) and OR ≡ WAND(X_1,1,…,X_k,1,1); varying θ moves the operator from OR-like to AND-like. In the paper it serves as a cheap first-level filter before full scoring, cutting full evaluations by over 90% on TREC Web data with little loss. — [USPTO 7139752 (same authors)](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7139752); [CIKM 2003 paper](https://doi.org/10.1145/956863.956944); [Vespa WAND docs](https://docs.vespa.ai/en/ranking/wand.html) [snippet; definition matches my memory of the paper]
- Noisy-AND (canonical Bayesian-network model, AND/MIN family): P(Y=1 | x_1..x_n) = Π_i c_i^(1−x_i) (optionally times a leak term), where c_i is the probability that Y still holds although parent i is false; P(Y=0) is one minus that product. — [Díez & Druzdzel 2006, "Canonical probabilistic models for knowledge engineering", CISIAD-06-01](https://www.cisiad.uned.es/techreports/canonical.php) [snippet; formula via a secondary summary]

### Inferences

**Own calculation: how each combiner scores typical evidence patterns** (condition probabilities in brackets; computed for these notes, not from a source).

| Pattern | product | min | geometric mean | p-norm AND, p=2 | p-norm AND, p=5 | Łukasiewicz max(0, Σp − (K−1)) |
|---|---|---|---|---|---|---|
| A: (1, 1, 0.6) | 0.600 | 0.600 | 0.843 | 0.769 | 0.679 | 0.600 |
| F: (1, 0.6) | 0.600 | 0.600 | 0.775 | 0.717 | 0.652 | 0.600 |
| B: (0.9, 0.9, 0.9) | 0.729 | 0.900 | 0.900 | 0.900 | 0.900 | 0.700 |
| C: (1, 0.8, 0.8) | 0.640 | 0.800 | 0.862 | 0.837 | 0.816 | 0.600 |
| E: (1, 0.6, 0.6) | 0.360 | 0.600 | 0.711 | 0.673 | 0.631 | 0.200 |
| D: (1, 1, 0.3) | 0.300 | 0.300 | 0.669 | 0.596 | 0.438 | 0.300 |

Reading the table:
- **One certain, one at 0.6 (rows A, F).** Product and min both give 0.6 regardless of how many certain conditions accompany it. The p-norm and the geometric mean give a higher score for the three-condition query than for the two-condition query (0.769 vs 0.717 at p=2) because they average over the number of conditions: adding satisfied conditions "pays off" a weak one. For filter semantics, where one failed condition makes the dataset useless, that dilution is wrong; it is right only if conditions are preferences.
- **Min ignores how many conditions are weak** (A = E = 0.6); product does not (0.6 vs 0.36). Min is the correct probability only under perfect positive dependence between conditions; product only under independence; the truth lies between, and Łukasiewicz is the lower bound (perfect negative dependence). So min and product bracket the plausible range from above and from independence.
- **With the current keep rule (≤ 1 unconfirmed), min and product coincide** if confirmed ≈ 1. The current "order by weakest state" is therefore already the probability order *provided* (i) confirmed really is ≈ 1, and (ii) a given state means the same probability in every field. Point (ii) is where grounding changes results: "probable age" and "probable diagnosis" will not have the same P(T=1), and "possible" for a rare diagnosis is far below "possible" for a common attribute, so a per-field (per value-class) probability reorders items the tier ties together.
- **Count cap vs probability threshold.** "Keep iff nothing contradicted and #unconfirmed ≤ 1" is WAND with unit weights and θ = K−1 plus a veto. A threshold τ on the product reproduces it only if every single-unconfirmed pattern is above τ and every double-unconfirmed pattern below, i.e. only if p_possible > τ ≥ p_probable². With p_probable = 0.6 and p_possible = 0.3 (rows E and D) no such τ exists: the cap keeps D (0.30) and drops E (0.36), the reverse of the probability order. With p_probable = 0.5, p_possible = 0.3 it works (0.25 < 0.3). So whether the cap is defensible is an empirical question about two numbers — and it can only be answered by labelling some pairs the cap currently drops.
- **Weighted WAND is the FS rule.** Giving each state its log-likelihood-ratio weight and thresholding the sum is WAND with weights = weights of evidence; it is the same decision rule as FS thresholding and as a probability threshold. The unit-weight cap is the special case in which all non-confirmed states are equally bad.
- **Noisy-AND as the fitted form.** P(R=1 | states) = Π_c θ_{field(c), state(c)} is a noisy-AND with one "survival" parameter per (field, state). It can be fitted directly to query-level relevance labels (a Bernoulli model with log link), which sidesteps the need for condition-level labels.
- **"At least one condition confirmed or probable"** has a probabilistic reading too: a dataset whose every condition is "possible" has posterior = prior (fastLink's all-missing case), which is low for any multi-condition query; the rule is a prior-probability cut.

**Fit.** Product of calibrated per-condition probabilities (optionally in log-odds form) fits; min is an acceptable fallback and equals the product under the present cap; p-norm and averaging forms do not fit strict filters.

### Gaps
- I did not open Salton, Fox & Wu (1983), Broder et al. (2003), Fagin (1999) or Díez & Druzdzel (2006); formulas come from Wikipedia, patents by the WAND authors, a secondary summary, and memory. Fagin's formal definition of "strict" was not retrieved.
- I found no empirical comparison of min vs product vs p-norm for *structured-metadata* conjunctions with missing values (the IR comparisons are for keyword queries).

---

## 6. Calibration: estimating P(condition true | state) from a few hundred judged query–dataset pairs

### Takeaway
A plain proportion with a Beta prior per (field, state) cell, reported with a Wilson or Jeffreys interval, is the right first estimator; a ±0.1 interval needs roughly 95 labels per cell near p = 0.5, 60 near 0.8 and 35 near 0.9, so a few hundred labels supports about three to six well-estimated cells — enough for the four states pooled across fields, not for every field × state × value combination without partial pooling.

### Cited Findings
- Brown, Cai & DasGupta (2001) show the standard Wald interval has erratic coverage that persists far longer than assumed, and recommend the Wilson interval or the equal-tailed Jeffreys-prior interval for small n (n ≤ 40) and Agresti–Coull for larger n; Wilson has a closed form; Wilson, likelihood-ratio and Jeffreys coverages fluctuate around the nominal level while Agresti–Coull is somewhat conservative. — [Brown, Cai & DasGupta 2001, Statistical Science](https://projecteuclid.org/euclid.ss/1009213286); [2002 Annals paper](https://projecteuclid.org/journals/annals-of-statistics/volume-30/issue-1/Confidence-Intervals-for-a-binomial-proportion-and-asymptotic-expansions/10.1214/aos/1015362189.short) [snippet]
- Partial pooling for repeated binary trials: complete pooling y_n ~ Binomial(K_n, φ); no pooling y_n ~ Binomial(K_n, θ_n) with independent θ_n; partial pooling θ_n ~ Beta(α, β) with α = κφ, β = κ(1−φ) (φ = population mean, κ = concentration), hyperpriors φ ~ Uniform(0,1), κ ~ Pareto(1, 1.5); "The more variable the (estimate of the) population, the less pooling is applied." An alternative puts a normal prior on the log-odds. Demonstrated on Efron & Morris's 18 baseball players with 45 at-bats each; no-pooling intervals are wide because each parameter has "only 45 data items ... as opposed to 810 in the complete pooling case". — [Carpenter, Stan case study "Hierarchical Partial Pooling for Repeated Binary Trials"](https://mc-stan.org/learn-stan/case-studies/pool-binary-trials.html) [opened]
- Platt (sigmoid) calibration fits p(y=1 | f) = 1/(1 + exp(A f + B)) by maximum likelihood and "is most effective for small sample sizes"; isotonic regression is more flexible but "more prone to overfitting, especially on small datasets", and performs as well as or better than sigmoid only "when there is enough data (greater than ~ 1000 samples)". Temperature scaling learns one parameter T on a hold-out set and does not change the arg-max. — [scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration.html) [opened]
- Proper scoring rules (Brier score, log loss) measure calibration and discrimination together, so "a lower Brier loss ... does not necessarily mean a better calibrated model"; reliability diagrams plot mean predicted probability per bin against the observed fraction of positives. — [scikit-learn calibration guide](https://scikit-learn.org/stable/modules/calibration.html) [opened]
- The Robertson–Spärck Jones estimator adds 0.5 to each cell of the 2×2 relevance table when estimating term weights from small relevance samples (reading the 0.5 as a Jeffreys Beta(½, ½) prior is my gloss). — [Robertson & Spärck Jones 1976](https://doi.org/10.1002/asi.4630270302) [memory]
- Fuhr's attribution rule for deriving condition-level labels from query-level judgements (relevant ⇒ correct on every condition; not relevant ⇒ treated as incorrect on the conditions) — see section 3. — [Fuhr 1990](https://www.vldb.org/conf/1990/P696.PDF) [opened]

### Inferences

**Estimators (standard formulas; own statement and calculation).**
- Beta-binomial: with k "condition true" out of n labelled pairs in a cell and prior Beta(a, b), the posterior is Beta(a + k, b + n − k) with mean (k + a)/(n + a + b). Laplace: a = b = 1. Jeffreys: a = b = ½. An informative prior centred on the pooled rate for that state, e.g. a = κφ_state, b = κ(1 − φ_state) with κ ≈ 5–10 pseudo-observations, is the hand-made version of partial pooling.
- Wilson 95% interval: centre (p̂ + z²/2n)/(1 + z²/n), half-width z·sqrt(p̂(1−p̂)/n + z²/4n²)/(1 + z²/n), z = 1.96.

**How many labels for ±0.1 (95%)? Own calculation.**

| Labels in the cell (n) | half-width at p̂ = 0.5 | at p̂ = 0.8 | at p̂ = 0.9 |
|---|---|---|---|
| 10 | 0.26 | 0.23 | 0.19 |
| 20 | 0.20 | 0.17 | 0.14 |
| 30 | 0.17 | 0.14 | 0.11 |
| 50 | 0.13 | 0.11 | 0.085 |
| 75 | 0.11 | 0.089 | 0.067 |
| 100 | 0.096 | 0.078 | 0.060 |
| 200 | 0.069 | 0.055 | 0.042 |
| 400 | 0.049 | 0.039 | 0.030 |

(Wilson; Jeffreys intervals agree to within about 0.01.) Smallest n with Wilson half-width ≤ 0.1: 93 at p̂ ≈ 0.5, 60 at 0.8, 34 at 0.9; the Wald formula n = z²p(1−p)/0.1² gives 96, 61, 35. For ±0.05 multiply by about four (384 at p = 0.5).

**What a few hundred labels can and cannot support.**
- Four states pooled over all fields: yes, if the labelled pool has roughly 35–95 pairs per state. In a pool drawn from kept results, "contradicted" is absent by construction and "confirmed" dominates, so the scarce cells are probable and possible — sample those deliberately (stratified by state) rather than judging top results.
- Field × state (say 5 fields × 3 uncertain states = 15 cells): about 15–25 labels per cell → half-widths of roughly 0.15–0.2. Use partial pooling: θ_{f,s} ~ Beta(κφ_s, κ(1−φ_s)), or logit θ_{f,s} = μ_s + α_f + ε_{f,s}. A monotonicity constraint θ_confirmed ≥ θ_probable ≥ θ_possible ≥ θ_contradicted within a field is a cheap, sensible regulariser.
- Field × state × value (autism vs depression vs healthy): not estimable from labels alone. Use a value-class covariate (majority/default value vs minority value; or the catalogue base rate of the value as a prior-odds offset, the term-frequency idea from section 1).

**Turning query-level judgements into condition-level labels.**
- The current keep rule helps: every kept pair has at most one unconfirmed condition. If confirmed ≈ certain, then for such a pair "dataset relevant to the query" ⇔ "the single unconfirmed condition is true". So existing judged pairs are directly usable as labels for P(T=1 | field, state) of their one unconfirmed condition.
- Check the premise with all-confirmed pairs: their relevance rate estimates θ_confirmed^K (plus query-parsing errors). If it is clearly below 1, fit the noisy-AND form P(R=1) = Π_c θ_{f(c),s(c)} to all pairs jointly instead.
- Selection caveat: pairs with two or more unconfirmed conditions, and contradicted pairs, are outside the kept pool; their probabilities — the ones that decide whether the cap and the veto are right (section 5) — require judging a sample of currently dropped pairs.

**Validity checks worth the labels.**
- Pairs from the same query (and repeated datasets) are not independent; the effective sample size is below the pair count. Report intervals from a bootstrap that resamples queries, and validate by leaving whole queries out.
- For a learned score (LLM extractor confidence, summed log-odds), calibrate with a two-parameter Platt fit or 3–4 quantile bins with Beta posteriors; isotonic regression is not advisable below roughly a thousand labels.
- Judge calibration with a reliability table per state (predicted vs observed with intervals) rather than one global Brier score.

**Fit.** Good, with the explicit limit above: ground the four states (and the per-field differences that are large) in data; treat finer distinctions as priors to be refined as labels accumulate.

### Gaps
- Brown, Cai & DasGupta was not opened (abstract-level summary only); the Wilson and Jeffreys formulas and all interval widths are standard formulas computed for these notes.
- Niculescu-Mizil & Caruana (2005) and Platt (1999) were not opened; the small-sample guidance is taken from the scikit-learn guide.
- The Stan case-study excerpt was truncated before the log-odds model and contains no explicit statement about shrinkage of small groups.
- I found no published study on label requirements for calibrating metadata-match states in dataset search; the numbers are generic binomial arithmetic.

---

## 7. Recent work (2023–2026): retrieval and QA over incomplete tables / KBs, text-to-SQL with missing values, LLM "soft filters" and semantic operators

### Takeaway
The 2024–2026 systems literature (LOTUS, Palimpzest, DocETL, UQE, Snowflake Cortex AISQL, BigQuery AI.IF) replaces brittle predicates with per-row LLM judgements and concentrates on cutting their cost with proxy-model cascades that carry precision/recall targets; none of it produces a calibrated probability that a row satisfies a predicate, and its cost model (one LLM call per row per predicate) argues for extracting attributes offline rather than filtering at query time. Work aimed specifically at missing values in text-to-SQL or table QA is thin.

### Cited Findings

**Semantic operators and LLM filters**
- LOTUS defines semantic operators (filter, join, top-k, group-by, …) by a "gold algorithm"; for `sem_filter` that is one LLM call per tuple returning a Boolean. The optimised filter is a cascade: a small proxy model scores each tuple (log-probabilities of True/False, rescaled by quantiles), a sample is labelled by both proxy and oracle, and two thresholds τ+ and τ− are learned to meet a precision target γ_P and a recall target γ_R with failure probability δ; tuples above τ+ pass, below τ− are rejected, and those in between go to the oracle. Defaults: targets 0.9, δ = 0.2, sample 0.01% of the data with a minimum of 100. — [Patel et al., LOTUS, arXiv 2407.11418 (VLDB 2025)](https://arxiv.org/html/2407.11418) [opened]
- LOTUS results: FEVER fact-checking (1,000 claims): 91.2% accuracy unoptimised in 329 s batched, 91.0% optimised in 190 s, vs FacTool 80.9% in 5,396 s; observed precision/recall stayed near targets over 20 trials. BioDEX (250 articles, multi-label join against a large label set): LOTUS join + rank RP@5 0.265 with 5,869 LM calls in 2,503 s; DocETL 0.262 with 13,433 calls; UQE 0.115 with 15,000 calls; a naive nested-loop LLM join was estimated at 6.1 million calls and about 2.1 million seconds. Oracle model Llama-3-70B on 4×A100; proxies Llama-8B / TinyLlama; E5 embeddings. — [LOTUS](https://arxiv.org/html/2407.11418) [opened]
- LOTUS describes DocETL and UQE as optimising LLM operations empirically without formal accuracy guarantees. — [LOTUS v3](https://arxiv.org/html/2407.11418v3) [snippet]
- Palimpzest: declarative AI analytics with an optimiser trading runtime, cost and quality; on legal discovery, real-estate search and medical schema matching a plan ran 3.3× faster and 2.9× cheaper than the baseline with better quality; with parallelism, up to 90.3× speed-up at 9.1× lower cost than single-threaded GPT-4 while keeping F1 within 83.5% of the baseline. — [Liu et al., Palimpzest, arXiv 2405.14696](https://arxiv.org/abs/2405.14696) [opened, abstract]
- DocETL: agent-driven rewriting of LLM document pipelines with task-specific validation prompts; plans "25 to 80% more accurate" than well-engineered baselines on four document-analysis tasks. — [Shankar et al., DocETL, arXiv 2410.12189](https://arxiv.org/abs/2410.12189) [opened, abstract]
- Snowflake Cortex AISQL (production): AI_FILTER, AI_JOIN, AI_CLASSIFY, AI_AGG; model cascades for AI_FILTER route most rows to a cheap proxy and uncertain rows to an oracle model, giving 2–6× speed-ups at 90–95% of oracle quality; the engineering blog reports a mean 2.9× speed-up at 95.7% of oracle quality over six benchmarks and 5.85× on NQ; rewriting semantic joins as classification cut cost 15–70×; the cost and selectivity of AI predicates "cannot be inferred from historical statistics". — [Cortex AISQL, arXiv 2511.07663](https://arxiv.org/html/2511.07663v3); [Snowflake engineering blog](https://www.snowflake.com/en/blog/engineering/cortex-aisql-query-optimization/) [snippet]
- BigQuery AI.IF: a natural-language condition evaluated by Gemini, returning BOOL, usable in WHERE or ON; charged per model call; documented practice is to apply cheap structured predicates first; if the model call fails the function returns NULL — so the row is dropped by the WHERE clause. — [BigQuery AI.IF reference](https://docs.cloud.google.com/bigquery/docs/reference/standard-sql/bigqueryml-syntax-ai-if); [Google Cloud blog](https://cloud.google.com/blog/products/data-analytics/sql-reimagined-for-the-ai-era-with-bigquery-ai-functions) [snippet]
- SemBench (Nov 2025; v2 March 2026) benchmarks LOTUS, Palimpzest, ThalamusDB and BigQuery on semantic filters, joins, maps, ranking and classification over text, image and audio scenarios; the abstract gives no numbers. Third-party summaries say no system dominates (BigQuery strongest overall on one scenario, LOTUS cheapest on another, several systems lacking operators). — [SemBench, arXiv 2511.01716](https://arxiv.org/abs/2511.01716) [opened, abstract]; [third-party summary](https://www.themoonlight.io/review/sembench-a-benchmark-for-semantic-query-processing-engines) [snippet, machine-generated]
- A 2025 benchmark of unstructured-data analysis systems reports UQE as cheapest on most filter workloads because it trains a regression model to decide the filter, Palimpzest cheaper than LOTUS and DocETL through filter ordering, and DocETL the most expensive for extraction. — [arXiv 2510.27119](https://arxiv.org/pdf/2510.27119) [snippet]
- A June 2026 paper on fast LLM semantic filtering uses BARGAIN, ScaleDoc and CSV as baselines and notes BARGAIN's proxy scan over all documents is itself a substantial cost. — [arXiv 2606.08090](https://arxiv.org/pdf/2606.08090) [snippet]

**QA over databases and incomplete data**
- TAG (table-augmented generation): query synthesis → query execution → answer generation. On 80 BIRD-derived questions needing world knowledge or semantic reasoning, exact match was 0.17 for text-to-SQL, 0.00 for RAG, 0.02 for retrieval + LM rank, 0.13 for text-to-SQL + LM, and 0.55 for hand-written TAG pipelines (LOTUS), at 2.94 s average execution time vs 5.63 s for text-to-SQL (Llama-3.1-70B on 8×A100). — [Biswal et al., TAG, arXiv 2408.14717](https://arxiv.org/html/2408.14717) [opened]
- A 2025 controlled study of table QA finds NL2SQL and hybrid pipelines fail on incomplete schemas and NaN-heavy tables where an LLM reading the table can infer the missing value from context, and observes that most NL2SQL datasets assume idealised schemas. — ["Same Content, Different Representations", arXiv 2509.22983](https://arxiv.org/pdf/2509.22983) [snippet]
- BIRD is described as the first text-to-SQL benchmark with realistic "dirty" data including null values. — [cited in ClaimDB, arXiv 2601.14698](https://arxiv.org/html/2601.14698v1) [snippet]
- Incomplete knowledge-graph QA: Generate-on-Graph defines IKGQA (the graph lacks some triples needed for each question) and lets the LLM generate the missing triples while exploring; it outperforms prior methods on two datasets (no numbers in the abstract). — [Xu et al., EMNLP 2024](https://aclanthology.org/2024.emnlp-main.1023) [opened, abstract]
- Dataset-retrieval effect of repairing metadata with an LLM: recall 17.65% → 62.87% (section 4). — [arXiv 2504.05307](https://arxiv.org/pdf/2504.05307) [snippet]

### Inferences
- **What these systems measure is agreement with an oracle LLM, not truth.** LOTUS's guarantee is precision/recall "with respect to a gold algorithm" (the big model's own per-row verdict). That is a cost-control guarantee; it says nothing about P(row truly satisfies the predicate), and none of the systems returns a per-row probability. They are not a substitute for the calibration in section 6.
- **The cascade is the tier system with learned thresholds.** Proxy score above τ+ = confirmed, below τ− = rejected, in between = "send to the expensive judge". The transferable idea: learn the two thresholds from a labelled sample of about 100+ items to hit a stated precision and recall, instead of fixing tiers by hand; and send only the uncertain band (tiers 1 and 2) to an LLM or a human.
- **Cost shape for this catalogue.** A query-time semantic filter is one LLM call per dataset per uncertain condition: up to 1,721 calls per condition without pre-filtering, or only the uncertain band (roughly the datasets with the field missing — about half for age) with it. LOTUS's batched figures (190–329 s for 1,000 claims through a multi-step pipeline on four A100s, i.e. about 0.2–0.3 s per item) put a full pass over 1,721 rows at the order of minutes on comparable hardware — not interactive. Because the catalogue is small and static, the economical design is the opposite of these systems' focus: run the extraction once offline for every dataset and field, store value + calibrated probability, and keep query time purely structured. Query-time LLM judgement is then needed only for conditions that no stored field covers.
- **NULL behaviour persists in the new operators.** BigQuery AI.IF returning NULL on failure, and therefore dropping the row, is the same three-valued-logic trap as in section 3; any LLM-backed filter needs an explicit "unknown" outcome that is kept and ranked rather than dropped.
- **Text-to-SQL is not the place the missing-data problem gets solved.** The recent evidence (TAG's 0.17 vs 0.55; the incomplete-schema failures) says that generated SQL inherits strict NULL semantics and that gains come from adding a semantic step around it — consistent with keeping the tier/probability layer outside the generated SQL.
- **Fit.** Semantic-operator engines: low as infrastructure (built for 10⁴–10⁹ rows), moderate as a source of the cascade-with-targets idea. Offline LLM extraction + local calibration: high.

### Gaps
- I found no 2023–2026 paper that benchmarks text-to-SQL specifically on NULL / missing-value semantics (e.g. whether generated filters wrongly exclude NULL rows), and none proposing probability-ranked answers for text-to-SQL over incomplete tables.
- SemBench's per-system cost and quality numbers were not read from the paper; the scenario-level statements come from machine-generated third-party summaries and should not be quoted as fact.
- Dollar costs: the LOTUS and TAG papers report time and call counts on self-hosted Llama models, not prices; Snowflake and BigQuery per-row prices were not found. No cost figure in dollars is given here.
- UQE and BARGAIN were not opened; they are described through other papers' summaries. The Cortex AISQL figures differ between arXiv versions (2–6× vs 2–8×) per the search summary.
- Generate-on-Graph's accuracy numbers and the name of its second dataset were not retrieved.

---

### Cross-question summary of fit (inference; consolidates the judgements above)

| Method | What it would give the target system | Fit for 1,721 records, a few hundred labelled pairs |
|---|---|---|
| Fellegi–Sunter levels and log2(m/u) weights | Principled meaning for the four states; prior + summed weights → probability; clerical-review band = uncertain tier | Good as a framework. Estimate weights from labels, not by FS-style EM |
| Missing = weight 0 (fastLink, Splink default, Sadinle) | "Possible" ⇒ fall back to the base rate | Only where missingness is uninformative; not for diagnosis |
| Missing as its own level with estimated weight / direct P(T \| field, state) | Handles informative (MNAR) missingness; value-class-specific | Good; needs about 35–95 labels per cell or partial pooling |
| Latent-class (Dawid–Skene) model over several noisy indicators per attribute | Label-free estimates of each indicator's reliability | Plausible; untested for this use; needs ≥ 3 indicators per attribute |
| Fuhr 1990 probabilistic model for nulls and vague predicates | Null → distribution from similar objects; ranking instead of filtering; label attribution from query-level judgements | Conceptually the best match; no modern implementation needed |
| Probabilistic-DB possible-worlds ranking; expected rank | Semantics for "rank by probability"; a principled way to combine a relevance score with membership uncertainty | Vocabulary and tie-breaking rule only; systems unnecessary |
| Product of calibrated condition probabilities (noisy-AND) | Replaces "weakest state" and the count cap by one number and one threshold | Good; watch within-dataset dependence when > 1 condition is uncertain |
| Min t-norm (current ordering) | Upper bound on the joint probability; identical to product under the current cap | Acceptable; loses field-specific differences |
| p-norm / averaging soft-AND | Smooth ranking for preference-like conditions | Poor for filter-like conditions (dilution) |
| WAND with unit weights (current cap) | Simple, explainable | Defensible only if p_possible > p_probable² empirically |
| Offline text → attribute prediction (LLM or classifier) with local calibration | Turns "possible" into graded evidence for about half the catalogue | High; age is the hard field |
| Query-time LLM semantic filters (LOTUS, AISQL, AI.IF) | Fallback for conditions with no stored field; cascade thresholds with precision/recall targets | Low as infrastructure; borrow the cascade idea |
| Beta-binomial + Wilson/Jeffreys intervals; hierarchical pooling; Platt scaling | The actual numbers and their uncertainty | Required; isotonic regression not advisable at this label count |
