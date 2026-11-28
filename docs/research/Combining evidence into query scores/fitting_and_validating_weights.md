# Fitting and validating evidence weights and a combination rule from a small, pooled, LLM-judged label set

Reading conventions used throughout:
- "(opened)" = I read the page itself. "(abstract/snippet only)" = I only saw the abstract or a search summary. "(unverified)" = cited from memory, source not opened in this session; the link is where the claim should be checked.
- Everything under "Inferences" is my own reasoning or arithmetic, not a sourced fact. Arithmetic was computed in this session (Wilson intervals, sample-size formulas, power).
- Two pages could not be opened at all: the full text of van Smeden et al. 2019 (PMC blocked, Utrecht PDF 403) and the 2001 Ng and Jordan PDF. Their numbers below come from abstracts or from another opened paper that reproduces them.

## 1. Which model family: logistic regression on evidence indicators, correlated evidence, interactions, regularisation

### Takeaway
Logistic regression on per-clause evidence indicators is the standard way to get additive log-odds weights; it gives the same form as naive Bayes / Fellegi–Sunter weights but does not double-count correlated pieces of evidence, at the price of needing more data per parameter. With cells of 20–100 rows, fit it penalised (ridge, Firth with intercept correction, or weakly informative priors), not by plain maximum likelihood.

### Cited Findings
- Ng and Jordan compare naive Bayes with "its discriminative analog, logistic regression": the discriminative model has lower (or equal) asymptotic error, but the generative model "may also approach its (higher) asymptotic error much faster" (abstract/snippet only). — [Ng & Jordan, NIPS 2001](https://papers.nips.cc/paper/2001/hash/7b7a53e239400a13bd6be6c91c4f6c4e-Abstract.html)
- The often-quoted sample complexity from that paper (naive Bayes needs on the order of log n examples in n features, logistic regression on the order of n) could not be confirmed from the text I saw; the search summary itself flagged it as recalled, not read (unverified). — [Ng & Jordan PDF](https://www.cs.cmu.edu/afs/cs.cmu.edu/usr/guestrin/www/Class/10701/readings/ng-jordan-2001.pdf)
- Fellegi–Sunter record linkage scores a pair by summing per-field log-likelihood-ratio weights, log(m/u) for agreement and log((1−m)/(1−u)) for disagreement, which presupposes conditional independence of the fields (unverified, standard statement of the 1969 paper). — [Fellegi & Sunter 1969, JASA](https://doi.org/10.1080/01621459.1969.10501049)
- Firth's penalised likelihood keeps coefficients finite under separation ("its coefficients are finite even when estimated on a data set that is separated") and "can be used to improve the accuracy of regression coefficients and alleviate the problems associated with separation"; separation becomes more likely "with decreasing sample size and increasing number of covariates" (abstract/intro). — [van Smeden et al. 2016, BMC Med Res Methodol](https://pmc.ncbi.nlm.nih.gov/articles/PMC5122171)
- Firth's penalty has a cost for probabilities: "bias towards 1/2 is introduced in the predicted probabilities", worse the more unbalanced the outcome; in a 2×2 example the mean Firth prediction was 6.38%, about 11.6% above the observed event rate. Two fixes: FLIC (re-estimate the intercept after the Firth fit so the mean prediction equals the observed share; slopes unchanged) and FLAC (extra covariate; the authors slightly prefer it for lower RMSE). Both are in the R package logistf (abstract/snippet only). — [Puhr, Heinze et al. 2017, Stat Med (arXiv copy)](https://arxiv.org/abs/2101.07620v1)
- A default weakly informative prior for logistic regression: independent Cauchy priors, centre 0, scale 2.5, on coefficients of inputs scaled to SD 0.5; "in the simplest setting is a longer-tailed version of the distribution attained by assuming one-half additional success and one-half additional failure"; gives finite answers under complete separation; beat Gaussian and Laplace priors in cross-validation on a corpus of datasets (abstract/snippet only). — [Gelman, Jakulin, Pittau & Su 2008, Ann Appl Stat](https://projecteuclid.org/journals/annals-of-applied-statistics/volume-2/issue-4/A-weakly-informative-default-prior-distribution/10.1214/08-AOAS191.short)
- In the large simulation of van Smeden et al. 2019, models were fitted with maximum likelihood, ridge, lasso and Firth's correction, and out-of-sample performance was driven by number of predictors, total sample size and events fraction (abstract only; the per-method results were not readable). — [van Smeden et al. 2019, Stat Methods Med Res](https://pmc.ncbi.nlm.nih.gov/articles/PMC6710621)
- Harrell's "Regression Modeling Strategies" and Steyerberg's "Clinical Prediction Models" are the standard texts for pre-specifying a small model, penalising it, and validating by bootstrap instead of a single split (unverified, not opened; the commonly quoted Harrell rule is no more than m/15 candidate parameters with m = the smaller of events and non-events). — [Harrell, RMS course notes](https://hbiostat.org/rms/)

### Inferences
- Equivalence: with binary indicators, naive Bayes produces a score of the form intercept + sum of per-indicator log-likelihood ratios, i.e. exactly the linear-in-log-odds form of logistic regression. If the indicators are conditionally independent given relevance, both converge to the same weights; if they are correlated (title and README both name the value because the README copies the title), naive Bayes adds both full weights and overstates the odds, while logistic regression splits the shared information between them. This is the main reason to prefer the regression for "several agreeing pieces" (own reasoning, consistent with Ng & Jordan).
- The owner's wanted shape maps onto the model directly: per-piece strengths = main-effect coefficients; "diminishing returns when pieces agree" = a negative interaction coefficient for "two pieces hold" (or a saturating count term, see section 3). A fitted negative interaction is the empirical measure of how correlated the pieces are; a zero interaction means the pieces add in log-odds (which, on the probability scale, already saturates as the share approaches 1).
- Additive log-odds across AND-ed clauses is itself one specific combination rule (close to a product of odds ratios). A logistic model with one block of indicators per clause therefore cannot by itself tell "product" from "minimum"; that needs either a clause-by-clause interaction term fitted on rows with two unconfirmed clauses, or the direct comparison in section 7.
- Partial pooling fits this data shape: write each weight as (field effect) + (evidence-kind effect) + (small field-by-kind deviation shrunk toward zero). A cell with 21 rows then borrows from the same evidence kind in other fields. The measured cells warn that pooling must not be total: "not recorded" is 29% for age but 3% for diagnosis, so the field-by-kind deviation is real and large for that pair (own reasoning from the numbers in the brief).
- Rows are clustered within questions (167 development questions). Standard errors from a plain logistic fit will be too small; use a cluster (by question) bootstrap or a random intercept per question (own reasoning; the design effect is roughly 1 + (m − 1)·ICC for m rows per question).

### Gaps
- I could not open a primary source that directly compares ridge, Firth and hierarchical priors for indicator cells of 20–100 rows; the recommendation to penalise is a synthesis of the sources above.
- No source found that treats "two pieces of evidence agree" interaction terms specifically for retrieval evidence; the interaction framing is my own.

## 2. How many parameters a few thousand labels support

### Takeaway
The "10 events per variable" rule has weak support; current guidance sizes a model by total n, positive share, number of candidate parameters and expected fit. By those formulas a few thousand labels support on the order of 10–30 pre-specified parameters, but the binding limits here are the smallest cells and the number of independent questions, not the total row count.

### Cited Findings
- Peduzzi et al. 1996: Monte Carlo study on 673 patients with EPV of 2, 5, 10, 15, 20, 25; below 10 EPV coefficients were biased in both directions and variance estimates unreliable; at 10 or more "no major problems" (abstract/snippet only). — [Peduzzi et al. 1996, J Clin Epidemiol](https://pubmed.ncbi.nlm.nih.gov/8970487/)
- van Smeden et al. 2016: "The current evidence supporting EPV rules for binary logistic regression is weak"; of three earlier simulation studies only Peduzzi supports the threshold; results "can be dominated by even a few simulated data sets" with separation; problems at low EPV also depend on total sample size. — [van Smeden et al. 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5122171)
- van Smeden et al. 2019: "EPV does not have a strong relation with metrics of predictive performance, and is not an appropriate criterion"; out-of-sample performance "can better be approximated by considering the number of predictors, the total sample size and the events fraction" (abstract only). — [van Smeden et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6710621)
- Riley et al. 2020 (opened) give four criteria for a binary outcome; take the largest n:
  - B1, overall outcome share to within ±0.05: "at least 385" at a share of 0.5; 139 and 246 at shares 0.1 and 0.2.
  - B2, mean absolute prediction error about 0.05 (for 30 or fewer candidate parameters): 10 parameters at share 0.3 need at least 461 rows (13.8 events per parameter).
  - B3, expected shrinkage of predictor effects of 10% or less (factor 0.9): 20 parameters with anticipated Cox–Snell R² 0.1 need 1,698 rows.
  - B4, optimism in apparent Nagelkerke R² of 0.05 or less: R²cs 0.2 at share 0.05 needs 1,079.
  - "The required EPP is actually context specific"; candidate parameters count, not only those kept ("the amount of model overfitting is dictated by the total number of predictor parameters considered").
  - Maximum Cox–Snell R² by outcome share: 0.75 at 0.5, 0.71 at 0.3, 0.48 at 0.1, 0.33 at 0.05; if nothing better is known, assume the model reaches 15% of the maximum. — [Riley et al. 2020, BMJ 368:m441](https://www.bmj.com/content/368/bmj.m441)
- The underlying method paper is Riley et al. 2019, Stat Med 38(7):1276–1296 (abstract/snippet only). The formulas sit in figures I could not read: I recalled B3 as n = p / ((S − 1)·ln(1 − R²cs/S)) and B2 as ln(MAPE) = −0.508 + 0.259·ln(share) + 0.504·ln(P) − 0.544·ln(n). Both reproduce the BMJ worked numbers exactly (1,698 and 0.050 at n = 461), so I treat them as correct, but the formula text itself is unverified. — [Riley et al. 2019, Stat Med](https://pmc.ncbi.nlm.nih.gov/articles/PMC6519266)

### Inferences
- Applying B3 (shrinkage 0.9) to this project, rows needed by number of parameters p and assumed Cox–Snell R²:

  | p | R²cs 0.1 | R²cs 0.2 | R²cs 0.3 |
  |---|---|---|---|
  | 8 | 679 | 318 | 197 |
  | 15 | 1,274 | 597 | 370 |
  | 30 | 2,547 | 1,194 | 740 |

  The evidence states separate relevance strongly (86% versus 3–46%), so R²cs of 0.2–0.3 is plausible; 3,000 independent rows would then cover about 30 parameters, and even at a pessimistic 0.1 about 30.
- Applying the B2 formula with 3,000 rows and a 40% relevant share (the share is my assumption; the brief does not give it): expected mean absolute error in predicted probability is about 0.017 with 8 parameters, 0.024 with 15, 0.034 with 30. With 1,000 effective rows and 15 parameters it is about 0.043.
- These formulas assume independent rows and average over the covariate space. Three reasons the real budget is smaller: (a) rows cluster in 167 questions, so the effective sample is smaller than the row count; (b) the precision of each indicator weight is set by its own cell (a 21-row cell gives a log-odds standard error near 0.5 regardless of the 3,000 total); (c) labels are noisy (section 6). A defensible working budget is about 10–15 pre-specified parameters: one per (field, evidence state) that actually occurs, one or two corroboration terms, and no free field-by-field interactions.
- Interaction between two unconfirmed clauses cannot be fitted at all from the current data ("hardly any judged row has two unconfirmed conditions"); adding the term would produce separation or a prior-dominated estimate. That parameter needs new labels (section 7), not a cleverer estimator.

### Gaps
- The exact per-method results of van Smeden 2019 (calibration slope under ridge/lasso/Firth, variability of the shrinkage amount) were not readable; do not quote them from these notes.
- The positive share and rows-per-question distribution of the label set are unknown to me, so the budget above is conditional on the assumed values.

## 3. Monotonicity and the shape of the corroboration term

### Takeaway
Guarantee "more or stronger evidence never lowers the score" by construction: order the evidence states, constrain coefficients to be non-negative and ordered, and model corroboration with one saturating term rather than a free coefficient per count. Isotonic and shape-constrained additive fits are the non-parametric check on that shape, not the production model at this sample size.

### Cited Findings
- Shape-constrained additive models (monotone increasing/decreasing, concave smooths via constrained P-splines; R package scam) extend GAMs to guarantee monotone terms (unverified, not opened). — [Pya & Wood 2015, Statistics and Computing](https://link.springer.com/article/10.1007/s11222-013-9448-7)
- "Isotonic calibration is a powerful non-parametric method that is however prone to overfitting on smaller datasets; hence a parametric method based on the logistic curve is commonly used" (abstract). — [Kull, Silva Filho & Flach 2017, AISTATS](https://proceedings.mlr.press/v54/kull17a.html)
- Isotonic regression as a monotone score-to-probability map goes back to Zadrozny and Elkan (unverified, not opened). — [Zadrozny & Elkan 2002, KDD](https://doi.org/10.1145/775047.775151)

### Inferences
- With indicator features, monotonicity reduces to sign and order constraints on coefficients: confirmed ≥ named in title/README/paper ≥ weaker text match ≥ not recorded, within each field. This can be enforced with a bounded optimiser (non-negative increments between adjacent states) or with ordered priors; it removes no real flexibility and stops a 21-row cell from producing a reversed order by chance.
- Corroboration term. Free coefficients per count (1, 2, 3+ agreeing pieces) cost one parameter per level and can come out non-monotone; a single term such as b·log(1 + n) or b·n/(k + n) costs one (or two) parameters and is monotone and concave by construction when b ≥ 0. Recommended procedure: fit the free-per-count version once as a diagnostic (with cluster-bootstrap intervals), check that its estimates are compatible with a concave curve, then adopt the one-parameter form. If counts above 2 are rare, the data cannot distinguish log(1 + n) from n/(k + n); pick one on grounds of interpretability and say so.
- A logistic link already gives diminishing returns on the probability scale near 1. A separate saturating term is only needed if returns diminish on the log-odds scale too, which is exactly what correlated pieces (title and README repeating each other) produce. The interaction coefficient from section 1 tests this.
- Minimum over clauses is monotone but flat in all non-minimal clauses; product is strictly monotone in every clause. That difference (does improving a non-worst clause move the score?) is itself a testable prediction on ranking data, separate from the calibration test in section 7.

### Gaps
- I opened no primary source on constrained (sign/order-restricted) logistic regression or on fitting saturating count terms; this section is mostly inference and the two shape-constraint references are unverified.

## 4. Calibration: whether scores mean the same thing across queries

### Takeaway
Ranking metrics are computed within each query and cannot show whether a score of 0.4 means the same in two queries; that needs calibration checks on pooled rows (reliability by score band, Brier score, calibration slope and intercept). With a few thousand rows, use parametric recalibration (logistic/Platt or beta) and coarse equal-mass bands; binned calibration error is biased upward in small samples.

### Cited Findings
- Beta calibration is a three-parameter family that contains the logistic (Platt) map and the identity; "fitting it is as easy as fitting a logistic curve"; reported as "superior to logistic calibration and the preferred calibration method for smaller datasets", with gains for naive Bayes and AdaBoost in the conference paper and for more classifiers in the journal version (abstract/snippet only). — [Kull, Silva Filho & Flach 2017, AISTATS](https://proceedings.mlr.press/v54/kull17a.html); [journal version, Electron. J. Stat.](https://projecteuclid.org/euclid.ejs/1513306867)
- The standard binned calibration-error estimator is biased, and the bias is worst for models that are in fact well calibrated; equal-mass bins have lower bias than equal-width bins; recommended alternatives are a debiased estimator and "ECE_sweep" (equal-mass bins, as many as keep the reliability curve monotone) (abstract/snippet only). — [Roelofs et al. 2022, AISTATS](https://proceedings.mlr.press/v151/roelofs22a.html)
- Temperature scaling (one parameter dividing the logits) is the single-parameter version of Platt scaling and was found sufficient for many neural classifiers (unverified, not opened). — [Guo et al. 2017](https://arxiv.org/abs/1706.04599)
- Platt scaling tends to beat isotonic regression when the calibration set is small (commonly quoted as under roughly 1,000 examples), isotonic wins with more data (unverified, not opened). — [Niculescu-Mizil & Caruana 2005, ICML](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf)
- The Brier score decomposes into reliability, resolution and uncertainty (unverified, not opened). — [Murphy 1973, J. Appl. Meteorol.](https://doi.org/10.1175/1520-0450(1973)012<0595:ANVPOT>2.0.CO;2)
- LLM-judge studies show the same gap between ranking agreement and level agreement: methods "may systematically overestimate or underestimate relevance scores despite high-ranking agreement", hence "the importance of calibration when aggregating synthetic judgments" (opened). — [Rahmani et al. 2025, Judging the Judges](https://arxiv.org/html/2502.13908v1)

### Inferences
- If the score is itself the output of a logistic model fitted on these labels, it is calibrated in-sample by construction; the informative checks are (a) held-out calibration on the 60 questions, (b) calibration within subgroups (per field, per number of clauses, per evidence state), and (c) per-question calibration-in-the-large. A score can be well calibrated overall and badly off for two-clause queries.
- Why ranking metrics are not enough: nDCG, AP and precision at k are invariant to any monotone transformation applied within a query, including a different transformation per query. A score that is 0.8 for the best row of every query scores identically to one that correctly says 0.9 in one query and 0.2 in another. Any use of the score as an absolute quantity (thresholds, tier labels, "probably relevant" wording, comparing across queries) needs calibration evidence.
- Practical reporting at this sample size: 5 equal-mass bands (not 10–15), a Wilson interval per band, calibration intercept and slope from a logistic recalibration fit with question-clustered bootstrap intervals, and the Brier score next to a baseline that predicts the overall share. A calibration slope below 1 on the held-out questions is the direct sign of overfitting (the quantity Riley's criterion B3 tries to keep above 0.9).
- Calibration is measured against the LLM judge's labels. If the judge is lenient (section 6), a "calibrated" score is calibrated to the judge and overstates the share a human would accept. A human-labelled sample can be used to recalibrate with one extra intercept.

### Gaps
- No source opened that gives a minimum sample size for a reliability diagram or for calibration slope precision; Riley et al. have a 2024 BMJ paper on validation sample size that I did not open.
- Platt 1999, Guo 2017, Niculescu-Mizil & Caruana 2005 and Murphy 1973 are cited from memory.

## 5. Pooled, incomplete judgments

### Takeaway
A pool is not a random sample: judged rows are the ones existing systems ranked high, so relevance shares measured on judged rows are biased estimates for rows a changed system newly retrieves, and unjudged rows cannot be assumed non-relevant. The remedies are measures that ignore or model unjudged rows (bpref, condensed lists, inferred measures) and, better, judging a random stratified sample of the unjudged rows with known sampling rates.

### Cited Findings
- Zobel 1998 concluded that TREC relative system rankings were reliable but recall is overestimated because many relevant documents were never found; pooling "treats unjudged documents as non-relevant", an assumption he questions (abstract/snippet only). — [Zobel 1998, SIGIR](https://people.eng.unimelb.edu.au/ammoffat/sigir98/abstracts/zobel.html)
- The figure that pool depth 100 found only 50–70% of relevant documents comes from a secondary course summary, not from the paper text I saw (unverified). — [Zobel 1998 PDF](https://www.cs.cornell.edu/courses/cs574/2002fa/assignments.org/zobel-sigir98.pdf)
- Buckley and Voorhees 2004 show standard measures are not robust to substantially incomplete judgments and introduce bpref, a preference-based measure using only judged documents (abstract/snippet only). — [Buckley & Voorhees 2004, SIGIR](https://corpora.tika.apache.org/base/docs/govdocs1/022/022403.pdf)
- Yilmaz and Aslam 2006: inferred AP estimates full-pool average precision from a random subsample of the pool by treating AP as the outcome of a random experiment; it is "more robust to incomplete or imperfect relevance judgments than bpref"; bpref drifts from AP when judgments are incomplete. Their sampling is simple random; Buckley and Voorhees used stratified random sampling (snippet/report). — [Yilmaz & Aslam, inferred AP report](https://www-nlpir.nist.gov/projects/tv2006/infap/inferredAP.pdf)
- Sakai 2007: applying Q, AP and nDCG to condensed lists (unjudged documents removed) "is a simpler and a better solution than bpref" (reported in a later Springer article). — [Sakai & Kando 2008, Information Retrieval](https://link.springer.com/doi/10.1007/s10791-008-9059-7)
- Sakai's later check: condensed-list results weaken when the relevance data are biased toward particular systems or toward the top of pools, though AP′ and Q′ remained generally better than bpref and rank-biased precision (snippet only). — [Sakai 2009, J. Information Processing](https://www.jstage.jst.go.jp/article/imt/4/2/4_2_547/_article/-char/en)
- Büttcher et al. 2007: pooling "is inherently biased against systems that did not contribute to the pool"; this "may distort the results obtained about the relative quality of the systems"; they propose predicting the missing judgments with a classifier trained on the pooled ones, which gave higher accuracy than bpref, "especially if the set of manual judgements is rich in documents, but highly biased against some systems" (abstract only). — [Büttcher, Clarke, Yeung & Soboroff 2007, SIGIR](https://www.nist.gov/publications/reliable-information-retrieval-evaluation-incomplete-and-biased-judgements)
- Soboroff illustrates the selection effect in TREC-8: a non-relevant pooled document was retrieved by a mean of 3 systems, a relevant one by 11; new systems "will look worse than older ones, because they retrieve unjudged documents" (opened). — [Soboroff 2025, Don't Use LLMs to Make Relevance Judgments](https://arxiv.org/html/2409.15133v2)

### Inferences
- Consequence for the weights. The per-cell shares (86%, 46%, 32%, 29%, 3%) are P(relevant | evidence state, row was pooled). Pooled rows were selected by the earlier ranking, which already favoured stronger evidence, so within a weak-evidence cell the judged rows are the ones that ranked high for some other reason (strong other clause, text rank). The cell share is therefore likely to be optimistic for the unjudged rows in the same cell, and a formula change that surfaces more rows from that cell will find a lower relevant share than the table predicts. The direction is my inference; the size is unknown without sampling.
- The fix is cheap with an LLM judge: draw a random sample of unjudged returned rows, stratified by (field, evidence state, rank band), record the sampling rate per stratum, judge them, and estimate cell shares with inverse-probability weights. This turns a convenience pool into a probability sample and removes the pooling bias from the weights, which bpref and condensed lists do not do (they only make the ranking metric robust).
- When comparing two formulas on the existing pool, report the share of top-k rows that are unjudged for each formula. If the new formula has more unjudged rows in its top k, treating unjudged as non-relevant penalises it and condensed lists flatter it; the honest result is a range between the two, or new judgments for the difference set.
- The 60 held-out questions were presumably pooled from the same systems, so they inherit the same bias; they test overfitting, not pooling bias.

### Gaps
- I did not open the full texts of Zobel 1998, Buckley & Voorhees 2004 or Büttcher 2007; the exact size of pooling bias in their experiments is not in these notes.
- Stratified-sampling estimators beyond infAP (statAP by Aslam, Pavlu and Yilmaz; infNDCG by Yilmaz, Kanoulas and Aslam 2008) were not researched; named from memory only.
- No source found on pooling bias in estimated relevance shares per feature cell (as opposed to bias in system scores); that application is my own extension.

## 6. LLM judges: how good, known biases, effect on fitted weights

### Takeaway
LLM judges reproduce human system rankings well (Kendall tau about 0.83–0.95) but agree with human labels only moderately at the row level (four-grade kappa about 0.2–0.4, binary about 0.4–0.5, up to 0.64 for a tuned prompt), tend toward leniency in most recent studies, and become invalid when the judged system uses the same model. Fitting weights uses row-level labels, which is the weak side: label noise flattens the differences between cells and a human-checked sample is needed to measure and correct it.

### Cited Findings
- Faggioli et al. 2023 (opened): a spectrum from human judgment through AI assistance and human verification to fully automated. Pilot numbers: GPT-3.5 on TREC-8, 1,000 pairs, Cohen's kappa 0.38, agreement 90% on non-relevant but 47% on relevant; TREC-DL 2021 graded, kappa 0.40; re-judging 10,828 TREC-DL 2021 judgments with text-davinci-003 gave binarised kappa 0.26 ("fair"), with counts LLM-relevant/human-relevant 1,433, LLM-relevant/human-not 1,262, LLM-not/human-relevant 1,994, both not 6,139; the top run stayed the same but fewer run pairs were distinguished (65% vs 72% under MAP; 69% vs 74% under nDCG@10). Listed risks include circularity (the same LLM judging and ranking), bias, and that LLMs are not users. They recommend checking LLM judgments against human ones on a shared pool and disclosing prompts and settings. — [Faggioli et al. 2023, ICTIR](https://ar5iv.labs.arxiv.org/html/2304.09161)
- Thomas et al. 2024 (opened): on a stratified sample of 3,000 TREC-Robust query–document pairs, kappa against TREC labels ranged from 0.20 to 0.64 across 32 prompt variants (the text elsewhere says 0.62); paraphrases of the best prompt ranged 0.50–0.72. For comparison they cite crowd workers at 0.24–0.52 and a second TREC assessor at 0.52. Prompt features: asking for aspects added +0.208 kappa; role −0.042; simulating multiple judges −0.127. "Small tweaks to the wording could result in noticeably different performance." In this study the LLM said "not relevant" more often than TREC (44% vs 33%); its "relevant" labels agreed 94% of the time, its "not relevant" labels 68%. No consistent length effect. In production "every week we take a stratified sample of recent labels from the model" for re-labelling by trained assessors. — [Thomas, Spielman, Craswell & Mitra 2024, SIGIR](https://arxiv.org/html/2309.10621v3)
- UMBRELA (opened): GPT-4o reproduction of the Bing prompt on TREC DL 2019–2023: four-grade kappa 0.31–0.37, binary kappa 0.42–0.50; system-ranking Kendall tau 0.87–0.94 and Spearman 0.97–0.99 (nDCG@10). Per-label accuracy about 75% for grade 0, 50% for grade 1, 30% for grade 2, 45% for grade 3. — [Upadhyay et al. 2024, UMBRELA](https://arxiv.org/html/2406.06519v1)
- TREC 2024 RAG track (abstract only): 77 runs from 19 teams; rankings from automatic UMBRELA judgments "correlate highly" with fully manual ones on nDCG@20, nDCG@100 and Recall@100; LLM assistance did not increase correlation with manual assessment; "human assessors appear to be more strict than UMBRELA". — [Upadhyay et al. 2024, A Large-Scale Study of Relevance Assessments with LLMs](https://arxiv.org/abs/2411.08275)
- Clarke and Dietz (opened): the overall tau of 0.89 hides weak agreement at the top: about 0.84–0.85 for the top 60 systems, 0.51 for the top 20 (24% of pairs swapped), 0.56 for the top 15. Circularity simulation (UMBRELA used as final re-ranker and as judge): tau falls to 0.63 for the top 60 and −0.40 for the top 5; twelve systems score above 0.95 nDCG under UMBRELA but 0.68–0.72 under manual judgments. A run built to exploit the automatic judge ranked 5th automatically and 28th manually. "LLM-based relevance assessment can be viewed as a specific form of LLM-based re-ranking"; such judgments "may themselves represent a strong ranking method, rather than a valid evaluation metric." — [Clarke & Dietz 2024/2025](https://arxiv.org/html/2412.17156v2)
- Soboroff (opened): "Whatever we use as the answer key represents both an ideal solution and a ceiling on measurable performance"; "letting the LLM write your truth data handicaps the evaluation"; if the judging model is part of the measured systems "you are stuck in a loop". Acceptable roles: an LLM that follows a human assessor and looks for mistakes; LLM labels as noisy training data when they are not meant to support rigorous evaluation. — [Soboroff 2025](https://arxiv.org/html/2409.15133v2)
- LLMJudge challenge / "Judging the Judges" (opened): 42 label sets from 8 teams on TREC DL 2023 (test: 4,423 judgments, 25 queries). Against human labels: Cohen's kappa 0.06–0.29 on four grades, Krippendorff's alpha 0.10–0.50; yet system ordering agreed strongly, Kendall tau 0.83–0.95, Spearman 0.94–0.99. Label distributions differed sharply by method (one assigned 1,590 top-grade labels where humans gave 377; another 3,122 zero labels where humans gave 2,005). Coarse splits (0 vs 1–3) gave higher kappa than four grades. — [Rahmani et al. 2025, Judging the Judges](https://arxiv.org/html/2502.13908v1)
- Alaofi et al. 2024 (snippet only): LLMs "are more likely to label passages as relevant compared to human judges", so "labels denoting non-relevance are more reliable than those indicating relevance"; false positives are driven by "the presence of the user query terms within the labelled passages, even if the passage is unrelated"; overall agreement hides this failure pattern. — [Alaofi, Thomas, Scholer & Sanderson 2024, SIGIR-AP](https://www.microsoft.com/en-us/research/wp-content/uploads/2024/10/SIGIRAP24_keyword_stuffing__camera_ready_.pdf)
- Balog, Metzler and Qin 2025 (snippet only): LLM judges show significant bias toward LLM-based rankers, large enough to reverse the order of oracle rankers and LLM rankers relative to human judgments; LLM judges were more lenient than humans and had limited ability to detect small but significant differences between systems (TREC DL 2019/2020). — [Balog, Metzler & Qin 2025, SIGIR](https://arxiv.org/abs/2503.19092v2)
- Conflict between sources on direction of bias: Thomas et al. found their LLM stricter than TREC assessors (more "not relevant"), and Faggioli's GPT-3.5 pilot missed half of the human-relevant documents; Upadhyay et al. (TREC 2024), Alaofi et al. and Balog et al. found LLM judges more lenient. Direction depends on model, prompt and collection and must be measured locally. — [Thomas et al.](https://arxiv.org/html/2309.10621v3); [Upadhyay et al.](https://arxiv.org/abs/2411.08275)
- Outcome misclassification in binary regression: ignoring response errors "will yield highly biased covariate effect estimators" unless sensitivity and specificity are both very high; with known, covariate-independent error rates the observed responses follow a GLM with a modified link, which gives a simple consistent estimator; when errors depend on covariates the bias can go away from the null (abstract/secondary summaries only). — [Neuhaus 1999, Biometrika](https://doi.org/10.1093/biomet/86.4.843)

### Inferences
- Size of the flattening. If the judge has sensitivity Se and specificity Sp that do not depend on the evidence state, the observed share in a cell is (1 − Sp) + (Se + Sp − 1)·(true share): every difference between cells shrinks by the factor Se + Sp − 1, and all shares are pulled toward a middle value. From Faggioli's 2023 counts I compute Se = 0.42 and Sp = 0.83 for GPT-3.5, a factor of 0.25; modern judges are far better (binary kappa 0.4–0.5 or more) but the factor is still clearly below 1. Fitted log-odds weights are attenuated accordingly, and the 3% and 86% cells are probably more extreme in truth than measured, if errors are non-differential.
- The more dangerous case here is differential error. The "weaker text match" and "README names the value" evidence states are defined by text overlap between query terms and dataset text; Alaofi et al. show that query-term presence is exactly what makes LLM judges say "relevant" wrongly. So the judge's errors are plausibly correlated with those evidence features, which would inflate the fitted weight of text evidence relative to recorded-value evidence. This is the label-side analogue of circularity and is my inference, not a published finding about this setting.
- Circularity proper applies if the search engine uses the same model family to interpret queries or produce evidence as the judge uses to label: agreement between system and judge is then partly shared model behaviour. A judge from a different model family, or human labels on the disputed cells, breaks the loop.
- Human spot-check design: label a stratified sample by (evidence cell × LLM label), over-sampling LLM-"relevant" rows in weak-evidence cells, because that is where leniency would do most damage. About 50 rows per stratum gives a Wilson interval of roughly ±13 points for a share near 0.5 (own arithmetic) and yields per-cell Se/Sp to correct shares with the formula above (Neuhaus's modified-link approach, or simply the matrix inversion on cell shares).
- For comparing two formulas, non-differential label noise mostly costs power (Faggioli: fewer run pairs distinguished), while differential noise can change the winner. System-ranking tau of 0.9 in the literature refers to dozens of very different systems; two variants of one formula are a "top of the leaderboard" comparison, where Clarke and Dietz found tau of only about 0.5.
- The 0.64 best-prompt kappa in Thomas et al. needed prompt selection against gold labels; a judge prompt that was never tuned against any human labels should be assumed nearer the 0.3–0.5 range until measured.

### Gaps
- The TREC 2024 RAG paper's full text (topic count, the 0.89 tau in its own tables) was not opened; the 0.89 figure is as quoted by Clarke and Dietz.
- Alaofi 2024 and Balog 2025 were not opened in full; no effect sizes from them are given here.
- Neuhaus 1999 full text not opened: the explicit statement that non-differential outcome misclassification attenuates logistic coefficients toward zero is standard but was not confirmed in the source; the shrinkage factor above is my own derivation for shares, not for coefficients.
- I found no study of LLM-judge accuracy specifically for dataset search or structured metadata conditions; all figures are for passage/document retrieval.

## 7. Telling combination rules apart when the discriminating rows are rare

### Takeaway
Product, minimum and a learned rule only disagree on rows with two or more unconfirmed clauses, and the pool has almost none, so current data cannot decide between them however it is analysed. The remedy is targeted labelling of those rows; a few dozen judged rows per well-chosen cell separate product from minimum when both clause strengths are middling, but hundreds are needed when one clause is strong, and the single-clause cells must be tightened first because the rules' predictions inherit their uncertainty.

### Cited Findings
- Smucker, Allan and Carterette 2007 compared the paired t, Wilcoxon, sign, bootstrap and randomisation tests on TREC ad hoc runs: randomisation, bootstrap and t tests gave largely the same conclusions; Wilcoxon and sign tests "have a poor ability to detect significance and have the potential to lead to false detections" (snippet only). — [Smucker, Allan & Carterette 2007, CIKM](https://ciir-publications.cs.umass.edu/getpdf.php?id=744)
- Their 2009 follow-up at varying sample sizes found randomisation and t tests agree with each other more than the bootstrap agrees with either (snippet only). — [Smucker, Allan & Carterette 2009, SIGIR](https://uwaterloo.ca/data-systems-group/node/4913)
- Sakai's topic set size design derives the number of topics from the significance level, the power, the minimum difference worth detecting, and the between-topic variance of the measure, which must be estimated from earlier topic-by-run score matrices; measures differ widely in variance and so in required topic counts (snippet only). — [Sakai 2016, Information Retrieval Journal](https://link.springer.com/article/10.1007/s10791-015-9273-z)
- Rule of three: zero events in n trials gives an approximate 95% upper bound of 3/n; reliable for n above 30, and close even at n = 20 (15% versus exact 14%) (secondary sources; the 1983 JAMA paper was not opened). — [Hanley & Lippman-Hand 1983, JAMA](https://jamanetwork.com/journals/jama/article-abstract/389714); [Eypasch et al. 1995, BMJ](https://doi.org/10.1136/bmj.311.7005.619)
- LLM-judged labels reduce the ability to separate close systems (65% vs 72% of run pairs distinguished under MAP) and agreement with human rankings is weakest among the best, closely matched systems (tau about 0.5 for the top 20). — [Faggioli et al. 2023](https://ar5iv.labs.arxiv.org/html/2304.09161); [Clarke & Dietz](https://arxiv.org/html/2412.17156v2)

### Inferences
- Two different tests exist and should not be mixed:
  1. Calibration test on the disputed rows: each rule predicts a relevant share for a row with clause strengths a and b (product a·b, minimum min(a, b)); compare with the observed share. This tests the rule directly and needs row labels in the disputed cells.
  2. Ranking test across questions: per-question metric difference between two formulas, paired randomisation or t test over questions. This tests whether the choice matters to users of the current query mix. With few disputed rows, most questions have a difference of exactly zero, so the test has almost no power, and "no significant difference" says nothing about which rule is right.
- Power for test 1 (one-sample comparison, two-sided 5%, power 80%, own arithmetic using the brief's shares as if exact):

  | Clause strengths | Product predicts | Minimum predicts | Judged rows needed |
  |---|---|---|---|
  | 0.29 and 0.32 | 0.09 | 0.29 | about 23 |
  | 0.32 and 0.46 | 0.15 | 0.32 | about 40 |
  | 0.29 and 0.46 | 0.13 | 0.29 | about 45 |
  | 0.46 and 0.86 | 0.40 | 0.46 | about 460 |
  | 0.32 and 0.86 | 0.28 | 0.32 | about 800 |
  | 0.03 and 0.32 | 0.01 | 0.03 | about 270 |

  So: label rows where both clauses are in the weak-to-middling range; rows with one confirmed clause, or with a near-zero clause, are almost useless for this question.
- Those counts are lower bounds. (a) The predictions rest on single-clause shares that are themselves uncertain: a 21-row cell at 29% has a Wilson interval of 14–50%, so "minimum predicts 0.29" could be anything in that range; tighten the two single-clause cells to roughly 100+ rows each first. (b) Rows from the same question are correlated; spread the sample over many questions (for example at most 3–5 rows per question) and analyse with question as the resampling unit. (c) Judge noise shrinks the gap between the two predictions by the factor Se + Sp − 1 (section 6), so the needed n grows by roughly the inverse square of that factor (a factor of 0.7 doubles it). (d) Pooling: sample these rows at random from all returned rows in the cell, not from the top of the current ranking. A working target is 100–150 judged rows per disputed cell, in two or three cells.
- Truth need not be either rule. If the observed share falls between the two predictions (likely when clause uncertainties are positively correlated, e.g. a dataset with poor metadata is weak on every field), a learned rule with one interaction parameter fits better than both. With about 100 rows per disputed cell that one parameter is estimable; this is the "learned" option, and it nests product (no interaction on the log scale) so the comparison is a likelihood-ratio or cluster-bootstrap interval on a single coefficient.
- Where to get the rows: the search engine can enumerate returned rows by evidence state, so stratified sampling of the disputed cells is direct; no active-learning machinery is needed. If real queries rarely produce such rows, write additional development questions with two conditions on commonly unrecorded fields (and mark them as constructed, since their mix differs from real demand).
- Reading a zero: if a cell of n judged rows contains no relevant row, the 95% upper bound on its share is about 3/n: 14% for n = 21, 6% for n = 50, 3% for n = 100. A "0 of 21" cell does not show that the state is worthless.
- For test 2, use the paired randomisation (permutation) test or the paired t test over questions (Smucker et al.), report the mean difference with a bootstrap interval over questions, and report how many questions have a non-zero difference; that count, not 167, is the effective sample.
- Decide the analysis on the 167 development questions and run it once on the 60 held-out questions; 60 questions will only detect large ranking differences, so treat the held-out set as an overfitting check on the fitted weights (calibration slope, Brier), not as the arbiter between rules.

### Gaps
- No source found that addresses choosing between t-norm-style combination rules from relevance labels, or power analysis for that comparison; the design and all numbers in the table are my own.
- Sakai's topic-set-size formulas need the between-question variance of the chosen metric on this collection, which I do not have; no question count is given for test 2.
- Smucker 2007 and Sakai 2016 were seen as abstracts/snippets only; Urbano et al. 2013 on test-collection reliability was not found.
- Active/adaptive sampling literature for judging (e.g. Carterette, Allan and Sitaraman 2006 "Minimal test collections") was not researched.

## 8. Per-cell relevance shares with n as small as 21

### Takeaway
A share measured on 21 rows is known only to within about ±20 points; report Wilson (or Jeffreys) intervals, never the bare percentage, and shrink small cells toward a pooled value before using them as weights.

### Cited Findings
- Brown, Cai and DasGupta: the Wald interval's coverage is chaotic and "far more persistent than is appreciated"; for small n (40 or less) they recommend the Wilson or the equal-tailed Jeffreys interval, and for larger n the Agresti–Coull interval; above n = 40 the three are very similar. Wilson has a closed form, Jeffreys does not (snippet of the paper). — [Brown, Cai & DasGupta 2001, Statistical Science](https://projecteuclid.org/euclid.ss/1009213286)
- Zero numerators: upper 95% bound about 3/n. — [Hanley & Lippman-Hand 1983](https://jamanetwork.com/journals/jama/article-abstract/389714)
- The Cauchy(0, 2.5) default prior corresponds, in the simplest case, to "one-half additional success and one-half additional failure", i.e. the same idea as the Jeffreys Beta(½, ½) prior for a single share. — [Gelman et al. 2008](https://projecteuclid.org/journals/annals-of-applied-statistics/volume-2/issue-4/A-weakly-informative-default-prior-distribution/10.1214/08-AOAS191.short)

### Inferences
- Wilson 95% intervals computed for the brief's cells (the n behind each share is not given to me except "as few as 21", so both n = 21 and n = 100 are shown where relevant):

  | Observed | n = 21 | n = 100 |
  |---|---|---|
  | 29% (6/21) | 14–50% | 21–39% |
  | 33% (7/21) | 17–55% | 24–42% (at 32%) |
  | 48% (10/21) | 28–68% | 37–56% (at 46%) |
  | 86% (18/21) | 65–95% | 78–92% |
  | 3% (1/33; 3/100) | 0.5–15% | 1.0–8.5% |

  At n = 21 the intervals for "weaker text match" (32%), "README names the age group" (46%) and "ages not recorded" (29%) overlap almost completely: the data do not yet order these three states. Only the extremes (86% and 3%) are established.
- On the log-odds scale a 21-row cell near 30% has a standard error of about 0.48 (1/sqrt(n·p·(1 − p))), i.e. an odds-ratio uncertainty factor of about 2.6 either way. Any formula comparison whose outcome depends on the difference between two such cells is undetermined.
- Beta-binomial shrinkage: with a prior worth m pseudo-rows centred on a pooled share p0, the estimate is (k + m·p0)/(n + m). With m = 10 and p0 = 0.35 (illustrative values of mine), 6/21 becomes 0.31 and 10/21 becomes 0.44; a 100-row cell barely moves. Estimate m and p0 from all cells of the same evidence kind (empirical Bayes) or fit the hierarchical logistic model of section 1, which does the same thing with covariates. Keep the 3% diagnosis cell out of the pool for age: the measured gap (3% vs 29%) is too large to be noise at any plausible n above a few dozen.
- These intervals treat rows as independent and labels as correct. Clustering by question widens them; judge error shifts them (section 6); pooling bias shifts them (section 5). They are therefore optimistic statements of what is known.
- Practical threshold: to order two states whose true shares differ by 15 points near 30–45% with 80% power needs roughly 150–170 rows per cell (two-sample comparison, own approximate arithmetic); to pin a single share to ±10 points needs about 80–100 rows. Cells below about 50 rows should be shown with their interval and treated as provisional.

### Gaps
- The brief gives shares but not the row counts per cell; real intervals need the counts (and rows per question) from the label store.
- I did not open the full Brown–Cai–DasGupta paper; the n ≤ 40 threshold is from the search summary of its text.
