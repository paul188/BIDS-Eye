# Corroboration of one fact: formal methods for combining several agreeing pieces of evidence

Reading status of the sources used below (so the report writer can weigh each citation):

- **Read in full text (PDF text extracted and the quoted passage located):** Denoeux 2008 (author's final version), Good "Weight of evidence: a brief survey" (scanned, OCR partly garbled), Henrion "Practical issues in constructing a Bayes' belief network" (scanned), Heckerman 1986 (scanned, OCR poor: formulas only partly legible), Winkler Census report RR2000/05, Satopää, Pemantle & Ungar 2014/15 (arXiv), Chebbah, Martin & Ben Yaghlane 2015 (arXiv), de Carvalho et al. (arXiv 1502.04206).
- **Read as web page:** Wikipedia pages on Dempster–Shafer theory, Fréchet inequalities, Design effect.
- **Abstract or search snippet only (marked "unverified in full text" where used):** Fellegi & Sunter 1969, Winkler 1989 (Survey Methodology), Thibaudeau 1992, Xu et al. 2019, Friedman/Geiger/Goldszmidt 1997, Lemmer & Gossink 2004, Winkler 1981, Clemen & Winkler 1985, Clemen & Winkler 1999, Genest & Zidek 1986.
- **Not opened at all:** Pearl 1988 (book), Shafer 1976 (book), Shortliffe & Buchanan 1975, Zadeh's original papers, Kish 1965 (book). Statements about them come through the secondary sources named at each point.

Worked numbers use the two example scores from the brief, 0.37 and 0.53. All worked numbers are my own arithmetic, not from a source.

## 1. Naive Bayes / sum of log-likelihood ratios (Good's weight of evidence, Fellegi–Sunter)

### Takeaway
Each piece of evidence adds its log-likelihood ratio to the log-odds; this is linear and never saturates in log-odds (it saturates only through the logistic map back to probability), so two copies of the same information count twice. The record-linkage literature documents the dependence problem and fixes it by modelling interaction terms explicitly, not by a generic discount; one large evaluation found the independence model often robust anyway.

### Cited Findings
- Good defines the Bayes factor as the ratio of final to initial odds, O(H|E)/O(H) = P(E|H)/P(E|not-H), and states: "weight of evidence is equal to the logarithm of the Bayes factor". — [Good, "Weight of Evidence: A Brief Survey", Bayesian Statistics 2, pp. 249–270](https://www.waterboards.ca.gov/water_issues/programs/tmdl/docs/303d_policydocs/207.pdf)
- Good's basic property, quoted: "initial log-odds plus weight of evidence = final log-odds". — [Good, same paper](https://www.waterboards.ca.gov/water_issues/programs/tmdl/docs/303d_policydocs/207.pdf)
- Good on when weights of two pieces E and F simply add: "The additive property (1) simplifies if E and F are both independent given H and given [not-H]." His equation (1) itself is illegible in the scan; the general (chain-rule) form he refers to conditions the second weight on the first piece, and he gives the consistency check that O(H|E&E') must equal O(H|E)·F(H:E'|E), where F is the Bayes factor of E' *given E*. — [Good, same paper](https://www.waterboards.ca.gov/water_issues/programs/tmdl/docs/303d_policydocs/207.pdf)
- Good derives that any measure of evidence that is independent of the prior must be a monotonic function of P(E|H)/P(E|not-H), and that requiring additivity fixes the logarithm "uniquely up to a constant factor". Units: the deciban (Turing); factors of 2, 4, 5, 8, 10, 20 correspond to about 3, 6, 7, 9, 10, 13 decibans. — [Good, same paper](https://www.waterboards.ca.gov/water_issues/programs/tmdl/docs/303d_policydocs/207.pdf)
- Good's wording when describing accumulating evidence is "some more or less independent evidence arrives, perhaps in the form of a new witness, and this peps up the odds by a factor that you can judge separately" — i.e. the separate factor is licensed by (approximate) independence. — [Good, same paper](https://www.waterboards.ca.gov/water_issues/programs/tmdl/docs/303d_policydocs/207.pdf)
- Fellegi–Sunter, as restated by Winkler: the "Conditional Independence Assumption of FS" is m(τ) = m1(τ1)·m2(τ2)···mK(τK) and u(τ) = u1(τ1)·u2(τ2)···uK(τK), with mi(τi) = P(τi | pair is a match) and ui(τi) = P(τi | pair is a non-match). The decision rule rests on the likelihood ratio m/u, so under this assumption the total weight is the sum of per-field log(mi/ui). — [Winkler, Census Statistical Research Report RR2000/05](https://www.census.gov/content/dam/Census/library/working-papers/2000/adrm/rr2000-05.pdf)
- Winkler on the consequence of dependence: "If the independence assumption is not valid (Winkler 1985, Kelley 1986), then linkage rules based on the estimated probabilities may not be optimal." — [Winkler RR2000/05](https://www.census.gov/content/dam/Census/library/working-papers/2000/adrm/rr2000-05.pdf)
- Winkler's correction: add explicit interaction parameters. For two dependent comparisons he introduces extra parameters m12 and u12 (the agreement probability of field 1 when field 2 disagrees differs from when it agrees): "Representations of form (3.1) with additional parameters m12 and u12 can account for the interaction of events A1 and A2 … If, in (3.1), m1 = m12 and u1 = u12, we have independence". He adds: "In practice, we would likely select just a few interactions to model". — [Winkler RR2000/05](https://www.census.gov/content/dam/Census/library/working-papers/2000/adrm/rr2000-05.pdf)
- Winkler 1989 (Survey Methodology), abstract level only: an empirical study on business lists with known match status showing rules estimated under independence can be suboptimal, with adjustment methods. Unverified in full text. — [Statistics Canada catalogue entry](https://www150.statcan.gc.ca/n1/en/catalogue/12-001-X198900114574)
- Thibaudeau 1992 (Census RR92/08), snippet only: latent class models with dependencies can improve discrimination over the conditional-independence latent class model. Unverified in full text. — [Census RR92/08](https://census.gov/content/dam/Census/library/working-papers/1992/adrm/rr92-08.pdf)
- Xu et al. 2019 (Annals of Applied Statistics), snippet only: the Fellegi–Sunter model "is generally robust to the conditional independence assumption and provides comparable matching accuracy as the more complex conditional dependence models", except when match prevalence approaches 0% or 100% with dependence in the dominating class; dependence models with a misspecified structure can do worse than the independence model. Unverified in full text. — [Xu et al., AOAS 2019](https://projecteuclid.org/euclid.aoas/1571277772)
- Tree-augmented naive Bayes (Friedman, Geiger & Goldszmidt 1997), snippet only: adds a tree of edges between attributes (built with the Chow–Liu procedure) so each attribute's likelihood is conditioned on one other attribute; reported to outperform naive Bayes while keeping its simplicity. Unverified in full text. — [Machine Learning 29, 131–163](https://www.doi.org/10.1023/A:1007465528199)

### Inferences
- (My derivation.) With measured per-piece precisions p_i = P(relevant | piece i holds) and a base rate π, naive Bayes gives final odds = O(π) · Π_i [O(p_i)/O(π)], where O(x) = x/(1−x). For 0.37 and 0.53: with π = 0.10 the result is 0.856; with π = 0.37 it is 0.53; with π = 0.50 it is 0.398 — *lower* than either piece alone. So log-odds addition needs a base rate, and a piece whose precision is below the base rate counts as evidence *against*. The current scores are "share relevant relative to a confirmed condition", which is a precision, not a likelihood ratio; they cannot be added in log-odds without choosing π.
- (My derivation.) Perfectly duplicated evidence (README text copied from the paper abstract) has conditional weight W(H:F|E) = 0 in Good's chain rule, so the correct combined value is the single piece's value (= the maximum when the duplicate is the weaker statement). Naive addition instead doubles the weight. This is exactly the double counting the dependence literature warns about.
- (My reading.) The record-linkage answer to correlation is "measure the joint": estimate P(relevant | piece A and piece B both hold) directly for the few pairs that co-occur often, the analogue of Winkler's m12/u12. With six evidence kinds there are 15 pairs; only the frequent ones need it.

### Gaps
- Fellegi & Sunter 1969 itself was not opened; the formula is quoted via Winkler's restatement.
- I found no primary source that uses the phrase "double counting" for naive Bayes with a quantified overconfidence figure; the term appears in Denoeux's belief-function paper ("no elementary item of evidence should be counted twice", see section 3).
- Winkler's 1985 and 1989 dependence-adjustment papers were not readable in full text.

## 2. Noisy-OR and leaky noisy-OR

### Takeaway
Noisy-OR gives 1 − Π(1 − p_i): each new agreeing piece closes a fixed share of the remaining gap to 1, which is the diminishing-returns shape the owner asked for. It assumes each piece's "sufficiency" is independent of the others; with correlated pieces it overstates.

### Cited Findings
- Henrion's statement of the model: it "applies when there are several possible logical causes, x_i, i = 1, 2, …, n of a binary effect variable y, where (a) each of which has a probability p_i of being sufficient to produce the effect in the absence of all other causes, and (b) the probability of each cause being sufficient is independent of the presence of other causes." Then: p(y|X) = 1 − Π_{i: x_i ∈ X} (1 − p_i). He attributes the gate to Pearl (1986). — [Henrion, "Practical Issues in Constructing a Bayes' Belief Network", UAI 1987, arXiv:1304.2725](https://arxiv.org/pdf/1304.2725)
- Parameter saving: the full conditional table needs 2^n parameters, "but if the noisy OR assumptions apply, you need specify only n". — [Henrion, same paper](https://arxiv.org/pdf/1304.2725)
- Leak (Henrion calls it a "base rate probability p0 for 'all other causes'", the effect occurring "apparently spontaneously in the absence of any of the causes modelled explicitly"). When each p_i was assessed with the leak already included, the formula becomes p(y|X) = 1 − (1 − p0) · Π_{i: x_i ∈ X} (1 − p_i)/(1 − p0). — [Henrion, same paper](https://arxiv.org/pdf/1304.2725)
- Empirical fit reported by Henrion: an expert-assessed 8-cell table was "almost identical for most purposes" to a noisy-OR with four numbers; in a second case the largest difference was 0.15 with standard deviation 0.06. — [Henrion, same paper](https://arxiv.org/pdf/1304.2725)
- Extension for dependent causes: Lemmer & Gossink's "recursive noisy OR" (IEEE Trans. SMC-B 34(6), 2252–2261, 2004) lets the probability for *combinations* of dependent causes be entered directly and uses the noisy-OR only to fill in combinations not entered; it classifies dependent causes as synergistic or interfering and generalises the standard noisy-OR. Abstract via catalog record only; unverified in full text. — [catalog record](https://manuscript.isc.ac/Inventory/49/1159646.htm)

### Inferences
- (My derivation.) Shape: adding a piece with score p to a current strength S gives S + p(1 − S). The increment is p times the remaining gap, so equal pieces give geometrically shrinking gains: for p = 0.37, n = 1, 2, 3, 4 gives 0.37, 0.603, 0.750, 0.842. For 0.37 and 0.53 together: 1 − 0.63 × 0.47 = 0.704.
- (My derivation.) Noisy-OR *is* addition on a logarithmic scale: −ln(1 − S) = Σ_i −ln(1 − p_i). So "combine via a logarithmic function" has a precise reading here: convert each score to −ln(1 − p), add, convert back. The saturation comes from the conversion back, exactly as log-odds addition saturates through the logistic function.
- (My reading.) The noisy-OR's semantics fit measured precisions better than naive Bayes does: p_i is read as "the chance that this piece alone is enough", no base rate is needed, and the result is never below the strongest piece. Its weakness is that it reads two correlated pieces as two independent chances.
- (My reading.) The recursive noisy-OR is the same remedy as Winkler's interaction terms: where two pieces are known to be dependent, state the joint value for that pair explicitly and let the product rule cover only the rest.
- (My derivation.) The leaky form shows how to avoid counting a shared background twice: if every score p_i already includes a common floor p0 (for instance, the relevance rate of datasets with no evidence), divide it out of each factor and re-apply it once, as in Henrion's second formula.

### Gaps
- Pearl 1988 (sections on the noisy-OR gate, with the "accountability" and "exception independence" assumptions) was not opened; those two terms are from my memory of the book and are unverified here. Henrion's (a)/(b) wording is the verified statement of the assumptions.
- Lemmer & Gossink's exact recursion formula was not accessible.

## 3. Dempster–Shafer combination, the cautious rule, Zadeh's criticism

### Takeaway
For two sources that support the same proposition, Dempster's rule gives exactly the noisy-OR formula, and it requires the sources to be "distinct". Denoeux's cautious rule, designed for overlapping sources, gives exactly the maximum. A published mixed rule interpolates linearly between the two by a degree of independence.

### Cited Findings
- Dempster's rule: m_{1,2}(A) = (1/(1 − K)) · Σ_{B∩C=A≠∅} m1(B) m2(C), with K = Σ_{B∩C=∅} m1(B) m2(C), "a measure of the amount of conflict between the two mass sets"; it is for degrees of belief "based on independent items of evidence". — [Wikipedia, Dempster–Shafer theory](https://en.wikipedia.org/wiki/Dempster%E2%80%93Shafer_theory)
- Agreeing sources under Dempster's rule: a simple mass function with m(A) = 1 − w and m(Ω) = w is written A^w. "Let A^w1 and A^w2 be two SBBAs with the same focal element A ≠ Ω. The result of their ∩-combination is the SBBA A^(w1 w2). The ⊕ operator [Dempster's rule] yields the same result as long as A ≠ ∅." In terms of support s = 1 − w this is s = 1 − (1 − s1)(1 − s2). — [Denoeux 2008, Artificial Intelligence 172, 234–264, author's final version, section 2](https://www.utc.fr/~tdenoeux/dokuwiki/_media/en/revues/aij3553_final.pdf)
- The independence requirement: both rules "assume the combined items of evidence to be distinct". "The other, and perhaps more fundamental, limitation of Dempster's rule lies in the assumption that the items of evidence combined be distinct or, in other words, that the information sources be independent … The general idea is that, in the combination process, no elementary item of evidence should be counted twice. Thus, non overlapping random samples from a population are clearly distinct items of evidence, whereas 'opinions of different people based on overlapping experiences could not be regarded as independent sources' [Dempster]." — [Denoeux 2008](https://www.utc.fr/~tdenoeux/dokuwiki/_media/en/revues/aij3553_final.pdf)
- Why a dependence-free rule is needed: "it is often the case that, although two items of evidence (such as, e.g., opinions expressed by two experts sharing some experiences, or observations of correlated random quantities) can clearly not be regarded as distinct, the interaction between them is ill known and, in many cases, almost impossible to describe." — [Denoeux 2008](https://www.utc.fr/~tdenoeux/dokuwiki/_media/en/revues/aij3553_final.pdf)
- The cautious rule (Definition 1): the combination of two non-dogmatic mass functions has weight function w_{1∧2}(A) = w1(A) ∧ w2(A) for all A ⊂ Ω (∧ = minimum), where Dempster/TBM conjunctive combination would multiply the weights. For two simple mass functions on the same A this gives A^min(w1,w2), i.e. support max(s1, s2). — [Denoeux 2008, Proposition 4 and Definition 1](https://www.utc.fr/~tdenoeux/dokuwiki/_media/en/revues/aij3553_final.pdf)
- Properties (Proposition 5): commutative, associative, and "Idempotence: for all m, m ∧ m = m". Abstract: idempotence "makes it suitable to combine belief functions induced by reliable, but possibly overlapping bodies of evidence". Distributivity over the conjunctive rule means that "if two sources provide BBAs m1 ∩ m2 and m1 ∩ m3 having some evidence m1 in common, the shared evidence is not counted twice." — [Denoeux 2008](https://www.utc.fr/~tdenoeux/dokuwiki/_media/en/revues/aij3553_final.pdf)
- Derivation principle: the cautious result is the least committed mass function that is at least as committed as each input (least commitment principle) — the weakest conclusion consistent with both sources, whatever their dependence. — [Denoeux 2008, section 3](https://www.utc.fr/~tdenoeux/dokuwiki/_media/en/revues/aij3553_final.pdf)
- Family between the two: the cautious and conjunctive rules are "particular members of infinite families of conjunctive and disjunctive combination rules based on triangular norms and conorms" (product t-norm on weights = Dempster; minimum t-norm = cautious). — [Denoeux 2008, abstract and section 5](https://www.utc.fr/~tdenoeux/dokuwiki/_media/en/revues/aij3553_final.pdf)
- Partial independence: Chebbah, Martin & Ben Yaghlane define, for a degree of independence γ in [0, 1] between two sources, m_Mixed(A) = γ · m_conjunctive(A) + (1 − γ) · m_cautious(A); "in the case of totally dependent sources (where independence is 0), the cautious and proposed mixed combination rules are similar; whereas in the case of totally independent sources (independence is 1), the conjunctive and proposed combination rules are similar." They note the mixed rule is commutative but not associative. — [Chebbah, Martin & Ben Yaghlane, "Combining partially independent belief functions", arXiv:1503.05055, eq. (32)](https://arxiv.org/pdf/1503.05055)
- Zadeh's criticism concerns *conflicting*, not agreeing, sources: doctor 1 gives brain tumour 0.99 and meningitis 0.01, doctor 2 gives concussion 0.99 and meningitis 0.01; Dempster's rule yields m(meningitis) = 1. — [Wikipedia, Dempster–Shafer theory](https://en.wikipedia.org/wiki/Dempster%E2%80%93Shafer_theory)

### Inferences
- (My derivation from the two Denoeux results.) For evidence that all points the same way, the belief-function literature already contains both end points the product needs: independent pieces → 1 − Π(1 − s_i) (identical to noisy-OR and to MYCIN's formula); fully overlapping pieces → max_i s_i.
- (My application of the Chebbah et al. rule to two same-direction simple supports.) S = γ · [1 − (1 − s1)(1 − s2)] + (1 − γ) · max(s1, s2). For 0.37 and 0.53: γ = 1 gives 0.704, γ = 0.5 gives 0.617, γ = 0 gives 0.53. Because the rule is not associative, with three or more pieces the order of combination matters unless one fixes a convention.
- (My reading.) Zadeh's paradox is not relevant to corroboration of one condition by agreeing pieces; it becomes relevant only if contradicting evidence is merged into the same number.

### Gaps
- Shafer 1976 was not opened. That Shafer calls the same-focal-element result "Bernoulli's rule of combination" is from memory and unverified.
- Zadeh's original papers were not opened; the example is quoted from Wikipedia.

## 4. MYCIN certainty factors and Heckerman's interpretation

### Takeaway
MYCIN's rule for two positive certainty factors, CF1 + CF2 − CF1·CF2, is the noisy-OR formula again. Heckerman showed that certainty factors can be read as monotonic transforms of the likelihood ratio, so the rule is a re-scaled multiplication of likelihood ratios and inherits the conditional-independence assumption of naive Bayes.

### Cited Findings
- Parallel combination function, Heckerman's equation (1) (legible in the scan despite OCR noise): CF(H,E1) + CF(H,E2) − CF(H,E1)·CF(H,E2) if both > 0; CF(H,E1) + CF(H,E2) + CF(H,E1)·CF(H,E2) if both < 0; (CF1 + CF2) / (1 − min(|CF1|, |CF2|)) for mixed signs. — [Heckerman, "Probabilistic Interpretations for MYCIN's Certainty Factors", UAI 1985/86, arXiv:1304.3419](https://arxiv.org/pdf/1304.3419)
- Abstract-level statements: the original definition of certainty factors is inconsistent with the combining functions; redefined by the desiderata, certainty factors admit probabilistic interpretations that are monotonic transformations of the likelihood ratio p(E|H)/p(E|not-H); for uncertainty to propagate as the desiderata require, "evidence must be conditionally independent given the hypothesis and its negation" and "the inference network must have a tree structure"; "assumptions implicit in the model are rarely true in practical applications". — [arXiv abstract page 1304.3419](https://arxiv.org/abs/1304.3419)
- One interpretation shown in the paper, eq. (34): (λ − 1)/(λ + 1), with λ = p(E|H)/p(E|not-H); the paper notes that Duda (PROSPECTOR) had observed that the combination function for (λ − 1)/(λ + 1) "is quite similar to the MYCIN parallel combination function (1)". The log-likelihood ratio is the interpretation whose combination is plain addition. — [Heckerman, arXiv:1304.3419](https://arxiv.org/pdf/1304.3419)
- The paper reports that MYCIN's creators were concerned that "combinations of positive evidence approached certainty (CF=1) too quickly". — [Heckerman, arXiv:1304.3419](https://arxiv.org/pdf/1304.3419)

### Inferences
- (My derivation; I believe this is also Heckerman's second interpretation but could not read that equation in the scan.) Under CF = 1 − 1/λ for λ ≥ 1, the MYCIN rule is *exactly* multiplication of likelihood ratios: 1 − (1 − CF1)(1 − CF2) = 1 − 1/(λ1 λ2). So noisy-OR on a 0..1 score and log-likelihood addition are the same operation on two different scales (score ↔ λ = 1/(1 − score)).
- (My reading.) This explains why noisy-OR also "approaches certainty too quickly" on correlated evidence: underneath it is naive-Bayes multiplication, and the fix must come from handling dependence, not from choosing a different-looking formula.

### Gaps
- Shortliffe & Buchanan 1975 was not opened; the combining function is quoted via Heckerman.
- The OCR of Heckerman's scan is poor; only eq. (1), eq. (34) and the surrounding prose were legible. The exact form of his other interpretations is unverified.

## 5. Opinion pooling: linear and logarithmic pools, extremizing, dependent experts

### Takeaway
Pools with weights summing to one are averages: two identical inputs return the same value, so they never reward agreement. Agreement is rewarded only by "extremizing", and the forecasting literature states plainly that the right amount of extremizing falls from "voting" to "none" as the sources' information overlap rises from zero to complete.

### Cited Findings
- Logarithmic pool: with weights α_i > 0, Σ α_i = 1, the pooled density is π(θ|α) = t(α) · Π_i f_i(θ)^α_i, where t(α) normalises. "Genest et al. (1984) show that the logarithmic pooling operator … is the only aggregation (pooling) operator that enjoys external Bayesianity" (pooling then updating equals updating then pooling). — [de Carvalho, Villela, Coelho & Bastos, "Combining probability distributions: Extending the logarithmic pooling approach", arXiv:1502.04206, eq. (1)](https://arxiv.org/pdf/1502.04206)
- Complete overlap: "If the forecasters use the same information … their forecasts are identical … and no extremization is needed … averaging techniques … can be expected to work well when the forecasts are based on very similar sources of information." — [Satopää, Pemantle & Ungar, "Modeling Probability Forecasts via Information Diversity", arXiv:1406.2148, section 4.3](https://arxiv.org/pdf/1406.2148)
- Zero overlap: the optimal aggregate is p = Φ( Σ_i X_Bi / sqrt(1 − Σ_i δ_i) ): "the numerator conducts voting … the denominator extremizes the consensus according to the total amount of information in the group. This clearly leads to very extreme forecasts." — [Satopää et al., section 4.3](https://arxiv.org/pdf/1406.2148)
- The spectrum: "the optimal aggregator undergoes a smooth transformation from averaging (low extremization) to voting (high extremization) as the information overlap decreases from complete to zero overlap … predictions from forecasters working in close collaboration can be averaged". In their model the overlap of two forecasters is the covariance Cov(X_Bi, X_Bj) = |B_i ∩ B_j|, the size of the shared information set. — [Satopää et al., sections 3–4](https://arxiv.org/pdf/1406.2148)
- Extremizing is defined as shifting an aggregate closer to its nearest extreme, measured by the ratio α = Φ⁻¹(q)/Φ⁻¹(p); it is described as a "historically ad hoc practice", and under their model extremizing the probit average is more likely than not to help (P(α > 1) > 1/2). — [Satopää et al., section 4](https://arxiv.org/pdf/1406.2148)
- Dependent sources, decision-analysis line: Winkler (1981, Management Science 27(4), 479–488) gives a consensus model that "formally allows for stochastic dependence among information sources"; under normality the consensus distribution is "quite sensitive to the degree of dependence". Abstract only; unverified in full text. — [EconPapers record](https://econpapers.repec.org/RePEc:inm:ormnsc:v:27:y:1981:i:4:p:479-488)
- Clemen & Winkler (1985, Operations Research 33(2), 427–442): "positive dependence among information sources can have a serious detrimental effect" on precision and value; the incremental value of each further source can fall quickly, and the limiting value as sources are added can stay well below the value of perfect information. Abstract only; unverified in full text. — [IDEAS record](https://ideas.repec.org/a/inm/oropre/v33y1985i2p427-442.html)
- Clemen & Winkler (1999, Risk Analysis 19(2), 187–203): a survey of mathematical and behavioural combination methods; mathematical methods need inputs on "the quality of and dependence among the experts' probabilities" (search snippet). Unverified in full text. — [IDEAS record](https://ideas.repec.org/a/wly/riskan/v19y1999i2p187-203.html)

### Inferences
- (My derivation.) A linear pool Σ w_i p_i or a logarithmic pool with Σ w_i = 1 of 0.37 and 0.53 lies between 0.37 and 0.53: pooling answers "what is the consensus of several opinions", not "how much does a second witness add". For corroboration it would *lower* the strength whenever a weaker piece joins a stronger one, which is the opposite of what the owner wants.
- (My derivation.) A logarithmic pool on log-odds with weights that sum to k instead of 1 spans the whole range: k = 1 is the geometric average, k = n is naive Bayes (full log-odds addition). The extremizing literature can be read as choosing k between 1 and n by information overlap — the same dial as the effective number of sources in section 6.
- (My reading.) Satopää et al. is the clearest primary statement of the principle the product needs: the reward for agreement must depend on how much of the information behind the agreeing pieces is shared. A README and a paper written by the same authors about the same dataset have high overlap; a participant-list value and a paper statement have less.

### Gaps
- Genest & Zidek 1986 could not be opened (Project Euclid returned no text); the pooling formula is cited from de Carvalho et al., who attribute the external-Bayesianity result to Genest (1984) and co-authors, not to the 1986 survey.
- Winkler 1981 and Clemen & Winkler 1985/1999 are behind paywalls; I could not verify the exact normal-model formulas or any "equivalent number of independent experts" expression in them. A search snippet attributes a statement that "m dependent experts are worth the same as k independent experts where k ≤ m" to a 1995 Neural Computation review (vol. 7, 867–888), author not shown; unverified.

## 6. Is there a principled "logarithmic" corroboration function? Effective number of sources

### Takeaway
I found no established rule of the form "strength × (1 + log count)" in these literatures. The principled forms are (a) addition on a log scale (log-odds, or −ln(1 − p) for noisy-OR) and (b) replacing the count n by an effective count n/(1 + (n − 1)ρ), which saturates at 1/ρ.

### Cited Findings
- Design effect for equal-sized clusters: Deff = 1 + (n* − 1)ρ, where n* is the cluster size and ρ the intraclass correlation; "The effective sample size, defined by Kish in 1965, is calculated by dividing the original sample size by the design effect." The term was "coined by Leslie Kish in his 1965 book 'Survey Sampling'". — [Wikipedia, Design effect](https://en.wikipedia.org/wiki/Design_effect)
- Good shows the logarithm is forced, up to a constant factor, once one asks for an additive measure of evidence that does not depend on the prior. — [Good, "Weight of Evidence: A Brief Survey"](https://www.waterboards.ca.gov/water_issues/programs/tmdl/docs/303d_policydocs/207.pdf)
- Qualitative confirmation that dependent sources behave like fewer independent ones and that gains flatten: see the Clemen & Winkler 1985 abstract in section 5. — [IDEAS record](https://ideas.repec.org/a/inm/oropre/v33y1985i2p427-442.html)

### Inferences
- (My derivation, standard algebra.) For n pieces of evidence that are one "cluster" with pairwise correlation ρ, n_eff = n / (1 + (n − 1)ρ). Limits: ρ = 0 gives n_eff = n; ρ = 1 gives n_eff = 1; n → ∞ gives n_eff → 1/ρ. So with ρ = 0.5 no number of agreeing pieces is ever worth more than two independent ones. Equivalent statement: the variance of the mean of n equally correlated estimates is (σ²/n)(1 + (n − 1)ρ), which tends to ρσ², not to zero.
- (My derivation.) Plugged into the two additive scales: noisy-OR with equal scores becomes S = 1 − (1 − p)^n_eff; naive Bayes becomes log-odds = prior + (n_eff/n) · Σ weights. Both reduce to a single piece at ρ = 1 and to the independent formula at ρ = 0. For unequal scores a matching form is S = 1 − (1 − p_max) · Π_{others} (1 − p_i)^(1 − ρ): ρ = 0 is noisy-OR, ρ = 1 is the maximum. For 0.37 and 0.53 with ρ = 0.5: 1 − 0.47 × 0.63^0.5 = 0.627. This is an interpolation of my own construction, not a published rule; the published analogue is the linear mix in section 3 (0.617 at γ = 0.5).
- (My reading.) A function like 1 + ln(n) has the right qualitative shape (growing, concave) but no derivation behind it in this literature, never saturates, and ignores the individual scores. n_eff has the same concave shape, saturates, and has one interpretable parameter per group of evidence.
- (My reading.) ρ need not be one global number. The evidence kinds fall into natural groups — text written by the dataset authors (title, description, README, linked paper, weaker text match) versus structured records (participant list, dataset column). A defensible design is maximum (or high ρ) within a group and noisy-OR across groups; this mirrors Kish's clusters and Denoeux's "shared evidence is not counted twice".
- (My reading.) Both parameters are measurable from the same labelled data that produced 0.37 and 0.53: the relevant share among datasets where pieces A and B *both* hold tells directly whether the pair behaves like max (share ≈ the higher score), like noisy-OR, or in between.

### Gaps
- Kish 1965 was not opened; the formula is quoted from Wikipedia.
- I did not find a primary source that applies the design-effect formula to evidence combination or to noisy-OR; that transfer is my own.
- I did not search the information-retrieval literature for sub-linear count functions (1 + log tf), since that was assigned to other researchers.

## 7. Limits: which methods give "take the maximum", which give noisy-OR or log-odds addition; Fréchet bounds

### Takeaway
Without any dependence assumption, the probability that at least one of several pieces "holds" lies between the maximum and the capped sum; the maximum is the perfectly-overlapping end and noisy-OR is the independent point in between. Today's "first piece in the priority list decides" is at or below the lower bound.

### Cited Findings
- Fréchet inequalities, disjunction: max(P(A), P(B)) ≤ P(A ∨ B) ≤ min(1, P(A) + P(B)); for n events max_k P(A_k) ≤ P(∨ A_k) ≤ min(1, Σ_k P(A_k)). Conjunction: max(0, P(A) + P(B) − 1) ≤ P(A ∧ B) ≤ min(P(A), P(B)). They are "implicit in the work of George Boole" (1854) and "explicitly derived by Maurice Fréchet" (1935), and are best possible: each bound is attained by some dependence between the events. — [Wikipedia, Fréchet inequalities](https://en.wikipedia.org/wiki/Fr%C3%A9chet_inequalities)
- Independent limit in belief functions = product of weights = 1 − (1 − s1)(1 − s2); fully overlapping limit = minimum of weights = max(s1, s2). — [Denoeux 2008](https://www.utc.fr/~tdenoeux/dokuwiki/_media/en/revues/aij3553_final.pdf)
- Forecast aggregation: complete information overlap → no extremizing (the single shared value); zero overlap → "voting" with strong extremizing. — [Satopää et al.](https://arxiv.org/pdf/1406.2148)

### Inferences
Summary table (my synthesis of the sections above; the "perfectly correlated" column for naive Bayes, noisy-OR and MYCIN is my derivation, since those rules have no dependence parameter of their own):

| Method | Formula for agreeing pieces | Independence assumption | Diminishing returns? | Independent limit | Fully overlapping limit | Published remedy for dependence |
|---|---|---|---|---|---|---|
| Naive Bayes / weight of evidence / Fellegi–Sunter | log-odds = prior + Σ log(P(e_i\|H)/P(e_i\|not-H)) | pieces independent given H and given not-H | not in log-odds; only via the logistic map | itself | correct answer is one piece's weight; the rule gives n times it | interaction terms (Winkler), tree-augmented naive Bayes, chain-rule weights W(H:F\|E) (Good) |
| Noisy-OR | 1 − Π(1 − p_i) | each piece's sufficiency independent of the others | yes, geometric | itself | correct answer is max; the rule overstates | recursive noisy-OR (enter joint values for dependent sets) |
| Dempster's rule, same-direction simple supports | 1 − Π(1 − s_i) | "distinct" bodies of evidence | yes | itself | — | cautious rule; t-norm family; mixed rule with degree γ |
| Cautious rule (Denoeux) | max_i s_i | none (idempotent) | total: a second piece adds nothing unless stronger | does not recover the product | itself | — |
| MYCIN certainty factors | CF1 + CF2 − CF1·CF2 | conditional independence given H and not-H; tree network (Heckerman) | yes | itself (= noisy-OR) | overstates | none in MYCIN |
| Linear / logarithmic pool, weights sum to 1 | weighted arithmetic / geometric mean | none needed; it is an average | no reward at all for agreement | — | returns the common value | extremize by an amount that falls with information overlap |
| Effective-count discount | apply n_eff = n/(1 + (n − 1)ρ) on a log scale | equal pairwise correlation ρ within a group | yes; saturates at 1/ρ pieces | noisy-OR or log-odds addition (ρ = 0) | single piece / max (ρ = 1) | it is the remedy |

- (My arithmetic.) For 0.37 and 0.53 the Fréchet range for "at least one holds" is [0.53, 0.90]; noisy-OR gives 0.704; the mixed rule or exponent discount at half dependence gives about 0.62. Any rule that returns less than 0.53 for these two pieces (an average, or log-odds addition with a base rate above 0.37) is outside the range that "A or B" semantics permits.
- (My reading.) "First piece in a fixed priority list decides" equals the maximum only if the priority order is the score order; otherwise it can sit below the Fréchet lower bound. Replacing "first" by "maximum" is the assumption-free minimum change, and everything above the maximum is a statement about how independent the pieces are.
- (My reading.) Positive correlation between pieces moves the true value from noisy-OR toward the maximum; values *above* noisy-OR (toward the capped sum) arise only when pieces tend to hold on *different* datasets, which is not the corroboration case.
- (My derivation.) The disjunction framing has one caveat: the measured scores are precisions P(relevant | piece holds), not probabilities of events whose union is "relevant". Noisy-OR treats them as independent chances of sufficiency. That is a modelling choice; the direct check is the measured relevance share of datasets where both pieces hold.

### Gaps
- Fréchet 1935 and Boole 1854 were not opened; the inequalities are quoted from Wikipedia.
- I found no source that compares these combination rules empirically on retrieval-style evidence (several text fields naming the same fact). Whether README and linked-paper evidence behave nearer to max or to noisy-OR is an empirical question for the project's own labelled data.
