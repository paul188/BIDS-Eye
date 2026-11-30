# Mathematics of probabilistic information retrieval, applied to ranking a small catalogue of structured records with text fields

Reading notes for the report writer (compiled 13 November 2026).

Conventions used throughout:
- **[established, YEAR]** marks theory older than 2023. **[recent, YEAR]** marks 2023-2026 work.
- **(opened)** means I read the source text itself in this session. **(not opened)** means the fetch failed or was not attempted and the statement rests on memory or on a secondary source; the link is given so it can be checked.
- "R&Z" = Robertson & Zaragoza 2009, *The Probabilistic Relevance Framework: BM25 and Beyond* (opened, full text; equation numbers below are theirs). "CMS" = Croft, Metzler & Strohman, *Search Engines: Information Retrieval in Practice*, ch. 7 (opened, full text). The Manning/Raghavan/Schütze book site (nlp.stanford.edu) refused connections on every attempt, so IIR ch. 11-12 is cited from memory only.
- All numeric examples using N = 1,721 are my own arithmetic and sit under "Inferences".
- `log` is the natural logarithm unless stated.

---

## 1. Probability Ranking Principle (Robertson 1977): statement, assumptions, optimality, and what it says about "tier first, score second"

### Takeaway
The PRP says: order by P(relevant | everything known about the document and query), one number per document; it is optimal (maximum precision at every cut-off, minimum expected 1/0 loss) when relevance is binary, judged document-by-document independently of the other documents shown, and the probabilities are correctly ordered. A lexicographic "tier, then score" order is PRP-optimal only in the special case where every document in a higher tier has a higher probability of relevance than every document in the tier below; otherwise the tier is one more piece of evidence that should be added in log-odds, not a sort key.

### Cited Findings
- **Original statement [established, 1977]**, quoted verbatim in CMS p. 243-244: "If a reference retrieval system's response to each request is a ranking of the documents in the collection in order of decreasing probability of relevance to the user who submitted the request, where the probabilities are estimated as accurately as possible on the basis of whatever data have been made available to the system for this purpose, the overall effectiveness of the system to its user will be the best that is obtainable on the basis of those data." — [CMS ch. 7 (opened)](https://ciir.cs.umass.edu/downloads/SEIRiP.pdf); original paper Robertson, "The probability ranking principle in IR", J. Documentation 33(4):294-304, [doi:10.1108/eb026647 (not opened)](https://doi.org/10.1108/eb026647)
- **Short form [established, 2009]**: "If retrieved documents are ordered by decreasing probability of relevance on the data available, then the system's effectiveness is the best that can be obtained for the data." R&Z add: the PRP "can be justified under some further assumptions, for a range of specific measures of effectiveness. It is not, however, completely general; one can also construct counter-examples. But these counter-examples depend on probabilities defined over a population of users. The PRP is safe for the case considered: an individual user." — [R&Z §2.3 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **Assumption: binary, document-by-document relevance [established]**. R&Z §2.2-2.3: "Given a binary document-by-document relevance property, then this statistical information may be completely encapsulated in a probability of relevance." — [R&Z §2.3 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **Assumption: independence between documents; what is optimised [established]**. "Given some assumptions, such as that the relevance of a document to a query is independent of other documents, it is possible to show that this statement is true, in the sense that ranking by probability of relevance will maximize precision, which is the proportion of relevant documents, at any given rank". Also: "the Probability Ranking Principle doesn't tell us how to calculate or estimate the probability of relevance." — [CMS §7.2 (opened)](https://ciir.cs.umass.edu/downloads/SEIRiP.pdf)
- **Optimality under 1/0 loss and with costs [established, 2008] — from memory, source not reachable**. IIR §11.2.1 states as a theorem that the PRP is optimal in the sense of minimising expected loss (Bayes risk) under 1/0 loss, and notes this "requires that all probabilities are known correctly", which is never the case in practice. IIR §11.2.2 gives the cost-sensitive form: with C1 the cost of missing a relevant document and C0 the cost of retrieving a non-relevant one, retrieve next the document d for which `C0·P(R=0|d) − C1·P(R=1|d) ≤ C0·P(R=0|d′) − C1·P(R=1|d′)` for all not-yet-retrieved d′. — [IIR §11.2 (not opened: connection refused)](https://nlp.stanford.edu/IR-book/html/htmledition/the-1-0-loss-case-1.html)
- **Only the order has to be right [established]**. R&Z §2.5: reliance on the PRP "enable[s] ... very cavalier transformations ... on the basis that the only property we wish to preserve is the rank order of documents"; the resulting score "is not easily reversible to give us ... an explicit estimate" of the probability, because document-independent components were dropped (step 2.3) and "would be required for a good probability estimate." — [R&Z §2.5 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **Evidence may be of any kind [established]**. "Potentially these properties may be rich and include a variety of different kinds of evidence; the only information assumed to be absent is the actual relevance property itself." — [R&Z §2.3 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)

### Inferences
- **Calibration requirement, stated precisely.** For a single score the PRP needs only a monotone function of P(rel|d,q) (rank equivalence, R&Z §2.5). The moment two separately produced numbers are *combined* (a tier and a text score; a fuzzy-match sum and a squashed ts_rank_cd), each must be on a common scale, and the scale the derivation delivers is log-odds (R&Z eq. 2.6, 3.22). A hand-built sum of quantities on different scales is PRP-consistent only by accident.
- **Tier-then-score as a limiting case.** Write the PRF score as `logit P(rel|d,q) = const + V(tier_d) + S_text(d,q)` (R&Z eq. 3.22 with the tier as a feature). Sorting by tier first is the same as letting the tier weight go to infinity. It reproduces the PRP order if and only if

  ```
  V(tier_k) − V(tier_k+1)  ≥  max_d S_text(d,q) − min_d S_text(d,q)      for every adjacent pair of tiers
  ```

  i.e. the weakest "confirmed" document is still more probably relevant than the strongest "probable" one. With a saturating text score the right-hand side is bounded by `Σ_i w_i` (sum of the query terms' maximum weights, R&Z eq. 3.8-3.9), so the condition is checkable from data: estimate `V(tier) = log[P(tier|rel)/P(tier|non-rel)]` on the labelled benchmark and compare the gaps with the text-score spread.
- **What a "missing field" tier means under the PRP.** "Missing" is not "absent". For a document whose diagnosis field is empty, the PRP quantity is `P(rel) = P(condition holds | what is known) · P(rel | condition holds, other evidence)`. `P(condition holds | missing)` is a real number in (0,1) (at minimum the base rate of that value among records where the field is known), so "probable/possible" documents carry a finite penalty `log P(condition holds | missing)`, and a strong text match can legitimately lift them above a weak "confirmed" document. Hard tiers forbid that.
- **Independent-relevance assumption fits this catalogue.** Dataset search has little redundancy between results (each dataset is a distinct resource), so the "relevance independent of other documents" assumption is mild here; the weak point is the estimation of the probabilities, not the principle.
- The population-of-users counter-examples (R&Z §2.3) matter if one ranking must serve users with different intents for the same question text; they are not an argument for tiers.

### Gaps
- I could not open Robertson 1977 or IIR §11.2; the theorem wording and the cost form are from memory.
- I found no source that analyses lexicographic (tier, score) ordering against the PRP directly; the if-and-only-if condition above is my derivation from R&Z eq. 3.22.
- Known PRP extensions for interdependent results (diversity, interactive PRP) were not researched.

---

## 2. Binary Independence Model and the Robertson/Spärck Jones weight

### Takeaway
Starting from the odds of relevance, Bayes inversion plus conditional term independence plus "non-query terms carry no evidence" gives a score that is a *sum over matching query terms* of a log-odds-ratio weight. With binary term presence this weight is `log[p(1−q)/(q(1−p))]`; estimated with 0.5 pseudo-counts it is the RSJ formula; with no relevance data (R = r = 0) it collapses to IDF `log[(N−n+0.5)/(n+0.5)]`.

### Cited Findings
- **Derivation chain, R&Z eq. 2.1-2.11 [established]** (∝q = rank-equivalent for a fixed query; r̄el = non-relevant):

  ```
  P(rel|d,q)  ∝q  P(rel|d,q) / P(r̄el|d,q)                               (2.1)  odds; monotone in p
              =   [P(d|rel,q)/P(d|r̄el,q)] · [P(rel|q)/P(r̄el|q)]          (2.2)  Bayes inversion
              ∝q  P(d|rel,q) / P(d|r̄el,q)                               (2.3)  drop document-independent prior odds
              ≈   Π_{i∈V} P(TF_i=tf_i|rel,q) / P(TF_i=tf_i|r̄el,q)        (2.4)  TERM INDEPENDENCE given rel and given r̄el
              ≈   Π_{i∈q} P(TF_i=tf_i|rel) / P(TF_i=tf_i|r̄el)            (2.5)  QUERY-TERMS assumption: ratio = 1 for non-query terms
              ∝q  Σ_{i∈q} log [P(TF_i=tf_i|rel)/P(TF_i=tf_i|r̄el)]        (2.6)  take log
              =   Σ_{i∈q} U_i(tf_i)                                      (2.7)
              ∝q  Σ_{i∈q, tf_i>0} (U_i(tf_i) − U_i(0))                   (2.8-2.10)  "removing the zeros"
              =   Σ_{i∈q, tf_i>0} w_i                                    (2.11)
  U_i(x) := log [P(TF_i=x|rel)/P(TF_i=x|r̄el)]                           (2.12)
  W_i(x) := U_i(x) − U_i(0)
          = log [ P(TF_i=x|rel)·P(TF_i=0|r̄el) / (P(TF_i=x|r̄el)·P(TF_i=0|rel)) ]   (2.13-2.14)
  ```
  — [R&Z §2.4 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **Named assumptions [established]**: step 2.4 is conditional (not unconditional) independence, "a pair of such assumptions, for the relevant and non-relevant cases"; it can be weakened to Cooper's *linked dependence* `P(a,b|rel)/P(a,b|r̄el) = [P(a|rel)/P(a|r̄el)]·[P(b|rel)/P(b|r̄el)]` (same association among terms in relevant and non-relevant sets). Step 2.5 is a "vague prior": a random vocabulary term is assumed uncorrelated with relevance to this query. The additive form "is not in itself an assumption — it arises naturally from the more basic assumptions". — [R&Z §2.4.2 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **TF can be any discrete property [established]**: "the symbol TF in the basic weighting formula (2.14) can in general be any discrete property or attribute of the document". "Any discrete property with a natural zero can be dealt with using the W_i form of the weight — if we want to include a property without such a natural zero, we need to revert to the U_i form." — [R&Z §2.4.2 and §3 intro (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **BIM weight [established]**: with TF_i binary (t_i = term present),

  ```
  w_i^BIM = log [ P(t_i|rel)·(1 − P(t_i|r̄el)) / ((1 − P(t_i|rel))·P(t_i|r̄el)) ]      (3.1)
  ```
  — [R&Z §3.1 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **RSJ weight with relevance counts [established, 1976/2009]**: N = judged sample (or collection) size, n_i = documents containing t_i, R = relevant documents, r_i = relevant documents containing t_i. MLE ratios "may yield (positive or negative) infinities", so "a small pseudo-count of frequency 0.5" is added:

  ```
  w_i^RSJ = log [ (r_i + 0.5)(N − R − n_i + r_i + 0.5) / ((n_i − r_i + 0.5)(R − r_i + 0.5)) ]      (3.2)
  ```
  — [R&Z §3.1 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **Complement method [established]**: with few judgements, estimate the non-relevant side from the whole collection ("assuming that any document not yet known to be relevant is non-relevant"); eq. 3.2 is unchanged with N, n_i redefined as collection counts. "Experiments suggest that using this complement method gives better estimates than using judged documents only." — [R&Z §3.1 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **IDF falls out with no relevance information [established]**: set R = r_i = 0 in 3.2, "equivalent to setting P(t_i|rel) = 0.5 (other values can be used)":

  ```
  w_i^IDF = log [ (N − n_i + 0.5) / (n_i + 0.5) ]      (3.3)
  ```
  "a close approximation to classical idf". — [R&Z §3.1 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **Negative IDF and the usual repair [established, 2020]**: eq. 3.3 "is negative when df_t > N/2"; Lucene uses `log(1 + (N − df + 0.5)/(df + 0.5))`, ATIRE uses `log(N/df)`. — [Kamphuis et al., ECIR 2020, Table 1 (opened)](https://cs.uwaterloo.ca/~jimmylin/publications/Kamphuis_etal_ECIR2020.pdf)
- **Feedback beyond reweighting [established]**: "term reweighting is not in general an effective method for improving search"; expansion terms are chosen by the offer weight `OW_i ≈ r_i · w_i^RSJ` (eq. 3.5), adding the top ~10. — [R&Z §3.2 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)

### Inferences
- **Where the 0.5 comes from, in estimator form** (my algebra; reproduces eq. 3.2): `p_i = (r_i+0.5)/(R+1)`, `q_i = (n_i−r_i+0.5)/(N−R+1)`; then `p/(1−p) = (r+0.5)/(R−r+0.5)` and `(1−q)/q = (N−R−n+r+0.5)/(n−r+0.5)`.
- **IDF range in a 1,721-record collection** (eq. 3.3, N = 1721): n=1 → 7.05; n=17 (1%) → 4.58; n=172 (10%) → 2.20; n=860 (50%) → 0.00; n=1500 (87%) → −1.91. Lucene form `log(1+·)`: 7.05, 4.59, 2.30, 0.69, 0.14. In a small, topically homogeneous catalogue many query words (e.g. "fMRI", "healthy") sit above N/2, so the non-negative variant is needed; a system with no IDF (the current one) weights such words the same as a term found in one record.
- **How the weight moves with feedback counts** (eq. 3.2, N=1721, n=100): no feedback → 2.78; R=10, r=8 → log[(8.5·1619.5)/(92.5·2.5)] = 4.09; R=10, r=1 → log[(1.5·1612.5)/(99.5·9.5)] = 0.94. The weight rises when the term is over-represented among relevant items (r/R > n/N), falls toward and below zero when it is under-represented.
- **A structured match is a BIM feature.** "Record's diagnosis code equals the code asked for" is a binary property with a natural zero, so its theoretically correct contribution is eq. 3.1/3.2, not a fuzzy-match score. The existing labelled benchmark (question → relevant datasets) can supply r and R pooled over questions for each *type* of condition (diagnosis match, task match, ...), giving one RSJ weight per condition type with 0.5 smoothing. That is relevance feedback used once, offline, to set feature weights.
- The query-terms assumption (2.5) is what makes vocabulary synonyms/expansions a separate modelling step: an expanded term enters the sum only if there is evidence linking it to relevance; adding correlated synonyms "may worsen the term independence assumption" (R&Z §3.2), i.e. double-counts.

### Gaps
- Robertson & Spärck Jones 1976 itself was not opened; formulas are as restated in R&Z.
- No source was found on how stable RSJ/IDF estimates are at N ≈ 2,000; the numbers above only show the range.

---

## 3. BM25, BM25F, and the explicit comparison with PostgreSQL `ts_rank` / `ts_rank_cd`

### Takeaway
BM25 is the BIM weight (IDF) multiplied by a saturating function of length-normalised term frequency that approximates the 2-Poisson "eliteness" weight; BM25F says a term's evidence across fields must be pooled into one weighted pseudo-frequency *before* the saturation, because eliteness is a property of the term in the document, not of the term in each field. PostgreSQL's two ranking functions use no collection statistic at all (no IDF), no saturation per term, and no BM25-style length normalisation; `ts_rank_cd` is a sum over proximity "covers" of a harmonic mean of field weights divided by (1 + noise words).

### Cited Findings

**BM25 derivation**
- **Eliteness / 2-Poisson model [established, Harter 1975; Robertson & Walker 1994]**: hidden binary eliteness E_i per term-document pair; tf depends on relevance only through eliteness. With `p1 = P(elite|rel)`, `p0 = P(elite|r̄el)`, `E1(tf) = P(TF=tf|elite)`, `E0(tf) = P(TF=tf|not elite)`:

  ```
  w_i^elite(tf) = log [ (p1·E1(tf) + (1−p1)·E0(tf)) · (p0·E1(0) + (1−p0)·E0(0))
                        / ( (p1·E1(0) + (1−p1)·E0(0)) · (p0·E1(tf) + (1−p0)·E0(tf)) ) ]      (3.6)
  E_e(tf) ~ Poisson(λ_e),  λ_1 > λ_0                                                         (3.7)
  ```
  The model "depends fairly crucially on the notion that all documents are of the same (fixed) length". — [R&Z §3.4.1 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **Saturation [established]**: w^elite(0) = 0; monotone increasing in tf; bounded, with

  ```
  lim_{tf→∞} w_i^elite(tf) = log [ p1(1−p0) / ((1−p1)p0) ] = w_i^BIM (of the eliteness feature)      (3.8-3.9)
  ```
  "any one term's contribution to the document score cannot exceed a saturation point". Special case: if eliteness coincides with relevance (p1=1, p0=0) the limit is infinite and the weight is linear in tf (classical tf·idf). — [R&Z §3.4.2-3.4.3 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **The saturation curve is a fitted approximation, not derived [established]**: "Lacking an appropriate generative corpus model from which to derive a convenient formula, the authors of BM25 decided to fit a simple parametric curve to this shape": `tf/(k + tf)` (3.10), giving `w_i(tf) = [tf/(k+tf)]·w_i^RSJ` (3.11). — [R&Z §3.4.4 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **Length normalisation [established]**: two hypotheses for long documents, *verbosity* (same content, more words → divide tf by length) and *scope* (more content → do not). Soft compromise:

  ```
  B := (1 − b) + b·(dl/avdl),  0 ≤ b ≤ 1                         (3.12)
  tf′ = tf / B                                                   (3.13)
  w_i^BM25(tf) = [ tf′/(k1 + tf′) ]·w_i^RSJ
               = tf / ( k1·((1−b) + b·dl/avdl) + tf ) · w_i^RSJ   (3.14-3.15)
  ```
  "setting b = 1 will perform full document-length normalisation, while b = 0 will switch normalisation off." The definition of length is not critical (characters, words, unique terms "still get very similar results"). — [R&Z §3.4.5 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **Parameter values [established]**: "the model provides no guidance on how these should be set"; experiments "suggest that in general values such as 0.5 < b < 0.8 and 1.2 < k1 < 2 are reasonably good in many circumstances. However, there is also evidence that optimal values do depend on other factors (such as the type of documents or queries)." The `(k1+1)` numerator factor "does not affect the ranking". — [R&Z §3.5 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf). Anserini's defaults are k1 = 0.9, b = 0.4. — [Kamphuis et al. 2020 (opened)](https://cs.uwaterloo.ca/~jimmylin/publications/Kamphuis_etal_ECIR2020.pdf)
- **Long documents [established, 2011, as described in 2020]**: BM25L "builds on the observation that BM25 penalizes longer documents too much compared to shorter ones" and adds δ (0.5) to the normalised tf: `(k1+1)(c+δ)/(k1+c+δ)`, `c = tf/(1−b+b·L_d/L_avg)`. BM25+ adds "a lower-bound bonus when a term appears at least one time in a document": `(k1+1)·tf/(k1·B+tf) + δ`. — [Kamphuis et al. 2020, §2 (opened)](https://cs.uwaterloo.ca/~jimmylin/publications/Kamphuis_etal_ECIR2020.pdf); Lv & Zhai's original papers not opened.

**BM25F**
- **Why not a linear combination of per-field BM25 scores [established, 2004/2009]**: a linear combination "may be regarded as assuming a separate eliteness property for each term/stream pair ... we would have to apply the usual assumptions of independence (given relevance) between these distinct eliteness properties for the same term. This seems a little unreasonable — a better assumption might be that eliteness is a term/document property, shared across the streams". Consequence: "we should combine evidence across terms and streams in the opposite order ...: first streams, then terms. ... The saturation function should be applied at this stage, to the total evidence for each term." — [R&Z §3.6.1 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- Same point in the TREC-13 paper: "combining BM25 scores across fields can lead to a dangerous over-estimation of the importance of the term". — [Zaragoza, Craswell, Taylor, Saria, Robertson, TREC-13 (opened; formulas garbled in text extraction)](https://trec.nist.gov/pubs/trec13/papers/microsoft-cambridge.web.hard.pdf); the CIKM 2004 paper (Robertson, Zaragoza, Taylor, "Simple BM25 extension to multiple weighted fields") was [not opened](https://doi.org/10.1145/1031171.1031181).
- **Simple BM25F [established]**: one weighted pseudo-document.

  ```
  tf~_i = Σ_s v_s·tf_si          (3.16)
  dl~   = Σ_s v_s·sl_s           (3.17)
  w_i^simpleBM25F = tf~_i / ( k1·((1−b) + b·dl~/avdl~) + tf~_i ) · w_i^RSJ      (3.18)
  ```
  With integer weights this "is equivalent to [BM25] applied to a document in which the title has been replicated five times and the abstract twice". — [R&Z §3.6.3-3.6.4 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **BM25F with per-field length normalisation [established]**:

  ```
  tf~_i = Σ_{s=1..S} v_s · tf_si / B_s                    (3.19)
  B_s   = (1 − b_s) + b_s·(sl_s/avsl_s),  0 ≤ b_s ≤ 1     (3.20)
  w_i^BM25F = tf~_i / (k1 + tf~_i) · w_i^RSJ              (3.21)
  ```
  IDF: "we computed IDFs on the entire collection disregarding streams. This worked well in practice, but it can lead to degenerate cases (e.g., when a stream is extremely verbose and contains most terms for most documents). The proper definition of IDF in this context requires further research". — [R&Z §3.6.3 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **Published tuned values [established, TREC 2003 web tasks]** (R&Z Table 3.1): topic distillation: k1=27.5, b_title=0.95, b_body=0.7, b_anchor=0.6, v_title=38.4, v_body=1.0, v_anchor=35. Named-page: k1=4.9, b_title=0.6, b_body=0.5, b_anchor=0.6, v_title=13.5, v_body=1.0, v_anchor=11.5. — [R&Z Table 3.1 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **How they are tuned [established]**: no closed form; optimise the target metric directly on judged queries. IR measures "are very expensive to evaluate, they have local maxima and plateaus, they are not smooth and they don't have gradients", so: cache evaluations, restrict to a grid ("we did not allow parameters to change beyond the second decimal"), robust line search per parameter, and factor the search. Typical BM25F schedule: (1) optimise k1 and b ignoring streams (all v_s=1, all b_s=b); (2) optimise stream weights jointly, rescaling k1; (3) optimise k1 and each b_s independently; repeat. Alternative: gradient methods on a smooth surrogate when many features are combined. — [R&Z §5 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- TREC-13 procedure (parameter symbols were lost in text extraction and are reconstructed from context): per-field length and saturation parameters found "independently for every field (setting the other field weights to zero)", then the saturation parameter with all weights 1, then title/anchor weights with body fixed at 1; 2-D and 1-D robust line search optimising Precision@10; 4-fold cross-validation on 50-topic sets; "the variance of the parameters was not large across cross-validation sets", so fold averages were used. — [TREC-13 paper §4.1 (opened)](https://trec.nist.gov/pubs/trec13/papers/microsoft-cambridge.web.hard.pdf)

**PostgreSQL**
- **Documentation [current docs, opened]**: `ts_rank` "Ranks vectors based on the frequency of their matching lexemes." `ts_rank_cd` "computes the cover density ranking ... as described in Clarke, Cormack, and Tudhope's 'Relevance Ranking for One to Three Term Queries' ... Cover density is similar to ts_rank ranking except that the proximity of matching lexemes to each other is taken into consideration." It "requires lexeme positional information" and returns zero for stripped vectors. Weights are ordered `{D-weight, C-weight, B-weight, A-weight}`, default `{0.1, 0.2, 0.4, 1.0}`. Normalisation bit mask: 0 ignore length (default); 1 divide by 1 + log(length); 2 divide by length; 4 divide by mean harmonic distance between extents (`ts_rank_cd` only); 8 divide by number of unique words; 16 divide by 1 + log(unique words); 32 divide by itself + 1. — [PostgreSQL docs §12.3.3](https://www.postgresql.org/docs/current/textsearch-controls.html)
- **No global statistics, stated by the docs**: "the ranking functions do not use any global information, so it is impossible to produce a fair normalization to 1% or 100% ... Normalization option 32 (rank/(rank+1)) can be applied to scale all ranks into the range zero to one, but of course this is just a cosmetic change; it will not affect the ordering of the search results." Also: "The built-in ranking functions are only examples. You can write your own ranking functions and/or combine their results with additional factors". — [PostgreSQL docs §12.3.3](https://www.postgresql.org/docs/current/textsearch-controls.html)
- **`ts_rank` for OR-rooted queries, from source (`calc_rank_or`)**: for each unique query lexeme found, with occurrence weights w_j by label:

  ```
  res_term = [ Σ_{j=1..n} w_j / j²   with the highest-weight occurrence moved to j=1 ] / 1.64493406685   (π²/6)
  rank     = ( Σ_terms res_term ) / (number of unique query operands)
  ```
  Source comment: "The ideal score for a term is the weighted harmonic sum ... This normalizes the score to the [0, 1] range." — [tsrank.c, master (opened, raw file)](https://github.com/postgres/postgres/blob/master/src/backend/utils/adt/tsrank.c)
- **`ts_rank` for AND/PHRASE-rooted queries (`calc_rank_and`)**: for every pair of distinct query lexemes and every pair of their positions at distance `dist`:

  ```
  curw = sqrt( w(pos_a) · w(pos_b) · word_distance(dist) )
  res  = 1 − (1 − res)(1 − curw)                 (accumulated: res = 1 − Π(1 − curw))
  word_distance(d) = 1 / (1.005 + 0.05·exp(d/1.5 − 2)),   = 1e-30 for d > 100
  ```
  Only the root operator is inspected (`OP_AND` or `OP_PHRASE` → `calc_rank_and`, otherwise `calc_rank_or`); the code carries the comment "XXX: What about NOT?". — [tsrank.c (opened)](https://github.com/postgres/postgres/blob/master/src/backend/utils/adt/tsrank.c)
- **`ts_rank_cd` (`calc_rank_cd`)**: weights are inverted (`invws[i] = 1/w_i`; a weight > 1 raises "weight out of range"); then for each cover (minimal extent satisfying the tsquery) found by `Cover()`:

  ```
  InvSum = Σ_{query-lexeme occurrences in the cover} 1/w_label
  Cpos   = (number of those occurrences) / InvSum            ← harmonic mean of their field weights
  nNoise = (ext.q − ext.p) − (ext.end − ext.begin)           ← positions spanned minus query occurrences spanned
  Wdoc  += Cpos / (1 + nNoise)
  ```
  Normalisations then divide Wdoc: 1 → `log(len+1)` (natural log); 2 → `len`; 4 → `NExtent/SumDist`; 8 → unique lexemes; 16 → `log2(unique+1)`; 32 → `Wdoc/(Wdoc+1)`. — [tsrank.c (opened)](https://github.com/postgres/postgres/blob/master/src/backend/utils/adt/tsrank.c)
- **Long-document behaviour in the source**: "if doc are big enough then ext.q may be equal to ext.p due to limit of positional information. In this case we approximate number of noise word as half cover's length". — [tsrank.c (opened)](https://github.com/postgres/postgres/blob/master/src/backend/utils/adt/tsrank.c). The limits are: "No more than 256 positions per lexeme"; "Position values in tsvector must be greater than 0 and no more than 16,383". — [PostgreSQL docs §12.11 Limitations (opened)](https://www.postgresql.org/docs/current/textsearch-limitations.html)
- **No IDF anywhere in the file**: the only inputs are the document's own positions, labels, `cnt_length`, and `t->size`; there is no document-frequency or collection lookup. — [tsrank.c (opened)](https://github.com/postgres/postgres/blob/master/src/backend/utils/adt/tsrank.c)

### Inferences
- **Side-by-side** (rows 1-4 from the sources above; the last column is the consequence):

  | Property | `ts_rank` | `ts_rank_cd` | BM25 / BM25F | Consequence of the difference |
  |---|---|---|---|---|
  | Term rarity | none | none | `log(1+(N−n+0.5)/(n+0.5))` per term | Postgres treats a word in 1 record and a word in 1,500 records alike |
  | tf saturation | per term, Σ w_j/j² bounded by π²/6 (OR path) | none per term; linear in number of covers; optional global `x/(x+1)` | per term, `tf~/(k1+tf~)` | in `ts_rank_cd` one repeated term can stand in for a missing one |
  | Length normalisation | optional global divisors | optional global divisors | soft, per field, inside the saturation (b_s) | Postgres options are all-or-log; none is BM25's B |
  | Field weights | multiply each occurrence | harmonic mean inside a cover | multiply tf before saturation (v_s) | in `ts_rank_cd` the lowest-weight occurrence in a cover dominates |
  | Proximity | pairwise distance decay (AND path) | covers, 1/(1+noise) | none (R&Z §3.8: "the PRF ignores positional information") | this is the one thing Postgres has and BM25 lacks |

- **`ts_rank_cd` on a single-term or OR query reduces to a weighted tf sum** (my reading of `Cover()`/`calc_rank_cd`; not stated in the docs): each occurrence is its own cover with one item and zero noise, so `Cpos = w_label` and `Wdoc = Σ_fields w_s·tf_s` summed over all query terms. With flag 32 the result is `Wdoc/(Wdoc+1)`. For one term that is exactly simple BM25F (eq. 3.16-3.18) with k1 = 1, b = 0 and IDF ≡ 1. For several OR-ed terms it differs from BM25F in the place that matters: the saturation is applied once to the sum over *terms*, not per term, so the per-term bound (eq. 3.8) that stops one frequent word from outweighing several distinct matches is absent.
- **Flag 32 is "cosmetic" only in isolation.** The docs are right that `r/(r+1)` cannot reorder results sorted by `r` alone. Once that value is *added* to other score components (vocabulary fuzzy-match scores), it is no longer monotone-neutral: it caps the whole text contribution at 1 and fixes its exchange rate against the other terms at an untuned k = 1. In R&Z's vocabulary it is the "rational" feature transform `f/(λ+f)` with λ = 1 and scaling weight 1 (see §5).
- **Harmonic mean of weights.** With weights 1.0 and 0.05 in one cover, `Cpos = 2/(1 + 20) = 0.095`: a cover that pairs a hit in the 1.0-weight field with a hit in the 0.05-weight field (presumably name and README; I did not check which label each field carries) is worth about a tenth of a cover lying wholly in the 1.0 field and about twice one lying wholly in the 0.05 field. BM25F has no such interaction; fields add inside tf~.
- **Why summing per-field scores after saturation over-counts** (illustration of R&Z §3.6.1): one query term occurring once in each of four fields gets up to four near-saturated contributions, so it can outscore two *different* query terms matched once each. Pooling first gives `tf~ = Σ v_s/B_s` and one saturated contribution bounded by the term's IDF.
- **Very short fields (dataset name, short study fields).** tf is almost always 0 or 1, so the saturation carries no information and the whole within-field variation comes from B_s. With k1 = 1.2, b = 0.75 and a mean length of 5 tokens, a 2-token name gives `1/(1+1.2·0.55) = 0.60` and a 10-token name gives `1/(1+1.2·1.75) = 0.32` for the same single match: a near-2× swing from title length alone. Whether that is signal ("a short name that matches is about the thing") or noise is empirical; the tuned b_title in R&Z Table 3.1 was 0.95 for one task and 0.6 for another, so the literature does not license setting b = 0 for short fields a priori. It does say b_s must be per field (eq. 3.20) and tuned.
- **Very long READMEs.** With dl/avdl = 20, b = 0.75, k1 = 1.2: B = 15.25, so tf = 1 scores `1/(1+18.3) = 0.052` and tf = 5 scores `5/(5+18.3) = 0.215`, against `1/2.2 = 0.455` for a single mention in an average-length README. A dataset with an exhaustive README is penalised for it (the "scope" case), which is the failure BM25L/BM25+ were designed for. The options the theory offers are a smaller b for the README field, a δ lower bound (BM25+), or a small README weight v_s so that it only adds to tf~. In Postgres there is a second, independent problem: positions above 16,383 clamp and at most 256 positions per lexeme are stored, so tf and proximity for a very long README are truncated before any formula sees them.
- **Derived-field double counting.** The LLM-written profile restates the README, so the same word in both is one piece of evidence, not two. BM25F's pooled tf~ handles this gracefully (it lengthens the pseudo-frequency, which then saturates); summing two field scores does not. The IDF caveat in R&Z §3.6.3 applies: IDF should be computed on the record as a whole, and a verbose field can make it degenerate.
- **Feasibility.** Kamphuis et al. ran eight BM25 variants as SQL expressions over an inverted index exported to a relational database (§8). At 1,721 records, BM25F with per-field tf, field lengths and df tables is computable in Postgres SQL or in application memory with no performance concern.

### Gaps
- The explicit 2-Poisson weight formula (Robertson & Walker 1994) is described but not printed in R&Z ("a somewhat messy formula"); I did not open the 1994 paper. Substituting eq. 3.7 into 3.6 gives it directly.
- Clarke, Cormack & Tudhope's cover-density paper was not opened; the implemented formula above is from PostgreSQL source, which differs from the paper's definition in using field weights and the noise divisor.
- My reading that each occurrence is a single-item cover for OR queries is from the source logic, not from a test run.
- No source was found that evaluates BM25F (or any b_s choice) on fields as short as dataset names or on README-like long documentation; the short/long-field statements are derived from the formula.
- The claim that Lv & Zhai titled the long-document problem "When documents are very long, BM25 fails!" is from memory; only Kamphuis et al.'s description was opened.

---

## 4. Language-model retrieval: query likelihood, smoothing, field mixtures, PRMS

### Takeaway
Query likelihood ranks by `Π_i P(q_i|D)` under a smoothed document language model; after algebra the smoothed score is a sum over matching terms of `log(1 + tf-part / collection-probability)`, i.e. tf·idf-like with the IDF supplied by the smoothing. For fielded records the language-model answer is the same as BM25F's in structure: mix the field models *per term* (fixed weights in Ogilvie & Callan; per-term weights P(field | term) estimated from collection statistics in PRMS), then multiply across terms.

### Cited Findings
- **Query likelihood with Jelinek-Mercer [established]**: general smoothed estimate `(1−α_D)·P(q_i|D) + α_D·P(q_i|C)`; with α_D = λ:

  ```
  p(q_i|D) = (1−λ)·f_{qi,D}/|D| + λ·c_{qi}/|C|
  log P(Q|D) = Σ_{i=1..n} log( (1−λ)·f_{qi,D}/|D| + λ·c_{qi}/|C| )
  ```
  "Small values of λ produce less smoothing, and consequently the query tends to act more like a Boolean AND ... As λ approaches 1 ... the query acts more like a Boolean OR or a coordination level match." "values of λ around 0.1 work well for short queries, whereas values around 0.7 are better for much longer queries." — [CMS §7.3.1 (opened)](https://ciir.cs.umass.edu/downloads/SEIRiP.pdf)
- **tf·idf-like form (JM) [established]**: splitting matched/unmatched terms and dropping the document-independent sum,

  ```
  log P(Q|D)  =rank  Σ_{i: f_{qi,D}>0}  log( ((1−λ)·f_{qi,D}/|D|) / (λ·c_{qi}/|C|) + 1 )
  ```
  "directly proportional to the document term frequency and inversely proportional to the collection frequency." — [CMS §7.3.1 (opened)](https://ciir.cs.umass.edu/downloads/SEIRiP.pdf)
- **Dirichlet smoothing [established]**: α_D = μ/(|D|+μ), giving

  ```
  p(q_i|D) = ( f_{qi,D} + μ·c_{qi}/|C| ) / ( |D| + μ )
  log P(Q|D) = Σ_i log[ ( f_{qi,D} + μ·c_{qi}/|C| ) / ( |D| + μ ) ]
  ```
  "Typical values of μ that achieve the best results in TREC experiments are in the range 1,000 to 2,000 ... Dirichlet smoothing is generally more effective than Jelinek-Mercer, especially for the short queries". It is the Bayesian estimate of a multinomial with a Dirichlet prior (pseudo-counts μ·P(w|C)). "The basic query likelihood score with Dirichlet smoothing has similar effectiveness to BM25". — [CMS §7.3.1 (opened)](https://ciir.cs.umass.edu/downloads/SEIRiP.pdf)
- **Field-specific statistics [established]**: for a title feature "the collection probabilities would be estimated from the collection of all title texts, and the μ parameter would be specific to titles." — [CMS §7.4.1 (opened)](https://ciir.cs.umass.edu/downloads/SEIRiP.pdf)
- **General smoothing identity [established, 2001/2004] — from memory**: for any scheme with seen-word estimate p_s(w|d) and unseen estimate α_d·p(w|C),

  ```
  log p(q|d) = Σ_{i: c(q_i;d)>0} log[ p_s(q_i|d) / (α_d·p(q_i|C)) ]  +  n·log α_d  +  Σ_i log p(q_i|C)
  ```
  (term weight with IDF-like denominator; a document-length term; a document-independent constant). — Zhai & Lafferty, "A study of smoothing methods for language models applied to information retrieval", ACM TOIS 22(2), [doi:10.1145/984321.984322 (not opened; three mirror URLs failed)](https://doi.org/10.1145/984321.984322)
- **Mixture of field language models [established, 2003]** (Ogilvie & Callan): `P(Q|θ_D) = Π_i P(q_i|θ_D)` (eq. 1); two-way smoothing `P(w|θ_D) = λ1·P_MLE(w|D) + λ2·P_MLE(w|C)` (eq. 2) with `λ1 = |D|/(|D|+μ)`, `λ2 = μ/(|D|+μ)` (eq. 4, "μ ... often set near the average document length"); over k document representations

  ```
  P(w|θ_D) = Σ_{i=1..k} λ_i·P(w|θ_D(i)),    Σ λ_i = 1,  λ_i ≥ 0        (eq. 5-6)
  ```
  each θ_D(i) smoothed with "a collection language model estimated from all document representations of the same type". The stated difference from score fusion: "it combines the document representations on the query term level, rather than as a post-retrieval score combination." — [Ogilvie & Callan, SIGIR 2003 (opened)](https://www.cs.cmu.edu/~callan/Papers/sigir03-pto.pdf)
- **What they measured [established, 2003]**: TREC-10 homepage finding and TREC-11 named-page finding (known-item, MRR). "There is very strong evidence the mixture-based language modeling approach is better than using the single best representation or using combining rank-based information"; the mixture model "performed significantly better than the meta-search algorithms applied [to] Okapi results. A p-value of 0.06 was obtained when comparing to combMNZ, 0.04 for combSUM, and under 0.01 for other approaches." Homepage-finding MRR 0.658. They also adopt the meta-search preconditions: combined systems should "(1) have compatible output (e.g., on the same scale), (2) each produce accurate estimates of relevance, and (3) be independent of each other." — [Ogilvie & Callan 2003 (opened)](https://www.cs.cmu.edu/~callan/Papers/sigir03-pto.pdf)
- **PRMS [established, 2009]** (Kim, Xue, Croft). Baseline with fixed element weights (HLM): `P(Q|d) = Π_{i=1..m} Σ_{j=1..n} μ_j·P_QL(q_i|e_j)` (eq. 1), `P_QL(q_i|e_j) = (1−λ)P(q_i|e_j) + λP(q_i|E_j)` (eq. 2). PRMS replaces the fixed μ_j by a per-term mapping probability:

  ```
  P_M(E_j|w) = P_M(w|E_j)·P_M(E_j) / Σ_{E_k∈E} P_M(w|E_k)·P_M(E_k)              (eq. 3)
  P(Q|d)     = Π_{i=1..m} Σ_{j=1..n} P_M(E_j|q_i)·P_QL(q_i|e_j)                 (eq. 4)
  ```
  `P_M(w|E_j)` = occurrences of w in element type E_j across the collection / total terms in E_j; "no additional indexing is required". — [Kim, Xue & Croft, ECIR 2009 (opened)](https://ciir-publications.cs.umass.edu/pub/web/getpdf.php?id=861)
- **What PRMS measured [established, 2009]**: IMDB collection: MAP 0.630 (PRMS) vs 0.374 (DQL, document query-likelihood baseline) vs 0.344 (HLM); reciprocal rank 0.635 vs 0.405 vs 0.350; p < 0.01. Monster résumé collection (1,034,795 documents, 60 real queries): MAP 0.530 vs 0.432 vs 0.254. Mapping accuracy: 91 of 134 query terms (68%) mapped to the correct element at rank 1, 84% within the top 2. HLM with fixed trained weights was *worse* than no field weighting on both collections, "reflecting the fact that query terms were targeted into many different XML elements and assigning fixed weights can hurt performance." Failure case: terms mapped to the wrong element. Example weights for "gladiator action scott": gladiator → title 0.634; action → genre 0.971; scott → team 0.440. — [Kim, Xue & Croft 2009 (opened)](https://ciir-publications.cs.umass.edu/pub/web/getpdf.php?id=861)
- **Same idea in the Indri query language [established]**: for "bbc news", `#combine( #wsum( 5.0 bbc.(title) 3.0 bbc.(anchor) 1.0 bbc ) #wsum( 5.0 news.(title) 3.0 news.(anchor) 1.0 news ) )`: "For each term in the query, the #wsum operator constructs a mixture model from the title, anchor, and whole document context language models ... The scores for the two terms are then #combined together." — [Indri Query Language Reference (opened)](https://sourceforge.net/p/lemur/wiki/Indri%20Query%20Language%20Reference/)

### Inferences
- **Dirichlet in tf·idf form** (my substitution of p_s and α_D into the general identity; consistent with the JM derivation CMS prints):

  ```
  log P(Q|D)  =rank  Σ_{i: f_i>0} log( 1 + f_{qi,D} / (μ·P(q_i|C)) )  +  n·log( μ / (|D| + μ) )
  ```
  The first term is unbounded in tf (logarithmic, not saturating); the second is the length penalty, growing with query length n. So Dirichlet QL differs from BM25 in exactly two places: log growth instead of a hard ceiling, and a length correction outside the per-term weight.
- **BM25F and the field-mixture LM agree on the order of operations.** BM25F: `tf~ = Σ_s v_s·tf_s/B_s`, then saturate, then sum over terms. Mixture LM: `P(w|D) = Σ_s λ_s·P(w|θ_D(s))`, then log, then sum over terms. Both pool the fields inside the per-term nonlinearity. Both therefore contradict a design that scores each field separately and adds.
- **Smoothing parameters at this collection's scale.** μ ≈ 1,000-2,000 was tuned for TREC newswire documents of a few hundred words. For a name field of ~5 tokens, μ of that size makes the field's own evidence vanish (λ1 = |D|/(|D|+μ) ≈ 0.005); Ogilvie & Callan's "μ near the average length of that representation" and CMS's "μ specific to titles" imply a separate, much smaller μ per short field. For JM, λ ≈ 0.1 (short queries) keeps the AND-like behaviour.
- **PRMS and this system.** The structured conditions (diagnosis, task, modality, age, sex) are already "mapped" to their fields by the query parser, with certainty close to 1; that is PRMS with a degenerate P(field|term). PRMS's own contribution would be for the *residual free-text terms* over the four text fields: `P(F_j|w) ∝ P(w|F_j)·P(F_j)` from per-field collection frequencies replaces a fixed weight vector {0.05, 0.4, 0.6, 1.0}. PRMS's negative result for fixed weights (HLM below the unweighted baseline) was obtained where query terms target different fields; whether that holds for four overlapping descriptive text fields (name ⊂ short fields ⊂ profile ≈ README) is not established. Overlapping fields make `P(w|F_j)` similar across j, which pushes PRMS toward the prior P(F_j), i.e. back toward fixed weights.
- Ogilvie & Callan's three preconditions for combining scores (same scale, each accurate, independent) are a compact test for any hand-built sum: fuzzy-match scores and squashed cover density fail the first by construction.

### Gaps
- Zhai & Lafferty's paper could not be opened (three URLs failed); the general identity is from memory. IIR ch. 12 likewise.
- Ogilvie & Callan's and PRMS's results are on web known-item search, a movie database and résumés; I found no evaluation of field-mixture models on scientific dataset catalogues.
- Later fielded models (e.g. field-weighted sequential dependence models, BM25F-style neural variants) were not researched.

---

## 5. Robertson & Zaragoza 2009: non-text features as additive log-odds terms, and the transformation functions

### Takeaway
In the PRF, any non-text feature enters the score as one more additive term `λ_i·V_i(f_i)` where `V_i(f) = log[P(F_i=f|rel)/P(F_i=f|non-rel)]`, under two stated assumptions (feature independence given relevance; query-independence of the feature). Because V_i is unknown, it is approximated by a one- or two-parameter monotone function (logarithmic, rational/saturating, or sigmoid) whose parameters are tuned together with BM25F's.

### Cited Findings
- **Assumptions [established]**: "First we make the usual assumption of feature independence with respect to relevance odds ... Second, we will assume that all non-textual features provide relevance information which is independent of the query." "It is possible in principle to relax these assumptions". — [R&Z §3.7 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **The formula [established]**: with d = (c, f), c the term-frequency vector and f = (f_1..f_F) the non-text features, the product in eq. 2.4 includes the features; in eq. 2.5 "none of the terms in f would be dropped"; after the log,

  ```
  P(rel|d,q)  ∝q  Σ_{i∈q, tf_i>0} W_i(tf_i)  +  Σ_{i=1..F} λ_i·V_i(f_i)        (3.22)
  V_i(f_i) := log [ P(F_i=f_i|rel) / P(F_i=f_i|r̄el) ]                          (3.23)
  ```
  "We have artificially added a free parameter λ_i to account for re-scalings in the approximation of W_i and V_i." — [R&Z §3.7 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **Recommended transformation functions [established]** ("V_i functions that we have used with success"):

  ```
  Logarithmic:  log(λ′_i + f_i)
  Rational:     f_i / (λ′_i + f_i)
  Sigmoid:      [ λ′_i + exp(−f_i·λ″_i) ]^(−1)
  ```
  "This development can explain for example why simple scoring functions such as BM25F(q,d) + log(PageRank(d)) may work well in practice ... This can [be] much improved by adding the scaling parameter λ, and it can be further improved (only slightly) by changing the log into a sigmoid and tuning the two extra parameters". Their production functions used "over a dozen parameters". — [R&Z §3.7 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **W form vs U form [established]**: features with a natural zero use `W_i(x) = U_i(x) − U_i(0)` so absent features contribute nothing; "if we want to include a property without such a natural zero, we need to revert to the U_i form." — [R&Z §2.4.2 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **Choosing the function shape from data [established, 2004]**: the TREC-13 system picked each static feature's contribution function by plotting, for training queries, the feature's distribution in the relevant set against the retrieved set (the log-ratio is the ideal contribution if text score and feature are independent; the paper notes they are not independent in practice) and fitting a function to the curve's shape; features were PageRank, ClickDistance and URL length; weights were tuned on 120 queries and checked for over-fitting on held-out queries. — [Zaragoza et al., TREC-13 §4.2-4.3 (opened; equations garbled in extraction, wording paraphrased)](https://trec.nist.gov/pubs/trec13/papers/microsoft-cambridge.web.hard.pdf)
- **Joint tuning [established]**: "When dealing with non-textual features, the optimisation above is usually interleaved with the optimisation of the non-textual features, which can also be done independently or jointly by batches." — [R&Z §5.2.1 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **BM25 scores are not probabilities [established]**: the dropped components mean the score "is not easily reversible" to a probability; a model needing explicit probabilities "has to be considerably modified". — [R&Z §2.5 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)

### Inferences
- **Two kinds of non-text evidence in this system, treated differently by the theory.**
  1. *Query-independent* properties of a dataset (has a README at all, number of subjects, metadata completeness): these are R&Z's static features, eq. 3.22-3.23, with a log / rational / sigmoid transform.
  2. *Query-dependent structured matches* (the record's diagnosis code equals the requested one): R&Z's second assumption excludes these from §3.7, but they fit §2-3.1 directly: each is a discrete property of the document-query pair, weighted by eq. 2.14 / 3.1 / 3.2 exactly like a query term.
- **A three-state feature replaces the tiers.** A condition has states {match, contradiction, field missing}. "Missing" has no natural zero, so the U form applies: `V_c(state) = log[P(state|rel)/P(state|non-rel)]`, three numbers per condition type, estimated from labelled data with 0.5 pseudo-counts as in eq. 3.2. Confirmed/probable/possible tiers are the special case where these numbers are forced to be so far apart that nothing else can bridge them (§1).
- **A fuzzy-match score is a continuous feature, not a weight.** Adding the raw fuzzy score s ∈ [0,1] assumes `V(s) = s`, i.e. that log-odds of relevance are linear in string similarity with slope 1. R&Z's prescription is a fitted transform, e.g. sigmoid `1/(λ′ + exp(−λ″·s))` scaled by λ, because similarity scores typically separate true from false matches sharply around a threshold.
- **The formula the framework implies for this system** (my synthesis of eq. 2.11, 3.19-3.21 and 3.22; no source prescribes it for this case):

  ```
  score(d,q) =   Σ_{c ∈ structured conditions}  λ_c · V_c( state_c(d,q) )
               + Σ_{t ∈ free-text terms}  idf_t · tf~_t / (k1 + tf~_t)
  tf~_t      =   Σ_{s ∈ {name, short fields, profile, README}}  v_s · tf_{t,s} / ( (1 − b_s) + b_s·sl_s/avsl_s )
  idf_t      =   log( 1 + (N − n_t + 0.5)/(n_t + 0.5) )            (record-level n_t, N = 1721)
  ```
  Hard filters remain legitimate as candidate selection (a contradicted condition can have V = −∞); the ranking question is only about what is added among the survivors.
- **Parameter budget.** The text part has k1, three free v_s (one fixed at 1) and four b_s: eight parameters, the same order as the seven that the TREC-13 team tuned on 50 topics with 4-fold cross-validation and found stable. The structured part adds up to three numbers per condition type. A benchmark of roughly 150-170 labelled questions is in the range where R&Z-style factored line search with cross-validation has precedent; a learned model with many more free parameters does not have that precedent here.
- The current `rank/(rank+1)` squash is R&Z's rational transform with λ′ = 1 applied to the *whole* text score rather than per term. If the text score is to be one feature among others, the theory asks that λ′ and its multiplier λ be fitted, not fixed at 1.

### Gaps
- R&Z do not treat query-dependent non-text features or missing values; the three-state construction is my extension of their U-form remark.
- R&Z give no guidance on how many judged queries are needed per parameter; the "precedent" above is a single data point (TREC-13).
- References [12, 13] of R&Z (Craswell et al. on relevance weighting for query-independent evidence), where the transform comparison was measured, were not opened.

---

## 6. Combining evidence: when to add, when to multiply, when to take min/max

### Takeaway
Addition is correct for log-likelihood-ratios of conditionally independent pieces of evidence about the *same* hypothesis (relevance): evidence accumulates. Multiplication is correct for probabilities of *different* events that must all hold (a conjunction) when they are independent: uncertainty compounds. Min is the conjunction's value when the uncertainties are perfectly positively dependent, and is also the fuzzy-logic (Gödel) AND; the p-norm model interpolates between averaging (p = 1) and min/max (p → ∞). For an AND of conditions with different certainty these rules rank documents differently, so the choice is a modelling claim about dependence and about whether partial satisfaction can be compensated.

### Cited Findings
- **Add: log-odds of independent evidence [established]**. From eq. 2.4-2.6 and 3.22, with all evidence e_1..e_n conditionally independent given rel and given non-rel:

  ```
  logit P(rel|e_1..e_n) = logit P(rel) + Σ_i log[ P(e_i|rel) / P(e_i|r̄el) ]
  ```
  "the combination of evidence from the different query terms is just by summation. This is not in itself an assumption — it arises naturally from the more basic assumptions of the model." — [R&Z §2.4.2, §3.7 (opened)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- **Multiply: probability of a conjunction of independent parents [established]**. For a query node q with parents a, b and the Boolean-AND conditional probability table: `bel_and(q) = p_a·p_b`; general operators with parent beliefs p_i:

  ```
  bel_not  = 1 − p_1
  bel_or   = 1 − Π_i (1 − p_i)
  bel_and  = Π_i p_i
  bel_wand = Π_i p_i^{wt_i}
  bel_max  = max_i p_i
  bel_sum  = (Σ_i p_i) / n
  bel_wsum = (Σ_i wt_i·p_i) / (Σ_i wt_i)
  ```
  "If one of the parent probabilities is low (or zero if smoothing is not used), then the combination will have a low probability." — [CMS §7.4.1 (opened)](https://ciir.cs.umass.edu/downloads/SEIRiP.pdf)
- **Fuzzy t-norms [established] — standard definitions, source not opened**: Gödel (minimum) `T(a,b) = min(a,b)`; product `T(a,b) = a·b`; Łukasiewicz `T(a,b) = max(0, a+b−1)`; dual co-norms for OR: `max(a,b)`, `a+b−ab`, `min(1, a+b)`. Fréchet bounds for any joint distribution: `max(0, a+b−1) ≤ P(A∧B) ≤ min(a,b)`. — [Wikipedia, "T-norm" (not opened)](https://en.wikipedia.org/wiki/T-norm)
- **Extended Boolean / p-norm model [established, 1983] — via secondary source**: with term weights w_i ∈ [0,1] in the document and t query terms,

  ```
  sim(q_or, d)  = ( (w_1^p + ... + w_t^p) / t )^(1/p)
  sim(q_and, d) = 1 − ( ((1−w_1)^p + ... + (1−w_t)^p) / t )^(1/p),      1 ≤ p ≤ ∞
  ```
  two-term Euclidean case (p = 2): `sim_or = sqrt((w_1²+w_2²)/2)`, `sim_and = 1 − sqrt(((1−w_1)²+(1−w_2)²)/2)`. — [Wikipedia, "Extended Boolean model" (opened; formulas reconstructed from garbled markup)](https://en.wikipedia.org/wiki/Extended_Boolean_model); original: Salton, Fox & Wu, "Extended Boolean information retrieval", CACM 26(11):1022-1036, [doi:10.1145/182.358466 (not opened)](https://doi.org/10.1145/182.358466)
- **p-norm with query weights and limits [established] — from memory**: `sim_or = ( Σ a_i^p·w_i^p / Σ a_i^p )^(1/p)`, `sim_and = 1 − ( Σ a_i^p·(1−w_i)^p / Σ a_i^p )^(1/p)` with a_i the query-term weights; at p = 1 AND and OR coincide (weighted mean, vector-space-like); as p → ∞ OR → max and AND → min (strict fuzzy Boolean). — [Salton, Fox & Wu 1983 (not opened)](https://doi.org/10.1145/182.358466)
- **Normalised products = geometric means [established]**: `bel_combine = Π p_i^(1/n)`, `bel_weight = Π p_i^(wt_i/Σwt)`; "bel_sum computes the arithmetic mean ... bel_combine and bel_wand compute a geometric mean and weighted geometric mean". — [CMS §7.4.2 (opened)](https://ciir.cs.umass.edu/downloads/SEIRiP.pdf)
- **Measured failure of naive probabilistic OR and AND on real scores [recent, 2026, self-reported]**: fusing calibrated BM25 and dense-vector probabilities with probabilistic OR averaged NDCG@10 28.38 over five BEIR sets against 35.38 for BM25 alone, with 0.06 on ArguAna; a label-tuned variant named "Hybrid-AND" reached 37.22; log-odds-space fusion reached 41.50; convex combination of normalised scores 41.15; reciprocal rank fusion 40.48. — [bayesian-bm25 package documentation, v0.11.0 (opened via PyPI JSON)](https://pypi.org/project/bayesian-bm25/)

### Inferences
- **Worked comparison** (my arithmetic). Three AND-ed conditions; document A satisfies them with certainty (1.0, 1.0, 0.4), document B with (0.7, 0.7, 0.7):

  | Rule | A | B | Prefers |
  |---|---|---|---|
  | Product (independent conjunction, `bel_and`) | 0.400 | 0.343 | A |
  | Geometric mean (`#combine`) | 0.737 | 0.700 | A |
  | Arithmetic mean (`#sum`; p-norm p = 1) | 0.800 | 0.700 | A |
  | Łukasiewicz `max(0, Σ − (n−1))` | 0.400 | 0.100 | A |
  | p-norm AND, p = 2 | 0.654 | 0.700 | B |
  | p-norm AND, p = 5 | 0.518 | 0.700 | B |
  | Minimum (Gödel; p → ∞) | 0.400 | 0.700 | B |
  | Log-odds sum, prior 0.5, A clipped to (0.99, 0.99, 0.4) | σ(8.79) = 0.9998 | σ(2.54) = 0.927 | A |

  Two families: *compensatory* rules (product, means, log-odds) let two certain conditions make up for one doubtful one; *weakest-link* rules (min, high-p) do not.
- **Which is right for an AND of filter conditions.** If the numbers are probabilities that each condition truly holds for the record, the target is P(all hold). By the Fréchet bounds it lies between the Łukasiewicz value and the minimum: it equals the product when the uncertainties are independent (the diagnosis is uncertain for a reason unrelated to why the task is uncertain), and approaches the minimum when they are perfectly positively dependent (all were inferred from the same sparse README or the same extraction step, so they are right or wrong together). Product is therefore the default under independent sources; min is the correct limit under a shared source; nothing above the minimum is a valid probability of the conjunction.
- **Log-odds addition answers a different question.** Three conditions each at 0.7 give 0.927 under log-odds addition and 0.343 under product. Both are correct for their premise: log-odds addition treats each as an independent *witness* that the document is relevant; product treats each as a *requirement* that might not be met. Structured filter conditions in an AND are requirements. Free-text term matches are witnesses. A score that adds everything conflates the two.
- **Composing the two.** `P(rel|d) = P(all conditions hold | d) · P(rel | conditions hold, text evidence)`. In log space this is `Σ_c log p_c + log σ(text log-odds + prior)`: a confirmed condition (p = 1) contributes 0, an uncertain one contributes a finite penalty `log p_c`, a contradicted one −∞ (filtered). This is the inference-network `#wand` form with weights 1 (§7). The alternative, pure PRF form (§5), adds a positive weight for a match and a negative one for a mismatch; the two coincide in ordering when every candidate has the same set of conditions and differ only in how "missing" is priced.
- **The noisy-OR already inside Postgres.** `calc_rank_and` accumulates `1 − Π(1 − curw)`, the `bel_or` formula, over position pairs: each close pair is treated as an independent witness. `ts_rank_cd` instead sums covers linearly. Neither is a conjunction over query conditions.
- **Why a plain sum of [0,1] scores is none of the above.** `Σ s_i` with s_i ∈ [0,1] is n times `bel_sum` (the p = 1 p-norm): fully compensatory, AND indistinguishable from OR. That is the operator the current hand-built sum implements across its components.

### Gaps
- Salton, Fox & Wu 1983 was not opened; the weighted formulas, the p → ∞ limits and any recommended p values are from memory or Wikipedia.
- The t-norm definitions and Fréchet bounds are standard mathematics cited to a page I did not open.
- I found no IR study that measures product vs min vs p-norm for conjunctions of *uncertain structured attributes* (as opposed to term weights); the recommendation by dependence structure is derived, not measured.
- The 2026 fusion numbers are the package author's own and concern BM25 + dense fusion, not structured conditions.

---

## 7. Bayesian inference networks (Turtle & Croft; InQuery / Indri / Galago operators)

### Takeaway
The inference network model gives every piece of evidence a belief in [0,1] (for text, a Dirichlet-smoothed language-model probability with field-specific statistics) and defines soft Boolean operators as closed-form functions of parent beliefs: product for AND, noisy-OR for OR, weighted geometric mean for `#wand`/`#weight`, weighted arithmetic mean for `#wsum`, plus hard filters `#filreq`/`#filrej` and document priors `#prior`. It is the one classical model built specifically for structured queries that mix required conditions, weighted soft evidence and field restrictions.

### Cited Findings
- **Model [established, 1991/2004/2009]**: document node → representation nodes (features, with probabilities from per-document language models) → query nodes (operators) → information need. Representation nodes "do not represent the occurrence of a particular feature in a document, but instead capture the probability that the feature is characteristic of the document". All events are binary; a multiple-Bernoulli model is used whose estimate equals the Dirichlet-smoothed multinomial:

  ```
  P(r_i|D, μ) = ( f_{ri,D} + μ·P(r_i|C) ) / ( |D| + μ )
  ```
  with counts, collection probabilities and μ "specific to the document structure of interest" (e.g. titles only). "the same estimation formula is used for proximity-based features as for words." — [CMS §7.4.1 (opened)](https://ciir.cs.umass.edu/downloads/SEIRiP.pdf); Turtle & Croft, "Evaluation of an inference network-based retrieval model", ACM TOIS 9(3), [doi:10.1145/125187.125188 (not opened)](https://doi.org/10.1145/125187.125188)
- **Operator formulas [established]**: derived by marginalising a node's conditional probability table over independent parents; AND table (1 only when all parents true) gives `bel_and = Π p_i`. Full list as in §6: `bel_not = 1 − p`, `bel_or = 1 − Π(1 − p_i)`, `bel_and = Π p_i`, `bel_wand = Π p_i^{wt_i}`, `bel_max = max p_i`, `bel_sum = Σ p_i / n`, `bel_wsum = Σ wt_i·p_i / Σ wt_i`. "Although Bayesian networks permit arbitrary combinations ..., the inference network retrieval model is based on operators that can be computed efficiently." — [CMS §7.4.1 (opened)](https://ciir.cs.umass.edu/downloads/SEIRiP.pdf)
- **`#wand` equals query likelihood [established]**: "The weighted AND operator is very important ... Using this form of combination and restricting the evidence (representation nodes) to individual words gives the same ranking as query likelihood." — [CMS §7.4.1 (opened)](https://ciir.cs.umass.edu/downloads/SEIRiP.pdf). Indri: `#combine( literacy rates africa )` "returns a ranked list that is exactly equivalent to the query likelihood ranking (under the given smoothing conditions)." — [Indri Query Language Reference (opened)](https://sourceforge.net/p/lemur/wiki/Indri%20Query%20Language%20Reference/)
- **Normalised operators [established]**: `#combine` and `#weight` are `bel_combine = Π p_i^(1/n)` and `bel_weight = Π p_i^(wt_i/Σ wt)`; the normalisation makes nested operators comparable ("allows us to describe the belief computation ... in terms of various types of means"). — [CMS §7.4.2 (opened)](https://ciir.cs.umass.edu/downloads/SEIRiP.pdf)
- **Indri operator inventory [established]**: belief operators `#combine`, `#weight`, `#not`, `#max`, `#or`, `#band` (Boolean and), `#wsum`, `#wand`; filters `#scoreif` (alias `#filreq`) and `#scoreifnot` (alias `#filrej`); `#prior(NAME)`; field/extent restriction `#beliefop[field](...)`, term-in-field `term.(field)`. Warning in the reference: "it always 'safest' to default to using the #combine or #weight operator ... NEVER use #wsum or #wand unless you really know what you're doing!" — [Indri Query Language Reference (opened)](https://sourceforge.net/p/lemur/wiki/Indri%20Query%20Language%20Reference/)
- **Filters and non-text evidence [established]**: `#filreq(#less(READINGLEVEL 10) george washington)` retrieves only documents meeting the numeric condition and ranks by the rest; `#combine(#prior(RECENT) global warming)` multiplies in a document prior; `#filter` in Galago "is similar to #combine, but with the difference that the document must contain at least one instance of all terms"; "The filter operator also could be used with numeric and date field operators so that non-textual evidence can be combined into the score." — [Indri reference (opened)](https://sourceforge.net/p/lemur/wiki/Indri%20Query%20Language%20Reference/); [CMS §7.4.2 (opened)](https://ciir.cs.umass.edu/downloads/SEIRiP.pdf)
- **Field mixture inside an AND [established]**: `#combine( #wsum( 5.0 bbc.(title) 3.0 bbc.(anchor) 1.0 bbc ) #wsum( 5.0 news.(title) 3.0 news.(anchor) 1.0 news ) )`, i.e. arithmetic (mixture) across fields per term, geometric across terms. — [Indri reference (opened)](https://sourceforge.net/p/lemur/wiki/Indri%20Query%20Language%20Reference/)

### Inferences
- **A question in this system written as an inference network.** For "diagnosis X, task Y, mentions Z in text":

  ```
  #filrej( contradicted-condition
    #weight( w_dx   b_dx(d)                      ← belief that the record's diagnosis is X
             w_task b_task(d)                    ← belief that the task is Y
             w_txt  #combine( #wsum( v_name z.(name)  v_short z.(short)  v_prof z.(profile)  v_readme z.(readme) ) ... ) ) )
  log score = Σ_i (w_i/Σw)·log b_i(d)
  ```
  where a structured belief is 1 for a confirmed match, a calibrated value in (0,1) for an uncertain or fuzzy match, and the base rate P(X | field missing) for a missing field. This expresses confirmed / probable / possible as beliefs that multiply, instead of as tiers.
- **The log-belief form is BM25F's sibling, not its twin.** `#wand` adds `w_i·log p_i` (log-probabilities, ≤ 0, penalty for weak evidence); the PRF adds `W_i` (log-odds-ratios, ≥ 0, reward for present evidence). For small p, `logit p ≈ log p`, so on text terms they behave alike (CMS: QL-Dirichlet "has similar effectiveness to BM25"). They differ at the top end: a belief of 1 contributes 0 in `#wand` and +∞ in log-odds, which is why structured certainties fit the belief form more naturally than the log-odds form.
- **Smoothing is what makes AND soft.** With unsmoothed beliefs, `bel_and` is zero when any parent is zero (strict Boolean). The softness of `#combine` on text comes entirely from the μ·P(r|C) pseudo-count; the softness on a structured condition would come entirely from the belief assigned to "missing" or "fuzzy match". If that belief is not calibrated, the weights w_i absorb the error.
- **Operator choice maps onto §6**: `#band`/`#filreq` = hard requirement; `#combine`/`#weight`/`#wand` = independent-conjunction product (compensatory in log space); `#max` = Gödel OR (synonym lists; the best-matching vocabulary code wins instead of summing all matched codes); `#or` = noisy-OR; `#wsum` = mixture. Summing fuzzy scores over all matched codes of a concept is `#sum`-like; the model's operator for alternatives that denote the same concept is `#syn` (pool counts) or `#max`.

### Gaps
- Turtle & Croft 1991 and Metzler & Croft 2004 ("Combining the language model and inference network approaches to retrieval") were not opened; the operator set is taken from CMS (whose authors built Indri/Galago) and from the Indri reference. The original InQuery default belief (0.4 + 0.6·tf·idf form) is from memory and is not used above.
- The Indri reference lists the operators but gives formulas only by example; `#wsum`/`#wand` un-normalised forms are from CMS.
- No evaluation of inference-network operators on queries with *probabilistic structured attributes* was found.

---

## 8. Recent work (2023-2026) revisiting or extending these models, and what was measured

### Takeaway
Nothing published in 2023-2026 overturns the classical framework; the measured gains from new lexical formulas are about one NDCG point or less, BM25 variants remain statistically indistinguishable, and the most relevant new strand (2026) turns BM25 scores into calibrated probabilities by an affine map into log-odds plus a prior, which improves calibration by large factors but leaves ranking essentially unchanged and has so far only self-reported evidence.

### Cited Findings
- **BM25 variants are equivalent in effectiveness [established, 2020]**. Eight variants (Robertson, Lucene default, Lucene accurate, ATIRE, BM25L, BM25+, BM25-adpt, TF_l∘δ∘p×IDF), k1 = 0.9, b = 0.4, on Robust04 / Core17 / Core18. AP ranges: Robust04 0.2516-0.2571; Core17 0.1931-0.2112; Core18 0.2447-0.2501. "Both an ANOVA and Tukey's HSD show no significant differences between any vari[ant]"; "effectiveness differences in IR experiments are unlikely to be the result of the choice of BM25 variant". All variants were implemented as SQL over an inverted index exported to a relational database (MonetDB). — [Kamphuis, de Vries, Boytsov & Lin, ECIR 2020 (opened)](https://cs.uwaterloo.ca/~jimmylin/publications/Kamphuis_etal_ECIR2020.pdf)
- **BM25S [recent, July 2024]**: an implementation technique, not a new model: BM25 scores are computed at indexing time and stored in sparse matrices; variants whose score is non-zero at tf = 0 (BM25L, BM25+) are handled by subtracting the non-occurrence score `S^θ(t) = S(t, ∅)` and adding `Σ_i S^θ(q_i)` back per query, "to obtain the exact scores". Measured: throughput, "over 100x higher throughput in 10 out of the 14 datasets" against Rank-BM25, "in one instance ... a 500x speedup". Its BEIR table (k1 = 1.2, b = 0.75) shows average NDCG@10 of 39.9 for BM25+ and 39.5 for BM25L. — [Lù, arXiv:2407.03618 (opened)](https://arxiv.org/abs/2407.03618)
- **BMX [recent, August 2024, preprint from an embedding vendor]**: adds an entropy-weighted query-document overlap term to BM25:

  ```
  score(D,Q) = Σ_i [ IDF(q_i) · F(q_i,D)·(α+1) / ( F(q_i,D) + α·|D|/avgdl + α·Ē )  +  β·E(q_i)·S(Q,D) ]
  S(Q,D) = |Q ∩ D| / m                                   (fraction of query tokens present: a coordination term)
  Ẽ(q_i) = − Σ_j p_j·log p_j,  p_j = sigmoid(F(q_i, D_j)) over documents containing q_i;   E = Ẽ / max Ẽ;   Ē = mean E
  α = max(min(1.5, avgdl/100), 0.5),   β = 1/log(1+n),   IDF = log( (n − l + 0.5)/(l + 0.5) + 1 )
  ```
  Measured: BEIR average NDCG@10 41.52 vs 40.36 for BM25 in the same library (best lexical result on 11 of 15 sets); long-document LoCo benchmark 90.12 vs 89.98; with LLM query augmentation 42.05 vs 41.44 on seven sets. A score normalisation `score / (m·log(1 + (n−0.5)/1.5) + 1)` is proposed for thresholding. No significance tests appear in the tables I read. — [Li, Lipp, Shakir, Huang & Li, arXiv:2408.06643 (opened)](https://arxiv.org/abs/2408.06643)
- **Learned sparse retrieval, SPLADE-v3 [recent, March 2024]**: "statistically significantly more effective than both BM25 and SPLADE++ ... more than 40 MRR@10 on the MS MARCO dev set, and improves by 2% the out-of-domain results on the BEIR benchmark", via a meta-analysis over more than 40 query sets. — [Lassance et al., arXiv:2403.06789 (abstract opened)](https://arxiv.org/abs/2403.06789). Mechanism (from memory, SPLADE papers [not opened](https://arxiv.org/abs/2107.05720)): a masked-language-model head produces a weight per vocabulary term, `w_j = max_i log(1 + ReLU(logit_ij))`, for query and document; the score is their dot product; i.e. learned term weights plus learned expansion replacing tf·idf.
- **Bayesian BM25 [recent, February-March 2026, Zenodo preprints + reference package]**: converts a BM25 score s into a probability with a sigmoid likelihood and a heuristic prior, combined by Bayes' rule:

  ```
  L = σ( α·(s − β) )                                     (α steepness, β midpoint, e.g. median score)
  tf_prior   = 0.2 + 0.7·min(1, tf/10)
  norm_prior = 0.3 + 0.6·(1 − min(dl/avdl, 0.5))
  prior      = clamp( 0.7·tf_prior + 0.3·norm_prior, 0.1, 0.9 )
  posterior  = L·prior / ( L·prior + (1−L)(1−prior) )
  ```
  — formulas as reviewed in [Turnbull, "Can BM25 be a probability?", 6 March 2026 (opened)](https://softwaredoug.com/blog/2026/03/06/probabilistic-bm25-utopia); package: [bayesian-bm25 on PyPI, 15 releases from 0.1.0 (14 Feb 2026) to 0.11.0 (17 Mar 2026) (opened via JSON API)](https://pypi.org/project/bayesian-bm25/); papers: Jeong, "Bayesian BM25: A Probabilistic Framework for Hybrid Text and Vector Search", [doi:10.5281/zenodo.18414940 (not opened)](https://doi.org/10.5281/zenodo.18414940)
- **What Bayesian BM25 measured (self-reported)**: (a) *Ranking is essentially unchanged*: NFCorpus NDCG@10 0.5050 vs 0.5023 raw BM25; SciFact 0.5791 vs 0.5900 raw. (b) *Calibration*: expected calibration error 0.6519 (no base rate) → 0.1461 with an automatically estimated corpus base-rate prior on NFCorpus (−77.6%), 0.7989 → 0.2577 on SciFact (−67.7%); fitting α, β on labels gives ECE ≈ 0.009-0.010; plain Platt scaling and min-max normalisation reach ECE 0.016-0.019. (c) *Hybrid fusion* on five BEIR sets with a MiniLM encoder: BM25 35.38, dense 38.32, RRF 40.48, convex 41.15, best log-odds fusion 41.50-41.64 average NDCG@10. (d) *Per-field probabilities fused in log-odds lose to concatenated BM25* in sparse-only mode; the documentation's explanation: "field separation fragments term statistics (smaller per-field document frequency, shorter effective document lengths)". — [bayesian-bm25 documentation (opened)](https://pypi.org/project/bayesian-bm25/)
- **Adoption claims**: listed as an MTEB baseline (`bb25`), a txtai normalisation option, and a Vespa sample application. — [bayesian-bm25 documentation (opened)](https://pypi.org/project/bayesian-bm25/) (the package's own claim; the linked repositories were not checked)
- **Independent practitioner assessment [recent, March 2026]**: the prior is a heuristic ("There's plenty to quibble with ... probably not nearly as battle tested as the original BM25 scoring"), it ignores document frequency, and "The real power of Bayesian BM25 comes in its calibration step ... the ability to learn their parameters from labels makes the probabilities sensible + usable downstream." — [Turnbull 2026 (opened)](https://softwaredoug.com/blog/2026/03/06/probabilistic-bm25-utopia)
- **Query-side BM25 on long reasoning queries [recent, September 2025; SIGIR 2026 reproducibility track]**: reproducing the BRIGHT benchmark's lexical baseline revealed an undocumented variant, BM25Q, "which applies BM25 weighting to the query itself. On long, multi-sentence queries, BM25Q consistently outperforms standard BM25"; across five further benchmarks its gains are "largely specific to BRIGHT, while fusion with standard BM25 provides the most consistent improvements". — [arXiv:2509.02558 (abstract opened)](https://arxiv.org/abs/2509.02558)

### Inferences
- **Bayesian BM25 is R&Z eq. 3.22 read backwards.** From the posterior formula, `posterior odds = [L/(1−L)]·[prior/(1−prior)]`, so

  ```
  logit(posterior) = α·(s − β) + logit(prior)      [+ logit(base rate) in the three-term version]
  ```
  an affine rescaling of the BM25 score into log-odds plus an additive prior. This is the Platt-scaling form and is exactly what the PRF predicts: BM25 is a log-odds up to the document-independent constants dropped at eq. 2.3 and 2.10, and α, β restore them. The practical content is therefore: fit two numbers (α, β) per score source on labelled data, then add in log-odds. That is directly usable for putting a text score and structured-match evidence on one scale.
- **Its own result (d) is an independent confirmation of the BM25F argument**: scoring fields separately and fusing afterwards underperformed pooling the text, for the stated reason that per-field statistics are fragmented. Combine fields before the nonlinearity (§3, §4).
- **Cautions on the 2026 numbers.** They come from the package author; the published tables contain anomalies (Platt scaling reported with near-zero NDCG although a monotone transform cannot change a ranking; one multi-head variant reported at 76.96 on ArguAna and 17.26 on NFCorpus beside ~37 and ~35 for every other method; the text and the table give different averages for the multi-field variant). I would not cite the fusion ranking as established; the calibration direction (large ECE reductions from any fitted monotone map) is unsurprising and consistent across their methods.
- **Size of the prize from changing the lexical formula.** Variant choice: no significant difference (2020). BMX over BM25: +1.2 NDCG@10 points on BEIR, +0.14 on long documents (2024). These are small against what the classical theory identifies as *missing* from the current system (no IDF, no per-term saturation, no principled field pooling): the first-order gains are in adopting the established model, not a recent variant.
- **BMX's added term is a coordination-level match** (`|Q ∩ D|/m`, the fraction of query terms present), scaled by term entropy. For a system whose text conditions are already an AND/OR tsquery, the same information is available from the Boolean match itself.
- **Learned sparse retrieval is a poor fit at this scale.** SPLADE's reported advantage is in-domain MS MARCO training and +2% out-of-domain; a 1,721-record neuroimaging catalogue has no training set of that kind, the vocabulary problem is already handled by a controlled vocabulary and an LLM-written profile, and inference cost buys nothing at this size. I found no measurement on small scientific-metadata collections.
- **BM25Q's lesson transfers in spirit**: when questions are long natural-language sentences, weighting *query* terms (down-weighting repeated or generic words in the question) matters; in this system the LLM query parser already performs that selection.

### Gaps
- The Zenodo papers for Bayesian BM25 were not opened; formulas are from the package documentation and an independent blog review. I found no peer-reviewed or third-party replication of its results as of 13 November 2026.
- One web search for 2025-2026 arXiv work on calibrated lexical scores returned nothing beyond the items above; this is a thin search, not evidence of absence.
- I found no 2023-2026 study of BM25F, field-weighted probabilistic ranking, or evidence combination specifically for small (≈10³ records) structured scientific catalogues, and none evaluating ranking quality of PostgreSQL `ts_rank`/`ts_rank_cd` against BM25 on a judged collection.
- SPLADE's weighting formula is from memory; only the v3 abstract was opened.
- Not covered: BM42 (Qdrant, 2024), Postgres BM25 extensions (e.g. ParadeDB `pg_search`, VectorChord-bm25), and neural rerankers; these are implementation routes rather than theory and were outside the tool budget.
