# Clinical eligibility criteria and cohort query corpora as a test set for logical clause separation

Researched 2026-11-25. Marks: **[opened]** = I downloaded the files and counted or read rows myself; **[paper]** = read in the paper; **[snippet]** = seen only in a search-result summary, not checked in full text. My own counts are cited to the download link of the file counted. "Line" = one non-empty line of a criteria file, which in Chia is one criterion (12,409, the same number the paper gives).

## 1. What exists, what is annotated, size, agreement, licence, access

### Takeaway
Two corpora with human logic annotation are downloadable without credentials: Chia (CC BY 4.0, the only one with explicit OR groups plus scope spans plus negation) and the Leaf Clinical Trials corpus, LCT (CC BY 4.0, OR / AND / negation / exception / if-then relations, no scope spans). Neither ships a Boolean expression per sentence. The human-written logical forms (LLF) are announced as public but the named repository is empty. A September 2026 preprint adds 160 criteria with three-rater labels, but only yes / no flags.

### Cited Findings

**Chia (Kury 2020) [opened, both variants]**
- Two zip files, 2.5 MB and 2.4 MB, licence CC BY 4.0, no login, DOI 10.6084/m9.figshare.11855817.v2. Files: [with scope](https://ndownloader.figshare.com/files/21728850), [without scope](https://ndownloader.figshare.com/files/21728853) — [Figshare record](https://figshare.com/articles/dataset/Chia_Annotated_Datasets/11855817)
- 1,000 Phase 4 interventional trials, 12,409 criteria, 15 entity types, 12 relation types; each criterion is a directed acyclic graph; inclusion and exclusion are separate files per trial — [Chia paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7452886/)
- Paper figures: OR 4,939 (29.9 % link more than two entities, up to 25), AND 3,679, 4,161 scope objects. NOT is an entity, not a relation. Agreement on 50 trials: Cohen's kappa 0.80 phrase level, 0.85 token level (entity spans; I found no separate agreement figure for the OR / AND / scope structure) — [Chia paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7452886/)
- My counts, with-scope variant: 2,000 .ann files, 12,409 lines (4,580 inclusion, 7,829 exclusion). OR groups 4,964 (3,486 pairs, 831 triples, 647 larger, max 25); AND 2,666; Has_negation 829; Negation entities 843; Scope spans 4,254; Has_scope 1,513; Subsumes 1,875; Has_value 3,643; Has_temporal 3,092; Has_qualifier 3,040; 1,822 discontinuous spans — [Chia with scope](https://ndownloader.figshare.com/files/21728850)
- My counts, without-scope variant: OR groups 5,011, AND 3,715, Has_negation 849 — [Chia without scope](https://ndownloader.figshare.com/files/21728853). Counts differ a little from the paper (4,964 / 5,011 versus 4,939 OR); the paper AND figure (3,679) is close to the without-scope variant (3,715), far from the with-scope one.
- Lines by phenomenon (mine): OR 3,960 (968 inclusion / 2,992 exclusion); AND 2,153; OR and AND together 861; at least one scope span 3,029; negation 735; negation together with OR 374; exception cue words (except, unless, other than, excluding) 276; "and/or" 260; inner semicolon 185; bracket 2,638; nested bracket 133; unbalanced parenthesis 83 — [Chia with scope](https://ndownloader.figshare.com/files/21728850)
- 2,763 of 12,409 lines carry a label saying the criterion cannot be queried or judged (Non-query-able, Post-eligibility, Subjective_judgement, Parsing_Error ...) (mine) — [Chia with scope](https://ndownloader.figshare.com/files/21728850). The paper reports 1,606 lines without evaluable annotation, and its own numbers do not fully add up (12,409 − 1,606 ≠ 10,768) — [Chia paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7452886/)

**Leaf Clinical Trials corpus, LCT (Dobbins 2022) [opened]**
- One file of 1.3 MB, CC BY 4.0, no login — [Figshare 17209610](https://doi.org/10.6084/m9.figshare.17209610), [direct download](https://ndownloader.figshare.com/files/36053381)
- 1,006 documents. Logical entities Exception and Negation; logical relations And, If-Then, Negates, Or; other relations Except, Example-Of, Abbrev-Of — [LCT paper](https://arxiv.org/pdf/2207.13757)
- My counts: 10,933 lines; Or 4,158; And 822; If-Then 259; Negates 980; Except 156; Example-Of 1,491; Equivalent-To 518; Abbrev-Of 461; Before 320; After 165. Lines: Or 2,554; And 702; Negates 845 (331 of them also with Or); Except 124; inner semicolon 89; "and/or" 136 — [LCT download](https://ndownloader.figshare.com/files/36053381)
- Or is stored as a chain of pairs (A-Or->B, B-Or->C), so groups must be rebuilt; there are no scope spans. Inclusion and exclusion sit in one file under their header line — [LCT download](https://ndownloader.figshare.com/files/36053381)
- Agreement (exact span and type): entities 78.1 %, relations only 60.9 %; 119 of 1,006 documents doubly annotated; about half (493) machine-predicted and then corrected — [LCT paper](https://arxiv.org/pdf/2207.13757)

**Leaf Logical Forms, LLF (the closest to our need) [paper; release empty]**
- 2,000 criteria lines turned by hand into nested `intersect(...)` / `union(...)` forms with predicates, INC / EXC at the top of each file, 600 of the lines chosen for complexity. Agreement by BLEU 82.4 % with only 20 lines triple-annotated; a post-check judged 28 of 30 correct — [LeafAI paper, appendix A](https://arxiv.org/pdf/2304.06203)
- The paper gives https://github.com/ndobb/clinical-trials-seq2seq-annotation. On 2026-11-25 this repository holds only a one-line README on its single branch (size 0, last push 2022-05-16) [opened] — [LLF repository](https://github.com/ndobb/clinical-trials-seq2seq-annotation)
- A relative survives: 2,012 text → form pairs (1,609 train, 403 test; 1,784 have at most 15 words) in the LCT code repository, committed 2022-04-30 [opened] — [train.json](https://raw.githubusercontent.com/uw-bionlp/clinical-trials-gov-data/HEAD/data/seq2seq/train.json), [test.json](https://raw.githubusercontent.com/uw-bionlp/clinical-trials-gov-data/HEAD/data/seq2seq/test.json). The repository has no licence file, and the forms are often logically wrong, for example `-  Previously known liver disease (other than fatty liver)` → `or(cond().name('liver disease')..., cond().name('fatty liver'))` (verbatim except for the shortened filter). The pairs carry no INC / EXC mark.

**2026 preprint: Turaev et al., disjunction in lung cancer criteria [paper; data partly opened]**
- 23 September 2026, Research Square, not peer reviewed. 160 criteria labelled Y / N for disjunction, negation, temporal by three raters; Fleiss' kappa 0.955 / 0.730 / 0.850. The three raters are authors — [Turaev et al.](https://www.researchsquare.com/article/rs-11090054/v1)
- Public Mendeley deposit, MIT code, CC BY 4.0 labels; includes guidelines, prompt, rater files, cached model outputs on 2,482 Chia lines. I opened the guidelines, prompt, key.csv (160 rows with text and side) and consensus.csv (101 Y, 59 N, disjunction only) — [Mendeley 2zmj4nr9gb](https://doi.org/10.17632/2zmj4nr9gb.1)
- Flags only: no clauses, no grouping, no operators.

**Others**
- Facebook / Meta Clinical Trial Parser [opened]: 3.3K trials, 50K lines, 120K labelled slots (treatment, chronic_disease, lower_bound ...), Apache 2.0, no login. Entity spans only, no AND / OR / NOT. The parsed output files are system output, not gold — [data README](https://github.com/facebookresearch/Clinical-Trial-Parser/tree/main/data)
- Microsoft oncology set (Wong 2023) [paper]: expert gold of complete match logic in disjunctive normal form, only histology and biomarkers; the gold is from a collaborating health network, only code is linked; I found no public gold — [Wong et al.](https://arxiv.org/pdf/2308.02180)
- TrialGPT criterion annotations [opened, first rows]: 1,015 patient-criterion pairs with criterion_type inclusion / exclusion and eligibility label, not gated, licence named "public-domain". No logical structure, only the matching verdict — [Hugging Face](https://huggingface.co/datasets/ncbi/TrialGPT-Criterion-Annotations)
- n2c2 2018 track 1 [snippet]: 288 patients, 13 fixed criteria, data use agreement needed. Labels are met / not met per patient — [bigbio card](https://huggingface.co/datasets/bigbio/n2c2_2018_track1). Useless for parsing: only 13 sentences.
- EHRSQL [snippet]: about 24.4K question-SQL pairs, CC BY-SA 4.0; questions collected from 222 hospital staff; the databases need PhysioNet credentials — [EHRSQL](https://github.com/glee4810/EHRSQL), [paper](https://arxiv.org/abs/2301.07695v5). MIMICSQL questions are generated from templates, according to the EHRSQL paper [snippet] — [paper](https://arxiv.org/abs/2301.07695v5)
- EpiCohoKB (Bayer 2025) [paper via fetch]: 108 inclusion / exclusion criteria sets with OMOP SQL, but the criteria were *generated by an LLM* from 89 EMA protocols and then checked; criteria are combined by set intersection / difference — [arXiv 2502.21107](https://arxiv.org/html/2502.21107v2). Not natural text.
- CohortFlow (26 Oct 2026) [abstract]: 100 scenarios derived from trial criteria with 126 correction turns, scored by requirement micro-F1 — [arXiv 2610.36100](https://arxiv.org/pdf/2610.36100). I did not find out whether the scenarios are released.
- MIMIC-CTRL-2026 (Findings of EMNLP 2026) [snippet]: 800 patient-criterion pairs, patient matching on real records — [paper](https://aclanthology.org/2026.findings-emnlp.1297.pdf). Not logic annotation.

### Inferences
- Chia is the only realistic base. LCT is a good second source, mainly for Except and If-Then, which Chia lacks as types.

### Gaps
- EliIE, EBM-NLP, CT-EBM and PULSE not opened; a query to a guessed GitHub path for EliIE returned nothing. I make no statement on their content.
- The LLF files may be obtainable from the author; not asked.

## 2. How natural and noisy is the text?

### Takeaway
Real registry text: short, telegraphic, with typos, broken lines and unbalanced brackets. Median line 9 words. But it is written by protocol authors as one-criterion lines, not by a searcher as one mixed request, so multi-clause mixing within one string is rarer than in our requests.

### Cited Findings
- Chia line length: median 9 words, 90th percentile 25, maximum 325; 345 lines contain more than one sentence (mine) — [Chia with scope](https://ndownloader.figshare.com/files/21728850)
- Chia labels its own noise: Parsing_Error 608, Grammar_Error 82, Context_Error 143 entities (mine) — [Chia with scope](https://ndownloader.figshare.com/files/21728850)
- Verbatim noise: `Patients incapable to understanding and will;` · `severe heart, liver and kidney dysfunction ` · `Medications associated with female sexual dysfunction; Antidepressants opiates, beta blockers, Antiepileptics ( gabapentin, topiramate,phenytoin) benzodiazepines` · `AUDIT score of < 5 or > 26` — [Chia](https://ndownloader.figshare.com/files/21728850), second from [LCT](https://ndownloader.figshare.com/files/36053381)
- Many "or" words are no disjunction of conditions: of 4,361 lines with the word "or", 493 queryable ones carry no OR annotation; in a random 20 of the short ones most were value bounds (`Age 18 years or older`, `with or without`) and some were genuine misses (`3. Cardiogenic shock on presentation or during current hospitalization.`) (mine) — [Chia with scope](https://ndownloader.figshare.com/files/21728850)
- In lung cancer criteria, 46.2 % express a disjunction (exclusion 57.2 %, inclusion 36.0 %) — [Turaev et al.](https://www.researchsquare.com/article/rs-11090054/v1)

### Inferences
- The noise is comparable to our user text in style (commas, brackets, abbreviations, missing verbs). Missing: modality phrases ("with T1w and resting state"), dataset-level counts, mixed inclusion and exclusion in one sentence.

### Gaps
- No corpus of natural cohort-search *queries* with logic annotation was found; EHRSQL questions are natural but largely single-intent (I did not inspect its rows).

## 3. Verbatim examples with annotation

### Takeaway
All required phenomena occur. Chia's annotation shows the intended grouping in most cases but is inconsistent for exceptions and partly wrong for "and" in inclusion lists.

### Cited Findings
All from Chia, with-scope variant, file name in brackets, notation OR{members}, A -REL-> B, unless stated — [Chia with scope](https://ndownloader.figshare.com/files/21728850)

**Comma list, no conjunction word, meaning OR** (598 lines have OR without "or", "/", "either")
- [NCT03297125_exc] `Active implantable medical device (i.e. DBS, spinal cord stimulator, pacemaker, defibrillator, vagus nerve stimulator, programmable shunt).` → OR{DBS | spinal cord stimulator | pacemaker | defibrillator | vagus nerve stimulator | programmable shunt}; device -Subsumes-> scope[list]; device -Has_qualifier-> Active
- [NCT01642875_inc] `R0, R1 resection` → OR{R1 resection | R0 resection}

**Comma meaning AND / refinement**
- [NCT02150590_inc] `chronic obstructive pulmonary disease (COPD), GOLD grade 2-3` → COPD phrase -AND-> GOLD grade; COPD phrase -Subsumes-> COPD (the same relation also marks abbreviations)
- [NCT02630628_inc] `Biopsy-proven LN Class III/IV±V (ISN/RPS 2003), with biopsy performed within 12 weeks of randomization.` → LN -AND-> biopsy; biopsy -Has_temporal-> within 12 weeks

**"and" meaning OR** (311 lines have an OR group, the word "and", and no "or" or "/": 177 exclusion, 134 inclusion)
- [NCT03519568_exc] `the history or family history of anaphylaxis, convulsion, epilepsy, encephalopathy and psychosis` → OR{encephalopathy | psychosis | epilepsy | convulsion | anaphylaxis}; OR{history | family history}; list scope -Has_scope-> history scope. Correct in an exclusion.
- LCT, EXC: `-  severe heart, liver and kidney dysfunction ` → heart -Or-> liver -Or-> kidney, each -Modifies-> dysfunction — [LCT](https://ndownloader.figshare.com/files/36053381)
- **Suspect gold:** [NCT01959061_inc] `Adequate hematological, hepatic, and renal function` → OR{hepatic function | hematological function | renal function}, although the patient needs all three. [NCT03195153_inc] `therapy with aspirin and insulin;` → OR{aspirin | insulin}.

**Semicolon separation**
- [NCT02892968_exc] `Patients with allergies to narcotics or local anesthetic; or anticoagulant use (e.g. warfarin, dabigatran, rivaroxaban).` → OR{anticoagulant | allergies}; OR{warfarin | dabigatran | rivaroxaban}; allergies -Has_scope-> "narcotics or local anesthetic"; anticoagulant -Subsumes-> list scope
- [NCT03181984_exc] `Allergy to porphyrins and analogues; Photosensitivity; Porphyria; Allergic constitution;` → OR{Allergy | Photosensitivity | Porphyria | Allergic constitution}; OR{porphyrins | porphyrins analogues}
- [NCT02950558_exc] `Polytrauma; undergoing other surgeries or having other orthopedic injuries related to the precipitating cause of the ankle fracture` → only OR{other surgeries | other orthopedic injuries}; Polytrauma left unlinked (semicolon OR missing).

**Negation distributed over a list**
- [NCT00965900_inc] `No previous history of endoscopic, radiologic, or surgical therapy for varices or ascites` → OR{surgical | endoscopic | radiologic therapy}; OR{varices | ascites}; scope[whole therapy list] -Has_negation-> No. Clean: NOT over the OR.
- LCT, INC: `-  No coronary artery disease or chronic obstructive pulmonary disease. ` → Or between the two, but No -Negates-> coronary artery disease only; the reader must distribute it — [LCT](https://ndownloader.figshare.com/files/36053381)
- Negation *not* distributed: [NCT03339284_exc] `no co-operation or inadequate finnish language skills` → OR{inadequate finnish language skills | co-operation}; co-operation -Has_negation-> no
- In lines with both, 128 negation relations point at a scope span and 58 at a single OR member (mine).

**Hidden negation**
- [NCT03146390_inc] `Absence of untreated caries.` → caries -Has_negation-> Absence; caries -Has_qualifier-> untreated ("un-" not marked)
- [NCT02062489_exc] `The patients are pregnant or lactational, or they refuse to practice contraception during the whole trial.` → OR{lactational | pregnant | contraception}; contraception -Has_negation-> refuse to practice
- [NCT01217671_inc] `Negative for HBsAg and for antibodies to HCV, HIV-1.` → Has_value Negative on all three, no negation, and no AND between them.

**"and/or"** (OR wherever it was annotated in the 7 rows sampled)
- [NCT02671318_exc] `Hemoglobin < 10 g/l and/or leucocytes < 4000 cels/mm3 and/or platelets < 150.000 cels/mm3;` → OR{Hemoglobin | leucocytes | platelets}, each with its own Has_value
- [NCT01410890_inc] `The patient has a confirmed GAA enzyme deficiency from skin, blood, or muscle tissue and/or 2 confirmed GAA gene mutations.` → the and/or is not annotated; only OR{skin | blood | muscle tissue}

**Ambiguous attachment**
- [NCT02225548_exc] `Subject with a history of myocardial infarction, stroke or life-threatening arrhythmia within 6 months prior to screening` → OR{three}; scope[all three] -Has_temporal-> within 6 months; arrhythmia -Has_qualifier-> life-threatening (time attached high, qualifier low)
- Same shape, other choice: [NCT03519568_exc] `severe cardiovascular disease, liver and kidney disease, and complications of diabetes` → "severe" attached to cardiovascular disease only; [NCT03047538_exc] `severe hypotension, shock, including cardiogenic shock` → "severe" attached to the whole list.

**Exception inside an exclusion** (226 exclusion lines with a cue word)
- [NCT02015923_exc] `Other neoplastic disease in the 5 previous years, except squamous or basal cell skin carcinoma or cervical "in situ" carcinoma` → OR{three carcinomas}; scope -Has_negation-> except; disease -Has_scope-> scope
- [NCT03017053_exc] `The patient has received prior surgery for primary tumor or lymph node ( except for biopsy )` → surgery -Subsumes-> "except for biopsy"; biopsy -Has_negation-> except for
- [NCT01701219_exc] `5. Osteomyelitis or prosthetic joint infection except new onset nonhardware-associated vertebral osteomyelitis.` → exception negated but linked to nothing. Three ways for one construction; a converter cannot treat them uniformly.
- LCT, EXC: `-  taking vitamin or mineral supplements (unless they agree to discontinue supplementation 2 weeks or more before the start of the study) ` → vitamin -Or-> mineral supplements; unless -Except-> agree to — [LCT](https://ndownloader.figshare.com/files/36053381)

### Inferences
- The gold gives *local* groupings. Clauses on one line that are not linked have no stated operator: 1,283 of 9,619 queryable lines consist of two or more unconnected pieces (mine; pieces counted after joining all relations, OR groups and scope spans). The default (AND in inclusion, OR in exclusion) must be supplied by us.

### Gaps
- I read about 100 rows, not a formal audit; the rate of wrong Chia groupings is unknown.

## 4. LLM accuracy and error types

### Takeaway
Detecting that a disjunction exists is nearly solved (F1 about 0.95 on clean gold). Recovering the full logic exactly is not: GPT-4 (2023) reached F1 0.30 to 0.48, and nesting depth against Chia scope was F1 0.47 for Claude Haiku 4.5 (2026). The Chia gold itself caps measured precision near 0.75.

### Cited Findings
- Disjunction yes / no on 2,482 held-out Chia lines: Claude Haiku 4.5 P 0.747 R 0.931 F1 0.829; Claude Sonnet 4.5 P 0.741 R 0.919 F1 0.821; best rules F1 0.707 — [Turaev et al.](https://www.researchsquare.com/article/rs-11090054/v1)
- Of 246 apparent false positives against Chia, the authors count 217 (88 %) that contain "or" or "/" as genuine disjunctions Chia did not mark; on their 160-line gold precision is 0.970, corpus-weighted recall 0.926 — [Turaev et al.](https://www.researchsquare.com/article/rs-11090054/v1)
- Nesting depth against Chia scope: F1 0.47, under-detected; negation had the lowest human agreement because raters differed on exclusion phrases without a cue word — [Turaev et al.](https://www.researchsquare.com/article/rs-11090054/v1)
- Complete match logic as exact conjunctions of a disjunctive normal form: GPT-4 three-shot F1 48.0 (histology), 38.4 (biomarker), 29.6 (both); zero-shot 24.0 both; Criteria2Query 12.4 both. Entity extraction alone: 64.8 and 72.5 — [Wong et al.](https://arxiv.org/pdf/2308.02180). So the drop from entities to logic is large, though the metric counts a whole conjunction wrong for one wrong attribute.
- LCT baselines (2022 encoder models, gold entities given): Or 89.0 to 90.2 F1, Negates 81.0 to 81.8; overall relations 85.2 — [LCT paper](https://arxiv.org/pdf/2207.13757)
- LLF: T5-base, 93.5 BLEU with named entities substituted, 78.7 from raw text; BLEU, not exact match — [LeafAI paper](https://arxiv.org/pdf/2304.06203)
- Criteria2Query 3.0 (GPT-4) [snippet]: 29 SQL errors in seven categories, logic errors most common (10, 34.48 %) — [PubMed 38697494](https://pubmed.ncbi.nlm.nih.gov/38697494/). Concept extraction F1 0.891 as cited by [Turaev et al.](https://www.researchsquare.com/article/rs-11090054/v1)
- EpiCohoKB: patient-level F1 0.75 (abstract) or 72.8 % (table); errors: look-back windows including the index date, exclusions applied "at any time", wrong table, filter before first-event aggregation — [arXiv 2502.21107](https://arxiv.org/html/2502.21107v2)
- JMIR 2025 (8 models, 19 trials, 760 attempts): 32.7 % hallucination, but this means invalid concept ids and placeholders, not logic — [JMIR Med Inform e71252](https://medinform.jmir.org/2025/1/e71252)

### Inferences
- A yes / no "contains OR" score would saturate for our planner. Score operator, members and polarity per clause, and nesting separately.
- Do not score a strong model against raw Chia; errors of the gold would dominate.

### Gaps
- No 2024-2026 paper found with exact-match logical forms for current frontier models on Chia or LLF.
- Full text of Criteria2Query 3.0 not accessible to me.

## 5. Effort to build 100-200 gold items, and the subset clear without clinical knowledge

### Takeaway
Feasible: Chia gives a filtered pool of 3,433 short, fully connected lines with logic, 321 short lines touch neurology, psychiatry or MRI. Use the annotation as a draft and correct each by hand.

### Cited Findings
- Queryable lines (no "cannot judge" label): 9,619. Of these with at most 20 words, all pieces connected, and at least one OR / AND / negation: 3,433 (mine) — [Chia with scope](https://ndownloader.figshare.com/files/21728850)
- Keyword match on neurology / psychiatry / MRI terms: 676 queryable lines; 321 short with logic (271 exclusion, 50 inclusion; 261 with OR, 30 with negation; 300 fully connected) (mine) — [Chia with scope](https://ndownloader.figshare.com/files/21728850). Example: [NCT02419378_exc] `Major psychiatric disorder that is not adequately controlled by treatment` → disorder -Has_qualifier-> adequately controlled; adequately controlled -Has_negation-> not
- The simple construct is easy for people: three raters were unanimous on 155 of 160 lines for disjunction — [Turaev et al.](https://www.researchsquare.com/article/rs-11090054/v1). Full relation agreement is much lower (60.9 % exact) — [LCT paper](https://arxiv.org/pdf/2207.13757)

### Inferences
- My estimate, not measured: 2 to 4 minutes per line with a generated draft `{clause, operator group, polarity, attached value/time}`; 150 lines = 5 to 10 hours for one person, plus half that for a second labeller on a 50-line overlap and reconciliation. Script to turn .ann into drafts: about half a day (character offsets, discontinuous spans, OR groups on `*` lines).
- Logic clear without clinical knowledge: coordinated condition lists with "or" / "and/or"; "no / without / absence of" over a list; "except / other than"; value bounds; time windows attached to one condition. Not clear: which list members are examples, synonyms or abbreviations (Chia's Subsumes mixes these; LCT separates Example-Of, Equivalent-To, Abbrev-Of); adequate-function lists; qualifier attachment ("severe A, B").
- Suggested strata for 150: 40 OR list, 25 comma or "and" list meaning OR / AND, 25 negation over list, 20 exception (add from LCT), 15 "and/or" or semicolon, 25 attachment of time / value. Accept "ambiguous" as a legal label with a set of permitted readings.
- For our request shape, join 2-4 lines of one trial (inclusion and exclusion) into one string with "; no ..." and mark the items as composed. This keeps real wording but the joins are synthetic.
- Domain shift: no imaging modalities, no dataset counts; it tests clause separation, not our field mapping. Best as a stress set next to real searches, not as the main benchmark.

### Gaps
- Keyword list for the neurological subset is mine and rough (for example `sacroiliac joints on MRI` matches).

## 6. Header versus sentence polarity

### Takeaway
Yes, both corpora are useful for this: polarity is recoverable for nearly every line and is almost never in the sentence itself. They also contain genuine double polarity (negation inside an exclusion).

### Cited Findings
- Chia: polarity is the file name (`_inc` / `_exc`). 7,829 exclusion lines, only 427 with a negation annotation; so about 95 % of exclusion lines carry their "not" only through the header. 427 exclusion lines and 308 inclusion lines contain negation (mine) — [Chia with scope](https://ndownloader.figshare.com/files/21728850). The paper: in exclusion files an entity that is true makes the patient ineligible — [Chia paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7452886/)
- LCT: the header line ("Inclusion Criteria:", "Exclusion Criteria:") is kept in the text; with a simple header match, 496 negation lines fall under exclusion, 337 under inclusion, 12 unassigned (mine) — [LCT](https://ndownloader.figshare.com/files/36053381)
- Header and list can sit on one line: [NCT03862404] `Exclusion Criteria:` then `-  ASA >3, morbid obesity BMI>40, Previous cardiac or ipsilateral thoracic surgery, Renal or hepatic failure, anemia, ...` — [LCT](https://ndownloader.figshare.com/files/36053381)
- Double polarity: `no co-operation or inadequate finnish language skills` [NCT03339284_exc]; acceptance inside exclusion: [NCT00994786_exc] `Patients receiving psychotropics of any kind, including betablockers and other anticonvulsants. Sleep medication such as oral chloral-hydrate or zopiclone are acceptable.` → Sleep medication -Has_negation-> acceptable — [Chia with scope](https://ndownloader.figshare.com/files/21728850)
- The 2026 guidelines tell raters "being an **exclusion** criterion does not by itself make it negated; label the wording of the sentence, not its inclusion/exclusion role", and the raters still disagreed most on negation (kappa 0.73) — [guidelines](https://doi.org/10.17632/2zmj4nr9gb.1), [Turaev et al.](https://www.researchsquare.com/article/rs-11090054/v1)
- Wong et al. state an implicit AND over inclusion components and an implicit NOT over exclusion components — [Wong et al.](https://arxiv.org/pdf/2308.02180)

### Inferences
- Paired test at no labelling cost: the same line once under "Inclusion:" and once under "Exclusion:", expected polarity flips; LLF stored INC / EXC for the same reason. Keep local negation and header polarity as two gold fields.
- Under an exclusion header a flat list means NOT (A OR B), equivalent to NOT A AND NOT B; score either form as correct.

### Gaps
- I found no paper that measures the rate at which LLMs lose header polarity.
