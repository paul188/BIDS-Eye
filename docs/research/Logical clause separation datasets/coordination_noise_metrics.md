# Coordination, noise and metrics: testing recovered logical structure

Access key used in these notes:
- **[opened]** = I downloaded the data file itself and read rows.
- **[paper]** = I read the paper or its full text, not the data.
- **[repo]** = I read the repository README, licence or file list, not the data.
- **[snippet]** = known only from a search result summary; verify before relying on it.

All counts marked "my count" were computed on the downloaded files on 2026-11-25. Local copies are in `/tmp/claude-1002/<project>/d6038c4e-e130-4e67-a6d1-eea1ea37add6/scratchpad/coordination/` (may be cleared).

## 1. Coordination data and the and/or ambiguity

### Takeaway
The best verbatim source is **RECEEM** (2,658 short medical noun phrases with and / or / and-or / slash / comma, each with its gold expansion). It tests *where the conjuncts end and what the shared head is*, not AND versus OR. For "and that means OR" there is no dedicated public set; the closest are 1995 NLIDB theory examples and about five usable rows in NL2SQL-BUGs. Real attachment ambiguity is in AMBROSIA (password on its page) and LAmP (templated toy sentences).

### Cited Findings

**RECEEM coordination ellipsis benchmark [opened]**
- 2,658 elliptical expressions from three corpora; F1 of the authors' method 0.862 (literature), 0.721 (clinical narratives), 0.870 (trial eligibility criteria). — [RECEEM abstract, PMC7647336](https://pmc.ncbi.nlm.nih.gov/articles/PMC7647336), read through the Europe PMC API
- Files are tab separated: expression, then expansions joined by `|`. My count: eligibility_criteria 979 rows (706 contain " or ", 159 " and ", 19 "and/or", 107 a slash, 248 a comma); biomedical_literature 1,553 (173 or, 1,344 and, 14 and/or, 83 slash, 197 comma); clinical_narratives 126. — [RECEEM repository](https://github.com/chiyuan1126/RECEEM)
- **No licence file** in the repository (GitHub API reports none). Do not redistribute; use locally or ask. — [RECEEM repository](https://github.com/chiyuan1126/RECEEM)
- Verbatim rows (left expression, right gold), from [RECEEM benchmark_data](https://github.com/chiyuan1126/RECEEM/tree/master/benchmark_data):
  - `Type I or II diabetes` -> `Type i diabetes|Type ii diabetes`
  - `CT / MRI scans` -> `ct scans|mri scans`
  - `unipolar or bipolar depression` -> `unipolar depression|bipolar depression`
  - `sign of dementia / cognitive impairment` -> `sign of dementia|sign of cognitive impairment`
  - `runny / blocked / itchy nose` -> `runny nose|blocked nose|itchy nose`
  - `motor and cognitive development` -> `motor development|cognitive development`
  - `ascending, arch and/or proximal descending aorta surgery` -> `ascending aorta surgery|arch aorta surgery|proximal descending aorta surgery`
  - `normal organ and marrow function` -> `normal organ function|normal marrow function`
  - `decreased attenuation in the periventricular and subcortical white matter` -> two expansions
  - `Ability to ambulate with or without assistive devices` -> `...with assistive devices|...without assistive devices` (a useful "this is not a filter" case)
  - `verbal or pictorial pain assessment tools and techniques` -> four expansions (2 x 2 product)
- The gold contains errors, so it needs a review pass: `degeneration and premature cell death of oligodendrocytes` -> `degeneration cell death of oligodendrocytes|...`; `old lad and new st depressions in v1-v4` -> `old lad in v1-v4|...` (observed in the same files).

**German ECCNP set (GGPONC 2.0) [paper]**
- More than 4,000 annotated elliptical coordinated compound noun phrases in German oncology guidelines with gold resolutions. A fine-tuned generator reached 90.5% exact match; zero-shot LLM prompting 21.6%, partly because the LLM over-edits or drops redundant words. The authors call the LLM result preliminary. Inter-annotator agreement reported for GGPONC 2.0: gamma = .94, yet the authors still found inconsistencies and re-annotated. Data/code at `github.com/hpi-dhc/ggponc_...` (licence not checked; access goes through GGPONC instructions). — [Kammer et al., BioNLP 2023](https://aclanthology.org/2023.bionlp-1.26)

**Penn Treebank coordination extension [repo, paper]**
- Released as a *binary diff* that needs the Penn Treebank plus the NP bracketing extension, so it is not usable without a PTB licence. No licence file. — [Jess1ca/CoordinationExtPTB](https://github.com/Jess1ca/CoordinationExtPTB)
- Annotator agreement on conjunct spans was 88% for flat NPs; the disagreements were cases where a modifier may or may not be shared: "luxury" in "The luxury airline and casino company", "scientific" in "scientific institutions or researchers", "Japanese" in "some Japanese government officials and businessmen". — [Ficler & Goldberg 2016](https://arxiv.org/abs/1606.02529)
- Earlier NP bracketing had resolved only 48% of flat NP coordinations with more than two nouns; 1,744 flat NPs still had ambiguous conjunct boundaries. — [Ficler & Goldberg 2016](https://arxiv.org/abs/1606.02529)
- CoRec (2023) does coordination recognition in two steps (find the coordinator, then conjunct boundaries) without a parser; no LLM baseline seen. — [CoRec](https://arxiv.org/abs/2311.18712) [snippet]

**ConjNLI [opened]**
- MIT licence. Dev file: 623 pairs (my count: 281 neutral, 204 entailment, 138 contradiction). Wikipedia-style sentences in which one conjunct is added, removed or changed. Rows: `...mother tongue or home language is neither French nor English.` / `...is not French.` -> entailment; `It may or may not have a center divider...` -> entailment; `A variant type is prepared with concentrated liquid coffee.` / `...concentrated liquid coffee or instant coffee powder.` -> entailment. — [swarnaHub/ConjNLI](https://github.com/swarnaHub/ConjNLI)

**LAmP / AmP (ICLR 2024) [repo, paper]**
- Conjunction ambiguity "the man drank and ate or swam" with *both* readings in first-order logic or Lisp. 200 test items per ambiguity type; most models never output both readings. Conjunction was left out of the human study "due to difficulties in verbalizing their interpretations fluently". — [Stengel-Eskin et al.](https://arxiv.org/abs/2306.00824)
- Data are compressed on purpose; the licence's third clause forbids re-uploading in machine-readable form. Sentences are templated and far from search requests. — [esteng/ambiguous_parsing](https://github.com/esteng/ambiguous_parsing)
- Error notes in the appendix, 10 sampled conjunction outputs: "8/10 examples had the wrong connectives, i.e. OR, OR, AND instead of OR, AND, AND. 2/10 had bad scoping, where the correct predicates and connectives were produced but were grouped incorrectly." — [Stengel-Eskin et al.](https://arxiv.org/abs/2306.00824)

**AMBROSIA (NeurIPS 2024 D&B), checked closely [repo, paper; data archive NOT opened]**
- Sizes: scope 501 ambiguous questions / 1,002 interpretations; attachment 362 / 724; vagueness 414 / 1,239; 846 generated databases, 16 domains, 4,242 SQL queries. — [AMBROSIA paper](https://arxiv.org/html/2406.19073)
- Attachment is *exactly* the "A and B with property P" problem: "Show the writers and editors on work for hire." High reading = both groups have P; low reading = only the editors. Appendix forms: "Show all youth hostels and also show the hotels, but only those with 50-priced rooms. Show them in one table." and "Provide all sound designs and music scores created by Thomas Newman. Show them in one table." Gold = a UNION-style query per reading, so "and" between entity types is an **OR** of rows in all of them. — [AMBROSIA paper](https://arxiv.org/html/2406.19073)
- The annotators' interface data in the public repository show the construction (two subclasses plus one shared property): `Subclass 1: Currency Exchange Service; Subclass 2: ATM Machine; Common Property: Floor = Ground`. [opened] — [saparina/ambrosia, attachment data.json](https://github.com/saparina/ambrosia/tree/main/annotation/ambrosia_data_collection/data_files/attachment_1tab_ref_databases)
- Scope = "What activities does each gym offer?" (shared by all gyms versus per gym). This is quantifier scope, not and/or. Little use for a catalogue search. — [AMBROSIA paper](https://arxiv.org/html/2406.19073)
- Bias found: Llama3-70B chose high attachment in more than 97% of cases and the distributive reading in about 80%; recall on ambiguous questions was 12.7% for attachment, AllFound (all readings returned) was 1.9% at best and 0.4% for GPT-4o. — [AMBROSIA paper](https://arxiv.org/html/2406.19073), [project page table](https://ambrosia-benchmark.github.io)
- No inter-annotator agreement is reported; the authors reviewed every submission manually. Questions were written from templates (mean edit distance 9.2 scope, 12.3 attachment). Full, grammatical English questions, no noise. — [AMBROSIA paper](https://arxiv.org/html/2406.19073)
- Licence CC BY 4.0. Download sits behind a password that the authors print publicly on the project page, and they ask not to upload the data to GitHub or the Hugging Face Hub (contamination). I did not use the password. Practical consequence: never commit AMBROSIA rows to a public repository. — [project page](https://ambrosia-benchmark.github.io), [README](https://github.com/saparina/ambrosia)

**"and" read as union in database interfaces**
- Classic statement: "The word 'and' is often used to denote disjunction rather than conjunction." "List all applicants who live in California and Arizona." must be OR because a person cannot normally live in two states; Eufid detects such conceptually impossible conjunctions and turns them into OR. "Which minority and female applicants know Fortran?" is truly ambiguous. — [Androutsopoulos, Ritchie & Thanisch 1995, section 4.3](https://arxiv.org/abs/cmp-lg/9503016) [paper]
- **NL2SQL-BUGs [opened]**: correct-labelled rows where the question says only "and" and the gold SQL is OR/IN. My search found 8, of which about 5 are genuine: "What is the website for the schools under the administrations of Mike Larson and Dante Alvarez?"; "What is the molecule of atom id "TR000_2" and atom id 2 "TR000_4"?"; "How many users from New York have a teacher and supporter badge?" (gold `IN`, which is itself arguable: could mean both badges); "What department offers the major that Pierce and Guidi took?"; "...events on September and October". — [HKUSTDial/NL2SQL-Bugs-Benchmark](https://github.com/HKUSTDial/NL2SQL-Bugs-Benchmark) (no licence file found)
- **Dr.Spider [opened]** holds the opposite trap, "and" = INTERSECT over different rows: "Show countries where a singer above age 40 and a singer below 30 are from." with gold `... age > 40 INTERSECT ... age < 30`. — [awslabs/diagnostic-robustness-text-to-sql](https://github.com/awslabs/diagnostic-robustness-text-to-sql), Apache-2.0
- AmbiQT (3,000+ examples, two plausible SQLs each) covers column/table/join ambiguity, not conjunction scope. — [AmbiQT](https://arxiv.org/abs/2310.13659) [snippet]

### Inferences
- Three different questions hide in one "and", and each needs its own test category:
  1. *Inside a term or ellipsis* ("T1 and T2 weighted", "obsessive and compulsive"): how many conjuncts, what is shared. RECEEM rows serve as patterns.
  2. *Exclusive-valued field* ("California and Arizona", "children and adults", "patients and controls"): AND over one participant is impossible, so OR, or "dataset contains both".
  3. *Dataset-level both* ("fMRI and EEG"): one dataset must have both, the INTERSECT case.
  For a dataset catalogue, 2 and 3 differ from the NLIDB literature because the row is a dataset, which *can* hold both "patients and controls". The Eufid rule (impossible conjunction -> OR) does not transfer without a per-field decision on whether one dataset can hold both values.
- Ficler & Goldberg's 88% span agreement suggests a human ceiling below 100% for shared modifiers ("resting state fMRI and EEG"). Such items need *a set of allowed readings* as gold, as AMBROSIA and LAmP do, not one answer.
- RECEEM eligibility rows are stylistically closest to short search requests. Because the licence is absent, the safe use is to copy *patterns* and refill with neuroimaging words.

### Gaps
- GENIA coordination annotation: not opened; licence and format not checked. I found no LLM-era evaluation on GENIA or PTB conjunct boundaries.
- RECEEM's annotation process and inter-annotator agreement: full text was blocked by a browser check; only the abstract was readable.
- Found no public dataset with comma, semicolon, plus or line breaks as *logical* separators and gold structure.

## 2. Clause segmentation and text splitting

### Takeaway
Mostly the wrong target. These sets split *sentences into sentences or propositions*; they carry no AND/OR/NOT label and are formal prose. They can lend ideas (span-level scoring, minimality rules), not test items.

### Cited Findings
- **CoNLL-2001 clause identification**: shared-task page at clips.uantwerpen.be/conll2001/clauses/ now returns 404 (checked 2026-11-25). — [URL tried](https://www.clips.uantwerpen.be/conll2001/clauses/)
- **BiSECT** split-and-rephrase: 938K English pairs plus FR/ES/DE. Licence unclear: the GEM card says "other", its JSON says "public domain". — [NSF copy of paper](https://par.nsf.gov/servlets/purl/10342963), [GEM card](https://huggingface.co/datasets/GEM/BiSECT/blob/refs%2Fpr%2F1/README.md), [GEM JSON](https://huggingface.co/datasets/GEM/BiSECT/blob/refs%2Fpr%2F1/BiSECT.json) [snippet]
- **PropSegmEnt**: 35K+ expert-annotated propositions as token subsets, CC BY 4.0; the news part is URLs to re-crawl (about 96% reproducible). — [HF card](https://huggingface.co/datasets/sihaochen/propsegment/blob/main/README.md), [paper](https://arxiv.org/abs/2212.10750) [snippet; rows API returned "Not found"]
- **OpenIE6** (coordination analysis plus extraction) is GPL-3.0 code; the coordination model is trained on PTB-style data. — [dair-iitd/openie6](https://github.com/dair-iitd/openie6) [repo]

### Inferences
- PropSegmEnt's idea (a proposition = a *subset of tokens*, possibly overlapping and discontinuous) fits requests with a shared head: "T1 and T2 weighted" gives {T1, weighted} and {T2, weighted}. It is a better gold format than contiguous spans.
- WebSplit, Split-and-Rephrase and atomic-claim decomposition treat every piece as *conjunctive*; an OR list would be mis-represented. Not useful for operator testing.

### Gaps
- WebSplit and claim-decomposition sets not opened; judged by task definition only.

## 3. Noise: datasets and perturbation methods, and which keep clause gold

### Takeaway
No public set combines noise with clause-level logical gold. Build it: take items with known clause gold and apply *meaning-preserving* edits. Two sources give the recipe and realistic material: Dr.Spider's paired pre/post design (gold SQL unchanged, human-reviewed) and Microsoft's **Tip-of-the-Tongue** forum set (8,057 real forum sentences labelled for social talk, search history, context, hedging). Evidence warns that gains on LLM-simulated noise may not carry over to human queries.

### Cited Findings

**Paired, gold-preserving**
- **Dr.Spider [opened, partly]**: 17 perturbation sets (3 database, 9 question, 5 SQL), each with parallel pre/post files; Apache-2.0; data.tar.gz is in Git LFS (above my 95 MB cap; several sets extracted). Question sets keep the gold SQL; paraphrases are PLM-generated, NLI-filtered, then expert-reviewed. SQL sets change question *and* SQL together (directional). — [repository](https://github.com/awslabs/diagnostic-robustness-text-to-sql), [paper](https://arxiv.org/abs/2301.08881)
  - The multitype set has 1,351 items; best listed model 74.4 -> 57.1; value-synonym (506 items) is hardest, 72.5 -> 53.0. — [Dr.Spider](https://arxiv.org/abs/2301.08881)
  - My count: 36 of 953 keyword-synonym and 107 of 1,351 multitype items have OR / UNION / INTERSECT / EXCEPT gold. Example where the paraphrase *drops the marker*: pre "What are the names and locations of the stadiums that had concerts that occurred in both 2014 and 2015?" -> post "What stadium had concerts that took place in 2014 and 2015? And where are they?", same INTERSECT gold. That post version is arguably ambiguous, i.e. "meaning-preserving" filters let ambiguity through. Also "more than 3 car makers **or** produce fiat model" -> "four or more carmakers **or** make fiat models" (UNION kept).
  - No typo, filler, politeness or background-story category, and none for AND/OR swaps. — [Dr.Spider README and paper](https://github.com/awslabs/diagnostic-robustness-text-to-sql)
- **R-NL2SQL (Oracle, 2026) [paper]**: 200 Spider dev items with nine transforms: translation to Chinese, back-translation, inflection, past, future, ButterFinger (keyboard typos), random case, character swap (p=0.05), whitespace insert/delete. Largest drops: typos, back-translation, Chinese. 130-200 items per condition, five runs averaged at temperature 0 because outputs still varied. No data link found; no check that meaning survives. — [arXiv 2603.17017](https://arxiv.org/html/2603.17017v1)
- **DL-Typo [opened]**: 60 real typo queries with human corrections, e.g. `drug teting in animals` / `drug testing in animals`; `mobile omes for sale` / `mobile homes for sale`. Apache-2.0. Short single-topic queries, no clauses. Good only as a source of *real* typo shapes. — [ielab/CharacterBERT-DR](https://github.com/ielab/CharacterBERT-DR/tree/main/data/dl-typo)
- **Disfl-QA [opened]**: CC BY 4.0; dev has 1,000 pairs. `What makes the Bank of America Tower or wait the Wells Fargo Center stand out?` -> `What makes the Wells Fargo Center stand out?`; `Extended authorization limitations, no sorry networking benefits helped those...`. Excellent voice-style trap because "or wait" and "no sorry" look like OR and NOT but mean *replace*. — [google-research-datasets/Disfl-QA](https://github.com/google-research-datasets/Disfl-QA)
- **GSM-IC [opened]**: original question, new question with one irrelevant sentence, unchanged answer, plus labels for the distractor (in_topic / out_topic, role overlap, number range). `The shoe size of Edmund's mother is 2.` No licence file. — [GSM-IC](https://github.com/google-research-datasets/GSM-IC)
  - Finding: of problems the baseline solves, "no more than 18%" are solved consistently across *all* irrelevant-information variants. — [Shi et al. 2023](https://arxiv.org/abs/2302.00093)
  - Later: GSM-DC (accuracy falls as distractor intensity rises). — [arXiv 2505.18761](https://arxiv.org/abs/2505.18761) [snippet]
- **Speech**: SpeechQL (speech over WikiSQL and Spider); a 33% word error rate cost more than 36% accuracy downstream. — [Speech-to-SQL](https://arxiv.org/abs/2201.01209) [snippet]. MASpider: 9,693 spoken utterances. — [Findings ACL 2024](https://aclanthology.org/2024.findings-acl.251.pdf) [snippet]

**Real noisy requests without clause logic gold**
- **Tip-of-the-Tongue movie set (Microsoft) [opened]**: 1,000 forum requests; my count 8,057 sentences; CC BY-SA 4.0. Sentence labels: 864 social, 118 previous search, 2,841 hedged ("hedgingConfident"), 242 relative comparison, 168 opinion, 37 emotion; 1,490 sentences carry no movie content at all, 234 of those are viewing context only. 1,111 sentences contain " or " and 561 a negation word. — [repository](https://github.com/microsoft/Tip-of-the-Tongue-Known-Item-Retrieval-Dataset-for-Movie-Identification)
  - Social: "If anyone has an idea it would be appreciated." / "Help please!" Previous search: "I have spent hours on you tube fast forwarding old movies but I have not seen it yet." / "I tried to find it using google, searched a number of databases with sci-fi movies from 1960s-1990s with no success." Context: "Rented it on VHS to watch with my little brothers at the time." Noisy content: "i remember watchig this movie back in the 90s in english this boy and a man was running from something."
  - Same data feed TREC ToT 2023 (150 training queries with sentence annotations); teams used the labels, e.g. dropping "social" sentences. — [TREC ToT 2023 overview](https://bhaskar-mitra.github.io/files/Overview_tot_2023.pdf) [snippet]
- **Simulated versus human noise**: hedge removal gave +25.4% NDCG on LLM-simulated verbose queries and +2.7% (not significant) on human queries; the authors warn that tuning on LLM-simulated queries over-fits to synthetic patterns. — [U. Amsterdam, TREC 2025 ToT](https://trec.nist.gov/pubs/trec34/papers/UAmsterdam.tot.pdf) [abstract read]
- **UQV100 [opened]**: CC BY 4.0 (figshare). 10,835 crowd-written queries for 100 backstories, so many phrasings of one need; my count: 1,039 differ after spelling correction, 616 contain "and", 53 "or", **0 upper-case OR**, 178 a comma, 132 quotes, 13 a slash, 5 a plus, 1 a semicolon (that one a typo), 11 a negation word, 541 a question mark. Examples: `iphone app + golf GPS`, `jehovah's witness + medicine`, `Hurricane Irene + Manville, New Jersey`, `drugs/mental illness`, `How/where to get Maryland fishing license?`, `Spark Notes and/or Cliff Notes for "Doctor Zhivago"`, `Are there any treatments avialable for balding not including transplant?`. — [figshare 3180694](https://figshare.com/articles/_/3180694)
- **NeuroStars forum [opened via public search API]**: user posts are CC BY-NC-SA 3.0. — [NeuroStars ToS](https://neurostars.org/tos). Real dataset requests (names removed):
  - "I'm looking for resting-state fMRI data (from healthy controls), which is also comprising information about alcohol consumption, or alcohol dependence questionnaires (AUDIT, ADS, etc…). [...] I checked the openneuro.org website, as well as the fcon_1000 projects, but no success…" — [topic 3703](https://neurostars.org/t/3703)
  - "Could anyone recommend some publicly available databases that would have both task fMRI langauge and DTI data? I'm currently using HCP data, but it would be great to see what else is available." — [topic 22405](https://neurostars.org/t/22405)
  - "I am a master's student in Biomedical Engineering working on a thesis exploring the use of fNIRS in Alzheimer's research, specifically focusing on wavelet analysis. I am looking for publicly available datasets or guidance on accessing fNIRS data related to Alzheimer's disease." — [topic 31591](https://neurostars.org/t/31591)
  - "looking for some available dataset on low-field MRI (<1T is already lowfield for me) paired to something at least 3T" — [topic 28588](https://neurostars.org/t/28588)
  - "I search for specific filters (for example male 40yo) [...] check for different fieldmaps" — [topic 18386](https://neurostars.org/t/18386)
  - Yield is low: five searches gave only these usable dataset requests among about 60 hits; most posts are software help.
- BIRD noise study: questions and gold SQL in BIRD contain much natural noise and wrong gold. — [Wretblad et al.](https://arxiv.org/abs/2402.12243) [snippet]. SQLDriller reports more than 30% incorrect pairs in Spider and BIRD. — [SQLDriller](https://ipads.sjtu.edu.cn/zh/publications/SQLDriller.pdf) [snippet]

### Inferences
- Which hold clause gold after noise: Dr.Spider question sets (SQL gold, so clause gold can be parsed out), Disfl-QA (the fluent question is gold), GSM-IC (answer gold), DL-Typo (corrected query is gold). ToT, UQV100 and NeuroStars have no clause gold; ToT has *sentence relevance* gold (content vs filler).
- NeuroStars topic 3703 shows what real noise does: filler names *places already searched* ("I checked openneuro... but no success"). A planner may turn it into a filter (`repository = OpenNeuro`) or a negation. ToT has 118 labelled sentences of that kind. Topic 31591 shows a background clause ("thesis ... wavelet analysis") that must not become a filter; 22405 shows a "currently using HCP" clause that is not a filter (or is a soft exclusion).
- UQV100 statistics suggest that in public crowd data punctuation operators are rare (comma 1.6%, plus 0.05%, semicolon effectively 0) and OR is 0.5%. So a test set with many semicolons/pluses is a *stress test*, and its score should be reported separately from a natural-frequency score. UQV100 is web search and 2016, so frequencies in a chat-style dataset search will differ.
- Suggested noise operators that keep gold by construction: (a) separator swap among `,` `;` newline ` + ` ` and ` between top-level clauses (slash only between alternatives); (b) prefix/suffix politeness; (c) a background sentence carrying a *trap* value (in-topic, like GSM-IC `in_topic`) versus neutral (out-topic); (d) previous-search sentence; (e) typos on non-identifier words (DL-Typo shapes) and, as a separate level, on terms; (f) self-correction ("EEG, no sorry, MEG"); (g) lower case, no punctuation (voice); (h) keyword style. Every generated item still needs human review because operators (a) and (g) can create real ambiguity, as the Dr.Spider stadium example shows.

### Gaps
- MS MARCO typo variants, NoiseBench, TREC query logs, CoSQL/AmbigQA-style conversational sets: not opened. No source found that measures politeness filler in search planners.
- The Dr.Spider archive exceeds 100 MB, so only part of it was read.

## 4. Metamorphic testing

### Takeaway
Well established as a method (search engines 2012-2016, CheckList 2020, MT-Teql 2021, SQLHD 2025), but **no published text-to-SQL relation set covers AND/OR swap, separators, De Morgan or added negation**. That is the open spot, and it needs no gold result sets.

### Cited Findings
- **Search engines**: Zhou, Xiang & Chen use metamorphic relations because search engines lack an objective oracle; large study of Google, Bing, Chinese Bing, Baidu. — [TSE 42(3) 2016](https://research.nottingham.edu.cn/en/publications/metamorphic-testing-for-software-quality-assessment-a-study-of-se/) [snippet]. Earlier: [STVR 2012](https://i.cs.hku.hk/~tse/Papers/2010s/zqsearchSTVR.html) [snippet]. A thesis scaled it to more than 50 million queries over 9 months with seven metrics. — [Xiang thesis](https://ro.uow.edu.au/theses/4310) [snippet]
- **CheckList**: three test types, MFT (minimum functionality), INV (invariance under label-preserving edits), DIR (directional expectation after an edit). — [Ribeiro et al. 2020](https://arxiv.org/abs/2005.04118) [paper]
- **MT-Teql [repo, paper]**: MIT; semantics-preserving transforms of utterance and schema; some models could not process about 3% of the synthetic cases, and those were left out; augmentation removed over 40% of inconsistency errors. — [paper](https://arxiv.org/abs/2012.11163), [code](https://github.com/MTTeql/MT-Teql)
  - The repository contains a `conjunction_order_transformation.py`: it swaps the two phrases around "and" or "," *only when both neighbours link to columns*, so it reorders the SELECT list ("name and age"), not WHERE clauses. [opened] — [file](https://github.com/MTTeql/MT-Teql/blob/main/transformations/conjunction_order_transformation.py)
  - Prefix insertion/removal/substitution ("what is", "tell me") covers politeness-like filler. — [MT-Teql paper](https://arxiv.org/abs/2012.11163)
- **SQLHD (2025) [paper]**: 17 relations for hallucination detection: 8 for schema linking (synonym/antonym comparative, entity synonym / non-synonym, **remove conditional**, simplification = drop irrelevant part, complication = add irrelevant part, schema replacement) and 9 for logic (prefix insert/remove/substitute, extrema synonym/antonym, comparison range unchanged / expanded / reduced, database replacement). F1 69.36-82.76%, recall above 89%, precision down to 54%. No AND/OR or negation relation; no code or data link. — [arXiv 2512.22250](https://arxiv.org/html/2512.22250v1)
- **SQLStructEval (2026) [paper]**: canonicalises SQL (sqlglot parse, alias renaming, AND terms flattened and sorted), then measures structure agreement over 10 samples at temperature 1.0 and under paraphrase. Under paraphrase GPT-5-mini's majority structure changed for 90% of 200 questions (agreement 0.328), Gemini-3-Pro 19.5% (0.894). — [arXiv 2604.06736](https://arxiv.org/html/2604.06736)
- Semantic-set relations for modifiers (adjective-noun inclusion) checked metamorphically. — [arXiv 2212.04310](https://arxiv.org/html/2212.04310v3) [snippet]. RAG mutation testing. — [arXiv 2607.26843](https://arxiv.org/pdf/2607.26843) [snippet]. Code search engines. — [IEEE 9405312](https://ieeexplore.ieee.org/document/9405312) [snippet]

### Inferences
Proposed relation list (mine; the papers above supply only the frame). Let R(q) = result id set, P(q) = normalised plan.

| Relation | Edit | Expected |
|---|---|---|
| INV-1 | comma <-> semicolon <-> newline <-> "and" between top-level clauses | P equal, R equal |
| INV-2 | reorder top-level clauses | P equal up to order |
| INV-3 | reorder items in an OR list | equal |
| INV-4 | add politeness / previous-search / background sentence without a catalogue value | equal |
| INV-5 | De Morgan: "neither A nor B" / "no A and no B" / "not (A or B)" | equal |
| INV-6 | distribute: "A with (B or C)" / "A with B or A with C" | R equal (plan may differ) |
| INV-7 | expand ellipsis: "T1 and T2 weighted" -> "T1 weighted and T2 weighted" | equal |
| INV-8 | typo in filler word | equal |
| INV-9 | duplicate a clause | equal |
| DIR-1 | and -> or between two filters | R(and) subset of R(or) |
| DIR-2 | add one more AND clause | R shrinks or stays |
| DIR-3 | add one more OR alternative | R grows or stays |
| DIR-4 | insert "no"/"without" | R(A) and R(not A) disjoint; polarity flips for that clause only |
| DIR-5 | delete one clause | R grows or stays; the other clauses unchanged |
| DIR-6 | move filler value into a request value | exactly one clause added |

- Subset relations need care in this engine: (a) with uncertain or tiered matches, test each tier or the confirmed tier; (b) result caps or LIMIT break set inclusion, so compare uncapped ids; (c) SQL NULL makes A and not-A leave out unknowns, so only disjointness (not completeness) is safe; (d) repeat runs first: the model's own run-to-run difference must be subtracted. SQLStructEval and R-NL2SQL both show non-zero variance even at temperature 0, so call a relation violated only if it fails by majority of k runs, or report violation rate minus same-prompt disagreement rate.
- DIR tests can pass for the wrong reason (both results empty). Require non-empty R or a minimum change, and count "vacuous" pairs separately.

### Gaps
- Could not confirm the exact relations of the 2016 search-engine study (term reorder etc.); only abstracts seen.
- No paper found that applies metamorphic relations to a *search planner that outputs a structured plan*.

## 5. Metrics for a plan with clauses, alternatives and exclusions

### Takeaway
Score the plan itself in layers: clause F1 (after value alignment), operator accuracy, polarity accuracy, then one all-or-nothing **truth-table equivalence** flag, plus execution on a synthetic catalogue as a check. Report Wilson or Beta intervals, not normal-approximation ones, with clustering by seed item. With 100-200 items only differences of roughly 7-13 points are detectable.

### Cited Findings
- **Spider component/exact-set matching** has a 2.5% average and 8.1% worst-case false-negative rate over 21 submissions; **test-suite accuracy** (many databases distilled to cover the gold query's code) was right in all 100 checked disagreements. — [Zhong, Yu & Klein 2020](https://arxiv.org/abs/2010.02840); code Apache-2.0: [test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval)
- For LLM output these metrics are worse: across nine LLM models, false positive/negative rates up to 23.0% (execution accuracy) and 28.9% (exact set match), versus 0.3% and 2.7% for ETM. — [ETM, arXiv 2407.07313](https://arxiv.org/html/2407.07313v3) [snippet; v3 title differs from v2 "ESM+"]
- Formal equivalence checkers have low coverage on real SQL: SQLSolver about 30%, VeriEQL 2.8% of pairs in one study; SQL equivalence is undecidable in general. — [arXiv 2412.05561](https://arxiv.org/html/2412.05561v2) [snippet]
- **Truth-table equivalence (LE score)**: treat literals as Boolean variables, enumerate all assignments, score = share of matching rows; e.g. 7/8 = 0.875 in their figure. Literals are aligned by greedy search for the best binding; missing ones get dummy variables. Used on LogicNLI and FOLIO (GPT-4 5-shot 0.989 / 0.855). — [LogicLLaMA](https://arxiv.org/abs/2305.15541) [paper]
- **Smatch**: F1 of triples under the best one-to-one variable alignment; ILP exact, hill-climbing with smart start plus restarts matches ILP on 200 pairs. Agreement study: 4 annotators plus a consensus (10 pairs), 5 groups of 4 sentences; pair scores by group range about 0.57-0.92; a separate parser-like baseline scored 0.74 against consensus. — [Cai & Knight 2013](https://aclanthology.org/P13-2131/) [paper]. Opitz & Frank found that Smatch often misses small but important differences. — [Smatch++ and follow-ups](https://ar5iv.labs.arxiv.org/html/2305.06993) [snippet]
- **AMBROSIA metrics** for ambiguous items: recall, precision over the set of readings, and AllFound. — [AMBROSIA](https://arxiv.org/html/2406.19073)
- **Canonical structure agreement over repeats**: majority ratio, distinct count, normalised entropy. — [SQLStructEval](https://arxiv.org/html/2604.06736)
- **Agreement figures found**: PTB conjunct spans 88% ([Ficler & Goldberg](https://arxiv.org/abs/1606.02529)); GGPONC ellipsis fragments gamma .94 ([Kammer et al.](https://aclanthology.org/2023.bionlp-1.26)); AMR Smatch see above; AMBROSIA and NL2SQL-BUGs none (consensus discussion in the latter, [paper](https://arxiv.org/abs/2503.11984)).
- **Sample sizes used**: R-NL2SQL 200 per set ([paper](https://arxiv.org/html/2603.17017v1)); LAmP 200 per ambiguity type ([paper](https://arxiv.org/abs/2306.00824)); SQLStructEval paraphrase 200 ([paper](https://arxiv.org/html/2604.06736)); AMBROSIA 362-501 per type ([paper](https://arxiv.org/html/2406.19073)); DL-Typo 60 ([repo](https://github.com/ielab/CharacterBERT-DR)).
- **Uncertainty**:
  - Do not use normal-approximation intervals with fewer than a few hundred items; they give zero width at 0% or 100%. Wilson score or Beta(1,1) posterior intervals recommended; Clopper-Pearson is valid but too wide; Fisher's exact for independent comparisons. Library: github.com/sambowyer/bayes_evals. — [Bowyer et al. 2025](https://arxiv.org/abs/2503.01747) [paper]
  - Cluster standard errors by question group (DROP: 1.34 versus naive 0.44, about 3x); use paired per-item differences; with n = 198 and their assumed variances, 10 resamples instead of 1 cut the detectable difference from 13.2 to 7.5 points; do not lower temperature to reduce variance. — [Miller 2024](https://arxiv.org/html/2411.00640v1) [paper]. A general benchmark for a 3-point difference needs about 969 items. — same source.
- My own Wilson 95% calculations: 80% of 100 -> 71.1-86.7; 90% of 100 -> 82.6-94.5; 90% of 200 -> 85.1-93.4; 100% of 50 -> 92.9-100; 100% of 100 -> 96.3-100; a 16-item category at 80% (13/16) -> 57.0-93.4. Exact McNemar: 6 vs 0 discordant items gives p=.031, 5 vs 0 gives .063, 10 vs 2 gives .039, 10 vs 3 gives .092. (Standard formulas, scratch script `ci.py`.)

### Inferences
- **Which metric suits a plan with clauses / alternatives / exclusions.** A plan is a Boolean formula over atoms `(field, op, value)`. Suggested stack:
  1. *Atom alignment* (field and normalised value; synonyms and codes resolved first), so logic scores are not polluted by vocabulary errors. Report atom precision (invented clauses), recall (dropped clauses), F1. Invented and dropped must be separate numbers, because the business cost differs (dropped widens, invented empties results).
  2. *Polarity accuracy* on aligned atoms (included / excluded).
  3. *Grouping score*: for every pair of aligned atoms, is their lowest common operator AND or OR? Pairwise accuracy/F1. This handles flat-list versus nested differences gracefully and is easy to read in an error table (AND wrongly OR, OR wrongly AND). I found no paper using exactly this; it is analogous to Smatch relation triples.
  4. *Exact logical equivalence* by truth table over the union of atoms (2^n rows; up to about 12 atoms is trivial). This is **equivalence-correct** (De Morgan, distribution, redundancy), unlike tree edit distance or DNF string match. DNF/CNF comparison gives the same verdict but is fragile to absorption; use it only for the displayed diff.
  5. *LE score* as partial credit only, with care: for AND-heavy formulas most truth-table rows are false, so a plan that drops a clause can still score high. Not a headline number.
  6. *Execution check on a synthetic catalogue* in which each truth-table row is one dataset (all combinations of atoms true/false, plus NULL). This is a small distilled test suite in the spirit of Zhong et al., and it also tests the SQL-writing step separately from the plan. It catches plan-right / SQL-wrong (missing parentheses).
  7. *Ambiguous items*: list accepted readings; score "matches one accepted reading", and, if the engine shows alternatives, also recall over readings (AMBROSIA AllFound). Never score ambiguity against a single reading.
- *Tree edit distance* depends on arbitrary shape choices (right- versus left-nested OR lists); not recommended as a main score.
- *Repeat runs*: k = 5-10 runs per item. Report mean item accuracy with an interval clustered by seed item, the share of items correct in all k runs, and majority-structure agreement. Variance found in papers is real even at temperature 0.
- *Clusters*: variants of one seed (noise levels) are not independent. Example (mine): 200 seeds x 6 variants = 1,200 rows; with intra-cluster correlation 0.2 the effective n is about 600, with 0.5 about 343. State n as "seeds", not rows, and bootstrap by seed.
- *What 100-200 items can tell*: a comparison of two planner versions needs at least 6-0 or 10-2 discordant items to be convincing (exact McNemar). Category scores with 16-25 items (common for "semicolon", "slash") are only good for spotting total failure: say so next to the number. If one phenomenon matters, use 50+ seeds for it. Pre-declare one headline metric (exact equivalence, confirmed-tier) and correct for the several categories or call them exploratory.
- *Gold reliability*: double-annotate 30-50 items. Since raw agreement on spans was 88% in PTB, plan for about 10% items that end up "accepted readings > 1"; report agreement on (a) clause set F1, (b) pairwise operator kappa, (c) exact equivalence. No published figure was found for exactly this task.

### Gaps
- No published agreement figure for operator or exact-logic annotation of short search requests was found.
- ETM and equivalence-checker numbers come from search summaries, not from my own reading.

## 6. LLM planners that mis-group, drop, invent or over-filter (2024-2026)

### Takeaway
Direct evidence is thin, but several independent sources agree: conditions are more often *dropped or mismatched* than *invented*; logical-operator errors are a small but real class; and parentheses break heavily for weak models in Boolean search. No 2024-2026 paper was found that measures mis-grouped OR lists as its subject.

### Cited Findings
- **NL2SQL-BUGs (KDD 2025) [opened]**: 2,018 items (1,019 marked correct, 999 erroneous), 9 categories / 31 sub-types. My count of annotated errors: Explicit Condition Missing 118, Explicit Condition Mismatch 95, **Explicit Condition Redundancy (invented) 29**, Implicit Condition Missing 28, **Logical Operator Mismatch 16**, Comparison Operator Mismatch 24; compare Attribute Mismatch 360, Value Mismatch 238. Taxonomy definition of Logical Operator: "the boolean operator or the logical operator precedence may be wrong". — [paper](https://arxiv.org/abs/2503.11984), [data](https://github.com/HKUSTDial/NL2SQL-Bugs-Benchmark)
  - The error source is NL2SQL model output on BIRD-style databases; counts are per annotated error, not per question, and BIRD questions are short and clean.
  - Verbatim AND/OR failures: (1) "...schools under the administrations of Mike Larson and Dante Alvarez" -> `admfname1='Mike' AND admlname1='Dante'` (two values of an AND collapsed); (2) "schools that were opened after 1991 **or** closed before 2000" -> `opendate >= '1991' AND closeddate < '2000'`; (3) "atoms with iodine **and** with sulfur ... in single bond molecules" -> `bond_type='-' AND element='i' OR element='s'` (missing parentheses); (4) "Among the cards with a white border color, how many of them have unknown power?" -> `power='*' OR power IS NULL AND bordercolor='white'` (missing parentheses). Example in the paper: `Grade = 3 AND Math_Score > 90 OR English_Score > 90`.
  - Redundancy example (annotation questionable): "Which active district has the highest average score in Reading?" -> added `admlname1 = 'Reading'` (a content word turned into a filter).
  - Detecting such errors is hard for LLMs too: on Logical Operator Mismatch Claude-3.5-Sonnet 50.0%, GPT-4o 43.75%, GPT-4o-mini 18.75% type accuracy (16 items, so very wide intervals); Explicit Condition Redundancy 10-31%. — [paper Table 2](https://arxiv.org/abs/2503.11984)
- Another study of 549 NL2SQL-BUGs queries (1,160 annotations, 29 sub-types): Condition 166 (14.3%), Operator 20 (1.7%). — [arXiv 2610.05060](https://arxiv.org/pdf/2610.05060) [snippet, table text garbled]
- **Boolean search generation**: Staudinger et al. generated 11,200 queries with several LLMs: 1,771 (about 16%) had wrongly set parentheses; Mistral 7B over 80% in the guided approach; most models used far fewer terms than experts; outcomes varied widely across seeds (GPT-3.5-1106 precision 0.345 +/- 0.257) and the JSON versus free-text output mode changed the result set from 3 to 78 documents. OR grouping or invented terms were not analysed separately. — [arXiv 2411.14914](https://arxiv.org/html/2411.14914v1) [paper]
- Re-assessment at SIGIR 2025: some models frequently output invalid Boolean queries and need retries. — [arXiv 2505.07155](https://arxiv.org/abs/2505.07155) [snippet]
- **Structured-filter generation (Microsoft, Azure AI Search/Foundry blog, published 30 Sep 2026)**: "most rejected outputs were conservative omissions: false abstentions or missing constraints"; hard part = deciding when wording is grounded enough to be a hard filter; over-filtering defined as "unsupported or incorrect restrictions that could exclude valid results"; tracked metrics: under-filtering, over-filtering, semantic repeatability, retrieval lift. No rates given; five environments (support docs, manuals, SEC filings, multilingual industry, vehicle data). Vendor blog, not peer reviewed. — [Microsoft blog](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/from-user-inputs-to-retrieval-optimization-making-retrieval-smarter-with-llms/4561293)
- GROUND (2026) calls omission of required filters "filter hallucination". — [arXiv 2608.26157](https://arxiv.org/pdf/2608.26157) [snippet]. E-commerce constraint extraction into hard filters before retrieval, data released, no error types. — [arXiv 2601.16492](https://arxiv.org/html/2601.16492v1) [snippet]. Metadata-filter study: works when constraints fit the format, fails beyond it. — [arXiv 2603.09704](https://arxiv.org/html/2603.09704v2) [snippet]
- PARSQL (Findings ACL 2025): small models miss implicit constraints. — [PDF](https://aclanthology.org/2025.findings-acl.37.pdf) [snippet]

### Inferences
- Ratio in NL2SQL-BUGs of missing (118) to invented (29) explicit conditions is about 4:1; operator errors about 16. It is clean, single-domain text-to-SQL. On noisy requests with background stories the direction may reverse (invented filters from filler). This is untested in the literature and worth measuring: it is the case for noise family (c) in section 3.
- The errors in rows (3) and (4) are *SQL-writing* errors that a structured plan with explicit groups avoids by construction, if the SQL writer parenthesises groups. Testing plan and SQL separately (section 5, step 6) locates the fault.
- The vendor's "conservative omission preferred" policy means that operating points differ: score dropped and invented clauses separately and do not average them.

### Gaps
- No paper found on: OR lists mis-grouped by planners, modifiers turned into filters, or clause loss in long forum-style requests, measured on a search planner in 2024-2026. Two further searches (one extended) returned only adjacent work.
- EDBT 2025 benchmark-analysis paper was opened; its "parentheses in WHERE" remark concerns *parsability of Spider queries for the exact-match metric* (e.g. `where (name='A' and age>18)`), not LLM logic errors. A search summary presented it as an LLM error source; that is wrong. — [EDBT 2025 paper 41](https://openproceedings.org/2025/conf/edbt/paper-41.pdf)

## 7. What to use: shortlist

### Takeaway
Own seeds plus metamorphic variants are the core; use public sets for patterns, calibration and noise text.

### Cited Findings
| Use | Source | Access, licence | Opened? |
|---|---|---|---|
| Ellipsis and shared-modifier patterns | [RECEEM](https://github.com/chiyuan1126/RECEEM) | direct; no licence file | yes |
| "A and B with P" attachment, two readings | [AMBROSIA](https://ambrosia-benchmark.github.io) | CC BY 4.0; password published on the page; do not re-host | interface data only |
| Conjunction readings pair | [LAmP](https://github.com/esteng/ambiguous_parsing) | re-upload restricted | README and paper |
| Real AND/OR slip examples | [NL2SQL-BUGs](https://github.com/HKUSTDial/NL2SQL-Bugs-Benchmark) | direct; no licence file | yes |
| Voice self-corrections ("or wait", "no sorry") | [Disfl-QA](https://github.com/google-research-datasets/Disfl-QA) | CC BY 4.0 | yes |
| Filler, hedge, previous-search sentences | [MS ToT](https://github.com/microsoft/Tip-of-the-Tongue-Known-Item-Retrieval-Dataset-for-Movie-Identification) | CC BY-SA 4.0 | yes |
| Real typo shapes | [DL-Typo](https://github.com/ielab/CharacterBERT-DR) | Apache-2.0 | yes |
| Real operator/punctuation frequencies in queries | [UQV100](https://figshare.com/articles/_/3180694) | CC BY 4.0 | yes |
| Real domain requests | [NeuroStars](https://neurostars.org) | CC BY-NC-SA 3.0; few hits | yes |
| Paired perturbation design | [Dr.Spider](https://github.com/awslabs/diagnostic-robustness-text-to-sql) | Apache-2.0; LFS, >95 MB | partly |
| Execution equivalence | [test-suite-sql-eval](https://github.com/taoyds/test-suite-sql-eval) | Apache-2.0 | repo metadata only |

### Inferences
- Suggested build: 120-150 seed requests, each with gold formula(e); 5 to 6 meaning-preserving noise variants each; 2 directional edits each; k = 5 runs; report per-seed intervals.
- Licence note: RECEEM, NL2SQL-BUGs and GSM-IC have no licence file, so quoted rows are for local analysis only; AMBROSIA and LAmP should not be committed to a public repository; NeuroStars text is non-commercial share-alike.

### Gaps
- Legal fitness of NeuroStars posts for a published benchmark (CC BY-NC-SA 3.0, named authors) was not assessed; use paraphrased versions.
