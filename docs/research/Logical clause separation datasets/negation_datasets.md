# Negation and exclusion datasets

State: 2026-11-25. "OPENED" = I downloaded the file and quote rows from it. "PAPER ONLY" = known from the paper. Counts marked (own count) are my own string or XML counts on the opened file, not published figures.

## Ranked list: what can be reused, converted, or only mined?

### Takeaway
No public dataset found gives what the query parser must output: a search request plus gold "wanted part / excluded part / reach of the exclusion". The best material is (1) NegConstraint (a set-algebra form per query class), (2) ExcluIR (3,452 exclusion queries with varied cues, but document gold only), (3) the Petcu et al. taxonomy sets (labels per negation type, including implicit, affixal and exclusion), (4) BioScope (cue plus scope spans in biomedical text, including lists and implicit cues), and (5) NegEx data and triggers (per-item list negation in clinical text). All need conversion; none covers cohort words such as "unmedicated".

### Cited Findings

| Rank | Dataset | Use | Why | Opened? |
|---|---|---|---|---|
| 1 | ExcluIR benchmark | Convert (hand-label the excluded span in a sample) | Request style, many non-"not" cues; trap: about a fifth of the cues are additive wording ("besides X, what else") | OPENED ([HF copy](https://huggingface.co/datasets/joey234/ExcluIR)) |
| 2 | NegConstraint | Convert (cheapest: three set forms known) | Only retrieval set with a formal structure: A−a, (A−a)∪B, (A−a)∪(B−b) | OPENED ([repo](https://github.com/xgl-git/NS-IR-main)) |
| 3 | Petcu et al. taxonomy sets (free + controlled) | Convert; minimal pairs usable as is for cue recognition | Type label 0-9 per pair; implicit verbs, affixes, exceptors | OPENED ([free](https://huggingface.co/datasets/RoxanaMaria/gpt4o-negation-free), [controlled](https://huggingface.co/datasets/RoxanaMaria/gpt4o-negation-controlled)) |
| 4 | BioScope (abstracts + papers) | Convert span gold into "what is excluded" | Biomedical; cues without/lack/fail/rather than/with the exception of; lists in scope | OPENED ([zip](https://rgai.inf.u-szeged.hu/sites/rgai.inf.u-szeged.hu/files/bioscope.zip)) |
| 5 | NegEx test kit | Usable as is for list scope, per item | One row per concept, so "denies A, B or C" has a label for A, B and C separately | OPENED ([repo](https://github.com/chapmanbe/negex)) |
| 6 | NaN-NLI | Usable as is as a small trap set | "not only", "not X but Y", "not unattractive", "not all" | OPENED ([repo](https://github.com/joey234/nan-nli)) |
| 7 | NevIR | Minimal pairs; mine only | Real cues (no longer, unable, lack, besides), but questions are about passages | OPENED ([HF](https://huggingface.co/datasets/orionweller/NevIR)) |
| 8 | CondaQA | Mine cues and scope-edited passages | 200+ cues incl. "with the exception of", "unlike", "untreated" | OPENED dev ([HF](https://huggingface.co/datasets/lasha-nlp/CONDAQA)) |
| 9 | van Son affixal lexicon | Mine (false-friend check for un-, non-, -less) | 2,089 affixal words + 2,055 non-negated | OPENED ([HF](https://huggingface.co/datasets/joey234/affixal_negation)) |
| 10 | NegEx / medspaCy triggers | Mine cues | Includes pseudo-negation list ("not only", "not necessarily") | OPENED |
| 11 | ScoNe, MoNLI | Pattern source only (template sentences) | Scoped vs unscoped "not", double negation | OPENED |
| 12 | SFU Review, ConanDoyle-neg | Low | Consumer reviews / fiction; SFU annotates some "not only" as negation | SFU OPENED; ConanDoyle via HF copy |
| 13 | Thunder-NUBench | Low | Clausal negation of full sentences; explicit De Morgan definition; gated | PAPER ONLY (gated) |
| 14 | NegCue | Mine cue frequencies | 214 cues, but label is only "next sentence contains negation" | PAPER ONLY |

- The existing taxonomy work deliberately leaves scope out: "We also exclude analysis on the scope of the negation" with the example "Restaurants that do not serve food" vs "Restaurants that do not wash laundry" — [Petcu et al., Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.839.pdf)

### Inferences
- Realistic plan: build a small own set (about 100-200 requests) using the cue inventory below, and use NegConstraint + an ExcluIR sample + NegEx list rows as outside material so the test is not only self-written.
- Four contrast classes should each have rows because the sources disagree or omit them: (a) subtractive exclusion, (b) additive wording ("besides/in addition to"), (c) pseudo-negation ("not only", "not necessarily"), (d) cohort adjectives whose negation is part of a name ("drug-naive", "non-smokers").

### Gaps
- I found no set made specifically of implicit negation cues, and none made specifically of negation over coordinated lists, in four separate searches (search engine summaries only, so absence is not proven).

## Retrieval / search sets: gold structure or only gold documents?

### Takeaway
NevIR and ExcluIR have gold documents only. NegConstraint is the one set with a declared set-algebra form per query class, although the released query file carries no form field. The Petcu sets add a negation-type label but no span or scope.

### Cited Findings

**ExcluIR** (OPENED)
- 3,452 human-annotated queries, 70,293 training queries; mean query length 21.64 words (benchmark); built from HotpotQA pairs; retrieval models trail human performance (right-rank 100%) — [arXiv 2404.17288](https://arxiv.org/pdf/2404.17288)
- Official fields: `question0`, `RQ_rewrite` (the exclusion query), `corpus_sub_index` [negative doc, positive doc]. No span, no scope. Download is a Google Drive folder; no LICENSE file found in the repo — [GitHub](https://github.com/zwh-sdu/ExcluIR). Flat HF copy (query, doc_pos, doc_neg; 2.4 MB; no licence stated) — [joey234/ExcluIR](https://huggingface.co/datasets/joey234/ExcluIR)
- Verbatim rows ([HF copy](https://huggingface.co/datasets/joey234/ExcluIR)):
  - "Who was the host of the 48th Primetime Emmy Awards, not including any details about Michael J. Fox?"
  - "Except for "Leo & Liz in Beverly Hills", what other movies and shows have Harvey Korman appeared in?"
  - "What are the significant events that occur at the Rod Laver Arena in Melbourne, Australia, excluding music concerts or live performances?" (list scope)
  - "What is the family connection between Sloan Wainwright and Loudon Wainwright Jr., without considering their music or careers?" (list scope)
  - "Can you provide some important Supreme Court decisions related to civil rights and constitutional interpretation, but without including any information about juvenile offenders and their sentencing?"
  - "What other roles has Mark Bonnar played in works unrelated to the "Battlefield" series?" (implicit)
  - "What are the IATA and ICAO codes for Bethel Airport, a state-owned public Airport in Alaska, instead of Homer Airport?"
  - "Is Express Avenue not only the location of the largest gaming hall in South India, but also the venue for some events in 2017?" (not only)
- Cue counts over 3,452 queries (own count, substring, overlapping): without 1,001; besides 468; excluding 308; aside from 259; apart from 255; other than 166; except 151 (of which "except for" 87); not including 72; do not 59; don't 54; avoid 34; lack 30; leaving out 24; with the exception 23; disregard 12; unrelated 8; not only 7; rather than 7; instead of 4; non- 3; unlike 2; free of 0; "anything but" 0; neither 0 — [HF copy](https://huggingface.co/datasets/joey234/ExcluIR)
- About 189 queries match an exclusion cue followed within the clause by "and"/"or" (own regex; includes false hits such as one name containing "and") — [HF copy](https://huggingface.co/datasets/joey234/ExcluIR)
- 736 of 3,452 (own regex) use additive wording (besides / in addition to / on top of / aside from / apart from together with else / other / also), e.g. "In addition to actor Dick Van Patten, who else is involved in the sci-fi film Spaceballs?" — [HF copy](https://huggingface.co/datasets/joey234/ExcluIR)
- A classifier labelled more than 81% of ExcluIR as exclusionary; the items it called "Sentential" or "Implicit" turned out to be rephrased exclusion — [Petcu et al.](https://aclanthology.org/2025.findings-emnlp.839.pdf)

**NegConstraint** (OPENED)
- 366 queries: 136 of form A−a, 123 of (A−a)∪B, 107 of (A−a)∪(B−b); each with one positive and one or three negative documents, 3,000 irrelevant documents; Wikipedia text; queries generated by GPT-4o from annotator-selected passages — [Xu et al., Findings ACL 2025](https://aclanthology.org/2025.findings-acl.92.pdf). Two descriptions in the paper: "human-annotated dataset" and queries "generated by GPT-4o"; both hold (passages human-picked, queries generated).
- Released file: `queries.jsonl` with `_id`, `text` only (366 lines, confirmed), `test.tsv`, `corpus.jsonl`; 1.06 MB zip; repository has no licence file in its listing — [NS-IR-main](https://github.com/xgl-git/NS-IR-main)
- Verbatim ([NegConstraint.zip](https://github.com/xgl-git/NS-IR-main)):
  - A−a: "Aaron's profile, but don't mention Moses." / "Provide an introduction to Aalborg Municipality without Denmark." / "Examine the theme of justice in To Kill a Mockingbird, excluding the trial of Tom Robinson."
  - (A−a)∪B: "How did the Protestant Reformation impact European art (excluding its religious aspects)? How did the Renaissance influence art in a similar or different way?"
  - (A−a)∪(B−b): "What aspects of T.S. Eliot's literary career (excluding his compilation "Old Possum's Book of Practical Cats") and the history of watercraft propulsion (excluding the outboard motor) are noteworthy?" / "What are the characteristics and roles of a conjugate acid other than H and Margaret, Maid of Norway, excluding the historical figure Margaret?"
- Cue counts (own): excluding 295, without 26, other than 15, do not 13, avoid 11 — [NegConstraint.zip](https://github.com/xgl-git/NS-IR-main). So cue variety is low; the value is "how far does the exclusion reach" (a applies to A, not to B).
- Published result: NS-IR with GPT-4o reaches nDCG@10 56.5 overall; BM25 33.7; BGE 40.8 (Table 3). These are retrieval scores, not parse accuracy — [paper](https://aclanthology.org/2025.findings-acl.92.pdf)
- DEO (March 2026) has an LLM split each query into positive and negative sub-queries and reports +0.0738 nDCG@10 on NegConstraint; it evaluates retrieval, and I saw no gold for the split — [arXiv 2603.09185](https://arxiv.org/pdf/2603.09185)

**Petcu et al. taxonomy sets, "free" and "controlled"** (OPENED test splits)
- Free: 1,049/146/310; controlled: 1,031/143/305 (train/val/test); GPT-4o-mini generated; two annotators checked 5%: 71-77% document-relevance accuracy, 83-88% F1 for negation presence; biggest disagreement on exceptors; human pairwise accuracy only about 0.66 — [paper](https://aclanthology.org/2025.findings-emnlp.839.pdf). Licence CC BY-SA 4.0 — [HF card](https://huggingface.co/datasets/RoxanaMaria/gpt4o-negation-free). The GitHub repo named in the paper (RoxanaPetcu/taxonomy-negation) returned 404 to me on 2026-11-25.
- Fields: topic, q1, doc1, q2, doc2, negation (integer 0-9). The integer meaning is not in the card tail I read; from the rows: 0 sentential, 1 exceptor, 5 affixal, 6 implicit verb, 7/8 antonyms, 9 other contrasts, 2-4 quantifier types (my reading). Implicit rows: 39 (controlled test) and 42 (free test); exceptor rows 29 and 29 — [free](https://huggingface.co/datasets/RoxanaMaria/gpt4o-negation-free), [controlled](https://huggingface.co/datasets/RoxanaMaria/gpt4o-negation-controlled)
- Verbatim ([free](https://huggingface.co/datasets/RoxanaMaria/gpt4o-negation-free), [controlled](https://huggingface.co/datasets/RoxanaMaria/gpt4o-negation-controlled)):
  - 1: "Who were the early film theorists except Ricciotto Canudo?" vs "Who were the early film theorists?"; "List of thriller films by decade except the 2010s"
  - 5: "What is an untrained person in neuroaesthetics?" vs "What is a trained person in neuroaesthetics?"
  - 6: "Which science fiction films avoid winning awards?"; "Information about early animations that ignore cel animation techniques"; "What musical instruments ignore electronic components?"
- Quality warning: several implicit rows are unnatural, as the last example shows; and type 8 contains "What is a cooperative game in game theory?" vs "What is a non-cooperative game in game theory?", i.e. affixal negation labelled as antonym — [free](https://huggingface.co/datasets/RoxanaMaria/gpt4o-negation-free)
- The generation prompt lists implicit negation verbs such as "refuse", "deny", "ignore", "avoid", "fail"; affixes un-, in-, im-, il-, ir-, dis-, non-, mis-, ill-; exceptors "others", "besides", "but", "except" — [paper appendix](https://aclanthology.org/2025.findings-emnlp.839.pdf)

**NevIR** (OPENED test)
- Test 1,383 pairs (own count); fields id, WorkerId, q1, q2, doc1, doc2; MIT licence; 2.3 MB — [HF](https://huggingface.co/datasets/orionweller/NevIR). Two documents differing only in negation, derived from CondaQA passages — [NevIR paper](https://arxiv.org/pdf/2305.07614)
- Verbatim: "In what country did a majority of household debt exist in Czech denominations?" vs "... in non-Czech denominations?"; "What neighborhood in New York had schools staffed by unexperienced teachers?" vs "... by experienced teachers and unexperienced executives?"; "Whose paternal background remains a secret?" vs "Whose paternal background is no longer a secret?" — [HF](https://huggingface.co/datasets/orionweller/NevIR)
- Pairwise accuracy (chance 25%): GPT-4o-mini 64.1%, GPT-4o 70.1% (72.0% one-shot), o3-mini 77.3%, Mistral-7B 46.3%, Llama-3.1-7B 29.7% — [van den Elsen et al., SIGIR 2025](https://arxiv.org/pdf/2502.13506)

**Product search**
- Amazon negation-query rewriting (COLING Industry 2025): example query "men sneakers no laces" (gold idea: replace with "slip-on"); 2.2M/50K generated rewrite data; the paper's abstract and intro mention no data release — [paper](https://aclanthology.org/2025.coling-industry.49.pdf) (read in part)
- ComLQ (AAAI 2026; 2,909 queries) also has negated queries; covered by the Boolean-decomposition researcher — [arXiv 2511.12004](https://arxiv.org/abs/2511.12004v2)

### Inferences
- For ExcluIR, a hand-labelled sample of 100-150 stratified by cue (and by the "and/or after the cue" subset) gives the cheapest outside test of exclusion recognition plus list reach.
- The additive 736 rows are a ready trap set: for a dataset search "besides fMRI, also EEG" is an inclusion.

### Gaps
- I did not open ComLQ, the ExcluIR Google Drive folder, or FollowIR-type instruction sets. No 2026 exclusion-retrieval benchmark beyond ComLQ and method papers turned up.
- Licences: none stated for ExcluIR and NegConstraint; ask the authors before redistributing.

## Cue and scope annotated corpora: which have list scope and implicit cues?

### Takeaway
BioScope is the best fit (biomedical, implicit cues, lists, spans). NegEx's test kit is the best for lists because each list member has its own label. ConanDoyle-neg is the only one with affixal cues, but in fiction. The guidelines disagree about cue inclusion, subject inclusion and "not only".

### Cited Findings

**BioScope** (OPENED abstracts.xml, full_papers.xml, guidelines)
- Annotation: cue type (negation/speculation) and scope span (cue inside scope), linked by id. Free download for research; clinical part needs a separate licensed source merged with the annotations — [homepage](https://rgai.inf.u-szeged.hu/node/105). HF loader states CC BY 2.0 — [bigbio/bioscope](https://huggingface.co/datasets/bigbio/bioscope). 1.08 MB zip works over plain HTTPS — [zip](https://rgai.inf.u-szeged.hu/sites/rgai.inf.u-szeged.hu/files/bioscope.zip)
- Own counts (abstracts + papers): 14,541 sentences, 2,134 negation scopes; 527 scopes contain a comma, and, or, nor (upper bound for list scope). Cues: not 1,248; no 255; without 109; absence 63; lack 59; neither 48; failed 47; nor 46; lacking 34; rather than 33; unable 30; cannot 27; none 18; absent 16; instead of 6; no longer 6; with the exception of 5; excluding 1; except 1; with the notable exception of 1. No affixal cues except "impossible" — [zip](https://rgai.inf.u-szeged.hu/sites/rgai.inf.u-szeged.hu/files/bioscope.zip)
- Verbatim scopes ([zip](https://rgai.inf.u-szeged.hu/sites/rgai.inf.u-szeged.hu/files/bioscope.zip)):
  - "For comparison, we recruited a control group consisting of 32 healthy males and females with similar age distribution and {without a history of exposure to MTBE or benzene}."
  - "{lacks either a TATA or a CAAT box}"
  - "... is expressed in many leukocytes, {with the notable exception of B and T lymphocytes}."
  - "The CD19 protein is expressed on the surface of all B-lymphoid cells {with the exception of terminally differentiated plasma cells} and has been implicated as a signal-transducing receptor ..."
  - "an impaired ligand-induced plasticity ... {rather than the hypothesis of decreased glucocorticoid receptor numbers during depression}"
  - "BLASTP searches of the sea urchin sequences against all GenBank proteins, {excluding RAG1}, detected only ..."
  - "{neither activates JNK nor increases AP-1 binding activity to a consensus ... element}"
  - Suspect scope: "AIDS patients with (AIDS-GR) or {without glucocorticoid resistance (AIDS-C) and controls (C)}" — controls should not be inside.
- Pseudo-negation is handled: "not always (=sometimes)", "almost no (=little)", "did not significantly (=lightly)" are not annotated; "cannot be excluded" is speculation, not negation — [guidelines 2.1 in the zip](https://rgai.inf.u-szeged.hu/sites/rgai.inf.u-szeged.hu/files/bioscope.zip). "not only": 46 sentences contain it and none has "not" directly before "only" marked as a cue (own count).
- Scores: NegBERT scope F1 95.68 (abstracts), 91.24 (papers), 92.36 (Sherlock), 90.95 (SFU) — [LREC 2020](https://aclanthology.org/2020.lrec-1.704.pdf). NegBio F1 95.9 vs NegEx 82.3 on BioScope — [NegBio, arXiv 1712.05898](https://arxiv.org/pdf/1712.05898) (search-result summary; not re-read)
- D-Neg (Dec 2025) trains on SOCC, BioScope, Conan, DT-Neg, SFU, PropBank-focus and notes that schemes disagree on cue-in-scope — [Findings IJCNLP 2025](https://aclanthology.org/2025.findings-ijcnlp.89.pdf)

**NegEx test kit** (OPENED)
- 2,376 rows: Report No., Concept, Sentence, Negation; 1,885 Affirmed, 491 Negated; 308 negated rows have a short sentence containing a comma/and/or (own counts). De-identified clinical reports — [Annotations-1-120.txt](https://github.com/chapmanbe/negex). The Python code points to the Python 2.5.4 licence — [README](https://github.com/chapmanbe/negex); no separate data licence seen.
- Verbatim list scope: three rows for one sentence, "She denies FEVER, chills, or other constitutional symptoms." / "She denies fever, CHILLS, or other ..." / "... other CONSTITUTIONAL SYMPTOMS." all Negated — [repo](https://github.com/chapmanbe/negex)

**SFU Review** (OPENED)
- 400 reviews, XML with cue and xcope; own count 17,263 sentences, 3,528 negation cues in 82 surface forms, dominated by not (1,419), no (524), n't forms, without 151; lack/lack of 7+; except 1. 267 scopes contain and/or/nor — [zip](https://www.sfu.ca/~mtaboada/docs/research/SFU_Review_Corpus_Negation_Speculation.zip), [page](https://www.sfu.ca/~mtaboada/SFU_Review_Corpus.html)
- Verbatim: "It can handle speeds up to 90mph without {any jiggles or rattles}"; "it runs like Windows 95, but without {the multi-tasking and protected memory}"; "Interior is nice, however, except {the steering wheel that looks too bulky and the wood that looks too fake}" — [zip](https://www.sfu.ca/~mtaboada/docs/research/SFU_Review_Corpus_Negation_Speculation.zip)
- "not only" is inconsistent: 5 occurrences where "not" is a negation cue directly before "only", 1 unannotated (own grep) — [zip](https://www.sfu.ca/~mtaboada/docs/research/SFU_Review_Corpus_Negation_Speculation.zip)
- LLM scope on SFU with 10 shots (single cue not/no/n't only): cue extraction GPT-j 62.0, Qwen3-4B 64.3; scope extract 56.9 / 76.0; bracket 22.6 / 69.8; last word 24.5 / 32.6; token labels 0.0 / 0.0. Output format strongly changes the score — [Yanaka & Yamamoto, June 2026](https://arxiv.org/pdf/2606.16867)

**ConanDoyle-neg / *SEM 2012** (official page 404; archived tarball did not download; HF copy of scope tags OPENED)
- Affixes count as cues: (im)perfect, (a)typical, ca(n't) — [LREC 2020](https://aclanthology.org/2020.lrec-1.704.pdf). BioScope and SFU have no affix annotation — same source. The narrow definition of affixal negation is discussed in [van Son et al. 2016](https://aclanthology.org/W16-5007.pdf)
- HF copy (tokens + scope tags, cue not marked as a column; no licence stated): validation has 816 sentences, 168 with a scope, few with lists — [MisterStino/negation-scope-cue-given](https://huggingface.co/datasets/MisterStino/negation-scope-cue-given). Verbatim: "I desire you to spare no expense and no pains to get at the truth." scope "spare expense and no pains to get at the truth".

**Scope is easier than it looks in these corpora**
- Much scope accuracy comes from single spans ending at punctuation; harder cases get low accuracy — [Fancellu et al., EACL 2017](https://aclanthology.org/E17-2010/)

**Affixal sets** (OPENED)
- van Son lexicon copy: 4,144 rows word/affix/label/hyphen, 2,089 affixal (un 892, in 329, non 162, dis 142, less 130, de 110, im 100, "free" 1) + 2,055 without; Apache-2.0 — [HF](https://huggingface.co/datasets/joey234/affixal_negation). Contains nonsmoker, untreated, unhealthy, smokeless, nonpsychoactive; lacks unmedicated, drug-naive, nonclinical (own string search).
- GPT-4's 235 errors in few-shot affixal negation prediction are dominated partly by "reversal of action" words (21.3%: divest, detach) — [Truong et al. 2024, arXiv 2404.02421](https://arxiv.org/pdf/2404.02421)

**Clinical gated**
- i2b2 2010 assertion needs a data use agreement (known, not re-checked). On clinical assertion a fine-tuned LLM scored 0.962 vs GPT-4o 0.901 overall — [arXiv 2503.17425](https://arxiv.org/abs/2503.17425v1) (abstract via search)

### Inferences
- A conversion recipe for BioScope: keep sentences where the scope contains "A or/and B", ask the parser for the excluded set, score per conjunct. Filter the suspect scopes by hand.
- BioScope's 33 "rather than", 6 "instead of", 8 exception cues are the only public, span-annotated examples of these hidden cues in biomedical text found here.

### Gaps
- No evidence found of a public "NCBI disease negation" corpus; one search gave nothing.
- No GPT-4-class result on BioScope cue/scope was found.

## Instruction, QA and NLI sets with implicit negation

### Takeaway
CondaQA has the widest explicit list of hidden cues and modern LLM scores; NaN-NLI is the best small trap set. None is about coordinated-list scope as such; Thunder-NUBench defines it formally but is gated and about whole sentences.

### Cited Findings
**CondaQA** (OPENED dev, 1,110 rows)
- 14,182 question-answer pairs, 200+ cues; three passage edits (paraphrase, scope change, affirmative); Apache-2.0 — [HF](https://huggingface.co/datasets/lasha-nlp/CONDAQA). Annotated: `original cue`, `original sentence`, edited passage, question, label; scope is changed by edit, not marked as a span.
- 62 cues in dev (own count), e.g. not 114, unknown 56, lack 47, unlike 43, prevent 43, absence 22, unable 22, with the exception of 21, refused 20, neither 17, avoid 12, except 12, without 12, fail 12, untreated 7 — [HF](https://huggingface.co/datasets/lasha-nlp/CONDAQA)
- Verbatim: "The year of school before grade 1 is usually called "Kindergarten", with the exception of Nova Scotia, where it is called "grade primary"." Q: "Would you expect someone from Novia Scotia to refer to a student in the year of school before grade 1 as being in "Kindergarten" or in "grade primary?"" A: "grade primary". / "Adults lack incisors, canines, and premolars, and instead have 8 to 10 cheek teeth in their mouth." Q: "If the skull of an unknown animal is discovered to have premolars, is it possible that the skull belongs to an adult manatee?" A: "NO" (list scope) — [HF](https://huggingface.co/datasets/lasha-nlp/CONDAQA)
- Accuracy / overall consistency: human 91.94 / 81.58; best 2022 model 73.26 / 42.18 — [Ravichander et al.](https://aclanthology.org/2022.emnlp-main.598.pdf). Later few-shot: GPT-4o 72.9 acc., Llama 3.1 70B 77.5; zero-shot o1 65.3. GPT-4o consistency columns 34.4 / 78.7 / 52.6 / 47.9 (I read them as all / paraphrase / scope / affirmative) — [Wang et al., Findings ACL 2026](https://aclanthology.org/2026.findings-acl.578.pdf)

**NaN-NLI** (OPENED): 258 rows; 117 contradiction, 97 entailment, 44 neutral; construction labels: "not + quantifier" 93, "not in coordination" 26, "not + focus particle" 23 (13 "not only", 10 "not even"), "not + affixially negated gradable adjective" 14 ("not unattractive") — [data](https://github.com/joey234/nan-nli). No licence file in the repository listing.
- Verbatim: "Not only Ed approved of the plan." / "Ed approved of the plan." = entailment. "They are now leaving not on Friday, but on Saturday." / "They are now leaving on Saturday instead of Friday." = entailment. "It was a not undistinguished private university with a large endowment." / "It was a distinguished private university with a large endowment." = neutral — [data](https://github.com/joey234/nan-nli). No "without", "neither" or "not necessarily" rows (own check).

**ScoNe** (OPENED; CC0): six conditions with zero, one or two negations in or out of scope; 200 test rows per condition; template text — [repo](https://github.com/selenashe/ScoNe). Verbatim: "the man owns a dog and he does not drink coffee." vs "the man owns a mammal and he does not drink coffee." = entailment; "The statement that the man does not own a dog is false." (double negation) — same. text-davinci-003 zero-shot overall 0.70-0.73; one-scoped-one-not-scoped only 0.47 — [arXiv 2305.19426](https://arxiv.org/pdf/2305.19426). Llama3.2-3B off the shelf 53.4 — [NegCue paper](https://aclanthology.org/2026.emnlp-main.1673/)
**MoNLI** (OPENED): NMoNLI test 200 rows; all "not" templates: "the man does not own a dog" / "the man does not own a mammal" = neutral — [repo](https://github.com/atticusg/MoNLI)
**Thunder-NUBench** (PAPER ONLY; HF access restricted, CC BY-NC-SA 4.0): 3,772 sentence-negation pairs, 50 demonstrations, 1,261 test items; Wikipedia sentences. It defines Neg(P and Q) = Neg(P) or Neg(Q), Neg(P or Q) = Neg(P) and Neg(Q), and distractor "compound sentence with local negation": "He submitted the report and did not attend the meeting." — [Findings EACL 2026](https://aclanthology.org/2026.findings-eacl.250), [HF](https://huggingface.co/datasets/thunder-research-group/SNU_Thunder-NUBench)
**NegCue** (PAPER ONLY; repo shows only README and LICENSE): 1.8M Wikipedia sentence pairs, 214 cues: 167 affixal (top "unable"), 36 single-word (top "not", 41.81%), 11 multi-word (top "rather than", 31.05%; also "no longer", "be deprived of"); label is whether the next sentence has negation, no scope — [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1673/), [repo](https://github.com/TT159/NegCue)
**Others seen, not opened**: "This is not a Dataset" (template sentences, Apache-style licence file) — [repo](https://github.com/hitz-zentroa/This-is-not-a-Dataset); xNot360 sentence pairs, GPT-4 best but modest — [arXiv 2306.16638](https://arxiv.org/abs/2306.16638)

### Inferences
- "Is there any set specifically on implicit negation cues?" No; the nearest are type 6 in the Petcu sets (39-42 test rows) and CondaQA's cue field. "On scope over coordinated lists?" No; nearest are NegEx rows, BioScope list scopes and CondaQA passages such as the manatee one.
- Scores of general LLMs (o1 65% on CondaQA, GPT-4o 70% on NevIR) mix reading comprehension with negation, so they do not predict parse accuracy on short requests.

### Gaps
- Not checked: 2026 systems on ExcluIR, NaN-NLI accuracy of current LLMs.

## Biomedical negation phrases and published cue lists

### Takeaway
Published trigger lists cover clinical finding negation ("denies", "no evidence of", "free of") and pseudo-negation, but not cohort adjectives. Those adjectives are common in neuroimaging abstracts, so a cohort cue list must be made by hand.

### Cited Findings
- NegEx triggers (OPENED, genConText/negex_triggers.txt) — [repo](https://github.com/chapmanbe/negex):
  - Pseudo: "not only", "not necessarily", "no increase", "no change", "no significant change", "not cause", "not certain if", "gram negative", "without difficulty"
  - Pre-negation: "absence of", "declined", "denies", "fails to reveal", "free of", "negative for", "never had", "no evidence", "rather than", "to exclude", "unremarkable for", "without", "without evidence". ("no history of" is not in the list.)
  - Post-negation: "unlikely", "free", "is absent", "negative", "resolved", "was ruled out"
  - Scope-ending conjunctions: "but", "however", "although", "aside from", "except", "apart from"
- medspaCy ConText rules (OPENED; MIT): 69 NEGATED_EXISTENCE, 18 POSSIBLE_EXISTENCE, 9 HYPOTHETICAL, 5 HISTORICAL, 1 FAMILY entries; "lack of", "free of", "rather than" run forward, "free", "unlikely" backward; "but", "apart from", "aside from" have direction TERMINATE although their category is NEGATED_EXISTENCE — [context_rules.json](https://github.com/medspacy/medspacy/blob/master/resources/en/context_rules.json)
- NLM SPECIALIST Lexicon has a negCueWords table derived from LexAntonyms (file format page only, list not downloaded) — [NLM](https://www.lhncbc.nlm.nih.gov/LSG/Projects/lexicon/current/docs/designDoc/UDF/lexiconTables/negCueWords.html)
- Europe PMC abstract/title hits together with fMRI, functional MRI or EEG, queried 2026-11-25 (hyphen and plural folding by the engine; treat as order of magnitude): healthy controls 12,492; rather than 5,802; untreated 638; other than 629; excluding 556; unmedicated 526; drug-naive 520; cognitively normal 483; abstinent 320; MRI-negative 228; medication-free 221; drug-free 220; medication-naive 169; non-demented 159; cognitively unimpaired 151; non-musicians 131; treatment-naive 130; pain-free 130; non-carriers 129; neurologically intact 109; non-smokers 101; nonclinical 92; antipsychotic-naive 68; never-depressed 59; non-psychiatric 31; never-medicated 20; never-smokers 8; stimulant-naive 5 — [Europe PMC REST API](https://www.ebi.ac.uk/europepmc/webservices/rest/search)
- Unusable counts: "free of", "no history of", "absence of", "lack of", "failed to", "except for", "seizure-free". Checked hits for "free of" and "no history of" did not contain the phrase (stop words appear to be dropped) — [Europe PMC REST API](https://www.ebi.ac.uk/europepmc/webservices/rest/search)
- Verbatim checked: "50 young adults with remitted MDD (rMDD) and 45 never-depressed controls" (PPR1298691); "93 male smokers and 55 male non-smokers" (40896217); "participants who use substances other than cannabis" (42208362); "101 patients with BD-II, including 44 suicidal attempters and 57 non-attempters, and 60 non-psychiatric controls" (33656698); "52 right-handed, unmedicated individuals with MDD" (42309998) — [Europe PMC](https://europepmc.org/)
- Real user requests mostly say "healthy": in this project's earlier collection of forum requests 3 of 43 requests ask for healthy people only, e.g. "I'm looking for resting-state fMRI data (from healthy controls), which is also comprising information about alcohol consumption" — [NeuroStars examples in forum_requests.md](https://neurostars.org/t/where-to-find-healthy-patients-dataset-of-fmri-in-adni-database-and-preprocessing-steps-of-resting-state-fmri-data/5858)

### Inferences
- Cue inventory for the own test set: subtractive (except, excluding, other than, apart from, without, rather than, instead of, but not, omit, leave out, avoid, unrelated to, free of, lack of, no history of); cohort adjectives (above); affixes (un-, non-, -naive, -free, never-, MRI-negative); traps (not only, not necessarily, besides, in addition to, MRI-negative as a diagnosis name).
- "MRI-negative", "drug-naive" and "non-smokers" are labels for a group, so a parser may either keep them as one wanted phrase or turn them into an exclusion. The gold must fix one choice per phrase; no source decides it.

### Gaps
- Abstract frequencies show author wording, not request wording; I found no published study of negation in dataset or cohort requests. I did not read the project's own gold requests or held-out queries, so their use of these cues is not covered here.
