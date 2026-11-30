# Public datasets pairing natural-language search requests with logical structure (AND / OR / NOT)

As of 2026-11-25. Counts marked "(own count)" were computed for these notes on the downloaded files, with regular expressions over question text or gold code; they are approximate. "Opened" = rows read here. "Paper only" = not opened.

Ranking (test of clause separation, not of retrieval):

| Rank | Dataset | Gold structure | Opened? | Work to reuse |
|---|---|---|---|---|
| 1 | QUEST | operator template + marked sub-conditions | yes (all splits) | direct |
| 2 | OverpassNL | real query code, nested union / difference / negation | yes (all splits) | convert |
| 3 | ATIS + Advising in text2sql-data | SQL with bracketed AND/OR | yes | convert |
| 4 | KQA Pro | program tree with And / Or steps | yes (val) | convert + filter |
| 5 | ITLR 32 three-term templates (no data release found) | Boolean expression | paper only | borrow templates |
| 6 | QUEST+Variants / LIMIT+ | operator templates; minimal-pair design / purely synthetic wording | LIMIT+ yes; Variants no (Google Drive) | direct, but artificial |
| 7 | BREAK (QDMR) | ordered sub-question steps incl. union / discard / intersection | yes (val) | convert; clause boundaries only |
| 8 | ComLQ | one structure label per query, no sub-conditions | yes | label check only; noisy |
| 9 | TREC Legal 2007-2008 | expert negotiated Boolean for a one-sentence request | yes | convert, small, hand work |
| 10 | AMBROSIA | all readings of ambiguous questions + SQL | no (password page) | borrow / convert |
| 11 | NL-RX, StructuredRegex | regex with & / or / not | yes | borrow ideas; gold contradicts itself (NL-RX) |
| 12 | MQL benchmark, Text-to-ES (BirdES), Spider | email DSL / Elasticsearch bool / SQL | yes | convert a few dozen rows |
| 13 | CLEF TAR, Seed collection, SR4CS, AutoBool | expert PubMed Boolean vs title | CLEF and Seed yes | poor fit |
| 14 | Jackal (text-to-JQL) | flat AND of clauses | yes (5K) | AND lists only |
| - | BoolQuestions, TOPv2, LC-QuAD 2.0, GrailQA, ComplexWebQuestions, StrategyQA, search-query-decomposition, ComplexBench, IMPULS | no usable AND/OR/NOT gold | mixed | not useful |

## Which datasets carry gold logical forms or clause annotations, and what exactly is annotated (size, origin, noise, licence, URL, examples)?

### Takeaway
QUEST is the only search-style set found with both the operator and the exact sub-conditions annotated for human-worded queries, but it stops at three conditions and never mixes AND with OR. OverpassNL and ATIS/Advising are the best sources of natural text with nested mixed operators, but their gold is code that must be converted.

### Cited Findings

**1. QUEST (opened: train, val, test, train_aug)**
- 3,357 entity-seeking queries; templates are built from three set operations over Wikipedia category names, then paraphrased by crowdworkers and validated by others for fluency and naturalness — [QUEST paper](https://arxiv.org/pdf/2305.11694)
- Each row has `query` (human paraphrase) and `original_query`, where every sub-condition is wrapped in `<mark>` and the operator words stand between the marks; `metadata.template` names the operator pattern — [val.jsonl](https://storage.googleapis.com/gresearch/quest/val.jsonl), also [train](https://storage.googleapis.com/gresearch/quest/train.jsonl), [test](https://storage.googleapis.com/gresearch/quest/test.jsonl)
- Seven templates over all three splits (own count): A 478, A or B 504, A and B 525, A and B and C 476, A not B 420, A or B or C 482, A and B not C 472. No template mixes AND with OR. `train_aug` adds 5,000 more atomic queries — [train_aug](https://storage.googleapis.com/gresearch/quest/train_aug.jsonl)
- Code and models Apache 2.0; a Hugging Face mirror labels the data apache-2.0 — [README](https://github.com/google-research/language/tree/master/language/quest), [HF mirror](https://huggingface.co/datasets/cmalaviya/quest). The upstream README says "code and models", not data explicitly.
- Verbatim rows (`query` || `original_query`, marks shown as *):
  - `Dutch or Swiss war films, or war films from 1945` || `*Swiss war films* or *1945 war films* or *Dutch war drama films*`
  - `Finnish detective or thriller, or set in Tallinn, films` || `*Films set in Tallinn* or *Finnish detective films* or *Finnish thriller films*`
  - `Superhero, but not sci-fi, crossover films` || `*Superhero crossover films* that are not *Science fantasy films*`
  - `British science fiction novels that are not a series but set on fictional planets` || `*British science fiction novels* that are also *Novels set on fictional planets* but not *Novel series*`
  - `Short films from the 1940's that are sci-fi` || `*1940s short films* that are also *Science fiction films*`
  - `Flora in India and Malesia, that exclude flora in Malaysia.` || `*Flora of India* that are also *Flora of Malesia* but not *Flora of Malaysia*`
  — [test.jsonl](https://storage.googleapis.com/gresearch/quest/test.jsonl), [val.jsonl](https://storage.googleapis.com/gresearch/quest/val.jsonl)
- Wrong gold exists. `Novels that are set in both the Zhou dynasty and in Henan` has gold OR; `1877 French children's novels` has gold `*French children's novels* or *1877 French novels*`; `Trees of Guerrero` has gold `*Trees of Guerrero* or *Trees of the State of Mexico*`; `Bats of Malaysia and Mammals of Oceania but of Borneo` lost its "not" — [train](https://storage.googleapis.com/gresearch/quest/train.jsonl) / [val](https://storage.googleapis.com/gresearch/quest/val.jsonl) / [test](https://storage.googleapis.com/gresearch/quest/test.jsonl)
- 1,765 rows carry annotator "meaning" votes; 1,659 have no "Different Meaning" vote and 106 have one; 863 of the 1,765 have a single vote, so "no objection" is weak evidence (own count). The Zhou dynasty and Finnish-films rows each carry such a vote; `Trees in Malaysia, Southeast Asia` has no votes at all — [test.jsonl](https://storage.googleapis.com/gresearch/quest/test.jsonl)

**2. OverpassNL (opened: all splits)**
- 8,352 real Overpass queries written by OpenStreetMap users; trained students wrote the natural-language side from the code and its results, with cross-validation by other annotators — [paper](https://arxiv.org/pdf/2308.16060)
- 6,352 train / 1,000 dev / 1,000 test — [dataset README](https://github.com/raphael-sch/OverpassNL/tree/main/dataset), [zip, 0.5 MB](https://raw.githubusercontent.com/raphael-sch/OverpassNL/HEAD/dataset/OverpassNL_v1.zip)
- Own count over 8,352 requests: 1,207 contain "or"; 984 contain a negation word; 376 contain both; 281 contain both "and" and "or"; 1,619 contain a comma, 15 a semicolon — [zip](https://raw.githubusercontent.com/raphael-sch/OverpassNL/HEAD/dataset/OverpassNL_v1.zip)
- No licence file at the repository root for the data (only the demo has one) — [repository](https://github.com/raphael-sch/OverpassNL)
- Verbatim (request | gold):
  - `Recycling or waste disposal sites that are partially underground` | `(nwr["amenity"="recycling"]["location"="partially_underground"];nwr["amenity"="waste_disposal"]["location"="partially_underground"];)` (trailing condition scopes over both OR branches)
  - `Tracks without a type and paths shorter than 200 meters in Baden-Württemberg that were last edited by the user "kfrah"` | `(way["highway"="track"]["tracktype"!~".*"](user:"kfrah")(if:length()<200)(area.searchArea);way["highway"="path"](user:"kfrah")(if:length()<200)(area.searchArea););` ("and" is a union)
  - `Shops of the Transilien network in the current view that are not newspaper, ticket, convenience, erotic, or post pickup shops` | five `["shop"!=...]` filters joined by AND (NOT over a comma list)
  - `Trees with a name or denotation and historic trees in the current view` | union of three clauses
  - `Ekoplaza supermarkets in the Netherlands not offering organic products` | `["name"~"Ekoplaza"]["shop"="supermarket"]["organic"!="yes"]`
  — [zip](https://raw.githubusercontent.com/raphael-sch/OverpassNL/HEAD/dataset/OverpassNL_v1.zip)
- Gold can conflict with the text: `Man-made water wells in Berlin, Germany where the pump isn't manual or a beam pump` is coded as a union of `pump!=manual` and `pump:type!=beam_pump` (NOT A OR NOT B), unlike the Transilien row — [zip](https://raw.githubusercontent.com/raphael-sch/OverpassNL/HEAD/dataset/OverpassNL_v1.zip)
- A multi-turn extension (MTO, Findings of ACL 2026) exists; paper only — [MTO](https://aclanthology.org/2026.findings-acl.36/)

**3. ATIS and Advising SQL (opened)**
- The text2sql-data collection holds ATIS (5,280 questions, 947 distinct SQL) and Advising (4,387 questions, 205 distinct SQL). Own count, gold SQL containing OR: ATIS 272, Advising 543; OR together with AND: 263 and 543; NOT / <> : 219 and 410. Geography, IMDB, Yelp and Restaurants have no OR — [text2sql-data](https://github.com/jkkummerfeld/text2sql-data), [atis.json](https://raw.githubusercontent.com/jkkummerfeld/text2sql-data/HEAD/data/atis.json), [advising.json](https://raw.githubusercontent.com/jkkummerfeld/text2sql-data/HEAD/data/advising.json)
- Verbatim ATIS: `give me the flights from city_name1 to city_name0 on saturday or sunday on airline_code0`; `i'd like a one way ticket from city_name1 to city_name0 either wednesday evening or thursday morning`; `show me all the airline_code0 flights leaving or arriving at city_name0 between arrival_time1 and arrival_time0 in the afternoon`. The last has gold `WHERE ( ( arrival ... ) OR ( departure ... ) ) AND FLIGHTalias0.AIRLINE_CODE = "airline_code0"` — [atis.json](https://raw.githubusercontent.com/jkkummerfeld/text2sql-data/HEAD/data/atis.json)
- Verbatim Advising: `For Fall and Winter electives , are there any offerings that are considered upper level ?` with gold `( SEMESTER = "FA" OR SEMESTER = "WN" ...`, i.e. spoken "and" means OR; `What courses are required for the major but not in the department0 department ?` — [advising.json](https://raw.githubusercontent.com/jkkummerfeld/text2sql-data/HEAD/data/advising.json)
- Caution: Advising SQL adds OR that the user never said (topic matched in DESCRIPTION OR NAME), e.g. `Of all the topic0 courses , show me those worth credit0 credits .` — [advising.json](https://raw.githubusercontent.com/jkkummerfeld/text2sql-data/HEAD/data/advising.json). So the Advising count above overstates logical ORs.

**4. KQA Pro (opened: validation, 11,797 rows)**
- Questions are generated from templates with a program (KoPL) and SPARQL, then paraphrased by crowdworkers and quality-checked — [paper](https://arxiv.org/pdf/2007.03875)
- Own count in validation: `And` step in 2,981, `Or` step in 496, both in 41, a `!=` filter in 319 — [val.json](https://huggingface.co/datasets/drt/kqa_pro/resolve/main/val.json). Mirror licence: MIT — [HF](https://huggingface.co/datasets/drt/kqa_pro)
- Verbatim: `How many Ohio counties occupy under 7500000 square km or partly include Redding?` with program `FindAll, FilterNum(area < 7500000 km2), FilterConcept(county of Ohio), Find(Redding), Relate(partially contains), FilterConcept(county of Ohio), Or, Count`. `Which film has its number of episodes not equal to 160 and has the title Little Women?` with two filtered branches joined by `And` — [val.json](https://huggingface.co/datasets/drt/kqa_pro/resolve/main/val.json)
- Paraphrase errors flip operators: `How many Grammy Awards (USA) was record producer David Foster nominated for?` and `How many sountrack album were published before 1995, that are derivative works of Alfie (the one that was nominated for Golden Globe Award for Best Screenplay) ?` both have gold `Or` — [val.json](https://huggingface.co/datasets/drt/kqa_pro/resolve/main/val.json)
- Many `And` steps only identify an entity, e.g. `What was the cost of  The Maltese Falcon (the one that received National Film Registry)?` — [val.json](https://huggingface.co/datasets/drt/kqa_pro/resolve/main/val.json)

**5. LLM logical-query benchmark of "Inference-Time Logical Reasoning" (ITLR, ACL 2025 short; paper only)**
- 32 templates cover all three-term combinations, for example `t1 AND t2 OR NOT t3`; Llama3-70b wrote 960 questions per the BEIR-based part (30 per template) and 100 per template in the synthetic part — [paper](https://arxiv.org/pdf/2503.17860)
- Verbatim question and logical query: `What are the risk factors for pancreatic cancer, excluding those related to MRSA in swine farms, or what are the benefits of cruciferous compounds in cancer prevention?` → `("Risk factors for pancreatic cancer" AND NOT "MRSA in swine farms") OR "Benefits of cruciferous compounds in cancer prevention"` — [paper](https://arxiv.org/pdf/2503.17860)

**6. QUEST+Variants and LIMIT+**
- QUEST+Variants (EMNLP 2025): companion queries share atomic conditions and differ in connective; templates then an LLM paraphrase; 6,162 train / 2,295 val / 11,854 test — [LogiCoL paper](https://arxiv.org/html/2505.19588v1). The data link is a Google Drive folder — [LogiCoL README](https://github.com/yanzhen4/LogiCoL). Not opened. Fields per a converter README: `queries`, `operators`, `documents`, `nl_query` — [README](https://github.com/informagi/Complex-Set-Compositional-IR/tree/main/code/data_generation_utils)
- LIMIT+ (SIGIR 2026; opened): 700 queries, 100 for each QUEST template, gold computed exactly — [paper](https://arxiv.org/pdf/2605.03824), [queries](https://raw.githubusercontent.com/informagi/Complex-Set-Compositional-IR/HEAD/code/data_generation_utils/limit_plus/limit_data/limit_quest_queries.jsonl). Wording is fixed: `Who likes Pictionary and also likes Chemistry but not Daydreaming?`

**7. BREAK / QDMR (opened: validation logical-forms, 7,719 rows)**
- Each question has ordered `return ...` steps and an operator per step — [HF](https://huggingface.co/datasets/allenai/break_data) (HF card licence: unknown)
- Own count: union 278, discard 225, intersection 204; but unions whose question has "or" are only 50 (19 of them from Spider), and 166 of 225 discards are from the visual sets CLEVR / NLVR2 — [HF](https://huggingface.co/datasets/allenai/break_data)
- Verbatim: `flights from la guardia or jfk to cleveland` → `return flights ;return #1 from  la guardia ;return #1 from  jfk ;return #2 ,  #3 ;return #4 to cleveland`. `Find the first name and age of students who have a dog but do not have a cat as a pet.` → `... return #1 where #2 is  dog ;return #1 where #2 is  not  cat ;return #1 of  both #3 and  #4 ...` — [HF](https://huggingface.co/datasets/allenai/break_data)
- Union also encodes "show two columns" (`names of #5, locations of #5`), so the operator label alone is not a logical OR — [HF](https://huggingface.co/datasets/allenai/break_data)

**8. ComLQ (AAAI 2026; opened)**
- 2,909 queries, 14 structure types, GPT-4o with structure-guided prompts, then checked by three annotators — [paper](https://arxiv.org/abs/2511.12004), [dataset.zip](https://raw.githubusercontent.com/xgl-git/ComLQR-main/main/dataset.zip). No licence file in the 5-file repository — [repository](https://github.com/xgl-git/ComLQR-main)
- A row is only `_id, text, answer, type`; sub-conditions are not annotated. Own count: 2in 278, 3in 271, 3i 267, 2u 258, ip 240, 2p 227, 2i 207, up 193, 3p 189, 1p 176, inp 173, pi 168, pin 140, pni 122 — [dataset.zip](https://raw.githubusercontent.com/xgl-git/ComLQR-main/main/dataset.zip)
- Verbatim: `Which languages have been created with an IDE, have been used before the widespread availability of windowing systems, but have never supported graphical interfaces?` (3in); `Find rally events that are either part of the World Rally Championship or are endurance rallies like the Dakar Rally.` (2u)
- Label noise: 32 of 451 union-type queries contain no "or" and several are not disjunctions, e.g. `Which language derived from Classical Arabic currently uses Latin script?`; 110 of 984 negation-type queries contain none of the usual negation words (own count) — [dataset.zip](https://raw.githubusercontent.com/xgl-git/ComLQR-main/main/dataset.zip)

**9. TREC Legal Track 2007 and 2008 (opened)**
- 50 + 45 topics with RequestText, defendant proposal, plaintiff rejoinder and a FinalQuery in Boolean syntax — [2007 topics](https://trec.nist.gov/data/legal/07/topicsL07_v1.zip), [2008 topics](https://trec.nist.gov/data/legal/08/topicsL08_v3.zip)
- Verbatim: `Submit all documents representing or referencing a formal statement by a CEO of a tobacco company describing a company merger or acquisition policy or practice.` | `(CEO OR C.E.O. OR "Chief Executive Officer") AND (merger OR acquisition)`. `All documents that make reference to any public meeting or conference held in Washington, D.C. on the subject of indoor air quality.` | `(meeting OR conference OR event OR symposium) AND (Washington! OR "D.C." OR "District of Columbia") AND (indoor w/5 "air quality")` — [2007 topics](https://trec.nist.gov/data/legal/07/topicsL07_v1.zip)
- At least one 2008 request has a semicolon list (`...including the following: new and/or unclear standards for exports; unclear or unreasonable product labeling ...; overly burdensome testing; ...`). NOT occurs in 3 of 50 final queries in 2007 and 0 of 45 in 2008 (own count) — [2008 topics](https://trec.nist.gov/data/legal/08/topicsL08_v3.zip)
- The Boolean query is described as "an example of what might be negotiated", so it adds synonyms and drops conditions — [2007 guidelines](https://trec-legal.umiacs.umd.edu/oldpage/main07b.html)

**10. AMBROSIA (NeurIPS 2024; not opened)**
- Scope, attachment and vagueness ambiguity; each question has human readings and SQL; 846 databases and 4,242 SQL queries — [abstract](https://arxiv.org/abs/2406.19073). Behind a password printed on the project page; authors ask not to re-upload — [site](https://ambrosia-benchmark.github.io/). Attachment ambiguity (does a modifier cover both conjuncts?) is the relevant part; its scope class concerns quantifiers such as "each" — [paper](https://arxiv.org/pdf/2406.19073)

**11. Regex sets (opened)**
- NL-RX-Turk: 10,000 crowd paraphrases of grammar-generated descriptions, MIT. Own count of gold operators: & in 2,727, | in 3,579, ~ in 1,716, & and | together in 273 — [deep-regex](https://github.com/nicholaslocascio/deep-regex/tree/master/datasets)
- Same surface pattern, different brackets: `lines with the string 'dog' and capital letter or a lower-case letter` → `(((dog)&([A-Za-z])&([A-Z]))|([a-z]))+`; `lines with a capital letter and the string 'dog' or a lower-case letter` → `(.*[A-Z].*)&((dog)|([a-z]))`. And `lines without a letter, number, or character` → `~(A|B|C)` while `Items without a small letter, character or vowel.` → `~(A&B&C)` — [targets](https://raw.githubusercontent.com/nicholaslocascio/deep-regex/HEAD/datasets/NL-RX-Turk/targ.txt)
- StructuredRegex, MIT, human-written: `A string that doesn't start with a lowercase letter and doesn't contain a capital followed by 2 letters.` → `and(not(contain(...)),not(startwith(<low>)))`. `testi` split of 629 rows: or 321, and 273, not 217 (own count) — [repository](https://github.com/xiye17/StructuredRegex)

**12. Other code targets (opened)**
- MQL (email filter language): 30,630 pairs, Apache 2.0, text generated largely by an LLM from 401 detection rules — [card](https://huggingface.co/datasets/sublime-security/mql-benchmark). Test: 359 of 4,326 gold expressions mix and/or; 89 of the 314 full-sentence prompts do (own count). `The sender's profile prevalence is 'new' or 'outlier', or the sender has previously sent malicious or spam messages and has never sent any benign messages.` → `( prevalence in ("new","outlier") or ( any_messages_malicious_or_spam and not any_messages_benign ) )` (shortened). Terse prompts omit most clauses of their gold: `html email without title tag` carries a size check the text never mentions.
- Text-to-ES BirdES test: 1,534 rows, 40 with `should`, 44 with `must_not`, 19 with `should` plus `must`/`filter` (own count); Apache 2.0 — [HF](https://huggingface.co/datasets/Barry1915/Text-to-ES). `What is the website for the schools under the administrations of Mike Larson and Dante Alvarez?` → `should` (text "and", gold OR).
- Spider dev: 1,034 rows, 38 with OR, 77 NOT IN/EXCEPT, 40 INTERSECT, 11 UNION, 0 mixing AND and OR (own count); CC BY-SA 4.0 — [HF](https://huggingface.co/datasets/xlangai/spider)
- Overnight (opened via a mirror of the housing test set, 189 rows, 22 with "or"/"not"): `housing unit at most 800 or 1000 square feet`; a paraphrase that lost its meaning: `housing that are either apartments or houses for rent` with gold "at most 2 housing types" — [mirror](https://raw.githubusercontent.com/jonathanherzig/zero-shot-semantic-parsing/HEAD/fast_align_alignments/input/housing_test.tsv.align)
- NestKGQA (Findings of ACL 2026; paper only): 3,728 questions (2,514 train, 1,214 test) with at least one negated constraint, logical form `JOIN(r, t, neg=...)`, GPT-4o drafts then graduate-student review — [paper](https://aclanthology.org/2026.findings-acl.1132.pdf). Its GitHub URL (midannii/CUCKOO) could not be cloned without login on 2026-11-25.

**13. Systematic-review Boolean data**
- Seed collection: 40 topics in the file, title + search name + expert PubMed query, MIT; 21 contain NOT (own count) — [collection](https://github.com/ielab/sysrev-seed-collection). `Blue light for acne` | `("Acne Vulgaris"[Mesh] OR Acne[tiab] OR ...) AND ("Phototherapy"[Mesh] OR ...) AND (Randomized controlled trial[pt] OR ...) NOT (Animals[Mesh] not (Animals[Mesh] and Humans[Mesh]))`
- CLEF 2018 file: 72 topics with title, original, conceptual and objective query — [CLEF-2018.jsonl](https://raw.githubusercontent.com/ielab/AutoBool/HEAD/data/raw/CLEF-SEED-topics/CLEF-2018.jsonl)
- SR4CS: 1,212 computer-science reviews with their reported Boolean queries, fields extracted by GPT-4.1 Mini; 85% of a checked 10% sample matched by field (paper only) — [paper](https://arxiv.org/pdf/2604.16330), [Zenodo](https://doi.org/10.5281/zenodo.17163932)
- AutoBool: 65,588 topics; its authors state "no single high-quality ground-truth query exists" for this task — [paper](https://arxiv.org/pdf/2602.00005)

**14. Checked and rejected for this purpose**
- Jackal (text-to-JQL): 100,000 pairs, 5K sample opened (4 x 1,250). JQL joins clauses with AND only: 3,101 AND, 0 OR, 0 NOT IN; negation is `is not EMPTY` (654) (own count). `Support-reported, assigned issues` | `labels in ('Reported_by_support_1H25') AND assignee is not EMPTY` — [repository](https://github.com/EliasLumer/Jackal-Text-to-JQL-Benchmark-LLMs). No licence file in the repository.
- BoolQuestions (opened MS MARCO eval): only a one-word `question_type` (and / or / not) with passages; GPT-4 written; 2,409 questions in all after filtering. "And" questions are just more specific questions: `What might happen if symptoms of strep throat don't improve after several days of antibiotic treatment?` — [HF](https://huggingface.co/datasets/ustc-zhangzm/BoolQuestions) (CC BY-SA 3.0), [paper](https://arxiv.org/pdf/2411.12235)
- TOPv2 (opened test, 38,785): intents and slots; repeated slots stand for lists; no AND/OR node. `If I have any reminders set for Saturday or Sunday, please cancel them.` marks two DATE_TIME slots with "or" left as plain text; avoidance is a slot type (`PATH_AVOID`). 331 utterances contain or/not/except/without (own count) — [HF](https://huggingface.co/datasets/WillHeld/top_v2)
- LC-QuAD 2.0 (opened test, 3,052 rows in the mirror): 0 UNION, 0 MINUS / NOT EXISTS / != in the SPARQL (own count) — [HF mirror](https://huggingface.co/datasets/s-nlp/lc_quad2)
- GrailQA and similar sets lean to positive and calculation constraints, according to the NestKGQA authors — [paper](https://aclanthology.org/2026.findings-acl.1132.pdf). GrailQA and ComplexWebQuestions files were not opened (their HF loaders point at external file hosts); ComplexWebQuestions questions were seen only through BREAK.
- RoMQA (constraint clusters from Wikidata): the README's data link returned 404 on 2026-11-25; repository licence CC BY-NC 4.0 — [README](https://github.com/facebookresearch/romqa)
- `0xarnav/search-query-decomposition` (MIT, 1,051 rows, opened): sub-queries broaden the search, they are not clauses — [HF](https://huggingface.co/datasets/0xarnav/search-query-decomposition)
- IMPULS (Apache 2.0, opened): 100 expert queries + 682 synthetic, project-search text to flat filters, mainly Catalan/Spanish/English; the schema has no operator — [HF](https://huggingface.co/datasets/SIRIS-Lab/impuls-query-parsing)
- ComplexBench: 1,150 writing instructions with And / Chain / Selection composition, no OR, not search (paper only) — [paper](https://arxiv.org/html/2407.03978v3)

### Inferences
- "Gold" in all paraphrase-based sets (QUEST, KQA Pro, NL-RX, Overnight, ComLQ) is the template; the human or LLM wording sometimes no longer says it. Every reused row needs a quick human check of "does the text say this?".
- StrategyQA was not opened. Its decompositions are reasoning steps for yes/no questions rather than filters, so it was not pursued (background knowledge, not sourced here).

### Gaps
- Data licences are unclear for QUEST (repo says code and models), OverpassNL, ComLQ, Jackal, text2sql-data (README not conclusive) and BREAK.
- No public dataset was found with gold clause trees for real typed catalogue-search queries. No e-commerce or faceted set with gold OR/NOT was found; QueryNER (segmentation only) appeared in search and was not opened.
- StrategyQA, GrailQA, full ComplexWebQuestions, QUEST+Variants, AMBROSIA, NestKGQA, RoMQA, SR4CS and the AutoBool topic set were not opened.

## Which contain implicit operators, comma or semicolon lists, mixed AND/OR without brackets, and negation?

### Takeaway
Comma lists and implicit AND are well covered by QUEST; mixed AND/OR and "and that means OR" by OverpassNL, ATIS and Advising. Semicolon lists are essentially absent everywhere (0 rows in QUEST, 15 in OverpassNL, one long list in TREC Legal 2008).

### Cited Findings
- QUEST, all splits (own count): 562 of 1,001 AND queries contain none of "and / also / both" (implicit AND); 302 of 892 exclusion queries contain no "not" or "n't" (they use "non-", "excluding", "without"-style wording or lost it); 289 of 482 three-way OR queries contain a comma; 35 of 986 OR queries contain no "or" at all; 8 OR queries are worded with "and" — [train](https://storage.googleapis.com/gresearch/quest/train.jsonl), [val](https://storage.googleapis.com/gresearch/quest/val.jsonl), [test](https://storage.googleapis.com/gresearch/quest/test.jsonl)
- Implicit OR by comma in QUEST: `Flora of Martinique, Grenada, Barbados.`, `Barbets,Birds described in 1965, Endemic birds of Zambia`, `Flora of Djibouti, Flora of the Line Islands, Flora of Niue` (all gold OR) — [test.jsonl and train.jsonl](https://storage.googleapis.com/gresearch/quest/test.jsonl)
- A comma list meaning AND in QUEST: `Endemic flora of the United States, Washington (state), but not from British Columbia` — [train.jsonl](https://storage.googleapis.com/gresearch/quest/train.jsonl)
- "And" meaning OR: QUEST `Finnish television and animated films` (gold OR); Advising `For Fall and Winter electives` (OR); BirdES `Mike Larson and Dante Alvarez` (should); OverpassNL `Tracks without a type and paths shorter than 200 meters` (union) — [QUEST](https://storage.googleapis.com/gresearch/quest/train.jsonl), [Advising](https://raw.githubusercontent.com/jkkummerfeld/text2sql-data/HEAD/data/advising.json), [BirdES](https://huggingface.co/datasets/Barry1915/Text-to-ES), [OverpassNL](https://raw.githubusercontent.com/raphael-sch/OverpassNL/HEAD/dataset/OverpassNL_v1.zip)
- Shared head or trailing condition over an OR: QUEST `Dutch or Swiss war films, or war films from 1945`; paper Table 1 `Animals from Cuba or Jamaica that are extinct` (A or B); OverpassNL `Recycling or waste disposal sites that are partially underground` — [QUEST paper](https://arxiv.org/pdf/2305.11694), [OverpassNL](https://raw.githubusercontent.com/raphael-sch/OverpassNL/HEAD/dataset/OverpassNL_v1.zip)
- Mixed AND/OR without brackets, own counts: OverpassNL 281 requests with both words; ATIS 263 and Advising 543 (the latter inflated) SQL forms; KQA Pro validation 41; MQL test 359; NL-RX 273 (contradictory gold); BirdES 19; Spider dev 0; QUEST 0; LIMIT+ 0; Jackal 0 — sources as above
- NOT with a list: OverpassNL `Social facilities in current view that aren't assisted living facilities, group homes or care homes` → one `!~"(assisted_living|group_home|care_home)"` — [zip](https://raw.githubusercontent.com/raphael-sch/OverpassNL/HEAD/dataset/OverpassNL_v1.zip)

### Inferences
- "X, Y; Z" lists with semicolons must be written by hand; no set supplies them.
- QUEST flattens shared heads into full conditions, so a scorer must accept "Dutch war films" built from "Dutch or Swiss war films". Comparing operators and condition count is easy; comparing condition text needs fuzzy or human matching.
- Rows where the text truly has two readings (NL-RX mixed, "isn't manual or a beam pump") should be scored as "either accepted" or used to test whether the system asks or flags.

### Gaps
- Counts are word-based; they were not checked by hand for every row.

## What published accuracy do LLM systems reach, and with which metric?

### Takeaway
Only one directly relevant number was found: human judges accepted 85-87% of Llama3-70b's natural-language-to-Boolean rewrites, and the printed errors are exactly operator and scope errors. Other figures mix clause structure with vocabulary mapping and cannot be read as clause accuracy.

### Cited Findings
- Llama3-70b rewriting LLM-written questions to logical queries: 87.29% (NFCorpus), 86.25% (SciFact), 85.1% (ArguAna), judged by human annotators for faithfulness — [ITLR paper, Table 6](https://arxiv.org/pdf/2503.17860)
- Its printed errors: "not specifically focused on cancer prevention or targeted towards men" became `(NOT ... OR NOT ...)`; "neurology and oncology" became an unbracketed OR/AND chain; a condition outside the NOT was pulled inside — [ITLR paper](https://arxiv.org/pdf/2503.17860)
- OrLog (2026) decomposes QUEST queries with an LLM and one example; the authors say that without ground-truth translations "it is difficult to quantify translation accuracy" and report only a manual look at a sample — [OrLog](https://arxiv.org/pdf/2601.23085). With that pipeline Qwen-2.5-7B reaches nDCG@5 0.870 on QUEST and 0.920 on LIMIT+ when re-ranking curated candidates (GPT-Oss-120B without decomposition: 0.889 and 0.970) — [SIGIR 2026 reproduction](https://arxiv.org/pdf/2605.03824). This is ranking quality, not parsing accuracy.
- Retrieval on QUEST: best first-stage Recall@100 about 0.42; on LIMIT+ the strongest QUEST method falls below 0.02 while lexical search reaches about 0.96 — [SIGIR 2026 reproduction](https://arxiv.org/pdf/2605.03824). QUEST paper: F1 of the best baseline 0.092 on A∩B, 0.086 on A∩B∩C, 0.122 on A∩B\C, 0.282 on A∪B, 0.192 overall — [QUEST paper, Table 5](https://arxiv.org/pdf/2305.11694)
- OverpassNL: GPT-4 with five retrieved examples gets 23.4% exact match, 40.4% execution accuracy and 53.0 soft execution on development data; fine-tuned ByT5-base 36.7% execution — [paper, Table 2](https://arxiv.org/pdf/2308.16060). Test-set GPT-4 execution accuracy 38.9 and 22.2 on the hard part are from a search summary, not read here.
- KQA Pro: fine-tuned BART to program 90.55% answer accuracy overall, 89.30% on logical questions; human 97.50%; 77.86% on the compositional-generalisation split (2020 models) — [paper, Table 5](https://arxiv.org/pdf/2007.03875)
- Jackal: best model (Gemini 2.5 Pro) 60.3% execution accuracy averaged; 99.3% on literal wording, 86.0% long, 35.7% short, 22.7% paraphrased — [Jackal](https://arxiv.org/html/2509.23579v1). Follow-up with 9 models: 43.4% on short queries; the remaining errors are mainly ambiguity of fields and issue types — [Agentic Jackal](https://arxiv.org/html/2604.09470v1)
- AMBROSIA: best recall of readings 30.7% (Llama3-70B) on ambiguous versus 64.5% on unambiguous questions; GPT-4o 27.1% / 63.4% — [site](https://ambrosia-benchmark.github.io/)
- NestKGQA: fully fine-tuned parsers score F1 below 5 and the authors call negated multi-constraint questions challenging for LLMs — [paper](https://aclanthology.org/2026.findings-acl.1132.pdf)
- LLM-written systematic-review queries: the AutoBool paper gives recall of 10-40% instead of the 80-90% needed — [paper](https://arxiv.org/pdf/2602.00005)
- Text-to-ES Bench: only relative figures on the abstract page (its model beats DeepSeek-R1 by 15.64% on LED) — [ACL 2025](https://aclanthology.org/2025.acl-long.971)

### Inferences
- The Jackal spread (99% literal vs 23% paraphrased, on AND-only queries) shows that execution accuracy measures value lookup more than logic. A clause test should replace condition text with letters (A, B, C) or compare only tree shape.

### Gaps
- No published exact-match accuracy of logical trees (truth-table equivalence) on QUEST or any other search-style set was found.
- No per-operator accuracy for 2025-2026 frontier models on KQA Pro, GrailQA or ATIS was found.

## Which would need the least work to reuse: directly, convert, or borrow only templates?

### Takeaway
Use QUEST directly as the base test, take a hand-checked sample of OverpassNL and ATIS for nested and mixed logic, and write domain sentences from the ITLR and QUEST templates for what no set has (semicolons, depth above three, mixed operators in catalogue wording).

### Cited Findings
- Direct: QUEST (parse `<mark>` and the words between) and LIMIT+ (same format) — [QUEST val](https://storage.googleapis.com/gresearch/quest/val.jsonl), [LIMIT+](https://raw.githubusercontent.com/informagi/Complex-Set-Compositional-IR/HEAD/code/data_generation_utils/limit_plus/limit_data/limit_quest_queries.jsonl)
- Convert: OverpassNL union `( ; )`, difference `-`, `!=` / `!~` to a tree; ATIS / Advising WHERE clause minus join conditions; KQA Pro program is already a postfix tree with explicit And / Or — [OverpassNL](https://github.com/raphael-sch/OverpassNL), [text2sql-data](https://github.com/jkkummerfeld/text2sql-data), [KQA Pro](https://huggingface.co/datasets/drt/kqa_pro)
- Borrow: 32 three-term templates (ITLR), minimal pairs that keep conditions and change the connective (QUEST+Variants), 14 graph structures with definitions and prompts (ComLQ prompts.zip) — [ITLR](https://arxiv.org/pdf/2503.17860), [LogiCoL](https://arxiv.org/html/2505.19588v1), [ComLQ](https://github.com/xgl-git/ComLQR-main)

### Inferences
- Suggested core set, all downloadable without login: (a) QUEST rows with annotator votes and no "Different Meaning" vote (1,659, about 225-267 per template), then a human pass over the OR and exclusion rows; (b) about 100-150 OverpassNL rows picked from the 376 "or + negation" and 281 "and + or" groups, with the code read by a person into a tree; (c) about 30-50 ATIS rows with user-spoken "or" (47 ATIS questions contain the word "or" by own count, against 272 whose SQL contains OR; why the other SQL has OR was not checked).
- Scoring: normalise both trees (De Morgan, flatten nested AND/OR) and compare by truth table over matched conditions; report boundary, operator and scope errors separately. With at most 5-6 conditions a truth table has at most 64 rows.
- The engine's planner is tied to a neuroimaging schema, so QUEST conditions (films, plants) will not map to fields. Testing the planner needs either the text-condition path only, or substituting neuroimaging conditions into QUEST wordings (for example `Finnish detective or thriller, or set in Tallinn, films` → same shape with modality, task and diagnosis). Substitution keeps the human sentence shape and the gold operator.
- TREC Legal is worth 10-20 hand-picked requests for its long "including, but not limited to" lists and the semicolon list; do not use its Booleans as clause gold.

### Gaps
- Conversion effort was not tried; no converter was written.
- No evidence on whether these public sets leak into LLM training data. QUEST, Spider, ATIS and KQA Pro are old enough that this is likely (inference, not sourced).
