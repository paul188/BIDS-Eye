# How much recall would a field synonym table add? (2026-11-22)

Question: would an offline table of how neuroimaging writes a concept (synonyms,
narrower terms) give the search more of the right datasets? Measured on the gold
requests (`benchmarks/demand/gold/`) and on the live search log, before building
any table.

## Method

1. Runs: `benchmarks/demand/results/2026-11-17_livemerge{a,b}_4f49468.json`, the
   last full gold runs. A miss = a `relevant` dataset neither run returned.
2. Only the 30 requests decided by judges reading text (`method: judged`) have
   misses a wording change could fix; the structural ones (fMRIPrep version, has
   a paper, sidecar fields) are decided by files.
3. `build_sql.py`: for each miss, does the dataset's `search_tsv` match any text
   query the run's SQL used? Checked on the production database, read-only.
4. Misses that match none of them and have text = "text gap". Their gold judge
   reasons are in `data/gap_cards.txt`.
5. `syn_sets.py`: per request, field terms a table could hold (no dataset or film
   names), restricted to the request's data type through `bids_dataset_facets`.
   Written after reading the misses, so the result is an upper bound.
6. `score.py`: recall and the labels of the datasets the terms add.
7. `live.py` (git-ignored: it quotes live searches): low-result searches in `query_log` (real rows = sub-second
   `asked_at`): datasets reachable only through the other words.

Scripts read and write in the current folder; the outputs are copied to `data/`.

## Results

Misses in the 30 text-judged requests (in both runs): 420.

| Text of the missed dataset | Misses |
|---|---|
| contains a word the search used (missed for another reason) | 99 |
| contains none of them | 299 |
| of those, in requests without any text search (facts only) | 114 |
| = text gap in requests with a text search | 185 |
| no text at all | 22 |

Most text-gap misses name the concept in narrower, more specific words, not in
synonyms: "oddball", "P300" and "MMN" for an ERP paradigm; "single words" and
"lexical decision" for isolated words; "photographs", "ImageNet", "COCO" for
natural images; "Gabor" and "checkerboard" for a simple visual task; "fear
conditioning", "mood", "valence" for emotional state; "movie", "TV episode" for
videos of people talking; "replay" and "reactivation" for memory consolidation.

With the terms in `syn_sets.py` (12 requests):

| | before | after |
|---|---|---|
| text-gap misses recovered | | 109 of 158 |
| recall of those 12 requests (gap misses only) | 31% | 67% |
| mean per-request recall, all 65 scored requests | 67.1% | 73.5% |
| pooled recall, all requests | 82.1% | 83.3% |

Pooled recall barely moves because a few structural requests hold most relevant
datasets (qx06 alone has 633).

Datasets the terms add (without the requests' other conditions, so noise is
overstated): 665 = 128 relevant, 80 partially relevant, 449 not relevant, 8
unsure. Specific terms are clean: natural images 17 relevant / 3 not, simple
visual 13 + 23 partial / 5 not, isolated words 12 + 3 partial / 0 not. Broad
terms are noisy: connectivity 6 / 67 not, language (reading, semantic) for qp06
3 / 192 not, emotional state (affect, arousal, mood) 10 / 49 not.

The 49 gap misses not recovered are mostly README-silent designs (block design
"by convention") or run order (rest before and after a task): no table helps.

Live log: 63 real searches, mostly test searches. The zero-result ones are real
absences (Rasmussen, limbic encephalitis, hypoxia, APT): the other words add
nothing. Where other words add datasets (physical exercise +67, music +28,
anesthesia +15, brain trauma +12), the live search already reaches part of them
through its vocabulary and the model's alternatives; overlap not measured.

## Conclusion

Worth building, aimed at narrower terms (paradigm names, stimulus sets, measures)
more than at synonyms, and kept specific. Cognitive Atlas (tasks per concept)
and the full-text papers are better sources for this than MeSH. A fair test
writes the entries without looking at the misses, then reruns `score.py`.

## Building the table (2026-11-22)

Two tables, both scored by rerunning the stored SQL of the 36 text-judged gold
requests on production (read-only) with the terms added (`rerun.py`; the
baseline reproduces every stored count).

`build_table.py` and `score_table.py` count datasets in the catalogue through
the command in `BIDSEYE_PSQL` (SQL on stdin, tab-separated rows out, read-only;
see `psql()` in `build_table.py`).

1. From Cognitive Atlas and the papers (`papers_extract.py`, `build_table.py`):
   too few relations of the kind the misses need; most paper lists come from one
   paper; co-occurrence gives related topics, not the same thing.
2. From the language model (`keys.py`, `llm_terms.py`, `build_llm_table.py`):
   8,195 keys chosen without the gold misses (Cognitive Atlas names, catalogue
   phrase candidates, paper noun phrases), gemini-2.5-flash at temperature 0,
   key words only; 4,098 keys keep 10,193 terms that 1-90 datasets use.

The first numbers (Atlas + lists: recall 65.8% -> 69.1%) were inflated by a bug
in `rerun.py`: a key that matched one word of a search was ORed onto the whole
search ("graph & phenotype & disease" became "... OR schizophrenia"). Fixed: terms
replace only the matched words, and not inside a longer phrase.

Results with the model table, 36 requests, 891 relevant datasets:

| lookup | recall | precision | new: relevant / partial / read, wrong / never read |
|---|---|---|---|
| baseline | 65.8% | 74.7% | |
| words of the model's searches | 65.8% | 71.0% | 0 / 1 / 11 / 35 |
| + concepts of the question the model did not search | 67.8% | 62.6% | 18 / 21 / 26 / 168 |

Why so little:
- The model searches conjunctions of specific words ("videos & people & talking
  & visible & faces"). The missed datasets lack most of them, so another word for
  one of them does not help; the whole concept needs alternatives, as the
  hand-written sets had (31% -> 67% on 12 requests).
- The model's entries are synonyms more than the instances the misses use:
  "emotional state" -> feelings, affective states, mood states (the misses say
  fear conditioning, mood induction, valence); "natural image" -> photographic
  images only.
- Some searches are restricted to name and short fields (`:AB`), where the other
  words are not written either.
- Generic question words ("classification", "disorder", "questionnaire") bring
  noise. Most new non-relevant hits were never read by a judge, so precision is
  uncertain.

## Alternatives in the pipeline: gold runs (2026-11-23)

Worktree `../Bids-Eye-alternatives` (uncommitted): scan_term_alternatives (prompt
1.3.3), description alternatives may name instances (2.1), both checked against
the catalogue and searched as 'also'. Runs on the server against the live
database: basea/baseb = main ebc6c0a, canda/candb = the change (results/).

| run | recall | R@20 | nDCG@10 | precision | found none |
|---|---|---|---|---|---|
| basea | 67% | 63% | 61% | 64% | 10 |
| baseb | 67% | 65% | 65% | 65% | 8 |
| canda | 71% | 67% | 68% | 61% | 7 |
| candb | 70% | 70% | 70% | 61% | 5 |

Request-runs whose plan used alternatives (54): recall +7.4 points on average
(25 up, 7 down); the other 76: -0.2 (noise; baseline a vs b differ by 4.3
points per request on average). Largest gains: qf32 +50, qx01 +52 (noise?), qf29
+47, qf42 +42, qp07 +30, qp13 +29, qf36 +25, qf31 +19, qf43 +18.

New hits in the change runs, not in either baseline (both runs summed): 501
relevant, 93 partial, 9 unsure, 135 judged not relevant, 433 never read.

Side effect: the model sometimes moves concepts into scan_terms to give them
alternatives ("videos of people talking", and "brain tumor", a diagnosis, in
qf37), and the remaining description gets narrower. Likely taught by the prompt
example "fMRI of pruritus" (a condition as a scan term). qf19, qf37 and one run
of qf18 lost recall that way; qp10 candb and qx06 basea are model variance
(identical SQL in the other runs).

### After the routing fix (candc, candd)

Prompt example "fMRI of pruritus" replaced by "body ownership illusion", plus a
rule that alternatives never change where a term goes. `compare_gold.py`:

| run | recall | R@20 | nDCG@10 | precision | found none |
|---|---|---|---|---|---|
| basea | 67% | 63% | 61% | 64% | 10 |
| baseb | 67% | 65% | 65% | 65% | 8 |
| candc | 70% | 67% | 67% | 61% | 9 |
| candd | 75% | 72% | 71% | 61% | 6 |

Request-runs that used alternatives (48): recall +8.6 points (24 up, 7 down).
Without (82): +3.0 (noise: qx01 and qf27 jump by chance with the same plans).
Fixed: qf19 videos of people talking 8% -> 36%, qf37 tumor segmentation 62% -> 88%.
New loss: qp06 80% -> 7%: "published data descriptor" (a request wish) got
alternatives, and a description with alternatives stays a filter; the baselines'
SQL model had left that line out. New hits (both runs): 815 relevant, 107
partial, 75 unsure, 135 judged not relevant, 465 never read.
