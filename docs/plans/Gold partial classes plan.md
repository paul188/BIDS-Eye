# Plan: narrow the partial classes of the gold requests that are too wide

Status on 2026-12-01: plan only. Written for the session that does it. Numbers
are from `benchmarks/demand/gold/requests_truth.json` at main 6c7fa44.

## Why

Each gold request has up to three answer classes: `relevant`, `partially_relevant`
(defined by its `partially_if` criterion) and the rest. Partial labels enter
two scores (`benchmarks/recall/eval_recall.py`):

- **lenient recall**: relevant and partial both count as found;
- **nDCG**: a partial dataset gains 0.5, and the ideal list includes them.

Strict recall, precision, F1 and MAP use `relevant` only.

A partial class is useful when it names a near miss the asker would take:
"pCASL without physiological recordings" for a request for pCASL with
physiological recordings. It is harmful when it names a broad category that
most of a modality falls into. Then lenient recall measures how much of that
category the search returns, not how well it answers the request, and nDCG's
ideal list fills up with it. The gold README already warns that lenient
recall on qp13 "is indicative only".

## The requests to look at

Partial classes by size (requests with at least 15 partial datasets, or more
partial than relevant):

| Request | Relevant | Partial | `partially_if` (short) | First assessment |
|---|---|---|---|---|
| qf18 preprocessed fMRI for ML | 417 | 252 | README says preprocessed but raw only; or only MRIQC, FreeSurfer, fMRIPrep minimal outputs; or a derivatives folder not stated to hold BOLD | **Wide.** MRIQC-only and FreeSurfer-only give an ML user no preprocessed BOLD. But Paul asked for the MRIQC-only rule today (PR #117): ask him before changing it. |
| qf41 EEG with digitised electrodes | 8 | 185 | an electrodes file with template positions or of unstated origin | **Wide.** Template positions are what the asker does not want. Check whether the catalogue can tell template from measured (identical coordinates across subjects); if it can, template → not relevant. |
| qp13 BCI paradigms | 43 | 170 | any other event-related EEG design | **Wide.** Any cognitive ERP experiment. Candidate narrower class: paradigms used in BCI research that are not one of the three (motor execution, error-related potentials). |
| qx05 three or more sessions | 166 | 139 | some but not all subjects have 3 sessions | Near miss, rule-based. Keep. |
| qf07 block-design decoding | 37 | 131 | event-related, or design not stated | **Partly wide.** Event-related is a real near miss; "design not stated" is not a finding about the dataset. Candidate: not stated → unsure. |
| qf25 preprocessed rest fMRI | 127 | 80 | as qf18 | as qf18 |
| qf13 natural images | 64 | 79 | video, non-photographic images, images not stated to be photographs | Near miss. Keep; reworded today (PR #118). |
| qx07 MEG and EEG | 469 | 71 | rule-based | Keep. |
| qf19 videos of people talking | 40 | 69 | video without visible talking, or spoken stories without video | Near miss. Keep. |
| qf32 connectomes, consciousness | 2 | 45 | consciousness study with functional recordings but no matrices | **Decide.** Raw recordings let a user compute matrices, so it may be a real near miss; but it covers every sleep EEG. Candidate: keep disorders of consciousness, anaesthesia and psychedelics; plain sleep studies → not relevant. |
| qf29 simple visual task | 21 | 45 | the same task with fewer than 20 participants | Near miss. Keep. |
| qf11 fMRIPrep | 365 | 31 | – | Keep. |
| qf09, qf27, qp08, qf38, qf36, qf37, qf14, qf33 | 1–4 each | 5–16 | natural near misses | Keep: the partial share is high only because relevant is small. |

The share of partial labels alone is not the test. Use two questions per
request:

1. Would the person who asked (read the `quote` in `requests_gold.yaml`) take
   a dataset of this class as a usable second best?
2. Is the class defined by the request's own constraint being nearly met, or
   by a broad property most datasets of the modality share?

A class that fails either is too wide.

## Steps

### 1. Proposal table for Paul (no tokens)

For each request marked wide or "decide" above: the current `partially_if`,
the proposed wording (or "no partial class"), how many current partial
labels would move and where (to `not_relevant` or `unsure`), and three example
datasets that would move. Show it to Paul before changing anything; the
wording of a criterion is his ruling. Keep his part to this one table.

Options per request, in order of preference:

- **Narrow the wording** to the near miss the asker would take.
- **No partial class** (`partially_if=None`) when no such near miss exists;
  the current partial datasets become `not_relevant`.
- Do not add a scorer flag that hides lenient recall for some requests: it
  hides the problem instead of fixing the label.

### 2. Change the criteria

Criteria live in `benchmarks/demand/gold/pipeline/spec.py` (`add(...)` per
request: `relevant_if`, `partially_if`, and `exact(d)` for rules on recorded
facts). `export_gold.py` writes them to `requests_gold.yaml`. Add a line per
ruling to the "Review rules" section of `benchmarks/demand/gold/README.md`,
as the earlier rulings are.

### 3. Relabel only what moves

- **Rule-decided requests** (qf18, qf25 MRIQC rule; qf41 if the catalogue
  shows template coordinates; qx05): change the `exact` rule; no tokens.
- **Judged requests** (qp13, qf07, qf32): re-judge only the datasets now
  labelled partial for that request, against the new criterion, with
  `benchmarks/demand/gold/full_read/judge_flagged.py --pairs-file <pairs>
  --out <file>` (Claude subscription, Sonnet). About 350 pairs; the full-read
  judging cost about 1,600 input and 390 output tokens per pair. Tell Paul the
  estimate before the run and keep within his window cap.
- A label that moves from partial to not relevant needs no second judge; one
  that moves to relevant does (as in `full_read/decisions.jsonl`).

How relabels enter the gold set: follow "Rebuilding" in the gold README
(`assemble.py`, then `export_gold.py`, run in `benchmarks/demand/work/gold/`).
Trap: `export_gold.py` copies the work folder's scripts over `gold/pipeline/`,
so keep the work copies equal to the tracked ones before rebuilding.

### 4. Check and measure (no tokens)

Rescore the replay of the live search before and after:

```bash
python3 benchmarks/recall/eval_recall.py score \
  benchmarks/demand/gold/full_read/replay_3f65aee.json \
  --truth benchmarks/demand/gold/requests_truth.json --held-out-file <empty file>
```

- Strict recall, precision, F1 and MAP must be **unchanged** on every
  request; if one moves, a `relevant` label changed by mistake.
- Report lenient recall and nDCG per changed request, before and after.

### 5. Pull request

One PR with the criteria, the relabels and the rebuilt gold files. Work in a
worktree of your own: several sessions share the main working tree, and one
fast-forwards it after merges. Commit gold changes only when Paul asks for the
PR.

## Constraints

- Claude subscription only for judging (`claude -p`, as `judge_flagged.py`
  does); no Gemini.
- Do not change `relevant` labels in this work. If a review finds a wrong
  `relevant` label, list it for Paul separately.
- Open questions already with Paul that touch this: qf42 line drawings
  (partial or not relevant).

## Step 1 result: proposal for Paul (2026-12-01)

Counts sort the current partial labels by their stored judge reasons
(regex-assisted, so ±5 per row) and, for qf41, by the electrode files on
OpenNeuro's public S3. Nothing in the gold set is changed. Working files:
`benchmarks/demand/work/gold/partial_classes/` (git-ignored).

Scoring note: the scorer treats `unsure` and `not_relevant` the same (gain 0,
not a hit), so "→ unsure" vs "→ not relevant" changes only the record.

| Request | Now partial | Proposed `partially_if` | Stays partial | Moves | Examples that move |
|---|---|---|---|---|---|
| qf18 preprocessed fMRI for ML | 252 | No preprocessed BOLD here, but something an ML user can use in its place or reach with little work: fMRIPrep's minimal outputs (transforms, confounds), first-level beta or contrast maps, parcellated time series or connectivity matrices; or preprocessed BOLD the README places elsewhere (OSF, figshare, a sibling accession). | ~19 | ~233 → not relevant: MRIQC only 207 (51 by rule), FreeSurfer only 6, masks/anatomy/physio only ~20 | ds000003 (MRIQC only), ds004169 (FreeSurfer + MRIQC), ds004495 (anatomical derivative only) |
| qf25 preprocessed rest fMRI (MELODIC) | 80 | Rest fMRI with fMRIPrep's minimal outputs (transforms and confounds to apply), or preprocessed rest BOLD the README places elsewhere. | ~3 | ~77 → not relevant: MRIQC only ~68, FreeSurfer only 4, analysis maps 2 | ds000133, ds006391, ds005073 (FC matrices, not volumes for MELODIC) |
| qf41 EEG with digitised electrodes | 185 | EEG with per-participant electrodes files whose origin neither text nor files settle (one subject only, unreadable coordinates). Identical coordinates across subjects, or one shared layout file, = template = not relevant. | ~22 | 154 → not relevant (coordinates identical across 4 subjects); 9 → candidate relevant, need second judge | ds002680, ds003458, ds004595 (identical); candidates: ds001971, ds002718, ds003004, ds003739, ds004475, ds004505, ds004917, ds005571, ds007175 |
| qp13 BCI paradigms | 170 | EEG from a BCI study with another paradigm (imagined or inner speech, motor execution, c-VEP, error potentials, neurofeedback); frequency-tagged visual stimulation; or an oddball with attended targets not framed as BCI. Other cognitive ERP experiments are not relevant. | ~18 | ~152 → not relevant | ds003509 (Simon task), ds004771 (N400 reading), ds007096 (ERP CORE N170) |
| qf07 block-design decoding | 131 | The same subjects and sessions with decodable conditions, but the task is event-related (stated, or evident from the events files). | ~33 | ~98 "design not stated" → decided from events.tsv durations (no tokens): long condition blocks → candidate relevant (second judge), short events → stays partial, no events → unsure | ds000224, ds004636, ds006148 |
| qf32 connectomes, consciousness | 45 | A study of such a state that shares region or channel time series, or preprocessed recordings, from which matrices follow directly (as qf31). Raw recordings only are not relevant. | ~4 | ~41 → not relevant | ds005185 (raw sleep PSG), ds003969 (raw meditation EEG), ds001529 (raw mouse BOLD) |

Points for Paul:

1. **qf18/qf25 reverse PR #117.** That ruling made MRIQC-only partial today.
   The proposal makes it not relevant: MRIQC reports give an ML or MELODIC
   user no preprocessed BOLD. Keep #117 or reverse it?
2. **qf32: the plan's earlier candidate ("plain sleep → not relevant") is
   out.** The quote names sleep ("DoC, sleep, or possibly mindfulness
   meditation"). The proposal narrows by what is shared, not by the state.
3. **qf41 and qf07 can add `relevant` labels** (9 measured-electrode
   datasets; block designs found in events files). The plan says not to
   change `relevant` labels in this work: add them here with a second judge,
   or list them for a separate PR?
4. **qp13:** is an attended-target oddball not framed as BCI a near miss
   (proposal) or relevant (it elicits the P300 a BCI classifier uses)?

Token estimate if approved: qf18, qf25, qf41, qf07 by rule or fact file
(no tokens; qf41 needs a fact file like `desc_preproc_bold.json`, built from
the S3 check). qp13 and qf32 re-judged against the new wording: ~215 pairs,
about 345k input and 85k output tokens (Sonnet, subscription). Second
judge for any new `relevant`: ~9 + qf07 finds.

### Paul's rulings (2026-12-02)

1. Reverse PR #117: MRIQC-only (and FreeSurfer-only, masks-only) is not relevant for qf18/qf25.
2. New `relevant` labels (qf41 measured electrodes, qf07 block designs from events files) go to a separate PR with a second judge; this PR changes partial labels only, so strict scores must stay unchanged.
3. qp13: an attended-target oddball not framed as BCI stays partial.
4. Re-judge qp13 and qf32 against the new wording with Sonnet (subscription).

### Done 2026-12-02 (uncommitted, main working tree)

Steps 2–4 done; gold rebuilt. Partial labels: qf18 252→14, qf25 80→1, qf41 185→25,
qp13 170→28, qf07 131→56 (75 → unsure), qf32 45→8. Re-judge used 299k input /
69k output tokens. Strict recall, precision, F1 and MAP unchanged on every request
(replay_3f65aee); only lenient recall and nDCG moved (all requests: lenient 57→59%).
No `relevant` list changed. Unsure pairs 442→518.

For the separate review (would add or change `relevant` labels; not applied):
- qf41, electrodes differ across subjects (measured): ds001971, ds002718, ds003004, ds003739, ds004024, ds004284, ds004475, ds004505, ds004561, ds004917, ds005403, ds005571, ds007175.
- qf41 ds004625 is `relevant` but its electrodes files are identical across 3 subjects (template?).
- qf07, a task in blocks per events files (which task is decoded not checked; now `unsure`): ds000224, ds000232, ds002134, ds002295, ds002672, ds002684, ds003495, ds003545, ds003696, ds003892, ds004169, ds004299, ds004627, ds004636, ds004656, ds004670, ds004956, ds004959, ds005016, ds005047, ds005366, ds005381, ds005704, ds005874, ds006148, ds006319, ds006576, ds006833, ds007116, ds007463.
- qf32 ds005687 and qp13 ds005589: the re-judge said relevant; kept partial.
- qf18 ds007378: fMRIPrep output is at sibling accession ds007384, which the criterion counts as relevant; still partial.
