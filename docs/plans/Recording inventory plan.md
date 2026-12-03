# Plan: what each participant was recorded with, and for how long

Status on 2026-12-03: step 1 live (#144, #149); step 2 started (table and
its filling on branch recording-duration).

## Goal

The search should understand questions about the recordings of each
participant, and combine them with who the participant is:

- "EEG datasets with at least 10 hours of recording per participant"
- "at least 20 ADHD children who each have a T1 and 30 minutes of resting-state fMRI"
- "64-channel EEG sampled at 1000 Hz or more"
- "participants with 8 or more sessions of MEG"
- "resting-state fMRI runs of at least 10 minutes, TR under 1 s"

Today none of these works. Test on production, 2026-12-02: "EEG datasets with
particularly long recordings for each person" searched the README for "long
recordings" (37 unrelated results), "many sessions per participant" gave odd
chips ("Sessions < 2 NOT"), "dense sampling EEG" matched high-density EEG.
The data to answer them is mostly in the database already (see below); the
search just has no way to ask for it.

## What the database has (production, read-only, 2026-12-02)

`bids_objects` (one row per file, 2.7M) keeps the sidecar values in
`other_entities` on the data file's own row (e.g. `RecordingDuration` on the
`.set`/`.edf`/`.vhdr`).

| Value | Where | Datasets with it |
|---|---|---|
| Recording length (s) | EEG `RecordingDuration` | 312 of 410 |
| | MEG `RecordingDuration` | 53 of 61 |
| | fNIRS `RecordingDuration` | 10 of 24 |
| Channel counts | EEG `EEGChannelCount` | 363 |
| | MEG `MEGChannelCount`, fNIRS `NIRSChannelCount` | 55, 23 |
| EEG reference, cap | `EEGReference`, `CapManufacturer` | 395, 116 |
| fMRI settings | RepetitionTime, EchoTime, SliceTiming, PhaseEncodingDirection, TotalReadoutTime, MultibandAccelerationFactor | 335–957 of 984 |
| fMRI run length | `AcquisitionDuration` / `NumberOfVolumes` | 31 / 9 of 984 (too few) |
| T1/T2 scan length | `AcquisitionDuration` | 47 of 1,156 (too few) |

So EEG, MEG and fNIRS lengths are there. fMRI lengths are not: the number
of volumes sits in each NIfTI header, which the crawler does not read (345k
fMRI NIfTI files; reading them one by one is ruled out, see step 3). Structural scans
(T1w, T2w) have no useful length anywhere; for them the question is whether a
participant has one, and its settings.

Example of what per-participant totals give (EEG, hours per participant):
ds004395 PEERS 364 people, avg 25 h, up to 24 sessions; ds005178 ear-EEG sleep
10 people, avg 101 h; ds005873 SeizeIT2 125 people, avg 93 h; ds005555 BOAS
128 people, avg 16 h (one night).

## What already exists

- `SidecarKey` (`backend/services/schema/value_types.py`): sidecar settings the
  search compares (field strength, scanner, TR, TE, flip angle, sampling
  frequency, multiband, PET tracer). `per_recording=True` ties a setting to
  the recording asked for (the TR of the fMRI runs, not of the field maps).
- `QueryPlan.scan_requirements` (`backend/llm/preprocess/plan.py`), with
  `same_subject` ("the same subject has all of these"). The deterministic
  compiler (`backend/services/translate/participant_query_compiler.py`) does
  not build `same_subject`; it hands it to the SQL model ("per-subject scan
  requirements").
- `ParticipantGroup`: criteria that hold for the same people (diagnosis, sex,
  age, handedness) and `min_subjects`.
- `QueryPlan.min_sessions`: sessions per subject, any recording type.
- Per-dataset summaries of `bids_objects`, refreshed by post_crawl.py
  (`ingest/openneuro-crawler/remote/dataset_facets.py`) and checked at startup
  (PR #133): the place a new summary table belongs.

## Design

### One new table: what each participant has

`bids_subject_recordings`, one row per dataset × subject × session × kind of
recording:

| Column | Meaning |
|---|---|
| dataset_id, subject, session | who and when (session NULL when the dataset has none) |
| datatype, suffix, task | the kind of recording, same codes as `bids_dataset_facets` |
| runs | number of recordings of this kind in this session |
| seconds | their total length; NULL when not known |
| settings | JSON of the values that are the same for all of them (TR, sampling frequency, channel count, …); a value that differs between runs is left out |

About 711k rows today (distinct dataset, subject, session, datatype, suffix,
task in `bids_objects`). Each recording counts once: the `.fdt` next to a
`.set`, or the `.eeg`/`.vmrk` next to a `.vhdr`, carry the same sidecar values
and must not double the length. Group by the BIDS entities (sub, ses, task,
acq, run, …), not by file.

Length per recording, first one known:
1. `RecordingDuration` (EEG, MEG, iEEG, fNIRS)
2. `AcquisitionDuration`
3. volumes × RepetitionTime (fMRI, ASL; volumes from step 3 below)

Filled in `dataset_facets.py` next to the other summaries, and covered by
its `--check` and the startup check.

Linking to `bids_participants`: `participant_id` is `sub-<label>` and
`bids_objects.subject` the label. Check the join on production first
(how many participants match a subject, and the other way round) before
relying on it.

### The plan: recording criteria

A new criterion kind, allowed in two places:

```python
class RecordingCriterion(BaseModel):
    scan_terms: List[str]           # "EEG", "resting state fMRI", "T1w"; resolved by RAG as today
    min_minutes: Optional[float]    # total length per participant
    max_minutes: Optional[float]
    min_runs: Optional[int]
    min_sessions: Optional[int]     # sessions with this recording
    settings: List[MetadataFilter]  # TR < 1, SamplingFrequency >= 1000, EEGChannelCount >= 64
```

- In `ParticipantGroup.criteria`: holds for the same people as the diagnosis
  and age ("20 ADHD children who each have a T1 and 30 min of rest"). Several
  recording criteria in one group all hold for the same participant. This
  replaces `ScanRequirement.same_subject`.
- On its own, when the question names no group ("EEG with 10 h per person"):
  the median participant's total, across all their sessions, must reach the
  amount (decision 1 and 2 below).

Old recorded plans keep working: `same_subject` scan requirements are turned
into a group with recording criteria in a `model_validator(mode="before")`, the
way `_from_flat_fields` does for the old group fields.

### SQL

The compiler builds it, not the SQL model. For a group with recording criteria:

```sql
EXISTS (SELECT 1 FROM ... per participant ...
        GROUP BY subject
        HAVING sum(seconds) FILTER (WHERE <kind>) >= :min
           AND count(DISTINCT session) FILTER (WHERE <kind>) >= :sessions
           AND bool_or(<kind 2>)
        ...)
```

with the person criteria joined from `bids_participants`, and `min_subjects`
as a count over those participants. Settings are compared in
`settings` with the existing `SidecarKey` comparisons. Check timing with
`EXPLAIN ANALYZE` on production; an index on
`(dataset_id, datatype, suffix, task)` is the likely need.

### What the user sees

- A chip per recording criterion: "EEG · ≥ 10 h per participant",
  "T1w + rest fMRI ≥ 30 min · same participants".
- On the result card: the amount found, e.g. "EEG: median 25 h per participant
  (364 participants, up to 24 sessions)".
- Uncertain level when lengths are missing: a dataset with EEG but no
  `RecordingDuration` goes to "probably relevant" with the reason "recording
  length not recorded", not out of the results.

## Steps

### 1. Sidecar settings from the BIDS schema (done on branch sidecar-recording-keys, not committed)

Paul (2026-12-02): no hand-made list of keys; the BIDS schema decides.

- `backend/services/schema/sidecar_fields.py`: every BIDS metadata field
  (bidsschematools, 449 fields) is searchable by its schema type: number
  (with unit), true/false, one of the listed values, or text. Lists and
  objects only as "recorded".
- `sidecar_fields.yaml`: the review of all 309 schema fields with data on
  production plus 89 common non-schema keys: 178 are no search criterion
  (identifiers, pointers, dataset-description fields, free text, MRI physics
  for preprocessing, PET amounts whose unit sits in a separate field), unit
  fixes (SliceThickness is mm in MRI sidecars, the schema's is the microscopy
  one), keys compared on any file, dataset counts per key.
- Planner prompt: a generated list of the ~60 keys with at least 5 datasets.
- Chips: the setting in its unit ("> 10 min", "< 30 ms on fMRI", "7 T"); a
  setting was shown as a second "Modality" chip before.
- `value_types.SidecarKey` keeps only keys with special handling (field
  strength ranges, the two scanner-model spellings, isotopes).

**Speed: `bids_sidecar_values` (branch `sidecar-values-table`, migration
0010).** Checked on production 2026-12-02 (read-only): the results were right
(EEG recordings over 1 h: 102 datasets; PET with plasma data: 17; spinal
cord: 14), but keys without an expression index took 13–32 s, because the
query read all 2.7M file rows. The table has one row per distinct
(dataset, datatype, suffix, task, key, value) for the searchable keys, filled
after each crawl (post_crawl step `sidecar_values`). The SQL rewriter puts it
in place of `bids_objects` in the executed SQL when a subquery compares one
key and a file without the key cannot match; chips, cache and SQL model are
unchanged. On a local copy of 80% of production's files: 120k rows, 17 MB,
37 s to fill; the seven test questions find the same datasets as before, in
4–620 ms instead of 3–18 s.

### 2. Per-participant table and recording criteria (main work)

- [x] Alembic migration: `bids_subject_recordings` + indexes (0011, branch
      `recording-duration`).
- [x] Fill it after each crawl (`services/schema/subject_recordings.py`,
      post_crawl step `recordings`, next to `sidecar_values`): one recording
      counted once, length from RecordingDuration only. Not yet: the
      `settings` column, AcquisitionDuration (for fMRI it is the length of
      one volume in sparse designs, not of the run), `check()` and the
      startup check.
- [x] Check the `participant_id` ↔ `subject` join on production
      (2026-12-03): 67,263 of 84,143 (dataset, subject) pairs have a
      participant row; 2,147 participant_ids lack the `sub-` prefix.
- [ ] `plan.py`: `RecordingCriterion`; group criteria accept it; convert old
      `same_subject` requirements.
- [ ] Compiler: build the per-participant EXISTS; remove the "per-subject scan
      requirements" hand-off to the SQL model.
- [ ] Chips and card text (`services/results/display/`).
- [ ] Uncertain level for missing lengths (`services/uncertain/`).
- [ ] Gold questions in the benchmark: the five in the goal, plus "dense
      sampling EEG" (must not mean high-density) and a within-person
      combination with a diagnosis. Expected answers from read-only SQL on
      production.
- [ ] Benchmark run before and after (model calls: ask Paul about billing).

### 3. fMRI run lengths from MRIQC summaries (one file per dataset)

Paul (2026-12-02): no request per NIfTI file (~380k); OpenNeuro must not be
loaded down for this. Instead, MRIQC's group table, which OpenNeuro already
publishes for 607 datasets (`bids_derivatives`, pipeline mriqc, source
openneuro_derivatives) plus 97 datasets that ship MRIQC output themselves:

    s3://openneuro-derivatives/mriqc/<accession>-mriqc/group_bold.tsv

One row per fMRI run: `bids_name` (sub-01_task-…_run-01_bold), `size_t`
(volumes), `spacing_tr` (TR). Checked for ds000001: 299 volumes × 2.0 s.
Run length = size_t × spacing_tr. One request per dataset, ~700 in total.

- [ ] Crawler: read `group_bold.tsv` when a dataset's MRIQC derivative is new
      or changed (the derivatives step already lists them); match `bids_name`
      to the run's files; store volumes as `NumberOfVolumes` (the BIDS key) on
      the run's rows.
- [ ] Backfill once: ~700 requests, sequential, from the server.
- [ ] The ~270 fMRI datasets without MRIQC keep length unknown, except where
      sidecars give `AcquisitionDuration` / `NumberOfVolumes`; they show as
      "probably relevant, run length not recorded".
- [ ] Diffusion directions: not now. If wanted later, one `.bval` per dataset
      and acquisition (they are the same across subjects), a few hundred
      requests, not 26k.
- [ ] Gold questions: "resting-state fMRI of at least 10 minutes".

Order: 1 and 2 first (EEG/MEG/fNIRS work fully, fMRI by presence and
settings), 3 after. Each step is its own PR.

Load on OpenNeuro: steps 1 and 2 download nothing new (the crawler already
has every sidecar). Step 3 adds one small file per dataset.

## Decisions (Paul, 2026-12-02)

1. "10 hours of EEG per participant" means the median participant: the
   dataset matches when the median of its participants' totals reaches 10 h.
   The card shows the median.
2. Hours add up across all sessions of a person.
3. No per-file downloads from OpenNeuro; step 3 reads MRIQC's group tables,
   one per dataset.
