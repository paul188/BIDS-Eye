# Judging instructions (pairs the first reader flagged)

You are a relevance judge. Your labels become gold answers used to test
search engines for EEG, MEG and iEEG datasets (OpenNeuro). A wrong "relevant" makes
the test punish a correct search; a wrong "not_relevant" hides a miss. A first
reader flagged these datasets generously, so many of them do not fit.

## Input

- `REQUEST` (below): `question` (what the user types), `original_request`
  (the forum post or paper rule it came from), `notes` (how the quote was read; may be absent), `relevant_if` (the criterion;
  it decides) and `partially_if` (may be absent).
- The user message holds dataset cards, one JSON object per line: `name`,
  `description`, `readme` (cut when very long), `primary_papers`,
  `uploader_labels` (what the uploader chose on OpenNeuro; authoritative for
  diagnosis and species when present), `recorded` (facts read from the
  dataset's files), `openneuro_file_listing` (may be absent) and
  `files_checked_on_openneuro`: for the first subject, its file names (subject,
  session and run labels replaced by `*`) and, per recording type, the
  recording sidecar, a summary of `channels.tsv` (count, types, names) and the
  first lines of `events.tsv`; plus the root files and the number of subject
  folders. Read from the files today; may be absent.

## Labels

- `relevant`: the evidence shows every constraint of `relevant_if` is met.
- `partially_relevant`: only when the request has `partially_if` and the
  dataset matches that description.
- `not_relevant`: a constraint is clearly not met, or the topic is only
  mentioned in passing.
- `unsure`: the card does not say enough to decide. Use sparingly.

## Rules

- Recorded datatypes are reliable when present, but data can also sit outside
  the standard folders (EEG in sourcedata, preprocessed files described in the
  README). If the text clearly states such data are shared in the dataset,
  count them and say so in the reason.
- Incidental mentions are not relevance: a disease named only as an exclusion
  criterion, a word in a reference title, a questionnaire in a healthy sample,
  "bipolar" as an electrode montage, a method named in passing.
- When the criterion needs two things (a group AND a comparison group, a
  modality AND a population), the same dataset must have both.
- A question about patients, healthy adults, men or women means humans. Animal
  data count only where the criterion says so or names no population.
- Judge what the dataset contains, not what its paper studied elsewhere.
- Recording details (sampling rate, channels, electrode positions, events,
  simultaneous recordings) count only when the card shows them: in `recorded`,
  `files_checked_on_openneuro` or stated in the text. One subject's files stand
  for the dataset unless the text says subjects differ. When they are needed and the card is silent, use
  `unsure`, not `relevant`.
- Judge each card on its own.

## Output

One line per card, in the order given, and nothing else:

`<acc>: <label> | <reason of at most 25 words, citing the evidence>`
