# Gold requests for "X or related diseases"

"alzheimers or related diseases" returned 24 datasets on the live site on
2026-12-02, plain "alzheimers" 26: the word "related" was searched instead of
widening the disease to its relatives. These six written requests check the
fix (backend/vocabulary/concepts/related_terms.py): each names a disease and asks for
the related ones.

| Request | Relevant codes (chosen by hand) | What a too-wide search adds |
|---|---|---|
| qr01 alzheimers or related diseases | AD, FTD, MCI, PD-MCI | plain Parkinson's, ALS |
| qr02 depression and similar disorders | depression, MDD, unipolar, bipolar | schizophrenia, ADHD, autism |
| qr03 Parkinson's and related movement disorders | PD, de novo PD, PD-MCI, synucleinopathy, dystonia | dementias, MS |
| qr04 dyslexia or similar learning disorders | dyslexia, dyscalculia, spelling deficits | ADHD, autism |
| qr05 schizophrenia and related disorders | the psychotic disorders (bipolar partial) | anxiety, eating, personality disorders |
| qr06 ALS and related motor neuron diseases | ALS, motor neuron disease | Parkinson's, AD, MS |

qr05 checks the psychosis group (value_mappings.yaml psychotic_disorders,
added 2026-12-02): before it, schizophrenia's nearest parent was every
psychiatric disorder.

## Files

| File | What |
|---|---|
| `requests.yaml` | Questions and their codes; also the `--queries` file of `eval_recall.py run` |
| `facts.sql` | Read-only query on the production database: the coded diagnoses per dataset |
| `facts.jsonl` | Its output, 2026-12-02 (1,723 datasets) |
| `build_truth.py` | `requests.yaml` + `facts.jsonl` → `truth.json` (format of `../requests_truth.json`) |

## Running

```bash
python3 benchmarks/recall/eval_recall.py run --queries benchmarks/demand/gold/related/requests.yaml \
  --split all --out <run.json> --label <commits>
python3 benchmarks/recall/eval_recall.py score <run.json> \
  --truth benchmarks/demand/gold/related/truth.json --held-out-file <empty file>
```

## Limits

- Only coded diagnoses decide. A dataset that says the disease only in its
  text is unread for the request and counts neither way; recall is over the
  datasets that record a code.
- Not real requests, and the line between "related" and "not related" is a
  judgement (bipolar for schizophrenia is partial). Review the codes in
  `requests.yaml` before trusting a score.
