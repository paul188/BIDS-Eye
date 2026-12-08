# Plan: one name per institution, through ROR

Status on 2026-12-02: steps 1 and 2 done on branch `local-ror-registry` (not
merged, not deployed). Steps 3–5 open.

## The problem

Scan files name their institution in many spellings. `bids_datasets.institutions`
keeps them as written, so one place has several entries:

- `Beijing Normal University`, `BeiJing_Normal_University`, `Beijing_Normal_Universtiy_0C7E54`
- `Univ. of Oxford`, `University of Oxford`
- codes: `NIH_FMRIF`, `SC3T`, `NYU - CBI`, `MIT`

The goal is one ROR id (Research Organization Registry, ror.org) per institution,
so that "datasets from Princeton" finds every spelling.

`bids_datasets.institutions` stays as written: it is what the files say. The
grouping lives in `bids_site_places` (raw name → ROR id, institution, city,
region, country).

## Where the names come from

`bids_dataset_sites` holds every institution name found for a dataset:

| source | where from | distinct names | matched by online ROR (today) |
|---|---|---|---|
| `dicom` | scan sidecars, `InstitutionName` (copied from `bids_datasets.institutions`) | 830 | 326 (39%) |
| `ethics_board` | `dataset_description.json` | 396 | 199 (50%) |
| `paper_affiliation` | OpenAlex, with a ROR id already | 551 | 546 (99%) |

The scan names are the hard part. The numbers below are about them: 830 names,
1,575 (dataset, name) pairs. Counted read-only on production, 2026-12-02.

## Step 1: match locally against a copy of ROR (done, branch `local-ror-registry`)

Revived from the 2026-11-30 work (`origin/wip/local-ror-places-2026-11-30`):

- `bids_ror_names` (migration 0015): every name, label, alias and acronym of
  every active ROR organisation, from ROR's monthly dump (Zenodo, CC0).
  `remote/ror_registry.py` loads it.
- `remote/site_places.match_all()` matches every site name again on each run:
  1. a ROR id the site already has (paper affiliations);
  2. `backend/vocabulary/lists/site_aliases.yaml`: about 60 hand-checked codes
     (`NIH_FMRIF`, `SC3T`, `NeuroSpin`, `MIT`), each with a reason;
  3. the name of exactly one organisation: the whole name, else a comma part
     of two words or more.
- Both sides go through `institution_index.normalize()`, the same key a
  question gets. So the crawler and the search agree on spellings.
- New today: `clean_name()` removes what scanners add (hex ids, `3T`,
  broken encoding `UniversitÃ¤t`, `Universitaet`, `Univ.`). Placeholders
  (`anon`, `deleted_by_bidsonym`) match nothing.
- New today: a one-word name shorter than 5 letters matches only through the
  YAML. ROR lists `USC` as an alias of the University of the Sunshine Coast;
  the scanner sites that say USC are in Los Angeles.

Measured on the 830 scan names, against ROR v2.16 (2026-11-19):

| | names | pairs |
|---|---|---|
| online ROR (what production has) | 326 | 643 (41%) |
| local copy + YAML + cleaning | 296 | 776 (49%) |
| — through the YAML | 80 | 327 |
| — through an exact name | 216 | 449 |
| local, or the old online match kept | 424 | 1,006 (64%) |
| still unmatched | 406 | 569 |

Cleaning alone adds little (5 names). The YAML adds the most per entry.

Where local and online disagree (8 names), local is better or more precise:
`Mc_Connell_Brain_Imaging_Centre` online went to UBC in Vancouver, locally to
the McConnell centre in Montreal. `CHIBA_UNIV_HOSPITAL` goes to the hospital,
not the university.

## Step 2: check the old online matches before keeping them (done)

`match_all()` keeps the old online match when no local rule matches (128
names, 230 pairs). Some of these were wrong:

- `UCSB Brain Imaging Center`, `dartmouth_brain_imaging_center` → "Imaging Center"
- `Nortwestern_University` → "Eastern University"
- `Paul Sabatier University` → "RK University"
- `Royal Holloway University` → "Royal Ottawa Mental Health Centre"

Now an old match is kept only if the ROR name shares a word with the raw name
that says which place it is (`shares_a_word`: generic words like university,
institute, center don't count, and neither do words many places share like
royal, general, western, cancer). Otherwise it becomes `ror_id ''`.

Names are also split at ` - ` now, so `Princeton_University_-_Neuroscience_Institute`
finds Princeton University instead of keeping the generic "Neuroscience
Institute".

The check dropped some right matches too (`NIH Clinical Center`, `Penn State
SLEIC`, `Deutsches_Primatenzentrum_GmbH`); those and a few wrong ones went into
`site_aliases.yaml` (11 entries).

Result on the 830 scan names:

| | names | pairs |
|---|---|---|
| matched locally (exact name or YAML) | 323 | 848 |
| old online match kept after the check | 84 | 127 |
| old online match dropped (all 18 checked by hand: wrong) | 18 | 32 |
| unmatched | 405 | 568 |

So 975 of 1,575 pairs (62%) have a ROR id, against 643 (41%) on production
now, and the known wrong ones are gone.

## Step 3: grow the YAML from the unmatched list

405 names (568 pairs) match nothing. The top 50 cover about a third of the
pairs. Frequent ones: `Institute of Psychology` (9, ambiguous), `BIC` (6,
ambiguous), `Universite_d_aix_Marseille` (6), `Scannexus` (5), `CNI` (4),
`Fondation_Campus_Biotech_Geneva` (4), `CHUV` (3), `MGH 7T` (3).

- [ ] Add the clear ones to `site_aliases.yaml`, each with its reason (other
      sites of the dataset, authors, README).
- [ ] Leave ambiguous codes out. A wrong place is worse than none.

## Step 4: search by ROR id

Today `backend/vocabulary/institution_index.py` matches a question against the
raw strings of `bids_datasets.institutions`, with typo and word-order rules.

- [ ] Resolve the institution in a question to ROR id(s) through
      `bids_site_places` (its `institution` names), then find datasets through
      `bids_dataset_sites`. All spellings of a matched site come along.
- [ ] Keep the raw-string matching as the fallback for names with no ROR id.
- [ ] Measure on the gold questions that name an institution, before and after.

## Step 5: deploy (needs Paul's OK)

- [ ] Back up `bids_site_places`.
- [ ] Run migration 0015, load the ROR release (`python -m remote.ror_registry`),
      then `post_crawl.py --all --only places`.
- [ ] Compare the counts with the table above.
- [ ] A new ROR release comes about once a month: decide whether post_crawl
      loads it, or a monthly job.
