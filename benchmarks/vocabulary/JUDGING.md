# How the expected codes were judged

Each test case is one term as the planner hands it to the vocabulary lookup: a
**diagnosis** term ("ADHD", "type 2 diabetes") or a **scan** term ("fMRI", "flanker
task"). A scan term is looked up in three columns at once: datatype, suffix and task.

For each column the judge sorts codes into three lists:

| list | meaning | the test |
|---|---|---|
| `must` | A dataset with this code is what a person asking for the term wants. | The lookup has to return it. |
| `may` | Acceptable but not needed: a broader code, or a code the term implies without naming it. | Not checked. |
| `must_not` | A dataset with this code is not what the person wants. | The lookup must not return it. |

A code in none of the lists is unjudged: reported, never counted.

## Rules

1. **Same thing, other words → must.** Synonyms, abbreviations, spelling variants,
   singular/plural, the patient form ("autistic participants" → autism).
2. **Narrower → must.** A subtype or variant of what was asked: "epilepsy" → focal
   epilepsy; "go/no-go" → each go/no-go variant; "resting state" → eyes-open and
   eyes-closed rest.
3. **Broader → may.** "focal epilepsy" → epilepsy; "2-back" → working memory (general).
4. **Related but different → must_not.** Type 1 for type 2 diabetes; a symptom for a
   disease ("pain" is not fibromyalgia); Parkinson's for "palsy"; a different task that
   shares words ("face task" is not "face–name memory" unless faces are the point).
5. **Implied, not named → may.** "BOLD" implies datatype functional MRI; "T1w" implies
   anatomical MRI. The lookup may return these; it does not have to.
6. **Words that name no specific thing → nothing.** "task", "task-based", "derivatives",
   "patients": no code is `must`; every code returned for them is `must_not` unless
   rule 5 applies ("task fMRI" → functional MRI is `may`).
7. **Column fit.** A scan term only gets `must` in the column where it is a name: "fMRI"
   is a datatype and a suffix, not a task; "n-back" is a task, not a suffix.
8. **Broad terms** ("memory task", "auditory"), which return dozens of codes: `must` holds
   the codes clearly central to the term (at most about ten), `must_not` the returned codes
   that clearly do not fit; the rest stays unjudged.
9. **Codes must exist** in `backend/vocabulary/lists/value_mappings.yaml` or
   `reference_vocabulary.yaml` (official MeSH / Cognitive Atlas names) for that column.

## Who judged

Drafted by Claude on 2026-11-30 (four parallel judges with these rules, spot-checked).
**Not yet reviewed by a person.** Until Paul has reviewed them, a failing case can be a
wrong expectation as well as a wrong lookup.
