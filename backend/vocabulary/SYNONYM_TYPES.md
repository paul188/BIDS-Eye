# Synonym types in value_mappings.yaml

Every synonym of a concept carries `type`, a number that says how the name relates to the
concept. It replaces `weight` (how often the name occurred in paper abstracts, which the
lookup never read).

| type | name | meaning | example |
|---|---|---|---|
| 0 | outdated | the same thing, but an old, rare or historical name | "shaking palsy" for Parkinson's disease |
| 1 | exact | the same thing under another name or wording | "major depression" for major depressive disorder |
| 2 | abbreviation | a short form of the same thing | "MDD", "MRS", "fMRI" |
| 3 | misspelling | a misspelling or odd spelling, kept only so it still matches | "fibromylagia" |
| 4 | narrower | a more specific kind or part of the concept; a dataset with it is still an answer | "exercise-induced asthma" for asthma |
| 5 | broader | a more general thing that includes the concept | "mood disorder" for depression |
| 6 | related | connected but not the same; a dataset with it is not an answer | "chronic widespread pain" for fibromyalgia |

How the lookup should use them (not built yet): 1 and 4 match normally, 0 and 2 only
exactly, 3 matches but is never shown, 5 and 6 never make a match on their own.

Names that do not belong to the concept at all (another concept's name, a dataset id, a
fragment) are removed; each removal is listed in `removed_synonyms.yaml` with the reason.

## How to decide

- Ask: would a person who types this name want datasets of this concept, all of them, and
  only them? Yes → 1 (or 0, 2, 3 by its form). Only some of them → 5. They want something
  more specific that this concept contains → 4. Not this concept, but close → 6.
- A patient or group form ("autistic participants", "PD patients") is 1.
- A name with a qualifier the concept does not have ("early-onset Alzheimer's" under
  Alzheimer's disease) is 4.
- An abbreviation that also means something common elsewhere ("PD", "AD", "MST") is still
  2 here; ambiguity across concepts is handled separately.
- A name for a task's condition, block or stimulus set, not the task ("2-back" under n-back)
  is 4; a name of the ability it measures ("working memory" under n-back) is 5.
- A name of a scan sequence for a scan type (MPRAGE for T1-weighted) is 4.

Decided 2026-11-30 one name at a time by Claude judges with these rules (not by a rule
or script), checked by Claude; to be reviewed by Paul.
