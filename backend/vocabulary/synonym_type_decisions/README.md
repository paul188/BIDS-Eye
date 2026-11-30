# How each synonym's type was decided

One file per judge's batch, one line per concept (`column`, `concept`): every synonym of the concept with the
type it was given (SYNONYM_TYPES.md: 0 outdated, 1 exact, 2 abbreviation, 3 misspelling,
4 narrower, 5 broader, 6 related) and the judge's note, or `removed` with the reason.
Decided 2026-11-30 by Claude judges, one name at a time; not yet reviewed by a person.

To change a decision, edit the type in value_mappings.yaml (or
cognitive_atlas_constructs.yaml); these files are the record of the first pass, not
read by any code.
