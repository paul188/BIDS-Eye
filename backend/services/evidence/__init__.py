"""Evidence: why a dataset does or does not match one part of a search.

A search like "children under 3 with epilepsy" is split into conditions
("age under 3", "epilepsy"). For each condition and each dataset we ask:
how do we know this dataset fits? Each possible answer is one
PieceOfEvidence. For example, "epilepsy" might be:

  - in the participant list (a "diagnosis" column says "epilepsy")
  - in the dataset's title or README
  - only in a paper linked to the dataset
  - not recorded anywhere

Every piece of evidence has:

  - a source:   where it was found (participant list, README, paper, ...)
  - a strength: how sure we are (see below)
  - sql():      the SQL that picks out the datasets it applies to
  - a reason:   the sentence shown on the result card

The four strengths, from best to worst:

  confirmed     the condition holds exactly as asked
  probable      something close holds (e.g. the word is only in a paper)
  possible      the dataset does not record it, so we cannot tell
  contradicted  the dataset records it, and the value does not fit

Files:

  base.py          PieceOfEvidence, Source and Strength
  confirmed.py     confirmed evidence; one per OR branch of the condition
  probable.py      probable evidence
  possible.py      possible evidence (field not recorded)
  contradicted.py  contradicted evidence (field recorded with other values)
  branches.py      reads the confirmed evidence out of a condition's SQL

How the pieces add up (the bigger two live in services/uncertain/conditions.py):

  PieceOfEvidence  one way one condition can be met
  ClauseEvidence   one condition and all its pieces, in order. The first
                   piece that applies to a dataset decides its strength.
  QueryEvidence    all conditions together. A dataset is only as strong as
                   its weakest condition.

Who uses this package:

  - search_pipeline/present/match_reasons.py, to explain on a card why a result
    matched (one ConfirmedEvidence per OR branch)
  - services/uncertain/, to decide how close a non-matching dataset comes
"""
