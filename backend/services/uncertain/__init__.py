"""The uncertain tier: datasets a filter cannot check, shown after the confirmed results.

  tier.py        the entry: gives each condition of the generated SQL a state per dataset
  classify.py    the evidence a condition can have, by kind: text, age, diagnosis,
                 sex, scanner, patient count
  conditions.py  ClauseEvidence (one condition, its evidence in the order it
                 counts) and what the parts share
  text.py        weaker forms of a text search
  fields/        the fields a dataset may not record, one folder each (age,
                 sex, scanner; diagnosis one file); age, diagnosis and sex
                 described the same way (fields/base.py)

The kinds of evidence are in services/evidence/, one file per strength,
shared with the reasons of confirmed results (search_pipeline/present/match_reasons.py). A
kind holds what it is about (the missing words, the sex a text names) and
writes its SQL and card text from that; the kinds of one field are in that
field's evidence.py here. The SQL on the data itself (the README, the participant
list, the file metadata, …) comes from services/sources/, one module per place.

Applied by translate/sql_rewriter.py. search_pipeline/present/chips.py reads the asked
ages, sex and scanner values with the same functions for its chips.
"""
