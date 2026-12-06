"""The places a dataset's data is kept, one module each, and how to search them.

  dataset_text.py      the title, description and README its authors wrote
  search_index.py      the stored full-text vectors over that text and more
  dataset_columns.py   its own columns (age_min, n_subjects, …)
  rows.py              any table with rows of the dataset (dataset_id); the
                       modules below build on it
  participants.py      the rows of its participant list
  file_metadata.py     its files and their sidecar values
  derivatives.py       the pipeline outputs it ships
  sites.py             where it was recorded, matched to places
  grammar.py           AND / OR / NOT, comparisons and text_match() as trees,
                       shared with the vocabulary and the filter lines
  papers.py            the papers it names, their text and the checked relation

Each module writes SQL conditions on one dataset row (the query's alias) and
knows nothing of what is searched for: the caller passes the words, the
pattern or the column. What a search asks (sex, ages, a scanner) is in
services/uncertain/; how much a match counts is in services/evidence/.
A new place to search is a module here; a new thing to search for uses
these and adds none of its own SQL on the tables. A plain comparison on a
column ("d.age_min >= 18", "p2.sex = 'female'") is the caller's condition,
passed in; how to reach the rows, vectors and JSON keys is written here.
Whole job queries (the card query, the indexing batch) keep their frame
where the job is and take their parts from here.
"""
