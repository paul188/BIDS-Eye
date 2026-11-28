"""The places a dataset's data is kept, one module each, and how to search them.

  dataset_text.py      the title, description and README its authors wrote
  search_index.py      the stored full-text vectors over that text and more
  papers.py            the papers the dataset names, as far as their text is stored
  participants.py      the rows of its participant list
  dataset_columns.py   its own columns (age_min, n_subjects, …)
  file_metadata.py     its files and their sidecar values

Each module writes SQL conditions on one dataset row (the query's alias) and
knows nothing of what is searched for: the caller passes the words, the
pattern or the column. What a search asks (sex, ages, a scanner) is in
services/uncertain/; how much a match counts is in services/evidence/.
A new place to search is a module here; a new thing to search for uses
these and adds none of its own SQL on the tables.
"""
