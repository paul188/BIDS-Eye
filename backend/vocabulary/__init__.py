"""The curated vocabulary: the lists in lists/ and the modules that read them.

    concepts/     the concept vocabulary (value_mappings.yaml, reference and
                  Cognitive Atlas lists) and what is read from it: codes,
                  display names, shorthands, senses, related terms, file formats
    lookup/       a question's words resolved to stored values: the metadata
                  retriever, institutions, places
    words/        fixed word lists of a request: filler, describing words,
                  task, pipeline and recording words, BIDS entities
    text_search/  full-text matching: folding, terms, formulas, the text
                  columns searched, word forms
    conditions/   criteria and the SQL conditions built from them: species,
                  cohorts, age groups, join paths, SQL string literals
    vocabulary_lists.py  where lists/ is
"""
