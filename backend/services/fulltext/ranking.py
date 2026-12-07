"""
services/fulltext/ranking.py
----------------------------
The text rank of a result: SQL for ts_rank_cd over the stored vectors, for
the tsqueries of a RankQuery (contracts/rank_query.py).
"""

from __future__ import annotations

from typing import Optional

from contracts.rank_query import RankQuery, is_safe_tsquery
from services.fulltext import vectors
from services.fulltext.vectors import EXACT_FTS_COLUMN, EXACT_TS_CONFIG, FTS_COLUMN, TS_CONFIG
from services.sources import search_index

# How much a match counts, by where it is. The search vectors give each part
# of a dataset a Postgres weight label (setweight, see fulltext/vectors.py);
# ts_rank_cd scores a label by its weight here.
TS_WEIGHT_NAME = 1.0           # label A: the dataset's name
TS_WEIGHT_SHORT_FIELDS = 0.6   # label B: short fields, incl. conditions the README says were studied
TS_WEIGHT_LLM_PROFILE = 0.4    # label C: the language model's profile of the README
TS_WEIGHT_README = 0.05        # label D: README text, and paper text when that is on

TS_WEIGHT_BY_LABEL = {
    "A": TS_WEIGHT_NAME,
    "B": TS_WEIGHT_SHORT_FIELDS,
    "C": TS_WEIGHT_LLM_PROFILE,
    "D": TS_WEIGHT_README,
}
# ts_rank_cd's weights argument: one array in the order D, C, B, A.
TS_RANK_WEIGHTS = "{" + ", ".join(str(TS_WEIGHT_BY_LABEL[label]) for label in "DCBA") + "}"
# ts_rank_cd's normalization argument, a Postgres bit mask. 0 leaves the rank
# as it is; 32 divides it by itself + 1, which puts it in 0..1, the range RAG
# scores use.
TS_RANK_NORMALIZATION_NONE = 0
TS_RANK_NORMALIZATION_RANK_PLUS_ONE = 32

# Some searches get other words added: "dead people" also searches
# "post-mortem | ex vivo", written text_match('post-mortem | ex vivo', 'also').
# Whether a dataset has only those other words, not the user's own, is a
# column of its own (other_words_only_expression), not part of its rank:
# where such datasets go is for the ranker to say (search_pipeline/rank/rankers.py).
OTHER_WORDS_COLUMN = "other_words_only"


def rank_expression(alias: str, rank: Optional[RankQuery]) -> Optional[str]:
    """SQL for the text rank of the dataset row *alias*; None without a rank.

    0..1; with both parts the raw ranks are added before scaling, as one
    query over one vector would have done.
    """
    if rank is None:
        return None
    stemmed, exact = rank.stemmed, rank.exact
    if exact and not vectors.exact_enabled():
        exact = None
    if stemmed and not exact:
        return ts_rank_cd_expression(alias, stemmed)
    if exact and not stemmed:
        return ts_rank_cd_expression(alias, exact, EXACT_FTS_COLUMN, EXACT_TS_CONFIG)
    if not stemmed or not exact:
        return None
    raw = (search_index.rank(alias, stemmed, TS_RANK_WEIGHTS, TS_RANK_NORMALIZATION_NONE) + " + "
           + search_index.rank(alias, exact, TS_RANK_WEIGHTS, TS_RANK_NORMALIZATION_NONE,
                               EXACT_FTS_COLUMN, EXACT_TS_CONFIG))
    # TS_RANK_NORMALIZATION_RANK_PLUS_ONE, applied to the sum.
    return f"(({raw}) / (({raw}) + 1))"


def other_words_only_expression(alias: str, rank: Optional[RankQuery]) -> Optional[str]:
    """SQL that is true for a dataset row *alias* that matches only the
    words a search was widened with ('also'), not the search as the user
    wrote it. None when the search was not widened or has no text rank."""
    if rank is None or not rank.alternative or rank_expression(alias, rank) is None:
        return None
    return f"({search_index.matches(alias, rank.alternative)}) IS NOT TRUE"


def ts_rank_cd_expression(alias: str, rank_tsquery: str, column: str = FTS_COLUMN,
                          config: str = TS_CONFIG) -> str:
    """SQL expression for the 0..1 text rank of the dataset row *alias*.

    *config*: TS_CONFIG for search_tsv, EXACT_TS_CONFIG for search_tsv_exact.
    """
    if not is_safe_tsquery(rank_tsquery):
        raise ValueError("unsafe rank tsquery")
    if config not in (TS_CONFIG, EXACT_TS_CONFIG):
        raise ValueError("unknown text search configuration")
    return search_index.rank(alias, rank_tsquery, TS_RANK_WEIGHTS, TS_RANK_NORMALIZATION_RANK_PLUS_ONE,
                             column, config)
