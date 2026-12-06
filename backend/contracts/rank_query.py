"""What the compile stage passes on for the text rank: the tsqueries of a
search, checked safe to inline into SQL. Kept with a translation (as JSON,
rank_to_json) and with every page of it (services/stores/open_searches.py)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Dict, Optional

from vocabulary.text_search.text_sources import NAME_WEIGHT, SHORT_WEIGHTS

# The weight letters a query string can carry (services/fulltext/tsquery.py).
LABEL_LETTERS = "".join(sorted(set(SHORT_WEIGHTS + NAME_WEIGHT)))
_SAFE_TSQUERY_RE = re.compile(rf"^[a-z0-9 &|()<>:{LABEL_LETTERS}-]+$")


def is_safe_tsquery(query: Optional[str]) -> bool:
    """True if *query* was built by services/fulltext/tsquery.py and can be inlined into SQL."""
    return bool(query) and _SAFE_TSQUERY_RE.match(query or "") is not None


@dataclass(frozen=True)
class RankQuery:
    """The tsqueries that rank a result by its text; each is None when absent.

    stemmed      ranks on search_tsv
    exact        ranks the words with decided forms on search_tsv_exact
    alternative  the search as the user wrote it, when alternative words
                 ('also') widen it: a dataset that matches only the
                 alternative words does not match this one
                 (other_words_only_expression)
    """
    stemmed: Optional[str] = None
    exact: Optional[str] = None
    alternative: Optional[str] = None

    def __post_init__(self) -> None:
        # Each part is inlined into SQL (rank_expression).
        for part in fields(self):
            query = getattr(self, part.name)
            if query is not None and not is_safe_tsquery(query):
                raise ValueError(f"unsafe {part.name} tsquery")

    def without_alternative(self) -> RankQuery:
        """The same ranking without the alternative part: every match ranks alike."""
        return replace(self, alternative=None)


def rank_to_json(rank: Optional[RankQuery]) -> Optional[Dict[str, Optional[str]]]:
    return asdict(rank) if rank is not None else None


def rank_from_json(data: Any) -> Optional[RankQuery]:
    """The RankQuery that rank_to_json wrote; None for anything else.

    A part that is not a safe tsquery is dropped, as the stored JSON is read
    back into SQL.
    """
    if not isinstance(data, dict):
        return None
    parts = {part.name: data.get(part.name) for part in fields(RankQuery)}
    safe = {name: query for name, query in parts.items() if isinstance(query, str) and is_safe_tsquery(query)}
    return RankQuery(**safe) if safe.get("stemmed") or safe.get("exact") else None
