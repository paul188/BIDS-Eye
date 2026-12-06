"""What the rerank stage passes on: the order every page of a search applies."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel


class RerankOrder(BaseModel):
    """The re-ranker's verdict on the first candidates (search_pipeline/rerank/rerank.py),
    applied by every page (search_pipeline/rank/page_sql.py). Empty: nothing judged."""
    ordered: List[str] = []   # judged 3, 2, 1: first, in this order
    demoted: List[str] = []   # judged 0: last
    hidden: List[str] = []    # judged 0 in the uncertain tier: left out (RERANK_HIDE_UNSURE)

    @property
    def judged(self) -> int:
        """How many candidates the order moved (TextToSQLResult.reranked)."""
        return len(self.ordered) + len(self.demoted)
