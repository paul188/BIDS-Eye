"""The data one stage of a search passes to the next (STAGES.md).

  understand  question            → preprocess.plan.CheckedPlan
  resolve     CheckedPlan         → preprocess.plan.AugmentedQueryPlan
                                    (codes and scores: contracts.resolve)
  compile     AugmentedQueryPlan  → contracts.translation.TextToSQLResult
  retrieve    TextToSQLResult     → services.stores.open_searches.OpenSearch
  rank/rerank OpenSearch          → contracts.rerank.RerankOrder (in OpenSearch.rerank)
  present     rows                → contracts.results.QueryResponse

A module here imports no stage, so every stage can import it.
"""
