"""The backend's own database code; the dataset catalogue's tables and engine
come from BIDS-SQL's package `db`.

    tables  the app's own tables (translation cache, query_log, search history)
    worker  database access for code running in a worker thread
"""
