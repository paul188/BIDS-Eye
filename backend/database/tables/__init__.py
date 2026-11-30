"""The app's own tables, next to the dataset catalogue in the same database.
They have nothing to do with each other; importing this package registers
all of them with Base.metadata.

    translation_cache  questions seen before and their SQL, reused
    query_log          every search that was run, anonymous
    search_history     the searches of users who asked for them to be kept

Only search_history holds something about a user, and only for users who
turned on "Remember my searches and search results". Everything else is
anonymous: no logins, no e-mail addresses, no per-user counts (the rate limits
count in memory, security/rate_limits.py). The tables users, message_usage and
user_queries were removed in November 2026 for the site's privacy notice
(frontend/src/components/CookieBanner.vue), which describes both.
"""

from database.tables import query_log, search_history, translation_cache

MODULES = (translation_cache, query_log, search_history)
