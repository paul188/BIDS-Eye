"""
services/switches.py
--------------------
The environment variables that turn a search feature on or off. Each is
"true" or "false"; unset is off. Any other value stops the backend at startup
(config/settings.py, OnOff), so a typo does not silently mean off.
"""

from __future__ import annotations

from enum import Enum

from config.settings import settings_obj


class Switch(str, Enum):
    """A feature switch; the value is the name of its environment variable."""
    # Text matches also search the text of the papers a dataset names.
    TEXT_SEARCH_PAPERS = "TEXT_SEARCH_PAPERS"
    # Words whose form is decided must match in that form.
    TEXT_SEARCH_EXACT = "TEXT_SEARCH_EXACT"
    # Keep datasets a filter cannot check, after the confirmed results (uncertain/tier.py).
    UNCERTAIN_TIER = "UNCERTAIN_TIER"
    # Keep datasets that do not record the field and give no hint (uncertain/conditions.py).
    UNCERTAIN_POSSIBLE = "UNCERTAIN_POSSIBLE"
    # Name each tsquery once instead of repeating its literal (uncertain/tier.py).
    UNCERTAIN_HOIST_TERMS = "UNCERTAIN_HOIST_TERMS"
    # Let a language model reorder the first results (results/rerank.py).
    RERANK_ENABLED = "RERANK_ENABLED"
    # Hide uncertain-tier results the re-ranker judged not to match (results/rerank.py).
    RERANK_HIDE_UNSURE = "RERANK_HIDE_UNSURE"
    # Let it judge confirmed results too, to reorder them; off: only the uncertain tier's.
    RERANK_CONFIRMED = "RERANK_CONFIRMED"
    # Tell the planning model the senses of a question's ambiguous words
    # (llm/preprocess/prompt_context.py). Off until measured on fresh plans.
    AMBIGUOUS_WORDS_PROMPT = "AMBIGUOUS_WORDS_PROMPT"
    # Answer a repeated question with its stored translation (stores/saved_sql.py).
    INTERPRETATION_CACHE = "INTERPRETATION_CACHE"
    # Show the SQL model example queries (translate/prompt/examples.py). Off: with
    # gemini-2.5-flash they did not help and poor picks broke queries
    # (benchmarks/demand/sql_examples, 2026-12-02); kept for other models.
    SQL_EXAMPLES = "SQL_EXAMPLES"

    def __str__(self) -> str:
        # The value, on every Python version (format() of a str enum changed in 3.11).
        return self.value

    def is_on(self) -> bool:
        """True when the switch is on (settings_obj, read at startup)."""
        return bool(getattr(settings_obj, self.value))
