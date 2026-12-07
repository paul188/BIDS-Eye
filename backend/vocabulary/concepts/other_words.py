"""
other_words.py
--------------
Other words for a search word that is neither a code nor a shorthand
("spine": "spinal cord", "vertebrae"), from the other_words section of
value_mappings.yaml.

The language model also proposes other words per search word, but not every
time: "spine fMRI" got none and "spine fmri" got "spinal cord" (live,
2026-12-03). The listed ones are searched every time
(backend/llm/preprocess/understand/topics.py).
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Dict, List

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _listing() -> Dict[str, List[str]]:
    import yaml
    try:
        from vocabulary.concepts.yaml_to_llamaindex import other_words_db
    except (ImportError, OSError, yaml.YAMLError) as exc:
        log.warning("curated vocabulary not available (%s); no listed other words", exc)
        return {}
    return {str(word).strip().lower(): [str(other).strip() for other in others or [] if str(other).strip()]
            for word, others in other_words_db.items()}


def listed(word: str) -> List[str]:
    """The listed other words for *word* (case ignored); [] when it has no entry."""
    return list(_listing().get((word or "").strip().lower(), []))
