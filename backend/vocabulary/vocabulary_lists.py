"""Where the hand-kept vocabulary lists are: backend/vocabulary/lists/.

Every module that reads a list builds its path from LISTS_DIR, so the folder
is named in one place.
"""
from __future__ import annotations

from pathlib import Path

LISTS_DIR = Path(__file__).resolve().parent / "lists"
