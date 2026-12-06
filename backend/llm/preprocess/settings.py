"""The environment variables preprocessing reads, typed, in one object.

    from .settings import settings_obj
    settings_obj.TOPIC_MAX_ALTERNATIVE_MATCHES

Read once, when this module is first imported; a value of the wrong type
stops the import. Its own object, not backend/config/settings.py: this
package also runs outside the backend (benchmarks, scripts), as BIDS-SQL
does with its settings.py. A test changes a setting with
monkeypatch.setattr(settings_obj, "NAME", value).
"""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class PreprocessSettings(BaseSettings):
    # Other variables are not an error; an error does not print the value.
    model_config = SettingsConfigDict(extra="ignore", hide_input_in_errors=True)

    # An alternative from the language model that more datasets match is too
    # broad (topics.py). 90 is about 5% of the 1,721 datasets of 2026-11.
    TOPIC_MAX_ALTERNATIVE_MATCHES: int = 90


settings_obj = PreprocessSettings()
