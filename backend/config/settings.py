"""
config/settings.py
------------------
Every environment variable the backend reads, typed, in one object.

    from config.settings import settings_obj
    settings_obj.DAILY_MESSAGE_LIMIT
    settings_obj.rerank.RERANK_CANDIDATES

The environment is read once, when this module is first imported. A value of
the wrong type stops the import, and with it the start of the backend. A test
changes a setting with monkeypatch.setattr(settings_obj, "NAME", value), or
monkeypatch.setattr(settings_obj.rerank, "NAME", value) for one in a group, or
builds its own Settings() after setting the environment.

Read elsewhere: the database connection (METADATA_DB_*) by BIDS-SQL/settings.py;
the model keys and LLM_CONFIG_PATH by backend/llm/; TOPIC_MAX_ALTERNATIVE_MATCHES
by backend/llm/preprocess/settings.py;
the CRAWL_* variables by the crawler.
"""

from __future__ import annotations

from typing import Annotated, Literal, Optional

from pydantic import BeforeValidator, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from security.settings import AuthSettings

# The thinking levels llm_client accepts (llm_client.THINKING_LEVELS; a test
# checks the two agree). Typed here so a wrong value stops the start.
ThinkingLevel = Literal["minimal", "low", "medium", "high"]


def _true_or_false(value: object) -> object:
    if isinstance(value, bool):
        return value
    if value not in ("true", "false"):
        raise ValueError("must be true or false")
    return value == "true"


# A feature switch (services/switches.py): "true" or "false", nothing else, so
# that a typo does not silently mean off.
OnOff = Annotated[bool, BeforeValidator(_true_or_false)]


# Read by every group below: other variables are not an error, and an error
# names the variable without printing its value.
_FROM_ENV = SettingsConfigDict(extra="ignore", hide_input_in_errors=True)


def _empty_is_unset(value: object) -> object:
    return None if value == "" else value


# An optional setting whose variable may be set but empty, e.g. RERANK_THINKING=.
EmptyIsUnset = BeforeValidator(_empty_is_unset)


class SignInSettings(BaseSettings):
    """As read; checked() checks them (security/settings.py).

    Not required here: the crawler imports backend code without them.
    checked() runs when the app is built.
    """
    model_config = _FROM_ENV

    SESSION_SECRET: SecretStr = SecretStr("")
    GITHUB_CLIENT_ID: str = ""
    GITHUB_CLIENT_SECRET: SecretStr = SecretStr("")
    GITHUB_REDIRECT_URI: str = ""
    GITHUB_ORG: str = ""
    ALLOW_ANY_GITHUB_USER: bool = False

    def checked(self) -> AuthSettings:
        """Raises pydantic.ValidationError naming what is missing or contradictory."""
        return AuthSettings.model_validate(self.model_dump())


class SwitchSettings(BaseSettings):
    """The feature switches (services/switches.py, one Switch each)."""
    model_config = _FROM_ENV

    TEXT_SEARCH_PAPERS: OnOff = False
    TEXT_SEARCH_EXACT: OnOff = False
    UNCERTAIN_TIER: OnOff = False
    UNCERTAIN_POSSIBLE: OnOff = False
    UNCERTAIN_HOIST_TERMS: OnOff = False
    RERANK_ENABLED: OnOff = False
    RERANK_HIDE_UNSURE: OnOff = False
    RERANK_CONFIRMED: OnOff = False
    SAVED_SQL: OnOff = False
    SQL_EXAMPLES: OnOff = False
    FILTER_REFS: OnOff = False


class RerankSettings(BaseSettings):
    """search_pipeline/rerank/rerank.py; RERANK_ENABLED is a switch."""
    model_config = _FROM_ENV

    # Comma-separated, tried in order; empty: the profile in llm_config.yaml.
    RERANK_MODEL: str = ""
    # Empty for none.
    RERANK_THINKING: Annotated[Optional[ThinkingLevel], EmptyIsUnset] = None
    RERANK_CANDIDATES: int = 40
    RERANK_BATCH: int = 20
    RERANK_TIMEOUT_SECONDS: float = 20


class QueryGuardSettings(BaseSettings):
    """Limits on generated SQL (services/query_guard.py)."""
    model_config = _FROM_ENV

    # Unset: 3 × the largest table's row estimate.
    SEARCH_MAX_PLAN_ROWS: Annotated[Optional[float], EmptyIsUnset] = None
    SEARCH_STATEMENT_TIMEOUT: str = "120s"
    SEARCH_WORK_MEM: str = "32MB"
    SEARCH_TEMP_FILE_LIMIT: str = "1GB"
    SEARCH_RANKED_PAGE_TIMEOUT: str = "25s"
    SEARCH_MAX_CONCURRENT: int = 2
    SEARCH_SLOT_WAIT_SECONDS: float = 30


class Settings(BaseSettings):
    model_config = _FROM_ENV

    # Each group reads its own variables, under the same names as before.
    sign_in: SignInSettings = Field(default_factory=SignInSettings)
    switches: SwitchSettings = Field(default_factory=SwitchSettings)
    rerank: RerankSettings = Field(default_factory=RerankSettings)
    query_guard: QueryGuardSettings = Field(default_factory=QueryGuardSettings)

    # ── Access ────────────────────────────────────────────────────────────────
    # The one other origin that may call the API; unset or * means none.
    FRONTEND_URL: str = ""
    # Search without signing in, under the guests' rate limits
    # (security/middleware.py, GUEST_API_PATHS).
    GUEST_SEARCH: OnOff = False

    # ── Rate limits (security/rate_limits.py) ─────────────────────────────────
    # Searches per user per UTC day.
    DAILY_MESSAGE_LIMIT: int = 20
    # Comma-separated GitHub logins exempt from the daily cap.
    ADMIN_GITHUB_LOGINS: str = ""
    # Searches per UTC day for all guests together (each guest also has
    # DAILY_MESSAGE_LIMIT, counted by address).
    GUEST_DAILY_SEARCH_LIMIT_ALL: int = 300

    # ── Logging (observability/request_log.py) ────────────────────────────────
    LOG_FORMAT: Literal["text", "json"] = "text"

    # ── Language models (which model: backend/llm/llm_config.yaml) ────────────
    # Seconds the whole translation may take (search_pipeline/compile/text_to_sql.py).
    PIPELINE_DEADLINE_SECONDS: float = 80
    DATASET_DESCRIPTION_MODEL: str = "gemini-2.5-flash"
    README_PROFILE_MODEL: str = "gemini-3.8-flash"
    # Empty for none.
    README_PROFILE_THINKING: Annotated[Optional[ThinkingLevel], EmptyIsUnset] = None

    # ── Search ────────────────────────────────────────────────────────────────
    # Conditions per dataset that may be unconfirmed (services/uncertain/tier.py).
    UNCERTAIN_MAX_UNSURE: int = 1
    # Drop values the catalogue does not hold (search_pipeline/compile/value_check.py).
    CATALOGUE_VALUE_CHECK: bool = True

    # ── Other ─────────────────────────────────────────────────────────────────
    # The name index's database back-check (search_pipeline/compile/text_to_sql.py).
    DATABASE_URL: Annotated[Optional[str], EmptyIsUnset] = None
    # Run the crawler in this process (in_process_crawler.py).
    RUN_CRAWLER_IN_PROCESS: bool = False

    @property
    def admin_logins(self) -> frozenset[str]:
        return frozenset(u.strip() for u in self.ADMIN_GITHUB_LOGINS.split(",") if u.strip())


settings_obj = Settings()
