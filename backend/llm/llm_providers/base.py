"""
backend/llm/llm_providers/base.py
---------------------------------
What every provider adapter shares: the request and result types, what a
model can do, the Provider interface the call loop in llm_client.py talks to,
and small helpers for keys, installed SDKs and schemas sent as instructions.
"""

from __future__ import annotations

import json
import os
from dataclasses import KW_ONLY, dataclass
from typing import Literal, Optional, Protocol, Sequence, Tuple, Type, get_args


class LLMConfigError(Exception):
    """llm_config.yaml (or a call) names something that is not defined."""


ThinkingLevel = Literal["minimal", "low", "medium", "high"]
THINKING_LEVELS: Tuple[str, ...] = get_args(ThinkingLevel)


@dataclass(frozen=True)
class LLMRequest:
    """What the caller wants, independent of the provider that answers."""
    prompt: str
    _: KW_ONLY
    system: Optional[str] = None
    temperature: float = 0.0
    # The most tokens the model may produce, thinking included on models that
    # think. None: no limit is sent and the model's own applies.
    max_tokens: Optional[int] = None
    json_schema: Optional[dict] = None     # the answer must be JSON following this schema
    thinking_level: Optional[ThinkingLevel] = None


@dataclass(frozen=True)
class Usage:
    """Token counts of one call; a count the provider leaves out is 0."""
    input_tokens: int = 0        # cached ones included
    cached_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0


@dataclass(frozen=True)
class LLMResult:
    text: str
    usage: Optional[Usage] = None   # None when the provider reported nothing


@dataclass(frozen=True)
class ModelSpec:
    """What one model can do (the `models` section of llm_config.yaml)."""
    name: str
    provider: str
    temperature: bool = True       # False: the model rejects temperature, it is left out
    seed: bool = False             # True: the provider's seed is sent
    json_schema: str = "prompt"    # "native": enforced by the API; "prompt": an instruction
    thinking: str = "none"         # "level": takes a thinking level; "none": nothing is sent
    max_tokens: Optional[int] = None  # used when neither the tier nor the profile sets one


class Provider(Protocol):
    name: str
    api_key_env: Tuple[str, ...]   # env vars that may hold the key; empty: none needed
    # True: the API refuses a call without a token limit, so each of the
    # provider's models must set max_tokens in llm_config.yaml.
    needs_max_tokens: bool
    native_json_schema: bool       # can a model of it take `json_schema: native`?

    def available(self) -> bool:
        """Can it be called: key configured (if it needs one), SDK installed?"""

    def errors(self) -> Tuple[Type[Exception], ...]:
        """What a call raises when the provider, not the code, fails."""

    def is_transient(self, exc: Exception) -> bool:
        """Is a retry on the same model worth it?"""

    def generate(self, model: ModelSpec, req: LLMRequest, timeout: float) -> LLMResult:
        ...


def installed(module: str) -> bool:
    """Is the SDK an adapter needs installed? (The crawler image has google-genai only.)"""
    import importlib.util
    try:
        return importlib.util.find_spec(module) is not None
    except ImportError:  # the parent package is missing
        return False


def first_env(names: Sequence[str]) -> Optional[str]:
    return next((os.environ[n] for n in names if os.getenv(n)), None)


def schema_instruction(prompt: str, schema: dict) -> str:
    return (f"{prompt}\n\nReturn only a JSON value that follows this JSON Schema, "
            f"no prose, no code fences:\n{json.dumps(schema)}")
