"""
backend/llm/llm_providers/anthropic.py
--------------------------------------
Adapter type `anthropic`: Claude models through the anthropic SDK.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple, Type

from llm_providers.base import (LLMConfigError, LLMRequest, LLMResult, ModelSpec, Usage,
                                 first_env, installed, schema_instruction)


class AnthropicProvider:
    name = "anthropic"
    needs_max_tokens = True
    native_json_schema = False     # the schema always goes in as an instruction

    def __init__(self, api_key_env: Sequence[str]):
        self.api_key_env = tuple(api_key_env)

    def available(self) -> bool:
        return first_env(self.api_key_env) is not None and installed("anthropic")

    def errors(self) -> Tuple[Type[Exception], ...]:
        # anthropic wraps timeouts and broken connections in APIConnectionError.
        import anthropic
        return (anthropic.APIError,)

    def is_transient(self, exc: Exception) -> bool:
        import anthropic
        if isinstance(exc, (
            anthropic.RateLimitError,
            anthropic.InternalServerError,
            anthropic.APIConnectionError,   # covers APITimeoutError
        )):
            return True
        overloaded = getattr(anthropic, "OverloadedError", None)
        if overloaded is not None and isinstance(exc, overloaded):
            return True
        if isinstance(exc, anthropic.APIStatusError):
            return int(getattr(exc, "status_code", 0)) >= 500
        return False

    def generate(self, model: ModelSpec, req: LLMRequest, timeout: float) -> LLMResult:
        import anthropic
        if req.max_tokens is None:  # parse_config makes every Anthropic model set one
            raise LLMConfigError(f"{model.name}: the Anthropic API needs max_tokens")
        prompt = req.prompt
        if req.json_schema is not None:
            prompt = schema_instruction(prompt, req.json_schema)
        # The loop does the retrying; the SDK's own retries would hide time from the deadline.
        client = anthropic.Anthropic(api_key=first_env(self.api_key_env),
                                     timeout=timeout, max_retries=0)
        kwargs: dict[str, Any] = {
            "model": model.name,
            "max_tokens": req.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if req.system:
            kwargs["system"] = req.system
        if model.temperature:
            kwargs["temperature"] = req.temperature
        resp = client.messages.create(**kwargs)
        text = next((b.text for b in resp.content if b.type == "text"), "")
        return LLMResult(text, self._usage(resp))

    @staticmethod
    def _usage(resp) -> Optional[Usage]:
        usage = getattr(resp, "usage", None)
        if usage is None:
            return None
        # Anthropic reports uncached, cache-read and cache-write input apart.
        uncached = getattr(usage, "input_tokens", None) or 0
        cache_read = getattr(usage, "cache_read_input_tokens", None) or 0
        cache_write = getattr(usage, "cache_creation_input_tokens", None) or 0
        return Usage(
            input_tokens=uncached + cache_read + cache_write,
            cached_tokens=cache_read,
            output_tokens=getattr(usage, "output_tokens", None) or 0,
        )
