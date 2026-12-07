"""
backend/llm/llm_providers/gemini.py
-----------------------------------
Adapter type `gemini`: Google's models through the google-genai SDK.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple, Type

from llm_providers.base import (LLMRequest, LLMResult, ModelSpec, Usage,
                                 first_env, installed, schema_instruction)


def _without_defaults(node: Any) -> Any:
    """The schema without `default` keywords: Gemini's responseJsonSchema accepts
    a subset of JSON Schema that leaves them out (Pydantic emits them)."""
    if isinstance(node, dict):
        return {k: _without_defaults(v) for k, v in node.items() if k != "default"}
    if isinstance(node, list):
        return [_without_defaults(v) for v in node]
    return node


class GeminiProvider:
    name = "gemini"
    needs_max_tokens = False
    native_json_schema = True

    def __init__(self, api_key_env: Sequence[str], seed: Optional[int] = None):
        self.api_key_env = tuple(api_key_env)
        self.seed = seed

    def available(self) -> bool:
        return first_env(self.api_key_env) is not None and installed("google.genai")

    def errors(self) -> Tuple[Type[Exception], ...]:
        # google-genai raises httpx's own errors for timeouts and broken connections.
        import httpx
        from google.genai import errors as genai_errors
        return (genai_errors.APIError, genai_errors.UnknownApiResponseError, httpx.TransportError)

    def is_transient(self, exc: Exception) -> bool:
        """5xx (UNAVAILABLE, INTERNAL, DEADLINE_EXCEEDED), 408, 429
        (RESOURCE_EXHAUSTED), a timeout or a broken connection."""
        import httpx
        from google.genai import errors as genai_errors
        if isinstance(exc, genai_errors.ServerError):
            return True
        if isinstance(exc, genai_errors.APIError):
            return exc.code in (408, 429)
        return isinstance(exc, httpx.TransportError)

    def generate(self, model: ModelSpec, req: LLMRequest, timeout: float) -> LLMResult:
        from google import genai
        from google.genai import types
        prompt = req.prompt
        extra: dict[str, Any] = {}
        if req.json_schema is not None:
            if model.json_schema == "native":
                extra["response_mime_type"] = "application/json"
                extra["response_json_schema"] = _without_defaults(req.json_schema)
            else:
                prompt = schema_instruction(prompt, req.json_schema)
        if req.max_tokens is not None:
            extra["max_output_tokens"] = req.max_tokens
        if req.thinking_level and model.thinking == "level":
            extra["thinking_config"] = types.ThinkingConfig(thinking_level=req.thinking_level.upper())
        if model.seed and self.seed is not None:
            extra["seed"] = self.seed
        cfg = types.GenerateContentConfig(
            system_instruction=req.system or None,
            temperature=req.temperature if model.temperature else None,
            **extra,
        )
        client = genai.Client(api_key=first_env(self.api_key_env),
                              http_options=types.HttpOptions(timeout=int(timeout * 1000)))
        resp = client.models.generate_content(model=model.name, contents=prompt, config=cfg)
        return LLMResult(resp.text or "", self._usage(resp))

    @staticmethod
    def _usage(resp) -> Optional[Usage]:
        meta = getattr(resp, "usage_metadata", None)
        if meta is None:
            return None
        # A count that does not apply is None or missing (no cache, no thinking).
        return Usage(
            input_tokens=getattr(meta, "prompt_token_count", None) or 0,
            cached_tokens=getattr(meta, "cached_content_token_count", None) or 0,
            output_tokens=getattr(meta, "candidates_token_count", None) or 0,
            thinking_tokens=getattr(meta, "thoughts_token_count", None) or 0,
        )
