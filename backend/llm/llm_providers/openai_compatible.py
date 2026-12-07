"""
backend/llm/llm_providers/openai_compatible.py
----------------------------------------------
Adapter type `openai_compatible`: any server with the OpenAI chat-completions
API, local (Ollama, vLLM, llama.cpp server, LM Studio) or hosted (OpenAI,
Mistral, ...).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple, Type

from llm_providers.base import (LLMRequest, LLMResult, ModelSpec, Usage,
                                 first_env, installed, schema_instruction)


def _int(value: Any) -> int:
    return value if isinstance(value, int) else 0


class OpenAICompatibleError(Exception):
    """The server answered with an error status."""

    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status


class OpenAICompatibleProvider:
    """POST {base_url}/chat/completions. A local server usually needs no key."""
    needs_max_tokens = False
    native_json_schema = True

    def __init__(self, name: str, base_url: str, api_key_env: Sequence[str] = (),
                 seed: Optional[int] = None):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key_env = tuple(api_key_env)
        self.seed = seed

    def available(self) -> bool:
        has_key = not self.api_key_env or first_env(self.api_key_env) is not None
        return has_key and installed("httpx")

    def errors(self) -> Tuple[Type[Exception], ...]:
        import httpx
        return (OpenAICompatibleError, httpx.TransportError)

    def is_transient(self, exc: Exception) -> bool:
        import httpx
        if isinstance(exc, OpenAICompatibleError):
            return exc.status in (408, 429) or exc.status >= 500
        return isinstance(exc, httpx.TransportError)

    def generate(self, model: ModelSpec, req: LLMRequest, timeout: float) -> LLMResult:
        import httpx
        prompt = req.prompt
        body: dict[str, Any] = {"model": model.name}
        if req.max_tokens is not None:
            body["max_tokens"] = req.max_tokens
        if req.json_schema is not None:
            if model.json_schema == "native":
                body["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": "answer", "schema": req.json_schema}}
            else:
                prompt = schema_instruction(prompt, req.json_schema)
        messages = [{"role": "system", "content": req.system}] if req.system else []
        body["messages"] = messages + [{"role": "user", "content": prompt}]
        if model.temperature:
            body["temperature"] = req.temperature
        if model.seed and self.seed is not None:
            body["seed"] = self.seed
        if req.thinking_level and model.thinking == "level":
            body["reasoning_effort"] = req.thinking_level
        headers = {}
        key = first_env(self.api_key_env) if self.api_key_env else None
        if key:
            headers["Authorization"] = f"Bearer {key}"
        resp = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=headers,
                          timeout=timeout)
        if resp.status_code >= 400:
            raise OpenAICompatibleError(resp.status_code, resp.text)
        try:
            data = resp.json()
            text = data["choices"][0]["message"].get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise OpenAICompatibleError(resp.status_code, f"unreadable answer: {exc}") from exc
        return LLMResult(text, self._usage(data.get("usage")))

    @staticmethod
    def _usage(usage) -> Optional[Usage]:
        if not isinstance(usage, dict):
            return None
        details = usage.get("prompt_tokens_details") or {}
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        return Usage(
            input_tokens=_int(usage.get("prompt_tokens")),
            cached_tokens=_int(details.get("cached_tokens")),
            output_tokens=_int(usage.get("completion_tokens")),
            thinking_tokens=_int(reasoning),
        )
