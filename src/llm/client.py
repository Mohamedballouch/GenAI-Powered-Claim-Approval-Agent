"""Unified LLM client factory supporting multiple providers.

Supported providers:
- openai        — OpenAI API (gpt-4o-mini, gpt-4o, …)
- bedrock       — AWS Bedrock Converse API (Claude, Titan, Mistral, …)
- groq          — Groq Cloud (Llama, Mixtral, …) — OpenAI-compatible, multi-key rotation
- openrouter    — OpenRouter (any model) — OpenAI-compatible
- anthropic     — Anthropic Claude (claude-3.5-sonnet, …)
- gemini        — Google Gemini (gemini-2.0-flash, …)
- azure_openai  — Azure OpenAI Service
- ollama        — Local Ollama instance — OpenAI-compatible
"""

from __future__ import annotations

import itertools
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


# ── Lightweight response wrapper ────────────────────────────────────────────

@dataclass
class LLMResponse:
    """Normalised response from any provider."""

    content: str
    prompt_tokens: int
    completion_tokens: int


# ── OpenAI-compatible client (OpenAI / Groq / OpenRouter / Ollama) ──────────

class OpenAICompatibleClient:
    """Wraps the ``openai`` SDK; works with any OpenAI-compatible endpoint."""

    def __init__(self, api_key: str, base_url: str | None = None):
        from openai import OpenAI

        kwargs: dict[str, Any] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 800,
        json_mode: bool = False,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = dict(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        response = self.client.chat.completions.create(**kwargs)

        return LLMResponse(
            content=response.choices[0].message.content,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
        )


# ── Groq client with multi-key rotation on 429 ─────────────────────────────

class GroqRotatingClient:
    """Groq client that cycles through API keys on rate-limit (429) errors."""

    def __init__(self, api_keys: list[str]):
        if not api_keys:
            raise ValueError("At least one Groq API key is required")
        self._keys = api_keys
        self._cycle = itertools.cycle(api_keys)
        self._current_key = next(self._cycle)
        self._base_url = "https://api.groq.com/openai/v1"

    def _make_client(self, key: str):
        from openai import OpenAI
        return OpenAI(api_key=key, base_url=self._base_url)

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 800,
        json_mode: bool = False,
    ) -> LLMResponse:
        from openai import RateLimitError

        kwargs: dict[str, Any] = dict(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        attempts = len(self._keys)
        last_error = None

        for _ in range(attempts):
            try:
                client = self._make_client(self._current_key)
                response = client.chat.completions.create(**kwargs)
                return LLMResponse(
                    content=response.choices[0].message.content,
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                )
            except RateLimitError as e:
                last_error = e
                old_idx = self._keys.index(self._current_key)
                self._current_key = next(self._cycle)
                new_idx = self._keys.index(self._current_key)
                logger.warning(
                    "Groq 429 on key %d/%d — rotating to key %d/%d",
                    old_idx + 1, len(self._keys),
                    new_idx + 1, len(self._keys),
                )

        raise last_error  # all keys exhausted


# ── AWS Bedrock client ─────────────────────────────────────────────────────

class BedrockClient:
    """Wraps the AWS Bedrock *Converse* API via ``boto3``."""

    def __init__(self, region: str = "us-east-1"):
        import boto3

        self.client = boto3.client("bedrock-runtime", region_name=region)

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 800,
        json_mode: bool = False,
    ) -> LLMResponse:
        system_blocks: list[dict] = []
        converse_messages: list[dict] = []

        for msg in messages:
            if msg["role"] == "system":
                system_blocks.append({"text": msg["content"]})
            else:
                converse_messages.append(
                    {"role": msg["role"], "content": [{"text": msg["content"]}]}
                )

        kwargs: dict[str, Any] = dict(
            modelId=model,
            messages=converse_messages,
            inferenceConfig={
                "temperature": temperature,
                "maxTokens": max_tokens,
            },
        )
        if system_blocks:
            kwargs["system"] = system_blocks

        response = self.client.converse(**kwargs)

        content = response["output"]["message"]["content"][0]["text"]
        usage = response.get("usage", {})

        return LLMResponse(
            content=content,
            prompt_tokens=usage.get("inputTokens", 0),
            completion_tokens=usage.get("outputTokens", 0),
        )


# ── Anthropic native client ────────────────────────────────────────────────

class AnthropicClient:
    """Wraps the ``anthropic`` SDK Messages API."""

    def __init__(self, api_key: str):
        import anthropic

        self.client = anthropic.Anthropic(api_key=api_key)

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 800,
        json_mode: bool = False,
    ) -> LLMResponse:
        system_text = ""
        api_messages: list[dict] = []

        for msg in messages:
            if msg["role"] == "system":
                system_text = msg["content"]
            else:
                api_messages.append(msg)

        kwargs: dict[str, Any] = dict(
            model=model,
            messages=api_messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if system_text:
            kwargs["system"] = system_text

        response = self.client.messages.create(**kwargs)

        content = response.content[0].text

        return LLMResponse(
            content=content,
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
        )


# ── Google Gemini client ───────────────────────────────────────────────────

class GeminiClient:
    """Wraps the ``google-genai`` SDK."""

    def __init__(self, api_key: str):
        from google import genai

        self.client = genai.Client(api_key=api_key)

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 800,
        json_mode: bool = False,
    ) -> LLMResponse:
        from google.genai import types

        system_text = ""
        contents: list[types.Content] = []

        for msg in messages:
            if msg["role"] == "system":
                system_text = msg["content"]
            else:
                role = "model" if msg["role"] == "assistant" else "user"
                contents.append(
                    types.Content(role=role, parts=[types.Part(text=msg["content"])])
                )

        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        if system_text:
            config.system_instruction = system_text
        if json_mode:
            config.response_mime_type = "application/json"

        response = self.client.models.generate_content(
            model=model, contents=contents, config=config,
        )

        usage = response.usage_metadata
        return LLMResponse(
            content=response.text,
            prompt_tokens=getattr(usage, "prompt_token_count", 0) or 0,
            completion_tokens=getattr(usage, "candidates_token_count", 0) or 0,
        )


# ── Azure OpenAI client ───────────────────────────────────────────────────

class AzureOpenAIClient:
    """Wraps the ``openai`` SDK with Azure-specific auth."""

    def __init__(self, api_key: str, endpoint: str, api_version: str = "2024-06-01"):
        from openai import AzureOpenAI

        self.client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version=api_version,
        )

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 800,
        json_mode: bool = False,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = dict(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        response = self.client.chat.completions.create(**kwargs)

        return LLMResponse(
            content=response.choices[0].message.content,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
        )


# ── Factory ─────────────────────────────────────────────────────────────────

_OPENAI_COMPAT_BASE_URLS = {
    "openrouter": "https://openrouter.ai/api/v1",
}


def create_llm_client(
    provider: str,
    api_key: str = "",
    bedrock_region: str = "us-east-1",
    groq_api_keys: list[str] | None = None,
    azure_endpoint: str = "",
    azure_api_version: str = "2024-06-01",
    ollama_host: str = "http://localhost:11434",
):
    """Return a configured LLM client for *provider*.

    Supported: openai, bedrock, groq, openrouter, anthropic, gemini,
    azure_openai, ollama.
    """
    if provider == "bedrock":
        return BedrockClient(region=bedrock_region)

    if provider == "groq":
        keys = groq_api_keys or ([api_key] if api_key else [])
        return GroqRotatingClient(api_keys=keys)

    if provider == "anthropic":
        return AnthropicClient(api_key=api_key)

    if provider == "gemini":
        return GeminiClient(api_key=api_key)

    if provider == "azure_openai":
        return AzureOpenAIClient(
            api_key=api_key,
            endpoint=azure_endpoint,
            api_version=azure_api_version,
        )

    if provider == "ollama":
        return OpenAICompatibleClient(
            api_key="ollama",
            base_url=f"{ollama_host.rstrip('/')}/v1",
        )

    if provider in ("openai", "openrouter"):
        base_url = _OPENAI_COMPAT_BASE_URLS.get(provider)
        return OpenAICompatibleClient(api_key=api_key, base_url=base_url)

    raise ValueError(
        f"Unsupported LLM provider: '{provider}'. "
        f"Choose from: openai, bedrock, groq, openrouter, anthropic, "
        f"gemini, azure_openai, ollama"
    )
