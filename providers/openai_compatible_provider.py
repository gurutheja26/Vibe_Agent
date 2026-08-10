"""OpenAI-compatible provider adapter — covers Ollama and any self-hosted or
third-party endpoint that implements the OpenAI Chat Completions API.

This is a thin wrapper around :class:`OpenAIProvider` that requires a
``base_url`` and tolerates a missing API key (most local servers don't need
one).
"""

from __future__ import annotations

from .base import LLMProviderError
from .openai_provider import OpenAIProvider


class OpenAICompatibleProvider(OpenAIProvider):
    """Adapter for local/self-hosted OpenAI-compatible endpoints (Ollama, etc.)."""

    def __init__(
        self,
        model: str,
        api_key: str | None,
        base_url: str | None,
        provider_label: str = "openai_compatible",
    ) -> None:
        if not base_url:
            raise LLMProviderError(
                f"AGENT_LLM_BASE_URL is required when AGENT_LLM_PROVIDER={provider_label} "
                "(e.g. http://localhost:11434/v1 for Ollama).",
                retryable=False,
            )
        super().__init__(model=model, api_key=api_key, base_url=base_url, provider_label=provider_label)
