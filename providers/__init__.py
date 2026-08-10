"""Factory for constructing the configured :class:`LLMProvider`.

The rest of the agent never branches on provider — it calls
:func:`get_provider`, which reads the ``AGENT_LLM_*`` environment variables
and returns a ready-to-use :class:`~providers.base.LLMProvider` instance.
"""

from __future__ import annotations

import os

from .base import AgentResponse, LLMProvider, LLMProviderError, Message, MissingDependencyError, ToolCall, ToolSchema

_SUPPORTED_PROVIDERS = ("anthropic", "openai", "gemini", "ollama", "openai_compatible")


def get_provider() -> LLMProvider:
    """Build the :class:`LLMProvider` selected by the ``AGENT_LLM_*`` env vars.

    Reads:
        AGENT_LLM_PROVIDER   -- one of: anthropic, openai, gemini, ollama, openai_compatible
        AGENT_LLM_MODEL      -- model name/id for the chosen provider
        AGENT_LLM_API_KEY    -- API key (optional for ollama/openai_compatible)
        AGENT_LLM_BASE_URL   -- required for ollama/openai_compatible

    Raises:
        LLMProviderError: if required configuration is missing or invalid, or
            if the chosen provider's SDK isn't installed.
    """
    provider_name = os.environ.get("AGENT_LLM_PROVIDER", "").strip().lower()
    if not provider_name:
        raise LLMProviderError(
            f"AGENT_LLM_PROVIDER is not set. Choose one of: {', '.join(_SUPPORTED_PROVIDERS)}",
            retryable=False,
        )
    if provider_name not in _SUPPORTED_PROVIDERS:
        raise LLMProviderError(
            f"Unknown AGENT_LLM_PROVIDER='{provider_name}'. Choose one of: {', '.join(_SUPPORTED_PROVIDERS)}",
            retryable=False,
        )

    model = os.environ.get("AGENT_LLM_MODEL", "").strip()
    if not model:
        raise LLMProviderError("AGENT_LLM_MODEL is not set.", retryable=False)

    api_key = os.environ.get("AGENT_LLM_API_KEY", "").strip() or None
    base_url = os.environ.get("AGENT_LLM_BASE_URL", "").strip() or None

    if provider_name == "anthropic":
        from .anthropic_provider import AnthropicProvider

        if not api_key:
            raise LLMProviderError("AGENT_LLM_API_KEY is required for provider 'anthropic'.", retryable=False)
        return AnthropicProvider(model=model, api_key=api_key)

    if provider_name == "openai":
        from .openai_provider import OpenAIProvider

        if not api_key:
            raise LLMProviderError("AGENT_LLM_API_KEY is required for provider 'openai'.", retryable=False)
        return OpenAIProvider(model=model, api_key=api_key, base_url=base_url, provider_label="openai")

    if provider_name == "gemini":
        from .gemini_provider import GeminiProvider

        if not api_key:
            raise LLMProviderError("AGENT_LLM_API_KEY is required for provider 'gemini'.", retryable=False)
        return GeminiProvider(model=model, api_key=api_key)

    # ollama and openai_compatible both use the OpenAI-compatible adapter.
    from .openai_compatible_provider import OpenAICompatibleProvider

    effective_base_url = base_url or ("http://localhost:11434/v1" if provider_name == "ollama" else None)
    return OpenAICompatibleProvider(
        model=model, api_key=api_key, base_url=effective_base_url, provider_label=provider_name
    )


__all__ = [
    "get_provider",
    "LLMProvider",
    "LLMProviderError",
    "MissingDependencyError",
    "AgentResponse",
    "Message",
    "ToolCall",
    "ToolSchema",
]
