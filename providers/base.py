"""Provider-agnostic abstractions for the vibe-agent LLM backend.

Every concrete provider (Anthropic, OpenAI, Gemini, OpenAI-compatible/Ollama)
implements :class:`LLMProvider` and only ever exchanges the normalized types
defined here with the rest of the agent. This keeps ``agent.py`` free of any
provider-specific branching.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal


# ---------------------------------------------------------------------------
# Tool schema (provider-agnostic)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolSchema:
    """A single tool definition, translated into each provider's native
    tool/function-calling format by that provider's adapter.

    ``parameters`` is a JSON Schema object (the same shape used natively by
    OpenAI function calling and Anthropic tool ``input_schema``), e.g.::

        {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        }
    """

    name: str
    description: str
    parameters: dict[str, Any]


# ---------------------------------------------------------------------------
# Conversation history (provider-agnostic)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolCall:
    """A single tool invocation requested by the model."""

    id: str
    name: str
    input: dict[str, Any]


@dataclass
class Message:
    """One turn in the normalized conversation history.

    - ``role="user"``: plain user/system-injected text.
    - ``role="assistant"``: model output; ``content`` is its text (may be
      empty) and ``tool_calls`` holds any tools it invoked.
    - ``role="tool_result"``: the result of executing a previously requested
      tool call, keyed back to it via ``tool_call_id``.
    """

    role: Literal["user", "assistant", "tool_result"]
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None
    is_error: bool = False


@dataclass
class AgentResponse:
    """Normalized model output, regardless of provider."""

    text: str
    tool_calls: list[ToolCall]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class LLMProviderError(Exception):
    """Raised by a provider adapter when a call to the underlying API fails.

    ``retryable`` marks transient failures (rate limits, timeouts, 5xx) that
    the caller should retry with backoff, as opposed to permanent failures
    (bad API key, invalid request) that should surface immediately.
    """

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class MissingDependencyError(LLMProviderError):
    """Raised when a provider's SDK package is not installed."""

    def __init__(self, package: str, provider_name: str) -> None:
        super().__init__(
            f"The '{package}' package is required for the '{provider_name}' "
            f"provider but is not installed. Install it with:\n"
            f"    pip install {package}",
            retryable=False,
        )


# ---------------------------------------------------------------------------
# Provider interface
# ---------------------------------------------------------------------------

class LLMProvider(ABC):
    """Abstract base class every LLM backend adapter must implement."""

    @abstractmethod
    def generate(
        self,
        messages: list[Message],
        tools: list[ToolSchema],
        system_prompt: str,
    ) -> AgentResponse:
        """Send the conversation to the model and return a normalized response.

        Implementations must raise :class:`LLMProviderError` (with
        ``retryable`` set appropriately) rather than letting raw SDK
        exceptions escape, so the agent loop can retry consistently across
        providers.
        """
        raise NotImplementedError
