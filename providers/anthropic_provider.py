"""Anthropic (Claude) provider adapter.

Requires the ``anthropic`` package: ``pip install anthropic``.
"""

from __future__ import annotations

from typing import Any

from .base import (
    AgentResponse,
    LLMProvider,
    LLMProviderError,
    Message,
    MissingDependencyError,
    ToolCall,
    ToolSchema,
)

_DEFAULT_MAX_TOKENS = 4096


class AnthropicProvider(LLMProvider):
    """Adapter for Anthropic's Messages API with native tool use."""

    def __init__(self, model: str, api_key: str, max_tokens: int = _DEFAULT_MAX_TOKENS) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise MissingDependencyError("anthropic", "anthropic") from exc

        self._anthropic = anthropic
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._max_tokens = max_tokens

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolSchema],
        system_prompt: str,
    ) -> AgentResponse:
        anthropic_messages = _to_anthropic_messages(messages)
        anthropic_tools = [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }
            for tool in tools
        ]

        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=system_prompt,
                messages=anthropic_messages,
                tools=anthropic_tools,
            )
        except self._anthropic.RateLimitError as exc:
            raise LLMProviderError(f"Anthropic rate limit hit: {exc}", retryable=True) from exc
        except (self._anthropic.APITimeoutError, self._anthropic.APIConnectionError) as exc:
            raise LLMProviderError(f"Anthropic connection/timeout error: {exc}", retryable=True) from exc
        except self._anthropic.APIStatusError as exc:
            retryable = exc.status_code >= 500
            raise LLMProviderError(f"Anthropic API error ({exc.status_code}): {exc}", retryable=retryable) from exc
        except self._anthropic.APIError as exc:
            raise LLMProviderError(f"Anthropic API error: {exc}", retryable=False) from exc

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(id=block.id, name=block.name, input=dict(block.input)))

        return AgentResponse(text="".join(text_parts), tool_calls=tool_calls)


def _to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert normalized history into Anthropic's message list, merging
    consecutive ``tool_result`` messages into a single user turn (required
    when an assistant turn issues multiple parallel tool calls).
    """
    result: list[dict[str, Any]] = []
    pending_tool_results: list[dict[str, Any]] = []

    def flush_tool_results() -> None:
        if pending_tool_results:
            result.append({"role": "user", "content": list(pending_tool_results)})
            pending_tool_results.clear()

    for msg in messages:
        if msg.role == "tool_result":
            pending_tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id,
                    "content": msg.content,
                    "is_error": msg.is_error,
                }
            )
            continue

        flush_tool_results()

        if msg.role == "user":
            result.append({"role": "user", "content": msg.content})
        elif msg.role == "assistant":
            content: list[dict[str, Any]] = []
            if msg.content:
                content.append({"type": "text", "text": msg.content})
            for call in msg.tool_calls:
                content.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.input})
            result.append({"role": "assistant", "content": content})

    flush_tool_results()
    return result
