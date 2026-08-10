"""OpenAI provider adapter (also the base for any OpenAI-compatible endpoint).

Requires the ``openai`` package: ``pip install openai``.
"""

from __future__ import annotations

import json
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


class OpenAIProvider(LLMProvider):
    """Adapter for OpenAI's Chat Completions API with function calling.

    Also used as-is by the ``openai_compatible`` provider (Ollama and other
    OpenAI-compatible local/self-hosted endpoints) by pointing ``base_url``
    at the target server.
    """

    def __init__(
        self,
        model: str,
        api_key: str | None,
        base_url: str | None = None,
        provider_label: str = "openai",
    ) -> None:
        try:
            import openai
        except ImportError as exc:
            raise MissingDependencyError("openai", provider_label) from exc

        self._openai = openai
        # Some OpenAI-compatible local servers (e.g. Ollama) don't require a
        # real key; the SDK still requires a non-empty string.
        self._client = openai.OpenAI(api_key=api_key or "not-needed", base_url=base_url)
        self._model = model

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolSchema],
        system_prompt: str,
    ) -> AgentResponse:
        openai_messages = _to_openai_messages(messages, system_prompt)
        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=openai_messages,
                tools=openai_tools,
            )
        except self._openai.RateLimitError as exc:
            raise LLMProviderError(f"OpenAI rate limit hit: {exc}", retryable=True) from exc
        except self._openai.APITimeoutError as exc:
            raise LLMProviderError(f"OpenAI timeout: {exc}", retryable=True) from exc
        except self._openai.APIConnectionError as exc:
            raise LLMProviderError(f"OpenAI connection error: {exc}", retryable=True) from exc
        except self._openai.InternalServerError as exc:
            raise LLMProviderError(f"OpenAI server error: {exc}", retryable=True) from exc
        except self._openai.APIStatusError as exc:
            raise LLMProviderError(f"OpenAI API error ({exc.status_code}): {exc}", retryable=False) from exc

        choice = response.choices[0]
        text = choice.message.content or ""
        tool_calls: list[ToolCall] = []
        for call in choice.message.tool_calls or []:
            try:
                arguments = json.loads(call.function.arguments) if call.function.arguments else {}
            except json.JSONDecodeError as exc:
                raise LLMProviderError(
                    f"Model returned invalid JSON arguments for tool '{call.function.name}': {exc}",
                    retryable=False,
                ) from exc
            tool_calls.append(ToolCall(id=call.id, name=call.function.name, input=arguments))

        return AgentResponse(text=text, tool_calls=tool_calls)


def _to_openai_messages(messages: list[Message], system_prompt: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]

    for msg in messages:
        if msg.role == "user":
            result.append({"role": "user", "content": msg.content})
        elif msg.role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": msg.content or None}
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.input)},
                    }
                    for call in msg.tool_calls
                ]
            result.append(entry)
        elif msg.role == "tool_result":
            content = msg.content if not msg.is_error else f"Error: {msg.content}"
            result.append({"role": "tool", "tool_call_id": msg.tool_call_id, "content": content})

    return result
