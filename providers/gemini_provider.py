"""Google Gemini provider adapter.

Requires the ``google-genai`` package: ``pip install google-genai``.
"""

from __future__ import annotations

import uuid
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


class GeminiProvider(LLMProvider):
    """Adapter for Gemini's ``generate_content`` API with function calling."""

    def __init__(self, model: str, api_key: str) -> None:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise MissingDependencyError("google-genai", "gemini") from exc

        self._genai = genai
        self._types = types
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def generate(
        self,
        messages: list[Message],
        tools: list[ToolSchema],
        system_prompt: str,
    ) -> AgentResponse:
        types = self._types
        contents = _to_gemini_contents(messages, types)
        function_declarations = [
            types.FunctionDeclaration(name=tool.name, description=tool.description, parameters=tool.parameters)
            for tool in tools
        ]
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[types.Tool(function_declarations=function_declarations)],
        )

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            )
        except self._genai.errors.APIError as exc:
            code = getattr(exc, "code", None)
            retryable = code in (429, 500, 502, 503, 504)
            raise LLMProviderError(f"Gemini API error ({code}): {exc}", retryable=retryable) from exc

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        candidate = response.candidates[0] if response.candidates else None
        parts = candidate.content.parts if candidate and candidate.content else []
        for part in parts or []:
            if part.text:
                text_parts.append(part.text)
            if part.function_call is not None:
                tool_calls.append(
                    ToolCall(
                        id=f"call_{uuid.uuid4().hex[:12]}",
                        name=part.function_call.name,
                        input=dict(part.function_call.args or {}),
                    )
                )

        return AgentResponse(text="".join(text_parts), tool_calls=tool_calls)


def _to_gemini_contents(messages: list[Message], types: Any) -> list[Any]:
    """Convert normalized history into Gemini ``Content`` objects, grouping
    consecutive ``tool_result`` messages into a single function-response turn.
    """
    contents: list[Any] = []
    pending_responses: list[Any] = []

    def flush_pending() -> None:
        if pending_responses:
            contents.append(types.Content(role="user", parts=list(pending_responses)))
            pending_responses.clear()

    for msg in messages:
        if msg.role == "tool_result":
            payload = {"error": msg.content} if msg.is_error else {"result": msg.content}
            pending_responses.append(
                types.Part(function_response=types.FunctionResponse(name=msg.tool_name, response=payload))
            )
            continue

        flush_pending()

        if msg.role == "user":
            contents.append(types.Content(role="user", parts=[types.Part(text=msg.content)]))
        elif msg.role == "assistant":
            parts = []
            if msg.content:
                parts.append(types.Part(text=msg.content))
            for call in msg.tool_calls:
                parts.append(types.Part(function_call=types.FunctionCall(name=call.name, args=call.input)))
            contents.append(types.Content(role="model", parts=parts))

    flush_pending()
    return contents
