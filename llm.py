"""OpenAI-compatible model client (Ollama, OpenRouter, OpenAI): one streamed request."""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import openai

from harness.models import ModelError, ModelResponse, TokenUsage, ToolCall


@dataclass(frozen=True)
class OpenAIModel:
    """The real model: fits the Model Protocol by remembering where and what to call."""

    model: str
    base_url: str
    timeout: float
    api_key: str = field(default="ollama", repr=False)
    temperature: float | None = None
    reasoning_effort: str | None = None  # e.g. "none" to disable Qwen3 thinking

    def complete(
        self,
        messages: list[dict],
        tools: list[dict],
        on_text: Callable[[str], None],
    ) -> ModelResponse:
        return complete(
            messages,
            tools,
            model=self.model,
            base_url=self.base_url,
            timeout=self.timeout,
            on_text=on_text,
            api_key=self.api_key,
            temperature=self.temperature,
            reasoning_effort=self.reasoning_effort,
        )


def complete(
    messages: list[dict],
    tools: list[dict],
    *,
    model: str,
    base_url: str,
    timeout: float,
    on_text: Callable[[str], None],
    api_key: str = "ollama",  # Ollama ignores the key
    temperature: float | None = None,
    reasoning_effort: str | None = None,
) -> ModelResponse:
    """Stream one reply: text goes to on_text as it arrives; tool calls are assembled."""
    request = {
        "model": model,
        "messages": messages,
        "tools": tools or openai.omit,
        "temperature": temperature if temperature is not None else openai.omit,
        "reasoning_effort": reasoning_effort or openai.omit,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    with openai.OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=timeout,
        max_retries=0,  # fail immediately: the turn ends as error (ADR 0027)
    ) as client:
        # Stamped before create(): it already waits for the response headers.
        sent = time.monotonic()
        deadline = sent + timeout
        try:
            try:
                stream = client.chat.completions.create(**request)
            except openai.BadRequestError:
                # Some servers reject stream_options; usage then stays 0 (unknown).
                del request["stream_options"]
                stream = client.chat.completions.create(**request)
            return read_stream(stream, on_text, deadline, timeout, sent)
        except openai.APITimeoutError:
            raise ModelError(f"model request timed out after {timeout:g} s") from None
        except openai.APIError as err:
            raise ModelError(f"model request failed: {err}") from None


def read_stream(
    stream,
    on_text: Callable[[str], None],
    deadline: float,
    timeout: float,
    sent: float,
) -> ModelResponse:
    text: list[str] = []
    calls: dict[int, ToolCall] = {}  # by index: fragments of one call share it
    usage = TokenUsage()
    finish_reason = ""
    saw_choice = False
    first_at = last_at = sent
    try:
        for chunk in stream:
            # httpx's timeout is per read; this bounds the whole reply. A read can
            # still block up to `timeout` past the deadline before we get here.
            if time.monotonic() > deadline:
                raise ModelError(f"model request timed out after {timeout:g} s")
            if chunk.usage:  # the last chunk, when the server honours include_usage
                prompt = chunk.usage.prompt_tokens or 0
                completion = chunk.usage.completion_tokens or 0
                total = chunk.usage.total_tokens or (prompt + completion)
                usage = TokenUsage(prompt, completion, total)
            if not chunk.choices:
                continue
            last_at = time.monotonic()
            if not saw_choice:
                first_at = last_at
            saw_choice = True
            choice = chunk.choices[0]
            finish_reason = choice.finish_reason or finish_reason
            if choice.delta.content:
                text.append(choice.delta.content)
                on_text(choice.delta.content)
            for part in choice.delta.tool_calls or []:
                add_fragment(calls, part)
    finally:
        stream.close()  # also on Ctrl+C: frees the connection for the next turn
    if not saw_choice:
        raise ModelError("model returned no choices")
    return ModelResponse(
        text="".join(text),
        tool_calls=[calls[i] for i in sorted(calls)],
        usage=usage,
        finish_reason=finish_reason,
        prompt_ms=round((first_at - sent) * 1000),
        generation_ms=round((last_at - first_at) * 1000),
    )


def add_fragment(calls: dict[int, ToolCall], part) -> None:
    """The first fragment of a call carries id and name; later ones add argument text."""
    call = calls.setdefault(part.index, ToolCall("", "", ""))
    call.id = call.id or part.id or ""
    if part.function:
        call.name = call.name or part.function.name or ""
        call.raw_args += part.function.arguments or ""
