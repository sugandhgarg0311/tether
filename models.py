"""Data that crosses module lines, and the Model seam. No vendor SDK imports here."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, Protocol


class ModelError(Exception):
    """The model API failed; the loop ends the turn as `error`."""


@dataclass
class ToolCall:
    id: str
    name: str
    raw_args: str  # the model's JSON text, unparsed: tools.py validates it

    def to_dict(self) -> dict:
        """OpenAI format, as it goes back into the history."""
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.raw_args},
        }


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class ModelResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    finish_reason: str = ""
    prompt_ms: int = 0  # request sent -> first chunk: mostly prompt processing
    generation_ms: int = 0  # first chunk -> last chunk

    def to_message_dict(self) -> dict:
        message = {"role": "assistant", "content": self.text}
        if self.tool_calls:  # some servers reject an empty tool_calls list
            message["tool_calls"] = [call.to_dict() for call in self.tool_calls]
        return message


@dataclass(frozen=True)
class Limits:
    """Per-turn and context-window limits (ADR 0021, 0023); cli.py fills them from Config."""

    max_model_calls: int = 15
    max_tool_calls: int = 30
    context_window: int = 32768
    reply_reserve: int = 4096
    compact_threshold: float = 0.80
    mask_threshold: float = 0.50
    keep_recent_turns: int = 4


class Model(Protocol):
    """What the loop needs from a model: the real client and ScriptedModel both fit."""

    def complete(
        self,
        messages: list[dict],
        tools: list[dict],
        on_text: Callable[[str], None],
    ) -> ModelResponse: ...


class Gate(Protocol):
    """Permission policy, injected so agent.py never imports permissions.py."""

    def check(self, name: str, raw_args: str) -> Literal["allow", "ask", "deny"]: ...
    def format_preview(self, name: str, raw_args: str) -> str: ...
    def diff(self, path: str, before: str, after: str) -> str: ...
