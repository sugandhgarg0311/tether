"""ToolSpec, schemas() and dispatch(): the only way the loop sees or runs a tool."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ValidationError

from harness.models import ToolCall
from harness.session import Session


@dataclass
class ToolResult:
    content: str  # what the model reads
    is_error: bool = False
    meta: dict = field(default_factory=dict)  # later: exit_code, truncated, backend


# Gets the `parameters` model instance, already validated and coerced.
Handler = Callable[[Session, BaseModel], ToolResult]


class ToolError(Exception):
    """Raised by a tool; its message tells the model what went wrong and what to try."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str  # a prompt for the model: what, when, when not, limits
    parameters: type[BaseModel]  # its JSON schema is what the model sees
    handler: Handler
    risk: Literal["read", "write", "execute"]  # logged only in v1 (ADR 0004)
    sandboxed: bool  # True = runs in Docker (ADR 0008); set in code, never by the model


def schemas(tools: dict[str, ToolSpec]) -> list[dict]:
    """The tool list in OpenAI format, generated from the specs so it can't drift."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters.model_json_schema(),
            },
        }
        for spec in tools.values()
    ]


def describe(error: dict) -> str:
    """One pydantic error as a short sentence that names the field the model got wrong."""
    field_name = ".".join(str(part) for part in error["loc"])
    if error["type"] == "missing":
        return f"'{field_name}' is required."
    return f"'{field_name}': {error['msg']}."


def failed(message: str) -> ToolResult:
    return ToolResult(f"Error: {message}", is_error=True)


def dispatch(
    session: Session, call: ToolCall, tools: dict[str, ToolSpec]
) -> ToolResult:
    """Run one tool call and return the result the model will read."""
    name = call.name
    if name not in tools:
        return failed(f"unknown tool '{name}'. Available: {', '.join(sorted(tools))}")
    try:
        raw_args = json.loads(call.raw_args)
    except json.JSONDecodeError as err:
        return failed(
            f'arguments were not valid JSON: {err}. Send an object like {{"path": "a.py"}}.'
        )
    if not isinstance(raw_args, dict):
        return failed('arguments must be a JSON object, like {"path": "a.py"}.')

    spec = tools[name]
    try:
        args = spec.parameters.model_validate(raw_args)
    except ValidationError as err:
        return failed(" ".join(describe(e) for e in err.errors()))

    try:
        return spec.handler(session, args)
    except ToolError as err:
        return failed(str(err))
    # Errors are results (CLAUDE.md). Never BaseException: Ctrl-C must still stop the run.
    except Exception as err:  # noqa: BLE001
        return failed(
            f"{name} failed: {type(err).__name__}: {err}. "
            "This is a harness bug, not your mistake; try a different approach."
        )
