"""ToolSpec, schemas() and dispatch(): the only way the loop sees or runs a tool."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from harness.history import MAX_OUTPUT_CHARS, cap, spill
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
class Edit:
    """A file change worked out but not yet written, so the user can see its diff."""

    path: str  # as the model wrote it; shown in the diff
    full: Path
    before: str  # "" for a new file
    after: str


Planner = Callable[[Session, BaseModel], Edit]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str  # a prompt for the model: what, when, when not, limits
    parameters: type[BaseModel]  # its JSON schema is what the model sees
    handler: Handler
    risk: Literal["read", "write", "execute"]  # logged only in v1 (ADR 0004)
    sandboxed: bool  # True = runs in Docker (ADR 0008); set in code, never by the model
    # Write tools: works out the edit so the user sees its diff before y/n (ADR 0033).
    plan: Planner | None = None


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
    parsed = parse(call, tools)
    if isinstance(parsed, ToolResult):
        return parsed
    return run(session, *parsed)


def parse(
    call: ToolCall, tools: dict[str, ToolSpec]
) -> tuple[ToolSpec, BaseModel] | ToolResult:
    """The tool and its validated arguments, or the error result for the model."""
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
    return spec, args


def run(session: Session, spec: ToolSpec, args: BaseModel) -> ToolResult:
    result = safely(spec.name, lambda: spec.handler(session, args))
    if len(result.content) <= MAX_OUTPUT_CHARS:
        return result
    rel_path = spill(session.cwd, result.content)
    return ToolResult(
        content=cap(result.content, spill_path=rel_path),
        is_error=result.is_error,
        meta={**result.meta, "truncated": True, "spill_path": rel_path},
    )


def plan(session: Session, spec: ToolSpec, args: BaseModel) -> Edit | ToolResult:
    """The edit a write tool would make, or the error it would give instead."""
    assert spec.plan is not None
    return safely(spec.name, lambda: spec.plan(session, args))


def safely[T](name: str, step: Callable[[], T]) -> T | ToolResult:
    """step(), with every tool failure turned into a result the model can read."""
    try:
        return step()
    except ToolError as err:
        return failed(str(err))
    # Errors are results (CLAUDE.md). Never BaseException: Ctrl-C must still stop the run.
    except Exception as err:  # noqa: BLE001
        return failed(
            f"{name} failed: {type(err).__name__}: {err}. "
            "This is a harness bug, not your mistake; try a different approach."
        )
