"""run_turn(): call the model, run the tools it asks for, repeat until a plain reply."""

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

from harness.compact import compact as compact_history
from harness.compact import needed as compaction_needed
from harness.history import estimate, fit
from harness.models import (
    Gate,
    Limits,
    Model,
    ModelError,
    ModelResponse,
    TokenUsage,
    ToolCall,
)
from harness.session import Session
from harness.tools.registry import ToolResult, ToolSpec, parse, plan, run, schemas

DEFAULT_LIMITS = Limits()  # frozen, so safe to share
AskUser = Callable[[str], bool]  # shows a preview, returns True for "yes"
ContextInjector = Callable[[list[dict], Session], list[dict]]
DECLINED = "User declined this edit; ask what they want instead."  # spec.md 6
BLOCKED = "Error: command blocked by safety policy."


@dataclass
class TurnResult:
    status: str  # done | budget_exceeded | interrupted | error (ADR 0002)
    text: str


def run_turn(
    session: Session,
    user_text: str,
    model: Model,
    tools: dict[str, ToolSpec],
    *,
    gate: Gate,
    ask_user: AskUser = lambda _: False,  # no prompt wired up means every ask is a no
    on_text: Callable[[str], None] = lambda _: None,
    limits: Limits = DEFAULT_LIMITS,
    clock: Callable[[], float] = time.monotonic,
    inject_context: ContextInjector | None = None,
) -> TurnResult:
    started = clock()
    session.model_calls = session.tool_calls = 0  # limits are per turn (ADR 0021)
    usage_before = TokenUsage(
        session.usage.prompt_tokens,
        session.usage.completion_tokens,
        session.usage.total_tokens,
    )
    session.messages.append({"role": "user", "content": user_text})
    session.log.event("user", text=user_text)
    try:
        return run_steps(
            session,
            model,
            tools,
            gate,
            ask_user,
            on_text,
            limits,
            clock,
            started,
            usage_before,
            inject_context,
        )
    except KeyboardInterrupt:  # Ctrl+C ends the turn, not the session
        cancel_unanswered_calls(session)
        return end_turn(
            session,
            clock() - started,
            "interrupted",
            "Interrupted by user.",
            usage_before,
        )


def compact_session(session: Session, model: Model, keep_recent_turns: int = 4) -> bool:
    """Summarize older turns in `session.messages` without altering the JSONL log."""
    before = len(session.messages)
    compacted = compact_history(session.messages, model, keep_recent=keep_recent_turns)
    if compacted == session.messages:
        return False
    session.messages = compacted
    session.log.event(
        "compact",
        before_messages=before,
        after_messages=len(compacted),
        estimated_tokens=estimate(compacted),
    )
    return True


def run_steps(
    session: Session,
    model: Model,
    tools: dict[str, ToolSpec],
    gate: Gate,
    ask_user: AskUser,
    on_text: Callable[[str], None],
    limits: Limits,
    clock: Callable[[], float],
    started: float,
    usage_before: TokenUsage,
    inject_context: ContextInjector | None = None,
) -> TurnResult:
    while True:
        # Checked BEFORE the call: never spend a call that is over the limit.
        if reason := tool_limit(session, limits) or model_limit(session, limits):
            return end_turn(
                session, clock() - started, "budget_exceeded", reason, usage_before
            )
        try:
            reply = call_model(
                session,
                model,
                tools,
                on_text,
                limits=limits,
                inject_context=inject_context,
            )
        except ModelError as err:  # nothing was appended, so the history stays valid
            return end_turn(session, clock() - started, "error", str(err), usage_before)
        if not reply.tool_calls:  # plain text means the model has finished
            return end_turn(
                session, clock() - started, "done", reply.text, usage_before
            )
        for call in reply.tool_calls:
            if reason := tool_limit(session, limits):
                # Not run, but still answered: every tool_call id needs one result.
                skipped = ToolResult(f"Skipped: {reason} reached.", is_error=True)
                add_tool_result(session, call, skipped, 0)
            else:
                run_tool_call(session, call, tools, gate, ask_user)


def cancel_unanswered_calls(session: Session) -> None:
    """Give every tool call of the last assistant message a result, if it lacks one."""
    answered: set[str] = set()
    for message in reversed(session.messages):
        if message["role"] == "tool":
            answered.add(message["tool_call_id"])
            continue
        for call in message.get("tool_calls", []):  # the assistant message
            if call["id"] not in answered:
                cancelled = ToolResult("Cancelled by user.", is_error=True)
                tool = ToolCall(
                    call["id"], call["function"]["name"], call["function"]["arguments"]
                )
                add_tool_result(session, tool, cancelled, 0)
        return


def tool_limit(session: Session, limits: Limits) -> str | None:
    """A limit that blocks the next tool call (and so the next model call too)."""
    if session.tool_calls >= limits.max_tool_calls:
        return f"tool-call limit ({limits.max_tool_calls})"
    return None


def model_limit(session: Session, limits: Limits) -> str | None:
    # Only gates model calls: the tools of the last allowed reply still run.
    if session.model_calls >= limits.max_model_calls:
        return f"model-call limit ({limits.max_model_calls})"
    return None


def end_turn(
    session: Session,
    elapsed: float,
    status: str,
    text: str,
    usage_before: TokenUsage,
) -> TurnResult:
    session.log.event(
        "turn_end",
        status=status,
        reason="" if status == "done" else text,
        model_calls=session.model_calls,
        tool_calls=session.tool_calls,
        prompt_tokens=session.usage.prompt_tokens - usage_before.prompt_tokens,
        completion_tokens=session.usage.completion_tokens
        - usage_before.completion_tokens,
        total_tokens=session.usage.total_tokens - usage_before.total_tokens,
        elapsed_s=round(elapsed, 3),
    )
    return TurnResult(status, text)


def call_model(
    session: Session,
    model: Model,
    tools: dict[str, ToolSpec],
    on_text: Callable[[str], None],
    *,
    limits: Limits = DEFAULT_LIMITS,
    inject_context: ContextInjector | None = None,
) -> ModelResponse:
    started = time.monotonic()
    streamed: list[str] = []

    def show_and_keep(text: str) -> None:
        streamed.append(text)
        on_text(text)

    tool_schemas = schemas(tools)
    budget = (
        max(1, limits.context_window - limits.reply_reserve)
        if limits.context_window > 0
        else 0
    )
    fit(
        session.messages,
        budget,
        context_window=limits.context_window,
        mask_threshold=limits.mask_threshold,
        keep_recent=limits.keep_recent_turns,
        tools=tool_schemas,
    )
    if compaction_needed(
        session.messages,
        limits.context_window,
        limits.compact_threshold,
        tools=tool_schemas,
    ):
        compact_session(session, model, keep_recent_turns=limits.keep_recent_turns)

    payload = (
        inject_context(session.messages, session)
        if inject_context
        else session.messages
    )

    try:
        reply = model.complete(payload, tool_schemas, show_and_keep)
    except KeyboardInterrupt:
        # Log what the user already saw; keep it out of the history (ADR 0030).
        session.model_calls += 1
        session.log.event(
            "assistant_partial",
            text="".join(streamed),
            latency_ms=round((time.monotonic() - started) * 1000),
        )
        raise
    message = reply.to_message_dict()
    session.messages.append(message)
    session.model_calls += 1
    session.usage.prompt_tokens += reply.usage.prompt_tokens
    session.usage.completion_tokens += reply.usage.completion_tokens
    session.usage.total_tokens += reply.usage.total_tokens
    session.log.event(
        "assistant",
        text=reply.text,
        tool_calls=message.get("tool_calls", []),
        finish_reason=reply.finish_reason,
        usage=asdict(reply.usage),
        latency_ms=round((time.monotonic() - started) * 1000),
        prompt_ms=reply.prompt_ms,
        generation_ms=reply.generation_ms,
    )
    return reply


def run_tool_call(
    session: Session,
    call: ToolCall,
    tools: dict[str, ToolSpec],
    gate: Gate,
    ask_user: AskUser,
) -> None:
    started = time.monotonic()
    result = gated_dispatch(session, call, tools, gate, ask_user)
    session.tool_calls += 1
    add_tool_result(session, call, result, round((time.monotonic() - started) * 1000))


def gated_dispatch(
    session: Session,
    call: ToolCall,
    tools: dict[str, ToolSpec],
    gate: Gate,
    ask_user: AskUser,
) -> ToolResult:
    """Parse, then allow / ask / deny (ADR 0022, 0033), then run the tool."""
    parsed = parse(call, tools)
    if isinstance(parsed, ToolResult):  # bad name or arguments: nothing to ask about
        return parsed
    spec, args = parsed
    verdict = gate.check(call.name, call.raw_args)
    if verdict == "allow":
        return run(session, spec, args)
    if verdict == "deny":
        log_permission(session, call, verdict, approved=False)
        return ToolResult(BLOCKED, is_error=True)

    if spec.plan:  # a file edit: show its diff
        edit = plan(session, spec, args)
        if isinstance(edit, ToolResult):  # it would fail anyway: don't ask the user
            return edit
        preview = gate.diff(edit.path, edit.before, edit.after)
    else:
        preview = gate.format_preview(call.name, call.raw_args)
    approved = ask_user(preview)  # Ctrl+C here ends the turn as interrupted
    log_permission(session, call, verdict, approved)
    if not approved:
        return ToolResult(DECLINED, is_error=True)
    return run(session, spec, args)


def log_permission(session: Session, call: ToolCall, verdict: str, approved: bool):
    session.log.event(
        "permission",
        call_id=call.id,
        tool=call.name,
        verdict=verdict,
        approved=approved,
    )


def add_tool_result(
    session: Session, call: ToolCall, result: ToolResult, duration_ms: int
) -> None:
    # Every tool_call id needs exactly one tool message, or the API rejects the history.
    session.messages.append(
        {"role": "tool", "tool_call_id": call.id, "content": result.content}
    )
    session.log.event(
        "tool_result",
        call_id=call.id,
        tool=call.name,
        args=call.raw_args,  # raw text, as the model sent it
        content=result.content,
        is_error=result.is_error,
        duration_ms=duration_ms,
    )
