"""Threshold-triggered LLM compaction at clean message boundaries.

Imports only harness.models and harness.history (receives a Model; never imports llm.py).
Never mutates the append-only JSONL session log on disk.
"""

from harness.history import estimate, locked
from harness.models import Model

COMPACT_SYSTEM_PROMPT = (
    "You summarize an earlier coding-agent conversation into a concise handoff note "
    "so work can continue cleanly. Preserve exact file paths, symbol names, errors, "
    "and user decisions. Use these exact sections:\n"
    "## Goal\n## Completed Work\n## Current State\n## Next Steps"
)


def needed(
    messages: list[dict],
    context_window: int,
    threshold: float = 0.80,
    tools: list[dict] | None = None,
) -> bool:
    """True when estimated tokens reach `threshold * context_window`."""
    if context_window <= 0:
        return False
    return estimate(messages, tools) >= threshold * context_window


def tail_start(history: list[dict], keep_recent: int = 4) -> int:
    """Target index where the most recent `keep_recent` user/assistant turns begin."""
    start = locked(history)
    keep = max(1, keep_recent)
    seen = 0
    for idx in range(len(history) - 1, start - 1, -1):
        if history[idx].get("role") in {"user", "assistant"}:
            seen += 1
            if seen >= keep:
                return idx
    return start


def safe_boundary(history: list[dict], start: int, target: int) -> int | None:
    """Return a split index > `start` on 'user' or any 'assistant', skipping 'tool'.

    Returns None when no valid cut exists past `start`.
    """
    if not history or start >= len(history) - 1:
        return None
    idx = min(max(target, start + 1), len(history) - 1)
    while idx > start and history[idx].get("role") == "tool":
        idx -= 1
    if idx > start and history[idx].get("role") in {"user", "assistant"}:
        return idx
    idx = min(max(target, start + 1), len(history) - 1)
    while idx < len(history) and history[idx].get("role") == "tool":
        idx += 1
    if idx < len(history) and history[idx].get("role") in {"user", "assistant"}:
        return idx
    return None


def render(messages: list[dict]) -> str:
    """Format older messages into a concise plain-text transcript for summarization."""
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content") or ""
        if role == "assistant" and msg.get("tool_calls"):
            names = ", ".join(
                (c.get("function") or {}).get("name", "") for c in msg["tool_calls"]
            )
            lines.append(f"ASSISTANT [tool_calls: {names}]: {content}")
        elif role == "tool":
            snippet = (
                content if len(content) <= 800 else content[:800] + " ...[truncated]"
            )
            lines.append(f"TOOL ({msg.get('tool_call_id', '')}): {snippet}")
        else:
            lines.append(f"{role.upper()}: {content}")
    return "\n\n".join(lines)


def summarize(messages: list[dict], model: Model) -> str:
    """Ask `model` to summarize `messages` into a structured handoff note."""
    prompt = [
        {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Summarize the following earlier conversation:\n\n"
            + render(messages),
        },
    ]
    reply = model.complete(prompt, [], lambda _: None)
    return reply.text.strip() or "Earlier turns compacted."


def compact(
    history: list[dict],
    model: Model,
    keep_recent: int = 4,
) -> list[dict]:
    """Summarize older turns while keeping the locked prefix and recent tail intact."""
    start = locked(history)
    target = tail_start(history, keep_recent=keep_recent)
    if target <= start:
        return [dict(msg) for msg in history]
    cut = safe_boundary(history, start, target)
    if cut is None:
        return [dict(msg) for msg in history]

    prefix = [dict(history[0])] if start == 1 else []
    recent = [dict(msg) for msg in history[cut:]]
    summary = summarize(history[start:cut], model)

    handoff: list[dict] = [
        {
            "role": "user",
            "content": f"[Conversation compacted — summary of earlier turns]\n\n{summary}",
        }
    ]
    if recent and recent[0].get("role") == "user":
        handoff.append(
            {
                "role": "assistant",
                "content": "Understood. I will continue from this summary.",
            }
        )
    return prefix + handoff + recent
