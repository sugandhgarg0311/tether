"""Free, no-LLM controls on tool outputs, token estimation, and in-place masking.

Full tool outputs are preserved on disk (in .agent_tmp/ for oversized results and
in the append-only session JSONL log), so sweep() and fit() edit messages directly.
"""

import json
import math
import re
from pathlib import Path

MAX_OUTPUT_CHARS = 8000
HEAD_CHARS = 2000
TAIL_CHARS = 6000
CHARS_PER_TOKEN = 3.5
MASKED_TOOL_OUTPUT = "[Earlier tool output omitted to save context]"
SPILL_NAME = re.compile(r"^tool_(\d+)\.log$")


def cap(
    text: str,
    *,
    max_chars: int = MAX_OUTPUT_CHARS,
    head: int = HEAD_CHARS,
    tail: int = TAIL_CHARS,
    spill_path: str | None = None,
) -> str:
    """Keep head + tail within max_chars so bottom-of-log errors survive."""
    if len(text) <= max_chars:
        return text
    head_slice = text[:head] if head > 0 else ""
    tail_slice = text[-tail:] if tail > 0 else ""
    omitted = max(0, len(text) - len(head_slice) - len(tail_slice))
    where = f"; full output saved to {spill_path}" if spill_path else ""
    marker = f"\n\n... [truncated {omitted} chars{where}] ...\n\n"
    return f"{head_slice}{marker}{tail_slice}"


def spill(cwd: Path, text: str) -> str:
    """Write full tool output to <cwd>/.agent_tmp/tool_<N>.log and return its POSIX path."""
    tmp_dir = cwd / ".agent_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    next_index = 1
    for entry in tmp_dir.iterdir():
        if match := SPILL_NAME.match(entry.name):
            next_index = max(next_index, int(match.group(1)) + 1)
    rel_path = f".agent_tmp/tool_{next_index}.log"
    (cwd / rel_path).write_text(text, encoding="utf-8")
    return rel_path


def locked(messages: list[dict]) -> int:
    """Index after the immutable prefix (system prompt at messages[0], if present)."""
    return 1 if messages and messages[0].get("role") == "system" else 0


def strip(message: dict) -> dict:
    """Replace one tool message's content in place with a short placeholder."""
    message["content"] = MASKED_TOOL_OUTPUT
    return message


def _recent_cutoff(messages: list[dict], start: int, keep_recent: int) -> int:
    """Index from which the most recent `keep_recent` assistant exchanges remain intact."""
    if keep_recent <= 0:
        return len(messages)
    seen = 0
    for idx in range(len(messages) - 1, start - 1, -1):
        if messages[idx].get("role") == "assistant":
            seen += 1
            if seen >= keep_recent:
                return idx
    return start


def sweep(messages: list[dict], *, keep_recent: int = 4) -> list[dict]:
    """Mask tool outputs older than the last `keep_recent` assistant exchanges in place."""
    start = locked(messages)
    cutoff = _recent_cutoff(messages, start, keep_recent)
    for idx in range(start, cutoff):
        if (
            messages[idx].get("role") == "tool"
            and messages[idx].get("content") != MASKED_TOOL_OUTPUT
        ):
            strip(messages[idx])
    return messages


def _message_chars(message: dict) -> int:
    total = len(message.get("content") or "")
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        total += len(fn.get("name") or "") + len(fn.get("arguments") or "")
    return total


def estimate(messages: list[dict], tools: list[dict] | None = None) -> int:
    """Estimate token count using characters / 3.5."""
    chars = sum(_message_chars(m) for m in messages)
    if tools:
        chars += len(json.dumps(tools, ensure_ascii=False))
    return math.ceil(chars / CHARS_PER_TOKEN) if chars else 0


def fit(
    messages: list[dict],
    budget: int,
    *,
    context_window: int = 32768,
    mask_threshold: float = 0.50,
    keep_recent: int = 4,
    tools: list[dict] | None = None,
) -> list[dict]:
    """Ensure `messages` fits within `budget` by masking older tool outputs in place."""
    tokens = estimate(messages, tools)
    if (context_window > 0 and tokens > mask_threshold * context_window) or (
        budget > 0 and tokens > budget
    ):
        sweep(messages, keep_recent=keep_recent)

    if budget > 0 and estimate(messages, tools) > budget:
        start = locked(messages)
        last_exchange = _recent_cutoff(messages, start, 1)
        for idx in range(start, last_exchange):
            if estimate(messages, tools) <= budget:
                break
            if (
                messages[idx].get("role") == "tool"
                and messages[idx].get("content") != MASKED_TOOL_OUTPUT
            ):
                strip(messages[idx])
    return messages
