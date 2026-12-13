"""Per-run state (Session) and its append-only JSONL log (SessionLog).

All per-run state lives on one Session, passed explicitly. No module-level state.
The log is the source of truth for resume: one line per event, flushed at once.
"""

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

from harness.models import TokenUsage

# Outside every repo, so logs are never committed or read by the file tools.
SESSIONS_DIR = Path.home() / ".my-agent" / "sessions"

# Strings shaped like API keys: OpenAI/OpenRouter, GitHub, AWS access key ids.
# The length minimums keep words like "sk-learn" from matching.
SECRET = re.compile(r"sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{36}|AKIA[0-9A-Z]{16}")


class SessionLog:
    def __init__(self, path: Path, session_id: str, start_seq: int = 0):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        # "a" appends, so a resumed session adds to its file; newline="" keeps \n on Windows.
        self._file = path.open("a", encoding="utf-8", newline="")
        self._session_id = session_id
        self._seq = start_seq

    def event(self, event_type: str, **fields) -> None:
        self._seq += 1
        record = {
            **fields,
            "v": 1,
            "ts": utc_now(),
            "session": self._session_id,
            "seq": self._seq,
            "type": event_type,
        }
        # default=str turns values JSON can't store (like Path) into text.
        line = json.dumps(record, ensure_ascii=False, default=str)
        # Redact the finished line: it also covers secrets nested deep inside fields,
        # and the patterns contain no quotes or backslashes, so the JSON stays valid.
        self._file.write(SECRET.sub("[REDACTED]", line) + "\n")
        self._file.flush()  # a crash loses at most the line being written

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_) -> None:
        self.close()


def utc_now() -> str:
    """Like 2026-11-19T11:27:03.412Z: UTC, milliseconds, sortable as text."""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass
class Session:
    cwd: Path  # project root: file tools may not leave it
    log: SessionLog
    # Short random id; also part of the JSONL file name.
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    messages: list[dict] = field(default_factory=list)  # OpenAI-format history
    # path -> mtime when the model last read it (stale-file check)
    files_read: dict[Path, float] = field(default_factory=dict)
    model_calls: int = 0
    tool_calls: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)
    started_at: float = field(default_factory=time.monotonic)


def open_session(
    cwd: Path, log_dir: Path, model: str, system_prompt: str | None = None
) -> Session:
    """A new Session with its own log file, which starts with a session_start event."""
    session_id = uuid.uuid4().hex[:8]
    # Like 2026-11-19T16-57-03_a1b2c3d4.jsonl: sorts by time; '-' because ':' is
    # not allowed in Windows file names.
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%S")
    log = SessionLog(log_dir / f"{stamp}_{session_id}.jsonl", session_id)
    log.event("session_start", cwd=cwd, model=model)
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    return Session(cwd=cwd, log=log, id=session_id, messages=messages)
