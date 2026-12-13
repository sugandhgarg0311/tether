"""Ephemeral tail reminders: <env>, <file_changes>, and <todos>.

Appended only to a copy of the outbound payload's last message right before a
model call, keeping session.messages and messages[0] (system prompt) clean.
"""

from collections.abc import Sequence
from pathlib import Path

from harness.session import Session


def _find_git_head(cwd: Path) -> Path | None:
    """Locate the git HEAD file without invoking subprocess."""
    resolved = cwd.resolve()
    for parent in (resolved, *resolved.parents):
        dot_git = parent / ".git"
        if dot_git.is_dir():
            head = dot_git / "HEAD"
            return head if head.is_file() else None
        if dot_git.is_file():
            try:
                line = dot_git.read_text(encoding="utf-8").strip()
            except OSError:
                return None
            if line.startswith("gitdir:"):
                git_dir = Path(line[7:].strip())
                if not git_dir.is_absolute():
                    git_dir = (parent / git_dir).resolve()
                head = git_dir / "HEAD"
                return head if head.is_file() else None
            return None
    return None


def git_state(cwd: Path) -> str:
    """Return current branch or detached HEAD commit from .git/HEAD, or ''."""
    head = _find_git_head(cwd)
    if head is None:
        return ""
    try:
        content = head.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    if content.startswith("ref: refs/heads/"):
        return f"branch: {content[len('ref: refs/heads/') :]}"
    if content.startswith("ref: "):
        return f"ref: {content[5:]}"
    return f"detached: {content[:12]}" if content else ""


def file_changes(session: Session) -> str:
    """Report files read this session and flag external edits or deletions."""
    if not session.files_read:
        return ""
    root = session.cwd.resolve()
    read_files: list[str] = []
    modified: list[str] = []
    deleted: list[str] = []

    for path, recorded_mtime in sorted(
        session.files_read.items(), key=lambda item: str(item[0])
    ):
        resolved = path.resolve()
        rel = (
            resolved.relative_to(root).as_posix()
            if resolved.is_relative_to(root)
            else path.name
        )
        try:
            current_mtime = path.stat().st_mtime
        except FileNotFoundError:
            deleted.append(rel)
            continue
        if current_mtime != recorded_mtime:
            modified.append(rel)
        else:
            read_files.append(rel)

    lines: list[str] = []
    if modified:
        lines.append(
            "Modified on disk since last read (re-read before editing): "
            + ", ".join(modified)
        )
    if deleted:
        lines.append("Deleted since last read: " + ", ".join(deleted))
    if read_files:
        lines.append("Files read: " + ", ".join(read_files[-10:]))
    return "\n".join(lines)


def todos_note(todos: Sequence[str] | None = None) -> str:
    """Format an optional <todos> block when items are provided."""
    if not todos:
        return ""
    items = [item.strip() for item in todos if item and item.strip()]
    if not items:
        return ""
    body = "\n".join(f"- {item}" for item in items)
    return f"<todos>\n{body}\n</todos>"


def reminder(
    messages: list[dict],
    session: Session,
    *,
    todos: Sequence[str] | None = None,
    include_env: bool = True,
) -> list[dict]:
    """Return an outbound payload with ephemeral tail reminders on the last message."""
    if not messages or messages[-1].get("role") == "system":
        return messages

    sections: list[str] = []
    if include_env:
        env_lines = [f"cwd: {session.cwd}"]
        if git_info := git_state(session.cwd):
            env_lines.append(git_info)
        sections.append("<env>\n" + "\n".join(env_lines) + "\n</env>")

    if changes := file_changes(session):
        sections.append("<file_changes>\n" + changes + "\n</file_changes>")

    if todos_block := todos_note(todos):
        sections.append(todos_block)

    if not sections:
        return messages

    payload = list(messages)
    existing = payload[-1].get("content") or ""
    note = "\n".join(sections)
    payload[-1] = {
        **payload[-1],
        "content": f"{existing}\n\n{note}" if existing else note,
    }
    return payload
