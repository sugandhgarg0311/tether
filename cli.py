"""Terminal REPL: the only module that prints. Run: python -m harness.cli <project folder>"""

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from harness.agent import compact_session, run_turn
from harness.config import load_config
from harness.context import reminder
from harness.llm import OpenAIModel
from harness.models import Limits, Model, ModelError
from harness.permissions import PermissionGate
from harness.session import SESSIONS_DIR, Session, open_session
from harness.tools.files import LIST_FILES, READ_FILE, STR_REPLACE, WRITE_FILE

# bash joins in milestone 4 (ADR 0025).
TOOLS = {spec.name: spec for spec in (LIST_FILES, READ_FILE, WRITE_FILE, STR_REPLACE)}
EXIT_COMMANDS = {"/quit", "/exit"}  # ADR 0029
SYSTEM_PROMPT = (
    "You are a focused coding assistant working inside a project directory. "
    "Read files before answering questions or editing them, keep changes minimal "
    "and exact, and report clearly what you did."
)


def classify(line: str) -> Literal["exit", "empty", "compact", "task"]:
    """Only slash commands are commands, so a bare 'done' still reaches the model."""
    line = line.strip()
    lowered = line.lower()
    if lowered in EXIT_COMMANDS:
        return "exit"
    if lowered == "/compact":
        return "compact"
    return "task" if line else "empty"


def main() -> None:
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        print(
            r"Usage: python -m harness.cli <project folder>   e.g. tests\fixtures\smoke_repo"
        )
        return
    cwd = Path(sys.argv[1]).resolve()
    config = load_config(os.environ, dotenv=Path.cwd() / ".env")
    model = OpenAIModel(
        model=config.model,
        base_url=config.base_url,
        timeout=config.llm_timeout,
        api_key=config.api_key,
    )
    limits = Limits(
        max_model_calls=config.max_model_calls,
        max_tool_calls=config.max_tool_calls,
        context_window=config.context_window,
        reply_reserve=config.reply_reserve,
        compact_threshold=config.compact_threshold,
    )
    session = open_session(
        cwd, log_dir=SESSIONS_DIR, model=model.model, system_prompt=SYSTEM_PROMPT
    )
    print(f"Project: {cwd}\nModel:   {model.model}\nServer:  {model.base_url}")
    print(f"Log:     {session.log.path}")
    print("Commands: /compact, /quit, /exit or Ctrl+D (Ctrl+Z Enter on Windows)")
    try:
        repl(session, model, limits)
    finally:
        session.log.close()


def repl(
    session: Session,
    model: Model,
    limits: Limits,
    read_line: Callable[[str], str] = input,
) -> None:
    while True:
        try:
            line = read_line("\n> ")
        except EOFError:  # Ctrl+D (Ctrl+Z Enter on Windows): quit
            print()
            return
        except KeyboardInterrupt:  # Ctrl+C at the prompt clears the line (ADR 0029)
            print()
            continue
        kind = classify(line)
        if kind == "exit":
            return
        if kind == "empty":
            continue
        if kind == "compact":
            try:
                compacted = compact_session(
                    session, model, keep_recent_turns=limits.keep_recent_turns
                )
                print(
                    "Compacted older turns."
                    if compacted
                    else "Not enough history to compact yet."
                )
            except ModelError as err:
                print(f"[error] Compaction failed: {err}")
            continue
        result = run_turn(
            session,
            line.strip(),
            model,
            TOOLS,
            gate=PermissionGate(),
            ask_user=lambda preview: ask_user(preview, read_line),
            on_text=show_text,
            limits=limits,
            inject_context=reminder,
        )
        print()  # the reply itself was already streamed by show_text
        if result.status == "error":
            print(f"[error] {result.text} Is the model server (above) running?")
        elif result.status != "done":
            print(f"[{result.status}] {result.text}")
        print(
            f"({session.model_calls} model calls, {session.tool_calls} tool calls; "
            f"tokens: {session.usage.prompt_tokens} prompt, "
            f"{session.usage.completion_tokens} completion, "
            f"{session.usage.total_tokens} total)"
        )


def ask_user(preview: str, read_line: Callable[[str], str] = input) -> bool:
    """Show the diff or command; only 'y' or 'yes' approves. Ctrl+C propagates."""
    print(f"\n{preview}")
    try:
        answer = read_line("Allow? [y/n] ")
    except EOFError:  # Ctrl+D: no answer is not a yes
        print()
        return False
    return answer.strip().lower() in {"y", "yes"}


def show_text(text: str) -> None:
    """Print each streamed chunk the moment it arrives."""
    print(text, end="", flush=True)


if __name__ == "__main__":
    main()
