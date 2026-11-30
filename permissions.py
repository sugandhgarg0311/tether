"""Policy: decide when to interrupt the user (allow / ask / deny), and what to show.

Policy only. Docker (milestone 4) enforces what a command can physically do, so a
pattern this misses is still contained (ADR 0022: policy vs enforcement).
"""

import difflib
import json
import re
from typing import Literal

Verdict = Literal["allow", "ask", "deny"]

READ_ONLY = {"list_files", "read_file"}  # everything else asks, even unknown names

# spec.md 6. Word boundaries keep 'pseudo', 'git pushd' and 'env.py' asking, not denied.
# ponytail: substring patterns, not a shell parser; 'rm -fr /' or 's''udo' slip to
# 'ask', where the user still sees the exact command.
DENY = re.compile(
    r"\brm\s+-rf\s+/(?=\s|$)|\bsudo\b|\bgit\s+push\b|(?<![\w.])\.env\b(?!\w)"
)


class PermissionGate:
    def check(self, name: str, raw_args: str) -> Verdict:
        if name in READ_ONLY:
            return "allow"
        if name == "bash" and DENY.search(command_of(raw_args)):
            return "deny"
        return "ask"

    def format_preview(self, name: str, raw_args: str) -> str:
        """What the user sees before a bash command runs."""
        return f"Run in the sandbox:\n  {command_of(raw_args)}"

    def diff(self, path: str, before: str, after: str) -> str:
        """A unified diff of one file edit, for the y/n prompt."""
        lines = difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            f"a/{path}",
            f"b/{path}",
        )
        return "".join(lines)


def command_of(raw_args: str) -> str:
    """The bash command, or '' if the arguments are broken (the tool reports that)."""
    try:
        args = json.loads(raw_args)
    except json.JSONDecodeError:
        return ""
    command = args.get("command") if isinstance(args, dict) else None
    return command if isinstance(command, str) else ""
