"""File tools. Each takes (session, validated args) and returns a ToolResult."""

import os
from pathlib import Path

from pydantic import BaseModel, Field

from harness.session import Session
from harness.tools.registry import Edit, ToolError, ToolResult, ToolSpec

DEFAULT_LIMIT = 200  # lines per read when the model gives no limit
PATH = Field(description="File path relative to the project root, e.g. 'src/app.py'.")


def inside_project(session: Session, path: str) -> Path:
    """The real path of `path`, or ToolError if it lands outside the project root."""
    root = os.path.realpath(session.cwd)
    # realpath follows `..` and symlinks first, so a path can't sneak out after the check.
    full = os.path.realpath(os.path.join(root, path))
    try:
        inside = os.path.commonpath([root, full]) == root
    except ValueError:  # Windows: the two paths are on different drives
        inside = False
    if not inside:
        raise ToolError(
            f"'{path}' is outside the project. "
            "Use a path relative to the project root, like 'src/app.py'."
        )
    if is_secret(Path(full).relative_to(root)):
        raise ToolError(
            f"'{path}' is a secret file (.env or .git), so file tools may not open it. "
            "Don't retry; ask the user if you need something from it."
        )
    return Path(full)


def is_secret(relative: Path) -> bool:
    """`.env`, `.env.*` or anything under a `.git` folder, in any case (Windows)."""
    # Checked on the resolved path, so a symlink named 'notes' -> .env is caught too.
    parts = [part.lower() for part in relative.parts]
    name = parts[-1] if parts else ""
    return ".git" in parts or name == ".env" or name.startswith(".env.")


def read_text_lines(full: Path, path: str) -> list[str]:
    """The file's lines, or a ToolError that uses the model's own `path` (not ours)."""
    if full.is_dir():  # Windows reports reading a folder as "Permission denied"
        raise ToolError(
            f"'{path}' is a folder, not a file. Give the path of a file inside it."
        )
    try:
        return full.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        raise ToolError(
            f"'{path}' does not exist. Check the path; it is relative to the project root."
        ) from None
    except UnicodeDecodeError:
        raise ToolError(
            f"'{path}' is not a UTF-8 text file. read_file only reads text, not images or binaries."
        ) from None


class ReadFileArgs(BaseModel):
    path: str = PATH
    offset: int = Field(1, ge=1, description="First line to show, counting from 1.")
    limit: int = Field(
        DEFAULT_LIMIT,
        ge=1,
        description=f"Most lines to show (default {DEFAULT_LIMIT}).",
    )


def read_file(session: Session, args: ReadFileArgs) -> ToolResult:
    full = inside_project(session, args.path)
    lines = read_text_lines(full, args.path)
    session.files_read[full] = full.stat().st_mtime  # edits check this later

    start = args.offset  # counts from 1, like the numbers the model sees
    chunk = lines[start - 1 : start - 1 + args.limit]
    numbered = [f"{n:>5}  {line}" for n, line in enumerate(chunk, start=start)]
    last = start - 1 + len(chunk)
    if start > 1 or last < len(lines):  # only part of the file was shown
        numbered.append(
            f"[lines {start}-{last} of {len(lines)}. Use offset to read more.]"
        )
    return ToolResult("\n".join(numbered))


IGNORED_DIRS = {".git", "node_modules", "__pycache__", ".venv", "dist", "build"}
MAX_ENTRIES = 200  # spec.md 5


class ListFilesArgs(BaseModel):
    path: str = Field(
        ".", description="Folder relative to the project root; '.' is the root."
    )
    max_depth: int = Field(
        2, ge=1, description="How many folder levels to list (default 2)."
    )


def list_files(session: Session, args: ListFilesArgs) -> ToolResult:
    full = inside_project(session, args.path)
    if not full.exists():
        raise ToolError(
            f"'{args.path}' does not exist. Call list_files with path '.' to see the project."
        )
    if not full.is_dir():
        raise ToolError(
            f"'{args.path}' is a file, not a folder. Read it with read_file."
        )

    root = Path(os.path.realpath(session.cwd))
    entries: list[str] = []
    # ponytail: walks every listed folder even past the 200 cap, so the footer can count.
    for folder, dirs, files in os.walk(full):
        here = Path(folder)
        dirs[:] = [d for d in dirs if d not in IGNORED_DIRS and not is_secret(Path(d))]
        entries += [(here / d).relative_to(root).as_posix() + "/" for d in dirs]
        entries += [
            (here / f).relative_to(root).as_posix()
            for f in files
            if not is_secret(Path(f))
        ]
        if len(here.relative_to(full).parts) + 1 >= args.max_depth:
            dirs[:] = []  # listed above, but not entered

    if not entries:
        return ToolResult(f"'{args.path}' is empty.")
    entries.sort()
    if len(entries) > MAX_ENTRIES:
        total = len(entries)
        entries[MAX_ENTRIES:] = [
            f"[{MAX_ENTRIES} of {total} entries shown. List a subfolder (path) to see the rest.]"
        ]
    return ToolResult("\n".join(entries))


class WriteFileArgs(BaseModel):
    path: str = PATH
    content: str = Field(description="The complete new content of the file.")


def read_raw(full: Path) -> tuple[str, bool]:
    """The file's exact text, and whether its first line break is \\r\\n (ADR 0019)."""
    # newline="": see the real line endings, so they are kept on write.
    with full.open(encoding="utf-8", newline="") as f:
        text = f.read()
    first_line, newline, _ = text.partition("\n")
    return text, bool(newline) and first_line.endswith("\r")


def save(session: Session, full: Path, text: str) -> None:
    """Write exactly `text`, then count the file as read at its new mtime."""
    full.parent.mkdir(parents=True, exist_ok=True)
    # newline="": write exactly these characters; Windows would turn \n into \r\n.
    with full.open("w", encoding="utf-8", newline="") as f:
        f.write(text)
    session.files_read[full] = full.stat().st_mtime


def with_endings(text: str, crlf: bool) -> str:
    """The model's text with every line break as \\n, or as \\r\\n for a CRLF file."""
    text = text.replace("\r\n", "\n")
    return text.replace("\n", "\r\n") if crlf else text


def check_fresh(session: Session, full: Path, path: str) -> None:
    """Edits need a prior read_file of this file, and an mtime unchanged since then."""
    if full not in session.files_read:
        raise ToolError(
            f"'{path}' was not read this session. "
            "Read it with read_file first, then try again."
        )
    if full.stat().st_mtime != session.files_read[full]:
        raise ToolError(
            f"'{path}' changed since you last read it. "
            "Read it again with read_file, then try again."
        )


def plan_write_file(session: Session, args: WriteFileArgs) -> Edit:
    full = inside_project(session, args.path)
    if not full.exists():  # a new file needs no read first, and gets the text as sent
        return Edit(args.path, full, "", args.content)
    check_fresh(session, full, args.path)
    before, crlf = read_raw(full)
    return Edit(args.path, full, before, with_endings(args.content, crlf))  # ADR 0019


def write_file(session: Session, args: WriteFileArgs) -> ToolResult:
    # Planned again, not reused: the file may change while the user decides y/n.
    edit = plan_write_file(session, args)
    existed = edit.full.exists()
    save(
        session, edit.full, edit.after
    )  # the model knows what it wrote: counts as read
    return ToolResult(f"{'Updated' if existed else 'Created'} '{args.path}'.")


class StrReplaceArgs(BaseModel):
    path: str = PATH
    old_str: str = Field(description="The exact text to replace, without line numbers.")
    new_str: str = Field(description="The text to put in its place.")


def plan_str_replace(session: Session, args: StrReplaceArgs) -> Edit:
    return replace_once(session, args)[0]


def str_replace(session: Session, args: StrReplaceArgs) -> ToolResult:
    edit, first = replace_once(session, args)  # planned again: see write_file
    save(session, edit.full, edit.after)
    edited = args.new_str.replace("\r\n", "\n").split("\n")
    numbered = [f"{n:>5}  {line}" for n, line in enumerate(edited, start=first)]
    return ToolResult(f"Edited '{args.path}':\n" + "\n".join(numbered))


def replace_once(session: Session, args: StrReplaceArgs) -> tuple[Edit, int]:
    """The edit, and the line number where the new text starts."""
    full = inside_project(session, args.path)
    check_fresh(session, full, args.path)
    text, crlf = read_raw(full)
    old = with_endings(args.old_str, crlf)
    new = with_endings(args.new_str, crlf)

    at = text.find(old)
    if at == -1:
        raise ToolError(
            f"old_str was not found in '{args.path}'. It must match the file exactly, "
            "including spaces and indentation. Read the file again and copy the text "
            "without the line numbers that read_file adds."
        )
    if (count := text.count(old)) > 1:
        raise ToolError(
            f"old_str appears {count} times in '{args.path}', so the edit is ambiguous. "
            "Add surrounding lines to old_str to make it unique."
        )
    after = text[:at] + new + text[at + len(old) :]
    return Edit(args.path, full, text, after), text[:at].count("\n") + 1


LIST_FILES = ToolSpec(
    name="list_files",
    description=(
        "List the files and folders in a project folder, as paths from the project root; "
        "folders end in '/'. Use it to find files before reading them. "
        "Shows max_depth levels (default 2) and at most 200 entries. "
        "Skips .git, node_modules, __pycache__, .venv, dist, build and .env files."
    ),
    parameters=ListFilesArgs,
    handler=list_files,
    risk="read",
    sandboxed=False,
)

READ_FILE = ToolSpec(
    name="read_file",
    description=(
        "Read a text file in the project and return its lines with line numbers. "
        "Read a file before answering questions about it; don't guess its contents. "
        "For a long file, pass offset and limit; the output says when more lines exist. "
        "Paths are relative to the project root. It cannot read folders, images or binaries."
    ),
    parameters=ReadFileArgs,
    handler=read_file,
    risk="read",
    sandboxed=False,
)

WRITE_FILE = ToolSpec(
    name="write_file",
    description=(
        "Create a new file, or replace the whole content of an existing one. "
        "To change part of an existing file, use str_replace instead. "
        "An existing file must be read with read_file first. "
        "Missing folders are created. Paths are relative to the project root."
    ),
    parameters=WriteFileArgs,
    handler=write_file,
    risk="write",
    sandboxed=False,
    plan=plan_write_file,
)

STR_REPLACE = ToolSpec(
    name="str_replace",
    description=(
        "Replace one exact snippet in a file you have already read with read_file. "
        "old_str must match the file exactly (spaces, indentation) and appear once; "
        "add surrounding lines to make it unique. Do not include the line numbers "
        "shown by read_file. To create a file or rewrite all of it, use write_file."
    ),
    parameters=StrReplaceArgs,
    handler=str_replace,
    risk="write",
    sandboxed=False,
    plan=plan_str_replace,
)
