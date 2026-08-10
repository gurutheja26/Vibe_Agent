"""Sandboxed filesystem and shell tools available to the agent.

All filesystem access goes through :class:`Sandbox`, which resolves every
path against a fixed project root and rejects anything that would escape it
via ``..`` segments, absolute paths, or symlinks pointing outside the root.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from providers.base import ToolSchema

_MAX_READ_CHARS = 100_000
_MAX_OUTPUT_CHARS = 20_000


class SandboxError(Exception):
    """Raised for any tool usage error: path escapes, missing files, etc."""


@dataclass
class BashResult:
    """Result of a sandboxed shell command."""

    command: str
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool


class Sandbox:
    """Confines file and shell operations to a single project root directory."""

    def __init__(self, root: str | Path) -> None:
        root_path = Path(root)
        root_path.mkdir(parents=True, exist_ok=True)
        self.root = root_path.resolve()

    def _resolve(self, path: str) -> Path:
        """Resolve ``path`` relative to the sandbox root, rejecting escapes."""
        if not path or path == ".":
            return self.root

        candidate = Path(path)
        if candidate.is_absolute():
            raise SandboxError(f"Absolute paths are not allowed: '{path}'")

        resolved = (self.root / candidate).resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError:
            raise SandboxError(f"Path '{path}' escapes the sandbox root.") from None
        return resolved

    def list_files(self, path: str = ".", recursive: bool = False) -> str:
        base = self._resolve(path)
        if not base.exists():
            raise SandboxError(f"Path '{path}' does not exist.")
        if not base.is_dir():
            raise SandboxError(f"Path '{path}' is not a directory.")

        entries = base.rglob("*") if recursive else base.iterdir()
        lines: list[str] = []
        for entry in sorted(entries, key=lambda e: str(e).lower()):
            rel = entry.relative_to(self.root).as_posix()
            lines.append(f"{rel}/" if entry.is_dir() else rel)

        return "\n".join(lines) if lines else "(empty directory)"

    def read_file(self, path: str) -> str:
        target = self._resolve(path)
        if not target.exists():
            raise SandboxError(f"File '{path}' does not exist.")
        if not target.is_file():
            raise SandboxError(f"'{path}' is not a file.")

        try:
            content = target.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise SandboxError(f"File '{path}' is not valid UTF-8 text: {exc}") from exc

        return _truncate(content, _MAX_READ_CHARS)

    def write_file(self, path: str, content: str) -> str:
        target = self._resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to '{path}'."

    def edit_file(self, path: str, old_str: str, new_str: str) -> str:
        target = self._resolve(path)
        if not target.exists():
            raise SandboxError(f"File '{path}' does not exist.")

        content = target.read_text(encoding="utf-8")
        occurrences = content.count(old_str)
        if occurrences == 0:
            raise SandboxError(f"old_str was not found in '{path}'. No changes made.")
        if occurrences > 1:
            raise SandboxError(
                f"old_str appears {occurrences} times in '{path}'; it must be unique. "
                "Include more surrounding context to disambiguate."
            )

        target.write_text(content.replace(old_str, new_str, 1), encoding="utf-8")
        return f"Applied edit to '{path}'."

    def run_bash(self, command: str, timeout: int = 60) -> BashResult:
        try:
            completed = subprocess.run(
                command,
                shell=True,
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            return BashResult(
                command=command,
                exit_code=None,
                stdout=_truncate(stdout, _MAX_OUTPUT_CHARS),
                stderr=_truncate(stderr, _MAX_OUTPUT_CHARS),
                timed_out=True,
            )

        return BashResult(
            command=command,
            exit_code=completed.returncode,
            stdout=_truncate(completed.stdout, _MAX_OUTPUT_CHARS),
            stderr=_truncate(completed.stderr, _MAX_OUTPUT_CHARS),
            timed_out=False,
        )


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return text[:limit] + f"\n... [truncated, {omitted} more characters omitted]"


# ---------------------------------------------------------------------------
# Provider-agnostic tool schemas
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: list[ToolSchema] = [
    ToolSchema(
        name="list_files",
        description="List files and directories under a path within the project. "
        "Directories are suffixed with '/'.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the project root. Defaults to '.'."},
                "recursive": {"type": "boolean", "description": "List recursively. Defaults to false."},
            },
            "required": [],
        },
    ),
    ToolSchema(
        name="read_file",
        description="Read the full text contents of a file.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the project root."},
            },
            "required": ["path"],
        },
    ),
    ToolSchema(
        name="write_file",
        description="Write content to a file, fully overwriting it (or creating it, including any "
        "missing parent directories). Use for new files or full rewrites.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the project root."},
                "content": {"type": "string", "description": "The full new content of the file."},
            },
            "required": ["path", "content"],
        },
    ),
    ToolSchema(
        name="edit_file",
        description="Replace an exact, unique substring within an existing file. Cheaper and more "
        "precise than rewriting the whole file. Fails if old_str is not found exactly once.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the project root."},
                "old_str": {"type": "string", "description": "Exact text to find (must appear exactly once)."},
                "new_str": {"type": "string", "description": "Text to replace it with."},
            },
            "required": ["path", "old_str", "new_str"],
        },
    ),
    ToolSchema(
        name="run_bash",
        description="Run a shell command in the project directory and capture stdout, stderr, and "
        "exit code. Use it to run tests, builds, linters, or other commands.",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The shell command to run."},
                "timeout": {"type": "integer", "description": "Timeout in seconds. Defaults to 60."},
            },
            "required": ["command"],
        },
    ),
]


def execute_tool(sandbox: Sandbox, name: str, tool_input: dict[str, Any]) -> tuple[str, bool]:
    """Dispatch a tool call to the sandbox and return ``(result_text, is_error)``.

    Errors (bad paths, missing files, non-unique edits, etc.) are caught and
    returned as normal tool results with ``is_error=True`` so the model can
    see and react to them, rather than crashing the agent loop.
    """
    try:
        if name == "list_files":
            return sandbox.list_files(tool_input.get("path", "."), bool(tool_input.get("recursive", False))), False

        if name == "read_file":
            return sandbox.read_file(tool_input["path"]), False

        if name == "write_file":
            return sandbox.write_file(tool_input["path"], tool_input["content"]), False

        if name == "edit_file":
            return sandbox.edit_file(tool_input["path"], tool_input["old_str"], tool_input["new_str"]), False

        if name == "run_bash":
            timeout = int(tool_input.get("timeout", 60))
            result = sandbox.run_bash(tool_input["command"], timeout=timeout)
            status = "TIMED OUT" if result.timed_out else f"exit code {result.exit_code}"
            text = (
                f"$ {result.command}\n[{status}]\n"
                f"--- stdout ---\n{result.stdout}\n"
                f"--- stderr ---\n{result.stderr}"
            )
            return text, result.timed_out or (result.exit_code not in (0, None))

        return f"Unknown tool '{name}'.", True

    except SandboxError as exc:
        return str(exc), True
    except KeyError as exc:
        return f"Missing required argument {exc} for tool '{name}'.", True
