#!/usr/bin/env python3
"""vibe-agent: an autonomous coding CLI agent.

Give it a natural-language task and a target project directory; it runs a
plan -> act -> observe loop (read/write files, run shell commands) using
whichever LLM backend is configured via the AGENT_LLM_* environment
variables, committing a git checkpoint after every iteration that changes
files, until the model reports the task done (optionally gated behind a
passing test command) or the iteration cap is hit.
"""

from __future__ import annotations

import argparse
import random
import subprocess
import sys
import time
from pathlib import Path

from providers import LLMProviderError, MissingDependencyError, get_provider
from providers.base import AgentResponse, LLMProvider, Message, ToolCall
from tools import Sandbox, TOOL_SCHEMAS, execute_tool

# Model output can contain arbitrary Unicode (curly quotes, box-drawing
# characters, emoji) regardless of the terminal's default codepage (e.g.
# cp1252 on Windows). Re-encode streams so printing that text never crashes
# the loop. Force line buffering too: Python block-buffers stdout whenever
# it isn't a TTY (e.g. piped into a subprocess by webapp.py), which would
# otherwise silently delay every "live" print until the internal buffer
# fills or the process exits.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

SYSTEM_PROMPT = """\
You are an autonomous coding agent working inside a sandboxed project directory.
You have tools to list, read, write, and edit files, and to run shell commands
in that directory. You cannot access anything outside it.

Work iteratively: on each turn, decide the single next useful step, take it
with a tool call, and use the result to decide what to do next. Prefer
`edit_file` for small, targeted changes and reserve `write_file` for new
files or full rewrites.

Always verify your own work before declaring it done: run the relevant
tests, build, or linter with `run_bash` and check that it actually passes.
Do not claim the task is complete without having run something that proves
it. If a command fails or an edit is rejected, read the error carefully,
adjust your approach, and try again rather than repeating the same action.

When, and only when, you are confident the task is fully implemented and
verified, reply with a plain text message containing NO tool calls,
summarizing what you did and how you verified it. That plain-text,
tool-call-free reply is the sole signal that ends the session, so do not
send one until the work is actually finished.
"""

_DISPLAY_TRUNCATE = 1500
_MAX_RETRIES = 5
_BASE_BACKOFF_SECONDS = 2.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="agent.py",
        description="Autonomous plan-act-observe coding agent with a pluggable LLM backend.",
    )
    task_group = parser.add_mutually_exclusive_group(required=True)
    task_group.add_argument("--task", type=str, help="Natural-language task description.")
    task_group.add_argument("--task-file", type=str, help="Path to a file containing a long task spec.")

    parser.add_argument("--workdir", type=str, required=True, help="Target project directory (sandboxed).")
    parser.add_argument("--max-iterations", type=int, default=30, help="Max loop iterations (default: 30).")
    parser.add_argument(
        "--until-tests-pass",
        type=str,
        default=None,
        metavar="TEST_COMMAND",
        help="Only stop once this command (run via the shell in --workdir) exits 0, "
        "not merely when the model claims completion.",
    )
    return parser.parse_args(argv)


def load_task(args: argparse.Namespace) -> str:
    if args.task_file:
        path = Path(args.task_file)
        if not path.is_file():
            print(f"error: --task-file '{args.task_file}' does not exist.", file=sys.stderr)
            sys.exit(2)
        return path.read_text(encoding="utf-8")
    return args.task


def ensure_git_repo(workdir: Path) -> None:
    if (workdir / ".git").is_dir():
        return
    try:
        result = subprocess.run(["git", "init"], cwd=workdir, capture_output=True, text=True)
    except FileNotFoundError:
        print("warning: 'git' is not installed -- checkpoint commits will be skipped.", file=sys.stderr)
        return
    if result.returncode != 0:
        print(f"warning: 'git init' failed: {result.stderr.strip()}", file=sys.stderr)


def git_commit(workdir: Path, message: str) -> str | None:
    """Stage and commit all changes. Returns the short commit hash, or None
    if there was nothing to commit, git is unavailable, or git failed.
    """
    try:
        subprocess.run(["git", "add", "-A"], cwd=workdir, capture_output=True, text=True)
        result = subprocess.run(["git", "commit", "-m", message], cwd=workdir, capture_output=True, text=True)

        if result.returncode != 0 and "Please tell me who you are" in result.stderr:
            subprocess.run(
                ["git", "config", "user.email", "vibe-agent@local"], cwd=workdir, capture_output=True, text=True
            )
            subprocess.run(["git", "config", "user.name", "vibe-agent"], cwd=workdir, capture_output=True, text=True)
            result = subprocess.run(["git", "commit", "-m", message], cwd=workdir, capture_output=True, text=True)

        if result.returncode != 0:
            return None

        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=workdir, capture_output=True, text=True)
        return rev.stdout.strip() if rev.returncode == 0 else None
    except FileNotFoundError:
        return None


def generate_with_retry(
    provider: LLMProvider,
    messages: list[Message],
    system_prompt: str,
) -> AgentResponse:
    """Call provider.generate(), retrying transient failures with backoff."""
    last_error: LLMProviderError | None = None
    for attempt in range(_MAX_RETRIES):
        try:
            return provider.generate(messages, TOOL_SCHEMAS, system_prompt)
        except LLMProviderError as exc:
            last_error = exc
            if not exc.retryable or attempt == _MAX_RETRIES - 1:
                raise
            delay = _BASE_BACKOFF_SECONDS * (2**attempt) + random.uniform(0, 1)
            print(f"  [retry] transient error: {exc} -- retrying in {delay:.1f}s "
                  f"(attempt {attempt + 1}/{_MAX_RETRIES})", file=sys.stderr)
            time.sleep(delay)
    assert last_error is not None
    raise last_error


def _truncate_for_display(text: str) -> str:
    if len(text) <= _DISPLAY_TRUNCATE:
        return text
    return text[:_DISPLAY_TRUNCATE] + f"\n... [{len(text) - _DISPLAY_TRUNCATE} more chars, truncated for display]"


def _format_call_input(call: ToolCall) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in call.input.items())


def run_agent_loop(
    provider: LLMProvider,
    sandbox: Sandbox,
    workdir: Path,
    task: str,
    max_iterations: int,
    test_command: str | None,
) -> int:
    """Run the plan -> act -> observe loop. Returns a process exit code."""
    messages: list[Message] = [Message(role="user", content=task)]

    for iteration in range(1, max_iterations + 1):
        print(f"\n===== iteration {iteration}/{max_iterations} =====")

        try:
            response = generate_with_retry(provider, messages, SYSTEM_PROMPT)
        except LLMProviderError as exc:
            print(f"error: LLM call failed permanently: {exc}", file=sys.stderr)
            return 1

        if response.text:
            print(f"\n[model]\n{_truncate_for_display(response.text)}")

        if not response.tool_calls:
            if test_command:
                print(f"\n[verify] model claims done; running gate command: {test_command}")
                gate = sandbox.run_bash(test_command, timeout=300)
                if gate.exit_code == 0 and not gate.timed_out:
                    print("[verify] gate command passed. Task complete.")
                    return 0

                print(f"[verify] gate command did not pass (exit={gate.exit_code}, timed_out={gate.timed_out}). "
                      "Continuing.")
                messages.append(Message(role="assistant", content=response.text))
                messages.append(
                    Message(
                        role="user",
                        content=(
                            f"The gate command `{test_command}` has not passed yet.\n"
                            f"exit_code={gate.exit_code} timed_out={gate.timed_out}\n"
                            f"--- stdout ---\n{gate.stdout}\n--- stderr ---\n{gate.stderr}\n\n"
                            "Keep working: diagnose the failure and fix it. Only stop with a plain-text, "
                            "no-tool-call reply once this command actually passes."
                        ),
                    )
                )
                continue

            print("\n[done] Model reported task completion (no test gate configured).")
            return 0

        messages.append(Message(role="assistant", content=response.text, tool_calls=response.tool_calls))

        files_changed = False
        for call in response.tool_calls:
            print(f"\n[tool] {call.name}({_format_call_input(call)})")
            result_text, is_error = execute_tool(sandbox, call.name, call.input)
            label = "error" if is_error else "result"
            print(f"[{label}] {_truncate_for_display(result_text)}")

            if call.name in ("write_file", "edit_file") and not is_error:
                files_changed = True

            messages.append(
                Message(
                    role="tool_result",
                    content=result_text,
                    tool_call_id=call.id,
                    tool_name=call.name,
                    is_error=is_error,
                )
            )

        if files_changed:
            commit_hash = git_commit(workdir, f"vibe-agent: iteration {iteration}")
            if commit_hash:
                print(f"\n[checkpoint] committed as {commit_hash}")

    print(f"\n[stopped] Reached the max-iterations cap ({max_iterations}) without the model or test "
          "gate signaling completion.")
    return 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    task = load_task(args)

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    workdir = workdir.resolve()

    try:
        provider = get_provider()
    except MissingDependencyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except LLMProviderError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    sandbox = Sandbox(workdir)
    ensure_git_repo(workdir)

    print(f"vibe-agent starting -- workdir={workdir}")
    print(f"task: {task.strip()[:200]}{'...' if len(task.strip()) > 200 else ''}")

    try:
        return run_agent_loop(
            provider=provider,
            sandbox=sandbox,
            workdir=workdir,
            task=task,
            max_iterations=args.max_iterations,
            test_command=args.until_tests_pass,
        )
    except KeyboardInterrupt:
        print("\n[interrupted] Stopped by user.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
