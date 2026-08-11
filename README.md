# Vibe Agent

**A provider-agnostic "vibe coding" agent.** Give it a natural-language task
and a target directory, and it runs a **plan → act → observe** loop —
reading and writing files, running shell commands — until the task is done
(or a test suite passes) — committing a git checkpoint after every change so
any step can be rolled back.

Comes with a CLI and a local browser UI. The LLM backend is swappable via a
single environment variable — Anthropic, OpenAI, Gemini, Ollama, or any
OpenAI-compatible endpoint — and nothing in the agent loop, tools, or prompt
ever branches on which one you picked.

<p>
  <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-blue">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="Status" src="https://img.shields.io/badge/status-active-brightgreen">
</p>

---

## Table of contents

- [Features](#features)
- [How it works](#how-it-works)
- [Quickstart](#quickstart)
- [Web UI](#web-ui)
- [Switching LLM providers](#switching-llm-providers)
- [Agent tools](#agent-tools)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Design notes](#design-notes)
- [Contributing](#contributing)
- [License](#license)

## Features

- **Plan → act → observe loop.** The model reads code, edits files, and runs
  commands in a loop, observing the results of each action before deciding
  the next one.
- **Provider-agnostic.** Swap between Anthropic, OpenAI, Gemini, Ollama, or
  any OpenAI-compatible endpoint by changing four environment variables —
  no code changes.
- **Sandboxed by design.** Every tool call is confined to `--workdir`; path
  traversal and symlink escapes are rejected, not just naive `..` matching.
- **Objective stop condition.** Pass `--until-tests-pass "<cmd>"` and the
  loop only stops once that command actually exits `0` — it never trusts
  the model's own "I'm done" claim.
- **Git checkpoints for free.** Every file-changing iteration is committed
  automatically, so any step can be inspected or reverted.
- **CLI and web UI.** Run it from the terminal, or drive it from a small
  local Flask app that streams live output over Server-Sent Events.

## How it works

```
   task + workdir
        │
        ▼
 ┌────────────┐   tool calls    ┌──────────────┐
 │   PLAN     │ ───────────────▶│     ACT      │
 │ (LLM call) │                 │ (run a tool) │
 └────────────┘                 └──────────────┘
        ▲                              │
        │                              ▼
        │                      ┌──────────────┐
        └──────────────────────│   OBSERVE    │
                                │ (tool result)│
                                └──────────────┘
        loop until: done, --until-tests-pass exits 0,
                    or --max-iterations is hit
```

## Quickstart

```bash
# 1. Install the SDK for whichever provider you're using (only that one is required)
pip install anthropic          # for AGENT_LLM_PROVIDER=anthropic
pip install openai             # for AGENT_LLM_PROVIDER=openai / ollama / openai_compatible
pip install google-genai       # for AGENT_LLM_PROVIDER=gemini

# 2. Configure the provider
cp .env.example .env
# edit .env, or just export the AGENT_LLM_* vars in your shell

# 3. Run a task
python agent.py \
  --task "Build a FastAPI hello-world app with a /health endpoint and a passing pytest test" \
  --workdir ./scratch \
  --max-iterations 30 \
  --until-tests-pass "pytest"
```

For long specs, use `--task-file spec.md` instead of `--task`.

- `--workdir` is the sandbox root: every tool call is confined to it.
- `--max-iterations` (default 30) caps the loop; it stops gracefully with a
  clear message if hit.
- `--until-tests-pass "<cmd>"` is optional but recommended: instead of
  trusting the model's own "I'm done" claim, the loop only stops once this
  shell command exits `0` in `--workdir`.

Every iteration that changes a file is followed by an automatic
`git add -A && git commit`, so you can inspect or undo any step:

```bash
git -C ./scratch log --oneline
git -C ./scratch revert <sha>
```

## Web UI

```bash
pip install flask
python webapp.py
```

Then open **http://127.0.0.1:5000/**. It wraps `agent.py` as a subprocess
(so the CLI stays the single source of truth for loop behavior) and streams
its stdout live to the browser. Single-run-at-a-time by design — this is a
local dev convenience, not a multi-tenant service.

> **Note:** the web UI has no authentication and its `/api/run` endpoint
> executes the agent — including arbitrary shell commands inside
> `--workdir` — on whatever machine it's running on. Keep it bound to
> `127.0.0.1` and don't expose it to an untrusted network.

## Switching LLM providers

Only the environment variables change — nothing in `agent.py` does.

**Anthropic (Claude):**

```bash
export AGENT_LLM_PROVIDER=anthropic
export AGENT_LLM_MODEL=claude-sonnet-5
export AGENT_LLM_API_KEY=sk-ant-...
```

**Local Ollama:**

```bash
# with an Ollama server already running and a model pulled, e.g.:
#   ollama pull llama3.1

export AGENT_LLM_PROVIDER=ollama
export AGENT_LLM_MODEL=llama3.1
export AGENT_LLM_BASE_URL=http://localhost:11434/v1
# no AGENT_LLM_API_KEY needed
```

`openai` and `gemini` work the same way — see [`.env.example`](.env.example)
for their variables.

## Agent tools

The model is given exactly these tools, all confined to `--workdir`:

| Tool | Purpose |
|---|---|
| `list_files(path, recursive)` | List a directory |
| `read_file(path)` | Read a file's contents |
| `write_file(path, content)` | Full overwrite / create (creates parent dirs) |
| `edit_file(path, old_str, new_str)` | Precise find/replace (fails if `old_str` isn't unique) |
| `run_bash(command, timeout)` | Run a shell command, capturing stdout/stderr/exit code |

## Configuration

All configuration is via environment variables (see [`.env.example`](.env.example)):

| Variable | Required | Description |
|---|---|---|
| `AGENT_LLM_PROVIDER` | Yes | One of `anthropic`, `openai`, `gemini`, `ollama`, `openai_compatible` |
| `AGENT_LLM_MODEL` | Yes | Model name/id understood by the chosen provider |
| `AGENT_LLM_API_KEY` | Depends | Required for hosted providers; not needed for `ollama` |
| `AGENT_LLM_BASE_URL` | Depends | Required for `openai_compatible`; optional override for `ollama` (defaults to `http://localhost:11434/v1`) |

## Project structure

```
vibe-agent/
  agent.py                        # CLI entrypoint, main loop
  webapp.py                       # local web UI (Flask + SSE)
  providers/
    __init__.py                   # get_provider() factory
    base.py                       # LLMProvider ABC, AgentResponse/Message/ToolCall/ToolSchema
    anthropic_provider.py
    openai_provider.py
    gemini_provider.py
    openai_compatible_provider.py # Ollama + any OpenAI-compatible endpoint
  tools.py                        # Sandbox class + tool implementations
  requirements.txt
  README.md
  .env.example
```

## Design notes

- **Normalized types, not provider branching.** `LLMProvider.generate(messages, tools, system_prompt)`
  returns an `AgentResponse(text, tool_calls)`. Each adapter privately
  translates the normalized `Message` history and `ToolSchema` list into its
  own API shape (Anthropic content blocks, OpenAI function-calling messages,
  Gemini `Content`/`FunctionDeclaration`) and translates the raw response
  back. `agent.py` and `tools.py` never import a provider SDK.
- **Errors are typed, not exceptions leaking from SDKs.** Every adapter
  raises `LLMProviderError(retryable=...)`; `agent.py` retries transient
  failures (rate limits, timeouts, 5xx) with exponential backoff and fails
  fast on permanent ones (bad key, bad request). A missing SDK raises
  `MissingDependencyError` naming the exact `pip install` to run.
- **Sandboxing.** `Sandbox._resolve()` rejects absolute paths and resolves
  the final path with symlinks followed, then checks it's still inside the
  root — so both `../../etc/passwd`-style traversal and symlink escapes are
  rejected, not just naive `..` string matching.
- **Objective stop condition.** With `--until-tests-pass`, a model reply
  with no tool calls is *not* treated as done — the loop runs the gate
  command itself and only stops on exit code 0, feeding failures back to
  the model otherwise.

## Contributing

Issues and pull requests are welcome. Please keep the provider abstraction
intact — `agent.py` and `tools.py` should never import a provider SDK
directly.

## License

[MIT](LICENSE)
