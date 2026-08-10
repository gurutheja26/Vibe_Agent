# vibe-agent

A CLI "vibe coding" agent: give it a natural-language task and a target
project directory, and it runs a **plan -> act -> observe** loop -- reading
and writing files, running shell commands -- until the task is done (or a
test suite passes), committing a git checkpoint after every change so any
step can be rolled back.

The LLM backend is swappable via **one environment variable**. The agent
loop, tools, and prompt never branch on provider -- they only ever talk to
the `LLMProvider` interface in `providers/base.py`.

## Setup

```bash
# 1. Install the SDK for whichever provider you're using (only that one is required)
pip install anthropic          # for AGENT_LLM_PROVIDER=anthropic
pip install openai             # for AGENT_LLM_PROVIDER=openai / ollama / openai_compatible
pip install google-genai       # for AGENT_LLM_PROVIDER=gemini

# 2. Configure the provider
cp .env.example .env
# edit .env, or just export the AGENT_LLM_* vars in your shell
```

## Usage

```bash
python agent.py \
  --task "Build a FastAPI hello-world app with a /health endpoint and a passing pytest test" \
  --workdir ./scratch \
  --max-iterations 30 \
  --until-tests-pass "pytest"
```

For long specs, use `--task-file spec.md` instead of `--task`.

- `--workdir` is the sandbox root: every tool call is confined to it (paths
  that try to escape via `../`, absolute paths, or symlinks are rejected).
- `--max-iterations` (default 30) caps the loop; it stops gracefully with a
  clear message if hit.
- `--until-tests-pass "<cmd>"` is optional but recommended: instead of
  trusting the model's own "I'm done" claim, the loop only stops once this
  shell command exits 0 in `--workdir`. Without it, the loop stops as soon
  as the model replies with plain text and no further tool calls.

Every iteration that changes a file is followed by an automatic
`git add -A && git commit`, so you can inspect or undo any step:

```bash
git -C ./scratch log --oneline
git -C ./scratch revert <sha>
```

## Switching providers

Only the environment variables change -- nothing in `agent.py` does.

### Example 1: Anthropic (Claude)

```bash
export AGENT_LLM_PROVIDER=anthropic
export AGENT_LLM_MODEL=claude-sonnet-5
export AGENT_LLM_API_KEY=sk-ant-...

python agent.py \
  --task "Add a /health endpoint that returns {\"status\": \"ok\"} and a pytest test for it" \
  --workdir ./scratch \
  --until-tests-pass "pytest"
```

### Example 2: local Ollama model

```bash
# with an Ollama server already running and a model pulled, e.g.:
#   ollama pull llama3.1

export AGENT_LLM_PROVIDER=ollama
export AGENT_LLM_MODEL=llama3.1
export AGENT_LLM_BASE_URL=http://localhost:11434/v1
# no AGENT_LLM_API_KEY needed

python agent.py \
  --task "Add a /health endpoint that returns {\"status\": \"ok\"} and a pytest test for it" \
  --workdir ./scratch \
  --until-tests-pass "pytest"
```

Same task, same CLI, same code path -- only the four `AGENT_LLM_*` values
changed. `openai` and `gemini` work the same way; see `.env.example` for
their variables.

## Agent tools

The model is given exactly these tools, all confined to `--workdir`:

| tool | purpose |
|---|---|
| `list_files(path, recursive)` | list a directory |
| `read_file(path)` | read a file's contents |
| `write_file(path, content)` | full overwrite / create (creates parent dirs) |
| `edit_file(path, old_str, new_str)` | precise find/replace (fails if `old_str` isn't unique) |
| `run_bash(command, timeout)` | run a shell command, capturing stdout/stderr/exit code |

## Project structure

```
vibe-agent/
  agent.py                        # CLI entrypoint, main loop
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
  root -- so both `../../etc/passwd`-style traversal and symlink escapes are
  rejected, not just naive `..` string matching.
- **Objective stop condition.** With `--until-tests-pass`, a model reply
  with no tool calls is *not* treated as done -- the loop runs the gate
  command itself and only stops on exit code 0, feeding failures back to the
  model otherwise.
