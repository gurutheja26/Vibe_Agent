#!/usr/bin/env python3
"""Hosted entry point for Vercel (Python serverless function).

Vercel's Python functions are stateless and short-lived -- there's no
shared memory across invocations and no reliable way to keep a background
subprocess streaming logs to a later request the way the local webapp.py
does. So this endpoint runs the agent loop **synchronously, in-process**,
inside a single request, and returns the full transcript once the run
finishes (or the request hits its time budget). No live streaming here --
for that, run webapp.py locally instead.

Each request gets its own throwaway workdir under /tmp (Vercel's only
writable path); nothing persists between requests.

Configuration (set as Vercel environment variables):
    AGENT_LLM_PROVIDER, AGENT_LLM_MODEL, AGENT_LLM_API_KEY[, AGENT_LLM_BASE_URL]
        Must point at a *hosted* provider (anthropic/openai/gemini) --
        "ollama" won't work here since Vercel can't reach your localhost.
    AGENT_UI_PASSWORD
        Required in practice: without it this endpoint is an
        unauthenticated shell-execution service. See auth.py.
    AGENT_MAX_ITERATIONS_CAP (optional, default 6)
        Hard ceiling on iterations per request, to fit inside the
        function's max duration (see vercel.json).
"""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flask import Flask, jsonify, render_template_string, request

from agent import ensure_git_repo, run_agent_loop
from auth import get_secret_key, register_login_routes, require_auth
from providers import LLMProviderError, MissingDependencyError, get_provider
from tools import Sandbox

app = Flask(__name__)
app.secret_key = get_secret_key()
register_login_routes(app)

_ITER_CAP = int(os.environ.get("AGENT_MAX_ITERATIONS_CAP", "6"))


def _provider_summary() -> dict[str, str]:
    return {
        "provider": os.environ.get("AGENT_LLM_PROVIDER", "(not set)"),
        "model": os.environ.get("AGENT_LLM_MODEL", "(not set)"),
        "base_url": os.environ.get("AGENT_LLM_BASE_URL", "(default)"),
        "api_key": "set" if os.environ.get("AGENT_LLM_API_KEY") else "not set",
        "auth": "enabled" if os.environ.get("AGENT_UI_PASSWORD") else "DISABLED",
    }


@app.route("/")
@require_auth
def index() -> str:
    return render_template_string(INDEX_HTML, provider=_provider_summary(), iter_cap=_ITER_CAP)


@app.route("/api/run", methods=["POST"])
@require_auth
def run() -> tuple:
    data = request.get_json(force=True, silent=True) or {}
    task = (data.get("task") or "").strip()
    if not task:
        return jsonify({"error": "task is required."}), 400

    max_iterations = max(1, min(int(data.get("max_iterations") or _ITER_CAP), _ITER_CAP))
    until_tests_pass = (data.get("until_tests_pass") or "").strip() or None

    try:
        provider = get_provider()
    except (MissingDependencyError, LLMProviderError) as exc:
        return jsonify({"error": f"provider not configured: {exc}"}), 500

    workdir = Path(tempfile.mkdtemp(prefix="vibe-agent-"))
    buf = io.StringIO()
    try:
        sandbox = Sandbox(workdir)
        ensure_git_repo(workdir)
        with contextlib.redirect_stdout(buf):
            print(f"vibe-agent (hosted) starting -- workdir={workdir}")
            print(f"task: {task[:200]}{'...' if len(task) > 200 else ''}")
            print(f"[note] iterations capped at {max_iterations} for this hosted run.")
            exit_code = run_agent_loop(
                provider=provider,
                sandbox=sandbox,
                workdir=workdir,
                task=task,
                max_iterations=max_iterations,
                test_command=until_tests_pass,
            )
    except Exception as exc:  # noqa: BLE001 -- surface any failure to the caller instead of a bare 500
        print(f"\n[error] {exc}", file=buf)
        exit_code = 1
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    return jsonify({"output": buf.getvalue(), "exit_code": exit_code})


INDEX_HTML = """
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>vibe-agent (hosted)</title>
<style>
  :root { color-scheme: light; --purple:#7c3aed; --pink:#ec4899; --teal:#06b6d4; --amber:#f59e0b; --ink:#2c2a3d; }
  * { box-sizing: border-box; }
  body {
    margin:0; padding:2.5rem 1rem; font-family:-apple-system,Segoe UI,sans-serif; color:var(--ink);
    background: radial-gradient(ellipse at 15% -10%, #fde2ff 0%, rgba(253,226,255,0) 55%),
                radial-gradient(ellipse at 85% 0%, #d6f5ff 0%, rgba(214,245,255,0) 55%),
                linear-gradient(160deg, #fff9f0 0%, #fef6ff 45%, #f0fbff 100%);
    display:flex; justify-content:center;
  }
  .card {
    width:100%; max-width:720px; background:#fff; border-radius:16px; padding:1.75rem 2rem 2.25rem;
    box-shadow:0 25px 60px rgba(124,58,237,.14); border:1px solid #f0e6ff;
  }
  h1 { background:linear-gradient(90deg,var(--purple),var(--pink) 55%,var(--amber));
       -webkit-background-clip:text;background-clip:text;color:transparent; letter-spacing:2px; }
  .banner { background:#fff8e6; border:1px solid #f5deb3; color:#8a5a00; padding:.6rem .9rem; border-radius:8px;
            font-size:.82rem; margin-bottom:1.2rem; }
  .provider-bar { display:flex; gap:.6rem; flex-wrap:wrap; margin-bottom:1.4rem; }
  .provider-bar > div { flex:1; min-width:140px; padding:.55rem .8rem; background:#faf7ff; border-radius:8px;
                         border-left:3px solid var(--purple); font-size:.78rem; }
  .provider-bar span.v { display:block; font-weight:700; font-family:monospace; }
  label { font-size:.78rem; color:var(--purple); text-transform:uppercase; font-weight:700; display:block; margin-bottom:.3rem; }
  textarea, input { width:100%; border:1px solid #ecdcff; border-radius:8px; padding:.6rem .8rem; font:inherit;
                     background:#fbf9ff; margin-bottom:1rem; }
  textarea { min-height:90px; font-family:monospace; font-size:.85rem; }
  button { background:linear-gradient(120deg,var(--purple),var(--pink) 60%,var(--amber)); color:#fff; border:none;
           border-radius:8px; padding:.7rem 1.8rem; font-weight:700; text-transform:uppercase; cursor:pointer; }
  button:disabled { opacity:.5; cursor:not-allowed; }
  #output { margin-top:1.2rem; background:#fbf9ff; border:2px solid #ecdcff; border-radius:8px; padding:1rem;
            white-space:pre-wrap; font-family:monospace; font-size:.8rem; max-height:420px; overflow-y:auto; display:none; }
  #status { font-size:.82rem; margin-top:.6rem; color:#6b5f8a; }
</style>
</head>
<body>
  <div class="card">
    <h1>VIBE-AGENT (hosted)</h1>
    {% if provider.auth == "enabled" %}
    <form method="post" action="{{ url_for('logout') }}" style="display:inline;">
      <button type="submit" style="padding:.35rem 1rem; font-size:.7rem; background:#f3edff; color:#7c3aed; box-shadow:none; float:right;">Log out</button>
    </form>
    {% endif %}
    <div class="banner">
      Hosted mode runs synchronously and returns the full log when the run finishes --
      no live streaming, and iterations are capped at {{ iter_cap }} per request.
      For live streaming, run this project locally (<code>python webapp.py</code>).
    </div>
    <div class="provider-bar">
      <div>PROVIDER<span class="v">{{ provider.provider }}</span></div>
      <div>MODEL<span class="v">{{ provider.model }}</span></div>
      <div>API KEY<span class="v">{{ provider.api_key }}</span></div>
      <div>AUTH<span class="v">{{ provider.auth }}</span></div>
    </div>
    <form id="f">
      <label>Task</label>
      <textarea id="task" required placeholder="Describe what you want the agent to build or fix..."></textarea>
      <label>Test gate command (optional)</label>
      <input id="gate" placeholder="e.g. pytest -q">
      <button id="btn" type="submit">Run</button>
    </form>
    <div id="status"></div>
    <pre id="output"></pre>
  </div>
<script>
const f = document.getElementById('f');
const btn = document.getElementById('btn');
const status = document.getElementById('status');
const output = document.getElementById('output');
f.addEventListener('submit', async (e) => {
  e.preventDefault();
  btn.disabled = true;
  status.textContent = 'Running... this can take a minute.';
  output.style.display = 'none';
  try {
    const res = await fetch('/api/run', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        task: document.getElementById('task').value,
        until_tests_pass: document.getElementById('gate').value,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      status.textContent = 'Error: ' + (data.error || res.status);
    } else {
      status.textContent = 'Finished (exit code ' + data.exit_code + ').';
      output.textContent = data.output;
      output.style.display = 'block';
    }
  } catch (err) {
    status.textContent = 'Request failed: ' + err;
  }
  btn.disabled = false;
});
</script>
</body>
</html>
"""
