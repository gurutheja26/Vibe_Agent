#!/usr/bin/env python3
"""A minimal local web UI for vibe-agent.

Wraps agent.py as a subprocess (so the CLI stays the single source of
truth for loop behavior) and streams its stdout live to the browser over
Server-Sent Events. Single-run-at-a-time by design -- this is a local
dev convenience, not a multi-tenant service.

Run:
    python webapp.py
Then open http://127.0.0.1:5000/
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template_string, request

BASE_DIR = Path(__file__).resolve().parent
AGENT_SCRIPT = BASE_DIR / "agent.py"

app = Flask(__name__)

_runs_lock = threading.Lock()
_runs: dict[str, dict[str, Any]] = {}
_active_run_id: str | None = None


def _reader_thread(run_id: str, proc: subprocess.Popen) -> None:
    run = _runs[run_id]
    for line in proc.stdout:  # type: ignore[union-attr]
        with _runs_lock:
            run["lines"].append(line.rstrip("\n"))
    proc.wait()
    global _active_run_id
    with _runs_lock:
        run["done"] = True
        run["returncode"] = proc.returncode
        if _active_run_id == run_id:
            _active_run_id = None


def _provider_summary() -> dict[str, str]:
    return {
        "provider": os.environ.get("AGENT_LLM_PROVIDER", "(not set)"),
        "model": os.environ.get("AGENT_LLM_MODEL", "(not set)"),
        "base_url": os.environ.get("AGENT_LLM_BASE_URL", "(default)"),
        "api_key": "set" if os.environ.get("AGENT_LLM_API_KEY") else "not set",
    }


@app.route("/")
def index() -> str:
    return render_template_string(INDEX_HTML, provider=_provider_summary())


@app.route("/api/run", methods=["POST"])
def start_run() -> Response:
    global _active_run_id

    with _runs_lock:
        if _active_run_id is not None:
            return jsonify({"error": "A run is already in progress."}), 409

    data = request.get_json(force=True)
    task = (data.get("task") or "").strip()
    workdir = (data.get("workdir") or "").strip()
    max_iterations = str(int(data.get("max_iterations") or 15))
    until_tests_pass = (data.get("until_tests_pass") or "").strip()

    if not task:
        return jsonify({"error": "task is required."}), 400
    if not workdir:
        return jsonify({"error": "workdir is required."}), 400

    cmd = [
        sys.executable,
        "-u",  # belt-and-suspenders: force unbuffered even if agent.py's own reconfigure changes
        str(AGENT_SCRIPT),
        "--task", task,
        "--workdir", workdir,
        "--max-iterations", max_iterations,
    ]
    if until_tests_pass:
        cmd += ["--until-tests-pass", until_tests_pass]

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(BASE_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except OSError as exc:
        return jsonify({"error": f"Failed to launch agent.py: {exc}"}), 500

    run_id = uuid.uuid4().hex
    with _runs_lock:
        _runs[run_id] = {"lines": [], "done": False, "returncode": None, "proc": proc}
        _active_run_id = run_id

    threading.Thread(target=_reader_thread, args=(run_id, proc), daemon=True).start()
    return jsonify({"run_id": run_id})


@app.route("/api/stream/<run_id>")
def stream(run_id: str) -> Response:
    def generate():
        sent = 0
        while True:
            with _runs_lock:
                run = _runs.get(run_id)
                if run is None:
                    yield "event: error\ndata: unknown run_id\n\n"
                    return
                new_lines = run["lines"][sent:]
                sent = len(run["lines"])
                done = run["done"]
                returncode = run["returncode"]

            for line in new_lines:
                for escaped in line.splitlines() or [""]:
                    yield f"data: {escaped}\n"
                yield "\n"

            if done:
                yield f"event: done\ndata: {returncode}\n\n"
                return

            threading.Event().wait(0.3)

    return Response(generate(), mimetype="text/event-stream")


INDEX_HTML = """
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>vibe-agent</title>
<style>
  :root { color-scheme: dark; }
  body { background:#0d1117; color:#c9d1d9; font-family: -apple-system, Segoe UI, sans-serif; margin:0; padding:2rem; }
  h1 { font-size:1.3rem; margin-bottom:0.25rem; }
  .subtitle { color:#8b949e; font-size:0.85rem; margin-bottom:1.5rem; }
  .provider-bar { display:flex; gap:1.75rem; flex-wrap:wrap; background:#161b22; border:1px solid #30363d;
    border-radius:6px; padding:0.75rem 1rem; margin-bottom:1.5rem; font-size:0.85rem; }
  .provider-bar span.k { color:#8b949e; }
  .provider-bar span.v { color:#58a6ff; font-weight:600; }
  .hint { color:#6e7681; font-weight:normal; font-size:0.78rem; }
  .provider-bar .hint { display:block; margin-top:0.15rem; max-width:220px; }
  label .hint { margin-left:0.3rem; }
  form { display:flex; flex-direction:column; gap:0.9rem; max-width:640px; }
  label { font-size:0.85rem; color:#8b949e; margin-bottom:0.3rem; display:block; }
  textarea, input {
    width:100%; background:#0d1117; color:#c9d1d9; border:1px solid #30363d; border-radius:6px;
    padding:0.55rem 0.7rem; font-family:inherit; font-size:0.9rem; box-sizing:border-box;
  }
  textarea { min-height:80px; resize:vertical; }
  .row { display:flex; gap:1rem; }
  .row > div { flex:1; }
  button {
    background:#238636; color:white; border:none; border-radius:6px; padding:0.6rem 1.2rem;
    font-size:0.9rem; cursor:pointer; align-self:flex-start;
  }
  button:disabled { background:#30363d; cursor:not-allowed; }
  #status { font-size:0.85rem; margin:0.75rem 0 0.15rem; color:#8b949e; }
  #status-legend { margin-bottom:0.5rem; }
  #output {
    background:#010409; border:1px solid #30363d; border-radius:6px; padding:1rem;
    font-family: 'Cascadia Code', Consolas, monospace; font-size:0.82rem; white-space:pre-wrap;
    max-height:520px; overflow-y:auto; margin-top:1rem; min-height:100px;
  }
  #error { color:#f85149; font-size:0.85rem; margin-top:0.5rem; }
</style>
</head>
<body>
  <h1>vibe-agent</h1>
  <div class="subtitle">plan &rarr; act &rarr; observe, in your browser</div>

  <div class="provider-bar">
    <div>
      <span class="k">provider:</span> <span class="v">{{ provider.provider }}</span>
      <span class="hint">(which LLM backend the agent talks to)</span>
    </div>
    <div>
      <span class="k">model:</span> <span class="v">{{ provider.model }}</span>
      <span class="hint">(the specific model that backend will run)</span>
    </div>
    <div>
      <span class="k">base_url:</span> <span class="v">{{ provider.base_url }}</span>
      <span class="hint">(API endpoint the provider sends requests to)</span>
    </div>
    <div>
      <span class="k">api_key:</span> <span class="v">{{ provider.api_key }}</span>
      <span class="hint">(credential configured? never shown, just set/not set)</span>
    </div>
  </div>

  <form id="run-form">
    <div>
      <label for="task">Task <span class="hint">(what you want the agent to build or fix, in plain English)</span></label>
      <textarea id="task" required placeholder="Describe what you want the agent to build or fix..."></textarea>
    </div>
    <div class="row">
      <div>
        <label for="workdir">Workdir <span class="hint">(project folder the agent is sandboxed to -- it can only read/write inside here)</span></label>
        <input id="workdir" value="./scratch" required>
      </div>
      <div>
        <label for="max_iterations">Max iterations <span class="hint">(safety cap: agent stops after this many plan-act-observe cycles even if unfinished)</span></label>
        <input id="max_iterations" type="number" value="15" min="1" max="100">
      </div>
    </div>
    <div>
      <label for="until_tests_pass">Test gate command <span class="hint">(optional -- e.g. pytest; must actually exit 0 before the agent can call the task done, instead of trusting its own claim)</span></label>
      <input id="until_tests_pass" placeholder="e.g. python -m pytest -q">
    </div>
    <button id="run-btn" type="submit">Run</button>
  </form>

  <div id="status"></div>
  <div class="hint" id="status-legend">(exit code 0 = success; non-zero = stopped without verified success, e.g. hit the iteration cap or crashed)</div>
  <div id="error"></div>
  <div id="output"></div>

<script>
const form = document.getElementById('run-form');
const btn = document.getElementById('run-btn');
const output = document.getElementById('output');
const status = document.getElementById('status');
const errorBox = document.getElementById('error');

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  errorBox.textContent = '';
  output.textContent = '';
  btn.disabled = true;
  status.textContent = 'starting...';

  const payload = {
    task: document.getElementById('task').value,
    workdir: document.getElementById('workdir').value,
    max_iterations: document.getElementById('max_iterations').value,
    until_tests_pass: document.getElementById('until_tests_pass').value,
  };

  let res;
  try {
    res = await fetch('/api/run', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    });
  } catch (err) {
    errorBox.textContent = 'Request failed: ' + err;
    btn.disabled = false;
    return;
  }

  const data = await res.json();
  if (!res.ok) {
    errorBox.textContent = data.error || 'Failed to start run.';
    btn.disabled = false;
    return;
  }

  status.textContent = 'running (run_id=' + data.run_id + ')...';
  const source = new EventSource('/api/stream/' + data.run_id);

  source.onmessage = (ev) => {
    output.textContent += ev.data + '\\n';
    output.scrollTop = output.scrollHeight;
  };

  source.addEventListener('done', (ev) => {
    status.textContent = 'finished (exit code ' + ev.data + ')';
    source.close();
    btn.disabled = false;
  });

  source.addEventListener('error', (ev) => {
    errorBox.textContent = 'Stream error: ' + (ev.data || 'connection lost');
    source.close();
    btn.disabled = false;
  });
});
</script>
</body>
</html>
"""


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
