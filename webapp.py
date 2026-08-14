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

from auth import get_secret_key, register_login_routes, require_auth

BASE_DIR = Path(__file__).resolve().parent
AGENT_SCRIPT = BASE_DIR / "agent.py"

app = Flask(__name__)
app.secret_key = get_secret_key()
register_login_routes(app)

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


def _provider_summary() -> dict[str, Any]:
    return {
        "provider": os.environ.get("AGENT_LLM_PROVIDER", "(not set)"),
        "model": os.environ.get("AGENT_LLM_MODEL", "(not set)"),
        "base_url": os.environ.get("AGENT_LLM_BASE_URL", "(default)"),
        "api_key": "set" if os.environ.get("AGENT_LLM_API_KEY") else "not set",
        "auth_enabled": bool(os.environ.get("AGENT_UI_PASSWORD")),
    }


@app.route("/")
@require_auth
def index() -> str:
    return render_template_string(INDEX_HTML, provider=_provider_summary())


@app.route("/api/run", methods=["POST"])
@require_auth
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
@require_auth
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
  :root {
    color-scheme: light;
    --purple: #7c3aed; --pink: #ec4899; --teal: #06b6d4; --amber: #f59e0b;
    --green: #16a34a; --red: #ef4444; --ink: #2c2a3d;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body {
    margin:0; padding:2.5rem 1rem;
    font-family: -apple-system, Segoe UI, sans-serif;
    color:var(--ink);
    background:
      radial-gradient(ellipse at 15% -10%, #fde2ff 0%, rgba(253,226,255,0) 55%),
      radial-gradient(ellipse at 85% 0%, #d6f5ff 0%, rgba(214,245,255,0) 55%),
      linear-gradient(160deg, #fff9f0 0%, #fef6ff 45%, #f0fbff 100%);
    display:flex; justify-content:center;
  }

  /* ---------- chassis ---------- */
  .device {
    position:relative;
    width:100%; max-width:760px;
    background: #ffffff;
    border-radius: 22px;
    padding: 1.75rem 2rem 2.25rem;
    box-shadow:
      0 25px 60px rgba(124,58,237,.14),
      0 2px 0 rgba(255,255,255,.6) inset,
      0 0 0 1px rgba(124,58,237,.08);
    border: 1px solid #f0e6ff;
    background-image:
      linear-gradient(90deg, var(--purple), var(--pink), var(--amber), var(--teal));
    background-repeat: no-repeat;
    background-size: 100% 6px;
  }
  .device::before {
    content:""; position:absolute; inset:6px 0 0 0; top:6px; left:0; right:0; bottom:0;
    background:#ffffff; border-radius: 0 0 22px 22px; z-index:0;
  }
  .device > * { position:relative; z-index:1; }
  .screw { display:none; }

  /* ---------- nameplate ---------- */
  .nameplate { text-align:center; margin-bottom:1.4rem; }
  .power-led {
    display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:8px;
    background: radial-gradient(circle at 35% 30%, #fff3d0, var(--amber) 60%, #b9740a 100%);
    box-shadow: 0 0 7px 2px rgba(245,158,11,.6);
    vertical-align:middle;
  }
  h1 {
    display:inline-block; margin:0; font-size:1.6rem; letter-spacing:3px; font-weight:800;
    background: linear-gradient(90deg, var(--purple), var(--pink) 55%, var(--amber));
    -webkit-background-clip: text; background-clip: text; color: transparent;
  }
  .subtitle { color:#8b7fa8; font-size:0.78rem; margin-top:0.35rem; letter-spacing:1px; }

  /* ---------- status strip ---------- */
  .provider-bar {
    display:flex; gap:0.7rem; flex-wrap:wrap;
    background: transparent;
    border-radius: 10px; margin-bottom:1.6rem;
  }
  .provider-bar > div {
    flex:1; min-width:150px; padding:0.65rem 0.9rem;
    background: #faf7ff;
    border-radius: 10px;
    border-left: 3px solid var(--purple);
    box-shadow: 0 1px 3px rgba(124,58,237,.08);
  }
  .provider-bar > div:nth-child(2) { border-left-color: var(--pink); background:#fff6fa; }
  .provider-bar > div:nth-child(3) { border-left-color: var(--teal); background:#f2fcff; }
  .provider-bar > div:nth-child(4) { border-left-color: var(--amber); background:#fffaf0; }
  .provider-bar span.k { color:#a498c2; font-size:0.68rem; letter-spacing:1px; text-transform:uppercase; display:block; }
  .provider-bar span.v {
    color: var(--ink); font-weight:700; font-family: 'Cascadia Code', Consolas, monospace; font-size:0.86rem;
    display:inline-block; overflow-wrap:anywhere; word-break:break-all; max-width:100%;
  }
  .hint { color:#9a90b0; font-weight:normal; font-size:0.74rem; }
  .provider-bar .hint { display:block; margin-top:0.2rem; max-width:220px; }
  label .hint { margin-left:0.35rem; }

  /* ---------- controls panel ---------- */
  form { display:flex; flex-direction:column; gap:1.1rem; margin-top:0.2rem; }
  label {
    font-size:0.78rem; color:#7c3aed; margin-bottom:0.4rem; display:block;
    letter-spacing:0.4px; text-transform:uppercase; font-weight:700;
  }
  textarea, input {
    width:100%; color:var(--ink); border:1px solid #ecdcff; border-radius:8px;
    padding:0.65rem 0.8rem; font-family:inherit; font-size:0.92rem;
    background: #fbf9ff;
    box-shadow: inset 0 1px 3px rgba(124,58,237,.06);
    outline: none;
  }
  textarea:focus, input:focus {
    border-color: var(--teal);
    box-shadow: 0 0 0 3px rgba(6,182,212,.2);
  }
  textarea { min-height:80px; resize:vertical; font-family: 'Cascadia Code', Consolas, monospace; font-size:0.85rem; }
  .row { display:flex; gap:1.1rem; }
  .row > div { flex:1; }

  /* ---------- push button ---------- */
  .btn-well {
    background: transparent;
    display:inline-block; padding:0; border-radius:16px;
    align-self:flex-start;
  }
  button {
    background: linear-gradient(120deg, var(--purple), var(--pink) 60%, var(--amber));
    color:#fff; font-weight:700; letter-spacing:1px; text-transform:uppercase; font-size:0.85rem;
    border:none; border-radius:10px; padding:0.7rem 2rem; cursor:pointer;
    box-shadow: 0 8px 20px rgba(236,72,153,.35);
    transition: transform .08s ease, box-shadow .08s ease, filter .15s ease;
  }
  button:hover:not(:disabled) { filter: brightness(1.08); }
  button:active:not(:disabled) {
    transform: translateY(2px);
    box-shadow: 0 3px 10px rgba(236,72,153,.35);
  }
  button:disabled {
    background: #e6e0f0; color:#b3a9c7; cursor:not-allowed;
    box-shadow: none;
  }

  /* ---------- status readout ---------- */
  .status-row { display:flex; align-items:center; gap:0.55rem; margin:1.1rem 0 0.15rem; }
  .led {
    width:11px; height:11px; border-radius:50%; flex:none;
    background: radial-gradient(circle at 35% 30%, #e4dcf0, #c6bcd8 70%);
    box-shadow: inset 0 1px 1px rgba(0,0,0,.08);
    transition: background .25s, box-shadow .25s;
  }
  .led.running {
    background: radial-gradient(circle at 35% 30%, #ffe6b0, var(--amber) 55%, #935e00 100%);
    box-shadow: 0 0 8px 3px rgba(245,158,11,.6);
    animation: pulse 1s ease-in-out infinite;
  }
  .led.done {
    background: radial-gradient(circle at 35% 30%, #baffd6, var(--green) 55%, #0e7a3f 100%);
    box-shadow: 0 0 8px 3px rgba(22,163,74,.55);
  }
  .led.error {
    background: radial-gradient(circle at 35% 30%, #ffc4c4, var(--red) 55%, #8a1f1f 100%);
    box-shadow: 0 0 8px 3px rgba(239,68,68,.55);
  }
  @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:.35; } }
  #status { font-size:0.82rem; color:#6b5f8a; font-family: 'Cascadia Code', Consolas, monospace; }
  #status-legend { margin-bottom:0.6rem; }
  #error { color:#dc2626; font-size:0.85rem; margin-top:0.3rem; }

  /* ---------- output screen ---------- */
  .screen-bezel {
    margin-top:0.6rem; padding:3px; border-radius:16px;
    background: linear-gradient(120deg, var(--purple), var(--teal), var(--amber));
  }
  .screen-shell { position:relative; border-radius:13px; overflow:hidden; }
  #output {
    position:relative; z-index:1;
    background: #fbf9ff;
    color: #3d3560;
    font-family: 'Cascadia Code', Consolas, monospace; font-size:0.8rem; white-space:pre-wrap;
    max-height:460px; min-height:140px; overflow-y:auto;
    padding:1rem 1.1rem; margin:0;
  }
  .scanlines { display:none; }
  .screen-glare { display:none; }
</style>
</head>
<body>
  <div class="device">
    <span class="screw tl"></span><span class="screw tr"></span>
    <span class="screw bl"></span><span class="screw br"></span>

    <div class="nameplate">
      <h1><span class="power-led"></span>VIBE-AGENT</h1>
      <div class="subtitle">PLAN &rarr; ACT &rarr; OBSERVE, IN YOUR BROWSER</div>
      {% if provider.auth_enabled %}
      <form method="post" action="{{ url_for('logout') }}" style="margin-top:0.6rem;">
        <button type="submit" style="padding:0.3rem 0.9rem; font-size:0.68rem; box-shadow:none; background:#f3edff; color:#7c3aed;">Log out</button>
      </form>
      {% endif %}
    </div>

    <div class="provider-bar">
      <div>
        <span class="k">provider</span> <span class="v">{{ provider.provider }}</span>
        <span class="hint">(which LLM backend the agent talks to)</span>
      </div>
      <div>
        <span class="k">model</span> <span class="v">{{ provider.model }}</span>
        <span class="hint">(the specific model that backend will run)</span>
      </div>
      <div>
        <span class="k">base_url</span> <span class="v">{{ provider.base_url }}</span>
        <span class="hint">(API endpoint the provider sends requests to)</span>
      </div>
      <div>
        <span class="k">api_key</span> <span class="v">{{ provider.api_key }}</span>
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
      <div class="btn-well"><button id="run-btn" type="submit">Run</button></div>
    </form>

    <div class="status-row">
      <span class="led" id="led"></span>
      <div id="status"></div>
    </div>
    <div class="hint" id="status-legend">(exit code 0 = success; non-zero = stopped without verified success, e.g. hit the iteration cap or crashed)</div>
    <div id="error"></div>

    <div class="screen-bezel">
      <div class="screen-shell">
        <div id="output"></div>
        <div class="scanlines"></div>
        <div class="screen-glare"></div>
      </div>
    </div>
  </div>

<script>
const form = document.getElementById('run-form');
const btn = document.getElementById('run-btn');
const output = document.getElementById('output');
const status = document.getElementById('status');
const errorBox = document.getElementById('error');
const led = document.getElementById('led');

function setLed(state) {
  led.className = 'led' + (state ? ' ' + state : '');
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  errorBox.textContent = '';
  output.textContent = '';
  btn.disabled = true;
  status.textContent = 'starting...';
  setLed('running');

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
    setLed('error');
    return;
  }

  const data = await res.json();
  if (!res.ok) {
    errorBox.textContent = data.error || 'Failed to start run.';
    btn.disabled = false;
    setLed('error');
    return;
  }

  status.textContent = 'running (run_id=' + data.run_id + ')...';
  const source = new EventSource('/api/stream/' + data.run_id);

  source.onmessage = (ev) => {
    output.textContent += ev.data + '\\n';
    output.scrollTop = output.scrollHeight;
  };

  source.addEventListener('done', (ev) => {
    const code = ev.data;
    status.textContent = 'finished (exit code ' + code + ')';
    setLed(code === '0' ? 'done' : 'error');
    source.close();
    btn.disabled = false;
  });

  source.addEventListener('error', (ev) => {
    errorBox.textContent = 'Stream error: ' + (ev.data || 'connection lost');
    setLed('error');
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
