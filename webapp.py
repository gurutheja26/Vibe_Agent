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
  :root {
    color-scheme: dark;
    --metal-1: #4a4d52; --metal-2: #34363a; --metal-3: #202225; --metal-4: #131415;
    --amber: #ffb020; --green: #39ff88; --red: #ff4d4d;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body {
    margin:0; padding:2.5rem 1rem;
    font-family: -apple-system, Segoe UI, sans-serif;
    color:#cfd3d8;
    background:
      radial-gradient(ellipse at 50% -10%, #2a2c30 0%, #121315 55%, #0a0a0b 100%);
    display:flex; justify-content:center;
  }

  /* ---------- chassis ---------- */
  .device {
    position:relative;
    width:100%; max-width:760px;
    background: linear-gradient(155deg, var(--metal-1) 0%, var(--metal-2) 45%, var(--metal-3) 100%);
    background-image:
      repeating-linear-gradient(95deg, rgba(255,255,255,.025) 0px, rgba(255,255,255,.025) 1px, rgba(0,0,0,0) 2px, rgba(0,0,0,0) 3px),
      linear-gradient(155deg, var(--metal-1) 0%, var(--metal-2) 45%, var(--metal-3) 100%);
    border-radius: 22px;
    padding: 1.75rem 2rem 2.25rem;
    box-shadow:
      0 25px 60px rgba(0,0,0,.6),
      0 2px 0 rgba(255,255,255,.08) inset,
      0 -2px 10px rgba(0,0,0,.5) inset;
    border: 1px solid #0e0f10;
  }
  .screw {
    position:absolute; width:13px; height:13px; border-radius:50%;
    background: radial-gradient(circle at 35% 30%, #e8e8ea 0%, #9a9ca0 35%, #4a4b4e 75%, #2a2b2d 100%);
    box-shadow: inset 0 0 1.5px rgba(0,0,0,.9), 0 1px 1px rgba(255,255,255,.25), 0 1px 2px rgba(0,0,0,.6);
  }
  .screw::after {
    content:""; position:absolute; top:50%; left:15%; right:15%; height:1.5px;
    background: rgba(0,0,0,.55); transform: rotate(20deg);
  }
  .screw.tl { top:14px; left:14px; } .screw.tr { top:14px; right:14px; }
  .screw.bl { bottom:14px; left:14px; } .screw.br { bottom:14px; right:14px; }

  /* ---------- nameplate ---------- */
  .nameplate { text-align:center; margin-bottom:1.4rem; }
  .power-led {
    display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:8px;
    background: radial-gradient(circle at 35% 30%, #ffdca0, var(--amber) 55%, #a35f00 100%);
    box-shadow: 0 0 6px 2px rgba(255,176,32,.7), inset 0 0 1px rgba(0,0,0,.5);
    vertical-align:middle;
  }
  h1 {
    display:inline-block; margin:0; font-size:1.5rem; letter-spacing:3px; font-weight:700;
    color:#aeb2b8;
    text-shadow: 0 1px 0 rgba(255,255,255,.12), 0 -1px 1px rgba(0,0,0,.85);
  }
  .subtitle { color:#75797f; font-size:0.78rem; margin-top:0.35rem; letter-spacing:1px; }

  /* ---------- LCD status strip ---------- */
  .provider-bar {
    display:flex; gap:0; flex-wrap:wrap;
    background: linear-gradient(180deg, #04140c, #071c10);
    border-radius: 10px; margin-bottom:1.6rem; overflow:hidden;
    box-shadow: inset 0 2px 6px rgba(0,0,0,.85), inset 0 0 20px rgba(0,0,0,.6), 0 1px 0 rgba(255,255,255,.06);
    border: 1px solid #05100a;
  }
  .provider-bar > div {
    flex:1; min-width:150px; padding:0.65rem 0.9rem;
    border-right: 1px solid rgba(0,0,0,.5);
  }
  .provider-bar > div:last-child { border-right:none; }
  .provider-bar span.k { color:#3f8f63; font-size:0.68rem; letter-spacing:1px; text-transform:uppercase; display:block; }
  .provider-bar span.v {
    color: var(--green); font-weight:600; font-family: 'Cascadia Code', Consolas, monospace; font-size:0.86rem;
    text-shadow: 0 0 6px rgba(57,255,136,.55);
    display:inline-block; overflow-wrap:anywhere; word-break:break-all; max-width:100%;
  }
  .hint { color:#787d84; font-weight:normal; font-size:0.74rem; }
  .provider-bar .hint { display:block; margin-top:0.2rem; color:#2f6b49; text-shadow:none; max-width:220px; }
  label .hint { margin-left:0.35rem; }

  /* ---------- controls panel ---------- */
  form { display:flex; flex-direction:column; gap:1.1rem; margin-top:0.2rem; }
  label {
    font-size:0.78rem; color:#9198a0; margin-bottom:0.4rem; display:block;
    letter-spacing:0.4px; text-transform:uppercase; font-weight:600;
  }
  textarea, input {
    width:100%; color:#e8ecef; border:none; border-radius:8px;
    padding:0.65rem 0.8rem; font-family:inherit; font-size:0.92rem;
    background: linear-gradient(180deg, #1a1b1d, #202226);
    box-shadow:
      inset 0 2px 5px rgba(0,0,0,.75),
      inset 0 -1px 0 rgba(255,255,255,.05),
      0 1px 0 rgba(255,255,255,.06);
    outline: none;
  }
  textarea:focus, input:focus {
    box-shadow:
      inset 0 2px 5px rgba(0,0,0,.75),
      inset 0 -1px 0 rgba(255,255,255,.05),
      0 0 0 2px rgba(255,176,32,.55);
  }
  textarea { min-height:80px; resize:vertical; font-family: 'Cascadia Code', Consolas, monospace; font-size:0.85rem; }
  .row { display:flex; gap:1.1rem; }
  .row > div { flex:1; }

  /* ---------- push button ---------- */
  .btn-well {
    background: linear-gradient(180deg, #1a1b1d, #0f1011);
    display:inline-block; padding:10px; border-radius:16px;
    box-shadow: inset 0 3px 8px rgba(0,0,0,.75);
    align-self:flex-start;
  }
  button {
    background: radial-gradient(circle at 32% 28%, #6fe6a0 0%, #2fbf6a 42%, #1c8a4d 75%, #146339 100%);
    color:#04210f; font-weight:700; letter-spacing:1px; text-transform:uppercase; font-size:0.85rem;
    border:none; border-radius:10px; padding:0.7rem 2rem; cursor:pointer;
    box-shadow:
      0 5px 0 #0e4d29, 0 8px 14px rgba(0,0,0,.55),
      inset 0 1px 1px rgba(255,255,255,.7), inset 0 -6px 10px rgba(0,0,0,.15);
    transition: transform .08s ease, box-shadow .08s ease;
    text-shadow: 0 1px 0 rgba(255,255,255,.35);
  }
  button:hover:not(:disabled) { filter: brightness(1.05); }
  button:active:not(:disabled) {
    transform: translateY(4px);
    box-shadow: 0 1px 0 #0e4d29, 0 2px 5px rgba(0,0,0,.5), inset 0 1px 1px rgba(255,255,255,.5);
  }
  button:disabled {
    background: linear-gradient(180deg, #4a4d52, #2c2e31); color:#7d8087; cursor:not-allowed;
    box-shadow: 0 3px 0 #1a1b1d, inset 0 1px 1px rgba(255,255,255,.15);
  }

  /* ---------- status readout ---------- */
  .status-row { display:flex; align-items:center; gap:0.55rem; margin:1.1rem 0 0.15rem; }
  .led {
    width:11px; height:11px; border-radius:50%; flex:none;
    background: radial-gradient(circle at 35% 30%, #6b6f75, #3a3c40 70%);
    box-shadow: inset 0 1px 1px rgba(0,0,0,.6), 0 1px 1px rgba(255,255,255,.06);
    transition: background .25s, box-shadow .25s;
  }
  .led.running {
    background: radial-gradient(circle at 35% 30%, #ffe6b0, var(--amber) 55%, #935e00 100%);
    box-shadow: 0 0 8px 3px rgba(255,176,32,.85), inset 0 1px 1px rgba(0,0,0,.4);
    animation: pulse 1s ease-in-out infinite;
  }
  .led.done {
    background: radial-gradient(circle at 35% 30%, #baffd6, var(--green) 55%, #0e7a3f 100%);
    box-shadow: 0 0 8px 3px rgba(57,255,136,.85), inset 0 1px 1px rgba(0,0,0,.4);
  }
  .led.error {
    background: radial-gradient(circle at 35% 30%, #ffc4c4, var(--red) 55%, #8a1f1f 100%);
    box-shadow: 0 0 8px 3px rgba(255,77,77,.85), inset 0 1px 1px rgba(0,0,0,.4);
  }
  @keyframes pulse { 0%,100% { opacity:1; } 50% { opacity:.35; } }
  #status { font-size:0.82rem; color:#aeb2b8; font-family: 'Cascadia Code', Consolas, monospace; }
  #status-legend { margin-bottom:0.6rem; }
  #error { color:#ff6b6b; font-size:0.85rem; margin-top:0.3rem; }

  /* ---------- CRT screen ---------- */
  .screen-bezel {
    margin-top:0.6rem; padding:12px; border-radius:16px;
    background: linear-gradient(155deg, #3d3f43, #1c1d1f);
    box-shadow: inset 0 2px 6px rgba(0,0,0,.7), inset 0 -1px 0 rgba(255,255,255,.05), 0 3px 8px rgba(0,0,0,.4);
  }
  .screen-shell { position:relative; border-radius:9px; overflow:hidden; }
  #output {
    position:relative; z-index:1;
    background: radial-gradient(ellipse at 50% 30%, #06170c 0%, #020403 80%);
    color: var(--green);
    text-shadow: 0 0 5px rgba(57,255,136,.5);
    font-family: 'Cascadia Code', Consolas, monospace; font-size:0.8rem; white-space:pre-wrap;
    max-height:460px; min-height:140px; overflow-y:auto;
    padding:1rem 1.1rem; margin:0;
  }
  .scanlines {
    position:absolute; inset:0; z-index:2; pointer-events:none;
    background: repeating-linear-gradient(rgba(0,0,0,0) 0px, rgba(0,0,0,0) 2px, rgba(0,0,0,.22) 3px);
    mix-blend-mode: multiply;
  }
  .screen-glare {
    position:absolute; top:0; left:0; right:0; height:45%; z-index:3; pointer-events:none;
    background: linear-gradient(180deg, rgba(255,255,255,.06), rgba(255,255,255,0));
  }
</style>
</head>
<body>
  <div class="device">
    <span class="screw tl"></span><span class="screw tr"></span>
    <span class="screw bl"></span><span class="screw br"></span>

    <div class="nameplate">
      <h1><span class="power-led"></span>VIBE-AGENT</h1>
      <div class="subtitle">PLAN &rarr; ACT &rarr; OBSERVE, IN YOUR BROWSER</div>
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
