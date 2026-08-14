"""Shared password gate for webapp.py and api/index.py.

Guards every route with a session-based login (POST /login sets a signed
session cookie after checking the password against AGENT_UI_PASSWORD, with
a constant-time comparison to avoid leaking it through timing).

If AGENT_UI_PASSWORD is unset, auth is a no-op (kept off for local dev
convenience). Anything reachable from outside your own machine --
including any Vercel deployment -- MUST set AGENT_UI_PASSWORD, since the
agent's run_bash tool executes arbitrary shell commands.
"""

from __future__ import annotations

import hashlib
import os
import secrets
from functools import wraps
from typing import Callable

from flask import Flask, redirect, render_template_string, request, session, url_for


def _password() -> str | None:
    return os.environ.get("AGENT_UI_PASSWORD") or None


def get_secret_key() -> str:
    """Flask session signing key.

    Prefers an explicit FLASK_SECRET_KEY. Otherwise derives a stable key
    from AGENT_UI_PASSWORD -- stable matters on Vercel, where each request
    can hit a fresh function instance with no shared memory, so a random
    per-process key would invalidate every session cookie immediately.
    Falls back to a random key only when auth is off entirely.
    """
    explicit = os.environ.get("FLASK_SECRET_KEY")
    if explicit:
        return explicit
    password = _password()
    if password:
        return hashlib.sha256(f"vibe-agent-session:{password}".encode()).hexdigest()
    return secrets.token_hex(32)


def _authenticated() -> bool:
    return bool(session.get("authenticated"))


def require_auth(view: Callable) -> Callable:
    @wraps(view)
    def wrapped(*args, **kwargs):
        if _password() is None:
            return view(*args, **kwargs)

        if not _authenticated():
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


def register_login_routes(app: Flask) -> None:
    """Attach /login and /logout routes to an app sharing this password gate."""

    @app.route("/login", methods=["GET", "POST"])
    def login():
        password = _password()
        if password is None:
            return redirect(url_for("index"))

        error = None
        if request.method == "POST":
            attempt = request.form.get("password") or ""
            if secrets.compare_digest(attempt, password):
                session.clear()
                session["authenticated"] = True
                session.permanent = True
                return redirect(request.form.get("next") or url_for("index"))
            error = "Incorrect password."

        return render_template_string(
            LOGIN_HTML, error=error, next=request.args.get("next", "")
        )

    @app.route("/logout", methods=["POST"])
    def logout():
        session.clear()
        return redirect(url_for("login"))


LOGIN_HTML = """
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>vibe-agent -- sign in</title>
<style>
  :root {
    color-scheme: light;
    --purple: #7c3aed; --pink: #ec4899; --teal: #06b6d4; --amber: #f59e0b; --ink: #2c2a3d;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body {
    margin:0; padding:2.5rem 1rem;
    font-family: -apple-system, Segoe UI, sans-serif;
    color: var(--ink);
    background:
      radial-gradient(ellipse at 15% -10%, #fde2ff 0%, rgba(253,226,255,0) 55%),
      radial-gradient(ellipse at 85% 0%, #d6f5ff 0%, rgba(214,245,255,0) 55%),
      linear-gradient(160deg, #fff9f0 0%, #fef6ff 45%, #f0fbff 100%);
    display:flex; align-items:center; justify-content:center;
  }
  .device {
    position:relative;
    width:100%; max-width:380px;
    background:#fff;
    border-radius:22px;
    padding:2rem 2rem 2.25rem;
    box-shadow: 0 25px 60px rgba(124,58,237,.14), 0 2px 0 rgba(255,255,255,.6) inset, 0 0 0 1px rgba(124,58,237,.08);
    border:1px solid #f0e6ff;
    background-image: linear-gradient(90deg, var(--purple), var(--pink), var(--amber), var(--teal));
    background-repeat:no-repeat; background-size:100% 6px;
  }
  .nameplate { text-align:center; margin-bottom:1.6rem; }
  .power-led {
    display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:8px;
    background: radial-gradient(circle at 35% 30%, #fff3d0, var(--amber) 60%, #b9740a 100%);
    box-shadow: 0 0 7px 2px rgba(245,158,11,.6);
    vertical-align:middle;
  }
  h1 {
    display:inline-block; margin:0; font-size:1.5rem; letter-spacing:3px; font-weight:800;
    background: linear-gradient(90deg, var(--purple), var(--pink) 55%, var(--amber));
    -webkit-background-clip:text; background-clip:text; color:transparent;
  }
  .subtitle { color:#8b7fa8; font-size:0.78rem; margin-top:0.35rem; letter-spacing:1px; }
  label {
    font-size:0.78rem; color:#7c3aed; margin-bottom:0.4rem; display:block;
    letter-spacing:0.4px; text-transform:uppercase; font-weight:700;
  }
  input {
    width:100%; color:var(--ink); border:1px solid #ecdcff; border-radius:8px;
    padding:0.65rem 0.8rem; font-family:inherit; font-size:0.92rem;
    background:#fbf9ff; box-shadow: inset 0 1px 3px rgba(124,58,237,.06); outline:none;
  }
  input:focus { border-color: var(--teal); box-shadow: 0 0 0 3px rgba(6,182,212,.2); }
  button {
    width:100%; margin-top:1.2rem;
    background: linear-gradient(120deg, var(--purple), var(--pink) 60%, var(--amber));
    color:#fff; font-weight:700; letter-spacing:1px; text-transform:uppercase; font-size:0.85rem;
    border:none; border-radius:10px; padding:0.75rem; cursor:pointer;
    box-shadow: 0 8px 20px rgba(236,72,153,.35);
    transition: transform .08s ease, filter .15s ease;
  }
  button:hover { filter: brightness(1.08); }
  button:active { transform: translateY(2px); box-shadow: 0 3px 10px rgba(236,72,153,.35); }
  .error {
    background:#fff1f1; border:1px solid #ffd2d2; color:#c81e1e;
    font-size:0.82rem; padding:0.6rem 0.8rem; border-radius:8px; margin-bottom:1rem;
  }
</style>
</head>
<body>
  <form class="device" method="post" action="{{ url_for('login') }}">
    <div class="nameplate">
      <h1><span class="power-led"></span>VIBE-AGENT</h1>
      <div class="subtitle">SIGN IN TO CONTINUE</div>
    </div>
    {% if error %}<div class="error">{{ error }}</div>{% endif %}
    <input type="hidden" name="next" value="{{ next }}">
    <label for="password">Password</label>
    <input id="password" name="password" type="password" autofocus required autocomplete="current-password">
    <button type="submit">Sign in</button>
  </form>
</body>
</html>
"""
