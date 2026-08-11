"""Shared password gate for webapp.py and api/index.py.

Guards every route with HTTP Basic Auth, checked against AGENT_UI_PASSWORD.
Username is ignored -- only the password is checked, with a constant-time
comparison to avoid leaking it through timing.

If AGENT_UI_PASSWORD is unset, auth is a no-op (kept off for local dev
convenience). Anything reachable from outside your own machine --
including any Vercel deployment -- MUST set AGENT_UI_PASSWORD, since the
agent's run_bash tool executes arbitrary shell commands.
"""

from __future__ import annotations

import os
import secrets
from functools import wraps
from typing import Callable

from flask import Response, request


def _password() -> str | None:
    return os.environ.get("AGENT_UI_PASSWORD") or None


def require_auth(view: Callable) -> Callable:
    @wraps(view)
    def wrapped(*args, **kwargs):
        password = _password()
        if password is None:
            return view(*args, **kwargs)

        auth = request.authorization
        if not auth or not secrets.compare_digest(auth.password or "", password):
            return Response(
                "Authentication required.",
                401,
                {"WWW-Authenticate": 'Basic realm="vibe-agent"'},
            )
        return view(*args, **kwargs)

    return wrapped
