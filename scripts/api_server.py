"""Start a throwaway prior-auth-api server for the demo / live test.

The server runs against a temporary SQLite file (never the repo's own
``prior_auth.db``), seeded fresh, on a chosen port. Used as a context
manager so the server is always stopped afterwards.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

PRIOR_AUTH_API = Path.home() / "workspace" / "prior-auth-api"


def _no_proxy_opener():
    """An opener that ignores proxy env vars.

    Under the run_live harness the child keeps http_proxy set but loses
    no_proxy, so a plain urlopen() would try to reach localhost through
    the proxy and fail. Local API calls must never go through a proxy.
    """
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _wait_ready(base_url: str, timeout_s: float = 60.0) -> bool:
    deadline = time.time() + timeout_s
    opener = _no_proxy_opener()
    while time.time() < deadline:
        try:
            with opener.open(f"{base_url}/ready", timeout=5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(1.0)
    return False


@contextmanager
def start_api_server(port: int = 8123, db_path: Path | None = None):
    """Start the API on a temp DB, seed it, yield the base URL."""
    api_python = PRIOR_AUTH_API / ".venv" / "bin" / "python"
    if not api_python.exists():
        raise RuntimeError(f"prior-auth-api venv not found at {api_python}")
    db = db_path or Path(f"/tmp/agent-prior-auth-demo-{port}.db")
    env = dict(os.environ)
    env["DATABASE_URL"] = f"sqlite:///{db}"
    env["PYTHONPATH"] = str(PRIOR_AUTH_API / "src")
    # Fresh seed (insert-if-absent; the temp DB starts empty anyway).
    subprocess.run([str(api_python), "scripts/seed.py"],
                   cwd=PRIOR_AUTH_API, env=env, check=True,
                   capture_output=True, text=True)
    err_log = open(f"/tmp/agent-prior-auth-uvicorn-{port}.log", "wb")
    proc = subprocess.Popen(
        [str(api_python), "-m", "uvicorn", "prior_auth.main:app",
         "--port", str(port), "--host", "127.0.0.1"],
        cwd=PRIOR_AUTH_API, env=env,
        stdout=subprocess.DEVNULL, stderr=err_log)
    try:
        base_url = f"http://127.0.0.1:{port}"
        if not _wait_ready(base_url):
            # Keep the server's log for diagnosis instead of failing blind.
            raise RuntimeError(
                f"API did not become ready at {base_url} "
                f"(see /tmp/agent-prior-auth-uvicorn-{port}.log)")
        yield base_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        err_log.close()
        try:
            db.unlink(missing_ok=True)
        except OSError:
            pass
