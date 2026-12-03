"""Cross-platform entrypoint that runs FastAPI backend and Streamlit frontend together."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
import webbrowser
from urllib.error import URLError
from urllib.request import urlopen


def _pick_free_port(preferred: int = 8000) -> int:
    """Return preferred port if free on 127.0.0.1, otherwise pick an available local port."""
    for port in (preferred, *range(preferred + 1, preferred + 20)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as binder:
            try:
                binder.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_http(url: str, timeout_seconds: float = 30.0) -> bool:
    """Poll an HTTP endpoint until it returns 200 or timeout expires."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except (URLError, OSError):
            pass
        time.sleep(0.5)
    return False


def main() -> int:
    """Start Uvicorn (FastAPI) and Streamlit together and forward shutdown signals."""
    raw_backend_port = os.getenv("BACKEND_PORT", "8000")
    backend_port = str(_pick_free_port(8000) if raw_backend_port == "auto" else int(raw_backend_port))
    frontend_port = os.getenv("PORT", os.getenv("STREAMLIT_SERVER_PORT", "7860"))
    frontend_host = os.getenv("FRONTEND_HOST", "0.0.0.0")

    env = os.environ.copy()
    env["BACKEND_PORT"] = backend_port
    env["BACKEND_URL"] = f"http://127.0.0.1:{backend_port}"

    backend_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        backend_port,
    ]
    frontend_cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "frontend/app.py",
        "--server.port",
        str(frontend_port),
        "--server.address",
        frontend_host,
        "--server.headless",
        "true",
        "--server.enableCORS",
        "false",
        "--server.enableXsrfProtection",
        "false",
    ]

    backend_proc = subprocess.Popen(backend_cmd, env=env)
    procs: list[subprocess.Popen[bytes]] = [backend_proc]

    def _shutdown(*_args: object) -> None:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    backend_url = f"http://127.0.0.1:{backend_port}/health"
    if not _wait_for_http(backend_url):
        print(f"Warning: backend health check at {backend_url} did not respond in time.", flush=True)

    if backend_proc.poll() is not None:
        return backend_proc.returncode or 1

    frontend_proc = subprocess.Popen(frontend_cmd, env=env)
    procs.append(frontend_proc)

    if os.getenv("OPEN_BROWSER", "").strip().lower() in {"1", "true", "yes"}:
        if _wait_for_http(f"http://127.0.0.1:{frontend_port}/_stcore/health", timeout_seconds=20.0):
            webbrowser.open(f"http://localhost:{frontend_port}")

    try:
        while True:
            b_code = backend_proc.poll()
            f_code = frontend_proc.poll()
            if b_code is not None:
                frontend_proc.terminate()
                return b_code or 1
            if f_code is not None:
                backend_proc.terminate()
                return f_code
            time.sleep(1.0)
    finally:
        for proc in (frontend_proc, backend_proc):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
