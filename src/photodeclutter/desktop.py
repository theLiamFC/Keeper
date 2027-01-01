"""Native macOS WKWebView desktop launcher for Keeper (via pywebview)."""

from __future__ import annotations

import argparse
import socket
import threading
import time
import urllib.request
from pathlib import Path

import uvicorn

from photodeclutter.web.app import create_app


def _find_open_port(preferred: int = 8766) -> int:
    for port in (preferred, *range(preferred + 1, preferred + 20)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_server(url: str, timeout: float = 15.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0):
                return
        except Exception:
            time.sleep(0.1)


def _default_db_path() -> Path:
    import sys

    if getattr(sys, "frozen", False):
        data_dir = Path.home() / "Library" / "Application Support" / "Keeper"
        data_dir.mkdir(parents=True, exist_ok=True)
        return data_dir / "photodeclutter.db"
    return Path("data/photodeclutter.db")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="keeper-desktop")
    parser.add_argument("--db", default=str(_default_db_path()))
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)

    port = _find_open_port(args.port)
    app = create_app(db_path=Path(args.db))
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}"
    _wait_for_server(f"{url}/api/stats")

    try:
        import webview

        webview.create_window(
            "Keeper",
            url=url,
            width=1320,
            height=880,
            min_size=(900, 640),
            text_select=False,
        )
        webview.start()
    finally:
        server.should_exit = True
        thread.join(timeout=2.0)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
