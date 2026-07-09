#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import mimetypes
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from core.artifacts import load_bootstrap_context
from core.engine import TriageEngine
from core.paths import ARTIFACT_DOWNLOADS, STATIC_ROOT


ENGINE = TriageEngine()


class TriageRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, directory: str | None = None, **kwargs):
        super().__init__(*args, directory=str(STATIC_ROOT), **kwargs)

    def _send_json(self, payload: dict, *, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if not length:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/bootstrap":
            self._send_json(load_bootstrap_context())
            return

        if parsed.path.startswith("/api/artifacts/"):
            artifact_name = parsed.path.split("/", 3)[-1]
            artifact = ARTIFACT_DOWNLOADS.get(artifact_name)
            if artifact is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Artifact not found")
                return
            path, mime = artifact
            body = Path(path).read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path.startswith("/api/"):
            self.send_error(HTTPStatus.NOT_FOUND, "API route not found")
            return

        if parsed.path == "/":
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/session/new":
                self._send_json(ENGINE.create_session())
                return

            if parsed.path == "/api/session/answer":
                body = self._read_json_body()
                payload = ENGINE.answer(body["session_id"], body.get("value"))
                self._send_json(payload)
                return

            if parsed.path == "/api/session/finish":
                body = self._read_json_body()
                payload = ENGINE.finish(body["session_id"])
                self._send_json(payload)
                return
        except KeyError as exc:
            self._send_json({"error": f"Missing field: {exc.args[0]}"}, status=400)
            return
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "API route not found")

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def guess_type(self, path: str) -> str:
        if path.endswith(".js"):
            return "application/javascript"
        return mimetypes.guess_type(path)[0] or "application/octet-stream"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ED Triage Agent demo server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with ThreadingHTTPServer((args.host, args.port), TriageRequestHandler) as httpd:
        print(f"ED Triage Agent demo running at http://{args.host}:{args.port}")
        httpd.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
