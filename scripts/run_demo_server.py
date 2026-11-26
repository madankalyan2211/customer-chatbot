"""Zero-dependency HTTP server to preview the frontend and API without installing FastAPI."""

from __future__ import annotations

import json
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.pipeline import RAGPipeline  # noqa: E402

STATIC_DIR = ROOT_DIR / "app" / "static"
print("Initializing RAG + MCP pipeline (first run may load cached embeddings)...", flush=True)
PIPELINE = RAGPipeline()


class DemoHandler(BaseHTTPRequestHandler):
    """Handles static UI assets plus /health, /query, and /ingest JSON routes."""

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.is_file():
            self.send_error(404, "File not found")
            return
        mime_type, _ = mimetypes.guess_type(str(path))
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/":
            self._send_file(STATIC_DIR / "index.html")
            return
        if self.path.startswith("/static/"):
            rel = self.path.removeprefix("/static/")
            target = (STATIC_DIR / rel).resolve()
            if STATIC_DIR.resolve() not in target.parents:
                self.send_error(403, "Forbidden")
                return
            self._send_file(target)
            return
        if self.path == "/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "indexed_chunks": PIPELINE.vector_store.count(),
                    "doc_types": PIPELINE.vector_store.list_doc_types(),
                    "vector_backend": PIPELINE.vector_store.backend_name,
                    "llm_provider": PIPELINE.settings.llm_provider,
                },
            )
            return
        if self.path == "/docs":
            self._send_json(
                200,
                {
                    "note": "Install requirements.txt and run `uvicorn app.main:app --port 8000` for Swagger UI."
                },
            )
            return
        self.send_error(404, "Not found")

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json(400, {"detail": "Invalid JSON body."})
            return

        if self.path == "/query":
            query = str(payload.get("query", "")).strip()
            max_results = int(payload.get("max_results", 4))
            try:
                result = PIPELINE.process_query_sync(query=query, max_results=max_results)
                self._send_json(200, result)
            except ValueError as exc:
                self._send_json(400, {"detail": str(exc)})
            return

        if self.path == "/ingest":
            summary = PIPELINE.ingest_directory(payload.get("directory"))
            self._send_json(200, summary)
            return

        self.send_error(404, "Not found")


def main() -> None:
    port = 8000
    server = ThreadingHTTPServer(("127.0.0.1", port), DemoHandler)
    print(f"Serving RAG + MCP Frontend at http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
