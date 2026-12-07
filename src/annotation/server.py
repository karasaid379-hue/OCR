"""Localhost-only HTTP JSON/PNG server for the MIRAS OCR Phase P04 annotation tool."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from src.annotation.exceptions import (
    AnnotationError,
    ReviewWorkflowError,
    SourceAccessBlockedError,
)
from src.annotation.workspace import AnnotationWorkspaceService
from src.datasets.exceptions import DatasetGovernanceError

LOGGER = logging.getLogger("miras_ocr.annotation.server")

_WEB_UI_DIR = (Path(__file__).resolve().parent / "web_ui").resolve()
_ALLOWED_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost"})


def _read_json_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    raw_len = handler.headers.get("Content-Length")
    if raw_len is None:
        return {}
    length = int(raw_len)
    if length <= 0:
        return {}
    if length > 5 * 1024 * 1024:
        raise ValueError("Request JSON payload exceeds 5 MiB limit.")
    raw_bytes = handler.rfile.read(length)
    data = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("JSON request body must be an object.")
    return data


def create_annotation_http_server(
    service: AnnotationWorkspaceService,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a localhost-only ``ThreadingHTTPServer`` wrapping ``AnnotationWorkspaceService``."""
    if host not in _ALLOWED_LOCAL_HOSTS:
        raise ValueError(
            f"Annotation server must bind strictly to localhost ('127.0.0.1' or 'localhost'); got {host!r}."
        )

    class AnnotationRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            LOGGER.debug("HTTP %s - %s", self.address_string(), format % args)

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", encoded)

        def _send_static(self, filename: str, content_type: str) -> None:
            candidate = (_WEB_UI_DIR / filename).resolve()
            if candidate.parent != _WEB_UI_DIR or not candidate.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Static asset not found."})
                return
            self._send_bytes(HTTPStatus.OK, content_type, candidate.read_bytes())

        def _handle_error(self, exc: Exception) -> None:
            if isinstance(exc, SourceAccessBlockedError):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc), "error_type": type(exc).__name__})
            elif isinstance(exc, ReviewWorkflowError):
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc), "error_type": type(exc).__name__})
            elif isinstance(exc, (AnnotationError, DatasetGovernanceError, ValueError, KeyError)):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc), "error_type": type(exc).__name__})
            else:  # pragma: no cover
                LOGGER.exception("Unhandled error in annotation HTTP server")
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Internal server error: {exc}", "error_type": type(exc).__name__},
                )

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path == "/" or path == "/index.html":
                    self._send_static("index.html", "text/html; charset=utf-8")
                elif path == "/styles.css":
                    self._send_static("styles.css", "text/css; charset=utf-8")
                elif path == "/app.js":
                    self._send_static("app.js", "application/javascript; charset=utf-8")
                elif path == "/api/health":
                    self._send_json(HTTPStatus.OK, {"status": "ok", "schema_version": "p04_page_annotations_v1"})
                elif path == "/api/profiles":
                    self._send_json(HTTPStatus.OK, service.list_profiles())
                elif path == "/api/pages":
                    self._send_json(HTTPStatus.OK, {"pages": service.list_pages()})
                elif path.startswith("/api/pages/"):
                    parts = [unquote(p) for p in path[len("/api/pages/") :].split("/")]
                    if len(parts) == 1 and parts[0]:
                        self._send_json(HTTPStatus.OK, service.get_page_bundle(parts[0]))
                    elif len(parts) == 2 and parts[1] == "image.png":
                        png = service.render_page_png_bytes(parts[0])
                        self._send_bytes(HTTPStatus.OK, "image/png", png)
                    elif len(parts) == 2 and parts[1] == "crop.png":
                        qs = parse_qs(parsed.query)
                        x0 = int(qs["x_min"][0])
                        y0 = int(qs["y_min"][0])
                        x1 = int(qs["x_max"][0])
                        y1 = int(qs["y_max"][0])
                        png = service.render_crop_png_bytes(parts[0], x0, y0, x1, y1)
                        self._send_bytes(HTTPStatus.OK, "image/png", png)
                    else:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
            except Exception as exc:
                self._handle_error(exc)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = _read_json_body(self)
                if path.startswith("/api/pages/"):
                    parts = [unquote(p) for p in path[len("/api/pages/") :].split("/")]
                    if len(parts) == 2 and parts[1] == "reload":
                        self._send_json(HTTPStatus.OK, service.reload_page(parts[0]))
                    elif len(parts) == 2 and parts[1] == "seed-p03":
                        seeds = service.seed_p03_boxes(parts[0])
                        self._send_json(HTTPStatus.OK, {"page_id": parts[0], "seed_boxes": seeds})
                    elif len(parts) == 2 and parts[1] == "lines":
                        self._send_json(HTTPStatus.OK, service.upsert_line(parts[0], body))
                    elif len(parts) == 4 and parts[1] == "lines" and parts[3] == "review":
                        res = service.review_line(
                            parts[0],
                            parts[2],
                            reviewer_id=str(body.get("reviewer_id") or ""),
                            action=str(body.get("action") or ""),
                            comment=str(body.get("comment") or ""),
                            corrected_text_raw=body.get("corrected_text_raw"),
                            corrected_bbox=body.get("corrected_bbox"),
                        )
                        self._send_json(HTTPStatus.OK, res)
                    else:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
            except Exception as exc:
                self._handle_error(exc)

        def do_DELETE(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path.startswith("/api/pages/"):
                    parts = [unquote(p) for p in path[len("/api/pages/") :].split("/")]
                    if len(parts) == 3 and parts[1] == "lines":
                        qs = parse_qs(parsed.query)
                        actor_id = (qs.get("actor_id") or ["annotator_ui"])[0]
                        self._send_json(
                            HTTPStatus.OK,
                            service.delete_line(parts[0], parts[2], actor_id=actor_id),
                        )
                        return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
            except Exception as exc:
                self._handle_error(exc)

    return ThreadingHTTPServer((host, port), AnnotationRequestHandler)
