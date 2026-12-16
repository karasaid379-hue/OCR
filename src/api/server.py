"""Localhost-only HTTP JSON/PNG/multipart server for the MIRAS OCR Phase P13 application."""

from __future__ import annotations

import base64
from email.message import Message
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import re
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from src.api.exceptions import (
    ApiNotFoundError,
    ApiPayloadTooLargeError,
    ApiSecurityError,
    ApiValidationError,
    MirasApiError,
)
from src.api.workspace import MirasAppService

LOGGER = logging.getLogger("miras_ocr.api.server")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_INTERFACE_DIR = (_REPO_ROOT / "interface").resolve()
_ALLOWED_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost"})
_BOUNDARY_RE = re.compile(r'boundary=(?:"([^"]+)"|([^;\s]+))', re.IGNORECASE)


def _read_request_bytes(handler: BaseHTTPRequestHandler, *, max_bytes: int) -> bytes:
    raw_len = handler.headers.get("Content-Length")
    if raw_len is None:
        return b""
    try:
        length = int(raw_len)
    except ValueError as exc:
        raise ApiValidationError("Invalid Content-Length header.") from exc
    if length < 0:
        raise ApiValidationError("Negative Content-Length header is invalid.")
    if length > max_bytes:
        raise ApiPayloadTooLargeError(f"Request payload ({length} bytes) exceeds limit ({max_bytes} bytes).")
    if length == 0:
        return b""
    return handler.rfile.read(length)


def _read_json_body(handler: BaseHTTPRequestHandler, *, max_bytes: int = 10 * 1024 * 1024) -> dict[str, Any]:
    raw_bytes = _read_request_bytes(handler, max_bytes=max_bytes)
    if not raw_bytes:
        return {}
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ApiValidationError(f"Malformed JSON request body: {exc}") from exc
    if not isinstance(data, dict):
        raise ApiValidationError("JSON request body must be an object.")
    return data


def _parse_headers_block(header_bytes: bytes) -> Message:
    msg = Message()
    for line in header_bytes.decode("latin-1").splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            msg.add_header(key.strip(), val.strip())
    return msg


def parse_multipart_form_data(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Parse ``multipart/form-data`` strictly in binary mode without altering payload bytes."""
    match = _BOUNDARY_RE.search(content_type or "")
    if not match:
        raise ApiValidationError("Missing multipart boundary in Content-Type header.")
    boundary_str = match.group(1) or match.group(2)
    boundary = boundary_str.encode("latin-1")
    delim = b"--" + boundary

    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}

    pos = body.find(delim)
    if pos < 0:
        raise ApiValidationError("Multipart boundary not found in request body.")

    while pos >= 0:
        after_delim = pos + len(delim)
        if body[after_delim : after_delim + 2] == b"--":
            break
        if body[after_delim : after_delim + 2] == b"\r\n":
            part_start = after_delim + 2
        elif body[after_delim : after_delim + 1] == b"\n":
            part_start = after_delim + 1
        else:
            break

        header_end = body.find(b"\r\n\r\n", part_start)
        sep_len = 4
        if header_end < 0:
            header_end = body.find(b"\n\n", part_start)
            sep_len = 2
        if header_end < 0:
            raise ApiValidationError("Malformed multipart headers.")

        header_bytes = body[part_start:header_end]
        payload_start = header_end + sep_len

        next_crlf = body.find(b"\r\n" + delim, payload_start)
        next_lf = body.find(b"\n" + delim, payload_start)
        if next_crlf >= 0 and (next_lf < 0 or next_crlf <= next_lf):
            payload_end = next_crlf
            next_pos = next_crlf + 2
        elif next_lf >= 0:
            payload_end = next_lf
            next_pos = next_lf + 1
        else:
            raise ApiValidationError("Unterminated multipart section.")

        # Slice exact raw binary payload without any newline normalization.
        part_bytes = body[payload_start:payload_end]
        headers = _parse_headers_block(header_bytes)
        field_name = headers.get_param("name", header="content-disposition")
        filename = headers.get_param("filename", header="content-disposition")
        if field_name:
            if filename is not None:
                files[str(field_name)] = (Path(str(filename)).name, part_bytes)
            else:
                fields[str(field_name)] = part_bytes.decode("utf-8", errors="replace")

        pos = next_pos

    return fields, files


def _parse_upload_request(
    handler: BaseHTTPRequestHandler,
    *,
    max_upload_bytes: int,
) -> dict[str, Any]:
    """Accept either binary ``multipart/form-data`` or JSON base64 upload payloads."""
    content_type = handler.headers.get("Content-Type", "")
    # Allow overhead for multipart framing or base64 encoding.
    max_wire_bytes = int(max_upload_bytes * 1.45) + 262_144

    if content_type.lower().startswith("multipart/form-data"):
        raw = _read_request_bytes(handler, max_bytes=max_wire_bytes)
        fields, files = parse_multipart_form_data(content_type, raw)
        if "file" not in files:
            raise ApiValidationError("Multipart upload requires a 'file' field.")
        filename, file_bytes = files["file"]
        bib_raw = fields.get("bibliographic_json", "").strip()
        bib = json.loads(bib_raw) if bib_raw else None
        return {
            "filename": filename,
            "raw_bytes": file_bytes,
            "source_id": fields.get("source_id", ""),
            "profile_id": fields.get("profile_id", ""),
            "document_id": fields.get("document_id") or None,
            "pdf_dpi": int(fields.get("pdf_dpi") or 300),
            "bibliographic": bib,
        }

    body = _read_json_body(handler, max_bytes=max_wire_bytes)
    b64_data = body.get("content_base64")
    if not isinstance(b64_data, str) or not b64_data.strip():
        raise ApiValidationError("JSON upload requires 'content_base64' and 'filename'.")
    try:
        file_bytes = base64.b64decode(b64_data, validate=True)
    except Exception as exc:
        raise ApiValidationError(f"Invalid base64 upload content: {exc}") from exc
    return {
        "filename": str(body.get("filename") or "upload.png"),
        "raw_bytes": file_bytes,
        "source_id": str(body.get("source_id") or ""),
        "profile_id": str(body.get("profile_id") or ""),
        "document_id": body.get("document_id"),
        "pdf_dpi": int(body.get("pdf_dpi") or 300),
        "bibliographic": body.get("bibliographic"),
    }


def _decode_path_segments(raw_path: str) -> list[str]:
    parts = [unquote(seg) for seg in raw_path.strip("/").split("/") if seg != ""]
    for seg in parts:
        if seg in (".", "..") or "/" in seg or "\\" in seg or "\x00" in seg:
            raise ApiSecurityError("Invalid path segment.")
    return parts


def create_miras_http_server(
    service: MirasAppService,
    *,
    host: str = "127.0.0.1",
    port: int = 8780,
    interface_dir: Path | None = None,
) -> ThreadingHTTPServer:
    """Create a localhost-only ``ThreadingHTTPServer`` serving the MIRAS OCR Phase P13 UI and API."""
    if host not in _ALLOWED_LOCAL_HOSTS:
        raise ValueError(
            f"MIRAS OCR web server must bind strictly to localhost ('127.0.0.1' or 'localhost'); got {host!r}."
        )

    ui_dir = (interface_dir or _INTERFACE_DIR).resolve()

    class MirasRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            LOGGER.debug("HTTP %s - %s", self.address_string(), format % args)

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            body: bytes,
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.send_header("Cache-Control", "no-store")
            self.close_connection = True
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self'",
            )
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", encoded)

        def _send_static(self, filename: str, content_type: str) -> None:
            candidate = (ui_dir / filename).resolve()
            if not candidate.is_relative_to(ui_dir) or not candidate.is_file():
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "Static asset not found.", "error_code": "not_found"},
                )
                return
            self._send_bytes(HTTPStatus.OK, content_type, candidate.read_bytes())

        def _handle_error(self, exc: Exception) -> None:
            if isinstance(exc, MirasApiError):
                self._send_json(
                    exc.status_code,
                    {
                        "error": str(exc),
                        "error_code": exc.error_code,
                        "error_type": type(exc).__name__,
                    },
                )
            elif isinstance(exc, (ValueError, KeyError)):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": str(exc),
                        "error_code": "bad_request",
                        "error_type": type(exc).__name__,
                    },
                )
            else:  # pragma: no cover - sanitized internal fallback
                LOGGER.exception("Unhandled error in MIRAS P13 HTTP server")
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {
                        "error": f"Internal server error ({type(exc).__name__}).",
                        "error_code": "internal_error",
                        "error_type": type(exc).__name__,
                    },
                )

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            try:
                if parsed.path in ("/", "/index.html"):
                    self._send_static("index.html", "text/html; charset=utf-8")
                    return
                if parsed.path == "/styles.css":
                    self._send_static("styles.css", "text/css; charset=utf-8")
                    return
                if parsed.path == "/app.js":
                    self._send_static("app.js", "application/javascript; charset=utf-8")
                    return

                parts = _decode_path_segments(parsed.path)
                if parts == ["api", "health"]:
                    self._send_json(HTTPStatus.OK, service.get_health())
                elif parts == ["api", "profiles"]:
                    self._send_json(HTTPStatus.OK, service.list_profiles())
                elif parts == ["api", "sources"]:
                    self._send_json(HTTPStatus.OK, service.list_sources())
                elif parts == ["api", "documents"]:
                    self._send_json(HTTPStatus.OK, service.list_documents())
                elif parts == ["api", "jobs"]:
                    limit = int((qs.get("limit") or ["50"])[0])
                    self._send_json(HTTPStatus.OK, {"jobs": service.jobs.list_jobs(limit=limit)})
                elif len(parts) == 3 and parts[:2] == ["api", "jobs"]:
                    self._send_json(HTTPStatus.OK, service.jobs.get(parts[2]))
                elif parts == ["api", "search"]:
                    q = (qs.get("q") or [""])[0]
                    tier = (qs.get("tier") or ["strict"])[0]
                    mode = (qs.get("match_mode") or ["substring"])[0]
                    profiles = tuple(v for v in qs.get("profile_id", []) if v)
                    langs = tuple(v for v in qs.get("language_code", []) if v)
                    scripts = tuple(v for v in qs.get("script_code", []) if v)
                    docs = tuple(v for v in qs.get("document_id", []) if v)
                    streams = tuple(v for v in qs.get("stream", []) if v)
                    min_conf_raw = (qs.get("min_confidence") or [None])[0]
                    min_conf = float(min_conf_raw) if min_conf_raw not in (None, "") else None
                    limit = int((qs.get("limit") or ["100"])[0])
                    res = service.search(
                        query=q,
                        tier=tier,
                        match_mode=mode,
                        profile_ids=profiles,
                        language_codes=langs,
                        script_codes=scripts,
                        document_ids=docs,
                        include_streams=streams,
                        min_confidence=min_conf,
                        limit=limit,
                        redact_non_public=True,
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif len(parts) >= 3 and parts[:2] == ["api", "documents"]:
                    doc_id = parts[2]
                    if len(parts) == 3:
                        self._send_json(HTTPStatus.OK, service.get_document(doc_id))
                    elif len(parts) == 4 and parts[3] == "export":
                        fmt = (qs.get("format") or ["json"])[0]
                        tier = (qs.get("text_tier") or ["diplomatic"])[0]
                        download = (qs.get("download") or ["false"])[0].lower() == "true"
                        raw_bytes, ctype, fname = service.export_document(
                            doc_id, fmt=fmt, text_tier=tier, redact_non_public=True
                        )
                        extra = (
                            {"Content-Disposition": f'attachment; filename="{fname}"'}
                            if download
                            else None
                        )
                        self._send_bytes(HTTPStatus.OK, ctype, raw_bytes, extra_headers=extra)
                    elif len(parts) == 6 and parts[3] == "pages":
                        page_id, action = parts[4], parts[5]
                        if action == "image.png":
                            recipe = (qs.get("recipe") or [None])[0]
                            png = service.render_page_png_bytes(doc_id, page_id, recipe_name=recipe)
                            self._send_bytes(HTTPStatus.OK, "image/png", png)
                        elif action == "crop.png":
                            for key in ("x_min", "y_min", "x_max", "y_max"):
                                if key not in qs:
                                    raise ApiValidationError(f"Missing crop parameter '{key}'.")
                            png = service.render_crop_png_bytes(
                                doc_id,
                                page_id,
                                x_min=int(qs["x_min"][0]),
                                y_min=int(qs["y_min"][0]),
                                x_max=int(qs["x_max"][0]),
                                y_max=int(qs["y_max"][0]),
                            )
                            self._send_bytes(HTTPStatus.OK, "image/png", png)
                        elif action == "layout":
                            self._send_json(HTTPStatus.OK, service.get_layout(doc_id, page_id))
                        elif action == "lines":
                            self._send_json(HTTPStatus.OK, service.list_page_lines(doc_id, page_id))
                        else:
                            raise ApiNotFoundError(f"Unknown endpoint: {parsed.path}")
                    elif len(parts) == 8 and parts[3] == "pages" and parts[5] == "lines" and parts[7] == "history":
                        self._send_json(HTTPStatus.OK, service.get_line_history(doc_id, parts[4], parts[6]))
                    else:
                        raise ApiNotFoundError(f"Unknown endpoint: {parsed.path}")
                else:
                    raise ApiNotFoundError(f"Unknown endpoint: {parsed.path}")
            except Exception as exc:
                self._handle_error(exc)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            try:
                parts = _decode_path_segments(parsed.path)
                if parts == ["api", "documents", "upload"]:
                    up = _parse_upload_request(self, max_upload_bytes=service.max_upload_bytes)
                    res = service.upload_document(**up)
                    self._send_json(HTTPStatus.CREATED, res)
                    return

                body = _read_json_body(self)
                if parts == ["api", "sources"]:
                    self._send_json(HTTPStatus.CREATED, service.register_source(body))
                elif parts == ["api", "checkpoints", "register"]:
                    self._send_json(HTTPStatus.OK, service.register_checkpoint(body))
                elif parts == ["api", "search"]:
                    filters = body.get("filters") or {}
                    res = service.search(
                        query=str(body.get("query") or ""),
                        tier=str(body.get("tier") or "strict"),
                        match_mode=str(body.get("match_mode") or "substring"),
                        profile_ids=tuple(filters.get("profile_ids", ())),
                        language_codes=tuple(filters.get("language_codes", ())),
                        script_codes=tuple(filters.get("script_codes", ())),
                        document_ids=tuple(filters.get("document_ids", ())),
                        include_streams=tuple(filters.get("include_streams", ())),
                        min_confidence=filters.get("min_confidence"),
                        limit=int(body.get("limit") or 100),
                        redact_non_public=True,
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif len(parts) == 6 and parts[:2] == ["api", "documents"] and parts[3] == "pages":
                    doc_id, page_id, action = parts[2], parts[4], parts[5]
                    if action == "preprocess":
                        recipe = str(body.get("recipe_name") or "no_preprocessing")
                        self._send_json(
                            HTTPStatus.OK,
                            service.run_preprocessing(doc_id, page_id, recipe_name=recipe),
                        )
                    elif action == "segment":
                        cfg_name = body.get("layout_config_name")
                        self._send_json(
                            HTTPStatus.OK,
                            service.run_segmentation(doc_id, page_id, layout_config_name=cfg_name),
                        )
                    elif action == "recognize":
                        sync = (qs.get("sync") or ["false"])[0].lower() == "true" or bool(body.get("sync", False))
                        job_payload = service.submit_recognition_job(doc_id, page_id, body, sync=sync)
                        status = HTTPStatus.OK if sync else HTTPStatus.ACCEPTED
                        self._send_json(status, job_payload)
                    else:
                        raise ApiNotFoundError(f"Unknown endpoint: {parsed.path}")
                else:
                    raise ApiNotFoundError(f"Unknown endpoint: {parsed.path}")
            except Exception as exc:
                self._handle_error(exc)

        def do_PUT(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            try:
                parts = _decode_path_segments(parsed.path)
                body = _read_json_body(self)
                if len(parts) == 7 and parts[:2] == ["api", "documents"] and parts[3] == "pages" and parts[5] == "lines":
                    res = service.update_line_transcription(parts[2], parts[4], parts[6], body)
                    self._send_json(HTTPStatus.OK, res)
                else:
                    raise ApiNotFoundError(f"Unknown endpoint: {parsed.path}")
            except Exception as exc:
                self._handle_error(exc)

        def do_DELETE(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            try:
                parts = _decode_path_segments(parsed.path)
                if len(parts) == 3 and parts[:2] == ["api", "documents"]:
                    self._send_json(HTTPStatus.OK, service.delete_document(parts[2]))
                else:
                    raise ApiNotFoundError(f"Unknown endpoint: {parsed.path}")
            except Exception as exc:
                self._handle_error(exc)

    return ThreadingHTTPServer((host, port), MirasRequestHandler)
