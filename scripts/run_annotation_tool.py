"""Localhost annotation tool launcher and headless HTTP end-to-end self-test for Phase P04."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import threading
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.annotation import (  # noqa: E402
    AnnotationWorkspaceService,
    SourceAccessBlockedError,
    create_annotation_http_server,
)
from src.datasets import DEFAULT_SOURCE_REGISTRY_PATH  # noqa: E402
from src.ingestion.validators import compute_file_sha256  # noqa: E402


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _create_synthetic_sample_png(path: Path) -> Path:
    """Create a clean synthetic white page with dark horizontal text-like bands."""
    img = Image.new("RGB", (640, 260), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((48, 42, 580, 74), fill=(25, 25, 25))
    draw.rectangle((64, 118, 560, 150), fill=(20, 20, 20))
    draw.rectangle((56, 188, 490, 218), fill=(30, 30, 30))
    img.save(path, format="PNG")
    return path


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json; charset=utf-8")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _http_bytes(url: str) -> tuple[int, bytes]:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return resp.status, resp.read()


def run_self_test() -> int:
    """Run headless HTTP server tests covering UI assets, box CRUD, crops, Unicode, and 2nd review."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        sample_png = _create_synthetic_sample_png(tmp / "sample_ota_page.png")
        sha_before = compute_file_sha256(sample_png)

        ws = AnnotationWorkspaceService(tmp / "workspace", registry_path=DEFAULT_SOURCE_REGISTRY_PATH)

        # Verify restricted source is blocked from entering the workspace.
        try:
            ws.register_page(
                source_id="src_private_manuscript_example_001",
                document_id="doc_restricted",
                page_id="page_restricted",
                image_path=sample_png,
            )
            raise AssertionError("Restricted source should be blocked from annotation workspace.")
        except SourceAccessBlockedError:
            pass

        ws.register_page(
            source_id="src_synth_ota_print_demo_001",
            document_id="doc_ota_demo_01",
            page_id="page_ota_0001",
            image_path=sample_png,
            seed_from_p03=True,
        )

        server = create_annotation_http_server(ws, host="127.0.0.1", port=0)
        port = int(server.server_address[1])
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            status_html, html_bytes = _http_bytes(f"{base}/")
            assert status_html == 200 and b"MIRAS OCR" in html_bytes

            status_h, health = _http_json(f"{base}/api/health")
            assert status_h == 200 and health["status"] == "ok"

            # Verify PNG page & live crop endpoints
            status_img, img_bytes = _http_bytes(f"{base}/api/pages/page_ota_0001/image.png")
            assert status_img == 200 and Image.open(BytesIO(img_bytes)).size == (640, 260)

            status_crop, crop_bytes = _http_bytes(
                f"{base}/api/pages/page_ota_0001/crop.png?x_min=40&y_min=36&x_max=590&y_max=82"
            )
            assert status_crop == 200 and Image.open(BytesIO(crop_bytes)).size == (550, 46)

            # Empty text_raw on text_line must fail validation (HTTP 400).
            bad_code, bad_resp = _http_json(
                f"{base}/api/pages/page_ota_0001/lines",
                method="POST",
                payload={
                    "line_id": "line_0001",
                    "order_index": 0,
                    "annotation_type": "text_line",
                    "bbox": {"x_min": 40, "y_min": 36, "x_max": 590, "y_max": 82},
                    "text_raw": "   ",
                    "annotator_id": "annotator_01",
                },
            )
            assert bad_code == 400 and "empty" in bad_resp["error"].lower()

            # Save Ottoman + Arabic harakat + tatweel exact Unicode transcription.
            ottoman_text = "مـيـراس پَدَر گوزَل دَڭِز [[UNCERTAIN:بِسْمِ]]"
            ok_code, bundle = _http_json(
                f"{base}/api/pages/page_ota_0001/lines",
                method="POST",
                payload={
                    "line_id": "line_0001",
                    "order_index": 0,
                    "annotation_type": "text_line",
                    "diacritics_status": "partial",
                    "bbox": {"x_min": 40, "y_min": 36, "x_max": 590, "y_max": 82},
                    "text_raw": ottoman_text,
                    "annotator_id": "annotator_01",
                },
            )
            assert ok_code == 200
            assert bundle["document"]["lines"][0]["text_raw"] == ottoman_text

            # Reload from disk and verify exact lossless round-trip + audit trail.
            rel_code, reloaded = _http_json(
                f"{base}/api/pages/page_ota_0001/reload",
                method="POST",
                payload={},
            )
            assert rel_code == 200
            assert reloaded["document"]["lines"][0]["text_raw"] == ottoman_text

            # Second-reviewer self-approval must be blocked (HTTP 409).
            self_rev_code, _ = _http_json(
                f"{base}/api/pages/page_ota_0001/lines/line_0001/review",
                method="POST",
                payload={"reviewer_id": "annotator_01", "action": "accept"},
            )
            assert self_rev_code == 409

            # Second-reviewer correction updates text and appends audit event.
            corrected_text = "مـيـراس پَدَر گوزَل دَڭِز بِسْمِ اللّٰهِ"
            rev_code, rev_bundle = _http_json(
                f"{base}/api/pages/page_ota_0001/lines/line_0001/review",
                method="POST",
                payload={
                    "reviewer_id": "reviewer_02",
                    "action": "correct",
                    "comment": "Resolved uncertain final word",
                    "corrected_text_raw": corrected_text,
                    "corrected_bbox": {"x_min": 42, "y_min": 36, "x_max": 590, "y_max": 82},
                },
            )
            assert rev_code == 200
            line_rec = rev_bundle["document"]["lines"][0]
            assert line_rec["review_status"] == "corrected"
            assert line_rec["text_raw"] == corrected_text
            assert len(line_rec["audit_trail"]) == 2
            assert compute_file_sha256(sample_png) == sha_before
        finally:
            server.shutdown()
            server.server_close()

    print(
        "[PASS] Phase P04 local annotation tool HTTP self-test passed "
        "(restricted block, P03 seed, crop PNG, exact Ottoman/Arabic Unicode save/reload, 2nd review audit)."
    )
    return 0


def main() -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="Run MIRAS OCR Phase P04 local annotation server.")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("outputs/p04_annotation_workspace"),
        help="Workspace directory outside data/raw/ for saved annotations and crops.",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_SOURCE_REGISTRY_PATH,
        help="Path to source registry CSV.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Localhost bind address.")
    parser.add_argument("--port", type=int, default=8765, help="Localhost HTTP port.")
    parser.add_argument(
        "--demo-sample",
        action="store_true",
        help="Generate and register a permitted synthetic demo page if workspace is empty.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run headless HTTP end-to-end self-test and exit.",
    )
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    ws = AnnotationWorkspaceService(args.workspace, registry_path=args.registry)
    if args.demo_sample and not ws.list_pages():
        demo_dir = Path(args.workspace).resolve() / "demo_samples"
        demo_dir.mkdir(parents=True, exist_ok=True)
        demo_img = _create_synthetic_sample_png(demo_dir / "synthetic_tr_demo_page.png")
        ws.register_page(
            source_id="src_synth_tr_demo_001",
            document_id="doc_tr_demo_001",
            page_id="page_tr_demo_0001",
            image_path=demo_img,
            seed_from_p03=True,
        )

    server = create_annotation_http_server(ws, host=args.host, port=args.port)
    print(f"MIRAS OCR Annotation Tool running at http://{args.host}:{args.port}/")
    print(f"Workspace directory: {ws.workspace_dir}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down annotation server...")
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
