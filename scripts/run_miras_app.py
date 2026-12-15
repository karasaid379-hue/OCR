"""Localhost MIRAS OCR Phase P13 web application launcher and headless end-to-end self-test."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api import (  # noqa: E402
    MirasAppService,
    ModelCheckpointRegistry,
    create_miras_http_server,
)
from src.datasets import DEFAULT_SOURCE_REGISTRY_PATH  # noqa: E402
from src.export import validate_document_ocr_bundle  # noqa: E402
from src.ingestion.validators import compute_file_sha256  # noqa: E402
from src.model.charset import CharacterSet  # noqa: E402
from src.model.checkpoint import save_model_checkpoint  # noqa: E402
from src.model.config import CRNNModelConfig  # noqa: E402
from src.model.crnn import CRNNRecognizer  # noqa: E402


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json; charset=utf-8")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _http_bytes(url: str) -> tuple[int, bytes, dict[str, str]]:
    with urllib.request.urlopen(url, timeout=20) as resp:
        return resp.status, resp.read(), dict(resp.headers.items())


def _http_multipart_upload(
    url: str,
    *,
    filename: str,
    file_bytes: bytes,
    fields: dict[str, str],
) -> tuple[int, dict]:
    boundary = f"mirasBoundary{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode("utf-8")
        )
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _create_synthetic_sample_png(path: Path) -> Path:
    img = Image.new("RGB", (620, 220), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((48, 42, 560, 74), fill=(25, 25, 25))
    draw.rectangle((54, 120, 520, 152), fill=(20, 20, 20))
    img.save(path, format="PNG")
    return path


def _create_smoke_checkpoint(path: Path, profile_id: str) -> Path:
    charset_map = {
        "tr_latin_print": REPO_ROOT / "configs" / "charsets" / "tr_latin_v1.json",
        "ottoman_print": REPO_ROOT / "configs" / "charsets" / "ottoman_arabic_print_v1.json",
    }
    charset = CharacterSet.from_json_file(charset_map[profile_id])
    direction = "ltr" if profile_id == "tr_latin_print" else "rtl"
    cfg = CRNNModelConfig(
        model_version="crnn_smoke_test_v1",
        architecture_name="crnn_bilstm_ctc",
        profile_id=profile_id,
        reading_direction=direction,
        charset_policy_id=charset.charset_policy_id,
        charset_version=charset.charset_version,
        num_classes=charset.num_classes,
        blank_index=charset.blank_index,
        in_channels=1,
        input_height=64,
        min_image_width=16,
        max_image_width=2048,
        cnn_channels=(16, 32, 64, 64),
        lstm_hidden_size=32,
        lstm_layers=1,
        lstm_dropout=0.0,
        init_seed=42,
    )
    model = CRNNRecognizer(cfg)
    save_model_checkpoint(
        path,
        model=model,
        charset=charset,
        training_metadata={
            "run_name": f"{profile_id}_selftest_synth",
            "dataset_version": f"{profile_id}_synth_selftest_v1",
            "val_cer": 0.5,
            "preprocessing_recipe": "no_preprocessing",
        },
    )
    return path


def run_self_test() -> int:
    """Run headless HTTP end-to-end verification across upload, preprocess, layout, OCR, edit, search, export."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        sample_png = _create_synthetic_sample_png(tmp / "sample_tr.png")
        orig_sha = compute_file_sha256(sample_png)
        raw_png_bytes = sample_png.read_bytes()

        ckpt_tr = _create_smoke_checkpoint(tmp / "tr_smoke.pt", "tr_latin_print")
        ckpt_reg = ModelCheckpointRegistry(device="cpu", auto_discover=False)
        ckpt_reg.register_checkpoint(ckpt_tr, expected_profile_id="tr_latin_print")

        service = MirasAppService(
            tmp / "workspace",
            registry_path=DEFAULT_SOURCE_REGISTRY_PATH,
            checkpoint_registry=ckpt_reg,
            device="cpu",
            auto_discover_checkpoints=False,
        )
        server = create_miras_http_server(service, host="127.0.0.1", port=0)
        port = int(server.server_address[1])
        base = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            # 1. Static UI + Health + Profiles
            s_html, html_b, _ = _http_bytes(f"{base}/")
            assert s_html == 200 and b"MIRAS OCR" in html_b
            s_css, _, _ = _http_bytes(f"{base}/styles.css")
            s_js, _, _ = _http_bytes(f"{base}/app.js")
            assert s_css == 200 and s_js == 200

            s_h, health = _http_json(f"{base}/api/health")
            assert s_h == 200 and health["status"] == "ok"

            s_p, profs = _http_json(f"{base}/api/profiles")
            assert s_p == 200
            quran = next(p for p in profs["profiles"] if p["profile_id"] == "quran_mushaf_future")
            assert quran["availability_status"] == "locked_specialist_future"
            tr_prof = next(p for p in profs["profiles"] if p["profile_id"] == "tr_latin_print")
            assert tr_prof["status_badge"] == "synthetic_pipeline_validation"

            # 2. Restricted source rejected (403)
            s_blk, _ = _http_multipart_upload(
                f"{base}/api/documents/upload",
                filename="sample_tr.png",
                file_bytes=raw_png_bytes,
                fields={
                    "source_id": "src_private_manuscript_example_001",
                    "profile_id": "ottoman_handwritten",
                },
            )
            assert s_blk == 403

            # 3. Binary-exact multipart upload
            s_up, up_res = _http_multipart_upload(
                f"{base}/api/documents/upload",
                filename="sample_tr.png",
                file_bytes=raw_png_bytes,
                fields={
                    "source_id": "src_synth_tr_demo_001",
                    "profile_id": "tr_latin_print",
                    "document_id": "doc_selftest_tr",
                },
            )
            assert s_up == 201
            doc = up_res["document"]
            assert doc["source_sha256"] == orig_sha
            page_id = doc["pages"][0]["page_id"]

            # 4. P02 preprocess preview & P03 segmentation
            s_prep, prep = _http_json(
                f"{base}/api/documents/doc_selftest_tr/pages/{page_id}/preprocess",
                method="POST",
                payload={"recipe_name": "tr_latin_print_default"},
            )
            assert s_prep == 200 and prep["recipe_name"] == "tr_latin_print_default"

            s_seg, seg = _http_json(
                f"{base}/api/documents/doc_selftest_tr/pages/{page_id}/segment",
                method="POST",
                payload={"layout_config_name": "tr_latin_ltr_default"},
            )
            assert s_seg == 200 and len(seg["layout"]["lines"]) >= 2

            # 5. Async recognition + poll
            s_rec, job = _http_json(
                f"{base}/api/documents/doc_selftest_tr/pages/{page_id}/recognize",
                method="POST",
                payload={"preprocessing_recipe": "no_preprocessing"},
            )
            assert s_rec == 202
            for _ in range(60):
                _, j_state = _http_json(f"{base}/api/jobs/{job['job_id']}")
                if j_state["status"] in ("succeeded", "failed"):
                    break
                time.sleep(0.05)
            assert j_state["status"] == "succeeded"
            lines = j_state["result"]["lines"]
            assert len(lines) >= 2
            first_line = lines[0]
            orig_ocr_text = first_line["text_raw"]

            # 6. Inline diplomatic correction preserving initial_ocr_text_raw
            edited_tr = "İstanbul İle İşaret [[UNCERTAIN:miras]]"
            s_edit, edit_res = _http_json(
                f"{base}/api/documents/doc_selftest_tr/pages/{page_id}/lines/{first_line['line_id']}",
                method="PUT",
                payload={
                    "text_raw": edited_tr,
                    "review_status": "corrected",
                    "actor_id": "selftest_reviewer",
                    "note": "Verified Turkish I/İ",
                },
            )
            assert s_edit == 200
            assert edit_res["line"]["initial_ocr_text_raw"] == orig_ocr_text
            assert edit_res["line"]["text_raw"] == edited_tr
            assert len(edit_res["history"]) == 1

            # 7. Strict & broad search
            s_srch, srch = _http_json(
                f"{base}/api/search",
                method="POST",
                payload={"query": "istanbul", "tier": "strict", "match_mode": "substring"},
            )
            assert s_srch == 200 and srch["total_hits"] == 1
            assert '<mark class="miras-hit">' in srch["hits"][0]["highlighted_html"]

            # 8. Exports (JSON schema validated + TXT + CSV + HTML)
            s_ej, json_b, _ = _http_bytes(f"{base}/api/documents/doc_selftest_tr/export?format=json")
            assert s_ej == 200
            validate_document_ocr_bundle(json.loads(json_b.decode("utf-8")))

            s_et, txt_b, _ = _http_bytes(f"{base}/api/documents/doc_selftest_tr/export?format=txt&text_tier=diplomatic")
            assert s_et == 200 and edited_tr in txt_b.decode("utf-8")

            s_ec, csv_b, _ = _http_bytes(f"{base}/api/documents/doc_selftest_tr/export?format=csv")
            assert s_ec == 200 and edited_tr in csv_b.decode("utf-8")

            s_eh, html_exp_b, _ = _http_bytes(f"{base}/api/documents/doc_selftest_tr/export?format=html")
            assert s_eh == 200 and edited_tr in html_exp_b.decode("utf-8")

            # Verify Image crop endpoint
            bb = first_line["bbox"]
            s_crop, crop_b, _ = _http_bytes(
                f"{base}/api/documents/doc_selftest_tr/pages/{page_id}/crop.png"
                f"?x_min={bb['x_min']}&y_min={bb['y_min']}&x_max={bb['x_max']}&y_max={bb['y_max']}"
            )
            assert s_crop == 200 and Image.open(BytesIO(crop_b)).size[0] > 0
        finally:
            server.shutdown()
            server.server_close()
            service.shutdown()

    print(
        "[PASS] Phase P13 web application HTTP self-test passed "
        "(UI assets, governance block, SHA-256 binary upload, P02/P03 preview, async CRNN job, "
        "inline correction audit trail, strict search, JSON/TXT/CSV/HTML exports)."
    )
    return 0


def main() -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="Run MIRAS OCR Phase P13 local web application.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Localhost bind host (127.0.0.1 or localhost).")
    parser.add_argument("--port", type=int, default=8780, help="Localhost HTTP port (default: 8780).")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("outputs/p13_web_workspace"),
        help="Workspace directory outside data/raw/.",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_SOURCE_REGISTRY_PATH,
        help="Seed source registry CSV path.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Inference device preference (default: auto).",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        help="Optional profile_id=path override (repeatable), e.g. tr_latin_print=outputs/.../best_checkpoint.pt.",
    )
    parser.add_argument(
        "--no-auto-discover",
        action="store_true",
        help="Disable automatic checkpoint discovery in outputs/ and models/checkpoints/.",
    )
    parser.add_argument("--self-test", action="store_true", help="Run headless HTTP self-test and exit.")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    service = MirasAppService(
        args.workspace,
        registry_path=args.registry,
        device=args.device,
        auto_discover_checkpoints=not args.no_auto_discover,
    )
    for spec in args.checkpoint:
        if "=" not in spec:
            raise SystemExit(f"Invalid --checkpoint value {spec!r}; expected profile_id=path.")
        pid, ckpt_path = spec.split("=", 1)
        service.checkpoint_registry.register_checkpoint(
            ckpt_path.strip(),
            expected_profile_id=pid.strip(),
            set_as_default=True,
            source_kind="cli_registered",
        )

    server = create_miras_http_server(service, host=args.host, port=args.port)
    print(f"MIRAS OCR Web Application running at http://{args.host}:{args.port}/")
    print(f"Workspace directory : {service.workspace_dir}")
    print(f"Inference device    : {service.checkpoint_registry.device}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down MIRAS OCR Web Application...")
    finally:
        server.shutdown()
        server.server_close()
        service.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
