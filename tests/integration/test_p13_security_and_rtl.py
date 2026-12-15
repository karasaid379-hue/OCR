"""Security, governance, checkpoint isolation, and RTL/Bidi safety tests for Phase P13."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.error
import urllib.request

from PIL import Image, ImageDraw
import pytest

from src.api import (
    ApiSecurityError,
    MirasAppService,
    ModelCheckpointRegistry,
    create_miras_http_server,
)
from src.datasets import DEFAULT_SOURCE_REGISTRY_PATH
from src.model.charset import CharacterSet
from src.model.checkpoint import save_model_checkpoint
from src.model.config import CRNNModelConfig
from src.model.crnn import CRNNRecognizer

REPO_ROOT = Path(__file__).resolve().parents[2]


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json; charset=utf-8")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _http_raw(url: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8", errors="replace")


def _make_smoke_checkpoint(path: Path, profile_id: str) -> Path:
    charset_map = {
        "tr_latin_print": REPO_ROOT / "configs" / "charsets" / "tr_latin_v1.json",
        "ar_modern_print": REPO_ROOT / "configs" / "charsets" / "ar_modern_print_v1.json",
    }
    charset = CharacterSet.from_json_file(charset_map[profile_id])
    direction = "ltr" if profile_id == "tr_latin_print" else "rtl"
    cfg = CRNNModelConfig(
        model_version=f"crnn_sec_{profile_id}",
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
        init_seed=11,
    )
    save_model_checkpoint(
        path,
        model=CRNNRecognizer(cfg),
        charset=charset,
        training_metadata={"run_name": f"{profile_id}_sec_synth", "dataset_version": "synth_sec_v1"},
    )
    return path


def test_localhost_only_binding_and_raw_data_guard(tmp_path: Path) -> None:
    """Reject 0.0.0.0 host binding and workspaces inside data/raw/."""
    with pytest.raises(ApiSecurityError):
        MirasAppService(REPO_ROOT / "data" / "raw" / "p13_forbidden", auto_discover_checkpoints=False)

    service = MirasAppService(
        tmp_path / "ws",
        registry_path=DEFAULT_SOURCE_REGISTRY_PATH,
        device="cpu",
        auto_discover_checkpoints=False,
    )
    try:
        with pytest.raises(ValueError, match="127.0.0.1"):
            create_miras_http_server(service, host="0.0.0.0", port=0)
    finally:
        service.shutdown()


def test_governance_locks_checkpoint_isolation_uploads_and_path_traversal(tmp_path: Path) -> None:
    """Enforce restricted-source blocks, Quran lock, zero cross-profile fallback, upload validation, and traversal guards."""
    import base64

    tr_ckpt = _make_smoke_checkpoint(tmp_path / "tr.pt", "tr_latin_print")
    ckpt_reg = ModelCheckpointRegistry(device="cpu", auto_discover=False)
    ckpt_reg.register_checkpoint(tr_ckpt, expected_profile_id="tr_latin_print")

    service = MirasAppService(
        tmp_path / "ws",
        registry_path=DEFAULT_SOURCE_REGISTRY_PATH,
        checkpoint_registry=ckpt_reg,
        device="cpu",
        max_upload_bytes=16_384,
        auto_discover_checkpoints=False,
    )
    server = create_miras_http_server(service, host="127.0.0.1", port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        img = Image.new("RGB", (320, 120), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle((20, 35, 280, 65), fill=(20, 20, 20))
        img_path = tmp_path / "tiny.png"
        img.save(img_path, format="PNG")
        valid_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")

        # 1. Locked quran_mushaf_future rejected (403)
        c_q, _ = _http_json(
            f"{base}/api/documents/upload",
            method="POST",
            payload={
                "filename": "tiny.png",
                "content_base64": valid_b64,
                "source_id": "src_quran_mushaf_future_001",
                "profile_id": "quran_mushaf_future",
            },
        )
        assert c_q == 403

        # 2. Restricted private source rejected (403)
        c_r, _ = _http_json(
            f"{base}/api/documents/upload",
            method="POST",
            payload={
                "filename": "tiny.png",
                "content_base64": valid_b64,
                "source_id": "src_private_manuscript_example_001",
                "profile_id": "ottoman_handwritten",
            },
        )
        assert c_r == 403

        # 3. Profile mismatch when registering checkpoint rejected (409)
        c_mis, _ = _http_json(
            f"{base}/api/checkpoints/register",
            method="POST",
            payload={"checkpoint_path": str(tr_ckpt), "expected_profile_id": "ottoman_print"},
        )
        assert c_mis == 409

        # 4. Upload Ottoman page when NO Ottoman checkpoint is loaded -> recognition returns 422 (no fallback to tr_latin_print)
        c_up_ota, ota_up = _http_json(
            f"{base}/api/documents/upload",
            method="POST",
            payload={
                "filename": "tiny.png",
                "content_base64": valid_b64,
                "source_id": "src_synth_ota_print_demo_001",
                "profile_id": "ottoman_print",
                "document_id": "doc_no_ckpt",
            },
        )
        assert c_up_ota == 201
        pg_ota = ota_up["document"]["pages"][0]["page_id"]
        c_no_ckpt, no_ckpt_err = _http_json(
            f"{base}/api/documents/doc_no_ckpt/pages/{pg_ota}/recognize?sync=true",
            method="POST",
            payload={},
        )
        assert c_no_ckpt == 422 and no_ckpt_err["error_code"] == "checkpoint_unavailable"

        # 5. Corrupt & spoofed uploads rejected (400)
        c_bad_png, _ = _http_json(
            f"{base}/api/documents/upload",
            method="POST",
            payload={
                "filename": "corrupt.png",
                "content_base64": base64.b64encode(b"not-a-png").decode("ascii"),
                "source_id": "src_synth_tr_demo_001",
                "profile_id": "tr_latin_print",
            },
        )
        assert c_bad_png == 400

        c_spoof_pdf, _ = _http_json(
            f"{base}/api/documents/upload",
            method="POST",
            payload={
                "filename": "spoofed.pdf",
                "content_base64": valid_b64,
                "source_id": "src_synth_tr_demo_001",
                "profile_id": "tr_latin_print",
            },
        )
        assert c_spoof_pdf == 400

        # 6. Oversized payload rejected (413)
        big_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 20_000).decode("ascii")
        c_big, _ = _http_json(
            f"{base}/api/documents/upload",
            method="POST",
            payload={
                "filename": "big.png",
                "content_base64": big_b64,
                "source_id": "src_synth_tr_demo_001",
                "profile_id": "tr_latin_print",
            },
        )
        assert c_big == 413

        # 7. Path traversal rejected cleanly with no raw OS paths or tracebacks
        for trav_url in (
            f"{base}/../../requirements.txt",
            f"{base}/api/documents/..%2F..%2Fetc/export",
        ):
            c_trv, body_trv = _http_raw(trav_url)
            assert c_trv in (400, 404)
            assert "Traceback" not in body_trv
            assert "c:\\OCR" not in body_trv
    finally:
        server.shutdown()
        server.server_close()
        service.shutdown()


def test_rtl_logical_order_mixed_bidi_and_harfbuzz_highlight_css(tmp_path: Path) -> None:
    """Preserve logical Unicode order on mixed RTL+LTR lines and verify HarfBuzz-safe highlight CSS."""
    import base64

    ar_ckpt = _make_smoke_checkpoint(tmp_path / "ar.pt", "ar_modern_print")
    ckpt_reg = ModelCheckpointRegistry(device="cpu", auto_discover=False)
    ckpt_reg.register_checkpoint(ar_ckpt, expected_profile_id="ar_modern_print")

    service = MirasAppService(
        tmp_path / "ws",
        registry_path=DEFAULT_SOURCE_REGISTRY_PATH,
        checkpoint_registry=ckpt_reg,
        device="cpu",
        auto_discover_checkpoints=False,
    )
    server = create_miras_http_server(service, host="127.0.0.1", port=0)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        img = Image.new("RGB", (540, 140), color=(255, 255, 255))
        ImageDraw.Draw(img).rectangle((40, 45, 500, 80), fill=(25, 25, 25))
        p_img = tmp_path / "ar.png"
        img.save(p_img, format="PNG")
        b64 = base64.b64encode(p_img.read_bytes()).decode("ascii")

        c_up, up = _http_json(
            f"{base}/api/documents/upload",
            method="POST",
            payload={
                "filename": "ar.png",
                "content_base64": b64,
                "source_id": "src_synth_ar_modern_demo_001",
                "profile_id": "ar_modern_print",
                "document_id": "doc_ar_bidi",
            },
        )
        assert c_up == 201
        pg_id = up["document"]["pages"][0]["page_id"]

        c_rec, rec = _http_json(
            f"{base}/api/documents/doc_ar_bidi/pages/{pg_id}/recognize?sync=true",
            method="POST",
            payload={},
        )
        assert c_rec == 200 and rec["status"] == "succeeded"
        line0 = rec["result"]["lines"][0]

        mixed_bidi = "صفحة ١٢ — كتاب مِراس (1892) [[SYMBOL]]"
        c_ed, ed = _http_json(
            f"{base}/api/documents/doc_ar_bidi/pages/{pg_id}/lines/{line0['line_id']}",
            method="PUT",
            payload={"text_raw": mixed_bidi, "actor_id": "ar_reviewer", "note": "Mixed bidi test"},
        )
        assert c_ed == 200
        assert ed["line"]["text_raw"] == mixed_bidi
        assert ed["line"]["text_raw"][::-1] != ed["line"]["text_raw"]

        _, srch = _http_json(
            f"{base}/api/search",
            method="POST",
            payload={"query": "مراس", "tier": "strict", "match_mode": "substring"},
        )
        assert srch["total_hits"] == 1
        assert srch["hits"][0]["text_raw"] == mixed_bidi
        assert '<mark class="miras-hit">مِراس</mark>' in srch["hits"][0]["highlighted_html"]

        _, html_doc = _http_raw(f"{base}/api/documents/doc_ar_bidi/export?format=html")
        assert mixed_bidi in html_doc
        assert 'dir="rtl"' in html_doc

        _, css_text = _http_raw(f"{base}/styles.css")
        assert "mark.miras-hit" in css_text
        assert "padding: 0;" in css_text
    finally:
        server.shutdown()
        server.server_close()
        service.shutdown()
