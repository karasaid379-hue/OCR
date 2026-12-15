"""End-to-end API and multi-profile workflow integration tests for MIRAS OCR Phase P13."""

from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
import uuid

from PIL import Image, ImageDraw
import pymupdf

from src.api import MirasAppService, ModelCheckpointRegistry, create_miras_http_server
from src.datasets import DEFAULT_SOURCE_REGISTRY_PATH
from src.export import load_csv_rows, load_jsonl_rows, validate_document_ocr_bundle
from src.ingestion.validators import compute_file_sha256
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
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _http_bytes(url: str) -> tuple[int, bytes]:
    with urllib.request.urlopen(url, timeout=20) as resp:
        return resp.status, resp.read()


def _http_multipart_upload(
    url: str,
    *,
    filename: str,
    file_bytes: bytes,
    fields: dict[str, str],
) -> tuple[int, dict]:
    boundary = f"p13TestBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode("utf-8")
        )
    chunks.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    req = urllib.request.Request(url, data=b"".join(chunks), method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _make_sample_png(path: Path) -> Path:
    img = Image.new("RGB", (620, 220), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((48, 42, 560, 74), fill=(25, 25, 25))
    draw.rectangle((54, 120, 520, 152), fill=(20, 20, 20))
    img.save(path, format="PNG")
    return path


def _make_smoke_checkpoint(path: Path, profile_id: str) -> Path:
    charset_paths = {
        "tr_latin_print": REPO_ROOT / "configs" / "charsets" / "tr_latin_v1.json",
        "ottoman_print": REPO_ROOT / "configs" / "charsets" / "ottoman_arabic_print_v1.json",
    }
    charset = CharacterSet.from_json_file(charset_paths[profile_id])
    direction = "ltr" if profile_id == "tr_latin_print" else "rtl"
    cfg = CRNNModelConfig(
        model_version=f"crnn_p13_test_{profile_id}",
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
        init_seed=7,
    )
    model = CRNNRecognizer(cfg)
    save_model_checkpoint(
        path,
        model=model,
        charset=charset,
        training_metadata={
            "run_name": f"{profile_id}_test_synth",
            "dataset_version": f"{profile_id}_synth_test_v1",
            "val_cer": 0.45,
            "preprocessing_recipe": "no_preprocessing",
        },
    )
    return path


def _poll_job(base_url: str, job_id: str) -> dict:
    for _ in range(80):
        status, data = _http_json(f"{base_url}/api/jobs/{job_id}")
        assert status == 200
        if data["status"] in ("succeeded", "failed"):
            return data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out.")


def test_registry_discovers_local_ablation_runs_without_collision() -> None:
    """Discover all local synthetic checkpoints uniquely and pick lowest val_cer per profile."""
    reg = ModelCheckpointRegistry(device="cpu", auto_discover=True)
    payload = reg.list_profiles_payload()
    by_pid = {p["profile_id"]: p for p in payload["profiles"]}

    assert len(by_pid) == 7
    assert by_pid["quran_mushaf_future"]["availability_status"] == "locked_specialist_future"
    assert by_pid["quran_mushaf_future"]["checkpoints"] == []

    all_ids: list[str] = []
    for pid in (
        "tr_latin_print",
        "ar_modern_print",
        "ar_historical_print",
        "ottoman_print",
        "ottoman_handwritten",
        "ar_handwritten",
    ):
        prof = by_pid[pid]
        if prof["checkpoints"]:
            assert prof["status_badge"] == "synthetic_pipeline_validation"
            ids = [c["checkpoint_id"] for c in prof["checkpoints"]]
            assert len(ids) == len(set(ids))
            all_ids.extend(ids)
            cers = [c["best_val_cer"] for c in prof["checkpoints"] if c["best_val_cer"] is not None]
            if cers:
                default_ckpt = next(c for c in prof["checkpoints"] if c["checkpoint_id"] == prof["default_checkpoint_id"])
                top_tier = [c for c in prof["checkpoints"] if c["best_val_cer"] is not None and c["best_val_cer"] <= 0.020]
                if len(top_tier) >= 2:
                    def _ver_rank(item: dict) -> int:
                        rn = (item.get("run_name") or "").lower()
                        return 0 if "v2_1" in rn else (1 if "v2" in rn else 2)

                    best_rank = min(_ver_rank(c) for c in top_tier)
                    rank_pool = [c["best_val_cer"] for c in top_tier if _ver_rank(c) == best_rank]
                    assert default_ckpt["best_val_cer"] == min(rank_pool)
                else:
                    assert default_ckpt["best_val_cer"] == min(cers)
    assert len(all_ids) == len(set(all_ids))


def test_e2e_multi_profile_workflow_upload_preprocess_segment_recognize_edit_search_export(tmp_path: Path) -> None:
    """Exercise full P13 HTTP workflow across LTR Turkish and RTL Ottoman profiles."""
    tr_ckpt = _make_smoke_checkpoint(tmp_path / "tr.pt", "tr_latin_print")
    ota_ckpt = _make_smoke_checkpoint(tmp_path / "ota.pt", "ottoman_print")

    ckpt_reg = ModelCheckpointRegistry(device="cpu", auto_discover=False)
    ckpt_reg.register_checkpoint(tr_ckpt, expected_profile_id="tr_latin_print")
    ckpt_reg.register_checkpoint(ota_ckpt, expected_profile_id="ottoman_print")

    service = MirasAppService(
        tmp_path / "workspace",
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
        # Static assets
        for route in ("/", "/styles.css", "/app.js"):
            code, _ = _http_bytes(f"{base}{route}")
            assert code == 200

        # 1. Binary multipart upload (Turkish LTR) preserving exact SHA-256
        tr_png = _make_sample_png(tmp_path / "tr_page.png")
        tr_bytes = tr_png.read_bytes()
        tr_sha = compute_file_sha256(tr_png)
        s_up1, res_up1 = _http_multipart_upload(
            f"{base}/api/documents/upload",
            filename="tr_page.png",
            file_bytes=tr_bytes,
            fields={
                "source_id": "src_synth_tr_demo_001",
                "profile_id": "tr_latin_print",
                "document_id": "doc_e2e_tr",
            },
        )
        assert s_up1 == 201
        assert res_up1["document"]["source_sha256"] == tr_sha
        tr_page_id = res_up1["document"]["pages"][0]["page_id"]

        # 2. JSON base64 upload (Ottoman RTL)
        ota_png = _make_sample_png(tmp_path / "ota_page.png")
        ota_b64 = base64.b64encode(ota_png.read_bytes()).decode("ascii")
        s_up2, res_up2 = _http_json(
            f"{base}/api/documents/upload",
            method="POST",
            payload={
                "filename": "ota_page.png",
                "content_base64": ota_b64,
                "source_id": "src_synth_ota_print_demo_001",
                "profile_id": "ottoman_print",
                "document_id": "doc_e2e_ota",
            },
        )
        assert s_up2 == 201
        ota_page_id = res_up2["document"]["pages"][0]["page_id"]

        # 3. Preprocess preview & layout segmentation on Ottoman page
        s_prep, prep = _http_json(
            f"{base}/api/documents/doc_e2e_ota/pages/{ota_page_id}/preprocess",
            method="POST",
            payload={"recipe_name": "arabic_ottoman_conservative"},
        )
        assert s_prep == 200 and len(prep["steps"]) >= 2
        s_img, prep_png = _http_bytes(f"{base}{prep['preview_url']}")
        assert s_img == 200 and Image.open(BytesIO(prep_png)).size == (620, 220)

        s_seg, seg = _http_json(
            f"{base}/api/documents/doc_e2e_ota/pages/{ota_page_id}/segment",
            method="POST",
            payload={"layout_config_name": "arabic_ottoman_rtl_conservative"},
        )
        assert s_seg == 200 and seg["layout"]["reading_direction"] == "rtl"
        assert len(seg["layout"]["lines"]) >= 2

        # 4. Recognize Ottoman page via async job + recognize TR page synchronously
        s_job, job = _http_json(
            f"{base}/api/documents/doc_e2e_ota/pages/{ota_page_id}/recognize",
            method="POST",
            payload={"preprocessing_recipe": "no_preprocessing"},
        )
        assert s_job == 202
        done = _poll_job(base, job["job_id"])
        assert done["status"] == "succeeded"
        ota_lines = done["result"]["lines"]
        assert len(ota_lines) >= 2
        ota_line0 = ota_lines[0]
        ota_initial = ota_line0["text_raw"]

        s_tr_rec, tr_done = _http_json(
            f"{base}/api/documents/doc_e2e_tr/pages/{tr_page_id}/recognize?sync=true",
            method="POST",
            payload={"preprocessing_recipe": "no_preprocessing"},
        )
        assert s_tr_rec == 200 and tr_done["status"] == "succeeded"
        tr_line0 = tr_done["result"]["lines"][0]

        # Single-line re-recognition
        s_single, single_done = _http_json(
            f"{base}/api/documents/doc_e2e_tr/pages/{tr_page_id}/recognize?sync=true",
            method="POST",
            payload={"line_id": tr_line0["line_id"], "preprocessing_recipe": "grayscale_only"},
        )
        assert s_single == 200 and single_done["status"] == "succeeded"

        # 5. Inline diplomatic human edits preserving initial_ocr_text_raw & audit trail
        ottoman_edit = "پَدَر گوزَل دَڭِز ۀ ٭ [[INSERTION:حاشیه]]"
        s_ed_ota, ed_ota = _http_json(
            f"{base}/api/documents/doc_e2e_ota/pages/{ota_page_id}/lines/{ota_line0['line_id']}",
            method="PUT",
            payload={
                "text_raw": ottoman_edit,
                "review_status": "corrected",
                "actor_id": "ottoman_reviewer_01",
                "note": "Corrected Ottoman letters and insertion",
            },
        )
        assert s_ed_ota == 200
        assert ed_ota["line"]["initial_ocr_text_raw"] == ota_initial
        assert ed_ota["line"]["text_raw"] == ottoman_edit
        assert len(ed_ota["history"]) == 1

        # 6. Multi-script strict vs. broad search
        s_strict, r_strict = _http_json(
            f"{base}/api/search",
            method="POST",
            payload={
                "query": "پدر",
                "tier": "strict",
                "match_mode": "substring",
                "filters": {"profile_ids": ["ottoman_print"]},
            },
        )
        assert s_strict == 200 and r_strict["total_hits"] == 1
        assert '<mark class="miras-hit">' in r_strict["hits"][0]["highlighted_html"]

        # Broad tier strips harakat and folds typographic variants (ۀ -> ه, ی -> ي, ک -> ك) while preserving گ
        s_broad, r_broad = _http_json(
            f"{base}/api/search",
            method="POST",
            payload={"query": "گوزل", "tier": "broad", "match_mode": "substring"},
        )
        assert s_broad == 200 and r_broad["total_hits"] == 1

        s_broad_he, r_broad_he = _http_json(
            f"{base}/api/search",
            method="POST",
            payload={"query": "ه", "tier": "broad", "match_mode": "substring"},
        )
        assert s_broad_he == 200 and r_broad_he["total_hits"] == 1

        # 7. Export all 5 formats for Ottoman document
        _, j_bytes = _http_bytes(f"{base}/api/documents/doc_e2e_ota/export?format=json")
        bundle_dict = json.loads(j_bytes.decode("utf-8"))
        validate_document_ocr_bundle(bundle_dict)
        assert bundle_dict["pages"][0]["lines"][0]["initial_ocr_text_raw"] == ota_initial
        assert bundle_dict["pages"][0]["lines"][0]["text_raw"] == ottoman_edit

        _, t_bytes = _http_bytes(f"{base}/api/documents/doc_e2e_ota/export?format=txt&text_tier=diplomatic")
        assert ottoman_edit in t_bytes.decode("utf-8")

        _, c_bytes = _http_bytes(f"{base}/api/documents/doc_e2e_ota/export?format=csv")
        csv_path = tmp_path / "ota.csv"
        csv_path.write_bytes(c_bytes)
        csv_rows = load_csv_rows(csv_path)
        assert csv_rows[0]["text_raw"] == ottoman_edit

        _, jl_bytes = _http_bytes(f"{base}/api/documents/doc_e2e_ota/export?format=jsonl")
        jl_path = tmp_path / "ota.jsonl"
        jl_path.write_bytes(jl_bytes)
        jl_rows = load_jsonl_rows(jl_path)
        assert jl_rows[0]["text_raw"] == ottoman_edit

        _, h_bytes = _http_bytes(f"{base}/api/documents/doc_e2e_ota/export?format=html")
        h_text = h_bytes.decode("utf-8")
        assert 'dir="rtl"' in h_text and ottoman_edit in h_text
    finally:
        server.shutdown()
        server.server_close()
        service.shutdown()


def test_multipage_pdf_upload_and_privacy_redacted_export(tmp_path: Path) -> None:
    """Verify multi-page PDF ingestion, page navigation, workspace source registration, and privacy redaction."""
    tr_ckpt = _make_smoke_checkpoint(tmp_path / "tr.pt", "tr_latin_print")
    ckpt_reg = ModelCheckpointRegistry(device="cpu", auto_discover=False)
    ckpt_reg.register_checkpoint(tr_ckpt, expected_profile_id="tr_latin_print")

    service = MirasAppService(
        tmp_path / "workspace",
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
        # Register a local_research_only source inside workspace (template CSV stays untouched)
        tmpl_before = compute_file_sha256(DEFAULT_SOURCE_REGISTRY_PATH)
        s_src, src_res = _http_json(
            f"{base}/api/sources",
            method="POST",
            payload={
                "source_id": "src_local_private_tr_01",
                "profile_id": "tr_latin_print",
                "title_or_work": "Local Restricted Inspection Scan",
                "license_status": "review_required",
                "access_control_policy": "local_research_only",
                "contains_personal_or_private_data": False,
            },
        )
        assert s_src == 201 and src_res["source"]["source_id"] == "src_local_private_tr_01"
        assert compute_file_sha256(DEFAULT_SOURCE_REGISTRY_PATH) == tmpl_before

        # Build 2-page PDF (page 0 raster image only, page 1 native text + image)
        img1 = _make_sample_png(tmp_path / "p1.png")
        pdf_path = tmp_path / "two_page.pdf"
        pdf_doc = pymupdf.open()
        p0 = pdf_doc.new_page(width=400, height=200)
        p0.insert_image(pymupdf.Rect(10, 10, 390, 190), filename=str(img1))
        p1 = pdf_doc.new_page(width=400, height=200)
        p1.insert_image(pymupdf.Rect(10, 10, 390, 190), filename=str(img1))
        p1.insert_text((30, 30), "Embedded PDF text layer")
        pdf_doc.save(str(pdf_path))
        pdf_doc.close()

        pdf_bytes = pdf_path.read_bytes()
        s_up, up = _http_multipart_upload(
            f"{base}/api/documents/upload",
            filename="two_page.pdf",
            file_bytes=pdf_bytes,
            fields={
                "source_id": "src_local_private_tr_01",
                "profile_id": "tr_latin_print",
                "document_id": "doc_pdf_2p",
                "pdf_dpi": "150",
            },
        )
        assert s_up == 201
        doc = up["document"]
        assert doc["total_page_count"] == 2
        assert doc["is_non_public"] is True
        assert doc["pages"][0]["source_mode"] == "scanned_image"
        assert doc["pages"][1]["source_mode"] == "mixed"
        assert "Embedded PDF text layer" in (doc["pages"][1]["native_text_preview"] or "")

        # Fetch page 2 image & recognize page 2
        p2_id = doc["pages"][1]["page_id"]
        s_img2, img2_b = _http_bytes(f"{base}/api/documents/doc_pdf_2p/pages/{p2_id}/image.png")
        assert s_img2 == 200 and Image.open(BytesIO(img2_b)).size[0] > 0

        s_rec2, rec2 = _http_json(
            f"{base}/api/documents/doc_pdf_2p/pages/{p2_id}/recognize?sync=true",
            method="POST",
            payload={},
        )
        assert s_rec2 == 200 and rec2["status"] == "succeeded"

        # Shared export must redact text & file paths for local_research_only source
        _, exp_json = _http_bytes(f"{base}/api/documents/doc_pdf_2p/export?format=json")
        exp_obj = json.loads(exp_json.decode("utf-8"))
        validate_document_ocr_bundle(exp_obj)
        assert exp_obj["redacted_for_privacy"] is True
        assert exp_obj["pages"][0]["lines"][0]["text_raw"] == "[REDACTED_NON_PUBLIC_SOURCE]"
    finally:
        server.shutdown()
        server.server_close()
        service.shutdown()
