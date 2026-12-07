"""End-to-end integration test for Phase P04 annotation tool, governance, and split manifests."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import threading
import urllib.error
import urllib.request

from PIL import Image, ImageDraw
import pytest

from src.annotation import (
    AnnotationWorkspaceService,
    SourceAccessBlockedError,
    create_annotation_http_server,
    load_page_annotations,
)
from src.datasets import (
    EXPECTED_CSV_COLUMNS,
    SourceRegistry,
    SplitConfig,
    build_leakage_safe_split_manifest,
    compute_page_dhash,
    save_split_manifest,
)
from src.ingestion.service import load_page
from src.ingestion.validators import compute_file_sha256


def _make_sample_page(path: Path, blocks: tuple[tuple[int, int, int, int], ...]) -> Path:
    img = Image.new("RGB", (600, 240), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    for x0, y0, x1, y1 in blocks:
        draw.rectangle((x0, y0, x1, y1), fill=(15, 15, 15))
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


def test_end_to_end_annotation_server_review_and_leakage_safe_splits(tmp_path: Path) -> None:
    # 1. Build a local source registry with approved, review_required, restricted, and quran sources
    header = ",".join(EXPECTED_CSV_COLUMNS)
    rows = [
        header,
        "src_tr_ok,tr_latin_print,synth,TR Sample,MIRAS,Local,2026,tr,Latn,printed,sans,true,p1,local://tr,2026-12-07,approved,CC0-1.0,annotation;general_training,false,public_open,None,lead_rev,2026-12-07,Approved",
        "src_tr_unrev,tr_latin_print,ext,Unreviewed TR,Unknown,Archive,2026,tr,Latn,printed,sans,false,p2,https://example.org,2026-12-07,review_required,unverified,local_inspection,false,local_research_only,Cite,,,Must remain excluded",
        "src_tr_rest,tr_latin_print,priv,Restricted TR,Unknown,Private,2026,tr,Latn,printed,sans,false,p3,archive://priv,2026-12-07,restricted,private,none,true,private_access_controlled,None,lead_rev,2026-12-07,Blocked",
        "src_q_blk,quran_mushaf_future,spec,Mushaf,N/A,Spec,2026,ar,Arab,printed,uthmani,false,p4,local://q,2026-12-07,review_required,specialist_policy_pending,local_inspection,false,local_research_only,None,,,Locked",
    ]
    reg_csv = tmp_path / "registry.csv"
    reg_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    # 2. Generate 3 distinct approved documents + 1 review_required page + 1 restricted page
    scans_dir = tmp_path / "immutable_scans"
    scans_dir.mkdir()
    p_doc1 = _make_sample_page(
        scans_dir / "doc1.png",
        ((40, 30, 540, 56), (40, 90, 320, 116), (40, 150, 480, 176)),
    )
    p_doc2 = _make_sample_page(
        scans_dir / "doc2.png",
        ((260, 40, 560, 75), (80, 120, 290, 155), (260, 180, 520, 210)),
    )
    p_doc3 = _make_sample_page(
        scans_dir / "doc3.png",
        ((50, 50, 240, 90), (310, 50, 550, 90), (140, 145, 450, 195)),
    )
    p_unrev = _make_sample_page(scans_dir / "unrev.png", ((40, 40, 540, 70), (40, 110, 540, 140)))
    p_rest = _make_sample_page(scans_dir / "rest.png", ((40, 40, 540, 70), (40, 110, 540, 140)))

    sha_doc1_before = compute_file_sha256(p_doc1)

    ws = AnnotationWorkspaceService(tmp_path / "workspace", registry_path=reg_csv)

    # Restricted source cannot be registered for annotation
    with pytest.raises(SourceAccessBlockedError):
        ws.register_page(
            source_id="src_tr_rest",
            document_id="doc_rest",
            page_id="page_rest",
            image_path=p_rest,
        )

    ws.register_page(source_id="src_tr_ok", document_id="doc_1", page_id="page_1", image_path=p_doc1, seed_from_p03=True)
    ws.register_page(source_id="src_tr_ok", document_id="doc_2", page_id="page_2", image_path=p_doc2)
    ws.register_page(source_id="src_tr_ok", document_id="doc_3", page_id="page_3", image_path=p_doc3)
    ws.register_page(source_id="src_tr_unrev", document_id="doc_unrev", page_id="page_unrev", image_path=p_unrev)

    # 3. Exercise local HTTP server endpoints
    server = create_annotation_http_server(ws, host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        code, bundle = _http_json(f"{base}/api/pages/page_1")
        assert code == 200
        assert len(bundle["seed_boxes"]) >= 1

        # Draw & save 2 Turkish lines (with İ/ı and special token), adjust box, delete extra line
        c1, _ = _http_json(
            f"{base}/api/pages/page_1/lines",
            method="POST",
            payload={
                "line_id": "line_0001",
                "order_index": 0,
                "bbox": {"x_min": 35, "y_min": 25, "x_max": 545, "y_max": 60},
                "text_raw": "İSTANBUL ve IĞDIR âlim [[UNCERTAIN:risale]]",
                "annotator_id": "ann_tr",
            },
        )
        assert c1 == 200

        # Adjust bounding box on line_0001
        c_adj, b_adj = _http_json(
            f"{base}/api/pages/page_1/lines",
            method="POST",
            payload={
                "line_id": "line_0001",
                "order_index": 0,
                "bbox": {"x_min": 36, "y_min": 26, "x_max": 544, "y_max": 59},
                "text_raw": "İSTANBUL ve IĞDIR âlim [[UNCERTAIN:risale]]",
                "annotator_id": "ann_tr",
            },
        )
        assert c_adj == 200
        assert b_adj["document"]["lines"][0]["audit_trail"][-1]["action"] == "box_adjusted"

        # Verify crop endpoint matches adjusted box size
        crop_code, crop_png = _http_bytes(
            f"{base}/api/pages/page_1/crop.png?x_min=36&y_min=26&x_max=544&y_max=59"
        )
        assert crop_code == 200 and Image.open(BytesIO(crop_png)).size == (508, 33)

        # Add a temporary line and delete it
        _http_json(
            f"{base}/api/pages/page_1/lines",
            method="POST",
            payload={
                "line_id": "line_temp",
                "order_index": 1,
                "bbox": {"x_min": 35, "y_min": 85, "x_max": 545, "y_max": 120},
                "text_raw": "Silinecek satır",
                "annotator_id": "ann_tr",
            },
        )
        del_code, del_bundle = _http_json(
            f"{base}/api/pages/page_1/lines/line_temp?actor_id=ann_tr",
            method="DELETE",
        )
        assert del_code == 200 and len(del_bundle["document"]["lines"]) == 1

        # Second reviewer corrects line_0001
        rev_code, rev_bundle = _http_json(
            f"{base}/api/pages/page_1/lines/line_0001/review",
            method="POST",
            payload={
                "reviewer_id": "rev_tr",
                "action": "correct",
                "comment": "Confirmed risale",
                "corrected_text_raw": "İSTANBUL ve IĞDIR âlim risale",
            },
        )
        assert rev_code == 200
        assert rev_bundle["document"]["lines"][0]["review_status"] == "corrected"
        assert len(rev_bundle["document"]["lines"][0]["audit_trail"]) == 3

        # Annotate and accept doc_2, doc_3, and review_required page_unrev
        for pid, txt in (
            ("page_2", "İkinci belge satırı"),
            ("page_3", "Üçüncü belge satırı"),
            ("page_unrev", "İzinsiz kaynak satırı"),
        ):
            _http_json(
                f"{base}/api/pages/{pid}/lines",
                method="POST",
                payload={
                    "line_id": "line_0001",
                    "order_index": 0,
                    "bbox": {"x_min": 35, "y_min": 35, "x_max": 545, "y_max": 85},
                    "text_raw": txt,
                    "annotator_id": "ann_tr",
                },
            )
            _http_json(
                f"{base}/api/pages/{pid}/lines/line_0001/review",
                method="POST",
                payload={"reviewer_id": "rev_tr", "action": "accept"},
            )

        # Reload page_1 from disk via API verifying SHA-256 and exact Unicode preservation
        rel_code, rel_bundle = _http_json(f"{base}/api/pages/page_1/reload", method="POST", payload={})
        assert rel_code == 200
        assert rel_bundle["document"]["lines"][0]["text_raw"] == "İSTANBUL ve IĞDIR âlim risale"
    finally:
        server.shutdown()
        server.server_close()

    assert compute_file_sha256(p_doc1) == sha_doc1_before

    # 4. Build deterministic split manifest and verify review_required page is excluded
    ann_docs = [
        load_page_annotations(p)
        for p in sorted((tmp_path / "workspace" / "annotations").glob("*.annotations.json"))
    ]
    dhashes = {
        "page_1": compute_page_dhash(load_page(p_doc1).image),
        "page_2": compute_page_dhash(load_page(p_doc2).image),
        "page_3": compute_page_dhash(load_page(p_doc3).image),
        "page_unrev": compute_page_dhash(load_page(p_unrev).image),
    }
    registry = SourceRegistry.from_csv(reg_csv)
    manifest = build_leakage_safe_split_manifest(
        ann_docs,
        registry,
        SplitConfig(profile_id="tr_latin_print", random_seed=42, require_second_review=True),
        page_dhashes=dhashes,
    )
    out_manifest = save_split_manifest(manifest, tmp_path / "splits" / "tr_latin_v0.1.0.json")
    assert out_manifest.exists()

    all_entries = [
        entry
        for split_name in ("train", "val", "test")
        for entry in manifest["splits"][split_name]
    ]
    assert len(all_entries) == 3
    assert all(e["source_id"] == "src_tr_ok" for e in all_entries)
    assert manifest["summary"]["total_excluded_records"] == 1
    assert manifest["excluded_records"][0]["page_id"] == "page_unrev"
