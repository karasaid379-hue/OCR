"""Unit tests for Phase P12 SQLite FTS5 index, filtering, governance, and line correction."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from PIL import Image
import pytest

from src.datasets.profiles import ProfileRegistry
from src.datasets.source_registry import DEFAULT_SOURCE_REGISTRY_PATH, SourceRegistry
from src.search import (
    REDACTED_PLACEHOLDER,
    DocumentBibliographicMetadata,
    SearchFilters,
    SearchGovernanceError,
    SearchIndexDB,
    build_bundle_from_page_recognition,
    make_line_uid,
    search_index,
)


def _page_payload(
    *,
    doc_id: str,
    page_id: str,
    profile_id: str,
    lines: list[dict],
    source_path: str | None = None,
    source_sha256: str | None = None,
) -> dict:
    return {
        "schema_version": "p06_page_recognition_v1",
        "source_path": source_path,
        "source_sha256": source_sha256,
        "document_id": doc_id,
        "page_id": page_id,
        "page_index": 0,
        "profile_id": profile_id,
        "model_version": "crnn_base_v1.0.0",
        "charset_version": f"{profile_id}_v1",
        "preprocessing_recipe": "no_preprocessing",
        "layout_config_name": "test_layout",
        "line_count": len(lines),
        "warnings": [],
        "lines": lines,
    }


def test_sqlite_fts5_filtering_streams_confidence_and_short_queries(tmp_path: Path) -> None:
    source_reg = SourceRegistry.from_csv(DEFAULT_SOURCE_REGISTRY_PATH)
    prof_reg = ProfileRegistry.from_yaml_file()
    db_path = tmp_path / "index.sqlite"

    ota_payload = _page_payload(
        doc_id="doc_ota_01",
        page_id="doc_ota_01_p01",
        profile_id="ottoman_print",
        lines=[
            {
                "line_id": "l1",
                "reading_order": 0,
                "stream": "primary",
                "region_id": "reg_main",
                "region_class": "text_block",
                "bbox": [100, 40, 620, 95],
                "text_raw": "وَالْكِتَابُ في دهڭز مکتب",
                "confidence": 0.93,
            },
            {
                "line_id": "l2",
                "reading_order": 1,
                "stream": "marginalia",
                "region_id": "reg_marg",
                "region_class": "marginalia",
                "bbox": [10, 110, 85, 210],
                "text_raw": "حاشية: کتاب قدیم",
                "confidence": 0.62,
            },
        ],
    )
    bib = DocumentBibliographicMetadata(
        title="Osmanlı Matbu Risale",
        author="Müellif Örnek",
        date_or_period="1329 / 1911",
        archive_or_publisher="Matbaa-i Amire",
        catalog_id="CAT-OTA-001",
        work_type="risale",
        volume_or_issue="Cilt 1",
        edition="Birinci Baskı",
    )
    bundle = build_bundle_from_page_recognition(
        ota_payload,
        source_id="src_synth_ota_print_demo_001",
        source_registry=source_reg,
        profile_registry=prof_reg,
        bibliographic=bib,
    )

    with SearchIndexDB(db_path) as db:
        db.index_document_bundle(bundle, source_registry=source_reg, profile_registry=prof_reg)

        # Cliticized Arabic/Ottoman substring inside وَالْكِتَابُ + broad ک->ك folding.
        res_all = search_index(db, "كتاب", tier="broad", match_mode="substring")
        assert res_all.total_hits == 2
        assert res_all.hits[0].title == "Osmanlı Matbu Risale"
        assert res_all.hits[0].catalog_id == "CAT-OTA-001"
        assert res_all.hits[0].region_class == "text_block"
        assert res_all.hits[1].region_class == "marginalia"

        # Exclude marginalia stream.
        res_no_marg = search_index(
            db, "كتاب", tier="broad", filters=SearchFilters(exclude_streams=("marginalia",))
        )
        assert res_no_marg.total_hits == 1
        assert res_no_marg.hits[0].stream == "primary"

        # Isolate marginalia stream.
        res_only_marg = search_index(
            db, "كتاب", tier="broad", filters=SearchFilters(include_streams=("marginalia",))
        )
        assert res_only_marg.total_hits == 1
        assert res_only_marg.hits[0].line_id == "l2"

        # Confidence filter excludes l2 (0.62 < 0.80).
        res_conf = search_index(
            db, "كتاب", tier="broad", filters=SearchFilters(min_confidence=0.80)
        )
        assert res_conf.total_hits == 1

        # 1-char rare Ottoman glyph query ('ڭ') works via exact short-query path.
        res_char = search_index(db, "ڭ", tier="strict")
        assert res_char.total_hits == 1
        assert res_char.hits[0].match_spans_raw[0].matched_text == "ڭ"

        # Token & phrase mode checks.
        assert search_index(db, "قدیم", tier="broad", match_mode="token").total_hits == 1
        assert search_index(db, "کتاب قدیم", tier="strict", match_mode="phrase").total_hits == 1
        assert search_index(db, "قدیم کتاب", tier="strict", match_mode="phrase").total_hits == 0


def test_governance_gates_and_privacy_redaction(tmp_path: Path) -> None:
    source_reg = SourceRegistry.from_csv(DEFAULT_SOURCE_REGISTRY_PATH)
    prof_reg = ProfileRegistry.from_yaml_file()

    ar_hist_payload = _page_payload(
        doc_id="doc_makhzan_rev_01",
        page_id="p01",
        profile_id="ar_historical_print",
        lines=[{"line_id": "l1", "reading_order": 0, "text_raw": "فَصْلٌ فِي التَّارِيخِ", "confidence": 0.9}],
    )
    # review_required source blocked in default mode.
    with pytest.raises(SearchGovernanceError):
        build_bundle_from_page_recognition(
            ar_hist_payload,
            source_id="src_ext_makhzan_candidate_001",
            source_registry=source_reg,
            profile_registry=prof_reg,
            local_inspection_mode=False,
        )

    # Restricted source with permitted_uses='none' is ALWAYS blocked even in local_inspection_mode.
    ota_priv_payload = _page_payload(
        doc_id="doc_priv_01",
        page_id="p01",
        profile_id="ottoman_handwritten",
        lines=[{"line_id": "l1", "reading_order": 0, "text_raw": "مكتوب خاص", "confidence": 0.85}],
    )
    with pytest.raises(SearchGovernanceError):
        build_bundle_from_page_recognition(
            ota_priv_payload,
            source_id="src_private_manuscript_example_001",
            source_registry=source_reg,
            profile_registry=prof_reg,
            local_inspection_mode=True,
        )

    # Specialist locked profile quran_mushaf_future is always refused.
    quran_payload = _page_payload(
        doc_id="doc_quran_01",
        page_id="p01",
        profile_id="quran_mushaf_future",
        lines=[{"line_id": "l1", "reading_order": 0, "text_raw": "بسم الله"}],
    )
    with pytest.raises(SearchGovernanceError):
        build_bundle_from_page_recognition(
            quran_payload,
            source_id="src_quran_mushaf_future_001",
            source_registry=source_reg,
            profile_registry=prof_reg,
            local_inspection_mode=True,
        )

    # local_inspection_mode=True allows review_required local_research_only source,
    # and search_index automatically redacts outputs when redact_non_public=True.
    bundle_local = build_bundle_from_page_recognition(
        ar_hist_payload,
        source_id="src_ext_makhzan_candidate_001",
        source_registry=source_reg,
        profile_registry=prof_reg,
        local_inspection_mode=True,
    )
    with SearchIndexDB(tmp_path / "gov.sqlite") as db:
        db.index_document_bundle(
            bundle_local,
            source_registry=source_reg,
            profile_registry=prof_reg,
            local_inspection_mode=True,
        )
        redacted_resp = search_index(db, "التاريخ", tier="broad", redact_non_public=True)
        assert redacted_resp.total_hits == 1
        assert redacted_resp.redacted_hit_count == 1
        assert redacted_resp.hits[0].text_raw == REDACTED_PLACEHOLDER
        assert redacted_resp.hits[0].highlighted_text_raw == REDACTED_PLACEHOLDER

        unredacted_resp = search_index(db, "التاريخ", tier="broad", redact_non_public=False)
        assert unredacted_resp.redacted_hit_count == 0
        assert unredacted_resp.hits[0].text_raw == "فَصْلٌ فِي التَّارِيخِ"


def test_update_and_delete_preserve_initial_ocr_and_source_image(tmp_path: Path) -> None:
    source_reg = SourceRegistry.from_csv(DEFAULT_SOURCE_REGISTRY_PATH)
    prof_reg = ProfileRegistry.from_yaml_file()

    scan_path = tmp_path / "source_scan.png"
    Image.new("RGB", (320, 120), color=(250, 250, 250)).save(scan_path, format="PNG")
    before_sha = sha256(scan_path.read_bytes()).hexdigest()

    payload = _page_payload(
        doc_id="doc_tr_corr",
        page_id="doc_tr_corr_p01",
        profile_id="tr_latin_print",
        source_path=str(scan_path),
        source_sha256=before_sha,
        lines=[
            {
                "line_id": "line_0001",
                "reading_order": 0,
                "bbox": [10, 10, 200, 50],
                "text_raw": "İlim ve Hıkmet",  # intentional OCR typo
                "confidence": 0.77,
            }
        ],
    )
    bundle = build_bundle_from_page_recognition(
        payload, source_id="src_synth_tr_demo_001", source_registry=source_reg, profile_registry=prof_reg
    )

    with SearchIndexDB(tmp_path / "corr.sqlite") as db:
        db.index_document_bundle(bundle, source_registry=source_reg, profile_registry=prof_reg)
        l_uid = make_line_uid("doc_tr_corr", "doc_tr_corr_p01", "line_0001")

        # User corrects typo -> initial_ocr_text_raw remains "İlim ve Hıkmet".
        upd = db.update_line_transcription(
            l_uid,
            "İlim ve Hikmet",
            review_status="corrected",
            actor_id="human_reviewer_01",
            note="Fixed dotless ı to i",
        )
        assert upd["initial_ocr_text_raw"] == "İlim ve Hıkmet"
        assert upd["new_text_raw"] == "İlim ve Hikmet"
        assert upd["review_status"] == "corrected"

        # Old typo no longer matches in FTS5; corrected word does match.
        assert search_index(db, "hıkmet", tier="strict").total_hits == 0
        hits = search_index(db, "hikmet", tier="strict").hits
        assert len(hits) == 1
        assert hits[0].initial_ocr_text_raw == "İlim ve Hıkmet"
        assert hits[0].text_raw == "İlim ve Hikmet"
        assert hits[0].review_status == "corrected"

        # Second edit still keeps original machine output intact.
        db.update_line_transcription(
            l_uid, "İlim ve Hikmet.", review_status="accepted", actor_id="lead_reviewer"
        )
        hist = db.get_line_correction_history(l_uid)
        assert len(hist) == 2
        exported = db.export_document_bundle("doc_tr_corr")
        assert exported.pages[0].lines[0].initial_ocr_text_raw == "İlim ve Hıkmet"
        assert exported.pages[0].lines[0].text_raw == "İlim ve Hikmet."

        # Deleting line & document removes index entries without modifying source image.
        assert db.delete_line(l_uid) is True
        assert search_index(db, "hikmet", tier="strict").total_hits == 0
        assert db.delete_document("doc_tr_corr") is True
        assert db.list_document_ids() == []

    after_sha = sha256(scan_path.read_bytes()).hexdigest()
    assert after_sha == before_sha
