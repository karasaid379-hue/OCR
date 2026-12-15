"""Unit tests for Phase P12 schemas and JSON/TXT/CSV/JSONL/HTML exporters."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.datasets.profiles import ProfileRegistry
from src.datasets.source_registry import DEFAULT_SOURCE_REGISTRY_PATH, SourceRegistry
from src.export import (
    ExportSchemaValidationError,
    export_bundle_to_csv,
    export_bundle_to_html,
    export_bundle_to_json,
    export_bundle_to_jsonl,
    export_bundle_to_txt,
    export_search_results_to_csv,
    export_search_results_to_html,
    export_search_results_to_json,
    export_search_results_to_jsonl,
    load_bundle_from_json,
    load_csv_rows,
    load_jsonl_rows,
    load_search_results_from_json,
    validate_document_ocr_bundle,
)
from src.search import (
    REDACTED_PLACEHOLDER,
    DocumentBibliographicMetadata,
    SearchIndexDB,
    build_bundle_from_page_recognition,
    search_index,
)


def _sample_bundle(source_id: str = "src_synth_ar_modern_demo_001", local_mode: bool = False):
    source_reg = SourceRegistry.from_csv(DEFAULT_SOURCE_REGISTRY_PATH)
    prof_reg = ProfileRegistry.from_yaml_file()
    page = {
        "schema_version": "p06_page_recognition_v1",
        "source_path": None,
        "source_sha256": None,
        "document_id": "doc_ar_exp_01",
        "page_id": "doc_ar_exp_01_p01",
        "page_index": 0,
        "profile_id": "ar_modern_print" if source_id == "src_synth_ar_modern_demo_001" else "ar_historical_print",
        "model_version": "crnn_base_v1.0.0",
        "charset_version": "ar_modern_print_v1",
        "preprocessing_recipe": "no_preprocessing",
        "layout_config_name": "arabic_ottoman_rtl_conservative",
        "line_count": 3,
        "warnings": [],
        "lines": [
            {
                "line_id": "line_0001",
                "reading_order": 0,
                "stream": "primary",
                "region_id": "reg_01",
                "region_class": "header",
                "bbox": [120, 30, 580, 80],
                "text_raw": "بَابُ الْإِيمَانِ",
                "confidence": 0.94,
            },
            {
                "line_id": "line_0002",
                "reading_order": 1,
                "stream": "footnote",
                "region_id": "reg_02",
                "region_class": "footnote",
                "bbox": [120, 720, 580, 770],
                "text_raw": "انظر   الْكِتَابَ (١)",
                "confidence": 0.87,
            },
            {
                "line_id": "line_0003",
                "reading_order": 2,
                "stream": "marginalia",
                "region_id": "reg_03",
                "region_class": "marginalia",
                "bbox": [15, 200, 95, 340],
                "text_raw": "حاشيةٌ",
                "confidence": 0.81,
            },
        ],
    }
    return build_bundle_from_page_recognition(
        page,
        source_id=source_id,
        source_registry=source_reg,
        profile_registry=prof_reg,
        bibliographic=DocumentBibliographicMetadata(
            title="Kitab al-Iman",
            author="Al-Muallif",
            date_or_period="1920",
            archive_or_publisher="Cairo Press",
            catalog_id="AR-100",
            work_type="treatise",
        ),
        local_inspection_mode=local_mode,
    )


def test_bundle_and_search_exports_round_trip_and_schema_validation(tmp_path: Path) -> None:
    bundle = _sample_bundle()
    json_path = tmp_path / "bundle.json"
    txt_dip_path = tmp_path / "doc.diplomatic.txt"
    txt_norm_path = tmp_path / "doc.normalized.txt"
    csv_path = tmp_path / "doc.csv"
    jsonl_path = tmp_path / "doc.jsonl"
    html_path = tmp_path / "doc.html"

    export_bundle_to_json(bundle, json_path)
    loaded = load_bundle_from_json(json_path)
    assert loaded.document.title == "Kitab al-Iman"
    assert loaded.pages[0].lines[0].region_class == "header"
    assert loaded.pages[0].lines[1].text_raw == "انظر   الْكِتَابَ (١)"
    assert loaded.pages[0].lines[1].text_normalized == "انظر الْكِتَابَ (١)"

    # Malformed bundle payload fails validation.
    bad = json.loads(json_path.read_text(encoding="utf-8"))
    bad["schema_version"] = "wrong_version"
    with pytest.raises(ExportSchemaValidationError):
        validate_document_ocr_bundle(bad)

    dip_txt = export_bundle_to_txt(bundle, txt_dip_path, text_tier="diplomatic")
    norm_txt = export_bundle_to_txt(bundle, txt_norm_path, text_tier="normalized")
    assert "[STREAM: primary]" in dip_txt
    assert "[STREAM: footnote]" in dip_txt
    assert "[STREAM: marginalia]" in dip_txt
    assert "انظر   الْكِتَابَ (١)" in dip_txt
    assert "انظر الْكِتَابَ (١)" in norm_txt

    export_bundle_to_csv(bundle, csv_path)
    export_bundle_to_jsonl(bundle, jsonl_path)
    csv_rows = load_csv_rows(csv_path)
    jsonl_rows = load_jsonl_rows(jsonl_path)
    assert len(csv_rows) == 3 and len(jsonl_rows) == 3
    assert csv_rows[0]["region_class"] == "header"
    assert csv_rows[0]["initial_ocr_text_raw"] == "بَابُ الْإِيمَانِ"
    assert jsonl_rows[1]["text_raw"] == "انظر   الْكِتَابَ (١)"

    html_out = export_bundle_to_html(bundle, html_path)
    assert 'dir="rtl"' in html_out
    assert "Kitab al-Iman" in html_out
    assert "بَابُ الْإِيمَانِ" in html_out

    # Search exports round-trip as well.
    source_reg = SourceRegistry.from_csv(DEFAULT_SOURCE_REGISTRY_PATH)
    prof_reg = ProfileRegistry.from_yaml_file()
    with SearchIndexDB(tmp_path / "exp.sqlite") as db:
        db.index_document_bundle(bundle, source_registry=source_reg, profile_registry=prof_reg)
        resp = search_index(db, "الايمان", tier="broad")
        s_json = tmp_path / "search.json"
        s_csv = tmp_path / "search.csv"
        s_jsonl = tmp_path / "search.jsonl"
        s_html = tmp_path / "search.html"
        export_search_results_to_json(resp, s_json)
        export_search_results_to_csv(resp, s_csv)
        export_search_results_to_jsonl(resp, s_jsonl)
        export_search_results_to_html(resp, s_html)

        loaded_search = load_search_results_from_json(s_json)
        assert loaded_search["total_hits"] == 1
        assert len(load_csv_rows(s_csv)) == 1
        assert len(load_jsonl_rows(s_jsonl)) == 1
        assert '<mark class="miras-hit">الْإِيمَانِ</mark>' in s_html.read_text(encoding="utf-8")


def test_non_public_redaction_across_all_export_formats(tmp_path: Path) -> None:
    bundle_priv = _sample_bundle(source_id="src_ext_makhzan_candidate_001", local_mode=True)

    json_txt = export_bundle_to_json(bundle_priv, tmp_path / "priv.json", redact_non_public=True)
    txt_txt = export_bundle_to_txt(bundle_priv, tmp_path / "priv.txt", redact_non_public=True)
    csv_txt = export_bundle_to_csv(bundle_priv, tmp_path / "priv.csv", redact_non_public=True)
    jsonl_txt = export_bundle_to_jsonl(bundle_priv, tmp_path / "priv.jsonl", redact_non_public=True)
    html_txt = export_bundle_to_html(bundle_priv, tmp_path / "priv.html", redact_non_public=True)

    for exported in (json_txt, txt_txt, csv_txt, jsonl_txt, html_txt):
        assert REDACTED_PLACEHOLDER in exported
        assert "بَابُ الْإِيمَانِ" not in exported
        assert "حاشيةٌ" not in exported
