"""End-to-end Phase P12 integration test covering all 6 profiles, search, correction, and exports."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from PIL import Image

from src.datasets.profiles import ProfileRegistry
from src.datasets.source_registry import DEFAULT_SOURCE_REGISTRY_PATH, SourceRegistry
from src.export import (
    export_bundle_to_csv,
    export_bundle_to_html,
    export_bundle_to_json,
    export_bundle_to_jsonl,
    export_bundle_to_txt,
    export_search_results_to_json,
    load_bundle_from_json,
    load_csv_rows,
    load_jsonl_rows,
    load_search_results_from_json,
)
from src.search import (
    REDACTED_PLACEHOLDER,
    DocumentBibliographicMetadata,
    SearchFilters,
    SearchIndexDB,
    build_bundle_from_page_recognition,
    make_line_uid,
    search_index,
)


def test_end_to_end_six_profiles_search_correction_and_multiformat_exports(tmp_path: Path) -> None:
    source_reg = SourceRegistry.from_csv(DEFAULT_SOURCE_REGISTRY_PATH)
    prof_reg = ProfileRegistry.from_yaml_file()

    # Create immutable synthetic page scan file to verify hash immutability.
    tr_img = tmp_path / "tr_page_01.png"
    Image.new("RGB", (600, 300), color=(252, 252, 252)).save(tr_img, format="PNG")
    tr_img_sha = sha256(tr_img.read_bytes()).hexdigest()

    profile_fixtures = [
        (
            "src_synth_tr_demo_001",
            "tr_latin_print",
            "doc_e2e_tr",
            str(tr_img),
            tr_img_sha,
            [
                {"line_id": "l1", "reading_order": 0, "stream": "primary", "region_class": "text_block", "bbox": [20, 20, 480, 65], "text_raw": "İlim ve Işık ile Hâlâ", "confidence": 0.95},
                {"line_id": "l2", "reading_order": 1, "stream": "footnote", "region_class": "footnote", "bbox": [20, 230, 480, 270], "text_raw": "Dipnot: Risale sayfası", "confidence": 0.88},
            ],
            False,
        ),
        (
            "src_synth_ar_modern_demo_001",
            "ar_modern_print",
            "doc_e2e_ar_mod",
            None,
            None,
            [
                {"line_id": "l1", "reading_order": 0, "stream": "primary", "region_class": "text_block", "bbox": [50, 30, 560, 85], "text_raw": "مَدْرَسَةُ الْإِسْلَامِ عَلَى الْحَقِّ", "confidence": 0.92},
            ],
            False,
        ),
        (
            "src_synth_ar_hist_demo_001",
            "ar_historical_print",
            "doc_e2e_ar_hist",
            None,
            None,
            [
                {"line_id": "l1", "reading_order": 0, "stream": "primary", "region_class": "text_block", "bbox": [60, 40, 550, 95], "text_raw": "ڢَصْلٌ ڧَالَ ٯَوْلٌ ٮاب", "confidence": 0.86},
                {"line_id": "l2", "reading_order": 1, "stream": "marginalia", "region_class": "marginalia", "bbox": [10, 120, 55, 220], "text_raw": "حاشية: ڢائده", "confidence": 0.72},
            ],
            False,
        ),
        (
            "src_synth_ota_print_demo_001",
            "ottoman_print",
            "doc_e2e_ota_print",
            None,
            None,
            [
                {"line_id": "l1", "reading_order": 0, "stream": "primary", "region_class": "text_block", "bbox": [70, 35, 580, 90], "text_raw": "مکتبِ سلطانی و خزینَۀ دهڭز", "confidence": 0.90},
            ],
            False,
        ),
        (
            "src_synth_ota_htr_demo_001",
            "ottoman_handwritten",
            "doc_e2e_ota_htr",
            None,
            None,
            [
                {"line_id": "l1", "reading_order": 0, "stream": "primary", "region_class": "text_block", "bbox": [75, 45, 570, 105], "text_raw": "مطبَعَهٔ عامرَه", "confidence": 0.81},
            ],
            False,
        ),
        (
            "src_synth_ar_htr_demo_001",
            "ar_handwritten",
            "doc_e2e_ar_htr",
            None,
            None,
            [
                {"line_id": "l1", "reading_order": 0, "stream": "primary", "region_class": "text_block", "bbox": [80, 50, 560, 110], "text_raw": "كِتَابُ الْحِكْمَةِ ڢي", "confidence": 0.79},
            ],
            False,
        ),
        # Non-public_open local_research_only source indexed explicitly in local_inspection_mode.
        (
            "src_ext_makhzan_candidate_001",
            "ar_historical_print",
            "doc_e2e_local_only",
            None,
            None,
            [
                {"line_id": "l1", "reading_order": 0, "stream": "primary", "region_class": "text_block", "bbox": [65, 45, 540, 100], "text_raw": "نسخةٌ مخطوطةٌ نادرةٌ", "confidence": 0.84},
            ],
            True,
        ),
    ]

    db_path = tmp_path / "miras_p12_e2e.sqlite"
    with SearchIndexDB(db_path) as db:
        for src_id, prof_id, doc_id, img_p, img_sha, lines, local_mode in profile_fixtures:
            page_payload = {
                "schema_version": "p06_page_recognition_v1",
                "source_path": img_p,
                "source_sha256": img_sha,
                "document_id": doc_id,
                "page_id": f"{doc_id}_p01",
                "page_index": 0,
                "profile_id": prof_id,
                "model_version": "crnn_base_v1.0.0",
                "charset_version": f"{prof_id}_v1",
                "preprocessing_recipe": "no_preprocessing",
                "layout_config_name": "e2e_layout",
                "line_count": len(lines),
                "warnings": [],
                "lines": lines,
            }
            bundle = build_bundle_from_page_recognition(
                page_payload,
                source_id=src_id,
                source_registry=source_reg,
                profile_registry=prof_reg,
                bibliographic=DocumentBibliographicMetadata(
                    title=f"Title for {doc_id}",
                    work_type="book" if prof_id != "ottoman_handwritten" else "mektup",
                ),
                local_inspection_mode=local_mode,
            )
            db.index_document_bundle(
                bundle,
                source_registry=source_reg,
                profile_registry=prof_reg,
                local_inspection_mode=local_mode,
            )

        summary = db.get_summary()
        assert summary["document_count"] == 7
        assert set(summary["lines_by_profile"]) == {
            "tr_latin_print",
            "ar_modern_print",
            "ar_historical_print",
            "ottoman_print",
            "ottoman_handwritten",
            "ar_handwritten",
        }

        # 1. Turkish İ/ı strict & circumflex broad
        assert search_index(db, "ilim", tier="strict").total_hits == 1
        assert search_index(db, "ILIM", tier="strict").total_hits == 0
        assert search_index(db, "hala", tier="broad").total_hits == 1

        # 2. Modern Arabic Alef broad & ة != ه / ى != ي safety
        ar_hits = search_index(db, "الاسلام", tier="broad")
        assert ar_hits.total_hits == 1
        assert ar_hits.hits[0].bbox == {"x_min": 50, "y_min": 30, "x_max": 560, "y_max": 85, "coordinate_frame": "original_page"}
        assert search_index(db, "مدرسه", tier="broad").total_hits == 0

        # 3. Historical Arabic Maghrebi broad & ٮ non-guessing
        assert search_index(db, "فصل", tier="broad", filters=SearchFilters(profile_ids=("ar_historical_print",))).total_hits == 1
        assert search_index(db, "باب", tier="broad").total_hits == 0

        # 4. Ottoman print + HTR cross-variant broad + ڭ
        assert search_index(db, "مكتب", tier="broad").total_hits == 1
        assert search_index(db, "مطبعه", tier="broad").total_hits == 1
        assert search_index(db, "دهڭز", tier="strict").total_hits == 1

        # 5. Arabic HTR retrieval
        ar_htr_hits = search_index(
            db, "الحكمة", tier="strict", filters=SearchFilters(profile_ids=("ar_handwritten",))
        )
        assert ar_htr_hits.total_hits == 1 and ar_htr_hits.hits[0].text_raw == "كِتَابُ الْحِكْمَةِ ڢي"

        # 6. Non-public redaction in shared search export
        priv_hits = search_index(db, "نادرة", tier="broad", redact_non_public=True)
        assert priv_hits.total_hits == 1
        assert priv_hits.redacted_hit_count == 1
        assert priv_hits.hits[0].text_raw == REDACTED_PLACEHOLDER
        s_json_path = tmp_path / "priv_search.json"
        export_search_results_to_json(priv_hits, s_json_path, redact_non_public=True)
        assert load_search_results_from_json(s_json_path)["hits"][0]["text_raw"] == REDACTED_PLACEHOLDER

        # 7. User correction preserves initial_ocr_text_raw and source image SHA-256
        tr_uid = make_line_uid("doc_e2e_tr", "doc_e2e_tr_p01", "l1")
        db.update_line_transcription(tr_uid, "İlim ve Işık ile Hâlâ!", actor_id="editor_01")

        # 8. Export JSON / TXT / CSV / JSONL / HTML for Turkish & Ottoman bundles
        tr_bundle = db.export_document_bundle("doc_e2e_tr")
        ota_bundle = db.export_document_bundle("doc_e2e_ota_print")

        tr_json = tmp_path / "tr.bundle.json"
        export_bundle_to_json(tr_bundle, tr_json)
        reloaded_tr = load_bundle_from_json(tr_json)
        assert reloaded_tr.pages[0].lines[0].initial_ocr_text_raw == "İlim ve Işık ile Hâlâ"
        assert reloaded_tr.pages[0].lines[0].text_raw == "İlim ve Işık ile Hâlâ!"

        ota_dip_txt = export_bundle_to_txt(ota_bundle, tmp_path / "ota.dip.txt", text_tier="diplomatic")
        ota_norm_txt = export_bundle_to_txt(ota_bundle, tmp_path / "ota.norm.txt", text_tier="normalized")
        assert "مکتبِ سلطانی و خزینَۀ دهڭز" in ota_dip_txt
        assert "مکتبِ سلطانی و خزینَۀ دهڭز" in ota_norm_txt

        export_bundle_to_csv(tr_bundle, tmp_path / "tr.csv")
        export_bundle_to_jsonl(tr_bundle, tmp_path / "tr.jsonl")
        assert len(load_csv_rows(tmp_path / "tr.csv")) == 2
        assert len(load_jsonl_rows(tmp_path / "tr.jsonl")) == 2

        ota_html = export_bundle_to_html(ota_bundle, tmp_path / "ota.html")
        assert 'dir="rtl"' in ota_html and "مکتبِ سلطانی و خزینَۀ دهڭز" in ota_html

    assert sha256(tr_img.read_bytes()).hexdigest() == tr_img_sha
