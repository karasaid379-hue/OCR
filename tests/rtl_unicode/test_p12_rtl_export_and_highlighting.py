"""RTL/Unicode logical-order, Bidi, and HarfBuzz-safe HTML highlight tests for Phase P12."""

from __future__ import annotations

import re

from src.datasets.profiles import ProfileRegistry
from src.datasets.source_registry import DEFAULT_SOURCE_REGISTRY_PATH, SourceRegistry
from src.export import (
    export_bundle_to_html,
    export_bundle_to_json,
    export_bundle_to_txt,
    export_search_results_to_html,
    render_highlighted_html,
)
from src.search import (
    SearchIndexDB,
    build_bundle_from_page_recognition,
    find_tier_matches_with_raw_spans,
    search_index,
)


def test_rtl_logical_order_bidi_mixed_text_and_harfbuzz_safe_mark_css() -> None:
    source_reg = SourceRegistry.from_csv(DEFAULT_SOURCE_REGISTRY_PATH)
    prof_reg = ProfileRegistry.from_yaml_file()

    # Mixed RTL Arabic/Ottoman + Western numerals + Latin code + brackets.
    mixed_ota = "مکتبِ سلطانی (1911 / ١٣٢٩) [Ref: ABC-12] و خزینَۀ خاصّہ"
    mixed_ar = "كِتَابُ الْعِلْمِ (ص ٢٥ / p.25)"

    ota_page = {
        "schema_version": "p06_page_recognition_v1",
        "source_path": None,
        "source_sha256": None,
        "document_id": "doc_rtl_bidi_01",
        "page_id": "p01",
        "page_index": 0,
        "profile_id": "ottoman_print",
        "model_version": "crnn_base_v1.0.0",
        "charset_version": "ottoman_arabic_print_v1.1.0",
        "preprocessing_recipe": "no_preprocessing",
        "layout_config_name": "arabic_ottoman_rtl_conservative",
        "line_count": 1,
        "warnings": [],
        "lines": [{"line_id": "l1", "reading_order": 0, "text_raw": mixed_ota, "confidence": 0.9}],
    }
    tr_page = {
        "schema_version": "p06_page_recognition_v1",
        "source_path": None,
        "source_sha256": None,
        "document_id": "doc_ltr_01",
        "page_id": "p01",
        "page_index": 0,
        "profile_id": "tr_latin_print",
        "model_version": "crnn_base_v1.0.0",
        "charset_version": "tr_latin_v1",
        "preprocessing_recipe": "no_preprocessing",
        "layout_config_name": "tr_latin_ltr_default",
        "line_count": 1,
        "warnings": [],
        "lines": [{"line_id": "l1", "reading_order": 0, "text_raw": "İlim ve Işık", "confidence": 0.95}],
    }

    b_ota = build_bundle_from_page_recognition(
        ota_page, source_id="src_synth_ota_print_demo_001", source_registry=source_reg, profile_registry=prof_reg
    )
    b_tr = build_bundle_from_page_recognition(
        tr_page, source_id="src_synth_tr_demo_001", source_registry=source_reg, profile_registry=prof_reg
    )

    # Logical UTF-8 order is preserved verbatim (never reversed) in TXT, JSON, and HTML.
    txt_ota = export_bundle_to_txt(b_ota, text_tier="diplomatic")
    assert mixed_ota in txt_ota
    assert mixed_ota[::-1] not in txt_ota

    json_ota = export_bundle_to_json(b_ota)
    assert mixed_ota in json_ota

    html_ota = export_bundle_to_html(b_ota)
    assert 'dir="rtl"' in html_ota
    assert mixed_ota in html_ota

    html_tr = export_bundle_to_html(b_tr)
    assert 'dir="ltr"' in html_tr

    # HarfBuzz safety: combining marks stay inside <mark> (never split off a base letter).
    _, raw_spans = find_tier_matches_with_raw_spans(mixed_ar, "ar_modern_print", "الكتاب", "broad")
    assert raw_spans == ()
    _, spans_ilm = find_tier_matches_with_raw_spans(mixed_ar, "ar_modern_print", "العلم", "strict")
    assert len(spans_ilm) == 1
    assert spans_ilm[0].matched_text == "الْعِلْمِ"
    marked = render_highlighted_html(mixed_ar, spans_ilm)
    assert '<mark class="miras-hit">الْعِلْمِ</mark>' in marked

    # Search HTML <mark.miras-hit> CSS MUST use only background-color (zero horizontal padding/margin/border).
    with SearchIndexDB(":memory:") as db:
        db.index_document_bundle(b_ota, source_registry=source_reg, profile_registry=prof_reg)
        resp = search_index(db, "خزينه", tier="broad")
        search_html = export_search_results_to_html(resp)
        assert '<mark class="miras-hit">خزینَۀ</mark>' in search_html

        mark_css_match = re.search(r"mark\.miras-hit\s*\{([^}]*)\}", search_html)
        assert mark_css_match is not None
        rule_body = mark_css_match.group(1)
        assert "background-color" in rule_body
        assert "padding: 0;" in rule_body
        assert "margin: 0;" in rule_body
        assert "border: 0;" in rule_body
        assert "inline-block" not in rule_body
        assert "border-radius" not in rule_body
