"""Unit tests for Phase P11 style-stratified writer-disjoint splits and diacritic-safe crops."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.datasets.ar_htr_synthetic_corpus import (
    prepare_ar_htr_synthetic_experiment,
    verify_crop_retains_vertical_margins,
)
from src.datasets.arabic_htr_audit import load_and_validate_arabic_htr_document_metadata
from src.datasets.exceptions import InsufficientSplitClustersError
from src.datasets.htr_writer_split import build_writer_aware_htr_splits
from src.datasets.source_registry import EXPECTED_CSV_COLUMNS, SourceRegistry
from src.datasets.validation import validate_split_manifest_for_training
from src.model import DEFAULT_MODELS_DIR, CharacterSet, CRNNModelConfig
from scripts.build_writer_aware_htr_splits import _make_htr_page


def test_p11_multi_style_writer_disjoint_split_and_diacritic_crop_margins(tmp_path: Path) -> None:
    exp_dir = tmp_path / "ar_htr_exp"
    art = prepare_ar_htr_synthetic_experiment(
        exp_dir,
        num_writers=7,
        docs_per_writer=1,
        pages_per_document=1,
        lines_per_page=5,
        seed=42,
    )
    assert art.clipped_crop_count == 0
    assert art.writer_count == 7

    audit = __import__("json").loads(art.writer_split_audit_path.read_text(encoding="utf-8"))
    assert audit["profile_id"] == "ar_handwritten"
    assert audit["is_writer_disjoint"] is True
    assert audit["overlapping_writers_across_splits"] == []

    # Primary Naskh cohort covers train, val, and test; Ruqah/Maghrebi are experimental; Thuluth/Kufic unsupported.
    assert audit["styles_by_split"]["train"]["ar_naskh"] > 0
    assert audit["styles_by_split"]["val"]["ar_naskh"] > 0
    assert audit["styles_by_split"]["test"]["ar_naskh"] > 0
    assert audit["style_support_matrix"]["ar_ruqah"]["support_label"] == "experimental"
    assert audit["style_support_matrix"]["ar_maghrebi"]["support_label"] == "experimental"
    assert audit["style_support_matrix"]["ar_thuluth"]["support_label"] == "unsupported"
    assert audit["style_support_matrix"]["ar_kufic"]["support_label"] == "unsupported"

    # Verify crops exist and retain vertical margins on actual PNGs on disk.
    charset = CharacterSet.for_profile("ar_handwritten")
    mcfg = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_base_v1.json", charset
    )
    val_report, splits = validate_split_manifest_for_training(
        art.manifest_path,
        data_root=exp_dir,
        expected_profile_id="ar_handwritten",
        charset=charset,
        model_config=mcfg,
        document_metadata_path=art.document_metadata_path,
    )
    assert val_report.ar_htr_metadata_summary["document_count"] == 7
    sample_crop = np.asarray(Image.open(splits["test"][0].resolved_image_path).convert("RGB"))
    assert verify_crop_retains_vertical_margins(sample_crop, (240, 232, 214)) is True


def test_p11_writer_seen_fallback_requires_opt_in_and_labels_warning(tmp_path: Path) -> None:
    header = ",".join(EXPECTED_CSV_COLUMNS)
    reg_csv = tmp_path / "reg.csv"
    reg_csv.write_text(
        header
        + "\n"
        + "src_ar_ok,ar_handwritten,archival_fixture,Arabic Naskh,Unknown,Archive,1880,ar,Arab,handwritten,ar_naskh,true,s1,local://1,2026-12-15,approved,CC0-1.0,annotation;non_commercial_research_training,false,public_open,None,paleo_01,2026-12-15,OK\n",
        encoding="utf-8",
    )
    reg = SourceRegistry.from_csv(reg_csv)

    def _doc(did: str, wid: str) -> dict[str, object]:
        return {
            "document_id": did,
            "source_id": "src_ar_ok",
            "profile_id": "ar_handwritten",
            "language_code": "ar",
            "script_code": "Arab",
            "writer_id": wid,
            "writer_identity_confidence": "verified_by_source",
            "period": "19th_c",
            "region": "cairo",
            "source_tradition": "mashriqi_naskh_codex",
            "manuscript_type": "codex_treatise",
            "scan_quality": "clean_300dpi",
            "pen_ink": "reed_pen",
            "writing_quality": "clear",
            "known_style": "ar_naskh",
            "style_verified": True,
            "style_sample_count_inspected": 3,
            "style_evidence_source": "multi_folio_paleographic_review",
            "language_verification_note": "Verified Arabic.",
            "contains_personal_data": False,
            "access_control_policy": "public_open",
            "transcription_policy_id": "ar_htr_diplomatic_v1",
        }

    meta_path = tmp_path / "doc_meta.json"
    meta_path.write_text(
        __import__("json").dumps(
            {
                "schema_version": "p11_ar_htr_document_metadata_v1",
                "profile_id": "ar_handwritten",
                "experiment_kind": "real_archival_2w",
                "warning": "test",
                "style_scope_decision": {
                    "style_policy": "single_verified_style",
                    "primary_target_style": "ar_naskh",
                    "included_styles": ["ar_naskh"],
                    "terminology_note": "Naskh only.",
                    "decision_status": "approved_by_paleographic_reviewer",
                    "reviewer_id": "paleo_01",
                    "decision_date": "2026-12-15",
                    "evidence_notes": "Multi-folio verified.",
                },
                "documents": {
                    "d1": _doc("d1", "writer_01"),
                    "d2": _doc("d2", "writer_01"),
                    "d3": _doc("d3", "writer_02"),
                },
            }
        ),
        encoding="utf-8",
    )
    bundle = load_and_validate_arabic_htr_document_metadata(meta_path)
    pages = [
        _make_htr_page(profile_id="ar_handwritten", source_id="src_ar_ok", document_id="d1", page_id="p1", writer_id="writer_01", handwriting_style="ar_naskh", text="كِتَابُ الْعِلْمِ", sha_char="a"),
        _make_htr_page(profile_id="ar_handwritten", source_id="src_ar_ok", document_id="d2", page_id="p2", writer_id="writer_01", handwriting_style="ar_naskh", text="فَصْلٌ فِي الْأَدَبِ", sha_char="b"),
        _make_htr_page(profile_id="ar_handwritten", source_id="src_ar_ok", document_id="d3", page_id="p3", writer_id="writer_02", handwriting_style="ar_naskh", text="ذٰلِكَ الْبَيَانُ", sha_char="c"),
    ]

    import pytest

    with pytest.raises(InsufficientSplitClustersError):
        build_writer_aware_htr_splits(pages, reg, bundle, profile_id="ar_handwritten", allow_writer_seen=False)

    res = build_writer_aware_htr_splits(pages, reg, bundle, profile_id="ar_handwritten", allow_writer_seen=True)
    assert res.audit["writer_regime"] == "writer_seen_document_disjoint"
    assert "WRITER-SEEN" in res.audit["banner_text"]
