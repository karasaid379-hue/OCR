"""Explicitly labeled synthetic multi-document modern printed Arabic corpus builder for Phase P07."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any
import unicodedata

import numpy as np
from PIL import Image

from src.annotation.models import (
    ActorRole,
    AuditAction,
    AuditEvent,
    LineAnnotationRecord,
    PageAnnotationDocument,
    build_derived_texts_for_line,
)
from src.annotation.policy import AnnotationType, DiacriticsStatus, ReviewStatus
from src.annotation.storage import assert_not_in_raw_data, save_page_annotations
from src.datasets.hashing import compute_page_dhash
from src.datasets.profiles import ProfileRegistry
from src.datasets.source_registry import EXPECTED_CSV_COLUMNS, SourceRegistry
from src.datasets.splitter import SplitConfig, build_leakage_safe_split_manifest, save_split_manifest
from src.datasets.tr_synthetic_corpus import SyntheticExperimentArtifacts
from src.image_processing.filters import gaussian_blur
from src.image_processing.models import BorderMode, round_clip_uint8
from src.ingestion.validators import compute_file_sha256
from src.layout_analysis.models import BoundingBox, CoordinateFrame, StreamKind
from src.unicode_text.arabic_unicode import ARABIC_HARAKAT_MARKS, strip_arabic_diacritics
from src.unicode_text.rtl_display import render_rtl_line_with_harfbuzz

if TYPE_CHECKING:
    from src.model.charset import CharacterSet

# 20 independent documents -> 14 train, 3 val, 3 test under 0.70 / 0.15 / 0.15
_AR_DOCUMENT_SPECS: tuple[dict[str, str], ...] = (
    {"document_id": "doc_ar_synth_001", "source_id": "src_synth_ar_modern_demo_001", "font_style": "modern_naskh_times", "font_file": "times.ttf", "scan_quality": "clean_300dpi", "diacritics_regime": "present"},
    {"document_id": "doc_ar_synth_002", "source_id": "src_synth_ar_modern_arial_002", "font_style": "modern_sans_arial", "font_file": "arial.ttf", "scan_quality": "clean_300dpi", "diacritics_regime": "absent"},
    {"document_id": "doc_ar_synth_003", "source_id": "src_synth_ar_modern_tahoma_003", "font_style": "modern_naskh_tahoma", "font_file": "tahoma.ttf", "scan_quality": "medium_aged_grain", "diacritics_regime": "partial"},
    {"document_id": "doc_ar_synth_004", "source_id": "src_synth_ar_modern_dubai_004", "font_style": "modern_naskh_dubai", "font_file": "DUBAI-REGULAR.TTF", "scan_quality": "medium_aged_grain", "diacritics_regime": "present"},
    {"document_id": "doc_ar_synth_005", "source_id": "src_synth_ar_modern_demo_001", "font_style": "modern_naskh_times", "font_file": "times.ttf", "scan_quality": "degraded_low_contrast_blur", "diacritics_regime": "absent"},
    {"document_id": "doc_ar_synth_006", "source_id": "src_synth_ar_modern_arial_002", "font_style": "modern_sans_arial", "font_file": "arial.ttf", "scan_quality": "clean_300dpi", "diacritics_regime": "partial"},
    {"document_id": "doc_ar_synth_007", "source_id": "src_synth_ar_modern_tahoma_003", "font_style": "modern_naskh_tahoma", "font_file": "tahoma.ttf", "scan_quality": "clean_300dpi", "diacritics_regime": "present"},
    {"document_id": "doc_ar_synth_008", "source_id": "src_synth_ar_modern_dubai_004", "font_style": "modern_naskh_dubai", "font_file": "DUBAI-REGULAR.TTF", "scan_quality": "degraded_low_contrast_blur", "diacritics_regime": "absent"},
    {"document_id": "doc_ar_synth_009", "source_id": "src_synth_ar_modern_demo_001", "font_style": "modern_naskh_times", "font_file": "times.ttf", "scan_quality": "medium_aged_grain", "diacritics_regime": "partial"},
    {"document_id": "doc_ar_synth_010", "source_id": "src_synth_ar_modern_arial_002", "font_style": "modern_sans_arial", "font_file": "arial.ttf", "scan_quality": "medium_aged_grain", "diacritics_regime": "present"},
    {"document_id": "doc_ar_synth_011", "source_id": "src_synth_ar_modern_tahoma_003", "font_style": "modern_naskh_tahoma", "font_file": "tahoma.ttf", "scan_quality": "clean_300dpi", "diacritics_regime": "absent"},
    {"document_id": "doc_ar_synth_012", "source_id": "src_synth_ar_modern_dubai_004", "font_style": "modern_naskh_dubai", "font_file": "DUBAI-REGULAR.TTF", "scan_quality": "degraded_low_contrast_blur", "diacritics_regime": "partial"},
    {"document_id": "doc_ar_synth_013", "source_id": "src_synth_ar_modern_demo_001", "font_style": "modern_naskh_times", "font_file": "times.ttf", "scan_quality": "clean_300dpi", "diacritics_regime": "present"},
    {"document_id": "doc_ar_synth_014", "source_id": "src_synth_ar_modern_arial_002", "font_style": "modern_sans_arial", "font_file": "arial.ttf", "scan_quality": "degraded_low_contrast_blur", "diacritics_regime": "absent"},
    {"document_id": "doc_ar_synth_015", "source_id": "src_synth_ar_modern_tahoma_003", "font_style": "modern_naskh_tahoma", "font_file": "tahoma.ttf", "scan_quality": "medium_aged_grain", "diacritics_regime": "partial"},
    {"document_id": "doc_ar_synth_016", "source_id": "src_synth_ar_modern_dubai_004", "font_style": "modern_naskh_dubai", "font_file": "DUBAI-REGULAR.TTF", "scan_quality": "clean_300dpi", "diacritics_regime": "present"},
    {"document_id": "doc_ar_synth_017", "source_id": "src_synth_ar_modern_demo_001", "font_style": "modern_naskh_times", "font_file": "times.ttf", "scan_quality": "medium_aged_grain", "diacritics_regime": "absent"},
    {"document_id": "doc_ar_synth_018", "source_id": "src_synth_ar_modern_arial_002", "font_style": "modern_sans_arial", "font_file": "arial.ttf", "scan_quality": "clean_300dpi", "diacritics_regime": "partial"},
    {"document_id": "doc_ar_synth_019", "source_id": "src_synth_ar_modern_tahoma_003", "font_style": "modern_naskh_tahoma", "font_file": "tahoma.ttf", "scan_quality": "degraded_low_contrast_blur", "diacritics_regime": "present"},
    {"document_id": "doc_ar_synth_020", "source_id": "src_synth_ar_modern_dubai_004", "font_style": "modern_naskh_dubai", "font_file": "DUBAI-REGULAR.TTF", "scan_quality": "clean_300dpi", "diacritics_regime": "partial"},
)

# Vocalized lexical items rich in hamza/alef variants, ta marbuta, alif maqsura, lam-alif, and all 28 letters.
_AR_SUBJECTS_VOCALIZED: tuple[str, ...] = (
    "العِلْمُ",
    "الحِكْمَةُ",
    "الكِتَابُ",
    "البَاحِثُ",
    "الأُسْتَاذُ",
    "المَكْتَبَةُ",
    "التَّارِيخُ",
    "المَقَالَةُ",
    "القِرَاءَةُ",
    "الضَّوْءُ",
    "الظِّلُّ",
    "الغَايَةُ",
    "الفِكْرَةُ",
    "الشَّرْحُ",
    "المَسْأَلَةُ",
    "السُّؤَالُ",
)

_AR_MODIFIERS_VOCALIZED: tuple[str, ...] = (
    "المُفِيدُ",
    "الجَدِيدُ",
    "الصَّحِيحُ",
    "الوَاضِحُ",
    "الدَّقِيقُ",
    "القَدِيمُ",
    "الأَسَاسِيُّ",
    "الشَّامِلُ",
    "العَرَبِيُّ",
    "المُعَاصِرُ",
    "الظَّاهِرُ",
    "البَاقِي",
)

_AR_OBJECTS_VOCALIZED: tuple[str, ...] = (
    "كِتَابًا",
    "نَصًّا",
    "دَرْسًا",
    "فَصْلًا",
    "مَرْجِعًا",
    "بَحْثًا",
    "سَطْرًا",
    "وَرَقَةً",
    "صَفْحَةٍ",
    "مُؤَلَّفٍ",
    "مَسْأَلَةٍ",
    "شَيْءٍ",
)

_AR_VERBS_VOCALIZED: tuple[str, ...] = (
    "يَقْرَأُ",
    "يَكْتُبُ",
    "يُوَضِّحُ",
    "يَحْفَظُ",
    "يُرَتِّبُ",
    "يُقَدِّمُ",
    "يَتَضَمَّنُ",
    "يَسْتَخْرِجُ",
)

_AR_PHRASES_VOCALIZED: tuple[str, ...] = (
    "فِي المَكْتَبَةِ",
    "عَلَى الصَّفْحَةِ",
    "إِلَى القَارِئِ",
    "مِنَ المَصْدَرِ",
    "بَيْنَ السُّطُورِ",
    "حَوْلَ اللُّغَةِ",
    "عِنْدَ البِدَايَةِ",
    "ضِمْنَ الفَصْلِ",
)

# Rare/edge-case anchors rotated systematically so every split (especially train) covers 100% of ar_modern_print_v1.
_RARE_ANCHORS_FULL: tuple[str, ...] = (
    "هٰذَا بَيَانٌ لِلنَّاسِ؛ ذٰلِكَ كِتَابٌ مُنِيرٌ!",
    "الآيَةُ وَالإِشَارَةُ، أَثَرٌ فِي فُؤَادِ قَارِئٍ.",
    "كـتـابُ مـعـرِفـةٍ، سـلـمـى و سَـعْـدٌ.",
    "هَلْ نُظِمَ البَحْثُ؟ نَعَمْ: [١٩٩٥ / 2026]!",
    "«المِرْآةُ» أَوْ 'الأَصْلُ' وَ \"الفَرْعُ\" – بِدِقَّةٍ.",
    "ضَخْمٌ، ظَافِرٌ، طَرِيقٌ، غَزِيرٌ، ثَابِتٌ، ذَكِيٌّ.",
    "شُعَاعُ الضُّحَى يَهْدِي الحَائِرَ إِلَى الهُدَى.",
    "نِسْبَةُ النَّجَاحِ ٩٨٪ (0123456789) - ٠١٢٣٤٥٦٧٨٩.",
    "رُمُوزُ التَّشْكِيلِ: لـٓ و لـٔ و لـٕ؛ قَارِنْ: 100٪.",
    "لا أَثَرَ لِلْخَطَأِ فِي الأَوْرَاقِ الأُولَى, أَلَيْسَ كَذٰلِكَ?",
)

_EASTERN_TRANS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def _apply_regime(text_vocalized: str, regime: str, *, line_idx: int) -> tuple[str, DiacriticsStatus]:
    """Return ``(text_raw, diacritics_status)`` matching the document's vocalization regime."""
    if regime == "present":
        has_marks = any(ch in ARABIC_HARAKAT_MARKS for ch in text_vocalized)
        status = DiacriticsStatus.PRESENT if has_marks else DiacriticsStatus.ABSENT
        return text_vocalized, status

    if regime == "absent":
        stripped = strip_arabic_diacritics(text_vocalized)
        return stripped, DiacriticsStatus.ABSENT

    if regime == "partial":
        # Keep shadda, tanween, superscript alef, and disambiguating combining marks; drop half the short vowels.
        kept: list[str] = []
        vowel_seen = 0
        for ch in text_vocalized:
            if ch in ("\u064e", "\u064f", "\u0650", "\u0652"):
                vowel_seen += 1
                if (vowel_seen + line_idx) % 3 == 0:
                    kept.append(ch)
            else:
                kept.append(ch)
        out = "".join(kept)
        has_marks = any(ch in ARABIC_HARAKAT_MARKS for ch in out)
        return out, (DiacriticsStatus.PARTIAL if has_marks else DiacriticsStatus.ABSENT)

    raise ValueError(f"Unsupported diacritics regime {regime!r}.")


def _build_vocalized_candidate(idx: int, rng: np.random.Generator) -> str:
    subj = _AR_SUBJECTS_VOCALIZED[idx % len(_AR_SUBJECTS_VOCALIZED)]
    mod = _AR_MODIFIERS_VOCALIZED[(idx * 3 + int(rng.integers(0, 4))) % len(_AR_MODIFIERS_VOCALIZED)]
    obj = _AR_OBJECTS_VOCALIZED[(idx * 5 + int(rng.integers(0, 4))) % len(_AR_OBJECTS_VOCALIZED)]
    verb = _AR_VERBS_VOCALIZED[(idx * 7 + int(rng.integers(0, 3))) % len(_AR_VERBS_VOCALIZED)]
    phrase = _AR_PHRASES_VOCALIZED[(idx * 11 + int(rng.integers(0, 3))) % len(_AR_PHRASES_VOCALIZED)]

    num_w = 10 + ((idx * 19 + 7) % 989)
    num_e = str(num_w).translate(_EASTERN_TRANS)
    pct = 15 + ((idx * 13) % 85)
    pct_e = str(pct).translate(_EASTERN_TRANS)

    mode = idx % 8
    if mode == 0:
        return f"{subj} {mod}: {obj} {phrase}."
    if mode == 1:
        return f"{verb} {subj} {obj} ({num_w})؛ {phrase}!"
    if mode == 2:
        return f"«{subj}» {mod}، وَالنِّسْبَةُ {pct_e}٪ - {num_e}."
    if mode == 3:
        return f"هَلْ {verb} {subj} [{num_w}/{num_e}]؟ نَعَمْ."
    if mode == 4:
        return f"هٰذَا {obj} {mod}، 'سـطـرٌ' و \"كـتـابٌ\"."
    if mode == 5:
        return f"آثَارُ {subj}: {phrase}، لـٓ / لـٔ / لـٕ ({pct})."
    if mode == 6:
        return f"ذٰلِكَ {subj}، ضَابِطٌ ظَاهِرٌ وَغَايَةٌ كُبْرَى."
    return f"فِي {num_w}: {verb} {subj} {mod}، {phrase}."


def _generate_document_lines(
    *,
    num_lines: int,
    regime: str,
    doc_idx: int,
    seed: int,
    charset: CharacterSet,
    seen_global: set[str],
) -> list[tuple[str, DiacriticsStatus]]:
    """Generate distinct NFC-clean Arabic lines for one document matching ``regime``."""
    rng = np.random.default_rng(seed + doc_idx * 313)
    result: list[tuple[str, DiacriticsStatus]] = []

    # Inject a rotating rare-symbol anchor on line 0 of each document so train always covers all 90 chars.
    anchor_raw = _RARE_ANCHORS_FULL[doc_idx % len(_RARE_ANCHORS_FULL)]
    # Add a non-colliding parenthetical doc-page variation if needed to avoid global duplicates across docs.
    for extra in ("", f" ({doc_idx + 1})", f" [{doc_idx + 1}]", f" - {doc_idx + 1}"):
        cand_v = unicodedata.normalize("NFC", anchor_raw + extra)
        cand_txt, status = _apply_regime(cand_v, regime, line_idx=doc_idx)
        cand_txt = unicodedata.normalize("NFC", cand_txt)
        if cand_txt not in seen_global:
            charset.encode(cand_txt, profile_id="ar_modern_print", reject_special_tokens=True)
            seen_global.add(cand_txt)
            result.append((cand_txt, status))
            break

    # Ensure every document with present/partial regime also gets at least one anchor with \u0653/\u0654/\u0655/\u0670.
    step = 0
    while len(result) < num_lines:
        raw_v = _build_vocalized_candidate(doc_idx * 41 + step, rng)
        # Rotate rare anchor into every 5th line so all rare punctuation/combining chars stay frequent in train.
        if step % 6 == 2:
            raw_v = _RARE_ANCHORS_FULL[(doc_idx + step) % len(_RARE_ANCHORS_FULL)] + f" ({10 + doc_idx * 7 + step})"
        raw_v = unicodedata.normalize("NFC", raw_v)
        txt, status = _apply_regime(raw_v, regime, line_idx=step)
        txt = unicodedata.normalize("NFC", txt)
        step += 1
        if txt in seen_global or len(txt) > 76:
            continue
        charset.encode(txt, profile_id="ar_modern_print", reject_special_tokens=True)
        seen_global.add(txt)
        result.append((txt, status))

    return result


def _render_arabic_synthetic_page(
    *,
    lines: list[str],
    font_file: str,
    scan_quality: str,
    seed: int,
    page_width: int = 1280,
    page_height: int = 980,
) -> tuple[np.ndarray, list[BoundingBox]]:
    """Render flush-right upright Arabic lines with HarfBuzz + UAX #9 onto a page canvas."""
    rng = np.random.default_rng(seed)

    if scan_quality == "clean_300dpi":
        bg_val = int(rng.integers(246, 253))
        ink_val = int(rng.integers(16, 32))
        font_size_pt = 21.0
    elif scan_quality == "medium_aged_grain":
        bg_val = int(rng.integers(230, 242))
        ink_val = int(rng.integers(38, 56))
        font_size_pt = 20.5
    elif scan_quality == "degraded_low_contrast_blur":
        bg_val = int(rng.integers(208, 222))
        ink_val = int(rng.integers(95, 115))
        font_size_pt = 20.0
    else:
        raise ValueError(f"Unsupported scan_quality={scan_quality!r}.")

    page_arr = np.full((page_height, page_width, 3), bg_val, dtype=np.uint8)
    bboxes: list[BoundingBox] = []
    y_cursor = 48
    y_step = 98
    right_margin = 68

    for text in lines:
        insp = render_rtl_line_with_harfbuzz(
            text,
            font_file=font_file,
            font_size_pt=font_size_pt,
            dpi=144,
            bg_rgb=(bg_val, bg_val, bg_val),
            ink_rgb=(ink_val, ink_val, ink_val),
            pad_x=12,
            pad_y=10,
        )
        crop = insp.image_rgb
        ch, cw = crop.shape[:2]
        x1 = page_width - right_margin - int(rng.integers(-6, 8))
        x0 = max(24, x1 - cw)
        if x0 + cw > page_width:
            x0 = page_width - cw
        y0 = y_cursor + int(rng.integers(-3, 4))
        y1 = min(page_height - 8, y0 + ch)
        paste_h = y1 - y0
        paste_w = min(cw, page_width - x0)

        page_arr[y0:y1, x0 : x0 + paste_w] = crop[:paste_h, :paste_w]
        bboxes.append(
            BoundingBox(
                x_min=int(x0),
                y_min=int(y0),
                x_max=int(x0 + paste_w),
                y_max=int(y1),
                coordinate_frame=CoordinateFrame.ORIGINAL_PAGE,
            )
        )
        y_cursor += y_step

    arr_l = page_arr[:, :, 0].copy()
    if scan_quality == "medium_aged_grain":
        noise = rng.normal(loc=0.0, scale=4.5, size=arr_l.shape)
        arr_l = round_clip_uint8(arr_l.astype(np.float64) + noise)
    elif scan_quality == "degraded_low_contrast_blur":
        arr_l = gaussian_blur(arr_l, kernel_size=3, sigma=0.75, border_mode=BorderMode.REFLECT).data
        noise = rng.normal(loc=0.0, scale=8.5, size=arr_l.shape)
        arr_l = round_clip_uint8(arr_l.astype(np.float64) + noise)

    rgb = np.repeat(arr_l[:, :, None], 3, axis=2)
    return np.ascontiguousarray(rgb), bboxes


def prepare_ar_synthetic_experiment(
    output_dir: str | Path,
    *,
    num_documents: int = 20,
    pages_per_document: int = 3,
    lines_per_page: int = 9,
    seed: int = 42,
) -> SyntheticExperimentArtifacts:
    """Create a labeled multi-document synthetic Arabic dataset & leakage-safe P04 split manifest."""
    if num_documents < 3:
        raise ValueError("num_documents must be >= 3 to populate train, val, and test splits.")

    out_root = assert_not_in_raw_data(output_dir)
    pages_dir = out_root / "pages"
    annotations_dir = out_root / "annotations"
    crops_dir = out_root / "crops"
    manifests_dir = out_root / "manifests"
    for d in (pages_dir, annotations_dir, crops_dir, manifests_dir):
        d.mkdir(parents=True, exist_ok=True)

    header = ",".join(EXPECTED_CSV_COLUMNS)
    reg_rows = [
        header,
        "src_synth_ar_modern_demo_001,ar_modern_print,synthetic_project_fixture,MIRAS Synthetic Modern Arabic Times,MIRAS OCR Project,Local HarfBuzz Generator,2026,ar,Arab,printed,modern_naskh_times,true,synth_ar_times_001,local://synthetic/ar_modern_print/times,2026-12-08,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (MIRAS OCR synthetic fixture),lead_reviewer_01,2026-12-08,Approved synthetic Times New Roman modern Arabic fixture.",
        "src_synth_ar_modern_arial_002,ar_modern_print,synthetic_project_fixture,MIRAS Synthetic Modern Arabic Arial,MIRAS OCR Project,Local HarfBuzz Generator,2026,ar,Arab,printed,modern_sans_arial,true,synth_ar_arial_002,local://synthetic/ar_modern_print/arial,2026-12-08,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (MIRAS OCR synthetic fixture),lead_reviewer_01,2026-12-08,Approved synthetic Arial modern Arabic fixture.",
        "src_synth_ar_modern_tahoma_003,ar_modern_print,synthetic_project_fixture,MIRAS Synthetic Modern Arabic Tahoma,MIRAS OCR Project,Local HarfBuzz Generator,2026,ar,Arab,printed,modern_naskh_tahoma,true,synth_ar_tahoma_003,local://synthetic/ar_modern_print/tahoma,2026-12-08,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (MIRAS OCR synthetic fixture),lead_reviewer_01,2026-12-08,Approved synthetic Tahoma modern Arabic fixture.",
        "src_synth_ar_modern_dubai_004,ar_modern_print,synthetic_project_fixture,MIRAS Synthetic Modern Arabic Dubai,MIRAS OCR Project,Local HarfBuzz Generator,2026,ar,Arab,printed,modern_naskh_dubai,true,synth_ar_dubai_004,local://synthetic/ar_modern_print/dubai,2026-12-08,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (MIRAS OCR synthetic fixture),lead_reviewer_01,2026-12-08,Approved synthetic Dubai modern Arabic fixture.",
        "src_unreviewed_ar_candidate_999,ar_modern_print,external_research_dataset_candidate,Unreviewed Arabic Scan Candidate (Excluded),Unknown,Unverified Archive,2026,ar,Arab,printed,modern_naskh_print,false,unrev_ar_999,local://unreviewed/ar_999,2026-12-08,review_required,unverified_terms,local_inspection,false,local_research_only,Verify license before training,,,Governance control fixture excluded automatically by splitter.",
    ]
    registry_path = out_root / "experiment_source_registry.csv"
    registry_path.write_text("\n".join(reg_rows) + "\n", encoding="utf-8")

    from src.model.charset import CharacterSet

    prof_reg = ProfileRegistry.from_yaml_file()
    ar_spec = prof_reg.get("ar_modern_print", allow_aliases=False)
    charset = CharacterSet.for_profile("ar_modern_print", registry=prof_reg)
    src_reg = SourceRegistry.from_csv(registry_path, profile_registry=prof_reg)

    page_docs: list[PageAnnotationDocument] = []
    page_dhashes: dict[str, str] = {}
    doc_meta: dict[str, dict[str, Any]] = {}
    seen_global: set[str] = set()

    for d_idx in range(num_documents):
        spec = _AR_DOCUMENT_SPECS[d_idx % len(_AR_DOCUMENT_SPECS)]
        doc_id = f"doc_ar_synth_{d_idx + 1:03d}"
        doc_meta[doc_id] = {
            "document_id": doc_id,
            "source_id": spec["source_id"],
            "font_style": spec["font_style"],
            "font_file": spec["font_file"],
            "scan_quality": spec["scan_quality"],
            "diacritics_regime": spec["diacritics_regime"],
            "experiment_kind": "synthetic_small_experiment_not_real_scans",
        }
        doc_lines = _generate_document_lines(
            num_lines=pages_per_document * lines_per_page,
            regime=spec["diacritics_regime"],
            doc_idx=d_idx,
            seed=seed,
            charset=charset,
            seen_global=seen_global,
        )

        for p_idx in range(pages_per_document):
            page_id = f"page_ar_synth_{d_idx + 1:03d}_p{p_idx + 1:02d}"
            chunk = doc_lines[p_idx * lines_per_page : (p_idx + 1) * lines_per_page]
            page_texts = [txt for txt, _ in chunk]

            rgb_arr, bboxes = _render_arabic_synthetic_page(
                lines=page_texts,
                font_file=spec["font_file"],
                scan_quality=spec["scan_quality"],
                seed=seed + d_idx * 100 + p_idx,
            )

            page_path = (pages_dir / f"{doc_id}_p{p_idx + 1:02d}.png").resolve()
            Image.fromarray(rgb_arr, mode="RGB").save(page_path, format="PNG")
            page_sha = compute_file_sha256(page_path)
            page_dhashes[page_id] = compute_page_dhash(rgb_arr)

            ann_lines: list[LineAnnotationRecord] = []
            for l_idx, ((txt, d_status), bbox) in enumerate(zip(chunk, bboxes)):
                norm, srch, toks, has_unc = build_derived_texts_for_line(
                    txt,
                    profile_id=ar_spec.profile_id,
                    normalization_policy_id=ar_spec.normalization_policy_id,
                    annotation_type=AnnotationType.TEXT_LINE,
                )
                line_id = f"line_{l_idx + 1:04d}"
                events = (
                    AuditEvent(
                        event_id=f"evt_{page_id}_{l_idx}_1",
                        timestamp_utc="2026-12-08T00:00:00+00:00",
                        actor_id="annotator_ar_synth",
                        actor_role=ActorRole.ANNOTATOR,
                        action=AuditAction.CREATED,
                        previous_text_raw=None,
                        new_text_raw=txt,
                        previous_bbox=None,
                        new_bbox=bbox,
                        previous_review_status=None,
                        new_review_status=ReviewStatus.PENDING_REVIEW,
                    ),
                    AuditEvent(
                        event_id=f"evt_{page_id}_{l_idx}_2",
                        timestamp_utc="2026-12-08T00:01:00+00:00",
                        actor_id="lead_reviewer_01",
                        actor_role=ActorRole.REVIEWER,
                        action=AuditAction.ACCEPTED,
                        previous_text_raw=txt,
                        new_text_raw=txt,
                        previous_bbox=bbox,
                        new_bbox=bbox,
                        previous_review_status=ReviewStatus.PENDING_REVIEW,
                        new_review_status=ReviewStatus.ACCEPTED,
                    ),
                )
                ann_lines.append(
                    LineAnnotationRecord(
                        line_id=line_id,
                        order_index=l_idx,
                        stream=StreamKind.PRIMARY,
                        region_id=None,
                        annotation_type=AnnotationType.TEXT_LINE,
                        bbox=bbox,
                        polygon=None,
                        crop_rel_path=None,
                        crop_sha256=None,
                        text_raw=txt,
                        text_normalized=norm,
                        text_search=srch,
                        diacritics_status=d_status,
                        special_tokens_used=toks,
                        has_uncertainty=has_unc,
                        uncertainty_notes="",
                        annotator_id="annotator_ar_synth",
                        annotated_at_utc="2026-12-08T00:00:00+00:00",
                        review_status=ReviewStatus.ACCEPTED,
                        reviewer_id="lead_reviewer_01",
                        reviewed_at_utc="2026-12-08T00:01:00+00:00",
                        audit_trail=events,
                    )
                )

            rel_page_path = page_path.relative_to(out_root).as_posix()
            doc_obj = PageAnnotationDocument(
                schema_version="p04_page_annotations_v1",
                saved_at_utc="2026-12-08T00:02:00+00:00",
                source_id=spec["source_id"],
                document_id=doc_id,
                page_id=page_id,
                page_index=0,
                page_image_rel_path=rel_page_path,
                page_image_sha256=page_sha,
                page_width=int(rgb_arr.shape[1]),
                page_height=int(rgb_arr.shape[0]),
                profile_id=ar_spec.profile_id,
                language_code=ar_spec.language_code,
                script_code=ar_spec.script_code,
                reading_direction=ar_spec.reading_direction,
                text_modality=ar_spec.text_modality,
                handwriting_style=None,
                writer_id=None,
                normalization_policy_id=ar_spec.normalization_policy_id,
                lines=tuple(ann_lines),
            )
            saved_doc, _ = save_page_annotations(
                doc_obj,
                annotations_dir / f"{page_id}.annotations.json",
                source_image_path=page_path,
                export_crops_dir=crops_dir,
                relative_to_dir=out_root,
            )
            page_docs.append(saved_doc)

    # Add one unreviewed-source Arabic page to verify governance exclusion in the generated manifest.
    unrev_text = "مصدر غير مراجع للمراقبة."
    unrev_arr, unrev_boxes = _render_arabic_synthetic_page(
        lines=[unrev_text],
        font_file="times.ttf",
        scan_quality="clean_300dpi",
        seed=seed + 9999,
    )
    unrev_path = (pages_dir / "doc_unreviewed_ar_999_p01.png").resolve()
    Image.fromarray(unrev_arr, mode="RGB").save(unrev_path, format="PNG")
    unrev_sha = compute_file_sha256(unrev_path)
    unrev_norm, unrev_srch, unrev_toks, unrev_unc = build_derived_texts_for_line(
        unrev_text,
        profile_id=ar_spec.profile_id,
        normalization_policy_id=ar_spec.normalization_policy_id,
        annotation_type=AnnotationType.TEXT_LINE,
    )
    unrev_doc = PageAnnotationDocument(
        schema_version="p04_page_annotations_v1",
        saved_at_utc="2026-12-08T00:02:00+00:00",
        source_id="src_unreviewed_ar_candidate_999",
        document_id="doc_unreviewed_ar_999",
        page_id="page_unreviewed_ar_999_p01",
        page_index=0,
        page_image_rel_path=unrev_path.relative_to(out_root).as_posix(),
        page_image_sha256=unrev_sha,
        page_width=int(unrev_arr.shape[1]),
        page_height=int(unrev_arr.shape[0]),
        profile_id=ar_spec.profile_id,
        language_code=ar_spec.language_code,
        script_code=ar_spec.script_code,
        reading_direction=ar_spec.reading_direction,
        text_modality=ar_spec.text_modality,
        handwriting_style=None,
        writer_id=None,
        normalization_policy_id=ar_spec.normalization_policy_id,
        lines=(
            LineAnnotationRecord(
                line_id="line_0001",
                order_index=0,
                stream=StreamKind.PRIMARY,
                region_id=None,
                annotation_type=AnnotationType.TEXT_LINE,
                bbox=unrev_boxes[0],
                polygon=None,
                crop_rel_path=None,
                crop_sha256=None,
                text_raw=unrev_text,
                text_normalized=unrev_norm,
                text_search=unrev_srch,
                diacritics_status=DiacriticsStatus.ABSENT,
                special_tokens_used=unrev_toks,
                has_uncertainty=unrev_unc,
                uncertainty_notes="",
                annotator_id="annotator_ar_synth",
                annotated_at_utc="2026-12-08T00:00:00+00:00",
                review_status=ReviewStatus.PENDING_REVIEW,
                reviewer_id=None,
                reviewed_at_utc=None,
                audit_trail=(
                    AuditEvent(
                        event_id="evt_unrev_ar_999_1",
                        timestamp_utc="2026-12-08T00:00:00+00:00",
                        actor_id="annotator_ar_synth",
                        actor_role=ActorRole.ANNOTATOR,
                        action=AuditAction.CREATED,
                        previous_text_raw=None,
                        new_text_raw=unrev_text,
                        previous_bbox=None,
                        new_bbox=unrev_boxes[0],
                        previous_review_status=None,
                        new_review_status=ReviewStatus.PENDING_REVIEW,
                    ),
                ),
            ),
        ),
    )
    page_docs.append(unrev_doc)
    page_dhashes["page_unreviewed_ar_999_p01"] = compute_page_dhash(unrev_arr)

    split_cfg = SplitConfig(
        profile_id="ar_modern_print",
        dataset_version="ar_synth_exp_v0.1.0",
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=seed,
        split_granularity="document_or_writer",
        require_second_review=True,
    )
    manifest = build_leakage_safe_split_manifest(
        page_docs,
        src_reg,
        split_cfg,
        profile_registry=prof_reg,
        page_dhashes=page_dhashes,
    )
    manifest_path = save_split_manifest(
        manifest,
        manifests_dir / "ar_modern_print_synth_v0.1.0.json",
    )

    for split_name in ("train", "val", "test"):
        for entry in manifest["splits"][split_name]:
            if entry["document_id"] in doc_meta:
                doc_meta[entry["document_id"]]["split"] = split_name

    doc_meta_path = out_root / "document_metadata.json"
    doc_meta_path.write_text(
        json.dumps(
            {
                "experiment_kind": "synthetic_small_experiment_not_real_scans",
                "warning": (
                    "This dataset consists of synthetic Windows TrueType renders shaped via PyMuPDF "
                    "HarfBuzz + UAX #9 Bidi for Phase P07 pipeline validation. It is NOT a substitute "
                    "for real scanned modern Arabic books."
                ),
                "documents": doc_meta,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    total_approved_lines = num_documents * pages_per_document * lines_per_page
    return SyntheticExperimentArtifacts(
        output_dir=out_root,
        manifest_path=manifest_path,
        registry_path=registry_path,
        document_metadata_path=doc_meta_path,
        document_count=num_documents,
        page_count=num_documents * pages_per_document,
        line_count=total_approved_lines,
        split_line_counts=dict(manifest["summary"]["split_line_counts"]),
    )
