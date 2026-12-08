"""Explicitly labeled synthetic pseudo-handwriting Ottoman corpus builder (P10 pipeline validation ONLY)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any
import unicodedata

import numpy as np
from PIL import Image
import pymupdf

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
from src.datasets.augmentation import apply_slant_shear, apply_stroke_width_variation
from src.datasets.hashing import compute_page_dhash
from src.datasets.htr_writer_split import build_writer_aware_htr_splits
from src.datasets.ottoman_audit import audit_ottoman_orthography_and_encoding
from src.datasets.ottoman_htr_audit import (
    OTTOMAN_HTR_DOC_META_SCHEMA_VERSION,
    OTTOMAN_HTR_LINE_META_SCHEMA_VERSION,
    validate_ottoman_htr_document_metadata,
    validate_ottoman_htr_line_metadata,
)
from src.datasets.profiles import ProfileRegistry
from src.datasets.schemas import validate_dataset_split_manifest
from src.datasets.source_registry import EXPECTED_CSV_COLUMNS, SourceRegistry
from src.datasets.splitter import save_split_manifest
from src.image_processing.filters import gaussian_blur
from src.image_processing.models import BorderMode, round_clip_uint8
from src.ingestion.validators import compute_file_sha256
from src.layout_analysis.models import BoundingBox, CoordinateFrame, StreamKind
from src.unicode_text.arabic_unicode import ARABIC_HARAKAT_MARKS, strip_arabic_diacritics
from src.unicode_text.rtl_display import render_rtl_line_with_harfbuzz, resolve_arabic_font_path

if TYPE_CHECKING:
    from src.model.charset import CharacterSet

SYNTHETIC_HTR_EXPERIMENT_KIND = "synthetic_pseudo_handwriting_pipeline_validation_not_real_htr"
SYNTHETIC_HTR_WARNING = (
    "SYNTHETIC PSEUDO-HANDWRITING PIPELINE VALIDATION ONLY: rendered from typeset system fonts with "
    "synthetic slant, baseline wave, and stroke perturbations. Does NOT represent real Ottoman Rik'a "
    "handwriting difficulty or real HTR accuracy."
)

# Verified 112/112 coverage fonts for ottoman_arabic_htr_v1.json (no unlicensed display fonts).
_VERIFIED_OTTOMAN_HTR_FONTS: tuple[str, ...] = (
    "times.ttf",
    "timesbd.ttf",
    "tahoma.ttf",
    "tahomabd.ttf",
    "calibri.ttf",
    "calibrib.ttf",
    "arial.ttf",
    "arialbd.ttf",
    "segoeui.ttf",
    "segoeuib.ttf",
    "micross.ttf",
    "cour.ttf",
)

# 12 distinct synthetic writer profiles simulating inter-writer variation in slant, nib thickness,
# baseline wave, ink color, paper tone, and writing quality.
_SYNTHETIC_WRITER_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "writer_id": "writer_synth_01",
        "font_file": "times.ttf",
        "slant_shear": -0.07,
        "stroke_mode": "thicken",
        "stroke_strength": 0.22,
        "wave_amp_px": 1.6,
        "ink_rgb": (38, 28, 22),
        "paper_rgb": (240, 232, 214),
        "pen_ink": "kamis_kalem_sepia_synthetic",
        "writing_quality": "legible_neat",
        "period": "early_19th_c_synthetic",
        "region": "istanbul_synthetic",
    },
    {
        "writer_id": "writer_synth_02",
        "font_file": "tahoma.ttf",
        "slant_shear": 0.06,
        "stroke_mode": "thin",
        "stroke_strength": 0.16,
        "wave_amp_px": 2.1,
        "ink_rgb": (48, 36, 26),
        "paper_rgb": (234, 223, 200),
        "pen_ink": "kamis_kalem_iron_gall_synthetic",
        "writing_quality": "moderate_cursive",
        "period": "tanzimat_1839_1876_synthetic",
        "region": "anatolia_synthetic",
    },
    {
        "writer_id": "writer_synth_03",
        "font_file": "calibri.ttf",
        "slant_shear": -0.04,
        "stroke_mode": "neutral",
        "stroke_strength": 0.0,
        "wave_amp_px": 1.2,
        "ink_rgb": (28, 26, 24),
        "paper_rgb": (244, 238, 224),
        "pen_ink": "steel_nib_carbon_synthetic",
        "writing_quality": "legible_neat",
        "period": "hamidian_1876_1908_synthetic",
        "region": "rumelia_synthetic",
    },
    {
        "writer_id": "writer_synth_04",
        "font_file": "arial.ttf",
        "slant_shear": 0.08,
        "stroke_mode": "thicken",
        "stroke_strength": 0.26,
        "wave_amp_px": 2.4,
        "ink_rgb": (58, 44, 34),
        "paper_rgb": (228, 215, 190),
        "pen_ink": "reed_pen_faded_brown_synthetic",
        "writing_quality": "hurried_dense",
        "period": "early_19th_c_synthetic",
        "region": "istanbul_synthetic",
    },
    {
        "writer_id": "writer_synth_05",
        "font_file": "segoeui.ttf",
        "slant_shear": -0.06,
        "stroke_mode": "thin",
        "stroke_strength": 0.20,
        "wave_amp_px": 1.8,
        "ink_rgb": (40, 34, 30),
        "paper_rgb": (238, 230, 210),
        "pen_ink": "kamis_kalem_iron_gall_synthetic",
        "writing_quality": "moderate_cursive",
        "period": "tanzimat_1839_1876_synthetic",
        "region": "anatolia_synthetic",
    },
    {
        "writer_id": "writer_synth_06",
        "font_file": "timesbd.ttf",
        "slant_shear": 0.03,
        "stroke_mode": "thicken",
        "stroke_strength": 0.18,
        "wave_amp_px": 2.0,
        "ink_rgb": (32, 24, 20),
        "paper_rgb": (231, 219, 195),
        "pen_ink": "thick_kamis_soot_ink_synthetic",
        "writing_quality": "moderate_cursive",
        "period": "hamidian_1876_1908_synthetic",
        "region": "rumelia_synthetic",
    },
    {
        "writer_id": "writer_synth_07",
        "font_file": "calibrib.ttf",
        "slant_shear": -0.08,
        "stroke_mode": "neutral",
        "stroke_strength": 0.0,
        "wave_amp_px": 2.5,
        "ink_rgb": (54, 42, 32),
        "paper_rgb": (226, 214, 188),
        "pen_ink": "reed_pen_faded_brown_synthetic",
        "writing_quality": "hurried_dense",
        "period": "early_19th_c_synthetic",
        "region": "istanbul_synthetic",
    },
    {
        "writer_id": "writer_synth_08",
        "font_file": "tahomabd.ttf",
        "slant_shear": 0.05,
        "stroke_mode": "thin",
        "stroke_strength": 0.14,
        "wave_amp_px": 1.4,
        "ink_rgb": (26, 24, 22),
        "paper_rgb": (242, 236, 220),
        "pen_ink": "steel_nib_carbon_synthetic",
        "writing_quality": "legible_neat",
        "period": "tanzimat_1839_1876_synthetic",
        "region": "anatolia_synthetic",
    },
    {
        "writer_id": "writer_synth_09",
        "font_file": "arialbd.ttf",
        "slant_shear": -0.03,
        "stroke_mode": "thicken",
        "stroke_strength": 0.20,
        "wave_amp_px": 2.2,
        "ink_rgb": (44, 34, 26),
        "paper_rgb": (235, 224, 201),
        "pen_ink": "kamis_kalem_sepia_synthetic",
        "writing_quality": "moderate_cursive",
        "period": "hamidian_1876_1908_synthetic",
        "region": "rumelia_synthetic",
    },
    {
        "writer_id": "writer_synth_10",
        "font_file": "segoeuib.ttf",
        "slant_shear": 0.07,
        "stroke_mode": "thin",
        "stroke_strength": 0.18,
        "wave_amp_px": 2.3,
        "ink_rgb": (62, 48, 38),
        "paper_rgb": (229, 217, 192),
        "pen_ink": "reed_pen_faded_brown_synthetic",
        "writing_quality": "hurried_dense",
        "period": "early_19th_c_synthetic",
        "region": "istanbul_synthetic",
    },
    {
        "writer_id": "writer_synth_11",
        "font_file": "micross.ttf",
        "slant_shear": -0.05,
        "stroke_mode": "neutral",
        "stroke_strength": 0.0,
        "wave_amp_px": 1.5,
        "ink_rgb": (34, 28, 24),
        "paper_rgb": (241, 234, 218),
        "pen_ink": "kamis_kalem_iron_gall_synthetic",
        "writing_quality": "legible_neat",
        "period": "tanzimat_1839_1876_synthetic",
        "region": "anatolia_synthetic",
    },
    {
        "writer_id": "writer_synth_12",
        "font_file": "cour.ttf",
        "slant_shear": 0.04,
        "stroke_mode": "thicken",
        "stroke_strength": 0.24,
        "wave_amp_px": 2.0,
        "ink_rgb": (50, 38, 30),
        "paper_rgb": (232, 221, 198),
        "pen_ink": "thick_kamis_soot_ink_synthetic",
        "writing_quality": "moderate_cursive",
        "period": "hamidian_1876_1908_synthetic",
        "region": "rumelia_synthetic",
    },
)

_SYNTHETIC_DOC_TYPES: tuple[str, ...] = ("mektup", "arzuhal", "defter_kaydi", "tezkire")

_HTR_EPISTOLARY_OPENINGS: tuple[str, ...] = (
    "مَعْرُوضِ چَاكَرِ كَمِينَه لَرِيدُرْ كِہ",
    "سَعَادَتْلُو أَفَنْدِمْ حَضْرَتْلَرِى",
    "عَرْضُحَالِ عَبِيدَانَمْدُرْ كِہ",
    "تَذْكِرَۀ رَسْمِيَّہ وَ مَعْرُوضَاتْ",
    "دَفْتَرِ قُيُودَاتِ عُمُومِيَّہ",
    "مَكْتُوبِ خُصُوصِى وَ تَحْرِيرَاتْ",
)

_HTR_PHRASES: tuple[str, ...] = (
    "حَالِ حَاضِرْدَہ اِشْعَارْ اُولُنْدِى",
    "بَا أَمْرِ عَالِى قَيِدْ قِلِنْدِى",
    "پَاشَا حَضْرَتْلَرِينِڭْ مَژْدَہسِى",
    "چَشْمَہ وَ مَكْتَبْ تَعْمِيرِى",
    "گُوزَلْ خَطْ اِيلَہ تَحْرِيرْ اِيدِلْدِى",
    "دَڭِزْ قِیِیسِنْدَہ وِلاَيَتْ دَفْتَرِى",
    "ژُورْنَالْ وَ خَزِینَۂ خَاصَّہ",
    "مُحَرَّرْ وَ مُصَحَّحْ نُسْخَہ",
)

_HTR_ABBREV_CLOSINGS: tuple[str, ...] = (
    "فِـي ١٥ رَبِيعُ الْأَوَّلْ اهـ.",
    "تَمَّتِ الرِّسَالَہ الخ!",
    "صَـ ١٢، جِلدْ ٢ اهـ.",
    "عَلٰى أُصُولِ الْقَلَمْ الخ.",
    "نُومْرُو ٤٨ – ٢٥٪ اهـ.",
    "بِتَارِيخِ ۱۳۲۴ / 1906.",
)

# Anchors covering 100% (112/112) of ottoman_arabic_htr_v1.json (each <= 68 chars, NO '٭' U+066D; includes ٮ ٯ ں).
_HTR_RARE_ANCHORS_FULL: tuple[str, ...] = (
    "پَاشَا چَشْمَہسِی، گُوزَلْ مَکْتَبْ وَ ژُورْنَالْ مَژْدَہ.",
    "دَوْلَتِ عَلِیَّهٔ عُثْمَانِیَّه مَعْنٰی وَ دَعْوٰی رَحْمٰنِ الخ.",
    "خَزِینَۀ خَاصَّہ: کِتَابْ و كُتُبْخَانَہ، دَڭِزْ سِزِڭْ قَلَمْ اهـ!",
    "بِیَانْ جُمْلَہ و مَثَلاً «مِرْآتْ» أَوْ 'أَصْلْ' وَ \"فَرْعْ\" – بُو.",
    "فُؤَادْ پَاشَا؛ إِسْتَانْبُولْ و بَئْضْ و قَارِئٍ و أُورُوپَا؟ نَعَمْ!",
    "صَحِیفَہ [١٢٨٦ / 1869] و [۱۳۲۴ / 1908] ہ نِشَانِہ و هھ مَثَلِی.",
    "ضَبْطْ، ظَاهِرْ، طُوغْرِی، غَایَتْ، ثَابِتْ، ذَاتْ، شَرِیفْ، صَافِی.",
    "عَلٰی أُصُولِ السَّلَفِ، سَلْمَى و مَدْرَسَةٌ و حُكُومَةُ الـقَـلَـمِ.",
    "نِسْبَتِ تَحْصِیلْ ٩٨٪ (0123456789) - ٠١٢٣٤٥٦٧٨٩ / ۰۱۲۳۴۵۶۷۸۹.",
    "رُمُوزِ تَشْکِیلْ: لـٓ و لـٔ و لـٕ؛ جِلدْ ١، صَـ ٢٥، اَثَرْ ء اهـ!",
    "مُقَابَلَہ و مُحَاکَمَہ: اِیشْبُو وَرَقْ تَمَاماً, مَعْلُومْ دِگِلْ!",
    "رَسْمِ نَاقِصْ (ٮ ٯ ں): نُقْطَہسِزْ حَرْفْ مِثَالِی فِي ١٤ صَـ اهـ.",
)

_EASTERN_TRANS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
_EXTENDED_TRANS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


@dataclass(frozen=True)
class SyntheticHTRExperimentArtifacts:
    """Paths and counts produced by ``prepare_ottoman_htr_synthetic_experiment``."""

    output_dir: Path
    source_registry_path: Path
    document_metadata_path: Path
    line_metadata_path: Path
    manifest_path: Path
    padded_manifest_path: Path
    writer_split_audit_path: Path
    writer_count: int
    document_count: int
    page_count: int
    line_count: int
    split_line_counts: dict[str, int]


def verify_ottoman_htr_font_coverage(
    charset: CharacterSet,
    fonts: tuple[str, ...] = _VERIFIED_OTTOMAN_HTR_FONTS,
) -> None:
    """Assert 100% glyph coverage for every non-space character in ``ottoman_arabic_htr_v1``."""
    non_space = [ch for ch in charset.characters if ch != " "]
    for font_name in fonts:
        font_path = resolve_arabic_font_path(font_name)
        font_obj = pymupdf.Font(fontfile=str(font_path))
        missing = [f"{ch}(U+{ord(ch):04X})" for ch in non_space if font_obj.has_glyph(ord(ch)) == 0]
        if missing:
            raise RuntimeError(
                f"Font '{font_name}' ({font_path}) is missing {len(missing)} glyph(s) required for "
                f"ottoman_arabic_htr_v1: {missing}."
            )


def _apply_baseline_wave(
    arr: np.ndarray,
    *,
    amplitude_px: float,
    phase: float,
    freq_cycles: float,
    fill_value: int = 255,
) -> np.ndarray:
    """Apply a gentle sinusoidal baseline wave per column in pure NumPy."""
    if amplitude_px <= 1e-6:
        return arr
    h, w = arr.shape[:2]
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    dy = amplitude_px * np.sin((2.0 * np.pi * freq_cycles * xx / max(1.0, float(w))) + phase)
    src_y = np.clip(yy + dy, 0.0, h - 1.0)
    y0 = np.floor(src_y).astype(np.intp)
    y1 = np.minimum(y0 + 1, h - 1)
    wy = src_y - y0
    arr_f = arr.astype(np.float64)
    if arr.ndim == 2:
        interp = (1.0 - wy) * arr_f[y0, xx.astype(np.intp)] + wy * arr_f[y1, xx.astype(np.intp)]
        return np.ascontiguousarray(round_clip_uint8(interp))
    wy3 = wy[:, :, None]
    interp = (1.0 - wy3) * arr_f[y0, xx.astype(np.intp)] + wy3 * arr_f[y1, xx.astype(np.intp)]
    _ = fill_value
    return np.ascontiguousarray(round_clip_uint8(interp))


def _render_pseudo_handwritten_page(
    *,
    lines: list[str],
    legibilities: list[str],
    writer_profile: dict[str, Any],
    seed: int,
    page_width: int = 1600,
    page_height: int = 1080,
) -> tuple[np.ndarray, list[BoundingBox]]:
    """Render upright RTL pseudo-handwritten lines with writer-specific slant, nib stroke, and wave."""
    rng = np.random.default_rng(seed)
    paper_rgb = np.array(writer_profile["paper_rgb"], dtype=np.float32)
    ink_rgb = np.array(writer_profile["ink_rgb"], dtype=np.float32)

    page_arr = np.empty((page_height, page_width, 3), dtype=np.uint8)
    page_arr[:, :, 0] = int(paper_rgb[0])
    page_arr[:, :, 1] = int(paper_rgb[1])
    page_arr[:, :, 2] = int(paper_rgb[2])

    # Soft paper grain + faint horizontal guide rule lines like an Ottoman defter/letter sheet.
    work = page_arr.astype(np.float32)
    work += rng.normal(0.0, 1.8, size=work.shape).astype(np.float32)

    bboxes: list[BoundingBox] = []
    y_cursor = 46
    y_step = 98
    right_margin = 68

    for idx, (text, leg) in enumerate(zip(lines, legibilities)):
        font_pt = 21.0 if leg == "clear" else (20.0 if leg == "partly_legible" else 19.2)
        insp = render_rtl_line_with_harfbuzz(
            text,
            font_file=str(writer_profile["font_file"]),
            font_size_pt=font_pt,
            dpi=144,
            bg_rgb=(255, 255, 255),
            ink_rgb=(0, 0, 0),
            pad_x=14,
            pad_y=12,
        )
        gray = insp.image_rgb.mean(axis=2).astype(np.uint8)

        # Writer-specific slant + subtle per-line jitter.
        shear = float(writer_profile["slant_shear"]) + float(rng.uniform(-0.02, 0.02))
        shear = max(-0.12, min(0.12, shear))
        gray = apply_slant_shear(gray, shear, fill_value=255)

        # Writer-specific pen nib thickness.
        s_mode = str(writer_profile["stroke_mode"])
        s_str = float(writer_profile["stroke_strength"])
        if s_mode in ("thicken", "thin") and s_str > 0.0:
            gray = apply_stroke_width_variation(gray, mode=s_mode, strength=min(0.32, s_str))

        # Writer-specific baseline wave (slightly stronger on difficult lines, never clipping dots).
        amp = float(writer_profile["wave_amp_px"]) * (1.25 if leg == "difficult" else 1.0)
        gray = _apply_baseline_wave(
            gray,
            amplitude_px=amp,
            phase=float(rng.uniform(0.0, 2.0 * np.pi)),
            freq_cycles=float(rng.uniform(1.2, 2.5)),
        )

        alpha = np.clip((255.0 - gray.astype(np.float32)) / 255.0, 0.0, 1.0)
        if leg == "difficult":
            alpha *= float(rng.uniform(0.76, 0.88))
        elif leg == "partly_legible":
            alpha *= float(rng.uniform(0.86, 0.94))

        ch, cw = alpha.shape
        x1 = page_width - right_margin - int(rng.integers(-6, 10))
        x0 = max(24, x1 - cw)
        if x0 + cw > page_width:
            x0 = page_width - cw
        y0 = y_cursor + int(rng.integers(-3, 4))
        y1 = min(page_height - 8, y0 + ch)
        paste_h = y1 - y0
        paste_w = min(cw, page_width - x0)

        crop_a = alpha[:paste_h, :paste_w, None]
        patch = work[y0:y1, x0 : x0 + paste_w]
        work[y0:y1, x0 : x0 + paste_w] = patch * (1.0 - crop_a) + ink_rgb.reshape(1, 1, 3) * crop_a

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

    # Mild optical blur + scan grain on final RGB page (preserving dots).
    blurred_ch = [
        gaussian_blur(round_clip_uint8(work[:, :, c]), kernel_size=3, sigma=0.45, border_mode=BorderMode.REFLECT).data.astype(np.float32)
        for c in range(3)
    ]
    out_arr = np.stack(blurred_ch, axis=2) + rng.normal(0.0, 2.5, size=work.shape)
    return np.ascontiguousarray(round_clip_uint8(out_arr)), bboxes


def _generate_htr_document_lines(
    *,
    num_lines: int,
    doc_idx: int,
    seed: int,
    charset: CharacterSet,
    seen_global: set[str],
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed + doc_idx * 521)
    rows: list[dict[str, Any]] = []

    def _accept_candidate(
        raw_text: str,
        *,
        legibility: str,
        confidence: str,
        has_abbrev: bool,
    ) -> bool:
        nfc = unicodedata.normalize("NFC", raw_text)
        if nfc in seen_global or len(nfc) > 78 or "٭" in nfc:
            return False
        audit = audit_ottoman_orthography_and_encoding(nfc, declared_language_code="ota")
        if not audit["is_nfc"] or audit["has_heh_goal_hamza_trap"] or audit["contains_latin_alphabetic_chars"]:
            return False
        charset.encode(nfc, profile_id="ottoman_handwritten", reject_special_tokens=True)
        seen_global.add(nfc)
        has_marks = any(ch in ARABIC_HARAKAT_MARKS for ch in nfc)
        rows.append(
            {
                "text": nfc,
                "diacritics_status": DiacriticsStatus.PARTIAL if has_marks else DiacriticsStatus.ABSENT,
                "legibility": legibility,
                "transcription_confidence": confidence,
                "contains_abbreviation": has_abbrev,
                "contains_insertion": False,
                "contains_deletion": False,
                "ambiguity_notes": (
                    "Synthetic partly/difficult legibility stress sample (reduced ink alpha & baseline wave)."
                    if legibility != "clear"
                    else ""
                ),
                "reviewer_ambiguity_flag": legibility == "difficult",
            }
        )
        return True

    # Inject rotating rare anchors covering 100% (112/112) of ottoman_arabic_htr_v1 in train.
    for a_off in range(min(6, num_lines)):
        anchor = _HTR_RARE_ANCHORS_FULL[(doc_idx * 6 + a_off) % len(_HTR_RARE_ANCHORS_FULL)]
        for suffix in ("", f" ({doc_idx + 1})", f" [{doc_idx + 1}]", f" - {doc_idx + 1}"):
            if _accept_candidate(
                anchor + suffix,
                legibility="clear",
                confidence="high",
                has_abbrev=("اهـ" in anchor or "الخ" in anchor or "صَـ" in anchor),
            ):
                break

    step = 0
    while len(rows) < num_lines:
        opening = _HTR_EPISTOLARY_OPENINGS[(doc_idx + step) % len(_HTR_EPISTOLARY_OPENINGS)]
        phrase = _HTR_PHRASES[(doc_idx * 3 + step) % len(_HTR_PHRASES)]
        closing = _HTR_ABBREV_CLOSINGS[(doc_idx * 5 + step) % len(_HTR_ABBREV_CLOSINGS)]
        yr_h = str(1280 + ((doc_idx * 7 + step) % 45)).translate(_EXTENDED_TRANS)
        yr_e = str(1280 + ((doc_idx * 7 + step) % 45)).translate(_EASTERN_TRANS)

        mode = (doc_idx + step) % 5
        if mode == 0:
            raw_v = f"{opening} {phrase}"
        elif mode == 1:
            raw_v = f"{phrase} {closing}"
        elif mode == 2:
            raw_v = f"{opening} ({yr_h})"
        elif mode == 3:
            raw_v = f"{phrase}، بِتَارِيخِ {yr_e} اهـ."
        else:
            raw_v = f"{phrase} – مَعَ الْاِحْتِرَامْ الخ."

        if (doc_idx + step) % 3 == 1:
            raw_v = strip_arabic_diacritics(raw_v)

        leg_mod = (doc_idx + step) % 6
        if leg_mod == 5:
            leg, conf = "difficult", "medium"
        elif leg_mod in (3, 4):
            leg, conf = "partly_legible", "medium"
        else:
            leg, conf = "clear", "high"

        has_abbrev = ("اهـ" in raw_v) or ("الخ" in raw_v) or ("صَـ" in raw_v)
        step += 1
        _accept_candidate(raw_v, legibility=leg, confidence=conf, has_abbrev=has_abbrev)

    _ = rng
    return rows[:num_lines]


def _build_padded_crops_manifest(
    *,
    manifest: dict[str, Any],
    out_root: Path,
    pad_x: int = 16,
    pad_y: int = 6,
) -> Path:
    """Create a sibling manifest with horizontal/vertical context padding added to each crop."""
    from hashlib import sha256

    crops_pad_dir = out_root / "crops_pad16"
    crops_pad_dir.mkdir(parents=True, exist_ok=True)
    padded_manifest = json.loads(json.dumps(manifest))

    for split_name in ("train", "val", "test"):
        for entry in padded_manifest["splits"][split_name]:
            page_path = (out_root / entry["page_image_rel_path"]).resolve()
            with Image.open(page_path) as pg_img:
                pw, ph = pg_img.size
                bb = entry["bbox"]
                x0 = max(0, int(bb["x_min"]) - pad_x)
                y0 = max(0, int(bb["y_min"]) - pad_y)
                x1 = min(pw, int(bb["x_max"]) + pad_x)
                y1 = min(ph, int(bb["y_max"]) + pad_y)
                cropped = pg_img.crop((x0, y0, x1, y1))
                rel_crop = f"crops_pad16/{entry['page_id']}_{entry['line_id']}.png"
                dst_crop = (out_root / rel_crop).resolve()
                cropped.save(dst_crop, format="PNG")
            entry["crop_rel_path"] = rel_crop
            entry["crop_sha256"] = compute_file_sha256(dst_crop)
            entry["bbox"] = {
                "x_min": x0,
                "y_min": y0,
                "x_max": x1,
                "y_max": y1,
                "coordinate_frame": "original_page",
            }

    core = {
        k: v
        for k, v in padded_manifest.items()
        if k not in ("created_at_utc", "manifest_content_sha256")
    }
    padded_manifest["dataset_version"] = f"{manifest['dataset_version']}_pad16"
    core["dataset_version"] = padded_manifest["dataset_version"]
    padded_manifest["manifest_content_sha256"] = sha256(
        json.dumps(core, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    validate_dataset_split_manifest(padded_manifest)
    return save_split_manifest(
        padded_manifest, out_root / "manifests" / "ottoman_htr_synth_pad16_v0.1.0.json"
    )


def prepare_ottoman_htr_synthetic_experiment(
    output_dir: str | Path,
    *,
    num_writers: int = 12,
    docs_per_writer: int = 2,
    pages_per_document: int = 2,
    lines_per_page: int = 10,
    seed: int = 42,
) -> SyntheticHTRExperimentArtifacts:
    """Build a clearly labeled 12-writer synthetic pseudo-handwriting Ottoman corpus (pipeline validation ONLY)."""
    if num_writers < 3:
        raise ValueError("num_writers must be >= 3 to populate writer-disjoint train/val/test splits.")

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
        "src_synth_ota_htr_pipeline_001,ottoman_handwritten,synthetic_project_fixture,MIRAS Synthetic Pseudo-Handwriting Ottoman Corpus (Pipeline Validation Only),MIRAS OCR Project,Local Synthetic Pseudo-Handwriting Generator,1830-1908,ota,Arab,handwritten,unverified_ottoman_style,false,synth_ota_htr_pipe_001,local://synthetic/ottoman_handwritten/pipeline_validation,2026-12-08,approved,CC0-1.0,local_inspection;annotation;non_commercial_research_training,false,public_open,None required (MIRAS synthetic pipeline fixture),lead_reviewer_01,2026-12-08,Synthetic pseudo-handwriting corpus strictly for pipeline/writer-split validation; style_verified=false and NOT real Rik'a.",
        "src_ext_ota_htr_unreviewed_995,ottoman_handwritten,external_research_dataset_candidate,Unreviewed Ottoman Manuscript Candidate (Control),Unknown,Archive Candidate,1900,ota,Arab,handwritten,unverified_ottoman_style,false,ctrl_unrev_995,archive://candidate/ota_htr_995,2026-12-08,review_required,unverified_terms,local_inspection,false,local_research_only,Pending clearance,,,Governance control excluded automatically (review_required).",
        "src_private_manuscript_example_001,ottoman_handwritten,private_archive_example,Private Family Correspondence (Restricted Placeholder),Unknown,Private Collection,Early 20th Century,ota,Arab,handwritten,ottoman_rika,false,private_box_01_p01,archive://private_placeholder/box_01,2026-12-08,restricted,private_collection_no_permission,none,true,private_access_controlled,Do not train or redistribute,lead_reviewer_01,2026-12-08,Restricted private manuscript control excluded automatically.",
        "src_control_ar_ruqah_994,ar_handwritten,synthetic_project_fixture,MIRAS Arabic Ruqah Separation Control,MIRAS OCR Project,Local Control Fixture,1900,ar,Arab,handwritten,ar_ruqah,true,ctrl_ar_ruqah_994,local://control/ar_handwritten/994,2026-12-08,approved,CC0-1.0,local_inspection;annotation;non_commercial_research_training,false,public_open,None required (control fixture),lead_reviewer_01,2026-12-08,Approved Arabic Ruqah control proving Rik'a != Ruq'ah isolation.",
        "src_control_ota_print_993,ottoman_print,synthetic_project_fixture,MIRAS Ottoman Print OCR Isolation Control,MIRAS OCR Project,Local Control Fixture,1905,ota,Arab,printed,nesih_print,true,ctrl_ota_print_993,local://control/ottoman_print/993,2026-12-08,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (control fixture),lead_reviewer_01,2026-12-08,Approved Ottoman matbu control proving printed-OCR vs handwritten-HTR isolation.",
    ]
    registry_path = out_root / "experiment_source_registry.csv"
    registry_path.write_text("\n".join(reg_rows) + "\n", encoding="utf-8")

    from src.model.charset import CharacterSet

    prof_reg = ProfileRegistry.from_yaml_file()
    htr_spec = prof_reg.get("ottoman_handwritten", allow_aliases=False)
    ar_htr_spec = prof_reg.get("ar_handwritten", allow_aliases=False)
    ota_print_spec = prof_reg.get("ottoman_print", allow_aliases=False)
    charset = CharacterSet.for_profile("ottoman_handwritten", registry=prof_reg)
    verify_ottoman_htr_font_coverage(charset)
    src_reg = SourceRegistry.from_csv(registry_path, profile_registry=prof_reg)

    page_docs: list[PageAnnotationDocument] = []
    page_dhashes: dict[str, str] = {}
    doc_meta: dict[str, dict[str, Any]] = {}
    line_meta_map: dict[str, dict[str, Any]] = {}
    seen_global: set[str] = set()
    doc_counter = 0

    for w_idx in range(num_writers):
        w_prof = _SYNTHETIC_WRITER_PROFILES[w_idx % len(_SYNTHETIC_WRITER_PROFILES)]
        writer_id = f"writer_synth_{w_idx + 1:02d}"

        for d_sub in range(docs_per_writer):
            doc_counter += 1
            doc_id = f"doc_ota_htr_synth_{doc_counter:03d}"
            doc_type = _SYNTHETIC_DOC_TYPES[(doc_counter - 1) % len(_SYNTHETIC_DOC_TYPES)]

            doc_meta[doc_id] = {
                "document_id": doc_id,
                "source_id": "src_synth_ota_htr_pipeline_001",
                "profile_id": "ottoman_handwritten",
                "language_code": "ota",
                "script_code": "Arab",
                "writer_id": writer_id,
                "writer_identity_confidence": "verified_by_source",
                "period": str(w_prof["period"]),
                "region": str(w_prof["region"]),
                "document_type": doc_type,
                "pen_ink": str(w_prof["pen_ink"]),
                "writing_quality": str(w_prof["writing_quality"]),
                "known_style": "unverified_ottoman_style",
                "style_verified": False,
                "contains_personal_data": False,
                "access_control_policy": "public_open",
                "transcription_policy_id": "ottoman_htr_diplomatic_v1",
                "font_file": str(w_prof["font_file"]),
                "experiment_kind": SYNTHETIC_HTR_EXPERIMENT_KIND,
                "notes": "Synthetic pseudo-handwriting pipeline-validation document; NOT real Ottoman Rik'a.",
            }

            doc_lines = _generate_htr_document_lines(
                num_lines=pages_per_document * lines_per_page,
                doc_idx=doc_counter - 1,
                seed=seed,
                charset=charset,
                seen_global=seen_global,
            )

            for p_idx in range(pages_per_document):
                page_id = f"page_ota_htr_synth_{doc_counter:03d}_p{p_idx + 1:02d}"
                chunk = doc_lines[p_idx * lines_per_page : (p_idx + 1) * lines_per_page]
                page_texts = [item["text"] for item in chunk]
                page_legs = [item["legibility"] for item in chunk]

                rgb_arr, bboxes = _render_pseudo_handwritten_page(
                    lines=page_texts,
                    legibilities=page_legs,
                    writer_profile=w_prof,
                    seed=seed + doc_counter * 100 + p_idx,
                )

                page_path = (pages_dir / f"{doc_id}_p{p_idx + 1:02d}.png").resolve()
                Image.fromarray(rgb_arr, mode="RGB").save(page_path, format="PNG")
                page_sha = compute_file_sha256(page_path)
                page_dhashes[page_id] = compute_page_dhash(rgb_arr)

                ann_lines: list[LineAnnotationRecord] = []
                for l_idx, (item, bbox) in enumerate(zip(chunk, bboxes)):
                    txt = item["text"]
                    norm, srch, toks, has_unc = build_derived_texts_for_line(
                        txt,
                        profile_id=htr_spec.profile_id,
                        normalization_policy_id=htr_spec.normalization_policy_id,
                        annotation_type=AnnotationType.TEXT_LINE,
                    )
                    line_id = f"line_{l_idx + 1:04d}"
                    events = (
                        AuditEvent(
                            event_id=f"evt_{page_id}_{l_idx}_1",
                            timestamp_utc="2026-12-08T00:00:00+00:00",
                            actor_id="annotator_ota_htr_synth",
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
                            actor_id="paleographer_synth_reviewer",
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
                            diacritics_status=item["diacritics_status"],
                            special_tokens_used=toks,
                            has_uncertainty=has_unc,
                            uncertainty_notes="",
                            annotator_id="annotator_ota_htr_synth",
                            annotated_at_utc="2026-12-08T00:00:00+00:00",
                            review_status=ReviewStatus.ACCEPTED,
                            reviewer_id="paleographer_synth_reviewer",
                            reviewed_at_utc="2026-12-08T00:01:00+00:00",
                            audit_trail=events,
                        )
                    )
                    line_meta_map[f"{page_id}::{line_id}"] = {
                        "page_id": page_id,
                        "line_id": line_id,
                        "document_id": doc_id,
                        "legibility": item["legibility"],
                        "transcription_confidence": item["transcription_confidence"],
                        "contains_abbreviation": item["contains_abbreviation"],
                        "contains_insertion": item["contains_insertion"],
                        "contains_deletion": item["contains_deletion"],
                        "ambiguity_notes": item["ambiguity_notes"],
                        "reviewer_ambiguity_flag": item["reviewer_ambiguity_flag"],
                    }

                rel_page_path = page_path.relative_to(out_root).as_posix()
                doc_obj = PageAnnotationDocument(
                    schema_version="p04_page_annotations_v1",
                    saved_at_utc="2026-12-08T00:02:00+00:00",
                    source_id="src_synth_ota_htr_pipeline_001",
                    document_id=doc_id,
                    page_id=page_id,
                    page_index=0,
                    page_image_rel_path=rel_page_path,
                    page_image_sha256=page_sha,
                    page_width=int(rgb_arr.shape[1]),
                    page_height=int(rgb_arr.shape[0]),
                    profile_id=htr_spec.profile_id,
                    language_code=htr_spec.language_code,
                    script_code=htr_spec.script_code,
                    reading_direction=htr_spec.reading_direction,
                    text_modality=htr_spec.text_modality,
                    handwriting_style="unverified_ottoman_style",
                    writer_id=writer_id,
                    normalization_policy_id=htr_spec.normalization_policy_id,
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

    # Governance & Isolation Controls (7 controls excluded deterministically by splitter):
    def _build_control_page(
        *,
        ctrl_doc_id: str,
        ctrl_page_id: str,
        ctrl_source_id: str,
        ctrl_spec: Any,
        ctrl_text: str,
        handwriting_style: str | None,
        writer_id: str | None,
        review_status: ReviewStatus,
        ann_type: AnnotationType = AnnotationType.TEXT_LINE,
        seed_offset: int,
    ) -> PageAnnotationDocument:
        arr, boxes = _render_pseudo_handwritten_page(
            lines=[ctrl_text if ctrl_text else "مثال"],
            legibilities=["clear"],
            writer_profile=_SYNTHETIC_WRITER_PROFILES[0],
            seed=seed + seed_offset,
            page_height=180,
        )
        p_path = (pages_dir / f"{ctrl_doc_id}_p01.png").resolve()
        Image.fromarray(arr, mode="RGB").save(p_path, format="PNG")
        p_sha = compute_file_sha256(p_path)
        norm, srch, toks, unc = build_derived_texts_for_line(
            ctrl_text,
            profile_id=ctrl_spec.profile_id,
            normalization_policy_id=ctrl_spec.normalization_policy_id,
            annotation_type=ann_type,
        )
        ev_list: list[AuditEvent] = [
            AuditEvent(
                event_id=f"evt_{ctrl_page_id}_1",
                timestamp_utc="2026-12-08T00:00:00+00:00",
                actor_id="annotator_ota_htr_synth",
                actor_role=ActorRole.ANNOTATOR,
                action=AuditAction.CREATED,
                previous_text_raw=None,
                new_text_raw=ctrl_text,
                previous_bbox=None,
                new_bbox=boxes[0],
                previous_review_status=None,
                new_review_status=ReviewStatus.PENDING_REVIEW,
            )
        ]
        rev_id = None
        rev_ts = None
        if review_status == ReviewStatus.ACCEPTED:
            rev_id = "paleographer_synth_reviewer"
            rev_ts = "2026-12-08T00:01:00+00:00"
            ev_list.append(
                AuditEvent(
                    event_id=f"evt_{ctrl_page_id}_2",
                    timestamp_utc=rev_ts,
                    actor_id=rev_id,
                    actor_role=ActorRole.REVIEWER,
                    action=AuditAction.ACCEPTED,
                    previous_text_raw=ctrl_text,
                    new_text_raw=ctrl_text,
                    previous_bbox=boxes[0],
                    new_bbox=boxes[0],
                    previous_review_status=ReviewStatus.PENDING_REVIEW,
                    new_review_status=ReviewStatus.ACCEPTED,
                )
            )
        page_dhashes[ctrl_page_id] = compute_page_dhash(arr)
        return PageAnnotationDocument(
            schema_version="p04_page_annotations_v1",
            saved_at_utc="2026-12-08T00:02:00+00:00",
            source_id=ctrl_source_id,
            document_id=ctrl_doc_id,
            page_id=ctrl_page_id,
            page_index=0,
            page_image_rel_path=p_path.relative_to(out_root).as_posix(),
            page_image_sha256=p_sha,
            page_width=int(arr.shape[1]),
            page_height=int(arr.shape[0]),
            profile_id=ctrl_spec.profile_id,
            language_code=ctrl_spec.language_code,
            script_code=ctrl_spec.script_code,
            reading_direction=ctrl_spec.reading_direction,
            text_modality=ctrl_spec.text_modality,
            handwriting_style=handwriting_style,
            writer_id=writer_id,
            normalization_policy_id=ctrl_spec.normalization_policy_id,
            lines=(
                LineAnnotationRecord(
                    line_id="line_0001",
                    order_index=0,
                    stream=StreamKind.PRIMARY,
                    region_id=None,
                    annotation_type=ann_type,
                    bbox=boxes[0],
                    polygon=None,
                    crop_rel_path=None,
                    crop_sha256=None,
                    text_raw=ctrl_text,
                    text_normalized=norm,
                    text_search=srch,
                    diacritics_status=DiacriticsStatus.ABSENT,
                    special_tokens_used=toks,
                    has_uncertainty=unc,
                    uncertainty_notes="",
                    annotator_id="annotator_ota_htr_synth",
                    annotated_at_utc="2026-12-08T00:00:00+00:00",
                    review_status=review_status,
                    reviewer_id=rev_id,
                    reviewed_at_utc=rev_ts,
                    audit_trail=tuple(ev_list),
                ),
            ),
        )

    control_specs = [
        ("doc_ctrl_restricted_991", "page_ctrl_restricted_991", "src_private_manuscript_example_001", htr_spec, "مکتوب خصوصی", "ottoman_rika", "writer_priv_991", ReviewStatus.ACCEPTED, AnnotationType.TEXT_LINE, 9101),
        ("doc_ctrl_unreviewed_992", "page_ctrl_unreviewed_992", "src_ext_ota_htr_unreviewed_995", htr_spec, "سطر غير مراجع", "unverified_ottoman_style", "writer_unrev_992", ReviewStatus.ACCEPTED, AnnotationType.TEXT_LINE, 9102),
        ("doc_ctrl_ar_ruqah_993", "page_ctrl_ar_ruqah_993", "src_control_ar_ruqah_994", ar_htr_spec, "مكتوب بالرقعة العربية", "ar_ruqah", "writer_ar_993", ReviewStatus.ACCEPTED, AnnotationType.TEXT_LINE, 9103),
        ("doc_ctrl_ota_print_994", "page_ctrl_ota_print_994", "src_control_ota_print_993", ota_print_spec, "مكتوب مطبوع عثمانى", None, None, ReviewStatus.ACCEPTED, AnnotationType.TEXT_LINE, 9104),
        ("doc_ctrl_pending_995", "page_ctrl_pending_995", "src_synth_ota_htr_pipeline_001", htr_spec, "قيد المراجعة", "unverified_ottoman_style", "writer_pend_995", ReviewStatus.PENDING_REVIEW, AnnotationType.TEXT_LINE, 9105),
        ("doc_ctrl_illegible_996", "page_ctrl_illegible_996", "src_synth_ota_htr_pipeline_001", htr_spec, "باب [[ILLEGIBLE]] الاول", "unverified_ottoman_style", "writer_ill_996", ReviewStatus.ACCEPTED, AnnotationType.TEXT_LINE, 9106),
        ("doc_ctrl_insertion_997", "page_ctrl_insertion_997", "src_synth_ota_htr_pipeline_001", htr_spec, "فی یوم [[INSERTION:مؤرخاً]] سنہ", "unverified_ottoman_style", "writer_ins_997", ReviewStatus.ACCEPTED, AnnotationType.TEXT_LINE, 9107),
    ]
    for c_doc, c_pg, c_src, c_spec, c_txt, c_style, c_wid, c_rev, c_ann, c_seed in control_specs:
        doc_obj = _build_control_page(
            ctrl_doc_id=c_doc,
            ctrl_page_id=c_pg,
            ctrl_source_id=c_src,
            ctrl_spec=c_spec,
            ctrl_text=c_txt,
            handwriting_style=c_style,
            writer_id=c_wid,
            review_status=c_rev,
            ann_type=c_ann,
            seed_offset=c_seed,
        )
        saved_ctrl, _ = save_page_annotations(
            doc_obj,
            annotations_dir / f"{c_pg}.annotations.json",
            source_image_path=(out_root / doc_obj.page_image_rel_path),
            export_crops_dir=crops_dir,
            relative_to_dir=out_root,
        )
        page_docs.append(saved_ctrl)

    doc_meta_payload: dict[str, Any] = {
        "schema_version": OTTOMAN_HTR_DOC_META_SCHEMA_VERSION,
        "profile_id": "ottoman_handwritten",
        "experiment_kind": SYNTHETIC_HTR_EXPERIMENT_KIND,
        "warning": SYNTHETIC_HTR_WARNING,
        "style_scope_decision": {
            "target_style": "unverified_ottoman_style",
            "terminology_note": (
                "Synthetic pseudo-handwriting pipeline validation only; Ottoman Rik'a ('ottoman_rika') "
                "and Arabic Ruq'ah ('ar_ruqah') remain strictly separated."
            ),
            "decision_status": "not_applicable_synthetic_pipeline_validation",
            "reviewer_id": None,
            "decision_date": None,
            "evidence_notes": (
                "Generated from typeset system fonts with slant/stroke/wave perturbations; "
                "real Ottoman HTR requires paleographic reviewer approval."
            ),
        },
        "documents": doc_meta,
    }
    htr_bundle = validate_ottoman_htr_document_metadata(doc_meta_payload)

    line_meta_payload: dict[str, Any] = {
        "schema_version": OTTOMAN_HTR_LINE_META_SCHEMA_VERSION,
        "profile_id": "ottoman_handwritten",
        "transcription_policy_id": "ottoman_htr_diplomatic_v1",
        "lines": line_meta_map,
    }
    validate_ottoman_htr_line_metadata(line_meta_payload)
    line_meta_path = out_root / "line_metadata.json"
    line_meta_path.write_text(json.dumps(line_meta_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest_path = manifests_dir / "ottoman_htr_synth_v0.1.0.json"
    audit_path = manifests_dir / "writer_split_audit.json"
    split_res = build_writer_aware_htr_splits(
        page_docs,
        src_reg,
        htr_bundle,
        dataset_version="ottoman_htr_synth_exp_v0.1.0",
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=seed,
        require_second_review=True,
        allowed_streams=("primary",),
        exclude_special_token_lines=True,
        allow_writer_seen=False,
        allow_synthetic_pipeline_validation=True,
        profile_registry=prof_reg,
        page_dhashes=page_dhashes,
        manifest_output_path=manifest_path,
        audit_output_path=audit_path,
    )

    split_by_doc: dict[str, str] = {}
    for s_name in ("train", "val", "test"):
        for entry in split_res.manifest["splits"][s_name]:
            split_by_doc[entry["document_id"]] = s_name
    for d_id, d_rec in doc_meta_payload["documents"].items():
        d_rec["split"] = split_by_doc.get(d_id, "excluded")
    validate_ottoman_htr_document_metadata(doc_meta_payload)
    doc_meta_path = out_root / "document_metadata.json"
    doc_meta_path.write_text(json.dumps(doc_meta_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    padded_manifest_path = _build_padded_crops_manifest(manifest=split_res.manifest, out_root=out_root)

    return SyntheticHTRExperimentArtifacts(
        output_dir=out_root,
        source_registry_path=registry_path,
        document_metadata_path=doc_meta_path,
        line_metadata_path=line_meta_path,
        manifest_path=manifest_path,
        padded_manifest_path=padded_manifest_path,
        writer_split_audit_path=audit_path,
        writer_count=num_writers,
        document_count=num_writers * docs_per_writer,
        page_count=num_writers * docs_per_writer * pages_per_document,
        line_count=split_res.manifest["summary"]["total_eligible_lines"],
        split_line_counts=dict(split_res.manifest["summary"]["split_line_counts"]),
    )
