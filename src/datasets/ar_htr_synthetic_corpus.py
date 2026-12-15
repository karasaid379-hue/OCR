"""Explicitly labeled synthetic multi-tradition Arabic pseudo-handwriting corpus builder (P11 pipeline validation ONLY)."""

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
from src.datasets.arabic_htr_audit import (
    ARABIC_HTR_DOC_META_SCHEMA_VERSION,
    ARABIC_HTR_LINE_META_SCHEMA_VERSION,
    audit_arabic_htr_text,
    validate_arabic_htr_document_metadata,
    validate_arabic_htr_line_metadata,
)
from src.datasets.augmentation import apply_slant_shear, apply_stroke_width_variation
from src.datasets.hashing import compute_page_dhash
from src.datasets.htr_writer_split import build_writer_aware_htr_splits
from src.datasets.profiles import ProfileRegistry
from src.datasets.source_registry import EXPECTED_CSV_COLUMNS, SourceRegistry
from src.image_processing.filters import gaussian_blur
from src.image_processing.models import BorderMode, round_clip_uint8
from src.ingestion.validators import compute_file_sha256
from src.layout_analysis.models import BoundingBox, CoordinateFrame, StreamKind
from src.unicode_text.arabic_unicode import ARABIC_HARAKAT_MARKS, strip_arabic_diacritics
from src.unicode_text.rtl_display import render_rtl_line_with_harfbuzz, resolve_arabic_font_path

if TYPE_CHECKING:
    from src.model.charset import CharacterSet

SYNTHETIC_AR_HTR_EXPERIMENT_KIND = "synthetic_pseudo_handwriting_pipeline_validation_not_real_htr"
SYNTHETIC_AR_HTR_WARNING = (
    "SYNTHETIC ARABIC PSEUDO-HANDWRITING PIPELINE VALIDATION ONLY: rendered from typeset system fonts with "
    "synthetic slant, baseline wave, and stroke perturbations. Does NOT represent real historical Arabic "
    "manuscript difficulty or real HTR accuracy."
)

# Verified 90/90 coverage fonts for ar_handwritten_v1.json (no unlicensed display fonts).
_VERIFIED_AR_HTR_FONTS: tuple[str, ...] = (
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

# 15 synthetic writer profiles:
# - Writers 01..11: primary ar_naskh cohort (Mashriqi codices) -> writer-disjoint train/val/test
# - Writers 12..13: small experimental ar_ruqah cohort (2 writers -> 1 train, 1 test)
# - Writers 14..15: small experimental ar_maghrebi cohort (2 writers -> 1 train, 1 test)
# - ar_thuluth and ar_kufic stay at 0 samples (explicitly unsupported).
_SYNTHETIC_AR_WRITER_PROFILES: tuple[dict[str, Any], ...] = (
    # --- ar_naskh (11 writers) ---
    {
        "writer_id": "writer_synth_01",
        "handwriting_style": "ar_naskh",
        "source_id": "src_synth_ar_htr_naskh_001",
        "source_tradition": "mashriqi_naskh_codex_synthetic",
        "manuscript_type": "codex_treatise",
        "font_file": "times.ttf",
        "slant_shear": -0.05,
        "stroke_mode": "thicken",
        "stroke_strength": 0.20,
        "wave_amp_px": 1.4,
        "ink_rgb": (34, 26, 20),
        "paper_rgb": (242, 234, 216),
        "scan_quality": "clean_archival_300dpi",
        "pen_ink": "reed_pen_carbon_synthetic",
        "writing_quality": "legible_neat",
        "period": "18th_c_synthetic",
        "region": "cairo_levant_synthetic",
    },
    {
        "writer_id": "writer_synth_02",
        "handwriting_style": "ar_naskh",
        "source_id": "src_synth_ar_htr_naskh_001",
        "source_tradition": "mashriqi_naskh_codex_synthetic",
        "manuscript_type": "commentary_sharh",
        "font_file": "tahoma.ttf",
        "slant_shear": 0.04,
        "stroke_mode": "thin",
        "stroke_strength": 0.14,
        "wave_amp_px": 1.8,
        "ink_rgb": (48, 36, 28),
        "paper_rgb": (232, 221, 198),
        "scan_quality": "aged_parchment_low_contrast",
        "pen_ink": "iron_gall_brown_synthetic",
        "writing_quality": "moderate_cursive",
        "period": "19th_c_synthetic",
        "region": "damascus_synthetic",
    },
    {
        "writer_id": "writer_synth_03",
        "handwriting_style": "ar_naskh",
        "source_id": "src_synth_ar_htr_naskh_001",
        "source_tradition": "mashriqi_naskh_codex_synthetic",
        "manuscript_type": "legal_fiqh_ms",
        "font_file": "calibri.ttf",
        "slant_shear": -0.03,
        "stroke_mode": "neutral",
        "stroke_strength": 0.0,
        "wave_amp_px": 1.1,
        "ink_rgb": (28, 24, 22),
        "paper_rgb": (245, 239, 226),
        "scan_quality": "clean_archival_300dpi",
        "pen_ink": "reed_pen_carbon_synthetic",
        "writing_quality": "legible_neat",
        "period": "18th_c_synthetic",
        "region": "baghdad_synthetic",
    },
    {
        "writer_id": "writer_synth_04",
        "handwriting_style": "ar_naskh",
        "source_id": "src_synth_ar_htr_naskh_001",
        "source_tradition": "mashriqi_naskh_codex_synthetic",
        "manuscript_type": "codex_treatise",
        "font_file": "arial.ttf",
        "slant_shear": 0.06,
        "stroke_mode": "thicken",
        "stroke_strength": 0.24,
        "wave_amp_px": 2.0,
        "ink_rgb": (64, 48, 36),
        "paper_rgb": (224, 212, 188),
        "scan_quality": "faded_ink_and_stain",
        "pen_ink": "faded_iron_gall_synthetic",
        "writing_quality": "hurried_dense",
        "period": "19th_c_synthetic",
        "region": "cairo_levant_synthetic",
    },
    {
        "writer_id": "writer_synth_05",
        "handwriting_style": "ar_naskh",
        "source_id": "src_synth_ar_htr_naskh_001",
        "source_tradition": "mashriqi_naskh_codex_synthetic",
        "manuscript_type": "commentary_sharh",
        "font_file": "segoeui.ttf",
        "slant_shear": -0.05,
        "stroke_mode": "thin",
        "stroke_strength": 0.16,
        "wave_amp_px": 1.6,
        "ink_rgb": (40, 32, 26),
        "paper_rgb": (238, 229, 209),
        "scan_quality": "aged_parchment_low_contrast",
        "pen_ink": "iron_gall_brown_synthetic",
        "writing_quality": "moderate_cursive",
        "period": "18th_c_synthetic",
        "region": "medina_hijaz_synthetic",
    },
    {
        "writer_id": "writer_synth_06",
        "handwriting_style": "ar_naskh",
        "source_id": "src_synth_ar_htr_naskh_001",
        "source_tradition": "mashriqi_naskh_codex_synthetic",
        "manuscript_type": "legal_fiqh_ms",
        "font_file": "timesbd.ttf",
        "slant_shear": 0.03,
        "stroke_mode": "thicken",
        "stroke_strength": 0.16,
        "wave_amp_px": 1.7,
        "ink_rgb": (30, 24, 20),
        "paper_rgb": (235, 224, 202),
        "scan_quality": "clean_archival_300dpi",
        "pen_ink": "thick_soot_ink_synthetic",
        "writing_quality": "moderate_cursive",
        "period": "19th_c_synthetic",
        "region": "damascus_synthetic",
    },
    {
        "writer_id": "writer_synth_07",
        "handwriting_style": "ar_naskh",
        "source_id": "src_synth_ar_htr_naskh_001",
        "source_tradition": "mashriqi_naskh_codex_synthetic",
        "manuscript_type": "codex_treatise",
        "font_file": "calibrib.ttf",
        "slant_shear": -0.06,
        "stroke_mode": "neutral",
        "stroke_strength": 0.0,
        "wave_amp_px": 2.1,
        "ink_rgb": (56, 44, 34),
        "paper_rgb": (228, 216, 192),
        "scan_quality": "faded_ink_and_stain",
        "pen_ink": "faded_iron_gall_synthetic",
        "writing_quality": "hurried_dense",
        "period": "19th_c_synthetic",
        "region": "cairo_levant_synthetic",
    },
    {
        "writer_id": "writer_synth_08",
        "handwriting_style": "ar_naskh",
        "source_id": "src_synth_ar_htr_naskh_001",
        "source_tradition": "mashriqi_naskh_codex_synthetic",
        "manuscript_type": "commentary_sharh",
        "font_file": "tahomabd.ttf",
        "slant_shear": 0.05,
        "stroke_mode": "thin",
        "stroke_strength": 0.14,
        "wave_amp_px": 1.3,
        "ink_rgb": (26, 22, 20),
        "paper_rgb": (244, 237, 222),
        "scan_quality": "clean_archival_300dpi",
        "pen_ink": "reed_pen_carbon_synthetic",
        "writing_quality": "legible_neat",
        "period": "18th_c_synthetic",
        "region": "baghdad_synthetic",
    },
    {
        "writer_id": "writer_synth_09",
        "handwriting_style": "ar_naskh",
        "source_id": "src_synth_ar_htr_naskh_001",
        "source_tradition": "mashriqi_naskh_codex_synthetic",
        "manuscript_type": "legal_fiqh_ms",
        "font_file": "arialbd.ttf",
        "slant_shear": -0.02,
        "stroke_mode": "thicken",
        "stroke_strength": 0.18,
        "wave_amp_px": 1.9,
        "ink_rgb": (44, 34, 26),
        "paper_rgb": (233, 222, 199),
        "scan_quality": "aged_parchment_low_contrast",
        "pen_ink": "iron_gall_brown_synthetic",
        "writing_quality": "moderate_cursive",
        "period": "19th_c_synthetic",
        "region": "medina_hijaz_synthetic",
    },
    {
        "writer_id": "writer_synth_10",
        "handwriting_style": "ar_naskh",
        "source_id": "src_synth_ar_htr_naskh_001",
        "source_tradition": "mashriqi_naskh_codex_synthetic",
        "manuscript_type": "codex_treatise",
        "font_file": "segoeuib.ttf",
        "slant_shear": 0.06,
        "stroke_mode": "thin",
        "stroke_strength": 0.18,
        "wave_amp_px": 2.0,
        "ink_rgb": (62, 46, 36),
        "paper_rgb": (226, 214, 190),
        "scan_quality": "faded_ink_and_stain",
        "pen_ink": "faded_iron_gall_synthetic",
        "writing_quality": "hurried_dense",
        "period": "19th_c_synthetic",
        "region": "cairo_levant_synthetic",
    },
    {
        "writer_id": "writer_synth_11",
        "handwriting_style": "ar_naskh",
        "source_id": "src_synth_ar_htr_naskh_001",
        "source_tradition": "mashriqi_naskh_codex_synthetic",
        "manuscript_type": "commentary_sharh",
        "font_file": "micross.ttf",
        "slant_shear": -0.04,
        "stroke_mode": "neutral",
        "stroke_strength": 0.0,
        "wave_amp_px": 1.5,
        "ink_rgb": (36, 28, 22),
        "paper_rgb": (241, 233, 217),
        "scan_quality": "clean_archival_300dpi",
        "pen_ink": "reed_pen_carbon_synthetic",
        "writing_quality": "legible_neat",
        "period": "18th_c_synthetic",
        "region": "damascus_synthetic",
    },
    # --- ar_ruqah (2 writers -> experimental cohort) ---
    {
        "writer_id": "writer_synth_12",
        "handwriting_style": "ar_ruqah",
        "source_id": "src_synth_ar_htr_ruqah_002",
        "source_tradition": "epistolary_ruqah_archive_synthetic",
        "manuscript_type": "epistle_risala",
        "font_file": "calibri.ttf",
        "slant_shear": 0.09,
        "stroke_mode": "thicken",
        "stroke_strength": 0.22,
        "wave_amp_px": 2.0,
        "ink_rgb": (42, 34, 28),
        "paper_rgb": (236, 227, 206),
        "scan_quality": "aged_parchment_low_contrast",
        "pen_ink": "reed_pen_ruqah_synthetic",
        "writing_quality": "hurried_dense",
        "period": "late_19th_c_synthetic",
        "region": "cairo_archive_synthetic",
    },
    {
        "writer_id": "writer_synth_13",
        "handwriting_style": "ar_ruqah",
        "source_id": "src_synth_ar_htr_ruqah_002",
        "source_tradition": "epistolary_ruqah_archive_synthetic",
        "manuscript_type": "epistle_risala",
        "font_file": "tahoma.ttf",
        "slant_shear": -0.08,
        "stroke_mode": "thin",
        "stroke_strength": 0.16,
        "wave_amp_px": 2.1,
        "ink_rgb": (54, 42, 32),
        "paper_rgb": (229, 218, 194),
        "scan_quality": "faded_ink_and_stain",
        "pen_ink": "reed_pen_ruqah_synthetic",
        "writing_quality": "hurried_dense",
        "period": "early_20th_c_synthetic",
        "region": "beirut_archive_synthetic",
    },
    # --- ar_maghrebi (2 writers -> experimental cohort) ---
    {
        "writer_id": "writer_synth_14",
        "handwriting_style": "ar_maghrebi",
        "source_id": "src_synth_ar_htr_maghrebi_003",
        "source_tradition": "maghrebi_codex_synthetic",
        "manuscript_type": "maghrebi_treatise",
        "font_file": "times.ttf",
        "slant_shear": -0.04,
        "stroke_mode": "thicken",
        "stroke_strength": 0.22,
        "wave_amp_px": 1.8,
        "ink_rgb": (52, 36, 24),
        "paper_rgb": (234, 222, 196),
        "scan_quality": "aged_parchment_low_contrast",
        "pen_ink": "maghrebi_brown_ink_synthetic",
        "writing_quality": "moderate_cursive",
        "period": "19th_c_synthetic",
        "region": "fez_maghreb_synthetic",
    },
    {
        "writer_id": "writer_synth_15",
        "handwriting_style": "ar_maghrebi",
        "source_id": "src_synth_ar_htr_maghrebi_003",
        "source_tradition": "maghrebi_codex_synthetic",
        "manuscript_type": "maghrebi_treatise",
        "font_file": "arial.ttf",
        "slant_shear": 0.05,
        "stroke_mode": "neutral",
        "stroke_strength": 0.0,
        "wave_amp_px": 1.7,
        "ink_rgb": (60, 44, 32),
        "paper_rgb": (227, 214, 188),
        "scan_quality": "faded_ink_and_stain",
        "pen_ink": "maghrebi_brown_ink_synthetic",
        "writing_quality": "moderate_cursive",
        "period": "19th_c_synthetic",
        "region": "qayrawan_maghreb_synthetic",
    },
)

# Phrases strictly inside ar_handwritten_v1.json (90 chars: NO ٪ , ! ? ' " – and NO Ottoman chars).
_NASKH_OPENINGS: tuple[str, ...] = (
    "بِسْمِ اللّٰهِ الرَّحْمٰنِ الرَّحِيمِ",
    "الْحَمْدُ لِلّٰهِ رَبِّ الْعَالَمِينَ",
    "قَالَ الشَّيْخُ الْإِمَامُ رَحِمَهُ اللّٰهُ",
    "فَصْلٌ فِي بَيَانِ أُصُولِ الْعِلْمِ",
    "ذٰلِكَ الْكِتَابُ الْمُبِينُ وَالْبَيَانُ",
    "بَابُ آدَابِ الطَّلَبِ وَالْمُطَالَعَةِ",
)

_NASKH_PHRASES: tuple[str, ...] = (
    "وَهٰذَا مَا ثَبَتَ بِالنَّقْلِ الصَّحِيحِ",
    "تَقْرِيرُ الْمَسْأَلَةِ عَلٰى وَجْهِ التَّحْقِيقِ",
    "وَاعْلَمْ أَنَّ الْمَعْرِفَةَ نُورُ الْقَلْبِ",
    "فِيهِ تَفْصِيلُ الْأَحْكَامِ وَشَرْحُ الْأَلْفَاظِ",
    "سُئِلَ بَعْضُ الْعُلَمَاءِ عَنْ مَعْنٰى ذٰلِكَ",
    "كَتَبَهُ الْعَبْدُ الْفَقِيرُ فِي النُّسْخَةِ",
    "جَمْعُ الْفَوَائِدِ وَتَحْرِيرُ الْعِبَارَاتِ",
    "ضَبْطُ الْحُرُوفِ وَتَصْحِيحُ الْأَسَانِيدِ",
)

_NASKH_CLOSINGS: tuple[str, ...] = (
    "وَاللّٰهُ أَعْلَمُ بِالصَّوَابِ اهـ.",
    "تَمَّ الْبَابُ بِعَوْنِ اللّٰهِ الخ.",
    "ص ١٤ / ج ٢ اهـ.",
    "بِتَارِيخِ (١٢٨٥ / 1868).",
    "نُسْخَةٌ مُقَابَلَةٌ: [١ - ٢].",
)

_RUQAH_PHRASES: tuple[str, ...] = (
    "حَضْرَةُ الْفَاضِلِ الْمُحْتَرَمِ",
    "وَرَدَ خِطَابُكُمُ الشَّرِيفُ فِي مَوْعِدِهِ",
    "نَرْجُو إِرْسَالَ النُّسْخَةِ الْمَطْلُوبَةِ",
    "تَحَرَّرَ هٰذَا الْكِتَابُ بِتَارِيخِ ١٣١٠ اهـ.",
    "السَّلَامُ عَلَيْكُمْ وَرَحْمَةُ اللّٰهِ",
    "المُخْلِصُ الدَّاعِي لَكُمْ بِالْخَيْرِ الخ.",
)

_MAGHREBI_PHRASES: tuple[str, ...] = (
    "ڢِيهِ بَيَانُ الْڢِقْهِ وَالْأُصُولِ",
    "قَالَ أَهْلُ الْڢَتْوَى بِالْقَيْرَوَانِ",
    "نَقَلَ الْڢَقِيهُ الْمَغْرِبِيُّ ذٰلِكَ",
    "وَالْڢَرْقُ بَيْنَ الْقَوْلَيْنِ ظَاهِرٌ",
    "ڢَصْلٌ ڢِي ذِكْرِ الْمَسَائِلِ اهـ.",
    "مِنْ خَطِّ الْڢَاسِيِّ رَحِمَهُ اللّٰهُ الخ.",
)

# Rare anchor lines ensuring 100% (90/90) train coverage of ar_handwritten_v1.json (each <= 58 chars).
_AR_HTR_RARE_ANCHORS: tuple[str, ...] = (
    "ء آ أ ؤ إ ئ ا ب ة ت ث ج ح خ د ذ ر ز س ش.",
    "ص ض ط ظ ع غ ف ق ك ل م ن ه ھ و ى ي - ـ.",
    "أَ أُ إِ بِّ بْ بً بٌ بٍ لـٓ لـٔ لـٕ رَحْمٰنُ.",
    "رَسْمٌ نَاقِصٌ: ٮ ٯ ں وَمَغْرِبِيٌّ ڢ ڧ اهـ.",
    "أَرْقَامٌ: ٠١٢٣٤٥٦٧٨٩ / (0123456789) - [١].",
    "عَلَامَاتٌ: ، ؛ ؟ ٭ «بَيَانٌ» : (أَوْ) الخ.",
    "تَحْقِيقُ الْمَسْأَلَةِ: ضَبْطُ الْحُرُوفِ ظَاهِرٌ.",
    "سُؤَالٌ؟ نَعَمْ؛ «ذٰلِكَ» [١٢٩٠ / 1873] اهـ.",
)

# Short and long phrases to populate all three line_length buckets (short_1_20, medium_21_45, long_46_plus).
_SHORT_PHRASES: tuple[str, ...] = (
    "فَصْلٌ فِي الْأَدَبِ",
    "وَاللّٰهُ أَعْلَمُ اهـ.",
    "بَابُ الْعِلْمِ [١]",
    "تَمَّ الْكِتَابُ الخ.",
    "نُسْخَةٌ صَحِيحَةٌ.",
    "صَارَ مَعْلُومًا: ١٢",
)

_EASTERN_TRANS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


@dataclass(frozen=True)
class SyntheticArabicHTRExperimentArtifacts:
    """Paths and counts produced by ``prepare_ar_htr_synthetic_experiment``."""

    output_dir: Path
    source_registry_path: Path
    document_metadata_path: Path
    line_metadata_path: Path
    manifest_path: Path
    writer_split_audit_path: Path
    writer_count: int
    document_count: int
    page_count: int
    line_count: int
    split_line_counts: dict[str, int]
    clipped_crop_count: int


def verify_ar_htr_font_coverage(
    charset: CharacterSet,
    fonts: tuple[str, ...] = _VERIFIED_AR_HTR_FONTS,
) -> None:
    """Assert 100% glyph coverage for every non-space character in ``ar_handwritten_v1``."""
    non_space = [ch for ch in charset.characters if ch != " "]
    for font_name in fonts:
        font_path = resolve_arabic_font_path(font_name)
        font_obj = pymupdf.Font(fontfile=str(font_path))
        missing = [f"{ch}(U+{ord(ch):04X})" for ch in non_space if font_obj.has_glyph(ord(ch)) == 0]
        if missing:
            raise RuntimeError(
                f"Font '{font_name}' ({font_path}) is missing {len(missing)} glyph(s) required for "
                f"ar_handwritten_v1: {missing}."
            )


def verify_crop_retains_vertical_margins(
    crop_rgb: np.ndarray,
    paper_rgb: tuple[int, int, int],
    *,
    margin_rows: int = 2,
    ink_delta_threshold: float = 48.0,
) -> bool:
    """Return True when top and bottom ``margin_rows`` contain no clipped dark glyph/dot/haraka ink."""
    if crop_rgb.ndim != 3 or crop_rgb.shape[0] <= 2 * margin_rows:
        return False
    paper_luma = 0.299 * paper_rgb[0] + 0.587 * paper_rgb[1] + 0.114 * paper_rgb[2]
    crop_f = crop_rgb.astype(np.float32)
    luma = 0.299 * crop_f[:, :, 0] + 0.587 * crop_f[:, :, 1] + 0.114 * crop_f[:, :, 2]
    top_dark = np.any((paper_luma - luma[:margin_rows, :]) > ink_delta_threshold)
    bot_dark = np.any((paper_luma - luma[-margin_rows:, :]) > ink_delta_threshold)
    return not (bool(top_dark) or bool(bot_dark))


def _apply_baseline_wave(
    arr: np.ndarray,
    *,
    amplitude_px: float,
    phase: float,
    freq_cycles: float,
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
    interp = (1.0 - wy) * arr_f[y0, xx.astype(np.intp)] + wy * arr_f[y1, xx.astype(np.intp)]
    return np.ascontiguousarray(round_clip_uint8(interp))


def _render_pseudo_ar_handwritten_page(
    *,
    lines: list[str],
    legibilities: list[str],
    writer_profile: dict[str, Any],
    seed: int,
    page_width: int = 1600,
    page_height: int = 980,
) -> tuple[np.ndarray, list[BoundingBox]]:
    """Render upright RTL Arabic pseudo-handwritten lines with generous dot/diacritic margins."""
    rng = np.random.default_rng(seed)
    paper_rgb = np.array(writer_profile["paper_rgb"], dtype=np.float32)
    ink_rgb = np.array(writer_profile["ink_rgb"], dtype=np.float32)

    work = np.empty((page_height, page_width, 3), dtype=np.float32)
    work[:, :, 0] = paper_rgb[0]
    work[:, :, 1] = paper_rgb[1]
    work[:, :, 2] = paper_rgb[2]
    work += rng.normal(0.0, 1.5, size=work.shape).astype(np.float32)

    bboxes: list[BoundingBox] = []
    y_cursor = 36
    y_step = 112
    right_margin = 64

    for text, leg in zip(lines, legibilities):
        font_pt = 22.0 if leg == "clear" else (21.0 if leg == "partly_legible" else 20.5)
        insp = render_rtl_line_with_harfbuzz(
            text,
            font_file=str(writer_profile["font_file"]),
            font_size_pt=font_pt,
            dpi=144,
            bg_rgb=(255, 255, 255),
            ink_rgb=(0, 0, 0),
            pad_x=18,
            pad_y=16,
        )
        gray = insp.image_rgb.mean(axis=2).astype(np.uint8)

        shear = float(writer_profile["slant_shear"]) + float(rng.uniform(-0.015, 0.015))
        shear = max(-0.11, min(0.11, shear))
        gray = apply_slant_shear(gray, shear, fill_value=255)

        s_mode = str(writer_profile["stroke_mode"])
        s_str = float(writer_profile["stroke_strength"])
        if s_mode in ("thicken", "thin") and s_str > 0.0:
            gray = apply_stroke_width_variation(gray, mode=s_mode, strength=min(0.28, s_str))

        amp = float(writer_profile["wave_amp_px"]) * (1.15 if leg == "difficult" else 1.0)
        gray = _apply_baseline_wave(
            gray,
            amplitude_px=amp,
            phase=float(rng.uniform(0.0, 2.0 * np.pi)),
            freq_cycles=float(rng.uniform(1.2, 2.3)),
        )

        # Slice tightly to ink and add 4px vertical + 24px horizontal buffer so dots/harakat never clip
        # and aspect ratio retains ample CTC time-step headroom even at H=32 smoke resolution.
        ink_mask = gray < 245
        if np.any(ink_mask):
            ys = np.where(ink_mask)[0]
            xs = np.where(ink_mask)[1]
            y_ink0 = int(ys.min())
            y_ink1 = int(ys.max()) + 1
            x_ink0 = int(xs.min())
            x_ink1 = int(xs.max()) + 1
            gray_tight = gray[y_ink0:y_ink1, x_ink0:x_ink1]
            gray = np.pad(gray_tight, ((4, 4), (24, 24)), mode="constant", constant_values=255)

        alpha = np.clip((255.0 - gray.astype(np.float32)) / 255.0, 0.0, 1.0)
        if leg == "difficult":
            alpha *= float(rng.uniform(0.76, 0.88))
        elif leg == "partly_legible":
            alpha *= float(rng.uniform(0.86, 0.94))

        ch, cw = alpha.shape
        x1 = page_width - right_margin - int(rng.integers(-4, 8))
        x0 = max(20, x1 - cw)
        if x0 + cw > page_width:
            x0 = page_width - cw
        y0 = y_cursor + int(rng.integers(-2, 3))
        y1 = min(page_height - 6, y0 + ch)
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

    blurred_ch = [
        gaussian_blur(
            round_clip_uint8(work[:, :, c]),
            kernel_size=3,
            sigma=0.4,
            border_mode=BorderMode.REFLECT,
        ).data.astype(np.float32)
        for c in range(3)
    ]
    out_arr = np.stack(blurred_ch, axis=2) + rng.normal(0.0, 2.0, size=work.shape)
    return np.ascontiguousarray(round_clip_uint8(out_arr)), bboxes


def _generate_ar_htr_document_lines(
    *,
    num_lines: int,
    doc_idx: int,
    style: str,
    charset: CharacterSet,
    seen_global: set[str],
    inject_rare_anchors: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def _accept_candidate(
        raw_text: str,
        *,
        legibility: str,
        confidence: str,
        has_abbrev: bool,
        disputed: bool = False,
        alt_reading: str | None = None,
    ) -> bool:
        nfc = unicodedata.normalize("NFC", raw_text)
        if nfc in seen_global or len(nfc) > 74:
            return False
        audit = audit_arabic_htr_text(nfc)
        if not audit["is_nfc"] or audit["non_arabic_indicator_chars"] or audit["contains_latin_alphabetic_chars"]:
            return False
        charset.encode(nfc, profile_id="ar_handwritten", reject_special_tokens=True)
        seen_global.add(nfc)
        has_marks = any(ch in ARABIC_HARAKAT_MARKS for ch in nfc)
        cands = [nfc, alt_reading] if (disputed and alt_reading and alt_reading != nfc) else []
        rows.append(
            {
                "text": nfc,
                "diacritics_status": DiacriticsStatus.PARTIAL if has_marks else DiacriticsStatus.ABSENT,
                "legibility": legibility,
                "transcription_confidence": "medium" if disputed else confidence,
                "contains_abbreviation": has_abbrev,
                "contains_insertion": False,
                "contains_deletion": False,
                "ambiguity_notes": (
                    "Disputed reading between dotted and dotless/unvocalized form pending senior paleographer."
                    if disputed
                    else (
                        "Synthetic partly/difficult legibility stress sample."
                        if legibility != "clear"
                        else ""
                    )
                ),
                "reviewer_ambiguity_flag": disputed or legibility == "difficult",
                "dispute_status": "disputed_pending_adjudication" if disputed else "none",
                "disputed_candidate_readings": cands,
                "adjudication_notes": (
                    "Awaiting second-pass paleographic adjudication on full folio context."
                    if disputed
                    else ""
                ),
            }
        )
        return True

    if inject_rare_anchors:
        for a_off in range(min(4, num_lines)):
            anchor = _AR_HTR_RARE_ANCHORS[(doc_idx * 4 + a_off) % len(_AR_HTR_RARE_ANCHORS)]
            for suffix in ("", f" ({doc_idx + 1})", f" [{doc_idx + 1}]", f" - {doc_idx + 1}"):
                if _accept_candidate(
                    anchor + suffix,
                    legibility="clear",
                    confidence="high",
                    has_abbrev=("اهـ" in anchor or "الخ" in anchor),
                ):
                    break

    step = 0
    while len(rows) < num_lines:
        yr_e = str(1265 + ((doc_idx * 7 + step) % 55)).translate(_EASTERN_TRANS)
        yr_w = str(1848 + ((doc_idx * 7 + step) % 55))
        if style == "ar_ruqah":
            base = _RUQAH_PHRASES[(doc_idx + step) % len(_RUQAH_PHRASES)]
            raw_v = f"{base} ({yr_e})" if (doc_idx + step) % 2 == 0 else base
        elif style == "ar_maghrebi":
            base = _MAGHREBI_PHRASES[(doc_idx + step) % len(_MAGHREBI_PHRASES)]
            raw_v = f"{base} [{yr_e}]" if (doc_idx + step) % 2 == 0 else base
        else:
            opening = _NASKH_OPENINGS[(doc_idx + step) % len(_NASKH_OPENINGS)]
            phrase = _NASKH_PHRASES[(doc_idx * 3 + step) % len(_NASKH_PHRASES)]
            closing = _NASKH_CLOSINGS[(doc_idx * 5 + step) % len(_NASKH_CLOSINGS)]
            short_p = _SHORT_PHRASES[(doc_idx + step) % len(_SHORT_PHRASES)]
            mode = (doc_idx + step) % 6
            if mode == 0:
                raw_v = short_p
            elif mode == 1:
                raw_v = f"{opening} {short_p}"
            elif mode == 2:
                raw_v = f"{phrase} {closing}"
            elif mode == 3:
                raw_v = f"{opening} ({yr_e} / {yr_w})"
            elif mode == 4:
                raw_v = f"{phrase}، بِتَارِيخِ {yr_e} اهـ."
            else:
                raw_v = f"{opening} – {phrase}"

        if (doc_idx + step) % 3 == 1:
            raw_v = strip_arabic_diacritics(raw_v)

        leg_mod = (doc_idx + step) % 6
        if leg_mod == 5:
            leg, conf = "difficult", "medium"
        elif leg_mod in (3, 4):
            leg, conf = "partly_legible", "medium"
        else:
            leg, conf = "clear", "high"

        # Mark a deterministic subset of lines as disputed ground truth for adjudication queue testing.
        disputed = (doc_idx % 4 == 0 and step == 1)
        alt_reading = strip_arabic_diacritics(raw_v) if disputed else None
        if disputed and alt_reading == raw_v:
            alt_reading = raw_v.replace("ف", "ڢ") if "ف" in raw_v else f"{raw_v} (؟)"

        has_abbrev = ("اهـ" in raw_v) or ("الخ" in raw_v) or (" ص " in f" {raw_v} ")
        step += 1
        _accept_candidate(
            raw_v,
            legibility=leg,
            confidence=conf,
            has_abbrev=has_abbrev,
            disputed=disputed,
            alt_reading=alt_reading,
        )

    return rows[:num_lines]


def _assign_synthetic_writer_profiles(num_writers: int) -> list[dict[str, Any]]:
    """Assign Naskh-primary writer cohorts (~11-12 Naskh + small 1-2 writer Ruqah/Maghrebi cohorts)."""
    if num_writers == 15:
        return list(_SYNTHETIC_AR_WRITER_PROFILES)
    if num_writers < 3:
        raise ValueError("num_writers must be >= 3 to populate writer-disjoint train/val/test splits.")

    naskh_pool = [p for p in _SYNTHETIC_AR_WRITER_PROFILES if p["handwriting_style"] == "ar_naskh"]
    ruqah_pool = [p for p in _SYNTHETIC_AR_WRITER_PROFILES if p["handwriting_style"] == "ar_ruqah"]
    maghrebi_pool = [p for p in _SYNTHETIC_AR_WRITER_PROFILES if p["handwriting_style"] == "ar_maghrebi"]

    selected: list[dict[str, Any]] = []
    if num_writers >= 7:
        n_maghrebi = 2
        n_ruqah = 2
        n_naskh = num_writers - 4
    elif num_writers >= 5:
        n_maghrebi = 1
        n_ruqah = 1
        n_naskh = num_writers - 2
    else:
        n_maghrebi = 0
        n_ruqah = 0
        n_naskh = num_writers

    for idx in range(n_naskh):
        base = dict(naskh_pool[idx % len(naskh_pool)])
        base["writer_id"] = f"writer_synth_{len(selected) + 1:02d}"
        selected.append(base)
    for idx in range(n_ruqah):
        base = dict(ruqah_pool[idx % len(ruqah_pool)])
        base["writer_id"] = f"writer_synth_{len(selected) + 1:02d}"
        selected.append(base)
    for idx in range(n_maghrebi):
        base = dict(maghrebi_pool[idx % len(maghrebi_pool)])
        base["writer_id"] = f"writer_synth_{len(selected) + 1:02d}"
        selected.append(base)
    return selected


def prepare_ar_htr_synthetic_experiment(
    output_dir: str | Path,
    *,
    num_writers: int = 15,
    docs_per_writer: int = 2,
    pages_per_document: int = 2,
    lines_per_page: int = 8,
    seed: int = 42,
) -> SyntheticArabicHTRExperimentArtifacts:
    """Build a clearly labeled multi-tradition synthetic Arabic HTR corpus (pipeline validation ONLY)."""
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
        "src_synth_ar_htr_naskh_001,ar_handwritten,synthetic_project_fixture,MIRAS Synthetic Arabic Naskh Pseudo-Handwriting Corpus,MIRAS OCR Project,Local Synthetic Generator,18th-19th c.,ar,Arab,handwritten,ar_naskh,false,synth_ar_htr_naskh_001,local://synthetic/ar_handwritten/naskh,2026-12-15,approved,CC0-1.0,local_inspection;annotation;non_commercial_research_training,false,public_open,None required (MIRAS synthetic fixture),lead_reviewer_01,2026-12-15,Synthetic Naskh pseudo-handwriting fixture strictly for pipeline validation; style_verified=false.",
        "src_synth_ar_htr_ruqah_002,ar_handwritten,synthetic_project_fixture,MIRAS Synthetic Arabic Ruqah Experimental Cohort,MIRAS OCR Project,Local Synthetic Generator,19th-20th c.,ar,Arab,handwritten,ar_ruqah,false,synth_ar_htr_ruqah_002,local://synthetic/ar_handwritten/ruqah,2026-12-15,approved,CC0-1.0,local_inspection;annotation;non_commercial_research_training,false,public_open,None required (MIRAS synthetic fixture),lead_reviewer_01,2026-12-15,Small experimental Arabic Ruqah synthetic cohort kept separate from ottoman_rika.",
        "src_synth_ar_htr_maghrebi_003,ar_handwritten,synthetic_project_fixture,MIRAS Synthetic Arabic Maghrebi Experimental Cohort,MIRAS OCR Project,Local Synthetic Generator,19th c.,ar,Arab,handwritten,ar_maghrebi,false,synth_ar_htr_maghrebi_003,local://synthetic/ar_handwritten/maghrebi,2026-12-15,approved,CC0-1.0,local_inspection;annotation;non_commercial_research_training,false,public_open,None required (MIRAS synthetic fixture),lead_reviewer_01,2026-12-15,Small experimental Maghrebi synthetic cohort preserving ڢ/ڧ pointing.",
        "src_ext_arams_control_995,ar_handwritten,external_research_dataset_candidate,Unreviewed Arabic Manuscript Candidate (Control),Unknown,Archive Candidate,19th c.,ar,Arab,handwritten,ar_naskh,false,ctrl_arams_995,archive://candidate/ar_htr_995,2026-12-15,review_required,CC-BY-NC-SA-4.0_unverified_local_check,local_inspection,false,local_research_only,Pending clearance,,,Governance control excluded automatically (review_required).",
        "src_private_ar_ms_control_994,ar_handwritten,private_archive_example,Private Arabic Correspondence (Restricted Control),Unknown,Private Collection,Early 20th c.,ar,Arab,handwritten,unverified_arabic_style,false,priv_ar_994,archive://private/ar_994,2026-12-15,restricted,private_collection_no_permission,none,true,private_access_controlled,Do not train or redistribute,lead_reviewer_01,2026-12-15,Restricted private manuscript control excluded automatically.",
        "src_control_ota_htr_993,ottoman_handwritten,synthetic_project_fixture,Ottoman Rika Separation Control,MIRAS OCR Project,Local Control Fixture,1900,ota,Arab,handwritten,ottoman_rika,true,ctrl_ota_htr_993,local://control/ottoman_handwritten/993,2026-12-15,approved,CC0-1.0,local_inspection;annotation;non_commercial_research_training,false,public_open,None required (control fixture),lead_reviewer_01,2026-12-15,Ottoman Rik'a control proving ar_ruqah != ottoman_rika separation.",
        "src_control_ar_print_992,ar_modern_print,synthetic_project_fixture,Modern Arabic Print Isolation Control,MIRAS OCR Project,Local Control Fixture,2026,ar,Arab,printed,modern_naskh_print,true,ctrl_ar_print_992,local://control/ar_modern_print/992,2026-12-15,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (control fixture),lead_reviewer_01,2026-12-15,Printed Arabic OCR control proving printed OCR != handwritten HTR separation.",
    ]
    registry_path = out_root / "experiment_source_registry.csv"
    registry_path.write_text("\n".join(reg_rows) + "\n", encoding="utf-8")

    from src.model.charset import CharacterSet

    prof_reg = ProfileRegistry.from_yaml_file()
    ar_htr_spec = prof_reg.get("ar_handwritten", allow_aliases=False)
    ota_htr_spec = prof_reg.get("ottoman_handwritten", allow_aliases=False)
    ar_print_spec = prof_reg.get("ar_modern_print", allow_aliases=False)
    charset = CharacterSet.for_profile("ar_handwritten", registry=prof_reg)
    verify_ar_htr_font_coverage(charset)
    src_reg = SourceRegistry.from_csv(registry_path, profile_registry=prof_reg)

    writer_profiles = _assign_synthetic_writer_profiles(num_writers)

    page_docs: list[PageAnnotationDocument] = []
    page_dhashes: dict[str, str] = {}
    doc_meta: dict[str, dict[str, Any]] = {}
    line_meta_map: dict[str, dict[str, Any]] = {}
    seen_global: set[str] = set()
    doc_counter = 0
    clipped_crop_count = 0

    for w_prof in writer_profiles:
        writer_id = str(w_prof["writer_id"])
        style = str(w_prof["handwriting_style"])

        for _d_sub in range(docs_per_writer):
            doc_counter += 1
            doc_id = f"doc_ar_htr_synth_{doc_counter:03d}"

            doc_meta[doc_id] = {
                "document_id": doc_id,
                "source_id": str(w_prof["source_id"]),
                "profile_id": "ar_handwritten",
                "language_code": "ar",
                "script_code": "Arab",
                "writer_id": writer_id,
                "writer_identity_confidence": "verified_by_source",
                "period": str(w_prof["period"]),
                "region": str(w_prof["region"]),
                "source_tradition": str(w_prof["source_tradition"]),
                "manuscript_type": str(w_prof["manuscript_type"]),
                "scan_quality": str(w_prof["scan_quality"]),
                "pen_ink": str(w_prof["pen_ink"]),
                "writing_quality": str(w_prof["writing_quality"]),
                "known_style": style,
                "style_verified": False,
                "style_sample_count_inspected": 0,
                "style_evidence_source": "synthetic_simulation",
                "language_verification_note": "Synthetic Arabic-language manuscript pipeline fixture (ar).",
                "contains_personal_data": False,
                "access_control_policy": "public_open",
                "transcription_policy_id": "ar_htr_diplomatic_v1",
                "font_file": str(w_prof["font_file"]),
                "experiment_kind": SYNTHETIC_AR_HTR_EXPERIMENT_KIND,
                "notes": "Synthetic Arabic pseudo-handwriting validation document; style_verified=false.",
            }

            doc_lines = _generate_ar_htr_document_lines(
                num_lines=pages_per_document * lines_per_page,
                doc_idx=doc_counter - 1,
                style=style,
                charset=charset,
                seen_global=seen_global,
                inject_rare_anchors=(style == "ar_naskh"),
            )

            for p_idx in range(pages_per_document):
                page_id = f"page_ar_htr_synth_{doc_counter:03d}_p{p_idx + 1:02d}"
                chunk = doc_lines[p_idx * lines_per_page : (p_idx + 1) * lines_per_page]
                page_texts = [item["text"] for item in chunk]
                page_legs = [item["legibility"] for item in chunk]

                rgb_arr, bboxes = _render_pseudo_ar_handwritten_page(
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
                    line_id = f"line_{l_idx + 1:04d}"

                    crop_arr = rgb_arr[bbox.y_min : bbox.y_max, bbox.x_min : bbox.x_max]
                    if not verify_crop_retains_vertical_margins(
                        crop_arr, tuple(int(v) for v in w_prof["paper_rgb"])
                    ):
                        clipped_crop_count += 1
                    crop_path = (crops_dir / f"{page_id}_{line_id}.png").resolve()
                    Image.fromarray(crop_arr, mode="RGB").save(crop_path, format="PNG")
                    crop_rel = crop_path.relative_to(out_root).as_posix()
                    crop_sha = compute_file_sha256(crop_path)

                    norm, srch, toks, has_unc = build_derived_texts_for_line(
                        txt,
                        profile_id=ar_htr_spec.profile_id,
                        normalization_policy_id=ar_htr_spec.normalization_policy_id,
                        annotation_type=AnnotationType.TEXT_LINE,
                    )
                    events = (
                        AuditEvent(
                            event_id=f"evt_{page_id}_{l_idx}_1",
                            timestamp_utc="2026-12-15T00:00:00+00:00",
                            actor_id="annotator_ar_htr_synth",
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
                            timestamp_utc="2026-12-15T00:01:00+00:00",
                            actor_id="paleographer_ar_synth_reviewer",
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
                            crop_rel_path=crop_rel,
                            crop_sha256=crop_sha,
                            text_raw=txt,
                            text_normalized=norm,
                            text_search=srch,
                            diacritics_status=item["diacritics_status"],
                            special_tokens_used=toks,
                            has_uncertainty=has_unc,
                            uncertainty_notes="",
                            annotator_id="annotator_ar_htr_synth",
                            annotated_at_utc="2026-12-15T00:00:00+00:00",
                            review_status=ReviewStatus.ACCEPTED,
                            reviewer_id="paleographer_ar_synth_reviewer",
                            reviewed_at_utc="2026-12-15T00:01:00+00:00",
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
                        "dispute_status": item["dispute_status"],
                        "disputed_candidate_readings": item["disputed_candidate_readings"],
                        "adjudication_notes": item["adjudication_notes"],
                    }

                # On the very first page, append 2 special-token lines preserved in annotations
                # but excluded from CTC targets ([[INSERTION:...]], [[UNCERTAIN:...]]).
                if doc_counter == 1 and p_idx == 0:
                    for sp_idx, sp_txt in enumerate(
                        (
                            "قَالَ الشَّيْخُ [[INSERTION:رَحِمَهُ اللّٰهُ]] فِي الْبَابِ",
                            "كَتَبَ [[UNCERTAIN:مُحَمَّد]] فِي سَنَةِ [[ILLEGIBLE]]",
                        )
                    ):
                        sp_lid = f"line_{len(ann_lines) + 1:04d}"
                        sp_bb = BoundingBox(60, 880 + sp_idx * 40, 900, 915 + sp_idx * 40, CoordinateFrame.ORIGINAL_PAGE)
                        sp_norm, sp_srch, sp_toks, sp_unc = build_derived_texts_for_line(
                            sp_txt,
                            profile_id=ar_htr_spec.profile_id,
                            normalization_policy_id=ar_htr_spec.normalization_policy_id,
                            annotation_type=AnnotationType.TEXT_LINE,
                        )
                        ann_lines.append(
                            LineAnnotationRecord(
                                line_id=sp_lid,
                                order_index=len(ann_lines),
                                stream=StreamKind.PRIMARY,
                                region_id=None,
                                annotation_type=AnnotationType.TEXT_LINE,
                                bbox=sp_bb,
                                polygon=None,
                                crop_rel_path=None,
                                crop_sha256=None,
                                text_raw=sp_txt,
                                text_normalized=sp_norm,
                                text_search=sp_srch,
                                diacritics_status=DiacriticsStatus.PARTIAL,
                                special_tokens_used=sp_toks,
                                has_uncertainty=sp_unc,
                                uncertainty_notes="Synthetic SPECIAL_TOKENS_V1 exclusion check.",
                                annotator_id="annotator_ar_htr_synth",
                                annotated_at_utc="2026-12-15T00:00:00+00:00",
                                review_status=ReviewStatus.ACCEPTED,
                                reviewer_id="paleographer_ar_synth_reviewer",
                                reviewed_at_utc="2026-12-15T00:01:00+00:00",
                                audit_trail=events,
                            )
                        )

                rel_page_path = page_path.relative_to(out_root).as_posix()
                doc_obj = PageAnnotationDocument(
                    schema_version="p04_page_annotations_v1",
                    saved_at_utc="2026-12-15T00:02:00+00:00",
                    source_id=str(w_prof["source_id"]),
                    document_id=doc_id,
                    page_id=page_id,
                    page_index=p_idx,
                    page_image_rel_path=rel_page_path,
                    page_image_sha256=page_sha,
                    page_width=int(rgb_arr.shape[1]),
                    page_height=int(rgb_arr.shape[0]),
                    profile_id=ar_htr_spec.profile_id,
                    language_code=ar_htr_spec.language_code,
                    script_code=ar_htr_spec.script_code,
                    reading_direction=ar_htr_spec.reading_direction,
                    text_modality=ar_htr_spec.text_modality,
                    handwriting_style=style,
                    writer_id=writer_id,
                    normalization_policy_id=ar_htr_spec.normalization_policy_id,
                    lines=tuple(ann_lines),
                )
                save_page_annotations(doc_obj, annotations_dir / f"{page_id}.annotations.json")
                page_docs.append(doc_obj)

    # Governance exclusion controls (review_required, restricted, ottoman_handwritten, ar_modern_print).
    ctrl_specs = [
        ("src_ext_arams_control_995", "doc_ctrl_unrev_995", "page_ctrl_unrev_995", ar_htr_spec, "ar_naskh", "writer_ctrl_01", "بَيَانٌ غَيْرُ مُرَاجَعٍ", "9"),
        ("src_private_ar_ms_control_994", "doc_ctrl_priv_994", "page_ctrl_priv_994", ar_htr_spec, "unverified_arabic_style", "writer_ctrl_02", "رِسَالَةٌ خَاصَّةٌ", "8"),
        ("src_control_ota_htr_993", "doc_ctrl_ota_993", "page_ctrl_ota_993", ota_htr_spec, "ottoman_rika", "writer_ctrl_03", "مکتوب عثمانیه", "7"),
        ("src_control_ar_print_992", "doc_ctrl_print_992", "page_ctrl_print_992", ar_print_spec, None, None, "نَصٌّ مَطْبُوعٌ", "6"),
    ]
    ctrl_docs: list[PageAnnotationDocument] = []
    for src_id, did, pid, spc, hstyle, wid, txt, shac in ctrl_specs:
        norm, srch, toks, unc = build_derived_texts_for_line(
            txt,
            profile_id=spc.profile_id,
            normalization_policy_id=spc.normalization_policy_id,
            annotation_type=AnnotationType.TEXT_LINE,
        )
        bb = BoundingBox(10, 10, 320, 60, CoordinateFrame.ORIGINAL_PAGE)
        ev = (
            AuditEvent(
                event_id=f"evt_{pid}_1",
                timestamp_utc="2026-12-15T00:00:00+00:00",
                actor_id="annotator_ctrl",
                actor_role=ActorRole.ANNOTATOR,
                action=AuditAction.CREATED,
                previous_text_raw=None,
                new_text_raw=txt,
                previous_bbox=None,
                new_bbox=bb,
                previous_review_status=None,
                new_review_status=ReviewStatus.ACCEPTED,
            ),
        )
        ctrl_pg = PageAnnotationDocument(
            schema_version="p04_page_annotations_v1",
            saved_at_utc="2026-12-15T00:02:00+00:00",
            source_id=src_id,
            document_id=did,
            page_id=pid,
            page_index=0,
            page_image_rel_path=f"pages/{pid}.png",
            page_image_sha256=shac * 64,
            page_width=400,
            page_height=100,
            profile_id=spc.profile_id,
            language_code=spc.language_code,
            script_code=spc.script_code,
            reading_direction=spc.reading_direction,
            text_modality=spc.text_modality,
            handwriting_style=hstyle,
            writer_id=wid,
            normalization_policy_id=spc.normalization_policy_id,
            lines=(
                LineAnnotationRecord(
                    line_id="line_0001",
                    order_index=0,
                    stream=StreamKind.PRIMARY,
                    region_id=None,
                    annotation_type=AnnotationType.TEXT_LINE,
                    bbox=bb,
                    polygon=None,
                    crop_rel_path=None,
                    crop_sha256=None,
                    text_raw=txt,
                    text_normalized=norm,
                    text_search=srch,
                    diacritics_status=DiacriticsStatus.PARTIAL,
                    special_tokens_used=toks,
                    has_uncertainty=unc,
                    uncertainty_notes="",
                    annotator_id="annotator_ctrl",
                    annotated_at_utc="2026-12-15T00:00:00+00:00",
                    review_status=ReviewStatus.ACCEPTED,
                    reviewer_id="reviewer_ctrl",
                    reviewed_at_utc="2026-12-15T00:01:00+00:00",
                    audit_trail=ev,
                ),
            ),
        )
        save_page_annotations(ctrl_pg, annotations_dir / f"{pid}.annotations.json")
        ctrl_docs.append(ctrl_pg)

    included_styles = sorted({str(p["handwriting_style"]) for p in writer_profiles})
    doc_meta_payload: dict[str, Any] = {
        "schema_version": ARABIC_HTR_DOC_META_SCHEMA_VERSION,
        "profile_id": "ar_handwritten",
        "experiment_kind": SYNTHETIC_AR_HTR_EXPERIMENT_KIND,
        "warning": SYNTHETIC_AR_HTR_WARNING,
        "style_scope_decision": {
            "style_policy": "stratified_multi_style" if len(included_styles) > 1 else "single_verified_style",
            "primary_target_style": "ar_naskh",
            "included_styles": included_styles,
            "terminology_note": (
                "Synthetic multi-tradition Arabic HTR validation: ar_naskh primary cohort + small "
                "experimental ar_ruqah & ar_maghrebi cohorts; ar_ruqah kept strictly separate from ottoman_rika."
            ),
            "decision_status": "not_applicable_synthetic_pipeline_validation",
            "reviewer_id": None,
            "decision_date": None,
            "evidence_notes": (
                "Synthetic pseudo-handwriting corpus rendered via HarfBuzz for P11 pipeline, "
                "style-stratified writer-disjoint splitting, and evaluation validation ONLY."
            ),
        },
        "documents": doc_meta,
    }
    htr_bundle = validate_arabic_htr_document_metadata(doc_meta_payload)
    doc_meta_path = manifests_dir / "ar_htr_document_metadata.json"
    doc_meta_path.write_text(
        json.dumps(doc_meta_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    line_meta_payload: dict[str, Any] = {
        "schema_version": ARABIC_HTR_LINE_META_SCHEMA_VERSION,
        "profile_id": "ar_handwritten",
        "transcription_policy_id": "ar_htr_diplomatic_v1",
        "lines": line_meta_map,
    }
    validate_arabic_htr_line_metadata(line_meta_payload)
    line_meta_path = manifests_dir / "ar_htr_line_metadata.json"
    line_meta_path.write_text(
        json.dumps(line_meta_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    split_res = build_writer_aware_htr_splits(
        [*page_docs, *ctrl_docs],
        src_reg,
        htr_bundle,
        profile_id="ar_handwritten",
        dataset_version="ar_htr_synth_exp_v0.1.0",
        train_ratio=0.65,
        val_ratio=0.18,
        test_ratio=0.17,
        random_seed=seed,
        allow_synthetic_pipeline_validation=True,
        profile_registry=prof_reg,
        page_dhashes=page_dhashes,
        manifest_output_path=manifests_dir / "ar_htr_synth_v0.1.0.json",
        audit_output_path=manifests_dir / "writer_split_audit.json",
    )
    assert split_res.manifest_path is not None and split_res.audit_path is not None

    return SyntheticArabicHTRExperimentArtifacts(
        output_dir=out_root,
        source_registry_path=registry_path,
        document_metadata_path=doc_meta_path,
        line_metadata_path=line_meta_path,
        manifest_path=split_res.manifest_path,
        writer_split_audit_path=split_res.audit_path,
        writer_count=len(writer_profiles),
        document_count=doc_counter,
        page_count=len(page_docs),
        line_count=split_res.manifest["summary"]["total_eligible_lines"],
        split_line_counts=split_res.manifest["summary"]["split_line_counts"],
        clipped_crop_count=clipped_crop_count,
    )
