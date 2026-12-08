"""Explicitly labeled synthetic multi-tradition historical Arabic print benchmark builder (P08)."""

from __future__ import annotations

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
from src.datasets.historical_audit import (
    HISTORICAL_DOC_META_SCHEMA_VERSION,
    validate_historical_document_metadata,
)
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

# 20 independent historical documents across 4 print traditions, 3 damage levels, and 3 diacritic regimes.
# Fonts are strictly limited to Windows TTFs verified at 100% glyph coverage for ar_historical_print_v1 (95/95).
_AR_HIST_DOCUMENT_SPECS: tuple[dict[str, str], ...] = (
    {
        "document_id": "doc_ar_hist_synth_001",
        "source_id": "src_synth_ar_hist_bulaq_001",
        "printing_period": "19th_c_early_movable_type_1820_1880",
        "printing_region": "cairo_bulaq",
        "typeface_or_print_style": "historical_bulaq_naskh",
        "print_technology": "movable_type",
        "source_edition": "Bulaq Press Synthetic Edition 1275 AH (Fixture)",
        "font_file": "times.ttf",
        "scan_quality": "clean_archival_300dpi",
        "damage_level": "low",
        "diacritics_regime": "present",
    },
    {
        "document_id": "doc_ar_hist_synth_002",
        "source_id": "src_synth_ar_hist_litho_002",
        "printing_period": "late_19th_c_lithograph_1870_1910",
        "printing_region": "cairo_istanbul_lithograph",
        "typeface_or_print_style": "lithograph_dense_naskh",
        "print_technology": "lithograph",
        "source_edition": "Stone Lithograph Synthetic Edition 1304 AH (Fixture)",
        "font_file": "timesbd.ttf",
        "scan_quality": "aged_yellowed_foxing",
        "damage_level": "moderate",
        "diacritics_regime": "absent",
    },
    {
        "document_id": "doc_ar_hist_synth_003",
        "source_id": "src_synth_ar_hist_maghreb_003",
        "printing_period": "late_19th_c_maghrebi_print_1880_1920",
        "printing_region": "fez_maghreb",
        "typeface_or_print_style": "maghrebi_early_print",
        "print_technology": "lithograph",
        "source_edition": "Fez Maghrebi Lithograph 1318 AH (Fixture)",
        "font_file": "tahoma.ttf",
        "scan_quality": "ink_bleed_and_damaged_impression",
        "damage_level": "severe",
        "diacritics_regime": "partial",
    },
    {
        "document_id": "doc_ar_hist_synth_004",
        "source_id": "src_synth_ar_hist_beirut_004",
        "printing_period": "early_20th_c_scholarly_press_1900_1940",
        "printing_region": "beirut_levant",
        "typeface_or_print_style": "levant_scholarly_naskh",
        "print_technology": "movable_type",
        "source_edition": "Beirut Scholarly Movable-Type 1912 CE (Fixture)",
        "font_file": "calibri.ttf",
        "scan_quality": "clean_archival_300dpi",
        "damage_level": "low",
        "diacritics_regime": "present",
    },
    {
        "document_id": "doc_ar_hist_synth_005",
        "source_id": "src_synth_ar_hist_bulaq_001",
        "printing_period": "19th_c_early_movable_type_1820_1880",
        "printing_region": "cairo_bulaq",
        "typeface_or_print_style": "historical_bulaq_naskh",
        "print_technology": "movable_type",
        "source_edition": "Bulaq Press Synthetic Edition 1281 AH (Fixture)",
        "font_file": "times.ttf",
        "scan_quality": "ink_bleed_and_damaged_impression",
        "damage_level": "severe",
        "diacritics_regime": "absent",
    },
    {
        "document_id": "doc_ar_hist_synth_006",
        "source_id": "src_synth_ar_hist_litho_002",
        "printing_period": "late_19th_c_lithograph_1870_1910",
        "printing_region": "cairo_istanbul_lithograph",
        "typeface_or_print_style": "lithograph_dense_naskh",
        "print_technology": "lithograph",
        "source_edition": "Stone Lithograph Synthetic Edition 1311 AH (Fixture)",
        "font_file": "timesbd.ttf",
        "scan_quality": "clean_archival_300dpi",
        "damage_level": "low",
        "diacritics_regime": "partial",
    },
    {
        "document_id": "doc_ar_hist_synth_007",
        "source_id": "src_synth_ar_hist_maghreb_003",
        "printing_period": "late_19th_c_maghrebi_print_1880_1920",
        "printing_region": "fez_maghreb",
        "typeface_or_print_style": "maghrebi_early_print",
        "print_technology": "lithograph",
        "source_edition": "Fez Maghrebi Lithograph 1322 AH (Fixture)",
        "font_file": "tahoma.ttf",
        "scan_quality": "aged_yellowed_foxing",
        "damage_level": "moderate",
        "diacritics_regime": "present",
    },
    {
        "document_id": "doc_ar_hist_synth_008",
        "source_id": "src_synth_ar_hist_beirut_004",
        "printing_period": "early_20th_c_scholarly_press_1900_1940",
        "printing_region": "beirut_levant",
        "typeface_or_print_style": "levant_scholarly_naskh",
        "print_technology": "movable_type",
        "source_edition": "Beirut Scholarly Movable-Type 1924 CE (Fixture)",
        "font_file": "calibri.ttf",
        "scan_quality": "ink_bleed_and_damaged_impression",
        "damage_level": "severe",
        "diacritics_regime": "absent",
    },
    {
        "document_id": "doc_ar_hist_synth_009",
        "source_id": "src_synth_ar_hist_bulaq_001",
        "printing_period": "19th_c_early_movable_type_1820_1880",
        "printing_region": "cairo_bulaq",
        "typeface_or_print_style": "historical_bulaq_naskh",
        "print_technology": "movable_type",
        "source_edition": "Bulaq Press Synthetic Edition 1288 AH (Fixture)",
        "font_file": "times.ttf",
        "scan_quality": "aged_yellowed_foxing",
        "damage_level": "moderate",
        "diacritics_regime": "partial",
    },
    {
        "document_id": "doc_ar_hist_synth_010",
        "source_id": "src_synth_ar_hist_litho_002",
        "printing_period": "late_19th_c_lithograph_1870_1910",
        "printing_region": "cairo_istanbul_lithograph",
        "typeface_or_print_style": "lithograph_dense_naskh",
        "print_technology": "lithograph",
        "source_edition": "Stone Lithograph Synthetic Edition 1315 AH (Fixture)",
        "font_file": "timesbd.ttf",
        "scan_quality": "aged_yellowed_foxing",
        "damage_level": "moderate",
        "diacritics_regime": "present",
    },
    {
        "document_id": "doc_ar_hist_synth_011",
        "source_id": "src_synth_ar_hist_maghreb_003",
        "printing_period": "late_19th_c_maghrebi_print_1880_1920",
        "printing_region": "fez_maghreb",
        "typeface_or_print_style": "maghrebi_early_print",
        "print_technology": "lithograph",
        "source_edition": "Fez Maghrebi Lithograph 1326 AH (Fixture)",
        "font_file": "tahoma.ttf",
        "scan_quality": "clean_archival_300dpi",
        "damage_level": "low",
        "diacritics_regime": "absent",
    },
    {
        "document_id": "doc_ar_hist_synth_012",
        "source_id": "src_synth_ar_hist_beirut_004",
        "printing_period": "early_20th_c_scholarly_press_1900_1940",
        "printing_region": "beirut_levant",
        "typeface_or_print_style": "levant_scholarly_naskh",
        "print_technology": "movable_type",
        "source_edition": "Beirut Scholarly Movable-Type 1929 CE (Fixture)",
        "font_file": "calibri.ttf",
        "scan_quality": "aged_yellowed_foxing",
        "damage_level": "moderate",
        "diacritics_regime": "partial",
    },
    {
        "document_id": "doc_ar_hist_synth_013",
        "source_id": "src_synth_ar_hist_bulaq_001",
        "printing_period": "19th_c_early_movable_type_1820_1880",
        "printing_region": "cairo_bulaq",
        "typeface_or_print_style": "historical_bulaq_naskh",
        "print_technology": "movable_type",
        "source_edition": "Bulaq Press Synthetic Edition 1293 AH (Fixture)",
        "font_file": "times.ttf",
        "scan_quality": "clean_archival_300dpi",
        "damage_level": "low",
        "diacritics_regime": "present",
    },
    {
        "document_id": "doc_ar_hist_synth_014",
        "source_id": "src_synth_ar_hist_litho_002",
        "printing_period": "late_19th_c_lithograph_1870_1910",
        "printing_region": "cairo_istanbul_lithograph",
        "typeface_or_print_style": "lithograph_dense_naskh",
        "print_technology": "lithograph",
        "source_edition": "Stone Lithograph Synthetic Edition 1320 AH (Fixture)",
        "font_file": "timesbd.ttf",
        "scan_quality": "ink_bleed_and_damaged_impression",
        "damage_level": "severe",
        "diacritics_regime": "absent",
    },
    {
        "document_id": "doc_ar_hist_synth_015",
        "source_id": "src_synth_ar_hist_maghreb_003",
        "printing_period": "late_19th_c_maghrebi_print_1880_1920",
        "printing_region": "fez_maghreb",
        "typeface_or_print_style": "maghrebi_early_print",
        "print_technology": "lithograph",
        "source_edition": "Fez Maghrebi Lithograph 1331 AH (Fixture)",
        "font_file": "tahoma.ttf",
        "scan_quality": "aged_yellowed_foxing",
        "damage_level": "moderate",
        "diacritics_regime": "partial",
    },
    {
        "document_id": "doc_ar_hist_synth_016",
        "source_id": "src_synth_ar_hist_beirut_004",
        "printing_period": "early_20th_c_scholarly_press_1900_1940",
        "printing_region": "beirut_levant",
        "typeface_or_print_style": "levant_scholarly_naskh",
        "print_technology": "movable_type",
        "source_edition": "Beirut Scholarly Movable-Type 1933 CE (Fixture)",
        "font_file": "calibri.ttf",
        "scan_quality": "clean_archival_300dpi",
        "damage_level": "low",
        "diacritics_regime": "present",
    },
    {
        "document_id": "doc_ar_hist_synth_017",
        "source_id": "src_synth_ar_hist_bulaq_001",
        "printing_period": "19th_c_early_movable_type_1820_1880",
        "printing_region": "cairo_bulaq",
        "typeface_or_print_style": "historical_bulaq_naskh",
        "print_technology": "movable_type",
        "source_edition": "Bulaq Press Synthetic Edition 1297 AH (Fixture)",
        "font_file": "times.ttf",
        "scan_quality": "aged_yellowed_foxing",
        "damage_level": "moderate",
        "diacritics_regime": "absent",
    },
    {
        "document_id": "doc_ar_hist_synth_018",
        "source_id": "src_synth_ar_hist_litho_002",
        "printing_period": "late_19th_c_lithograph_1870_1910",
        "printing_region": "cairo_istanbul_lithograph",
        "typeface_or_print_style": "lithograph_dense_naskh",
        "print_technology": "lithograph",
        "source_edition": "Stone Lithograph Synthetic Edition 1324 AH (Fixture)",
        "font_file": "timesbd.ttf",
        "scan_quality": "clean_archival_300dpi",
        "damage_level": "low",
        "diacritics_regime": "partial",
    },
    {
        "document_id": "doc_ar_hist_synth_019",
        "source_id": "src_synth_ar_hist_maghreb_003",
        "printing_period": "late_19th_c_maghrebi_print_1880_1920",
        "printing_region": "fez_maghreb",
        "typeface_or_print_style": "maghrebi_early_print",
        "print_technology": "lithograph",
        "source_edition": "Fez Maghrebi Lithograph 1335 AH (Fixture)",
        "font_file": "tahoma.ttf",
        "scan_quality": "ink_bleed_and_damaged_impression",
        "damage_level": "severe",
        "diacritics_regime": "present",
    },
    {
        "document_id": "doc_ar_hist_synth_020",
        "source_id": "src_synth_ar_hist_beirut_004",
        "printing_period": "early_20th_c_scholarly_press_1900_1940",
        "printing_region": "beirut_levant",
        "typeface_or_print_style": "levant_scholarly_naskh",
        "print_technology": "movable_type",
        "source_edition": "Beirut Scholarly Movable-Type 1938 CE (Fixture)",
        "font_file": "calibri.ttf",
        "scan_quality": "aged_yellowed_foxing",
        "damage_level": "moderate",
        "diacritics_regime": "partial",
    },
)

_HIST_SUBJECTS_VOCALIZED: tuple[str, ...] = (
    "العِلْمُ",
    "الحِكْمَةُ",
    "الكِتَابُ",
    "المُصَنِّفُ",
    "المَتْنُ",
    "الشَّرْحُ",
    "الفَصْلُ",
    "البَابُ",
    "المَسْئَلَةُ",
    "المَقَالَةُ",
    "الضَّوْءُ",
    "الظِّلُّ",
    "الغَايَةُ",
    "القَاعِدَةُ",
    "النُّسْخَةُ",
    "التَّنْبِيهُ",
)

_HIST_MODIFIERS_VOCALIZED: tuple[str, ...] = (
    "الشَّرِيفُ",
    "القَدِيمُ",
    "المُفِيدُ",
    "الصَّحِيحُ",
    "الظَّاهِرُ",
    "الجَلِيلُ",
    "الدَّقِيقُ",
    "الوَاضِحُ",
    "الأَوَّلُ",
    "العَتِيقُ",
    "المُحَقَّقُ",
    "البَاقِي",
)

_HIST_OBJECTS_VOCALIZED: tuple[str, ...] = (
    "نَصًّا",
    "شَرْحًا",
    "فَصْلًا",
    "مَطْلَبًا",
    "سَطْرًا",
    "وَرَقَةً",
    "مَسْئَلَةً",
    "رِسَالَةً",
    "مُؤَلَّفًا",
    "شَيْئًا",
    "طَبْعَةً",
    "حَاشِيَةً",
)

_HIST_VERBS_VOCALIZED: tuple[str, ...] = (
    "قَالَ",
    "ذَكَرَ",
    "نَقَلَ",
    "حَقَّقَ",
    "بَيَّنَ",
    "أَوْرَدَ",
    "ضَبَطَ",
    "رَتَّبَ",
)

_HIST_PHRASES_VOCALIZED: tuple[str, ...] = (
    "فِي الأُصُولِ",
    "عَلَى الصَّفْحَةِ",
    "مِنَ المَطْبَعَةِ",
    "بَيْنَ السُّطُورِ",
    "عِنْدَ الأَوَّلِينَ",
    "ضِمْنَ الكِتَابِ",
    "فِي الحَاشِيَةِ",
    "حَسَبَ النُّسْخَةِ",
)

# Rotating anchors covering 100% of ar_historical_print_v1 (95 chars) including ٮ ٯ ڢ ڧ ٭ ٰ ـ and abbreviations.
_HIST_RARE_ANCHORS_FULL: tuple[str, ...] = (
    "هٰذَا بَيَانٌ لِلنَّاسِ٭ ذٰلِكَ كِتَابٌ رَحْمٰنُ اهـ!",
    "الآيَةُ وَالإِشَارَةُ، أَثَرٌ فِي فُؤَادِ قَارِئٍ الخ.",
    "طُبِعَ الڢِڧْهُ وَالڢَصْلُ وَالڧَوَاعِدُ بِبِلَادِ الڢَاسِ.",
    "حَرْڢُ ٮَ وَ حَرْڢُ ٯْ٭ كـتـابُ مـعـرِفـةٍ، سـلـمـى.",
    "هَلْ ضُبِطَ النَّصُّ؟ نَعَمْ: [١٢٧٥ / 1858]٭",
    "«المِرْآةُ» أَوْ 'الأَصْلُ' وَ \"الفَرْعُ\" – بِدِقَّةٍ.",
    "ضَخْمٌ، ظَافِرٌ، طَرِيقٌ، غَزِيرٌ، ثَابِتٌ، ذَكِيٌّ.",
    "شُعَاعُ الضُّحَى يَهْدِي الحَائِرَ إِلَى الهُدَى؛ إِبْرٰهِيمُ.",
    "نِسْبَةُ النَّجَاحِ ٩٨٪ (0123456789) - ٠١٢٣٤٥٦٧٨٩.",
    "رُمُوزُ التَّشْكِيلِ: لـٓ و لـٔ و لـٕ؛ قَارِنْ: 100٪!",
    "لا أَثَرَ لِلْخَطَأِ فِي الأَوْرَاقِ الأُولَى, أَلَيْسَ كَذٰلِكَ?",
)

_EASTERN_TRANS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def _apply_historical_regime(
    text_vocalized: str,
    regime: str,
    *,
    line_idx: int,
) -> tuple[str, DiacriticsStatus]:
    if regime == "present":
        has_marks = any(ch in ARABIC_HARAKAT_MARKS for ch in text_vocalized)
        status = DiacriticsStatus.PRESENT if has_marks else DiacriticsStatus.ABSENT
        return text_vocalized, status

    if regime == "absent":
        stripped = strip_arabic_diacritics(text_vocalized)
        return stripped, DiacriticsStatus.ABSENT

    if regime == "partial":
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


def _build_historical_candidate(
    idx: int,
    rng: np.random.Generator,
    *,
    tradition_style: str,
) -> str:
    subj = _HIST_SUBJECTS_VOCALIZED[idx % len(_HIST_SUBJECTS_VOCALIZED)]
    mod = _HIST_MODIFIERS_VOCALIZED[(idx * 3 + int(rng.integers(0, 4))) % len(_HIST_MODIFIERS_VOCALIZED)]
    obj = _HIST_OBJECTS_VOCALIZED[(idx * 5 + int(rng.integers(0, 4))) % len(_HIST_OBJECTS_VOCALIZED)]
    verb = _HIST_VERBS_VOCALIZED[(idx * 7 + int(rng.integers(0, 3))) % len(_HIST_VERBS_VOCALIZED)]
    phrase = _HIST_PHRASES_VOCALIZED[(idx * 11 + int(rng.integers(0, 3))) % len(_HIST_PHRASES_VOCALIZED)]

    hijri_y = 1245 + ((idx * 17) % 105)
    hijri_e = str(hijri_y).translate(_EASTERN_TRANS)
    greg_y = 1830 + ((idx * 13) % 105)
    pct = 12 + ((idx * 19) % 85)
    pct_e = str(pct).translate(_EASTERN_TRANS)

    mode = idx % 8
    if tradition_style == "maghrebi_early_print":
        if mode % 3 == 0:
            return f"الڢَصْلُ {mod}٭ {verb} فِي الڢِڧْهِ ({hijri_e}) اهـ."
        if mode % 3 == 1:
            return f"ذٰلِكَ {subj} الڧَدِيمُ، نَڧَلَ {obj} بِالڧَلَمِ [{greg_y}]."
        return f"«الڧَوَاعِدُ» الڢَائِڧَةُ، {phrase}؛ {pct_e}٪."

    if mode == 0:
        return f"{subj} {mod}٭ {verb} {obj} {phrase} اهـ."
    if mode == 1:
        return f"{verb} {subj} {obj} ({hijri_e})؛ {phrase} الخ!"
    if mode == 2:
        return f"«{subj}» {mod}، وَالنُّسْخَةُ {pct_e}٪ - {hijri_e}٭"
    if mode == 3:
        return f"هَلْ {verb} {subj} [{greg_y}/{hijri_e}]؟ نَعَمْ."
    if mode == 4:
        return f"هٰذَا {obj} {mod}، 'سـطـرٌ' و \"كـتـابٌ\" اهـ."
    if mode == 5:
        return f"آثَارُ {subj}: {phrase}، لـٓ / لـٔ / لـٕ ({pct})."
    if mode == 6:
        return f"ذٰلِكَ {subj}، ضَابِطٌ ظَاهِرٌ وَرَسْمُ ٮَ وَ ٯْ٭"
    return f"سَنَةَ {hijri_e}: {verb} {subj} {mod}، {phrase}."


def _generate_historical_document_lines(
    *,
    num_lines: int,
    regime: str,
    tradition_style: str,
    doc_idx: int,
    seed: int,
    charset: CharacterSet,
    seen_global: set[str],
) -> list[tuple[str, DiacriticsStatus]]:
    rng = np.random.default_rng(seed + doc_idx * 409)
    result: list[tuple[str, DiacriticsStatus]] = []

    # Inject rotating rare anchors so train covers 100% (95/95) of ar_historical_print_v1.
    for anchor_offset in range(min(3, num_lines)):
        anchor_raw = _HIST_RARE_ANCHORS_FULL[(doc_idx * 3 + anchor_offset) % len(_HIST_RARE_ANCHORS_FULL)]
        for extra in ("", f" ({doc_idx + 1})", f" [{doc_idx + 1}]", f" - {doc_idx + 1}"):
            cand_v = unicodedata.normalize("NFC", anchor_raw + extra)
            cand_txt, status = _apply_historical_regime(cand_v, regime, line_idx=doc_idx + anchor_offset)
            cand_txt = unicodedata.normalize("NFC", cand_txt)
            if cand_txt not in seen_global and len(cand_txt) <= 76:
                charset.encode(cand_txt, profile_id="ar_historical_print", reject_special_tokens=True)
                seen_global.add(cand_txt)
                result.append((cand_txt, status))
                break

    step = 0
    while len(result) < num_lines:
        if step % 5 == 2:
            raw_v = _HIST_RARE_ANCHORS_FULL[(doc_idx + step) % len(_HIST_RARE_ANCHORS_FULL)] + f" ({10 + doc_idx * 5 + step})"
        else:
            raw_v = _build_historical_candidate(
                doc_idx * 43 + step, rng, tradition_style=tradition_style
            )
        raw_v = unicodedata.normalize("NFC", raw_v)
        txt, status = _apply_historical_regime(raw_v, regime, line_idx=step)
        txt = unicodedata.normalize("NFC", txt)
        step += 1
        if txt in seen_global or len(txt) > 76:
            continue
        charset.encode(txt, profile_id="ar_historical_print", reject_special_tokens=True)
        seen_global.add(txt)
        result.append((txt, status))

    return result


def _apply_foxing_and_vignette(page_arr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply warm archival edge darkening and subtle low-contrast foxing spots."""
    h, w, _ = page_arr.shape
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    radial = np.clip((xx * xx + yy * yy) * 0.5, 0.0, 1.0)
    out = page_arr.astype(np.float32) - (radial[:, :, None] * np.array([6.0, 9.0, 13.0], dtype=np.float32))

    # 18 low-contrast oxidation foxing spots (intentionally well above ink threshold).
    for _ in range(18):
        cy = int(rng.integers(20, h - 20))
        cx = int(rng.integers(20, w - 20))
        rad = float(rng.integers(5, 16))
        y0, y1 = max(0, int(cy - rad * 2)), min(h, int(cy + rad * 2))
        x0, x1 = max(0, int(cx - rad * 2)), min(w, int(cx + rad * 2))
        ly, lx = np.ogrid[y0:y1, x0:x1]
        dist2 = (ly - cy) ** 2 + (lx - cx) ** 2
        spot = np.exp(-dist2 / max(1.0, 0.65 * rad * rad)).astype(np.float32)
        tint = np.array([15.0, 22.0, 30.0], dtype=np.float32).reshape(1, 1, 3)
        out[y0:y1, x0:x1] -= spot[:, :, None] * tint

    return round_clip_uint8(out)


def _render_historical_synthetic_page(
    *,
    lines: list[str],
    font_file: str,
    damage_level: str,
    seed: int,
    page_width: int = 1280,
    page_height: int = 980,
) -> tuple[np.ndarray, list[BoundingBox]]:
    """Render upright RTL historical print lines with physical archival paper & bleed simulation."""
    rng = np.random.default_rng(seed)

    if damage_level == "low":
        bg_rgb = (int(rng.integers(243, 249)), int(rng.integers(239, 245)), int(rng.integers(228, 236)))
        ink_rgb = (int(rng.integers(22, 34)), int(rng.integers(20, 30)), int(rng.integers(18, 26)))
        font_size_pt = 21.0
    elif damage_level == "moderate":
        bg_rgb = (int(rng.integers(224, 234)), int(rng.integers(212, 224)), int(rng.integers(184, 198)))
        ink_rgb = (int(rng.integers(40, 54)), int(rng.integers(34, 46)), int(rng.integers(28, 38)))
        font_size_pt = 20.5
    elif damage_level == "severe":
        bg_rgb = (int(rng.integers(212, 222)), int(rng.integers(198, 208)), int(rng.integers(170, 182)))
        ink_rgb = (int(rng.integers(52, 68)), int(rng.integers(44, 58)), int(rng.integers(36, 48)))
        font_size_pt = 20.0
    else:
        raise ValueError(f"Unsupported damage_level={damage_level!r}.")

    page_arr = np.empty((page_height, page_width, 3), dtype=np.uint8)
    page_arr[:, :, 0] = bg_rgb[0]
    page_arr[:, :, 1] = bg_rgb[1]
    page_arr[:, :, 2] = bg_rgb[2]

    if damage_level in ("moderate", "severe"):
        page_arr = _apply_foxing_and_vignette(page_arr, rng)

    bboxes: list[BoundingBox] = []
    # Keep track of clean foreground ink mask to synthesize verso bleed-through & broken impressions.
    fg_mask_full = np.zeros((page_height, page_width), dtype=np.float32)
    y_cursor = 48
    y_step = 98
    right_margin = 68

    placements: list[tuple[int, int, int, int, np.ndarray]] = []
    for text in lines:
        insp = render_rtl_line_with_harfbuzz(
            text,
            font_file=font_file,
            font_size_pt=font_size_pt,
            dpi=144,
            bg_rgb=(255, 255, 255),
            ink_rgb=(0, 0, 0),
            pad_x=12,
            pad_y=10,
        )
        # Recover clean alpha in [0, 1] from black-on-white render.
        alpha = np.clip((255.0 - insp.image_rgb.mean(axis=2)) / 255.0, 0.0, 1.0).astype(np.float32)
        ch, cw = alpha.shape
        x1 = page_width - right_margin - int(rng.integers(-6, 8))
        x0 = max(24, x1 - cw)
        if x0 + cw > page_width:
            x0 = page_width - cw
        y0 = y_cursor + int(rng.integers(-3, 4))
        y1 = min(page_height - 8, y0 + ch)
        paste_h = y1 - y0
        paste_w = min(cw, page_width - x0)

        crop_alpha = alpha[:paste_h, :paste_w]
        fg_mask_full[y0:y1, x0 : x0 + paste_w] = np.maximum(
            fg_mask_full[y0:y1, x0 : x0 + paste_w], crop_alpha
        )
        placements.append((x0, y0, x0 + paste_w, y1, crop_alpha))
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

    work = page_arr.astype(np.float32)
    if damage_level == "severe":
        # Verso ink bleed-through: mirror horizontally + vertical shift + soft Gaussian blur at gentle alpha.
        verso = np.roll(fg_mask_full[:, ::-1], shift=14, axis=0)
        verso_u8 = round_clip_uint8(verso * 255.0)
        verso_blurred = (
            gaussian_blur(verso_u8, kernel_size=5, sigma=1.4, border_mode=BorderMode.REFLECT).data.astype(
                np.float32
            )
            / 255.0
        )
        bleed_alpha = np.clip(verso_blurred * 0.14, 0.0, 0.14)[:, :, None]
        bleed_tint = np.array([92.0, 78.0, 62.0], dtype=np.float32).reshape(1, 1, 3)
        work = work * (1.0 - bleed_alpha) + bleed_tint * bleed_alpha

    # Composite foreground letterpress/lithograph ink onto aged/bleed paper.
    ink_arr = np.array(ink_rgb, dtype=np.float32).reshape(1, 1, 3)
    fg_alpha = fg_mask_full.copy()
    if damage_level == "severe":
        # Broken/starved lead-type micro-dropout: weaken small 1px ink points slightly without erasing full dots.
        dropout = (rng.random(fg_alpha.shape) < 0.06) & (fg_alpha > 0.45)
        fg_alpha = np.where(dropout, fg_alpha * 0.62, fg_alpha)

    fg_alpha_3 = fg_alpha[:, :, None]
    work = work * (1.0 - fg_alpha_3) + ink_arr * fg_alpha_3

    if damage_level == "low":
        noise = rng.normal(loc=0.0, scale=1.5, size=work.shape)
        work = work + noise
    elif damage_level == "moderate":
        noise = rng.normal(loc=0.0, scale=4.0, size=work.shape)
        work = work + noise
    elif damage_level == "severe":
        # Mild optical blur per channel via from-scratch P02 gaussian_blur.
        blurred_ch = [
            gaussian_blur(round_clip_uint8(work[:, :, c]), kernel_size=3, sigma=0.55, border_mode=BorderMode.REFLECT).data.astype(np.float32)
            for c in range(3)
        ]
        work = np.stack(blurred_ch, axis=2) + rng.normal(loc=0.0, scale=6.0, size=work.shape)

    return np.ascontiguousarray(round_clip_uint8(work)), bboxes


def prepare_ar_historical_synthetic_experiment(
    output_dir: str | Path,
    *,
    num_documents: int = 20,
    pages_per_document: int = 3,
    lines_per_page: int = 9,
    seed: int = 42,
) -> SyntheticExperimentArtifacts:
    """Create a labeled multi-tradition synthetic historical Arabic dataset & leakage-safe manifest."""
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
        "src_synth_ar_hist_bulaq_001,ar_historical_print,synthetic_project_fixture,MIRAS Synthetic Historical Bulaq Press,MIRAS OCR Project,Local Historical HarfBuzz Generator,1820-1880,ar,Arab,printed,historical_bulaq_naskh,true,synth_ar_hist_bulaq_001,local://synthetic/ar_historical_print/bulaq,2026-12-08,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (MIRAS OCR synthetic fixture),lead_reviewer_01,2026-12-08,Approved synthetic 19th-c Bulaq movable-type historical Arabic fixture.",
        "src_synth_ar_hist_litho_002,ar_historical_print,synthetic_project_fixture,MIRAS Synthetic Historical Lithograph,MIRAS OCR Project,Local Historical HarfBuzz Generator,1870-1910,ar,Arab,printed,lithograph_dense_naskh,true,synth_ar_hist_litho_002,local://synthetic/ar_historical_print/litho,2026-12-08,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (MIRAS OCR synthetic fixture),lead_reviewer_01,2026-12-08,Approved synthetic late-19th-c stone lithograph historical Arabic fixture.",
        "src_synth_ar_hist_maghreb_003,ar_historical_print,synthetic_project_fixture,MIRAS Synthetic Historical Maghrebi Print,MIRAS OCR Project,Local Historical HarfBuzz Generator,1880-1920,ar,Arab,printed,maghrebi_early_print,true,synth_ar_hist_maghreb_003,local://synthetic/ar_historical_print/maghreb,2026-12-08,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (MIRAS OCR synthetic fixture),lead_reviewer_01,2026-12-08,Approved synthetic Maghrebi early print fixture preserving feh (U+06A2) and qaf (U+06A7).",
        "src_synth_ar_hist_beirut_004,ar_historical_print,synthetic_project_fixture,MIRAS Synthetic Historical Beirut Press,MIRAS OCR Project,Local Historical HarfBuzz Generator,1900-1940,ar,Arab,printed,levant_scholarly_naskh,true,synth_ar_hist_beirut_004,local://synthetic/ar_historical_print/beirut,2026-12-08,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (MIRAS OCR synthetic fixture),lead_reviewer_01,2026-12-08,Approved synthetic early-20th-c Beirut scholarly press fixture.",
        "src_ext_makhzan_candidate_001,ar_historical_print,external_research_dataset_candidate,OpenITI MAKHZAN Historical Print Subset (Candidate),Various Historical Authors,OpenITI / Zenodo Release 2026.1.2,Historical,ar,Arab,printed,printed_historical,false,zenodo_19861912_subset,https://doi.org/10.5281/zenodo.19861912,2026-12-08,review_required,CC-BY-NC-SA-4.0_unverified_local_check,local_inspection,false,local_research_only,Cite Allen et al. (2026) and verify share-alike terms before download or training,,,Governance control fixture excluded automatically by splitter.",
        "src_control_ottoman_print_998,ottoman_print,synthetic_project_fixture,MIRAS Ottoman Print Script Separation Control,MIRAS OCR Project,Local Control Fixture,1910,ota,Arab,printed,nesih_print,true,ctrl_ota_998,local://control/ottoman_print/998,2026-12-08,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (control fixture),lead_reviewer_01,2026-12-08,Approved Ottoman Turkish control page verifying Arabic-script language isolation.",
    ]
    registry_path = out_root / "experiment_source_registry.csv"
    registry_path.write_text("\n".join(reg_rows) + "\n", encoding="utf-8")

    from src.model.charset import CharacterSet

    prof_reg = ProfileRegistry.from_yaml_file()
    hist_spec = prof_reg.get("ar_historical_print", allow_aliases=False)
    ota_spec = prof_reg.get("ottoman_print", allow_aliases=False)
    charset = CharacterSet.for_profile("ar_historical_print", registry=prof_reg)
    src_reg = SourceRegistry.from_csv(registry_path, profile_registry=prof_reg)

    page_docs: list[PageAnnotationDocument] = []
    page_dhashes: dict[str, str] = {}
    doc_meta: dict[str, dict[str, Any]] = {}
    seen_global: set[str] = set()

    for d_idx in range(num_documents):
        spec = _AR_HIST_DOCUMENT_SPECS[d_idx % len(_AR_HIST_DOCUMENT_SPECS)]
        doc_id = f"doc_ar_hist_synth_{d_idx + 1:03d}"
        doc_meta[doc_id] = {
            "document_id": doc_id,
            "source_id": spec["source_id"],
            "profile_id": "ar_historical_print",
            "language_code": "ar",
            "script_code": "Arab",
            "language_verification_note": (
                "Verified classical/historical Arabic synthetic corpus; language_code='ar' recorded "
                "explicitly in source registry rather than inferred from script."
            ),
            "printing_period": spec["printing_period"],
            "printing_region": spec["printing_region"],
            "typeface_or_print_style": spec["typeface_or_print_style"],
            "font_style": spec["typeface_or_print_style"],
            "print_technology": spec["print_technology"],
            "source_edition": spec["source_edition"],
            "scan_quality": spec["scan_quality"],
            "damage_level": spec["damage_level"],
            "diacritics_regime": spec["diacritics_regime"],
            "editorial_transcription_policy_id": "ar_historical_diplomatic_v1",
            "policy_approval_status": "approved_synthetic_default_pending_real_corpus_review",
            "has_marginalia_or_handwritten_notes": False,
            "marginalia_separation_policy": "primary_and_footnote_printed_streams_only",
            "font_file": spec["font_file"],
            "experiment_kind": "synthetic_historical_typography_benchmark_not_real_archival_scans",
        }

        doc_lines = _generate_historical_document_lines(
            num_lines=pages_per_document * lines_per_page,
            regime=spec["diacritics_regime"],
            tradition_style=spec["typeface_or_print_style"],
            doc_idx=d_idx,
            seed=seed,
            charset=charset,
            seen_global=seen_global,
        )

        for p_idx in range(pages_per_document):
            page_id = f"page_ar_hist_synth_{d_idx + 1:03d}_p{p_idx + 1:02d}"
            chunk = doc_lines[p_idx * lines_per_page : (p_idx + 1) * lines_per_page]
            page_texts = [txt for txt, _ in chunk]

            rgb_arr, bboxes = _render_historical_synthetic_page(
                lines=page_texts,
                font_file=spec["font_file"],
                damage_level=spec["damage_level"],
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
                    profile_id=hist_spec.profile_id,
                    normalization_policy_id=hist_spec.normalization_policy_id,
                    annotation_type=AnnotationType.TEXT_LINE,
                )
                line_id = f"line_{l_idx + 1:04d}"
                events = (
                    AuditEvent(
                        event_id=f"evt_{page_id}_{l_idx}_1",
                        timestamp_utc="2026-12-08T00:00:00+00:00",
                        actor_id="annotator_ar_hist_synth",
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
                        annotator_id="annotator_ar_hist_synth",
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
                profile_id=hist_spec.profile_id,
                language_code=hist_spec.language_code,
                script_code=hist_spec.script_code,
                reading_direction=hist_spec.reading_direction,
                text_modality=hist_spec.text_modality,
                handwriting_style=None,
                writer_id=None,
                normalization_policy_id=hist_spec.normalization_policy_id,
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

    # Governance Control 1: Unreviewed OpenITI MAKHZAN candidate (license_status=review_required).
    unrev_txt = "نموذج من مصدر لم تكتمل مراجعة ترخيصه."
    unrev_arr, unrev_boxes = _render_historical_synthetic_page(
        lines=[unrev_txt], font_file="times.ttf", damage_level="low", seed=seed + 9997
    )
    unrev_path = (pages_dir / "doc_unreviewed_makhzan_997_p01.png").resolve()
    Image.fromarray(unrev_arr, mode="RGB").save(unrev_path, format="PNG")
    unrev_sha = compute_file_sha256(unrev_path)
    unrev_norm, unrev_srch, unrev_toks, unrev_unc = build_derived_texts_for_line(
        unrev_txt,
        profile_id=hist_spec.profile_id,
        normalization_policy_id=hist_spec.normalization_policy_id,
        annotation_type=AnnotationType.TEXT_LINE,
    )
    unrev_doc = PageAnnotationDocument(
        schema_version="p04_page_annotations_v1",
        saved_at_utc="2026-12-08T00:02:00+00:00",
        source_id="src_ext_makhzan_candidate_001",
        document_id="doc_unreviewed_makhzan_997",
        page_id="page_unreviewed_makhzan_997_p01",
        page_index=0,
        page_image_rel_path=unrev_path.relative_to(out_root).as_posix(),
        page_image_sha256=unrev_sha,
        page_width=int(unrev_arr.shape[1]),
        page_height=int(unrev_arr.shape[0]),
        profile_id=hist_spec.profile_id,
        language_code=hist_spec.language_code,
        script_code=hist_spec.script_code,
        reading_direction=hist_spec.reading_direction,
        text_modality=hist_spec.text_modality,
        handwriting_style=None,
        writer_id=None,
        normalization_policy_id=hist_spec.normalization_policy_id,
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
                text_raw=unrev_txt,
                text_normalized=unrev_norm,
                text_search=unrev_srch,
                diacritics_status=DiacriticsStatus.ABSENT,
                special_tokens_used=unrev_toks,
                has_uncertainty=unrev_unc,
                uncertainty_notes="",
                annotator_id="annotator_ar_hist_synth",
                annotated_at_utc="2026-12-08T00:00:00+00:00",
                review_status=ReviewStatus.PENDING_REVIEW,
                reviewer_id=None,
                reviewed_at_utc=None,
                audit_trail=(
                    AuditEvent(
                        event_id="evt_unrev_hist_997_1",
                        timestamp_utc="2026-12-08T00:00:00+00:00",
                        actor_id="annotator_ar_hist_synth",
                        actor_role=ActorRole.ANNOTATOR,
                        action=AuditAction.CREATED,
                        previous_text_raw=None,
                        new_text_raw=unrev_txt,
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
    page_dhashes["page_unreviewed_makhzan_997_p01"] = compute_page_dhash(unrev_arr)

    # Governance Control 2: Ottoman Turkish Arabic-script print (profile_id=ottoman_print, language_code=ota).
    ota_txt = "پاشا چشمهسی گوزلڭ"
    ota_arr, ota_boxes = _render_historical_synthetic_page(
        lines=[ota_txt], font_file="times.ttf", damage_level="low", seed=seed + 9998
    )
    ota_path = (pages_dir / "doc_control_ottoman_998_p01.png").resolve()
    Image.fromarray(ota_arr, mode="RGB").save(ota_path, format="PNG")
    ota_sha = compute_file_sha256(ota_path)
    ota_norm, ota_srch, ota_toks, ota_unc = build_derived_texts_for_line(
        ota_txt,
        profile_id=ota_spec.profile_id,
        normalization_policy_id=ota_spec.normalization_policy_id,
        annotation_type=AnnotationType.TEXT_LINE,
    )
    ota_doc = PageAnnotationDocument(
        schema_version="p04_page_annotations_v1",
        saved_at_utc="2026-12-08T00:02:00+00:00",
        source_id="src_control_ottoman_print_998",
        document_id="doc_control_ottoman_998",
        page_id="page_control_ottoman_998_p01",
        page_index=0,
        page_image_rel_path=ota_path.relative_to(out_root).as_posix(),
        page_image_sha256=ota_sha,
        page_width=int(ota_arr.shape[1]),
        page_height=int(ota_arr.shape[0]),
        profile_id=ota_spec.profile_id,
        language_code=ota_spec.language_code,
        script_code=ota_spec.script_code,
        reading_direction=ota_spec.reading_direction,
        text_modality=ota_spec.text_modality,
        handwriting_style=None,
        writer_id=None,
        normalization_policy_id=ota_spec.normalization_policy_id,
        lines=(
            LineAnnotationRecord(
                line_id="line_0001",
                order_index=0,
                stream=StreamKind.PRIMARY,
                region_id=None,
                annotation_type=AnnotationType.TEXT_LINE,
                bbox=ota_boxes[0],
                polygon=None,
                crop_rel_path=None,
                crop_sha256=None,
                text_raw=ota_txt,
                text_normalized=ota_norm,
                text_search=ota_srch,
                diacritics_status=DiacriticsStatus.ABSENT,
                special_tokens_used=ota_toks,
                has_uncertainty=ota_unc,
                uncertainty_notes="",
                annotator_id="annotator_ar_hist_synth",
                annotated_at_utc="2026-12-08T00:00:00+00:00",
                review_status=ReviewStatus.ACCEPTED,
                reviewer_id="lead_reviewer_01",
                reviewed_at_utc="2026-12-08T00:01:00+00:00",
                audit_trail=(
                    AuditEvent(
                        event_id="evt_ota_998_1",
                        timestamp_utc="2026-12-08T00:00:00+00:00",
                        actor_id="annotator_ar_hist_synth",
                        actor_role=ActorRole.ANNOTATOR,
                        action=AuditAction.CREATED,
                        previous_text_raw=None,
                        new_text_raw=ota_txt,
                        previous_bbox=None,
                        new_bbox=ota_boxes[0],
                        previous_review_status=None,
                        new_review_status=ReviewStatus.PENDING_REVIEW,
                    ),
                    AuditEvent(
                        event_id="evt_ota_998_2",
                        timestamp_utc="2026-12-08T00:01:00+00:00",
                        actor_id="lead_reviewer_01",
                        actor_role=ActorRole.REVIEWER,
                        action=AuditAction.ACCEPTED,
                        previous_text_raw=ota_txt,
                        new_text_raw=ota_txt,
                        previous_bbox=ota_boxes[0],
                        new_bbox=ota_boxes[0],
                        previous_review_status=ReviewStatus.PENDING_REVIEW,
                        new_review_status=ReviewStatus.ACCEPTED,
                    ),
                ),
            ),
        ),
    )
    page_docs.append(ota_doc)
    page_dhashes["page_control_ottoman_998_p01"] = compute_page_dhash(ota_arr)

    # Governance Control 3: Approved historical page with marginalia stream + [[LACUNA]]/[[UNCERTAIN:...]] tokens.
    gov_lines = ["حاشية: انظر الأصل", "باب [[LACUNA]] الأول [[UNCERTAIN:مكتوب]]"]
    gov_arr, gov_boxes = _render_historical_synthetic_page(
        lines=["حاشية: انظر الأصل", "باب ..... الأول مكتوب"],
        font_file="times.ttf",
        damage_level="moderate",
        seed=seed + 9999,
    )
    gov_path = (pages_dir / "doc_ar_hist_gov_control_999_p01.png").resolve()
    Image.fromarray(gov_arr, mode="RGB").save(gov_path, format="PNG")
    gov_sha = compute_file_sha256(gov_path)
    gov_records: list[LineAnnotationRecord] = []
    for g_idx, (g_txt, g_stream) in enumerate(
        zip(gov_lines, (StreamKind.MARGINALIA, StreamKind.PRIMARY))
    ):
        g_norm, g_srch, g_toks, g_unc = build_derived_texts_for_line(
            g_txt,
            profile_id=hist_spec.profile_id,
            normalization_policy_id=hist_spec.normalization_policy_id,
            annotation_type=AnnotationType.TEXT_LINE,
        )
        gov_records.append(
            LineAnnotationRecord(
                line_id=f"line_{g_idx + 1:04d}",
                order_index=g_idx,
                stream=g_stream,
                region_id=None,
                annotation_type=AnnotationType.TEXT_LINE,
                bbox=gov_boxes[g_idx],
                polygon=None,
                crop_rel_path=None,
                crop_sha256=None,
                text_raw=g_txt,
                text_normalized=g_norm,
                text_search=g_srch,
                diacritics_status=DiacriticsStatus.ABSENT,
                special_tokens_used=g_toks,
                has_uncertainty=g_unc,
                uncertainty_notes="Governance control line preserved in GT, excluded from CTC splits.",
                annotator_id="annotator_ar_hist_synth",
                annotated_at_utc="2026-12-08T00:00:00+00:00",
                review_status=ReviewStatus.ACCEPTED,
                reviewer_id="lead_reviewer_01",
                reviewed_at_utc="2026-12-08T00:01:00+00:00",
                audit_trail=(
                    AuditEvent(
                        event_id=f"evt_gov_999_{g_idx}_1",
                        timestamp_utc="2026-12-08T00:00:00+00:00",
                        actor_id="annotator_ar_hist_synth",
                        actor_role=ActorRole.ANNOTATOR,
                        action=AuditAction.CREATED,
                        previous_text_raw=None,
                        new_text_raw=g_txt,
                        previous_bbox=None,
                        new_bbox=gov_boxes[g_idx],
                        previous_review_status=None,
                        new_review_status=ReviewStatus.PENDING_REVIEW,
                    ),
                    AuditEvent(
                        event_id=f"evt_gov_999_{g_idx}_2",
                        timestamp_utc="2026-12-08T00:01:00+00:00",
                        actor_id="lead_reviewer_01",
                        actor_role=ActorRole.REVIEWER,
                        action=AuditAction.ACCEPTED,
                        previous_text_raw=g_txt,
                        new_text_raw=g_txt,
                        previous_bbox=gov_boxes[g_idx],
                        new_bbox=gov_boxes[g_idx],
                        previous_review_status=ReviewStatus.PENDING_REVIEW,
                        new_review_status=ReviewStatus.ACCEPTED,
                    ),
                ),
            )
        )
    gov_doc = PageAnnotationDocument(
        schema_version="p04_page_annotations_v1",
        saved_at_utc="2026-12-08T00:02:00+00:00",
        source_id="src_synth_ar_hist_bulaq_001",
        document_id="doc_ar_hist_gov_control_999",
        page_id="page_ar_hist_gov_control_999_p01",
        page_index=0,
        page_image_rel_path=gov_path.relative_to(out_root).as_posix(),
        page_image_sha256=gov_sha,
        page_width=int(gov_arr.shape[1]),
        page_height=int(gov_arr.shape[0]),
        profile_id=hist_spec.profile_id,
        language_code=hist_spec.language_code,
        script_code=hist_spec.script_code,
        reading_direction=hist_spec.reading_direction,
        text_modality=hist_spec.text_modality,
        handwriting_style=None,
        writer_id=None,
        normalization_policy_id=hist_spec.normalization_policy_id,
        lines=tuple(gov_records),
    )
    saved_gov_doc, _ = save_page_annotations(
        gov_doc,
        annotations_dir / "page_ar_hist_gov_control_999_p01.annotations.json",
        source_image_path=gov_path,
        export_crops_dir=crops_dir,
        relative_to_dir=out_root,
    )
    page_docs.append(saved_gov_doc)
    page_dhashes["page_ar_hist_gov_control_999_p01"] = compute_page_dhash(gov_arr)

    split_cfg = SplitConfig(
        profile_id="ar_historical_print",
        dataset_version="ar_hist_synth_exp_v0.1.0",
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=seed,
        split_granularity="document_or_writer",
        require_second_review=True,
        allowed_streams=("primary", "footnote"),
        exclude_special_token_lines=True,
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
        manifests_dir / "ar_historical_print_synth_v0.1.0.json",
    )

    for split_name in ("train", "val", "test"):
        for entry in manifest["splits"][split_name]:
            if entry["document_id"] in doc_meta:
                doc_meta[entry["document_id"]]["split"] = split_name

    meta_payload = {
        "schema_version": HISTORICAL_DOC_META_SCHEMA_VERSION,
        "profile_id": "ar_historical_print",
        "experiment_kind": "synthetic_historical_typography_benchmark_not_real_archival_scans",
        "warning": (
            "This dataset consists of synthetic Windows TrueType renders with simulated paper aging, "
            "foxing, verso ink bleed-through, and broken-type micro-dropout for Phase P08 pipeline "
            "validation. It is NOT a substitute for real archival historical Arabic imprints or "
            "philological ground-truth sign-off."
        ),
        "documents": doc_meta,
    }
    validate_historical_document_metadata(
        meta_payload,
        manifest_document_ids=sorted(doc_meta.keys()),
    )

    doc_meta_path = out_root / "document_metadata.json"
    doc_meta_path.write_text(
        json.dumps(meta_payload, indent=2, ensure_ascii=False) + "\n",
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
