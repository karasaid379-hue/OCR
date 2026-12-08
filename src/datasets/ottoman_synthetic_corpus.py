"""Explicitly labeled synthetic multi-tradition Ottoman Turkish printed (matbu) benchmark builder (P09)."""

from __future__ import annotations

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
from src.datasets.ar_historical_synthetic_corpus import _render_historical_synthetic_page
from src.datasets.hashing import compute_page_dhash
from src.datasets.ottoman_audit import (
    OTTOMAN_DOC_META_SCHEMA_VERSION,
    audit_ottoman_orthography_and_encoding,
    validate_ottoman_document_metadata,
)
from src.datasets.profiles import ProfileRegistry
from src.datasets.source_registry import EXPECTED_CSV_COLUMNS, SourceRegistry
from src.datasets.splitter import SplitConfig, build_leakage_safe_split_manifest, save_split_manifest
from src.datasets.tr_synthetic_corpus import SyntheticExperimentArtifacts
from src.ingestion.validators import compute_file_sha256
from src.layout_analysis.models import StreamKind
from src.unicode_text.arabic_unicode import ARABIC_HARAKAT_MARKS, strip_arabic_diacritics
from src.unicode_text.rtl_display import resolve_arabic_font_path

if TYPE_CHECKING:
    from src.model.charset import CharacterSet

# Verified 100%-coverage fonts for ottoman_arabic_print_v1 (110/110 chars).
# DUBAI-REGULAR.TTF is intentionally excluded because it lacks U+06AD (ڭ) and U+06C0 (ۀ).
_VERIFIED_OTTOMAN_FONTS: tuple[str, ...] = (
    "times.ttf",
    "timesbd.ttf",
    "tahoma.ttf",
    "calibri.ttf",
    "arial.ttf",
)

# 20 independent Ottoman matbu documents across 4 print traditions/periods, 3 damage levels,
# 3 diacritics regimes, and 3 orthographic pointing regimes.
_OTA_DOCUMENT_SPECS: tuple[dict[str, str], ...] = (
    {
        "document_id": "doc_ota_print_synth_001",
        "source_id": "src_synth_ota_tanzimat_001",
        "printing_period": "tanzimat_matbu_1839_1876",
        "publication_or_work": "Takvim-i Vekayi ve Maarif Nizamnamesi (Synthetic Edition)",
        "volume_info": "Cilt 1, Cuz 1",
        "page_range": "pp. 1-3",
        "printing_region": "istanbul_dersaadet",
        "typeface_or_print_style": "matbu_nesih_classical",
        "print_technology": "movable_type",
        "source_edition": "Matbaa-i Amire Synthetic Edition 1286 AH (Fixture)",
        "language_mixture_note": "Ottoman Turkish administrative prose with Arabic/Persian terminology (elsine-i selase)",
        "orthographic_pointing_regime": "classical_unpointed_kef",
        "font_file": "times.ttf",
        "scan_quality": "clean_archival_300dpi",
        "damage_level": "low",
        "diacritics_regime": "absent",
    },
    {
        "document_id": "doc_ota_print_synth_002",
        "source_id": "src_synth_ota_hamidian_002",
        "printing_period": "hamidian_book_print_1876_1908",
        "publication_or_work": "Mecelle-i Ahkam-i Adliyye (Synthetic Edition)",
        "volume_info": "Cilt 2, Kitab 1",
        "page_range": "pp. 12-14",
        "printing_region": "istanbul_babiali",
        "typeface_or_print_style": "matbu_nesih_book_bold",
        "print_technology": "movable_type",
        "source_edition": "Babiali Hurufat Synthetic Edition 1304 AH (Fixture)",
        "language_mixture_note": "Ottoman legal Turkish with Arabic jurisprudential terms and Persian izafet",
        "orthographic_pointing_regime": "mixed_transitional_matbu",
        "font_file": "timesbd.ttf",
        "scan_quality": "aged_yellowed_foxing",
        "damage_level": "moderate",
        "diacritics_regime": "partial",
    },
    {
        "document_id": "doc_ota_print_synth_003",
        "source_id": "src_synth_ota_press_003",
        "printing_period": "second_constitutional_press_1908_1922",
        "publication_or_work": "Servet-i Funun ve Ikdam Mecmuasi (Synthetic Edition)",
        "volume_info": "Sene 19, Numara 984",
        "page_range": "pp. 4-6",
        "printing_region": "izmir_salonika_press",
        "typeface_or_print_style": "matbu_newspaper_compact",
        "print_technology": "movable_type",
        "source_edition": "Mesrutiyet Matbaasi Synthetic Edition 1326 AH (Fixture)",
        "language_mixture_note": "Ottoman literary/journalistic Turkish with Persian compounds and European loanwords",
        "orthographic_pointing_regime": "late_ottoman_explicit_gef_nef",
        "font_file": "tahoma.ttf",
        "scan_quality": "ink_bleed_and_damaged_impression",
        "damage_level": "severe",
        "diacritics_regime": "absent",
    },
    {
        "document_id": "doc_ota_print_synth_004",
        "source_id": "src_synth_ota_lexicon_004",
        "printing_period": "late_ottoman_lexicon_litho_1895_1928",
        "publication_or_work": "Kamus-i Turki ve Maarif Risalesi (Synthetic Edition)",
        "volume_info": "Cilt 1, Kisim 2",
        "page_range": "pp. 41-43",
        "printing_region": "istanbul_cairo_ottoman",
        "typeface_or_print_style": "matbu_pointed_reform_lithograph",
        "print_technology": "lithograph",
        "source_edition": "Dersaadet Tas Baski Synthetic Edition 1318 AH (Fixture)",
        "language_mixture_note": "Lexicographic Ottoman Turkish with explicit gef/nef pointing and Arabic vocalized citations",
        "orthographic_pointing_regime": "late_ottoman_explicit_gef_nef",
        "font_file": "calibri.ttf",
        "scan_quality": "clean_archival_300dpi",
        "damage_level": "low",
        "diacritics_regime": "present",
    },
    {
        "document_id": "doc_ota_print_synth_005",
        "source_id": "src_synth_ota_tanzimat_001",
        "printing_period": "tanzimat_matbu_1839_1876",
        "publication_or_work": "Tarih-i Cevdet (Synthetic Edition)",
        "volume_info": "Cilt 3",
        "page_range": "pp. 101-103",
        "printing_region": "istanbul_dersaadet",
        "typeface_or_print_style": "matbu_nesih_classical",
        "print_technology": "movable_type",
        "source_edition": "Matbaa-i Amire Synthetic Edition 1288 AH (Fixture)",
        "language_mixture_note": "Ottoman historical chronicle with Arabic dates and Persian izafet",
        "orthographic_pointing_regime": "classical_unpointed_kef",
        "font_file": "times.ttf",
        "scan_quality": "ink_bleed_and_damaged_impression",
        "damage_level": "severe",
        "diacritics_regime": "partial",
    },
    {
        "document_id": "doc_ota_print_synth_006",
        "source_id": "src_synth_ota_hamidian_002",
        "printing_period": "hamidian_book_print_1876_1908",
        "publication_or_work": "Usul-i Insa ve Kitabet (Synthetic Edition)",
        "volume_info": "Cilt 1",
        "page_range": "pp. 22-24",
        "printing_region": "istanbul_babiali",
        "typeface_or_print_style": "matbu_nesih_book_bold",
        "print_technology": "movable_type",
        "source_edition": "Babiali Hurufat Synthetic Edition 1310 AH (Fixture)",
        "language_mixture_note": "Ottoman epistolary and composition manual (elsine-i selase)",
        "orthographic_pointing_regime": "mixed_transitional_matbu",
        "font_file": "timesbd.ttf",
        "scan_quality": "clean_archival_300dpi",
        "damage_level": "low",
        "diacritics_regime": "present",
    },
    {
        "document_id": "doc_ota_print_synth_007",
        "source_id": "src_synth_ota_press_003",
        "printing_period": "second_constitutional_press_1908_1922",
        "publication_or_work": "Tanin ve Tasvir-i Efkar (Synthetic Edition)",
        "volume_info": "Sene 4, Numara 1120",
        "page_range": "pp. 1-3",
        "printing_region": "izmir_salonika_press",
        "typeface_or_print_style": "matbu_newspaper_compact",
        "print_technology": "movable_type",
        "source_edition": "Mesrutiyet Matbaasi Synthetic Edition 1328 AH (Fixture)",
        "language_mixture_note": "Ottoman daily press prose with Arabic/Persian loanwords and multi-script dates",
        "orthographic_pointing_regime": "late_ottoman_explicit_gef_nef",
        "font_file": "tahoma.ttf",
        "scan_quality": "aged_yellowed_foxing",
        "damage_level": "moderate",
        "diacritics_regime": "partial",
    },
    {
        "document_id": "doc_ota_print_synth_008",
        "source_id": "src_synth_ota_lexicon_004",
        "printing_period": "late_ottoman_lexicon_litho_1895_1928",
        "publication_or_work": "Sarf ve Nahv-i Osmani (Synthetic Edition)",
        "volume_info": "Cilt 1",
        "page_range": "pp. 55-57",
        "printing_region": "istanbul_cairo_ottoman",
        "typeface_or_print_style": "matbu_pointed_reform_lithograph",
        "print_technology": "lithograph",
        "source_edition": "Dersaadet Tas Baski Synthetic Edition 1332 AH (Fixture)",
        "language_mixture_note": "Ottoman school grammar with vocalized examples and explicit گ/ڭ",
        "orthographic_pointing_regime": "late_ottoman_explicit_gef_nef",
        "font_file": "arial.ttf",
        "scan_quality": "ink_bleed_and_damaged_impression",
        "damage_level": "severe",
        "diacritics_regime": "absent",
    },
    {
        "document_id": "doc_ota_print_synth_009",
        "source_id": "src_synth_ota_tanzimat_001",
        "printing_period": "tanzimat_matbu_1839_1876",
        "publication_or_work": "Takvim-i Vekayi ve Maarif Nizamnamesi (Synthetic Edition)",
        "volume_info": "Cilt 2",
        "page_range": "pp. 19-21",
        "printing_region": "istanbul_dersaadet",
        "typeface_or_print_style": "matbu_nesih_classical",
        "print_technology": "movable_type",
        "source_edition": "Matbaa-i Amire Synthetic Edition 1291 AH (Fixture)",
        "language_mixture_note": "Ottoman administrative Turkish with Arabic legal expressions",
        "orthographic_pointing_regime": "classical_unpointed_kef",
        "font_file": "times.ttf",
        "scan_quality": "aged_yellowed_foxing",
        "damage_level": "moderate",
        "diacritics_regime": "present",
    },
    {
        "document_id": "doc_ota_print_synth_010",
        "source_id": "src_synth_ota_hamidian_002",
        "printing_period": "hamidian_book_print_1876_1908",
        "publication_or_work": "Lugat-i Naci (Synthetic Edition)",
        "volume_info": "Cilt 1",
        "page_range": "pp. 80-82",
        "printing_region": "istanbul_babiali",
        "typeface_or_print_style": "matbu_nesih_book_bold",
        "print_technology": "movable_type",
        "source_edition": "Babiali Hurufat Synthetic Edition 1314 AH (Fixture)",
        "language_mixture_note": "Ottoman dictionary prose with vocalized Arabic/Persian roots",
        "orthographic_pointing_regime": "mixed_transitional_matbu",
        "font_file": "timesbd.ttf",
        "scan_quality": "aged_yellowed_foxing",
        "damage_level": "moderate",
        "diacritics_regime": "present",
    },
    {
        "document_id": "doc_ota_print_synth_011",
        "source_id": "src_synth_ota_press_003",
        "printing_period": "second_constitutional_press_1908_1922",
        "publication_or_work": "Sebilurresad ve Beyanulhak (Synthetic Edition)",
        "volume_info": "Cilt 10, Sayi 245",
        "page_range": "pp. 7-9",
        "printing_region": "izmir_salonika_press",
        "typeface_or_print_style": "matbu_newspaper_compact",
        "print_technology": "movable_type",
        "source_edition": "Mesrutiyet Matbaasi Synthetic Edition 1330 AH (Fixture)",
        "language_mixture_note": "Ottoman periodical prose with inline vocalized Arabic quotations",
        "orthographic_pointing_regime": "late_ottoman_explicit_gef_nef",
        "font_file": "tahoma.ttf",
        "scan_quality": "clean_archival_300dpi",
        "damage_level": "low",
        "diacritics_regime": "absent",
    },
    {
        "document_id": "doc_ota_print_synth_012",
        "source_id": "src_synth_ota_lexicon_004",
        "printing_period": "late_ottoman_lexicon_litho_1895_1928",
        "publication_or_work": "Mufassal Osmanli Tarihi (Synthetic Edition)",
        "volume_info": "Cilt 4",
        "page_range": "pp. 112-114",
        "printing_region": "istanbul_cairo_ottoman",
        "typeface_or_print_style": "matbu_pointed_reform_lithograph",
        "print_technology": "lithograph",
        "source_edition": "Dersaadet Tas Baski Synthetic Edition 1336 AH (Fixture)",
        "language_mixture_note": "Ottoman Turkish narrative prose with explicit گ/ڭ and mixed calendar dates",
        "orthographic_pointing_regime": "late_ottoman_explicit_gef_nef",
        "font_file": "calibri.ttf",
        "scan_quality": "aged_yellowed_foxing",
        "damage_level": "moderate",
        "diacritics_regime": "partial",
    },
    {
        "document_id": "doc_ota_print_synth_013",
        "source_id": "src_synth_ota_tanzimat_001",
        "printing_period": "tanzimat_matbu_1839_1876",
        "publication_or_work": "Düstur-i Atik (Synthetic Edition)",
        "volume_info": "Cilt 1, Tertib-i Evvel",
        "page_range": "pp. 30-32",
        "printing_region": "istanbul_dersaadet",
        "typeface_or_print_style": "matbu_nesih_classical",
        "print_technology": "movable_type",
        "source_edition": "Matbaa-i Amire Synthetic Edition 1289 AH (Fixture)",
        "language_mixture_note": "Ottoman imperial statutes using classical unpointed ك",
        "orthographic_pointing_regime": "classical_unpointed_kef",
        "font_file": "times.ttf",
        "scan_quality": "clean_archival_300dpi",
        "damage_level": "low",
        "diacritics_regime": "present",
    },
    {
        "document_id": "doc_ota_print_synth_014",
        "source_id": "src_synth_ota_hamidian_002",
        "printing_period": "hamidian_book_print_1876_1908",
        "publication_or_work": "Edebiyat-i Cedide Kulliyati (Synthetic Edition)",
        "volume_info": "Cilt 2",
        "page_range": "pp. 64-66",
        "printing_region": "istanbul_babiali",
        "typeface_or_print_style": "matbu_nesih_book_bold",
        "print_technology": "movable_type",
        "source_edition": "Babiali Hurufat Synthetic Edition 1317 AH (Fixture)",
        "language_mixture_note": "Late Hamidian literary Ottoman Turkish with Persian izafet",
        "orthographic_pointing_regime": "mixed_transitional_matbu",
        "font_file": "timesbd.ttf",
        "scan_quality": "ink_bleed_and_damaged_impression",
        "damage_level": "severe",
        "diacritics_regime": "absent",
    },
    {
        "document_id": "doc_ota_print_synth_015",
        "source_id": "src_synth_ota_press_003",
        "printing_period": "second_constitutional_press_1908_1922",
        "publication_or_work": "Yeni Mecmua (Synthetic Edition)",
        "volume_info": "Cilt 1, Sayi 18",
        "page_range": "pp. 341-343",
        "printing_region": "izmir_salonika_press",
        "typeface_or_print_style": "matbu_newspaper_compact",
        "print_technology": "movable_type",
        "source_edition": "Mesrutiyet Matbaasi Synthetic Edition 1917 CE (Fixture)",
        "language_mixture_note": "Late Ottoman cultural periodical prose with explicit گ/ڭ",
        "orthographic_pointing_regime": "late_ottoman_explicit_gef_nef",
        "font_file": "tahoma.ttf",
        "scan_quality": "aged_yellowed_foxing",
        "damage_level": "moderate",
        "diacritics_regime": "partial",
    },
    {
        "document_id": "doc_ota_print_synth_016",
        "source_id": "src_synth_ota_lexicon_004",
        "printing_period": "late_ottoman_lexicon_litho_1895_1928",
        "publication_or_work": "Cografya-yi Umumi (Synthetic Edition)",
        "volume_info": "Cilt 1",
        "page_range": "pp. 15-17",
        "printing_region": "istanbul_cairo_ottoman",
        "typeface_or_print_style": "matbu_pointed_reform_lithograph",
        "print_technology": "lithograph",
        "source_edition": "Dersaadet Tas Baski Synthetic Edition 1923 CE (Fixture)",
        "language_mixture_note": "Ottoman geographical text with European proper nouns in Ottoman script",
        "orthographic_pointing_regime": "late_ottoman_explicit_gef_nef",
        "font_file": "arial.ttf",
        "scan_quality": "clean_archival_300dpi",
        "damage_level": "low",
        "diacritics_regime": "present",
    },
    {
        "document_id": "doc_ota_print_synth_017",
        "source_id": "src_synth_ota_tanzimat_001",
        "printing_period": "tanzimat_matbu_1839_1876",
        "publication_or_work": "Tercuman-i Ahval (Synthetic Edition)",
        "volume_info": "Numara 42",
        "page_range": "pp. 1-3",
        "printing_region": "istanbul_dersaadet",
        "typeface_or_print_style": "matbu_nesih_classical",
        "print_technology": "movable_type",
        "source_edition": "Matbaa-i Amire Synthetic Edition 1278 AH (Fixture)",
        "language_mixture_note": "Early Ottoman newspaper prose with classical unpointed ك",
        "orthographic_pointing_regime": "classical_unpointed_kef",
        "font_file": "times.ttf",
        "scan_quality": "aged_yellowed_foxing",
        "damage_level": "moderate",
        "diacritics_regime": "absent",
    },
    {
        "document_id": "doc_ota_print_synth_018",
        "source_id": "src_synth_ota_hamidian_002",
        "printing_period": "hamidian_book_print_1876_1908",
        "publication_or_work": "Kisas-i Enbiya ve Tevarih-i Hulefa (Synthetic Edition)",
        "volume_info": "Cilt 5",
        "page_range": "pp. 90-92",
        "printing_region": "istanbul_babiali",
        "typeface_or_print_style": "matbu_nesih_book_bold",
        "print_technology": "movable_type",
        "source_edition": "Babiali Hurufat Synthetic Edition 1321 AH (Fixture)",
        "language_mixture_note": "Ottoman prose history with vocalized Arabic phrases and Persian izafet",
        "orthographic_pointing_regime": "mixed_transitional_matbu",
        "font_file": "timesbd.ttf",
        "scan_quality": "clean_archival_300dpi",
        "damage_level": "low",
        "diacritics_regime": "partial",
    },
    {
        "document_id": "doc_ota_print_synth_019",
        "source_id": "src_synth_ota_press_003",
        "printing_period": "second_constitutional_press_1908_1922",
        "publication_or_work": "Darulfunun Edebiyat Fakultesi Mecmuasi (Synthetic Edition)",
        "volume_info": "Sene 2, Sayi 4",
        "page_range": "pp. 210-212",
        "printing_region": "izmir_salonika_press",
        "typeface_or_print_style": "matbu_newspaper_compact",
        "print_technology": "movable_type",
        "source_edition": "Mesrutiyet Matbaasi Synthetic Edition 1334 AH (Fixture)",
        "language_mixture_note": "Academic Ottoman Turkish philology prose with mixed Arabic/Persian citations",
        "orthographic_pointing_regime": "late_ottoman_explicit_gef_nef",
        "font_file": "tahoma.ttf",
        "scan_quality": "ink_bleed_and_damaged_impression",
        "damage_level": "severe",
        "diacritics_regime": "present",
    },
    {
        "document_id": "doc_ota_print_synth_020",
        "source_id": "src_synth_ota_lexicon_004",
        "printing_period": "late_ottoman_lexicon_litho_1895_1928",
        "publication_or_work": "Resimli Turkce Kamus (Synthetic Edition)",
        "volume_info": "Cilt 1",
        "page_range": "pp. 128-130",
        "printing_region": "istanbul_cairo_ottoman",
        "typeface_or_print_style": "matbu_pointed_reform_lithograph",
        "print_technology": "lithograph",
        "source_edition": "Dersaadet Tas Baski Synthetic Edition 1926 CE (Fixture)",
        "language_mixture_note": "Late Ottoman dictionary with explicit پ چ ژ گ ڭ and dual numerals",
        "orthographic_pointing_regime": "late_ottoman_explicit_gef_nef",
        "font_file": "calibri.ttf",
        "scan_quality": "aged_yellowed_foxing",
        "damage_level": "moderate",
        "diacritics_regime": "partial",
    },
)

_OTA_SUBJECTS_CLASSICAL: tuple[str, ...] = (
    "دَوْلَتِ عَلِيَّهٔ عُثْمَانِيَّه",
    "مَكْتَبِ سُلْطَانِى",
    "بَابِ عَالِى",
    "نِظَامْنَامَهٔ مَعَارِفْ",
    "دَارُ الْفُنُونْ",
    "تَقْوِيمِ وَقَايِعْ",
    "خَزِينَهٔ خَاصَّه",
    "وِلاَيَتِ جَلِيلَه",
    "شُورَاىِ دَوْلَتْ",
    "مَجْلِسِ مَعَارِفْ",
    "مَطْبَعَهٔ عَامِرَه",
    "كُتُبْخَانَهٔ عُمُومِى",
)

_OTA_SUBJECTS_POINTED: tuple[str, ...] = (
    "پَاشَا چَشْمَہسِی",
    "گُوزَلْ کُتُبْخَانَہ",
    "چَالِیشْقَانْ طَلَبَہ",
    "ژُورْنَالْ وَ مَژْدَہ",
    "دَڭِزْ قِیِیسِی",
    "سِزِڭْ مَکْتَبْ",
    "بِزِمْ گَلَچَکْ",
    "خَزِینَۀ خَاصَّہ",
    "چِچَکْلِی بَاغْچَہ",
    "پَارْلاَقْ یُولْ",
)

_OTA_VERBS_CLASSICAL: tuple[str, ...] = (
    "اِجْرَا اُولُنْدِى",
    "تَنْظِيمْ قِلِنْدِى",
    "نَشْرْ اِيدِلْدِى",
    "تَحْرِيرْ بُويُورُلْدِى",
    "تَصْدِيقْ اُولُنْدِى",
    "قَيِدْ اِيدِلْدِى",
    "طَبْعْ اُولُنْدِى",
    "اِعْلاَنْ اِيدِلْدِى",
)

_OTA_VERBS_POINTED: tuple[str, ...] = (
    "گُورُولْدِى",
    "يَازِيلْدِى",
    "پَكْ گُوزَلْ اِيدِى",
    "چُوقْ اُوقُونْدِى",
    "سُويْلَنْدِى",
    "گَتِيرِيلْدِى",
)

_OTA_ADVERBS_AND_MODIFIERS: tuple[str, ...] = (
    "مَثَلاً",
    "خُصُوصاً",
    "تَمَاماً",
    "رَسْماً",
    "عُمُوماً",
    "قِسْماً",
    "تَفْصِيلاً",
    "بِاْلْجُمْلَہ",
)

_OTA_PHRASES: tuple[str, ...] = (
    "مَعْنٰى وَ حَقِيقَتْ اُوزَرَہ",
    "صَحِيفَہ اُوچْدَہ",
    "رَحْمٰنِ رَحِيمْ اِسْمِيلَہ",
    "دَرْسَعَادَتْ مَطْبَعَسِنْدَہ",
    "صُبْحْ وَ آقْشَامْ",
    "طُوغْرِى يُولْدَہ",
    "صَافِى لِسَانْ اِيلَہ",
    "ضَبْطْ وَ رَبْطْ اِيجُونْ",
)

# Anchors covering 100% (110/110) of ottoman_arabic_print_v1 (v1.1.0), strictly NFC-valid.
# Uses both هٔ (U+0647+U+0654) and ۀ (U+06C0), both ی (U+06CC) and ي (U+064A) and ى (U+0649),
# while never attaching U+0654 onto U+06C1 (ہ).
_OTA_RARE_ANCHORS_FULL: tuple[str, ...] = (
    "پَاشَا چَشْمَہسِی٭ گُوزَلْ مَکْتَبْ، چُوقْ ژُورْنَالْ وَ مَژْدَہ اُوقُونْدِی.",
    "دَوْلَتِ عَلِیَّهٔ عُثْمَانِیَّه مَعْنٰی وَ دَعْوٰی اُوزَرَہ رَحْمٰنِ اسْمِیلَہ الخ.",
    "خَزِینَۀ خَاصَّہ: کِتَابْ و كُتُبْخَانَہ، دَڭِزْ وَ سِزِڭْ قَلَمْ اهـ!",
    "بِیَانْ اُولُنَانْ جُمْلَہ و مَثَلاً «مِرْآتْ» أَوْ 'أَصْلْ' وَ \"فَرْعْ\" – بُودُرْ.",
    "فُؤَادْ پَاشَا؛ إِسْتَانْبُولْ و مِصْرْ، بَئْضْ و قَارِئٍ و أُورُوپَا؟ نَعَمْ!",
    "صَحِیفَہ نُومْرُو [١٢٨٦ / 1869] و [۱۳۲۴ / 1908]٭ ہ نِشَانِہ و هھ مَثَلِی.",
    "ضَبْطْ، ظَاهِرْ، طُوغْرِی، غَایَتْ، ثَابِتْ، ذَاتْ، شَرِیفْ، صَافِی، عَالِی.",
    "عَلٰی أُصُولِ السَّلَفِ، سَلْمَى و لَیْلَىٰ و مَدْرَسَةٌ و حُكُومَةُ الـقَـلَـمِ.",
    "نِسْبَتِ تَحْصِیلْ ٩٨٪ (0123456789) - ٠١٢٣٤٥٦٧٨٩ / ۰۱۲۳۴۵۶۷۸۹.",
    "رُمُوزِ تَشْکِیلْ: لـٓ و لـٔ و لـٕ؛ جِلدْ ١، صَـ ٢٥، اَثَرْ ء اهـ!",
    "مُقَابَلَہ و مُحَاکَمَہ: اِیشْبُو وَرَقْ تَمَاماً دُوغْرِیدُرْ, مَعْلُومْ دِگِلْ!",
)

_EASTERN_TRANS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
_EXTENDED_TRANS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def verify_ottoman_font_coverage(charset: CharacterSet, fonts: tuple[str, ...] = _VERIFIED_OTTOMAN_FONTS) -> None:
    """Assert 100% glyph coverage for every non-space character in ``ottoman_arabic_print_v1``."""
    non_space = [ch for ch in charset.characters if ch != " "]
    for font_name in fonts:
        font_path = resolve_arabic_font_path(font_name)
        font_obj = pymupdf.Font(fontfile=str(font_path))
        missing = [f"{ch}(U+{ord(ch):04X})" for ch in non_space if font_obj.has_glyph(ord(ch)) == 0]
        if missing:
            raise RuntimeError(
                f"Font '{font_name}' ({font_path}) is missing {len(missing)} glyph(s) required for "
                f"ottoman_arabic_print_v1: {missing}."
            )


def _apply_ottoman_diacritics_regime(
    text_vocalized: str,
    regime: str,
    *,
    line_idx: int,
) -> tuple[str, DiacriticsStatus]:
    if regime == "present":
        has_marks = any(ch in ARABIC_HARAKAT_MARKS for ch in text_vocalized)
        return text_vocalized, (DiacriticsStatus.PRESENT if has_marks else DiacriticsStatus.ABSENT)

    if regime == "absent":
        # Preserve combining hamza above (U+0654) when attached to 'ه' for izafet (هٔ) by stripping only vowel/shadda marks if needed,
        # OR strip ARABIC_HARAKAT_MARKS cleanly while keeping precomposed ۀ (U+06C0).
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


def _build_ottoman_candidate(
    idx: int,
    rng: np.random.Generator,
    *,
    pointing_regime: str,
) -> str:
    subj_cl = _OTA_SUBJECTS_CLASSICAL[idx % len(_OTA_SUBJECTS_CLASSICAL)]
    subj_pt = _OTA_SUBJECTS_POINTED[(idx * 3 + int(rng.integers(0, 3))) % len(_OTA_SUBJECTS_POINTED)]
    verb_cl = _OTA_VERBS_CLASSICAL[(idx * 5 + int(rng.integers(0, 3))) % len(_OTA_VERBS_CLASSICAL)]
    verb_pt = _OTA_VERBS_POINTED[(idx * 7 + int(rng.integers(0, 2))) % len(_OTA_VERBS_POINTED)]
    adv = _OTA_ADVERBS_AND_MODIFIERS[(idx * 2 + int(rng.integers(0, 3))) % len(_OTA_ADVERBS_AND_MODIFIERS)]
    phrase = _OTA_PHRASES[(idx * 11 + int(rng.integers(0, 3))) % len(_OTA_PHRASES)]

    hijri_y = 1270 + ((idx * 11) % 68)
    hijri_e = str(hijri_y).translate(_EASTERN_TRANS)
    hijri_ext = str(hijri_y).translate(_EXTENDED_TRANS)
    greg_y = 1854 + ((idx * 9) % 74)
    pct = 15 + ((idx * 17) % 80)
    pct_e = str(pct).translate(_EASTERN_TRANS)

    mode = idx % 8
    if pointing_regime == "classical_unpointed_kef":
        if mode % 3 == 0:
            return f"{subj_cl}٭ {phrase}، {verb_cl} ({hijri_e}) اهـ."
        if mode % 3 == 1:
            return f"دَوْلَتْ نَامِنَہ {subj_cl}، {adv} {verb_cl} [{greg_y}]."
        return f"«{subj_cl}» كِتَابِى، {phrase}؛ {pct_e}٪ الخ."

    if pointing_regime == "late_ottoman_explicit_gef_nef":
        if mode % 3 == 0:
            return f"{subj_pt}٭ {phrase}، {verb_pt} ({hijri_ext})!"
        if mode % 3 == 1:
            return f"گُوزَلْ {subj_pt}، {adv} سِزِڭْ ژُورْنَالْدَہ [{greg_y}/{hijri_ext}]."
        return f"«{subj_pt}» چَشْمَہ و کُتُبْخَانَہ، {pct_e}٪ - {hijri_ext}٭"

    # mixed_transitional_matbu
    if mode == 0:
        return f"{subj_cl} وَ {subj_pt}٭ {verb_cl} ({hijri_e}) اهـ."
    if mode == 1:
        return f"{adv} {subj_cl}، {phrase}؛ {verb_pt} الخ!"
    if mode == 2:
        return f"«{subj_pt}» و «{subj_cl}»، نُومْرُو {pct_e}٪ - {hijri_ext}٭"
    if mode == 3:
        return f"هَلْ {verb_cl} [{greg_y}/{hijri_e}]؟ نَعَمْ، {adv}."
    if mode == 4:
        return f"خَزِينَهٔ خَاصَّه: 'سَطْرْ' و \"كـتـابْ\"، {phrase} اهـ."
    if mode == 5:
        return f"آثَارِ {subj_cl}: {phrase}، لـٓ / لـٔ / لـٕ ({pct})."
    if mode == 6:
        return f"پَاشَا چَشْمَہسِى، دَڭِزْ وَ گُوزَلْ كِتَابْ {verb_pt}٭"
    return f"سَنَهٔ {hijri_e}: {subj_cl}، {phrase} و {verb_cl}."


def _generate_ottoman_document_lines(
    *,
    num_lines: int,
    diacritics_regime: str,
    pointing_regime: str,
    doc_idx: int,
    seed: int,
    charset: CharacterSet,
    seen_global: set[str],
) -> list[tuple[str, DiacriticsStatus]]:
    rng = np.random.default_rng(seed + doc_idx * 439)
    result: list[tuple[str, DiacriticsStatus]] = []

    # Inject rotating rare anchors so train covers 100% (110/110) of ottoman_arabic_print_v1 (v1.1.0).
    for anchor_offset in range(min(3, num_lines)):
        anchor_raw = _OTA_RARE_ANCHORS_FULL[(doc_idx * 3 + anchor_offset) % len(_OTA_RARE_ANCHORS_FULL)]
        for extra in ("", f" ({doc_idx + 1})", f" [{doc_idx + 1}]", f" - {doc_idx + 1}"):
            cand_v = unicodedata.normalize("NFC", anchor_raw + extra)
            cand_txt, status = _apply_ottoman_diacritics_regime(
                cand_v, diacritics_regime, line_idx=doc_idx + anchor_offset
            )
            cand_txt = unicodedata.normalize("NFC", cand_txt)
            if cand_txt not in seen_global and len(cand_txt) <= 78:
                audit = audit_ottoman_orthography_and_encoding(cand_txt, declared_language_code="ota")
                assert audit["is_nfc"] and not audit["has_heh_goal_hamza_trap"]
                assert not audit["contains_latin_alphabetic_chars"]
                charset.encode(cand_txt, profile_id="ottoman_print", reject_special_tokens=True)
                seen_global.add(cand_txt)
                result.append((cand_txt, status))
                break

    step = 0
    while len(result) < num_lines:
        if step % 5 == 2:
            raw_v = _OTA_RARE_ANCHORS_FULL[(doc_idx + step) % len(_OTA_RARE_ANCHORS_FULL)] + f" ({10 + doc_idx * 5 + step})"
        else:
            raw_v = _build_ottoman_candidate(
                doc_idx * 47 + step, rng, pointing_regime=pointing_regime
            )
        raw_v = unicodedata.normalize("NFC", raw_v)
        txt, status = _apply_ottoman_diacritics_regime(raw_v, diacritics_regime, line_idx=step)
        txt = unicodedata.normalize("NFC", txt)
        step += 1
        if txt in seen_global or len(txt) > 78:
            continue
        audit = audit_ottoman_orthography_and_encoding(txt, declared_language_code="ota")
        if not audit["is_nfc"] or audit["has_heh_goal_hamza_trap"] or audit["contains_latin_alphabetic_chars"]:
            continue
        charset.encode(txt, profile_id="ottoman_print", reject_special_tokens=True)
        seen_global.add(txt)
        result.append((txt, status))

    return result


def prepare_ottoman_synthetic_experiment(
    output_dir: str | Path,
    *,
    num_documents: int = 20,
    pages_per_document: int = 3,
    lines_per_page: int = 9,
    seed: int = 42,
) -> SyntheticExperimentArtifacts:
    """Create a labeled multi-tradition synthetic Ottoman Turkish printed (matbu) benchmark & manifest."""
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
        "src_synth_ota_tanzimat_001,ottoman_print,synthetic_project_fixture,MIRAS Synthetic Ottoman Tanzimat Matbu,MIRAS OCR Project,Local Ottoman HarfBuzz Generator,1839-1876,ota,Arab,printed,matbu_nesih_classical,true,synth_ota_tanzimat_001,local://synthetic/ottoman_print/tanzimat,2026-12-08,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (MIRAS OCR synthetic fixture),lead_reviewer_01,2026-12-08,Approved synthetic Tanzimat Matbaa-i Amire movable-type Ottoman fixture.",
        "src_synth_ota_hamidian_002,ottoman_print,synthetic_project_fixture,MIRAS Synthetic Ottoman Hamidian Book Print,MIRAS OCR Project,Local Ottoman HarfBuzz Generator,1876-1908,ota,Arab,printed,matbu_nesih_book_bold,true,synth_ota_hamidian_002,local://synthetic/ottoman_print/hamidian,2026-12-08,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (MIRAS OCR synthetic fixture),lead_reviewer_01,2026-12-08,Approved synthetic Hamidian book movable-type Ottoman fixture.",
        "src_synth_ota_press_003,ottoman_print,synthetic_project_fixture,MIRAS Synthetic Ottoman Constitutional Press,MIRAS OCR Project,Local Ottoman HarfBuzz Generator,1908-1922,ota,Arab,printed,matbu_newspaper_compact,true,synth_ota_press_003,local://synthetic/ottoman_print/press,2026-12-08,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (MIRAS OCR synthetic fixture),lead_reviewer_01,2026-12-08,Approved synthetic Second Constitutional periodical Ottoman fixture.",
        "src_synth_ota_lexicon_004,ottoman_print,synthetic_project_fixture,MIRAS Synthetic Ottoman Lexicon & Lithograph,MIRAS OCR Project,Local Ottoman HarfBuzz Generator,1895-1928,ota,Arab,printed,matbu_pointed_reform_lithograph,true,synth_ota_lexicon_004,local://synthetic/ottoman_print/lexicon,2026-12-08,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (MIRAS OCR synthetic fixture),lead_reviewer_01,2026-12-08,Approved synthetic late-Ottoman pointed lexicon/lithograph fixture.",
        "src_ext_makhzan_ottoman_candidate_001,ottoman_print,external_research_dataset_candidate,OpenITI MAKHZAN Ottoman Turkish Subset (Candidate),Various Historical Ottoman Authors,OpenITI / Zenodo Release 2026.1.2,1800-1928,ota,Arab,printed,ottoman_matbu_nesih_candidate,false,zenodo_19861912_ota_subset,https://doi.org/10.5281/zenodo.19861912,2026-12-08,review_required,CC-BY-NC-SA-4.0_unverified_local_check,local_inspection,false,local_research_only,Cite Allen et al. (2026) and verify share-alike terms before download or training,,,Governance control fixture excluded automatically by splitter (review_required).",
        "src_control_ar_hist_997,ar_historical_print,synthetic_project_fixture,MIRAS Historical Arabic Isolation Control,MIRAS OCR Project,Local Control Fixture,1880,ar,Arab,printed,historical_bulaq_naskh,true,ctrl_ar_hist_997,local://control/ar_historical_print/997,2026-12-08,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (control fixture),lead_reviewer_01,2026-12-08,Approved Arabic control page verifying Ottoman-vs-Arabic profile isolation.",
        "src_control_ota_htr_996,ottoman_handwritten,synthetic_project_fixture,MIRAS Ottoman Rika HTR Isolation Control,MIRAS OCR Project,Local Control Fixture,1915,ota,Arab,handwritten,ottoman_rika,true,ctrl_ota_htr_996,local://control/ottoman_handwritten/996,2026-12-08,approved,CC0-1.0,local_inspection;annotation;non_commercial_research_training,false,public_open,None required (control fixture),lead_reviewer_01,2026-12-08,Approved Ottoman Rik'a HTR control page verifying printed-OCR vs handwritten-HTR isolation.",
    ]
    registry_path = out_root / "experiment_source_registry.csv"
    registry_path.write_text("\n".join(reg_rows) + "\n", encoding="utf-8")

    from src.model.charset import CharacterSet

    prof_reg = ProfileRegistry.from_yaml_file()
    ota_spec = prof_reg.get("ottoman_print", allow_aliases=False)
    ar_hist_spec = prof_reg.get("ar_historical_print", allow_aliases=False)
    ota_htr_spec = prof_reg.get("ottoman_handwritten", allow_aliases=False)
    charset = CharacterSet.for_profile("ottoman_print", registry=prof_reg)
    verify_ottoman_font_coverage(charset)
    src_reg = SourceRegistry.from_csv(registry_path, profile_registry=prof_reg)

    page_docs: list[PageAnnotationDocument] = []
    page_dhashes: dict[str, str] = {}
    doc_meta: dict[str, dict[str, Any]] = {}
    seen_global: set[str] = set()

    for d_idx in range(num_documents):
        spec = _OTA_DOCUMENT_SPECS[d_idx % len(_OTA_DOCUMENT_SPECS)]
        doc_id = f"doc_ota_print_synth_{d_idx + 1:03d}"
        doc_meta[doc_id] = {
            "document_id": doc_id,
            "source_id": spec["source_id"],
            "profile_id": "ottoman_print",
            "language_code": "ota",
            "script_code": "Arab",
            "language_verification_note": (
                "Verified Ottoman Turkish (ota) synthetic matbu corpus; language_code='ota' recorded "
                "explicitly in source registry rather than inferred from Arabic script."
            ),
            "language_mixture_note": spec["language_mixture_note"],
            "printing_period": spec["printing_period"],
            "publication_or_work": spec["publication_or_work"],
            "volume_info": spec["volume_info"],
            "page_range": spec["page_range"],
            "printing_region": spec["printing_region"],
            "typeface_or_print_style": spec["typeface_or_print_style"],
            "font_style": spec["typeface_or_print_style"],
            "print_technology": spec["print_technology"],
            "source_edition": spec["source_edition"],
            "scan_quality": spec["scan_quality"],
            "damage_level": spec["damage_level"],
            "diacritics_regime": spec["diacritics_regime"],
            "orthographic_pointing_regime": spec["orthographic_pointing_regime"],
            "editorial_transcription_policy_id": "ottoman_diplomatic_v1",
            "policy_approval_status": "approved_synthetic_default_pending_real_corpus_review",
            "has_marginalia_or_handwritten_notes": False,
            "marginalia_separation_policy": "primary_and_footnote_printed_streams_only",
            "font_file": spec["font_file"],
            "experiment_kind": "synthetic_ottoman_matbu_typography_benchmark_not_real_archival_scans",
        }

        doc_lines = _generate_ottoman_document_lines(
            num_lines=pages_per_document * lines_per_page,
            diacritics_regime=spec["diacritics_regime"],
            pointing_regime=spec["orthographic_pointing_regime"],
            doc_idx=d_idx,
            seed=seed,
            charset=charset,
            seen_global=seen_global,
        )

        for p_idx in range(pages_per_document):
            page_id = f"page_ota_print_synth_{d_idx + 1:03d}_p{p_idx + 1:02d}"
            chunk = doc_lines[p_idx * lines_per_page : (p_idx + 1) * lines_per_page]
            page_texts = [txt for txt, _ in chunk]

            rgb_arr, bboxes = _render_historical_synthetic_page(
                lines=page_texts,
                font_file=spec["font_file"],
                damage_level=spec["damage_level"],
                seed=seed + d_idx * 100 + p_idx,
                page_width=1560,
            )

            page_path = (pages_dir / f"{doc_id}_p{p_idx + 1:02d}.png").resolve()
            Image.fromarray(rgb_arr, mode="RGB").save(page_path, format="PNG")
            page_sha = compute_file_sha256(page_path)
            page_dhashes[page_id] = compute_page_dhash(rgb_arr)

            ann_lines: list[LineAnnotationRecord] = []
            for l_idx, ((txt, d_status), bbox) in enumerate(zip(chunk, bboxes)):
                norm, srch, toks, has_unc = build_derived_texts_for_line(
                    txt,
                    profile_id=ota_spec.profile_id,
                    normalization_policy_id=ota_spec.normalization_policy_id,
                    annotation_type=AnnotationType.TEXT_LINE,
                )
                line_id = f"line_{l_idx + 1:04d}"
                events = (
                    AuditEvent(
                        event_id=f"evt_{page_id}_{l_idx}_1",
                        timestamp_utc="2026-12-08T00:00:00+00:00",
                        actor_id="annotator_ota_print_synth",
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
                        annotator_id="annotator_ota_print_synth",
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
                profile_id=ota_spec.profile_id,
                language_code=ota_spec.language_code,
                script_code=ota_spec.script_code,
                reading_direction=ota_spec.reading_direction,
                text_modality=ota_spec.text_modality,
                handwriting_style=None,
                writer_id=None,
                normalization_policy_id=ota_spec.normalization_policy_id,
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

    def _build_single_control_page(
        *,
        ctrl_doc_id: str,
        ctrl_page_id: str,
        ctrl_source_id: str,
        ctrl_spec: Any,
        ctrl_text: str,
        handwriting_style: str | None,
        review_status: ReviewStatus,
        seed_offset: int,
    ) -> PageAnnotationDocument:
        arr, boxes = _render_historical_synthetic_page(
            lines=[ctrl_text], font_file="times.ttf", damage_level="low", seed=seed + seed_offset
        )
        p_path = (pages_dir / f"{ctrl_doc_id}_p01.png").resolve()
        Image.fromarray(arr, mode="RGB").save(p_path, format="PNG")
        p_sha = compute_file_sha256(p_path)
        norm, srch, toks, unc = build_derived_texts_for_line(
            ctrl_text,
            profile_id=ctrl_spec.profile_id,
            normalization_policy_id=ctrl_spec.normalization_policy_id,
            annotation_type=AnnotationType.TEXT_LINE,
        )
        ev_list: list[AuditEvent] = [
            AuditEvent(
                event_id=f"evt_{ctrl_page_id}_1",
                timestamp_utc="2026-12-08T00:00:00+00:00",
                actor_id="annotator_ota_print_synth",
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
            rev_id = "lead_reviewer_01"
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
            writer_id=None,
            normalization_policy_id=ctrl_spec.normalization_policy_id,
            lines=(
                LineAnnotationRecord(
                    line_id="line_0001",
                    order_index=0,
                    stream=StreamKind.PRIMARY,
                    region_id=None,
                    annotation_type=AnnotationType.TEXT_LINE,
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
                    uncertainty_notes="Governance control page excluded automatically from ottoman_print CTC splits.",
                    annotator_id="annotator_ota_print_synth",
                    annotated_at_utc="2026-12-08T00:00:00+00:00",
                    review_status=review_status,
                    reviewer_id=rev_id,
                    reviewed_at_utc=rev_ts,
                    audit_trail=tuple(ev_list),
                ),
            ),
        )

    # Governance Control 1: Unreviewed OpenITI MAKHZAN Ottoman candidate (license_status=review_required).
    page_docs.append(
        _build_single_control_page(
            ctrl_doc_id="doc_unreviewed_ota_makhzan_995",
            ctrl_page_id="page_unreviewed_ota_makhzan_995_p01",
            ctrl_source_id="src_ext_makhzan_ottoman_candidate_001",
            ctrl_spec=ota_spec,
            ctrl_text="بو نمونہ ترخيص تصديقنه منتظر بر منبعندندر.",
            handwriting_style=None,
            review_status=ReviewStatus.PENDING_REVIEW,
            seed_offset=9995,
        )
    )
    # Governance Control 2: Ottoman handwritten Rik'a HTR control (profile_id=ottoman_handwritten).
    page_docs.append(
        _build_single_control_page(
            ctrl_doc_id="doc_control_ota_htr_996",
            ctrl_page_id="page_control_ota_htr_996_p01",
            ctrl_source_id="src_control_ota_htr_996",
            ctrl_spec=ota_htr_spec,
            ctrl_text="رقعه خطيله يازلمش بر نمونہ.",
            handwriting_style="ottoman_rika",
            review_status=ReviewStatus.ACCEPTED,
            seed_offset=9996,
        )
    )
    # Governance Control 3: Historical Arabic control (profile_id=ar_historical_print, language_code=ar).
    page_docs.append(
        _build_single_control_page(
            ctrl_doc_id="doc_control_ar_hist_997",
            ctrl_page_id="page_control_ar_hist_997_p01",
            ctrl_source_id="src_control_ar_hist_997",
            ctrl_spec=ar_hist_spec,
            ctrl_text="هٰذا نصٌّ عربيٌّ قديمٌ لا يُخلط بالعثمانية.",
            handwriting_style=None,
            review_status=ReviewStatus.ACCEPTED,
            seed_offset=9997,
        )
    )

    # Governance Controls 4, 5, 6 on one Ottoman governance control page:
    # (4) stream=MARGINALIA, (5) [[LACUNA]]/[[UNCERTAIN:...]] special tokens, (6) PENDING_REVIEW line.
    gov_lines = [
        ("حاشيہ: اصل نسخہ يه مراجعت ايدلسين.", StreamKind.MARGINALIA, ReviewStatus.ACCEPTED),
        ("باب [[LACUNA]] اول [[UNCERTAIN:مكتوب]]", StreamKind.PRIMARY, ReviewStatus.ACCEPTED),
        ("بو سطر تصحيح اولونمامش بر قيددر.", StreamKind.PRIMARY, ReviewStatus.PENDING_REVIEW),
    ]
    gov_arr, gov_boxes = _render_historical_synthetic_page(
        lines=["حاشيہ: اصل نسخہ يه مراجعت ايدلسين.", "باب ..... اول مكتوب", "بو سطر تصحيح اولونمامش بر قيددر."],
        font_file="times.ttf",
        damage_level="moderate",
        seed=seed + 9999,
    )
    gov_path = (pages_dir / "doc_ota_gov_control_999_p01.png").resolve()
    Image.fromarray(gov_arr, mode="RGB").save(gov_path, format="PNG")
    gov_sha = compute_file_sha256(gov_path)
    gov_records: list[LineAnnotationRecord] = []
    for g_idx, (g_txt, g_stream, g_rev) in enumerate(gov_lines):
        g_norm, g_srch, g_toks, g_unc = build_derived_texts_for_line(
            g_txt,
            profile_id=ota_spec.profile_id,
            normalization_policy_id=ota_spec.normalization_policy_id,
            annotation_type=AnnotationType.TEXT_LINE,
        )
        g_events: list[AuditEvent] = [
            AuditEvent(
                event_id=f"evt_ota_gov_999_{g_idx}_1",
                timestamp_utc="2026-12-08T00:00:00+00:00",
                actor_id="annotator_ota_print_synth",
                actor_role=ActorRole.ANNOTATOR,
                action=AuditAction.CREATED,
                previous_text_raw=None,
                new_text_raw=g_txt,
                previous_bbox=None,
                new_bbox=gov_boxes[g_idx],
                previous_review_status=None,
                new_review_status=ReviewStatus.PENDING_REVIEW,
            )
        ]
        rev_id = None
        rev_ts = None
        if g_rev == ReviewStatus.ACCEPTED:
            rev_id = "lead_reviewer_01"
            rev_ts = "2026-12-08T00:01:00+00:00"
            g_events.append(
                AuditEvent(
                    event_id=f"evt_ota_gov_999_{g_idx}_2",
                    timestamp_utc=rev_ts,
                    actor_id=rev_id,
                    actor_role=ActorRole.REVIEWER,
                    action=AuditAction.ACCEPTED,
                    previous_text_raw=g_txt,
                    new_text_raw=g_txt,
                    previous_bbox=gov_boxes[g_idx],
                    new_bbox=gov_boxes[g_idx],
                    previous_review_status=ReviewStatus.PENDING_REVIEW,
                    new_review_status=ReviewStatus.ACCEPTED,
                )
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
                uncertainty_notes="Governance control line preserved in GT, excluded from ottoman_print CTC splits.",
                annotator_id="annotator_ota_print_synth",
                annotated_at_utc="2026-12-08T00:00:00+00:00",
                review_status=g_rev,
                reviewer_id=rev_id,
                reviewed_at_utc=rev_ts,
                audit_trail=tuple(g_events),
            )
        )
    gov_doc = PageAnnotationDocument(
        schema_version="p04_page_annotations_v1",
        saved_at_utc="2026-12-08T00:02:00+00:00",
        source_id="src_synth_ota_tanzimat_001",
        document_id="doc_ota_gov_control_999",
        page_id="page_ota_gov_control_999_p01",
        page_index=0,
        page_image_rel_path=gov_path.relative_to(out_root).as_posix(),
        page_image_sha256=gov_sha,
        page_width=int(gov_arr.shape[1]),
        page_height=int(gov_arr.shape[0]),
        profile_id=ota_spec.profile_id,
        language_code=ota_spec.language_code,
        script_code=ota_spec.script_code,
        reading_direction=ota_spec.reading_direction,
        text_modality=ota_spec.text_modality,
        handwriting_style=None,
        writer_id=None,
        normalization_policy_id=ota_spec.normalization_policy_id,
        lines=tuple(gov_records),
    )
    saved_gov_doc, _ = save_page_annotations(
        gov_doc,
        annotations_dir / "page_ota_gov_control_999_p01.annotations.json",
        source_image_path=gov_path,
        export_crops_dir=crops_dir,
        relative_to_dir=out_root,
    )
    page_docs.append(saved_gov_doc)
    page_dhashes["page_ota_gov_control_999_p01"] = compute_page_dhash(gov_arr)

    split_cfg = SplitConfig(
        profile_id="ottoman_print",
        dataset_version="ottoman_print_synth_exp_v0.1.0",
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
        manifests_dir / "ottoman_print_synth_v0.1.0.json",
    )

    for split_name in ("train", "val", "test"):
        for entry in manifest["splits"][split_name]:
            if entry["document_id"] in doc_meta:
                doc_meta[entry["document_id"]]["split"] = split_name

    meta_payload = {
        "schema_version": OTTOMAN_DOC_META_SCHEMA_VERSION,
        "profile_id": "ottoman_print",
        "experiment_kind": "synthetic_ottoman_matbu_typography_benchmark_not_real_archival_scans",
        "warning": (
            "This dataset consists of synthetic Windows TrueType renders (verified 100% glyph coverage) "
            "with simulated matbu paper aging, foxing, verso bleed-through, and type wear for Phase P09 "
            "pipeline validation. It is NOT a substitute for real archival Ottoman matbu scans or "
            "Ottomanist ground-truth sign-off."
        ),
        "documents": doc_meta,
    }
    validate_ottoman_document_metadata(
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
