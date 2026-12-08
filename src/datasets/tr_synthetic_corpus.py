"""Explicitly labeled synthetic multi-document Turkish corpus builder for Phase P06."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.annotation.models import (
    ActorRole,
    AuditAction,
    AuditEvent,
    LineAnnotationRecord,
    PageAnnotationDocument,
    build_derived_texts_for_line,
)
from src.annotation.policy import AnnotationType, DiacriticsStatus, ReviewStatus, turkish_lower
from src.annotation.storage import assert_not_in_raw_data, save_page_annotations
from src.datasets.hashing import compute_page_dhash
from src.datasets.profiles import ProfileRegistry
from src.datasets.source_registry import EXPECTED_CSV_COLUMNS, SourceRegistry
from src.datasets.splitter import SplitConfig, build_leakage_safe_split_manifest, save_split_manifest
from src.image_processing.filters import gaussian_blur
from src.image_processing.models import BorderMode, round_clip_uint8
from src.ingestion.validators import compute_file_sha256
from src.layout_analysis.models import BoundingBox, CoordinateFrame, StreamKind

_WINDOWS_FONTS_DIR = Path(r"C:\Windows\Fonts")

_DOCUMENT_SPECS: tuple[dict[str, str], ...] = (
    # 12 independent documents -> 8 train, 2 val, 2 test under 0.70 / 0.15 / 0.15
    {"document_id": "doc_tr_synth_001", "source_id": "src_synth_tr_demo_001", "font_style": "printed_sans_arial", "font_file": "arial.ttf", "scan_quality": "clean_300dpi"},
    {"document_id": "doc_tr_synth_002", "source_id": "src_synth_tr_serif_002", "font_style": "printed_serif_times", "font_file": "times.ttf", "scan_quality": "clean_300dpi"},
    {"document_id": "doc_tr_synth_003", "source_id": "src_synth_tr_demo_001", "font_style": "printed_sans_calibri", "font_file": "calibri.ttf", "scan_quality": "medium_aged_grain"},
    {"document_id": "doc_tr_synth_004", "source_id": "src_synth_tr_serif_002", "font_style": "printed_serif_georgia", "font_file": "georgia.ttf", "scan_quality": "medium_aged_grain"},
    {"document_id": "doc_tr_synth_005", "source_id": "src_synth_tr_demo_001", "font_style": "printed_sans_arial", "font_file": "arial.ttf", "scan_quality": "degraded_low_contrast_blur"},
    {"document_id": "doc_tr_synth_006", "source_id": "src_synth_tr_serif_002", "font_style": "printed_serif_times", "font_file": "times.ttf", "scan_quality": "clean_300dpi"},
    {"document_id": "doc_tr_synth_007", "source_id": "src_synth_tr_demo_001", "font_style": "printed_sans_calibri", "font_file": "calibri.ttf", "scan_quality": "clean_300dpi"},
    {"document_id": "doc_tr_synth_008", "source_id": "src_synth_tr_serif_002", "font_style": "printed_serif_georgia", "font_file": "georgia.ttf", "scan_quality": "degraded_low_contrast_blur"},
    {"document_id": "doc_tr_synth_009", "source_id": "src_synth_tr_demo_001", "font_style": "printed_sans_arial", "font_file": "arial.ttf", "scan_quality": "medium_aged_grain"},
    {"document_id": "doc_tr_synth_010", "source_id": "src_synth_tr_serif_002", "font_style": "printed_serif_times", "font_file": "times.ttf", "scan_quality": "medium_aged_grain"},
    {"document_id": "doc_tr_synth_011", "source_id": "src_synth_tr_demo_001", "font_style": "printed_sans_calibri", "font_file": "calibri.ttf", "scan_quality": "clean_300dpi"},
    {"document_id": "doc_tr_synth_012", "source_id": "src_synth_tr_serif_002", "font_style": "printed_serif_georgia", "font_file": "georgia.ttf", "scan_quality": "degraded_low_contrast_blur"},
)

# Controlled Turkish vocabulary rich in I/İ/ı/i, ç/ğ/ö/ş/ü, circumflexes (â/î/û), numerals, and punctuation.
_SUBJECTS: tuple[str, ...] = (
    "İlim",
    "Hikmet",
    "Marifet",
    "Şefkat",
    "Hakikat",
    "İhlas",
    "Tevazu",
    "Doğruluk",
    "Işık",
    "Sükûnet",
    "Güneş",
    "Yağmur",
    "Çiçek",
    "Öğrenci",
    "Araştırma",
    "İstikamet",
)
_MODIFIERS: tuple[str, ...] = (
    "güzel",
    "açık",
    "ışıklı",
    "büyük",
    "küçük",
    "sağlam",
    "ölçülü",
    "ince",
    "derin",
    "temiz",
    "örnek",
    "âli",
    "kâmil",
    "müspet",
    "daimî",
    "hususî",
)
_OBJECTS: tuple[str, ...] = (
    "kitap",
    "satır",
    "sayfa",
    "belge",
    "kâğıt",
    "kalem",
    "defter",
    "cümle",
    "örneği",
    "kaydı",
    "ölçüsü",
    "kelime",
    "yazı",
    "bölüm",
    "metin",
    "sonuç",
)
_VERBS: tuple[str, ...] = (
    "okunur",
    "yazılır",
    "incelenir",
    "korunur",
    "öğrenilir",
    "gözlenir",
    "çözülür",
    "aktarılır",
)
_PROPER_PHRASES: tuple[str, ...] = (
    "İstanbul’da",
    "Ankara’da",
    "İzmir’de",
    "Üsküdar’da",
    "Çanakkale’de",
    "Şanlıurfa’da",
    "Isparta’da",
    "Iğdır’da",
    "Gümüşhane’de",
    "Kütahya’da",
    "Muğla’da",
    "Diyarbakır’da",
)


def _turkish_capitalize(word: str) -> str:
    if not word:
        return word
    first = word[0]
    if first == "i":
        head = "İ"
    elif first == "ı":
        head = "I"
    else:
        head = first.upper()
    return head + word[1:]


def _generate_unique_turkish_lines(total_lines: int, seed: int) -> list[str]:
    """Generate ``total_lines`` distinct Turkish sentences covering all critical characters and lengths."""
    rng = np.random.default_rng(seed)
    lines: list[str] = []
    seen: set[str] = set()

    # Fixed high-coverage Turkish edge-case anchor sentences distributed across docs.
    anchors = [
        "İlim ve hikmet, güzel sözün ışığıdır.",
        "Işık ılıktır; İrem ile İlker işlerini özenle yaptı.",
        "Çalışkan öğrenci, ğ ve ş harflerini doğru öğrendi.",
        "Şükür, sabır ve ihlas: üç sağlam temel (1926-2026).",
        "«Hakikat» kelimesi âlim, kâmil ve sükûnet ile okunur!",
        "Büyük harfler: A B C Ç D E F G Ğ H I İ J K L M N O Ö P R S Ş T U Ü V Y Z.",
        "Küçük harfler: a b c ç d e f g ğ h ı i j k l m n o ö p r s ş t u ü v y z.",
        "Şapkalı ünlüler: Â â, Î î, Û û; yüzde %100 doğruluk ölçüsü.",
        "Rakamlar ve işaretler: 0 1 2 3 4 5 6 7 8 9 - + = * / & [2026].",
        "Irmak kıyısında ılık rüzgâr; İstanbul’da güneş ışıldar.",
        "Q, W, X harfleri ve ; : ? « » — – işaretleri de kapsamdadır.",
        "Ölçü %95; sonuç: «Doğru ve açık» olarak kaydedildi!",
    ]
    for sent in anchors:
        if len(lines) < total_lines and sent not in seen:
            seen.add(sent)
            lines.append(sent)

    idx = 0
    while len(lines) < total_lines:
        subj = _SUBJECTS[idx % len(_SUBJECTS)]
        mod = _MODIFIERS[(idx * 3 + int(rng.integers(0, 5))) % len(_MODIFIERS)]
        obj = _OBJECTS[(idx * 5 + int(rng.integers(0, 7))) % len(_OBJECTS)]
        verb = _VERBS[(idx * 7 + int(rng.integers(0, 3))) % len(_VERBS)]
        place = _PROPER_PHRASES[(idx * 11 + int(rng.integers(0, 4))) % len(_PROPER_PHRASES)]
        num = 10 + ((idx * 17 + 3) % 989)
        pct = 15 + ((idx * 13) % 85)

        mode = idx % 4
        if mode == 0:
            # Short line (2-3 words)
            cand = f"{subj} {verb}."
            if cand in seen:
                cand = f"{_turkish_capitalize(mod)} {obj} ({num})."
        elif mode == 1:
            # Medium line (4-5 words)
            cand = f"{place} {mod} {obj} {verb}."
        elif mode == 2:
            # Medium-long line with quotes/numerals/Turkish punctuation
            cand = f"«{subj}» bölümü {num}: {mod} {obj} % {pct}!"
        else:
            # Long line (6-8 words) with I/İ/ı/i and diacritics
            subj2 = turkish_lower(_SUBJECTS[(idx + 5) % len(_SUBJECTS)])
            cand = f"{place} {subj} ve {subj2}; {mod} bir {obj} ile {verb} ({num})."

        idx += 1
        if cand not in seen and len(cand) <= 84:
            seen.add(cand)
            lines.append(cand)

    return lines


def _resolve_ttf_font(font_file: str, size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        _WINDOWS_FONTS_DIR / font_file,
        _WINDOWS_FONTS_DIR / "arial.ttf",
        _WINDOWS_FONTS_DIR / "times.ttf",
        _WINDOWS_FONTS_DIR / "calibri.ttf",
        _WINDOWS_FONTS_DIR / "segoeui.ttf",
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    raise FileNotFoundError(
        f"No TrueType fonts found under '{_WINDOWS_FONTS_DIR}' for synthetic Turkish rendering."
    )


def _render_synthetic_page(
    *,
    lines: list[str],
    font_file: str,
    scan_quality: str,
    seed: int,
    page_width: int = 1280,
    page_height: int = 900,
) -> tuple[np.ndarray, list[BoundingBox]]:
    """Render one synthetic Turkish printed page and return ``(uint8_rgb_array, exact_bboxes)``."""
    rng = np.random.default_rng(seed)

    if scan_quality == "clean_300dpi":
        bg_val = int(rng.integers(246, 253))
        ink_val = int(rng.integers(16, 32))
        font_size = 30
    elif scan_quality == "medium_aged_grain":
        bg_val = int(rng.integers(230, 242))
        ink_val = int(rng.integers(38, 56))
        font_size = 29
    elif scan_quality == "degraded_low_contrast_blur":
        bg_val = int(rng.integers(208, 222))
        ink_val = int(rng.integers(95, 115))
        font_size = 28
    else:
        raise ValueError(f"Unsupported scan_quality={scan_quality!r}.")

    img = Image.new("L", (page_width, page_height), color=bg_val)
    draw = ImageDraw.Draw(img)
    font = _resolve_ttf_font(font_file, size=font_size)

    bboxes: list[BoundingBox] = []
    y_cursor = 65
    y_step = 98
    x_margin = 68

    for text in lines:
        x0 = x_margin + int(rng.integers(-6, 8))
        y0 = y_cursor + int(rng.integers(-4, 5))
        draw.text((x0, y0), text, fill=ink_val, font=font)
        raw_box = draw.textbbox((x0, y0), text, font=font)
        # Generous padding preserves dots on İ/i/ö/ü and cedillas on ç/ş.
        bx0 = max(0, int(raw_box[0]) - 10)
        by0 = max(0, int(raw_box[1]) - 8)
        bx1 = min(page_width, int(raw_box[2]) + 10)
        by1 = min(page_height, int(raw_box[3]) + 8)
        bboxes.append(
            BoundingBox(
                x_min=bx0,
                y_min=by0,
                x_max=bx1,
                y_max=by1,
                coordinate_frame=CoordinateFrame.ORIGINAL_PAGE,
            )
        )
        y_cursor += y_step

    arr_l = np.asarray(img, dtype=np.uint8)
    if scan_quality == "medium_aged_grain":
        noise = rng.normal(loc=0.0, scale=5.0, size=arr_l.shape)
        arr_l = round_clip_uint8(arr_l.astype(np.float64) + noise)
    elif scan_quality == "degraded_low_contrast_blur":
        arr_l = gaussian_blur(arr_l, kernel_size=3, sigma=0.85, border_mode=BorderMode.REFLECT).data
        noise = rng.normal(loc=0.0, scale=10.0, size=arr_l.shape)
        arr_l = round_clip_uint8(arr_l.astype(np.float64) + noise)

    rgb = np.repeat(arr_l[:, :, None], 3, axis=2)
    return np.ascontiguousarray(rgb), bboxes


@dataclass(frozen=True)
class SyntheticExperimentArtifacts:
    """Paths and counts created by the labeled P06 synthetic Turkish experiment builder."""

    output_dir: Path
    manifest_path: Path
    registry_path: Path
    document_metadata_path: Path
    document_count: int
    page_count: int
    line_count: int
    split_line_counts: dict[str, int]


def prepare_tr_synthetic_experiment(
    output_dir: str | Path,
    *,
    num_documents: int = 12,
    pages_per_document: int = 2,
    lines_per_page: int = 8,
    seed: int = 42,
) -> SyntheticExperimentArtifacts:
    """Create a labeled multi-document synthetic Turkish dataset & leakage-safe P04 split manifest."""
    if num_documents < 3:
        raise ValueError("num_documents must be >= 3 to populate train, val, and test splits.")

    out_root = assert_not_in_raw_data(output_dir)
    pages_dir = out_root / "pages"
    annotations_dir = out_root / "annotations"
    crops_dir = out_root / "crops"
    manifests_dir = out_root / "manifests"
    for d in (pages_dir, annotations_dir, crops_dir, manifests_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Experiment-local registry (never modifies root SOURCE_REGISTRY_TEMPLATE.csv)
    header = ",".join(EXPECTED_CSV_COLUMNS)
    reg_rows = [
        header,
        "src_synth_tr_demo_001,tr_latin_print,synthetic_project_fixture,MIRAS Synthetic Turkish Print Sans,MIRAS OCR Project,Local Synthetic Generator,2026,tr,Latn,printed,printed_sans,true,synth_tr_sans_001,local://synthetic/tr_latin_print/001,2026-12-08,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (MIRAS OCR synthetic fixture),lead_reviewer_01,2026-12-08,Approved synthetic sans-serif Turkish experiment fixture.",
        "src_synth_tr_serif_002,tr_latin_print,synthetic_project_fixture,MIRAS Synthetic Turkish Print Serif,MIRAS OCR Project,Local Synthetic Generator,2026,tr,Latn,printed,printed_serif,true,synth_tr_serif_002,local://synthetic/tr_latin_print/002,2026-12-08,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None required (MIRAS OCR synthetic fixture),lead_reviewer_01,2026-12-08,Approved synthetic serif Turkish experiment fixture.",
        "src_unreviewed_tr_candidate_999,tr_latin_print,external_research_dataset_candidate,Unreviewed Turkish Scan Candidate (Excluded),Unknown,Unverified Archive,2026,tr,Latn,printed,printed_serif,false,unrev_999,local://unreviewed/999,2026-12-08,review_required,unverified_terms,local_inspection,false,local_research_only,Verify license before training,,,Governance control fixture excluded automatically by splitter.",
    ]
    registry_path = out_root / "experiment_source_registry.csv"
    registry_path.write_text("\n".join(reg_rows) + "\n", encoding="utf-8")

    prof_reg = ProfileRegistry.from_yaml_file()
    tr_spec = prof_reg.get("tr_latin_print", allow_aliases=False)
    src_reg = SourceRegistry.from_csv(registry_path, profile_registry=prof_reg)

    total_approved_lines = num_documents * pages_per_document * lines_per_page
    sentences = _generate_unique_turkish_lines(total_approved_lines, seed=seed)

    page_docs: list[PageAnnotationDocument] = []
    page_dhashes: dict[str, str] = {}
    doc_meta: dict[str, dict[str, Any]] = {}

    sent_idx = 0
    for d_idx in range(num_documents):
        spec = _DOCUMENT_SPECS[d_idx % len(_DOCUMENT_SPECS)]
        doc_id = f"doc_tr_synth_{d_idx + 1:03d}"
        doc_meta[doc_id] = {
            "document_id": doc_id,
            "source_id": spec["source_id"],
            "font_style": spec["font_style"],
            "font_file": spec["font_file"],
            "scan_quality": spec["scan_quality"],
            "experiment_kind": "synthetic_small_experiment_not_real_scans",
        }

        for p_idx in range(pages_per_document):
            page_id = f"page_tr_synth_{d_idx + 1:03d}_p{p_idx + 1:02d}"
            page_lines = sentences[sent_idx : sent_idx + lines_per_page]
            sent_idx += lines_per_page

            rgb_arr, bboxes = _render_synthetic_page(
                lines=page_lines,
                font_file=spec["font_file"],
                scan_quality=spec["scan_quality"],
                seed=seed + d_idx * 100 + p_idx,
            )

            page_path = (pages_dir / f"{doc_id}_p{p_idx + 1:02d}.png").resolve()
            Image.fromarray(rgb_arr, mode="RGB").save(page_path, format="PNG")
            page_sha = compute_file_sha256(page_path)
            page_dhashes[page_id] = compute_page_dhash(rgb_arr)

            ann_lines: list[LineAnnotationRecord] = []
            for l_idx, (txt, bbox) in enumerate(zip(page_lines, bboxes)):
                norm, srch, toks, has_unc = build_derived_texts_for_line(
                    txt,
                    profile_id=tr_spec.profile_id,
                    normalization_policy_id=tr_spec.normalization_policy_id,
                    annotation_type=AnnotationType.TEXT_LINE,
                )
                line_id = f"line_{l_idx + 1:04d}"
                events = (
                    AuditEvent(
                        event_id=f"evt_{page_id}_{l_idx}_1",
                        timestamp_utc="2026-12-08T00:00:00+00:00",
                        actor_id="annotator_synth",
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
                        diacritics_status=DiacriticsStatus.PRESENT,
                        special_tokens_used=toks,
                        has_uncertainty=has_unc,
                        uncertainty_notes="",
                        annotator_id="annotator_synth",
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
                profile_id=tr_spec.profile_id,
                language_code=tr_spec.language_code,
                script_code=tr_spec.script_code,
                reading_direction=tr_spec.reading_direction,
                text_modality=tr_spec.text_modality,
                handwriting_style=None,
                writer_id=None,
                normalization_policy_id=tr_spec.normalization_policy_id,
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

    # Add one unreviewed-source page to verify governance exclusion in the generated manifest.
    unrev_arr, unrev_boxes = _render_synthetic_page(
        lines=["Onaysız kaynak satırı."],
        font_file="arial.ttf",
        scan_quality="clean_300dpi",
        seed=seed + 9999,
    )
    unrev_path = (pages_dir / "doc_unreviewed_999_p01.png").resolve()
    Image.fromarray(unrev_arr, mode="RGB").save(unrev_path, format="PNG")
    unrev_sha = compute_file_sha256(unrev_path)
    unrev_norm, unrev_srch, unrev_toks, unrev_unc = build_derived_texts_for_line(
        "Onaysız kaynak satırı.",
        profile_id=tr_spec.profile_id,
        normalization_policy_id=tr_spec.normalization_policy_id,
        annotation_type=AnnotationType.TEXT_LINE,
    )
    unrev_doc = PageAnnotationDocument(
        schema_version="p04_page_annotations_v1",
        saved_at_utc="2026-12-08T00:02:00+00:00",
        source_id="src_unreviewed_tr_candidate_999",
        document_id="doc_unreviewed_999",
        page_id="page_unreviewed_999_p01",
        page_index=0,
        page_image_rel_path=unrev_path.relative_to(out_root).as_posix(),
        page_image_sha256=unrev_sha,
        page_width=int(unrev_arr.shape[1]),
        page_height=int(unrev_arr.shape[0]),
        profile_id=tr_spec.profile_id,
        language_code=tr_spec.language_code,
        script_code=tr_spec.script_code,
        reading_direction=tr_spec.reading_direction,
        text_modality=tr_spec.text_modality,
        handwriting_style=None,
        writer_id=None,
        normalization_policy_id=tr_spec.normalization_policy_id,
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
                text_raw="Onaysız kaynak satırı.",
                text_normalized=unrev_norm,
                text_search=unrev_srch,
                diacritics_status=DiacriticsStatus.PRESENT,
                special_tokens_used=unrev_toks,
                has_uncertainty=unrev_unc,
                uncertainty_notes="",
                annotator_id="annotator_synth",
                annotated_at_utc="2026-12-08T00:00:00+00:00",
                review_status=ReviewStatus.PENDING_REVIEW,
                reviewer_id=None,
                reviewed_at_utc=None,
                audit_trail=(
                    AuditEvent(
                        event_id=f"evt_unrev_999_1",
                        timestamp_utc="2026-12-08T00:00:00+00:00",
                        actor_id="annotator_synth",
                        actor_role=ActorRole.ANNOTATOR,
                        action=AuditAction.CREATED,
                        previous_text_raw=None,
                        new_text_raw="Onaysız kaynak satırı.",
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
    page_dhashes["page_unreviewed_999_p01"] = compute_page_dhash(unrev_arr)

    split_cfg = SplitConfig(
        profile_id="tr_latin_print",
        dataset_version="tr_synth_exp_v0.1.0",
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
        manifests_dir / "tr_latin_print_synth_v0.1.0.json",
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
                    "This dataset consists of synthetic Windows TrueType renders for Phase P06 pipeline "
                    "validation. It is NOT a substitute for real scanned Turkish books."
                ),
                "documents": doc_meta,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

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
