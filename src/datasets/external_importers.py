"""Governed importers for standard external/tesstrain/ALTO-XML and born-digital PDF line datasets."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import unicodedata
import xml.etree.ElementTree as ET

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
from src.datasets.hashing import compute_page_dhash
from src.datasets.profiles import ProfileRegistry
from src.datasets.source_registry import SourceRegistry
from src.ingestion.validators import compute_file_sha256
from src.layout_analysis.models import BoundingBox, CoordinateFrame, StreamKind

_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


@dataclass(frozen=True)
class ImportSummary:
    """Counts returned after converting an external dataset into MIRAS P04 annotation records."""

    output_dir: Path
    document_count: int
    page_count: int
    line_count: int
    annotation_files: tuple[Path, ...]


def _make_imported_line(
    *,
    line_id: str,
    order_index: int,
    bbox: BoundingBox,
    text_raw: str,
    profile_id: str,
    norm_policy_id: str,
    crop_rel_path: str | None = None,
    crop_sha256: str | None = None,
    page_id: str = "page",
) -> LineAnnotationRecord:
    clean_txt = unicodedata.normalize("NFC", text_raw.strip())
    norm, srch, toks, has_unc = build_derived_texts_for_line(
        clean_txt,
        profile_id=profile_id,
        normalization_policy_id=norm_policy_id,
        annotation_type=AnnotationType.TEXT_LINE,
    )
    now = datetime.now(timezone.utc).isoformat()
    events = (
        AuditEvent(
            event_id=f"evt_{page_id}_{line_id}_1",
            timestamp_utc=now,
            actor_id="external_importer",
            actor_role=ActorRole.ANNOTATOR,
            action=AuditAction.CREATED,
            previous_text_raw=None,
            new_text_raw=clean_txt,
            previous_bbox=None,
            new_bbox=bbox,
            previous_review_status=None,
            new_review_status=ReviewStatus.PENDING_REVIEW,
        ),
        AuditEvent(
            event_id=f"evt_{page_id}_{line_id}_2",
            timestamp_utc=now,
            actor_id="governance_import_verifier",
            actor_role=ActorRole.REVIEWER,
            action=AuditAction.ACCEPTED,
            previous_text_raw=clean_txt,
            new_text_raw=clean_txt,
            previous_bbox=bbox,
            new_bbox=bbox,
            previous_review_status=ReviewStatus.PENDING_REVIEW,
            new_review_status=ReviewStatus.ACCEPTED,
        ),
    )
    return LineAnnotationRecord(
        line_id=line_id,
        order_index=order_index,
        stream=StreamKind.PRIMARY,
        region_id=None,
        annotation_type=AnnotationType.TEXT_LINE,
        bbox=bbox,
        polygon=None,
        crop_rel_path=crop_rel_path,
        crop_sha256=crop_sha256,
        text_raw=clean_txt,
        text_normalized=norm,
        text_search=srch,
        diacritics_status=DiacriticsStatus.ABSENT,
        special_tokens_used=toks,
        has_uncertainty=has_unc,
        uncertainty_notes="",
        annotator_id="external_importer",
        annotated_at_utc=now,
        review_status=ReviewStatus.ACCEPTED,
        reviewer_id="governance_import_verifier",
        reviewed_at_utc=now,
        audit_trail=events,
    )


def import_tesstrain_pairs(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    source_id: str,
    profile_id: str,
    source_registry: SourceRegistry,
    lines_per_page_group: int = 100,
) -> ImportSummary:
    """Import Tesseract ``tesstrain`` pairs (``<stem>.png/.tif`` + ``<stem>.gt.txt``) into P04 format."""
    src_rec = source_registry.get(source_id)
    if src_rec.profile_id != profile_id:
        raise ValueError(f"Source '{source_id}' profile '{src_rec.profile_id}' != '{profile_id}'.")

    in_dir = Path(input_dir).resolve()
    out_root = assert_not_in_raw_data(output_dir)
    ann_dir = out_root / "annotations"
    crops_dir = out_root / "crops"
    pages_dir = out_root / "pages"
    for d in (ann_dir, crops_dir, pages_dir):
        d.mkdir(parents=True, exist_ok=True)

    prof_reg = ProfileRegistry.from_yaml_file()
    spec = prof_reg.get(profile_id, allow_aliases=False)

    pairs: list[tuple[Path, str]] = []
    for gt_path in sorted(in_dir.rglob("*.gt.txt")):
        stem = gt_path.name[: -len(".gt.txt")]
        img_path = None
        for ext in _IMAGE_EXTS:
            cand = gt_path.parent / f"{stem}{ext}"
            if cand.is_file():
                img_path = cand
                break
        if img_path is None:
            continue
        text = gt_path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        pairs.append((img_path, text))

    ann_files: list[Path] = []
    doc_ids: set[str] = set()
    total_lines = 0

    for g_idx in range(0, len(pairs), max(1, lines_per_page_group)):
        chunk = pairs[g_idx : g_idx + max(1, lines_per_page_group)]
        group_num = (g_idx // max(1, lines_per_page_group)) + 1
        doc_id = f"doc_tesstrain_{group_num:04d}"
        page_id = f"{doc_id}_p01"
        doc_ids.add(doc_id)

        line_records: list[LineAnnotationRecord] = []
        strip_arrays: list[np.ndarray] = []
        max_w = 1
        y_cursor = 0
        for l_idx, (src_img, txt) in enumerate(chunk):
            with Image.open(src_img) as pil_im:
                arr = np.asarray(pil_im.convert("RGB"), dtype=np.uint8)
            h, w = arr.shape[:2]
            max_w = max(max_w, w)
            line_id = f"line_{l_idx + 1:04d}"
            crop_dest = (crops_dir / f"{page_id}_{line_id}.png").resolve()
            Image.fromarray(arr, mode="RGB").save(crop_dest, format="PNG")
            crop_sha = compute_file_sha256(crop_dest)
            bbox = BoundingBox(
                x_min=0,
                y_min=y_cursor,
                x_max=w,
                y_max=y_cursor + h,
                coordinate_frame=CoordinateFrame.ORIGINAL_PAGE,
            )
            y_cursor += h + 4
            strip_arrays.append(arr)
            line_records.append(
                _make_imported_line(
                    line_id=line_id,
                    order_index=l_idx,
                    bbox=bbox,
                    text_raw=txt,
                    profile_id=spec.profile_id,
                    norm_policy_id=spec.normalization_policy_id,
                    crop_rel_path=crop_dest.relative_to(out_root).as_posix(),
                    crop_sha256=crop_sha,
                    page_id=page_id,
                )
            )

        canvas = np.full((max(1, y_cursor), max_w, 3), 255, dtype=np.uint8)
        cy = 0
        for arr in strip_arrays:
            ch, cw = arr.shape[:2]
            canvas[cy : cy + ch, :cw] = arr
            cy += ch + 4
        page_path = (pages_dir / f"{page_id}.png").resolve()
        Image.fromarray(canvas, mode="RGB").save(page_path, format="PNG")
        page_sha = compute_file_sha256(page_path)

        page_doc = PageAnnotationDocument(
            schema_version="p04_page_annotations_v1",
            saved_at_utc=datetime.now(timezone.utc).isoformat(),
            source_id=source_id,
            document_id=doc_id,
            page_id=page_id,
            page_index=0,
            page_image_rel_path=page_path.relative_to(out_root).as_posix(),
            page_image_sha256=page_sha,
            page_width=max_w,
            page_height=max(1, y_cursor),
            profile_id=spec.profile_id,
            language_code=spec.language_code,
            script_code=spec.script_code,
            reading_direction=spec.reading_direction,
            text_modality=spec.text_modality,
            handwriting_style=None,
            writer_id=None,
            normalization_policy_id=spec.normalization_policy_id,
            lines=tuple(line_records),
        )
        ann_path = ann_dir / f"{page_id}.annotations.json"
        save_page_annotations(page_doc, ann_path)
        ann_files.append(ann_path)
        total_lines += len(line_records)

    return ImportSummary(
        output_dir=out_root,
        document_count=len(doc_ids),
        page_count=len(ann_files),
        line_count=total_lines,
        annotation_files=tuple(ann_files),
    )


def parse_alto_xml_lines(alto_path: str | Path) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Extract ``(line_text, (x_min, y_min, x_max, y_max))`` from a standard ALTO-XML file."""
    tree = ET.parse(str(alto_path))
    root = tree.getroot()
    out: list[tuple[str, tuple[int, int, int, int]]] = []
    for elem in root.iter():
        if not elem.tag.endswith("TextLine"):
            continue
        try:
            hpos = int(float(elem.attrib["HPOS"]))
            vpos = int(float(elem.attrib["VPOS"]))
            width = int(float(elem.attrib["WIDTH"]))
            height = int(float(elem.attrib["HEIGHT"]))
        except (KeyError, ValueError):
            continue
        words: list[str] = []
        for child in elem:
            if child.tag.endswith("String") and "CONTENT" in child.attrib:
                words.append(child.attrib["CONTENT"])
            elif child.tag.endswith("SP"):
                words.append(" ")
        text = "".join(words).strip()
        if not text:
            # Join with spaces if SP elements omitted
            words_only = [c.attrib["CONTENT"] for c in elem if c.tag.endswith("String") and "CONTENT" in c.attrib]
            text = " ".join(words_only).strip()
        if text and width > 2 and height > 2:
            out.append((text, (hpos, vpos, hpos + width, vpos + height)))
    return out


def extract_digital_pdf_page_lines(
    pdf_path: str | Path,
    *,
    page_index: int,
    image_width: int,
    image_height: int,
) -> list[dict[str, object]]:
    """Extract exact line text & pixel coordinates matching a rasterized page image (non-OCR)."""
    with pymupdf.open(str(pdf_path), filetype="pdf") as doc:
        if page_index < 0 or page_index >= doc.page_count:
            return []
        page = doc.load_page(page_index)
        rect = page.rect
        sx = float(image_width) / max(1.0, float(rect.width))
        sy = float(image_height) / max(1.0, float(rect.height))
        tdict = page.get_text("dict")

    extracted: list[dict[str, object]] = []
    idx = 0
    for block in tdict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            txt = "".join(str(sp.get("text", "")) for sp in spans).strip()
            if not txt:
                continue
            bx0, by0, bx1, by1 = line.get("bbox", (0, 0, 0, 0))
            px0 = max(0, int(round(bx0 * sx)) - 4)
            py0 = max(0, int(round(by0 * sy)) - 3)
            px1 = min(image_width, int(round(bx1 * sx)) + 4)
            py1 = min(image_height, int(round(by1 * sy)) + 3)
            if px1 <= px0 or py1 <= py0:
                continue
            idx += 1
            extracted.append(
                {
                    "line_id": f"line_{idx:04d}",
                    "order_index": idx - 1,
                    "bbox": [px0, py0, px1, py1],
                    "text_raw": unicodedata.normalize("NFC", txt),
                    "dhash": compute_page_dhash(np.zeros((8, 9), dtype=np.uint8)) if False else None,
                }
            )
    return extracted

