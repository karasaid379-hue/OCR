"""Atomic UTF-8 JSON persistence, crop export, and raw-scan immutability guards for annotations."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from src.annotation.exceptions import AnnotationStorageError
from src.annotation.models import LineAnnotationRecord, PageAnnotationDocument
from src.annotation.schemas import validate_page_annotations_payload
from src.ingestion.service import load_page
from src.ingestion.validators import compute_file_sha256, sanitize_filename


def assert_not_in_raw_data(path: str | Path) -> Path:
    """Resolve ``path`` and refuse writes inside any ``data/raw/`` directory."""
    resolved = Path(path).resolve()
    parts = [part.lower() for part in resolved.parts]
    for idx in range(len(parts) - 1):
        if parts[idx] == "data" and parts[idx + 1] == "raw":
            raise AnnotationStorageError(
                f"Refusing to write annotation or derived crop data inside 'data/raw/': '{resolved}'."
            )
    return resolved


def slice_line_crop_png_bytes(page_array: np.ndarray, x_min: int, y_min: int, x_max: int, y_max: int) -> bytes:
    """Slice an exact unmirrored line crop from ``page_array`` and encode as lossless PNG bytes."""
    from io import BytesIO

    height, width = page_array.shape[:2]
    if x_min < 0 or y_min < 0 or x_max <= x_min or y_max <= y_min or x_max > width or y_max > height:
        raise AnnotationStorageError(
            f"Crop box [{x_min}, {y_min}, {x_max}, {y_max}] is out of bounds for {width}x{height} page."
        )
    crop = np.ascontiguousarray(page_array[y_min:y_max, x_min:x_max])
    pil_img = Image.fromarray(crop)
    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def save_page_annotations(
    doc: PageAnnotationDocument,
    output_path: str | Path,
    *,
    source_image_path: str | Path | None = None,
    export_crops_dir: str | Path | None = None,
    relative_to_dir: str | Path | None = None,
) -> tuple[PageAnnotationDocument, Path]:
    """Persist ``PageAnnotationDocument`` atomically in UTF-8 without modifying source scans.

    If ``source_image_path`` is provided, verifies its SHA-256 matches ``doc.page_image_sha256``.
    If ``export_crops_dir`` is provided (requiring ``source_image_path``), exports lossless PNG
    line crops outside ``data/raw/`` and records ``crop_rel_path`` + ``crop_sha256`` per line.
    """
    out_file = assert_not_in_raw_data(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    updated_doc = doc
    if source_image_path is not None:
        src_path = Path(source_image_path).resolve()
        if not src_path.exists():
            raise AnnotationStorageError(f"Source image does not exist: '{src_path}'.")
        actual_sha = compute_file_sha256(src_path)
        if actual_sha != doc.page_image_sha256:
            raise AnnotationStorageError(
                f"Source image SHA-256 mismatch for '{src_path.name}': "
                f"expected {doc.page_image_sha256}, got {actual_sha}."
            )
        if src_path == out_file:
            raise AnnotationStorageError("Refusing to overwrite source image with annotation JSON.")

        if export_crops_dir is not None:
            crops_dir = assert_not_in_raw_data(export_crops_dir)
            crops_dir.mkdir(parents=True, exist_ok=True)
            ingested = load_page(src_path, page_index=doc.page_index)
            rel_base = Path(relative_to_dir).resolve() if relative_to_dir is not None else out_file.parent
            safe_page = sanitize_filename(doc.page_id)

            new_lines: list[LineAnnotationRecord] = []
            for ln in doc.lines:
                safe_line = sanitize_filename(ln.line_id)
                crop_path = (crops_dir / f"{safe_page}_{safe_line}.png").resolve()
                png_bytes = slice_line_crop_png_bytes(
                    ingested.image,
                    ln.bbox.x_min,
                    ln.bbox.y_min,
                    ln.bbox.x_max,
                    ln.bbox.y_max,
                )
                tmp_crop = crop_path.with_suffix(".png.tmp")
                tmp_crop.write_bytes(png_bytes)
                os.replace(tmp_crop, crop_path)
                crop_sha = compute_file_sha256(crop_path)
                try:
                    rel_str = crop_path.relative_to(rel_base).as_posix()
                except ValueError:
                    rel_str = crop_path.name
                new_lines.append(
                    replace(ln, crop_rel_path=rel_str, crop_sha256=crop_sha)
                )
            updated_doc = replace(doc, lines=tuple(new_lines))

    payload = updated_doc.to_dict()
    validate_page_annotations_payload(payload)

    # ensure_ascii=False guarantees UTF-8 Arabic, Ottoman, and Turkish characters are written directly.
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp_path = out_file.with_suffix(out_file.suffix + ".tmp")
    tmp_path.write_text(serialized, encoding="utf-8")
    os.replace(tmp_path, out_file)
    return updated_doc, out_file


def load_page_annotations(
    path: str | Path,
    *,
    verify_image_path: str | Path | None = None,
) -> PageAnnotationDocument:
    """Load, schema-validate, and reconstruct a ``PageAnnotationDocument`` from UTF-8 JSON."""
    in_path = Path(path).resolve()
    if not in_path.exists():
        raise AnnotationStorageError(f"Annotation JSON file not found: '{in_path}'.")
    try:
        payload = json.loads(in_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnnotationStorageError(f"Failed to parse annotation JSON '{in_path.name}': {exc}") from exc

    validate_page_annotations_payload(payload)
    doc = PageAnnotationDocument.from_dict(payload)

    if verify_image_path is not None:
        img_path = Path(verify_image_path).resolve()
        if not img_path.exists():
            raise AnnotationStorageError(f"Referenced source image not found: '{img_path}'.")
        actual_sha = compute_file_sha256(img_path)
        if actual_sha != doc.page_image_sha256:
            raise AnnotationStorageError(
                f"Source image SHA-256 changed since annotation was saved: "
                f"expected {doc.page_image_sha256}, got {actual_sha}."
            )
    return doc
