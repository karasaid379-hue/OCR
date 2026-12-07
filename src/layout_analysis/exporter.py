"""Derived-data exporter for Phase P03 layout JSON records, line crops, and visual overlays."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from PIL import Image

from src.image_processing.models import ImageMode
from src.ingestion.validators import compute_file_sha256, sanitize_filename
from src.layout_analysis.exceptions import LayoutExportOverwriteError
from src.layout_analysis.models import PageLayoutResult
from src.layout_analysis.schemas import (
    validate_line_crops_manifest,
    validate_page_layout_record,
)
from src.layout_analysis.visualization import (
    render_layout_overlay,
    render_segmentation_diagnostic_panel,
    save_overlay_image,
)


@dataclass(frozen=True)
class ExportedLayoutBundle:
    """Paths to all derived artifacts exported for a single segmented page."""

    output_dir: Path
    layout_json_path: Path
    lines_manifest_path: Path
    overlay_png_path: Path
    diagnostic_png_path: Path | None
    line_crop_paths: tuple[Path, ...]


def _is_inside_raw_data_dir(path: Path) -> bool:
    """Return True if ``path`` resolves inside any ``data/raw`` hierarchy."""
    parts = [part.lower() for part in path.resolve().parts]
    for idx in range(len(parts) - 1):
        if parts[idx] == "data" and parts[idx + 1] == "raw":
            return True
    return False


def _save_preprocessing_image_png(crop_img: Any, path: Path) -> None:
    pil_mode = "L" if crop_img.mode in (ImageMode.GRAY, ImageMode.BINARY) else crop_img.color_space
    pil_image = Image.fromarray(crop_img.data, mode=pil_mode)
    pil_image.save(path, format="PNG")


def export_layout_result(
    result: PageLayoutResult,
    output_dir: str | Path,
    *,
    output_stem: str | None = None,
    source_path: str | Path | None = None,
    save_diagnostic_panel: bool = True,
    overwrite: bool = False,
) -> ExportedLayoutBundle:
    """Export line-crop PNGs, overlay PNGs, layout record JSON, and line manifest JSON safely."""
    out_dir = Path(output_dir).resolve()
    if _is_inside_raw_data_dir(out_dir):
        raise LayoutExportOverwriteError(
            "Refusing to export Phase P03 layout artifacts inside 'data/raw/'."
        )

    if output_stem is not None:
        clean_stem = sanitize_filename(output_stem)
    else:
        src_base = Path(result.source_file_name).stem if result.source_file_name else result.page_id
        clean_stem = sanitize_filename(f"{src_base}_p{result.page_index:04d}")

    lines_dir = (out_dir / "lines").resolve()
    layout_json_path = (out_dir / f"{clean_stem}_layout.json").resolve()
    manifest_json_path = (out_dir / f"{clean_stem}_lines_manifest.json").resolve()
    overlay_png_path = (out_dir / f"{clean_stem}_overlay.png").resolve()
    diagnostic_png_path = (out_dir / f"{clean_stem}_diagnostic.png").resolve() if save_diagnostic_panel else None

    candidate_paths: list[Path] = [layout_json_path, manifest_json_path, overlay_png_path]
    if diagnostic_png_path is not None:
        candidate_paths.append(diagnostic_png_path)

    line_targets: list[tuple[Any, Path]] = []
    for ln in result.lines:
        crop_path = (lines_dir / f"{clean_stem}_{ln.line_id}.png").resolve()
        line_targets.append((ln, crop_path))
        candidate_paths.append(crop_path)

    if source_path is not None:
        resolved_src = Path(source_path).resolve()
        for p in candidate_paths:
            if p == resolved_src:
                raise LayoutExportOverwriteError(
                    f"Refusing to overwrite source input file '{resolved_src.name}'."
                )

    if not overwrite:
        for p in candidate_paths:
            if p.exists():
                raise LayoutExportOverwriteError(
                    f"Derived export artifact already exists: '{p.name}'. Pass overwrite=True or use a new stem."
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    lines_dir.mkdir(parents=True, exist_ok=True)

    line_export_map: dict[str, tuple[str, str]] = {}
    manifest_entries: list[dict[str, Any]] = []
    exported_crop_paths: list[Path] = []

    for ln, crop_path in line_targets:
        _save_preprocessing_image_png(ln.crop_image, crop_path)
        crop_sha = compute_file_sha256(crop_path)
        rel_crop_path = f"lines/{crop_path.name}"
        line_export_map[ln.line_id] = (rel_crop_path, crop_sha)
        exported_crop_paths.append(crop_path)

        manifest_entries.append(
            {
                "line_id": ln.line_id,
                "page_id": result.page_id,
                "page_index": ln.page_index,
                "profile_id": result.profile_id,
                "region_id": ln.region_id,
                "direction": ln.direction.value,
                "order_index": ln.order_index,
                "stream": ln.stream.value,
                "crop_path": rel_crop_path,
                "crop_sha256": crop_sha,
                "crop_width": ln.crop_image.width,
                "crop_height": ln.crop_image.height,
                "original_bbox": ln.original_bbox.to_dict(),
                "original_polygon": ln.original_polygon.to_dict(),
                "working_bbox": ln.working_bbox.to_dict(),
                "warnings": list(ln.quality.warnings),
            }
        )

    layout_payload = result.to_record_dict(line_export_map=line_export_map)
    validate_page_layout_record(layout_payload)
    layout_json_path.write_text(json.dumps(layout_payload, indent=2) + "\n", encoding="utf-8")

    manifest_payload = {
        "schema_version": "p03_line_crops_manifest_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "document_id": result.document_id,
        "page_id": result.page_id,
        "page_index": result.page_index,
        "profile_id": result.profile_id,
        "reading_direction": result.reading_direction.value,
        "source_file_name": result.source_file_name,
        "source_sha256": result.source_sha256,
        "line_count": len(manifest_entries),
        "lines": manifest_entries,
    }
    validate_line_crops_manifest(manifest_payload)
    manifest_json_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    overlay_img = render_layout_overlay(result)
    save_overlay_image(overlay_img, overlay_png_path)

    if diagnostic_png_path is not None:
        diag_img = render_segmentation_diagnostic_panel(result)
        save_overlay_image(diag_img, diagnostic_png_path)

    return ExportedLayoutBundle(
        output_dir=out_dir,
        layout_json_path=layout_json_path,
        lines_manifest_path=manifest_json_path,
        overlay_png_path=overlay_png_path,
        diagnostic_png_path=diagnostic_png_path,
        line_crop_paths=tuple(exported_crop_paths),
    )
