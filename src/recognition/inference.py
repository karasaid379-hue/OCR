"""Line-level and page-level OCR inference preserving raw, normalized, and search text."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.annotation.policy import derive_normalized_and_search_text
from src.datasets.line_dataset import load_preprocessing_recipe
from src.datasets.profiles import ProfileRegistry
from src.image_processing.pipeline import PreprocessingPipeline
from src.ingestion.service import load_page
from src.layout_analysis.models import LayoutConfig, ReadingDirection
from src.layout_analysis.pipeline import segment_page_layout
from src.model.checkpoint import LoadedCheckpoint, load_model_checkpoint
from src.model.collate import LineBatchItem, collate_line_batch
from src.model.decoding import DecodedLine, GreedyCTCDecoder, PrefixBeamSearchCTCDecoder
from src.model.exceptions import LinePreprocessingError, ProfileMismatchError

LOGGER = logging.getLogger("miras_ocr.recognition.inference")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_LAYOUT_TR_PATH = _REPO_ROOT / "configs" / "layout" / "tr_latin_ltr_default.json"
_DEFAULT_LAYOUT_AR_RTL_PATH = _REPO_ROOT / "configs" / "layout" / "arabic_ottoman_rtl_conservative.json"


@dataclass(frozen=True)
class LineRecognitionRecord:
    """Structured OCR output record aligned with Master Plan Section 15.2."""

    document_id: str
    page_id: str
    line_id: str
    profile_id: str
    bbox: list[int] | None
    reading_order: int
    text_raw: str
    text_normalized: str
    text_search: str
    confidence: float | None
    model_version: str
    charset_version: str
    normalization_profile: str
    preprocessing_recipe: str
    review_status: str = "unreviewed"

    def to_dict(self) -> dict[str, Any]:
        """Serialize recognition record to JSON-compatible dictionary."""
        return {
            "document_id": self.document_id,
            "page_id": self.page_id,
            "line_id": self.line_id,
            "profile_id": self.profile_id,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "reading_order": self.reading_order,
            "text_raw": self.text_raw,
            "text_normalized": self.text_normalized,
            "text_search": self.text_search,
            "confidence": round(self.confidence, 6) if self.confidence is not None else None,
            "model_version": self.model_version,
            "charset_version": self.charset_version,
            "normalization_profile": self.normalization_profile,
            "preprocessing_recipe": self.preprocessing_recipe,
            "review_status": self.review_status,
        }


class LineRecognizer:
    """Profile-bound CRNN recognizer loaded safely from a Phase P05/P06 checkpoint."""

    def __init__(
        self,
        loaded_checkpoint: LoadedCheckpoint,
        *,
        device: torch.device,
        preprocessing_recipe: str = "no_preprocessing",
        preprocessing_pipeline: PreprocessingPipeline | None = None,
        disallow_width_clamping: bool = True,
        registry: ProfileRegistry | None = None,
    ) -> None:
        self.checkpoint = loaded_checkpoint
        self.model = loaded_checkpoint.model.to(device).eval()
        self.charset = loaded_checkpoint.charset
        self.config = loaded_checkpoint.config
        if self.config.decoder_mode == "beam_search":
            self.decoder: GreedyCTCDecoder | PrefixBeamSearchCTCDecoder = PrefixBeamSearchCTCDecoder(
                self.charset
            )
        else:
            self.decoder = GreedyCTCDecoder(self.charset)
        self.device = device
        self.preprocessing_recipe = preprocessing_recipe
        self.preprocessing_pipeline = preprocessing_pipeline
        self.disallow_width_clamping = disallow_width_clamping

        prof_reg = registry or ProfileRegistry.from_yaml_file()
        self.profile_spec = prof_reg.get(self.config.profile_id, allow_aliases=False)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device = "cpu",
        expected_profile_id: str | None = "tr_latin_print",
        preprocessing_recipe: str = "no_preprocessing",
        disallow_width_clamping: bool = True,
        registry: ProfileRegistry | None = None,
    ) -> LineRecognizer:
        """Load a versioned CRNN checkpoint with ``weights_only=True`` and prepare inference."""
        torch_dev = torch.device(device)
        loaded = load_model_checkpoint(
            checkpoint_path,
            map_location=torch_dev,
            expected_profile_id=expected_profile_id,
            registry=registry,
        )
        pipeline = load_preprocessing_recipe(preprocessing_recipe)
        return cls(
            loaded,
            device=torch_dev,
            preprocessing_recipe=preprocessing_recipe,
            preprocessing_pipeline=pipeline,
            disallow_width_clamping=disallow_width_clamping,
            registry=registry,
        )

    def _prepare_array(self, image: np.ndarray, *, line_id: str) -> np.ndarray:
        arr = image
        if self.preprocessing_pipeline is not None:
            arr = self.preprocessing_pipeline.run(arr).output_image.data
        if self.config.max_image_width is not None:
            orig_h, orig_w = int(arr.shape[0]), int(arr.shape[1])
            raw_scaled_w = int(round(orig_w * (self.config.input_height / orig_h)))
            if raw_scaled_w > self.config.max_image_width:
                if self.disallow_width_clamping:
                    raise LinePreprocessingError(
                        f"Line '{line_id}' scaled width ({raw_scaled_w} px) exceeds "
                        f"max_image_width={self.config.max_image_width}."
                    )
                LOGGER.warning(
                    "Line '%s' scaled width (%d px) exceeds max_image_width=%d; "
                    "clamping during inference because disallow_width_clamping=False.",
                    line_id,
                    raw_scaled_w,
                    self.config.max_image_width,
                )
        return arr

    def _run_model_chunk(self, items: Sequence[LineBatchItem]) -> tuple[DecodedLine, ...]:
        batch = collate_line_batch(
            items,
            config=self.config,
            charset=self.charset,
            pad_value=1.0,
            validate_ctc=False,
        )
        self.model.eval()
        with torch.no_grad():
            out = self.model(
                batch.images.to(device=self.device),
                image_widths=batch.image_widths.to(device=self.device),
                profile_id=self.config.profile_id,
            )
            return self.decoder.decode_batch(out, profile_id=self.config.profile_id)

    def predict_batch(
        self,
        images: Sequence[np.ndarray],
        *,
        document_ids: Sequence[str] | None = None,
        page_ids: Sequence[str] | None = None,
        line_ids: Sequence[str] | None = None,
        bboxes: Sequence[list[int] | None] | None = None,
        reading_orders: Sequence[int] | None = None,
    ) -> tuple[LineRecognitionRecord, ...]:
        """Recognize a batch of line image arrays without altering raw Unicode output."""
        if not images:
            return ()

        n = len(images)
        doc_ids = list(document_ids) if document_ids is not None else ["doc_cli"] * n
        pg_ids = list(page_ids) if page_ids is not None else ["page_cli"] * n
        ln_ids = list(line_ids) if line_ids is not None else [f"line_{i + 1:04d}" for i in range(n)]
        box_list = list(bboxes) if bboxes is not None else [None] * n
        orders = list(reading_orders) if reading_orders is not None else list(range(n))

        items: list[LineBatchItem] = []
        est_widths: list[int] = []
        for idx, arr in enumerate(images):
            prep = self._prepare_array(arr, line_id=ln_ids[idx])
            orig_h, orig_w = int(prep.shape[0]), int(prep.shape[1])
            est_widths.append(int(round(orig_w * (self.config.input_height / max(1, orig_h)))))
            items.append(
                LineBatchItem(
                    image=prep,
                    line_id=ln_ids[idx],
                    profile_id=self.config.profile_id,
                )
            )

        if n > 8:
            # Width-sorted inference batching minimizes right padding across varied lines.
            sorted_indices = sorted(range(n), key=lambda i: est_widths[i])
            decoded_list: list[DecodedLine | None] = [None] * n
            chunk_size = 16
            for start in range(0, n, chunk_size):
                chunk_idxs = sorted_indices[start : start + chunk_size]
                chunk_items = [items[i] for i in chunk_idxs]
                chunk_dec = self._run_model_chunk(chunk_items)
                for orig_i, dec in zip(chunk_idxs, chunk_dec):
                    decoded_list[orig_i] = dec
            decoded = tuple(d for d in decoded_list if d is not None)
        else:
            decoded = self._run_model_chunk(items)

        records: list[LineRecognitionRecord] = []
        for idx, dec in enumerate(decoded):
            norm_txt, search_txt = derive_normalized_and_search_text(
                dec.text_raw,
                profile_id=self.config.profile_id,
                normalization_policy_id=self.profile_spec.normalization_policy_id,
            )
            records.append(
                LineRecognitionRecord(
                    document_id=doc_ids[idx],
                    page_id=pg_ids[idx],
                    line_id=ln_ids[idx],
                    profile_id=self.config.profile_id,
                    bbox=box_list[idx],
                    reading_order=orders[idx],
                    text_raw=dec.text_raw,
                    text_normalized=norm_txt,
                    text_search=search_txt,
                    confidence=dec.mean_confidence,
                    model_version=self.config.model_version,
                    charset_version=self.charset.charset_version,
                    normalization_profile=self.profile_spec.normalization_policy_id,
                    preprocessing_recipe=self.preprocessing_recipe,
                    review_status="unreviewed",
                )
            )
        return tuple(records)

    def predict_image_array(
        self,
        image: np.ndarray,
        *,
        document_id: str = "doc_cli",
        page_id: str = "page_cli",
        line_id: str = "line_0001",
        bbox: list[int] | None = None,
        reading_order: int = 0,
    ) -> LineRecognitionRecord:
        """Recognize a single line image array."""
        return self.predict_batch(
            [image],
            document_ids=[document_id],
            page_ids=[page_id],
            line_ids=[line_id],
            bboxes=[bbox],
            reading_orders=[reading_order],
        )[0]

    def predict_image_file(
        self,
        image_path: str | Path,
        *,
        document_id: str = "doc_cli",
        page_id: str = "page_cli",
        line_id: str = "line_0001",
    ) -> LineRecognitionRecord:
        """Load a single line image safely via Phase P01 and recognize its text."""
        ingested = load_page(image_path, page_index=0)
        return self.predict_image_array(
            ingested.image,
            document_id=document_id,
            page_id=page_id,
            line_id=line_id,
        )


def _default_tr_layout_config() -> LayoutConfig:
    if _DEFAULT_LAYOUT_TR_PATH.exists():
        import json

        payload = json.loads(_DEFAULT_LAYOUT_TR_PATH.read_text(encoding="utf-8"))
        return LayoutConfig.from_dict(payload)
    return LayoutConfig(
        config_name="tr_latin_ltr_default",
        profile_id="tr_latin_print",
        reading_direction=ReadingDirection.LTR,
    )


def _default_layout_config_for_profile(profile_id: str, reading_direction: str) -> LayoutConfig:
    """Return the default P03 LayoutConfig matching the recognizer's profile direction."""
    if reading_direction == "ltr":
        return _default_tr_layout_config()
    if reading_direction == "rtl":
        if _DEFAULT_LAYOUT_AR_RTL_PATH.exists():
            import json
            from dataclasses import replace

            payload = json.loads(_DEFAULT_LAYOUT_AR_RTL_PATH.read_text(encoding="utf-8"))
            cfg = LayoutConfig.from_dict(payload)
            return replace(cfg, profile_id=profile_id)
        return LayoutConfig(
            config_name="arabic_ottoman_rtl_conservative",
            profile_id=profile_id,
            reading_direction=ReadingDirection.RTL,
        )
    raise ProfileMismatchError(
        f"Unsupported reading_direction {reading_direction!r} for profile '{profile_id}'."
    )


def recognize_page_image(
    image_path: str | Path,
    recognizer: LineRecognizer,
    *,
    layout_config: LayoutConfig | None = None,
    document_id: str | None = None,
    page_id: str | None = None,
    page_index: int = 0,
) -> dict[str, Any]:
    """Run end-to-end P01 ingestion -> P03 line segmentation -> P06/P07 line recognition on a page."""
    ingested = load_page(image_path, page_index=page_index)
    doc_id = document_id or Path(image_path).stem
    pg_id = page_id or f"{doc_id}_p{page_index + 1:02d}"
    if layout_config is None:
        cfg = _default_layout_config_for_profile(
            recognizer.config.profile_id,
            recognizer.config.reading_direction,
        )
    else:
        if layout_config.reading_direction.value != recognizer.config.reading_direction:
            raise ProfileMismatchError(
                f"LayoutConfig reading_direction={layout_config.reading_direction.value!r} "
                f"conflicts with recognizer profile '{recognizer.config.profile_id}' "
                f"(reading_direction={recognizer.config.reading_direction!r})."
            )
        cfg = layout_config

    layout_res = segment_page_layout(
        ingested,
        config=cfg,
        document_id=doc_id,
        page_id=pg_id,
        page_index=page_index,
    )

    if layout_res.lines:
        crops = [seg.crop_image.data for seg in layout_res.lines]
        line_ids = [seg.line_id for seg in layout_res.lines]
        bboxes = [
            [
                seg.original_bbox.x_min,
                seg.original_bbox.y_min,
                seg.original_bbox.x_max,
                seg.original_bbox.y_max,
            ]
            for seg in layout_res.lines
        ]
        orders = [seg.order_index for seg in layout_res.lines]
        preds = recognizer.predict_batch(
            crops,
            document_ids=[doc_id] * len(crops),
            page_ids=[pg_id] * len(crops),
            line_ids=line_ids,
            bboxes=bboxes,
            reading_orders=orders,
        )
    else:
        preds = ()

    return {
        "schema_version": "p06_page_recognition_v1",
        "source_path": str(Path(image_path).resolve()),
        "source_sha256": ingested.source_sha256,
        "document_id": doc_id,
        "page_id": pg_id,
        "page_index": page_index,
        "profile_id": recognizer.config.profile_id,
        "model_version": recognizer.config.model_version,
        "charset_version": recognizer.charset.charset_version,
        "preprocessing_recipe": recognizer.preprocessing_recipe,
        "layout_config_name": cfg.config_name,
        "line_count": len(preds),
        "warnings": list(layout_res.warnings),
        "lines": [rec.to_dict() for rec in preds],
        "full_text_raw": "\n".join(rec.text_raw for rec in preds),
        "full_text_normalized": "\n".join(rec.text_normalized for rec in preds),
    }
