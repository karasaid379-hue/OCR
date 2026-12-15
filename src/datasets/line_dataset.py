"""PyTorch Dataset and DataLoader factory connecting P04 manifests to P05 CRNN batches."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from src.datasets.augmentation import TrainingAugmentor
from src.datasets.exceptions import AugmentationPolicyError
from src.datasets.validation import ResolvedLineRecord
from src.image_processing.grayscale import rgb_to_grayscale
from src.image_processing.pipeline import PipelineConfig, PreprocessingPipeline
from src.ingestion.service import load_page

if TYPE_CHECKING:
    from src.model.charset import CharacterSet
    from src.model.collate import CollatedLineBatch, LineBatchItem
    from src.model.config import CRNNModelConfig

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREPROCESSING_DIR = _REPO_ROOT / "configs" / "preprocessing"


def load_preprocessing_recipe(recipe_name_or_path: str | Path | None) -> PreprocessingPipeline | None:
    """Load a Phase P02 preprocessing recipe by name or JSON path, returning None for no-op baselines."""
    if recipe_name_or_path is None:
        return None
    raw = str(recipe_name_or_path).strip()
    if not raw or raw == "no_preprocessing":
        return None

    candidate = Path(raw)
    if not candidate.exists():
        top_cand = (DEFAULT_PREPROCESSING_DIR / f"{raw}.json").resolve()
        lines_cand = (DEFAULT_PREPROCESSING_DIR / "lines" / f"{raw}.json").resolve()
        candidate = top_cand if top_cand.exists() else lines_cand
    cfg = PipelineConfig.from_json_file(candidate)
    if not any(step.enabled for step in cfg.steps):
        return None
    return PreprocessingPipeline(cfg)


def _load_crop_uint8_array(record: ResolvedLineRecord) -> np.ndarray:
    if record.image_source == "crop_file":
        with Image.open(record.resolved_image_path) as img:
            mode = img.mode
            if mode == "L":
                return np.asarray(img, dtype=np.uint8)
            if mode in ("RGB", "RGBA"):
                return np.asarray(img, dtype=np.uint8)
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    page = load_page(
        record.resolved_image_path,
        page_index=int(record.entry.get("page_index", 0)),
    )
    bb = record.bbox
    return np.ascontiguousarray(
        page.image[bb["y_min"] : bb["y_max"], bb["x_min"] : bb["x_max"]]
    )


class ManifestLineDataset(Dataset["LineBatchItem"]):
    """PyTorch Dataset backed by validated P04 split records with strict train-only augmentation."""

    def __init__(
        self,
        *,
        split_name: Literal["train", "val", "test"],
        records: Sequence[ResolvedLineRecord],
        charset: CharacterSet,
        model_config: CRNNModelConfig,
        preprocessing_pipeline: PreprocessingPipeline | None = None,
        augmentor: TrainingAugmentor | None = None,
        base_seed: int = 42,
        disallow_width_clamping: bool = True,
    ) -> None:
        clean_split = split_name.strip().lower()
        if clean_split not in ("train", "val", "test"):
            raise ValueError(f"split_name must be 'train', 'val', or 'test'; got {split_name!r}.")
        if augmentor is not None and clean_split != "train":
            raise AugmentationPolicyError(
                f"TrainingAugmentor cannot be attached to split {clean_split!r}; "
                "validation and test sets must never be augmented."
            )

        model_config.validate_against_charset(charset)
        self.split_name: Literal["train", "val", "test"] = clean_split  # type: ignore[assignment]
        self.records: tuple[ResolvedLineRecord, ...] = tuple(records)
        self.charset = charset
        self.model_config = model_config
        self.preprocessing_pipeline = preprocessing_pipeline
        self.augmentor = augmentor
        self.base_seed = int(base_seed)
        self.disallow_width_clamping = bool(disallow_width_clamping)
        self._epoch: int = 0

    def set_epoch(self, epoch: int) -> None:
        """Update the current epoch so training augmentations vary deterministically per epoch."""
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> LineBatchItem:
        from src.model.collate import LineBatchItem
        from src.model.exceptions import LinePreprocessingError

        rec = self.records[index]
        arr = _load_crop_uint8_array(rec)
        if self.model_config.in_channels == 1 and self.preprocessing_pipeline is None and arr.ndim == 3:
            arr = rgb_to_grayscale(arr).data

        if self.split_name == "train" and self.augmentor is not None:
            sample_seed = self.base_seed + self._epoch * 1_000_003 + index
            arr = self.augmentor.augment_line(
                arr,
                split_name="train",
                profile_id=self.model_config.profile_id,
                seed=sample_seed,
            ).image

        if self.preprocessing_pipeline is not None:
            arr = self.preprocessing_pipeline.run(arr).output_image.data

        if self.disallow_width_clamping and self.model_config.max_image_width is not None:
            orig_h, orig_w = int(arr.shape[0]), int(arr.shape[1])
            raw_scaled_w = int(round(orig_w * (self.model_config.input_height / orig_h)))
            if raw_scaled_w > self.model_config.max_image_width:
                raise LinePreprocessingError(
                    f"Line '{rec.entry['line_id']}' scaled width {raw_scaled_w} exceeds "
                    f"max_image_width={self.model_config.max_image_width}."
                )

        text_raw = rec.entry["text_raw"]
        encoded = self.charset.encode(
            text_raw,
            profile_id=self.model_config.profile_id,
            reject_special_tokens=True,
        )
        return LineBatchItem(
            image=arr,
            text_raw=text_raw,
            target_indices=encoded,
            line_id=rec.entry["line_id"],
            profile_id=self.model_config.profile_id,
        )


class WidthBucketBatchSampler(Sampler[list[int]]):
    """Deterministic width-grouped batch sampler bounding both sample count and padded pixel area."""

    def __init__(
        self,
        widths: Sequence[int],
        *,
        batch_size: int,
        seed: int = 42,
        shuffle_batches: bool = True,
        max_batch_width_area: int | None = 20480,
    ) -> None:
        self.widths = [int(w) for w in widths]
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)
        self.shuffle_batches = bool(shuffle_batches)
        self.max_batch_width_area = int(max_batch_width_area) if max_batch_width_area is not None else None
        self._batches = self._build_batches()

    def _build_batches(self) -> list[list[int]]:
        n = len(self.widths)
        if n == 0:
            return []
        rng = np.random.default_rng(self.seed)
        # Mild width jitter (+/- 12%) keeps batches compact while varying pairings across epochs.
        jitter = rng.uniform(0.88, 1.12, size=n)
        order = sorted(range(n), key=lambda idx: float(self.widths[idx]) * float(jitter[idx]))

        batches: list[list[int]] = []
        cur: list[int] = []
        cur_max_w = 0
        for idx in order:
            w = self.widths[idx]
            next_max_w = max(cur_max_w, w)
            exceeds_area = (
                self.max_batch_width_area is not None
                and len(cur) > 0
                and (len(cur) + 1) * next_max_w > self.max_batch_width_area
            )
            if len(cur) >= self.batch_size or exceeds_area:
                batches.append(cur)
                cur = [idx]
                cur_max_w = w
            else:
                cur.append(idx)
                cur_max_w = next_max_w
        if cur:
            batches.append(cur)

        if self.shuffle_batches and len(batches) > 1:
            perm = rng.permutation(len(batches))
            batches = [batches[int(i)] for i in perm]
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)


def build_manifest_dataloader(
    dataset: ManifestLineDataset,
    *,
    batch_size: int,
    shuffle: bool = False,
    num_workers: int = 0,
    seed: int = 42,
    pad_value: float = 1.0,
    use_width_bucketing: bool = False,
) -> DataLoader[CollatedLineBatch]:
    """Build a deterministic DataLoader using P05 right-padded batch collation."""
    from src.model.collate import collate_line_batch

    if shuffle and dataset.split_name != "train":
        raise AugmentationPolicyError(
            f"Shuffling should only be enabled for 'train', not {dataset.split_name!r}."
        )

    generator = torch.Generator()
    generator.manual_seed(int(seed))

    def _collate(items: list[LineBatchItem]) -> CollatedLineBatch:
        return collate_line_batch(
            items,
            config=dataset.model_config,
            charset=dataset.charset,
            pad_value=pad_value,
            validate_ctc=True,
        )

    if use_width_bucketing and len(dataset) > 0:
        widths = [rec.scaled_width for rec in dataset.records]
        batch_sampler = WidthBucketBatchSampler(
            widths,
            batch_size=batch_size,
            seed=seed,
            shuffle_batches=shuffle and dataset.split_name == "train",
            max_batch_width_area=max(6144, batch_size * 512),
        )
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            collate_fn=_collate,
            pin_memory=False,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=_collate,
        generator=generator if shuffle else None,
        pin_memory=False,
    )
