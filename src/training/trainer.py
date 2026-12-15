"""Configurable from-scratch CRNN + CTC training loop with validation-only model selection."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import torch

from src.datasets.line_dataset import ManifestLineDataset, build_manifest_dataloader
from src.datasets.validation import DatasetValidationReport
from src.evaluation.metrics import LineMetricResult, aggregate_line_metrics, compute_line_metrics
from src.model.checkpoint import save_model_checkpoint
from src.model.config import CRNNModelConfig
from src.model.crnn import CRNNRecognizer
from src.model.ctc import CTCLossWrapper
from src.model.decoding import GreedyCTCDecoder
from src.model.train_step import StepExecutionConfig, execute_recognition_train_step
from src.training.config import TrainingConfig
from src.training.exceptions import TrainingConfigError, TrainingOutOfMemoryError
from src.training.reproducibility import collect_environment_provenance, seed_everything


@dataclass(frozen=True)
class EpochMetrics:
    """Measured train and validation loss, CER, WER, and runtime stats for one epoch."""

    epoch: int
    learning_rate: float
    train_loss: float
    train_cer: float
    train_wer: float
    train_exact_match_rate: float
    val_loss: float
    val_cer: float
    val_wer: float
    val_exact_match_rate: float
    mean_grad_norm: float
    max_grad_norm: float
    is_best: bool
    elapsed_sec: float
    cuda_peak_memory_mib: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize epoch summary to JSON/CSV-friendly dictionary."""
        return {
            "epoch": self.epoch,
            "learning_rate": round(self.learning_rate, 8),
            "train_loss": round(self.train_loss, 6),
            "train_cer": round(self.train_cer, 6),
            "train_wer": round(self.train_wer, 6),
            "train_exact_match_rate": round(self.train_exact_match_rate, 6),
            "val_loss": round(self.val_loss, 6),
            "val_cer": round(self.val_cer, 6),
            "val_wer": round(self.val_wer, 6),
            "val_exact_match_rate": round(self.val_exact_match_rate, 6),
            "mean_grad_norm": round(self.mean_grad_norm, 6),
            "max_grad_norm": round(self.max_grad_norm, 6),
            "is_best": self.is_best,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "cuda_peak_memory_mib": (
                round(self.cuda_peak_memory_mib, 2)
                if self.cuda_peak_memory_mib is not None
                else None
            ),
        }


@dataclass(frozen=True)
class TrainingRunResult:
    """Final artifacts and best validation summary returned after a training run."""

    output_dir: Path
    best_checkpoint_path: Path
    last_checkpoint_path: Path
    run_metadata_path: Path
    metrics_jsonl_path: Path
    metrics_csv_path: Path
    best_epoch: int
    best_val_cer: float
    best_val_wer: float
    best_val_loss: float
    epochs_completed: int
    stopped_early: bool
    history: tuple[EpochMetrics, ...]


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_csv_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    fieldnames = list(rows[0].keys())
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


class CRNNLineTrainer:
    """Reproducible training loop using ONLY ``train`` and ``val`` splits (test never loaded)."""

    def __init__(
        self,
        *,
        training_config: TrainingConfig,
        model_config: CRNNModelConfig,
        train_dataset: ManifestLineDataset,
        val_dataset: ManifestLineDataset,
        validation_report: DatasetValidationReport,
        device: torch.device,
    ) -> None:
        if train_dataset.split_name != "train":
            raise TrainingConfigError(
                f"train_dataset must have split_name='train'; got {train_dataset.split_name!r}."
            )
        if val_dataset.split_name != "val":
            raise TrainingConfigError(
                f"val_dataset must have split_name='val' (test split is forbidden here); "
                f"got {val_dataset.split_name!r}."
            )
        if len(train_dataset) == 0 or len(val_dataset) == 0:
            raise TrainingConfigError(
                f"Both train ({len(train_dataset)}) and val ({len(val_dataset)}) datasets must be non-empty."
            )

        self.training_config = training_config
        self.model_config = model_config
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.charset = train_dataset.charset
        self.validation_report = validation_report
        self.device = device

    def _build_optimizer(self, model: CRNNRecognizer) -> torch.optim.Optimizer:
        tc = self.training_config
        if tc.optimizer == "adamw":
            return torch.optim.AdamW(
                model.parameters(), lr=tc.learning_rate, weight_decay=tc.weight_decay
            )
        if tc.optimizer == "adam":
            return torch.optim.Adam(
                model.parameters(), lr=tc.learning_rate, weight_decay=tc.weight_decay
            )
        return torch.optim.RMSprop(
            model.parameters(), lr=tc.learning_rate, weight_decay=tc.weight_decay
        )

    def _build_scheduler(self, optimizer: torch.optim.Optimizer) -> Any:
        tc = self.training_config
        if tc.lr_scheduler == "reduce_on_plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=tc.scheduler_factor,
                patience=tc.scheduler_patience,
                min_lr=tc.min_learning_rate,
            )
        if tc.lr_scheduler == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, tc.epochs),
                eta_min=tc.min_learning_rate,
            )
        if tc.lr_scheduler == "cosine_warmup":
            warmup = min(max(0, tc.warmup_epochs), max(1, tc.epochs - 1))
            min_ratio = float(tc.min_learning_rate) / max(float(tc.learning_rate), 1e-12)
            total_epochs = max(1, tc.epochs)

            def _lr_lambda(ep_idx: int) -> float:
                # PyTorch calls LambdaLR(0) on init (for epoch 1), then step() -> ep_idx=1 for epoch 2.
                cur = ep_idx + 1
                if warmup > 0 and cur <= warmup:
                    return max(0.05, float(cur) / float(warmup))
                progress = float(cur - warmup) / float(max(1, total_epochs - warmup))
                progress = min(1.0, max(0.0, progress))
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                return max(min_ratio, min_ratio + (1.0 - min_ratio) * cosine)

            return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        return None

    def _evaluate_split(
        self,
        *,
        model: CRNNRecognizer,
        loader: Any,
        loss_fn: CTCLossWrapper,
        decoder: GreedyCTCDecoder,
        epoch: int,
    ) -> tuple[float, float, float, float]:
        model.eval()
        total_loss = 0.0
        total_samples = 0
        line_results: list[LineMetricResult] = []

        with torch.no_grad():
            for step_idx, batch in enumerate(loader, start=1):
                try:
                    images = batch.images.to(device=self.device)
                    image_widths = batch.image_widths.to(device=self.device)
                    targets_1d = batch.targets_1d.to(device=self.device)
                    target_lengths = batch.target_lengths.to(device=self.device)

                    out = model(
                        images,
                        image_widths=image_widths,
                        profile_id=self.model_config.profile_id,
                    )
                    loss = loss_fn(out, targets_1d=targets_1d, target_lengths=target_lengths)
                    decoded = decoder.decode_batch(out, profile_id=self.model_config.profile_id)
                except (torch.OutOfMemoryError, RuntimeError) as exc:
                    if _is_oom_error(exc):
                        if self.device.type == "cuda":
                            torch.cuda.empty_cache()
                        raise TrainingOutOfMemoryError(
                            batch_size=self.training_config.eval_batch_size,
                            device=str(self.device),
                            epoch=epoch,
                            step=step_idx,
                            original_error=str(exc),
                        ) from exc
                    raise

                bs = int(images.shape[0])
                total_loss += float(loss.item()) * bs
                total_samples += bs
                assert batch.texts_raw is not None
                for ref_txt, pred_line in zip(batch.texts_raw, decoded):
                    line_results.append(compute_line_metrics(ref_txt, pred_line.text_raw))

        agg = aggregate_line_metrics(line_results)
        mean_loss = total_loss / max(1, total_samples)
        return mean_loss, agg.micro_cer, agg.micro_wer, agg.exact_line_match_rate

    def _is_better(
        self,
        *,
        val_cer: float,
        val_loss: float,
        best_val_cer: float,
        best_val_loss: float,
    ) -> bool:
        delta = self.training_config.early_stopping_min_delta
        if self.training_config.selection_metric == "val_cer":
            if val_cer < best_val_cer - delta:
                return True
            if abs(val_cer - best_val_cer) <= 1e-12 and val_loss < best_val_loss - delta:
                return True
            return False
        return val_loss < best_val_loss - delta

    def fit(self, output_dir: str | Path, *, verbose: bool = True) -> TrainingRunResult:
        """Train CRNN from random initialization, logging metrics and saving best val checkpoint."""
        out_dir = Path(output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        tc = self.training_config
        seed_everything(tc.random_seed)

        model = CRNNRecognizer(self.model_config).to(self.device)
        loss_fn = CTCLossWrapper(blank_index=self.model_config.blank_index)
        decoder = GreedyCTCDecoder(self.charset)
        optimizer = self._build_optimizer(model)
        scheduler = self._build_scheduler(optimizer)

        step_cfg = StepExecutionConfig(
            grad_clip_max_norm=tc.grad_clip_max_norm,
            use_amp=tc.use_amp,
        )
        grad_scaler = (
            torch.amp.GradScaler("cuda", enabled=True)
            if (tc.use_amp and self.device.type == "cuda")
            else None
        )

        provenance = collect_environment_provenance(
            device=self.device,
            training_config=tc,
            model_config=self.model_config,
            charset=self.charset,
            validation_report=self.validation_report,
        )
        provenance["parameter_counts"] = model.count_parameters()
        run_metadata_path = out_dir / "run_metadata.json"
        _write_json_atomic(run_metadata_path, provenance)

        metrics_jsonl_path = out_dir / "epoch_metrics.jsonl"
        metrics_csv_path = out_dir / "epoch_metrics.csv"
        best_ckpt_path = out_dir / "best_checkpoint.pt"
        last_ckpt_path = out_dir / "last_checkpoint.pt"
        if metrics_jsonl_path.exists():
            metrics_jsonl_path.unlink()

        val_loader = build_manifest_dataloader(
            self.val_dataset,
            batch_size=tc.eval_batch_size,
            shuffle=False,
            num_workers=tc.num_workers,
            seed=tc.random_seed,
            use_width_bucketing=tc.use_width_bucketing,
        )
        # Deterministic unaugmented eval view of train split (capped at 1024 records for large corpora).
        train_records = self.train_dataset.records
        if len(train_records) > 1024:
            step = max(1, len(train_records) // 1024)
            train_eval_records = train_records[::step][:1024]
        else:
            train_eval_records = train_records
        train_eval_dataset = ManifestLineDataset(
            split_name="train",
            records=train_eval_records,
            charset=self.charset,
            model_config=self.model_config,
            preprocessing_pipeline=self.train_dataset.preprocessing_pipeline,
            augmentor=None,
            base_seed=tc.random_seed,
            disallow_width_clamping=tc.disallow_width_clamping,
        )
        train_eval_loader = build_manifest_dataloader(
            train_eval_dataset,
            batch_size=tc.eval_batch_size,
            shuffle=False,
            num_workers=tc.num_workers,
            seed=tc.random_seed,
            use_width_bucketing=tc.use_width_bucketing,
        )

        best_epoch = 0
        best_val_cer = math.inf
        best_val_wer = math.inf
        best_val_loss = math.inf
        epochs_without_improvement = 0
        stopped_early = False
        history: list[EpochMetrics] = []
        csv_rows: list[dict[str, Any]] = []

        for epoch in range(1, tc.epochs + 1):
            t0 = time.perf_counter()
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)

            self.train_dataset.set_epoch(epoch)
            train_loader = build_manifest_dataloader(
                self.train_dataset,
                batch_size=tc.batch_size,
                shuffle=True,
                num_workers=tc.num_workers,
                seed=tc.random_seed + epoch,
                use_width_bucketing=tc.use_width_bucketing,
            )

            epoch_train_loss = 0.0
            epoch_train_samples = 0
            grad_norms: list[float] = []

            for step_idx, batch in enumerate(train_loader, start=1):
                try:
                    step_res = execute_recognition_train_step(
                        model=model,
                        batch=batch,
                        loss_fn=loss_fn,
                        optimizer=optimizer,
                        step_config=step_cfg,
                        grad_scaler=grad_scaler,
                    )
                except (torch.OutOfMemoryError, RuntimeError) as exc:
                    if _is_oom_error(exc):
                        optimizer.zero_grad(set_to_none=True)
                        if self.device.type == "cuda":
                            torch.cuda.empty_cache()
                        raise TrainingOutOfMemoryError(
                            batch_size=tc.batch_size,
                            device=str(self.device),
                            epoch=epoch,
                            step=step_idx,
                            original_error=str(exc),
                        ) from exc
                    raise

                bs = int(batch.images.shape[0])
                epoch_train_loss += step_res.loss * bs
                epoch_train_samples += bs
                grad_norms.append(step_res.grad_norm_after_clip)

            mean_train_loss = epoch_train_loss / max(1, epoch_train_samples)
            _, train_cer, train_wer, train_exact = self._evaluate_split(
                model=model,
                loader=train_eval_loader,
                loss_fn=loss_fn,
                decoder=decoder,
                epoch=epoch,
            )
            val_loss, val_cer, val_wer, val_exact = self._evaluate_split(
                model=model,
                loader=val_loader,
                loss_fn=loss_fn,
                decoder=decoder,
                epoch=epoch,
            )

            current_lr = float(optimizer.param_groups[0]["lr"])
            if scheduler is not None:
                if tc.lr_scheduler == "reduce_on_plateau":
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

            improved = epoch == 1 or self._is_better(
                val_cer=val_cer,
                val_loss=val_loss,
                best_val_cer=best_val_cer,
                best_val_loss=best_val_loss,
            )
            if improved:
                best_epoch = epoch
                best_val_cer = val_cer
                best_val_wer = val_wer
                best_val_loss = val_loss
                epochs_without_improvement = 0
                save_model_checkpoint(
                    best_ckpt_path,
                    model=model,
                    charset=self.charset,
                    optimizer=optimizer,
                    training_metadata={
                        "run_name": tc.run_name,
                        "best_epoch": best_epoch,
                        "selection_metric": tc.selection_metric,
                        "val_cer": round(val_cer, 6),
                        "val_wer": round(val_wer, 6),
                        "val_loss": round(val_loss, 6),
                        "train_cer": round(train_cer, 6),
                        "train_loss": round(mean_train_loss, 6),
                        "dataset_version": self.validation_report.dataset_version,
                        "manifest_content_sha256": self.validation_report.manifest_content_sha256,
                        "preprocessing_recipe": tc.preprocessing_recipe,
                        "random_seed": tc.random_seed,
                    },
                )
            else:
                epochs_without_improvement += 1

            save_model_checkpoint(
                last_ckpt_path,
                model=model,
                charset=self.charset,
                optimizer=optimizer,
                training_metadata={
                    "run_name": tc.run_name,
                    "epoch": epoch,
                    "best_epoch": best_epoch,
                    "val_cer": round(val_cer, 6),
                    "val_wer": round(val_wer, 6),
                    "val_loss": round(val_loss, 6),
                    "dataset_version": self.validation_report.dataset_version,
                    "manifest_content_sha256": self.validation_report.manifest_content_sha256,
                    "preprocessing_recipe": tc.preprocessing_recipe,
                    "random_seed": tc.random_seed,
                },
            )

            peak_mib = (
                torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0)
                if self.device.type == "cuda"
                else None
            )
            elapsed = time.perf_counter() - t0
            ep_rec = EpochMetrics(
                epoch=epoch,
                learning_rate=current_lr,
                train_loss=mean_train_loss,
                train_cer=train_cer,
                train_wer=train_wer,
                train_exact_match_rate=train_exact,
                val_loss=val_loss,
                val_cer=val_cer,
                val_wer=val_wer,
                val_exact_match_rate=val_exact,
                mean_grad_norm=sum(grad_norms) / max(1, len(grad_norms)),
                max_grad_norm=max(grad_norms) if grad_norms else 0.0,
                is_best=improved,
                elapsed_sec=elapsed,
                cuda_peak_memory_mib=peak_mib,
            )
            history.append(ep_rec)
            ep_dict = ep_rec.to_dict()
            csv_rows.append(ep_dict)

            with metrics_jsonl_path.open("a", encoding="utf-8") as jf:
                jf.write(json.dumps(ep_dict, ensure_ascii=False) + "\n")
            _write_csv_atomic(metrics_csv_path, csv_rows)
            provenance["result_summary"] = {
                "best_epoch": best_epoch,
                "best_val_cer": round(best_val_cer, 6),
                "best_val_wer": round(best_val_wer, 6),
                "best_val_loss": round(best_val_loss, 6),
                "epochs_completed": len(history),
                "stopped_early": False,
            }
            _write_json_atomic(run_metadata_path, provenance)

            if verbose and (epoch == 1 or improved or epoch % 5 == 0 or epoch == tc.epochs):
                star = "*" if improved else " "
                print(
                    f"[{star}] Epoch {epoch:03d}/{tc.epochs:03d} | lr={current_lr:.2e} | "
                    f"train_loss={mean_train_loss:.4f} train_cer={train_cer:.4f} | "
                    f"val_loss={val_loss:.4f} val_cer={val_cer:.4f} val_wer={val_wer:.4f} | "
                    f"{elapsed:.2f}s",
                    flush=True,
                )

            if (
                epoch >= tc.early_stopping_warmup_epochs
                and epochs_without_improvement >= tc.early_stopping_patience
            ):
                stopped_early = True
                if verbose:
                    print(
                        f"Early stopping triggered at epoch {epoch} "
                        f"(no improvement on '{tc.selection_metric}' for {epochs_without_improvement} epochs).",
                        flush=True,
                    )
                break

        provenance["result_summary"] = {
            "best_epoch": best_epoch,
            "best_val_cer": round(best_val_cer, 6),
            "best_val_wer": round(best_val_wer, 6),
            "best_val_loss": round(best_val_loss, 6),
            "epochs_completed": len(history),
            "stopped_early": stopped_early,
        }
        _write_json_atomic(run_metadata_path, provenance)

        return TrainingRunResult(
            output_dir=out_dir,
            best_checkpoint_path=best_ckpt_path,
            last_checkpoint_path=last_ckpt_path,
            run_metadata_path=run_metadata_path,
            metrics_jsonl_path=metrics_jsonl_path,
            metrics_csv_path=metrics_csv_path,
            best_epoch=best_epoch,
            best_val_cer=best_val_cer,
            best_val_wer=best_val_wer,
            best_val_loss=best_val_loss,
            epochs_completed=len(history),
            stopped_early=stopped_early,
            history=tuple(history),
        )
