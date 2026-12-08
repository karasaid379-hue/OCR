"""Deterministic seeding and software/hardware/manifest provenance logging."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import platform
import random
import subprocess
from typing import Any

import numpy as np
from PIL import __version__ as pillow_version
import torch

from src.datasets.validation import DatasetValidationReport
from src.model.charset import CharacterSet
from src.model.config import CRNNModelConfig
from src.training.config import TrainingConfig


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch CPU/CUDA generators deterministically."""
    clean_seed = int(seed)
    random.seed(clean_seed)
    np.random.seed(clean_seed)
    torch.manual_seed(clean_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(clean_seed)
        torch.cuda.manual_seed_all(clean_seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _try_git_head(repo_root: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip() or None
    except Exception:
        return None
    return None


def collect_environment_provenance(
    *,
    device: torch.device,
    training_config: TrainingConfig,
    model_config: CRNNModelConfig,
    charset: CharacterSet,
    validation_report: DatasetValidationReport,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Capture complete software, hardware, dataset, charset, model, and seed metadata."""
    root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[2]
    hw: dict[str, Any] = {
        "device_requested": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "gpu_name": None,
        "gpu_total_vram_mib": None,
    }
    if torch.cuda.is_available() and device.type == "cuda":
        idx = device.index if device.index is not None else 0
        props = torch.cuda.get_device_properties(idx)
        hw["gpu_name"] = props.name
        hw["gpu_total_vram_mib"] = round(props.total_memory / (1024.0 * 1024.0), 2)

    return {
        "schema_version": "p06_run_provenance_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pretrained_ocr_weights_used": False,
        "ctc_implementation_note": (
            "Forward-backward CTC objective uses PyTorch documented torch.nn.CTCLoss primitive "
            "in float32; length invariants and greedy CTC decoding are implemented from scratch."
        ),
        "software": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "packaged_cuda_version": getattr(torch.version, "cuda", None),
            "numpy_version": np.__version__,
            "pillow_version": pillow_version,
            "git_commit": _try_git_head(root),
        },
        "hardware": hw,
        "dataset": {
            "manifest_path": validation_report.manifest_path,
            "dataset_version": validation_report.dataset_version,
            "manifest_content_sha256": validation_report.manifest_content_sha256,
            "source_registry_sha256": validation_report.source_registry_sha256,
            "split_granularity": validation_report.split_granularity,
            "train_lines": validation_report.split_stats["train"]["lines"],
            "val_lines": validation_report.split_stats["val"]["lines"],
            "test_lines_held_out": validation_report.split_stats["test"]["lines"],
        },
        "charset": {
            "charset_policy_id": charset.charset_policy_id,
            "charset_version": charset.charset_version,
            "charset_sha256": charset.charset_sha256,
            "vocab_size": charset.vocab_size,
            "num_classes": charset.num_classes,
        },
        "model_config": model_config.to_dict(),
        "training_config": training_config.to_dict(),
        "random_seed": training_config.random_seed,
    }
