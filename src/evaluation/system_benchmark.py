"""Phase P14 system verification, benchmark aggregation, and CPU/CUDA profiling core.

Everything reported here is either *measured by this module* (latency, throughput, VRAM, audits) or
*read verbatim from existing evaluation reports/run metadata* (CER/WER, ablations). Nothing is
invented: a missing checkpoint or report yields an explicit ``unavailable`` status.
"""

from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata as importlib_metadata
import io
import json
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

SCHEMA_VERSION = "p14_system_benchmark_v1"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCHEMA_PATH = _REPO_ROOT / "configs" / "schemas" / "p14_system_benchmark.schema.json"

ACTIVE_PROFILES: tuple[str, ...] = (
    "tr_latin_print",
    "ar_modern_print",
    "ar_historical_print",
    "ottoman_print",
    "ottoman_handwritten",
    "ar_handwritten",
)

# Baseline (P06-P11) run directories relative to ``outputs/`` (checkpoints are git-ignored).
BASELINE_RUN_DIRS: dict[str, str] = {
    "tr_latin_print": "p06_tr_latin_experiment/runs/tr_latin_baseline_v1",
    "ar_modern_print": "p07_ar_modern_experiment/runs/ar_modern_baseline_v1",
    "ar_historical_print": "p08_ar_historical_experiment/runs/ar_historical_baseline_v1",
    "ottoman_print": "p09_ottoman_print_experiment/runs/ottoman_print_baseline_v1",
    "ottoman_handwritten": "p10_ottoman_htr_experiment/runs/ottoman_htr_baseline_v1",
    "ar_handwritten": "p11_ar_handwritten_experiment/runs/ar_htr_baseline_v1",
}

# Approved synthetic fixture sources used for the P12 indexing stage of the page benchmark.
APPROVED_SYNTHETIC_SOURCES: dict[str, str] = {
    "tr_latin_print": "src_synth_tr_demo_001",
    "ottoman_print": "src_synth_ota_print_demo_001",
    "ottoman_handwritten": "src_synth_ota_htr_demo_001",
    "ar_modern_print": "src_synth_ar_modern_demo_001",
    "ar_historical_print": "src_synth_ar_hist_demo_001",
    "ar_handwritten": "src_synth_ar_htr_demo_001",
}

DATA_SCOPE_NOTICE = (
    "All accuracy and latency figures below come from synthetic or rendered open-corpus "
    "pipeline-validation data and a single laptop GPU. They are NOT evidence of performance on real "
    "archival manuscripts: licensed archival corpora and paleographic reviewer sign-off remain pending, "
    "and quran_mushaf_future stays specialist-locked."
)

LIMITATIONS: tuple[str, ...] = (
    "No real archival Ottoman or Arabic manuscript has been evaluated; HTR figures are pipeline validation only.",
    "CER/WER values are read from existing reports built on different datasets, splits and sizes; cross-profile "
    "deltas are descriptive, not controlled same-data comparisons (see the controlled compare_* scripts).",
    "Latency/VRAM numbers are measured on one machine (see environment) and are not portable.",
    "Latency uses a synthetic stripe line image; real line widths change cost. Self-test runs use random weights.",
    "Confidence values produced by the models are uncalibrated CTC scores.",
)

_FORBIDDEN_TRACKED_SUFFIXES: tuple[str, ...] = (
    ".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".sqlite", ".sqlite3", ".db",
    ".db-wal", ".db-shm", ".db-journal", ".tmp", ".bak", ".pyc",
)
_FORBIDDEN_OCR_PACKAGES: tuple[str, ...] = ("pytesseract", "easyocr", "paddleocr", "kraken", "transformers")


class SystemBenchmarkError(Exception):
    """Raised when a P14 benchmark payload or input is invalid."""


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------------------------
# Accuracy report / run-metadata aggregation (read-only)
# ---------------------------------------------------------------------------------------------


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return round(float(value), 6)


def extract_report_metrics(report_path: Path, *, outputs_dir: Path) -> dict[str, Any]:
    """Extract headline metrics from one ``evaluation_report.json`` without modifying it."""
    rel = report_path.resolve().relative_to(outputs_dir.resolve()).as_posix()
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
        raw = data["evaluation"]["overall"]["raw"]
        prov = data.get("provenance", {})
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        return {"report_path": rel, "status": "unreadable", "error": str(exc)[:200]}

    is_p13 = rel.startswith("p13_")
    return {
        "report_path": rel,
        "status": "ok",
        "profile_id": str(prov.get("profile_id", "unknown")),
        "split_name": str(data.get("split_name", "unknown")),
        "data_scope": (
            "rendered_open_corpus_v2_pipeline_validation" if is_p13 else "synthetic_pipeline_validation"
        ),
        "is_real_archival_evaluation": False,
        "line_count": int(raw.get("line_count", 0)),
        "micro_cer": _num(raw.get("micro_cer")),
        "micro_wer": _num(raw.get("micro_wer")),
        "macro_cer": _num(raw.get("macro_cer")),
        "macro_wer": _num(raw.get("macro_wer")),
        "exact_line_match_rate": _num(raw.get("exact_line_match_rate")),
        "model_version": str(prov.get("model_version", "unknown")),
        "charset_version": str(prov.get("charset_version", "unknown")),
        "dataset_version": str(prov.get("dataset_version", "unknown")),
    }


def collect_accuracy_reports(outputs_dir: Path) -> list[dict[str, Any]]:
    """Collect headline metrics from every non-``val_tuning`` evaluation report under ``outputs_dir``."""
    rows: list[dict[str, Any]] = []
    for path in sorted(outputs_dir.rglob("evaluation_report.json")):
        if "val_tuning" in path.parts:
            continue
        rows.append(extract_report_metrics(path, outputs_dir=outputs_dir))
    return [r for r in rows if r.get("status") == "ok"]


def collect_ablation_runs(outputs_dir: Path) -> list[dict[str, Any]]:
    """Collect preprocessing/augmentation/capacity ablation rows from every ``run_metadata.json``."""
    rows: list[dict[str, Any]] = []
    for path in sorted(outputs_dir.rglob("run_metadata.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            tcfg = data["training_config"]
            summary = data["result_summary"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            continue
        rows.append(
            {
                "run_path": path.resolve().relative_to(outputs_dir.resolve()).parent.as_posix(),
                "profile_id": str(tcfg.get("profile_id", "unknown")),
                "run_name": str(tcfg.get("run_name", path.parent.name)),
                "preprocessing_recipe": str(tcfg.get("preprocessing_recipe", "unknown")),
                "use_augmentation": bool(tcfg.get("use_augmentation", False)),
                "augmentation_policy_id": tcfg.get("augmentation_policy_id"),
                "best_val_cer": _num(summary.get("best_val_cer")),
                "best_val_wer": _num(summary.get("best_val_wer")),
                "epochs_completed": int(summary.get("epochs_completed", 0)),
            }
        )
    return rows


_COMPARISON_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("P07_vs_P08", "ar_modern_print", "ar_historical_print"),
    ("P07_vs_P09", "ar_modern_print", "ottoman_print"),
    ("P08_vs_P09", "ar_historical_print", "ottoman_print"),
    ("P07_vs_P11", "ar_modern_print", "ar_handwritten"),
    ("P08_vs_P11", "ar_historical_print", "ar_handwritten"),
)


def build_cross_profile_comparisons(accuracy_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize baseline (P06-P11) CER across profile pairs; descriptive, not a controlled test."""
    baseline: dict[str, dict[str, Any]] = {}
    for row in accuracy_rows:
        if row["report_path"].startswith("p13_") or row["split_name"] != "test":
            continue
        baseline[row["profile_id"]] = row
    out: list[dict[str, Any]] = []
    for cid, pa, pb in _COMPARISON_PAIRS:
        ra, rb = baseline.get(pa), baseline.get(pb)
        if ra is None or rb is None or ra["micro_cer"] is None or rb["micro_cer"] is None:
            continue
        out.append(
            {
                "comparison_id": cid,
                "profile_a": pa,
                "profile_b": pb,
                "micro_cer_a": ra["micro_cer"],
                "micro_cer_b": rb["micro_cer"],
                "delta_cer_b_minus_a": round(rb["micro_cer"] - ra["micro_cer"], 6),
                "caveat": (
                    "Separate models trained on different synthetic datasets/sizes; descriptive non-transfer "
                    "summary only, not a controlled same-data claim."
                ),
            }
        )
    return out


# ---------------------------------------------------------------------------------------------
# Verification audits
# ---------------------------------------------------------------------------------------------


def verify_environment() -> dict[str, Any]:
    """Report Python/PyTorch/CUDA state (never raises if CUDA is absent)."""
    import torch

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(terse=True),
        "in_virtualenv": sys.prefix != sys.base_prefix,
        "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": None,
        "gpu_total_vram_mib": None,
    }
    if info["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_total_vram_mib"] = round(props.total_memory / (1024 * 1024), 1)
    return info


def audit_dependency_lock(requirements_path: Path) -> dict[str, Any]:
    """Compare pinned ``name==version`` lines in requirements.txt with installed distributions."""
    rows: list[dict[str, Any]] = []
    for line in requirements_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_.\-]+)==([^\s#]+)", line)
        if not m:
            continue
        name, pinned = m.group(1), m.group(2)
        try:
            installed = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            installed = None
        status = "missing" if installed is None else ("match" if installed == pinned else "mismatch")
        rows.append({"package": name, "pinned": pinned, "installed": installed, "status": status})
    forbidden: list[str] = []
    for pkg in _FORBIDDEN_OCR_PACKAGES:
        try:
            importlib_metadata.version(pkg)
            forbidden.append(pkg)
        except importlib_metadata.PackageNotFoundError:
            pass
    ok = bool(rows) and all(r["status"] == "match" for r in rows) and not forbidden
    return {"ok": ok, "packages": rows, "forbidden_ocr_packages_installed": forbidden}


def audit_governance(registry_csv: Path) -> dict[str, Any]:
    """Verify license/profile governance gates against the real source registry."""
    from src.datasets.profiles import ProfileRegistry
    from src.datasets.source_registry import LicenseStatus, SourceRegistry
    from src.search.governance import check_indexing_eligibility

    prof_reg = ProfileRegistry.from_yaml_file()
    reg = SourceRegistry.from_csv(registry_csv, profile_registry=prof_reg)
    counts: dict[str, int] = defaultdict(int)
    violations: list[str] = []
    for rec in reg.list_records():
        counts[rec.license_status.value] += 1
        default_mode = check_indexing_eligibility(
            rec.source_id, rec.profile_id, source_registry=reg, profile_registry=prof_reg
        )
        training = reg.check_training_eligibility(rec.source_id)
        if rec.license_status != LicenseStatus.APPROVED:
            if default_mode.eligible:
                violations.append(f"{rec.source_id}: non-approved source indexable in default mode")
            if training.eligible:
                violations.append(f"{rec.source_id}: non-approved source training-eligible")
        if rec.profile_id == "quran_mushaf_future":
            local = check_indexing_eligibility(
                rec.source_id, rec.profile_id, source_registry=reg, profile_registry=prof_reg,
                local_inspection_mode=True,
            )
            if local.eligible or training.eligible:
                violations.append(f"{rec.source_id}: quran_mushaf_future not locked")
    quran_spec = prof_reg.get("quran_mushaf_future")
    if quran_spec.eligible_for_general_training:
        violations.append("quran_mushaf_future profile is not training-locked")
    return {
        "ok": not violations,
        "source_count": len(reg.list_records()),
        "license_status_counts": dict(sorted(counts.items())),
        "quran_profile_locked": not quran_spec.eligible_for_general_training,
        "violations": violations,
    }


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def audit_workspace_hygiene(repo_root: Path) -> dict[str, Any]:
    """Check tracked files for weights/datasets/DBs/temp artifacts and snapshot ``data/raw/``."""
    tracked_out = _git(["ls-files"], repo_root)
    forbidden: list[str] = []
    oversized: list[str] = []
    if tracked_out is not None:
        for rel in tracked_out.splitlines():
            low = rel.lower()
            p = repo_root / rel
            if low.endswith(_FORBIDDEN_TRACKED_SUFFIXES) or low.startswith(("outputs/", "data/raw/", "data/indices/")):
                forbidden.append(rel)
            elif p.is_file() and p.stat().st_size > 5 * 1024 * 1024:
                oversized.append(rel)
    raw_dir = repo_root / "data" / "raw"
    if raw_dir.exists():
        digest = hashlib.sha256()
        files = sorted(f for f in raw_dir.rglob("*") if f.is_file())
        for f in files:
            digest.update(f"{f.relative_to(raw_dir).as_posix()}:{f.stat().st_size}".encode("utf-8"))
        data_raw = {"exists": True, "file_count": len(files), "listing_sha256": digest.hexdigest()}
    else:
        data_raw = {"exists": False, "file_count": 0, "listing_sha256": None}
    status_out = _git(["status", "--porcelain"], repo_root)
    modified = untracked = 0
    if status_out is not None:
        for line in status_out.splitlines():
            if line.startswith("??"):
                untracked += 1
            else:
                modified += 1
    return {
        "ok": tracked_out is not None and not forbidden and not oversized,
        "git_available": tracked_out is not None,
        "tracked_forbidden_files": forbidden,
        "tracked_oversized_files": oversized,
        "data_raw": data_raw,
        "working_tree_modified": modified,
        "working_tree_untracked": untracked,
    }


def run_self_test_sweep(
    repo_root: Path,
    *,
    exclude: tuple[str, ...] = ("run_p14_system_benchmark.py",),
    timeout_s: int = 900,
) -> dict[str, Any]:
    """Run every ``scripts/*.py`` that supports ``--self-test`` as a subprocess and record exit codes."""
    rows: list[dict[str, Any]] = []
    for script in sorted((repo_root / "scripts").glob("*.py")):
        if script.name in exclude or "--self-test" not in script.read_text(encoding="utf-8"):
            continue
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, str(script), "--self-test"], cwd=repo_root,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                check=False, timeout=timeout_s,
            )
            rc, tail = proc.returncode, (proc.stdout.strip().splitlines() or [""])[-1][:160]
        except subprocess.TimeoutExpired:
            rc, tail = -999, "timeout"
        rows.append(
            {"script": script.name, "returncode": rc, "seconds": round(time.perf_counter() - t0, 2), "last_line": tail}
        )
    return {"ok": all(r["returncode"] == 0 for r in rows), "scripts": rows}


# ---------------------------------------------------------------------------------------------
# CPU / CUDA profiling
# ---------------------------------------------------------------------------------------------

_MIB = 1024 * 1024


def _sync(device_name: str) -> None:
    if device_name == "cuda":
        import torch

        torch.cuda.synchronize()


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]


def find_baseline_checkpoint(outputs_dir: Path, profile_id: str) -> Path | None:
    """Return the baseline ``best_checkpoint.pt`` for ``profile_id`` if present locally."""
    rel = BASELINE_RUN_DIRS.get(profile_id)
    if rel is None:
        return None
    path = outputs_dir / rel / "best_checkpoint.pt"
    return path if path.is_file() else None


def make_random_recognizer(profile_id: str, work_dir: Path, device_name: str):
    """Build a tiny randomly initialised recognizer (self-test only; never reported as trained)."""
    from src.model import DEFAULT_MODELS_DIR, CharacterSet, CRNNModelConfig, CRNNRecognizer, save_model_checkpoint
    from src.recognition import LineRecognizer

    charset = CharacterSet.for_profile(profile_id)
    mcfg = CRNNModelConfig.from_template_and_charset(DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", charset)
    model = CRNNRecognizer(mcfg)
    ckpt = work_dir / f"random_{profile_id}.pt"
    save_model_checkpoint(ckpt, model=model, charset=charset, training_metadata={"p14_self_test": True})
    return LineRecognizer.from_checkpoint(ckpt, device=device_name, expected_profile_id=profile_id)


def _synthetic_line_image(height: int, max_width: int | None) -> np.ndarray:
    width = 6 * height
    if max_width is not None:
        width = min(width, max(height, max_width - 8))
    arr = np.full((height, width), 255, dtype=np.uint8)
    arr[height // 4 : 3 * height // 4, ::5] = 30
    return np.stack([arr, arr, arr], axis=-1)


def profile_line_recognition(
    recognizer: Any,
    profile_id: str,
    device_name: str,
    *,
    weights_source: str,
    repeats: int = 20,
    warmup: int = 3,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Measure single-line latency, throughput and peak VRAM for one recognizer."""
    import torch

    cfg = recognizer.config
    image = _synthetic_line_image(int(cfg.input_height), getattr(cfg, "max_image_width", None))
    if device_name == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        recognizer.predict_batch([image])
    times: list[float] = []
    for _ in range(repeats):
        _sync(device_name)
        t0 = time.perf_counter()
        recognizer.predict_batch([image])
        _sync(device_name)
        times.append((time.perf_counter() - t0) * 1000.0)
    batch = [image] * batch_size
    recognizer.predict_batch(batch)
    b_times: list[float] = []
    for _ in range(max(3, repeats // 4)):
        _sync(device_name)
        t0 = time.perf_counter()
        recognizer.predict_batch(batch)
        _sync(device_name)
        b_times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    peak = round(torch.cuda.max_memory_allocated() / _MIB, 2) if device_name == "cuda" else None
    return {
        "profile_id": profile_id,
        "device": device_name,
        "status": "ok",
        "weights_source": weights_source,
        "repeats": repeats,
        "batch1_median_ms": round(med, 3),
        "batch1_p95_ms": round(_p95(times), 3),
        "lines_per_sec_batch1": round(1000.0 / med, 2),
        "lines_per_sec_batch16": round(batch_size / statistics.median(b_times), 2),
        "peak_vram_mib": peak,
    }


def _synthetic_page(path: Path) -> None:
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (480, 220), color=(250, 250, 250))
    d = ImageDraw.Draw(im)
    d.rectangle((36, 40, 420, 72), fill=(20, 20, 20))
    d.rectangle((36, 120, 390, 152), fill=(20, 20, 20))
    im.save(path, format="PNG")


def profile_page_pipeline(
    recognizer: Any,
    profile_id: str,
    device_name: str,
    work_dir: Path,
    *,
    repeats: int = 3,
) -> dict[str, Any]:
    """Time P01 -> P02 -> P03 -> CRNN -> P12 (index + JSON export) on a synthetic page."""
    import torch

    from src.datasets.line_dataset import load_preprocessing_recipe
    from src.datasets.profiles import ProfileRegistry
    from src.datasets.source_registry import DEFAULT_SOURCE_REGISTRY_PATH, SourceRegistry
    from src.export import export_bundle_to_json
    from src.ingestion.service import load_page
    from src.layout_analysis.pipeline import segment_page_layout
    from src.recognition.inference import _default_layout_config_for_profile
    from src.search import SearchIndexDB, build_bundle_from_page_recognition

    page_path = work_dir / f"p14_page_{profile_id}.png"
    _synthetic_page(page_path)
    source_reg = SourceRegistry.from_csv(DEFAULT_SOURCE_REGISTRY_PATH)
    prof_reg = ProfileRegistry.from_yaml_file()
    layout_cfg = _default_layout_config_for_profile(profile_id, recognizer.config.reading_direction)
    p02 = load_preprocessing_recipe("grayscale_only")
    if device_name == "cuda":
        torch.cuda.reset_peak_memory_stats()

    stage_names = ("p01_ingestion", "p02_preprocess_timing_only", "p03_layout", "crnn_recognition", "p12_index_export")
    stage_times: dict[str, list[float]] = {s: [] for s in stage_names}
    totals: list[float] = []
    lines_found = 0
    for it in range(repeats + 1):  # first iteration is warm-up and is discarded
        marks: list[float] = [time.perf_counter()]
        ingested = load_page(page_path, page_index=0)
        marks.append(time.perf_counter())
        if p02 is not None:
            p02.run(ingested.image)
        marks.append(time.perf_counter())
        layout = segment_page_layout(ingested, config=layout_cfg, document_id="doc_p14", page_id="doc_p14_p01", page_index=0)
        marks.append(time.perf_counter())
        preds = ()
        if layout.lines:
            preds = recognizer.predict_batch(
                [s.crop_image.data for s in layout.lines],
                document_ids=["doc_p14"] * len(layout.lines),
                page_ids=["doc_p14_p01"] * len(layout.lines),
                line_ids=[s.line_id for s in layout.lines],
                bboxes=[[s.original_bbox.x_min, s.original_bbox.y_min, s.original_bbox.x_max, s.original_bbox.y_max] for s in layout.lines],
                reading_orders=[s.order_index for s in layout.lines],
            )
        _sync(device_name)
        marks.append(time.perf_counter())
        payload = {
            "schema_version": "p06_page_recognition_v1", "source_path": None, "source_sha256": None,
            "document_id": "doc_p14", "page_id": "doc_p14_p01", "page_index": 0, "profile_id": profile_id,
            "model_version": recognizer.config.model_version, "charset_version": recognizer.charset.charset_version,
            "preprocessing_recipe": "no_preprocessing", "layout_config_name": layout_cfg.config_name,
            "line_count": len(preds), "warnings": [], "lines": [p.to_dict() for p in preds],
        }
        bundle = build_bundle_from_page_recognition(
            payload, source_id=APPROVED_SYNTHETIC_SOURCES[profile_id], source_registry=source_reg, profile_registry=prof_reg
        )
        with SearchIndexDB(":memory:") as db:
            db.index_document_bundle(bundle, source_registry=source_reg, profile_registry=prof_reg)
        export_bundle_to_json(bundle)
        marks.append(time.perf_counter())
        lines_found = len(preds)
        if it == 0:
            continue
        for name, (a, b) in zip(stage_names, zip(marks[:-1], marks[1:])):
            stage_times[name].append((b - a) * 1000.0)
        totals.append((marks[-1] - marks[0]) * 1000.0)

    total_med = statistics.median(totals)
    return {
        "profile_id": profile_id,
        "device": device_name,
        "status": "ok",
        "repeats": repeats,
        "lines_found": lines_found,
        "stage_median_ms": {k: round(statistics.median(v), 3) for k, v in stage_times.items()},
        "total_median_ms": round(total_med, 3),
        "pages_per_sec": round(1000.0 / total_med, 3),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / _MIB, 2) if device_name == "cuda" else None,
    }


def _unavailable(kind: str, profile_id: str, device: str, reason: str) -> dict[str, Any]:
    base: dict[str, Any] = {"profile_id": profile_id, "device": device, "status": f"unavailable: {reason}"}
    if kind == "line":
        base.update(weights_source="none", repeats=0, batch1_median_ms=None, batch1_p95_ms=None,
                    lines_per_sec_batch1=None, lines_per_sec_batch16=None, peak_vram_mib=None)
    else:
        base.update(repeats=0, lines_found=0, stage_median_ms={}, total_median_ms=None,
                    pages_per_sec=None, peak_vram_mib=None)
    return base


def run_profiling(
    outputs_dir: Path,
    *,
    profiles: tuple[str, ...] = ACTIVE_PROFILES,
    devices: tuple[str, ...] = ("cpu", "cuda"),
    repeats: int = 20,
    page_repeats: int = 3,
    random_weights: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Profile line and page pipelines for each profile/device; missing weights -> ``unavailable``."""
    import torch

    from src.recognition import LineRecognizer

    line_rows: list[dict[str, Any]] = []
    page_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for device in devices:
            if device == "cuda" and not torch.cuda.is_available():
                for pid in profiles:
                    line_rows.append(_unavailable("line", pid, device, "cuda not available"))
                    page_rows.append(_unavailable("page", pid, device, "cuda not available"))
                continue
            for pid in profiles:
                try:
                    if random_weights:
                        rec, source = make_random_recognizer(pid, work, device), "random_init_self_test"
                    else:
                        ckpt = find_baseline_checkpoint(outputs_dir, pid)
                        if ckpt is None:
                            line_rows.append(_unavailable("line", pid, device, "baseline checkpoint not found locally"))
                            page_rows.append(_unavailable("page", pid, device, "baseline checkpoint not found locally"))
                            continue
                        rec = LineRecognizer.from_checkpoint(ckpt, device=device, expected_profile_id=pid)
                        source = f"trained_checkpoint:{ckpt.relative_to(outputs_dir).as_posix()}"
                    line_rows.append(profile_line_recognition(rec, pid, device, weights_source=source, repeats=repeats))
                    page_rows.append(profile_page_pipeline(rec, pid, device, work, repeats=page_repeats))
                    del rec
                except Exception as exc:  # noqa: BLE001 - recorded honestly, never swallowed silently
                    reason = f"{type(exc).__name__}: {str(exc)[:120]}"
                    line_rows.append(_unavailable("line", pid, device, reason))
                    page_rows.append(_unavailable("page", pid, device, reason))
    return line_rows, page_rows


# ---------------------------------------------------------------------------------------------
# Payload assembly, validation, exports
# ---------------------------------------------------------------------------------------------


def build_benchmark_payload(
    *,
    outputs_dir: Path,
    verification: dict[str, Any],
    line_latency: list[dict[str, Any]],
    page_pipeline: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble and validate the ``p14_system_benchmark_v1`` payload."""
    accuracy = collect_accuracy_reports(outputs_dir)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": utc_now_iso(),
        "environment": verify_environment(),
        "data_scope_notice": DATA_SCOPE_NOTICE,
        "verification": verification,
        "accuracy_reports": accuracy,
        "ablation_runs": collect_ablation_runs(outputs_dir),
        "cross_profile_comparisons": build_cross_profile_comparisons(accuracy),
        "line_latency": line_latency,
        "page_pipeline": page_pipeline,
        "limitations": list(LIMITATIONS),
    }
    validate_benchmark_payload(payload)
    return payload


def validate_benchmark_payload(payload: dict[str, Any]) -> None:
    """Validate a payload against ``p14_system_benchmark.schema.json`` (pure Python)."""
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemBenchmarkError("Benchmark payload must be an object.")
    missing = sorted(set(schema["required"]) - set(payload))
    if missing:
        raise SystemBenchmarkError(f"Benchmark payload missing keys: {missing}.")
    extra = sorted(set(payload) - set(schema["properties"]))
    if extra:
        raise SystemBenchmarkError(f"Benchmark payload has unexpected keys: {extra}.")
    if payload["schema_version"] != SCHEMA_VERSION:
        raise SystemBenchmarkError(f"Invalid schema_version {payload['schema_version']!r}.")
    for section, def_name in (
        ("accuracy_reports", "accuracy_report"), ("ablation_runs", "ablation_run"),
        ("cross_profile_comparisons", "comparison"), ("line_latency", "line_latency"),
        ("page_pipeline", "page_pipeline"),
    ):
        required = set(schema["$defs"][def_name]["required"])
        if not isinstance(payload[section], list):
            raise SystemBenchmarkError(f"{section} must be a list.")
        for idx, row in enumerate(payload[section]):
            gap = sorted(required - set(row))
            if gap:
                raise SystemBenchmarkError(f"{section}[{idx}] missing keys: {gap}.")
    for idx, row in enumerate(payload["line_latency"] + payload["page_pipeline"]):
        if row["status"] == "ok" and (row.get("peak_vram_mib") is None) != (row["device"] == "cpu"):
            raise SystemBenchmarkError(f"row {idx}: peak_vram_mib must be set iff device is cuda.")
    for row in payload["accuracy_reports"]:
        if row["is_real_archival_evaluation"] is not False:
            raise SystemBenchmarkError("No report may be labeled as a real archival evaluation in P14.")


def _flat_rows(payload: dict[str, Any]) -> list[tuple[str, str, str, str, Any]]:
    rows: list[tuple[str, str, str, str, Any]] = []
    for section in ("accuracy_reports", "ablation_runs", "cross_profile_comparisons", "line_latency", "page_pipeline"):
        for item in payload[section]:
            pid = str(item.get("profile_id", item.get("profile_a", "")))
            dev = str(item.get("device", ""))
            ident = str(item.get("report_path") or item.get("run_path") or item.get("comparison_id") or "")
            for key, value in item.items():
                if key in ("profile_id", "device", "report_path", "run_path", "comparison_id", "profile_a"):
                    continue
                if isinstance(value, dict):
                    for k2, v2 in value.items():
                        rows.append((section, pid, dev, f"{ident}|{key}.{k2}", v2))
                else:
                    rows.append((section, pid, dev, f"{ident}|{key}", value))
    return rows


def write_outputs(payload: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    """Write JSON, CSV and Markdown benchmark artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "p14_system_benchmark.json"
    csv_path = output_dir / "p14_system_benchmark.csv"
    md_path = output_dir / "p14_system_benchmark.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["section", "profile_id", "device", "metric", "value"])
    for row in _flat_rows(payload):
        writer.writerow(["" if v is None else v for v in row])
    csv_path.write_text(buf.getvalue(), encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    return {"json": json_path, "csv": csv_path, "markdown": md_path}


def _fmt(v: Any) -> str:
    return "n/a" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))


def render_markdown(payload: dict[str, Any]) -> str:
    """Render human-readable Markdown tables from a validated payload."""
    env = payload["environment"]
    out = [
        "# MIRAS OCR P14 System Benchmark",
        "",
        f"> {payload['data_scope_notice']}",
        "",
        f"Generated: `{payload['created_at_utc']}` | Python `{env.get('python')}` | torch `{env.get('torch')}` | "
        f"GPU `{env.get('gpu_name')}` ({_fmt(env.get('gpu_total_vram_mib'))} MiB)",
        "",
        "## Accuracy (read from existing reports; synthetic/rendered data only)",
        "",
        "| Report | Profile | Split | Lines | micro CER | micro WER | Exact-line rate | Scope |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for r in payload["accuracy_reports"]:
        out.append(
            f"| `{r['report_path']}` | {r['profile_id']} | {r['split_name']} | {r['line_count']} | "
            f"{_fmt(r['micro_cer'])} | {_fmt(r['micro_wer'])} | {_fmt(r['exact_line_match_rate'])} | {r['data_scope']} |"
        )
    out += ["", "## Cross-profile summary (descriptive, not controlled)", "",
            "| Comparison | A | B | CER A | CER B | Delta (B-A) |", "|---|---|---|---:|---:|---:|"]
    for c in payload["cross_profile_comparisons"]:
        out.append(
            f"| {c['comparison_id']} | {c['profile_a']} | {c['profile_b']} | {_fmt(c['micro_cer_a'])} | "
            f"{_fmt(c['micro_cer_b'])} | {_fmt(c['delta_cer_b_minus_a'])} |"
        )
    out += ["", "## Preprocessing / augmentation / capacity ablation runs (validation CER)", "",
            "| Profile | Run | Recipe | Augmentation | best val CER | best val WER | Epochs |", "|---|---|---|---|---:|---:|---:|"]
    for a in sorted(payload["ablation_runs"], key=lambda x: (x["profile_id"], x["run_name"])):
        out.append(
            f"| {a['profile_id']} | {a['run_name']} | {a['preprocessing_recipe']} | "
            f"{a['augmentation_policy_id'] if a['use_augmentation'] else 'none'} | {_fmt(a['best_val_cer'])} | "
            f"{_fmt(a['best_val_wer'])} | {a['epochs_completed']} |"
        )
    out += ["", "## Single-line latency / throughput / VRAM", "",
            "| Profile | Device | Status | Weights | Median ms | P95 ms | Lines/s (b=1) | Lines/s (b=16) | Peak VRAM MiB |",
            "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for r in payload["line_latency"]:
        out.append(
            f"| {r['profile_id']} | {r['device']} | {r['status']} | {r['weights_source']} | {_fmt(r['batch1_median_ms'])} | "
            f"{_fmt(r['batch1_p95_ms'])} | {_fmt(r['lines_per_sec_batch1'])} | {_fmt(r['lines_per_sec_batch16'])} | "
            f"{_fmt(r['peak_vram_mib'])} |"
        )
    out += ["", "## Full-page pipeline (P01 -> P02 -> P03 -> CRNN -> P12)", "",
            "| Profile | Device | Status | Lines | Total ms | Pages/s | Stage median ms | Peak VRAM MiB |",
            "|---|---|---|---:|---:|---:|---|---:|"]
    for r in payload["page_pipeline"]:
        stages = ", ".join(f"{k}={v}" for k, v in r["stage_median_ms"].items()) or "n/a"
        out.append(
            f"| {r['profile_id']} | {r['device']} | {r['status']} | {r['lines_found']} | {_fmt(r['total_median_ms'])} | "
            f"{_fmt(r['pages_per_sec'])} | {stages} | {_fmt(r['peak_vram_mib'])} |"
        )
    out += ["", "## Verification summary", ""]
    for key, val in payload["verification"].items():
        if isinstance(val, dict) and "ok" in val:
            out.append(f"- **{key}**: {'PASS' if val['ok'] else 'FAIL'}")
    out += ["", "## Limitations", ""] + [f"- {x}" for x in payload["limitations"]] + [""]
    return "\n".join(out)
