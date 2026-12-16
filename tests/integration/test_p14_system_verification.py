"""Phase P14 integration tests: benchmark aggregation, profiling, audits, and CUDA CLI teardown."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from src.datasets.source_registry import DEFAULT_SOURCE_REGISTRY_PATH
from src.datasets.tr_synthetic_corpus import prepare_tr_synthetic_experiment
from src.evaluation.system_benchmark import (
    SystemBenchmarkError,
    audit_dependency_lock,
    audit_governance,
    audit_workspace_hygiene,
    build_benchmark_payload,
    build_cross_profile_comparisons,
    collect_ablation_runs,
    collect_accuracy_reports,
    run_profiling,
    validate_benchmark_payload,
    write_outputs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_fake_report(path: Path, profile_id: str, micro_cer: float, micro_wer: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "split_name": "test",
        "evaluation": {
            "overall": {
                "raw": {
                    "line_count": 20,
                    "micro_cer": micro_cer,
                    "micro_wer": micro_wer,
                    "macro_cer": micro_cer,
                    "macro_wer": micro_wer,
                    "exact_line_match_rate": 0.5,
                }
            }
        },
        "provenance": {
            "profile_id": profile_id,
            "model_version": "crnn_base_v1.0.0",
            "charset_version": f"{profile_id}_v1.0.0",
            "dataset_version": "synthetic_fixture_v1",
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_fake_run_meta(path: Path, profile_id: str, run_name: str, recipe: str, val_cer: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "training_config": {
            "profile_id": profile_id,
            "run_name": run_name,
            "preprocessing_recipe": recipe,
            "use_augmentation": False,
            "augmentation_policy_id": None,
        },
        "result_summary": {
            "best_val_cer": val_cer,
            "best_val_wer": min(1.0, val_cer * 2.0),
            "epochs_completed": 5,
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_p14_benchmark_aggregation_and_missing_checkpoint_handling(tmp_path: Path) -> None:
    fake_outputs = tmp_path / "outputs"
    _write_fake_report(fake_outputs / "p07_ar_modern_experiment/reports/evaluation_report.json", "ar_modern_print", 0.05, 0.20)
    _write_fake_report(fake_outputs / "p08_ar_historical_experiment/reports/evaluation_report.json", "ar_historical_print", 0.12, 0.35)
    # val_tuning reports must not be mixed into held-out test aggregation.
    _write_fake_report(fake_outputs / "p07_ar_modern_experiment/reports/val_tuning/evaluation_report.json", "ar_modern_print", 0.99, 0.99)
    _write_fake_run_meta(fake_outputs / "p07_ar_modern_experiment/runs/r1/run_metadata.json", "ar_modern_print", "r1", "no_preprocessing", 0.06)

    acc = collect_accuracy_reports(fake_outputs)
    assert len(acc) == 2
    assert {r["profile_id"] for r in acc} == {"ar_modern_print", "ar_historical_print"}
    assert all(r["is_real_archival_evaluation"] is False for r in acc)

    comps = build_cross_profile_comparisons(acc)
    assert len(comps) == 1
    assert comps[0]["comparison_id"] == "P07_vs_P08"
    assert comps[0]["delta_cer_b_minus_a"] == pytest.approx(0.07)

    abls = collect_ablation_runs(fake_outputs)
    assert len(abls) == 1 and abls[0]["preprocessing_recipe"] == "no_preprocessing"

    # Missing checkpoints must produce explicit 'unavailable' rows rather than fabricated numbers.
    line_rows, page_rows = run_profiling(
        fake_outputs,
        profiles=("tr_latin_print", "ottoman_print"),
        devices=("cpu",),
        repeats=2,
        page_repeats=1,
        random_weights=False,
    )
    assert len(line_rows) == 2 and len(page_rows) == 2
    assert all(r["status"].startswith("unavailable:") for r in line_rows + page_rows)
    assert all(r["batch1_median_ms"] is None for r in line_rows)


def test_p14_profiling_and_schema_validation(tmp_path: Path) -> None:
    devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
    line_rows, page_rows = run_profiling(
        REPO_ROOT / "outputs",
        profiles=("tr_latin_print", "ar_modern_print"),
        devices=devices,
        repeats=2,
        page_repeats=1,
        random_weights=True,
    )
    assert len(line_rows) == 2 * len(devices)
    assert len(page_rows) == 2 * len(devices)
    for row in line_rows:
        assert row["status"] == "ok"
        assert row["batch1_median_ms"] > 0.0
        assert row["lines_per_sec_batch1"] > 0.0
        assert (row["peak_vram_mib"] is not None) == (row["device"] == "cuda")
    for row in page_rows:
        assert row["status"] == "ok"
        assert row["total_median_ms"] > 0.0
        assert row["lines_found"] >= 1

    payload = build_benchmark_payload(
        outputs_dir=tmp_path / "empty_outputs",
        verification={"self_test_mode": True},
        line_latency=line_rows,
        page_pipeline=page_rows,
    )
    written = write_outputs(payload, tmp_path / "bench_out")
    assert written["json"].is_file()
    assert written["csv"].is_file()
    assert written["markdown"].is_file()

    with written["csv"].open("r", encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) > 0
    assert "MIRAS OCR P14 System Benchmark" in written["markdown"].read_text(encoding="utf-8")

    # Malformed payload must be rejected cleanly.
    bad = dict(payload)
    bad["schema_version"] = "wrong"
    with pytest.raises(SystemBenchmarkError):
        validate_benchmark_payload(bad)


def test_p14_dependency_governance_and_hygiene_audits() -> None:
    dep = audit_dependency_lock(REPO_ROOT / "requirements.txt")
    assert dep["ok"] is True, dep
    assert dep["forbidden_ocr_packages_installed"] == []

    gov = audit_governance(DEFAULT_SOURCE_REGISTRY_PATH)
    assert gov["ok"] is True, gov
    assert gov["quran_profile_locked"] is True

    hyg = audit_workspace_hygiene(REPO_ROOT)
    assert hyg["ok"] is True, hyg
    assert hyg["tracked_forbidden_files"] == []


def test_p14_train_line_ocr_cuda_clean_teardown(tmp_path: Path) -> None:
    exp_root = tmp_path / "exp"
    art = prepare_tr_synthetic_experiment(
        exp_root, num_documents=6, pages_per_document=1, lines_per_page=4, seed=7
    )
    run_dir = tmp_path / "run"
    device_arg = "cuda" if torch.cuda.is_available() else "cpu"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train_line_ocr.py"),
            "--config",
            str(REPO_ROOT / "configs" / "training" / "tr_latin_print_v2_large.json"),
            "--manifest",
            str(art.manifest_path),
            "--data-root",
            str(exp_root),
            "--output-dir",
            str(run_dir),
            "--device",
            device_arg,
            "--epochs",
            "1",
            "--allow-page-split",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr[-500:]}"
    assert (run_dir / "best_checkpoint.pt").is_file()
    assert (run_dir / "run_metadata.json").is_file()
