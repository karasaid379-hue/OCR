"""Phase P14 CLI: system verification, cross-profile benchmark aggregation, and CPU/CUDA profiling."""

from __future__ import annotations

import argparse
import ctypes
import gc
import logging
from pathlib import Path
import sys
import tempfile

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.source_registry import DEFAULT_SOURCE_REGISTRY_PATH  # noqa: E402
from src.evaluation.system_benchmark import (  # noqa: E402
    ACTIVE_PROFILES,
    audit_dependency_lock,
    audit_governance,
    audit_workspace_hygiene,
    build_benchmark_payload,
    run_profiling,
    run_self_test_sweep,
    verify_environment,
    write_outputs,
)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _clean_exit_after_cuda_cli(exit_code: int) -> None:
    """Exit cleanly on Windows when CUDA was initialized to avoid cuDNN DLL teardown crash."""
    logging.shutdown()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    if sys.platform == "win32" and torch.cuda.is_initialized():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k32.TerminateProcess.restype = ctypes.c_int
        k32.TerminateProcess(k32.GetCurrentProcess(), int(exit_code))
    raise SystemExit(exit_code)


def run_self_test() -> int:
    """Verify P14 audits, random-weight profiling contract, and JSON/CSV/MD schema exports."""
    env = verify_environment()
    dep = audit_dependency_lock(REPO_ROOT / "requirements.txt")
    gov = audit_governance(DEFAULT_SOURCE_REGISTRY_PATH)
    hyg = audit_workspace_hygiene(REPO_ROOT)
    assert dep["ok"], f"Dependency lock audit failed: {dep}"
    assert gov["ok"], f"Governance audit failed: {gov}"
    assert hyg["ok"], f"Workspace hygiene audit failed: {hyg}"

    devices = ("cpu", "cuda") if env["cuda_available"] else ("cpu",)
    line_rows, page_rows = run_profiling(
        REPO_ROOT / "outputs",
        profiles=("tr_latin_print", "ottoman_print"),
        devices=devices,
        repeats=2,
        page_repeats=1,
        random_weights=True,
    )
    assert all(r["status"] == "ok" for r in line_rows + page_rows)

    with tempfile.TemporaryDirectory() as tmp:
        payload = build_benchmark_payload(
            outputs_dir=REPO_ROOT / "outputs",
            verification={
                "dependency_lock": dep,
                "governance": gov,
                "workspace_hygiene": hyg,
                "self_test_mode": True,
            },
            line_latency=line_rows,
            page_pipeline=page_rows,
        )
        written = write_outputs(payload, Path(tmp) / "p14_out")
        assert all(p.is_file() for p in written.values())

    print(
        f"[PASS] Phase P14 run_p14_system_benchmark.py self-test passed "
        f"(profiles=2, devices={list(devices)}, reports={len(payload['accuracy_reports'])})."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Run MIRAS OCR Phase P14 system verification and CPU/CUDA benchmark suite."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "p14_system_verification",
        help="Output directory for p14_system_benchmark.{json,csv,md}.",
    )
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=REPO_ROOT / "outputs",
        help="Root directory holding P06-P13 evaluation reports and baseline checkpoints.",
    )
    parser.add_argument(
        "--devices",
        type=str,
        default="cpu,cuda",
        help="Comma-separated devices to profile (cpu,cuda).",
    )
    parser.add_argument("--repeats", type=int, default=15, help="Batch-1 line latency repeats.")
    parser.add_argument("--page-repeats", type=int, default=3, help="Full-page pipeline repeats.")
    parser.add_argument(
        "--run-self-test-sweep",
        action="store_true",
        help="Run every scripts/*.py --self-test entry point and record results.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in fast contract self-test using tiny random weights in a temp directory.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    dep = audit_dependency_lock(REPO_ROOT / "requirements.txt")
    gov = audit_governance(DEFAULT_SOURCE_REGISTRY_PATH)
    hyg = audit_workspace_hygiene(REPO_ROOT)

    verification: dict[str, object] = {
        "dependency_lock": dep,
        "governance": gov,
        "workspace_hygiene": hyg,
    }
    if args.run_self_test_sweep:
        verification["self_test_sweep"] = run_self_test_sweep(REPO_ROOT)

    devices = tuple(d.strip() for d in args.devices.split(",") if d.strip())
    line_rows, page_rows = run_profiling(
        args.outputs_root,
        profiles=ACTIVE_PROFILES,
        devices=devices,
        repeats=args.repeats,
        page_repeats=args.page_repeats,
        random_weights=False,
    )

    payload = build_benchmark_payload(
        outputs_dir=args.outputs_root,
        verification=verification,
        line_latency=line_rows,
        page_pipeline=page_rows,
    )
    written = write_outputs(payload, args.output_dir)
    print(f"Saved JSON: {written['json']}")
    print(f"Saved CSV : {written['csv']}")
    print(f"Saved MD  : {written['markdown']}")
    print(
        f"Reports={len(payload['accuracy_reports'])}, Ablations={len(payload['ablation_runs'])}, "
        f"LineProfiles={len(line_rows)}, PageProfiles={len(page_rows)}"
    )
    return 0


if __name__ == "__main__":
    _clean_exit_after_cuda_cli(main())
