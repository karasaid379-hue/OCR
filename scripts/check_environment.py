"""Privacy-safe environment and PyTorch GPU/CPU diagnostic script for MIRAS OCR (P00).

Inspects Python version/isolation, minimal numerical/image dependencies, and
PyTorch CUDA availability, then executes a deterministic 2x2 matrix operation
on GPU (or CPU fallback) and verifies the copied-back result on CPU.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import getpass
import json
import logging
from pathlib import Path
import platform
import re
import struct
import sys

import numpy as np
from PIL import Image
import torch

LOGGER = logging.getLogger("miras_ocr.check_environment")

EXPECTED_MATRIX: list[list[float]] = [[20.0, 23.0], [44.0, 51.0]]


@dataclass(frozen=True)
class GpuDeviceInfo:
    """Metadata for a single CUDA-capable GPU visible to PyTorch."""

    index: int
    name: str
    compute_capability: str
    total_vram_mib: int


@dataclass(frozen=True)
class TensorVerificationResult:
    """Result of allocating, computing, and copying back a verification tensor."""

    device_used: str
    succeeded: bool
    expected: list[list[float]]
    actual: list[list[float]]
    note: str


@dataclass(frozen=True)
class EnvironmentReport:
    """Privacy-safe snapshot of the MIRAS OCR Python and PyTorch runtime."""

    python_version: str
    python_implementation: str
    python_arch: str
    in_virtualenv: bool
    executable_scope: str
    os_summary: str
    package_versions: dict[str, str]
    cuda_packaged_version: str | None
    cuda_available: bool
    cuda_device_count: int
    gpu_devices: list[GpuDeviceInfo]
    tensor_verification: TensorVerificationResult


def sanitize_text(value: str) -> str:
    """Scrub home directory paths, OS username, and hostname from diagnostic text."""
    sanitized = value
    home_path = str(Path.home())
    home_variants = {
        home_path,
        home_path.replace("\\", "/"),
        home_path.replace("/", "\\"),
    }
    for variant in sorted((v for v in home_variants if v), key=len, reverse=True):
        sanitized = re.sub(re.escape(variant), "<USER_HOME>", sanitized, flags=re.IGNORECASE)

    try:
        username = getpass.getuser()
    except Exception:
        username = ""
    if username:
        sanitized = re.sub(re.escape(username), "<REDACTED_USER>", sanitized, flags=re.IGNORECASE)

    hostname = platform.node()
    if hostname:
        sanitized = re.sub(re.escape(hostname), "<REDACTED_HOST>", sanitized, flags=re.IGNORECASE)

    return sanitized


def _get_os_summary() -> str:
    """Return generic OS family and CPU architecture without private host details."""
    system_name = platform.system()
    machine = platform.machine() or "unknown"
    if system_name == "Windows" and hasattr(sys, "getwindowsversion"):
        win_ver = sys.getwindowsversion()
        win_label = "Windows 11" if win_ver.build >= 22000 else "Windows 10"
        return f"{win_label} ({machine})"
    return f"{system_name} ({machine})"


def _get_executable_scope() -> str:
    """Report whether Python runs from the workspace .venv without exposing user paths."""
    repo_root = Path(__file__).resolve().parent.parent
    prefix_path = Path(sys.prefix).resolve()
    try:
        rel = prefix_path.relative_to(repo_root)
        rel_posix = rel.as_posix()
        return f"workspace_venv (<WORKSPACE>/{rel_posix})"
    except ValueError:
        return "external_python"


def build_cpu_fallback_explanation(cuda_packaged_version: str | None) -> str:
    """Build a factual explanation when PyTorch reports torch.cuda.is_available() == False."""
    base_fact = (
        "CUDA availability is determined solely by PyTorch runtime (torch.cuda.is_available()), "
        "not inferred from nvidia-smi."
    )
    if cuda_packaged_version is None:
        return (
            "Running on CPU fallback because the installed PyTorch build is CPU-only "
            "(torch.version.cuda is None). Install the CUDA-enabled wheel from "
            "https://download.pytorch.org/whl/cu130 on a machine with a compatible NVIDIA driver "
            f"to enable GPU acceleration. {base_fact}"
        )
    return (
        f"Running on CPU fallback because torch.cuda.is_available() returned False even though "
        f"PyTorch includes CUDA runtime {cuda_packaged_version}. Possible causes: no supported "
        "NVIDIA GPU is present, the NVIDIA display driver is missing or older than the packaged "
        f"CUDA runtime, or the GPU is blocked in this session. {base_fact}"
    )


def run_tensor_verification(device: torch.device, note: str = "") -> TensorVerificationResult:
    """Allocate tensors on ``device``, run (A @ B) + 1.0, copy back to CPU, and verify."""
    torch.manual_seed(42)

    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=device)
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=torch.float32, device=device)
    c_dev = (a @ b) + 1.0

    if device.type == "cuda":
        if not c_dev.is_cuda:
            raise RuntimeError("Expected output tensor to reside on CUDA device before CPU copy.")
        torch.cuda.synchronize(device)

    c_cpu = c_dev.to("cpu")
    if c_cpu.device.type != "cpu":
        raise RuntimeError(f"Expected copied-back tensor on cpu, got {c_cpu.device.type}.")

    expected_tensor = torch.tensor(EXPECTED_MATRIX, dtype=torch.float32, device="cpu")
    succeeded = bool(torch.allclose(c_cpu, expected_tensor, atol=1e-5))
    actual_values = [[float(round(val, 6)) for val in row] for row in c_cpu.tolist()]

    return TensorVerificationResult(
        device_used=str(device),
        succeeded=succeeded,
        expected=EXPECTED_MATRIX,
        actual=actual_values,
        note=note or f"Tensor math verified on {device} and copied back to CPU.",
    )


def collect_environment_report() -> EnvironmentReport:
    """Collect a privacy-safe report of Python, dependencies, CUDA status, and tensor test."""
    in_virtualenv = sys.prefix != sys.base_prefix
    python_arch = f"{struct.calcsize('P') * 8}bit"
    cuda_packaged = torch.version.cuda
    cuda_available = bool(torch.cuda.is_available())
    cuda_count = int(torch.cuda.device_count()) if cuda_available else 0

    gpu_devices: list[GpuDeviceInfo] = []
    if cuda_available:
        for idx in range(cuda_count):
            props = torch.cuda.get_device_properties(idx)
            cap = torch.cuda.get_device_capability(idx)
            gpu_devices.append(
                GpuDeviceInfo(
                    index=idx,
                    name=torch.cuda.get_device_name(idx),
                    compute_capability=f"{cap[0]}.{cap[1]}",
                    total_vram_mib=int(props.total_memory // (1024 * 1024)),
                )
            )
        verification = run_tensor_verification(
            torch.device("cuda:0"),
            note="GPU tensor allocated on cuda:0, computed via CUDA kernels, and copied back to CPU.",
        )
    else:
        verification = run_tensor_verification(
            torch.device("cpu"),
            note=build_cpu_fallback_explanation(cuda_packaged),
        )

    return EnvironmentReport(
        python_version=platform.python_version(),
        python_implementation=platform.python_implementation(),
        python_arch=python_arch,
        in_virtualenv=in_virtualenv,
        executable_scope=_get_executable_scope(),
        os_summary=_get_os_summary(),
        package_versions={
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "pillow": str(Image.__version__),
        },
        cuda_packaged_version=str(cuda_packaged) if cuda_packaged is not None else None,
        cuda_available=cuda_available,
        cuda_device_count=cuda_count,
        gpu_devices=gpu_devices,
        tensor_verification=verification,
    )


def format_report_text(report: EnvironmentReport) -> str:
    """Format an EnvironmentReport as human-readable text with privacy scrubbing."""
    lines = [
        "=== MIRAS OCR P00 Environment Diagnostic ===",
        f"OS Summary         : {report.os_summary}",
        f"Python             : {report.python_implementation} {report.python_version} ({report.python_arch})",
        f"Virtualenv Active  : {report.in_virtualenv} [{report.executable_scope}]",
        f"PyTorch Version    : {report.package_versions['torch']}",
        f"NumPy Version      : {report.package_versions['numpy']}",
        f"Pillow Version     : {report.package_versions['pillow']}",
        f"Packaged CUDA      : {report.cuda_packaged_version or 'None (CPU-only wheel)'}",
        f"CUDA Available     : {report.cuda_available}",
        f"CUDA Device Count  : {report.cuda_device_count}",
    ]
    if report.gpu_devices:
        for gpu in report.gpu_devices:
            lines.append(
                f"GPU[{gpu.index}]             : {gpu.name} "
                f"(Compute {gpu.compute_capability}, {gpu.total_vram_mib} MiB VRAM)"
            )
    else:
        lines.append("GPU[0]             : None detected by PyTorch CUDA runtime")

    tv = report.tensor_verification
    lines.extend(
        [
            "--- Tensor Verification ---",
            f"Device Used        : {tv.device_used}",
            f"Verification Passed: {tv.succeeded}",
            f"Expected Result    : {tv.expected}",
            f"Actual Result (CPU): {tv.actual}",
            f"Note               : {tv.note}",
        ]
    )
    return sanitize_text("\n".join(lines))


def format_report_json(report: EnvironmentReport) -> str:
    """Serialize an EnvironmentReport to formatted JSON with privacy scrubbing."""
    payload = json.dumps(asdict(report), indent=2, ensure_ascii=False)
    return sanitize_text(payload)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running P00 environment diagnostics."""
    parser = argparse.ArgumentParser(
        description="Run MIRAS OCR P00 environment and PyTorch GPU/CPU verification."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit diagnostic output in JSON format.",
    )
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Exit with code 2 if torch.cuda.is_available() is False.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    report = collect_environment_report()

    if args.json:
        print(format_report_json(report))
    else:
        print(format_report_text(report))

    if not report.tensor_verification.succeeded:
        LOGGER.error("Tensor verification failed.")
        return 1
    if args.require_cuda and not report.cuda_available:
        LOGGER.error("CUDA was required via --require-cuda, but torch.cuda.is_available() is False.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
