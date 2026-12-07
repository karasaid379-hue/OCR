"""Unit and acceptance tests for MIRAS OCR Phase P00 (development environment)."""

from __future__ import annotations

import getpass
import importlib.util
import json
from pathlib import Path
import platform
import struct
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_environment  # noqa: E402


def test_python_version_and_virtualenv_isolation() -> None:
    """Verify Python 3.13.x, 64-bit pointer width, and active .venv isolation."""
    assert sys.version_info[:2] == (3, 13)
    assert struct.calcsize("P") * 8 == 64
    assert sys.prefix != sys.base_prefix


def test_minimal_packages_and_pillow_numpy_roundtrip() -> None:
    """Verify torch, numpy, and Pillow import cleanly and share array data."""
    assert torch.__version__
    assert np.__version__
    assert Image.__version__

    img = Image.new("RGB", (8, 4), color=(12, 34, 56))
    arr = np.asarray(img)
    assert arr.shape == (4, 8, 3)
    assert arr.dtype == np.uint8
    assert tuple(int(v) for v in arr[0, 0]) == (12, 34, 56)


@pytest.mark.parametrize(
    "prohibited_pkg",
    ["pytesseract", "easyocr", "paddleocr", "kraken", "transformers"],
)
def test_prohibited_ocr_engines_not_installed(prohibited_pkg: str) -> None:
    """Verify no ready-made OCR/HTR packages or pretrained pipelines are installed."""
    assert importlib.util.find_spec(prohibited_pkg) is None


def test_cpu_fallback_verification_and_explanation() -> None:
    """Verify deterministic CPU fallback math and factual explanation builder."""
    cpu_result = check_environment.run_tensor_verification(torch.device("cpu"))
    assert cpu_result.device_used == "cpu"
    assert cpu_result.succeeded is True
    assert cpu_result.actual == [[20.0, 23.0], [44.0, 51.0]]

    cpu_only_msg = check_environment.build_cpu_fallback_explanation(None)
    assert "CPU-only" in cpu_only_msg
    assert "torch.cuda.is_available()" in cpu_only_msg

    mismatch_msg = check_environment.build_cpu_fallback_explanation("13.0")
    assert "13.0" in mismatch_msg
    assert "nvidia-smi" in mismatch_msg


def test_active_environment_gpu_report() -> None:
    """Verify PyTorch detects the RTX 4060 GPU and passes CUDA tensor round-trip."""
    report = check_environment.collect_environment_report()
    assert report.cuda_available is True
    assert report.cuda_device_count >= 1
    assert len(report.gpu_devices) >= 1
    assert "RTX 4060" in report.gpu_devices[0].name
    assert report.tensor_verification.device_used == "cuda:0"
    assert report.tensor_verification.succeeded is True
    assert report.tensor_verification.actual == [[20.0, 23.0], [44.0, 51.0]]


def test_privacy_redaction() -> None:
    """Verify diagnostic output and sanitize_text scrub home path, user, and host."""
    report = check_environment.collect_environment_report()
    text_out = check_environment.format_report_text(report)
    json_out = check_environment.format_report_json(report)

    home_str = str(Path.home())
    user_str = getpass.getuser()
    host_str = platform.node()

    for output in (text_out, json_out):
        assert home_str.lower() not in output.lower()
        if user_str:
            assert user_str.lower() not in output.lower()
        if host_str:
            assert host_str.lower() not in output.lower()

    synthetic = f"path={home_str}\\data user={user_str} host={host_str}"
    scrubbed = check_environment.sanitize_text(synthetic)
    assert "<USER_HOME>" in scrubbed
    assert home_str.lower() not in scrubbed.lower()
    if user_str:
        assert user_str.lower() not in scrubbed.lower()
    if host_str:
        assert host_str.lower() not in scrubbed.lower()


def test_cli_script_require_cuda_and_json() -> None:
    """Verify CLI execution with --require-cuda --json returns code 0 and valid JSON."""
    proc = subprocess.run(
        [sys.executable, "scripts/check_environment.py", "--require-cuda", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    parsed = json.loads(proc.stdout)
    assert parsed["cuda_available"] is True
    assert parsed["in_virtualenv"] is True
    assert parsed["tensor_verification"]["succeeded"] is True
    assert parsed["tensor_verification"]["device_used"] == "cuda:0"


def test_single_manifest_and_gitignore_rules() -> None:
    """Verify single dependency manifest and required .gitignore exclusion rules."""
    req_path = REPO_ROOT / "requirements.txt"
    pyproject_path = REPO_ROOT / "pyproject.toml"
    gitignore_path = REPO_ROOT / ".gitignore"

    assert req_path.is_file()
    assert not pyproject_path.exists()
    assert gitignore_path.is_file()

    gitignore_lines = {
        line.strip()
        for line in gitignore_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required_pattern in (
        ".venv/",
        "data/raw/",
        "data/processed/",
        "models/checkpoints/",
        "*.pt",
        ".env",
    ):
        assert required_pattern in gitignore_lines
