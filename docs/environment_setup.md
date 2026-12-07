# MIRAS OCR – Environment Assessment & Setup Guide (P00)

This document records the hardware/software assessment, platform rationale, Windows PowerShell setup commands, and verified GPU diagnostic output for **MIRAS OCR Phase P00**.

---

## 1. Environment Assessment Report (Verified)

All values below were measured directly on the development machine prior to package installation:

| Component | Verified Value |
|---|---|
| Operating System | Windows 11 Home Single Language (`CoreSingleLanguage`, `26H2`, OS Build `26300.9974`, 64-bit AMD64) |
| Shell | Windows PowerShell `5.1.26100.9818` (`RemoteSigned` process policy; `LongPathsEnabled = 1`) |
| CPU | 13th Gen Intel Core i9-13980HX (`32` logical processors, ~2.42 GHz base) |
| System RAM | `15.63 GB` usable physical RAM (`~3.21 GB` free / `79%` load at inspection) |
| Disk Space | Drive `C:\` (NTFS) — `928.21 GB` total, `393.53 GB` free |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB` VRAM, Compute Capability `8.9` / Ada Lovelace) |
| NVIDIA Driver | `591.44` (`nvcuda.dll` present; `nvidia-smi` reports max driver CUDA `13.1`) |
| Visual C++ Runtime | `vcruntime140.dll`, `vcruntime140_1.dll`, `msvcp140.dll` present in `C:\Windows\System32` |
| Python Selected | CPython `3.13.16` (64-bit, installed at `<USER_HOME>\.local\bin\python3.13.exe`) |
| Git | `git version 2.53.0.windows.2` |

> **Resource Note:** Because the machine has `15.63 GB` physical RAM (often ~79% utilized under Windows + IDE workloads), later phases (`P01` PDF rasterization and `P05+` DataLoaders) should enforce explicit pixel/page memory caps and conservative `num_workers`.

---

## 2. Technical Rationale & Official Compatibility References

1. **Windows Native vs. WSL2:**
   - **Choice:** **Windows Native** (`c:\OCR\.venv` via Windows PowerShell 5.1).
   - **Trade-offs:** WSL2 runs inside a Hyper-V virtual machine (`vmmemWSL`) that consumes 2–6 GB of RAM on a 16 GB laptop, incurs slow filesystem I/O when reading Windows paths under `/mnt/c/OCR`, and is unnecessary because PyTorch provides official Windows (`win_amd64`) CUDA wheels with full cuDNN support for our CRNN (CNN + BiLSTM + `CTCLoss`) architecture.
   - **Path Hygiene:** `<USER_HOME>` contains spaces and non-ASCII characters, whereas `c:\OCR` is pure ASCII without spaces; placing `.venv` inside `c:\OCR\.venv` avoids path-encoding issues in C++/CUDA extensions.

2. **Python `3.13.16` vs. Python `3.15.0`:**
   - Both `3.13.16` and `3.15.0` are present on the system. `Python 3.13` has mature prebuilt `cp313-win_amd64` binary wheels across PyTorch (`cu130`), NumPy, Pillow, pytest, and upcoming dependencies (`PyMuPDF` in P01), avoiding C++ compilation failures on `.0` Python releases.

3. **PyTorch `cu130` Wheel Channel (Why Not Default PyPI or Standalone CUDA Toolkit):**
   - Official PyTorch local install guide: <https://pytorch.org/get-started/locally/>
   - Official PyTorch CUDA 13.0 wheel index: <https://download.pytorch.org/whl/cu130/>
   - NVIDIA CUDA Compatibility documentation: <https://docs.nvidia.com/deploy/cuda-compatibility/>
   - Driver `591.44` reports a maximum supported CUDA version of `13.1`. Default PyPI `torch` wheels in late-2026 releases target CUDA `13.2+`, which exceeds `13.1`. Selecting `https://download.pytorch.org/whl/cu130` installs `torch==2.14.1+cu130` (packaged CUDA runtime `13.0 <= 13.1`), natively supporting Ada Lovelace (`sm_89`) without upgrading drivers or installing a multi-gigabyte standalone CUDA Toolkit (`nvcc`).
   - `torchvision` and `torchaudio` are intentionally omitted because we do not process audio and will implement our image pipeline and CRNN models from scratch.

4. **Single Dependency Manifest (`requirements.txt`):**
   - `requirements.txt` supports `--extra-index-url https://download.pytorch.org/whl/cu130` and exact `+cu130` version pinning in one file. No `pyproject.toml` is maintained in P00 so there is strictly one source of truth.

---

## 3. Beginner Guide: Key Concepts

- **Virtual Environment (`.venv`):** An isolated "project toolbox" inside `c:\OCR\.venv` holding its own `python.exe`, `pip.exe`, and installed packages (`Lib\site-packages`). Projects never overwrite each other's library versions.
- **`pip` & Wheels (`.whl`):** `pip` installs Python libraries. Libraries backed by C++/CUDA ship precompiled `.whl` archives matched to a specific Python ABI (`cp313`) and OS (`win_amd64`).
- **PyTorch (`torch`):** A tensor, autograd, and neural-network framework. Installing `torch` provides building blocks (`Conv2d`, `LSTM`, `CTCLoss`) that start with **random weights**—it contains **no** pretrained OCR/HTR models.
- **CPU, GPU, and VRAM:** Your **CPU** excels at sequential control and disk I/O using system RAM. Your **GPU** (RTX 4060) executes thousands of parallel tensor operations using its dedicated `8188 MiB` (**VRAM**). Tensor memory scales as:
  `bytes = number_of_elements * bytes_per_element` (e.g., `4` bytes for `float32`).
- **Three Meanings of "CUDA":**
  1. **NVIDIA Driver CUDA Compatibility (`13.1` in `nvidia-smi`):** The highest CUDA runtime version your graphics driver (`nvcuda.dll`) can execute—it does **not** install CUDA libraries for Python by itself.
  2. **Standalone CUDA Toolkit (`nvcc`):** Only needed if you compile custom C++/CUDA `.cu` kernels yourself. Not required for MIRAS OCR.
  3. **PyTorch Packaged CUDA Runtime (`+cu130`):** Bundled inside the PyTorch wheel inside `.venv`. Only running `torch.cuda.is_available()` and a GPU tensor check in Python proves GPU execution works.

---

## 4. Clean Environment Setup (Windows PowerShell)

Run all commands from working directory **`c:\OCR`**:

### Option A: GPU Environment (Recommended for this machine)

```powershell
# 1. Create an isolated Python 3.13 virtual environment
python3.13 -m venv .venv

# 2. (Optional) Activate the environment for interactive shell use
.\.venv\Scripts\Activate.ps1

# 3. Install exact pinned packages (uses PyTorch cu130 index + PyPI)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 4. Verify dependency consistency
.\.venv\Scripts\python.exe -m pip check

# 5. Run the P00 environment and GPU verification script
.\.venv\Scripts\python.exe scripts\check_environment.py --require-cuda

# 6. Run the P00 automated test suite
.\.venv\Scripts\python.exe -m pytest -v tests\unit\test_p00_environment.py
```

### Option B: CPU-Only Fallback (Machines without a compatible NVIDIA GPU)

```powershell
python3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch numpy pillow pytest
.\.venv\Scripts\python.exe scripts\check_environment.py
```

---

## 5. Recorded Verification Output (Actual Run)

Command executed in `c:\OCR`:

```powershell
.\.venv\Scripts\python.exe scripts\check_environment.py --require-cuda
```

Actual output:

```text
=== MIRAS OCR P00 Environment Diagnostic ===
OS Summary         : Windows 11 (AMD64)
Python             : CPython 3.13.16 (64bit)
Virtualenv Active  : True [workspace_venv (<WORKSPACE>/.venv)]
PyTorch Version    : 2.14.1+cu130
NumPy Version      : 2.5.5
Pillow Version     : 13.0.0
Packaged CUDA      : 13.0
CUDA Available     : True
CUDA Device Count  : 1
GPU[0]             : NVIDIA GeForce RTX 4060 Laptop GPU (Compute 8.9, 8187 MiB VRAM)
--- Tensor Verification ---
Device Used        : cuda:0
Verification Passed: True
Expected Result    : [[20.0, 23.0], [44.0, 51.0]]
Actual Result (CPU): [[20.0, 23.0], [44.0, 51.0]]
Note               : GPU tensor allocated on cuda:0, computed via CUDA kernels, and copied back to CPU.
```
