# MIRAS OCR – Phase P04: Data Governance, Annotation Tool & Splitting Guide

This guide explains **Phase P04 (`src/datasets/` & `src/annotation/`)** for beginners: how we register document sources legally, annotate line images in exact Unicode, prevent train/test leakage, and keep training-time augmentation isolated from evaluation sets.

---

## 1. Beginner Concepts

### 1.1. Why Publicly Viewable Scans Are Not Automatically Reusable
Seeing a digitized manuscript or book online does **not** grant permission to download, redistribute, or train machine-learning models on it. An academic paper licensed under `CC BY 4.0` may point to a dataset under `CC BY-NC-SA 4.0` or all-rights-reserved archive scans. Therefore:
- Every source must be listed in a CSV registry following `SOURCE_REGISTRY_TEMPLATE.csv`.
- Only `license_status = "approved"` sources with explicit `reviewer_id`, `review_date`, verified license terms, and a training-permitted use (`general_training` or `non_commercial_research_training`) can enter training manifests.
- `review_required` and `restricted` sources are **excluded from training by default**.

### 1.2. Why Random Line Shuffling Causes Data Leakage
If two lines from the **same page**, the **same book**, or (for HTR) the **same scribe/writer** appear in both `train` and `test`, the neural network can memorize paper texture, scanner contrast, or a specific writer's pen strokes instead of learning general reading ability. Your test CER/WER then looks artificially great until you test on an unseen book!
Phase P04 prevents leakage using:
1. **Cluster Splitting (Union-Find):** All lines on a page, all pages of a `document_id` / `work_group_id`, and all manuscripts by the same `writer_id` (for HTR) stay in **one** split.
2. **64-bit Perceptual `dHash`:** Computes an $8 \times 9$ grayscale difference hash for every page and keeps near-duplicate scans (Hamming distance $\le 6$) inside the same split cluster even if their file checksums differ slightly.

### 1.3. Why Training Augmentation Never Flips RTL Text or Touches Test Sets
- **Held-out `val` and `test` sets are never augmented** (`TrainingAugmentor` raises `AugmentationPolicyError` if given `split_name != "train"`).
- **Horizontal flipping is permanently blocked:** Mirroring an Arabic, Ottoman, or Latin line flips letter shapes (`ب` / `R`) and reverses reading order, breaking the ground-truth label.
- **No black impulse/speckle noise on Arabic/Ottoman lines:** Adding random black pixels can look identical to *nuqta* dots (`ب` vs `ت`, `ح` vs `خ`). Our `TrainingAugmentor` uses only label-preserving transforms (`small_rotation` with vertical padding, `contrast_brightness`, mild `gaussian_blur`, Gaussian grain `scan_noise`, and `subtle_perspective`).

---

## 2. Step-by-Step Workflow (Windows PowerShell in `c:\OCR`)

### Step 1: Validate Your Source Registry
```powershell
.\.venv\Scripts\python.exe scripts\validate_source_registry.py --self-test
.\.venv\Scripts\python.exe scripts\validate_source_registry.py --registry SOURCE_REGISTRY_TEMPLATE.csv
```
Expected result: `[PASS]` on self-test, followed by a table showing which `source_id` entries are allowed for local annotation and which are eligible for training.

### Step 2: Launch the Local Annotation Tool
Start the localhost server (`127.0.0.1:8765`) with a permitted synthetic demo page:
```powershell
.\.venv\Scripts\python.exe scripts\run_annotation_tool.py --workspace outputs\p04_demo_workspace --demo-sample --host 127.0.0.1 --port 8765
```
Open **`http://127.0.0.1:8765/`** in your browser:
1. Check the **Profile** badges (`language/script`, `LTR/RTL`, `OCR/HTR`) and **License Status** badge at the top.
2. Click **Seed P03 Boxes** (optional) to preview Phase P03's automatic line proposals, or use **Draw Box** mode to drag a box around a text line.
3. Switch to **Select / Adjust** to move or resize a box via its 8 corner/edge handles; inspect the live **Selected Line Crop Preview** on the right.
4. Type exact Unicode text in `text_raw` (Arabic/Ottoman boxes automatically switch to `dir="rtl"`; use the one-click chips for `[[ILLEGIBLE]]`, `[[UNCERTAIN:...]]`, Ottoman `پ چ ژ گ ڭ`, *harakat*, or Turkish `İ ı`).
5. Click **Save Line**. The tool writes `outputs\p04_demo_workspace\annotations\<page_id>.annotations.json` (`p04_page_annotations_v1`) and lossless line crop PNGs without modifying the original scan.
6. Switch **Role** to **Second Reviewer**, change **Actor ID** (e.g., `reviewer_01`), and click **Accept**, **Save Correction**, or **Reject** to record a reviewed entry in the **Audit Trail**.

Or run the automated headless HTTP self-test without opening a browser:
```powershell
.\.venv\Scripts\python.exe scripts\run_annotation_tool.py --self-test
```

### Step 3: Build Deterministic, Leakage-Safe Splits
Run the built-in self-test or build a split manifest from your saved `*.annotations.json` folder:
```powershell
.\.venv\Scripts\python.exe scripts\build_dataset_splits.py --self-test
```
For your own workspace (strict second-review default):
```powershell
.\.venv\Scripts\python.exe scripts\build_dataset_splits.py `
  --annotations-dir outputs\p04_demo_workspace\annotations `
  --registry SOURCE_REGISTRY_TEMPLATE.csv `
  --profile tr_latin_print `
  --output outputs\p04_splits\tr_latin_print_v0.1.0.json `
  --seed 42
```
For quick solo prototyping before second review (still **strictly excludes** `rejected` lines and unapproved/restricted sources): pass `--allow-unreviewed-annotations`.
