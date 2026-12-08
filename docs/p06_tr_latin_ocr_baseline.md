# MIRAS OCR – Phase P06: Modern Turkish Latin Printed OCR Baseline (`tr_latin_print`)

This guide explains **Phase P06** for beginners: how MIRAS OCR trains a **from-scratch** CRNN + BiLSTM + CTC recognizer on `tr_latin_print`, separates `train`/`val`/`test` partitions without leakage, computes **CER** and **WER** from scratch, analyzes Turkish-specific errors (`I/İ/ı/i`, `ç/ğ/ö/ş/ü`, `â/î/û`), and documents our first end-to-end synthetic GPU experiment.

> **Honest Scope & Dataset Limitation:** Because no real scanned Turkish books exist in the workspace yet, the Phase P06 baseline experiment was executed on a **clearly labeled small synthetic multi-document corpus** (`12` documents, `24` pages, `192` lines rendered with Windows TrueType fonts). This validates the entire training, checkpointing, inference, and evaluation pipeline end-to-end on GPU, **not** production accuracy on real historical or modern scans (Master Plan targets `300+` real lines for a prototype and `2,000+` real lines for development).

---

## 1. Beginner Concepts Explained

### 1.1. Training, Validation, and Held-Out Test Sets
Every supervised OCR dataset is partitioned at the **document level** (never shuffling lines from the same page across splits):
1. **`train` split (`8` docs, `16` pages, `128` lines):** Used to compute gradients and update CNN/BiLSTM/Linear weights. Only `train` receives conservative label-preserving augmentations (`ltr_printed_conservative_v1`).
2. **`val` (validation) split (`2` docs, `4` pages, `32` lines):** Evaluated after every epoch in `model.eval()` mode with **no** augmentation and **no** gradient updates. We use `val_cer` (tie-broken by `val_loss`) to drive learning-rate scheduling, early stopping, and `best_checkpoint.pt` selection.
3. **`test` (held-out) split (`2` docs, `4` pages, `32` lines):** Completely untouched during training, hyperparameter tuning, and checkpoint selection. `CRNNLineTrainer` does not even accept a `test` dataset parameter. We evaluate `test` **once** after training finishes to measure honest generalization to unseen documents.

### 1.2. Overfitting, Underfitting, and Reading Loss / CER Curves
- **Underfitting:** Both `train_loss` and `val_loss` (and `train_cer` / `val_cer`) stay high—the model has not learned enough visual patterns yet.
- **Overfitting:** `train_loss` and `train_cer` keep dropping toward `0`, while `val_loss` climbs and `val_cer` worsens—meaning the model is memorizing training line crops instead of generalizing across fonts and words.
- **Why CTC loss drops before greedy CER moves:** `CTCLoss` optimizes the sum of probabilities over *all* valid frame alignments smoothly, while `GreedyCTCDecoder` takes hard `argmax` symbols per column. During early epochs, `<CTC_BLANK>` dominates `argmax` (`CER ≈ 0.96`), until character log-probabilities surpass `<CTC_BLANK>` and `CER` drops steeply (in our run, from `0.9590` at Epoch 1 to `0.5841` at Epoch 34 and `0.3421` at Epoch 82).

### 1.3. Levenshtein Edit Distance, CER, WER, and Exact Line Match
Given reference sequence $r = (r_1, \dots, r_N)$ and predicted sequence $h = (h_1, \dots, h_M)$, our from-scratch **Wagner–Fischer** dynamic program ([src/evaluation/metrics.py](../src/evaluation/metrics.py)) finds the minimum number of single-token edits:
- **Substitutions ($S$):** Wrong token emitted instead of the reference token (`İ` $\rightarrow$ `I`).
- **Deletions ($D$):** Reference token missed (`kitap` $\rightarrow$ `ktap`).
- **Insertions ($I$):** Extra spurious token predicted (`satır` $\rightarrow$ `saatır`).

$$\text{CER} = \frac{S_c + D_c + I_c}{N_c}, \qquad \text{WER} = \frac{S_w + D_w + I_w}{N_w}$$

- **Micro-averaging vs. Macro-averaging:** Corpus `micro_cer` divides total edits across all lines by total reference characters $\sum (S_c + D_c + I_c) / \sum N_c$; `macro_cer` averages per-line CER equally regardless of line length. Both CER and WER can exceed `1.0` (`100%`) if a model emits many extra insertions.
- **Exact Line Match Rate:** Fraction of lines with zero errors (`pred_text_raw == ref_text_raw`).

**Worked Turkish Example:**
- Reference: `"İlim ve Işık"` ($N_c = 12$ chars, $N_w = 3$ words)
- Prediction: `"Ilim ve Iştk"` ($S_c = 2$: `İ`$\rightarrow$`I`, `ı`$\rightarrow$`t`; $S_w = 2$: `İlim`$\rightarrow$`Ilim`, `Işık`$\rightarrow$`Iştk`)
- Raw `CER = 2 / 12 = 0.1667 (16.67%)`, Raw `WER = 2 / 3 = 0.6667 (66.67%)`, Exact Match = `0`.

### 1.4. Turkish Dotted/Dotless `I` and Raw vs. Normalized Evaluation
In Turkish, `I` (`U+0049`) $\leftrightarrow$ `ı` (`U+0131`) and `İ` (`U+0130`) $\leftrightarrow$ `i` (`U+0069`) are distinct letters. Standard Python `.lower()` turns `'İ'` into `'i\u0307'` (introducing `U+0307 COMBINING DOT ABOVE`), which is invalid in `tr_latin_v1`—our manifest validator actually caught this exact bug during corpus generation before we switched to `turkish_lower`!
- **Primary Raw Metric:** Compares exact UTF-8 `text_raw` preserving case, diacritics, circumflexes (`â, î, û`), and `I/İ/ı/i`.
- **Normalized Metric (`tr_latin_norm_v1`):** Applies Unicode `NFC` + collapses ASCII spaces/tabs while **keeping** Turkish case, diacritics, and punctuation intact. Reported separately from raw metrics.

---

## 2. Phase P06 Architecture & Data Flow

1. **Dataset Validation (`src/datasets/validation.py`):** Validates `p04_dataset_split_manifest_v1` schema, verifies `tr_latin_print` metadata, re-checks `0` cross-split leakage, verifies image SHA-256 hashes, enforces 100% `tr_latin_v1` charset coverage (`107` chars + `<CTC_BLANK>`), rejects unresolved `[[...]]` special tokens, refuses silent width clamping above `max_image_width=2048`, and verifies CTC feasibility ($T_i \ge L_i + R_i$).
2. **Data Loader (`src/datasets/line_dataset.py`):** `ManifestLineDataset` loads line crops, applies `TrainingAugmentor` (`ltr_printed_conservative_v1`) **only** when `split_name == "train"`, optionally applies a Phase P02 preprocessing recipe, and collates variable-width batches with `+1.0` background right-padding.
3. **Training Loop (`src/training/trainer.py`):** Initializes `CRNNRecognizer` (`crnn_base_v1`, `8,760,364` parameters, `pretrained_ocr_weights_used=False`, `init_seed=42`), trains on `train`, tracks per-epoch `train`/`val` loss, CER, WER, and exact match, saves `best_checkpoint.pt` strictly on `val_cer`, logs `run_metadata.json` + `epoch_metrics.{csv,jsonl}`, and raises `TrainingOutOfMemoryError` with actionable remediation on OOM without altering images.
4. **Inference & Evaluation (`src/recognition/inference.py`, `src/evaluation/`):** Reloads `best_checkpoint.pt` (`weights_only=True`), runs single-line or full-page (P01 $\rightarrow$ P02 $\rightarrow$ P03 $\rightarrow$ P06) recognition, and computes overall, per-document, per-source, and grouped error analysis reports.

---

## 3. Baseline Synthetic Experiment Results (`outputs/p06_tr_latin_experiment/`)

- **Hardware / Software:** Windows 11, Python `3.13.16`, PyTorch `2.14.1+cu130`, `NVIDIA GeForce RTX 4060 Laptop GPU` (`8187.5 MiB` VRAM, peak training allocation `~2551 MiB`).
- **Dataset (`tr_synth_exp_v0.1.0`):** `12` synthetic docs (`24` pages, `192` lines, `7,547` chars, `1,230` words) split at document level into `train=128`, `val=32`, `test=32` (`1` unreviewed candidate page excluded automatically by governance).
- **Training Trajectory (`tr_latin_print_baseline_v1`, 85 epochs):**
  - Epoch `1`: `train_loss=6.9693`, `train_cer=0.9591`, `val_loss=10.3207`, `val_cer=0.9590`, `val_wer=1.0000`
  - Epoch `82` (**best `val_cer` checkpoint**): `train_loss=0.5143`, `train_cer=0.1921`, `val_loss=1.4674`, `val_cer=0.3421`, `val_wer=0.6667`, `val_exact=3.13%`
- **Held-Out Test Set (`split="test"`, 32 lines, 1,241 chars, 192 words across `doc_tr_synth_004` & `doc_tr_synth_010`):**
  - **Raw & Normalized (`no_preprocessing`):** `micro_cer=0.3465 (34.65%)`, `macro_cer=0.3440`, `micro_wer=0.6302 (63.02%)`, `exact_line_match=0/32 (0.00%)`.
  - **Per-Document:** `doc_tr_synth_004` (`printed_serif_georgia`): `CER=0.3611`, `WER=0.6354`; `doc_tr_synth_010` (`printed_serif_times`): `CER=0.3323`, `WER=0.6250`.
  - **Preprocessing Recipe Comparison on `test`:** `no_preprocessing` (`CER=0.3465`) outperformed `configs/preprocessing/lines/tr_latin_line_otsu.json` (`CER=0.3570`) and `configs/preprocessing/lines/tr_latin_line_clean.json` (`CER=0.3642`), showing that `3x3` median filtering slightly blurs crisp small printed characters and dots.
  - **Full-Page P03+P06 Segmentation Comparison (`page_tr_synth_004_p01`):** P03 detected `8/8` lines (`delta=0`), with oracle crop `CER=0.3619` vs. end-to-end segmented page `CER=0.4381` (tighter P03 horizontal bounds explain the margin difference).
  - **Sample Held-Out Test Predictions:**
    - *Correctly recognized Turkish words:* `İstanbul’da`, `Şanlıurfa’da`, `Üsküdar’da`, `Gümüşhane’de`, `Iğdır’da`, `Küçük`, `Ölçülü`, `«Araştırma»`, `«Güneş»`, `Kâmil`, `öğrenilir.`, `gözlenir.`
    - *Lowest-CER line (`0.1667`):* REF `Küçük belge (483).` $\rightarrow$ PRED `Küçük bele (38).`
    - *Turkish `i` / `ı` confusion & deletion example (`CER=0.4462`):* REF `Gümüşhane’de Yağmur ve ilim; küçük bir bölüm ile aktarılır (398).` $\rightarrow$ PRED `Gümüşhane’de İğkmr v ık; me bir yatp ile özlnr (634).`
  - **Root-Cause Takeaways:** With only `128` training lines (`192` total), `train_cer=0.1921` vs. `test_cer=0.3465` reflects **small-dataset generalization limits** (especially on unseen multi-digit numbers and rare unseen word pairs) and **greedy CTC decoding without a language model**, alongside minor `i ↔ ı` dot confusions (`3` occurrences on `test`).

---

## 4. Reproducible Commands (Windows PowerShell in `c:\OCR`)

```powershell
# 1. Generate the labeled synthetic 12-doc Turkish dataset & P04 split manifest
.\.venv\Scripts\python.exe scripts\prepare_tr_synthetic_experiment.py --output-dir outputs\p06_tr_latin_experiment --seed 42

# 2. Validate manifest, charset coverage, and CTC feasibility
.\.venv\Scripts\python.exe scripts\validate_dataset_manifest.py --manifest outputs\p06_tr_latin_experiment\manifests\tr_latin_print_synth_v0.1.0.json --data-root outputs\p06_tr_latin_experiment --output-dir outputs\p06_tr_latin_experiment\reports

# 3. Train CRNN from random initialization on CUDA GPU (uses train + val only)
.\.venv\Scripts\python.exe scripts\train_line_ocr.py --config configs\training\tr_latin_print_baseline_v1.json --manifest outputs\p06_tr_latin_experiment\manifests\tr_latin_print_synth_v0.1.0.json --data-root outputs\p06_tr_latin_experiment --output-dir outputs\p06_tr_latin_experiment\runs\tr_latin_baseline_v1 --device cuda

# 4. Run line inference and full-page (P03 + P06) inference
.\.venv\Scripts\python.exe scripts\predict_line_ocr.py --checkpoint outputs\p06_tr_latin_experiment\runs\tr_latin_baseline_v1\best_checkpoint.pt --image outputs\p06_tr_latin_experiment\crops\page_tr_synth_004_p01_line_0001.png --device cuda --output-json outputs\p06_tr_latin_experiment\reports\sample_line_prediction.json
.\.venv\Scripts\python.exe scripts\predict_line_ocr.py --checkpoint outputs\p06_tr_latin_experiment\runs\tr_latin_baseline_v1\best_checkpoint.pt --page-image outputs\p06_tr_latin_experiment\pages\doc_tr_synth_004_p01.png --device cuda --output-json outputs\p06_tr_latin_experiment\reports\sample_page_prediction.json

# 5. Evaluate CER/WER, recipe ablation, and error analysis on held-out test split
.\.venv\Scripts\python.exe scripts\evaluate_line_ocr.py --checkpoint outputs\p06_tr_latin_experiment\runs\tr_latin_baseline_v1\best_checkpoint.pt --manifest outputs\p06_tr_latin_experiment\manifests\tr_latin_print_synth_v0.1.0.json --data-root outputs\p06_tr_latin_experiment --document-metadata outputs\p06_tr_latin_experiment\document_metadata.json --split test --compare-recipes no_preprocessing tr_latin_line_clean tr_latin_line_otsu --device cuda --output-dir outputs\p06_tr_latin_experiment\reports
```
