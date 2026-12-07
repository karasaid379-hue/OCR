# MIRAS OCR – Phase P05: Custom CRNN + BiLSTM + CTC Architecture Guide

This guide explains **Phase P05 (`src/model/`)** for beginners: how MIRAS OCR converts a variable-width line image into per-timestep character scores, handles **LTR** and **RTL** reading order without mirroring images, trains with **CTC loss** from **random initialization**, and decodes raw Unicode text.

> **Important Scope Note:** Phase P05 establishes and unit-tests the **model architecture**, **profile-separated vocabularies**, **CTC loss/decoder**, and **versioned checkpoints**. It is **not** a trained OCR/HTR model; full profile training and CER/WER benchmarking begin in Phase P06+.

---

## 1. End-to-End Architecture Diagram

```mermaid
flowchart TD
    A["Line Image (H_orig x W_orig x C)"] --> B["Height Normalizer (H -> 64 or 32, aspect ratio kept, NEVER mirrored)"]
    B --> C["Right-Padded Batch (B, C, H, W_max) + image_widths (B,)"]
    C --> D["5-Stage Custom 2D CNN Backbone (stride 4 in W, full collapse in H)"]
    D --> E["2D Feature Map (B, C_cnn, 1, T_max) where T_i = floor(W_i / 4)"]
    E --> F["Squeeze & Permute -> Physical Sequence (B, T_max, C_cnn)"]
    F --> G{"Profile Direction Handler"}
    G -- "LTR (tr_latin_print)" --> H["Keep columns [0 .. T_i - 1] left-to-right; zero pad [T_i .. T_max - 1]"]
    G -- "RTL (Arabic / Ottoman)" --> I["Reverse ONLY valid columns [T_i - 1 .. 0] per sample; zero pad tail"]
    H --> J["Packed 2-Layer BiLSTM (forward + backward -> 2 * hidden_size)"]
    I --> J
    J --> K["Linear Classifier Head -> Logits (B, T_max, 1 + |V|)"]
    K --> L["Training: float32 Log-Softmax -> Length-Checked CTCLoss"]
    K --> M["Inference: From-Scratch GreedyCTCDecoder -> DecodedLine.text_raw"]
```

---

## 2. Beginner Concepts Explained

### 2.1. CNN Feature Extraction (`src/model/backbone.py`)
Instead of cutting a line into single characters (which fails on connected Arabic/Ottoman cursive scripts and touching Latin letters), a **2D Convolutional Neural Network (CNN)** slides small $3 \times 3$ learned filters across the normalized line image:
- **Height Normalization (`src/model/preprocessing.py`):** Resizes every line image to a fixed height (`64` in `crnn_base_v1`, `32` in `crnn_tiny_smoke_v1`) while scaling width proportionally so character shapes are not squashed. RGB inputs are converted to 1-channel luminance using Phase P02's BT.601 `rgb_to_grayscale`.
- **Anisotropic Pooling:** Stages 1 and 2 pool by `(2, 2)` (halving height and width), while Stages 3 and 4 pool by `(2, 1)` (halving **only height**, preserving horizontal width!). Stage 5 applies a `(H/16, 1)` convolution with zero horizontal padding, collapsing height cleanly to `1` and yielding $T_i = \lfloor W_i / 4 \rfloor$ horizontal feature columns.

### 2.2. Sequence Modeling & BiLSTM (`src/model/sequence.py`)
Each vertical feature slice represents only a ~4-pixel-wide window—too narrow to tell `س` from `ش` or `m` from `rn` alone.
- A **Bidirectional LSTM (BiLSTM)** reads the sequence of feature vectors in **two directions**:
  1. Forward (`t = 0 -> T_i - 1`), carrying left/preceding context.
  2. Backward (`t = T_i - 1 -> 0`), carrying right/following context.
- Concatenating both hidden states (`2 * lstm_hidden_size`) lets every time step use context from both sides of the glyph.
- We use `pack_padded_sequence` so padded frames `[T_i .. T_max - 1]` are completely skipped by the backward LSTM and never contaminate shorter lines in a batch.

### 2.3. Logits & Probabilities
At each valid time step $t$, `CTCLinearHead` outputs a vector of **logits** $z_{t, c} \in (-\infty, +\infty)$ for every class $c \in \{0, 1, \dots, |\mathcal{V}|\}$. Applying **log-softmax** produces normalized log-probabilities summing to $1$ in probability space:
$$\log P(c \mid x, t) = z_{t, c} - \log \sum_{k=0}^{|\mathcal{V}|} e^{z_{t, k}}$$

### 2.4. CTC Blank (`<CTC_BLANK>`), Alignment, and Loss (`src/model/ctc.py`)
Because line labels do **not** tell the network which pixel column belongs to which character, **Connectionist Temporal Classification (CTC)** introduces a special **blank** class at index `0` (`<CTC_BLANK>`):
- **Alignment:** A frame-level path $\pi = (\pi_1, \dots, \pi_T)$ emits one class per time step $t$.
- **Collapsing Rule $\mathcal{B}(\pi)$:**
  1. Merge consecutive identical symbols (`[a, a, b] -> [a, b]`).
  2. Remove `<CTC_BLANK>` (`0`) (`[a, 0, a] -> [a, a]`).
- **Minimum Width Rule ($T_i \ge L_i + R_i$):** Because consecutive identical letters (e.g., `"mm"` in `"ممتاز"` or `"ll"` in `"Millet"`) require at least one `<CTC_BLANK>` between them, a target of length $L_i$ with $R_i$ adjacent duplicate pairs requires at least $T_{\min} = L_i + R_i$ CNN time steps. `validate_ctc_lengths` enforces this before `CTCLoss` runs.
- **CTC Loss:** Minimizes the negative log-probability of all valid paths $\pi$ that collapse to target $y$:
  $$\mathcal{L}_{\text{CTC}}(x, y) = -\ln \sum_{\pi \in \mathcal{B}^{-1}(y)} \prod_{t=1}^{T_i} P(\pi_t \mid x, t)$$
  *Transparency note:* Per `AGENTS.md`, P05 computes the forward-backward dynamic program using PyTorch's documented `torch.nn.CTCLoss` primitive in float32, while implementing length validation and greedy decoding from scratch.

### 2.5. Greedy CTC Decoding (`src/model/decoding.py`)
`GreedyCTCDecoder` takes $\hat{\pi}_t = \arg\max_c P(c \mid x, t)$ at each valid time step $t \in [0, T_i - 1]$, applies `collapse_ctc_sequence` (merge repeats **first**, drop `0` **second**), and maps remaining indices back to exact logical Unicode code points in `DecodedLine.text_raw`—kept strictly separate from any later normalization or spell-correction.

### 2.6. Batches, Epochs, Gradients & Training Options (`src/model/train_step.py`)
- **Batch:** Multiple variable-width lines right-padded to $W_{\max}$ and processed together (`collate_line_batch`).
- **Epoch:** One full pass over a training split (orchestrated in Phase P06+).
- **Gradients & Backpropagation:** Calling `loss.backward()` computes $\frac{\partial \mathcal{L}_{\text{CTC}}}{\partial \theta}$ for every CNN, BiLSTM, and Linear weight so the optimizer updates weights to reduce loss.
- **Optional Controls:** `StepExecutionConfig` disables gradient clipping (`grad_clip_max_norm=None`) and mixed precision (`use_amp=False`) by default until base float32 correctness is verified, then allows enabling both cleanly.

---

## 3. RTL Policy and Documented Mixed-Direction Limitations

### Why Images Are Never Mirrored
Arabic and Ottoman scripts are written right-to-left, but individual glyphs (`ب`, `ج`, `س`, `م`) are asymmetric. Flipping a scan horizontally creates unreadable mirror-writing that never occurs in real books or manuscripts. Instead:
1. Images remain upright in `normalize_line_image` and `CRNNBackboneCNN`.
2. `apply_reading_direction(..., "rtl")` reverses **only the valid CNN feature columns `[0 .. T_i - 1]`** per sample, placing the **physical right edge** at time step `t = 0` and keeping right-side batch padding untouched at `[T_i .. T_max - 1]`.
3. Ground-truth strings and decoded outputs remain in standard **logical Unicode reading order**.

### Known Architectural Limitations (Mixed Direction, Punctuation & Harakat)
1. **Embedded LTR Numbers and Latin Runs:** Multi-digit numbers (`2024`, `١٤٤٥`) or embedded Latin words inside an RTL line are visually written left-to-right (most-significant digit on the left) even though Unicode stores them logically before/within the RTL stream. Because RTL column reversal scans right-to-left, digits arrive at the BiLSTM in reverse visual order (`4, 2, 0, 2` before `2, 0, 2, 4`). Short numbers can be learned within the BiLSTM's bidirectional window once trained on real mixed data, whereas long embedded Latin clauses remain difficult for single-pass CTC without dedicated Bidi run segmentation.
2. **Paired & Mirrored Punctuation:** Characters like `(`, `)`, `«`, `»` appear visually mirrored depending on surrounding Bidi context; `CharacterSet` stores their canonical Unicode code points directly.
3. **Vertically Stacked Combining Marks (*Harakat*):** A base letter and its vowel/shadda share the same horizontal `x` column, so CTC emits them sequentially over adjacent time steps (`4x` width stride provides multiple frames per glyph). Comparing code-point vs. grapheme tokenization is deferred to Phase P07+ experiments.

---

## 4. Verification Commands (Windows PowerShell in `c:\OCR`)

```powershell
# 1. Verify Python 3.13, PyTorch, and CUDA environment
.\.venv\Scripts\python.exe scripts\check_environment.py

# 2. Run all Phase P05 unit and integration tests
.\.venv\Scripts\python.exe -m pytest tests\unit\test_p05_charset_and_profiles.py tests\unit\test_p05_ctc_and_decoder.py tests\unit\test_p05_crnn_shapes_and_rtl.py tests\unit\test_p05_gradients_determinism_and_checkpoint.py tests\integration\test_p05_architecture_smoke.py -v

# 3. Run the Phase P05 LTR/RTL CLI smoke test (random initialization only)
.\.venv\Scripts\python.exe scripts\smoke_crnn_model.py --self-test
```
