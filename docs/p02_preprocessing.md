# MIRAS OCR – Phase P02: Image Preprocessing Guide & Benchmarks

This document explains **Phase P02 (Image Preprocessing Algorithms)** in `src/image_processing/`, introduces every core mathematical concept for beginners, documents the pipeline ordering contract, and summarizes our synthetic benchmark observations.

> **Important Scope Notice:** Phase P02 measures image-level properties (PSNR, foreground IoU/Dice, dynamic range, dot survival, and projection-profile sharpness) on controlled synthetic fixtures. **No claim is made that any preprocessing filter improves OCR or HTR CER/WER** until recognition experiments in Phases P06+ measure it on held-out documents.

---

## 1. Beginner Guide: Core Concepts & Formulas

### 1.1. Why `uint8` Overflows / Underflows and How `float64` Prevents It
Digital images use 8-bit unsigned integers (`np.uint8`), which represent integers from `0` (black) to `255` (white). Arithmetic directly in `uint8` wraps around modulo `256`:
- `np.uint8(245) + np.uint8(20) = 9` (bright paper wraps into black!)
- `np.uint8(5) - np.uint8(12) = 249` (dark ink wraps into white!)

Every arithmetic operation in Phase P02 converts pixels to **`np.float64`**, computes the exact real-valued output, clamps to `[0.0, 255.0]` (`np.clip`), rounds half-up ($\lfloor v + 0.5 \rfloor$), and casts back to `np.uint8` (`round_clip_uint8`).

### 1.2. `RGB` / `RGBA` to Grayscale Luminance (`grayscale.py`)
Phase P01 guarantees explicit `RGB` / `RGBA` channel order (`0=R, 1=G, 2=B`, never OpenCV `BGR`). We convert to single-channel grayscale using ITU-R BT.601 luminance weights:
$$Y = 0.299\,R + 0.587\,G + 0.114\,B$$
Human eyes are most sensitive to green and least sensitive to blue; weighting green highest and red moderately keeps dark/red rubrication ink distinct from paper. For `RGBA`, transparent margins (`A = 0`) are alpha-composited over white paper `(255, 255, 255)` by default before computing $Y$ so transparent backgrounds never turn black.

### 1.3. Histogram, CDF, and Global Histogram Equalization (`histogram.py`)
- **Histogram:** Counts $h[k]$ of pixels at each intensity $k \in \{0, \dots, 255\}$, and probability mass function $p[k] = h[k] / N$ ($N = H \times W$).
- **Cumulative Distribution Function (CDF):** $\text{CDF}[k] = \sum_{j=0}^k h[j]$, normalized to $[0, 1]$ via $\text{CDF}[k] / N$.
- **Global Histogram Equalization:** Builds a monotonic 256-entry Lookup Table (LUT):
  $$T[k] = \text{round}\!\left(\frac{\text{CDF}[k] - \text{CDF}_{\min}}{N - \text{CDF}_{\min}} \times 255\right)$$
  (If the image is constant, $N = \text{CDF}_{\min}$, so an identity LUT $T[k]=k$ is returned without division by zero.)
- **Document Caution:** Because `85%–95%` of a book page is bright background paper, global equalization stretches small paper-grain fluctuations across most of `[0, 255]`, making clean backgrounds look blotchy. It is useful for severely faded scans, not clean scans.

### 1.4. Kernels, Border Padding, 2D Convolution, Median vs. Gaussian (`filters.py`)
- **Kernel & Padding:** An odd $k \times k$ neighborhood around $(y, x)$ extends beyond image borders on edge pixels. We pad borders explicitly using `reflect` (mirrors interior pixels), `replicate` (repeats edge pixels), or `constant` (`fill_value=255`).
- **Median Filter (Non-linear):** Sorts the $k^2$ values inside the window and picks the middle rank. Because isolated salt-and-pepper specks sit at the extremes (`0` or `255`), a `3x3` median eliminates impulse noise while keeping ink edges sharp. **Arabic/Ottoman warning:** A `5x5` window (`25` pixels) erases a `2x2` (`4` pixels) *nuqta* dot because `4 < 13`!
- **2D Gaussian Kernel & Convolution (Linear):** Builds normalized bell-curve weights $G(u, v) \propto \exp(-(u^2+v^2)/(2\sigma^2))$ and performs true 2D discrete convolution (with $180^\circ$ kernel flip) in `float64`:
  $$(I * K)(y, x) = \sum_{u=-r}^{r}\sum_{v=-r}^{r} I(y-u, x-v)\,K(u, v)$$
  Gaussian smoothing reduces additive sensor grain, at the cost of softening sharp stroke edges.

### 1.5. Global Thresholding & Otsu's Method (`thresholding.py`)
Global thresholding maps continuous `GRAY` (`[0, 255]`) to `BINARY` (`{0, 255}`) at cutoff $t$:
$$B(y, x) = \begin{cases} 0 \text{ (ink)} & \text{if } I(y, x) \le t \\ 255 \text{ (paper)} & \text{if } I(y, x) > t \end{cases}$$
**Otsu's Method** evaluates every $t \in \{0, \dots, 254\}$ and picks the threshold maximizing **between-class variance**:
$$\sigma_B^2(t) = \omega_0(t)\,\omega_1(t)\,\bigl(\mu_0(t) - \mu_1(t)\bigr)^2$$
with normalized separability $\eta = \sigma_B^2(t^*) / \sigma_T^2 \in [0, 1]$. When multiple thresholds tie at the flat valley between bimodal peaks, we take the midpoint `(t_first + t_last) // 2`.

### 1.6. Adaptive (Local) Thresholding & Integral Images (`thresholding.py`)
When lighting varies across a page (spine shadow), a single global threshold fails. Adaptive thresholding computes a local neighborhood average $M(y, x)$ (`mean` or `gaussian`) over an odd $W \times W$ window and classifies pixel $(y, x)$ as ink if:
$$I(y, x) \le M(y, x) - C$$
For `AdaptiveMethod.MEAN`, a 2D **Integral Image** (Summed-Area Table) computes any $W \times W$ window sum in $O(1)$ per pixel (4 lookups) regardless of $W$.

### 1.7. Morphological Erosion, Dilation, Opening & Closing (`morphology.py`)
Document images use `DARK_INK_ON_LIGHT` polarity (ink=`0`, paper=`255`), which is inverted relative to textbook set notation (foreground=`1`):
- **`dilate` (expand foreground ink):** Thickens ink and bridges 1-px cracks (neighborhood `min` for dark ink).
- **`erode` (shrink foreground ink):** Thins ink and deletes small specks (neighborhood `max` for dark ink).
- **`opening` (`dilate(erode(I))`):** Removes tiny isolated specks without permanently thinning strokes—**caution:** erases Arabic/Ottoman dots smaller than the structuring element.
- **`closing` (`erode(dilate(I))`):** Bridges tiny stroke gaps without permanently thickening strokes—**caution:** can close small letter loops (`و`, `م`, `e`).

### 1.8. Skew Estimation & Correction (`deskew.py`)
- **Horizontal Projection Profile:** Counts ink pixels per row. Horizontal text lines produce sharp row peaks and empty inter-line valleys (**high variance**); tilted lines smear ink across rows (**low variance**).
- **Search & Correction:** Searches `[-15°, +15°]` in `0.5°` steps, picks the angle maximizing projection variance, and applies **inverse-mapped rotation** (`bilinear` for `GRAY`/`COLOR`; `nearest` strictly enforced for `BINARY` to keep `{0, 255}`).
- **RTL Integrity:** Deskew applies only small planar rotation—never horizontal mirroring—so Arabic and Ottoman right-to-left glyphs remain unmirrored.

---

## 2. Pipeline Domain Rules & Deferred Algorithm 10

Every pipeline step validates `ImageMode` transitions before execution (`InvalidPipelineOrderError` on invalid order):

| Operation | Accepted Input Modes | Output Mode |
|---|---|---|
| `rgb_to_grayscale` | `COLOR`, `GRAY` | `GRAY` |
| `equalize_histogram`, `median_filter`, `gaussian_blur` | `GRAY` | `GRAY` |
| `global_threshold`, `otsu_threshold`, `adaptive_threshold` | `GRAY` | `BINARY` |
| `erode`, `dilate`, `opening`, `closing` | `BINARY`, `GRAY` | Same as input |
| `deskew` | `COLOR`, `GRAY`, `BINARY` | Same as input (`NEAREST` on `BINARY`) |

- **Algorithm 10 (Background/Shading Correction) Intentionally Deferred:** Per P02 policy (*"only if a measurable need is demonstrated; do not add speculative filters"*), no grayscale background-division filter is added in P02 because no real degraded scans exist in `data/raw/` yet and uneven illumination during binarization is already handled by `adaptive_threshold`. If historical scans in Phases P08/P10/P11 demonstrate measurable need for continuous-tone shading flattening before CRNN feature extraction, it will be added with comparative ablation benchmarks then.
- **Immutability:** Derived PNG images and sidecar `.json` records (storing `source_sha256`, `output_sha256`, mode, polarity, and step parameters) are written only to separate derived directories (`data/processed/`, `outputs/`); writing inside `data/raw/` or overwriting source files raises `OutputOverwriteError`.

---

## 3. Quick Verification Commands (Windows PowerShell in `c:\OCR`)

```powershell
# 1. Run Phase P02 unit, reference-comparison, edge-case, and immutability tests
.\.venv\Scripts\python.exe -m pytest -v tests\unit\test_p02_preprocessing.py

# 2. Generate synthetic visual comparison panels and objective benchmark summary
.\.venv\Scripts\python.exe scripts\preprocess_visualize.py --synthetic-suite --output-dir outputs\p02_visuals

# 3. Run P01 -> P02 derived-output and SHA-256 immutability smoke test
.\.venv\Scripts\python.exe scripts\preprocess_visualize.py --self-test

# 4. Run full repository test suite (P00 + P01 + P02)
.\.venv\Scripts\python.exe -m pytest -v
```
