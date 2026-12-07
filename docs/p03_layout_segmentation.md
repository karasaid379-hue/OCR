# MIRAS OCR – Phase P03: Document Layout & Line Segmentation Guide

This document explains **Phase P03 (`src/layout_analysis/`)** for beginners: how a scanned document page is decomposed into regions, columns, paragraphs, reading-order streams, and horizontal **line-level crops** without character recognition, without character slicing, and without flipping RTL Arabic or Ottoman pages.

> **Important Scope Notice:** Phase P03 locates structural regions and extracts line crops with traceable coordinates and reading order. **No character recognition (OCR/HTR) happens in P03.** Metrics reported here measure layout and line geometry on controlled synthetic benchmarks only.

---

## 1. Beginner Guide: Core Concepts

### 1.1. Why Line-Level Segmentation Is Essential for Connected Scripts
In **Latin printed text** (`tr_latin_print`), letters usually stand apart with white gaps between them. In **Arabic and Ottoman Turkish** (both printed Naskh and handwritten Rik'a/Ruq'ah):
- Letters inside a word/sub-word (*rasm*) are **physically joined** by horizontal ligatures (`مـيـراس`).
- Neighbouring letters frequently **kern or stack vertically** (`لم`, `في`), so no vertical cut can separate characters cleanly.
- Dots (*nuqta*, 1/2/3 dots distinguishing `ب`, `ت`, `ث`) and vowel marks (*harakat*) float above and below the baseline.

Chopping connected script into isolated character boxes causes irreversible recognition errors before a model ever sees the image. Instead, Phase P03 extracts **whole horizontal text lines** so Phase P05's **CRNN + BiLSTM + CTC** network can align character sequences directly across the line width.

**RTL Orientation Rule:** Arabic and Ottoman pages and line crops are **never horizontally mirrored or flipped**. On screen, pixel `x` always increases left-to-right; right-to-left reading order is represented explicitly in metadata (`reading_direction="rtl"`, column ordering, and `order_index`).

---

### 1.2. Connected Components (4- vs. 8-Connectivity) & Shape Statistics
In a binary foreground mask $F(y, x) \in \{\text{False}, \text{True}\}$ (`True` = ink), a **connected component** is a maximal island of touching ink pixels:
- **4-connectivity:** Pixels touch only horizontally or vertically (Up, Down, Left, Right).
- **8-connectivity (default):** Pixels also connect across diagonal corners, keeping thin slanted strokes unified.

Our from-scratch implementation (`src/layout_analysis/connected_components.py`) extracts horizontal runs per row in NumPy and merges touching runs across consecutive rows using **Union-Find (Disjoint Set Union)** with path compression and union-by-rank. For each labeled component $C_k$ with pixels $\{(x_i, y_i)\}_{i=1}^{A_k}$, we compute:
- **Area:** $A_k = |C_k|$ (total foreground pixels).
- **Half-Open Bounding Box:** $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$ where $x_{\max} = \max x_i + 1$ and $y_{\max} = \max y_i + 1$, so `width = x_max - x_min`, `height = y_max - y_min`, and NumPy slicing `img[y_min:y_max, x_min:x_max]` has zero off-by-one bugs.
- **Centroid:** $\bar{x}_k = \frac{1}{A_k}\sum x_i$, $\bar{y}_k = \frac{1}{A_k}\sum y_i$.
- **Aspect Ratio & Fill Ratio:** $\text{aspect} = W_k / H_k$ and $\text{fill} = A_k / (W_k \cdot H_k)$.

#### Why Small Dots Must Never Be Deleted Simply by Area
A `2x2` *nuqta* dot or Turkish `i` tittle has `area = 4`—the same pixel count as a `2x2` scanner dust speck. Deleting every component with `area < 10` would destroy critical linguistic distinctions (`ح` vs `خ`, `ı` vs `i`). Therefore, P03 tests **spatial proximity to main `TEXT_BODY` glyphs**:
- Small marks within the configurable `(dx_gap, dy_gap)` envelope of any `TEXT_BODY` component are protected as **`DIACRITIC_OR_DOT`**.
- Only isolated tiny specks far outside text lines (`area <= max_noise_speck_area_px`) become **`NOISE_SPECK`**.

---

### 1.3. Horizontal and Vertical Projection Profiles
A **1D projection profile** (`src/layout_analysis/projections.py`) counts ink pixels along each row or column:
$$P_H[y] = \sum_{x=0}^{W-1} F(y, x), \qquad P_V[x] = \sum_{y=0}^{H-1} F(y, x)$$
- **Vertical Projection $P_V[x]$:** Reveals vertical whitespace gutters between **columns** and separates outer **marginalia** from the main text column.
- **Horizontal Projection $P_H[y]$:** Within a region, text lines appear as peaks separated by valleys. Computing $P_H[y]$ first on **`TEXT_BODY` components only** keeps inter-line valleys crisp even when tall diacritics hover near neighboring lines; afterwards, every `DIACRITIC_OR_DOT` component is explicitly attached to its owning parent line and included in `core_ink_bbox` before padding (`pad_top_px`, `pad_bottom_px`, `pad_left_px`, `pad_right_px`).

---

### 1.4. Coordinate Frames & Reversible Deskew Transforms
If a page scan is tilted by skew angle $\theta$, P03 can optionally deskew a working copy (`working_deskewed`) via Phase P02 `rotate_image` by $\phi = -\theta$ around $(c_x, c_y) = (\frac{W-1}{2}, \frac{H-1}{2})$. Every region and line stores:
1. **`working_bbox`** (in `working_deskewed` or `original_page` when unrotated) — used to slice clean horizontal `LineSegment.crop_image` strips.
2. **`original_polygon`** and **`original_bbox`** (strictly in **`original_page`**) — computed via exact inverse rotation (`src/layout_analysis/transforms.py`):
   $$\begin{bmatrix} x_o - c_x \\ y_o - c_y \end{bmatrix} = \begin{bmatrix} \cos\phi & -\sin\phi \\ \sin\phi & \cos\phi \end{bmatrix} \begin{bmatrix} x_w - c_x \\ y_w - c_y \end{bmatrix}$$

---

### 1.5. Explicit Reading Order (`LTR` vs. `RTL` & Out-of-Flow Streams)
Reading order (`src/layout_analysis/reading_order.py`) is represented explicitly as a `ReadingOrderGraph` rather than sorting boxes blindly by `x`:
- **Primary Flow (`stream="primary"`):** Top-to-bottom across horizontal tiers; within a multi-column tier, **`LTR` reads Left $\rightarrow$ Right** whereas **`RTL` reads Right $\rightarrow$ Left**; within each column/block, lines read top-to-bottom.
- **Footnotes (`stream="footnote"`):** Ordered after primary prose and linked via `"footnote_supplement"` edges.
- **Marginalia (`stream="marginalia"`):** Kept out of primary prose flow, linked to the nearest candidate primary line via `anchor_line_id` and `"marginal_anchor_candidate"`, and flagged with `requires_manual_review = True`.
- **Non-Text (`stream="non_text"`):** `TABLE`, `IMAGE`, `SEPARATOR`, and `PAGE_NUMBER` regions are preserved (`order_index = null` for non-reading elements) and never silently dropped.

---

## 2. Data Contracts & Schemas

- **`configs/schemas/page_layout_record.schema.json` (`p03_page_layout_v1`):** Records page provenance, `binarization_provenance` (whether input was `provided_binary`, `internal_otsu`, `internal_adaptive`, or `internal_global`, plus `crop_source_policy`), `coordinate_transform`, `component_summary`, `regions`, `lines`, `reading_order_graph`, `requires_manual_review`, and `warnings`.
- **`configs/schemas/line_crops_manifest.schema.json` (`p03_line_crops_manifest_v1`):** Compact index of exported line crop PNGs, SHA-256 digests, coordinates, direction, and warnings ready for Phase P04 annotation and Phase P05 training.

---

## 3. Evaluation Metrics & Their Limitations

`src/layout_analysis/evaluation.py` implements:
- **Box & Polygon IoU:** $\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|}$, using vectorized scanline polygon rasterization so tilted `original_polygon` predictions are scored accurately on skewed pages.
- **Line Detection Precision, Recall & F1:** 1-to-1 greedy highest-IoU matching at `iou_threshold = 0.50`.
- **Ink Coverage Recall & Diacritic Coverage Recall:** Exact fraction of ground-truth text ink pixels and labeled `dot_mask` islands contained inside predicted line polygons.
- **Reading-Order Pairwise Concordance & Exact Match:** Fraction of matched primary/footnote line pairs ordered identically to ground truth.

### Key Metric Limitations (Why IoU Alone Is Not Enough)
1. **High IoU Can Still Lose Diacritics:** A line box with `IoU = 0.92` that shaves `3 px` off the top can achieve high geometric overlap while amputating an entire row of *fatha* or *nuqta* marks—completely changing word meaning. That is why we always report `diacritic_coverage_recall` alongside IoU.
2. **Padding Sensitivity:** Adding safe `4–8 px` crop padding protects ascenders/dots and improves downstream CRNN recognition, yet artificially *lowers* IoU (`~0.68–0.77`) against tight ink-only ground-truth boxes.
3. **Axis-Aligned Bounding Box (AABB) Inflation on Skewed Pages:** On a tilted page, an axis-aligned `original_bbox` expands diagonally into neighboring lines; therefore, skewed evaluation must use rotated `original_polygon` IoU, not AABB `original_bbox`.
4. **Merge / Split Asymmetry:** Splitting 1 line in half or merging 2 touching lines severely penalizes 1-to-1 F1 even when total ink recall is `100%`; ultimately, segmentation quality must be validated end-to-end by **CER/WER in Phases P06+**.

---

## 4. Quick Verification Commands (Windows PowerShell in `c:\OCR`)

```powershell
# 1. Run Phase P03 unit and P01->P02->P03 integration tests
.\.venv\Scripts\python.exe -m pytest -v tests\unit\test_p03_layout_analysis.py tests\integration\test_p03_ingestion_to_lines.py

# 2. Run Phase P03 end-to-end PNG & multi-page PDF self-test (verifies SHA-256 immutability & schemas)
.\.venv\Scripts\python.exe scripts\segment_layout.py --self-test

# 3. Generate overlays, diagnostic panels, line crops, and synthetic benchmark summary
.\.venv\Scripts\python.exe scripts\segment_layout.py --synthetic-suite --output-dir outputs\p03_layout

# 4. Run full repository test suite (P00 + P01 + P02 + P03)
.\.venv\Scripts\python.exe -m pytest -v
```
