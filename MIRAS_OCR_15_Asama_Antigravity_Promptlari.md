# MİRAS OCR – 15 Aşamalı Antigravity Prompt Paketi

**Amaç:** MİRAS OCR projesini sıfırdan, öğrenerek ve aşama aşama geliştirmek için Antigravity'ye verilecek kapsamlı görev promptları.

**Kullanım:** Önce `AGENTS.md` ve `MIRAS_OCR_MASTER_PLAN.md` dosyalarını proje köküne koyun. Aşağıdaki ortak talimatı Antigravity'ye bir kez verin. Ardından P00'dan başlayarak yalnızca bir aşamanın promptunu gönderin. Her aşamada önce analiz ve uygulama planı alın. Planı inceleyip onayladıktan sonra o aşamayı uygulatın. Bir aşama testleri geçmeden sonraki aşamaya geçmeyin.

> Bu promptlar, Antigravity'nin kodu hatasız üreteceğini garanti etmez. Amaç; kapsamı sınırlamak, varsayımları görünür kılmak, test zorunluluğu getirmek ve hataları erken yakalamaktır. Her aşamanın çıktısı kullanıcı tarafından incelenmelidir.

---

# 0. Antigravity'ye bir kez verilecek ortak proje talimatı

Aşağıdaki metni ilk olarak gönderin. Antigravity, proje kökündeki `AGENTS.md` dosyasını da workspace kuralı olarak kullanmalıdır.

```text
You are the principal software architect, computer-vision engineer, machine-learning engineer, Python mentor, and test engineer for the MIRAS OCR project.

PROJECT PURPOSE
MIRAS OCR is an educational, research-oriented, multilingual OCR/HTR system. The goal is to implement and understand our own image-processing pipeline, document segmentation, annotation workflow, recognition models, training pipeline, evaluation methods, and application. The developer is a beginner in OCR and deep learning, so explain technical decisions clearly and never hide important implementation details.

SUPPORTED PROFILES
1. Modern Turkish printed text using the Latin script.
2. Ottoman Turkish printed text using an Arabic-derived script.
3. Ottoman Turkish handwritten text (HTR), beginning with one clearly defined handwriting style.
4. Modern Arabic printed text.
5. Historical Arabic printed text.
6. Historical Arabic handwritten text (HTR), with handwriting styles separated in metadata and experiments.
7. A future specialist Quran/Mushaf profile. This is not part of the initial MVP and must not be represented as reliably solved until it has specialist data, transcription policy, and evaluation.

ARCHITECTURAL PRINCIPLES
- Printed-text recognition is OCR. Handwritten-text recognition is HTR. Do not describe them as interchangeable.
- Keep language, script, document type, print/handwriting style, reading direction, character inventory, normalization policy, and transcription policy as separate metadata.
- Do not merge Latin, Ottoman, modern Arabic, historical Arabic, and Quranic character inventories into one unstructured alphabet.
- Arabic-derived text is right-to-left. Preserve source image orientation. Do not flip the page image merely to make the text left-to-right. Store Unicode text in logical reading order. Define and test the model's RTL sequence-order policy explicitly.
- Preserve the raw transcription. Search-normalized text and any corrected text must be separate fields. Never silently rewrite historical spelling or diacritics.
- Do not invent unreadable characters. Use explicit uncertainty/illegibility markers defined by the annotation policy.
- Do not assume Ottoman Rik'a and Arabic Ruq'ah are identical styles. Record and verify the style with a knowledgeable reviewer.
- The Quran/Mushaf profile is a separate specialist future workstream; do not claim Uthmani orthography or Quranic marks are correctly recognized without dedicated validation.

FROM-SCRATCH REQUIREMENT
- Do not use ready-made OCR/HTR engines or pretrained OCR checkpoints, including Tesseract, EasyOCR, PaddleOCR, pretrained TrOCR, Google Vision, Azure OCR, AWS Textract, or pretrained OCR/HTR weights from other packages.
- Build our own recognition network, initially evaluating a CRNN-style architecture: CNN feature extractor + BiLSTM sequence model + CTC objective/decoder.
- Randomly initialize model weights. Record the exact model configuration and random seed.
- PyTorch may be used as the tensor/autograd/training framework. Using PyTorch does not mean using a pretrained OCR model.
- Use OpenCV/Pillow/PyMuPDF for file I/O, rasterization, display, and carefully justified utility operations. Core educational algorithms (such as grayscale conversion, histogram calculations, thresholding, morphology, projection profiles, or other methods assigned to be implemented from scratch) must be implemented by us with NumPy/Python and independently tested. Do not call a library implementation while claiming that we implemented the algorithm ourselves.
- CTC can initially use PyTorch's documented primitive unless the course instructor explicitly requires implementing the loss mathematics manually. State this decision transparently.

ENGINEERING RULES
- Inspect the existing repository before creating or changing files. Do not assume that a file, dependency, folder, command, or prior phase result exists.
- Read `AGENTS.md`, `MIRAS_OCR_MASTER_PLAN.md`, `README.md`, `project_profiles.yaml`, and relevant schemas before planning a task.
- Follow the existing architecture and naming conventions. Do not replace the stack or restructure the whole project without a written reason and approval.
- Work only on the requested phase. Do not start later phases early. Do not add unrelated features.
- Never delete user data, source scans, annotations, trained checkpoints, environment files, or uncommitted work. Do not run destructive cleanup commands.
- Do not overwrite an existing file without inspecting it and explaining why the change is needed.
- Do not install, upgrade, or remove packages until the environment has been inspected and the proposed dependency/version plan has been approved.
- Do not invent hardware capabilities, CUDA compatibility, dataset availability, licenses, benchmark results, or model accuracy. Verify and cite official documentation or mark an item as unverified.
- Avoid unnecessary dependencies. Add each dependency only when there is a clear need; explain alternatives and version constraints.
- Keep secrets, access tokens, personal data, and credentials out of source code and Git.
- Use type hints, docstrings for public functions, meaningful names, clear error messages, structured logging, and deterministic tests where practical.
- Separate production code, experiments, scripts, tests, sample data, and generated outputs.
- Do not commit large datasets, scans, model weights, cache folders, virtual environments, or private documents to Git. Provide a suitable `.gitignore`.
- Keep source scans immutable. All preprocessing outputs must be written to a separate derived-data location.
- For every command, state the working directory and explain what it does. Prefer commands that work in Windows PowerShell unless the project explicitly selects another environment.

LEARNING / EXPLANATION RULES
- Assume the developer is new to OCR, image processing, PyTorch, and deep learning.
- Before implementation, explain the concepts, algorithm, inputs, outputs, formulas (where relevant), and why the selected approach is appropriate.
- For every new module, explain its responsibilities and how data flows through it.
- Explain code in logical units. Avoid dumping a large unexplained codebase.
- Give exact setup and run commands, with the directory in which to execute them.
- Explain expected output and how the beginner can tell whether the step succeeded.
- Distinguish facts, engineering choices, assumptions, and open questions.

MANDATORY PHASE WORKFLOW
For each phase:
1. Inspect the repository and current environment relevant to that phase.
2. Read the phase requirements and identify dependencies on completed phases.
3. First return an implementation plan only. Do not edit files, install packages, download datasets, or execute destructive commands at this planning step.
4. The plan must include files to create/change, algorithms, data contracts, dependencies, tests, risks, and exact validation commands.
5. Wait for the user to explicitly approve the plan.
6. After approval, implement only the approved phase scope.
7. Run relevant tests, linters, type checks, and/or smoke tests. Do not claim success for a command that was not actually run.
8. Inspect the final diff and check for accidental data changes, secrets, unrelated modifications, and TODOs.
9. Return a phase report: what was built, how it works, files changed, dependencies, commands run, actual test results, known limitations, and the precise next step.
10. Do not mark a phase complete if required tests fail or if a critical requirement is unverified. Report blockers honestly.

OUTPUT FORMAT FOR THE PLANNING RESPONSE
A. Understanding of the phase
B. Current repository/environment findings
C. Concepts the beginner must understand
D. Proposed architecture and data flow
E. Ordered implementation tasks
F. Files to create/change
G. Dependencies and version rationale
H. Tests and measurable acceptance criteria
I. Risks, assumptions, and unresolved questions
J. Exact commands to run after approval
K. Explicit statement: "No files have been modified and no packages have been installed."

OUTPUT FORMAT AFTER IMPLEMENTATION
A. Summary
B. Detailed explanation of how it works
C. Files created/modified
D. Dependencies added/changed and why
E. Commands actually executed
F. Test results (pass/fail and relevant output)
G. Acceptance-criteria checklist
H. Known limitations and unresolved issues
I. Manual steps for the developer
J. Next phase recommendation

Do not claim that the system is production-ready merely because a demo works. Accuracy must be measured on held-out documents and reported per recognition profile.
```

## Aşama onay komutu

Antigravity ilgili aşama için planını sunduktan, sen de planı benimle veya kendi incelemenle kontrol ettikten sonra şu metni gönder:

```text
I have reviewed and approved the implementation plan for this phase.
Implement only the approved scope. Follow AGENTS.md and the phase prompt exactly. Do not start any later phase. Run the specified tests, inspect the final diff, and provide the required implementation report. If a newly discovered issue changes the approved architecture, stop and explain it before making that architectural change.
```

Bir test başarısız olursa sonraki aşamaya geçmek yerine şu düzeltme komutunu kullan:

```text
The phase is not complete because one or more acceptance checks failed. Investigate the failure, identify its root cause, and propose the smallest safe correction. Do not hide, skip, weaken, or delete the failing test. Explain the correction before applying it. After approval, fix the issue and rerun all relevant tests, including the previously failing test.
```

---

# P00 – Proje ortamı ve teknik altyapı

```text
PHASE: P00 – Development environment and technical foundation

GOAL
Prepare a reproducible development environment for MIRAS OCR on the developer's actual computer. Do not begin OCR implementation in this phase. The outcome must be a documented, verified Python development environment, with GPU support if the detected hardware and official software compatibility allow it.

FIRST INSPECT
1. Inspect the operating system and version.
2. Inspect CPU model, physical RAM, available disk space, GPU model, dedicated VRAM, GPU driver, and `nvidia-smi` output if NVIDIA is present.
3. Inspect installed Python versions, pip, Git, PowerShell, and existing virtual environments.
4. Inspect the repository and all existing documentation. Preserve existing files.
5. Determine whether the project is intended to run natively on Windows, WSL2, or another environment. Do not assume.

TECHNICAL DECISIONS TO RESEARCH
1. Select a Python version compatible with the current official PyTorch release and the detected platform.
2. Verify the currently supported PyTorch installation command and CUDA wheel/runtime combination using official PyTorch documentation. Explain the difference between NVIDIA driver CUDA compatibility, CUDA Toolkit, and the CUDA runtime packaged with PyTorch.
3. Do not install a random standalone CUDA Toolkit unless it is actually required.
4. Decide whether Windows native or WSL2 is the more reliable development target for this machine. Explain the trade-offs before choosing.
5. Propose a minimal dependency set for the initial image-loading and numerical-computing stages. Do not install every future dependency now.

ENVIRONMENT DESIGN
- Create an isolated project virtual environment (for example `.venv`) only after approval.
- Define a reproducible dependency manifest. Choose either a carefully maintained `requirements.txt` or `pyproject.toml`; do not maintain conflicting sources of truth.
- Include Python version guidance and a clear environment setup document.
- Add or review `.gitignore` for `.venv`, Python caches, temporary files, raw/private datasets, generated processed data, experiment logs, model checkpoints, and secrets.
- Do not place large datasets or model weights in Git.
- Prepare a small environment diagnostic script that reports Python, platform, PyTorch version, CUDA availability, GPU name, and device count without exposing private system information.

GPU ACCEPTANCE TEST
After approved installation, verify all of the following with a real Python script:
- `import torch` succeeds.
- `torch.__version__` is printed.
- `torch.cuda.is_available()` is printed.
- If CUDA is available, `torch.cuda.get_device_name(0)` is printed.
- A small tensor is allocated on the GPU, a simple operation is executed, and the result is copied back to CPU.
- If GPU support is unavailable, provide a working CPU fallback and a factual explanation. Never report CUDA as available based only on `nvidia-smi`.

DELIVERABLES
- Environment assessment report.
- Chosen Python/PyTorch/platform compatibility rationale with official references.
- Virtual environment setup instructions for Windows PowerShell.
- Dependency manifest and `.gitignore` (after approval).
- Environment diagnostic script and its actual output.
- A short beginner explanation of Python environments, pip, PyTorch, CUDA, GPU, and VRAM.

ACCEPTANCE CRITERIA
P00 is complete only when a clean environment can be created from the documented instructions, the diagnostic script runs, and the actual CPU/GPU test result is recorded. No OCR feature is required in P00.
```

---

# P01 – Görüntü ve PDF okuma / belge alma motoru

```text
PHASE: P01 – Image and PDF ingestion

GOAL
Build a reliable input layer that loads supported image files and converts PDF pages into image arrays for later processing. This phase must not perform OCR, document segmentation, or recognition.

SUPPORTED INPUTS
- Images: PNG, JPEG/JPG, TIFF (including multi-page TIFF if practical), and BMP.
- PDF: single-page and multi-page PDFs.
- Handle unsupported formats with a clear error. Do not silently reinterpret an unsupported file.

REQUIREMENTS
1. Inspect P00 environment and existing project structure first.
2. Define a single documented internal page representation. It should include at least: page image array, width, height, color mode/channel count, source file name (sanitized), page index, source format, DPI/rasterization information where known, and warnings.
3. Preserve the original source file unchanged. Never write over an uploaded scan.
4. Read image orientation metadata where applicable and define a consistent orientation policy. Record any applied orientation correction.
5. For PDFs, rasterize pages at an explicit configurable DPI. Make the default a documented engineering choice; allow it to be changed per job. Do not silently downsample large archival pages.
6. Define maximum file size, maximum page count, maximum pixel dimensions, and safe error handling to prevent memory exhaustion. Make these limits configurable and document them.
7. Handle grayscale, RGB, and RGBA images explicitly. Define how alpha channels are treated. Avoid unexpected channel-order changes between Pillow and OpenCV.
8. Validate empty/corrupt files, zero-sized images, unsupported color modes, encrypted PDFs, and invalid page indices.
9. Keep ingestion separate from preprocessing. Do not denoise, threshold, deskew, crop, or normalize documents in this phase.
10. Design the API so later phases can pass page data into image-processing and segmentation modules without depending on the user interface.

IMPLEMENTATION
- Use Pillow for image decoding where suitable.
- Use PyMuPDF for PDF page rasterization.
- Use NumPy arrays as the standard numerical representation passed to later modules.
- Keep third-party libraries limited to file I/O/rasterization; do not use any ready OCR package.
- Add clear type hints, structured exceptions, logging, and docstrings.

TESTS
- Unit tests for PNG, JPEG, grayscale, RGB, RGBA, and TIFF if supported.
- Multi-page PDF test that verifies page count and output dimensions.
- Corrupt file, empty file, unsupported extension, and invalid page-index tests.
- Verify that source files remain unchanged.
- Verify that repeated loads produce consistent dimensions and pixel values where decoding is deterministic.
- Include tiny test fixtures generated by code; do not commit copyrighted scans.

DELIVERABLES
- Input/ingestion module.
- Document/page data structures.
- CLI smoke-test command that loads a sample file and reports metadata.
- Tests and sample output.
- Beginner explanation of pixels, image channels, arrays, DPI, rasterization, and why PDF pages must become images before OCR.

ACCEPTANCE CRITERIA
A PNG and a multi-page PDF must load into the documented page representation. Errors must be understandable, no OCR/preprocessing may occur, and tests must pass.
```

---

# P02 – Görüntü işleme algoritmaları

```text
PHASE: P02 – Image preprocessing algorithms

GOAL
Implement and test the image enhancement operations required to prepare scanned pages for later segmentation and recognition. The original image must remain immutable, and every transformation must be independently selectable and reproducible.

ALGORITHMS TO DESIGN
1. RGB/RGBA to grayscale conversion. Explain the selected luminance formula and channel order.
2. Image histogram calculation and visualization.
3. Contrast analysis and histogram equalization. If implementing global histogram equalization, show the cumulative distribution function and mapping.
4. Median filtering for impulse noise. Explain neighborhood size and border handling.
5. Gaussian smoothing as an optional comparison; implement the kernel construction and convolution if it is part of the from-scratch requirement.
6. Global thresholding, including Otsu threshold selection implemented with NumPy rather than a library shortcut.
7. Adaptive/local thresholding with a documented neighborhood and threshold formula.
8. Morphological erosion and dilation, followed by optional opening/closing. Implement the structuring-element logic and explain how it affects connected ink strokes.
9. Skew estimation and correction. Begin with a projection-profile or another explainable method; document the search range, angle step, interpolation, and border policy.
10. Optional background/shading correction only if a measurable need is demonstrated. Do not add speculative filters.

FROM-SCRATCH POLICY
- Implement the educational core algorithms with Python/NumPy.
- OpenCV may be used for image display, file I/O, and as an independent reference in tests, but not as the implementation hidden behind a function that claims to implement Otsu, median, morphology, or deskew from scratch.
- Do not use a pretrained image enhancement model.

PIPELINE DESIGN
- Every operation must accept a documented image representation and return a predictable representation.
- Avoid unintended uint8 overflow/underflow. Explain conversion to float and clipping/rounding.
- Parameters must be explicit and validated.
- Provide a pipeline configuration that lets us enable/disable and reorder only operations whose order is mathematically valid.
- Never overwrite raw data. Save derived images in a separate processed-data folder and record parameters in a sidecar JSON or processing record.
- Keep grayscale and binary outputs clearly distinguished.

VISUALIZATION
For each algorithm, prepare before/after comparisons and, where relevant, histogram plots. Create synthetic test images with known noise, contrast, skew, and threshold conditions. Do not rely only on a single historical scan.

TESTS AND EVALUATION
- Compare selected custom implementations with trusted reference implementations for test purposes, within justified numerical tolerances.
- Test boundary pixels, tiny images, constant images, all-black/all-white images, odd dimensions, and invalid parameter values.
- Measure whether the operation improves a declared objective (for example, foreground/background separability or later segmentation) rather than assuming every filter helps.
- Preserve a no-preprocessing baseline for future comparisons.

DELIVERABLES
- Preprocessing module with individually callable algorithms.
- Configurable preprocessing pipeline.
- Synthetic test-image generator.
- Visual comparison script/notebook.
- Unit tests and benchmark notes.
- Beginner explanations of convolution, kernel, histogram, threshold, Otsu, adaptive threshold, erosion, dilation, and deskew.

ACCEPTANCE CRITERIA
Every implemented algorithm must have a clear mathematical explanation, independent tests, and visual examples. Raw scans must be unchanged. Do not claim that preprocessing improves OCR until a later recognition experiment demonstrates it.
```

---

# P03 – Sayfa, blok, sütun ve satır segmentasyonu

```text
PHASE: P03 – Document layout and line segmentation

GOAL
Locate text regions on a document page and split them into logical blocks, columns, paragraphs where feasible, and line images. Do not recognize the characters in this phase.

IMPORTANT SCRIPT RULES
- Support both LTR Latin pages and RTL Arabic-derived pages.
- Do not mirror or flip page images to change reading direction.
- Preserve page coordinates and the original page image.
- Do not segment connected Arabic/Ottoman writing into individual characters. Recognition will operate on line images.
- Reading order must be represented explicitly and must not be inferred only from x-coordinate sorting.

IMPLEMENTATION PLAN TO EVALUATE
1. Binarization input policy: allow original grayscale/binary image and record which one was used.
2. Noise component filtering with conservative, configurable thresholds. Do not delete small dots/diacritics merely because they are small.
3. Connected-component analysis with bounding boxes, area, centroid, and basic shape statistics.
4. Horizontal and vertical projection profiles.
5. Text-block and column detection, including multi-column pages.
6. Line-band detection using projection profiles and connected-component relationships.
7. Line cropping with configurable padding. Avoid cutting dots, diacritics, ascenders, descenders, or punctuation.
8. Reading-order representation. Latin pages normally use LTR line order; Arabic-derived pages use RTL block/column order where appropriate. Complex layouts may need user correction rather than a false automatic ordering.
9. Store each region's page index, bounding box/polygon, class, order index, direction, and confidence/quality indicators.
10. Generate overlays showing regions and line IDs on the original page.

DATA CONTRACT
Define a stable JSON/Python representation for page regions and line crops. Coordinates must specify whether they refer to original or processed page coordinates. If preprocessing changes image geometry, provide a reversible coordinate transform or clearly define the coordinate frame.

ROBUSTNESS
- Handle skewed pages, different margins, two-column layouts, sparse text, dense text, footnotes, headers, tables, and images as far as the phase scope permits.
- Identify cases that are too complex for automatic segmentation and expose a manual correction path in a later phase.
- Do not silently drop regions. Emit warnings for uncertain/cropped lines.

TESTS
- Synthetic pages with known horizontal lines, columns, margins, and skew.
- LTR and RTL test layouts.
- Regression fixtures with expected region boxes.
- Tests that ensure small diacritic-like components are not automatically discarded by an overly aggressive filter.
- Visual overlay review.
- Measure segmentation using intersection-over-union or line detection precision/recall where ground truth boxes exist. Explain metric limitations.

DELIVERABLES
- Layout/segmentation module.
- Region and line data schemas.
- Debug overlay and line-crop export tool.
- Synthetic and annotated test fixtures.
- Beginner explanation of connected components, projection profiles, bounding boxes, reading order, and why line-level segmentation is appropriate for connected scripts.

ACCEPTANCE CRITERIA
The module must return line crops plus traceable coordinates and ordering metadata for controlled test pages. It must not perform character recognition or silently discard uncertain content.
```

---

# P04 – Veri seti, kaynak kaydı ve etiketleme aracı

```text
PHASE: P04 – Dataset registry, annotation workflow, and data governance

GOAL
Build a traceable, legally responsible dataset workflow for training our own OCR/HTR models. The deliverable is not a huge dataset; it is a working, validated process for registering sources, annotating line images, and creating leakage-safe splits.

SUPPORTED PROFILE SEPARATION
Create separate dataset/profile identifiers for at least:
- tr_latin_print
- ottoman_print
- ottoman_handwritten (with style field)
- ar_modern_print
- ar_historical_print
- ar_handwritten (with style field)
- quran_mushaf_future (not eligible for general training until specialist policy/data are approved)

SOURCE REGISTRY
For every source, record where it came from, title/work, author if known, publisher/archive, date/period if known, scan/page identifiers, URL or collection reference, access date, license/copyright status, permitted uses, attribution requirements, and reviewer notes. Use the existing `SOURCE_REGISTRY_TEMPLATE.csv` and schemas if available; inspect them before changing.

LICENSE AND PRIVACY RULES
- Never assume that a publicly viewable scan is public domain or freely reusable.
- Do not download or include a source in the training dataset until its license/permission status is reviewed.
- Use explicit statuses such as `approved`, `review_required`, and `restricted`.
- Exclude `review_required` and `restricted` sources from model training by default.
- Do not bypass paywalls, access controls, or collection restrictions.
- Keep private manuscripts and personal data access-controlled.

ANNOTATION TOOL
Build a simple local annotation tool suitable for a beginner. It should:
1. Display a page image and allow zoom/pan.
2. Allow the annotator to draw, adjust, and delete line bounding boxes.
3. Show the crop for each selected line.
4. Allow exact transcription entry and correction.
5. Store profile ID, language, script, direction, print/handwriting status, handwriting style if known, source ID, document ID, page ID, writer ID only where appropriate, box coordinates, raw transcription, annotator, review status, and uncertainty notes.
6. Validate that transcription is not empty unless an explicit non-text/illegible annotation type is chosen.
7. Support Unicode input, Arabic diacritics, Ottoman characters, Turkish dotted/dotless I, and punctuation without normalization loss.
8. Preserve raw transcription exactly as entered.
9. Save/load annotations in a stable, versioned JSON schema.
10. Allow a second reviewer to accept, reject, or correct annotations with an audit trail.

ANNOTATION POLICY
- Define transcription conventions before collecting a large dataset: preserve spelling, punctuation, diacritics, line breaks, editorial marks, uncertain glyphs, and illegible spans.
- Separate diplomatic/raw transcription from normalized/search text.
- Do not modernize Ottoman spelling automatically.
- Do not remove Arabic diacritics or tatweel from the raw field.
- Define special tokens in a documented vocabulary; do not invent multiple inconsistent placeholders.

DATASET SPLITTING
- Split by document/page, not by randomly shuffling line crops from the same page.
- For handwriting, split by writer where writer identity is known and ethically/legally appropriate. No writer should leak across train and test sets when evaluating writer generalization.
- Keep train/validation/test manifests reproducible and versioned.
- Record random seed and split policy.
- Prevent near-duplicate pages from appearing in different splits.

AUGMENTATION POLICY
Define a separate, training-time augmentation layer. Candidate transforms include small rotation, contrast/brightness change, blur, scan noise, and perspective distortion. Apply only transformations that preserve the label and remain plausible for the document profile. Do not augment the held-out test set. Do not apply generic left-right flipping to Arabic-derived text.

DELIVERABLES
- Source registry validation.
- Versioned annotation schema.
- Local annotation tool MVP.
- Dataset manifest and leakage-safe split script.
- License-status validation that blocks unapproved sources.
- Annotation guidelines and beginner tutorial.

ACCEPTANCE CRITERIA
An annotator must be able to load a permitted sample page, draw line boxes, enter exact Unicode transcription, save and reload annotations, and create deterministic document-level splits. Restricted or unreviewed sources must be excluded from training manifests.
```

---

# P05 – CNN + BiLSTM + CTC model mimarisi

```text
PHASE: P05 – Custom sequence-recognition model architecture

GOAL
Implement the first custom line-level recognition network from random initialization. The model must be profile-aware and must not load pretrained OCR/HTR weights. This phase establishes the architecture and unit tests; full profile-specific training happens in later phases.

ARCHITECTURE TO DESIGN
Evaluate a CRNN-style network:
1. Image input and height normalization with aspect ratio preserved.
2. Padding/batching strategy for variable-width line images.
3. CNN feature extractor that converts 2D image features into a sequence along the horizontal axis.
4. Explicit sequence-order policy for LTR and RTL profiles.
5. BiLSTM (or a justified alternative only with approval) to model context along the line.
6. Linear classifier producing per-time-step character logits, including the CTC blank class.
7. CTC loss and a transparent greedy decoder as the first baseline. Beam search may be a later enhancement.

CRITICAL RTL REQUIREMENT
Ground-truth Unicode strings must be stored in logical reading order. The model must define how horizontal feature columns are ordered before sequence recognition. For RTL profiles, evaluate reversing the feature sequence along the width/time dimension so the sequence follows logical reading order. Do not horizontally mirror the input image as a shortcut. Add tests proving the decoded order is correct for simple synthetic RTL examples. Document limitations involving mixed-direction numbers, punctuation, and bidirectional Unicode rendering.

CHARACTER VOCABULARIES
- Keep a distinct vocabulary/charset for every profile.
- Define stable character-to-index and index-to-character mappings.
- Reserve the CTC blank index and document it.
- Handle unknown characters explicitly; never silently map an unknown Unicode character to a different character.
- Preserve exact Unicode code points in labels. Do not normalize labels without a profile-specific, documented policy.

MODEL ENGINEERING
- Random initialization only.
- Record configuration, parameter count, seed, and model version.
- Use clear modules and shape comments at each tensor transformation.
- Verify CTC input lengths and target lengths. Prevent invalid CTC batches where target sequence length cannot fit the model output length.
- Add optional gradient clipping and mixed precision only after correctness tests; make them configurable.
- Provide CPU-compatible unit tests even if production training uses a GPU.
- Make checkpoint save/load safe and versioned. A checkpoint must contain model config and charset version, not only raw weights.

DECODING
- Implement greedy CTC decoding correctly: collapse repeated adjacent symbols and remove blank symbols in the correct order.
- Add unit tests for repeated characters separated by blank, repeated characters without blank, blank at the start/end, empty sequence, and RTL order.
- Keep raw decoded text separate from any future normalization/correction.

TESTS
- Tensor shape tests for several image sizes and widths.
- Forward pass tests on CPU and GPU if available.
- CTC loss test with a small known target.
- Gradient/backpropagation test proving parameters receive gradients.
- Checkpoint round-trip test.
- Determinism test where feasible.
- Tests for unknown characters and profile mismatch.

DELIVERABLES
- Custom model modules.
- Charset/vocabulary module.
- CTC loss wrapper and greedy decoder.
- Configuration file for architecture.
- Unit tests and architecture diagram.
- Beginner explanation of CNN feature extraction, sequence modeling, BiLSTM, logits, CTC blank, alignment, loss, decoding, epochs, batches, and gradients.

ACCEPTANCE CRITERIA
A randomly initialized model must accept a synthetic line image, produce valid logits, compute CTC loss on a valid target, backpropagate, decode a test sequence, and save/reload its checkpoint. This is an architecture smoke test, not evidence of OCR accuracy.
```

---

# P06 – Latin Türkçesi OCR

```text
PHASE: P06 – Modern Turkish Latin printed OCR baseline

GOAL
Train and evaluate the first usable profile: modern Turkish printed text in the Latin alphabet. This is the first end-to-end OCR milestone and the reference workflow for future profiles.

PRECONDITIONS
- P00 through P05 acceptance criteria must be satisfied.
- Inspect the available approved dataset. Do not invent data or fabricate labels.
- If the dataset is too small, implement the training pipeline and a clearly labeled small experiment; do not claim a reliable OCR system.

PROFILE SPECIFICATION
- Profile ID: `tr_latin_print`.
- Language: Turkish.
- Script: Latin.
- Direction: LTR.
- Document type: printed text.
- Define the character inventory from the actual transcription policy. At minimum consider Turkish letters (including ç, ğ, ı, İ, ö, ş, ü), uppercase/lowercase, numerals, punctuation, and symbols found in the approved corpus.
- Preserve diacritics and Turkish dotted/dotless I correctly.

DATA PIPELINE
1. Read the P04 dataset manifest.
2. Validate profile IDs and charset coverage.
3. Load line images and raw labels.
4. Resize to the model's required height while preserving aspect ratio.
5. Pad variable widths with a documented background value.
6. Apply only approved training augmentations.
7. Use document-level train/validation/test partitions. Keep test data untouched during tuning.

TRAINING PIPELINE
- Use the P05 model initialized randomly.
- Build a configurable training loop with batch size, epochs, optimizer, learning rate, scheduler if justified, early stopping, checkpointing, and random seeds.
- Track train/validation loss and CER/WER per epoch.
- Save best checkpoint based on a declared validation metric; never select based on test performance.
- Log software versions, hardware, data-manifest version, charset version, model config, and seed.
- Handle out-of-memory errors with clear guidance; do not silently reduce image quality or skip examples.

EVALUATION
Implement and explain:
- Character Error Rate (CER) = (substitutions + deletions + insertions) / number of reference characters.
- Word Error Rate (WER) = (word substitutions + deletions + insertions) / number of reference words.
- Exact line match rate as a supplementary metric.
- Report per-document/per-source results and overall results.
- Report the raw transcription metric. If normalized metrics are also reported, show them separately and document normalization.
- Provide examples of correct and incorrect predictions, including Turkish-specific character confusions.

ERROR ANALYSIS
Group errors by character, word, scan quality, font/print style, line length, and preprocessing profile. Identify whether errors are caused by segmentation, image quality, insufficient data, charset problems, or model capacity.

DELIVERABLES
- Reproducible training script/config.
- Dataset validation report.
- Training logs and saved checkpoint (not committed to Git if large).
- Inference CLI for a line image.
- CER/WER evaluation script and error report.
- Beginner guide to training, validation, test sets, overfitting, loss curves, CER, and WER.

ACCEPTANCE CRITERIA
A model must train from random initialization on approved Turkish line data, save and reload, run inference, and produce measured CER/WER on a held-out document-level test set. State the dataset size and limitations. Do not promise a target accuracy without evidence.
```

---

# P07 – Modern Arapça matbu OCR

```text
PHASE: P07 – Modern Arabic printed OCR

GOAL
Extend the proven pipeline to modern printed Arabic while keeping a separate Arabic profile, charset, dataset, direction policy, and evaluation. Do not alter or degrade the Turkish profile.

PRECONDITIONS
- P00–P06 are complete and regression tests pass.
- Inspect modern Arabic sources and licenses before importing data.
- Confirm the annotation conventions with a competent Arabic reader/reviewer.

PROFILE
- Profile ID: `ar_modern_print`.
- Script: Arabic.
- Direction: RTL.
- Document type: modern printed text.
- Define support for the actual corpus: Arabic letters, hamza forms, alif variants, ta marbuta, ya/alif maqsura, numerals, punctuation, diacritics where present, and any Persian/Urdu characters only if they genuinely occur and are in scope.
- Do not assume that all Arabic-script languages use the same character inventory.

UNICODE AND NORMALIZATION
- Store exact raw transcription in logical Unicode order.
- Preserve optional vowel marks/diacritics in raw labels unless the approved transcription policy explicitly excludes them.
- Preserve tatweel in raw transcription where it is present.
- Define separate search-normalization functions for tasks such as alef variants or diacritic-insensitive search. Never overwrite raw transcription.
- Do not blindly normalize visually or semantically distinct characters into one character.
- Test Arabic Unicode combining marks and code-point sequences.

RTL MODEL FLOW
- Verify P05 RTL feature-sequence ordering with genuine Arabic examples.
- Keep input image orientation unchanged.
- Test line text in logical Unicode order and verify display using an RTL-aware interface or test renderer.
- Document mixed Arabic/Latin strings, numbers, brackets, punctuation, and Unicode bidirectional display limitations.

DATA AND TRAINING
- Use a separate approved Arabic dataset manifest and charset.
- Inspect diacritic distribution and text conventions.
- Train from random initialization; no pretrained OCR checkpoints.
- Tune preprocessing only on training/validation data.
- Use document-level test split and prevent source/page leakage.
- Track CER/WER under a clearly defined Arabic tokenization policy. Report diacritic-sensitive raw CER separately from any diacritic-insensitive search metric.

ERROR ANALYSIS
Evaluate confusions involving similar letter shapes, dots, hamza, joining positions, diacritics, line touching, punctuation, and scan quality. Distinguish model errors from ground-truth/annotation inconsistencies.

DELIVERABLES
- Arabic modern profile configuration and charset.
- Arabic dataset validation tool/report.
- RTL inference and display tests.
- Training/inference configuration and checkpoint.
- CER/WER report and error examples.
- Beginner explanation of Arabic Unicode, joining behavior, diacritics, logical order, visual order, and bidirectional text.

ACCEPTANCE CRITERIA
The modern Arabic profile must train/evaluate independently, produce logical-order Unicode output, retain the original Arabic raw transcription, and pass RTL/Unicode regression tests. Turkish regression tests must still pass.
```

---

# P08 – Tarihî Arapça matbu OCR

```text
PHASE: P08 – Historical Arabic printed OCR

GOAL
Create a distinct profile for historical Arabic printed material. Reuse the tested architecture and tools where appropriate, but do not assume that a modern Arabic model or normalization policy is sufficient for historical typography.

PRECONDITIONS
- P07 is complete and its modern Arabic regression suite passes.
- Historical sources must have recorded provenance and approved reuse status.
- A domain-knowledgeable reviewer must approve the transcription conventions.

PROFILE
- Profile ID: `ar_historical_print`.
- Script: Arabic-derived, with exact language and period recorded per document.
- Direction: RTL.
- Document type: historical printed text.
- Record printing period, region, typeface/style if known, source edition, scan quality, and editorial/transcription policy.

RESEARCH AND DATA AUDIT
1. Survey candidate corpora/collections, but do not download or train on material until reuse status is reviewed.
2. Identify typographic variants, ligatures, unusual punctuation, diacritics, damaged impressions, paper aging, ink bleed, and marginal notes.
3. Decide whether each sample belongs to Arabic, Ottoman Turkish, Persian, or another Arabic-script language. Never infer language solely from script.
4. Separate printed main text from handwritten annotations where possible.
5. Avoid mixing materially different historical periods/typefaces without recording the differences.

RECOGNITION POLICY
- Establish a diplomatic transcription policy before annotation.
- Preserve historical spellings and visible diacritics in the raw field.
- Use explicit uncertainty markers for damaged or illegible text.
- Keep modernized/search-normalized text in a separate field.
- Do not silently repair spelling, expand abbreviations, or replace archaic glyphs.
- Determine the profile charset from reviewed examples; do not copy the modern Arabic charset blindly.

MODEL AND TRAINING
- Reuse P05 architecture only after verifying the output charset and RTL behavior.
- Train from random initialization unless an approved within-project initialization experiment is explicitly documented; do not load external pretrained OCR weights.
- Compare a historical-specific model against the modern Arabic model only as a controlled experiment, with independent evaluation.
- Use document/source-level train/validation/test splits.

EVALUATION
- Report raw diplomatic CER and WER with a precise tokenization definition.
- If a normalized metric is useful, report it separately.
- Stratify results by period, typeface, source, scan quality, diacritic density, and damage level.
- Provide a human-reviewed error gallery; do not treat all historical variants as model mistakes without consulting the policy.

DELIVERABLES
- Historical Arabic profile and transcription policy.
- Source registry entries and dataset manifest.
- Annotation guideline addendum.
- Training/evaluation configuration.
- Human-reviewed test report and examples.

ACCEPTANCE CRITERIA
A historical profile is accepted only when the corpus is clearly described, transcription policy is approved, the model is trained/evaluated independently, and results are reported by source/period. If the data is insufficient, deliver the validated data workflow and report the blocker rather than claiming historical OCR is complete.
```

---

# P09 – Osmanlıca matbu OCR

```text
PHASE: P09 – Ottoman Turkish printed OCR

GOAL
Build a dedicated OCR profile for Ottoman Turkish printed documents. Do not treat it as merely modern Arabic OCR with a different label. Keep Ottoman linguistic conventions, character coverage, and transcription policy explicit.

PRECONDITIONS
- P03 segmentation, P04 annotation, and P05 recognition architecture are complete.
- Historical/printed source rights and provenance are reviewed.
- Ottoman Turkish transcription conventions are approved by a knowledgeable reviewer.

PROFILE
- Profile ID: `ottoman_print`.
- Language: Ottoman Turkish (record document-specific language mixtures where present).
- Script: Ottoman Turkish Arabic-derived script.
- Direction: RTL.
- Document type: printed/matbu.
- Record period, publication, typeface, region, page, volume, and source edition.

SCRIPT AND ORTHOGRAPHY AUDIT
1. Inspect actual Ottoman printed samples before defining the charset.
2. Account for Arabic, Persian, and Ottoman Turkish-specific letters and forms present in the corpus.
3. Record numerals, punctuation, abbreviations, ligatures, diacritics, and typographic variants that are actually used.
4. Do not automatically conflate characters merely because modern search systems sometimes normalize them together.
5. Keep transliteration into modern Turkish Latin script as an optional separate downstream representation, not as the OCR raw output.
6. Preserve the original Ottoman-script transcription in logical Unicode order.

TRANSCRIPTION POLICY
- Define whether transcription is diplomatic, normalized Ottoman orthography, or another explicit standard.
- Keep exact raw transcription and normalized/search form separate.
- Do not modernize vocabulary or spelling in OCR output.
- Preserve visible marks and uncertain glyphs according to the annotation guidelines.
- Do not ask the model to infer unseen words from modern Turkish context.

DATA AND MODEL
- Build a separate Ottoman printed charset and dataset manifest.
- Do not merge Ottoman lines into the modern Arabic training corpus by default.
- Verify RTL line sequence ordering using Ottoman examples.
- Train the P05-style network from random initialization.
- Split by book/document/page, not by individual line alone.
- Provide a line inference mode and page-level pipeline integration.

EVALUATION
- Report CER/WER using the approved Ottoman transcription/tokenization policy.
- Provide per-book, per-period, and per-typeface metrics where sample size permits.
- Review confusion pairs with an Ottoman specialist.
- Distinguish visual recognition error from legitimate orthographic/transcription variation.

DELIVERABLES
- Ottoman printed profile and versioned charset.
- Ottoman annotation/transcription guideline.
- Approved dataset manifest.
- Training and inference scripts/configuration.
- Human-reviewed benchmark report and representative errors.
- Beginner explanation of why OCR, transliteration, transcription, and modernization are different tasks.

ACCEPTANCE CRITERIA
The Ottoman model must have independent data, charset, policy, tests, and measured results. It must output Ottoman-script Unicode text, not silently convert it into modern Turkish or generic Arabic.
```

---

# P10 – Osmanlıca el yazması HTR

```text
PHASE: P10 – Ottoman Turkish handwritten text recognition (HTR)

GOAL
Develop a line-level HTR profile for Ottoman Turkish handwriting. Start with one specifically identified and sufficiently represented handwriting style. Do not claim general Ottoman handwriting recognition from a narrow sample.

PRECONDITIONS
- P04 annotation workflow supports handwriting metadata, writer/source identifiers, and uncertainty.
- P05 line recognizer and P09 Ottoman printed profile are available as architectural references, but do not assume printed weights solve handwriting.
- Handwriting samples have verified permissions and a reviewed transcription policy.

STYLE SCOPE
1. Select one target style (for example, a particular form of Rik'a) based on available data and reviewer confirmation.
2. Do not assume Ottoman Rik'a is identical to Arabic Ruq'ah. Record the terminology and reviewer decision.
3. Record writer, period, region, document type, pen/ink, writing quality, and known style only when the information is reliable.
4. Keep unknown style as unknown; do not guess.

ANNOTATION
- Annotate line images with exact bounding boxes and diplomatic transcription.
- Preserve spelling, abbreviations, diacritics, punctuation, insertions, deletions, and uncertain portions according to policy.
- Use a consistent illegibility marker and confidence/review state.
- Allow reviewer correction with audit history.
- Do not silently expand abbreviations or normalize to modern Turkish.

DATA SPLIT AND ETHICS
- Split by writer when possible to measure generalization to unseen writers.
- If there are too few writers, clearly label the test as writer-seen and do not imply writer-independent performance.
- Protect personal information in modern or private manuscripts. Store only necessary identifiers.
- Do not place restricted manuscript images in public repository or logs.

MODEL EXPERIMENTS
- Establish a baseline CRNN/BiLSTM/CTC line model.
- Compare image height, padding, augmentation, and model capacity using validation data only.
- Use only realistic handwriting augmentation; avoid distortions that change letter identity.
- Do not use pretrained HTR/OCR weights.
- Track training instability and class imbalance.
- Consider writer/style metadata as analysis fields first; do not add complex conditioning to the network without evidence and approval.

EVALUATION
- Report CER/WER on writer-disjoint test data where possible.
- Also report results by writer, source, style, line legibility, and document type.
- Include human-reviewed examples of ambiguous letters and ligatures.
- Distinguish recognition errors from ambiguous handwriting and uncertain ground truth.

DELIVERABLES
- Ottoman handwriting profile and style scope.
- Handwriting annotation guideline.
- Writer-aware split manifests.
- HTR training/inference workflow.
- Evaluation/error analysis report.

ACCEPTANCE CRITERIA
The project must demonstrate recognition on a genuinely held-out writer/document split or explicitly state why that is not possible. A small in-domain demo must not be described as universal Ottoman HTR.
```

---

# P11 – Arapça el yazması HTR

```text
PHASE: P11 – Arabic handwritten text recognition (HTR)

GOAL
Develop Arabic handwritten line recognition as a separate HTR profile. Keep handwriting styles and source traditions distinguishable rather than combining all Arabic handwriting into one undocumented dataset.

PRECONDITIONS
- P04 annotation workflow supports writer/style metadata and uncertainty.
- P05 model passes RTL tests.
- Modern Arabic printed OCR and/or historical printed Arabic profiles are available as references, but do not assume printed OCR performance transfers to handwriting.
- Source permissions and transcription policy are approved.

PROFILE DESIGN
- Profile ID: `ar_handwritten` plus a required or explicitly unknown style field.
- Direction: RTL.
- Record language, script, period, region, manuscript type, writer when known, and style where verified.
- Keep styles such as Naskh, Ruq'ah, and other forms separate in metadata and evaluate them separately when sample size permits.
- Do not infer a style from one ambiguous sample.

TRANSCRIPTION POLICY
- Preserve exact Unicode logical order.
- Define diacritic treatment explicitly and preserve them in raw text when present and in scope.
- Preserve hamza forms, letter variants, punctuation, abbreviations, and illegible sections under the approved conventions.
- Keep raw transcription separate from normalized/search text.
- Do not automatically restore missing dots, vowels, or words from linguistic context.

DATA AND MODEL
- Create an Arabic handwriting manifest distinct from modern Arabic print.
- Annotate line-level crops; do not require character-by-character segmentation.
- Ensure line crops retain dots and diacritics above/below the baseline.
- Split by writer and manuscript/document where possible.
- Train a custom network from random initialization.
- Validate RTL feature-sequence ordering and mixed punctuation behavior.
- Use realistic augmentations only; avoid left-right flips and arbitrary geometric changes that alter glyph identity.

EVALUATION
- Report raw CER/WER with the exact diacritic and tokenization policy.
- Report diacritic-sensitive and any separately normalized metric as different results.
- Break down errors by writer, style, source, scan quality, and line length.
- Include a human-review procedure for disputed ground truth.

DELIVERABLES
- Arabic HTR profile and style metadata.
- Annotation-policy addendum.
- Writer-aware split manifests.
- Training/inference scripts and checkpoint.
- Evaluation report with representative failure cases.

ACCEPTANCE CRITERIA
The HTR profile must demonstrate held-out evaluation, preserve raw Unicode transcription, and pass RTL and Unicode tests. Any style without enough data must be explicitly marked unsupported or experimental.
```

---

# P12 – Metin, belge ve kaynak analiz katmanı

```text
PHASE: P12 – Document intelligence, Arabic/Ottoman source indexing, and grounded search

GOAL
Build a separate document-intelligence layer on top of OCR/HTR output. This layer organizes recognized text and enables source-aware search. It must not be confused with the OCR model and must never silently alter the OCR transcription.

CORE DATA MODEL
Define records for:
- Work/book/document.
- Edition/volume/issue where relevant.
- Page.
- Text block, paragraph, heading, footnote, caption, marginal note, and table region where supported.
- OCR/HTR transcription, model/profile/version, confidence, raw text, normalized/search text, and review status.
- Source provenance, rights status, author, title, date/period, publisher/archive, language, script, direction, and source page identifiers.
- Links back to exact page and region coordinates.

DOCUMENT STRUCTURE
1. Preserve page and block reading order.
2. Add heading/paragraph/footnote classification only when detected or manually reviewed; do not hallucinate structure.
3. Keep headers, footers, marginalia, and footnotes distinct when possible.
4. Preserve links between searchable text and the page image/region that produced it.
5. Keep OCR confidence and human review status visible.

SEARCH
- Start with reliable exact/phrase search and Unicode-aware indexing.
- Select a storage/search engine appropriate for the current scale; justify SQLite FTS5 or another option. Verify Arabic tokenization limitations before promising language-aware search.
- Provide profile-specific search normalization as an additional index field, never as replacement of raw text.
- Support searches in Arabic and Ottoman scripts while respecting logical Unicode order.
- Add transliteration or modern Turkish equivalents only as optional parallel search fields with provenance.
- Root/lemma search is a later specialist feature. Do not claim Arabic morphological analysis unless a verified analyzer/lexicon and evaluation are integrated.

SOURCE-GROUNDED QUESTION ANSWERING (OPTIONAL SUBMODULE)
If adding question answering:
- Retrieve relevant passages first.
- Require every factual answer to cite document title, edition/volume if known, page, and region/paragraph identifier.
- Show the source excerpt and link to its scanned page.
- If retrieved evidence is insufficient, say so instead of inventing an answer.
- Keep generated summaries/answers separate from original OCR text.
- Make clear that OCR errors can affect retrieval and answers.
- Do not send restricted/private documents to external services without explicit permission.
- Do not add a cloud LLM dependency unless the user approves the privacy, cost, and data-flow implications. Prefer a modular provider interface.

VALIDATION
- Test exact phrase search, diacritic-sensitive search, normalized search, Arabic RTL display, Ottoman-script search, multi-volume filtering, and page provenance.
- Verify every result resolves to the correct source page/region.
- Test that deleting or correcting an OCR transcription updates the search index without changing the source image.
- Evaluate retrieval relevance on a small human-reviewed query set before claiming semantic search quality.

DELIVERABLES
- Document/source metadata schema.
- Ingestion/indexing service.
- Exact and phrase-search interface/API.
- Source-page provenance links.
- Optional grounded Q&A interface with citation enforcement.
- Beginner explanation of metadata, indexing, tokenization, normalization, retrieval, and grounded answer generation.

ACCEPTANCE CRITERIA
Users must be able to search indexed OCR text and navigate from a result to the precise source page/region. Any Q&A answer must be evidence-linked, or the system must refuse to answer from insufficient evidence. OCR raw text must remain unchanged.
```

---

# P13 – Kullanıcı arayüzü ve uygulama entegrasyonu

```text
PHASE: P13 – User interface and end-to-end application integration

GOAL
Integrate the already tested ingestion, preprocessing, segmentation, recognition, and search modules into a clear local web application. Do not redesign the recognition engine during this phase.

STACK
Inspect the existing repository and follow the approved project plan. If the existing plan specifies Flask with HTML/CSS/JavaScript, retain it unless a documented blocker justifies a change. Do not introduce a large frontend framework merely for visual polish.

USER WORKFLOW
1. User opens the local web application.
2. User uploads an image or PDF.
3. Application validates the file and displays document metadata.
4. User chooses a recognition profile (TR Latin, modern Arabic, historical Arabic, Ottoman print, or an available HTR profile). Do not show future/unsupported profiles as ready.
5. User selects preprocessing options or the documented default pipeline.
6. User previews original and processed pages.
7. User previews detected text regions/line crops where available.
8. User starts recognition and sees progress/error status.
9. User reviews the transcription, with clear RTL rendering for Arabic-derived output.
10. User copies or downloads raw output and, separately, normalized/search output where supported.
11. User can open the source page/region for every recognized line or search result.

UI REQUIREMENTS
- Clearly label the selected language/script/profile and whether it is experimental.
- Provide a side-by-side or toggle view for original, processed, segmented, and recognized results.
- Correctly use `dir="rtl"` and appropriate text alignment for Arabic/Ottoman display; do not manually reverse Unicode strings.
- Mixed Arabic/Latin numerals/punctuation must be tested.
- Display confidence only if the model actually produces a calibrated or clearly defined confidence measure. Do not present arbitrary softmax values as guaranteed confidence.
- Show warnings for low-quality scans, unsupported layouts, unreviewed sources, or incomplete processing.
- Provide accessible labels, keyboard navigation, responsive layout, and understandable error messages.

BACKEND AND SECURITY
- Validate uploads by content and allowed format, not filename extension alone.
- Set file size/page count/pixel limits.
- Generate safe server-side filenames; prevent path traversal.
- Keep uploads outside public/static directories unless explicitly safe.
- Apply cleanup/retention policy to temporary uploads and document it.
- Do not expose local filesystem paths, stack traces, secrets, or private metadata to users.
- Avoid executing uploaded files or treating document content as instructions.
- Separate request handling from long-running OCR work. Use a simple job/status mechanism appropriate to the current scale; do not add a distributed queue unless necessary.

API CONTRACTS
Define and document request/response schemas for upload, page retrieval, preprocessing, segmentation, recognition, job status, export, and search. Add versioning or compatibility notes where needed. Return predictable error codes and messages.

TESTS
- End-to-end image upload to recognized text using a small approved test fixture.
- Multi-page PDF upload and page navigation.
- Profile mismatch and unsupported profile rejection.
- RTL rendering and mixed-direction text tests.
- Oversized/corrupt file rejection.
- Security tests for unsafe filenames and path traversal.
- Export tests for UTF-8 text and metadata.
- API integration tests.

DELIVERABLES
- Functional local web interface.
- Backend/API integration.
- User guide with exact startup steps.
- End-to-end tests and screenshots if available.
- Known limitations and profile availability matrix.

ACCEPTANCE CRITERIA
A user must be able to upload an approved image/PDF, select a supported profile, run the pipeline, inspect the output, and export UTF-8 text. Arabic-derived text must render in the correct direction. Unsupported profiles must not be falsely presented as operational.
```

---

# P14 – Test, değerlendirme, optimizasyon ve akademik raporlama

```text
PHASE: P14 – System verification, benchmarking, optimization, and academic reporting

GOAL
Conduct a reproducible technical evaluation of the complete MIRAS OCR system. Report what actually works, where it fails, how accurate it is per profile, and what remains future work. Do not fabricate results or present demo performance as scientific evidence.

TEST STRATEGY
1. Run all unit tests.
2. Run integration tests across ingestion, preprocessing, segmentation, annotation/data loading, model inference, export, indexing, and UI.
3. Run regression tests for every supported profile.
4. Test malformed/large files, Unicode edge cases, RTL layout, mixed-direction text, and source-provenance links.
5. Test CPU fallback and GPU execution where supported.
6. Verify reproducibility from the documented environment setup.
7. Audit for secrets, accidental data inclusion, unsafe file handling, and uncommitted generated artifacts.

DATASET AUDIT
For each profile, report:
- Number of source works/documents/pages/lines.
- Number of approved and excluded sources.
- License/permission status summary.
- Train/validation/test counts and split method.
- Writer counts for handwriting where available.
- Character vocabulary size and unknown-character rate.
- Data limitations and known annotation disagreements.
Do not reveal private source information beyond what permissions allow.

METRICS
For each profile report:
- Raw CER and WER with exact tokenization/transcription policy.
- Any normalized CER/WER separately, with the normalization steps written out.
- Exact line match rate.
- Per-document/source breakdown and confidence intervals or sample-size caveats where appropriate.
- Segmentation quality metrics if ground-truth region boxes are available.
- Runtime per page/line, throughput, peak GPU VRAM, and CPU/RAM usage on specified hardware.
- Failure examples and qualitative analysis.
Do not compare two profiles as if they used the same difficulty or transcription policy unless justified.

ABLATION EXPERIMENTS
Where data permits, compare:
- Original scans vs selected preprocessing pipeline.
- Different image heights/resolutions.
- Relevant augmentation settings.
- Model configurations.
- RTL sequence-order handling.
Use the same document-level split and controlled seeds. Tune only on train/validation; keep the test set untouched until final evaluation.

OPTIMIZATION
- Profile the actual bottleneck before optimizing.
- Consider batch size, data-loader workers, mixed precision, image width bucketing, and inference batching only when supported by measurements.
- Do not trade away accuracy or source fidelity without reporting the trade-off.
- Avoid premature architecture rewrites.

ACADEMIC REPORT
Prepare a structured report containing:
1. Abstract and problem definition.
2. Scope and supported profiles.
3. Related work/background with verified references.
4. System architecture and data flow.
5. Image-processing algorithms and mathematical explanations.
6. Segmentation approach.
7. Dataset collection, permissions, annotation policy, and splits.
8. Model architecture and training procedure.
9. Experimental setup and hardware/software versions.
10. Results by profile (tables and plots generated from actual logs).
11. Error analysis and limitations.
12. Ethics, copyright, privacy, and data governance.
13. Conclusion and future work.
14. Reproducibility instructions.
Cite sources accurately. Do not invent papers, datasets, citations, metrics, or claims.

FINAL DELIVERABLES
- Full test report.
- Per-profile benchmark tables and plots.
- Reproducibility/environment guide.
- Model cards/profile cards describing intended use, limitations, and training data scope.
- Academic project report draft.
- Final known-issues list and future-work roadmap.

ACCEPTANCE CRITERIA
The project is complete only to the extent demonstrated by passing tests and reproducible held-out metrics. Mark each profile as `supported`, `experimental`, `data-limited`, or `future` based on evidence. Explicitly list unimplemented or unvalidated promises. Never claim perfect OCR or universal handwritten-text recognition.
```

---

# Aşamalar arası geçiş kontrol listesi

Bir aşamayı tamamlandı saymadan önce aşağıdakilerin hepsi kontrol edilmelidir:

- [ ] Önceki aşamaların kabul kriterleri hâlâ geçiyor.
- [ ] Bu aşamanın istenen dosyaları ve veri sözleşmeleri mevcut.
- [ ] Kodun ne yaptığı geliştiriciye açıklandı.
- [ ] Gerekli testler gerçekten çalıştırıldı.
- [ ] Test sonuçları raporlandı; çalıştırılmayan testler başarılı gösterilmedi.
- [ ] Ham taramalar ve orijinal etiketler değişmeden korundu.
- [ ] Yeni bağımlılıkların gerekçesi ve sürümleri kaydedildi.
- [ ] Veri lisansı ve kaynak bilgileri kontrol edildi.
- [ ] Git diff incelendi; ilgisiz dosya değişikliği yok.
- [ ] Sonraki aşamaya geçiş için bilinen kritik hata veya engel kalmadı.

# Önemli geliştirme sırası notları

1. P00–P05 tamamlanmadan profil eğitimi başlatmayın.
2. İlk modelin çalışması, OCR'nin doğru olduğu anlamına gelmez. Gerçek doğruluk yalnızca bağımsız test verisi üzerinde ölçülür.
3. Modern Arapça, tarihî Arapça ve Osmanlıca için ayrı veri, karakter kümesi ve transkripsiyon politikası tutun.
4. El yazısı modüllerinde yazıcı bazlı veri ayrımı yapmadan genelleme başarısı iddiasında bulunmayın.
5. Kur'an/Mushaf profili özel yazım, işaret ve uzman doğrulaması gerektirir; bu aşama paketinde yalnızca gelecekteki ayrı bir iş akışı olarak tanımlanmıştır.
6. Arapça kök/lemma araması, OCR çıktısından otomatik olarak elde edilen basit bir özellik değildir. Doğrulanmış morfolojik çözümleme kaynağı ve ayrı değerlendirme gerektirir.
7. Antigravity'den bütün projeyi bir defada yazmasını istemeyin. Tek seferde yalnızca o an üzerinde çalıştığınız aşamanın promptunu gönderin.
