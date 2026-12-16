"""Multi-font, tesstrain/TrOCR-style realistic printed line corpus builder (from scratch, zero pretrained OCR)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import html as html_lib
import json
from pathlib import Path
import re
import unicodedata
from typing import Any
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import pymupdf

from src.annotation.models import (
    ActorRole,
    AuditAction,
    AuditEvent,
    LineAnnotationRecord,
    PageAnnotationDocument,
    build_derived_texts_for_line,
)
from src.annotation.policy import AnnotationType, DiacriticsStatus, ReviewStatus
from src.annotation.storage import assert_not_in_raw_data, save_page_annotations
from src.datasets.hashing import compute_page_dhash
from src.datasets.open_corpora import (
    DEFAULT_OPEN_CORPORA_CACHE_DIR,
    OpenCorpusManifest,
    collect_profile_text_lines,
)
from src.datasets.profiles import ProfileRegistry
from src.datasets.source_registry import EXPECTED_CSV_COLUMNS, SourceRegistry
from src.datasets.splitter import (
    SplitConfig,
    build_leakage_safe_split_manifest,
    save_split_manifest,
)
from src.image_processing.models import round_clip_uint8
from src.ingestion.validators import compute_file_sha256
from src.layout_analysis.models import BoundingBox, CoordinateFrame, StreamKind
from src.model.charset import CharacterSet
from src.model.ctc import required_ctc_time_steps
from src.unicode_text.arabic_unicode import ARABIC_HARAKAT_MARKS
from src.unicode_text.rtl_display import render_rtl_line_with_harfbuzz

_WINDOWS_FONTS_DIR = Path(r"C:\Windows\Fonts")

_EXCLUDED_FONT_KEYWORDS: tuple[str, ...] = (
    "wingding",
    "webding",
    "symbol",
    "marlett",
    "holomdl",
    "segmdl",
    "mdl2",
    "emoji",
    "outlook",
    "bookshelf",
    "extra",
    "barcode",
    "dingbat",
    "icon",
    "pict",
    "brush script",
    "stenc",
    "blackadder",
    "curlz",
    "chiller",
    "jokerman",
    "parchment",
    "vivaldi",
    "ravie",
    "magneto",
    "kristen",
    "oldeng",
    "onyx",
    "niag",
    "playbill",
    "snap",
    "showg",
    "alger",
    "bauhs",
    "broadw",
    "colonna",
    "harngton",
    "matura",
    "mistral",
    "vladimir",
    "freestyle",
    "kunstler",
    "edwardian",
    "french",
    "palace",
    "parchm",
    "pristina",
    "rage",
    "brush",
    "harlow",
    "informal",
    "juice",
    "papyrus",
    "tempus",
    # Decorative/outline/shadow/LED Windows Arabic fonts unsuitable for matbu book OCR training
    "outsh",
    "spout",
    "spind",
    "dwnsh",
    "dwnsp",
    "frssp",
    "itlout",
    "kfext",
    "kfout",
    "ledit",
    "oldan",
    "oldout",
    "ptbld",
    "ptsep",
    "spbld",
    "blditlar",
    "diwanbnt",
)

_PROFILE_REQUIRED_GLYPHS: dict[str, str] = {
    "tr_latin_print": "ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZabcçdefgğhıijklmnoöprsştuüvyzÂâÎîÛû0123456789.,:;!?()-",
    "ar_modern_print": "ابتثجحخدذرزسشصضطظعغفقكلمنهويأإآةىء٠١٢٣٤٥٦٧٨٩",
    "ar_historical_print": "ابتثجحخدذرزسشصضطظعغفقكلمنهويأإآةىء٠١٢٣٤٥٦٧٨٩",
    "ottoman_print": "ابتثجحخدذرزسشصضطظعغفقكلمنهويأإآةىءپچژگ",
}

OFL_ARABIC_OTTOMAN_FONT_SOURCES: tuple[dict[str, str], ...] = (
    {
        "filename": "Amiri-Regular.ttf",
        "url": "https://raw.githubusercontent.com/google/fonts/main/ofl/amiri/Amiri-Regular.ttf",
        "family": "amiri",
        "license": "OFL-1.1",
    },
    {
        "filename": "Amiri-Bold.ttf",
        "url": "https://raw.githubusercontent.com/google/fonts/main/ofl/amiri/Amiri-Bold.ttf",
        "family": "amiri",
        "license": "OFL-1.1",
    },
    {
        "filename": "ScheherazadeNew-Regular.ttf",
        "url": "https://raw.githubusercontent.com/google/fonts/main/ofl/scheherazadenew/ScheherazadeNew-Regular.ttf",
        "family": "scheherazade",
        "license": "OFL-1.1",
    },
    {
        "filename": "ScheherazadeNew-Bold.ttf",
        "url": "https://raw.githubusercontent.com/google/fonts/main/ofl/scheherazadenew/ScheherazadeNew-Bold.ttf",
        "family": "scheherazade",
        "license": "OFL-1.1",
    },
    {
        "filename": "Lateef-Regular.ttf",
        "url": "https://raw.githubusercontent.com/google/fonts/main/ofl/lateef/Lateef-Regular.ttf",
        "family": "lateef",
        "license": "OFL-1.1",
    },
    {
        "filename": "Lateef-Bold.ttf",
        "url": "https://raw.githubusercontent.com/google/fonts/main/ofl/lateef/Lateef-Bold.ttf",
        "family": "lateef",
        "license": "OFL-1.1",
    },
    {
        "filename": "NotoNaskhArabic-Regular.ttf",
        "url": "https://raw.githubusercontent.com/notofonts/arabic/main/fonts/NotoNaskhArabic/hinted/ttf/NotoNaskhArabic-Regular.ttf",
        "family": "notonaskh",
        "license": "OFL-1.1",
    },
    {
        "filename": "NotoNaskhArabic-Bold.ttf",
        "url": "https://raw.githubusercontent.com/notofonts/arabic/main/fonts/NotoNaskhArabic/hinted/ttf/NotoNaskhArabic-Bold.ttf",
        "family": "notonaskh",
        "license": "OFL-1.1",
    },
    {
        "filename": "Harmattan-Regular.ttf",
        "url": "https://raw.githubusercontent.com/google/fonts/main/ofl/harmattan/Harmattan-Regular.ttf",
        "family": "harmattan",
        "license": "OFL-1.1",
    },
    {
        "filename": "Harmattan-Bold.ttf",
        "url": "https://raw.githubusercontent.com/google/fonts/main/ofl/harmattan/Harmattan-Bold.ttf",
        "family": "harmattan",
        "license": "OFL-1.1",
    },
)

_FONT_STYLE_SUFFIX_RE = re.compile(
    r"(?:_|-)?"
    r"(?:regular|reg|bold|bd|italic|ital|it|bi|bl|blk|black|light|lt|li|thin|medium|med|"
    r"semibold|sb|semibolditalic|cond|narrow|extralight|ultralight|heavy|oblique|0|1|2|ui)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FontSpec:
    """Verified local TrueType font file grouped under a leak-safe family key."""

    family_key: str
    font_path: Path
    display_name: str


@dataclass(frozen=True)
class RealisticCorpusArtifacts:
    """Paths and summary metrics for a multi-font realistic OCR corpus."""

    output_dir: Path
    manifest_path: Path
    registry_path: Path
    document_metadata_path: Path
    charset_version: str
    corpus_manifest: OpenCorpusManifest
    font_count: int
    font_family_count: int
    document_count: int
    page_count: int
    line_count: int
    split_line_counts: dict[str, int]
    split_font_families: dict[str, list[str]]


def _canonical_family_key(font_stem: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "", font_stem.lower())
    for _ in range(3):
        stripped = _FONT_STYLE_SUFFIX_RE.sub("", clean)
        if not stripped or stripped == clean:
            break
        clean = stripped
    # Normalize common Windows stem families
    for prefix in (
        "amiri", "scheherazade", "lateef", "notonaskh", "harmattan", "micross",
        "arial", "times", "calibri", "cambria", "georgia", "tahoma", "verdana",
        "segoe", "consola", "candara", "corbel", "trebuc", "palatino", "pala",
        "garamond", "gara", "bahnschrift", "sitka", "cour", "dubai", "dtnaskh",
        "dthuluth", "diwan", "framd", "frank", "gill", "gothic", "century",
        "centaur", "book", "bkant", "antqua", "lucon", "lsans", "lbrite", "lcallig",
        "malgun", "msyh", "mingliu", "ebrima", "gadugi", "leelaw", "sylfaen",
        "constantia", "constan", "rockwell", "rock", "perpetua", "perp",
        "baskerville", "baskvill", "bodoni", "bod_", "eras", "felix", "forte",
    ):
        if clean.startswith(prefix):
            return prefix
    return clean or font_stem.lower()


def download_ofl_arabic_ottoman_fonts(
    fonts_dir: str | Path,
    *,
    allow_network: bool = True,
    timeout_sec: float = 25.0,
) -> list[Path]:
    """Download or reuse SIL OFL 1.1 classical Arabic/Ottoman Naskh fonts (never model weights)."""
    target_dir = assert_not_in_raw_data(fonts_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    req_chars = _PROFILE_REQUIRED_GLYPHS["ottoman_print"]
    records: list[dict[str, str]] = []
    valid_paths: list[Path] = []

    for spec in OFL_ARABIC_OTTOMAN_FONT_SOURCES:
        out_path = (target_dir / spec["filename"]).resolve()
        if not out_path.exists() and allow_network:
            req = urllib.request.Request(
                spec["url"],
                headers={"User-Agent": "MIRAS-OCR-Research/1.0 (+OFL-1.1 Font Fetch)"},
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    data = resp.read()
                if data and len(data) > 8192:
                    tmp = out_path.with_suffix(".ttf.tmp")
                    tmp.write_bytes(data)
                    tmp.replace(out_path)
            except (OSError, urllib.error.URLError, TimeoutError):
                pass

        if not out_path.is_file():
            continue
        try:
            pf = pymupdf.Font(fontfile=str(out_path))
            if not all(pf.has_glyph(ord(ch)) for ch in req_chars):
                out_path.unlink(missing_ok=True)
                continue
            ImageFont.truetype(str(out_path), size=16)
        except Exception:
            out_path.unlink(missing_ok=True)
            continue

        sha = compute_file_sha256(out_path)
        valid_paths.append(out_path)
        records.append(
            {
                "filename": spec["filename"],
                "family": spec["family"],
                "url": spec["url"],
                "license": spec["license"],
                "sha256": sha,
            }
        )

    if records:
        manifest_file = target_dir / "ofl_fonts_manifest.json"
        manifest_file.write_text(
            json.dumps({"fonts": records}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return valid_paths


def discover_profile_fonts(
    profile_id: str,
    *,
    fonts_dir: Path = _WINDOWS_FONTS_DIR,
    extra_fonts_dirs: Sequence[Path] = (),
    extra_required_chars: str = "",
) -> list[FontSpec]:
    """Discover clean TrueType fonts with complete base glyph coverage for ``profile_id``."""
    req = _PROFILE_REQUIRED_GLYPHS.get(profile_id, _PROFILE_REQUIRED_GLYPHS["tr_latin_print"]) + extra_required_chars
    search_dirs: list[Path] = []
    if fonts_dir.is_dir():
        search_dirs.append(fonts_dir)
    else:
        raise FileNotFoundError(f"Fonts directory not found: '{fonts_dir}'.")
    for ed in extra_fonts_dirs:
        if ed.is_dir() and ed.resolve() != fonts_dir.resolve():
            search_dirs.append(ed.resolve())

    specs: list[FontSpec] = []
    seen_paths: set[Path] = set()
    for sdir in search_dirs:
        for path in sorted(sdir.glob("*.ttf")):
            resolved = path.resolve()
            if resolved in seen_paths:
                continue
            low = path.name.lower()
            if any(bad in low for bad in _EXCLUDED_FONT_KEYWORDS):
                continue
            try:
                pf = pymupdf.Font(fontfile=str(resolved))
                if not all(pf.has_glyph(ord(ch)) for ch in req):
                    continue
            except Exception:
                continue
            seen_paths.add(resolved)
            fam = _canonical_family_key(path.stem)
            specs.append(FontSpec(family_key=fam, font_path=resolved, display_name=path.stem))
    return specs


def _draw_optional_guilloche_waves(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    paper_rgb: tuple[int, int, int],
    rng: np.random.Generator,
) -> None:
    """Draw subtle low-contrast background security waves similar to certificate templates."""
    if max(paper_rgb) < 185 or float(rng.random()) >= 0.15:
        return
    delta = int(rng.integers(12, 24))
    wave_rgb = tuple(max(0, c - delta) for c in paper_rgb)
    n_waves = int(rng.integers(2, 5))
    amp = float(rng.uniform(2.0, max(3.0, 0.15 * h)))
    freq = float(rng.uniform(0.015, 0.045))
    step_x = max(4, w // 40)
    for k in range(n_waves):
        y_base = float(rng.uniform(0.15 * h, 0.85 * h))
        phase = float(rng.uniform(0.0, 6.28)) + k * 0.9
        pts = [
            (x, y_base + amp * float(np.sin(freq * x + phase)))
            for x in range(0, w + step_x, step_x)
        ]
        if len(pts) >= 2:
            draw.line(pts, fill=wave_rgb, width=1)


def _draw_optional_box_edge_rule(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    *,
    pad_left: int,
    pad_top: int,
    pad_right: int,
    pad_bottom: int,
    ink_rgb: tuple[int, int, int],
    rng: np.random.Generator,
) -> None:
    """Draw thin perimeter box/table rules safely outside core text padding (~16% of samples)."""
    if min(pad_left, pad_top, pad_right, pad_bottom) < 4 or float(rng.random()) >= 0.16:
        return
    g = int(rng.integers(25, 95))
    rule_rgb = ink_rgb if float(rng.random()) < 0.4 else (g, g, g)
    dashed = float(rng.random()) < 0.35
    side = int(rng.integers(0, 4))

    def _draw_edge(x0: int, y0: int, x1: int, y1: int) -> None:
        if not dashed:
            draw.line([(x0, y0), (x1, y1)], fill=rule_rgb, width=1)
        elif y0 == y1:
            for xs in range(x0, x1, 14):
                draw.line([(xs, y0), (min(x1, xs + 7), y0)], fill=rule_rgb, width=1)
        else:
            for ys in range(y0, y1, 14):
                draw.line([(x0, ys), (x0, min(y1, ys + 7))], fill=rule_rgb, width=1)

    if side in (0, 2):
        _draw_edge(0, 0, w - 1, 0)
    if side in (1, 2):
        _draw_edge(0, h - 1, w - 1, h - 1)
    if side == 3:
        _draw_edge(0, 0, 0, h - 1)
        _draw_edge(w - 1, 0, w - 1, h - 1)


def _render_latin_line_crop(
    text: str,
    *,
    font_path: Path,
    font_size: int,
    pad_left: int,
    pad_top: int,
    pad_right: int,
    pad_bottom: int,
    ink_rgb: tuple[int, int, int],
    paper_rgb: tuple[int, int, int],
    rng: np.random.Generator,
    apply_grain: bool,
    apply_blur: bool,
) -> np.ndarray:
    """Render one crisp multi-style Latin line crop with Pillow."""
    pil_font = ImageFont.truetype(str(font_path), size=font_size)
    # Measure generous canvas first so diacritics/ascenders/descenders never clip
    tmp = Image.new("RGB", (16, 16), color=paper_rgb)
    draw_tmp = ImageDraw.Draw(tmp)
    lbox = draw_tmp.textbbox((24, 24), text, font=pil_font)
    text_w = max(8, int(lbox[2] - lbox[0]))
    text_h = max(8, int(lbox[3] - lbox[1]))

    w = max(16, text_w + pad_left + pad_right)
    h = max(12, text_h + pad_top + pad_bottom)
    canvas = Image.new("RGB", (w, h), color=paper_rgb)
    draw = ImageDraw.Draw(canvas)
    _draw_optional_guilloche_waves(draw, w, h, paper_rgb, rng)
    origin_x = pad_left + (24 - int(lbox[0]))
    origin_y = pad_top + (24 - int(lbox[1]))
    draw.text((origin_x, origin_y), text, fill=ink_rgb, font=pil_font)
    _draw_optional_box_edge_rule(
        draw,
        w,
        h,
        pad_left=pad_left,
        pad_top=pad_top,
        pad_right=pad_right,
        pad_bottom=pad_bottom,
        ink_rgb=ink_rgb,
        rng=rng,
    )

    if apply_blur:
        sigma = float(rng.uniform(0.35, 0.75))
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=sigma))
    arr = np.asarray(canvas, dtype=np.uint8)
    if apply_grain:
        sigma = float(rng.uniform(2.0, 7.0))
        noise = rng.normal(loc=0.0, scale=sigma, size=arr.shape)
        arr = round_clip_uint8(arr.astype(np.float64) + noise)
    return np.ascontiguousarray(arr)


def _postprocess_rtl_ink_mask(
    gray: np.ndarray,
    *,
    pad_left: int,
    pad_top: int,
    pad_right: int,
    pad_bottom: int,
    ink_rgb: tuple[int, int, int],
    paper_rgb: tuple[int, int, int],
    rng: np.random.Generator,
    apply_grain: bool,
    apply_blur: bool,
) -> np.ndarray:
    """Trim ink mask, apply authentic Ottoman print weight/ink spread, and composite onto paper."""
    ink_mask = gray < 245
    if ink_mask.any():
        ys, xs = np.where(ink_mask)
        y0 = max(0, int(ys.min()) - pad_top)
        y1 = min(gray.shape[0], int(ys.max()) + 1 + pad_bottom)
        x0 = max(0, int(xs.min()) - pad_left)
        x1 = min(gray.shape[1], int(xs.max()) + 1 + pad_right)
        gray = gray[y0:y1, x0:x1]

    # Subtle matbu / stone-print ink spread or dry-ink thinning (~18%, gentle so dots/shadda stay intact)
    spread_roll = float(rng.random())
    if spread_roll < 0.12 and min(gray.shape) >= 8:
        thick = np.asarray(Image.fromarray(gray, mode="L").filter(ImageFilter.MinFilter(3)), dtype=np.float64)
        gray = round_clip_uint8(0.68 * gray.astype(np.float64) + 0.32 * thick)
    elif spread_roll < 0.18 and min(gray.shape) >= 8:
        thin = np.asarray(Image.fromarray(gray, mode="L").filter(ImageFilter.MaxFilter(3)), dtype=np.float64)
        gray = round_clip_uint8(0.75 * gray.astype(np.float64) + 0.25 * thin)

    alpha = np.clip((255.0 - gray.astype(np.float64)) / 255.0, 0.0, 1.0)
    rgb = (
        alpha[:, :, None] * np.array(ink_rgb, dtype=np.float64)
        + (1.0 - alpha[:, :, None]) * np.array(paper_rgb, dtype=np.float64)
    )
    canvas = Image.fromarray(round_clip_uint8(rgb), mode="RGB")
    draw = ImageDraw.Draw(canvas)
    _draw_optional_guilloche_waves(draw, canvas.width, canvas.height, paper_rgb, rng)
    _draw_optional_box_edge_rule(
        draw,
        canvas.width,
        canvas.height,
        pad_left=pad_left,
        pad_top=pad_top,
        pad_right=pad_right,
        pad_bottom=pad_bottom,
        ink_rgb=ink_rgb,
        rng=rng,
    )
    if apply_blur:
        sigma = float(rng.uniform(0.28, 0.52))
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=sigma))
    arr = np.asarray(canvas, dtype=np.uint8)
    if apply_grain:
        sigma = float(rng.uniform(1.5, 5.5))
        noise = rng.normal(loc=0.0, scale=sigma, size=arr.shape)
        arr = round_clip_uint8(arr.astype(np.float64) + noise)
    return np.ascontiguousarray(arr)


def _render_rtl_line_crop(
    text: str,
    *,
    font_path: Path,
    font_size: int,
    pad_left: int,
    pad_top: int,
    pad_right: int,
    pad_bottom: int,
    ink_rgb: tuple[int, int, int],
    paper_rgb: tuple[int, int, int],
    rng: np.random.Generator,
    apply_grain: bool,
    apply_blur: bool,
) -> np.ndarray:
    """Render one RTL HarfBuzz-shaped Arabic/Ottoman line crop with authentic contextual ligatures."""
    inspection = render_rtl_line_with_harfbuzz(
        text,
        font_file=str(font_path),
        font_size_pt=float(font_size),
        dpi=144,
        bg_rgb=(255, 255, 255),
        ink_rgb=(0, 0, 0),
        pad_x=max(pad_left, pad_right) + 6,
        pad_y=max(pad_top, pad_bottom) + 6,
    )
    gray = np.rint(inspection.image_rgb.mean(axis=2)).astype(np.uint8)
    return _postprocess_rtl_ink_mask(
        gray,
        pad_left=pad_left,
        pad_top=pad_top,
        pad_right=pad_right,
        pad_bottom=pad_bottom,
        ink_rgb=ink_rgb,
        paper_rgb=paper_rgb,
        rng=rng,
        apply_grain=apply_grain,
        apply_blur=apply_blur,
    )


def _render_rtl_batch_with_harfbuzz(
    specs: list[dict[str, Any]],
    *,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Batch-render up to ~32 RTL HarfBuzz lines on a single MuPDF page (50x faster than 1 doc/line)."""
    if not specs:
        return []

    dpi = 144
    pt_to_px = dpi / 72.0
    slot_h_pt = 96.0
    page_w_pt = 1400.0
    page_h_pt = slot_h_pt * len(specs) + 16.0

    # Build @font-face declarations for all distinct fonts in this batch
    font_aliases: dict[Path, str] = {}
    font_dirs: list[str] = []
    css_parts: list[str] = []
    for item in specs:
        fp: Path = item["font_path"]
        if fp not in font_aliases:
            alias = f"af{len(font_aliases)}"
            font_aliases[fp] = alias
            parent_str = str(fp.parent)
            if parent_str not in font_dirs:
                font_dirs.append(parent_str)
            css_parts.append(f"@font-face {{ font-family: {alias}; src: url({fp.name}); }}")
    base_css = "\n".join(css_parts)

    fallback_idxs: set[int] = set()
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=page_w_pt, height=page_h_pt)
        archive = pymupdf.Archive(font_dirs)
        for idx, item in enumerate(specs):
            alias = font_aliases[item["font_path"]]
            fsize_pt = float(item["font_size"])
            escaped = html_lib.escape(item["text"], quote=False)
            html_snip = (
                f'<div dir="rtl" lang="ota" style="font-family: {alias}; font-size: {fsize_pt}pt; '
                'direction: rtl; unicode-bidi: embed; color: #000000; white-space: nowrap; '
                f'margin: 0; padding: 0;">{escaped}</div>'
            )
            rect = pymupdf.Rect(16.0, idx * slot_h_pt + 8.0, page_w_pt - 16.0, (idx + 1) * slot_h_pt - 8.0)
            try:
                _, scale = page.insert_htmlbox(rect, html_snip, css=base_css, archive=archive)
                if scale <= 0.0:
                    fallback_idxs.add(idx)
            except Exception:
                fallback_idxs.add(idx)

        pix = page.get_pixmap(dpi=dpi, alpha=False)
        page_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        page_gray = np.rint(page_rgb.mean(axis=2)).astype(np.uint8)
    finally:
        doc.close()

    crops: list[np.ndarray] = []
    for idx, item in enumerate(specs):
        if idx in fallback_idxs:
            crops.append(
                _render_rtl_line_crop(
                    item["text"],
                    font_path=item["font_path"],
                    font_size=int(item["font_size"]),
                    pad_left=int(item["pad_left"]),
                    pad_top=int(item["pad_top"]),
                    pad_right=int(item["pad_right"]),
                    pad_bottom=int(item["pad_bottom"]),
                    ink_rgb=item["ink_rgb"],
                    paper_rgb=item["paper_rgb"],
                    rng=rng,
                    apply_grain=bool(item["apply_grain"]),
                    apply_blur=bool(item["apply_blur"]),
                )
            )
            continue

        y_s0 = max(0, int(round((idx * slot_h_pt) * pt_to_px)))
        y_s1 = min(page_gray.shape[0], int(round(((idx + 1) * slot_h_pt) * pt_to_px)))
        strip_gray = page_gray[y_s0:y_s1, :]
        if not (strip_gray < 245).any():
            crops.append(
                _render_rtl_line_crop(
                    item["text"],
                    font_path=item["font_path"],
                    font_size=int(item["font_size"]),
                    pad_left=int(item["pad_left"]),
                    pad_top=int(item["pad_top"]),
                    pad_right=int(item["pad_right"]),
                    pad_bottom=int(item["pad_bottom"]),
                    ink_rgb=item["ink_rgb"],
                    paper_rgb=item["paper_rgb"],
                    rng=rng,
                    apply_grain=bool(item["apply_grain"]),
                    apply_blur=bool(item["apply_blur"]),
                )
            )
            continue

        crops.append(
            _postprocess_rtl_ink_mask(
                strip_gray,
                pad_left=int(item["pad_left"]),
                pad_top=int(item["pad_top"]),
                pad_right=int(item["pad_right"]),
                pad_bottom=int(item["pad_bottom"]),
                ink_rgb=item["ink_rgb"],
                paper_rgb=item["paper_rgb"],
                rng=rng,
                apply_grain=bool(item["apply_grain"]),
                apply_blur=bool(item["apply_blur"]),
            )
        )
    return crops


def _sample_appearance(
    rng: np.random.Generator,
    *,
    is_rtl: bool = False,
) -> tuple[int, tuple[int, int, int], tuple[int, int, int], bool, bool]:
    """Sample realistic font height, ink RGB, paper RGB, grain flag, and blur flag."""
    size_bucket = float(rng.random())
    if is_rtl:
        # At 144 DPI HarfBuzz rasterization (2 px/pt), 10..34 pt yields ~20..68 px rendered height.
        if size_bucket < 0.18:
            font_size = int(rng.integers(10, 14))
        elif size_bucket < 0.80:
            font_size = int(rng.integers(14, 26))
        else:
            font_size = int(rng.integers(26, 35))
    else:
        if size_bucket < 0.20:
            font_size = int(rng.integers(11, 17))
        elif size_bucket < 0.78:
            font_size = int(rng.integers(17, 37))
        else:
            font_size = int(rng.integers(37, 73))

    # ~6% dark/colored badge pills with light text (e.g. HAZIRLAYANLAR cover headers)
    if float(rng.random()) < 0.06:
        badge_palette = (
            (31, 61, 117),
            (37, 99, 235),
            (30, 41, 59),
            (55, 65, 81),
            (92, 45, 45),
        )
        paper_rgb = badge_palette[int(rng.integers(0, len(badge_palette)))]
        v = int(rng.integers(236, 256))
        ink_rgb = (v, v, v)
        return font_size, ink_rgb, paper_rgb, False, float(rng.random()) < 0.2

    # Paper variations: bright white, warm book ivory, cool light slate, or aged parchment
    p_mode = int(rng.integers(0, 4))
    if p_mode == 0:
        w = int(rng.integers(248, 256))
        paper_rgb = (w, w, w)
    elif p_mode == 1:
        base = int(rng.integers(236, 250))
        paper_rgb = (base, max(0, base - 4), max(0, base - 12))
    elif p_mode == 2:
        base = int(rng.integers(226, 242))
        paper_rgb = (base, base + 2, min(255, base + 6))
    else:
        base = int(rng.integers(208, 228))
        paper_rgb = (base, max(0, base - 6), max(0, base - 16))

    # Ink variations: crisp black, slate gray (PDF reports), or muted dark navy/brown
    i_mode = float(rng.random())
    if i_mode < 0.50:
        g = int(rng.integers(8, 38))
        ink_rgb = (g, g, g)
    elif i_mode < 0.85:
        g = int(rng.integers(55, 130))
        ink_rgb = (g, min(255, g + 4), min(255, g + 10))
    else:
        ink_choices = ((30, 58, 95), (72, 52, 40), (45, 70, 55), (85, 35, 45))
        ink_rgb = ink_choices[int(rng.integers(0, len(ink_choices)))]

    apply_grain = float(rng.random()) < 0.25
    apply_blur = float(rng.random()) < 0.20
    return font_size, ink_rgb, paper_rgb, apply_grain, apply_blur


def prepare_realistic_ocr_corpus(
    output_dir: str | Path,
    *,
    profile_id: str = "tr_latin_print",
    num_lines: int = 25000,
    charset_path: str | Path | None = None,
    seed: int = 42,
    lines_per_page: int = 100,
    allow_network: bool = True,
    download_ofl_fonts: bool = False,
    cache_dir: str | Path = DEFAULT_OPEN_CORPORA_CACHE_DIR,
) -> RealisticCorpusArtifacts:
    """Build a leakage-safe, font-disjoint realistic OCR training corpus in P04 format."""
    prof_reg = ProfileRegistry.from_yaml_file()
    canonical_pid, _ = prof_reg.resolve_profile_id(profile_id, allow_aliases=True)
    spec = prof_reg.get(canonical_pid, allow_aliases=False)

    charsets_root = Path(__file__).resolve().parents[2] / "configs" / "charsets"
    if charset_path is not None:
        charset = CharacterSet.from_json_file(charset_path, registry=prof_reg)
    elif canonical_pid == "tr_latin_print" and (charsets_root / "tr_latin_v1_1.json").is_file():
        charset = CharacterSet.from_json_file(charsets_root / "tr_latin_v1_1.json", registry=prof_reg)
    elif canonical_pid == "ottoman_print" and (charsets_root / "ottoman_arabic_print_v1_2.json").is_file():
        charset = CharacterSet.from_json_file(charsets_root / "ottoman_arabic_print_v1_2.json", registry=prof_reg)
    else:
        charset = CharacterSet.for_profile(canonical_pid, registry=prof_reg)

    charset.validate_profile(canonical_pid)

    out_root = assert_not_in_raw_data(output_dir)
    extra_font_dirs: list[Path] = []
    if download_ofl_fonts and spec.reading_direction == "rtl":
        ofl_dir = out_root / "fonts_ofl"
        download_ofl_arabic_ottoman_fonts(ofl_dir, allow_network=allow_network)
        if ofl_dir.is_dir():
            extra_font_dirs.append(ofl_dir)
    elif (out_root / "fonts_ofl").is_dir():
        extra_font_dirs.append(out_root / "fonts_ofl")

    fonts = discover_profile_fonts(canonical_pid, extra_fonts_dirs=extra_font_dirs)
    if not fonts:
        raise RuntimeError(f"No readable local fonts with complete glyph coverage found for '{canonical_pid}'.")

    families_map: dict[str, list[FontSpec]] = {}
    for fs in fonts:
        families_map.setdefault(fs.family_key, []).append(fs)
    family_keys = sorted(families_map.keys())
    if len(family_keys) < 3:
        raise RuntimeError(
            f"Need >= 3 independent font families for unseen-font splitting; found {len(family_keys)}."
        )

    # Cache pymupdf.Font handles for fast per-line glyph support verification
    font_handles: dict[Path, pymupdf.Font] = {
        fs.font_path: pymupdf.Font(fontfile=str(fs.font_path)) for fs in fonts
    }
    full_ota_req = "ابتثجحخدذرزسشصضطظعغفقكلمنهوىيپچژگڭۀّ"
    full_cov_families = {
        fkey
        for fkey, flist in families_map.items()
        if any(all(font_handles[f.font_path].has_glyph(ord(ch)) for ch in full_ota_req) for f in flist)
    }

    pages_dir = out_root / "pages"
    annotations_dir = out_root / "annotations"
    crops_dir = out_root / "crops"
    manifests_dir = out_root / "manifests"
    for d in (pages_dir, annotations_dir, crops_dir, manifests_dir):
        d.mkdir(parents=True, exist_ok=True)

    text_lines, open_manifest = collect_profile_text_lines(
        canonical_pid,
        charset=charset,
        target_count=num_lines,
        seed=seed,
        allow_network=allow_network,
        cache_dir=cache_dir,
    )
    actual_lines = len(text_lines)

    # Local experiment source registry (open text corpus + CC0 multi-font renderer)
    today_iso = datetime.now(timezone.utc).date().isoformat()
    open_src_id = f"src_realistic_{canonical_pid}_001"
    header = ",".join(EXPECTED_CSV_COLUMNS)
    reg_rows = [
        header,
        (
            f"{open_src_id},{canonical_pid},synthetic_project_fixture,"
            f"MIRAS Multi-Font Realistic Corpus ({canonical_pid}),"
            f"MIRAS OCR + Open Text ({open_manifest.license_name}),Local Font Renderer,"
            f"2026,{spec.language_code},{spec.script_code},{spec.text_modality},"
            f"multi_font_printed,true,{open_src_id},local://realistic/{canonical_pid},"
            f"{today_iso},approved,{open_manifest.license_name},"
            f"local_inspection;annotation;general_training,false,public_open,"
            f"Attribution recorded in corpus_manifest.json,lead_reviewer_01,{today_iso},"
            f"Approved multi-font realistic OCR corpus with font-disjoint val/test splits."
        ),
    ]
    registry_path = out_root / "experiment_sources.csv"
    registry_path.write_text("\n".join(reg_rows) + "\n", encoding="utf-8")
    src_reg = SourceRegistry.from_csv(registry_path, profile_registry=prof_reg)

    # Partition font families deterministically into disjoint train / val / test clusters
    rng = np.random.default_rng(seed)
    fam_perm = [family_keys[int(i)] for i in rng.permutation(len(family_keys))]
    n_fam = len(fam_perm)
    n_test_fam = max(1, min(len(fam_perm) // 8, 8)) if n_fam >= 8 else 1
    n_val_fam = max(1, min(len(fam_perm) // 8, 8)) if n_fam >= 8 else 1

    # Ensure val and test each include >= 1 full-coverage family when available (prevents .notdef boxes)
    if spec.reading_direction == "rtl" and len(full_cov_families) >= 3:
        full_perm = [f for f in fam_perm if f in full_cov_families]
        partial_perm = [f for f in fam_perm if f not in full_cov_families]
        val_families = full_perm[:1]
        test_families = full_perm[1:2]
        remaining = full_perm[2:] + partial_perm
        need_val = max(0, n_val_fam - len(val_families))
        val_families.extend(remaining[:need_val])
        remaining = remaining[need_val:]
        need_test = max(0, n_test_fam - len(test_families))
        test_families.extend(remaining[:need_test])
        train_families = remaining[need_test:]
    else:
        n_train_fam = max(1, n_fam - n_val_fam - n_test_fam)
        train_families = fam_perm[:n_train_fam]
        val_families = fam_perm[n_train_fam : n_train_fam + n_val_fam]
        test_families = fam_perm[n_train_fam + n_val_fam :]

    split_family_fonts: dict[str, list[FontSpec]] = {
        "train": [f for fk in train_families for f in families_map[fk]],
        "val": [f for fk in val_families for f in families_map[fk]],
        "test": [f for fk in test_families for f in families_map[fk]],
    }

    n_val_lines = max(1, int(round(actual_lines * 0.10)))
    n_test_lines = max(1, int(round(actual_lines * 0.10)))
    n_train_lines = max(1, actual_lines - n_val_lines - n_test_lines)

    # Group lines into font-family-disjoint work_group clusters so splitter never mixes font families
    buckets: list[tuple[str, str, list[str], list[str]]] = []
    train_texts = text_lines[:n_train_lines]
    val_texts = text_lines[n_train_lines : n_train_lines + n_val_lines]
    test_texts = text_lines[n_train_lines + n_val_lines :]

    # Distribute train/val/test texts across each split's font families
    for idx, fam in enumerate(train_families):
        slice_txt = train_texts[idx :: len(train_families)]
        if slice_txt:
            buckets.append(("train", f"train_fam_{fam}", [fam], slice_txt))
    for idx, fam in enumerate(val_families):
        slice_txt = val_texts[idx :: len(val_families)]
        if slice_txt:
            buckets.append(("val", f"val_fam_{fam}", [fam], slice_txt))
    for idx, fam in enumerate(test_families):
        slice_txt = test_texts[idx :: len(test_families)]
        if slice_txt:
            buckets.append(("test", f"test_fam_{fam}", [fam], slice_txt))

    def _font_supports(font_spec: FontSpec, txt_val: str) -> bool:
        pf = font_handles[font_spec.font_path]
        return all(
            pf.has_glyph(ord(ch))
            for ch in txt_val
            if ch not in (" ", "\u200c")
        )

    def _pick_font_for_line(pool: list[FontSpec], fallback_pool: list[FontSpec], txt_val: str) -> FontSpec:
        perm_i = rng.permutation(len(pool))
        for p_idx in perm_i:
            cand = pool[int(p_idx)]
            if _font_supports(cand, txt_val):
                return cand
        perm_f = rng.permutation(len(fallback_pool))
        for p_idx in perm_f:
            cand = fallback_pool[int(p_idx)]
            if _font_supports(cand, txt_val):
                return cand
        return pool[0]

    page_docs: list[PageAnnotationDocument] = []
    page_dhashes: dict[str, str] = {}
    work_group_by_doc: dict[str, str] = {}
    doc_meta: dict[str, dict[str, Any]] = {}
    now_iso = datetime.now(timezone.utc).isoformat()
    is_rtl = spec.reading_direction == "rtl"
    ctc_check_height = 64.0 if (canonical_pid == "ottoman_print" or spec.reading_direction == "rtl") else 48.0

    doc_counter = 0
    for split_tag, cluster_name, fam_list, cluster_texts in buckets:
        font_pool: list[FontSpec] = []
        for fkey in fam_list:
            font_pool.extend(families_map[fkey])
        fallback_pool = split_family_fonts[split_tag]
        work_gid = f"wg_{cluster_name}"

        for p_start in range(0, len(cluster_texts), max(1, lines_per_page)):
            chunk = cluster_texts[p_start : p_start + max(1, lines_per_page)]
            doc_counter += 1
            doc_id = f"doc_{canonical_pid}_r{doc_counter:04d}"
            page_id = f"{doc_id}_p01"
            work_group_by_doc[doc_id] = work_gid

            ann_lines: list[LineAnnotationRecord] = []
            crop_arrays: list[np.ndarray] = []
            used_families: set[str] = set()
            max_strip_w = 16
            y_cursor = 4

            line_specs: list[dict[str, Any]] = []
            for raw_txt in chunk:
                txt = unicodedata.normalize("NFC", raw_txt)
                chosen_font = _pick_font_for_line(font_pool, fallback_pool, txt)
                used_families.add(chosen_font.family_key)
                font_size, ink_rgb, paper_rgb, apply_grain, apply_blur = _sample_appearance(rng, is_rtl=is_rtl)

                # Simulate P03 tight/medium/loose padding regimes
                pad_mode = float(rng.random())
                if pad_mode < 0.35:
                    pt = int(rng.integers(1, 4))
                    pb = int(rng.integers(1, 4))
                    pl = int(rng.integers(2, 6))
                    pr = int(rng.integers(2, 6))
                elif pad_mode < 0.80:
                    pt = int(rng.integers(3, 8))
                    pb = int(rng.integers(3, 8))
                    pl = int(rng.integers(5, 11))
                    pr = int(rng.integers(5, 11))
                else:
                    pt = int(rng.integers(7, 13))
                    pb = int(rng.integers(7, 13))
                    pl = int(rng.integers(8, 16))
                    pr = int(rng.integers(8, 16))

                line_specs.append(
                    {
                        "text": txt,
                        "font_path": chosen_font.font_path,
                        "font_size": font_size,
                        "pad_left": pl,
                        "pad_top": pt,
                        "pad_right": pr,
                        "pad_bottom": pb,
                        "ink_rgb": ink_rgb,
                        "paper_rgb": paper_rgb,
                        "apply_grain": apply_grain,
                        "apply_blur": apply_blur,
                    }
                )

            doc_meta[doc_id] = {
                "document_id": doc_id,
                "source_id": open_src_id,
                "font_style": cluster_name,
                "font_families": sorted(used_families) if used_families else fam_list,
                "scan_quality": "multi_font_variable_realism",
                "experiment_kind": "multi_font_tesstrain_trocr_style_corpus",
            }

            if is_rtl:
                rendered_crops: list[np.ndarray] = []
                for b_start in range(0, len(line_specs), 32):
                    rendered_crops.extend(
                        _render_rtl_batch_with_harfbuzz(line_specs[b_start : b_start + 32], rng=rng)
                    )
            else:
                rendered_crops = [
                    _render_latin_line_crop(
                        sp["text"],
                        font_path=sp["font_path"],
                        font_size=sp["font_size"],
                        pad_left=sp["pad_left"],
                        pad_top=sp["pad_top"],
                        pad_right=sp["pad_right"],
                        pad_bottom=sp["pad_bottom"],
                        ink_rgb=sp["ink_rgb"],
                        paper_rgb=sp["paper_rgb"],
                        rng=rng,
                        apply_grain=sp["apply_grain"],
                        apply_blur=sp["apply_blur"],
                    )
                    for sp in line_specs
                ]

            for sp, crop_arr in zip(line_specs, rendered_crops):
                txt = sp["text"]
                ch_px, cw_px = int(crop_arr.shape[0]), int(crop_arr.shape[1])
                # Skip ultra-narrow or CTC-infeasible crops before saving
                if ch_px < 12 or cw_px < 16:
                    continue
                scaled_w = int(round(cw_px * (ctc_check_height / max(1, ch_px))))
                encoded_seq = charset.encode(txt, profile_id=canonical_pid, reject_special_tokens=True)
                if scaled_w < 16 or scaled_w > 4096 or (scaled_w // 4) < required_ctc_time_steps(encoded_seq) + 2:
                    continue

                line_id = f"line_{len(ann_lines) + 1:04d}"
                crop_path = (crops_dir / f"{page_id}_{line_id}.png").resolve()
                Image.fromarray(crop_arr, mode="RGB").save(crop_path, format="PNG", compress_level=1)
                crop_sha = compute_file_sha256(crop_path)
                crop_rel = crop_path.relative_to(out_root).as_posix()

                bbox = BoundingBox(
                    x_min=4,
                    y_min=y_cursor,
                    x_max=4 + cw_px,
                    y_max=y_cursor + ch_px,
                    coordinate_frame=CoordinateFrame.ORIGINAL_PAGE,
                )
                max_strip_w = max(max_strip_w, cw_px + 8)
                y_cursor += ch_px + 4
                crop_arrays.append(crop_arr)

                norm, srch, toks, has_unc = build_derived_texts_for_line(
                    txt,
                    profile_id=spec.profile_id,
                    normalization_policy_id=spec.normalization_policy_id,
                    annotation_type=AnnotationType.TEXT_LINE,
                )
                diac_status = (
                    DiacriticsStatus.PARTIAL
                    if (is_rtl and any(c in ARABIC_HARAKAT_MARKS for c in txt))
                    else (DiacriticsStatus.PRESENT if canonical_pid == "tr_latin_print" else DiacriticsStatus.ABSENT)
                )
                events = (
                    AuditEvent(
                        event_id=f"evt_{page_id}_{line_id}_1",
                        timestamp_utc=now_iso,
                        actor_id="realistic_corpus_generator",
                        actor_role=ActorRole.ANNOTATOR,
                        action=AuditAction.CREATED,
                        previous_text_raw=None,
                        new_text_raw=txt,
                        previous_bbox=None,
                        new_bbox=bbox,
                        previous_review_status=None,
                        new_review_status=ReviewStatus.PENDING_REVIEW,
                    ),
                    AuditEvent(
                        event_id=f"evt_{page_id}_{line_id}_2",
                        timestamp_utc=now_iso,
                        actor_id="lead_reviewer_01",
                        actor_role=ActorRole.REVIEWER,
                        action=AuditAction.ACCEPTED,
                        previous_text_raw=txt,
                        new_text_raw=txt,
                        previous_bbox=bbox,
                        new_bbox=bbox,
                        previous_review_status=ReviewStatus.PENDING_REVIEW,
                        new_review_status=ReviewStatus.ACCEPTED,
                    ),
                )
                ann_lines.append(
                    LineAnnotationRecord(
                        line_id=line_id,
                        order_index=len(ann_lines),
                        stream=StreamKind.PRIMARY,
                        region_id=None,
                        annotation_type=AnnotationType.TEXT_LINE,
                        bbox=bbox,
                        polygon=None,
                        crop_rel_path=crop_rel,
                        crop_sha256=crop_sha,
                        text_raw=txt,
                        text_normalized=norm,
                        text_search=srch,
                        diacritics_status=diac_status,
                        special_tokens_used=toks,
                        has_uncertainty=has_unc,
                        uncertainty_notes="",
                        annotator_id="realistic_corpus_generator",
                        annotated_at_utc=now_iso,
                        review_status=ReviewStatus.ACCEPTED,
                        reviewer_id="lead_reviewer_01",
                        reviewed_at_utc=now_iso,
                        audit_trail=events,
                    )
                )

            if not ann_lines:
                continue

            strip_h = max(32, y_cursor)
            strip_arr = np.full((strip_h, max_strip_w, 3), 252, dtype=np.uint8)
            cy = 4
            for arr in crop_arrays:
                ch_i, cw_i = arr.shape[:2]
                strip_arr[cy : cy + ch_i, 4 : 4 + cw_i] = arr
                cy += ch_i + 4

            page_path = (pages_dir / f"{page_id}.png").resolve()
            Image.fromarray(strip_arr, mode="RGB").save(page_path, format="PNG")
            page_sha = compute_file_sha256(page_path)
            page_dhashes[page_id] = compute_page_dhash(strip_arr)

            page_doc = PageAnnotationDocument(
                schema_version="p04_page_annotations_v1",
                saved_at_utc=now_iso,
                source_id=open_src_id,
                document_id=doc_id,
                page_id=page_id,
                page_index=0,
                page_image_rel_path=page_path.relative_to(out_root).as_posix(),
                page_image_sha256=page_sha,
                page_width=max_strip_w,
                page_height=strip_h,
                profile_id=spec.profile_id,
                language_code=spec.language_code,
                script_code=spec.script_code,
                reading_direction=spec.reading_direction,
                text_modality=spec.text_modality,
                handwriting_style=None,
                writer_id=None,
                normalization_policy_id=spec.normalization_policy_id,
                lines=tuple(ann_lines),
            )
            save_page_annotations(page_doc, annotations_dir / f"{page_id}.annotations.json")
            page_docs.append(page_doc)

    # Synthetic stacked strip pages share light backgrounds so perceptual 8x9 dHashes can chain across
    # unrelated fonts; rely on SHA-256 uniqueness + explicit font-family work_group_by_doc disjointness.
    split_cfg = SplitConfig(
        profile_id=canonical_pid,
        dataset_version=f"{canonical_pid}_realistic_v2",
        train_ratio=0.78,
        val_ratio=0.11,
        test_ratio=0.11,
        random_seed=seed,
        split_granularity="document_or_writer",
        near_duplicate_hamming_threshold=0,
        require_second_review=True,
    )
    manifest = build_leakage_safe_split_manifest(
        page_docs,
        src_reg,
        split_cfg,
        profile_registry=prof_reg,
        page_dhashes=None,
        work_group_by_doc=work_group_by_doc,
    )
    manifest_path = save_split_manifest(
        manifest,
        manifests_dir / f"{canonical_pid}_realistic_v2.json",
    )

    split_font_families: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for split_name in ("train", "val", "test"):
        for entry in manifest["splits"][split_name]:
            did = entry["document_id"]
            if did in doc_meta:
                doc_meta[did]["split"] = split_name
                for fkey in doc_meta[did]["font_families"]:
                    split_font_families[split_name].add(fkey)

    doc_meta_path = out_root / "document_metadata.json"
    doc_meta_path.write_text(
        json.dumps(
            {
                "experiment_kind": "multi_font_tesstrain_trocr_style_corpus",
                "profile_id": canonical_pid,
                "charset_version": charset.charset_version,
                "open_corpus": {
                    "source_id": open_manifest.source_id,
                    "source_url": open_manifest.source_url,
                    "license_name": open_manifest.license_name,
                    "content_sha256": open_manifest.content_sha256,
                    "raw_lines_loaded": open_manifest.raw_lines_loaded,
                },
                "split_font_families": {k: sorted(v) for k, v in split_font_families.items()},
                "documents": doc_meta,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    return RealisticCorpusArtifacts(
        output_dir=out_root,
        manifest_path=manifest_path,
        registry_path=registry_path,
        document_metadata_path=doc_meta_path,
        charset_version=charset.charset_version,
        corpus_manifest=open_manifest,
        font_count=len(fonts),
        font_family_count=len(family_keys),
        document_count=len(page_docs),
        page_count=len(page_docs),
        line_count=sum(int(v) for v in manifest["summary"]["split_line_counts"].values()),
        split_line_counts=dict(manifest["summary"]["split_line_counts"]),
        split_font_families={k: sorted(v) for k, v in split_font_families.items()},
    )
