"""From-scratch NumPy 64-bit perceptual difference hash (dHash) for near-duplicate page detection."""

from __future__ import annotations

import re

import numpy as np

from src.datasets.exceptions import DatasetGovernanceError
from src.image_processing.grayscale import rgb_to_grayscale
from src.image_processing.models import ImageMode, PreprocessingImage

_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")


def _downsample_gray_8x9(gray_u8: np.ndarray) -> np.ndarray:
    """Downsample a 2D grayscale ``uint8`` array to ``(8, 9)`` float64 via pure NumPy."""
    height, width = gray_u8.shape
    if height < 8 or width < 9:
        # Pure-NumPy bilinear resampling onto an 8x9 grid for very small images.
        ys = np.linspace(0.0, max(0, height - 1), 8, dtype=np.float64)
        xs = np.linspace(0.0, max(0, width - 1), 9, dtype=np.float64)
        y0 = np.floor(ys).astype(np.intp)
        x0 = np.floor(xs).astype(np.intp)
        y1 = np.minimum(y0 + 1, height - 1)
        x1 = np.minimum(x0 + 1, width - 1)
        wy = (ys - y0)[:, None]
        wx = (xs - x0)[None, :]
        arr = gray_u8.astype(np.float64)
        top = (1.0 - wx) * arr[y0[:, None], x0[None, :]] + wx * arr[y0[:, None], x1[None, :]]
        bot = (1.0 - wx) * arr[y1[:, None], x0[None, :]] + wx * arr[y1[:, None], x1[None, :]]
        return (1.0 - wy) * top + wy * bot

    row_edges = np.linspace(0, height, 9, dtype=np.intp)
    col_edges = np.linspace(0, width, 10, dtype=np.intp)
    grid = np.empty((8, 9), dtype=np.float64)
    arr = gray_u8.astype(np.float64)
    for r in range(8):
        r0, r1 = int(row_edges[r]), int(row_edges[r + 1])
        for c in range(9):
            c0, c1 = int(col_edges[c]), int(col_edges[c + 1])
            grid[r, c] = float(np.mean(arr[r0:r1, c0:c1]))
    return grid


def compute_page_dhash(image: np.ndarray | PreprocessingImage) -> str:
    """Compute a deterministic 64-bit horizontal Difference Hash (dHash) as 16 lowercase hex chars.

    Converts RGB/RGBA inputs to 2D grayscale using Phase P02 ``rgb_to_grayscale``,
    downsamples to an ``8 x 9`` grid, and compares adjacent horizontal cells
    ``grid[:, :-1] > grid[:, 1:]`` into 64 bits.
    """
    if isinstance(image, PreprocessingImage):
        if image.mode == ImageMode.GRAY:
            gray_u8 = image.data
        elif image.mode == ImageMode.BINARY:
            gray_u8 = image.data
        else:
            gray_u8 = rgb_to_grayscale(image).data
    elif isinstance(image, np.ndarray):
        if image.ndim == 2:
            if image.dtype != np.uint8:
                raise DatasetGovernanceError(f"Expected uint8 2D image; got {image.dtype}.")
            gray_u8 = image
        elif image.ndim == 3:
            gray_u8 = rgb_to_grayscale(image).data
        else:
            raise DatasetGovernanceError(f"Expected 2D or 3D image array; got ndim={image.ndim}.")
    else:
        raise DatasetGovernanceError(
            f"image must be a numpy.ndarray or PreprocessingImage; got {type(image).__name__}."
        )

    if gray_u8.shape[0] <= 0 or gray_u8.shape[1] <= 0:
        raise DatasetGovernanceError(f"Image must be non-empty; got shape {gray_u8.shape}.")

    grid = _downsample_gray_8x9(gray_u8)
    bits = (grid[:, :-1] > grid[:, 1:]).ravel()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return f"{value:016x}"


def hamming_distance_64(hash_a: str, hash_b: str) -> int:
    """Return the exact bit Hamming distance in ``[0, 64]`` between two 16-char hex dHashes."""
    if not isinstance(hash_a, str) or not _HEX16_RE.match(hash_a):
        raise DatasetGovernanceError(f"Invalid 64-bit hex dHash: {hash_a!r}.")
    if not isinstance(hash_b, str) or not _HEX16_RE.match(hash_b):
        raise DatasetGovernanceError(f"Invalid 64-bit hex dHash: {hash_b!r}.")
    return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()


def find_near_duplicate_pairs(
    page_hashes: dict[str, str],
    *,
    max_hamming_distance: int = 6,
) -> list[tuple[str, str, int]]:
    """Return sorted ``(page_a, page_b, distance)`` pairs whose dHash distance <= threshold."""
    if max_hamming_distance < 0 or max_hamming_distance > 64:
        raise DatasetGovernanceError(
            f"max_hamming_distance must be in [0, 64]; got {max_hamming_distance}."
        )
    keys = sorted(page_hashes)
    pairs: list[tuple[str, str, int]] = []
    for i in range(len(keys)):
        k1 = keys[i]
        h1 = page_hashes[k1]
        for j in range(i + 1, len(keys)):
            k2 = keys[j]
            dist = hamming_distance_64(h1, page_hashes[k2])
            if dist <= max_hamming_distance:
                pairs.append((k1, k2, dist))
    return pairs
