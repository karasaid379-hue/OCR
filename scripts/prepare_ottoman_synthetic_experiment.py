"""CLI to generate the explicitly labeled synthetic Ottoman Turkish printed (matbu) benchmark dataset (P09)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.ottoman_synthetic_corpus import (  # noqa: E402
    prepare_ottoman_synthetic_experiment,
)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def run_self_test() -> int:
    """Build a small 4-doc synthetic Ottoman matbu dataset in a temp directory."""
    with tempfile.TemporaryDirectory() as tmp:
        art = prepare_ottoman_synthetic_experiment(
            Path(tmp) / "ota_exp",
            num_documents=4,
            pages_per_document=1,
            lines_per_page=4,
            seed=42,
        )
        assert art.manifest_path.exists()
        assert art.document_metadata_path.exists()
        assert art.line_count == 16
        assert sum(art.split_line_counts.values()) == 16
    print("[PASS] Phase P09 synthetic Ottoman matbu corpus builder self-test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description=(
            "Build an explicitly labeled synthetic Ottoman Turkish printed (matbu) dataset (P09) "
            "with verified 100%-coverage fonts, period/typeface/pointing metadata, and governance controls."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/p09_ottoman_print_experiment"),
        help="Destination outside data/raw/.",
    )
    parser.add_argument("--num-documents", type=int, default=20)
    parser.add_argument("--pages-per-document", type=int, default=3)
    parser.add_argument("--lines-per-page", type=int, default=9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-test and exit.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    art = prepare_ottoman_synthetic_experiment(
        args.output_dir,
        num_documents=args.num_documents,
        pages_per_document=args.pages_per_document,
        lines_per_page=args.lines_per_page,
        seed=args.seed,
    )
    print(
        f"[DONE] Synthetic Ottoman matbu dataset ready | docs={art.document_count} | "
        f"pages={art.page_count} | lines={art.line_count} | splits={art.split_line_counts}"
    )
    print(f"Manifest          : {art.manifest_path}")
    print(f"Document metadata : {art.document_metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
