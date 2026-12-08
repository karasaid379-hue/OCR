"""CLI to generate the explicitly labeled synthetic pseudo-handwriting Ottoman HTR corpus (P10)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.ottoman_htr_synthetic_corpus import (  # noqa: E402
    prepare_ottoman_htr_synthetic_experiment,
)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def run_self_test() -> int:
    """Build a small 4-writer synthetic pseudo-handwriting corpus in a temp directory."""
    with tempfile.TemporaryDirectory() as tmp:
        art = prepare_ottoman_htr_synthetic_experiment(
            Path(tmp) / "ota_htr_exp",
            num_writers=4,
            docs_per_writer=1,
            pages_per_document=1,
            lines_per_page=4,
            seed=42,
        )
        assert art.manifest_path.exists()
        assert art.padded_manifest_path.exists()
        assert art.document_metadata_path.exists()
        assert art.line_metadata_path.exists()
        assert art.writer_split_audit_path.exists()
        assert art.line_count == 16
        assert sum(art.split_line_counts.values()) == 16
    print("[PASS] Phase P10 synthetic pseudo-handwriting corpus builder self-test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description=(
            "Build an explicitly labeled synthetic pseudo-handwriting Ottoman corpus (P10) "
            "strictly for pipeline, writer-disjoint split, and ablation validation."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/p10_ottoman_htr_experiment"),
        help="Destination outside data/raw/.",
    )
    parser.add_argument("--num-writers", type=int, default=12)
    parser.add_argument("--docs-per-writer", type=int, default=2)
    parser.add_argument("--pages-per-document", type=int, default=2)
    parser.add_argument("--lines-per-page", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    art = prepare_ottoman_htr_synthetic_experiment(
        args.output_dir,
        num_writers=args.num_writers,
        docs_per_writer=args.docs_per_writer,
        pages_per_document=args.pages_per_document,
        lines_per_page=args.lines_per_page,
        seed=args.seed,
    )
    print(
        f"[DONE] Synthetic pseudo-handwriting corpus ready (PIPELINE VALIDATION ONLY) | "
        f"writers={art.writer_count} | docs={art.document_count} | pages={art.page_count} | "
        f"lines={art.line_count} | splits={art.split_line_counts}"
    )
    print(f"Manifest          : {art.manifest_path}")
    print(f"Padded manifest   : {art.padded_manifest_path}")
    print(f"Writer audit      : {art.writer_split_audit_path}")
    print(f"Document metadata : {art.document_metadata_path}")
    print(f"Line metadata     : {art.line_metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
