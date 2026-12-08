"""CLI to generate the labeled small synthetic Turkish experiment and P04 split manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.tr_synthetic_corpus import prepare_tr_synthetic_experiment  # noqa: E402


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def run_self_test() -> int:
    """Build a minimal 4-document synthetic experiment in a temp dir and verify manifest splits."""
    with tempfile.TemporaryDirectory() as tmp:
        art = prepare_tr_synthetic_experiment(
            Path(tmp) / "synth_exp",
            num_documents=4,
            pages_per_document=1,
            lines_per_page=4,
            seed=42,
        )
        assert art.manifest_path.exists()
        manifest = json.loads(art.manifest_path.read_text(encoding="utf-8"))
        assert manifest["profile_id"] == "tr_latin_print"
        assert manifest["summary"]["total_excluded_records"] >= 1
        assert sum(art.split_line_counts.values()) == 16
    print("[PASS] Phase P06 synthetic experiment builder self-test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description=(
            "Generate a clearly labeled synthetic multi-document tr_latin_print dataset and "
            "leakage-safe P04 split manifest (NOT a replacement for real archival scans)."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/p06_tr_latin_experiment"),
        help="Output directory outside data/raw/.",
    )
    parser.add_argument("--num-documents", type=int, default=12, help="Number of synthetic documents.")
    parser.add_argument("--pages-per-document", type=int, default=2, help="Pages per document.")
    parser.add_argument("--lines-per-page", type=int, default=8, help="Lines per page.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--self-test", action="store_true", help="Run self-test and exit.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    art = prepare_tr_synthetic_experiment(
        args.output_dir,
        num_documents=args.num_documents,
        pages_per_document=args.pages_per_document,
        lines_per_page=args.lines_per_page,
        seed=args.seed,
    )
    print(f"Synthetic experiment created under: {art.output_dir}")
    print(f"Manifest path    : {art.manifest_path}")
    print(f"Document metadata: {art.document_metadata_path}")
    print(f"Counts           : {art.document_count} docs, {art.page_count} pages, {art.line_count} lines")
    print(f"Split line counts: {art.split_line_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
