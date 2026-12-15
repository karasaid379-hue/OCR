"""CLI to generate the explicitly labeled synthetic Arabic HTR pipeline-validation corpus (P11)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.ar_htr_synthetic_corpus import prepare_ar_htr_synthetic_experiment  # noqa: E402
from src.datasets.validation import validate_split_manifest_for_training  # noqa: E402
from src.model import DEFAULT_MODELS_DIR, CharacterSet, CRNNModelConfig  # noqa: E402


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def run_self_test() -> int:
    """Build a small multi-style synthetic Arabic HTR corpus and verify 0 clipped crops & writer-disjointness."""
    with tempfile.TemporaryDirectory() as tmp:
        exp_dir = Path(tmp) / "ar_htr_synth"
        art = prepare_ar_htr_synthetic_experiment(
            exp_dir,
            num_writers=7,
            docs_per_writer=1,
            pages_per_document=1,
            lines_per_page=6,
            seed=42,
        )
        assert art.clipped_crop_count == 0
        charset = CharacterSet.for_profile("ar_handwritten")
        mcfg = CRNNModelConfig.from_template_and_charset(
            DEFAULT_MODELS_DIR / "crnn_base_v1.json", charset
        )
        report, _ = validate_split_manifest_for_training(
            art.manifest_path,
            data_root=exp_dir,
            expected_profile_id="ar_handwritten",
            charset=charset,
            model_config=mcfg,
            document_metadata_path=art.document_metadata_path,
        )
        assert report.total_lines == 42
        assert report.excluded_records_count >= 6
        assert report.ar_htr_metadata_summary["style_support_matrix"]["ar_thuluth"]["support_label"] == "unsupported"
        assert report.ar_htr_metadata_summary["style_support_matrix"]["ar_ruqah"]["support_label"] == "experimental"
    print("[PASS] Phase P11 synthetic Arabic HTR experiment generator self-test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Prepare a labeled synthetic Arabic HTR pipeline-validation corpus (P11)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/p11_ar_handwritten_experiment"),
        help="Output directory outside data/raw/.",
    )
    parser.add_argument("--num-writers", type=int, default=15)
    parser.add_argument("--docs-per-writer", type=int, default=2)
    parser.add_argument("--pages-per-document", type=int, default=2)
    parser.add_argument("--lines-per-page", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    art = prepare_ar_htr_synthetic_experiment(
        args.output_dir,
        num_writers=args.num_writers,
        docs_per_writer=args.docs_per_writer,
        pages_per_document=args.pages_per_document,
        lines_per_page=args.lines_per_page,
        seed=args.seed,
    )
    print(f"[DONE] Synthetic Arabic HTR corpus ready under: {art.output_dir}")
    print(f"  Writers / Docs / Pages / Lines : {art.writer_count} / {art.document_count} / {art.page_count} / {art.line_count}")
    print(f"  Split line counts              : {art.split_line_counts}")
    print(f"  Clipped vertical crop count    : {art.clipped_crop_count}")
    print(f"  Manifest                       : {art.manifest_path}")
    print(f"  Writer Split Audit             : {art.writer_split_audit_path}")
    print(f"  Document Metadata              : {art.document_metadata_path}")
    print(f"  Line Sidecar Metadata          : {art.line_metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
