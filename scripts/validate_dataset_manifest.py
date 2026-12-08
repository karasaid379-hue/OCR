"""CLI to validate a P04 split manifest against profile, charset, image, and CTC rules."""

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
from src.datasets.validation import (  # noqa: E402
    render_dataset_validation_markdown,
    validate_split_manifest_for_training,
)
from src.model import DEFAULT_MODELS_DIR, CharacterSet, CRNNModelConfig  # noqa: E402


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def run_self_test() -> int:
    """Validate a tiny synthetic manifest and verify JSON + Markdown report output."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "exp"
        art = prepare_tr_synthetic_experiment(
            root, num_documents=4, pages_per_document=1, lines_per_page=4, seed=42
        )
        charset = CharacterSet.for_profile("tr_latin_print")
        mcfg = CRNNModelConfig.from_template_and_charset(
            DEFAULT_MODELS_DIR / "crnn_base_v1.json", charset
        )
        report, splits = validate_split_manifest_for_training(
            art.manifest_path,
            data_root=root,
            expected_profile_id="tr_latin_print",
            charset=charset,
            model_config=mcfg,
        )
        md = render_dataset_validation_markdown(report)
        assert report.total_lines == 16
        assert sum(len(v) for v in splits.values()) == 16
        assert "Dataset Validation Report" in md
    print("[PASS] Phase P06 dataset manifest validator self-test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="Validate a P04 dataset split manifest for P06 training.")
    parser.add_argument("--manifest", type=Path, help="Path to p04_dataset_split_manifest_v1 JSON.")
    parser.add_argument("--data-root", type=Path, default=None, help="Base directory for relative image paths.")
    parser.add_argument("--profile", type=str, default="tr_latin_print", help="Expected profile ID.")
    parser.add_argument(
        "--model-template",
        type=Path,
        default=DEFAULT_MODELS_DIR / "crnn_base_v1.json",
        help="Model config JSON template for height/width/CTC validation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write dataset_validation_report.json and .md.",
    )
    parser.add_argument(
        "--document-metadata",
        type=Path,
        default=None,
        help="Optional historical/Ottoman document metadata JSON (p08_historical_document_metadata_v1 or p09_ottoman_print_document_metadata_v1).",
    )
    parser.add_argument(
        "--allow-page-split",
        action="store_true",
        help="Allow page_prototype_only split granularity instead of strict document_or_writer.",
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-test and exit.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.manifest:
        parser.error("--manifest is required unless --self-test is passed.")

    charset = CharacterSet.for_profile(args.profile)
    mcfg = CRNNModelConfig.from_template_and_charset(args.model_template, charset)
    report, _ = validate_split_manifest_for_training(
        args.manifest,
        data_root=args.data_root,
        expected_profile_id=args.profile,
        charset=charset,
        model_config=mcfg,
        require_document_split=not args.allow_page_split,
        document_metadata_path=args.document_metadata,
    )
    md = render_dataset_validation_markdown(report)

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = args.output_dir / "dataset_validation_report.json"
        md_path = args.output_dir / "dataset_validation_report.md"
        json_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        md_path.write_text(md, encoding="utf-8")
        print(f"Saved JSON report: {json_path}")
        print(f"Saved MD report  : {md_path}")

    print(
        f"[PASS] Manifest validated: profile={report.profile_id} | total_lines={report.total_lines} | "
        f"train={report.split_stats['train']['lines']} val={report.split_stats['val']['lines']} "
        f"test={report.split_stats['test']['lines']} | charset_in_train={report.charset_covered_in_train}/{report.charset_vocab_size}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
