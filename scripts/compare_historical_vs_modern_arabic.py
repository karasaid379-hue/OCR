"""Controlled comparison CLI: ar_historical_print vs. ar_modern_print on held-out historical lines."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.ar_historical_synthetic_corpus import (  # noqa: E402
    prepare_ar_historical_synthetic_experiment,
)
from src.evaluation.historical_comparison import (  # noqa: E402
    run_controlled_historical_vs_modern_comparison,
)
from src.model import (  # noqa: E402
    DEFAULT_MODELS_DIR,
    CharacterSet,
    CRNNModelConfig,
    CRNNRecognizer,
    save_model_checkpoint,
)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    return torch.device("cpu")


def run_self_test() -> int:
    """Run controlled comparison self-test on tiny random historical & modern checkpoints."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        exp_dir = tmp_dir / "hist_exp"
        art = prepare_ar_historical_synthetic_experiment(
            exp_dir, num_documents=4, pages_per_document=1, lines_per_page=4, seed=42
        )
        hist_cs = CharacterSet.for_profile("ar_historical_print")
        hist_cfg = CRNNModelConfig.from_template_and_charset(
            DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", hist_cs
        )
        hist_ckpt = tmp_dir / "hist_tiny.pt"
        save_model_checkpoint(hist_ckpt, model=CRNNRecognizer(hist_cfg), charset=hist_cs)

        mod_cs = CharacterSet.for_profile("ar_modern_print")
        mod_cfg = CRNNModelConfig.from_template_and_charset(
            DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", mod_cs
        )
        mod_ckpt = tmp_dir / "mod_tiny.pt"
        save_model_checkpoint(mod_ckpt, model=CRNNRecognizer(mod_cfg), charset=mod_cs)

        rep_dir = tmp_dir / "comparison"
        report = run_controlled_historical_vs_modern_comparison(
            historical_checkpoint=hist_ckpt,
            modern_checkpoint=mod_ckpt,
            historical_manifest=art.manifest_path,
            data_root=exp_dir,
            document_metadata_path=art.document_metadata_path,
            split_name="test",
            device=torch.device("cpu"),
            output_dir=rep_dir,
        )
        assert (rep_dir / "controlled_comparison_report.json").exists()
        assert (rep_dir / "controlled_comparison_report.md").exists()
        assert (rep_dir / "controlled_comparison_rtl_preview.html").exists()
        assert report["evaluated_line_count"] >= 4
    print("[PASS] Phase P08 controlled historical-vs-modern Arabic comparison self-test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Run controlled comparison between ar_historical_print and ar_modern_print on held-out historical lines."
    )
    parser.add_argument("--historical-checkpoint", type=Path, help="Path to trained ar_historical_print .pt checkpoint.")
    parser.add_argument("--modern-checkpoint", type=Path, help="Path to trained ar_modern_print .pt checkpoint.")
    parser.add_argument("--historical-manifest", type=Path, help="Path to ar_historical_print split manifest JSON.")
    parser.add_argument("--data-root", type=Path, default=None, help="Base directory for manifest relative paths.")
    parser.add_argument("--document-metadata", type=Path, default=None, help="Historical document metadata JSON.")
    parser.add_argument("--split", choices=("val", "test"), default="test", help="Split to evaluate.")
    parser.add_argument("--historical-recipe", type=str, default="no_preprocessing")
    parser.add_argument("--modern-recipe", type=str, default="no_preprocessing")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/p08_ar_historical_experiment/reports/controlled_comparison"),
    )
    parser.add_argument("--allow-page-split", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-test and exit.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.historical_checkpoint or not args.modern_checkpoint or not args.historical_manifest:
        parser.error(
            "--historical-checkpoint, --modern-checkpoint, and --historical-manifest are required unless --self-test is passed."
        )

    device = _resolve_device(args.device)
    report = run_controlled_historical_vs_modern_comparison(
        historical_checkpoint=args.historical_checkpoint,
        modern_checkpoint=args.modern_checkpoint,
        historical_manifest=args.historical_manifest,
        data_root=args.data_root,
        document_metadata_path=args.document_metadata,
        split_name=args.split,
        historical_recipe=args.historical_recipe,
        modern_recipe=args.modern_recipe,
        device=device,
        output_dir=args.output_dir,
        allow_page_split=args.allow_page_split,
    )
    h_raw = report["models"]["ar_historical_print"]["evaluation"]["overall"]["raw"]
    m_raw = report["models"]["ar_modern_print"]["evaluation"]["overall"]["raw"]
    print(
        f"[DONE] Controlled comparison ({args.split}, {report['evaluated_line_count']} lines) | "
        f"ar_historical_print raw_CER={h_raw['micro_cer']:.4f} raw_WER={h_raw['micro_wer']:.4f} | "
        f"ar_modern_print raw_CER={m_raw['micro_cer']:.4f} raw_WER={m_raw['micro_wer']:.4f}"
    )
    print(f"Reports saved under: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
