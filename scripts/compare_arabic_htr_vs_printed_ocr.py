"""Controlled comparison CLI: ar_handwritten (P11) vs. ar_modern_print (P07) & ar_historical_print (P08)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.ar_htr_synthetic_corpus import prepare_ar_htr_synthetic_experiment  # noqa: E402
from src.evaluation.arabic_htr_analysis import run_controlled_arabic_htr_vs_printed_comparison  # noqa: E402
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
    """Smoke-test controlled comparison on temporary random checkpoints."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        exp_dir = tmp_dir / "exp"
        art = prepare_ar_htr_synthetic_experiment(
            exp_dir, num_writers=5, docs_per_writer=1, pages_per_document=1, lines_per_page=4, seed=42
        )
        ckpts: dict[str, Path] = {}
        for pid in ("ar_handwritten", "ar_modern_print", "ar_historical_print"):
            cs = CharacterSet.for_profile(pid)
            mcfg = CRNNModelConfig.from_template_and_charset(
                DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", cs
            )
            ckpt = tmp_dir / f"{pid}.pt"
            save_model_checkpoint(ckpt, model=CRNNRecognizer(mcfg), charset=cs)
            ckpts[pid] = ckpt

        out_dir = tmp_dir / "comp_reports"
        report = run_controlled_arabic_htr_vs_printed_comparison(
            htr_checkpoint=ckpts["ar_handwritten"],
            modern_print_checkpoint=ckpts["ar_modern_print"],
            historical_print_checkpoint=ckpts["ar_historical_print"],
            htr_manifest=art.manifest_path,
            data_root=exp_dir,
            document_metadata_path=art.document_metadata_path,
            htr_line_metadata_path=art.line_metadata_path,
            split_name="test",
            device="cpu",
            output_dir=out_dir,
        )
        assert (out_dir / "ar_htr_vs_printed_comparison.json").exists()
        assert (out_dir / "ar_htr_vs_printed_comparison.md").exists()
        assert (out_dir / "ar_htr_vs_printed_rtl_preview.html").exists()
        assert report["evaluated_line_count"] > 0
        assert "ھ" in report["htr_chars_absent_from_modern_print_vocab"]
    print("[PASS] Phase P11 Arabic HTR vs. printed OCR comparison CLI self-test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Compare ar_handwritten (P11) vs. ar_modern_print (P07) and ar_historical_print (P08)."
    )
    parser.add_argument("--htr-checkpoint", type=Path)
    parser.add_argument("--modern-print-checkpoint", type=Path)
    parser.add_argument("--historical-print-checkpoint", type=Path)
    parser.add_argument("--htr-manifest", type=Path)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--document-metadata", type=Path, default=None)
    parser.add_argument("--htr-line-metadata", type=Path, default=None)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--htr-recipe", type=str, default="no_preprocessing")
    parser.add_argument("--printed-recipe", type=str, default="no_preprocessing")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/p11_ar_handwritten_experiment/reports/printed_vs_htr_comparison"),
    )
    parser.add_argument("--allow-page-split", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if (
        not args.htr_checkpoint
        or not args.modern_print_checkpoint
        or not args.historical_print_checkpoint
        or not args.htr_manifest
    ):
        parser.error(
            "--htr-checkpoint, --modern-print-checkpoint, --historical-print-checkpoint, and --htr-manifest are required unless --self-test."
        )

    dev = _resolve_device(args.device)
    report = run_controlled_arabic_htr_vs_printed_comparison(
        htr_checkpoint=args.htr_checkpoint,
        modern_print_checkpoint=args.modern_print_checkpoint,
        historical_print_checkpoint=args.historical_print_checkpoint,
        htr_manifest=args.htr_manifest,
        data_root=args.data_root,
        document_metadata_path=args.document_metadata,
        htr_line_metadata_path=args.htr_line_metadata,
        split_name=args.split,
        htr_recipe=args.htr_recipe,
        printed_recipe=args.printed_recipe,
        device=dev,
        output_dir=args.output_dir,
        allow_page_split=args.allow_page_split,
    )
    h_cer = report["models"]["ar_handwritten"]["evaluation"]["overall"]["raw"]["micro_cer"]
    p_cer = report["models"]["ar_historical_print"]["evaluation"]["overall"]["raw"]["micro_cer"]
    m_cer = report["models"]["ar_modern_print"]["evaluation"]["overall"]["raw"]["micro_cer"]
    print(
        f"[DONE] Controlled P11 vs P07/P08 comparison on split='{args.split}' | "
        f"ar_handwritten_CER={h_cer:.4f} | ar_historical_print_CER={p_cer:.4f} | ar_modern_print_CER={m_cer:.4f}"
    )
    print(f"Reports saved under: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
