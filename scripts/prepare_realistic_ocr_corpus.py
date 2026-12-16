"""CLI to build large-scale multi-font tesstrain/TrOCR-style OCR corpora without pretrained OCR."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.realistic_line_corpus import prepare_realistic_ocr_corpus  # noqa: E402


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def run_self_test() -> int:
    """Build a small offline multi-font realistic corpus in a temp dir and validate splits."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "realistic_smoke"
        art = prepare_realistic_ocr_corpus(
            out,
            profile_id="tr_latin_print",
            num_lines=45,
            lines_per_page=10,
            seed=42,
            allow_network=False,
            cache_dir=Path(tmp) / "cache",
        )
        assert art.manifest_path.is_file()
        assert art.registry_path.is_file()
        assert art.font_family_count >= 10
        assert all(art.split_line_counts.get(s, 0) > 0 for s in ("train", "val", "test"))
        train_f = set(art.split_font_families["train"])
        val_f = set(art.split_font_families["val"])
        test_f = set(art.split_font_families["test"])
        assert not (train_f & val_f)
        assert not (train_f & test_f)
    print(
        f"[PASS] Realistic corpus builder self-test passed "
        f"(fonts={art.font_count}, families={art.font_family_count}, splits={art.split_line_counts})."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Prepare a large-scale multi-font OCR corpus (from scratch; no ready-made OCR)."
    )
    parser.add_argument(
        "--profile",
        choices=("tr_latin_print", "ar_modern_print", "ottoman_print", "ar_historical_print"),
        default="tr_latin_print",
    )
    parser.add_argument("--num-lines", type=int, default=25000)
    parser.add_argument("--lines-per-page", type=int, default=100)
    parser.add_argument("--charset-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/p13_tr_latin_v2_corpus"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline-only", action="store_true", help="Skip network text fetch.")
    parser.add_argument("--download-ofl-fonts", action="store_true", help="Fetch SIL OFL Arabic/Ottoman Naskh TTFs.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-test.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    art = prepare_realistic_ocr_corpus(
        args.output_dir,
        profile_id=args.profile,
        num_lines=args.num_lines,
        charset_path=args.charset_path,
        seed=args.seed,
        lines_per_page=args.lines_per_page,
        allow_network=not args.offline_only,
        download_ofl_fonts=bool(args.download_ofl_fonts),
    )
    print(
        f"[DONE] Corpus ready for '{args.profile}' | lines={art.line_count} | "
        f"fonts={art.font_count} ({art.font_family_count} families) | splits={art.split_line_counts} | "
        f"manifest={art.manifest_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

