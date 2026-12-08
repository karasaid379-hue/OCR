"""Inference CLI for single line images and full segmented pages (P06)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

from PIL import Image, ImageDraw
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.model import DEFAULT_MODELS_DIR, CharacterSet, CRNNModelConfig, CRNNRecognizer, save_model_checkpoint  # noqa: E402
from src.recognition import LineRecognizer, recognize_page_image  # noqa: E402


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
    """Save a tiny random checkpoint, reload it, and run line + page inference."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        charset = CharacterSet.for_profile("tr_latin_print")
        mcfg = CRNNModelConfig.from_template_and_charset(
            DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", charset
        )
        model = CRNNRecognizer(mcfg)
        ckpt = tmp_dir / "tiny_smoke.pt"
        save_model_checkpoint(ckpt, model=model, charset=charset, training_metadata={"self_test": True})

        line_img = tmp_dir / "line.png"
        im_l = Image.new("RGB", (240, 48), color=(250, 250, 250))
        ImageDraw.Draw(im_l).rectangle((20, 14, 210, 34), fill=(25, 25, 25))
        im_l.save(line_img, format="PNG")

        page_img = tmp_dir / "page.png"
        im_p = Image.new("RGB", (480, 220), color=(250, 250, 250))
        dp = ImageDraw.Draw(im_p)
        dp.rectangle((36, 40, 420, 72), fill=(20, 20, 20))
        dp.rectangle((36, 120, 390, 152), fill=(20, 20, 20))
        im_p.save(page_img, format="PNG")

        rec = LineRecognizer.from_checkpoint(ckpt, device="cpu", expected_profile_id="tr_latin_print")
        line_out = rec.predict_image_file(line_img)
        page_out = recognize_page_image(page_img, rec)
        assert line_out.profile_id == "tr_latin_print"
        assert page_out["line_count"] == 2
        assert all(len(ln["bbox"]) == 4 for ln in page_out["lines"])
    print("[PASS] Phase P06 inference CLI self-test passed (line + P03 page segmentation).")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="Run MIRAS OCR Phase P06 inference on a line or page image.")
    parser.add_argument("--checkpoint", type=Path, help="Path to trained .pt checkpoint.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--image", type=Path, help="Path to a single line crop image.")
    group.add_argument("--page-image", type=Path, help="Path to a full page image (P03 + P06).")
    parser.add_argument("--profile", type=str, default="tr_latin_print", help="Expected profile ID.")
    parser.add_argument(
        "--preprocessing-recipe",
        type=str,
        default="no_preprocessing",
        help="Optional P02 preprocessing recipe name or JSON path.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional output JSON path.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-test and exit.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.checkpoint or (not args.image and not args.page_image):
        parser.error("--checkpoint and one of --image / --page-image are required unless --self-test is passed.")

    device = _resolve_device(args.device)
    recognizer = LineRecognizer.from_checkpoint(
        args.checkpoint,
        device=device,
        expected_profile_id=args.profile,
        preprocessing_recipe=args.preprocessing_recipe,
    )

    if args.image is not None:
        record = recognizer.predict_image_file(args.image)
        payload = record.to_dict()
        print(f"Profile   : {record.profile_id}")
        print(f"Text (raw): {record.text_raw!r}")
        print(f"Text (norm): {record.text_normalized!r}")
        print(f"Confidence: {record.confidence}")
    else:
        assert args.page_image is not None
        payload = recognize_page_image(args.page_image, recognizer)
        print(f"Profile    : {payload['profile_id']}")
        print(f"Lines found: {payload['line_count']}")
        for ln in payload["lines"]:
            print(f"  [{ln['reading_order']:02d}] bbox={ln['bbox']} -> {ln['text_raw']!r}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Saved JSON: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
