"""CLI to inspect HTR training instability and character class imbalance (P10)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.training.htr_diagnostics import analyze_htr_training_run  # noqa: E402


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def run_self_test() -> int:
    """Verify post-run instability & class-imbalance analysis on a tiny synthetic run fixture."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        run_dir = tmp_dir / "run"
        run_dir.mkdir(parents=True)
        (run_dir / "run_metadata.json").write_text(
            json.dumps({"training_config": {"run_name": "htr_diag_smoke", "grad_clip_max_norm": 5.0}}),
            encoding="utf-8",
        )
        ep_rows = [
            {"epoch": 1, "train_loss": 4.0, "val_loss": 3.8, "train_cer": 0.9, "val_cer": 0.92, "val_wer": 0.96, "mean_grad_norm": 2.0, "max_grad_norm": 4.95},
            {"epoch": 2, "train_loss": 2.0, "val_loss": 2.4, "train_cer": 0.5, "val_cer": 0.65, "val_wer": 0.72, "mean_grad_norm": 1.5, "max_grad_norm": 3.0},
        ]
        (run_dir / "epoch_metrics.jsonl").write_text(
            "\n".join(json.dumps(r) for r in ep_rows) + "\n", encoding="utf-8"
        )
        man_path = tmp_dir / "manifest.json"
        man_path.write_text(
            json.dumps(
                {
                    "profile_id": "ottoman_handwritten",
                    "splits": {"train": [{"text_raw": "مکتوب عثمانى"}], "val": [], "test": []},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        out_dir = tmp_dir / "diag"
        rep = analyze_htr_training_run(run_dir, man_path, output_dir=out_dir)
        assert rep["instability"]["max_grad_clip_saturation_epochs"] == 1
        assert rep["class_imbalance"]["gini_coefficient"] > 0.0
        assert (out_dir / "training_diagnostics_report.json").exists()
        assert (out_dir / "training_diagnostics_report.md").exists()
    print("[PASS] Phase P10 HTR training diagnostics CLI self-test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Analyze P10 HTR training instability and train-split character class imbalance."
    )
    parser.add_argument("--run-dir", type=Path, help="Training output directory containing epoch_metrics.jsonl.")
    parser.add_argument("--manifest", type=Path, help="Split manifest JSON used for training.")
    parser.add_argument("--evaluation-report", type=Path, default=None, help="Optional evaluation_report.json.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to save JSON/MD diagnostics (defaults to --run-dir).")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.run_dir or not args.manifest:
        parser.error("--run-dir and --manifest are required unless --self-test.")

    out_dir = args.output_dir or args.run_dir
    rep = analyze_htr_training_run(
        args.run_dir,
        args.manifest,
        evaluation_report_path=args.evaluation_report,
        output_dir=out_dir,
    )
    inst = rep["instability"]
    imb = rep["class_imbalance"]
    print(
        f"[DONE] HTR diagnostics | best_epoch={inst['best_epoch']} best_val_cer={inst['best_val_cer']:.4f} | "
        f"spikes(tr/va)={inst['train_loss_spike_count']}/{inst['val_loss_spike_count']} | "
        f"gini={imb['gini_coefficient']:.4f} rare(<20)={imb['rare_chars_lt_20_count']}"
    )
    print(f"Reports saved under: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
