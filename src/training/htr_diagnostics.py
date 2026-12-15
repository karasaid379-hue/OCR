"""Post-run HTR training instability and character class-imbalance diagnostics (P10)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import json
import math
from pathlib import Path
from typing import Any

from src.model.charset import CharacterSet


def _compute_gini(counts: Sequence[int]) -> float:
    """Compute Gini coefficient over non-negative character counts (0 = uniform, 1 = extreme skew)."""
    vals = sorted(int(c) for c in counts if c >= 0)
    n = len(vals)
    total = sum(vals)
    if n == 0 or total == 0:
        return 0.0
    weighted_sum = sum((idx + 1) * val for idx, val in enumerate(vals))
    return round((2.0 * weighted_sum) / (n * total) - (n + 1.0) / n, 6)


def analyze_htr_training_run(
    run_dir: str | Path,
    manifest_path: str | Path,
    *,
    evaluation_report_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Analyze CTC training stability and character class imbalance without touching trainer code."""
    resolved_run = Path(run_dir).resolve()
    resolved_manifest = Path(manifest_path).resolve()

    metrics_path = resolved_run / "epoch_metrics.jsonl"
    metadata_path = resolved_run / "run_metadata.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"epoch_metrics.jsonl not found in '{resolved_run}'.")
    if not metadata_path.exists():
        raise FileNotFoundError(f"run_metadata.json not found in '{resolved_run}'.")
    if not resolved_manifest.exists():
        raise FileNotFoundError(f"Split manifest not found: '{resolved_manifest}'.")

    epochs: list[dict[str, Any]] = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not epochs:
        raise ValueError(f"epoch_metrics.jsonl in '{resolved_run}' contains no epoch records.")

    run_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    profile_id = str(manifest["profile_id"])
    charset = CharacterSet.for_profile(profile_id)

    tcfg = run_meta.get("training_config", {})
    grad_clip = tcfg.get("grad_clip_max_norm")
    grad_clip_f = float(grad_clip) if grad_clip is not None else None

    non_finite_epochs: list[int] = []
    train_loss_spikes: list[dict[str, Any]] = []
    val_loss_spikes: list[dict[str, Any]] = []
    max_grad_saturated_epochs: list[int] = []
    mean_grad_saturated_epochs: list[int] = []

    for idx, ep in enumerate(epochs):
        ep_num = int(ep["epoch"])
        tr_l = float(ep["train_loss"])
        va_l = float(ep["val_loss"])
        mean_g = float(ep["mean_grad_norm"])
        max_g = float(ep["max_grad_norm"])

        if not all(math.isfinite(x) for x in (tr_l, va_l, mean_g, max_g)):
            non_finite_epochs.append(ep_num)

        if idx > 0:
            prev_tr = float(epochs[idx - 1]["train_loss"])
            prev_va = float(epochs[idx - 1]["val_loss"])
            if prev_tr > 0.0 and tr_l > 1.5 * prev_tr:
                train_loss_spikes.append(
                    {"epoch": ep_num, "prev_train_loss": round(prev_tr, 6), "train_loss": round(tr_l, 6)}
                )
            if prev_va > 0.0 and va_l > 1.5 * prev_va:
                val_loss_spikes.append(
                    {"epoch": ep_num, "prev_val_loss": round(prev_va, 6), "val_loss": round(va_l, 6)}
                )

        if grad_clip_f is not None and grad_clip_f > 0.0:
            if max_g >= 0.98 * grad_clip_f:
                max_grad_saturated_epochs.append(ep_num)
            if mean_g >= 0.90 * grad_clip_f:
                mean_grad_saturated_epochs.append(ep_num)

    best_ep = min(
        epochs,
        key=lambda e: (float(e["val_cer"]), float(e["val_loss"]), int(e["epoch"])),
    )
    final_ep = epochs[-1]

    instability: dict[str, Any] = {
        "epochs_completed": len(epochs),
        "non_finite_epochs": non_finite_epochs,
        "train_loss_spike_count": len(train_loss_spikes),
        "train_loss_spikes": train_loss_spikes[:10],
        "val_loss_spike_count": len(val_loss_spikes),
        "val_loss_spikes": val_loss_spikes[:10],
        "grad_clip_max_norm": grad_clip_f,
        "max_grad_clip_saturation_epochs": len(max_grad_saturated_epochs),
        "max_grad_clip_saturation_rate": round(len(max_grad_saturated_epochs) / len(epochs), 4),
        "mean_grad_clip_saturation_epochs": len(mean_grad_saturated_epochs),
        "mean_grad_clip_saturation_rate": round(len(mean_grad_saturated_epochs) / len(epochs), 4),
        "peak_max_grad_norm": round(max(float(e["max_grad_norm"]) for e in epochs), 6),
        "best_epoch": int(best_ep["epoch"]),
        "best_val_cer": round(float(best_ep["val_cer"]), 6),
        "best_val_wer": round(float(best_ep.get("val_wer", 0.0)), 6),
        "best_val_loss": round(float(best_ep["val_loss"]), 6),
        "best_epoch_train_cer": round(float(best_ep["train_cer"]), 6),
        "best_epoch_generalization_gap_cer": round(
            float(best_ep["val_cer"]) - float(best_ep["train_cer"]), 6
        ),
        "final_epoch_generalization_gap_cer": round(
            float(final_ep["val_cer"]) - float(final_ep["train_cer"]), 6
        ),
    }

    # Character class imbalance on train split
    train_char_counts: Counter[str] = Counter()
    for entry in manifest["splits"]["train"]:
        train_char_counts.update(str(entry["text_raw"]))

    vocab_counts = {ch: int(train_char_counts.get(ch, 0)) for ch in charset.characters}
    total_train_chars = sum(vocab_counts.values())
    sorted_desc = sorted(vocab_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    top5_sum = sum(cnt for _, cnt in sorted_desc[:5])
    zero_count_chars = [ch for ch, cnt in sorted_desc if cnt == 0]
    rare_chars = [
        {"char": ch, "codepoint": f"U+{ord(ch):04X}", "train_count": cnt}
        for ch, cnt in sorted_desc
        if 0 < cnt < 20
    ]

    imbalance: dict[str, Any] = {
        "charset_policy_id": charset.charset_policy_id,
        "charset_vocab_size": charset.vocab_size,
        "total_train_char_occurrences": total_train_chars,
        "covered_in_train_count": sum(1 for cnt in vocab_counts.values() if cnt > 0),
        "zero_count_chars": zero_count_chars,
        "rare_chars_lt_20_count": len(rare_chars),
        "rare_chars_lt_20": rare_chars[:30],
        "top_10_frequent_chars": [
            {"char": ch, "codepoint": f"U+{ord(ch):04X}", "train_count": cnt}
            for ch, cnt in sorted_desc[:10]
        ],
        "top_5_share": round(top5_sum / max(1, total_train_chars), 6),
        "gini_coefficient": _compute_gini(list(vocab_counts.values())),
    }

    if evaluation_report_path is not None and Path(evaluation_report_path).exists():
        eval_payload = json.loads(Path(evaluation_report_path).read_text(encoding="utf-8"))
        # Recompute per-char error counts from per_line_predictions if present, else use most_error_prone_chars.
        char_err_list = eval_payload.get("character_errors", {}).get("most_error_prone_chars", [])
        err_by_char = {str(item["char"]): item for item in char_err_list}
        bucket_stats: dict[str, dict[str, Any]] = {
            "rare_<20": {"char_types": 0, "eval_errors_listed": 0, "mean_listed_error_rate": 0.0},
            "medium_20_99": {"char_types": 0, "eval_errors_listed": 0, "mean_listed_error_rate": 0.0},
            "frequent_>=100": {"char_types": 0, "eval_errors_listed": 0, "mean_listed_error_rate": 0.0},
        }
        rates_by_bucket: dict[str, list[float]] = {k: [] for k in bucket_stats}
        for ch, sup in vocab_counts.items():
            if sup < 20:
                bkey = "rare_<20"
            elif sup < 100:
                bkey = "medium_20_99"
            else:
                bkey = "frequent_>=100"
            bucket_stats[bkey]["char_types"] += 1
            if ch in err_by_char:
                bucket_stats[bkey]["eval_errors_listed"] += int(err_by_char[ch]["errors"])
                rates_by_bucket[bkey].append(float(err_by_char[ch]["error_rate"]))
        for bkey, rlist in rates_by_bucket.items():
            bucket_stats[bkey]["mean_listed_error_rate"] = (
                round(sum(rlist) / len(rlist), 6) if rlist else 0.0
            )
        imbalance["eval_error_vs_train_frequency_bucket"] = bucket_stats

    report: dict[str, Any] = {
        "schema_version": "p10_htr_training_diagnostics_v1",
        "run_name": tcfg.get("run_name", resolved_run.name),
        "profile_id": profile_id,
        "run_dir": str(resolved_run),
        "manifest_path": str(resolved_manifest),
        "instability": instability,
        "class_imbalance": imbalance,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "training_diagnostics_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (out / "training_diagnostics_report.md").write_text(
            render_htr_training_diagnostics_markdown(report),
            encoding="utf-8",
        )
    return report


def render_htr_training_diagnostics_markdown(report: dict[str, Any]) -> str:
    """Render training instability and class-imbalance diagnostics to Markdown."""
    inst = report["instability"]
    imb = report["class_imbalance"]
    phase_lbl = "Phase P11" if report.get("profile_id") == "ar_handwritten" else "Phase P10"
    lines: list[str] = [
        f"# MIRAS OCR {phase_lbl} Training Instability & Class-Imbalance Diagnostics (`{report['run_name']}`)",
        "",
        f"- **Profile:** `{report['profile_id']}`",
        f"- **Epochs Completed:** {inst['epochs_completed']}",
        f"- **Best Checkpoint Epoch:** {inst['best_epoch']} (`val_cer={inst['best_val_cer']:.4f}`, `val_wer={inst['best_val_wer']:.4f}`, `val_loss={inst['best_val_loss']:.4f}`)",
        "",
        "## 1. CTC Training Instability & Generalization Gap",
        f"- **Non-Finite Epochs (NaN/Inf):** {len(inst['non_finite_epochs'])} ({inst['non_finite_epochs']})",
        f"- **Train Loss Spikes (>1.5x prior epoch):** {inst['train_loss_spike_count']}",
        f"- **Val Loss Spikes (>1.5x prior epoch):** {inst['val_loss_spike_count']}",
        f"- **Gradient Clipping (`max_norm={inst['grad_clip_max_norm']}`):** "
        f"max-norm saturation in {inst['max_grad_clip_saturation_epochs']}/{inst['epochs_completed']} epochs ({inst['max_grad_clip_saturation_rate']:.1%}), "
        f"mean-norm saturation in {inst['mean_grad_clip_saturation_epochs']}/{inst['epochs_completed']} epochs ({inst['mean_grad_clip_saturation_rate']:.1%}), "
        f"peak max grad norm={inst['peak_max_grad_norm']:.3f}",
        f"- **Train-vs-Val CER Gap (best epoch):** `train_cer={inst['best_epoch_train_cer']:.4f}` vs `val_cer={inst['best_val_cer']:.4f}` (`gap={inst['best_epoch_generalization_gap_cer']:+.4f}`)",
        f"- **Train-vs-Val CER Gap (final epoch):** `{inst['final_epoch_generalization_gap_cer']:+.4f}`",
        "",
        "## 2. Character Class Imbalance (`train` split)",
        f"- **Charset:** `{imb['charset_policy_id']}` (`covered={imb['covered_in_train_count']}/{imb['charset_vocab_size']}`, `zero_count={len(imb['zero_count_chars'])}`)",
        f"- **Total `train` Character Occurrences:** {imb['total_train_char_occurrences']}",
        f"- **Gini Coefficient:** `{imb['gini_coefficient']:.4f}` | **Top-5 Char Share:** `{imb['top_5_share']:.2%}`",
        f"- **Rare Characters (`0 < train_count < 20`):** {imb['rare_chars_lt_20_count']}",
    ]
    if imb["rare_chars_lt_20"]:
        lines.extend(
            [
                "",
                "| Rare Char | Code Point | Train Count |",
                "|---|---|---:|",
            ]
        )
        for item in imb["rare_chars_lt_20"][:15]:
            lines.append(f"| `{item['char']}` | `{item['codepoint']}` | {item['train_count']} |")
    if "eval_error_vs_train_frequency_bucket" in imb:
        lines.extend(
            [
                "",
                "### Eval Error vs. Train Frequency Bucket",
                "",
                "| Train Frequency Bucket | Char Types | Listed Eval Errors | Mean Listed Error Rate |",
                "|---|---:|---:|---:|",
            ]
        )
        for bkey, stats in imb["eval_error_vs_train_frequency_bucket"].items():
            lines.append(
                f"| `{bkey}` | {stats['char_types']} | {stats['eval_errors_listed']} | {stats['mean_listed_error_rate']:.2%} |"
            )
    return "\n".join(lines) + "\n"
