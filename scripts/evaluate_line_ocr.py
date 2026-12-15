"""Evaluation CLI computing held-out CER/WER, recipe comparisons, and error analysis (P06)."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.line_dataset import (  # noqa: E402
    ManifestLineDataset,
    _load_crop_uint8_array,
    build_manifest_dataloader,
    load_preprocessing_recipe,
)
from src.datasets.tr_synthetic_corpus import prepare_tr_synthetic_experiment  # noqa: E402
from src.datasets.validation import ResolvedLineRecord, validate_split_manifest_for_training  # noqa: E402
from src.evaluation import (  # noqa: E402
    EvaluatedLineSample,
    aggregate_line_metrics,
    build_ar_htr_dispute_and_failure_gallery,
    build_ar_htr_stratified_report,
    build_error_analysis_report,
    build_evaluated_line_sample,
    build_historical_error_gallery,
    build_htr_ambiguity_gallery,
    build_htr_stratified_report,
    build_ottoman_error_gallery,
    compute_line_metrics,
    redact_non_public_line_dict,
    render_ar_htr_dispute_gallery_markdown,
    render_ar_htr_stratified_markdown,
    render_error_analysis_markdown,
    render_historical_error_gallery_markdown,
    render_htr_ambiguity_gallery_markdown,
    render_htr_stratified_markdown,
    render_ottoman_error_gallery_markdown,
)
from src.model import CRNNRecognizer, save_model_checkpoint  # noqa: E402
from src.model.charset import CharacterSet  # noqa: E402
from src.model.config import DEFAULT_MODELS_DIR, CRNNModelConfig  # noqa: E402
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


def _measure_contrast_range(tensor_chw: torch.Tensor, width: int) -> float:
    valid = tensor_chw[:, :, :width]
    # Tensor is standardized in [-1.0, +1.0]; convert span back to [0, 255] intensity range.
    span = float((valid.max() - valid.min()).item()) * 127.5
    return span


def _evaluate_split_with_recipe(
    *,
    recognizer: LineRecognizer,
    records: tuple[ResolvedLineRecord, ...],
    split_name: str,
    recipe_name: str,
    doc_metadata: dict[str, dict[str, object]],
    htr_line_metadata: dict[str, dict[str, object]] | None = None,
    batch_size: int = 16,
) -> list[EvaluatedLineSample]:
    prep = load_preprocessing_recipe(recipe_name)
    ds = ManifestLineDataset(
        split_name=split_name,  # type: ignore[arg-type]
        records=records,
        charset=recognizer.charset,
        model_config=recognizer.config,
        preprocessing_pipeline=prep,
        augmentor=None,
        disallow_width_clamping=True,
    )
    loader = build_manifest_dataloader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    samples: list[EvaluatedLineSample] = []
    rec_idx = 0
    recognizer.model.eval()
    with torch.no_grad():
        for batch in loader:
            out = recognizer.model(
                batch.images.to(device=recognizer.device),
                image_widths=batch.image_widths.to(device=recognizer.device),
                profile_id=recognizer.config.profile_id,
            )
            decoded = recognizer.decoder.decode_batch(out, profile_id=recognizer.config.profile_id)
            assert batch.texts_raw is not None
            for b_i, (ref_raw, dec) in enumerate(zip(batch.texts_raw, decoded)):
                rec = records[rec_idx]
                rec_idx += 1
                entry = rec.entry
                dmeta = doc_metadata.get(entry["document_id"], {})
                lmeta = (
                    (htr_line_metadata or {}).get(f"{entry['page_id']}::{entry['line_id']}", {})
                )
                contrast = _measure_contrast_range(
                    batch.images[b_i], int(batch.image_widths[b_i].item())
                )
                samples.append(
                    build_evaluated_line_sample(
                        line_id=entry["line_id"],
                        document_id=entry["document_id"],
                        source_id=entry["source_id"],
                        page_id=entry["page_id"],
                        profile_id=entry["profile_id"],
                        ref_text_raw=ref_raw,
                        pred_text_raw=dec.text_raw,
                        normalization_policy_id=recognizer.profile_spec.normalization_policy_id,
                        confidence=dec.mean_confidence,
                        font_style=str(
                            dmeta.get("typeface_or_print_style", dmeta.get("font_style", entry.get("handwriting_style") or "unspecified"))
                        ),
                        scan_quality=str(dmeta.get("scan_quality", dmeta.get("writing_quality", "unspecified"))),
                        preprocessing_recipe=recipe_name,
                        measured_contrast_range=contrast,
                        diacritics_status=str(entry.get("diacritics_status", "not_applicable")),
                        printing_period=str(dmeta.get("printing_period", dmeta.get("period", "unspecified"))),
                        printing_region=str(dmeta.get("printing_region", dmeta.get("region", "unspecified"))),
                        damage_level=str(dmeta.get("damage_level", "unspecified")),
                        orthographic_pointing_regime=str(
                            dmeta.get("orthographic_pointing_regime", "unspecified")
                        ),
                        writer_id=str(entry.get("writer_id") or dmeta.get("writer_id") or "unspecified"),
                        handwriting_style=str(
                            entry.get("handwriting_style") or dmeta.get("known_style") or "unspecified"
                        ),
                        source_tradition=str(dmeta.get("source_tradition", "unspecified")),
                        manuscript_type=str(dmeta.get("manuscript_type", "unspecified")),
                        document_type=str(dmeta.get("document_type", dmeta.get("manuscript_type", "unspecified"))),
                        legibility=str(lmeta.get("legibility", "unspecified")),
                        transcription_confidence=str(lmeta.get("transcription_confidence", "unspecified")),
                        reviewer_ambiguity_flag=bool(lmeta.get("reviewer_ambiguity_flag", False)),
                        contains_abbreviation=bool(lmeta.get("contains_abbreviation", False)),
                        contains_insertion=bool(lmeta.get("contains_insertion", False)),
                        contains_deletion=bool(lmeta.get("contains_deletion", False)),
                        dispute_status=str(lmeta.get("dispute_status", "none")),
                        disputed_candidate_readings=tuple(
                            str(c) for c in (lmeta.get("disputed_candidate_readings") or [])  # type: ignore[union-attr]
                        ),
                        access_control_policy=str(dmeta.get("access_control_policy", "public_open")),
                    )
                )
    return samples


def _compare_page_segmentation(
    *,
    recognizer: LineRecognizer,
    split_records: tuple[ResolvedLineRecord, ...],
    data_root: Path | None,
    manifest_dir: Path,
) -> dict[str, object] | None:
    if not split_records:
        return None
    first_page_id = split_records[0].entry["page_id"]
    page_records = sorted(
        (r for r in split_records if r.entry["page_id"] == first_page_id),
        key=lambda r: r.entry["order_index"],
    )
    page_rel = page_records[0].entry["page_image_rel_path"]
    candidates = [
        ((data_root or manifest_dir) / page_rel).resolve(),
        (manifest_dir / page_rel).resolve(),
        (manifest_dir.parent / page_rel).resolve(),
    ]
    page_path = next((c for c in candidates if c.exists()), None)
    if page_path is None:
        return None

    page_res = recognize_page_image(
        page_path,
        recognizer,
        document_id=page_records[0].entry["document_id"],
        page_id=first_page_id,
        page_index=int(page_records[0].entry.get("page_index", 0)),
    )
    gt_lines = [r.entry["text_raw"] for r in page_records]
    seg_lines = [ln["text_raw"] for ln in page_res["lines"]]

    gt_joined = "\n".join(gt_lines)
    seg_joined = "\n".join(seg_lines)
    e2e_metrics = compute_line_metrics(gt_joined, seg_joined)

    # Oracle crop predictions for the same page (closes file handles cleanly on Windows)
    oracle_arrays = [_load_crop_uint8_array(r) for r in page_records]
    oracle_preds = recognizer.predict_batch(oracle_arrays)
    oracle_joined = "\n".join(p.text_raw for p in oracle_preds)
    oracle_metrics = compute_line_metrics(gt_joined, oracle_joined)

    return {
        "page_id": first_page_id,
        "page_path": str(page_path),
        "gt_line_count": len(gt_lines),
        "segmented_line_count": len(seg_lines),
        "line_count_delta": len(seg_lines) - len(gt_lines),
        "oracle_crop_cer": round(oracle_metrics.cer, 6),
        "oracle_crop_wer": round(oracle_metrics.wer, 6),
        "end_to_end_page_cer": round(e2e_metrics.cer, 6),
        "end_to_end_page_wer": round(e2e_metrics.wer, 6),
    }


def evaluate_checkpoint_on_manifest(
    *,
    checkpoint_path: Path,
    manifest_path: Path,
    data_root: Path | None,
    document_metadata_path: Path | None,
    split_name: str,
    primary_recipe: str,
    compare_recipes: list[str],
    device: torch.device,
    output_dir: Path | None,
    allow_page_split: bool = False,
    htr_line_metadata_path: Path | None = None,
    writer_split_audit_path: Path | None = None,
) -> dict[str, object]:
    """Run full CER/WER evaluation, recipe ablation, and error analysis on a manifest split."""
    recognizer = LineRecognizer.from_checkpoint(
        checkpoint_path,
        device=device,
        expected_profile_id=None,
        preprocessing_recipe=primary_recipe,
    )
    val_report, splits = validate_split_manifest_for_training(
        manifest_path,
        data_root=data_root,
        expected_profile_id=recognizer.config.profile_id,
        charset=recognizer.charset,
        model_config=recognizer.config,
        require_document_split=not allow_page_split,
    )

    doc_metadata: dict[str, dict[str, object]] = {}
    experiment_kind: str | None = None
    if document_metadata_path is not None and document_metadata_path.exists():
        raw_meta = json.loads(document_metadata_path.read_text(encoding="utf-8"))
        doc_metadata = dict(raw_meta.get("documents", raw_meta))
        if isinstance(raw_meta.get("experiment_kind"), str):
            experiment_kind = raw_meta["experiment_kind"]

    htr_line_metadata: dict[str, dict[str, object]] = {}
    if htr_line_metadata_path is not None and htr_line_metadata_path.exists():
        raw_line_meta = json.loads(htr_line_metadata_path.read_text(encoding="utf-8"))
        htr_line_metadata = dict(raw_line_meta.get("lines", raw_line_meta))

    writer_split_audit: dict[str, object] | None = None
    if writer_split_audit_path is not None and writer_split_audit_path.exists():
        writer_split_audit = json.loads(writer_split_audit_path.read_text(encoding="utf-8"))

    target_records = splits[split_name]
    primary_samples = _evaluate_split_with_recipe(
        recognizer=recognizer,
        records=target_records,
        split_name=split_name,
        recipe_name=primary_recipe,
        doc_metadata=doc_metadata,
        htr_line_metadata=htr_line_metadata,
    )

    recipes_to_compare = list(dict.fromkeys([primary_recipe, *compare_recipes]))
    recipe_comparison: dict[str, dict[str, object]] = {}
    for recipe in recipes_to_compare:
        if recipe == primary_recipe:
            r_samples = primary_samples
        else:
            r_samples = _evaluate_split_with_recipe(
                recognizer=recognizer,
                records=target_records,
                split_name=split_name,
                recipe_name=recipe,
                doc_metadata=doc_metadata,
                htr_line_metadata=htr_line_metadata,
            )
        recipe_comparison[recipe] = {
            "raw": aggregate_line_metrics(s.raw_metrics for s in r_samples).to_dict(),
            "normalized": aggregate_line_metrics(s.normalized_metrics for s in r_samples).to_dict(),
        }

    train_char_counts: Counter[str] = Counter()
    for rec in splits["train"]:
        train_char_counts.update(rec.entry["text_raw"])

    seg_comp = _compare_page_segmentation(
        recognizer=recognizer,
        split_records=target_records,
        data_root=data_root,
        manifest_dir=manifest_path.resolve().parent,
    )

    report = build_error_analysis_report(
        primary_samples,
        split_name=split_name,
        preprocessing_comparison=recipe_comparison,
        page_segmentation_comparison=seg_comp,
        dataset_summary=val_report.split_stats,
        train_char_counts=dict(train_char_counts),
        normalization_policy_id=recognizer.profile_spec.normalization_policy_id,
        writer_split_audit=writer_split_audit,
        experiment_kind=experiment_kind,
    )
    report["provenance"] = {
        "checkpoint_path": str(checkpoint_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "manifest_content_sha256": val_report.manifest_content_sha256,
        "dataset_version": val_report.dataset_version,
        "profile_id": recognizer.config.profile_id,
        "model_version": recognizer.config.model_version,
        "charset_version": recognizer.charset.charset_version,
        "primary_preprocessing_recipe": primary_recipe,
        "pretrained_ocr_weights_used": False,
    }
    report["per_line_predictions"] = [redact_non_public_line_dict(s.to_dict()) for s in primary_samples]

    has_non_public = any(s.access_control_policy != "public_open" for s in primary_samples)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        eval_json = output_dir / "evaluation_report.json"
        err_md = output_dir / "error_analysis_report.md"
        eval_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        err_md.write_text(render_error_analysis_markdown(report), encoding="utf-8")
        if recognizer.config.reading_direction == "rtl":
            from src.unicode_text.rtl_display import render_rtl_html_preview

            preview_records: list[dict[str, object]] = []
            for sample, rec in zip(primary_samples, target_records):
                item = sample.to_dict()
                if rec.resolved_image_path.exists() and sample.access_control_policy == "public_open":
                    try:
                        import os

                        item["crop_rel_path"] = os.path.relpath(
                            rec.resolved_image_path, start=output_dir.resolve()
                        ).replace("\\", "/")
                    except ValueError:
                        pass
                preview_records.append(redact_non_public_line_dict(item))
            html_path = output_dir / "rtl_predictions_preview.html"
            if has_non_public:
                html_path.write_text(
                    "<!doctype html><html><meta charset='utf-8'><body>"
                    "<h2>MIRAS OCR RTL Preview Redacted</h2>"
                    "<p>Non-public_open manuscript lines and crop images are redacted for privacy.</p>"
                    "</body></html>\n",
                    encoding="utf-8",
                )
            else:
                html_path.write_text(
                    render_rtl_html_preview(
                        preview_records,
                        title=f"MIRAS OCR RTL Evaluation Preview ({recognizer.config.profile_id}, {split_name})",
                    ),
                    encoding="utf-8",
                )
            if recognizer.config.profile_id == "ar_historical_print":
                crop_rel_map = {
                    (
                        str(item["document_id"]),
                        str(item["page_id"]),
                        str(item["line_id"]),
                    ): str(item["crop_rel_path"])
                    for item in preview_records
                    if item.get("crop_rel_path")
                }
                gallery = build_historical_error_gallery(
                    primary_samples, crop_paths_by_line=crop_rel_map
                )
                report["historical_error_gallery"] = gallery
                eval_json.write_text(
                    json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                (output_dir / "human_reviewed_error_gallery.md").write_text(
                    render_historical_error_gallery_markdown(gallery, split_name=split_name),
                    encoding="utf-8",
                )
            elif recognizer.config.profile_id == "ottoman_print":
                crop_rel_map = {
                    (
                        str(item["document_id"]),
                        str(item["page_id"]),
                        str(item["line_id"]),
                    ): str(item["crop_rel_path"])
                    for item in preview_records
                    if item.get("crop_rel_path")
                }
                gallery = build_ottoman_error_gallery(
                    primary_samples, crop_paths_by_line=crop_rel_map
                )
                report["ottoman_error_gallery"] = gallery
                eval_json.write_text(
                    json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                (output_dir / "human_reviewed_ottoman_error_gallery.md").write_text(
                    render_ottoman_error_gallery_markdown(gallery, split_name=split_name),
                    encoding="utf-8",
                )
            elif recognizer.config.profile_id == "ottoman_handwritten":
                crop_rel_map = {
                    (
                        str(item["document_id"]),
                        str(item["page_id"]),
                        str(item["line_id"]),
                    ): str(item["crop_rel_path"])
                    for item in preview_records
                    if item.get("crop_rel_path") and item.get("crop_rel_path") != "[REDACTED_NON_PUBLIC_SOURCE]"
                }
                htr_strat = build_htr_stratified_report(
                    primary_samples,
                    writer_split_audit=writer_split_audit,
                    experiment_kind=experiment_kind,
                )
                htr_gallery = build_htr_ambiguity_gallery(
                    primary_samples,
                    crop_paths_by_line=crop_rel_map,
                    writer_split_audit=writer_split_audit,
                    experiment_kind=experiment_kind,
                )
                report["htr_analysis"] = htr_strat
                report["htr_ambiguity_gallery"] = htr_gallery
                eval_json.write_text(
                    json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                (output_dir / "htr_analysis.json").write_text(
                    json.dumps(htr_strat, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                (output_dir / "htr_writer_stratified_report.md").write_text(
                    render_htr_stratified_markdown(htr_strat, split_name=split_name),
                    encoding="utf-8",
                )
                (output_dir / "htr_ambiguity_gallery.md").write_text(
                    render_htr_ambiguity_gallery_markdown(htr_gallery, split_name=split_name),
                    encoding="utf-8",
                )
            elif recognizer.config.profile_id == "ar_handwritten":
                crop_rel_map = {
                    (
                        str(item["document_id"]),
                        str(item["page_id"]),
                        str(item["line_id"]),
                    ): str(item["crop_rel_path"])
                    for item in preview_records
                    if item.get("crop_rel_path") and item.get("crop_rel_path") != "[REDACTED_NON_PUBLIC_SOURCE]"
                }
                ar_htr_strat = build_ar_htr_stratified_report(
                    primary_samples,
                    writer_split_audit=writer_split_audit,
                    experiment_kind=experiment_kind,
                )
                ar_htr_gallery = build_ar_htr_dispute_and_failure_gallery(
                    primary_samples,
                    crop_paths_by_line=crop_rel_map,
                    writer_split_audit=writer_split_audit,
                    experiment_kind=experiment_kind,
                )
                report["ar_htr_analysis"] = ar_htr_strat
                report["ar_htr_dispute_gallery"] = ar_htr_gallery
                eval_json.write_text(
                    json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                (output_dir / "ar_htr_analysis.json").write_text(
                    json.dumps(ar_htr_strat, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                (output_dir / "ar_htr_stratified_report.md").write_text(
                    render_ar_htr_stratified_markdown(ar_htr_strat, split_name=split_name),
                    encoding="utf-8",
                )
                (output_dir / "ar_htr_dispute_and_failure_gallery.md").write_text(
                    render_ar_htr_dispute_gallery_markdown(ar_htr_gallery, split_name=split_name),
                    encoding="utf-8",
                )

    return report


def run_self_test() -> int:
    """Evaluate a tiny random checkpoint against a temp synthetic Turkish manifest."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        exp_dir = tmp_dir / "exp"
        art = prepare_tr_synthetic_experiment(
            exp_dir, num_documents=4, pages_per_document=1, lines_per_page=4, seed=42
        )
        charset = CharacterSet.for_profile("tr_latin_print")
        mcfg = CRNNModelConfig.from_template_and_charset(
            DEFAULT_MODELS_DIR / "crnn_tiny_smoke_v1.json", charset
        )
        model = CRNNRecognizer(mcfg)
        ckpt = tmp_dir / "tiny.pt"
        save_model_checkpoint(ckpt, model=model, charset=charset)

        rep_dir = tmp_dir / "reports"
        report = evaluate_checkpoint_on_manifest(
            checkpoint_path=ckpt,
            manifest_path=art.manifest_path,
            data_root=exp_dir,
            document_metadata_path=art.document_metadata_path,
            split_name="test",
            primary_recipe="no_preprocessing",
            compare_recipes=["no_preprocessing", "tr_latin_line_clean"],
            device=torch.device("cpu"),
            output_dir=rep_dir,
        )
        assert (rep_dir / "evaluation_report.json").exists()
        assert (rep_dir / "error_analysis_report.md").exists()
        assert report["evaluation"]["overall"]["raw"]["line_count"] > 0
    print("[PASS] Phase P06 evaluation CLI self-test passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="Evaluate a P06 checkpoint and produce CER/WER error analysis.")
    parser.add_argument("--checkpoint", type=Path, help="Path to trained .pt checkpoint.")
    parser.add_argument("--manifest", type=Path, help="Path to p04_dataset_split_manifest_v1 JSON.")
    parser.add_argument("--registry", type=Path, default=None, help="Optional source registry CSV path (for CLI provenance parity).")
    parser.add_argument("--data-root", type=Path, default=None, help="Base directory for manifest relative paths.")
    parser.add_argument("--document-metadata", type=Path, default=None, help="Optional document metadata JSON.")
    parser.add_argument("--htr-line-metadata", type=Path, default=None, help="Optional p10_ottoman_htr_line_metadata_v1 JSON.")
    parser.add_argument("--writer-split-audit", type=Path, default=None, help="Optional p10_writer_split_audit_v1 JSON.")
    parser.add_argument("--split", choices=("val", "test"), default="test", help="Split to evaluate.")
    parser.add_argument("--preprocessing-recipe", type=str, default="no_preprocessing")
    parser.add_argument(
        "--compare-recipes",
        nargs="*",
        default=[],
        help="Optional preprocessing recipes to compare side-by-side.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/p06_reports"))
    parser.add_argument("--allow-page-split", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-test and exit.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.checkpoint or not args.manifest:
        parser.error("--checkpoint and --manifest are required unless --self-test is passed.")

    device = _resolve_device(args.device)
    report = evaluate_checkpoint_on_manifest(
        checkpoint_path=args.checkpoint,
        manifest_path=args.manifest,
        data_root=args.data_root,
        document_metadata_path=args.document_metadata,
        split_name=args.split,
        primary_recipe=args.preprocessing_recipe,
        compare_recipes=list(args.compare_recipes),
        device=device,
        output_dir=args.output_dir,
        allow_page_split=args.allow_page_split,
        htr_line_metadata_path=args.htr_line_metadata,
        writer_split_audit_path=args.writer_split_audit,
    )
    raw_m = report["evaluation"]["overall"]["raw"]  # type: ignore[index]
    norm_m = report["evaluation"]["overall"]["normalized"]  # type: ignore[index]
    print(
        f"[DONE] Evaluated split='{args.split}' | lines={raw_m['line_count']} | "
        f"raw_CER={raw_m['micro_cer']:.4f} raw_WER={raw_m['micro_wer']:.4f} "
        f"exact={raw_m['exact_line_match_rate']:.2%} | "
        f"norm_CER={norm_m['micro_cer']:.4f} norm_WER={norm_m['micro_wer']:.4f}"
    )
    print(f"Reports saved under: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
