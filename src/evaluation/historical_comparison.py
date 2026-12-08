"""Policy-aware historical error gallery and controlled modern-vs-historical Arabic benchmark (P08)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import html
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from src.evaluation.metrics import (
    EditOperationKind,
    EvaluatedLineSample,
    aggregate_line_metrics,
    build_evaluated_line_sample,
    evaluate_line_predictions,
)
from src.unicode_text.arabic_unicode import (
    ARABIC_HISTORICAL_ARCHAIC_LETTERS,
    ARABIC_HISTORICAL_RUBRIC_SYMBOLS,
    fold_historical_arabic_archaic_letters_for_search,
    normalize_arabic_alef_variants_for_search,
)

if TYPE_CHECKING:
    from src.datasets.validation import ResolvedLineRecord

_HISTORICAL_OUT_OF_MODERN_VOCAB_CHARS: frozenset[str] = (
    ARABIC_HISTORICAL_ARCHAIC_LETTERS | ARABIC_HISTORICAL_RUBRIC_SYMBOLS
)

_EQUIV_VARIANT_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"ڢ", "ف"}),
    frozenset({"ڧ", "ٯ", "ق"}),
    frozenset({"ٮ", "ب", "ت", "ث", "ن", "ي"}),
    frozenset({"أ", "إ", "آ", "ا"}),
)


def _are_policy_variant_pair(ref_ch: str, hyp_ch: str) -> bool:
    return any(ref_ch in grp and hyp_ch in grp for grp in _EQUIV_VARIANT_GROUPS)


def classify_historical_line_against_policy(sample: EvaluatedLineSample) -> tuple[str, str]:
    """Classify a historical OCR output against ``ar_historical_diplomatic_v1`` rules.

    Prevents treating combining-order/NFC equivalences, optional vocalization differences,
    or historical orthographic variants blindly as identical to severe visual errors.
    """
    if sample.pred_text_raw == sample.ref_text_raw:
        return (
            "exact_diplomatic_match",
            "Prediction matches raw diplomatic ground truth byte-for-byte.",
        )

    if sample.pred_text_normalized == sample.ref_text_normalized:
        return (
            "policy_compliant_nfc_or_spacing_equivalence",
            "Differs only in Unicode NFC combining order or horizontal space normalization; "
            "verify ground truth NFC consistency rather than penalizing visual recognition.",
        )

    if sample.pred_text_search == sample.ref_text_search:
        return (
            "diacritic_or_tatweel_difference_only",
            "Consonantal skeleton matches verbatim; discrepancy is confined to harakat or tatweel "
            "(reportable under diplomatic raw CER while text_search matches).",
        )

    ref_folded = normalize_arabic_alef_variants_for_search(
        fold_historical_arabic_archaic_letters_for_search(sample.ref_text_search)
    )
    pred_folded = normalize_arabic_alef_variants_for_search(
        fold_historical_arabic_archaic_letters_for_search(sample.pred_text_search)
    )
    if ref_folded == pred_folded:
        return (
            "historical_orthographic_or_archaic_variant_confusion",
            "Differs only by archaic/Maghrebi pointing or alef-hamza variants (e.g., ڢ/ف, ڧ/ٯ/ق, أ/ا) "
            "plus optional marks; consult ar_historical_diplomatic_v1 before labeling as random error.",
        )

    variant_subs = 0
    non_variant_edits = 0
    for op in sample.raw_metrics.char_alignment.ops:
        if op.op == EditOperationKind.MATCH:
            continue
        if op.op == EditOperationKind.SUBSTITUTION:
            assert op.ref_token is not None and op.hyp_token is not None
            if _are_policy_variant_pair(op.ref_token, op.hyp_token):
                variant_subs += 1
            else:
                non_variant_edits += 1
        else:
            non_variant_edits += 1

    if variant_subs > 0 and non_variant_edits == 0:
        return (
            "historical_orthographic_or_archaic_variant_confusion",
            "Differs strictly on historical dotless/Maghrebi/alef variant substitutions (e.g., ٮ vs. ب/ت/ن, "
            "ڢ vs. ف, ڧ/ٯ vs. ق); inspect physical scan crop with domain reviewer.",
        )

    return (
        "true_visual_recognition_error",
        "Contains base-character, dot, ligature, punctuation, or Bidi digit recognition errors "
        "beyond diplomatic variant policy.",
    )


def _format_gallery_entry(
    sample: EvaluatedLineSample,
    *,
    category: str,
    reviewer_guidance: str,
    crop_rel_path: str | None = None,
) -> dict[str, Any]:
    ref_cps = " ".join(f"U+{ord(ch):04X}" for ch in sample.ref_text_raw)
    pred_cps = " ".join(f"U+{ord(ch):04X}" for ch in sample.pred_text_raw)
    return {
        "document_id": sample.document_id,
        "source_id": sample.source_id,
        "page_id": sample.page_id,
        "line_id": sample.line_id,
        "printing_period": sample.printing_period,
        "printing_region": sample.printing_region,
        "font_style": sample.font_style,
        "scan_quality": sample.scan_quality,
        "damage_level": sample.damage_level,
        "diacritics_status": sample.diacritics_status,
        "diacritic_density": sample.diacritic_density,
        "diacritic_density_bucket": sample.diacritic_density_bucket,
        "policy_category": category,
        "reviewer_guidance": reviewer_guidance,
        "ref_text_raw": sample.ref_text_raw,
        "pred_text_raw": sample.pred_text_raw,
        "ref_codepoints_hex": ref_cps,
        "pred_codepoints_hex": pred_cps,
        "raw_cer": round(sample.raw_metrics.cer, 6),
        "raw_wer": round(sample.raw_metrics.wer, 6),
        "search_cer": round((sample.search_metrics or sample.normalized_metrics).cer, 6),
        "confidence": round(sample.confidence, 4) if sample.confidence is not None else None,
        "crop_rel_path": crop_rel_path,
    }


def build_historical_error_gallery(
    samples: Sequence[EvaluatedLineSample],
    *,
    crop_paths_by_line: dict[tuple[str, str, str], str] | None = None,
    max_per_category: int = 5,
) -> dict[str, Any]:
    """Build a policy-consulted error gallery grouping historical lines for human review."""
    counts: Counter[str] = Counter()
    buckets: dict[str, list[tuple[EvaluatedLineSample, str]]] = defaultdict(list)

    for sample in samples:
        category, guidance = classify_historical_line_against_policy(sample)
        counts[category] += 1
        buckets[category].append((sample, guidance))

    ordered_categories = (
        "exact_diplomatic_match",
        "policy_compliant_nfc_or_spacing_equivalence",
        "diacritic_or_tatweel_difference_only",
        "historical_orthographic_or_archaic_variant_confusion",
        "true_visual_recognition_error",
    )

    entries_by_category: dict[str, list[dict[str, Any]]] = {}
    for cat in ordered_categories:
        items = buckets.get(cat, [])
        if cat == "exact_diplomatic_match":
            # Prefer historical lines containing archaic glyphs / diacritics for review visibility.
            items_sorted = sorted(
                items,
                key=lambda pair: (
                    -sum(
                        1
                        for ch in pair[0].ref_text_raw
                        if ch in _HISTORICAL_OUT_OF_MODERN_VOCAB_CHARS or ch == "\u0670"
                    ),
                    -len(pair[0].ref_text_raw),
                    pair[0].document_id,
                    pair[0].line_id,
                ),
            )
        elif cat == "true_visual_recognition_error":
            # Include a mix of severe-damage errors and lowest-CER near misses.
            items_sorted = sorted(
                items,
                key=lambda pair: (
                    0 if pair[0].damage_level == "severe" else 1,
                    -pair[0].raw_metrics.cer,
                    pair[0].document_id,
                    pair[0].line_id,
                ),
            )
        else:
            items_sorted = sorted(
                items,
                key=lambda pair: (pair[0].raw_metrics.cer, pair[0].document_id, pair[0].line_id),
            )

        formatted: list[dict[str, Any]] = []
        for sample, guidance in items_sorted[:max_per_category]:
            crop_rel = (
                crop_paths_by_line.get((sample.document_id, sample.page_id, sample.line_id))
                if crop_paths_by_line
                else None
            )
            formatted.append(
                _format_gallery_entry(
                    sample,
                    category=cat,
                    reviewer_guidance=guidance,
                    crop_rel_path=crop_rel,
                )
            )
        entries_by_category[cat] = formatted

    return {
        "schema_version": "p08_historical_error_gallery_v1",
        "policy_id": "ar_historical_diplomatic_v1",
        "total_lines": len(samples),
        "category_counts": {cat: counts.get(cat, 0) for cat in ordered_categories},
        "entries_by_category": entries_by_category,
    }


def render_historical_error_gallery_markdown(
    gallery: dict[str, Any],
    *,
    split_name: str = "test",
) -> str:
    """Render a beginner- and philologist-friendly Markdown error gallery."""
    lines: list[str] = [
        f"# MIRAS OCR Phase P08 Human-Reviewed Historical Error Gallery (`{split_name}` split)",
        "",
        f"- **Editorial Policy:** `{gallery['policy_id']}`",
        f"- **Total Evaluated Lines:** {gallery['total_lines']}",
        "",
        "## 1. Policy-Consulted Classification Summary",
        "",
        "| Policy Category | Count | Share |",
        "|---|---:|---:|",
    ]
    total = max(1, int(gallery["total_lines"]))
    for cat, cnt in gallery["category_counts"].items():
        lines.append(f"| `{cat}` | {cnt} | {cnt / total:.2%} |")

    titles = {
        "exact_diplomatic_match": "2. Exact Diplomatic Matches",
        "policy_compliant_nfc_or_spacing_equivalence": "3. Policy-Compliant NFC / Spacing Equivalences",
        "diacritic_or_tatweel_difference_only": "4. Diacritic / Tatweel Differences Only",
        "historical_orthographic_or_archaic_variant_confusion": "5. Historical Orthographic & Archaic Variant Confusions (Consult Policy)",
        "true_visual_recognition_error": "6. True Visual Recognition Errors",
    }
    for cat, heading in titles.items():
        lines.extend(["", f"## {heading}", ""])
        items = gallery["entries_by_category"].get(cat, [])
        if not items:
            lines.append("_No lines in this category._")
            continue
        for item in items:
            lines.extend(
                [
                    f"### `{item['document_id']}/{item['page_id']}/{item['line_id']}`",
                    f"- **Period / Style / Damage:** `{item['printing_period']}` | `{item['font_style']}` | `damage={item['damage_level']}` | `diacritic_density={item['diacritic_density']}` (`{item['diacritic_density_bucket']}`)",
                    f"- **Metrics:** `raw_CER={item['raw_cer']:.4f}`, `raw_WER={item['raw_wer']:.4f}`, `search_CER={item['search_cer']:.4f}`",
                    f"- **REF raw :** `{item['ref_text_raw']}`",
                    f"- **PRED raw:** `{item['pred_text_raw']}`",
                    f"- **Reviewer Guidance:** {item['reviewer_guidance']}",
                    "",
                ]
            )
    return "\n".join(lines).rstrip() + "\n"


def _group_raw(samples: Sequence[EvaluatedLineSample], key_fn: Any) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[EvaluatedLineSample]] = defaultdict(list)
    for s in samples:
        buckets[str(key_fn(s))].append(s)
    return {
        key: aggregate_line_metrics(item.raw_metrics for item in buckets[key]).to_dict()
        for key in sorted(buckets)
    }


def _evaluate_recognizer_on_historical_records(
    *,
    recognizer: Any,
    records: tuple[ResolvedLineRecord, ...],
    split_name: str,
    recipe_name: str,
    doc_metadata: dict[str, dict[str, Any]],
    batch_size: int = 16,
) -> list[EvaluatedLineSample]:
    """Run ``recognizer`` on historical line images and evaluate under ``ar_historical_norm_v1``."""
    from src.datasets.line_dataset import _load_crop_uint8_array, load_preprocessing_recipe

    prep = load_preprocessing_recipe(recipe_name)
    raw_arrays: list[Any] = []
    for rec in records:
        arr = _load_crop_uint8_array(rec)
        if prep is not None:
            arr = prep.run(arr).output_image.data
        raw_arrays.append(arr)

    samples: list[EvaluatedLineSample] = []
    for start in range(0, len(records), batch_size):
        chunk_recs = records[start : start + batch_size]
        chunk_imgs = raw_arrays[start : start + batch_size]
        preds = recognizer.predict_batch(
            chunk_imgs,
            document_ids=[r.entry["document_id"] for r in chunk_recs],
            page_ids=[r.entry["page_id"] for r in chunk_recs],
            line_ids=[r.entry["line_id"] for r in chunk_recs],
            reading_orders=[r.entry["order_index"] for r in chunk_recs],
        )
        for rec, pred in zip(chunk_recs, preds):
            entry = rec.entry
            dmeta = doc_metadata.get(entry["document_id"], {})
            samples.append(
                build_evaluated_line_sample(
                    line_id=entry["line_id"],
                    document_id=entry["document_id"],
                    source_id=entry["source_id"],
                    page_id=entry["page_id"],
                    profile_id="ar_historical_print",
                    ref_text_raw=entry["text_raw"],
                    pred_text_raw=pred.text_raw,
                    normalization_policy_id="ar_historical_norm_v1",
                    confidence=pred.confidence,
                    font_style=str(dmeta.get("typeface_or_print_style", dmeta.get("font_style", "unspecified"))),
                    scan_quality=str(dmeta.get("scan_quality", "unspecified")),
                    preprocessing_recipe=recipe_name,
                    diacritics_status=str(entry.get("diacritics_status", "not_applicable")),
                    printing_period=str(dmeta.get("printing_period", "unspecified")),
                    printing_region=str(dmeta.get("printing_region", "unspecified")),
                    damage_level=str(dmeta.get("damage_level", "unspecified")),
                )
            )
    return samples


def run_controlled_historical_vs_modern_comparison(
    *,
    historical_checkpoint: str | Path,
    modern_checkpoint: str | Path,
    historical_manifest: str | Path,
    data_root: str | Path | None = None,
    document_metadata_path: str | Path | None = None,
    split_name: str = "test",
    historical_recipe: str = "no_preprocessing",
    modern_recipe: str = "no_preprocessing",
    device: str | torch.device = "cpu",
    output_dir: str | Path | None = None,
    allow_page_split: bool = False,
) -> dict[str, Any]:
    """Compare ``ar_historical_print`` vs. ``ar_modern_print`` independently on held-out historical lines."""
    from src.datasets.validation import validate_split_manifest_for_training
    from src.recognition import LineRecognizer

    torch_dev = torch.device(device) if not isinstance(device, torch.device) else device
    hist_rec = LineRecognizer.from_checkpoint(
        historical_checkpoint,
        device=torch_dev,
        expected_profile_id="ar_historical_print",
        preprocessing_recipe=historical_recipe,
    )
    mod_rec = LineRecognizer.from_checkpoint(
        modern_checkpoint,
        device=torch_dev,
        expected_profile_id="ar_modern_print",
        preprocessing_recipe=modern_recipe,
    )

    val_report, splits = validate_split_manifest_for_training(
        historical_manifest,
        data_root=data_root,
        expected_profile_id="ar_historical_print",
        charset=hist_rec.charset,
        model_config=hist_rec.config,
        require_document_split=not allow_page_split,
        document_metadata_path=document_metadata_path,
    )

    doc_metadata: dict[str, dict[str, Any]] = {}
    if document_metadata_path is not None and Path(document_metadata_path).exists():
        raw_meta = json.loads(Path(document_metadata_path).read_text(encoding="utf-8"))
        doc_metadata = dict(raw_meta.get("documents", raw_meta))

    target_records = splits[split_name]
    hist_samples = _evaluate_recognizer_on_historical_records(
        recognizer=hist_rec,
        records=target_records,
        split_name=split_name,
        recipe_name=historical_recipe,
        doc_metadata=doc_metadata,
    )
    mod_samples = _evaluate_recognizer_on_historical_records(
        recognizer=mod_rec,
        records=target_records,
        split_name=split_name,
        recipe_name=modern_recipe,
        doc_metadata=doc_metadata,
    )

    hist_eval = evaluate_line_predictions(hist_samples, normalization_policy_id="ar_historical_norm_v1")
    mod_eval = evaluate_line_predictions(mod_samples, normalization_policy_id="ar_historical_norm_v1")

    modern_vocab_set = set(mod_rec.charset.characters)
    archaic_oov_chars = sorted(set(hist_rec.charset.characters) - modern_vocab_set)

    def _partition_oov(samples: Sequence[EvaluatedLineSample]) -> dict[str, Any]:
        with_oov = [s for s in samples if any(ch in archaic_oov_chars for ch in s.ref_text_raw)]
        without_oov = [s for s in samples if not any(ch in archaic_oov_chars for ch in s.ref_text_raw)]
        return {
            "lines_with_archaic_oov_chars": aggregate_line_metrics(s.raw_metrics for s in with_oov).to_dict(),
            "lines_without_archaic_oov_chars": aggregate_line_metrics(s.raw_metrics for s in without_oov).to_dict(),
        }

    strat_axes = {
        "by_printing_period": lambda s: s.printing_period,
        "by_font_style": lambda s: s.font_style,
        "by_damage_level": lambda s: s.damage_level,
        "by_scan_quality": lambda s: s.scan_quality,
        "by_diacritic_density": lambda s: s.diacritic_density_bucket,
    }
    stratified_comparison: dict[str, dict[str, Any]] = {}
    for axis_name, fn in strat_axes.items():
        h_grp = _group_raw(hist_samples, fn)
        m_grp = _group_raw(mod_samples, fn)
        stratified_comparison[axis_name] = {
            k: {
                "ar_historical_print": h_grp[k],
                "ar_modern_print": m_grp[k],
                "cer_reduction_absolute": round(
                    float(m_grp[k]["micro_cer"]) - float(h_grp[k]["micro_cer"]), 6
                ),
            }
            for k in sorted(h_grp)
        }

    # Select side-by-side comparison examples highlighting largest historical improvements and archaic OOV lines.
    paired = list(zip(hist_samples, mod_samples, target_records))
    paired_sorted = sorted(
        paired,
        key=lambda item: (
            -(item[1].raw_metrics.cer - item[0].raw_metrics.cer),
            -sum(1 for ch in item[0].ref_text_raw if ch in archaic_oov_chars),
            item[0].line_id,
        ),
    )
    examples: list[dict[str, Any]] = []
    for h_s, m_s, rec in paired_sorted[:10]:
        examples.append(
            {
                "document_id": h_s.document_id,
                "page_id": h_s.page_id,
                "line_id": h_s.line_id,
                "printing_period": h_s.printing_period,
                "font_style": h_s.font_style,
                "damage_level": h_s.damage_level,
                "contains_archaic_oov_for_modern": any(ch in archaic_oov_chars for ch in h_s.ref_text_raw),
                "ref_text_raw": h_s.ref_text_raw,
                "historical_pred_raw": h_s.pred_text_raw,
                "historical_raw_cer": round(h_s.raw_metrics.cer, 6),
                "modern_pred_raw": m_s.pred_text_raw,
                "modern_raw_cer": round(m_s.raw_metrics.cer, 6),
                "crop_path": str(rec.resolved_image_path),
            }
        )

    hist_raw_cer = float(hist_eval["overall"]["raw"]["micro_cer"])
    mod_raw_cer = float(mod_eval["overall"]["raw"]["micro_cer"])
    report: dict[str, Any] = {
        "schema_version": "p08_controlled_historical_vs_modern_comparison_v1",
        "split_name": split_name,
        "dataset_version": val_report.dataset_version,
        "manifest_content_sha256": val_report.manifest_content_sha256,
        "evaluated_line_count": len(target_records),
        "archaic_chars_absent_from_modern_vocab": archaic_oov_chars,
        "models": {
            "ar_historical_print": {
                "checkpoint_path": str(Path(historical_checkpoint).resolve()),
                "charset_policy_id": hist_rec.charset.charset_policy_id,
                "charset_vocab_size": hist_rec.charset.vocab_size,
                "preprocessing_recipe": historical_recipe,
                "evaluation": hist_eval,
                "oov_partition_raw": _partition_oov(hist_samples),
            },
            "ar_modern_print": {
                "checkpoint_path": str(Path(modern_checkpoint).resolve()),
                "charset_policy_id": mod_rec.charset.charset_policy_id,
                "charset_vocab_size": mod_rec.charset.vocab_size,
                "preprocessing_recipe": modern_recipe,
                "evaluation": mod_eval,
                "oov_partition_raw": _partition_oov(mod_samples),
            },
        },
        "delta": {
            "raw_micro_cer_modern_minus_historical": round(mod_raw_cer - hist_raw_cer, 6),
            "raw_micro_wer_modern_minus_historical": round(
                float(mod_eval["overall"]["raw"]["micro_wer"])
                - float(hist_eval["overall"]["raw"]["micro_wer"]),
                6,
            ),
        },
        "stratified_comparison": stratified_comparison,
        "comparison_examples": examples,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "controlled_comparison_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (out / "controlled_comparison_report.md").write_text(
            render_controlled_comparison_markdown(report),
            encoding="utf-8",
        )
        (out / "controlled_comparison_rtl_preview.html").write_text(
            render_controlled_comparison_html_preview(report),
            encoding="utf-8",
        )

    return report


def render_controlled_comparison_markdown(report: dict[str, Any]) -> str:
    """Render a side-by-side Markdown report for the P08 vs. P07 controlled comparison."""
    h_mod = report["models"]["ar_historical_print"]
    m_mod = report["models"]["ar_modern_print"]
    h_ov = h_mod["evaluation"]["overall"]
    m_ov = m_mod["evaluation"]["overall"]

    lines: list[str] = [
        f"# MIRAS OCR Controlled Comparison: `ar_historical_print` vs. `ar_modern_print` (`{report['split_name']}` split)",
        "",
        f"- **Dataset Version:** `{report['dataset_version']}` (`{report['evaluated_line_count']}` held-out historical lines)",
        f"- **Archaic Historical Characters Absent from `ar_modern_print_v1`:** `{' '.join(report['archaic_chars_absent_from_modern_vocab'])}`",
        f"- **Raw Micro CER Advantage (Modern minus Historical):** `{report['delta']['raw_micro_cer_modern_minus_historical']:+.4f}`",
        "",
        "## 1. Overall Side-by-Side Metrics",
        "",
        "| Model Profile | Vocab Size | Raw Micro CER | Raw Micro WER | Exact Line Match | Search Micro CER | Historical-Folded Search CER |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, mod in (("ar_historical_print", h_mod), ("ar_modern_print", m_mod)):
        ov = mod["evaluation"]["overall"]
        hist_f = mod["evaluation"]["arabic_tokenization_diagnostics"].get(
            "search_historical_archaic_folded", {}
        )
        lines.append(
            f"| `{label}` | {mod['charset_vocab_size']} | "
            f"{ov['raw']['micro_cer']:.4f} ({ov['raw']['micro_cer']:.2%}) | "
            f"{ov['raw']['micro_wer']:.4f} ({ov['raw']['micro_wer']:.2%}) | "
            f"{ov['raw']['exact_line_matches']}/{ov['raw']['line_count']} | "
            f"{ov['search_diacritic_insensitive']['micro_cer']:.4f} | "
            f"{hist_f.get('micro_cer', 0.0):.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Isolating Vocabulary Boundary (`OOV`) vs. Historical Visual Domain Shift",
            "",
            "| Subset | Lines | `ar_historical_print` Raw CER | `ar_modern_print` Raw CER | `ar_historical_print` Raw WER | `ar_modern_print` Raw WER |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for key, label in (
        ("lines_with_archaic_oov_chars", "Lines WITH archaic/Maghrebi chars (ٮ ٯ ڢ ڧ ٭)"),
        ("lines_without_archaic_oov_chars", "Lines WITHOUT archaic chars (shared modern Arabic vocab)"),
    ):
        ho = h_mod["oov_partition_raw"][key]
        mo = m_mod["oov_partition_raw"][key]
        lines.append(
            f"| {label} | {ho['line_count']} | {ho['micro_cer']:.4f} ({ho['micro_cer']:.2%}) | "
            f"{mo['micro_cer']:.4f} ({mo['micro_cer']:.2%}) | {ho['micro_wer']:.4f} | {mo['micro_wer']:.4f} |"
        )

    for axis, heading in (
        ("by_printing_period", "3. Comparison by Printing Period"),
        ("by_font_style", "4. Comparison by Typeface / Print Style"),
        ("by_damage_level", "5. Comparison by Damage Level"),
        ("by_diacritic_density", "6. Comparison by Diacritic Density"),
    ):
        lines.extend(
            [
                "",
                f"## {heading}",
                "",
                "| Group | Lines | `ar_historical_print` Raw CER | `ar_modern_print` Raw CER | Absolute CER Reduction |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for grp, vals in report["stratified_comparison"][axis].items():
            hv = vals["ar_historical_print"]
            mv = vals["ar_modern_print"]
            lines.append(
                f"| `{grp}` | {hv['line_count']} | {hv['micro_cer']:.4f} | {mv['micro_cer']:.4f} | "
                f"{vals['cer_reduction_absolute']:+.4f} |"
            )

    lines.extend(["", "## 7. Side-by-Side Line Examples", ""])
    for ex in report["comparison_examples"][:6]:
        lines.extend(
            [
                f"- `{ex['document_id']}/{ex['line_id']}` (`{ex['printing_period']}`, `damage={ex['damage_level']}`, `archaic_oov={ex['contains_archaic_oov_for_modern']}`):",
                f"  - REF (`text_raw`)       : `{ex['ref_text_raw']}`",
                f"  - `ar_historical_print`  : `{ex['historical_pred_raw']}` (CER={ex['historical_raw_cer']:.4f})",
                f"  - `ar_modern_print`      : `{ex['modern_pred_raw']}` (CER={ex['modern_raw_cer']:.4f})",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def render_controlled_comparison_html_preview(report: dict[str, Any]) -> str:
    """Render an RTL-aware HTML side-by-side preview of historical vs. modern predictions."""
    cards: list[str] = []
    for ex in report.get("comparison_examples", []):
        cards.append(
            "<article class=\"card\">"
            f"<header><strong>{html.escape(str(ex['document_id']))} / {html.escape(str(ex['line_id']))}</strong> "
            f"({html.escape(str(ex['printing_period']))}, damage={html.escape(str(ex['damage_level']))})</header>"
            f'<div class="row"><span class="lbl">REF raw:</span> <bdi dir="rtl" class="ar">{html.escape(str(ex["ref_text_raw"]))}</bdi></div>'
            f'<div class="row"><span class="lbl">HIST ({ex["historical_raw_cer"]:.3f}):</span> <bdi dir="rtl" class="ar">{html.escape(str(ex["historical_pred_raw"]))}</bdi></div>'
            f'<div class="row"><span class="lbl">MOD ({ex["modern_raw_cer"]:.3f}):</span> <bdi dir="rtl" class="ar">{html.escape(str(ex["modern_pred_raw"]))}</bdi></div>'
            "</article>"
        )
    body = "\n".join(cards) if cards else "<p>No examples available.</p>"
    return (
        "<!DOCTYPE html>\n"
        '<html lang="ar" dir="rtl">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        "  <title>MIRAS OCR Controlled Comparison (P08 vs P07)</title>\n"
        "  <style>\n"
        "    body { font-family: 'Segoe UI', Tahoma, Arial, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }\n"
        "    .card { background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px 16px; margin-bottom: 12px; }\n"
        "    .card header { font-size: 0.85rem; color: #475569; margin-bottom: 8px; direction: ltr; text-align: left; }\n"
        "    .row { margin: 4px 0; font-size: 1.05rem; }\n"
        "    .lbl { display: inline-block; min-width: 145px; font-size: 0.85rem; color: #64748b; direction: ltr; }\n"
        "    .ar { font-family: 'Times New Roman', Tahoma, Arial, sans-serif; font-size: 1.25rem; }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        f"  <h1>MIRAS OCR Controlled Comparison: ar_historical_print vs ar_modern_print ({html.escape(str(report['split_name']))})</h1>\n"
        f"  {body}\n"
        "</body>\n"
        "</html>\n"
    )
