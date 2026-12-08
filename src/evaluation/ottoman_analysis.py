"""Ottoman Turkish printed (matbu) specialist confusion analysis, policy gallery, and cross-profile benchmark (P09)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import html
import json
from pathlib import Path
import re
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
    EASTERN_ARABIC_DIGITS,
    EXTENDED_ARABIC_INDIC_DIGITS,
    OTTOMAN_PERSIAN_SPECIFIC_LETTERS,
    WESTERN_DIGITS,
    fold_ottoman_variants_for_search,
)

if TYPE_CHECKING:
    from src.datasets.validation import ResolvedLineRecord

_LATIN_ALPHA_RE = re.compile(r"[A-Za-zÇçĞğİıÖöŞşÜüÂâÎîÛû]")
_OTTOMAN_TRACKED_CHARS: tuple[str, ...] = tuple("پچژگڭکیۀہھ٭")

_THREE_DOT_GROUPS: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset("پبتثن"), "peh_vs_tooth_dots"),
    (frozenset("چجحخ"), "cheh_vs_hah_dots"),
    (frozenset("ژرزذ"), "jeh_vs_ra_zay_dots"),
    (frozenset("ڭكکگ"), "sagir_kef_vs_kef_family"),
)

_KEF_SUB_CATEGORIES: dict[tuple[str, str], str] = {
    ("ك", "ک"): "arabic_kaf_vs_keheh_typographic",
    ("ک", "ك"): "keheh_vs_arabic_kaf_typographic",
    ("گ", "ك"): "gaf_vs_unpointed_kaf",
    ("ك", "گ"): "unpointed_kaf_vs_gaf",
    ("گ", "ک"): "gaf_vs_keheh",
    ("ک", "گ"): "keheh_vs_gaf",
    ("ڭ", "ك"): "sagir_kef_vs_unpointed_kaf",
    ("ك", "ڭ"): "unpointed_kaf_vs_sagir_kef",
    ("ڭ", "ک"): "sagir_kef_vs_keheh",
    ("ک", "ڭ"): "keheh_vs_sagir_kef",
    ("ڭ", "گ"): "sagir_kef_vs_gaf",
    ("گ", "ڭ"): "gaf_vs_sagir_kef",
}

_YE_SUB_CATEGORIES: dict[tuple[str, str], str] = {
    ("ی", "ي"): "farsi_yeh_vs_arabic_yeh_typographic",
    ("ي", "ی"): "arabic_yeh_vs_farsi_yeh_typographic",
    ("ی", "ى"): "farsi_yeh_vs_alif_maqsura",
    ("ى", "ی"): "alif_maqsura_vs_farsi_yeh",
    ("ي", "ى"): "arabic_yeh_vs_alif_maqsura",
    ("ى", "ي"): "alif_maqsura_vs_arabic_yeh",
}

_HE_IZAFET_SUB_CATEGORIES: dict[tuple[str, str], str] = {
    ("ه", "ة"): "guzel_he_vs_ta_marbuta",
    ("ة", "ه"): "ta_marbuta_vs_guzel_he",
    ("ۀ", "ه"): "izafet_heh_hamza_vs_guzel_he",
    ("ه", "ۀ"): "guzel_he_vs_izafet_heh_hamza",
    ("ۀ", "ة"): "izafet_heh_hamza_vs_ta_marbuta",
    ("ة", "ۀ"): "ta_marbuta_vs_izafet_heh_hamza",
    ("ہ", "ه"): "heh_goal_vs_guzel_he",
    ("ه", "ہ"): "guzel_he_vs_heh_goal",
    ("ھ", "ه"): "heh_doachashmee_vs_guzel_he",
    ("ه", "ھ"): "guzel_he_vs_heh_doachashmee",
}

_HARMONY_GROUPS: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset("طت"), "back_tah_vs_front_teh"),
    (frozenset("صسث"), "back_sad_vs_front_seen_theh"),
    (frozenset("قكک"), "back_qaf_vs_front_kef"),
    (frozenset("ذزضظ"), "dental_sibilant_emphatic_group"),
)

_OTTOMAN_TYPOGRAPHIC_VARIANT_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"ك", "ک"}),
    frozenset({"ی", "ي"}),
    frozenset({"ه", "ۀ", "ہ", "ھ"}),
    frozenset({"أ", "إ", "آ", "ا"}),
)


def _is_ottoman_typographic_pair(ref_ch: str, hyp_ch: str) -> bool:
    return any(ref_ch in grp and hyp_ch in grp for grp in _OTTOMAN_TYPOGRAPHIC_VARIANT_GROUPS)


def collect_ottoman_specialist_confusions(samples: Sequence[EvaluatedLineSample]) -> dict[str, Any]:
    """Quantify Ottoman-specific consonant, pointing, izafet, harmony, and numeral confusions."""
    three_dot_counts: Counter[tuple[str, str, str]] = Counter()
    kef_counts: Counter[tuple[str, str, str]] = Counter()
    ye_counts: Counter[tuple[str, str, str]] = Counter()
    he_counts: Counter[tuple[str, str, str]] = Counter()
    harmony_counts: Counter[tuple[str, str, str]] = Counter()
    numeral_counts: Counter[tuple[str, str, str]] = Counter()

    tracked_ref: Counter[str] = Counter()
    tracked_err: Counter[str] = Counter()
    latin_leakage_lines = 0

    all_digits = frozenset(EASTERN_ARABIC_DIGITS + EXTENDED_ARABIC_INDIC_DIGITS + WESTERN_DIGITS)

    for sample in samples:
        if _LATIN_ALPHA_RE.search(sample.pred_text_raw):
            latin_leakage_lines += 1

        for op in sample.raw_metrics.char_alignment.ops:
            if op.op == EditOperationKind.MATCH:
                assert op.ref_token is not None
                if op.ref_token in _OTTOMAN_TRACKED_CHARS:
                    tracked_ref[op.ref_token] += 1
            elif op.op == EditOperationKind.DELETION:
                assert op.ref_token is not None
                if op.ref_token in _OTTOMAN_TRACKED_CHARS:
                    tracked_ref[op.ref_token] += 1
                    tracked_err[op.ref_token] += 1
            elif op.op == EditOperationKind.SUBSTITUTION:
                assert op.ref_token is not None and op.hyp_token is not None
                r_ch, h_ch = op.ref_token, op.hyp_token
                if r_ch in _OTTOMAN_TRACKED_CHARS:
                    tracked_ref[r_ch] += 1
                    tracked_err[r_ch] += 1

                for grp, cat in _THREE_DOT_GROUPS:
                    if r_ch in grp and h_ch in grp and (r_ch in "پچژڭ" or h_ch in "پچژڭ"):
                        three_dot_counts[(r_ch, h_ch, cat)] += 1
                if (r_ch, h_ch) in _KEF_SUB_CATEGORIES:
                    kef_counts[(r_ch, h_ch, _KEF_SUB_CATEGORIES[(r_ch, h_ch)])] += 1
                if (r_ch, h_ch) in _YE_SUB_CATEGORIES:
                    ye_counts[(r_ch, h_ch, _YE_SUB_CATEGORIES[(r_ch, h_ch)])] += 1
                if (r_ch, h_ch) in _HE_IZAFET_SUB_CATEGORIES:
                    he_counts[(r_ch, h_ch, _HE_IZAFET_SUB_CATEGORIES[(r_ch, h_ch)])] += 1
                for grp, cat in _HARMONY_GROUPS:
                    if r_ch in grp and h_ch in grp:
                        harmony_counts[(r_ch, h_ch, cat)] += 1
                if r_ch in all_digits and h_ch in all_digits:
                    numeral_counts[(r_ch, h_ch, "digit_confusion")] += 1

    tracked_rows: list[dict[str, Any]] = []
    for ch in _OTTOMAN_TRACKED_CHARS:
        tot = tracked_ref.get(ch, 0)
        err = tracked_err.get(ch, 0)
        if tot > 0:
            tracked_rows.append(
                {
                    "char": ch,
                    "codepoint": f"U+{ord(ch):04X}",
                    "ref_count": tot,
                    "errors": err,
                    "error_rate": round(err / tot, 6),
                }
            )

    def _fmt(counter: Counter[tuple[str, str, str]], limit: int = 15) -> list[dict[str, Any]]:
        return [
            {"ref": r, "pred": h, "count": cnt, "category": cat}
            for (r, h, cat), cnt in counter.most_common(limit)
        ]

    return {
        "latin_transliteration_leakage_lines": latin_leakage_lines,
        "ottoman_specific_char_stats": tracked_rows,
        "persian_ottoman_three_dot_confusions": _fmt(three_dot_counts),
        "kef_family_confusions": _fmt(kef_counts),
        "ye_and_alif_maqsura_confusions": _fmt(ye_counts),
        "he_ta_marbuta_and_izafet_confusions": _fmt(he_counts),
        "turkish_harmony_consonant_confusions": _fmt(harmony_counts),
        "numeral_script_confusions": _fmt(numeral_counts),
    }


def classify_ottoman_line_against_policy(sample: EvaluatedLineSample) -> tuple[str, str]:
    """Classify an Ottoman OCR prediction against ``ottoman_diplomatic_v1`` rules."""
    if sample.pred_text_raw == sample.ref_text_raw:
        return (
            "exact_diplomatic_match",
            "Prediction matches raw diplomatic Ottoman-script ground truth code-point for code-point.",
        )

    if sample.pred_text_normalized == sample.ref_text_normalized:
        return (
            "policy_compliant_nfc_or_spacing_equivalence",
            "Differs only in Unicode NFC combining order or horizontal space normalization; "
            "verify annotation NFC order rather than penalizing visual recognition.",
        )

    if sample.pred_text_search == sample.ref_text_search:
        return (
            "diacritic_or_tatweel_difference_only",
            "Consonantal Ottoman skeleton matches verbatim; discrepancy is confined to harakat, "
            "combining hamza, or tatweel (reportable under diplomatic raw CER while text_search matches).",
        )

    ref_folded = fold_ottoman_variants_for_search(sample.ref_text_search)
    pred_folded = fold_ottoman_variants_for_search(sample.pred_text_search)
    if ref_folded == pred_folded:
        return (
            "ottoman_typographic_or_orthographic_encoding_variant",
            "Differs only by cross-edition typographic/encoding variants (e.g., ك vs ک, ی vs ي, "
            "ۀ vs هٔ/ه, or أ/إ/آ vs ا) plus optional marks; consult ottoman_diplomatic_v1 before "
            "treating as a visual glyph error.",
        )

    variant_subs = 0
    non_variant_edits = 0
    for op in sample.raw_metrics.char_alignment.ops:
        if op.op == EditOperationKind.MATCH:
            continue
        if op.op == EditOperationKind.SUBSTITUTION:
            assert op.ref_token is not None and op.hyp_token is not None
            if _is_ottoman_typographic_pair(op.ref_token, op.hyp_token):
                variant_subs += 1
            else:
                non_variant_edits += 1
        else:
            non_variant_edits += 1

    if variant_subs > 0 and non_variant_edits == 0:
        return (
            "ottoman_typographic_or_orthographic_encoding_variant",
            "Differs strictly on Ottoman typographic code-point variants (ك/ک, ی/ي, ه/ۀ/ہ/ھ, or alef-hamza); "
            "verify printed foundry glyph convention with an Ottoman reviewer.",
        )

    return (
        "true_visual_recognition_error",
        "Contains phonemic Ottoman letter (پ/چ/ژ/گ/ڭ), dot, shape, punctuation, or Bidi digit "
        "recognition errors beyond diplomatic variant policy.",
    )


def _format_ottoman_gallery_entry(
    sample: EvaluatedLineSample,
    *,
    category: str,
    reviewer_guidance: str,
    crop_rel_path: str | None = None,
) -> dict[str, Any]:
    return {
        "document_id": sample.document_id,
        "source_id": sample.source_id,
        "page_id": sample.page_id,
        "line_id": sample.line_id,
        "printing_period": sample.printing_period,
        "printing_region": sample.printing_region,
        "font_style": sample.font_style,
        "orthographic_pointing_regime": sample.orthographic_pointing_regime,
        "scan_quality": sample.scan_quality,
        "damage_level": sample.damage_level,
        "diacritics_status": sample.diacritics_status,
        "diacritic_density": sample.diacritic_density,
        "diacritic_density_bucket": sample.diacritic_density_bucket,
        "policy_category": category,
        "reviewer_guidance": reviewer_guidance,
        "ref_text_raw": sample.ref_text_raw,
        "pred_text_raw": sample.pred_text_raw,
        "ref_codepoints_hex": " ".join(f"U+{ord(ch):04X}" for ch in sample.ref_text_raw),
        "pred_codepoints_hex": " ".join(f"U+{ord(ch):04X}" for ch in sample.pred_text_raw),
        "raw_cer": round(sample.raw_metrics.cer, 6),
        "raw_wer": round(sample.raw_metrics.wer, 6),
        "search_cer": round((sample.search_metrics or sample.normalized_metrics).cer, 6),
        "confidence": round(sample.confidence, 4) if sample.confidence is not None else None,
        "crop_rel_path": crop_rel_path,
    }


def build_ottoman_error_gallery(
    samples: Sequence[EvaluatedLineSample],
    *,
    crop_paths_by_line: dict[tuple[str, str, str], str] | None = None,
    max_per_category: int = 5,
) -> dict[str, Any]:
    """Build a policy-consulted Ottoman error gallery separating typographic variation from visual errors."""
    counts: Counter[str] = Counter()
    buckets: dict[str, list[tuple[EvaluatedLineSample, str]]] = defaultdict(list)

    for sample in samples:
        category, guidance = classify_ottoman_line_against_policy(sample)
        counts[category] += 1
        buckets[category].append((sample, guidance))

    ordered_categories = (
        "exact_diplomatic_match",
        "policy_compliant_nfc_or_spacing_equivalence",
        "diacritic_or_tatweel_difference_only",
        "ottoman_typographic_or_orthographic_encoding_variant",
        "true_visual_recognition_error",
    )

    entries_by_category: dict[str, list[dict[str, Any]]] = {}
    for cat in ordered_categories:
        items = buckets.get(cat, [])
        if cat == "exact_diplomatic_match":
            items_sorted = sorted(
                items,
                key=lambda pair: (
                    -sum(1 for ch in pair[0].ref_text_raw if ch in OTTOMAN_PERSIAN_SPECIFIC_LETTERS or ch == "٭"),
                    -len(pair[0].ref_text_raw),
                    pair[0].document_id,
                    pair[0].line_id,
                ),
            )
        elif cat == "true_visual_recognition_error":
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
                _format_ottoman_gallery_entry(
                    sample,
                    category=cat,
                    reviewer_guidance=guidance,
                    crop_rel_path=crop_rel,
                )
            )
        entries_by_category[cat] = formatted

    return {
        "schema_version": "p09_ottoman_error_gallery_v1",
        "policy_id": "ottoman_diplomatic_v1",
        "total_lines": len(samples),
        "category_counts": {cat: counts.get(cat, 0) for cat in ordered_categories},
        "entries_by_category": entries_by_category,
    }


def render_ottoman_error_gallery_markdown(
    gallery: dict[str, Any],
    *,
    split_name: str = "test",
) -> str:
    """Render an Ottoman-specialist-readable Markdown error gallery."""
    lines: list[str] = [
        f"# MIRAS OCR Phase P09 Human-Reviewed Ottoman Error Gallery (`{split_name}` split)",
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
        "ottoman_typographic_or_orthographic_encoding_variant": "5. Ottoman Typographic / Orthographic Encoding Variants (Consult Policy)",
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
                    f"- **Period / Style / Pointing / Damage:** `{item['printing_period']}` | `{item['font_style']}` | `pointing={item['orthographic_pointing_regime']}` | `damage={item['damage_level']}`",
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


def _evaluate_recognizer_on_ottoman_records(
    *,
    recognizer: Any,
    records: tuple[ResolvedLineRecord, ...],
    recipe_name: str,
    doc_metadata: dict[str, dict[str, Any]],
    batch_size: int = 16,
) -> list[EvaluatedLineSample]:
    """Run ``recognizer`` on Ottoman line crops and evaluate under ``ottoman_norm_v1``."""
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
                    profile_id="ottoman_print",
                    ref_text_raw=entry["text_raw"],
                    pred_text_raw=pred.text_raw,
                    normalization_policy_id="ottoman_norm_v1",
                    confidence=pred.confidence,
                    font_style=str(dmeta.get("typeface_or_print_style", dmeta.get("font_style", "unspecified"))),
                    scan_quality=str(dmeta.get("scan_quality", "unspecified")),
                    preprocessing_recipe=recipe_name,
                    diacritics_status=str(entry.get("diacritics_status", "not_applicable")),
                    printing_period=str(dmeta.get("printing_period", "unspecified")),
                    printing_region=str(dmeta.get("printing_region", "unspecified")),
                    damage_level=str(dmeta.get("damage_level", "unspecified")),
                    orthographic_pointing_regime=str(dmeta.get("orthographic_pointing_regime", "unspecified")),
                )
            )
    return samples


def run_controlled_ottoman_vs_arabic_comparison(
    *,
    ottoman_checkpoint: str | Path,
    modern_arabic_checkpoint: str | Path,
    historical_arabic_checkpoint: str | Path | None = None,
    ottoman_manifest: str | Path,
    data_root: str | Path | None = None,
    document_metadata_path: str | Path | None = None,
    split_name: str = "test",
    ottoman_recipe: str = "no_preprocessing",
    modern_arabic_recipe: str = "no_preprocessing",
    historical_arabic_recipe: str = "no_preprocessing",
    device: str | torch.device = "cpu",
    output_dir: str | Path | None = None,
    allow_page_split: bool = False,
) -> dict[str, Any]:
    """Compare ``ottoman_print`` vs. ``ar_modern_print`` (and optional ``ar_historical_print``) on held-out Ottoman lines."""
    from src.datasets.validation import validate_split_manifest_for_training
    from src.recognition import LineRecognizer

    torch_dev = torch.device(device) if not isinstance(device, torch.device) else device
    ota_rec = LineRecognizer.from_checkpoint(
        ottoman_checkpoint,
        device=torch_dev,
        expected_profile_id="ottoman_print",
        preprocessing_recipe=ottoman_recipe,
    )
    mod_rec = LineRecognizer.from_checkpoint(
        modern_arabic_checkpoint,
        device=torch_dev,
        expected_profile_id="ar_modern_print",
        preprocessing_recipe=modern_arabic_recipe,
    )
    hist_rec = (
        LineRecognizer.from_checkpoint(
            historical_arabic_checkpoint,
            device=torch_dev,
            expected_profile_id="ar_historical_print",
            preprocessing_recipe=historical_arabic_recipe,
        )
        if historical_arabic_checkpoint is not None
        else None
    )

    val_report, splits = validate_split_manifest_for_training(
        ottoman_manifest,
        data_root=data_root,
        expected_profile_id="ottoman_print",
        charset=ota_rec.charset,
        model_config=ota_rec.config,
        require_document_split=not allow_page_split,
        document_metadata_path=document_metadata_path,
    )

    doc_metadata: dict[str, dict[str, Any]] = {}
    if document_metadata_path is not None and Path(document_metadata_path).exists():
        raw_meta = json.loads(Path(document_metadata_path).read_text(encoding="utf-8"))
        doc_metadata = dict(raw_meta.get("documents", raw_meta))

    target_records = splits[split_name]
    ota_samples = _evaluate_recognizer_on_ottoman_records(
        recognizer=ota_rec,
        records=target_records,
        recipe_name=ottoman_recipe,
        doc_metadata=doc_metadata,
    )
    mod_samples = _evaluate_recognizer_on_ottoman_records(
        recognizer=mod_rec,
        records=target_records,
        recipe_name=modern_arabic_recipe,
        doc_metadata=doc_metadata,
    )
    hist_samples = (
        _evaluate_recognizer_on_ottoman_records(
            recognizer=hist_rec,
            records=target_records,
            recipe_name=historical_arabic_recipe,
            doc_metadata=doc_metadata,
        )
        if hist_rec is not None
        else None
    )

    ota_eval = evaluate_line_predictions(ota_samples, normalization_policy_id="ottoman_norm_v1")
    mod_eval = evaluate_line_predictions(mod_samples, normalization_policy_id="ottoman_norm_v1")
    hist_eval = (
        evaluate_line_predictions(hist_samples, normalization_policy_id="ottoman_norm_v1")
        if hist_samples is not None
        else None
    )

    modern_vocab_set = set(mod_rec.charset.characters)
    ottoman_oov_for_modern = sorted(set(ota_rec.charset.characters) - modern_vocab_set)

    def _partition_oov(samples: Sequence[EvaluatedLineSample], oov_chars: Sequence[str]) -> dict[str, Any]:
        oov_set = set(oov_chars)
        with_oov = [s for s in samples if any(ch in oov_set for ch in s.ref_text_raw)]
        without_oov = [s for s in samples if not any(ch in oov_set for ch in s.ref_text_raw)]
        return {
            "lines_with_ottoman_oov_chars": aggregate_line_metrics(s.raw_metrics for s in with_oov).to_dict(),
            "lines_without_ottoman_oov_chars": aggregate_line_metrics(s.raw_metrics for s in without_oov).to_dict(),
        }

    strat_axes = {
        "by_printing_period": lambda s: s.printing_period,
        "by_font_style": lambda s: s.font_style,
        "by_damage_level": lambda s: s.damage_level,
        "by_orthographic_pointing_regime": lambda s: s.orthographic_pointing_regime,
    }
    stratified_comparison: dict[str, dict[str, Any]] = {}
    for axis_name, fn in strat_axes.items():
        o_grp = _group_raw(ota_samples, fn)
        m_grp = _group_raw(mod_samples, fn)
        h_grp = _group_raw(hist_samples, fn) if hist_samples is not None else {}
        axis_payload: dict[str, Any] = {}
        for k in sorted(o_grp):
            row: dict[str, Any] = {
                "ottoman_print": o_grp[k],
                "ar_modern_print": m_grp[k],
                "cer_reduction_vs_modern": round(
                    float(m_grp[k]["micro_cer"]) - float(o_grp[k]["micro_cer"]), 6
                ),
            }
            if hist_samples is not None and k in h_grp:
                row["ar_historical_print"] = h_grp[k]
                row["cer_reduction_vs_historical"] = round(
                    float(h_grp[k]["micro_cer"]) - float(o_grp[k]["micro_cer"]), 6
                )
            axis_payload[k] = row
        stratified_comparison[axis_name] = axis_payload

    paired_indices = sorted(
        range(len(target_records)),
        key=lambda i: (
            -(mod_samples[i].raw_metrics.cer - ota_samples[i].raw_metrics.cer),
            -sum(1 for ch in ota_samples[i].ref_text_raw if ch in ottoman_oov_for_modern),
            ota_samples[i].line_id,
        ),
    )
    examples: list[dict[str, Any]] = []
    for idx in paired_indices[:10]:
        o_s = ota_samples[idx]
        m_s = mod_samples[idx]
        rec = target_records[idx]
        ex_item: dict[str, Any] = {
            "document_id": o_s.document_id,
            "page_id": o_s.page_id,
            "line_id": o_s.line_id,
            "printing_period": o_s.printing_period,
            "font_style": o_s.font_style,
            "orthographic_pointing_regime": o_s.orthographic_pointing_regime,
            "damage_level": o_s.damage_level,
            "contains_ottoman_oov_for_modern": any(ch in ottoman_oov_for_modern for ch in o_s.ref_text_raw),
            "ref_text_raw": o_s.ref_text_raw,
            "ottoman_pred_raw": o_s.pred_text_raw,
            "ottoman_raw_cer": round(o_s.raw_metrics.cer, 6),
            "modern_arabic_pred_raw": m_s.pred_text_raw,
            "modern_arabic_raw_cer": round(m_s.raw_metrics.cer, 6),
            "crop_path": str(rec.resolved_image_path),
        }
        if hist_samples is not None:
            h_s = hist_samples[idx]
            ex_item["historical_arabic_pred_raw"] = h_s.pred_text_raw
            ex_item["historical_arabic_raw_cer"] = round(h_s.raw_metrics.cer, 6)
        examples.append(ex_item)

    models_payload: dict[str, Any] = {
        "ottoman_print": {
            "checkpoint_path": str(Path(ottoman_checkpoint).resolve()),
            "charset_policy_id": ota_rec.charset.charset_policy_id,
            "charset_version": ota_rec.charset.charset_version,
            "charset_vocab_size": ota_rec.charset.vocab_size,
            "preprocessing_recipe": ottoman_recipe,
            "evaluation": ota_eval,
            "oov_partition_vs_modern_raw": _partition_oov(ota_samples, ottoman_oov_for_modern),
        },
        "ar_modern_print": {
            "checkpoint_path": str(Path(modern_arabic_checkpoint).resolve()),
            "charset_policy_id": mod_rec.charset.charset_policy_id,
            "charset_version": mod_rec.charset.charset_version,
            "charset_vocab_size": mod_rec.charset.vocab_size,
            "preprocessing_recipe": modern_arabic_recipe,
            "evaluation": mod_eval,
            "oov_partition_vs_modern_raw": _partition_oov(mod_samples, ottoman_oov_for_modern),
        },
    }
    ota_raw_cer = float(ota_eval["overall"]["raw"]["micro_cer"])
    mod_raw_cer = float(mod_eval["overall"]["raw"]["micro_cer"])
    delta_payload: dict[str, Any] = {
        "raw_micro_cer_modern_arabic_minus_ottoman": round(mod_raw_cer - ota_raw_cer, 6),
        "raw_micro_wer_modern_arabic_minus_ottoman": round(
            float(mod_eval["overall"]["raw"]["micro_wer"]) - float(ota_eval["overall"]["raw"]["micro_wer"]),
            6,
        ),
    }

    if hist_rec is not None and hist_eval is not None and hist_samples is not None:
        assert historical_arabic_checkpoint is not None
        models_payload["ar_historical_print"] = {
            "checkpoint_path": str(Path(historical_arabic_checkpoint).resolve()),
            "charset_policy_id": hist_rec.charset.charset_policy_id,
            "charset_version": hist_rec.charset.charset_version,
            "charset_vocab_size": hist_rec.charset.vocab_size,
            "preprocessing_recipe": historical_arabic_recipe,
            "evaluation": hist_eval,
            "oov_partition_vs_modern_raw": _partition_oov(hist_samples, ottoman_oov_for_modern),
        }
        hist_raw_cer = float(hist_eval["overall"]["raw"]["micro_cer"])
        delta_payload["raw_micro_cer_historical_arabic_minus_ottoman"] = round(hist_raw_cer - ota_raw_cer, 6)
        delta_payload["raw_micro_wer_historical_arabic_minus_ottoman"] = round(
            float(hist_eval["overall"]["raw"]["micro_wer"]) - float(ota_eval["overall"]["raw"]["micro_wer"]),
            6,
        )

    report: dict[str, Any] = {
        "schema_version": "p09_controlled_ottoman_vs_arabic_comparison_v1",
        "split_name": split_name,
        "dataset_version": val_report.dataset_version,
        "manifest_content_sha256": val_report.manifest_content_sha256,
        "evaluated_line_count": len(target_records),
        "ottoman_chars_absent_from_modern_arabic_vocab": ottoman_oov_for_modern,
        "models": models_payload,
        "delta": delta_payload,
        "stratified_comparison": stratified_comparison,
        "comparison_examples": examples,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "controlled_ottoman_vs_arabic_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (out / "controlled_ottoman_vs_arabic_report.md").write_text(
            render_controlled_ottoman_vs_arabic_markdown(report),
            encoding="utf-8",
        )
        (out / "controlled_ottoman_vs_arabic_rtl_preview.html").write_text(
            render_controlled_ottoman_vs_arabic_html_preview(report),
            encoding="utf-8",
        )

    return report


def render_controlled_ottoman_vs_arabic_markdown(report: dict[str, Any]) -> str:
    """Render a side-by-side Markdown report comparing P09 ``ottoman_print`` against Arabic baselines."""
    models = report["models"]
    has_hist = "ar_historical_print" in models
    oov_str = " ".join(report["ottoman_chars_absent_from_modern_arabic_vocab"])

    lines: list[str] = [
        f"# MIRAS OCR Controlled Comparison: `ottoman_print` (P09) vs. Arabic Profiles (`{report['split_name']}` split)",
        "",
        f"- **Dataset Version:** `{report['dataset_version']}` (`{report['evaluated_line_count']}` held-out Ottoman *matbu* lines)",
        f"- **Ottoman Characters Absent from `ar_modern_print_v1`:** `{oov_str}`",
        f"- **Raw Micro CER Advantage vs. `ar_modern_print`:** `{report['delta']['raw_micro_cer_modern_arabic_minus_ottoman']:+.4f}`",
    ]
    if has_hist:
        lines.append(
            f"- **Raw Micro CER Advantage vs. `ar_historical_print`:** `{report['delta']['raw_micro_cer_historical_arabic_minus_ottoman']:+.4f}`"
        )

    lines.extend(
        [
            "",
            "## 1. Overall Side-by-Side Metrics",
            "",
            "| Model Profile | Vocab Size | Raw Micro CER | Raw Micro WER | Exact Line Match | Search Micro CER | Ottoman-Folded Search CER |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    order = ["ottoman_print", "ar_modern_print"] + (["ar_historical_print"] if has_hist else [])
    for label in order:
        mod = models[label]
        ov = mod["evaluation"]["overall"]
        ota_f = mod["evaluation"]["arabic_tokenization_diagnostics"].get("search_ottoman_canonical_folded", {})
        lines.append(
            f"| `{label}` | {mod['charset_vocab_size']} | "
            f"{ov['raw']['micro_cer']:.4f} ({ov['raw']['micro_cer']:.2%}) | "
            f"{ov['raw']['micro_wer']:.4f} ({ov['raw']['micro_wer']:.2%}) | "
            f"{ov['raw']['exact_line_matches']}/{ov['raw']['line_count']} | "
            f"{ov['search_diacritic_insensitive']['micro_cer']:.4f} | "
            f"{ota_f.get('micro_cer', 0.0):.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Isolating Ottoman Vocabulary Boundary (`OOV`) vs. Linguistic/Visual Shift",
            "",
            "| Subset | Lines | `ottoman_print` Raw CER | `ar_modern_print` Raw CER |"
            + (" `ar_historical_print` Raw CER |" if has_hist else ""),
            "|---|---:|---:|---:|" + ("---:|" if has_hist else ""),
        ]
    )
    for key, label in (
        ("lines_with_ottoman_oov_chars", "Lines WITH Ottoman-only OOV chars"),
        ("lines_without_ottoman_oov_chars", "Lines WITHOUT Ottoman-only OOV chars (shared Arabic inventory)"),
    ):
        oo = models["ottoman_print"]["oov_partition_vs_modern_raw"][key]
        mo = models["ar_modern_print"]["oov_partition_vs_modern_raw"][key]
        row = f"| {label} | {oo['line_count']} | {oo['micro_cer']:.4f} ({oo['micro_cer']:.2%}) | {mo['micro_cer']:.4f} ({mo['micro_cer']:.2%}) |"
        if has_hist:
            ho = models["ar_historical_print"]["oov_partition_vs_modern_raw"][key]
            row += f" {ho['micro_cer']:.4f} ({ho['micro_cer']:.2%}) |"
        lines.append(row)

    for axis, heading in (
        ("by_printing_period", "3. Comparison by Ottoman Printing Period"),
        ("by_font_style", "4. Comparison by Typeface / Print Style"),
        ("by_orthographic_pointing_regime", "5. Comparison by Orthographic Pointing Regime"),
        ("by_damage_level", "6. Comparison by Damage Level"),
    ):
        lines.extend(
            [
                "",
                f"## {heading}",
                "",
                "| Group | Lines | `ottoman_print` Raw CER | `ar_modern_print` Raw CER |"
                + (" `ar_historical_print` Raw CER |" if has_hist else ""),
                "|---|---:|---:|---:|" + ("---:|" if has_hist else ""),
            ]
        )
        for grp, vals in report["stratified_comparison"][axis].items():
            ov = vals["ottoman_print"]
            mv = vals["ar_modern_print"]
            row = f"| `{grp}` | {ov['line_count']} | {ov['micro_cer']:.4f} | {mv['micro_cer']:.4f} |"
            if has_hist and "ar_historical_print" in vals:
                hv = vals["ar_historical_print"]
                row += f" {hv['micro_cer']:.4f} |"
            lines.append(row)

    lines.extend(["", "## 7. Side-by-Side Line Examples", ""])
    for ex in report["comparison_examples"][:6]:
        lines.extend(
            [
                f"- `{ex['document_id']}/{ex['line_id']}` (`{ex['printing_period']}`, `pointing={ex['orthographic_pointing_regime']}`, `oov={ex['contains_ottoman_oov_for_modern']}`):",
                f"  - REF (`text_raw`)         : `{ex['ref_text_raw']}`",
                f"  - `ottoman_print`          : `{ex['ottoman_pred_raw']}` (CER={ex['ottoman_raw_cer']:.4f})",
                f"  - `ar_modern_print`        : `{ex['modern_arabic_pred_raw']}` (CER={ex['modern_arabic_raw_cer']:.4f})",
            ]
        )
        if "historical_arabic_pred_raw" in ex:
            lines.append(
                f"  - `ar_historical_print`    : `{ex['historical_arabic_pred_raw']}` (CER={ex['historical_arabic_raw_cer']:.4f})"
            )
    return "\n".join(lines).rstrip() + "\n"


def render_controlled_ottoman_vs_arabic_html_preview(report: dict[str, Any]) -> str:
    """Render an RTL-aware HTML side-by-side preview of Ottoman vs. Arabic profile predictions."""
    cards: list[str] = []
    for ex in report.get("comparison_examples", []):
        hist_row = (
            f'<div class="row"><span class="lbl">AR-HIST ({ex["historical_arabic_raw_cer"]:.3f}):</span> '
            f'<bdi dir="rtl" class="ar">{html.escape(str(ex["historical_arabic_pred_raw"]))}</bdi></div>'
            if "historical_arabic_pred_raw" in ex
            else ""
        )
        cards.append(
            "<article class=\"card\">"
            f"<header><strong>{html.escape(str(ex['document_id']))} / {html.escape(str(ex['line_id']))}</strong> "
            f"({html.escape(str(ex['printing_period']))}, pointing={html.escape(str(ex['orthographic_pointing_regime']))})</header>"
            f'<div class="row"><span class="lbl">REF raw:</span> <bdi dir="rtl" class="ar">{html.escape(str(ex["ref_text_raw"]))}</bdi></div>'
            f'<div class="row"><span class="lbl">OTTOMAN ({ex["ottoman_raw_cer"]:.3f}):</span> <bdi dir="rtl" class="ar">{html.escape(str(ex["ottoman_pred_raw"]))}</bdi></div>'
            f'<div class="row"><span class="lbl">AR-MOD ({ex["modern_arabic_raw_cer"]:.3f}):</span> <bdi dir="rtl" class="ar">{html.escape(str(ex["modern_arabic_pred_raw"]))}</bdi></div>'
            f"{hist_row}"
            "</article>"
        )
    body = "\n".join(cards) if cards else "<p>No examples available.</p>"
    return (
        "<!DOCTYPE html>\n"
        '<html lang="ota" dir="rtl">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        "  <title>MIRAS OCR Controlled Comparison (P09 Ottoman vs Arabic)</title>\n"
        "  <style>\n"
        "    body { font-family: 'Segoe UI', Tahoma, Arial, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }\n"
        "    .card { background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px 16px; margin-bottom: 12px; }\n"
        "    .card header { font-size: 0.85rem; color: #475569; margin-bottom: 8px; direction: ltr; text-align: left; }\n"
        "    .row { margin: 4px 0; font-size: 1.05rem; }\n"
        "    .lbl { display: inline-block; min-width: 155px; font-size: 0.85rem; color: #64748b; direction: ltr; }\n"
        "    .ar { font-family: 'Times New Roman', Tahoma, Arial, sans-serif; font-size: 1.25rem; }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        f"  <h1>MIRAS OCR Controlled Comparison: ottoman_print vs Arabic Profiles ({html.escape(str(report['split_name']))})</h1>\n"
        f"  {body}\n"
        "</body>\n"
        "</html>\n"
    )
