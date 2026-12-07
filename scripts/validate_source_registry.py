"""CLI validator and governance self-test for MIRAS OCR Phase P04 source registries."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets import (  # noqa: E402
    DEFAULT_SOURCE_REGISTRY_PATH,
    EXPECTED_CSV_COLUMNS,
    LicenseStatus,
    ProfileRegistry,
    ProfileValidationError,
    SourceRegistry,
    SourceRegistryValidationError,
    validate_source_record,
)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def run_self_test() -> int:
    """Validate SOURCE_REGISTRY_TEMPLATE.csv and verify negative governance test cases."""
    prof_reg = ProfileRegistry.from_yaml_file()
    reg = SourceRegistry.from_csv(DEFAULT_SOURCE_REGISTRY_PATH, profile_registry=prof_reg)
    records = reg.list_records()
    assert len(records) >= 7, "Expected template registry to cover all 7 illustrative profiles/statuses."
    for rec in records:
        validate_source_record(rec.to_dict())

    # 1. Quran/Mushaf specialist lock
    eligible_q, reason_q = prof_reg.check_general_training_eligibility("quran_mushaf_future")
    assert not eligible_q and reason_q is not None

    # 2. Ottoman Rik'a vs Arabic Ruq'ah separation
    try:
        prof_reg.validate_profile_metadata(
            "ar_handwritten",
            language_code="ar",
            script_code="Arab",
            reading_direction="rtl",
            text_modality="handwritten",
            handwriting_style="ottoman_rika",
        )
        raise AssertionError("Expected ottoman_rika to be rejected on ar_handwritten.")
    except ProfileValidationError:
        pass

    # 3. Template license exclusions
    assert reg.check_training_eligibility("src_synth_tr_demo_001").eligible is True
    assert reg.check_training_eligibility("src_ext_makhzan_candidate_001").eligible is False
    assert reg.check_training_eligibility("src_private_manuscript_example_001").eligible is False
    assert reg.check_training_eligibility("src_quran_mushaf_future_001").eligible is False
    assert reg.check_annotation_eligibility("src_private_manuscript_example_001").eligible is False

    # 4. Reject approved row missing reviewer_id in temp CSV
    header = ",".join(EXPECTED_CSV_COLUMNS)
    bad_row = (
        "bad_src,tr_latin_print,synthetic,Bad,Author,Archive,2026,tr,Latn,printed,sans,true,"
        "p01,local://x,2026-12-07,approved,CC0-1.0,annotation;general_training,false,public_open,None,,,"
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        bad_csv = Path(tmpdir) / "bad_registry.csv"
        bad_csv.write_text(f"{header}\n{bad_row}\n", encoding="utf-8")
        try:
            SourceRegistry.from_csv(bad_csv, profile_registry=prof_reg)
            raise AssertionError("Expected SourceRegistryValidationError for approved row missing reviewer_id.")
        except SourceRegistryValidationError:
            pass

    print(
        f"[PASS] Phase P04 source registry self-test passed ({len(records)} template records verified; "
        "license, privacy, style separation, and quran_mushaf_future locks enforced)."
    )
    return 0


def print_registry_summary(registry_path: Path) -> int:
    """Validate a CSV registry and print per-source governance and training eligibility."""
    prof_reg = ProfileRegistry.from_yaml_file()
    reg = SourceRegistry.from_csv(registry_path, profile_registry=prof_reg)
    records = reg.list_records()

    counts = {s.value: 0 for s in LicenseStatus}
    for rec in records:
        validate_source_record(rec.to_dict())
        counts[rec.license_status.value] += 1

    print(f"Validated Registry : {registry_path.name}")
    print(f"Registry SHA-256   : {reg.source_registry_sha256}")
    print(
        f"Summary Counts     : total={len(records)}, approved={counts['approved']}, "
        f"review_required={counts['review_required']}, restricted={counts['restricted']}"
    )
    print("-" * 78)
    for rec in records:
        ann = reg.check_annotation_eligibility(rec.source_id)
        trn = reg.check_training_eligibility(rec.source_id)
        print(
            f"{rec.source_id:34s} | {rec.profile_id:20s} | {rec.license_status.value:15s} | "
            f"annotate={str(ann.eligible):5s} | train={str(trn.eligible):5s}"
        )
        if trn.reasons:
            print(f"    training_excluded_reasons: {', '.join(trn.reasons)}")
    return 0


def main() -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="Validate MIRAS OCR Phase P04 source registry CSV.")
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_SOURCE_REGISTRY_PATH,
        help="Path to source registry CSV file (default: SOURCE_REGISTRY_TEMPLATE.csv).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in Phase P04 source registry & governance self-tests.",
    )
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    return print_registry_summary(args.registry)


if __name__ == "__main__":
    raise SystemExit(main())
