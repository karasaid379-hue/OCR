"""Unit tests for Phase P06 manifest validation, charset coverage, and train-only augmentation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.datasets import (
    AugmentationPolicyError,
    DatasetGovernanceError,
    ManifestLineDataset,
    TrainingAugmentor,
    prepare_tr_synthetic_experiment,
    validate_split_manifest_for_training,
)
from src.model import (
    DEFAULT_MODELS_DIR,
    CharacterSet,
    CRNNModelConfig,
    CTCLengthError,
    LinePreprocessingError,
    ProfileMismatchError,
    SpecialTokenInTargetError,
    UnknownCharacterError,
)


def test_manifest_validation_rejects_bad_profile_oov_special_tokens_width_clamp_and_ctc(
    tmp_path: Path,
) -> None:
    exp_dir = tmp_path / "exp"
    art = prepare_tr_synthetic_experiment(
        exp_dir, num_documents=4, pages_per_document=1, lines_per_page=4, seed=42
    )
    charset = CharacterSet.for_profile("tr_latin_print")
    mcfg = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_base_v1.json", charset
    )

    # Valid manifest succeeds
    report, splits = validate_split_manifest_for_training(
        art.manifest_path,
        data_root=exp_dir,
        expected_profile_id="tr_latin_print",
        charset=charset,
        model_config=mcfg,
    )
    assert report.total_lines == 16
    assert report.excluded_records_count >= 1
    assert sum(len(v) for v in splits.values()) == 16

    base_manifest = json.loads(art.manifest_path.read_text(encoding="utf-8"))

    # 1. Wrong profile mismatch (valid tr_latin_print manifest passed when ar_modern_print is expected)
    with pytest.raises(ProfileMismatchError):
        validate_split_manifest_for_training(
            art.manifest_path, data_root=exp_dir, expected_profile_id="ar_modern_print"
        )

    # 2. Page-level split rejected when require_document_split=True
    bad_gran = json.loads(json.dumps(base_manifest))
    bad_gran["split_granularity"] = "page_prototype_only"
    bad_gran_path = tmp_path / "bad_gran.json"
    bad_gran_path.write_text(json.dumps(bad_gran), encoding="utf-8")
    with pytest.raises(DatasetGovernanceError):
        validate_split_manifest_for_training(
            bad_gran_path, data_root=exp_dir, expected_profile_id="tr_latin_print", charset=charset, model_config=mcfg
        )

    # 3. Unknown character rejected strictly (Arabic glyph inside tr_latin_print)
    bad_oov = json.loads(json.dumps(base_manifest))
    bad_oov["splits"]["train"][0]["text_raw"] = "İlim كتاب"
    bad_oov_path = tmp_path / "bad_oov.json"
    bad_oov_path.write_text(json.dumps(bad_oov), encoding="utf-8")
    with pytest.raises(UnknownCharacterError):
        validate_split_manifest_for_training(
            bad_oov_path, data_root=exp_dir, expected_profile_id="tr_latin_print", charset=charset, model_config=mcfg
        )

    # 4. Unresolved P04 special token [[ILLEGIBLE]] rejected from CTC target
    bad_tok = json.loads(json.dumps(base_manifest))
    bad_tok["splits"]["train"][0]["text_raw"] = "İlim [[ILLEGIBLE]]"
    bad_tok_path = tmp_path / "bad_tok.json"
    bad_tok_path.write_text(json.dumps(bad_tok), encoding="utf-8")
    with pytest.raises(SpecialTokenInTargetError):
        validate_split_manifest_for_training(
            bad_tok_path, data_root=exp_dir, expected_profile_id="tr_latin_print", charset=charset, model_config=mcfg
        )

    # 5. Silent width clamping refused (small max_image_width=128)
    tight_cfg = CRNNModelConfig(
        model_version=mcfg.model_version,
        architecture_name=mcfg.architecture_name,
        profile_id=mcfg.profile_id,
        reading_direction=mcfg.reading_direction,
        charset_policy_id=mcfg.charset_policy_id,
        charset_version=mcfg.charset_version,
        num_classes=mcfg.num_classes,
        max_image_width=128,
    )
    with pytest.raises(LinePreprocessingError):
        validate_split_manifest_for_training(
            art.manifest_path, data_root=exp_dir, expected_profile_id="tr_latin_print", charset=charset, model_config=tight_cfg
        )

    # 6. Impossible CTC target length (narrow 24x32 image with long repeated target)
    narrow_path = exp_dir / "crops" / "narrow.png"
    Image.fromarray(np.full((32, 24, 3), 255, dtype=np.uint8)).save(narrow_path, format="PNG")
    bad_ctc = json.loads(json.dumps(base_manifest))
    bad_ctc["splits"]["train"][0]["crop_rel_path"] = "crops/narrow.png"
    bad_ctc["splits"]["train"][0]["crop_sha256"] = None
    bad_ctc["splits"]["train"][0]["text_raw"] = "aaaaaaabbbbbbbccccccc"
    bad_ctc_path = tmp_path / "bad_ctc.json"
    bad_ctc_path.write_text(json.dumps(bad_ctc), encoding="utf-8")
    with pytest.raises(CTCLengthError):
        validate_split_manifest_for_training(
            bad_ctc_path, data_root=exp_dir, expected_profile_id="tr_latin_print", charset=charset, model_config=mcfg, verify_sha256=False
        )


def test_manifest_line_dataset_enforces_train_only_augmentation(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp"
    art = prepare_tr_synthetic_experiment(
        exp_dir, num_documents=4, pages_per_document=1, lines_per_page=4, seed=42
    )
    charset = CharacterSet.for_profile("tr_latin_print")
    mcfg = CRNNModelConfig.from_template_and_charset(
        DEFAULT_MODELS_DIR / "crnn_base_v1.json", charset
    )
    _, splits = validate_split_manifest_for_training(
        art.manifest_path, data_root=exp_dir, expected_profile_id="tr_latin_print", charset=charset, model_config=mcfg
    )
    aug = TrainingAugmentor.from_policy_id("ltr_printed_conservative_v1")

    for forbidden_split in ("val", "test"):
        with pytest.raises(AugmentationPolicyError):
            ManifestLineDataset(
                split_name=forbidden_split,  # type: ignore[arg-type]
                records=splits[forbidden_split],
                charset=charset,
                model_config=mcfg,
                augmentor=aug,
            )

    val_ds = ManifestLineDataset(
        split_name="val",
        records=splits["val"],
        charset=charset,
        model_config=mcfg,
        augmentor=None,
    )
    item_a = val_ds[0]
    item_b = val_ds[0]
    assert np.array_equal(item_a.image, item_b.image)

    train_ds = ManifestLineDataset(
        split_name="train",
        records=splits["train"],
        charset=charset,
        model_config=mcfg,
        augmentor=aug,
        base_seed=42,
    )
    train_ds.set_epoch(1)
    t_ep1_a = train_ds[0].image
    t_ep1_b = train_ds[0].image
    assert np.array_equal(t_ep1_a, t_ep1_b)
    train_ds.set_epoch(2)
    t_ep2 = train_ds[0].image
    # Across epochs at least one sample in train differs due to seeded epoch offset
    diff_found = any(not np.array_equal(train_ds[i].image, ManifestLineDataset(
        split_name="train", records=splits["train"], charset=charset, model_config=mcfg, augmentor=None
    )[i].image) for i in range(len(train_ds)))
    assert diff_found
    assert t_ep2.shape == t_ep1_a.shape
