"""Unit tests verifying v2 OCR pipeline upgrades: contrast/polarity, Res-CRNN, confidence, beam search, bucketing & importers."""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
import pymupdf
import torch

from src.datasets.external_importers import (
    extract_digital_pdf_page_lines,
    import_tesstrain_pairs,
    parse_alto_xml_lines,
)
from src.datasets.line_dataset import WidthBucketBatchSampler
from src.datasets.source_registry import EXPECTED_CSV_COLUMNS, SourceRegistry
from src.model import (
    CharacterSet,
    CRNNModelConfig,
    CRNNRecognizer,
    GreedyCTCDecoder,
    PrefixBeamSearchCTCDecoder,
    load_model_checkpoint,
    normalize_line_contrast_and_polarity,
    normalize_line_image,
    save_model_checkpoint,
)


def test_contrast_and_polarity_normalization() -> None:
    # 1. Dark-badge white text -> inverted to light paper + dark ink
    badge = np.full((32, 120), 0.16, dtype=np.float32)  # dark navy-gray ~ 40/255
    badge[8:24, 20:100] = 0.96  # white text
    norm_badge = normalize_line_contrast_and_polarity(badge)
    assert float(norm_badge[0, 0]) > 0.85, "Dark border should invert to bright paper."
    assert float(norm_badge[16, 50]) < 0.15, "White ink should become dark text."

    # 2. Slate gray text (min=90/255, max=255/255) -> stretched cleanly to [0, 1]
    gray = np.full((32, 120), 1.0, dtype=np.float32)
    gray[10:22, 20:90] = 90.0 / 255.0
    norm_gray = normalize_line_contrast_and_polarity(gray)
    assert float(norm_gray[0, 0]) > 0.95
    assert float(norm_gray[16, 50]) < 0.05

    # 3. Uniform blank patch -> no noise amplification
    blank = np.full((32, 120), 0.95, dtype=np.float32)
    norm_blank = normalize_line_contrast_and_polarity(blank)
    assert np.allclose(norm_blank, blank, atol=1e-5)


def test_crnn_v2_wide_a4_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    charset_v11 = CharacterSet.from_json_file("configs/charsets/tr_latin_v1_1.json")
    cfg = CRNNModelConfig.from_template_and_charset("configs/models/crnn_print_v2.json", charset_v11)
    assert cfg.architecture_name == "crnn_res_bilstm_ctc_v2"
    assert cfg.max_image_width == 4096
    assert cfg.contrast_normalization == "percentile_polarity_v1"

    model = CRNNRecognizer(cfg).eval()
    # Test 2910-px scaled width (real 300 DPI A4 body line width that failed v1's 2048 cap)
    sample_img = np.full((49, 2230, 3), 248, dtype=np.uint8)
    sample_img[12:36, 40:2100] = 90
    norm = normalize_line_image(
        sample_img,
        target_height=cfg.input_height,
        in_channels=cfg.in_channels,
        min_width=cfg.min_image_width,
        max_width=cfg.max_image_width,
        contrast_normalization=cfg.contrast_normalization,
    )
    assert norm.scaled_width > 2048
    assert norm.was_width_clamped is False

    x = norm.tensor.unsqueeze(0)
    widths = torch.tensor([norm.scaled_width], dtype=torch.long)
    out = model(x, image_widths=widths, profile_id="tr_latin_print")
    assert int(out.output_lengths[0].item()) == norm.scaled_width // 4

    ckpt_path = tmp_path / "res_v2.pt"
    save_model_checkpoint(ckpt_path, model=model, charset=charset_v11)
    loaded = load_model_checkpoint(ckpt_path, expected_profile_id="tr_latin_print")
    assert loaded.config.architecture_name == "crnn_res_bilstm_ctc_v2"
    assert loaded.config.contrast_normalization == "percentile_polarity_v1"
    assert loaded.charset.charset_version == "tr_latin_v1.1.0"


def test_nonblank_confidence_and_prefix_beam_search() -> None:
    charset = CharacterSet.for_profile("tr_latin_print")
    greedy = GreedyCTCDecoder(charset)
    beam = PrefixBeamSearchCTCDecoder(charset, beam_width=6, top_k_per_step=8)

    # Construct deterministic logits: 18 blank frames (very confident) + 2 weak character frames ("a", "b")
    t_steps = 20
    logits = torch.full((1, t_steps, charset.num_classes), -10.0, dtype=torch.float32)
    idx_a = charset.encode("a", profile_id="tr_latin_print")[0]
    idx_b = charset.encode("b", profile_id="tr_latin_print")[0]
    for t in range(t_steps):
        if t == 5:
            # Weak ~0.35 probability on 'a', ~0.30 on blank
            logits[0, t, idx_a] = 1.15
            logits[0, t, 0] = 1.00
        elif t == 12:
            logits[0, t, idx_b] = 1.15
            logits[0, t, 0] = 1.00
        else:
            logits[0, t, 0] = 6.0  # super confident background blank

    g_res = greedy.decode_batch(logits, torch.tensor([t_steps]))[0]
    assert g_res.text_raw == "ab"
    assert g_res.mean_confidence is not None
    # Old buggy formula gave > 0.90 here; non-blank span confidence must reflect ~0.53 (not ~0.95)
    assert g_res.mean_confidence < 0.70

    # All-blank logits -> empty text, confidence 0.0 (not 0.99!)
    blank_logits = torch.full((1, 10, charset.num_classes), -8.0, dtype=torch.float32)
    blank_logits[0, :, 0] = 6.0
    g_blank = greedy.decode_batch(blank_logits, torch.tensor([10]))[0]
    assert g_blank.text_raw == ""
    assert g_blank.mean_confidence == 0.0

    # Prefix beam search exact sequence recovery on clean logits
    clean_logits = torch.full((1, 8, charset.num_classes), -8.0, dtype=torch.float32)
    idx_c = charset.encode("ç", profile_id="tr_latin_print")[0]
    clean_logits[0, 0, idx_a] = 5.0
    clean_logits[0, 1, idx_a] = 5.0
    clean_logits[0, 2, 0] = 5.0
    clean_logits[0, 3, idx_a] = 5.0
    clean_logits[0, 4:8, idx_c] = 5.0
    b_res = beam.decode_batch(clean_logits, torch.tensor([8]))[0]
    assert b_res.text_raw == "aaç"


def test_width_bucket_sampler_and_external_importers(tmp_path: Path) -> None:
    sampler = WidthBucketBatchSampler([500, 100, 480, 110, 900, 95], batch_size=2, seed=42, shuffle_batches=False)
    batches = list(sampler)
    assert len(batches) == 3
    assert sorted(i for b in batches for i in b) == [0, 1, 2, 3, 4, 5]

    # ALTO-XML parser test
    alto = tmp_path / "page.alto.xml"
    alto.write_text(
        '<alto><Layout><Page><PrintSpace><TextBlock>'
        '<TextLine HPOS="10" VPOS="20" WIDTH="120" HEIGHT="30">'
        '<String CONTENT="Merhaba"/><SP/><String CONTENT="dünya"/>'
        '</TextLine></TextBlock></PrintSpace></Page></Layout></alto>',
        encoding="utf-8",
    )
    parsed = parse_alto_xml_lines(alto)
    assert parsed == [("Merhaba dünya", (10, 20, 130, 50))]

    # tesstrain importer test
    tt_dir = tmp_path / "tesstrain_src"
    tt_dir.mkdir()
    im = Image.new("RGB", (140, 36), (255, 255, 255))
    ImageDraw.Draw(im).text((8, 8), "Deneme", fill=(20, 20, 20))
    im.save(tt_dir / "line_001.png")
    (tt_dir / "line_001.gt.txt").write_text("Deneme\n", encoding="utf-8")

    reg_csv = tmp_path / "reg.csv"
    reg_csv.write_text(
        ",".join(EXPECTED_CSV_COLUMNS)
        + "\nsrc_tt_001,tr_latin_print,synthetic_project_fixture,Tesstrain Fixture,MIRAS,Local,2026,tr,Latn,printed,sans,true,tt_001,local://tt,2026-12-15,approved,CC0-1.0,local_inspection;annotation;general_training,false,public_open,None,rev_01,2026-12-15,OK\n",
        encoding="utf-8",
    )
    reg = SourceRegistry.from_csv(reg_csv)
    imp = import_tesstrain_pairs(
        tt_dir,
        tmp_path / "imported_p04",
        source_id="src_tt_001",
        profile_id="tr_latin_print",
        source_registry=reg,
    )
    assert imp.line_count == 1
    assert len(imp.annotation_files) == 1

    # Digital PDF line extraction test
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    pg = doc.new_page(width=595, height=842)
    pg.insert_text((72, 100), "Mütâlaa Test Satırı", fontsize=14)
    doc.save(str(pdf_path))
    doc.close()

    ext = extract_digital_pdf_page_lines(pdf_path, page_index=0, image_width=1190, image_height=1684)
    assert len(ext) == 1
    assert "Test" in str(ext[0]["text_raw"])

