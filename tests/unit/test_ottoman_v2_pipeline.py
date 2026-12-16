"""Unit and HTTP integration tests for the Ottoman Print v2 pipeline and UI crop reliability."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import threading
import urllib.request

import numpy as np
from PIL import Image
import torch

from src.annotation.policy import AnnotationType, derive_normalized_and_search_text, validate_raw_transcription
from src.api.registry import ModelCheckpointRegistry
from src.api.server import create_miras_http_server
from src.api.workspace import MirasAppService
from src.datasets.realistic_line_corpus import _render_rtl_batch_with_harfbuzz, _render_rtl_line_crop
from src.model.charset import CharacterSet
from src.model.config import CRNNModelConfig
from src.model.crnn import CRNNRecognizer
from src.model.decoding import PrefixBeamSearchCTCDecoder
from src.unicode_text.rtl_display import resolve_arabic_font_path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_ottoman_charset_v1_2_preserves_zwnj_and_keeps_v1_1_intact() -> None:
    """Ottoman v1.2 charset adds ZWNJ/em-dash/ellipsis while leaving v1.1 untouched."""
    v1_1 = CharacterSet.from_json_file(REPO_ROOT / "configs" / "charsets" / "ottoman_arabic_print_v1.json")
    v1_2 = CharacterSet.from_json_file(REPO_ROOT / "configs" / "charsets" / "ottoman_arabic_print_v1_2.json")

    assert v1_1.charset_version == "ottoman_arabic_print_v1.1.0"
    assert v1_2.charset_version == "ottoman_arabic_print_v1.2.0"
    assert v1_2.charset_policy_id == "ottoman_arabic_print_v1"

    sample = "انسان بو دنيايه علم و دعا واسطه‌سيله تكمّل ايتمك ايچين گلمشدر."
    validate_raw_transcription(sample, AnnotationType.TEXT_LINE)
    norm, search = derive_normalized_and_search_text(sample, "ottoman_print", "ottoman_archival_raw_first")
    assert "\u200c" in norm
    assert "واسطه‌سيله" in search

    encoded = v1_2.encode(sample, profile_id="ottoman_print", reject_special_tokens=True)
    decoded = v1_2.decode_indices(encoded)
    assert decoded == sample


def test_crnn_rtl_print_v2_forward_and_beam_search() -> None:
    """crnn_rtl_print_v2 template constructs a 64px 3-layer RTL CRNN from random init."""
    charset = CharacterSet.from_json_file(REPO_ROOT / "configs" / "charsets" / "ottoman_arabic_print_v1_2.json")
    cfg = CRNNModelConfig.from_template_and_charset(
        REPO_ROOT / "configs" / "models" / "crnn_rtl_print_v2.json",
        charset,
    )
    assert cfg.input_height == 64
    assert cfg.lstm_layers == 3
    assert cfg.lstm_hidden_size == 320
    assert cfg.decoder_mode == "beam_search"
    assert cfg.reading_direction == "rtl"

    model = CRNNRecognizer(cfg).eval()
    summary = model.architecture_summary()
    assert summary["pretrained_ocr_weights_used"] is False

    x = torch.randn(2, 1, 64, 256)
    widths = torch.tensor([256, 192], dtype=torch.long)
    out = model(x, image_widths=widths, profile_id="ottoman_print")
    assert out.output_lengths.tolist() == [64, 48]

    decoder = PrefixBeamSearchCTCDecoder(charset, beam_width=4, top_k_per_step=8)
    decoded = decoder.decode_batch(out, profile_id="ottoman_print")
    assert len(decoded) == 2
    assert all(d.profile_id == "ottoman_print" for d in decoded)


def test_rtl_single_and_batched_harfbuzz_rendering() -> None:
    """Single and batched HarfBuzz RTL renderers produce non-blank Ottoman crops including ZWNJ and ڭ."""
    font_path = resolve_arabic_font_path("times.ttf")
    rng = np.random.default_rng(42)
    sample1 = "گوزل گورن گوزل دوشونور. لذّت و قوّت اوڭا عائددر."
    sample2 = "علم و دعا واسطه‌سيله تكمّل ايتمك ايچين پاك كتاب."

    single = _render_rtl_line_crop(
        sample1,
        font_path=font_path,
        font_size=22,
        pad_left=6,
        pad_top=4,
        pad_right=6,
        pad_bottom=4,
        ink_rgb=(20, 20, 20),
        paper_rgb=(250, 248, 240),
        rng=rng,
        apply_grain=False,
        apply_blur=False,
    )
    assert single.ndim == 3 and single.shape[2] == 3
    assert single.shape[0] >= 24 and single.shape[1] >= 120
    assert int(single.min()) < 100

    batch = _render_rtl_batch_with_harfbuzz(
        [
            {
                "text": sample1,
                "font_path": font_path,
                "font_size": 22,
                "pad_left": 5,
                "pad_top": 4,
                "pad_right": 5,
                "pad_bottom": 4,
                "ink_rgb": (15, 15, 15),
                "paper_rgb": (255, 255, 255),
                "apply_grain": False,
                "apply_blur": False,
            },
            {
                "text": sample2,
                "font_path": font_path,
                "font_size": 20,
                "pad_left": 5,
                "pad_top": 4,
                "pad_right": 5,
                "pad_bottom": 4,
                "ink_rgb": (15, 15, 15),
                "paper_rgb": (252, 250, 245),
                "apply_grain": False,
                "apply_blur": False,
            },
        ],
        rng=rng,
    )
    assert len(batch) == 2
    for arr in batch:
        assert arr.ndim == 3 and arr.shape[2] == 3
        assert arr.shape[0] >= 20 and arr.shape[1] >= 100
        assert int(arr.min()) < 100


def test_http_crop_endpoint_connection_close_and_cache(tmp_path: Path) -> None:
    """HTTP /crop.png serves repeated requests cleanly with Connection: close and cached page reads."""
    ckpt_reg = ModelCheckpointRegistry(device="cpu", auto_discover=False)
    svc = MirasAppService(
        tmp_path / "ws",
        checkpoint_registry=ckpt_reg,
        device="cpu",
        auto_discover_checkpoints=False,
    )
    server = create_miras_http_server(svc, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        img = Image.new("RGB", (320, 140), (255, 255, 255))
        buf = BytesIO()
        img.save(buf, format="PNG")
        up = svc.upload_document(
            filename="crop_test.png",
            raw_bytes=buf.getvalue(),
            source_id="src_synth_ota_print_demo_001",
            profile_id="ottoman_print",
        )
        doc_id = up["document"]["document_id"]
        pg_id = up["document"]["pages"][0]["page_id"]

        for i in range(6):
            url = f"http://127.0.0.1:{port}/api/documents/{doc_id}/pages/{pg_id}/crop.png?x_min=10&y_min={10 + i * 5}&x_max=200&y_max={50 + i * 5}"
            with urllib.request.urlopen(url, timeout=5) as resp:
                assert resp.status == 200
                assert resp.headers.get("Connection", "").lower() == "close"
                data = resp.read()
                assert data[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        server.shutdown()
        server.server_close()
        svc.shutdown()
