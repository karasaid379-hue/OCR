"""Governed open training-text loaders (Apache-2.0 langdata_lstm text only) and rich offline corpora.

Strictly adheres to AGENTS.md and Master Plan Section 14.1:
- NEVER downloads or uses pretrained OCR weights or .traineddata binary models.
- Only fetches/generates raw Unicode training sentences with recorded SHA-256 and license metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import urllib.error
import urllib.request

import numpy as np

from src.annotation.policy import AnnotationType, validate_raw_transcription
from src.annotation.storage import assert_not_in_raw_data
from src.model.charset import CharacterSet

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OPEN_CORPORA_CACHE_DIR = _REPO_ROOT / "outputs" / "open_corpora_cache"

LANGDATA_LSTM_SOURCES: dict[str, dict[str, str]] = {
    "tr_latin_print": {
        "source_id": "src_ext_langdata_lstm_tur_001",
        "url": "https://raw.githubusercontent.com/tesseract-ocr/langdata_lstm/main/tur/tur.training_text",
        "filename": "tur.training_text",
        "license": "Apache-2.0",
    },
    "ar_modern_print": {
        "source_id": "src_ext_langdata_lstm_ara_001",
        "url": "https://raw.githubusercontent.com/tesseract-ocr/langdata_lstm/main/ara/ara.training_text",
        "filename": "ara.training_text",
        "license": "Apache-2.0",
    },
    "ar_historical_print": {
        "source_id": "src_ext_langdata_lstm_ara_001",
        "url": "https://raw.githubusercontent.com/tesseract-ocr/langdata_lstm/main/ara/ara.training_text",
        "filename": "ara.training_text",
        "license": "Apache-2.0",
    },
}

_SPACE_RE = re.compile(r"\s+")

# Rich domain & morphological vocabulary for offline Turkish + academic + Risale-i Nur coverage
_TR_NOUNS: tuple[str, ...] = (
    "görüntü", "işleme", "metin", "sayfa", "belge", "rapor", "uygulama", "sistem", "model",
    "algoritma", "katman", "çözümleme", "tanıma", "satır", "karakter", "harf", "kelime",
    "cümle", "başlık", "kaynak", "eser", "kitap", "kütüphane", "arşiv", "tarih", "ölçüm",
    "sonuç", "doğruluk", "hata", "oran", "olasılık", "tahmin", "eğitim", "doğrulama",
    "sınama", "deney", "veri", "küme", "dosya", "görsel", "renk", "gri", "kontrast",
    "ışık", "zemin", "mürekkep", "baskı", "yazı", "nokta", "işaret", "şapka", "harita",
    "pencere", "ekran", "arayüz", "sunucu", "veritabanı", "arama", "indeks", "kayıt",
    "mütâlaa", "hakikat", "hikmet", "marifet", "tefekkür", "kâinat", "âlem", "fıtrat",
    "ilim", "irfan", "ihlas", "şefkat", "adalet", "sükûnet", "istikamet", "bürhan",
    "delil", "mana", "nazar", "kalem", "defter", "kâğıt", "sütun", "dipnot", "kenar",
    "bölüm", "madde", "konu", "amaç", "yöntem", "hedef", "kapsam", "özet", "hazırlayanlar",
    "proje", "dersi", "fakülte", "üniversite", "araştırma", "geliştirme", "mühendislik",
    "öğrenci", "öğretmen", "okur", "yazar", "yayınevi", "bölge", "şehir", "İstanbul",
    "Ankara", "İzmir", "Üsküdar", "Iğdır", "Isparta", "Çanakkale", "Şanlıurfa", "Gümüşhane",
)

_TR_MODIFIERS: tuple[str, ...] = (
    "taranmış", "basılı", "tarihî", "modern", "klasik", "sayısal", "dijital", "görsel",
    "yapay", "derin", "katmanlı", "doğrusal", "yüksek", "düşük", "temiz", "bozuk",
    "silik", "bulanık", "eğik", "yatay", "dikey", "soldan", "sağdan", "güzel", "açık",
    "net", "keskin", "sağlam", "doğru", "yanlış", "eksik", "tam", "örnek", "yeni",
    "eski", "büyük", "küçük", "ince", "kalın", "ışıklı", "âli", "kâmil", "müspet",
    "daimî", "hususî", "umumî", "hakikî", "manevî", "cüzî", "küllî", "asıl", "ikincil",
)

_TR_VERBS: tuple[str, ...] = (
    "okunur", "yazılır", "işlenir", "çözülür", "incelenir", "belirlenir", "hesaplanır",
    "kaydedilir", "aktarılır", "dönüştürülür", "sıralanır", "birleştirilir", "ayrılır",
    "filtrelenir", "iyileştirilir", "düzeltilir", "eğitilir", "sınanır", "değerlendirilir",
    "doğrulanır", "aranır", "bulunur", "gösterilir", "kopyalanır", "indirilir", "korunur",
    "üretildi", "sağlandı", "tamamlandı", "başlatıldı", "güncellendi", "onaylandı",
    "okumak", "yazmak", "anlamak", "görmek", "ölçmek", "taşımak", "çıkarmak", "kurmak",
)

_TR_HEADERS: tuple[str, ...] = (
    "GÖRÜNTÜ İŞLEME DERSİ · PROJE RAPORU",
    "HAZIRLAYANLAR",
    "KONU",
    "AMAÇ VE KAPSAM",
    "YÖNTEM VE ALGORİTMA",
    "DENEYSEL SONUÇLAR",
    "ÖZET VE DEĞERLENDİRME",
    "GİRİŞ",
    "KAYNAKÇA",
    "KATILIM SERTİFİKASI",
    "BİLGİ TEKNOLOJİLERİ VE İLETİŞİM KURUMU",
    "İNSAN KAYNAKLARI VE EĞİTİM DAİRESİ BAŞKANI",
    "TABLO 1: KARŞILAŞTIRMALI SONUÇLAR",
    "ŞEKİL 2: SATIR KESİT MİMARİSİ",
    "BÖLÜM 3: DERİN ÖĞRENME MODELİ",
    "Mütâlaa Uygulamasında Taranmış Eser",
    "Sayfalarının OCR ve Görüntü Çözümleme Sistemi",
    "Görselinden Metne Hat Çözümlemesi",
    "Türkçe, Osmanlıca ve Arapça Belge Okuma",
    "Q, W, X, q, w, x; Â â, Î î, Û û; «Örnek» — ‘Alıntı’ · • … _ @ # ₺ $ € { } < > | \\ ~",
    "0123456789 + - = * / % & ( ) [ ] : ; , . ! ? “Çift” ’Tek’",
)

_OTA_WORDS: tuple[str, ...] = (
    "علم", "حكمت", "معرفت", "حقيقت", "اخلاص", "شفقت", "تواضع", "كتاب", "صحيفه",
    "سطر", "مقاله", "رساله", "مطبوع", "خط", "قلم", "دفتر", "كاغد", "نشان", "عبارت",
    "پادشاه", "چيچك", "ژاله", "گوزل", "گنج", "گوكل", "دڭز", "يڭى", "سوڭره",
    "استانبول", "انقره", "ازمير", "بوسنه", "قونيه", "بروسه", "ادرنه", "طر بزون",
    "مدرسه", "مكتبه", "سلطان", "وزير", "قاضى", "مؤلف", "محرر", "ناشر", "مطبعه",
    "اوقونور", "يازيلير", "تحرير", "تفسير", "بيان", "ايضاح", "تحقيق", "تصحيح",
    "بو", "شو", "او", "بر", "ايكى", "اوچ", "درت", "بش", "التى", "يدى", "سكز",
    "طقوز", "اون", "يوز", "بيڭ", "ايله", "ايچون", "اوزره", "كوره", "دخى", "هم",
)

_AR_WORDS: tuple[str, ...] = (
    "العِلْمُ", "الحِكْمَةُ", "الكِتَابُ", "البَحْثُ", "المَكْتَبَةُ", "التَّارِيخُ",
    "القِرَاءَةُ", "النَّصُّ", "الصَّفْحَةُ", "السَّطْرُ", "الكَلِمَةُ", "الجُمْلَةُ",
    "البَاحِثُ", "الأُسْتَاذُ", "المُؤَلِّفُ", "القَارِئُ", "الفَصْلُ", "المَصْدَرُ",
    "المُفِيدُ", "الجَدِيدُ", "الصَّحِيحُ", "الوَاضِحُ", "الدَّقِيقُ", "القَدِيمُ",
    "الأَسَاسِيُّ", "العَرَبِيُّ", "الشَّامِلُ", "المُعَاصِرُ", "يَقْرَأُ", "يَكْتُبُ",
    "يُوَضِّحُ", "يَحْفَظُ", "يَتَضَمَّنُ", "يَسْتَخْرِجُ", "فِي", "عَلَى", "إِلَى", "مِنْ",
    "بَيْنَ", "حَوْلَ", "عِنْدَ", "ضِمْنَ", "هٰذَا", "ذٰلِكَ", "آيَةٌ", "شَيْءٌ",
)


@dataclass(frozen=True)
class OpenCorpusManifest:
    """Provenance record for a cached open text corpus (raw text only)."""

    profile_id: str
    source_id: str
    source_url: str | None
    license_name: str
    cache_path: Path | None
    content_sha256: str | None
    raw_lines_loaded: int
    downloaded_at_utc: str


def _turkish_upper(text: str) -> str:
    return text.replace("i", "İ").replace("ı", "I").upper()


def _turkish_title(word: str) -> str:
    if not word:
        return word
    head = "İ" if word[0] == "i" else ("I" if word[0] == "ı" else word[0].upper())
    return head + word[1:]


def download_langdata_training_text(
    profile_id: str,
    *,
    cache_dir: str | Path = DEFAULT_OPEN_CORPORA_CACHE_DIR,
    timeout_sec: float = 20.0,
    allow_network: bool = True,
) -> OpenCorpusManifest:
    """Download or reuse cached Apache-2.0 ``langdata_lstm`` plain Unicode text for ``profile_id``."""
    spec = LANGDATA_LSTM_SOURCES.get(profile_id)
    if spec is None:
        return OpenCorpusManifest(
            profile_id=profile_id,
            source_id="local_rich_corpus_only",
            source_url=None,
            license_name="CC0-1.0",
            cache_path=None,
            content_sha256=None,
            raw_lines_loaded=0,
            downloaded_at_utc=datetime.now(timezone.utc).isoformat(),
        )

    out_dir = assert_not_in_raw_data(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_path = (out_dir / spec["filename"]).resolve()
    meta_path = (out_dir / f"{spec['filename']}.meta.json").resolve()

    if not target_path.exists() and allow_network:
        req = urllib.request.Request(
            spec["url"],
            headers={"User-Agent": "MIRAS-OCR-Research/1.0 (+Apache-2.0 text fetch)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = resp.read()
            if data:
                tmp = target_path.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(target_path)
        except (OSError, urllib.error.URLError, TimeoutError):
            pass

    if target_path.is_file():
        raw_bytes = target_path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        line_cnt = len(raw_bytes.decode("utf-8", errors="ignore").splitlines())
        meta = {
            "source_id": spec["source_id"],
            "url": spec["url"],
            "license": spec["license"],
            "sha256": sha,
            "line_count": line_cnt,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return OpenCorpusManifest(
            profile_id=profile_id,
            source_id=spec["source_id"],
            source_url=spec["url"],
            license_name=spec["license"],
            cache_path=target_path,
            content_sha256=sha,
            raw_lines_loaded=line_cnt,
            downloaded_at_utc=meta["updated_at_utc"],
        )

    return OpenCorpusManifest(
        profile_id=profile_id,
        source_id="local_rich_corpus_fallback",
        source_url=spec["url"],
        license_name="CC0-1.0",
        cache_path=None,
        content_sha256=None,
        raw_lines_loaded=0,
        downloaded_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def _extract_valid_slices(
    raw_lines: list[str],
    *,
    charset: CharacterSet,
    max_len: int = 80,
    min_len: int = 3,
) -> list[str]:
    allowed = set(charset.characters)
    cleaned: list[str] = []
    for raw in raw_lines:
        txt = _SPACE_RE.sub(" ", unicodedata.normalize("NFC", raw)).strip()
        if len(txt) < min_len:
            continue
        # Keep only characters covered by the profile's CharacterSet
        filtered = "".join(ch if ch in allowed else " " for ch in txt)
        filtered = _SPACE_RE.sub(" ", filtered).strip()
        if len(filtered) < min_len:
            continue
        if len(filtered) <= max_len:
            cleaned.append(filtered)
            continue
        # Chunk long corpus sentences at word boundaries like real book/report lines (25..78 chars).
        words = filtered.split(" ")
        cur: list[str] = []
        cur_len = 0
        for w in words:
            if not w:
                continue
            if cur and cur_len + 1 + len(w) > max_len:
                cand = " ".join(cur)
                if len(cand) >= min_len:
                    cleaned.append(cand)
                cur = [w]
                cur_len = len(w)
            else:
                cur.append(w)
                cur_len += (1 if cur_len else 0) + len(w)
        if cur:
            cand = " ".join(cur)
            if len(cand) >= min_len:
                cleaned.append(cand)
    return cleaned


def _generate_rich_turkish_lines(count: int, *, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    suffixes = ("", "ler", "lar", "de", "da", "den", "dan", "nin", "nın", "si", "sı", "leri", "ları", "le", "la")
    connectives = ("ve", "ile", "veya", "için", "göre", "kadar", "olarak", "üzerine", "altında", "arasında")
    months = ("Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık")
    punct_pairs = ((".", ""), ("!", ""), ("?", ""), (":", ""), (";", ""), ("«", "»"), ("(", ")"), ("\"", "\""))

    out: list[str] = list(_TR_HEADERS)
    # Single-word and short badge labels (matching cover labels like KONU, AMAÇ, HAZIRLAYANLAR)
    for w in _TR_NOUNS[:45]:
        out.append(_turkish_upper(w))
        out.append(_turkish_title(w))

    for i in range(count * 2):
        if len(out) >= count:
            break
        mode = int(rng.integers(0, 14))
        n1 = _TR_NOUNS[int(rng.integers(0, len(_TR_NOUNS)))]
        n2 = _TR_NOUNS[int(rng.integers(0, len(_TR_NOUNS)))]
        n3 = _TR_NOUNS[int(rng.integers(0, len(_TR_NOUNS)))]
        m1 = _TR_MODIFIERS[int(rng.integers(0, len(_TR_MODIFIERS)))]
        m2 = _TR_MODIFIERS[int(rng.integers(0, len(_TR_MODIFIERS)))]
        v1 = _TR_VERBS[int(rng.integers(0, len(_TR_VERBS)))]
        c1 = connectives[int(rng.integers(0, len(connectives)))]
        s1 = suffixes[int(rng.integers(0, len(suffixes)))]
        num = int(rng.integers(1, 2030))
        pct = int(rng.integers(1, 100))

        if mode == 0:
            line = f"{_turkish_title(m1)} {n1}{s1} {c1} {m2} {n2} {v1}."
        elif mode == 1:
            line = f"{_turkish_title(n1)} {c1} {n2} ({num}) · Sayfa {pct}"
        elif mode == 2:
            line = f"{_turkish_upper(m1)} {_turkish_upper(n1)} VE {_turkish_upper(n2)}"
        elif mode == 3:
            month = months[int(rng.integers(0, len(months)))]
            line = f"{int(rng.integers(1, 29))} {month} {int(rng.integers(1928, 2027))} — {m1} {n1}: %{pct}"
        elif mode == 4:
            lp, rp = punct_pairs[int(rng.integers(0, len(punct_pairs)))]
            if rp:
                line = f"{lp}{_turkish_title(n1)} {n2}{rp} {v1}; {m1} {n3}."
            else:
                line = f"{_turkish_title(m1)} {n1} {n2} {v1}{lp}"
        elif mode == 5:
            # Explicit phrases covering lowercase-starting lines and partial fragments like "görselinden metne hat"
            line = f"{m1} {n1}{s1} {n2} {n3}"
        elif mode == 6:
            line = f"{int(rng.integers(1, 25))}.{int(rng.integers(1, 12))}. {_turkish_title(n1)}-{n2} [{num}/{pct}]"
        elif mode == 7:
            line = f"• {_turkish_title(m1)} {n1} {c1} {m2} {n2} ({pct}%)"
        elif mode == 8:
            price = int(rng.integers(10, 999))
            line = f"{_turkish_title(n1)}#{num} @miras | {price}₺ / {pct}€"
        elif mode == 9:
            # ALL-CAPS Turkish words contrasting İ/I, Ö/O, Ü/U, Ş/S, Ç/C, Ğ/G
            line = f"{_turkish_upper(n1)} {_turkish_upper(m1)} {_turkish_upper(n2)} {_turkish_upper(n3)}"
        elif mode == 10:
            # Middle-dot numbered diagram box headers (e.g. `1 · Tarama`, `2 · Kayıt`)
            step_n = int(rng.integers(1, 16))
            line = f"{step_n} · {_turkish_title(n1)} {n2}"
        elif mode == 11:
            # Technical CLI, file path, SHA/JSON/CER snippets
            sub_k = int(rng.integers(0, 4))
            if sub_k == 0:
                line = f"data/raw/{n1}, SHA-{pct}, {n2}.json"
            elif sub_k == 1:
                line = f"ocr_eval: CER={pct}, WER={num} — {n1}/{n2}"
            elif sub_k == 2:
                line = f'{{"cilt": {pct}, "sayfa": {num}, "tur": "{n1}"}}'
            else:
                line = f"{num} dpi gri tonlama, kayıpsız TIFF ({n1})"
        elif mode == 12:
            # Quoted dates, titles, certificate/reference codes
            d_str = f"{int(rng.integers(1, 29)):02d}.{int(rng.integers(1, 13)):02d}.{int(rng.integers(1995, 2029))}"
            code_chars = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz0123456789"
            code = "".join(code_chars[int(rng.integers(0, len(code_chars)))] for _ in range(8))
            if int(rng.integers(0, 2)) == 0:
                line = f'"{d_str}"'
            else:
                line = f"Sertifika No: {code} ({n1})"
        else:
            line = f"{_turkish_title(n1)}’de {m1} {n2} ile {n3} {v1}."

        if 3 <= len(line) <= 84:
            out.append(line)
    return out


def _generate_rich_arabic_lines(count: int, *, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    east = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
    out: list[str] = []
    for _ in range(count * 2):
        if len(out) >= count:
            break
        w = [_AR_WORDS[int(rng.integers(0, len(_AR_WORDS)))] for _ in range(int(rng.integers(3, 8)))]
        num = int(rng.integers(1, 1448))
        num_e = str(num).translate(east)
        mode = int(rng.integers(0, 4))
        if mode == 0:
            line = f"{w[0]} {w[1]} {w[2]} {w[3]} ({num_e})."
        elif mode == 1:
            line = f"«{w[0]}» {w[1]}، {w[2]} {w[3]} [{num}]؛"
        elif mode == 2:
            from src.unicode_text.arabic_unicode import strip_arabic_diacritics

            line = strip_arabic_diacritics(f"{' '.join(w[:5])} - {num_e}")
        else:
            line = " ".join(w) + "!"
        if 4 <= len(line) <= 78:
            out.append(unicodedata.normalize("NFC", line))
    return out


def _generate_rich_ottoman_lines(count: int, *, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    ar_num = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
    out: list[str] = [
        "علم و حكمت: گوزل سوزڭ ايشيغى، پاك و روشن كتاب.",
        "استانبول مطبعه عامره ده باصيلان تاريخى نسخه (١٣١٠) ٭",
        "چيچك، ژاله، گنج، پنچره و دڭز كله‌لرى عثمانلى املاسنده آيريدر.",
    ]
    for _ in range(count * 2):
        if len(out) >= count:
            break
        n = int(rng.integers(3, 8))
        words = [_OTA_WORDS[int(rng.integers(0, len(_OTA_WORDS)))] for _ in range(n)]
        num = str(int(rng.integers(10, 1345))).translate(ar_num)
        mode = int(rng.integers(0, 4))
        if mode == 0:
            line = f"{words[0]} و {words[1]}: {' '.join(words[2:])} ({num})."
        elif mode == 1:
            line = f"«{words[0]}» {' '.join(words[1:])}؛ صحيفه {num} ٭"
        elif mode == 2:
            line = " ".join(words) + f" — {num}"
        else:
            line = f"{words[0]}، {words[1]}، {' '.join(words[2:])}!"
        if 4 <= len(line) <= 78:
            out.append(unicodedata.normalize("NFC", line))
    return out


def collect_profile_text_lines(
    profile_id: str,
    *,
    charset: CharacterSet,
    target_count: int,
    seed: int = 42,
    allow_network: bool = True,
    cache_dir: str | Path = DEFAULT_OPEN_CORPORA_CACHE_DIR,
) -> tuple[list[str], OpenCorpusManifest]:
    """Collect ``target_count`` deduplicated, charset-clean Unicode lines from open text + domain generators."""
    manifest = download_langdata_training_text(
        profile_id,
        cache_dir=cache_dir,
        allow_network=allow_network,
    )

    pool: list[str] = []
    if manifest.cache_path is not None and manifest.cache_path.is_file():
        raw_lines = manifest.cache_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        ext_clean = _extract_valid_slices(raw_lines, charset=charset, max_len=78, min_len=4)
        rng = np.random.default_rng(seed)
        if ext_clean:
            perm = rng.permutation(len(ext_clean))
            # Take up to ~65% from open langdata_lstm corpus and reserve ~35% for headers/domain patterns
            cap = int(target_count * 0.65)
            pool.extend(ext_clean[int(i)] for i in perm[:cap])

    need_domain = max(target_count - len(pool), int(target_count * 0.35)) + 500
    if profile_id == "tr_latin_print":
        dom_raw = _generate_rich_turkish_lines(need_domain * 2, seed=seed + 101)
    elif profile_id in ("ar_modern_print", "ar_historical_print"):
        dom_raw = _generate_rich_arabic_lines(need_domain * 2, seed=seed + 202)
    elif profile_id == "ottoman_print":
        dom_raw = _generate_rich_ottoman_lines(need_domain * 2, seed=seed + 303)
    else:
        dom_raw = _generate_rich_turkish_lines(need_domain * 2, seed=seed + 404)

    dom_clean = _extract_valid_slices(dom_raw, charset=charset, max_len=78, min_len=3)
    pool.extend(dom_clean)

    # Deduplicate while preserving deterministic order, then shuffle deterministically
    seen: set[str] = set()
    unique: list[str] = []
    for line in pool:
        if line in seen:
            continue
        try:
            charset.encode(line, profile_id=profile_id, reject_special_tokens=True)
            validate_raw_transcription(line, AnnotationType.TEXT_LINE)
        except Exception:
            continue
        seen.add(line)
        unique.append(line)
        if len(unique) >= target_count:
            break

    if charset is not None:
        # Ensure rare characters (Q, q, …, _, {, }, ·, ₺, €) receive rich balanced coverage.
        pool_set = set(unique)
        anchors: list[str] = []
        min_per_char = min(150, max(1, target_count // 180))
        rng_anchor = np.random.default_rng(seed + 909)
        for ch in charset.characters:
            if ch == " ":
                continue
            cur_cnt = sum(1 for ln in unique if ch in ln)
            needed = min_per_char - cur_cnt
            attempts = 0
            while needed > 0 and attempts < needed * 3 + 10:
                attempts += 1
                w1 = _TR_NOUNS[int(rng_anchor.integers(0, len(_TR_NOUNS)))]
                w2 = _TR_MODIFIERS[int(rng_anchor.integers(0, len(_TR_MODIFIERS)))]
                n_val = int(rng_anchor.integers(1, 999))
                variant = int(attempts % 3)
                if variant == 0:
                    seg = f"{_turkish_title(w1)} {ch} {w2} ({n_val})"
                elif variant == 1:
                    seg = f"{ch}{w1} · {w2}{ch} [{n_val}]"
                else:
                    seg = f"{_turkish_upper(w1)} {ch} {n_val} {ch}"
                if seg in pool_set or len(seg) > 78:
                    continue
                try:
                    charset.encode(seg, profile_id=profile_id, reject_special_tokens=True)
                    validate_raw_transcription(seg, AnnotationType.TEXT_LINE)
                    anchors.append(seg)
                    pool_set.add(seg)
                    needed -= 1
                except Exception:
                    continue

    rng_out = np.random.default_rng(seed + 777)
    idx_perm = rng_out.permutation(len(unique))
    shuffled = [unique[int(i)] for i in idx_perm]
    if "anchors" in locals() and anchors:
        shuffled = anchors + shuffled[: max(0, target_count - len(anchors))]
        idx_final = rng_out.permutation(len(shuffled))
        shuffled = [shuffled[int(i)] for i in idx_final]
    return shuffled, manifest
