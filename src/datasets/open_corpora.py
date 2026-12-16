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
    "ottoman_print": {
        "source_id": "src_ext_ud_ottoman_open_001",
        "url": "https://raw.githubusercontent.com/UniversalDependencies/UD_Ottoman_Turkish-BOUN/master/ota_boun-ud-train.conllu",
        "filename": "ota_boun-ud-train.conllu",
        "license": "CC-BY-SA-4.0 + Apache-2.0",
    },
}

OTTOMAN_OPEN_TEXT_SOURCES: tuple[dict[str, str], ...] = (
    {
        "source_id": "src_ext_ud_ota_boun_train",
        "url": "https://raw.githubusercontent.com/UniversalDependencies/UD_Ottoman_Turkish-BOUN/master/ota_boun-ud-train.conllu",
        "filename": "ota_boun-ud-train.conllu",
        "format": "conllu",
        "license": "CC-BY-SA-4.0",
    },
    {
        "source_id": "src_ext_ud_ota_boun_dev",
        "url": "https://raw.githubusercontent.com/UniversalDependencies/UD_Ottoman_Turkish-BOUN/master/ota_boun-ud-dev.conllu",
        "filename": "ota_boun-ud-dev.conllu",
        "format": "conllu",
        "license": "CC-BY-SA-4.0",
    },
    {
        "source_id": "src_ext_ud_ota_boun_test",
        "url": "https://raw.githubusercontent.com/UniversalDependencies/UD_Ottoman_Turkish-BOUN/master/ota_boun-ud-test.conllu",
        "filename": "ota_boun-ud-test.conllu",
        "format": "conllu",
        "license": "CC-BY-SA-4.0",
    },
    {
        "source_id": "src_ext_ud_ota_dudu_train",
        "url": "https://raw.githubusercontent.com/UniversalDependencies/UD_Ottoman_Turkish-DUDU/master/ota_dudu-ud-train.conllu",
        "filename": "ota_dudu-ud-train.conllu",
        "format": "conllu",
        "license": "CC-BY-SA-4.0",
    },
    {
        "source_id": "src_ext_ud_ota_dudu_dev",
        "url": "https://raw.githubusercontent.com/UniversalDependencies/UD_Ottoman_Turkish-DUDU/master/ota_dudu-ud-dev.conllu",
        "filename": "ota_dudu-ud-dev.conllu",
        "format": "conllu",
        "license": "CC-BY-SA-4.0",
    },
    {
        "source_id": "src_ext_ud_ota_dudu_test",
        "url": "https://raw.githubusercontent.com/UniversalDependencies/UD_Ottoman_Turkish-DUDU/master/ota_dudu-ud-test.conllu",
        "filename": "ota_dudu-ud-test.conllu",
        "format": "conllu",
        "license": "CC-BY-SA-4.0",
    },
    {
        "source_id": "src_ext_langdata_lstm_fas_001",
        "url": "https://raw.githubusercontent.com/tesseract-ocr/langdata_lstm/main/fas/fas.training_text",
        "filename": "fas.training_text",
        "format": "plain",
        "license": "Apache-2.0",
    },
    {
        "source_id": "src_ext_langdata_lstm_ara_001",
        "url": "https://raw.githubusercontent.com/tesseract-ocr/langdata_lstm/main/ara/ara.training_text",
        "filename": "ara.training_text",
        "format": "plain",
        "license": "Apache-2.0",
    },
)

_SPACE_RE = re.compile(r"\s+")
_LATIN_LETTER_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşüÂâÎîÛû]")
_ZWNJ = "\u200c"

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
    # Core classical Ottoman nouns, virtues, and prose lexicon (ZERO leakage from Risale test PDF)
    "علم", "حكمت", "معرفت", "حقيقت", "اخلاص", "شفقت", "تواضع", "فضيلت", "سعادت", "عدالت",
    "مرحمت", "عنايت", "هدايت", "بركت", "قدرت", "ارادت", "حكم", "برهان", "دليل", "اصول",
    "فكر", "شكر", "صبر", "ذكر", "عبادت", "سكونت", "استقامت", "تمكين", "بصيرت", "درايت",
    "كتاب", "صحيفه", "سطر", "مقاله", "رساله", "مطبوع", "خط", "قلم", "دفتر", "كاغد",
    "نشان", "عبارت", "فصل", "باب", "قسم", "مدار", "بيان", "ايضاح", "تحقيق", "تصحيح",
    "تقرير", "تحرير", "تفسير", "ترجمه", "ترتيب", "تنظيم", "تدوين", "تعميم", "تعريف", "تقسيم",
    "قلب", "روح", "عقل", "وجدان", "فطرت", "احوال", "امور", "اسباب", "عالم", "نظام",
    "ارض", "سما", "بحر", "شمس", "قمر", "نجم", "سحر", "صباح", "شام", "زمان",
    # Ottoman-specific consonants (پ چ ژ گ ڭ)
    "پادشاه", "پنجره", "پاك", "پرواز", "پيغام", "پيشين", "پارلاق", "پياده", "پريشان", "پايان",
    "چيچك", "چوق", "چيقار", "چاره", "چشم", "چراغ", "چاليشقان", "چوچوق", "چمن", "چارشو",
    "ژاله", "مژده", "پژمرده", "ژورنال", "روژ", "اژدر",
    "گوزل", "گنج", "گوڭل", "گورونن", "گورمك", "گوسترمك", "گچمك", "گلمك", "گيتمك", "گوك",
    "گونش", "گوندوز", "گيجه", "گليش", "گوزلك", "گرچك", "گمان", "گذرگاه",
    "دڭز", "يڭى", "سوڭره", "اوڭا", "بڭا", "سڭا", "بيڭ", "صوڭ", "آڭلامق", "دوكوڭ",
    "گوكڭ", "سوزڭ", "ايشيغڭ", "قلمڭ", "كتابڭ", "عالمڭ", "كونڭ",
    # Geographical & historical Ottoman names
    "استانبول", "انقره", "ازمير", "بوسنه", "قونيه", "بروسه", "ادرنه", "طربزون", "اسكدار",
    "سلانيك", "بغداد", "دمشق", "قاهره", "سيواس", "ارضروم", "قيصرى",
    "مدرسه", "مكتبه", "سلطان", "وزير", "قاضى", "مؤلف", "محرر", "ناشر", "مطبعه", "مكتوب",
    "خليفه", "دولت", "ملت", "شريعت", "قانون", "نظامنامه", "مذاكره", "مشورت", "مجلس",
    # Shadda & vocalized Ottoman words (crucial for distinguishing shadda ّ and harakat)
    "حقّ", "حدّ", "مدّت", "شدّت", "صحّت", "مادّى", "معنوى", "توجّه", "تعلّق", "تفكّر",
    "تشكّر", "تحقّق", "مؤلّف", "معلّم", "مقدّمه", "متعدّد", "مطبّع", "حجّت", "امّت",
    "ملّت", "نعمت", "ذمّت", "همّت", "البتّه", "مظفّر", "منوّر", "مكرّر", "محكّم", "مسلّم",
    "بسم", "الله", "تعالى", "الحمد", "لله", "رحمة",
    # Verbs, copulas, postpositions, conjunctions
    "اوقونور", "يازيلير", "ايدر", "اولور", "بولونور", "كورونور", "بيان", "قالير", "آلير",
    "ويرير", "گتيرير", "ايلر", "ايتمك", "ايتمش", "ايتمشدر", "اولمالى", "اولمشدر", "واردر", "يوقدر",
    "بو", "شو", "او", "بر", "ايكى", "اوچ", "درت", "بش", "التى", "يدى", "سكز",
    "طقوز", "اون", "يوز", "ايله", "ايچون", "اوزره", "كوره", "دخى", "هم", "بلكه", "ايسه",
    "فقط", "زيرا", "چونكه", "اگر", "هر", "بتون", "هيچ", "حتى", "كبی", "قارشى",
)

_OTA_ZWNJ_WORDS: tuple[str, ...] = (
    "صحيفه‌سی", "صحيفه‌سنده", "صحيفه‌سيله", "مقاله‌سی", "مقاله‌سيله", "مكتبه‌سی",
    "مكتبه‌سنده", "عباره‌سی", "عباره‌سيله", "دائره‌سی", "دائره‌سنده", "وظيفه‌سی",
    "وظيفه‌سيله", "واسطه‌سی", "حكمته‌", "حقيقته‌", "مؤلّفه‌", "نسخه‌سی",
    "قصه‌سی", "مسئله‌سی", "جمله‌سی", "كلّمه‌لرى", "كله‌لرى", "مرتبه‌سنده",
)

_OTA_PERSIAN_VARIANT_TRANS = str.maketrans({"ي": "ی", "ك": "ک"})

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


def _extract_conllu_text_lines(raw_text: str) -> list[str]:
    """Extract clean plain sentences from Universal Dependencies ``# text = ...`` comments."""
    lines: list[str] = []
    for raw in raw_text.splitlines():
        if raw.startswith("# text ="):
            txt = raw[len("# text =") :].strip()
            if txt:
                lines.append(txt)
    return lines


def _fetch_open_text_file(
    *,
    url: str,
    target_path: Path,
    meta_path: Path,
    source_id: str,
    license_name: str,
    allow_network: bool,
    timeout_sec: float,
) -> bool:
    if not target_path.exists() and allow_network:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "MIRAS-OCR-Research/1.0 (+Open-Text-Corpus-Only)"},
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

    if not target_path.is_file():
        return False

    raw_bytes = target_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    line_cnt = len(raw_bytes.decode("utf-8", errors="ignore").splitlines())
    meta = {
        "source_id": source_id,
        "url": url,
        "license": license_name,
        "sha256": sha,
        "line_count": line_cnt,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return True


def download_ottoman_open_corpora(
    *,
    cache_dir: str | Path = DEFAULT_OPEN_CORPORA_CACHE_DIR,
    timeout_sec: float = 20.0,
    allow_network: bool = True,
) -> tuple[list[str], list[str], OpenCorpusManifest]:
    """Fetch open-licensed Ottoman UD text + Apache-2.0 Persian/Arabic text (raw text ONLY)."""
    out_dir = assert_not_in_raw_data(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ota_lines: list[str] = []
    support_lines: list[str] = []
    loaded_sources: list[dict[str, str]] = []
    first_cache_path: Path | None = None

    for spec in OTTOMAN_OPEN_TEXT_SOURCES:
        target = (out_dir / spec["filename"]).resolve()
        meta_path = (out_dir / f"{spec['filename']}.meta.json").resolve()
        ok = _fetch_open_text_file(
            url=spec["url"],
            target_path=target,
            meta_path=meta_path,
            source_id=spec["source_id"],
            license_name=spec["license"],
            allow_network=allow_network,
            timeout_sec=timeout_sec,
        )
        if not ok:
            continue
        if first_cache_path is None:
            first_cache_path = target
        text = target.read_text(encoding="utf-8", errors="ignore")
        if spec["format"] == "conllu":
            extracted = _extract_conllu_text_lines(text)
            ota_lines.extend(extracted)
        else:
            extracted = [ln.strip() for ln in text.splitlines() if ln.strip()]
            support_lines.extend(extracted)
        loaded_sources.append({"source_id": spec["source_id"], "license": spec["license"]})

    now_iso = datetime.now(timezone.utc).isoformat()
    if loaded_sources:
        combo_sha = hashlib.sha256(
            "|".join(f"{s['source_id']}:{len(ota_lines)}:{len(support_lines)}" for s in loaded_sources).encode("utf-8")
        ).hexdigest()
        return (
            ota_lines,
            support_lines,
            OpenCorpusManifest(
                profile_id="ottoman_print",
                source_id="src_ext_ud_ottoman_and_langdata_open",
                source_url="https://github.com/UniversalDependencies/UD_Ottoman_Turkish-BOUN",
                license_name="CC-BY-SA-4.0 + Apache-2.0",
                cache_path=first_cache_path,
                content_sha256=combo_sha,
                raw_lines_loaded=len(ota_lines) + len(support_lines),
                downloaded_at_utc=now_iso,
            ),
        )

    return (
        [],
        [],
        OpenCorpusManifest(
            profile_id="ottoman_print",
            source_id="local_rich_corpus_fallback",
            source_url="https://github.com/UniversalDependencies/UD_Ottoman_Turkish-BOUN",
            license_name="CC0-1.0",
            cache_path=None,
            content_sha256=None,
            raw_lines_loaded=0,
            downloaded_at_utc=now_iso,
        ),
    )


def download_langdata_training_text(
    profile_id: str,
    *,
    cache_dir: str | Path = DEFAULT_OPEN_CORPORA_CACHE_DIR,
    timeout_sec: float = 20.0,
    allow_network: bool = True,
) -> OpenCorpusManifest:
    """Download or reuse cached open plain Unicode text for ``profile_id``."""
    if profile_id == "ottoman_print":
        _, _, manifest = download_ottoman_open_corpora(
            cache_dir=cache_dir,
            timeout_sec=timeout_sec,
            allow_network=allow_network,
        )
        return manifest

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

    if _fetch_open_text_file(
        url=spec["url"],
        target_path=target_path,
        meta_path=meta_path,
        source_id=spec["source_id"],
        license_name=spec["license"],
        allow_network=allow_network,
        timeout_sec=timeout_sec,
    ):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return OpenCorpusManifest(
            profile_id=profile_id,
            source_id=spec["source_id"],
            source_url=spec["url"],
            license_name=spec["license"],
            cache_path=target_path,
            content_sha256=meta["sha256"],
            raw_lines_loaded=int(meta["line_count"]),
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
    latin_allowed = "a" in allowed or "A" in allowed
    has_zwnj = _ZWNJ in allowed
    cleaned: list[str] = []
    for raw in raw_lines:
        txt = _SPACE_RE.sub(" ", unicodedata.normalize("NFC", raw)).strip()
        if len(txt) < min_len:
            continue
        if not latin_allowed and _LATIN_LETTER_RE.search(txt):
            # Reject Latin-script fragments when building strict Arabic/Ottoman corpora.
            continue
        # Preserve ZWNJ cleanly if supported by the target charset; normalize stray whitespace around it.
        filtered = "".join(ch if ch in allowed else " " for ch in txt)
        if has_zwnj:
            filtered = re.sub(r"\u200c+", _ZWNJ, filtered)
            filtered = re.sub(r"\s*\u200c\s*", lambda m: " " if (" " in m.group(0)) else _ZWNJ, filtered)
        filtered = _SPACE_RE.sub(" ", filtered).strip().strip(_ZWNJ).strip()
        if len(filtered) < min_len:
            continue
        if not latin_allowed and not any("\u0621" <= ch <= "\u06FF" for ch in filtered):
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
                cand = " ".join(cur).strip(_ZWNJ).strip()
                if len(cand) >= min_len:
                    cleaned.append(cand)
                cur = [w]
                cur_len = len(w)
            else:
                cur.append(w)
                cur_len += (1 if cur_len else 0) + len(w)
        if cur:
            cand = " ".join(cur).strip(_ZWNJ).strip()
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
    fa_num = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
    suffixes = ("", "لر", "لرى", "در", "ده", "دن", "ڭ", "ى", "مز", "كز", "كزده", "يه", "ندن", "له")
    copulas = ("در", "ايدر", "اولور", "بولونور", "واردر", "يوقدر", "گورونور", "اوقونور", "يازيلير")

    out: list[str] = [
        "علم و حكمت: گوزل سوزڭ ايشيغى، پاك و روشن كتاب.",
        "استانبول مطبعه عامره ده باصيلان تاريخى نسخه (١٣١٠) ٭",
        "چيچك، ژاله، گنج، پنچره و دڭز كله‌لرى عثمانلى املاسنده آيريدر.",
        "بسم الله الرحمن الرحيم: بو كتابڭ صحيفه‌سى پاك و روشن يازيلمشدر.",
        "حكيم و معلّم بيننده تحقيق ايديلن مسئله‌لر متوّج بر رساله‌در.",
        "آڭلاشيلان او كه، گوكڭ و دڭزڭ اسرارى علم و تفكّر ايله آچيلير.",
    ]
    for _ in range(count * 2):
        if len(out) >= count:
            break
        mode = int(rng.integers(0, 8))
        if mode == 0:
            # Classical Ottoman prose sentence with ZWNJ word and suffixes
            w0 = _OTA_WORDS[int(rng.integers(0, len(_OTA_WORDS)))]
            w1 = _OTA_ZWNJ_WORDS[int(rng.integers(0, len(_OTA_ZWNJ_WORDS)))]
            w2 = _OTA_WORDS[int(rng.integers(0, len(_OTA_WORDS)))]
            w3 = _OTA_WORDS[int(rng.integers(0, len(_OTA_WORDS)))]
            suf = suffixes[int(rng.integers(0, len(suffixes)))]
            cop = copulas[int(rng.integers(0, len(copulas)))]
            line = f"{w0} و {w2}{suf} {w1} ايله {w3} {cop}."
        elif mode == 1:
            # Bibliographic / page / footnote rubric line with numerals & brackets
            words = [_OTA_WORDS[int(rng.integers(0, len(_OTA_WORDS)))] for _ in range(int(rng.integers(4, 8)))]
            num_raw = str(int(rng.integers(10, 1440)))
            num_fmt = num_raw.translate(ar_num if float(rng.random()) < 0.6 else (fa_num if float(rng.random()) < 0.8 else {}))
            line = f"«{words[0]}» {' '.join(words[1:4])}؛ صحيفه {num_fmt} ٭ [{words[-1]}]"
        elif mode == 2:
            # Long wrapped prose line (45..76 chars)
            words = [_OTA_WORDS[int(rng.integers(0, len(_OTA_WORDS)))] for _ in range(int(rng.integers(7, 11)))]
            zw = _OTA_ZWNJ_WORDS[int(rng.integers(0, len(_OTA_ZWNJ_WORDS)))]
            line = f"{words[0]}، {' '.join(words[1:5])}؛ {zw} {' '.join(words[5:])}."
        elif mode == 3:
            # Short wrap-around last line of paragraph (1..3 words, like مسافردر. or اوقويابيلير.)
            words = [_OTA_WORDS[int(rng.integers(0, len(_OTA_WORDS)))] for _ in range(int(rng.integers(1, 3)))]
            cop = copulas[int(rng.integers(0, len(copulas)))]
            line = f"{' '.join(words)} {cop}." if len(words) == 1 else f"{' '.join(words)}."
        elif mode == 4:
            # Shadda + Allah ligature + izafet style line
            words = [_OTA_WORDS[int(rng.integers(0, len(_OTA_WORDS)))] for _ in range(int(rng.integers(4, 7)))]
            line = f"بسم الله {words[0]} و {words[1]}: حقّ و حقيقت {words[2]} {words[3]}!"
        elif mode == 5:
            # Persian/Ottoman typographical codepoint blend (ک / ی + Arabic ك / ي + ۀ / ى)
            words = [_OTA_WORDS[int(rng.integers(0, len(_OTA_WORDS)))] for _ in range(int(rng.integers(4, 8)))]
            zw = _OTA_ZWNJ_WORDS[int(rng.integers(0, len(_OTA_ZWNJ_WORDS)))]
            num_raw = str(int(rng.integers(1, 320)))
            raw_line = f"{words[0]} {zw} {' '.join(words[1:])} — {num_raw.translate(ar_num)}"
            line = raw_line.translate(_OTA_PERSIAN_VARIANT_TRANS)
        elif mode == 6:
            # Question, exclamation & dash punctuation line
            words = [_OTA_WORDS[int(rng.integers(0, len(_OTA_WORDS)))] for _ in range(int(rng.integers(3, 6)))]
            line = f"{words[0]}، {words[1]} نچون {words[2]}؟ — {words[-1]}…"
        else:
            # Focused Ottoman 3-dot consonant & sağır-kef drill mixed into natural phrasing
            ota_rich = ("پادشاه", "پنجره", "چيچك", "ژاله", "گوزل", "گنج", "گوڭل", "دڭز", "يڭى", "سوڭره", "اوڭا", "بڭا", "چاره", "پژمرده")
            picks = [ota_rich[int(rng.integers(0, len(ota_rich)))] for _ in range(int(rng.integers(3, 5)))]
            tail = _OTA_WORDS[int(rng.integers(0, len(_OTA_WORDS)))]
            line = f"{picks[0]}، {picks[1]} و {picks[2]} {tail} ({int(rng.integers(1, 99))})."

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
    rng = np.random.default_rng(seed)
    pool: list[str] = []

    if profile_id == "ottoman_print":
        ota_raw, sup_raw, manifest = download_ottoman_open_corpora(
            cache_dir=cache_dir,
            allow_network=allow_network,
        )
        if ota_raw:
            ota_clean = _extract_valid_slices(ota_raw, charset=charset, max_len=78, min_len=4)
            if ota_clean:
                perm = rng.permutation(len(ota_clean))
                cap_ota = int(target_count * 0.45)
                pool.extend(ota_clean[int(i)] for i in perm[:cap_ota])
        if sup_raw:
            sup_clean = _extract_valid_slices(sup_raw, charset=charset, max_len=78, min_len=6)
            if sup_clean:
                perm_s = rng.permutation(len(sup_clean))
                cap_sup = int(target_count * 0.15)
                pool.extend(sup_clean[int(i)] for i in perm_s[:cap_sup])
    else:
        manifest = download_langdata_training_text(
            profile_id,
            cache_dir=cache_dir,
            allow_network=allow_network,
        )
        if manifest.cache_path is not None and manifest.cache_path.is_file():
            raw_lines = manifest.cache_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            ext_clean = _extract_valid_slices(raw_lines, charset=charset, max_len=78, min_len=4)
            if ext_clean:
                perm = rng.permutation(len(ext_clean))
                # Take up to ~65% from open langdata_lstm corpus and reserve ~35% for headers/domain patterns
                cap = int(target_count * 0.65)
                pool.extend(ext_clean[int(i)] for i in perm[:cap])

    need_domain = max(target_count - len(pool), int(target_count * 0.40)) + 800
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
        # Ensure rare profile characters receive balanced coverage (combining marks attach to a valid base letter).
        pool_set = set(unique)
        anchors: list[str] = []
        min_per_char = min(150, max(1, target_count // 180))
        rng_anchor = np.random.default_rng(seed + 909)
        is_rtl_profile = profile_id == "ottoman_print" or profile_id.startswith("ar_")
        word_bank = _OTA_WORDS if profile_id == "ottoman_print" else (_AR_WORDS if profile_id.startswith("ar_") else _TR_NOUNS)
        for ch in charset.characters:
            if ch in (" ", _ZWNJ, "\u0640"):
                continue
            cur_cnt = sum(1 for ln in unique if ch in ln)
            needed = min_per_char - cur_cnt
            attempts = 0
            while needed > 0 and attempts < needed * 4 + 12:
                attempts += 1
                w1 = word_bank[int(rng_anchor.integers(0, len(word_bank)))]
                w2 = word_bank[int(rng_anchor.integers(0, len(word_bank)))]
                n_val = int(rng_anchor.integers(1, 999))
                if is_rtl_profile:
                    if unicodedata.category(ch) == "Mn":
                        seg = f"ب{ch}ر {w1} {w2} ({n_val})"
                    elif ch in ("،", "؛", "؟", ".", ":", "!", "٭", "—", "…", "-"):
                        seg = f"{w1}{ch} {w2} {n_val}"
                    else:
                        seg = f"{w1} {ch} {w2} ({n_val})"
                else:
                    w2_mod = _TR_MODIFIERS[int(rng_anchor.integers(0, len(_TR_MODIFIERS)))]
                    variant = int(attempts % 3)
                    if variant == 0:
                        seg = f"{_turkish_title(w1)} {ch} {w2_mod} ({n_val})"
                    elif variant == 1:
                        seg = f"{ch}{w1} · {w2_mod}{ch} [{n_val}]"
                    else:
                        seg = f"{_turkish_upper(w1)} {ch} {n_val} {ch}"
                seg = unicodedata.normalize("NFC", seg)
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
