# MİRAS OCR
## Çok Alfabeli Tarihî Belge, Risale-i Nur ve Arapça Kaynak Tanıma Sistemi

**Belge türü:** Ana proje şartnamesi, teknik tasarım ve geliştirme yol haritası  
**Sürüm:** 2.0  
**Tarih:** 5 Aralık 2026  
**Hedef kullanıcı:** Proje ekibi, ders öğretim elemanı ve AI destekli yazılım geliştirme ajanları  
**Durum:** Tasarım / uygulama öncesi temel şartname

---

## Belge nasıl kullanılmalı?

Bu dosya projenin ana doğruluk kaynağıdır. İnsan geliştiriciler ve AI kodlama ajanları işe başlamadan önce bu belgeyi okumalıdır. Kodlama görevleri küçük ve test edilebilir parçalara ayrılmalıdır. Bir görev tamamlandığında ilgili kabul ölçütleri ve testler sağlanmadan sonraki aşamaya geçilmemelidir.

- `MIRAS_OCR_MASTER_PLAN.md`: Ürün kapsamı, mimari, veri, modeller, değerlendirme ve yol haritası.
- `AI_AGENT_GUIDE.md`: AI kodlama ajanlarının izleyeceği kesin çalışma kuralları.
- `project_profiles.yaml`: Tanıma profillerinin makine tarafından okunabilir tanımları.
- `annotation_record.schema.json`: Veri etiketleme kayıtlarının asgari JSON şeması.
- `ROADMAP.csv`: İş paketleri ve tamamlanma ölçütlerinin takip listesi.
- `document_record.schema.json`: Eser/kaynak metadata kayıtlarının belge düzeyi JSON şeması.
- `SOURCE_REGISTRY_TEMPLATE.csv`: Veri kaynağı, lisans ve kullanım izni envanteri.
- `AI_TASK_TEMPLATE.md`: AI kodlama ajanlarına tekil ve ölçülebilir görev verme şablonu.

**Önemli:** Bu belge bir proje planıdır; herhangi bir modelin eğitildiği, belirli bir doğruluk elde edildiği veya veri lisanslarının otomatik olarak onaylandığı anlamına gelmez.

# 1. Yönetici özeti

MİRAS OCR; Latin harfli Türkçe, Osmanlı Türkçesi ve Arapça yazılı kaynakların taranmış veya fotoğraflanmış görüntülerini dijital metne dönüştürmek üzere geliştirilecek çok profilli bir belge tanıma sistemidir. Projede görüntü işleme, sayfa düzeni analizi, satır tespiti, derin öğrenme tabanlı metin tanıma, Unicode metin oluşturma, kaynak/metadata yönetimi ve doğrulanabilir metin arama bileşenleri bulunacaktır.

Sistem, hazır OCR motorlarını ana tanıma motoru olarak kullanmayacaktır. Görüntü işleme algoritmaları, sayfa/satır analizi, veri etiketleme aracı, CRNN tabanlı tanıma mimarisi, eğitim döngüsü, çözümleme ve değerlendirme kodları proje ekibi tarafından geliştirilecektir. PyTorch, NumPy, Pillow ve PDF rasterleştirme gibi genel amaçlı altyapılar kullanılabilir; hazır OCR ağırlıkları veya hazır OCR servisleri kullanılmaz.

## 1.1. Tanıma profilleri

| Profil | İçerik | İlk hedef | Teknik görev |
|---|---|---|---|
| `tr_latin_print` | Latin harfli Risale-i Nur ve Türkçe basılı kaynaklar | Basılı Latin Türkçesi | OCR |
| `ota_arabic_print` | Osmanlı Türkçesi, Arap harfli matbu kitap ve belgeler | Nesih/Naskh matbu | OCR |
| `ota_arabic_handwritten` | Osmanlıca el yazması kaynaklar | Elde erişilebilir tek yazı türü / koleksiyon | HTR |
| `ar_modern_print` | Modern Arapça basılı kitaplar, makaleler ve kaynaklar | Temiz Naskh basılı Arapça | OCR |
| `ar_historical_print` | Klasik/eski Arapça matbu kitaplar, taş baskılar ve tarihî basılı belgeler | Veri kaynağına göre Naskh veya tanımlı tarihî baskı stili | OCR, genişletilmiş |
| `ar_historical_handwritten` | Tarihî Arapça el yazmaları | Önce Naskh; veri uygunsa Ruq'ah/Mağribî ayrı deney | HTR, ileri aşama |
| `ar_quranic` | Mushaf/Kur'an sayfaları | Uthmani mushaf yazımı ve özel işaretler | Ayrı uzman profil, gelecek sürüm |

Bu profiller aynı uygulamada bulunacaktır. Ancak aynı karakter kümesi ve aynı eğitilmiş ağırlıkların bütün dillere/yazı türlerine otomatik olarak uygun olduğu varsayılmayacaktır. İlk yaklaşım, **tek bir model mimarisi uygulaması ve profil başına ayrı karakter sözlüğü, normalizasyon politikası, eğitim konfigürasyonu ve model ağırlığı** kullanmaktır.

## 1.2. OCR ile belgeyi anlama arasındaki fark

OCR, görüntüdeki yazıyı makine tarafından işlenebilir metne çevirir. Bu işlem tek başına metnin anlamını, tarihî bağlamını veya kaynağın güvenilirliğini anlamak değildir.

Bu nedenle sistem iki katmana ayrılır:

1. **Tanıma katmanı:** Sayfa görüntüsünü, satırları ve karakter dizisini üretir.
2. **Kaynak/belge zekâsı katmanı:** Metin bloklarını, başlıkları, dipnotları, sayfa numaralarını ve kaynak metadata'sını düzenler; metin içinde arama ve sayfa/satır kanıtına bağlı soru-cevap için altyapı sağlar.

Anlam özeti, çeviri veya soru-cevap özellikleri OCR sonucunun yerine geçmez. Bu özellikler daha sonra eklenirse her cevap kaynak belge, sayfa ve mümkünse satır koordinatıyla ilişkilendirilmelidir.

# 2. Problem tanımı ve hedefler

## 2.1. Problem

Tarihî veya güncel kaynaklar çoğu zaman taranmış PDF, fotoğraf ya da sayfa görüntüsü biçimindedir. Görüntüdeki metin seçilemez, aranamaz ve otomatik analiz edilemez. Arap alfabesi temelli yazılarda harflerin bağlanması, bağlama göre biçim değiştirmesi, nokta ve hareke işaretleri, sağdan sola okuma yönü ve yazı türü farklılıkları tanımayı güçleştirir. Tarihî kaynaklarda sayfa bozulmaları, farklı mürekkep, silinme, eğiklik, sütun ve kenar notları da ek zorluk oluşturur. Arap OCR literatürü bu zorlukları özellikle bitişik yazı, noktalama/diakritik, yazı tipi ve veri kıtlığı kapsamında tartışmaktadır [R1].

## 2.2. Ana hedefler

- Görüntüleri OCR için uygun hâle getiren kendi görüntü işleme modülünü geliştirmek.
- Sayfa üzerindeki metin bloklarını, sütunları, satırları ve okuma sırasını belirlemek.
- Latin Türkçesi, Osmanlı Türkçesi ve Arapça için açıkça ayrılmış tanıma profilleri oluşturmak; Arapçada modern basılı, tarihî basılı ve el yazması kaynakları ayrı değerlendirmek.
- CRNN + BiLSTM + CTC taban çizgisini sıfırdan ağırlıklarla eğitmek.
- Arapça ve Osmanlıca metinleri mantıksal Unicode sırasıyla üretmek ve RTL görüntülemeyi doğru yapmak.
- Ham transkripsiyon ile arama için normalize edilmiş metni ayrı saklamak.
- Her tanıma sonucunu kaynak, sayfa ve satır bilgisiyle ilişkilendirmek.
- CER, WER, satır tespit başarısı ve okuma sırası doğruluğunu raporlamak.
- Aynı uygulama üzerinden PDF/görüntü yükleme, görüntüleme, metin düzeltme ve dışa aktarma sağlamak.

## 2.3. Kapsam dışı / garanti edilmeyen hedefler

- İlk sürümde bütün Osmanlı hatlarını veya bütün Arap yazı stillerini tanımak garanti edilmez.
- İlk sürümde her el yazısını, bozuk belgeyi veya çok dilli sayfayı kusursuz okumak hedeflenmez.
- OCR çıktısı otomatik olarak eleştirel neşir, akademik transkripsiyon veya doğrulanmış kaynak metin sayılmaz.
- Çeviri, tefsir, dinî hüküm çıkarma veya tarihî yorum OCR'ın parçası değildir.
- Hazır LLM ile OCR sonuçlarını sessizce değiştirmek yasaktır.
- Lisansı/izin durumu belirsiz kitap görüntülerinin dağıtılması veya model eğitiminde kullanılması varsayılan olarak yasaktır.

# 3. Terminoloji ve temel ayrımlar

| Terim | Bu projedeki anlamı |
|---|---|
| OCR | Basılı veya sayısal metin görüntüsünü makine metnine çevirme |
| HTR | El yazısı metin görüntüsünü makine metnine çevirme |
| Script / yazı sistemi | Latin veya Arap harfleri gibi görsel yazı sistemi |
| Language / dil | Türkçe, Osmanlı Türkçesi veya Arapça gibi dil/ortografik profil |
| Writing style / yazı türü | Nesih/Naskh, Rik'a/Ruq'ah, Talik, Mağribî gibi biçimsel gelenek |
| Ground truth | Görüntüye karşılık gelen insanlarca doğrulanmış hedef transkripsiyon |
| Satır tanıma | Bir satır görüntüsünden karakter dizisi üretme |
| Layout analysis | Sayfa, blok, sütun, başlık, dipnot ve satır bölgelerini bulma |
| RTL | Sağdan sola yazı yönü; metnin mantıksal sırası ile görsel düzen ayrı kavramlardır |
| Raw transcription | Kaynağın yazımını mümkün olduğunca koruyan ham transkripsiyon |
| Normalized text | Arama/karşılaştırma için açık kurallarla üretilen ikincil metin |
| CER / WER | Karakter ve kelime düzeyinde hata oranları |

**Dil ile yazı sistemi aynı şey değildir.** Arap yazısı Arapça ve Osmanlı Türkçesi gibi farklı dillerde kullanılabilir. Arapça yazılmış olması bir metni otomatik olarak Arapça yapmaz. Bu nedenle `language`, `script` ve `writing_style` alanları birbirinden ayrı tutulacaktır [R1].

# 4. Ürün kapsamı ve kullanıcı akışı

## 4.1. Girdi türleri

- Görüntü: PNG, JPG/JPEG, TIFF.
- PDF: taranmış PDF sayfaları ve metin katmanı bulunan dijital PDF.
- İlk sürümde tek sayfa ve çok sayfalı PDF desteklenir.
- Çok büyük PDF'ler için sayfa sayısı, çözünürlük ve dosya boyutu sınırları konfigürasyonla belirlenir.

## 4.2. PDF giriş davranışı

PDF sayfasında gerçek metin katmanı varsa metin katmanı ayrı bir yol üzerinden çıkarılabilir; bu işlem OCR olarak raporlanmamalıdır. Sayfa görüntüden oluşuyorsa PDF sayfası rasterleştirilir ve OCR hattına gönderilir. Uygulama her sayfa için `source_mode = native_text | scanned_image | mixed` alanını kaydeder.

## 4.3. Kullanıcı akışı

1. Kullanıcı PDF veya görüntü yükler.
2. Sistem dosya türünü, sayfa boyutunu ve PDF metin katmanını kontrol eder.
3. Kullanıcı başlangıçta profili seçer: Latin Türkçesi, Osmanlıca matbu, Osmanlıca el yazısı, modern Arapça basılı, tarihî Arapça matbu veya tarihî Arapça el yazısı.
4. Sistem orijinal görüntüyü korur ve seçilen profilin ön işleme reçetesini uygular.
5. Sayfa düzeni ve okuma sırası çözülür.
6. Satır görüntüleri ilgili tanıma modeline verilir.
7. Sistem ham metni, güven/olasılık bilgisini, satır koordinatlarını ve profil bilgisini döndürür.
8. Kullanıcı metni görüntüyle yan yana inceler ve gerektiğinde düzeltir.
9. TXT, JSON ve daha sonra aranabilir PDF dışa aktarımı yapılır.
10. Kaynak/belge zekâsı modülü etkinse belge metadata'sı ve arama indeksi oluşturulur.

## 4.4. Arayüz ekranları

- **Belge yükleme:** Dosya seçme, profil seçme, sayfa aralığı.
- **Görüntü işleme inceleme:** Orijinal, gri tonlama, gürültü giderme, kontrast, eşikleme, eğiklik düzeltme.
- **Sayfa düzeni:** Blok, sütun, başlık, ana metin, dipnot, kenar notu ve sayfa numarası kutuları.
- **Satır etiketleme:** Satır kutusu, transkripsiyon, ham/normalize metin, doğrulama durumu.
- **OCR sonucu:** Görsel satır ile tanınan metni eşleştirme; şüpheli satırları işaretleme.
- **Belge bilgisi:** Başlık, yazar/müellif, tarih, eser, koleksiyon, arşiv, katalog numarası, dil ve yazı türü.
- **Arama:** Kelime/ifade ara, sonuçta kaynak/sayfa/satır göster.
- **Dışa aktarma:** TXT, JSON, CSV/TSV ve ileride searchable PDF/ALTO benzeri dış format.

# 5. Genel sistem mimarisi

```text
KULLANICI / DOSYA
       |
       v
GİRDİ KABUL + DOSYA DOĞRULAMA
       |
       +--> Metin katmanlı PDF? -- evet --> NATIVE TEXT EXTRACTION
       |                                  (OCR değil; sayfa koordinatını koru)
       |
       +--> Taranmış görüntü/PDF --> PAGE RASTERIZATION
                                      |
                                      v
                              ORİJİNALİ DEĞİŞTİRMEZ KAYDET
                                      |
                                      v
                              GÖRÜNTÜ İŞLEME MOTORU
                                      |
                                      v
                              SAYFA DÜZENİ ANALİZİ
                         (blok / sütun / başlık / not / dipnot)
                                      |
                                      v
                               OKUMA SIRASI MOTORU
                                      |
                                      v
                               PROFİL YÖNLENDİRİCİ
                                      |
              +-----------------------+-----------------------+
              |                       |                       |
              v                       v                       v
          CORE PROFILES         EXTENDED PROFILE       ADVANCED PROFILES
              |                       |                       |
        - TR-LATIN CRNN        - AR-HIST-PRINT CRNN     - OTA-HTR CRNN
        - OTA-MATBU CRNN                                 - AR-HIST-HTR CRNN
        - AR-MODERN CRNN

          FUTURE SPECIALIST PROFILE (MVP DIŞI)
                     - AR-QURANIC CRNN

        Her profilin çıktısı ortak metin katmanına aktarılır:
                                      |
                                      v
                        UNICODE / RTL METİN OLUŞTURMA
                                      |
                                      v
                       HAM METİN + NORMALİZE METİN
                                      |
                                      v
                       KAYNAK / BELGE ZEKÂSI KATMANI
                    (metadata, indeks, sayfa-satır kanıtı)
                                      |
                                      v
                         ARAYÜZ / ARAMA / DIŞA AKTARMA
```

## 5.1. Mimari ilkeler

- Orijinal dosya ve orijinal sayfa görüntüsü hiçbir zaman üzerine yazılarak değiştirilmez.
- Her dönüşüm yeni bir türetilmiş dosya ve işlem kaydı üretir.
- İşleme adımları tekrar çalıştırılabilir ve deterministik olmalıdır.
- Profil seçimi ilk sürümde kullanıcı tarafından yapılır; otomatik profil sınıflandırma sonraki aşamadır.
- Her sayfa/satır tanıma sonucu kullandığı model sürümünü ve profil sürümünü saklar.
- Tanıma modeli ile metin normalizasyonu birbirinden ayrıdır.
- Bir hata yalnızca OCR metninde değil; kaynak, sayfa, bölge, satır, profil veya normalizasyon aşamasında da oluşabilir. Hatalar bu aşamalara göre kaydedilir.

# 6. Dil ve yazı profilleri

## 6.1. Profil alanları

Her profil en az şu alanları tanımlar:

- `profile_id`
- `language_code`
- `script_code`
- `writing_mode` (`ltr` / `rtl`)
- `document_type` (`printed` / `handwritten` / `mixed`)
- `writing_style`
- `charset_version`
- `normalization_policy`
- `image_preprocess_profile`
- `model_architecture_version`
- `checkpoint_path`
- `decoder_config`

## 6.2. Profil kararları

### A. Latin Türkçesi / Risale-i Nur

- Dil profili: `tr-latn`.
- Yön: LTR.
- İlk hedef: Basılı modern Latin harfli Risale-i Nur baskıları.
- Karakter kümesi: Türk alfabesi, rakamlar, noktalama, sık kullanılan özel işaretler.
- Özel kontroller: `I/İ/ı/i`, `Ş/ş`, `Ğ/ğ`, `Ç/ç`, `Ö/ö`, `Ü/ü`.
- Kaynakta bulunan şapkalı harfler (â, î, û) ve apostrof/uzun çizgi gibi işaretler veri yönergesinde açıkça tanımlanır.

### B. Osmanlı Türkçesi / Arap harfli matbu

- Dil profili: `ota-arab`.
- Yön: RTL.
- İlk hedef: Nesih/Naskh matbu belge ve kitap sayfaları.
- Arapça profiliyle ortak harf biçimleri vardır; ancak Osmanlı Türkçesi karakter kümesi, harf değerleri ve yazım tercihleri ayrıca tanımlanır.
- Farsça kökenli harfler ve Osmanlı yazımında kullanılan karakterler veri kaynağına göre kapsama alınır.
- Osmanlı Türkçesi verisi otomatik olarak Arapça kabul edilmez.

### C. Osmanlı Türkçesi / el yazısı HTR

- Dil profili: `ota-arab`.
- Yön: RTL.
- İlk hedef: Erişilebilir ve tutarlı bir el yazması koleksiyonundaki tek bir yazı türü.
- Proje içinde “Rik'a” ve “Ruq'ah” etiketleri uzman/kaynak metadata'sı doğrulanmadan aynı kabul edilmeyecektir. Yazı türü adlandırması veri kaynağının paleografik tanımına dayanmalıdır.
- Farklı müstensih/yazar örnekleri belge bazında ayrılmalıdır.

### D. Modern Arapça basılı OCR

- Profil: `ar_modern_print`; dil profili `ar-arab`; yön RTL.
- İlk hedef: Temiz veya orta kalitede Naskh yazı tipli modern Arapça kitap, makale ve kaynaklar.
- Harekesiz ve harekeli metinler veri içinde ayrı etiketlenir.
- Harekeler, şedde, sükûn, tenvin ve diğer birleşik işaretler kaynakta varsa korunur; genel Arapça profilinde bunları gelişigüzel silmek yasaktır.
- Arapça noktalama işaretleri ve Arapça/Latin rakam biçimleri ayrı test edilir.

### E. Tarihî Arapça matbu OCR

- Profil: `ar_historical_print`; dil profili `ar-arab`; yön RTL.
- İlk hedef: Lisansı ve transkripsiyonu doğrulanmış tarihî Arapça matbu kitap, taş baskı veya eski tipografi örneği.
- Bu profil modern Arapça basılı modelin otomatik uzantısı sayılmaz; kâğıt bozulması, mürekkep, font, satır aralığı ve baskı teknolojisi farklılıkları ayrıca değerlendirilir.
- Naskh dışındaki yazı biçimleri tek bir genel etikette toplanmaz; veri kümesi yeterliyse her yazı/baskı geleneği ayrı alt deney olarak tutulur.
- OpenITI MAKHZAN gibi kaynaklarda belgenin `printed`/`manuscript` niteliği metadata üzerinden doğrulanır; sayfa görüntüsüne bakarak tahmin edilmez.

### F. Tarihî Arapça el yazısı HTR

- İleri aşama profili.
- İlk alt profil Naskh el yazması olabilir; veri seti uygunsa Ruq'ah veya Maghrebi ayrı ayrı değerlendirilir.
- Farklı yazı gelenekleri tek bir etikete indirgenmez.
- Sayfa kenarı, satır arası notlar ve marjinal notların okuma sırası ayrıca modellenir.

# 7. Görüntü işleme motoru

Bu modülün amacı, OCR öncesi görüntüyü iyileştirmek ve işlemlerin etkisini ölçmektir. Her yöntem her dilde ve her yazı türünde aynı sonucu vermez. Özellikle Arapça ve Osmanlıca yazılarda noktalar, harekeler ve küçük ayırt edici işaretler harf kimliğini değiştirebildiğinden aşırı filtreleme yapılmamalıdır [R1].

## 7.1. Girdi ve saklama

- Kaynak görüntü RGB veya grayscale olabilir.
- Orijinal çözünürlük ve renkli görüntü saklanır.
- OCR için üretilen türev görüntü ayrı dosyaya yazılır.
- Her işlem için parametre, profil, zaman ve dosya hash'i kaydedilir.

## 7.2. Uygulanacak algoritmalar

| Bileşen | Kendi uygulamamız | Beklenen çıktı |
|---|---|---|
| Grayscale | Piksel bazlı luminance dönüşümü | Tek kanallı görüntü |
| Median filter | Pencere içi medyan hesabı | Noktasal gürültü azaltılmış görüntü |
| Gaussian blur | Çekirdek konvolüsyonu | Hafif yumuşatma |
| Histogram | Piksel yoğunluk sayımı | Histogram verisi |
| Histogram equalization | Kümülatif dağılımla eşitleme | Global kontrast iyileştirme |
| Local contrast | Küçük blok/komşuluk bazlı kontrast | Yerel kontrast iyileştirme |
| Otsu threshold | Sınıflar arası varyans maksimizasyonu | İkili görüntü |
| Adaptive threshold | Yerel komşuluk eşiği | Değişken ışıkta ikili görüntü |
| Morphology | Erosion/dilation/opening/closing | Gürültü ve kopukluk analizi |
| Deskew | Projection profile / Hough tabanlı açı tahmini | Eğikliği düzeltilmiş görüntü |
| Perspective correction | Dört köşe / homografi | Düzleştirilmiş sayfa |
| Background removal | Yerel arka plan tahmini | Mürekkep/zemin ayrımı |

## 7.3. Profil bazlı ön işleme

- `tr_latin_print`: grayscale, hafif denoise, kontrast, deskew; adaptif threshold yalnızca deney sonucuna göre.
- `ota_arabic_print`: nokta ve bağlantı ayrıntılarını koruyan hafif denoise; threshold opsiyonel.
- `ota_arabic_handwritten`: mümkün olduğunca az yıkıcı işlem; orijinal renk/mürekkep bilgisi kaybedilmemeli.
- `ar_modern_print`: hareke/dot korunumu kontrolü ile kontrast ve denoise.
- `ar_historical_print`: eski baskı, taş baskı, sararmış kâğıt ve mürekkep yoğunluğu için tarihî matbu reçete.
- `ar_historical_handwritten`: düşük kontrast, kâğıt lekesi ve mürekkep solmasını ayrı ele alan deney profili.

**Zorunlu deney:** Her test sayfası en az (1) orijinal, (2) gri tonlama/kontrast, (3) threshold varyantı ile tanınır. CER/WER sonuçları kıyaslanmadan bir ön işleme reçetesi varsayılan yapılmaz.

## 7.4. Kabul ölçütleri

- Her adımın ara çıktısı arayüzden görülebilir.
- Orijinal dosya değişmemiş olmalıdır (hash kontrolü).
- Algoritma birim testleri küçük sentetik görüntülerle doğrulanmalıdır.
- Arapça/Osmanlıca nokta ve hareke örnekleri için “işlem öncesi/sonrası” test görselleri saklanmalıdır.
- İşlem sonrası OCR başarısı düşüyorsa işlem varsayılan olarak kapatılabilmelidir.

# 8. Sayfa düzeni, metin bölgesi ve satır tespiti

## 8.1. Hedef bölgeler

- Ana metin bloğu
- Başlık ve alt başlık
- Sütun
- Paragraf
- Dipnot
- Kenar notu / marjinalia
- Satır arası not
- Sayfa numarası
- Tablo/şekil başlığı (ileri sürüm)

## 8.2. İlk algoritma seti

- Connected Component Analysis.
- Horizontal Projection Profile.
- Vertical Projection Profile.
- Contour Analysis.
- Satır eğimi ve baseline tahmini.
- Bölge birleştirme/ayırma kuralları.
- Okuma sırası grafiği.

İlk sürümde geleneksel görüntü işleme yöntemleriyle ana metin satırları bulunur. Karmaşık el yazması ve üst üste binen satırların tamamı yalnızca projeksiyon profiliyle çözülemeyebilir. Bu durumda manuel düzeltme aracı ve ileri aşamada kendi eğitilmiş bir bölge tespit modeli eklenebilir.

## 8.3. Okuma sırası

- LTR profillerde temel okuma yönü yukarıdan aşağıya, satır içinde soldan sağadır.
- RTL profillerde temel okuma yönü yukarıdan aşağıya, satır içinde sağdan soladır.
- Çok sütunlu belgelerde önce sütun sırası belirlenir; ardından sütun içindeki satırlar sıralanır.
- Kenar notları/dipnotlar ana metin akışına zorla eklenmez; ayrı bölge türü ve ilişki bağlantısıyla saklanır.
- El yazması sayfalardaki ekleme işaretleri veya marjinal notlar için basit koordinat sıralaması yeterli olmayabilir. Gerekirse `reading_order` grafı ve `anchor_line_id` kullanılır. Tarihî Arapça veri setlerinde marjinal not ve ekleme bağlantılarının ayrıca etiketlendiği örnekler vardır [R4].

## 8.4. Satır kırpma

- Satırın üst/alt diakritiklerini ve noktalarını kaybetmeyecek güvenlik payı bırakılır.
- Satır görüntüsü ölçeklenirken en-boy oranı korunur.
- Sabit yükseklik gerekiyorsa yatay genişlik orantılı hesaplanır ve sağ/sol padding eklenir.
- RTL satırının görüntüsü yatay olarak aynalanmaz. Sadece modelin sıra özellikleri, profilin okuma yönüne göre ters çevrilir.

# 9. Veri toplama, kaynak yönetimi ve etiketleme

## 9.1. Veri kaynakları: seçim ilkeleri

Her kaynak için şu bilgiler kayıt altına alınır:

- Kaynak adı ve URL/katalog kimliği
- Eser/yayın adı
- Dil ve yazı sistemi
- Yazı türü
- Belge tarihi / baskı tarihi (biliniyorsa)
- Görüntü çözünürlüğü ve formatı
- Transkripsiyonun nereden geldiği
- Lisans ve ticari olmayan/ticari kullanım koşulları
- Türetme/dağıtım kısıtlamaları
- Train/validation/test'e alınma kararı

**Lisansı belirsiz kaynaklar `license_status: review_required` olarak kalır ve eğitim hattına dahil edilmez.** Bir akademik makalenin açık lisanslı olması, makalede atıf yapılan veri dosyalarının da aynı lisansa sahip olduğu anlamına gelmez.

## 9.2. Araştırılacak veri kaynakları

### A. Arapça basılı metin: APTI

APTI, çoklu font, punto ve stil değişkenliği içeren sentetik Arapça basılı kelime görüntüleri için önemli bir araştırma kaynağıdır. 2012 tarihli rapor 113.284 kelimelik sözlükten, 10 fonttan, 10 boyuttan ve 4 stilden üretilmiş 45.313.600 tek-kelime görüntüsünden söz eder [R5].

**Kullanım kararı:** Sentetik basılı Arapça deneyleri ve modelin font/punto değişkenliğine dayanıklılığını sınamak için adaydır. Gerçek tarihî sayfa görüntülerinin yerine geçmez. Veri erişimi ve kullanım lisansı ayrıca doğrulanmalıdır.

### B. Arapça el yazısı: KHATT

KHATT, 1.000 yazarın formlarından üretilmiş, 9.327 satırlık doğrulanmış Arapça el yazısı paragraf/satır verisi bildiren bir veri tabanıdır [R6].

**Kullanım kararı:** Modern Arapça el yazısı için isteğe bağlı ek deney/benchmark. Tarihî el yazması HTR başarısının yerine geçmez; yazarlar ve metin türleri farklıdır. Erişim ve lisans koşulları ayrıca kontrol edilir.

### C. Arapça ve Osmanlıca tarihî kaynak: OpenITI MAKHZAN

OpenITI MAKHZAN makalesi, 208 belge ve yaklaşık 1.497 sayfa görüntüsünden oluşan; Arapça, Farsça, Osmanlı Türkçesi, Urduca ve diğer dilleri kapsayan geniş bir Arap-harfli kaynak derlemesini tanımlar. Sayfalar satır düzeyinde segmentasyon ve transkripsiyonla birlikte ALTO XML olarak sunulur. Makale, Arapça 822 ve Osmanlı Türkçesi 241 sayfa dahil dil/yazı türü dağılımını rapor eder [R2].

Veri deposunun lisansı makaleden ayrı olarak CC BY-NC-SA şeklinde belirtilmiştir [R3]. Bu nedenle ticari kullanım, türev veri paylaşımı ve eğitim çıktılarının dağıtımı için lisans şartları ayrıca incelenmelidir.

**Kullanım kararı:** Arapça/Osmanlıca tarihî HTR ve sayfa düzeni araştırması için öncelikli kaynak adaylarından biridir. Ancak alt kümelerin segmentasyon kapsamı aynı değildir; her sayfa için metadata ve kullanılabilirlik kontrol edilir [R2].

### D. Tarihî Arapça el yazması: AraMS-28k

AraMS-28k, 14 kitap, 3.043 sayfa ve 28.600 satır açıklaması içerdiğini; Naskh, Ruq'ah ve Maghrebi el yazısı geleneklerini kapsadığını bildirir. Repo açıklamasında tam sayfa geometrisi, ana metin/kenar notu etiketleri ve bazı kenar notları için ekleme bağlantısı bulunduğu ve lisansın CC BY-NC-SA 4.0 olduğu belirtilir [R4].

**Kullanım kararı:** Arapça tarihî el yazması HTR ve layout/okuma sırası deneyi için güçlü adaydır. Repo ve veri sürümü değişebileceği için indirme tarihindeki lisans, datasheet ve split dosyaları tekrar doğrulanır.

**Önemli paleografik not:** AraMS-28k'daki `Ruq'ah` etiketi otomatik olarak Osmanlıca `Rik'a` ile aynı veri sınıfı sayılmayacaktır. Yazı türleri kaynak ve uzman açıklamasına göre tutulur.

### E. Risale-i Nur ve Osmanlıca proje korpusu

- Latin Türkçesi için kullanım izni bulunan Risale-i Nur sayfaları seçilir.
- Osmanlıca matbu için Nesih/Naskh baskılı kitap ve belge örnekleri seçilir.
- Osmanlıca el yazısı için gerçekten Osmanlı Türkçesi olarak tanımlanmış ve transkripsiyonuna erişilebilen bir koleksiyon tercih edilir.
- Kaynaklar mümkünse eser/belge bazında ayrılır. Aynı eserin neredeyse aynı baskı sayfaları train ve test'e bölünerek veri sızıntısı oluşturulmaz.

## 9.3. İlk veri miktarı: hedef, garanti değil

| Profil | İlk prototip hedefi | Geliştirme hedefi | Not |
|---|---:|---:|---|
| Latin Türkçesi basılı | 300 satır | 2.000+ satır | Tek/az sayıda baskı ile başla |
| Osmanlıca matbu | 300 satır | 2.000+ satır | Naskh/Nesih ile sınırla |
| Osmanlıca el yazısı | 200 satır | 1.000+ satır | Tek koleksiyon/yazı türü |
| Modern Arapça basılı | 500 satır | 3.000+ satır | Sentetik + gerçek tarama karışımı |
| Tarihî Arapça matbu | 300 satır | 2.000+ satır | Gerçek tarihî sayfa/taş baskı; MAKHZAN alt kümeleri kontrol edilerek |
| Arapça tarihî HTR | 300 satır | 1.500+ satır | MAKHZAN/AraMS alt kümeleri incelenerek |

Bu sayılar yalnızca proje planlama hedefidir. Sıfırdan eğitimde yeterlilik veri çeşitliliği, görüntü kalitesi, yazı türü ve karakter kapsamına bağlıdır. İlk prototip az veriyle çalıştırılır; başarı düşükse veri toplama genişletilir.

## 9.4. Veri etiketleme aracı

Ekip kendi etiketleme arayüzünü geliştirecektir. Arayüz şunları destekler:

- Sayfa görüntüsünü açma ve yakınlaştırma.
- Metin bölgesi ve satır için dikdörtgen/poligon çizme.
- Bölge türü ve okuma sırası atama.
- Dil, script ve writing_style seçimi.
- Ham transkripsiyon ve normalize metin alanları.
- Harekeli/harekesiz durumu.
- Okunamayan/şüpheli bölge işaretleme.
- İkinci gözden geçirenin onayı.
- JSONL/CSV/ALTO benzeri dışa aktarma.

## 9.5. Transkripsiyon yönergesi

Her profil için ayrı transkripsiyon politikası sürümlenir.

- **Ham transkripsiyon:** Kaynaktaki harf/işaret ve yazım varyantını mümkün olduğunca korur.
- **Normalize transkripsiyon:** Yalnızca önceden yazılı ve sürümlenmiş dönüşüm kurallarıyla üretilir.
- **Belirsiz karakter:** Tahmin edilerek kesin metne dönüştürülmez. Belirsiz aralık metadata ile işaretlenir.
- **Eksik/kayıp metin:** Görüntüde yoksa editör tarafından bağlamdan tamamlanmaz; eklenen metin ayrı editoryal not olur.
- **Hareke:** Kaynakta mevcutsa profil politikasına göre korunur. Arapça genel metinde otomatik silinmez. Kur'anî metin için ayrı politika gerekir.
- **Osmanlıca:** Osmanlıca Arap harfli transkripsiyon ile Latin harfli çevriyazı iki ayrı hedef alanıdır; biri diğerinin yerine geçirilmez.
- **Arapça harf varyantları:** Alif/hamza, ya/alif maksura, ta marbuta/ha gibi ayrımların hangi koşulda korunacağı açıkça tanımlanır.

MAKHZAN veri makalesi, tarihî transkripsiyonlarda normalleştirme kararlarının harf biçimi, hareke, nokta ve yazı türüne göre değişebildiğini ve bu tercihlerin açıkça belgelenmesi gerektiğini gösterir [R2].

## 9.6. Veri bölme

- Train/validation/test bölmesi sayfa/satır rastgeleliğiyle değil, mümkün olduğunca **eser, belge, cilt veya müstensih** bazında yapılır.
- Aynı fiziksel sayfa veya aynı sayfanın augment edilmiş kopyası farklı kümelere düşemez.
- Dış veri setlerinin orijinal split yapısı korunur; split'i yeniden oluşturmak gerekiyorsa gerekçe kaydedilir.
- Test verisi model seçimi ve eğitim sırasında kullanılmaz.
- Veri seti sürümü ve checksum kaydedilir.

# 10. Derin öğrenme motoru: sıfırdan CRNN + BiLSTM + CTC

## 10.1. Model politikası

- Önceden eğitilmiş OCR/HTR model ağırlıkları kullanılmaz.
- Mimari ve eğitim kodu ekip tarafından yazılır.
- İlk referans mimari CRNN'dir: CNN özellik çıkarıcı + BiLSTM sıra modelleyici + lineer sınıflandırıcı + CTC kaybı.
- PyTorch yalnızca tensor/otomatik türev/eğitim altyapısı olarak kullanılabilir; model ağırlıkları rastgele başlatılır.
- İleride Transformer tabanlı mimari araştırılabilir; ilk sürümün kabul ölçütü CRNN taban çizgisidir.

CRNN, görüntü özellik çıkarımı, sıralı modelleme ve transkripsiyonu tek bir uçtan uca çerçevede birleştiren yaygın bir görüntü dizisi tanıma yaklaşımıdır [R7]. CTC, önceden karakter sınırları işaretlenmeden girdi dizisini hedef etiket dizisiyle eşleştirmeye yarar [R8]. Osmanlıca matbu Naskh için CNN/LSTM/CTC bileşenli CRNN kullanılmış akademik çalışma da vardır [R9].

## 10.2. Mimari

```text
SATIR GÖRÜNTÜSÜ (H x W x C)
          |
          v
CUSTOM CNN FEATURE EXTRACTOR
(conv / normalization / activation / pooling)
          |
          v
2D FEATURE MAP
          |
          v
WIDTH AXIS -> SEQUENCE OF FEATURE VECTORS
          |
          v
PROFILE DIRECTION HANDLER
(LTR: left-to-right; RTL: right-to-left feature order)
          |
          v
BIDIRECTIONAL LSTM
          |
          v
LINEAR CLASSIFIER + SOFTMAX
          |
          v
CTC LOSS / DECODER
          |
          v
UNICODE LOGICAL TEXT SEQUENCE
```

## 10.3. RTL uygulama kuralı

Arapça ve Osmanlıca RTL metinlerde görüntüyü yatay olarak ters çevirmek yasaktır; bu harf biçimlerini aynalar. CNN özellik haritası çıkarıldıktan sonra genişlik eksenindeki zaman sırası profil yönüne göre sağdan sola çevrilir. CTC hedef metni Unicode mantıksal sırasıyla tutulur. Son kullanıcı arayüzünde metnin görsel yönü Unicode Bidirectional Algorithm ve RTL destekli render katmanı ile gösterilir. **Metin dizisi manuel olarak ters çevrilmez.**

Bu davranış aşağıdaki karışık metin testleriyle doğrulanır: Arapça cümle içinde Latin kısaltma, tarih, sayı, parantez, URL, noktalama ve satır sonu.

## 10.4. Karakter/token sözlükleri

Her profil kendi karakter sözlüğüne sahiptir.

- Latin Türkçesi: Türkçe harfler, rakamlar, noktalama ve proje korpusunda bulunan gerekli semboller.
- Osmanlıca: Kaynakta kullanılan Arap harfli Osmanlı karakterleri, noktalama ve gerekli işaretler.
- Arapça: Temel Arap harfleri, hemze/alif varyantları, ta marbuta, alif maksura, noktalama, rakamlar ve gerekiyorsa diakritikler.
- Harekeli Arapça: Diakritikler açıkça hedefleniyorsa token setine eklenir ve sıralama politikası test edilir.
- Unicode presentation form karakterleri yerine mümkün olduğunca temel Unicode harf dizisi saklanır; görsel harf birleşimini yazı motoru yapar.
- Her sözlük `charset_version` ile sürümlenir.

Başlangıçta CTC hedefleri Unicode code point sıralı tokenlardan oluşturulur. Birleştirici işaretleri (combining marks) olan profillerde grapheme cluster ve code point yaklaşımı deneyle karşılaştırılır. Son karar CER/WER, tokenization kararlılığı ve veri standardına göre verilir.

## 10.5. Model profili başına ayrı ağırlık

İlk sürümde aşağıdaki gibi ayrı checkpoint kullanılacaktır:

- `latin_tr_crnn_v1.pt`
- `ottoman_print_crnn_v1.pt`
- `ottoman_handwritten_crnn_v1.pt`
- `arabic_print_crnn_v1.pt`
- `arabic_historical_print_crnn_v1.pt`
- `arabic_historical_htr_crnn_v1.pt`
- `arabic_quranic_crnn_v1.pt` (gelecek sürüm; uzman veri ve ayrı doğrulama gerekir)

Aynı mimari kodu paylaşılabilir; ancak ağırlıkların ve karakter sözlüklerinin otomatik olarak paylaşılması beklenmez. Birden fazla profil üzerinde ortak görsel encoder eğitimi, yalnızca ayrı model baseline sonuçları alındıktan sonra araştırma deneyi olarak ele alınır.

## 10.6. Eğitim döngüsü

- Rastgele ağırlık başlangıcı ve kayıtlı random seed.
- DataLoader ve değişken satır genişlikleri için padding/bucketing.
- CTC blank token tanımı.
- Forward pass, CTC loss, backward pass, optimizer step.
- Validation loss ve CER takibi.
- Checkpoint, epoch, optimizer ve config kaydı.
- Early stopping ve model seçimi yalnızca validation set üzerinden.
- En iyi modelin test kümesinde bir kez nihai değerlendirmesi.
- Eğitim logları CSV/JSONL olarak tutulur.

İlk aşamada greedy CTC decoding yazılır. Daha sonra prefix beam search geliştirilebilir. Sözlük veya n-gram dil modeli kullanılırsa dil modeli etkisi OCR model performansından ayrı raporlanır.

# 11. Arapça belge okuma ve kaynak/belge zekâsı katmanı

Bu bölüm, kullanıcının “Arapça doküman ve kaynakları anlayabilme” ihtiyacını OCR'ın ötesinde ele alır. Dört yetenek seviyesi vardır:

## 11.1. Seviye 1 - Metni okuyabilme

- Arapça basılı kaynakları OCR ile metne çevirme.
- Arapça tarihî el yazmalarını, veri ve zaman elverdiğinde HTR ile tanıma.
- Dil/yazı profili, hareke bilgisi ve RTL sırasını koruma.
- PDF'de metin katmanı varsa OCR yerine native text extraction yolunu kullanma.

## 11.2. Seviye 2 - Belge yapısını anlayabilme

- Kitap/risale/makale/mektup/gazete/rapor/arsiv belgesi gibi belge türü alanı.
- Başlık, bölüm, paragraf, dipnot, kaynakça, tablo ve sayfa numarası bölgeleri.
- Yazar/müellif, eser adı, tarih, yayın yeri, cilt, sayfa, arşiv/katalog numarası metadata'sı.
- Arapça kaynaklarda bölüm ve başlık hiyerarşisi.
- Kaynak sayfası ve OCR satırıyla geri izlenebilirlik.

İlk sürümde belge türü ve metadata kullanıcı tarafından doğrulanabilir; otomatik çıkarım düşük güvenli ise “öneri” olarak gösterilir, kesin metadata diye kaydedilmez.

## 11.3. Arapça kaynak içeriğini düzenleme ve inceleme

Arapça kaynak desteği yalnızca harfleri tanımakla sınırlı kalmayacaktır. OCR ile elde edilen metin, kaynak yapısını koruyan ve araştırma yapmayı kolaylaştıran ayrı bir içerik katmanına aktarılacaktır. İlk sürümde aşağıdaki yetenekler hedeflenir:

- Arapça başlık, bölüm, paragraf, dipnot, kaynakça ve alıntı bloklarını ayrı belge bölgeleri olarak saklama.
- Eser adı, müellif/yazar, basım/istinsah tarihi, yayınevi veya koleksiyon, cilt, sayfa ve katalog kimliği gibi metadata alanlarını tutma.
- Kullanıcının onayladığı kaynak kayıtlarını OCR metniyle ilişkilendirme; kaynakça veya dipnot içindeki eser adlarını/atıfları aday olarak çıkarma.
- Arapça metin üzerinde tam ifade, kelime, kök/lemma (ileri aşama) ve normalize edilmiş arama sunma. Kök/lemma çıkarımı ilk sürümün zorunlu OCR başarısı olarak sunulmaz; doğrulanmış dil işleme bileşeni gerektiğinde ayrı modül olarak eklenir.
- Arapça metnin ham yazımını, harekeli biçimini ve arama için sadeleştirilmiş biçimini birbirinden ayrı saklama.
- Arapça kaynak pasajını Türkçe açıklama veya çeviriyle sunmak istenirse bunu OCR'dan ayrı bir görev olarak çalıştırma ve özgün Arapça pasajı görünür tutma.

Bu katman kaynak metnin dilsel/semantik analizini kolaylaştırır; otomatik sonuçlar akademik tahkik, müellif tespiti veya dinî hüküm yerine geçmez. Belirsiz metadata alanları kullanıcı onayı olmadan kesinleştirilmez.

## 11.4. Seviye 4 - Kaynağa dayalı arama ve soru-cevap (ileri modül)

- OCR metinleri sayfa/satır kimliği ile indekslenir.
- Anahtar kelime ve tam ifade araması yapılır.
- İleride anlamsal arama için embedding üretilebilir; embedding modeli OCR tanıma modelinden ayrıdır.
- Soru-cevap/summarization özelliği eklenecekse her iddia en az bir kaynak, sayfa ve mümkünse satırla ilişkilendirilir.
- Kaynakta bulunmayan bilgi “kaynakta bulunamadı” diye raporlanır.
- Çeviri ayrı bir görevdir; Arapça metnin OCR sonucuyla çeviri sonucu karıştırılmaz.
- LLM düzeltmesi ham OCR metnini değiştiremez. Önerilen düzeltme ayrı alanda, kullanıcı onayıyla saklanır.

Bu katman için ilk sürümde LLM zorunlu değildir. Önce doğru OCR ve kaynak bağlantısı tamamlanmalıdır. Böylece yanlış OCR çıktısının üzerine anlamsal yorum inşa edilmesi önlenir.

# 12. Metin oluşturma, normalizasyon ve sağdan sola görüntüleme

## 12.1. Ayrı metin alanları

Her satır için en az:

- `text_raw`: Modelin/etiketleyicinin ham transkripsiyonu.
- `text_normalized`: Açık ve sürümlenmiş kurallarla normalize edilmiş metin.
- `text_search`: Arama indeksine yönelik daha sade biçim (ham ve normalize metinden türetilir).
- `normalization_profile`: Uygulanan kural setinin sürümü.

## 12.2. Normalizasyon kuralları

- Unicode NFC uygulanabilir; ancak dilsel olarak farklı karakterleri körlemesine eşitlemek yasaktır.
- Alif/hamza, ya/alif maksura, ta marbuta/ha, Osmanlıca/farsça karakter ayrımları ham alanda korunur.
- Diakritik silme yalnızca ayrı bir `search` varyantında ve açık kullanıcı tercihiyle uygulanabilir.
- Tatwil/kashida, noktalama, boşluk ve rakam normalizasyonu ayrı kurallara bağlanır.
- Orijinal görüntü ile ham metin her zaman korunur.

## 12.3. RTL görüntüleme

- Metin veritabanında Unicode mantıksal sırasıyla saklanır.
- Görüntüleme katmanı `dir="rtl"` ve uygun bidi davranışı uygular.
- Arapça ve Latin karışık satırlar ayrıca test edilir.
- Kopyala/yapıştır çıktısında karakter sırası bozulmamalıdır.
- PDF çıktısı RTL ve font gömme testlerinden geçmelidir.

# 13. Değerlendirme ve deney tasarımı

## 13.1. Temel metrikler

**CER (Character Error Rate):**

`CER = (S + D + I) / N`

S: Değiştirilen karakter sayısı; D: silinen karakter sayısı; I: eklenen karakter sayısı; N: referans metindeki karakter sayısı.

**WER (Word Error Rate):** Kelime dizisindeki değiştirme/silme/ekleme sayısının referans kelime sayısına oranıdır.

## 13.2. Ek ölçütler

- Satır tespiti precision/recall/F1.
- Metin bölgesi tespit başarısı (IoU/F1).
- Okuma sırası doğruluğu.
- Belge metadata alanlarında precision/recall.
- Profil sınıflandırma doğruluğu (otomatik sınıflandırma eklendiğinde).
- İşlem süresi, bellek kullanımı ve sayfa başına gecikme.

## 13.3. Arapça ve Osmanlıca için iki değerlendirme görünümü

1. **Strict/raw CER-WER:** Ham transkripsiyon, harf/diakritik/işaret ayrımlarını koruyarak karşılaştırılır.
2. **Normalized CER-WER:** Önceden belgelenmiş normalizasyon kuralları uygulanarak karşılaştırılır.

Rapor, normalizasyonun hangi karakterleri eşitlediğini açıkça belirtir. Normalized sonuç tek başına verilmez.

## 13.4. Deney planı

| Deney | Karşılaştırma | Soru |
|---|---|---|
| E1 | Orijinal vs grayscale/contrast | İyileştirme tanımayı artırıyor mu? |
| E2 | Median vs Gaussian vs no-denoise | Noktalar/diakritikler korunuyor mu? |
| E3 | Otsu vs adaptive vs grayscale | İkili görüntü faydalı mı? |
| E4 | Deskew kapalı/açık | Eğiklik hatayı ne kadar etkiliyor? |
| E5 | Latin CRNN baseline | Türkçe basılı metinde performans nedir? |
| E6 | Modern Arapça basılı CRNN | Modern Arapça basılı kaynakta performans nedir? |
| E7 | Tarihî Arapça matbu CRNN | Eski baskı/taş baskıda performans nasıl değişiyor? |
| E8 | Osmanlıca matbu CRNN | Osmanlı imla ve glyph farklılıkları ne kadar zorlayıcı? |
| E9 | Osmanlıca HTR | Seçilen el yazısı türünde genelleme nedir? |
| E10 | Arapça tarihî HTR | Görülmemiş kitap/yazıcıda performans nasıl değişiyor? |
| E11 | Raw vs normalized | Normalizasyon CER/WER'i nasıl değiştiriyor? |
| E12 | OCR-only vs OCR + language correction | Dil modeli düzeltmesi ne kadar iyileştiriyor, ne kadar yanlış müdahale ediyor? |

## 13.5. Deney raporu zorunlu alanları

- Veri sürümü, lisans ve split.
- Model mimarisi ve checkpoint hash'i.
- Eğitim konfigürasyonu, epoch, batch, learning rate, seed.
- Ön işleme reçetesi.
- CER/WER raw ve normalized.
- Örnek doğru/yanlış satırlar.
- Hata türleri: nokta, hareke, harf varyantı, bağlantı, satır sırası, yıpranma, font, el yazısı.
- Bilinen sınırlamalar.

# 14. Teknik teknoloji yığını ve bağımlılık politikası

| Katman | Tercih | Kullanım sınırı |
|---|---|---|
| Dil | Python | Ana uygulama ve model geliştirme |
| Sayısal işlemler | NumPy | Kendi görüntü algoritmaları |
| Derin öğrenme | PyTorch | Kendi modelini ve eğitim döngüsünü kurmak |
| Görüntü okuma | Pillow | Dosya okuma/yazma ve görüntü formatı |
| Görüntü yardımcıları | OpenCV | İlk sürümde IO/görselleştirme veya kıyaslama; ana algoritma kodu ekipte |
| Grafik | Matplotlib | Ara sonuç ve histogram görselleştirme |
| PDF | PyMuPDF veya benzeri raster/text extraction | PDF sayfası rasterleştirme ve native text extraction |
| API | Flask (veya FastAPI kararı) | Uygulama ile motor arasında servis |
| Arayüz | HTML/CSS/JavaScript | Kendi web arayüzü |
| Test | pytest | Birim ve entegrasyon testleri |
| Deney takibi | CSV/JSONL; gerekirse TensorBoard | Eğitim/deney kayıtları |

## 14.1. Yasaklı hazır OCR/HTR motorları

Aşağıdakiler ana metin tanıma motoru olarak kullanılamaz: Tesseract, EasyOCR, PaddleOCR, TrOCR hazır checkpoint, Google Vision OCR, Azure OCR, AWS Textract, Kraken hazır model, Transkribus modeli ve başka hazır OCR servisleri.

Araştırma karşılaştırması için dış araçlardan sonuç alınması öğretmen onayıyla mümkün olabilir; bu sonuçlar kendi modelimizmiş gibi sunulamaz ve ana uygulamanın tanıma hattında kullanılmaz.

## 14.2. Kabul edilebilir hazır altyapı

Pillow, NumPy, PyTorch, PDF rasterleştirme, Flask/FastAPI, pytest ve Matplotlib gibi genel amaçlı araçlar kullanılabilir. Bunlar OCR sonucunu hazır biçimde üretmemelidir. CTC loss ilk sürümde PyTorch implementasyonuyla kullanılabilir; algoritmanın kendisini yazma gereksinimi doğarsa özel bir task olarak ayrılır.

# 15. API ve veri sözleşmeleri

AI kodlama ajanlarının modülleri birbirine uyumlu geliştirmesi için aşağıdaki kavramsal sözleşmeler korunmalıdır.

## 15.1. Pipeline giriş nesnesi

```json
{
  "document_id": "doc_0001",
  "input_path": "data/raw/arabic_print/book_001.pdf",
  "source_mode": "scanned_image",
  "profile_id": "ar_modern_print",
  "pages": [1, 2, 3],
  "keep_original": true
}
```

## 15.2. Satır tanıma sonucu

```json
{
  "document_id": "doc_0001",
  "page_id": "page_0001",
  "line_id": "line_0007",
  "profile_id": "ar_modern_print",
  "bbox": [120, 340, 1760, 410],
  "reading_order": 7,
  "text_raw": "",
  "text_normalized": "",
  "confidence": null,
  "model_version": "crnn_ar_print_v1",
  "normalization_profile": "ar_standard_v1",
  "review_status": "unreviewed"
}
```

## 15.3. API uç noktaları (önerilen)

- `POST /api/v1/documents` - dosya kaydı ve iş oluşturma.
- `GET /api/v1/jobs/{job_id}` - işlem durumu.
- `GET /api/v1/documents/{document_id}` - belge metadata'sı.
- `GET /api/v1/documents/{document_id}/pages` - sayfalar ve bölgeler.
- `GET /api/v1/pages/{page_id}/previews` - ara görüntüler.
- `GET /api/v1/pages/{page_id}/lines` - satır tanıma sonuçları.
- `PATCH /api/v1/lines/{line_id}` - kullanıcı transkripsiyon düzeltmesi.
- `GET /api/v1/documents/{document_id}/export?format=txt|json|csv` - dışa aktarma.
- `GET /api/v1/search?q=...&profile=...` - kaynaklı arama.

API sözleşmesi `docs/api_contract.md` dosyasına uygulama aşamasında taşınmalı ve OpenAPI şeması üretilecekse bu sözleşmeyle eşleşmelidir.

# 16. Önerilen depo/klasör yapısı

```text
MIRAS-OCR/
├── README.md
├── AGENTS.md
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── profiles/
│   │   ├── tr_latin_print.yaml
│   │   ├── ota_arabic_print.yaml
│   │   ├── ota_arabic_handwritten.yaml
│   │   ├── ar_modern_print.yaml
│   │   ├── ar_historical_print.yaml
│   │   ├── ar_historical_handwritten.yaml
│   │   └── ar_quranic.yaml
│   ├── training/
│   └── preprocessing/
├── data/
│   ├── raw/
│   │   ├── latin_risale/
│   │   ├── ottoman_print/
│   │   ├── ottoman_handwritten/
│   │   ├── arabic_print/
│   │   ├── arabic_historical_print/
│   │   ├── arabic_historical_handwritten/
│   │   └── arabic_quranic/             # gelecek uzman profili
│   ├── processed/
│   ├── page_regions/
│   ├── lines/
│   ├── annotations/
│   ├── splits/
│   └── manifests/
├── models/
│   ├── backbones/
│   ├── sequence/
│   ├── recognizers/
│   ├── decoders/
│   └── checkpoints/          # büyük dosyalar Git'e eklenmez
├── src/
│   ├── ingestion/
│   ├── image_processing/
│   ├── layout_analysis/
│   ├── reading_order/
│   ├── annotation/
│   ├── datasets/
│   ├── model/
│   ├── training/
│   ├── recognition/
│   ├── unicode_text/
│   ├── postprocessing/
│   ├── document_intelligence/
│   ├── search/
│   ├── evaluation/
│   └── api/
├── interface/
│   ├── templates/
│   └── static/
├── docs/
│   ├── architecture.md
│   ├── data_policy.md
│   ├── transcription_guidelines.md
│   ├── api_contract.md
│   └── experiments/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── rtl_unicode/
│   ├── data_quality/
│   └── fixtures/
├── outputs/
└── scripts/
```

# 17. Geliştirme yol haritası ve ilerleme kapıları

Aşağıdaki sıra teknik bağımlılıklara göre oluşturulmuştur. Takvim, ekip kapasitesi ve ders teslim tarihine göre haftalara bölünebilir. Her aşama sonunda kabul ölçütleri sağlanmadan sonraki ana aşamaya geçilmez.

## Faz 0 - Proje kuralları ve veri yönetişimi

**Görevler:** Proje kapsamını dondur; profilleri tanımla; lisans envanteri oluştur; örnek veri ve belge türlerini seç; etiketleme politikasını yaz.

**Çıktılar:** Bu şartname, profil YAML dosyaları, kaynak envanteri, transkripsiyon yönergesi.

**Kabul:** Her veri kaynağının lisans/kullanım durumu kayıtlı; bilinmeyen lisanslı kaynak eğitim hattına girmiyor; her profilin dili/script'i/yönü belli.

## Faz 1 - Girdi ve PDF işleme

**Görevler:** Dosya doğrulama, resim okuma, PDF sayfa rasterleştirme, native PDF text detection, hash ve metadata kaydı.

**Çıktılar:** Tek sayfa/çok sayfa ingestion modülü.

**Kabul:** PNG/JPG/TIFF ve PDF testleri geçer; native text PDF ile scanned PDF ayrımı doğru raporlanır; orijinal dosya hash'i korunur.

## Faz 2 - Temel görüntü işleme

**Görevler:** Grayscale, median, Gaussian, histogram, equalization, Otsu, adaptive threshold, morphology, deskew prototipleri.

**Çıktılar:** Görüntü işleme paketleri ve karşılaştırma ekranı.

**Kabul:** Her algoritmanın unit testi ve görsel örnekleri bulunur; hiçbir işlem orijinali değiştirmez; farklı profil parametreleri konfigürasyondan gelir.

## Faz 3 - Sayfa düzeni ve satır tespiti

**Görevler:** Bileşen analizi, projeksiyon, contour, sütun tespiti, satır tespiti, satır kırpma, reading-order graph.

**Çıktılar:** Sayfa görüntüsünden koordinatlı satır görüntülerine geçiş.

**Kabul:** Elle işaretlenmiş küçük bir gold set üzerinde satır/bölge değerlendirmesi çıkar; RTL sütun/satır sırası test edilir; koordinatlar orijinal sayfaya eşlenir.

## Faz 4 - Etiketleme aracı ve ground truth

**Görevler:** Sayfa görüntüleyici, bbox/polygon çizimi, satır transkripsiyonu, ham/normalize alan, çift kontrol, export.

**Çıktılar:** Kendi annotation tool ve sürümlenmiş veri kümesi.

**Kabul:** Araç en az iki kullanıcı rolü veya ikinci onay akışı sunar; JSONL kaydı şemaya uyar; belirsiz alanları işaretlemek mümkündür.

## Faz 5 - CRNN modelinin sıfırdan uygulanması

**Görevler:** CNN, BiLSTM, projection, CTC head, loss, greedy decoder, batch collator, training loop, checkpoint.

**Çıktılar:** Sentetik/az sayıda satırda eğitilebilen genel model kodu.

**Kabul:** Rastgele ağırlıkla model kurulup forward/backward pass çalışır; CTC toy testleri geçer; bir küçük veri alt kümesinde loss azalması gözlenir; hazır OCR checkpoint yoktur.

## Faz 6 - Latin Türkçe OCR

**Görevler:** Türkçe charset, veri seti, profil bazlı preprocessing, train/validation/test, CER/WER.

**Çıktılar:** İlk uçtan uca çalışan profil.

**Kabul:** En az bir sayfa satırlara ayrılır; kendi CRNN modelinden metin çıkar; satır koordinatı ve kaynak sayfası korunur; deney raporu vardır.

## Faz 7 - Modern Arapça basılı OCR

**Görevler:** Arapça charset/diacritics policy, RTL feature order, Unicode testleri, sentetik ve gerçek modern Naskh sayfa deneyleri.

**Çıktılar:** `ar_modern_print` profili.

**Kabul:** Model Arapça satır görüntüsü üzerinde çalışır; logical Unicode output testleri geçer; harekeli/harekesiz örneklerin davranışı raporlanır; karışık RTL/LTR metin kopyalama testi geçer.

## Faz 8 - Tarihî Arapça matbu OCR

**Görevler:** Lisansı/transkripsiyonu doğrulanmış tarihî Arapça basılı sayfalar, eski font/taş baskı farklılıkları, tarihî belge ön işleme profili ve ayrı eğitim/test.

**Çıktılar:** `ar_historical_print` profili veya yeterli veri yoksa belgelenmiş prototip/araştırma raporu.

**Kabul:** Modern Arapça modelinden ayrı profil ve değerlendirme vardır; kullanılan baskı geleneği tanımlıdır; sayfa/belge bazlı test raporlanır.

## Faz 9 - Osmanlıca matbu OCR

**Görevler:** Osmanlıca charset, transkripsiyon politikası, Naskh/Nesih baskı verisi, eğitim ve test.

**Çıktılar:** Osmanlıca matbu OCR profili.

**Kabul:** Arapça profiliyle aynı kabul edilmeden Osmanlıca verisinde ayrı CER/WER raporu üretilir; veri kaynağı ve okuma yönü kayıtlıdır.

## Faz 10 - Osmanlıca el yazısı HTR

**Görevler:** Seçilen yazı türü ve koleksiyonun uzman doğrulaması; HTR satır etiketleri; yazıcı/belge bazlı split; CRNN eğitimi.

**Çıktılar:** Sınırlı koleksiyonda çalışan Osmanlıca HTR prototipi.

**Kabul:** Yazı türü yanlış/genel etiketlenmemiş; train/test yazıcı veya eser sızıntısı kontrol edilmiş; test sonuçları ayrı raporlanmış.

## Faz 11 - Tarihî Arapça HTR

**Görevler:** MAKHZAN/AraMS veri ve lisans incelemesi; Naskh tarihî el yazısı profil; marjinalia/reading order; harf/diakritik normalizasyon.

**Çıktılar:** Arapça tarihî el yazması HTR ileri prototipi.

**Kabul:** Kullanılan alt veri, split ve lisans kayıtlı; farklı yazı türlerinin performansı ayrı raporlanmış; modelin görmediği eser üzerinde test yapılmış.

## Faz 12 - Metin, Unicode ve kaynak zekâsı

**Görevler:** Ham/normalize/search text; RTL render; belge metadata; kaynak-sayfa-satır bağı; arama indeksi; isteğe bağlı kaynaklı QA.

**Çıktılar:** Belge metin ve kaynak erişim katmanı.

**Kabul:** Arama sonucu kaynağa, sayfaya ve satıra geri gider; normalized text ham metni ezmez; QA modülü etkinse cevap kanıtı gösterir.

## Faz 13 - Web arayüzü ve dışa aktarma

**Görevler:** Upload, job status, image compare, line editor, OCR result, search, export.

**Çıktılar:** Kullanılabilir web uygulaması.

**Kabul:** Uçtan uca bir belge yüklenir, işlenir, metin elde edilir, kullanıcı düzeltir ve dışa aktarır.

## Faz 14 - Son test, rapor ve sunum

**Görevler:** Regresyon, performans, veri lisans kontrolü, hata analizi, rapor, demo senaryosu.

**Çıktılar:** Final yazılım, deney raporu, demo, teknik sunum.

**Kabul:** Bilinen sınırlamalar açıkça yazılmış; CER/WER ve görüntü işleme deneyleri tekrar üretilebilir; hazır OCR ağırlığı kullanılmadığı doğrulanmış.

# 18. Önceliklendirme: ders projesi için teslim edilebilir MVP

Projenin tüm profilleri aynı dönemde yüksek doğrulukta tamamlamak zor olabilir. Bu nedenle iki teslim seviyesi tanımlanır.

## MVP - Zorunlu çalışan dikey dilim

1. Dosya/PDF girişi.
2. Kendi görüntü ön işleme algoritmalarımız.
3. Kendi satır tespit algoritmamız.
4. Sıfırdan CRNN + BiLSTM + CTC eğitim hattı.
5. Latin Türkçesi basılı OCR.
6. Modern Arapça basılı OCR prototipi.
7. Osmanlıca matbu için veri hazırlığı ve mümkünse çalışan prototip.
8. RTL/Unicode ve CER/WER testleri.
9. Basit arayüz ve TXT/JSON dışa aktarma.

## Genişletilmiş araştırma hedefi

- Tarihî Arapça matbu OCR profilinin geniş veriyle güçlendirilmesi.
- Osmanlıca el yazısı HTR.
- Tarihî Arapça el yazısı HTR.
- Kenar notu/ara satır okuma sırası.
- Belge metadata otomatik çıkarımı.
- Kaynağa bağlı arama ve soru-cevap.
- Arapça kaynaklar için ayrı transliterasyon/çeviri modülü.
- Mushaf/Kur'an sayfaları için `ar_quranic` uzman profili ve işaret koruma testleri.

MVP'nin tamamlanması projenin çalışır bir akademik çıktı üretmesini sağlar; genişletilmiş hedefler veri, süre ve GPU durumuna göre eklenir. Bu ayrım, Osmanlıca ve Arapça desteğinin mimariden çıkarıldığı anlamına gelmez; sadece teslim sırasını yönetir.

# 19. Test stratejisi ve kalite güvencesi

## 19.1. Unit test

- Gri tonlama, histogram, threshold, median filter ve morphology için küçük bilinen matris testleri.
- Deskew açı tahmini için sentetik eğik çizgiler.
- Connected components için bilinen şekil sayısı.
- CTC decoder için tekrarlı karakter ve blank testleri.
- Unicode normalizasyon testleri.
- RTL logical-order ve mixed-direction testleri.

## 19.2. Integration test

- Tek sayfa PDF -> raster -> preprocess -> line crop.
- Satır görüntüsü -> model -> metin sonucu.
- Çok sayfa PDF -> sıralı sayfa sonuçları.
- Kullanıcı düzeltmesi -> export -> tekrar içe alma.

## 19.3. Golden sample set

Her profil için küçük ama elle iki kez kontrol edilmiş test örnekleri saklanır. Bu örnekler kod değişikliklerinden sonra regresyon testinde kullanılır. Test seti eğitim veya hyperparameter seçimi için kullanılmaz.

## 19.4. Hata sınıfları

- Nokta/diakritik kaybı.
- Harf şekli/bağlantı karışıklığı.
- Hamza/alif/ya varyantı.
- Harekelerin yanlış sıralanması.
- Kelime sınırı hatası.
- Satır/sütun okuma sırası.
- Kenar notu ile ana metnin karışması.
- Mürekkep lekesi/kâğıt yıpranması.
- El yazısı/yazar değişimi.
- Font/baskı farkı.
- RTL/LTR karışık satır hatası.

# 20. Güvenlik, etik ve veri lisansı

- Kaynak görüntülerin telif/lisans koşulları kaydedilir.
- CC BY-NC-SA gibi lisanslarda ticari olmayan kullanım ve aynı lisansla paylaşım koşulları dikkate alınır.
- Bir makalenin CC BY 4.0 olması, ilişkilendirilmiş veri kümesinin de CC BY 4.0 olduğu anlamına gelmez.
- Kaynak belgenin sahibi, kurum, katalog kaydı ve kullanım izni mümkün olduğunda belirtilir.
- Kişisel bilgiler, mühürler, imzalar veya hassas kayıtlar varsa işleme/dağıtım için gerekli izinler incelenir.
- OCR sonucu kesin transkripsiyon diye sunulmaz; kullanıcıya ham görüntüyle kontrol olanağı sağlanır.
- Yapay zekâ destekli düzeltmeler ayrı kayıt ve kullanıcı onayı olmadan ham metni değiştirmez.

# 21. Riskler ve azaltma planı

| Risk | Etki | Azaltma |
|---|---|---|
| Veri azlığı | Sıfırdan model düşük doğruluk | Önce küçük dikey dilim; sentetik basılı veri; kaynak genişletme |
| Lisans belirsizliği | Veriyi kullanamama | Source registry ve `review_required` kapısı |
| Osmanlıca/Arapça karışması | Yanlış karakter ve dil modeli | Dil/script profilini ayır; ayrı charset ve checkpoint |
| RTL karakter sırası | Bozuk metin çıktısı | Feature sequence reversal + Unicode/Bidi testleri |
| Harekelerin kaybolması | Anlam farkı | Diakritik koruma testi; aşırı denoise/threshold kapatma |
| El yazısı çeşitliliği | Genelleme düşüklüğü | Tek koleksiyon/yazı türü; belge/yazar bazlı test |
| Yanlış satır sırası | Metin bozulması | Reading-order grafı ve manuel düzeltme |
| GPU yetersizliği | Eğitim süresinin artması | Küçük model, daha küçük batch, mixed precision, Colab GPU opsiyonu |
| Aşırı kapsam | Ders süresinde yetişmeme | MVP ve genişletilmiş hedef ayrımı |
| LLM'nin metni uydurması | Kaynağa aykırı içerik | QA'da kanıt zorunluluğu; ham OCR metnini değişmez tutma |

# 22. Definition of Done - bir görev ne zaman bitmiş sayılır?

Bir kodlama görevi ancak aşağıdaki koşulların tümü karşılandığında tamamlanmış kabul edilir:

1. İstenen işlev uygulanmıştır.
2. İlgili birim testleri yazılmış ve geçmiştir.
3. En az bir gerçek örnek/fixture ile sonuç kontrol edilmiştir.
4. Fonksiyon ve modül giriş/çıkışları belgelenmiştir.
5. Hata durumları ele alınmıştır.
6. Ham veri veya kaynak dosyalar yanlışlıkla değiştirilmemiştir.
7. Config ve model sürümü kaydı korunmuştur.
8. İlgili kabul kriteri güncellenmiştir.
9. Kullanılan veri kaynağı varsa lisans ve checksum bilgisi kaydedilmiştir.
10. AI ajanı tamamladığı işleri, değişen dosyaları ve kalan riskleri kısa bir raporla açıklamıştır.

# 23. Geliştirme sürecinde AI ajanına verilecek ana görev talimatı

Ajanlar için ayrıntılı kurallar `AI_AGENT_GUIDE.md` içindedir. Kısa özet:

- Önce ilgili planı ve görev kapsamını oku.
- Görev dışında mimariyi değiştirme.
- Hazır OCR/HTR model, kütüphane veya çevrimiçi servis çağırma.
- Model ağırlıklarını sıfırdan başlat.
- Modülleri küçük ve test edilebilir tut.
- Dil, script, writing style ve yön bilgisini karıştırma.
- RTL metni ters string ile düzeltmeye çalışma.
- OCR ham çıktısını LLM ile sessizce değiştirme.
- Veri lisansı belirsizse veri indirme/eğitim aşamasını durdur ve raporla.
- Her aşama sonunda testleri çalıştır, sonucu ve kalan işleri kaydet.

# 24. Sonuç

MİRAS OCR, yalnızca tek bir kitap için metin okuyan bir demo olmayacaktır. Tasarım hedefi; Latin Türkçesi, Osmanlı Türkçesi ve modern/tarihî Arapça kaynaklar için profil tabanlı, sıfırdan eğitilen tanıma modelleri kullanan; tarihî belge görüntülerini işleyen; metni sayfa/satır kaynağına bağlayan ve daha sonra kaynaklı arama/analiz özellikleriyle genişletilebilen bir araştırma yazılımıdır.

Başarı, bütün tarihî yazıları bir anda okuyabilmek değildir. Başarı; sınırlı ve açıkça tanımlanmış bir veri kapsamı üzerinde kendi algoritmalarımızla çalışan, ölçülebilen, tekrar üretilebilen ve yeni profillere genişletilebilen bir sistem ortaya koymaktır.

---

# 25. Kaynakça ve araştırma bağlantıları

**[R1]** Faizullah, S., Ayub, M. S., Hussain, S., & Khan, M. A. (2023). *A Survey of OCR in Arabic Language: Applications, Techniques, and Challenges*. Applied Sciences, 13(7), 4584. https://doi.org/10.3390/app13074584. Arapça OCR aşamaları, RTL, harf bağlantıları, diakritik ve veri seti zorlukları için.

**[R2]** Allen, J. P. et al. (2026). *OpenITI MAKHZAN: An Open Annotated Dataset of Arabic, Persian, Ottoman Turkish, and Urdu Print and Manuscript Data*. Journal of Open Humanities Data, 12, 69. https://doi.org/10.5334/johd.465. Veri setinin kapsamı, sayfa/satır anotasyonu, transkripsiyon politikaları ve sınırlamaları için.

**[R3]** OpenITI MAKHZAN, Zenodo dataset record, release 2026.1.2. https://doi.org/10.5281/zenodo.19861912. Veri deposunun lisansı ve indirme koşulları indirme anında yeniden kontrol edilmelidir; makale, veri lisansını CC BY-NC-SA olarak belirtir.

**[R4]** ArchaText. *AraMS-28k: Historical Arabic Manuscript Line Dataset*. Repository and data documentation. https://github.com/ArchaText/AraMS-28k-Dataset. 14 kitap, 3.043 sayfa, 28.600 satır, Naskh/Ruq'ah/Maghrebi stilleri ve CC BY-NC-SA 4.0 bilgileri için.

**[R5]** Slimane, F. et al. (2012). *Database and Evaluation Protocols for Arabic Printed Text Recognition*. University of Fribourg research report. https://diuf.unifr.ch/main/diva/APTI/download/InternalRepport.pdf. APTI sentetik Arapça matbu veri setinin oluşturulması ve kapsamı için.

**[R6]** Alshayeb, M. et al. *KHATT: An Open Arabic Offline Handwritten Text Database*. Pattern Recognition. https://www.sciencedirect.com/science/article/pii/S0031320313003300. Modern Arapça el yazısı veri seti araştırması için; erişim koşulları ayrıca kontrol edilmelidir.

**[R7]** Shi, B., Bai, X., & Yao, C. (2015). *An End-to-End Trainable Neural Network for Image-Based Sequence Recognition and Its Application to Scene Text Recognition*. https://arxiv.org/abs/1507.05717. CRNN yaklaşımının görüntü dizisi tanıma için mimari referansı.

**[R8]** Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks*. ICML. https://doi.org/10.1145/1143844.1143891. CTC'nin hizalama gerektirmeyen dizi etiketleme yaklaşımı için.

**[R9]** Dölek, İ. & Kurt, A. (2022). *A deep learning model for Ottoman OCR*. Concurrency and Computation: Practice and Experience, 34(20), e6937. https://doi.org/10.1002/cpe.6937. Osmanlıca matbu Naskh için CRNN/CNN-LSTM-CTC yaklaşımına ilişkin akademik örnek.

**Kaynak kullanım notu:** Bu kaynaklar teknik tasarım ve veri kaynağı araştırması içindir. Veri kümeleri indirilmeden önce güncel sürüm, lisans, atıf, kullanım ve yeniden dağıtım hükümleri kontrol edilmelidir. Özellikle MAKHZAN ve AraMS için veri lisansları ticari olmayan ve paylaşım koşulları içerebilir.
