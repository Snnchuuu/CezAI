# CezAI — Plaka zamanlaması ve entegrasyon iyileştirmesi

Tarih: 10 Aralık 2026 · Branch: `feature/frontend-oop`

## 1. Genel sonuç

**Doğru bir Türk plakasını iki oyla onaylama hedefi karşılanamadı.** Üç videoda da önce ve sonra onaylanan plaka sayısı 0. Buna rağmen erken okuma bütçesi tüketimi ve kısa kayıpta plaka geçmişinin silinmesi kontrollü olarak düzeltildi. Gereksiz OCR/model çağrıları azaldı; Türkçe videoda OCR'a verilen plaka pikselleri büyüdü. Bunlar zamanlama ve maliyet iyileştirmesidir, plaka karakter doğruluğunun çözüldüğü anlamına gelmez.

OCR model/ön işleme değişikliği için doğruluk artışı bulunamadığından mevcut EasyOCR + CLAHE yolu korundu. Plaka/OCR confidence değerleri .40/.30, minimum oy 2; Türk regex'i ve normalizasyon düzeltmeleri değişmedi. Doğru onay önkoşulu sağlanmadığı için geç plaka–ihlal kaydı güncellemesi uygulanmadı. DB şeması, repository ve Observer sözleşmesi değişmedi.

## 2. Başlangıç ve yetki sınırları

Kullanıcının ekli isteği kontrollü kaynak değişikliğine izin verdi; önceki salt okunur görev bu görevde uygulanacak değişiklikleri engellemez. Başlangıç kaynaklarının kopyası, mevcut Git farkı ve hash envanteri proje dışına alındı. Başlangıçta çok sayıda yerel değişiklik ve untracked entegrasyon dosyası vardı; bunlar geri alınmadı. Commit, push, merge veya staging yapılmadı.

Başlangıçta 20:02'den beri çalışan iki Python işlemi görüldü; kullanıcı eşzamanlı kullanım konusunda bilgilendirildi, işlemler sonlandırılmadı. Yeni kaynaklar çalışan uygulama örneğine otomatik yüklenmiş sayılmamalı; yeniden başlatma kullanıcıya aittir. Gerçek uygulama DB'si deney için açılmadı. Offline Pipeline'a DB observer/evidence_writer bağlanmadı. Otomatik testlerde geçici SQLite DB ve çıktı klasörleri kullanıldı. Paket/model kurulumu, güncellemesi veya eğitimi yok.

## 3. Uygulanan zamanlama

`PlateReader` mevcut public `read`, `read_many`, `update`, `get_plate`, `is_confirmed`, `clear_track`, `reset` API'lerini korur. Constructor sonuna isteğe bağlı `smart_scheduling=True` eklendi. `False` eski zamanlama yolunu sağlar; aynı kareden mükerrer oy güvenliği eski yolda da korunur. Yeni varsayılan `update` davranışı kasten değişmiştir; `_attempts` akıllı modda tespit değil OCR denemelerini sayar. Doğrudan `read` kalite kapısı uygulamaz ve eski kullanımını korur.

- Tespit yokluğu/küçük crop, OCR hakkını tüketmez. Model sorgusu ile OCR bütçesi ayrıdır.
- Aynı büyüklükte uzak/duran araç için seyrek yoklama; araç crop alanı ≥%15 büyürse daha erken yoklama. En kısa model aralığı 3×`read_every_n_frames` (varsayılan 15 kare). Duran araçta 18× (90 kare); OCR boyutuna ulaşınca 6× (30 kare) yeniden kontrol. Böylece araç kutusu görüntü kenarında küçülürken yaklaşan plaka bütünüyle kaçırılmaz.
- En az 56×14 px plaka crop'u OCR'a adaydır. Bu bant, teşhis medyanı 42×11 / üst çeyrek yüksekliği 13 px ve görsel okunabilir örneklerin daha büyük boyutları esas alınarak üst boyut bandını örneklemek için seçildi. 14 px üst çeyreğin hemen üzeridir; 56 px, gözlenen yaklaşık 4:1 en-boy oranını izler. **Bu, evrensel veya doğruluk için optimize edilmiş bir okunabilirlik eşiği değildir.** Küçük gerçek plakaları dışlayabilir. Düşük piksel sayısının faydasız tekrarlarını azaltma hipotezi tüm videoda maliyet açısından sınandı; doğruluk artışı gösterilmedi.
- Plaka piksel alanı ≥%25 iyileşince yeni kalite dönemi açılır. Aynı boyut döneminde en fazla iki OCR; ikinci okuma en az 6×kare aralığı sonra. Bu iki oy tek görüntüye uygulanan farklı yöntemlerden üretilmez; ayrı kare çağrılarıdır. Zaman ayrılığı istatistiksel bağımsızlık garantisi değildir.
- Normal OCR bütçesi yine 8. Tükendikten sonra alan ≥%50 büyürse en fazla iki ek, sınırlı yeniden deneme. Tespit bütçesi 4×8=32. Uzun süreli küçük/sabit araçta bu bütçe yine bitebilir; sınırsız çıkarım yapılmaz. Varsayılanları uygulama konfigürasyonundan açığa çıkarma bu küçük değişikliğe eklenmedi.
- Aynı track/frame yeniden verilince çift oy oluşmaz. Onaylı plakada model/OCR çalışmaz. `clear_track`/`reset` yeni zamanlama durumunu da temizler.

%15/%25/%50 büyüme oranları güven eşikleri değildir; küçük kutu oynamalarını yeni kalite kabul etmemek ve işi sınırlamak için kullanılan mühendislik parametreleridir. Dar bir videoda ölçüldüler; geniş veri üzerinde optimum oldukları ileri sürülmüyor. Mutlak keskinlik eşiği eklenmedi: teşhis videosundaki aşırı keskinleştirme Laplacian skorunu yanıltabiliyor. Kalite bu sürümde gerçek piksel boyutu ve büyümesiyle temsil edilir.

## 4. Plaka geçmişi ve hızdan ayrılması

Yeni `PlateHistory` kısa kayıplarda aynı ID'nin plaka geçmişini korur. Varsayılan tolerans yaklaşık yarım saniye (FPS/2, 1–30 kare aralığı); isteğe bağlı `plate_history_grace_frames` ile ayarlanabilir. 0, ilk kayıp karede temizler; kesintisiz takipte her kare sıfırlamaz.

Aynı ID'nin süresi dolmamış, son kutuya uzamsal olarak makul devamı gerekir. Alan oranı 1/4–4 ve merkez kayması büyük kutunun yarım köşegenini aşmama kontrolü, bariz kimlik sıçramasında oyları sıfırlar. Bu bir re-identification modeli değildir; aynı yakın konumda yanlış ID tekrar kullanımını matematiksel olarak dışlayamaz. Farklı ID'ler birleştirilmez, aynı plaka yazısı kimlik eşleştirmek için kullanılmaz.

Sınıf değişimi tek başına plaka oylarını silmez. Hız ölçümü ise önceki gibi **ilk kayıp karede ve sınıf değişiminde hemen temizlenir**; plaka toleransı eski hızın taşınmasına neden olmaz. Hız/kalibrasyon/ceza algoritmalarına dokunulmadı. Yeni hafıza yalnızca aktif/kısa süre önce kayıp ID'leri tutar; süresi geçen kayıtlar temizlenir. Gerçek `PlateReader` oturum başında ve finally bloğunda sıfırlanır; durdurma/hata dahil yeni videoya geçmiş taşınmaz. `tracker.py` değişmedi. Mevcut `notified` ihlal deduplication davranışı korundu.

## 5. OCR deneyleri ve reddedilen yöntemler

Önceki teşhisin RAPOR, `events.jsonl`, baseline/experiment JSON'ları, contact sheet ve insan gözüyle yorumlanan crop'ları incelendi. Önceki 100 crop'luk deneydeki “format kabulü” doğruluk olarak alınmadı.

Yeni karşılaştırma: 8 sabit crop; 4'ü görece açık görsel etiketli (3 farklı fiziksel plaka), 4'ü belirsiz ve doğruluk paydasından dışlanmış. Dört güvenilir etiketin ikisi aynı `06 CAC 861` aracının ayrı görüntüleridir; diğerleri `06 BAH 440` ve `06 EUX 527`. Bunlar bağımsız resmi ground truth değildir, görsel inceleme etiketleridir. Etiketler yalnızca dışarıdaki `labels.json` dosyasında; üretim kodunda plaka hardcode edilmedi.

| Yöntem | Etiketli uygun crop | Tam karakter eşleşmesi | Confidence ≥.30 ile yanlış kabul |
|---|---:|---:|---:|
| Mevcut CLAHE | 4 | 0 | 2 |
| Gri + bicubic60 | 4 | 0 | 2 |
| Bicubic60 + Otsu | 4 | 0 | 3 |
| Bicubic60 + adaptive | 4 | 0 | 0 |
| Bicubic60 + beyaz kenar payı | 4 | 0 | 2 |
| Güvenilir dış dörtgenle perspektif | 0 | 0 | 0 |

Perspektif için crop'un en az %65'ini çevreleyen konveks dört köşe arandı; bu örneklerin hiçbirinde uygun sınır bulunmadı. Bu satır perspektifin doğruluğunun başarısızlığı değil, yöntemin burada uygulanabilir olmamasıdır. Gerçek araç görüntüsünden genişletilmiş bbox kenar payı ile inceleme ayrıca yapılmadı; mevcut crop'un dışındaki pikseli geri getirmeyen beyaz padding denendi. Alanın çoğunu kaplamayan rastgele karakter konturuyla homografi uydurulmadı.

Mevcut segmentler koordinatları ve ham confidence'larıyla saklandı; soldan sağa birleştirme korundu. Önceki bağımsız tek-satır `recognize` deneyi de güvenilir doğru okuma sağlamadı. Çok satırlı/örtüşen segment birleştirmeyi değiştirecek doğruluk kanıtı yoktu; üretim birleştirme kuralı değiştirilmedi.

Örnek yüksek güvenli yanlışlar: f822/#89, görsel `06 CAC 861`, CLAHE `06CIC861` ~.95975; Otsu `406CIC86` → `06 CIC 86` ~.97626. f824/#183 aynı görsel plaka, CLAHE `05CIC861` ~.42134. Bu nedenle confidence düşürülmedi, regex gevşetilmedi, min_votes 1 yapılmadı ve Otsu varsayılan yapılmadı. Kalıcı OCR yöntemlerinin AST karşılaştırması (`preserved-ocr.json`) `_preprocess`, `read_text`, `detect_plate`, normalizasyon ve onay kontrolünün değişmediğini doğrular.

## 6. Önce / sonra: aynı koşullarda üç video

Karşılaştırma mevcut kaynakların başlangıç kopyası ve son kaynakla **sıralı ayrı Python süreçlerinde**, aynı benchmark betiği, mevcut ağırlıklar, CUDA, Torch 4/OpenCV 2 CPU thread, aynı video sırası ve tüm kareler kullanılarak yapıldı. Benchmark boyunca bizim tarafımızdan paralel test/OCR deneyi çalıştırılmadı. Kullanıcının önceden çalışan uygulama süreçleri durdurulmadı; makine yükü tam laboratuvar izolasyonunda değildir. Tek geçiş ölçümleri istatistiksel güven aralığı değildir.

Model yükleme süresi ayrı; analiz süresi video okuma + araç takip + plaka yolu + JSON gözlemini içerir, GUI çizimi/DB/gerçek hız ölçümü içermez. Sonuç GUI FPS garantisi değildir. Her model sorgusunda üretimin gerçek `.40` eşiği kullanıldı; önceki teşhisin `.05` ham kutu toplama maliyeti yok.

| Video / durum | Kare | ID | Tespit denemesi | Plaka kutusu | OCR | Metin üreten çağrı | Ham segment | Format adayı | Format+güven | Onay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| turkish-test.mp4 / önce | 960 | 201 | 1668 | 775 | 775 | 549 | 568 | 10 | 1 | 0 |
| turkish-test.mp4 / sonra | 960 | 201 | 623 | 342 | 52 | 39 | 39 | 4 | 0 | 0 |
| vehicles.mp4 / önce | 538 | 19 | 212 | 104 | 104 | 43 | 47 | 4 | 0 | 0 |
| vehicles.mp4 / sonra | 538 | 19 | 84 | 53 | 25 | 21 | 25 | 4 | 1 | 0 |
| vehicles-2.mp4 / önce | 1275 | 1227 | 5508 | 275 | 275 | 14 | 17 | 0 | 0 | 0 |
| vehicles-2.mp4 / sonra | 1275 | 1227 | 1710 | 59 | 7 | 7 | 9 | 0 | 0 | 0 |

ID sayıları fiziksel tekil araç toplamı değildir. `vehicles-2` içinde 1227 ID / 20364 gözlem bulunması takip parçalanmasının burada çok ağır olduğunu gösterir; bu görev tracker/modeli değiştirmez. Sonuçların ID/gözlem sayıları iki sürümde birebir aynı: araç tespit/takip davranışı değiştirilmedi.

| Video | Önce sn / FPS | Sonra sn / FPS | Başlatma sn (önce→sonra) | Örneklenen tepe RSS MiB (önce→sonra) | CUDA tepe MiB (önce→sonra) |
|---|---|---|---|---|---|
| turkish-test.mp4 | 57.28 / 16.76 | 31.01 / 30.96 | 4.30→4.34 | 1646.7→1639.7 | 211.0→203.5 |
| vehicles.mp4 | 22.52 / 23.89 | 20.84 / 25.82 | 2.00→2.24 | 2020.3→1992.1 | 204.0→203.5 |
| vehicles-2.mp4 | 90.41 / 14.10 | 48.76 / 26.15 | 2.09→2.09 | 1651.0→1638.2 | 206.0→206.0 |

RSS her 120 karede örneklendi; gerçek anlık maksimumu kaçırabilir. JSON içindeki `process_peak_rss_mib` tüm süreç ömrünün kümülatif Windows tepesidir, tek videoya ait bağımsız tepe diye kullanılmadı. Model yüklemeleri dahil toplam duvar süresi için başlatma + analiz toplanmalıdır. Yeni plaka geçmişi yalnızca küçük metadata/kontrol sayaçları tutar; crop biriktirmez.

Önce Türkçe videoda OCR crop medyanı **42×11 px**. Sonra Türkçe videoda OCR crop medyanı **60×15 px**.

İlk aday sürümde 51 OCR / 603 tespit vardı; yakın plaka görüldükten sonra bekleme 90→30 kareye çekilerek görüntü kenarına yaklaşma aralığı iyileştirildi. Son sürümün maliyeti ve sonuçları yukarıdaki tablodadır. Bu ikinci değerlendirme de doğru onay üretmedi; ilk aday sonuçları `candidate/`, son ilk çalıştırma `final/` dizininde, son sıralı ölçüm `comparison-*` altında tutuldu.

## 7. Doğru, yanlış, belirsiz sonuçlar ve geç DB güncellemesi

Üç videoda da onaylı doğru **0**, onaylı yanlış **0**, onaylı ama görsel olarak belirsiz **0**. Bunlar “yanlış okumalar yok” demek değildir: OCR adaylarında yukarıdaki yüksek güvenli hatalar var. Son Türkçe videoda 201 ID'nin hiçbirinde UI için onaylı plaka oluşmadı; bunlara 201 fiziksel belirsiz plaka demek doğru olmaz. Son `vehicles.mp4` içindeki tek kabul adayı da iki oyla onaylanmadı ve doğrulanmış Türk plakası olarak sayılmadı. `vehicles` videolarının tamamı için bağımsız gerçek plaka etiketleri bulunmadığından genel karakter doğruluğu/recall yüzdesi verilmiyor.

Kullanıcının 4. aşama koşulu sağlanmadı: güvenilir doğru plaka onayı yok. Bu nedenle olay sonrası DB güncellemesi, yeni event türü veya repository değişikliği eklenmedi. Yeni/mükerrer ihlal üretimi yok; mevcut `notified` kuralı ve ilk olayın hız/ceza/zaman/kanıt alanları değişmedi. Arşiv/plaka sorgulama/raporlama davranışı mevcut entegrasyon testleriyle korundu. Geç güncelleme için şema değişikliği gerektiği iddia edilmiyor; bu aşamaya girilmedi.

## 8. Testler

Başlangıç kaynak kopyasında **393 geçti (71.47 sn)**. İlk ilgili paket **79 geçti**; yeni takip testleriyle ilgili paket **58 geçti**. Son tam test çalışması: **413 geçti**, hata=0, başarısız=0, atlanan=0 (JUnit: `tests-final.xml`). Önceki son çalışmada da 409/409 geçti. İlk geliştirme sırasında plaka sürekliliğiyle hız sıfırlamasını yanlışlıkla birlikte ele alan deneme 4 mevcut hız testini bozdu; bu yaklaşım geri çıkarıldı. Son kod hızın mevcut sıfırlama kurallarına dokunmaz ve bu testler geçer.

Yeni 20 parametrik test vakası: uzak aracın yaklaşması, tespit yokluğunun ayrı bütçesi, benzer crop sınırı, büyüyen plakada yeniden deneme, OCR bütçesi sonrası sınırlı toparlanma, aynı kareden çift oy olmaması, ID izolasyonu, çelişen adayların onaylanmaması, kısa kayıp, sınıf değişimi, gerçek kayıp/süre aşımı, uzamsal kimlik sıçraması, geçersiz kutu, sıfır tolerans, paylaşılan okuyucuda iki oturumun ayrılması, başarısız OCR'ın oy olmaması.

Mevcut deduplication, stale/invalid hız, kalibrasyon, ceza, UI/QThread/Signal-Slot, Observer/DB hata ve raporlama testleri tam pakette yer alır. Gerçek video deneyi hız/DB testi değildir; bu alanların doğrulaması izole mevcut otomatik testlere dayanır.

Örnek yeniden çalıştırma (PowerShell; mevcut `.venv`, paket kurulumu yok):

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
.venv/Scripts/python.exe -B -m pytest tests -q -p no:cacheprovider --basetemp "$env:TEMP/CezAI-plate-tests-new"
.venv/Scripts/python.exe -B tools/benchmark_plates.py --code-root . --assets-root . --output "$env:TEMP/CezAI-plate-benchmark-new"
.venv/Scripts/python.exe -B tools/evaluate_plate_crops.py --manifest "%LOCALAPPDATA%\Temp\CezAI-Optimization-20261210-202046\labels.json" --output "$env:TEMP/CezAI-plate-ocr-new"
```

## 9. Yeni dosyalar ve kendi entegrasyon katmanımız

- `cezai/vision/plate_schedule.py`: modele/OCR'a bağımlı olmayan bounded zamanlama durumu.
- `cezai/core/plate_history.py`: plaka için süre/uzamsal devamlılık, hızdan ayrı.
- `tests/test_plate_optimization.py`: yeni regresyonlar.
- `tools/benchmark_plates.py`: gözlemcisiz tam video karşılaştırması, metrik/ham OCR kayıtları, bellek ölçümü.
- `tools/evaluate_plate_crops.py`: dış etiketli crop'larla karakter doğruluğu; üretimden bağımsız yöntemler.
- `docs/PLATE_OPTIMIZATION_REPORT.md`: bu rapor.

Mevcut entegrasyon dosyamız `cezai/core/pipeline.py` (başlangıçta zaten untracked yerel dosya) yalnızca plaka durum ömrü ve oturum reseti için değişti. `tests/test_pipeline.py:136` kısa kayıpta beklenen plaka clear çağrısı yeni sözleşmeye uyarlandı; aynı test hâlâ hız clear ve ihlal deduplication kontrolünü yapar. Dosya sahipliği için kesin olmayan kişisel atama yapılmadı; ekip plaka modülü ile entegrasyon katmanı ayrı kaydedildi.

## 10. Ekip dosyası değişikliği ve FIX kayıtları

Numaralı FIX kaydı mevcut `.py/.md` dosyalarında bulunmadı; önceki Git geçmişinde TR şeridi yanlış okumasını engelleyen `acfca9f` ve okunamayan plakayı None kaydeden `17966b8` düzeltmeleri mevcut. Bunlar korundu. Çakışmayan dar ad alanı olarak **FIX-PLATE-01/02** önerildi. Başlangıçta mevcut yerel OCR cache/download seçenekleri bu görevin eklemesi değildir.

### FIX-PLATE-01 — Uzak araç için bounded OCR zamanlaması

- Ekip dosyası: `cezai/vision/plate_reader.py` (mevcut demo açıklamasında Ahmet'in plaka modülü).
- Metotlar: `__init__`, `read`, `_vehicle_crop`, `_scheduled_update`, `update`, `clear_track`, `reset`.
- Son kaynakta değişen bloklar: import 38; constructor 180–185, 210–211; crop/paylaşılan okuma 305–353; update/dokümantasyon 369–396; durum temizliği 410, 417. Kesin başlangıç/son blokları: dışarıdaki `changed-lines.json` ve yalnız bu görev farkını içeren `cezai_vision_plate_reader.py.patch`.
- Önce: ilk tespitten başlayıp 5 karede bir 8 deneme; plaka yokluğu/boş OCR aynı kotadan; yakın kareler kaçırılabiliyor.
- Sonra: bağımsız tespit/OCR bütçesi, boyut/büyüme örneklemesi, sınırlı toparlanma; tek kareden yinelenen oy yok; onay sonrası çalışma yok.
- Gerekçe: somut erken kota tüketimini ve 42×11 px tekrarlanan OCR maliyetini azaltmak.
- Geriye uyumluluk: public imzalar korunur/sona seçenek eklenir; doğrudan read/normalizasyon/OCR yöntemi aynı. Varsayılan update zamanlaması ve `_attempts` özel sayacının anlamı değişir; eski yol `smart_scheduling=False` ile kullanılabilir. Özel `read` override'ına dayanan subclass'lar akıllı yolun `read_text` üzerinden çalıştığını dikkate almalı; gerekiyorsa bu seçeneği kapatmalı.
- Test: uzak/iyileşen/eksik crop, bounded çağrı, recovery, duplicate frame, izolasyon, reset ve mevcut plaka testleri; tam paket 413 geçti. Üç gerçek videoda daha az OCR, fakat doğru onay hedefi başarısız.
- Eklenen yorum: `# FIX-PLATE-01: missing/tiny detections spend probes, not OCR attempts.`
- Önerilen mesaj: `fix(plates): preserve OCR budget for approaching vehicles`

### FIX-PLATE-02 — Hızdan bağımsız kısa plaka geçmişi

- Entegrasyon dosyası: `cezai/core/pipeline.py`; yardımcı: `cezai/core/plate_history.py`.
- Sınıf/metot: `VideoPipeline.__init__`, `run`; `PlateHistory.expire/observe`.
- Son kaynak blokları: import 23; constructor 159, 182–186; run 200, 208–212, 239–253; finally 313–314. `changed-lines.json` ve `cezai_core_pipeline.py.patch` eski/yeniyi ayrı tutar.
- Önce: tek kare kayıpta ve sınıf değişiminde plaka geçmişi hemen siliniyor.
- Sonra: süre/uzamsal kontrolle yalnız aynı ID'nin plaka geçmişi korunur; süresi geçen/uygunsuz devamlılık temizlenir; sınıf değişiminde oy kalır. Hız geçmişi eski kurallarla hemen temizlenir. Oturum başı/sonu reset vardır.
- Gerekçe: oy birikimini kayıp toleransına kavuşturmak ve hız verisini bağımsız tutmak.
- Geriye uyumluluk: sona opsiyonel keyword eklenir; Factory/Strategy/Observer/QThread/Signal-Slot sözleşmeleri aynı, tracker değişmez. Tolerans 0 ile ilk kayıpta plaka temizleme seçilebilir; sınıf değişiminde plaka koruma yeni davranıştır.
- Test: kısa kayıp/sınıf değişimi ile iki oy, hız clear, süre aşımı, uzamsal sıçrama, farklı ID/oturum, deduplication; tam paket 413 geçti.
- Eklenen yorum: `# FIX-PLATE-02: plate continuity is independent of speed freshness.`
- Önerilen mesaj: `fix(pipeline): retain plate votes across short track gaps`

## 11. Önerilen commit grupları — yapılmadı

1. Plaka zamanlaması + takip hafızası entegrasyonu + regresyon testleri (iki FIX birlikte): `fix(plates): bound OCR sampling and preserve short-gap votes`. Dosyalar: reader, schedule, pipeline, history, iki ilgili test dosyası.
2. Bağımsız ölçüm araçları ve rapor: `test(plates): add isolated video and labeled crop benchmarks`. Dosyalar: iki tools betiği ve bu rapor.

Bunlar yalnız öneridir. Başlangıçtan gelen aynı dosyalardaki farklı yerel değişiklikleri bu commitlere istemeden dahil etmemek için görev başlangıç kopyasına göre patch'ler dışarıda saklandı. Index boş bırakıldı; staging yapılmadı.

## 12. Dosya bütünlüğü ve Git durumu

Başlangıçta hash'i okunabilen mevcut dosyalardan **159 değişmedi**, **3 planlı dosya değişti**: `cezai/core/pipeline.py`, `cezai/vision/plate_reader.py`, `tests/test_pipeline.py`. Planlanmayan değişen/silinen mevcut dosya yok.

YOLO/plaka modelleri, üç video, `tracker.py`, `speed_estimator.py`, homography/kalibrasyon, ceza/Factory/Observer, repository/DB bağlantısı ve UI/worker dosyaları başlangıç hash'leriyle aynı. Başlangıçta bu dosyalarda bulunan yerel değişiklikler korunmuştur; Git HEAD'e göre görünen her fark bu görevin farkı değildir.

`cezai.db` başlangıçta kilitli olduğu için hash alınamadı; DB içeriği için bit düzeyinde bütünlük iddiası yapılmaz. Testlerde DB yazımı yalnız geçici test DB'lerine yapıldı. Çalışan başka süreçlerin DB kullanımı engellenmedi. Dosya envanteri `.git/.venv/venv/__pycache__/.pytest_cache` dışındadır; mevcut kaynak/modeller/videolar kapsamdadır. Nihai liste `final-hashes.csv` ve `integrity.json` içinde. Yeni dosyalar yukarıda açıkça listelendi. Commit/staging/push/merge yok; branch değişmedi.

## 13. Kalan sınırlamalar ve sonraki öncelikler

- Gerçek Türk plakasının doğru onaylanması hâlâ çözülmedi. Güvenlik kontrollerini gevşetmek bu sonuca çare olarak kullanılmadı.
- Yeni boyut kapısı ve büyüme parametreleri dar örneklemle değerlendirilmiştir. Daha çok elle doğrulanmış, farklı ışık/mesafe/örtülme örneği gerekir; küçük ama net plakaların kaçırılma riski vardır.
- Güvenilir referans azdır; 4 crop / 3 plaka ile genelleme yapılamaz. Etikette insan görsel belirsizliği ayrıca kaydedildi. Kabul sayısını doğruluk diye raporlamadık.
- Daha iyi crop seçimi mevcut OCR'ın harf karışıklığını çözmüyor. Üretime yeni OCR ön işleme dalı eklemeden önce görsel olarak doğrulanmış daha geniş örneklerde karakter bazlı artış gösterilmeli. Yeni model/paket istenirse ayrı onay gerekir.
- Aynı ID + yakın konum kontrolü güçlü araç re-identification değildir; farklı ID'ler arasında oy taşıma özellikle yapılmadı. Kayıp toleransı ve uzamsal sınırlar başka videolarda ek doğrulama gerektirir.
- 32 tespit kontrolü sınırı çok uzun beklemelerde bitebilir. Bu bilinçli maliyet sınırıdır; sonsuz OCR/model döngüsü yaratılmadı.
- Tek geçiş hız/bellek sonuçları uygulama UI/DB gecikmesinin veya uzun saatler bellek sızıntısı olmadığının kanıtı değildir.
- Geç onaylanan plaka bağlama mekanizması uygulanmadı; mevcut ihlal kaydı sonradan otomatik zenginleşmez.

## Dış kanıtlar

Çalışma klasörü: `%LOCALAPPDATA%\Temp\CezAI-Optimization-20261210-202046`.

`before/` başlangıç kaynakları; `initial-hashes.csv`, `existing-changes.patch`, `git-before.txt`; `comparison-before/` ve `comparison-after/` her videonun summary/events/aday crop'ları; `labels.json`, `ocr-evaluation/results.json` ve `summary.json`; `tests-final.xml`; `preserved-ocr.json`; görev bazlı patch'ler ve `changed-lines.json`; `final-hashes.csv`, `integrity.json`, `git-after.txt`. Tüm geçici benchmark görüntüleri/DB'leri proje dışındadır. Temp temizliği kanıtları silebilir; kalıcı özet bu repo raporudur.
