# CezAI — Final OCR Uygulama Raporu

Tarih: 11.12.2026 · Branch: `feature/frontend-oop` · Durum: güvenli manuel pilot kabulü tamamlandı; varsayılan motor değişikliği onaya tabi.

## 1. Yönetici özeti

Normal `python -m cezai.ui` açılışında PaddleOCR başlatma hatası yeniden üretildi ve giderildi. Harici Python/model yolları artık kullanıcıya ait yerel ayarda saklanıp normal açılışta yükleniyor. EasyOCR varsayılan kalıyor. Gerçek standart uygulamada `turkish-rear-test.mp4` tamamlandı; radar hücresinde `Aday: 51 DP 343 · MANUEL` görüldü. Bu aday kesin plaka veya gönderilebilir ceza değildir.

579 test; 579 başarılı, 0 başarısız/hata, 0 atlanan; JUnit süresi 73.35 saniye. Eşik, regex, minimum oy, model veya hız algoritması değiştirilmedi. Paddle yalnız kontrollü CPU oneDNN pilotudur. Genel doğruluk ya da fiziksel hız doğruluğu iddiası yoktur.

Kanıt kökleri: `<EXTERNAL_LAB_ROOT>/AppAcceptance-20261210-233816/` (A), `<EXTERNAL_LAB_ROOT>/Closure-20261211-202258/` (C). Bunlar proje dışındadır. Dosya adları aşağıda bu köklere göredir.

## 2. Kesinti sonrasındaki başlangıç durumu

564 test tabanı üzerine uygulama entegrasyonu yapılmıştı. Kullanıcının hatası, normal açılışın kabul betiğinden farklı ayar almasıydı. Çalışma ağacı zaten çok sayıda ekip değişikliği içeriyordu. A/initial-hashes.csv önceki uygulama aşamasını; C/initial-hashes.csv bu kapanışı ayırır. Önceki 16 dosya/695 ekleme özeti güncel hash farkının yerine kullanılmadı.

## 3. Önceden tamamlanan işlemler

OCR Strategy, ayrı CPU worker, erken deneme zamanlaması, manuel inceleme kuyruğu, LatePlateLinker, arşiv ve rapor güvenliği önceki aşamada vardı. Son kompakt UI ile sekiz tam video koşusu A/performance.json ve visible-app.log içinde tamamlanmıştı. Önceki son test 575 başarılıydı. Bu kapanışta video araştırması, motor/model kurulumu veya yeni görüntü iyileştirme yapılmadı.

## 4. Kullanıcının PaddleOCR başlatma hatası

Easy başlıyor, Paddle seçilince genel “DB kayıt başarısı varsayılmadı” alarmı çıkıyordu. Bu ifade DB arızasını kanıtlamaz. Normal giriş noktası izole DB ve kanıt dizini ile açıldı; OCR yolları enjekte edilmeden hata yeniden üretildi. C/normal-start-failure.png ve reproduced-startup-traceback.log gerçek hatayı kaydeder.

## 5. Kök neden ve traceback

Çağrı zinciri: `VideoWorker.run → MainWindow analiz fabrikası → RealAnalysisService.prepare → OCRConfiguration.validate`.

```text
ValueError: Paddle Python yolu seçilmedi veya bulunamadı.
```

Hata native OCR worker başlatılmadan ve ihlal kaydı denenmeden oluştu. Kabul betiği Python/model alanlarını dolduruyordu; normal oturumda OCR ortam değişkenleri ve kalıcı ayar yoktu. Önceki yol penceresi yalnız kapatılabiliyor, yollar yeniden açılışa taşınmıyordu. Dolayısıyla çalışan motor ile normal uygulama arasındaki fark yapılandırma yaşam döngüsüydü. Bu bir model veya veritabanı hatası değildi. Eski süreç çalışırken kaynak dosyası güncellendiği için traceback kaynak satırı metni sürüm kayması gösterebilir; exception ve fonksiyon zinciri esas alınmıştır.

## 6. Uygulanan düzeltmeler

- FIX-PLATE-11: gerçek hata mesajı alarma ve traceback loga aktarılır; standart girişte `CEZAI_DATABASE_URL` ve `CEZAI_EVIDENCE_ROOT` ile izolasyon mümkündür. Varsayılan eski DB/kanıt davranışı korunur.
- FIX-PLATE-12: `%LOCALAPPDATA%/CezAI/ocr.json` otomatik yüklenir; `CEZAI_OCR_CONFIG` alternatif dosya belirler. Python/model/cache ortam değişkenleri dosya değerlerini geçersiz kılabilir. Göreli JSON yolları JSON konumuna göre çözülür. Kaydet atomik ve doğrulamalıdır; İptal alanları geri alır. Motor tercihi kaydedilmez.
- Bu makinede mevcut harici ortam/model yolları yerel ayara kaydedildi. Kaynakta kullanıcıya özel mutlak yol yoktur. Harici ortam taşınırsa yollar yeniden seçilmelidir.

## 7. Motorların son durumu

EasyOCR mevcut varsayılan ve alternatiftir. PaddleOCR 3.3.2 / PaddlePaddle 3.2.2 CPU oneDNN, dört CPU thread ile ayrı Python sürecinde çalışır; worker Torch yüklemez. Erken okuma açık, küçük plaka denemesi kapalı, deneysel otomatik ön işleme kapalı (`raw`), model confidence 0.4, OCR confidence 0.3 ve iki ayrı kareden minimum iki oy korunur. Motor confidence değerleri birbirleriyle kalibre edilmiş değildir. Yeni kurulum yapılmadı; mevcut harici model/ortam kullanıldı. Paddle CUDA kabul testi bu kapanışın konusu değildir; YOLO GPU kullanabilir.

## 8. Normal uygulama kabul testi

Standart `.venv/Scripts/python.exe -m cezai.ui` giriş noktası kullanıldı; `-B` yalnız bytecode yazımını önledi. DB/kanıt izolasyonu dışında servis, UI veya OCR sonucu enjeksiyonu yoktu. Kullanıcı gerçek giriş penceresinde oturum açtı. Video arayüzden seçildi ve dört noktayla kalibrasyon yapıldı. Easy başlatıldı, yaklaşık 388. karede durduruldu, yeniden başlatılarak 479. kareye kadar tamamlandı. Ardından Paddle pilot seçilip aynı video tamamlandı. C/normal-easy-stopped.png, normal-easy-completed.png, normal-paddle-51DP343.png, normal-paddle-completed.png ve normal-completed-ui.txt kanıttır. Normal koşuda ihlal oluşturmak için sahte hız verilmedi. Kalibrasyon boyutları fonksiyonel test içindir; saha ölçümü değildir.

Son normal koşuda Easy analiz/önizleme FPS 16.71/17.30, Paddle 15.90/16.00; kaynak 30 FPS. Bunlar fonksiyonel kabul gözlemleridir, temiz sekiz koşu tablosunun yerine geçirilmedi. Standart uygulama ayrıca kare başına ham confidence loglamadığından aşağıdaki ham değerler önceki gerçek servis izinden alınmıştır.

## 9. 51 DP 343 doğrulaması

| Kanıt | Sonuç |
|---|---|
| Gerçek servis ham OCR, kare 140 | `51DP 343`, confidence 0.901502490, crop 81×22 |
| Gerçek servis ham OCR, kare 145 | `51DP 343`, confidence 0.957935929, crop 82×24 |
| Ayrı kare oyları | Track 14 için iki oy |
| Önceki görünür uygulama | Kare 145: `Aday: 51 DP 343 · MANUEL` |
| Son standart giriş noktası | Aynı gerçek hücre metni; 479. kare ve “İşlem tamamlandı” |
| Kesin plaka alanı | Manuel onay öncesinde boş |

A/rear-ui-and-lifecycle.json ve paddle-pilot-turkish-rear-test/trace.json ham kanıttır. C/normal-paddle-ui.txt ve ekran görüntüleri normal uygulamayı bağımsız olarak doğrular. Plaka insanın okuyabildiği referansla eşleşir; tekrar eden iki OCR sonucu tek başına doğruluk garantisi değildir. Uzaklaşan araçta 140/145 erken fırsatları yakalanmıştır; bütün araçların ilk okunabilir karesinin yakalandığı iddia edilmez.

## 10. Manuel doğrulama ve LatePlateLinker

Pilot sonuç önce ayrı aday alanındadır, license_plate boş kalır. Önceki gerçek servis/UI kabulünde izole ihlal üretmek için hız 130 olarak simüle edilmiştir; bu fiziksel hız testi değildir. Manuel onay aynı tek ihlalin boş plakasını doldurmuş, hız/limit/tutar/puan/tarih/kanıt alanlarını korumuştur. İşlem aktif analiz bittikten sonra bağımsız kanıt kontrolü ve adayla birebir eşleşen manuel giriş ister. Yetki işlem anında kontrol edilir. Yanlış araç/video, çelişen plaka, iptal edilmiş yetki, mükerrer ilişkilendirme otomasyonlarla reddedilir. Yeni ihlal üretilmez. Şema değişmedi; inceleme metadata'sı mevcut ayarlar tablosunda tutulur.

## 11. Arşiv, PDF ve Excel

A/manual-pending-archive.png: aday bekliyor; PDF engellenir. A/manually-verified-archive.png, manually-verified.pdf ve manually-verified.xlsx: manuel onay sonrası aynı kayıt raporlanır. İçerik doğrulaması önceki kabulde yapıldı; son tam paket rapor ve yetki regresyonlarını tekrar geçti. Pilot pending kayıtlar PDF/Excel'de kesinleşmiş gibi sunulmaz. Eski normal okunamamış kayıtların raporlama sözleşmesi korunur. Bu kapanışta standart oturumdaki aday manuel onaylanmadı; önceki izole manuel kabul ile son otomasyon sonucu birlikte esas alındı.

## 12. Arayüz ve yaşam döngüsü

Önceki dört satır OCR yol alanı küçük pencerede videoyu daraltıyordu; alanlar modal pencereye taşınıp tek profil satırı bırakıldı. Küçük/büyük pencere ve en-boy oranı regresyonları geçer. Bu kapanış Kaydet/İptal işlevini tamamladı. Önceki gerçek worker kabulü: analiz sırasında video değiştirme reddi, durunca video değişiminde kalibrasyon iptali, native worker hatasının UI'a taşınması, başlatma sırasında durdurma yaklaşık 4.79 sn, oturum kapatmada tüm OCR çocuklarının kapanması. Son standart uygulamada durdur/yeniden başlat/tamamlama yeniden gözlendi. Native başlatma anlık kesilmeyebilir; temizleme kooperatiftir.

## 13. Dört video nihai performansı

Kaynak: A/performance.json, son kompakt arayüzle sekiz tam görünür MainWindow/QThread/RealAnalysisService koşusu. Her koşu öncesi beş CPU/GPU örneği alındı; CPU ortalaması %20 altı, GPU medyanı en çok %10; ağır uygulama gözlenmedi. Önceden oyun/Media Player yükü kullanıcıya bildirildi; kullanıcı kapattı. Kullanıcı uygulamaları izinsiz sonlandırılmadı. Masaüstü koşusu tek ölçümdür, laboratuvar garantisi değildir. Bu kapanışın yapılandırma düzeltmeleri kare işleme algoritmasını değiştirmediği için güvenilir sonuçlar tekrar edilmedi.

| Video | Motor | Kaynak FPS | Analiz FPS | UI FPS | Kare | Analiz süresi sn* | Başlatma sn |
|---|---|---:|---:|---:|---:|---:|---:|
| turkish-test.mp4 | easy | 30.00 | 17.07 | 17.50 | 960 | 56.25 | 5.14 |
| vehicles.mp4 | easy | 25.00 | 14.28 | 14.69 | 538 | 37.68 | 2.49 |
| vehicles-2.mp4 | easy | 29.97 | 14.97 | 15.22 | 1275 | 85.15 | 2.25 |
| turkish-rear-test.mp4 | easy | 30.00 | 19.58 | 20.23 | 480 | 24.51 | 2.23 |
| turkish-test.mp4 | paddle-pilot | 30.00 | 16.81 | 17.00 | 960 | 57.10 | 3.98 |
| vehicles.mp4 | paddle-pilot | 25.00 | 13.79 | 14.03 | 538 | 39.02 | 4.08 |
| vehicles-2.mp4 | paddle-pilot | 29.97 | 14.37 | 14.53 | 1275 | 88.73 | 4.12 |
| turkish-rear-test.mp4 | paddle-pilot | 30.00 | 18.49 | 18.85 | 480 | 25.97 | 3.95 |

*Analiz süresi kare/analiz FPS formülünden türetilir; başlatma ayrı sütundur. UI süre penceresi ilk teslimden başlar, analiz ilk inference'ı içerir; UI FPS biraz yüksek olabilir. UI önizleme tamponu analizden ayrıdır. `vehicles.mp4` 3840×2160, diğerleri 1920×1080. Tüm kaynak kareler analiz edildi.

| Video | Motor | OCR çağrısı | Boş olmayan ham çıktı | Geçerli formatlı okuma* | İki oy alan aday |
|---|---|---:|---:|---:|---:|
| turkish-test.mp4 | easy | 52 | 39 | 0 | 0 |
| vehicles.mp4 | easy | 25 | 21 | 0 | 0 |
| vehicles-2.mp4 | easy | 7 | 7 | 0 | 0 |
| turkish-rear-test.mp4 | easy | 9 | 7 | 0 | 0 |
| turkish-test.mp4 | paddle-pilot | 65 | 65 | 36 | 6 |
| vehicles.mp4 | paddle-pilot | 25 | 25 | 1 | 0 |
| vehicles-2.mp4 | paddle-pilot | 6 | 6 | 0 | 0 |
| turkish-rear-test.mp4 | paddle-pilot | 10 | 9 | 5 | 1 |

*Okuma sayısıdır, benzersiz araç/plaka veya doğruluk sayısı değildir. Plaka modelinin toplam tespit/probe çağrıları ve bütün videolarda toplam benzersiz gerçek araç sayısı bu UI harness'inde ölçülmedi: N/A. Trace tracks alanı yalnız referans eşleme alt kümesidir; toplam araç sayısı diye sunulmaz.

Easy iki-oy adayı dört videoda da 0. Paddle turkish-test: 6 adaydan 1 bilinen doğru (`44 PH 009`), 0 kanıtlanmış yanlış, 5 belirsiz (`06 DHV 44`, `23 ACH 302`, `65 B 8451`, `06 EUN 527`, `34 AAS 95`). Rear: 1 bilinen doğru (`51 DP 343`), 0 kanıtlanmış yanlış, 0 belirsiz. Diğer iki video 0 aday. Toplam bilinen doğru 2, bilinen yanlış 0, belirsiz 5; bu sonuç genel yanlış oranının sıfır olduğunu kanıtlamaz. Referans eşleme önceki geometric-ground-truth.json kare/kutu çakışması ile yapılmıştır. Tam GT yok; doğruluk yüzdesi N/A. Otomatik kesin plaka oluşturma pilot politikasınca engellenir; harness'in sabit automatic_pilot_plates alanı bağımsız doğruluk ölçümü sayılmadı.

| Koşu | Ana CPU ort. % | Worker CPU ort. % | Ana RAM tepe MiB | Worker RAM tepe MiB | GPU ort. % | GPU bellek tepe MiB |
|---|---:|---:|---:|---:|---:|---:|
| turkish-test.mp4 / easy | 172.6 | 0.0 | 1783 | 0 | 30.9 | 1250 |
| vehicles.mp4 / easy | 252.9 | 0.0 | 2234 | 0 | 27.5 | 1167 |
| vehicles-2.mp4 / easy | 167.5 | 0.0 | 1860 | 0 | 33.9 | 1198 |
| turkish-rear-test.mp4 / easy | 181.0 | 0.0 | 1942 | 0 | 32.5 | 1198 |
| turkish-test.mp4 / paddle-pilot | 173.4 | 44.3 | 1996 | 324 | 31.8 | 1074 |
| vehicles.mp4 / paddle-pilot | 245.5 | 24.7 | 2417 | 323 | 32.7 | 1074 |
| vehicles-2.mp4 / paddle-pilot | 165.5 | 2.9 | 2034 | 328 | 33.1 | 1074 |
| turkish-rear-test.mp4 / paddle-pilot | 179.0 | 16.2 | 2052 | 326 | 31.9 | 1074 |

CPU %100 bir mantıksal çekirdeğe karşılık gelir, %100 aşılabilir. GPU değerleri cihaz genelidir, salt OCR maliyeti değildir. Easy için ayrı worker yok (0). Paddle model başlatması 0.35–0.56 sn; toplam uygulama başlatması tabloda yaklaşık 4 sn. Uçtan uca performans Paddle'da biraz düşüyor; doğruluk kazanımı sınırlı fakat iki okunabilir örnekte somuttur.

## 14. Otomatik testler

579 test; 579 başarılı, 0 başarısız/hata, 0 atlanan; JUnit süresi 73.35 saniye. Kanıt: C/tests-closure-final.log ve tests-closure-final.xml. Komut `python -B -m pytest -q --basetemp=<proje dışı dizin> --junitxml=<proje dışı dosya>`. 564 taban → önceki uygulama 575 → kapanış 579. Yeni dört regresyon: kalıcı yollarla yeniden açılış/default Easy, geçersiz kaydın mevcut ayarı koruması, iptalin yolları geri alması, standart DB izolasyonu. Factory, Strategy, Observer, Pipeline, hız, plaka geçmişi, OCR, LatePlateLinker, QThread, auth, kalibrasyon, radar, admin, arşiv ve raporlama paketleri kapsanır. Test silme, assertion gevşetme, skip/xfail ekleme yapılmadı.

## 15. Değişen/eklenen dosyaların tam listesi

Önceki uygulama fazında değişen mevcut dosyalar (A başlangıcı → C başlangıcı):

- `cezai/core/late_plate.py`
- `cezai/core/pipeline.py`
- `cezai/ui/analysis.py`
- `cezai/ui/archive.py`
- `cezai/ui/archive_view.py`
- `cezai/ui/main_window.py`
- `cezai/ui/radar_view.py`
- `cezai/ui/reporting.py`
- `cezai/ui/workers.py`

Önceki fazda eklenenler:

- `cezai/ui/ocr_config.py`
- `cezai/ui/plate_review.py`
- `tests/test_ocr_application.py`
- `tools/paddle_cpu/ocr.example.json`

Bu kapanışta değişenler (7):

- `cezai/ui/analysis.py`
- `cezai/ui/main_window.py`
- `cezai/ui/ocr_config.py`
- `cezai/ui/radar_view.py`
- `src/database/connection.py`
- `tests/test_ocr_application.py`
- `tools/paddle_cpu/README.md`

Bu kapanışta eklenenler (3): `docs/FINAL_OCR_APPLICATION_REPORT.md`, `docs/FINAL_OCR_CHANGE_LOG.md`, `docs/TECHNICAL_DEVELOPMENT_REPORT_016.md`. Kaynak hash envanteri Git'in untracked listesinden bağımsızdır. Daha eski ekip/OCR değişiklikleri mevcut Git durumunda ayrıca kalır; bu kapanışa mal edilmedi.

## 16. Bütünlük ve veritabanı güvenliği

C/integrity-final.json başlangıç/son SHA-256 karşılaştırmasını içerir. Model/video kapsamında 7 dosyada değişiklik yok. Gerçek cezai.db SHA-256 başlangıç ve son:

`E8085E0EF13BAF5189E3CC18DAE7679694A3D71611F5DB6CCE234C9A101C5081`

Ana .venv dosya sayısı 38532 → 38532; mevcut dosya uzunlukları aynı, paket kurulmadı. Bu metadata denetimidir, .venv içeriklerinin SHA-256 karşılaştırması değildir. Kaynaklar için “hiç değişmedi” denemez: yukarıdaki yedi dosya izin verilen kapanış düzeltmeleriyle değişti. Kaynak/video/model hash kapsamı ve gerçek DB SHA ayrı kaydedildi. Gerçek kanıt dizini için başlangıç hash manifesti yoktur; kriptografik değişmezlik iddiası kurulmaz. Kabul çıktıları yalnız Lab dizinlerine yönlendirildi.

Branch değişmedi, index boş; staging/commit/push/merge/reset/checkout yapılmadı. Başlangıçtan kirli çalışma ağacı korunuyor. Dışarıda kullanıcıya ait OCR yollarını saklayan JSON oluşturuldu; raporlara parola veya hesap bilgisi yazılmadı.

## 17. Başarılı ve başarısız deneyler

Başarılı: gerçek başlangıç hatası tekrarı, düzeltmeden sonra standart giriş, Easy stop/restart, Paddle tam video ve aday, son regresyon paketi, önceki manuel/PDF/Excel ve worker kabulü, sekiz tam video ölçümü.

Başarısız: ilk önceki UI testlerinde üç küçük pencere taşması; modal düzenlemesiyle düzeltildi. Üç yeni fixture eksikliği test kaynakları tamamlanarak giderildi; eski beklenti gevşetilmedi. A/focus-rear.log son tekrarında var olan PDF çıktı dosyasına yazma FileExistsError verdi; bu tekrar tam başarılı kabul edilmedi. Önceki rear-ui-and-lifecycle.json ve mevcut PDF/Excel kanıtı yeniden kullanıldı. Normal açılıştaki eksik Python yolu da gerçek bir başarısızlıktı, gizlenmedi.

## 18. Bilinen sınırlamalar ve kalan riskler

Video kalitesi, küçük crop, açı ve model tespiti hâlâ okuma sınırıdır. 56×14 sınırı ve deneysel küçük plaka politikası bu kapanışta değiştirilmedi; kapsamlı yeniden doğruluk araştırması yapılmadı. İki oy aynı hatayı tekrar edebilir. Paddle belirsiz sonuçları nedeniyle otomatik kesinleştirmeye uygun kabul edilmedi. Harici worker/model dosyaları kurulu ve erişilebilir kalmalıdır. Kaynak kod taşınabilir yapılandırmayı destekler; ortamın kendisi yeniden dağıtılmış değildir. Tam temiz makine, operator manuel kabulü, gerçek saha hız/doğruluk ve ceza gönderimi doğrulanmadı.

Kalan proje işleri (yalnız envanter, yeni geliştirme yapılmadı):

| İş | Durum | Dayanak / kalan iş |
|---|---|---|
| PDF/Excel son biçimlendirme | Kısmen tamamlandı | Üretim, içerik ve izin testleri var; son tasarımın ekip kabulü yok. |
| ROI durum renkleri | Kısmen tamamlandı | Radar ve hız tazeliği gösterimi var; tüm ROI durumlarının manuel kabulü yok. |
| Arşiv silme/yönetim | Bekliyor | Arşiv görüntüleme/doğrulama var; genel silme yönetimi tamamlanmış kabul edilmedi. |
| Operator manuel uçtan uca test | Bekliyor | Rol otomasyonları var; bu standart pencere kabulü operator rolüyle yapılmadı. |
| Roller için ekip kararı | Bekliyor | auth.py admin/operator izinlerini tanımlar; ekip kararına ait kabul kaydı yok. |
| README/bağımlılıklar | Kısmen tamamlandı | Harici worker README güncel; ana README ve tüm teslim belgeleri ayrıca gözden geçirilmeli. |
| Temiz makine kurulumu | Kısmen tamamlandı | Ayrı CPU ortamı çalışıyor; uygulamanın sıfırdan başka makineye kurulumu yapılmadı. |
| Git teslimi | Bekliyor | Çalışma ağacı önceden kirli; hiçbir dosya stage edilmedi, commit yok. |
| Fiziksel hız doğrulaması | Kapsam dışı / bekliyor | Kalibrasyon UI testi fiziksel saha doğrulaması değildir. |

## 19. Önerilen commit grupları

1. `feat(ocr): expose isolated Paddle CPU pilot with manual plate review` — önceki uygulama entegrasyonu ve güvenlik testleri.
2. `fix(ui): persist OCR paths and expose actionable startup failures` — FIX-PLATE-11/12, izolasyon ve dört regresyon.
3. `docs(ocr): record final application acceptance and closure evidence` — üç rapor ve worker README.

Çalışma ağacında eski ekip işleri de olduğundan bu gruplar otomatik stage listesi değildir; sahiplik incelemesi gerekir. Hiçbir commit oluşturulmadı.

## 20. Nihai kabul kararı

Standart uygulama başlangıç sorunu giderildi; gerçek arayüzde 51 DP 343 adayı ve başarılı bitiş doğrulandı. Easy varsayılan kalır. Paddle CPU oneDNN kontrollü, erken okuma açık, küçük plaka/otomatik ön işleme kapalı ve manuel inceleme zorunlu pilot olarak kullanılabilir. Bu, otomatik ceza veya genel doğruluk kabulü değildir. Paddle'ın varsayılan yapılması önerilmiyor; son karar kullanıcı onayına bırakıldı. OCR araştırması kapatıldı; kalan işler envantere devredildi.
