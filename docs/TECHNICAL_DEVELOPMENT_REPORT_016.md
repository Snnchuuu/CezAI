# CezAI — Teknik Geliştirme Raporu 016

## OCR Uygulama Entegrasyonu, Final Kabul Testleri ve Plaka Geliştirme Kapanışı

**Tarih:** 11.12.2026 · **Branch:** feature/frontend-oop

## Amaç ve başlangıç

Kullanım limiti nedeniyle kesilen uygulama kabulünü tamamlamak, normal Paddle başlangıç arızasını kanıtlamak ve OCR aşamasını kapatmak. Önceki 564 taban testi, CPU pilot entegrasyonu, iki oy, manuel aday ve sekiz video ölçümü korunmuştur. Son UI düzeninden sonraki güvenilir 575-test/sekiz-koşu kanıtı yeniden kullanılmıştır; bütün araştırma baştan yapılmadı.

## Gerçek uygulama hatası ve son düzeltmeler

Normal girişte harici Python yolu yokken `OCRConfiguration.validate` ValueError üretiyordu. Kabul betiği yolları doldurduğu için farkı gizliyordu; genel DB alarmı kök neden değildi. FIX-PLATE-11 gerçek hata görünürlüğü ve standart girişte DB/kanıt izolasyonu; FIX-PLATE-12 atomik yerel ayar kaydı ve yeniden açılış yüklemesidir. Kaydet/İptal davranışı tamamlandı, motor tercihi kalıcı yapılmadı. Kullanıcıya özel yol kaynakta yoktur. Kaynak/satır/test ayrıntıları FINAL_OCR_CHANGE_LOG.md içindedir.

## Son motor ve normal kabul durumu

EasyOCR varsayılan ve çalışır. PaddleOCR 3.3.2, Paddle 3.2.2 CPU oneDNN ayrı ortamda çalışır. Erken okuma açık; küçük plaka ve deneysel ön işleme kapalı; 0.4/0.3 eşikleri ve iki ayrı kare korunur. Standart uygulama, gerçek kullanıcı girişi, video seçimi, kalibrasyon, Easy başlat/durdur/yeniden başlat ve Paddle tamamlanma akışını geçti. Gerçek OCR dışarıdan enjekte edilmedi. Son ekranda `Aday: 51 DP 343 · MANUEL` ve 479. kare/başarılı bitiş görüldü.

## Plaka, manuel doğrulama ve ihlal bağlantısı

Önceki ham gerçek servis kanıtı: kare140 `51DP 343` confidence0.901502490, 81×22; kare145 aynı metin confidence0.957935929, 82×24; iki oy. Son normal UI aynı adayı gösterir; normal UI ham confidence loglamadığı için önceki ham izle yeni ekran birbirine karıştırılmaz. Aday kesin plaka değildir. Önceki izole manuel kabulde aynı tek ihlale bağlanmış, ceza/hız/tarih/kanıt korunmuş; pending PDF engellenmiş, manuel onaylı PDF/Excel üretilmiştir. O testte ihlal için hız simüle edilmiştir; fiziksel ölçüm kabulü değildir. Yanlış video/araç, çelişki ve yetki regresyonları son pakette korunur.

## Arayüz ve performans

Yol alanlarının önceki küçük pencere taşması modal pencereyle giderilmişti. Bu kapanış kalıcı Kaydet/İptal ekler; yeni tasarım yapılmadı. Sekiz görünür tam koşuda tüm kareler işlendi: Easy analiz FPS front17.07/vehicles14.28/vehicles-2 14.97/rear19.58; Paddle16.81/13.79/14.37/18.49. UI ve kaynak FPS ayrı ayrıntılı tabloda bulunur. Paddle başlatma yaklaşık4 sn, ayrı worker tepe RAM324–328 MiB. Temiz ön yük örnekleri mevcut; son standart fonksiyonel rear koşusu15.90 analiz/16.00 UI'dır, ayrı gözlemdir. Saha kalibrasyonu veya gerçek hız doğruluğu ölçülmedi.

Paddle yedi iki-oy adayı üretti: bilinen doğru2 (`44 PH 009`, `51 DP 343`), kanıtlanmış yanlış0, belirsiz5. Easy iki-oy aday0. Tam ground truth yok; genel doğruluk yüzdesi hesaplanamaz. İki doğru örnek Paddle'ı otomatik kesinleştirme için yeterli kılmaz.

## Testler ve dosya kapsamı

564 taban → önceki uygulama575 → kapanış579. 579 test; 579 başarılı, 0 başarısız/hata, 0 atlanan; JUnit süresi 73.35 saniye. Yeni dört test kalıcılık, geçersiz kayıt, İptal ve standart DB izolasyonudur. Testler atlanmadı veya gevşetilmedi. Önceki uygulama manifestinde9 değiştirilmiş ve4 eklenmiş dosya bulunur. Bu kapanışta7 mevcut dosya değişti,3 rapor eklendi. Tam dosya listesi ana rapordadır. Ekip DB bağlantısına geriye uyumlu tek yapılandırma noktası eklendi; şema, YOLO/model/hız algoritması değişmedi.

## Başarılı / başarısız çalışmalar ve bütünlük

Gerçek hata önce tekrarlandı, sonra standart UI ile düzeltme doğrulandı. Eski UI taşması ve yeni fixture eksikleri giderildi. Son focus tekrarının mevcut PDF dosyasına yazma FileExistsError sonucu tam başarı sayılmadı; önceki geçerli manuel kanıt kullanıldı. Gerçek DB SHA-256 aynı,7 model/video hash'i aynı; ana .venv38532 dosya ve uzunlukları aynı (paket kurulmadı; metadata denetimi). Git index boş, branch aynı, çalışma ağacı önceden kirli. Commit/staging/push/merge yapılmadı. Kanıt kökleri: `<EXTERNAL_LAB_ROOT>/AppAcceptance-20261210-233816/` (A), `<EXTERNAL_LAB_ROOT>/Closure-20261211-202258/` (C). Bunlar proje dışındadır. Dosya adları aşağıda bu köklere göredir.

## Sonraki aşamaya devredilen işler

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

## Nihai durum

OCR uygulama bağlantısı güvenli manuel pilot olarak kapatıldı. Normal başlangıç ve gerçek plaka hücresi doğrulandı. Easy varsayılan korunur; Paddle'ın varsayılan yapılması ve otomatik ceza kabulü verilmedi. Harici ortam taşınması, operator manuel kabulü, temiz makine ve fiziksel hız doğrulaması kalan risklerdir. Yeni OCR araştırması başlatılmayacak. Önerilen commit grupları: `feat(ocr): expose isolated Paddle CPU pilot with manual plate review`, `fix(ui): persist OCR paths and expose actionable startup failures`, `docs(ocr): record final application acceptance and closure evidence`. Son kullanıcı onayı beklenir.
