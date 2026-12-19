# CezAI — Final OCR Değişiklik Kaydı

11.12.2026 · `feature/frontend-oop`

## Önceki aşama — yeniden uygulanmadı

FIX-PLATE-01/02: OCR bütçesi ve hızdan bağımsız plaka sürekliliği; 03: ülke/format güvenliği; 04: izole CPU Strategy/worker; 05: opt-in küçük crop; 06: uzaklaşan araç için sınırlı erken deneme; 07: mevcut ihlale atomik geç bağlantı. Bunlar önceki FINAL_PLATE_INTEGRATION_REPORT.md kapsamındadır. Bu kapanışta eşik veya algoritma değişmedi.

Önceki uygulama entegrasyonu: FIX-PLATE-08 motor/profil seçimi ve kompakt yol penceresi; 09 manuel aday/izinli arşiv bağlantısı/rapor blokajı; 10 hazırlanan worker sahipliği ve finally temizliği. Sorumluluklar UI, pipeline, LatePlateLinker ve raporlama sınırlarında tutuldu. Önceki faz dosyaları ana rapor bölüm 15'tedir. Önceki son test 575 başarılı; sekiz video koşusu tamamlandı. Bu tarihsel kayıt yeni FIX olarak numaralanmadı.

## Bu kapanış — gerçek hata düzeltmeleri

### FIX-PLATE-11 — Standart giriş izolasyonu ve gerçek hata görünürlüğü

- Tarih: 11.12.2026.
- Branch: feature/frontend-oop.
- Değiştirilen dosya / güncel satırlar: src/database/connection.py:1–7; cezai/ui/analysis.py:164–173; cezai/ui/main_window.py:401–407.
- Sorumluluk alanı: DB bağlantısı, analiz kaynakları ve UI hata aktarımı.
- Sınıf/metot: RealAnalysisService.__init__, MainWindow._on_error; modül DATABASE_URL.
- Önceki davranış ve sorun: Genel alarm DB arızası izlenimi veriyor, standart girişin izolasyonu yoktu.
- Gerekçe: yalnız kabul betiğinde çalışan yapılandırmayı normal giriş noktasında da güvenilir kılmak; gerçek hatayı gizlememek.
- Uygulanan çözüm / yeni davranış: Gerçek traceback loglanır, message alarmda görünür; DB/evidence kökleri isteğe bağlı ortam değişkeninden okunur.
- Geriye uyumluluk ve ekip kodu etkisi: Varsayılan sqlite:///cezai.db ve proje evidence korunur. Ekip DB dosyasına tek yapılandırma eklemesi zorunluydu; şema/repository sözleşmesi değişmedi.
- İlgili test/kanıt: test_standard_entrypoint_database_can_be_isolated; normal-start-failure.png; gerçek standart pencere kabulü. Son tam paket: 579 test; 579 başarılı, 0 başarısız/hata, 0 atlanan; JUnit süresi 73.35 saniye.
- Sınırlamalar: İzolasyon değişkeni uygulama başlatılmadan ayarlanmalıdır.
- Önerilen commit: `fix(app): isolate acceptance storage and show OCR startup cause`.

### FIX-PLATE-12 — OCR yollarının normal açılışa taşınması

- Tarih: 11.12.2026.
- Branch: feature/frontend-oop.
- Değiştirilen dosya / güncel satırlar: cezai/ui/ocr_config.py:20–69; cezai/ui/radar_view.py:48–75,134–146.
- Sorumluluk alanı: Kullanıcı OCR yapılandırması ve yol penceresi.
- Sınıf/metot: OCRConfiguration.config_path/from_environment/save_paths, RadarView._open_ocr_paths; dialog Save callback.
- Önceki davranış ve sorun: Test betiği yolları sağlıyor, normal kullanıcı oturumu boş yollarla Paddle başlatamıyordu.
- Gerekçe: yalnız kabul betiğinde çalışan yapılandırmayı normal giriş noktasında da güvenilir kılmak; gerçek hatayı gizlememek.
- Uygulanan çözüm / yeni davranış: Varsayılan yerel JSON, açık dosya/env önceliği, doğrulamalı atomik Kaydet ve alanları geri alan İptal eklendi. Motor kaydedilmez.
- Geriye uyumluluk ve ekip kodu etkisi: Easy varsayılan korunur; var olan açık JSON/env arayüzleri çalışır. Ekip vision/model dosyalarına bu kapanışta müdahale gerekmedi.
- İlgili test/kanıt: test_saved_paths_survive_normal_restart_without_engine_switch; test_invalid_save_keeps_existing_configuration; test_cancelled_path_dialog_restores_current_paths; normal-paddle-completed.png. Son tam paket: 579 test; 579 başarılı, 0 başarısız/hata, 0 atlanan; JUnit süresi 73.35 saniye.
- Sınırlamalar: Harici Python/model taşınırsa kullanıcı yolları güncellemelidir. Dosya varlığı modelin her sürümle uyumunu garanti etmez.
- Önerilen commit: `fix(ui): persist validated OCR paths without changing default engine`.

## Test ve belge kategorisi

tests/test_ocr_application.py:103–163 içinde dört kapanış regresyonu; eski testler korundu. tools/paddle_cpu/README.md standart açılış, yollar, izolasyon ve manuel pilot kullanımını açıklar. Üç kapanış belgesi eklendi. Bunlar ayrı hata numarası gerektirmeyen doğrulama/belgelemedir.

## Kabul ve güvenlik

Standart uygulamada Easy durdur/yeniden başlat ve Paddle tam koşu geçti. `51 DP 343` yalnız aday olarak gösterildi. Gerçek DB SHA aynı; 7 model/video değişmedi; .venv kurulumu yapılmadı. Kanıt kökleri: `<EXTERNAL_LAB_ROOT>/AppAcceptance-20261210-233816/` (A), `<EXTERNAL_LAB_ROOT>/Closure-20261211-202258/` (C). Bunlar proje dışındadır. Dosya adları aşağıda bu köklere göredir. Ayrıntılı sonuç, dosya listesi ve kalan işler FINAL_OCR_APPLICATION_REPORT.md içindedir. Commit/staging/push/merge yok; varsayılan Easy. Yeni OCR araştırması başlatılmayacak.
