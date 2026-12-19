# CezAI — Final Release Change Log

**Tarih:** 11.12.2026
**Branch:** feature/frontend-oop

## RELEASE-01 — Admin erişimi

Dosyalar:
- cezai/ui/auth.py
- cezai/ui/admin_service.py
- cezai/ui/admin_view.py
- cezai/ui/demo_account.py
- cezai/ui/__main__.py

Operator erişimi kaldırıldı.
Boş veritabanı için ortak admin başlangıcı eklendi.
Parola bcrypt doğrulayıcısı olarak saklandı.
Mevcut veritabanındaki hesapların açılışta otomatik
silinmemesi ve değiştirilmemesi korundu.

## RELEASE-02 — Radar durumları

Dosyalar:
- cezai/ui/vehicle_status.py
- cezai/ui/radar_view.py
- cezai/ui/workers.py
- cezai/ui/analysis.py
- cezai/core/pipeline.py

Araç durum renkleri:

- Gri: ROI dışında.
- Sarı: Geçerli güncel hız ölçümü yok.
- Yeşil: Hız sınırına uygun.
- Turuncu: Limit aşılmış ancak ceza eşiği altında.
- Kırmızı: Strategy sonucuna göre cezaya tabi.

ROI gösterme ve alan içi görünüm yalnız
görsel katmanı etkiler.

Analiz sırasında ROI kontrollerinin kullanılabilmesi
ve durdurulan önizlemenin FPS davranışı düzeltildi.

## RELEASE-03 — Arşiv yönetimi

Dosyalar:
- cezai/ui/archive.py
- cezai/ui/archive_view.py
- cezai/ui/activity.py

Seçili kayıtları ve tüm arşivi silme desteği eklendi.
Kullanıcı onayları ve işlem çakışması kontrolleri uygulandı.
Veritabanı işlemi tamamlandıktan sonra güvenli ve
paylaşılmayan kanıt dosyalarının temizlenmesi sağlandı.

## RELEASE-04 — Raporlama

Dosyalar:
- cezai/ui/reporting.py
- src/reports/formatting.py
- src/reports/pdf_generator.py
- src/reports/excel_exporter.py

Türkçe sayı, tarih ve para gösterimi iyileştirildi.
Kanıt görsellerinin en-boy oranı korundu.
Yatay ve dikey PDF örnekleri görsel olarak incelendi.
PDF ve Excel arayüz dışa aktarma testi yapıldı.

## RELEASE-05 — Yerel veri temizliği

Uygulama kapatıldı.
Veritabanı ve kanıt dosyaları harici konuma yedeklendi.
Eski ihlal, araç, video ve kullanıcı kayıtları temizlendi.
Tek ortak admin oluşturuldu.
Sistem ayarları korundu.

67 kanıt dosyası temizlendi.
68 dosya yedeklendi.
Yeni admin girişi doğrulandı.

Temizlik aracı yerel laboratuvar aracıdır;
standart uygulama açılışına dahil edilmemiştir.

## RELEASE-06 — PaddleOCR dağıtımı

Dosyalar:
- tools/paddle_cpu/setup_worker.py
- tools/paddle_cpu/requirements.lock
- tools/paddle_cpu/model-manifest.json
- tools/paddle_cpu/setup_paddle.ps1

Hash doğrulamalı bağımlılık ve model hazırlığı uygulandı.
Ayrı CPU ortamı yeniden kuruldu.
Worker başlangıcı ve bağımlılıklar doğrulandı.
Otomatik OCR yol kaydı eklendi.

## RELEASE-07 — Tek tıkla başlatma

Yeni dosyalar:
- start.bat
- tools/setup.ps1

Ana ortam ve model hazırlığı otomatikleştirildi.
Paddle kurulum betiği ana kuruluma bağlandı.
Başarılı kurulum işareti .venv içinde tutuldu.
Sonraki açılışlarda kurulumun atlanması sağlandı.
Onarım parametresi eklendi.

İlk ve ikinci açılış geliştirme bilgisayarında
doğrulandı.

## RELEASE-08 — Teslim dokümantasyonu

- README.md
- docs/FINAL_RELEASE_REPORT.md
- docs/FINAL_RELEASE_CHANGE_LOG.md
- docs/TECHNICAL_DEVELOPMENT_REPORT_017.md

Kurulum, kullanım, mimari, doğrulama sonuçları
ve bilinen sınırlamalar belgelendi.

## Koruma ilkeleri

Ekip modelleri ve kaynak videolar değiştirilmemelidir.
Kişisel veriler ve yerel çalışma çıktıları paylaşılmaz.
Fiziksel doğruluk ve gerçek zamanlı çalışma konusunda
doğrulanmamış başarı iddiasında bulunulmaz.
