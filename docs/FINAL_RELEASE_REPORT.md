# CezAI — Final Release Report

**Tarih:** 11.12.2026
**Branch:** feature/frontend-oop
**Durum:** Yerel teslim doğrulamaları başarılı.

## 1. Proje kapsamı

CezAI, Python 3.12 ve PyQt6 tabanlı üniversite projesidir.
Kayıtlı trafik videolarında araç tespiti, takibi, tahmini hız
ölçümü, ceza politikası, plaka okuma, ihlal arşivi ve
PDF/Excel raporlama sunar.

Resmî trafik denetim veya ceza sistemi değildir.

## 2. Nihai mimari

- VehicleFactory ve araç sınıfları.
- Ceza politikası için Strategy.
- EasyOCR ve PaddleOCR için OCR Strategy.
- Observer ve Qt olay köprüsü.
- VideoPipeline ve plaka geçmişi.
- QThread ve Signal-Slot.
- SQLAlchemy ORM ve Repository.
- PyQt6 masaüstü arayüzü.
- Admin yetkilendirme ve bcrypt doğrulaması.

## 3. Nihai uygulama özellikleri

- Yalnız admin erişimi.
- Boş veritabanında ortak demo admin hesabı.
- Dört noktalı perspektif kalibrasyonu.
- Gerçek video analizi.
- Beş renkli araç durum gösterimi.
- ROI gösterme, gizleme ve alan içi görünüm.
- Dinamik hız limitleri ve ceza politikası.
- İhlal arşivi ve kanıt görüntüleri.
- Seçili veya tüm ihlalleri güvenli silme.
- Türkçe PDF ve Excel raporları.
- EasyOCR ve ayrı CPU PaddleOCR motoru.
- Manuel plaka adayı doğrulama.
- Tek tıkla kurulum ve başlatma.

## 4. Otomatik testler

Kayıtlı final doğrulaması:

- Toplam: 602
- Başarısız: 0
- Hata: 0
- Atlanan: 0
- Süre: 91.683 saniye

Admin parola hash'i değiştirildikten sonra yapılan
ek regresyon çalışmasında da 602 test başarılıdır.
Bu çalışmanın süresi 80.21 saniyedir.

## 5. Gerçek arayüz kabul testi

Standart uygulama giriş noktası ve izole SQLite
veritabanı kullanılmıştır.

Video: turkish-rear-test.mp4
Kaynak FPS: 30
Durdurma anındaki analiz FPS: 16.46
Durdurma anındaki önizleme FPS: 18.57
Durdurulan kare: 383

ROI gösterme, gizleme ve alan içi görünüm doğrulanmıştır.
Bir ihlal kaydı oluşturulmuştur.
PDF ve Excel arayüz üzerinden dışa aktarılmıştır.

Kalibrasyon boyutları 20 ve 100 olarak kullanılmıştır.
Fiziksel saha kalibrasyonu doğrulanmamıştır.

Arayüz üzerinden ihlal silme kabul testi kullanıcı
onayı beklediği için tamamlanmamıştır.
Silme davranışı otomatik testlerle kapsanmaktadır.

## 6. CPU doğrulaması

CPU smoke testi başarılıdır.
Altı araç tespiti elde edilmiştir.
EasyOCR oluşturulmuş ve boş görüntü okuması yapılmıştır.
Test süresi yaklaşık 5.26 saniyedir.

## 7. OCR ortamları

EasyOCR varsayılan motordur.

PaddleOCR ayrı CPU ortamında kurulmuştur:

- PaddleOCR 3.3.2
- PaddlePaddle 3.2.2
- oneDNN aktif
- Dört CPU thread
- PyTorch izolasyonu başarılı
- Bağımlılık hatası yok
- Model başlatma süresi yaklaşık 0.71 saniye

Paddle model dosyaları SHA256 ile doğrulanmıştır.
Worker başlangıç testi başarılıdır.

Plaka doğruluğu için genel başarı yüzdesi verilmez.
Belirsiz adaylar manuel doğrulama gerektirir.

## 8. Veritabanı teslim temizliği

Temizlik öncesi:

- 67 ihlal
- 67 araç
- 15 video kaydı
- 2 kullanıcı

Temizlik sonrası:

- 0 ihlal
- 0 araç
- 0 video kaydı
- 1 ortak admin

67 ilişkili kanıt görüntüsü temizlenmiştir.
68 dosyalık harici yedek oluşturulmuştur.
Sistem ayarları korunmuştur.
Temizlik uyarısı oluşmamıştır.

Yeni ortak admin ile yerel uygulamaya giriş
geliştirici tarafından doğrulanmıştır.

Açık parola kaynak kodda veya bu raporda tutulmaz.

## 9. Kurulum ve başlatma

Windows x64 ve Python 3.12 hedeflenmiştir.

start.bat ana giriş noktasıdır.
tools/setup.ps1 ana ortamı hazırlar.
tools/paddle_cpu/setup_paddle.ps1 ayrı OCR ortamını hazırlar.

Geliştirme bilgisayarında:

- Ana kurulum betiği başarılı.
- Paddle kurulum betiği başarılı.
- İlk start.bat çalıştırması başarılı.
- İkinci çalıştırmada kurulum atlanmıştır.
- CUDA 12.8 desteği korunmuştur.

Onarım modu kurulum kontrollerini tekrar çalıştırır.

## 10. Bilinen sınırlamalar

- Başka temiz bilgisayarda uçtan uca kurulum doğrulanmadı.
- Tam çevrimdışı analiz doğrulanmadı.
- Otomatik CPU/CUDA kurulum seçiminin bütün donanımlardaki
  davranışı doğrulanmadı.
- Bozuk Paddle ortamı otomatik silinip yeniden kurulmaz.
- Fiziksel hız doğruluğu doğrulanmadı.
- Bütün videolarda gerçek zamanlı FPS garanti edilmez.
- OCR kesin doğruluk garantisi vermez.
- Ortak admin yalnız yerel üniversite demosu içindir.
- Arayüz üzerinden silme kabul testi tamamlanmadı.

## 11. Teslim sınırı

Yerel veritabanı, kanıtlar, videolar, sanal ortamlar,
kişisel yollar, açık parolalar ve geçici test çıktıları
GitHub teslimine dahil edilmemelidir.

Ekip tarafından eğitilmiş plate_best.pt korunmalıdır.

Nihai Git güvenlik taraması, regresyon testi,
commit ve push bu rapor hazırlanırken beklemektedir.
