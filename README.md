# CezAI Simplified

Python 3.12 / PyQt6 ile kayıtlı trafik videolarında araç takibi, kalibrasyon,
tahmini hız, proje ceza politikası, ihlal arşivi ve PDF/Excel gösterimi sunan
üniversite projesidir. Resmî radar/ceza sistemi değildir. Fiziksel saha hız
doğruluğu doğrulanmadı; bütün videolarda gerçek zamanlı FPS garanti edilmez.

## Hızlı Başlangıç

Gereksinimler:
- Windows x64
- Python 3.12 x64 ve Python Launcher
- İlk kurulum için internet bağlantısı
- Yeterli boş disk alanı

Temiz bir proje klasöründe `start.bat` dosyasına çift tıklayın. İlk açılışta
tek bir `.venv` ortamı oluşturulur. Kurulum bağımlılıkları yükler, araç YOLO
ağırlığını ve EasyOCR modellerini hazırlar. Ekip plaka modeli projeyle gelir.
Plaka okuma için yalnız EasyOCR kullanılır. Motor veya profil seçimi gerekmez.

Mevcut bir çalışma klasöründe deneme yapacaksanız önce aşağıdaki izole
veritabanı ve kanıt yollarını ayarlayın. Eski sürümün veritabanını kullanmayın.

Uyumlu NVIDIA sürücüsü varsa CUDA, aksi durumda CPU
sürümü tercih edilir.

Sonraki açılışlarda ortam ve gerekli modeller mevcutsa kurulum atlanır.

Kurulum kontrollerini tekrarlamak için:
    .\start.bat --repair

Onarım modu kurulum kontrollerini tekrarlar ve veritabanını silmez.
Yerel demo için aşağıdaki ortak admin bilgilerini kullanın.
Bu sürümün temiz makine kurulumu ve çevrimdışı analizi henüz doğrulanmadı.

## Alternatif manuel kurulum (Windows x64, Python 3.12)

Proje kökünde PowerShell:

```powershell
py -3.12 -m venv .venv
# CPU seçeneği:
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Test bağımlılıkları:
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

NVIDIA GPU için CPU komutu yerine sürücü uyumluluğunu kontrol ederek:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

İki PyTorch komutundan yalnız uygun olanını kullanın. Araç tespiti ve EasyOCR,
CUDA kullanılabiliyorsa GPU üzerinde çalışır. CPU paketiyle CPU kullanılır.
[PyTorch sürüm tablosu](https://pytorch.org/get-started/previous-versions/#v2110)
kurulum seçeneklerini listeler. `requirements.txt` doğrudan bağımlılıkların sürümlerini sabitler.

## Model ve video hazırlığı

- `models/plate_best.pt` ekip plaka modelidir; Git **takip eder**. `*.pt` ignore
  kuralı mevcut dosyayı takipten çıkarmaz. Ağırlığı değiştirmeyin.
- `models/yolov8n.pt` Git ile dağıtılmaz. Başlatıcı eksikse indirir.
  Manuel kurulumda [YOLOv8](https://docs.ultralytics.com/models/yolov8/) ağırlığını
  bu konuma yerleştirin.
- EasyOCR yerel `craft_mlt_25k.pth` ve `english_g2.pth` modellerini ister.
  Manuel hazırlık için `.\.venv\Scripts\python.exe -c "import easyocr; easyocr.Reader(['en'], gpu=False)"` kullanın.
  Kaynak [resmî EasyOCR](https://github.com/JaidedAI/EasyOCR) indirmesidir.
  Normal analiz indirmeyi kapatır. Varsayılan `%USERPROFILE%/.EasyOCR/model`;
  `EASYOCR_MODULE_PATH` cache üst dizinini değiştirebilir.
- Videolar Git'e dahil değildir; lisansını kontrol ettiğiniz dosyaları `videos/`
  altına koyun veya arayüzden seçin. Dört yerel test videosu: vehicles.mp4,
  vehicles-2.mp4, turkish-test.mp4, turkish-rear-test.mp4.
- PDF Unicode TTF ister: Windows Arial, Linux DejaVu/Liberation veya
  `CEZAI_REPORT_FONT` ile belirtilen TTF kullanılır.

## Başlatma ve ortak admin

```powershell
.\.venv\Scripts\python.exe -m cezai.ui
```

Yerel demo kullanıcı adı **admin**, şifre **cezai**. Bu herkese açık hesap üretim ortamına uygun değildir.
Standart başlangıç yalnızca boş kullanıcı tablosuna bir admin ekler. Parola bcrypt ile doğrulanır.
Var olan hesaplar ve değiştirilmiş parolalar korunur. Yeni kurulumlar varsayılan parolayla başlar.

İzole deneme için proje kökünde yeni bir PowerShell penceresi açın.
Aşağıdaki komutlar her çalıştırmada farklı bir veri dizini seçer.

```powershell
$root = Join-Path $env:TEMP ("CezAI-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $root | Out-Null
$env:CEZAI_DATABASE_URL = "sqlite:///" + (Join-Path $root "acceptance.db").Replace("\", "/")
$env:CEZAI_EVIDENCE_ROOT = Join-Path $root "evidence"
.\start.bat
```

Bu ayarlar ilgili PowerShell penceresinde geçerlidir. Normal açılışta
`cezai.db` ve `evidence/` kullanılır. Eski kayıtlar otomatik dönüştürülmez.

## Kullanım

1. Admin ile girin. Ayarlarda limitleri ve proje ceza kademelerini kontrol edip
   kaydedin; bunlar güncel yasal tarife iddiası değildir.
2. Radar ekranında **Video seç** düğmesiyle dosyayı açın.
3. Dört kalibrasyon noktasını sol üst, sağ üst, sağ alt, sol alt sırasıyla seçin.
   Gerçekte dikdörtgen olan düz bir yol bölgesi kullanın. **AI Öner** yalnızca geometri önerir.
   Genişlik ve uzunluğu kaynağıyla girin veya **Mesafe ekle** ile dörtgen içinde
   aynı düzlemde iki nokta seçin. Farklı yönlerde yeterli mesafe girildiğinde
   iki boyut hesaplanır. Mesafeleri düzenleyebilir veya silerek manuel girişe dönebilirsiniz.
   Tahmin içeren çözümler yalnızca kayıtsız önizleme sağlar. Eksik veya çelişkili
   ölçülerle analiz başlamaz. Video değişince kalibrasyon geçersiz olur.
   Doğrulama kullanıcı beyanına ve tutarlılık kontrolüne dayanır, sertifika değildir.
4. Kalibrasyonu uygulayıp **Analizi başlat** düğmesine basın. Analiz ayrı bir
   QThread üzerinde çalışır. İhlal anında yeterli oy almamış plakalar boş kalır.
   Daha sonra okunan plakalar önceki ihlallere otomatik eklenmez.
5. Gri alan dışı; sarı güncel geçerli ölçüm yok; yeşil sınıra uygun; turuncu limit
   aşımı fakat ceza eşiği altı; kırmızı mevcut Strategy'ye göre cezaya tabi durumdur.
   Plaka okumak rengi değiştirmez. Alan göster/gizle ve sadece alan içi seçenekleri
   yalnız görseldir; detector, tracker, OCR ve kayıtları filtrelemez.
6. Arşivde plaka/tarih filtresi ve büyük kanıt görüntüsü kullanın. Seçilileri sil
   onay ister; tüm arşiv temizliği ikinci açık onay ister. Analiz/rapor sırasında
   silme reddedilir. DB commit sonrası paylaşılmayan güvenli kanıtlar temizlenir.
   Dosya temizleme hatası DB silmesini geri almaz ve açıkça bildirilir.
7. PDF tek kaydı, Excel filtreli bütün kayıtları aktarır; Excel'e 500 sınırı
   uygulanmaz. Raporlar eğitim/simülasyon çıktısıdır.

## Mimari

| Konum | Sorumluluk |
|---|---|
| `cezai/core/` | VehicleFactory, araçlar, VideoPipeline, PlateHistory |
| `cezai/penalty/` | PenaltyPolicy / HighwayPenaltyStrategy |
| `cezai/vision/` | YOLO, ByteTrack, homografi, hız güncelliği, PlateReader ve EasyOCR |
| `cezai/events/` | Observer / Qt köprüsü |
| `cezai/ui/` | Designer .ui, servisler, login, radar, kalibrasyon, arşiv, raporlar |
| `src/database/` | SQLAlchemy ORM/repository ve bcrypt; SQLite şeması |
| `src/reports/` | fpdf2 / openpyxl üreticileri |
| `tests/`, `tools/`, `docs/` | Regresyon, hazırlık araçları, teknik/FIX belgeleri |

Factory araç sınıfını seçer. Strategy ceza politikasını uygular.
Observer kayıt ve UI bildirimini taşır. Pipeline kareleri sırayla işler, eski veya
geçersiz hızı cezaya uygun saymaz. QThread/Signal-Slot UI'ı ayırır; sınırlı preview
tamponu analiz karelerini atlamaz. Kanıt hedef araç vurgusunu korur. UI ROI ve
durumları yalnız bounded preview üzerinde çizer.

## Test ve teslim sınırı

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q
```

İzole DB ve offscreen Qt testleri, gerçek arayüz ve donanım doğrulamasından ayrıdır.
`docs/` altındaki teknik raporlar önceki sürüme aittir. Düşük çözünürlük, eksik
model, OCR hatası ve ölçülmemiş fiziksel alan sonuçları etkileyebilir.

GitHub'a DB/yan dosyalar, video, kanıt, yerel ayar, parola, cache, venv, log ve
yerel rapor çıktısı göndermeyin. Takip edilen plate_best.pt ve ekip tasarım
belgeleri korunmalıdır; ignore takip edilen dosyaları kaldırmaz.
