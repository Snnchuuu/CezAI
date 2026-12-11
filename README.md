# CezAI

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

Projeyi indirdikten sonra start.bat dosyasına çift tıklayın.

İlk açılışta gerekli Python ortamları, kütüphaneler,
YOLO, EasyOCR ve PaddleOCR modelleri otomatik hazırlanır.

Uyumlu NVIDIA sürücüsü varsa CUDA, aksi durumda CPU
sürümü tercih edilir.

Sonraki açılışlarda kurulum adımları atlanır.

Kurulum kontrollerini tekrarlamak için:
    .\start.bat --repair

Onarım modu veritabanını silmez. Bozuk Paddle ortamını
otomatik olarak silip yeniden oluşturmaz.

Ortak admin bilgileri ekip içinde ayrıca paylaşılır.
EasyOCR varsayılandır. PaddleOCR arayüzden seçilebilir.

Başlatıcı geliştirme bilgisayarında doğrulanmıştır.
Başka bir temiz bilgisayarda kurulum ve tam çevrimdışı
analiz henüz doğrulanmamıştır.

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

İki PyTorch komutundan yalnız uygun olanını kullanın. Detector ve EasyOCR CUDA
kullanılabilirliğini otomatik seçer; CPU-only PyTorch CPU yolunu seçer. Ayrı Paddle
worker daima CPU'dur. Komutlar [resmî sürüm tablosuna](https://pytorch.org/get-started/previous-versions/#v2110)
dayanır. requirements doğrudan bağımlılıkları doğrulanan sürümlere pinler; tam
transitif hash kilidi değildir. Başka temiz makine kurulumu henüz doğrulanmadı.
Geçici video indirme araçları ve Paddle zorunlu bağımlılık değildir.

## Model ve video hazırlığı

- `models/plate_best.pt` ekip plaka modelidir; Git **takip eder**. `*.pt` ignore
  kuralı mevcut dosyayı takipten çıkarmaz. Ağırlığı değiştirmeyin.
- `models/yolov8n.pt` ayrıca hazırlanmalı; takip edilmez. Resmî
  [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/) ağırlığı için
  kontrollü hazırlık adımında `python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"`
  çalıştırıp indirilen dosyayı `models/` altına koyabilirsiniz. Uygulama eksik
  ağırlığın analiz sırasında otomatik indirilmesine güvenmez.
- EasyOCR yerel `craft_mlt_25k.pth` ve `english_g2.pth` modellerini ister.
  Ayrı hazırlık: `python -c "import easyocr; easyocr.Reader(['en'], gpu=False)"`.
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

Standart giriş noktası yeni ve boş SQLite DB'de tek ortak admin'i otomatik,
idempotent oluşturur. Kaynak yalnız bcrypt doğrulayıcısı içerir. Hesap bilgileri
ekip içinde ayrı paylaşılır; açık parola depoda bulunmaz. Var olan hesapların
parolaları açılışta değiştirilmez. Eski operator girişleri kapalıdır; yalnız admin
aktiftir. Normal açılışta ilk admin oluşturma ekranı gerekmez.

Tek ortak hesap yalnız **yerel üniversite demosuna** özeldir; üretim güvenliği,
kişiye özel audit veya internete açık kullanım uygunluğu iddia edilmez. Ayarlarda
parola değişirse yeni DB'lerin başlangıç hash'i otomatik değişmez; ekip paylaşımı
ayrıca yönetilmelidir. Mevcut DB'deki eski hesaplar başlangıçta otomatik silinmez.

İzole kabul için uygulama açılmadan önce:

```powershell
$env:CEZAI_DATABASE_URL = 'sqlite:///C:/CezAI-Test/acceptance.db'
$env:CEZAI_EVIDENCE_ROOT = 'C:/CezAI-Test/evidence'
```

Üst dizini önceden oluşturun. Değişkenler yoksa `cezai.db` ve `evidence/`
kullanılır; Git'e gönderilmez. Veri temizliği öncesi uygulamayı kapatıp yedek alın.

## Kullanım

1. Admin ile girin. Ayarlarda limitleri ve proje ceza kademelerini kontrol edip
   kaydedin; bunlar güncel yasal tarife iddiası değildir.
2. Radar ekranında **Gerçek analiz** ve video seçin. Demo ayrı sentetik akıştır.
3. Dört kalibrasyon noktasını sol üst, sağ üst, sağ alt, sol alt sırasıyla seçin.
   Gerçek ölçülmüş alan genişliği/uzunluğu olmadan fiziksel hız doğruluğunu kabul
   etmeyin. Video değişince kalibrasyon geçersiz olur.
4. EasyOCR varsayılandır. Başlat/durdur QThread üzerinden yürür.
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

## İsteğe bağlı PaddleOCR

start.bat Paddle ortamını otomatik hazırlar. Manuel kurulumda Paddle olmadan EasyOCR ile uygulama açılır. Ayrı CPU ortamı ve hash doğrulamalı
yerel Latin model için [worker kurulumu](tools/paddle_cpu/README.md) izlenmelidir;
ana `.venv` içine Paddle kurmayın. Radar **OCR yolları…** penceresinde Python/model
dizinini Kaydet ile seçin. Yollar `%LOCALAPPDATA%/CezAI/ocr.json` altında saklanır;
motor tercihi saklanmaz. `CEZAI_OCR_CONFIG` alternatif JSON; `CEZAI_OCR_PYTHON`,
`CEZAI_OCR_MODEL`, `CEZAI_OCR_CACHE` yol override değerleridir.

Pilot erken okuma açık, küçük crop ve deneysel ön işleme kapalıdır. İki kareden oy
alan sonuç **Aday · MANUEL** gösterilir. Analizi durdurduktan sonra kanıtı bağımsız
okuyup doğrulayın. Belirsiz adayı zorlamayın. Pending pilot kaydı PDF/Excel'e kesin
plaka gibi aktarılmaz. Otomatik ceza gönderimi yoktur. Eksik model/yol açık hata
üretir; sessiz motor değiştirilmez.

## Mimari

| Konum | Sorumluluk |
|---|---|
| `cezai/core/` | VehicleFactory, araçlar, VideoPipeline, PlateHistory, LatePlateLinker |
| `cezai/penalty/` | PenaltyPolicy / HighwayPenaltyStrategy |
| `cezai/vision/` | YOLO, ByteTrack, homografi, hız güncelliği, OCR Strategy/worker |
| `cezai/events/` | Observer / Qt köprüsü |
| `cezai/ui/` | Designer .ui, servisler, login, radar, kalibrasyon, arşiv, raporlar |
| `src/database/` | SQLAlchemy ORM/repository ve bcrypt; SQLite şeması |
| `src/reports/` | fpdf2 / openpyxl üreticileri |
| `tests/`, `tools/`, `docs/` | Regresyon, hazırlık araçları, teknik/FIX belgeleri |

Factory araç sınıfını seçer; Strategy ceza politikasını ve OCR motorunu ayırır.
Observer kayıt ve UI bildirimini taşır. Pipeline kareleri sırayla işler, eski veya
geçersiz hızı cezaya uygun saymaz. QThread/Signal-Slot UI'ı ayırır; sınırlı preview
tamponu analiz karelerini atlamaz. Kanıt hedef araç vurgusunu korur. UI ROI ve
durumları yalnız bounded preview üzerinde çizer.

## Test ve teslim sınırı

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q
```

İzole DB ve offscreen Qt testleri gerçek UI kabulünden ayrıdır. Son durum
`docs/FINAL_RELEASE_REPORT.md` içindedir. Ana ortam CPU smoke testi temiz makine
kurulumu yerine geçmez. Düşük çözünürlük, eksik model, OCR hatası ve ölçülmemiş
fiziksel alan sınırlardır; genel plaka/hız doğruluk yüzdesi vaat edilmez.

GitHub'a DB/yan dosyalar, video, kanıt, yerel ayar, parola, cache, venv, log ve
yerel rapor çıktısı göndermeyin. Takip edilen plate_best.pt ve ekip tasarım
belgeleri korunmalıdır; ignore takip edilen dosyaları kaldırmaz.
