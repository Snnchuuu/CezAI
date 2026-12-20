# CezAI — Yapay Zeka Destekli Otoyol Hız Takip ve Ceza Yönetim Sistemi

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyQt6](https://img.shields.io/badge/GUI-PyQt6-41CD52?logo=qt&logoColor=white)](https://www.riverbankcomputing.com/software/pyqt/)
[![YOLOv8n](https://img.shields.io/badge/Detection-YOLOv8n%20%2B%20ByteTrack-00FFFF)](https://github.com/ultralytics/ultralytics)
[![OCR](https://img.shields.io/badge/OCR-fast--plate--ocr%20(ONNX)%20%2B%20EasyOCR-FF6F00)](https://github.com/ankandrew/fast-plate-ocr)
[![Tests](https://img.shields.io/badge/pytest-665%20passed-2EA44F)](tests/)

**CezAI**, kayıtlı trafik videolarında harici bir radar sensörü kullanmadan araç tespiti, çoklu nesne takibi, homografi tabanlı perspektif kalibrasyonu, metrik hız hesabı, otomatik Türk plaka okuma (ALPR), kanıt kaydı ve PDF/Excel raporlama yapan nesne yönelimli (OOP) bir bilgisayarlı görü uygulamasıdır.

> **Sorumluluk Reddi:** CezAI, üniversite (BM201) OOP dersi kapsamında geliştirilmiş akademik bir projedir. Sertifikalı radar cihazı değildir; hız limitleri ve ceza kademeleri eğitim amaçlıdır. Gerçek trafik yaptırımları için kullanmayın.

---

## Öne Çıkan Özellikler

- **Gerçek Zamanlı Araç Tespiti ve Takibi:** `YOLOv8n` (`yolov8n.pt`) ile 4 trafik aracı sınıfını (`car`, `motorcycle`, `bus`, `truck`) tespit eder; **ByteTrack** ile kısa süreli kapanmalarda (occlusion) bile kalıcı `track_id` korur.
- **3×3 Homografi & Perspektif Kalibrasyonu:** Otomatik ön kalibrasyon önerisi, 4 nokta etkileşimli perspektif kilidi, dışbükeylik (convexity) ve determinant doğrulaması ile piksel koordinatlarını gerçek metreye çevirir.
- **Gürültüye Dayanıklı Hız Tahmini:** `SpeedEstimator` içinde kayan pencere (sliding window) yumuşatması ve fiziksel aykırı değer (outlier) filtresi ile kutu titremesinden (jitter) kaynaklı yalancı hız sıçramalarını bastırır.
- **Hızlı Türk Plaka Okuma (`fast-plate-ocr` ONNX + `EasyOCR` Yedekli):** Özel eğitilmiş `models/plate_best.pt` plaka kırpıcı + **`fast-plate-ocr` (`cct-s-v1-global-model`, ONNX)** ile yüksek hızlı ve doğru TR plaka tanıma; gerektiğinde `EasyOCR` geri dönüş (fallback) desteği.
- **Geç Plaka Tamamlama (Late-Plate Backfill):** Hız ihlali anında plakası henüz okunamamış araçlar kameraya yaklaşıp plakası netleştiğinde, mevcut veritabanı kaydı ve canlı radar ekranındaki *"Son ihlaller"* tablosu otomatik olarak güncellenir.
- **EDS Operatör Arşivi ve %600 Yakınlaştırılabilir Kanıt İnceleme:** Operatörler kayıtları filtreleyebilir, kanıt görüntüsünü **%600'e kadar yakınlaştırarak** inceleyebilir ve okunamayan/eksik plakaları **elle girip düzenleyebilir**.
- **Modüler OOP Mimarisi:** `ABC` soyut arayüzleri (`IViolationObserver`, `IViolationSubject`, `IPenaltyStrategy`), **Observer**, **Strategy** ve **Factory** tasarım desenleri, SQLAlchemy + SQLite (`WAL` modu) kalıcılığı ve PyQt6 masaüstü arayüzü.
- **PDF & Excel Raporlama:** `fpdf2` ve `openpyxl` ile ihlal özetleri ve detaylı tablo dışa aktarımı.

---

## Sistem Mimarisi ve Veri Akışı

```mermaid
flowchart LR
    A["VideoReader<br/>(OpenCV Generator)"] --> B["VehicleDetector<br/>(YOLOv8n · CUDA/CPU)"]
    B --> C["VehicleTracker<br/>(ByteTrack + deque)"]
    C --> D["ViewTransformer<br/>(3×3 Homografi)"]
    D --> E["SpeedEstimator<br/>(Kayan Pencere + Outlier)"]
    C --> P["PlateReader<br/>(plate_best.pt + fast-plate-ocr ONNX)"]
    E --> F["ViolationSubject<br/>(Observer Pattern)"]
    P -. "Geç Plaka Backfill" .-> F
    F --> G["SQLite / SQLAlchemy<br/>(Arşiv & Kanıtlar)"]
    F --> H["PyQt6 Radar & Arşiv UI<br/>(PDF / Excel Rapor)"]
```

---

## Kurulum ve Çalıştırma

### Windows (Tek Tık Kurulum)

1. Windows x64 üzerinde [Python 3.12 x64](https://www.python.org/downloads/windows/) ve Python Launcher kurun (`py -3.12 --version` ile doğrulayın).
2. Proje klasörünü yazılabilir bir dizine çıkarın ve `models/plate_best.pt` dosyasının mevcut olduğunu doğrulayın.
3. **`start.bat`** dosyasına çift tıklayın. İlk açılışta `.venv` ortamı, PyTorch (uygun NVIDIA sürücüsünde CUDA, aksi hâlde CPU), `YOLOv8n`, `fast-plate-ocr` ve `EasyOCR` bileşenleri otomatik hazırlanır.
4. Sorun yaşarsanız proje dizininden `.\start.bat --repair` çalıştırın (mevcut kayıtları silmez).

### Linux (Python 3.12)

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m cezai.ui
```

> **Demo Video:** Hızlı deneme için depoda hazır olarak gelen [`demo_videos/ankara_radar_1080p.mp4`](demo_videos/ankara_radar_1080p.mp4) kaydını Radar ekranından seçebilirsiniz.

### Yerel Demo Hesabı

- **Kullanıcı adı:** `admin`
- **Parola:** `cezai`

*(Yalnızca boş kullanıcı tablosunda otomatik oluşturulur; mevcut parolaları değiştirmez. Paylaşılan sistemlerde bu parolayı kullanmayın.)*

---

## Kullanım Adımları

1. **Yönetim (Admin):** Araç sınıflarına göre hız limitlerini (`car`, `motorcycle`, `bus`, `truck`) ve ceza kademelerini gözden geçirip kaydedin.
2. **Video & Kalibrasyon:** Radar ekranında bir video seçin. Kayıtlı kalibrasyon varsa otomatik yüklenir; yeni videoda otomatik ön kalibrasyon başlar.
3. **4 Nokta Seçimi:** Elle kalibrasyon için noktaları temizleyip aynı yol düzlemindeki dikdörtgen alanın köşelerini **sol üst → sağ üst → sağ alt → sol alt** sırasıyla işaretleyin ve gerçek metre ölçülerini girin.
4. **Perspektif Kilidi:** Köşe/kenar tutamaçlarıyla alanı düzenleyin, gerekirse geçmiş menüsünden önceki kalibrasyona dönün ve uygulayın.
5. **Canlı Analiz & Arşiv:** Radarı başlatın (*Sadece ROI* seçeneği görünümü ölçüm alanıyla sınırlar). Arşiv sekmesinde kayıtları filtreleyin, kanıt fotoğrafına **%600'e kadar zoom** yapın, gerekirse *"Plakayı elle gir / düzenle"* ile manuel düzeltme yapın ve Raporlar sekmesinden **PDF / Excel** alın.

---

## Proje Yapısı

```text
CezAI/
├── cezai/
│   ├── core/          # ABC arayüzleri, Observer Pattern, Pipeline, VehicleFactory, özel istisnalar
│   ├── vision/        # VideoReader, YOLOv8n Detector, ByteTrack, Homografi, SpeedEstimator, PlateReader
│   ├── penalty/       # Strategy Pattern tabanlı ceza hesaplama politikaları
│   ├── events/        # PyQt6 sinyal köprüsü (QtBridge)
│   └── ui/            # Login, Radar, Kalibrasyon, Arşiv (+600% zoom), Yönetim ve Rapor ekranları
├── src/
│   ├── database/      # SQLAlchemy ORM modelleri, SQLite WAL bağlantısı ve Repository katmanı
│   └── reports/       # PDF (fpdf2) ve Excel (openpyxl) rapor üreticileri
├── demo_videos/       # Örnek 1080p trafik demo videosu (ankara_radar_1080p.mp4)
├── models/            # Özel eğitilmiş plaka tespit modeli (plate_best.pt)
├── docs/              # Teknik geliştirme, OCR optimizasyon ve sürüm raporları
├── tests/             # 665 adet birim ve entegrasyon testi (pytest)
├── tools/             # Kurulum ve plaka performans kıyaslama araçları
├── requirements.txt
└── start.bat
```

---

## Ölçüm Sınırları ve Veri Depolama

- Eksik veya çelişkili fiziksel ölçülerle hız hesabı başlamaz; tahmini ölçülerle yalnızca kayıtsız önizleme yapılır.
- Hız doğruluğu sabit kamera, düz yol, doğru metre kalibrasyonu, perspektif açısı ve takip kalitesine bağlıdır. Her videoda otomatik ölçek, %100 plaka okuma veya gerçek zamanlı hız garanti edilmez.
- Yerel veritabanı `cezai.db`, kanıt görselleri `evidence/`, kalibrasyon önbelleği ise işletim sisteminin kullanıcı önbellek dizininde (Windows'ta `%LOCALAPPDATA%\CezAI\calibration-cache`) tutulur. İzole testler için `CEZAI_DATABASE_URL`, `CEZAI_EVIDENCE_ROOT`, `CEZAI_CACHE_DIR`, `CEZAI_REPORT_FONT` ve `EASYOCR_MODULE_PATH` ortam değişkenleri desteklenir.

---

## Geliştirme ve Test

```bash
# Test bağımlılıklarını kurun
pip install -r requirements-dev.txt

# Tüm test paketini çalıştırın (665 test)
pytest -q
```

> Yalnızca kullanım hakkına sahip olduğunuz videoları işleyin. Yeniden dağıtımdan önce model, veri, PyQt6, Ultralytics, `fast-plate-ocr` ve diğer üçüncü taraf bileşenlerin lisanslarını kontrol edin.
