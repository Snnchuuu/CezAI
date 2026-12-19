# CezAI

CezAI, kayıtlı trafik videolarında araç takibi, düzlem kalibrasyonu, hız hesabı ve
plaka okuma yapan bir üniversite OOP projesidir. Sertifikalı radar değildir.
Ceza kademeleri eğitim amaçlıdır. Gerçek trafik yaptırımları için kullanmayın.

## Windows'ta ilk açılış

1. Windows x64 üzerinde [Python 3.12 x64](https://www.python.org/downloads/windows/)
   ve Python Launcher kurun. Terminalde `py -3.12 --version` ile kontrol edin.
2. Proje klasörünü yazılabilir bir konuma çıkarın. Ekip modelinin
   `models/plate_best.pt` konumunda bulunduğunu kontrol edin.
3. `start.bat` dosyasına çift tıklayın. İlk kurulum internet ister. Başlatıcı
   `.venv` oluşturur, PyTorch ve diğer paketleri kurar, YOLOv8n ve EasyOCR
   modellerini hazırlar. Uygun NVIDIA sürücüsünde CUDA, diğer durumlarda CPU
   kullanılır. Ayrı CUDA Toolkit gerekmez.
4. Sonraki açılışlarda hazır ortam ve modeller kullanılır. Sorun varsa proje
   klasöründen `.\start.bat --repair` çalıştırın. Onarım mevcut kayıtları silmez.
   Özel EasyOCR konumu kullanıyorsanız `EASYOCR_MODULE_PATH`, model klasörünün
   üst dizinini göstermelidir.

**Yerel demo hesabı** için kullanıcı adı `admin`, parola `cezai`.
Yalnızca boş kullanıcı tablosunda oluşturulur. Mevcut parolaları değiştirmez.
Bu ortak parolayı paylaşılan bir sistemde kullanmayın.

## Kullanım

1. Yönetim ekranında araç hız limitlerini ve ceza kademelerini gözden geçirip kaydedin.
2. Radar ekranında bir video seçin. Kayıtlı kalibrasyon varsa yüklenir.
   Yeni videoda otomatik hazırlık başlar. Kalibrasyon ekranında öneriyi inceleyin.
3. Elle seçim için noktaları temizleyin. Sol üst, sağ üst, sağ alt ve sol alt
   sırasıyla aynı düzlemdeki dikdörtgen yol alanını işaretleyin. Gelişmiş bölümde
   piksel koordinatlarını düzenleyebilir ve bilinen mesafeler ekleyebilirsiniz.
4. Perspektif kilidinde köşe veya kenarları sürükleyerek boyutlandırın.
   Alanı içinden taşıyın. Metre değerleri ekrandaki aktif alana aittir.
   Geçmiş menüsüyle ilk öneriye veya son uygulanan kalibrasyona dönebilirsiniz.
5. Kalibrasyonu uygulayın ve radarı başlatın. Sadece ROI seçeneği görünümü filtreler.
   Arşivde kayıtları filtreleyebilir, kanıtları inceleyebilir ve onayla silebilirsiniz.
   Raporlar bölümünden PDF veya Excel alın. PDF için Windows Arial ya da
   `CEZAI_REPORT_FONT` ile belirtilen Unicode TTF gerekir.

## Ölçüm sınırları ve veriler

- Eksik veya çelişkili ölçülerle hız hesabı başlamaz. İki tahmini ölçüyle
  yalnızca kayıtsız önizleme yapılır. Öneriyi kabul etmek ölçüleri doğrulamaz.
- Normal analiz gerçek mesafe beyanı gerektirir. Referanstan yarım genişlik
  veya yarım uzunluktan fazla uzaklaşan alanlarda yalnızca önizleme açılır.
  Kayıt için ilgili bölgede yeni bir fiziksel referans oluşturun.
- Hız doğruluğu sabit kamera, düz yol, doğru fiziksel mesafeler, perspektif,
  kare zamanları ve takip kalitesine bağlıdır. Her videoda otomatik ölçek,
  doğru plaka veya gerçek zamanlı çalışma garanti edilmez.
- Yerel kayıtlar `cezai.db`, kanıtlar `evidence/`, kalibrasyonlar
  `%LOCALAPPDATA%\CezAI\calibration-cache` altında saklanır. İzole denemelerde
  `CEZAI_DATABASE_URL`, `CEZAI_EVIDENCE_ROOT` ve `CEZAI_CACHE_DIR` ayarlayın.

## Geliştirme

Bağımlılıklar `requirements.txt` dosyasında sabitlenmiştir. Geliştirme
deposunda testler için `.venv\Scripts\python -m pip install -r requirements-dev.txt`
ve ardından `.venv\Scripts\python -m pytest -q` kullanın.
Yalnızca kullanım hakkınız olan videoları işleyin. Yeniden dağıtımdan önce
model, veri, PyQt6, Ultralytics ve diğer bileşenlerin lisanslarını kontrol edin.
