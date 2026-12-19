# CezAI — Final plaka entegrasyonu ve dört video doğrulaması

Tarih: 10 Aralık 2026. Branch: `feature/frontend-oop`.

**Karar:** PaddleOCR Latin PP-OCRv5, gerçek plaka crop'larında daha güçlü tanıma adayıdır. Ayrı CPU oneDNN worker ile kontrollü entegrasyon hazırlanmıştır. **EasyOCR varsayılan kalır.** Yeni zamanlama, küçük plaka seçeneği ve geç plaka bağlantısı varsayılan akışta açılmamıştır. Erken zamanlama ile iki güvenilir doğru video onayı elde edilmesine rağmen diğer ön video onaylarının bir kısmı görsel olarak doğrulanamıyor; bu örneklem, yanlış onay riskinin artmadığını genel olarak kanıtlamaz. Varsayılan motor değişikliği son kullanıcı onayını bekler.

Kanıt kökü: `<EXTERNAL_LAB_ROOT>\FinalPlate-20261210-214058`. Önceki karşılaştırma: `%LOCALAPPDATA%\Temp\CezAI-OCR-Final-20261210-204749\FINAL_OCR_REPORT.md`. Geçici deney betikleri, referanslar, test DB'leri ve sonuçlar proje dışındadır. Bu aşama, son entegrasyon isteğiyle izin verilen kaynak değişikliklerini içerir; ilk salt okunur teşhis raporuyla karıştırılmamalıdır.

## 1. Kullanılan OCR motorları ve sürümleri

| Motor | Çalıştırma yolu | Model / yöntem |
| --- | --- | --- |
| EasyOCR 1.7.2 | Mevcut .venv, PyTorch 2.11.0+cu128, RTX 3060 Laptop 6 GiB | English CRAFT + tanıma; gri, cubic yükseklik60, CLAHE2.0, allowlist; soldan sağa segment birleştirme, confidence ortalaması |
| PaddleOCR 3.3.2 / PaddlePaddle 3.2.2 / PaddleX 3.3.13 | Yeni harici, CPU-only CPython3.12 ortamı, oneDNN, dört CPU iş parçacığı | `latin_PP-OCRv5_mobile_rec`; ham crop veya gri+cubic48+4px beyaz kenar |
| Tesseract 5.5.4 / tesserocr 2.13.0 | Önceki ayrı deneyin CPU referansı; bu aşamada yeniden kurulmadı | `tessdata_fast/eng`, PSM7 ve13; önceki ayrıntılı sonuçlar korunuyor, yeni üretim adayı değil |

Paddle GPU bu aşamada kurulmadı/önerilmedi: CPU yolu çalışıyor ve düşük OCR çağrı sayısında esas darboğaz değil. Önceki Temp ortamı/Torch DLL paylaşımı üretim çözümüne taşınmadı. Worker CPU-only build kontrolü yapar, `CUDA_VISIBLE_DEVICES=-1`, `HF_HUB_OFFLINE=1` kullanır; hazır cevabı kalıcı harici Python prefix'ini, gerçek PID'yi ve `torch_loaded=false` bilgisini içerir. YOLO modelleri GPU'da kalır.

İki motorun confidence değerleri aynı doğruluk olasılığı değildir. Ortak mevcut kabul eşiği .30 korunmuştur; motorlar arasında kalibre edilmiş puan karşılaştırması yapılmamıştır. YOLO plaka eşiği .40 ve iki **ayrı kareden** en az iki oy aynıdır. Aynı crop'un iki ön işlemesi iki oy sayılmaz.

Entegrasyon ayrıntısı: `PlateResult.is_valid` yalnız format/confidence kabulüdür; `PlateReader.update/get_plate` geriye uyum için tek oylu geçici adayı döndürebilir. Gerçek analiz servisi `require_confirmed_plate=True` geçirir; deneyler de aynı kapıyı kullanır. Geç plaka bağlantısı ayrıca `is_confirmed` ister. Legacy pipeline parametresinin varsayılanı değiştirilmemiştir; format-geçerli okuma final onay diye sayılmamıştır.

## 2. Kurulan deneysel paketler ve modeller

Kalıcı aday ortam: `<EXTERNAL_LAB_ROOT>\FinalPlate-20261210-214058\ocr-candidate`. Modeller: `<EXTERNAL_LAB_ROOT>\FinalPlate-20261210-214058\latin-model`. Temiz venv'e resmî PyPI wheel'leri çevrimdışı kuruldu; Torch/Paddle GPU/tesserocr bu yeni worker ortamında yok. Başarılı kurulum `candidate-install.log`, 64 paketin ad/sürüm/wheel/hash listesi `candidate-wheel-manifest.json` içindedir.

Depolar: [PaddleOCR tanıma modülü](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_recognition.html), [resmî Latin model](https://huggingface.co/PaddlePaddle/latin_PP-OCRv5_mobile_rec), [PaddlePaddle3.2.2](https://pypi.org/project/paddlepaddle/3.2.2/), [PaddleOCR3.3.2](https://pypi.org/project/paddleocr/3.3.2/).

`tools/paddle_cpu/requirements.lock` bütün bağımlılıkları sürüm ve SHA-256 ile sabitler. `model-manifest.json` dört dosyanın içerik hash'ini sabitler. `setup_worker.py` Windows x64/Python3.12, yeni proje dışı hedef ve doğru model hash'lerini ister; `--no-index --require-hashes` ile kurar. `--verify-only` bağımlılık kapanışını doğruladı (`setup-verify-fixed.log`). Mevcut `.venv` paketleri değiştirilmedi. Uygulama açılışında kurulum/model indirme yok; Easy modelleri de varsayılan olarak indirilmez, açık izin gerekir. Örnek kullanım `tools/paddle_cpu/README.md` içinde.

## 3. Referans görüntülerin kalite dağılımı ve yöntem

Önceki görsel etiketleri korunmuş geliştirme kümesi: 14 net/yüksek,14 orta,5 güvenilir düşük video crop'u = **33 gerçek** görüntü; 8 sentetik ayrı değerlendirilir. Önceki 48 görüntünün görsel belirsiz 7'si gerçek doğruluk paydasına girmez. Özellikle `video_f778_t144` etiketindeki X/H/M belirsizliği OCR sonucuyla giderilmemiştir.

Ek bağımsız doğrulama: önceki seçimde kullanılmamış **20 gerçek native crop**, OCR öncesi görsel kontrol ve beklenen değer kaydı. Kaynak: Ahmet Selman Bozkır'ın [CC BY4 veri kümesi](https://doi.org/10.5281/zenodo.23369685). Kaynak adları ve beklenen metinler `heldout/labels-frozen-before-ocr.json`, görsel kontrol `heldout/contact.jpg` içindedir. İki yeni arka video crop'u ayrı `rear-direct` grubudur; video onayından bağımsız 20'lik doğrulama sayısına katılmaz.

20 native görüntüden h10/h14/h18'e küçültülen 60 türev, **kontrollü çözünürlük bozunmasıdır**: 60 bağımsız gerçek trafik örneği veya insan tarafından okunabilir 60 plaka diye sunulmaz, gerçek doğruluk toplamına eklenmez. Geliştirme verisinden önceden belirlenen `yükseklik<20 ⇒ padded; aksi raw` kuralı `protocol-before-ocr.json` içinde dondurulmuştur; doğrulama sonucuna göre eşik yeniden ayarlanmadı. Üretime otomatik yöntem seçimi eklenmedi.

CER, boşluk/noktalama kaldırılmış büyük harf/rakam ham OCR metni ile beklenen metnin Levenshtein uzaklığı toplamının referans karakter sayısına bölümüdür. Normalize eşleşme ayrıca ölçülür; yanlış-geçerli, Türk regex'ine uyan ama beklenen plaka olmayan **tek okuma**dır. Bu, iki oylu final onayıyla aynı ölçüt değildir. Native gerçek, bozunmuş türev ve sentetik sayıları toplanarak tek başarı yüzdesi üretilmez.

## 4. Doğruluk karşılaştırması

Yeni CPU worker ile geliştirme gerçek kümesi: Easy üretim 6/33, Paddle ham 20/33 normalize tam eşleşme. Ham CER sırasıyla 40.16% ve 14.75%. Aşağıdaki tablo tüm ayrıntıları ve yanlış-geçerli sonuçları saklar.

Bağımsız 20 native görüntü:

| Motor/yöntem | Tam normalize | Ham CER | Yanlış-geçerli |
| --- | --- | --- | --- |
| easy/production | 3/20 | 22.15% | 4 |
| paddle/height-rule | 18/20 | 1.34% | 2 |
| paddle/padded | 16/20 | 2.68% | 2 |
| paddle/raw | 18/20 | 1.34% | 2 |


Tüm gruplar (height-rule aynı ham/padded sonuçlarından tek seçimdir; yeni OCR çağrısı veya oy değildir):

| Grup | Motor / yöntem | n | Ham tam | Normalize tam | Eşik üstü doğru | Yanlış-geçerli / eşik üstü | Ham CER | Ort./med. ms | Medyan confidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| degraded-h10 | easy / production | 20 | 0 | 0 | 0 | 0/0 | 95.30% | 45.57/24.42 | 0.00 |
| degraded-h10 | paddle / height-rule | 20 | 1 | 1 | 1 | 4/4 | 67.11% | 48.56/47.03 | 0.52 |
| degraded-h10 | paddle / padded | 20 | 1 | 1 | 1 | 4/4 | 67.11% | 48.56/47.03 | 0.52 |
| degraded-h10 | paddle / raw | 20 | 0 | 0 | 0 | 3/3 | 72.48% | 47.91/46.03 | 0.47 |
| degraded-h14 | easy / production | 20 | 0 | 0 | 0 | 4/3 | 65.10% | 70.85/58.73 | 0.21 |
| degraded-h14 | paddle / height-rule | 20 | 8 | 8 | 8 | 7/7 | 17.45% | 52.89/51.19 | 0.89 |
| degraded-h14 | paddle / padded | 20 | 8 | 8 | 8 | 7/7 | 17.45% | 52.89/51.19 | 0.89 |
| degraded-h14 | paddle / raw | 20 | 8 | 8 | 8 | 7/7 | 19.46% | 49.27/46.83 | 0.88 |
| degraded-h18 | easy / production | 20 | 1 | 1 | 1 | 8/7 | 44.97% | 78.64/75.05 | 0.46 |
| degraded-h18 | paddle / height-rule | 20 | 11 | 11 | 11 | 7/7 | 7.38% | 53.60/52.96 | 0.91 |
| degraded-h18 | paddle / padded | 20 | 11 | 11 | 11 | 7/7 | 7.38% | 53.60/52.96 | 0.91 |
| degraded-h18 | paddle / raw | 20 | 14 | 14 | 14 | 5/5 | 5.37% | 54.52/51.20 | 0.93 |
| development-high | easy / production | 14 | 5 | 6 | 6 | 2/2 | 28.43% | 89.57/67.11 | 0.61 |
| development-high | paddle / height-rule | 14 | 12 | 13 | 13 | 0/0 | 1.96% | 46.10/45.81 | 0.93 |
| development-high | paddle / padded | 14 | 12 | 12 | 12 | 1/1 | 2.94% | 45.10/45.25 | 0.94 |
| development-high | paddle / raw | 14 | 12 | 13 | 13 | 0/0 | 1.96% | 46.10/45.81 | 0.93 |
| development-low_video | easy / production | 5 | 0 | 0 | 0 | 3/2 | 44.74% | 108.71/70.40 | 0.12 |
| development-low_video | paddle / height-rule | 5 | 3 | 3 | 3 | 0/0 | 10.53% | 52.50/52.65 | 0.81 |
| development-low_video | paddle / padded | 5 | 3 | 3 | 3 | 0/0 | 10.53% | 52.50/52.65 | 0.81 |
| development-low_video | paddle / raw | 5 | 1 | 1 | 1 | 2/2 | 21.05% | 51.71/50.14 | 0.90 |
| development-medium | easy / production | 14 | 0 | 0 | 0 | 3/2 | 50.00% | 116.47/102.93 | 0.38 |
| development-medium | paddle / height-rule | 14 | 6 | 6 | 6 | 2/2 | 25.00% | 49.78/49.63 | 0.83 |
| development-medium | paddle / padded | 14 | 4 | 4 | 4 | 3/3 | 32.69% | 49.87/45.65 | 0.74 |
| development-medium | paddle / raw | 14 | 6 | 6 | 6 | 2/2 | 25.00% | 49.78/49.63 | 0.83 |
| development-real-total | easy / production | 33 | 5 | 6 | 6 | 8/6 | 40.16% | 103.88/87.01 | 0.52 |
| development-real-total | paddle / raw | 33 | 19 | 20 | 20 | 4/4 | 14.75% | 48.51/46.61 | 0.90 |
| native | easy / production | 20 | 3 | 3 | 3 | 4/3 | 22.15% | 123.92/83.50 | 0.55 |
| native | paddle / height-rule | 20 | 18 | 18 | 18 | 2/2 | 1.34% | 52.87/51.47 | 0.96 |
| native | paddle / padded | 20 | 16 | 16 | 16 | 2/2 | 2.68% | 50.50/49.24 | 0.95 |
| native | paddle / raw | 20 | 18 | 18 | 18 | 2/2 | 1.34% | 52.87/51.47 | 0.96 |
| rear-direct | easy / production | 2 | 0 | 0 | 0 | 0/0 | 71.43% | 52.76/52.76 | 0.24 |
| rear-direct | paddle / height-rule | 2 | 2 | 2 | 2 | 0/0 | 0.00% | 46.17/46.17 | 0.96 |
| rear-direct | paddle / padded | 2 | 2 | 2 | 2 | 0/0 | 0.00% | 47.79/47.79 | 0.92 |
| rear-direct | paddle / raw | 2 | 2 | 2 | 2 | 0/0 | 0.00% | 46.17/46.17 | 0.96 |
| synthetic | easy / production | 8 | 6 | 7 | 7 | 0/0 | 5.00% | 95.92/79.94 | 0.99 |
| synthetic | paddle / height-rule | 8 | 4 | 4 | 4 | 0/0 | 18.33% | 68.52/61.73 | 0.58 |
| synthetic | paddle / padded | 8 | 7 | 7 | 7 | 1/1 | 1.67% | 66.23/70.44 | 0.84 |
| synthetic | paddle / raw | 8 | 4 | 4 | 4 | 0/0 | 18.33% | 68.52/61.73 | 0.58 |


Önceden tanımlanan yükseklik kuralı bağımsız türevlerde tutarlı fayda sağlamadı: h18 grubunda ham14/20→padded11/20, yanlış-geçerli5→7; h10'da0→1 doğruya karşılık yanlış-geçerli3→4. h14'te tam eşleşme8/20 ile aynı kaldı. Bu nedenle yalnız geliştirme düşük grubunda1/5→3/5 iyileşti diye kural üretime alınmadı. Native20'de Paddle ham18/20, padded16/20; doğrudan arka iki crop'ta Paddle2/2, Easy0/2. Bu sonuçlar ön işlemenin ve motorun etkisini zamanlamadan ayırır.

Önceki Tesseract CPU ve EasyCPU/Easyraw/Easyline sonuçları `strict-comparison-summary.json`, `tesseract-line-cpu/results.json`, `easy-cpu/` ve `easy-line-gpu/` altında korunur. Bunlar eski deney olarak etiketlidir, güncel CPU Paddle sayılarıyla sessizce karıştırılmaz. Önceki Easy tek-satır API kontrolü de genel üstünlük göstermedi; mevcut readtext entegrasyonunun tek başına yanlış bağlandığına kanıt yok.

FIX-PLATE-03 ile önceki 33 görüntünün doğru eşleşmeleri korunmuştur (Easy6, Paddleham20); yanlış-geçerli normalize sonuçlar Easy10→8, Paddle5→4 azalmıştır (`normalization-audit.json`). `L SH 4775` ve tek karakterlik benzer yabancı ön ekler negatif kontroldür. Genel kurallar: desteklenmeyen il kodu onarımları/iki harften il kodu üretimi yok, keyfî yabancı ilk harfi düşürme yok, eşit maliyetli farklı onarımları zorlama yok, son karakter için rakam kanıtı gerekir. O/D→0 yalnız sonraki yerli rakam ve harf sınırıyla korunur. Bu kurallar ülke sınıflandırıcısı değildir: gerçek metni zaten Türk formatıyla aynı olan yabancı plakaları yalnız regex ile ayırmak mümkün değildir.

## 5. Süre, kaynak kullanımı ve performans sınırları

**Performans karşılaştırmasının maddi sınırı:** koşu dizisi sırasında RTX3060 üzerinde Forza Horizon6'nın da çalıştığı saptandı (`gpu-concurrent-load.json`). Kullanıcının uygulaması kapatılmadı. Bu nedenle FPS, GPU kullanım/VRAM değerleri yük altındaki gözlemlerdir; erken ve sonraki koşuları oranlayıp motordan kaynaklanan hızlanma ya da FPS regresyonu ilan etmek doğru değildir. Temiz GPU altında kabul testi üretimde varsayılan değişikliği için gereklidir. Doğruluk/onay sayıları bu sınırlamadan ayrı raporlanır.

Süreler warm-up sonrası tek crop için uçtan uca ön işleme+PNG/IPC+tanıma süresini içerir. Tablo başlatma süresi iki YOLO modeli+backend hazır olma toplamıdır; gerçek worker model yükleme/warm-up süresi `backend_metadata.model_initialization_seconds` alanında ayrıca bulunur. CPU %100 bir mantıksal çekirdektir. Ana RAM ve gerçek native worker RAM'i ayrıdır. GPU kullanım/VRAM **cihaz genelidir**, Paddle OCR'a ait bellek diye sunulmaz. Worker CPU-only olduğundan YOLO için GPU kapasitesini paylaşmaz.

| Profil / video | Analiz FPS | Başlatma sn | OCR ort./med. ms | Ana CPU ort. % | OCR CPU ort. % | Ana RAM tepe MiB | OCR RAM tepe MiB | Cihaz GPU ort. % | Cihaz VRAM tepe MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Easy GPU / mevcut zamanlama / turkish-test.mp4 | 6.39 | 18.44 | 110.15/87.39 | 102.33 | — | 1645.47 | — | 87.00 | 4820.17 |
| Easy GPU / mevcut zamanlama / vehicles.mp4 | 7.64 | 6.40 | 87.46/77.43 | 149.00 | — | 1928.11 | — | 73.37 | 5090.30 |
| Easy GPU / mevcut zamanlama / vehicles-2.mp4 | 6.42 | 4.57 | 140.58/111.63 | 102.06 | — | 1537.05 | — | 78.06 | 5436.87 |
| Easy GPU / mevcut zamanlama / turkish-rear-test.mp4 | 7.74 | 5.09 | 108.98/92.43 | 101.57 | — | 1278.75 | — | 84.81 | 5470.32 |
| Paddle CPU / mevcut zamanlama / turkish-test.mp4 | 5.95 | 17.33 | 47.80/44.98 | 98.61 | 13.29 | 1569.51 | 331.01 | 87.43 | 5464.03 |
| Paddle CPU / mevcut zamanlama / vehicles.mp4 | 6.89 | 9.50 | 52.98/46.95 | 146.34 | 12.73 | 1979.25 | 328.46 | 84.39 | 5502.13 |
| Paddle CPU / mevcut zamanlama / vehicles-2.mp4 | 3.14 | 9.54 | 54.85/47.13 | 98.70 | 0.82 | 1555.11 | 326.17 | 92.47 | 5752.80 |
| Paddle CPU / mevcut zamanlama / turkish-rear-test.mp4 | 10.03 | 14.11 | 42.74/41.77 | 109.98 | 9.18 | 1549.87 | 326.03 | 81.06 | 5511.59 |
| Paddle CPU / erken seçenek / turkish-test.mp4 | 25.09 | 12.22 | 24.47/23.90 | 130.26 | 64.77 | 1559.20 | 326.26 | 25.74 | 1504.93 |
| Paddle CPU / erken seçenek / vehicles.mp4 | 20.40 | 8.36 | 28.65/26.63 | 226.61 | 34.88 | 1968.11 | 325.95 | 25.50 | 1505.83 |
| Paddle CPU / erken seçenek / vehicles-2.mp4 | 14.84 | 10.07 | 39.70/36.47 | 123.07 | 3.65 | 1595.27 | 326.99 | 30.77 | 3287.51 |
| Paddle CPU / erken seçenek / turkish-rear-test.mp4 | 12.99 | 25.13 | 47.58/35.37 | 111.89 | 13.78 | 1576.73 | 324.86 | 74.09 | 4538.12 |
| Paddle CPU / erken tekrar / turkish-rear-test.mp4 | 14.63 | 24.90 | 39.64/32.23 | 101.32 | 13.28 | 1437.89 | 326.27 | 47.31 | 4450.46 |
| Easy GPU / erken seçenek / turkish-rear-test.mp4 | 9.13 | 12.62 | 153.53/86.92 | 103.46 | — | 1642.76 | — | 80.67 | 5575.33 |
| Paddle CPU / erken + küçük1 + padded / turkish-test.mp4 | 7.06 | 11.28 | 50.72/47.75 | 95.70 | 30.92 | 1555.70 | 327.34 | 77.99 | 5397.70 |
| Paddle CPU / erken + küçük1 + padded / turkish-rear-test.mp4 | 10.07 | 10.70 | 53.78/49.76 | 101.17 | 16.07 | 1432.54 | 327.28 | 79.64 | 5147.54 |


Yalnız referans OCR sürecinde ayrıca ölçüm: Paddle hazır olma 9.68sn (native model yükleme+warm-up 0.71sn), worker RSS gözlenen tepe 345.9MiB; EasyGPU hazır olma 10.01sn. Easy'nin bu süreçte PyTorch allocated tepe 136.1MiB, reserved 152.0MiB (`heldout/performance.json`). Bu CUDA allocator ölçümü bütün cihaz belleği veya CUDA context dahil süreç toplamı değildir; worker RSS ile aynı kategori değildir. Referans süreleri de o sıradaki makine yükünden bağımsız laboratuvar sertifikası değildir.

FPS optimizasyonunun davranış kontrolü: mevcut zamanlama ile her iki motorun tespit/OCR çağrı sayıları ilk üç video ve yeni arka video için aynı kalmıştır. Bu, aynı kaynak bütçesinin korunduğuna kanıttır; değişken dış GPU yükünde birebir aynı duvar saati FPS garantisi değildir. Yeni erken örnekleme daha çok tespit çağrısı yapabilir; varsayılan kapalı tutuldu. Süre ölçümünde oyun yükü varken Paddle GPU kurmak veya daha fazla OCR çağrısı açmak çözüm olarak önerilmez.

## 6. Gerçek video sonuçları

`turkish-rear-test.mp4`: OpenCV metadata 1920×1080,30FPS,480kare,16sn. Diğer üç video testten çıkarılmadı. Ölçümlerde tüm kareler işlendi; tespit/okuma aralıkları mevcut akıllı mekanizmadan gelir. Deney VideoPipeline'ı Observer/gerçek DB olmadan çalıştırır; hız ve ceza başarısı ölçülmez.

| Video | Çözünürlük | Kaynak FPS | Kare | Süre sn |
| --- | --- | --- | --- | --- |
| turkish-test.mp4 | 1920×1080 | 30.00 | 960 | 32.00 |
| vehicles.mp4 | 3840×2160 | 25.00 | 538 | 21.52 |
| vehicles-2.mp4 | 1920×1080 | 29.97 | 1275 | 42.54 |
| turkish-rear-test.mp4 | 1920×1080 | 30.00 | 480 | 16.00 |


**Sayı tanımları:** Takip ID, videoda görülen farklı tracker kimliği sayısıdır; kimlik parçalanması nedeniyle fiziksel araç nüfusu değildir (özellikle vehicles-2'de1227). Plaka kutusu, tespit çağrısında seçilen en iyi kutunun bulunduğu tekrar sayısıdır; benzersiz plaka sayısı değildir. Ham metin boş olmayan OCR gözlemidir. Format geçerli regex/normalizasyon adayını, eşik üstü geçerli okuma ayrıca .30 filtresini belirtir. Onaylar takip+metin bazında tek sayılır; kareler boyunca tekrar gösterimler sayılmaz.

| Profil | Video | Takip ID | Tespit çağrısı | Plaka kutusu | OCR çağrısı | Ham metin | Format geçerli | Eşik üstü geçerli okuma | Doğru/yanlış/belirsiz onay |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Easy GPU / mevcut zamanlama | turkish-test.mp4 | 201 | 623 | 342 | 52 | 39 | 1 | 0 | 0/0/0 |
| Easy GPU / mevcut zamanlama | vehicles.mp4 | 19 | 84 | 53 | 25 | 21 | 0 | 0 | 0/0/0 |
| Easy GPU / mevcut zamanlama | vehicles-2.mp4 | 1227 | 1710 | 59 | 7 | 7 | 0 | 0 | 0/0/0 |
| Easy GPU / mevcut zamanlama | turkish-rear-test.mp4 | 51 | 147 | 45 | 9 | 7 | 0 | 0 | 0/0/0 |
| Paddle CPU / mevcut zamanlama | turkish-test.mp4 | 201 | 623 | 342 | 52 | 52 | 23 | 23 | 0/0/1 |
| Paddle CPU / mevcut zamanlama | vehicles.mp4 | 19 | 84 | 53 | 25 | 25 | 1 | 1 | 0/0/0 |
| Paddle CPU / mevcut zamanlama | vehicles-2.mp4 | 1227 | 1710 | 59 | 7 | 6 | 0 | 0 | 0/0/0 |
| Paddle CPU / mevcut zamanlama | turkish-rear-test.mp4 | 51 | 147 | 45 | 9 | 8 | 5 | 5 | 0/0/0 |
| Paddle CPU / erken seçenek | turkish-test.mp4 | 201 | 694 | 362 | 65 | 65 | 36 | 36 | 1/0/5 |
| Paddle CPU / erken seçenek | vehicles.mp4 | 19 | 91 | 55 | 25 | 25 | 1 | 1 | 0/0/0 |
| Paddle CPU / erken seçenek | vehicles-2.mp4 | 1227 | 2057 | 67 | 6 | 6 | 0 | 0 | 0/0/0 |
| Paddle CPU / erken seçenek | turkish-rear-test.mp4 | 51 | 157 | 39 | 10 | 9 | 5 | 5 | 1/0/0 |
| Paddle CPU / erken tekrar | turkish-rear-test.mp4 | 51 | 157 | 39 | 10 | 9 | 5 | 5 | 1/0/0 |
| Easy GPU / erken seçenek | turkish-rear-test.mp4 | 51 | 147 | 45 | 9 | 7 | 0 | 0 | 0/0/0 |
| Paddle CPU / erken + küçük1 + padded | turkish-test.mp4 | 201 | 733 | 381 | 108 | 103 | 34 | 34 | 1/0/3 |
| Paddle CPU / erken + küçük1 + padded | turkish-rear-test.mp4 | 51 | 187 | 56 | 18 | 15 | 5 | 5 | 0/0/0 |


| Dört video toplamı | Takip ID | Plaka kutusu | OCR çağrısı | Ham metin | Format geçerli okuma | Eşik üstü geçerli okuma | Doğru/yanlış/belirsiz onay |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Easy GPU / mevcut zamanlama | 1498 | 499 | 93 | 74 | 1 | 0 | 0/0/0 |
| Paddle CPU / mevcut zamanlama | 1498 | 499 | 93 | 91 | 29 | 29 | 0/0/1 |
| Paddle CPU / erken seçenek | 1498 | 523 | 106 | 105 | 42 | 42 | 2/0/5 |


Her onayın ayrı hükmü:

| Profil | Video | Takip ID | İlk onay karesi | Metin | Hüküm |
| --- | --- | --- | --- | --- | --- |
| Paddle CPU / mevcut zamanlama | turkish-test.mp4 | 144 | 783 | 06 EUN 527 | uncertain |
| Paddle CPU / erken seçenek | turkish-test.mp4 | 2 | 413 | 44 PH 009 | correct |
| Paddle CPU / erken seçenek | turkish-test.mp4 | 36 | 523 | 06 DHV 44 | uncertain |
| Paddle CPU / erken seçenek | turkish-test.mp4 | 31 | 529 | 23 ACH 302 | uncertain |
| Paddle CPU / erken seçenek | turkish-test.mp4 | 39 | 578 | 65 B 8451 | uncertain |
| Paddle CPU / erken seçenek | turkish-test.mp4 | 144 | 783 | 06 EUN 527 | uncertain |
| Paddle CPU / erken seçenek | turkish-test.mp4 | 104 | 941 | 34 AAS 95 | uncertain |
| Paddle CPU / erken seçenek | turkish-rear-test.mp4 | 14 | 145 | 51 DP 343 | correct |
| Paddle CPU / erken tekrar | turkish-rear-test.mp4 | 14 | 145 | 51 DP 343 | correct |
| Paddle CPU / erken + küçük1 + padded | turkish-test.mp4 | 7 | 471 | 44 ACT 190 | uncertain |
| Paddle CPU / erken + küçük1 + padded | turkish-test.mp4 | 39 | 578 | 65 B 8451 | uncertain |
| Paddle CPU / erken + küçük1 + padded | turkish-test.mp4 | 89 | 827 | 06 CAC 861 | correct |
| Paddle CPU / erken + küçük1 + padded | turkish-test.mp4 | 104 | 941 | 34 AAS 95 | uncertain |


Görsel etiketi olmayan sonuçlar **belirsiz**, başarı veya yanlış diye zorla sınıflandırılmadı. Ön/arka referanslar kare+bbox IoU≥.5 ile gerçek takip kimliğine eşlenir (`geometric-ground-truth.json`); yalnız eski ID eşitliğine güvenilmez. Yabancı negatif crop'un yeni koşudaki pikselleri eski görsel referansla birebir aynı bulundu (`foreign-anchor-proof.json`). Doğruluk paydası OCR metni görülerek yeni etiket eklenmesiyle genişletilmedi.

Etiketli, yabancı olmayan araçların ham OCR CER'i (tekrarlanan okumalar bağımsız plaka örneği değildir):

OCR'a hiç ulaşmayan etiketli araçlar CER paydasına girmez. Özellikle arka erken profilinde CER'in0 olması bütün araçların okunduğu anlamına gelmez: iki güvenilir etiketli araçtan yalnız `51 DP 343` onaylanmıştır; `51 BP 402` kaçırılır. Final onay recall'i bu küçük etiketli alt kümede1/2'dir.

| Profil / video | Etiketli OCR gözlemi | Ham CER |
| --- | --- | --- |
| Easy GPU / mevcut zamanlama / turkish-test.mp4 | 11 | 64.29% |
| Easy GPU / mevcut zamanlama / vehicles.mp4 | 0 | — |
| Easy GPU / mevcut zamanlama / vehicles-2.mp4 | 0 | — |
| Easy GPU / mevcut zamanlama / turkish-rear-test.mp4 | 2 | 78.57% |
| Paddle CPU / mevcut zamanlama / turkish-test.mp4 | 11 | 21.43% |
| Paddle CPU / mevcut zamanlama / vehicles.mp4 | 0 | — |
| Paddle CPU / mevcut zamanlama / vehicles-2.mp4 | 0 | — |
| Paddle CPU / mevcut zamanlama / turkish-rear-test.mp4 | 2 | 7.14% |
| Paddle CPU / erken seçenek / turkish-test.mp4 | 16 | 26.45% |
| Paddle CPU / erken seçenek / vehicles.mp4 | 0 | — |
| Paddle CPU / erken seçenek / vehicles-2.mp4 | 0 | — |
| Paddle CPU / erken seçenek / turkish-rear-test.mp4 | 2 | 0.00% |
| Paddle CPU / erken tekrar / turkish-rear-test.mp4 | 2 | 0.00% |
| Easy GPU / erken seçenek / turkish-rear-test.mp4 | 2 | 78.57% |
| Paddle CPU / erken + küçük1 + padded / turkish-test.mp4 | 20 | 33.99% |
| Paddle CPU / erken + küçük1 + padded / turkish-rear-test.mp4 | 2 | 7.14% |


### Arka videoda küçülme ve kaçırma kanıtı

- Track14 / görsel `51 DP 343`: mevcut zamanlama f140 81×22px, ham `51DP 343`, confidence .9015. İkinci deneme f188 72×17px, ham `510P343`, confidence .8991; metin `51 OP 343` olur. Plaka alanı1782→1224px, yaklaşık %31 küçülür; yüksek confidence doğru plaka garantisi değildir. İki oy oluşmaz.
- Opt-in küçülen araç denemesi f140 ve f145'e bakar:81×22 ve82×24px, aynı doğru metin, confidence .9015/.9579; f145'te iki ayrı kareden `51 DP 343` onayı. Farklı ön işlemelerden oy üretilmedi. Aynı profil ayrı koşuda tekrarlandı ve aynı onay elde edildi.
- Track2: ilk karede model plaka bulamaz. Mevcut ilk OCR f90,56×15px. Bağımsız tarama f5'te74×18px plaka kutusu bulur. Opt-in f5'e ulaşır fakat ham sonuç `E34 1AU 210` hâlâ güvenilir Türk plaka sonucu değildir. Bu araç için görsel referans belirsiz tutulur; doğru onay iddiası yoktur.
- Görsel `51 BP 402` / track61: f420,78×23px, YOLOconfidence .4556 ile bağımsız taramada bulunur. Mevcut akış f348/f363/f412'de plaka bulamaz ve420'ye yeniden bakmaz. Yeni dar kapsamlı küçülme kuralı da bunu çözmez. Bu, büyük crop'un bile uygun karede tespit denenmezse OCR'a ulaşmadığını gösterir. `rear-direct` sonuçları doğrudan crop verildiğinde motor davranışını ayırır.

Okuma hakkı denetimi:

| Profil | Video | Tek takipte en çok OCR | Tek takipte en çok tespit |
| --- | --- | --- | --- |
| Easy GPU / mevcut zamanlama | turkish-test.mp4 | 2 | 17 |
| Easy GPU / mevcut zamanlama | vehicles.mp4 | 4 | 13 |
| Easy GPU / mevcut zamanlama | vehicles-2.mp4 | 1 | 8 |
| Easy GPU / mevcut zamanlama | turkish-rear-test.mp4 | 2 | 16 |
| Paddle CPU / mevcut zamanlama | turkish-test.mp4 | 2 | 17 |
| Paddle CPU / mevcut zamanlama | vehicles.mp4 | 4 | 13 |
| Paddle CPU / mevcut zamanlama | vehicles-2.mp4 | 1 | 8 |
| Paddle CPU / mevcut zamanlama | turkish-rear-test.mp4 | 2 | 16 |
| Paddle CPU / erken seçenek | turkish-test.mp4 | 4 | 19 |
| Paddle CPU / erken seçenek | vehicles.mp4 | 4 | 13 |
| Paddle CPU / erken seçenek | vehicles-2.mp4 | 1 | 9 |
| Paddle CPU / erken seçenek | turkish-rear-test.mp4 | 2 | 17 |
| Paddle CPU / erken tekrar | turkish-rear-test.mp4 | 2 | 17 |
| Easy GPU / erken seçenek | turkish-rear-test.mp4 | 2 | 16 |
| Paddle CPU / erken + küçük1 + padded | turkish-test.mp4 | 4 | 29 |
| Paddle CPU / erken + küçük1 + padded | turkish-rear-test.mp4 | 2 | 18 |


Mevcut temel bütçe8 OCR, yalnız ≥%50 kalite alanı artışında en çok2 recovery OCR; en çok32 model probu. Aynı kalite diliminde en çok2 OCR. Varsayılan minimum model aralığı15kare, henüz OCR yoksa durağan/geçersiz büyümede yeniden bakış90kare; OCR başladıktan sonra30kare. Minimum OCR aralığı5; aynı kalitedeki normal ikinci deneme30kare. Küçük crop'lar varsayılanda56×14altında OCR hakkı tüketmez. Arka video verisi problemi yalnız “uzakta8 hakkın tükenmesi” diye açıklamıyor: az sayıda OCR yapılıyor, uygun ilk/ikinci pencere kaçıyor. Tablodaki maksimumlar gözlenendir, teorik sınırla karıştırılmamalıdır.

Küçük plaka deneyi:48×10 altı hâlâ reddedilir; opt-in 0/1/2 düşük boyut denemesi aynı toplam bütçeyi paylaşır. Tek düşük boyut denemesi tek başına iki oy sağlayamaz; daha sonra daha büyük ikinci crop gerekir. `small-paddle-padded` yalnız ön+arka videoda deneydir, dört videoluk varsayılan karşılaştırmanın yerine geçmez. Başarı/yanlış/belirsiz sayıları tabloda ayrı tutulur; yalnız onay sayısı arttığı için etkinleştirilmez.

Bu birleşik deney belirgin bir regresyon da gösterdi: ön videoda108OCR ile `06 CAC 861` onaylanırken ham/erken profilin65OCR ile onayladığı `44 PH 009` kayboldu; arka videoda18OCR yapılmasına rağmen ham/erken profilin10OCR ile bulduğu `51 DP 343` onayı kayboldu. Ön videonun track2'sinde f0'da49×13 küçük başarısız okuma yapılmıştı; f391'de56×14 doğru okuma, ilk alan637px'e göre %25 iyileşme eşiği796.25px'i aşmadığı için aynı kalite döneminin ikinci hakkı oldu. Sonraki tespitler f419/f449'da kutu bulamadı; ham/erken profilin404/413 penceresi kaçtı. Yani8 toplam hakkın bitmesi gerekmeden **kalite dönemi kotası** erken tüketilebilir. Küçük denemelerin normal kaliteli dönemle etkileşimini ayırmak gelecekte `PlateReadSchedule` değişikliği ve bağımsız regresyon doğrulaması gerektirir; mevcut küçük seçenek bu nedenle etkinleştirilmedi.

## 7. Problemin aşamalara ayrılmış temel nedenleri

1. **Karakter tanıma:** görsel olarak okunur aynı native crop'larda Paddle daha fazla tam metin çıkarır. Easy'nin sadece entegrasyon kablosunu düzeltmekle aynı doğruluğa ulaşacağına kanıt yok. Ham, üretim ön işleme ve tek-satır kontrolü önceki deneyde ayrılmıştır; yeni CPU yolunda aynı referanslar tekrar çalıştırıldı.
2. **Piksel/optik kalite:** düşük çözünürlükte karakter ayrımı kaybolur. 56×14 güvenli bir evrensel okunabilirlik sınırı değildir: önceki52×11 `44 H 0241` padded ile okunmuştu. Buna karşılık türev tabloları büyütmenin kayıp bilgiyi her örnekte geri getirmediğini gösterir. Kör eşik gevşetmek güvenilir çözüm değildir.
3. **Tespit/crop:** önceki28 gerçek referansta araç kutusu24, bu araçlarda plaka kutusu23, IoU≥.5 doğru crop22 idi. Tam fotoğrafı plaka modeline doğrudan vermek28/28 kutu,27/28 IoU≥.5 verdi. Bunlar GT yardımlı teşhis fotoğraflarıdır; otomatik trafik takip recall'i değildir. Doğru22crop'ta önceki Paddle18/22, Easy4/22 tanıdı. Ham kutu/confidence/IoU `reference-detections.json` içindedir. Araç modeli kaçırdığı4 hedef OCR'a hiç ulaşmaz; bir yanlış crop ayrı tespit problemidir.
4. **Zamanlama:** uzaklaşan araçta “sonra daha iyi crop gelir” varsayımı geçersiz olabilir. Arka14 örneği motor+zamanlama birlikte düzelince doğru onay verir. Arka61 örneği kalan tespit-zamanlama boşluğunu gösterir. Erken yakın kareler sistematik OCR hatasını da tekrar edebilir; ön videodaki belirsiz ek onaylar başarı sayılmaz.
5. **Normalizasyon:** eski `L SH 4775→15 H 4775` iki ayrı karede aynı şekilde yanlış onaylanıyordu. Bu motorun ham karakterleri okuyamaması değildi; metni Türk formatına zorlama hatasıydı. FIX03 bunu genel kurallarla reddeder. Daha düşük confidence/gevşek regex/tek oy uygulanmadı.
6. **Kalıcı kayıt entegrasyonu:** ihlal, plaka onayından önce oluşursa eski kaydın plakasız kalması ayrı bir sorundu. Aşağıdaki sınırlı bağlantı bunu OCR başarısıyla karıştırmadan çözer.

### FIX-PLATE-07: geç plaka bağlantısı ve izole DB

İki gerçek karede güvenilir `51 DP 343` onayı elde edildikten sonra bu aşamaya geçildi. Yeni `LatePlateLinker` yalnız o koşuda Observer commit'iyle oluşan kayıt ID'sinin snapshot'ını kullanır. Video/track/tür, zaman, hız, limit, ceza, puan ve kanıt yolu eşleşmelidir. Boş plaka compare-and-set ile doldurulur; başka ihlalle paylaşılan araç satırı reddedilir. Takip grace süresi aşımı, uzamsal sıçrama veya tür değişimi pending bağı koparır. Açık session_factory ve aynı transaction içinde authorize callback gereklidir. Callback None varsayılanıyla eski davranış korunur; UI/service varsayılan bileşimi değiştirilmedi.

SQLite testleri yalnız proje dışı Lab/pytest dizinlerinde. Gerçek video+gerçek Paddle OCR ile ayrıca uçtan uca izole DB deneyi yapıldı: ihlal tetikleyicisi **sentetik130km/sa**, f140'da track14; bu gerçek hız/kalibrasyon/ceza testi değildir. Gerçek onay f145'te gelir. Sonuç: 1ihlal, 1araç; video7/track14, plaka `51 DP 343`. Özgün olay bildirimi plakasızdır ve yalnız1kez yapılır. Kayıttaki hız130, ceza3135, zaman/kanıt değişmedi. `real-video-late-link-result.json` ve `real-video-simulated-late-link.db` kanıttır. Gerçek uygulama DB'sine kayıt eklenmedi veya güncellenmedi.

## 8. En uygun motor ve karar gerekçesi

**Tanıma tercihi: PaddleOCR Latin PP-OCRv5 CPU oneDNN. Şimdiki üretim varsayılanı: EasyOCR korunmalı.** Paddle ayrı ortam ve küçük strateji arayüzüyle uygulanabilir; yeni GPU/Paddle-Torch DLL birlikteliğine ihtiyaç yok. FIX03 ile bilinen yabancı yanlış onay kaldırılmış, erken seçenekle iki farklı gerçek araçta güvenilir doğru onay elde edilmiştir.

Ancak ön videoda belirsiz onaylar vardır; bunları yanlış olmadı diye güvenlik başarısına çevirmek doğru değildir. Erken yakın kareler aynı sistematik hatayı tekrar edebilir. Performans koşuları da eşzamanlı oyun yükünden etkilenmiştir. Bu nedenle otomatik ceza/arşiv üretiminde varsayılan değişimini bu verilerle hemen açmayı önermiyorum. Önce belirsiz araçlara bağımsız güvenilir görüntü etiketi ve temiz GPU yükünde kabul testi; ardından kullanıcı onayıyla kontrollü Paddle pilotu uygundur. Easy'nin korunması mevcut doğruluk sorununun çözüldüğü anlamına gelmez; riskli varsayılan geçiş ertelenmiştir.

## 9. Önerilen entegrasyon değişiklikleri, FIX kayıtları ve kapsam

Öncelik1: yanlış normalizasyonu önleyen FIX03 ve başarısız worker'ın oy üretememesi. Öncelik2: Paddle CPU için kontrollü opt-in pilot ve bilinmeyen onayların manuel doğrulaması. Öncelik3: uzaklaşma/ekrana giriş penceresini sınırlı model probu içinde tekrar tasarlama; mevcut dar erken seçenek bütün kaçırmaları çözmüyor. Öncelik4: yalnız bağımsız doğrulama yarar gösterirse küçük crop/ön işleme kuralı. Kamera yakınlığı/odak/enstantane/çözünürlük iyileştirmesi kod gerektirmez; yeni YOLO modeli/eğitim bu kapsamda yapılmadı.

Kaynak gerektiren alanlar açıkça aşağıdadır; ekip arkadaşlarının diğer kaynakları değiştirilmedi. Her üretim değişikliğinin yanındaki `FIX-PLATE-03/04/05/06/07` yorumları amacı belirtir; geç plaka modülü ve pipeline süreklilik yorumu güvenlik sınırını açıklar. Mevcut FIX01/02 raporu korunur.

| FIX-PLATE | Dosya ve sınıf/metot satırları | Gerekçe | Geriye uyumluluk | Doğrulama | Önerilen commit mesajı (uygulanmadı) |
| --- | --- | --- | --- | --- | --- |
| 03 | cezai/vision/plate_reader.py — _plate_candidates: 93–136; normalize_plate: 148–185 | Yabancı il kodu uydurulmasını ve eşit maliyetli belirsiz onarımı reddet. Desteklenen O/D→0 onarımını yerli rakam/harf sınırıyla koru. | Public normalize_plate dönüş tipi değişmedi; bazı hatalı/esnek kabuller bilerek reddedilir. | 564/564 tam paket içinde ilgili normalizasyon/backend/pipeline regresyonları geçti | fix(plate): reject unsupported province repairs and ambiguous candidates |
| 04 | cezai/vision/ocr_strategies.py — IOCRStrategy: 29–35; EasyOCRStrategy: 59–76; PaddleOCRStrategy: 83–242 | Motor sözleşmesi; Easy varsayılan; Paddle ayrı CPU süreç, yerel modeller, zaman aşımı/istek kimliği/sonlandırma. | Paddle yalnız açık seçimle; hata sessiz motor değişimine veya oya dönüştürülmez. | 564/564 tam paket içinde ilgili normalizasyon/backend/pipeline regresyonları geçti | feat(ocr): add optional isolated CPU Paddle strategy |
| 04 | cezai/vision/paddle_worker.py — main: 19–61 | Torch yüklemeyen CPU oneDNN worker; gerçek PID ve süre metrikleri. | Uygulama paketini veya gerçek DB oturumunu açmaz. | 564/564 tam paket içinde ilgili normalizasyon/backend/pipeline regresyonları geçti | feat(ocr): add offline CPU recognition worker |
| 04 | cezai/vision/plate_reader.py — __init__: 191–253; read_text: 284–305; close: 307–311 | Backend enjeksiyonu; aynı Easy ön işleme ve eski .ocr ölçüm tutamacı; açık indirme izni. | Yeni constructor parametreleri sonda; Easy varsayılan. download_enabled varsayılanı False; isteyen açık True verebilir. | 564/564 tam paket içinde ilgili normalizasyon/backend/pipeline regresyonları geçti | refactor(plate): delegate recognition through OCR strategy |
| 05/06 | cezai/vision/plate_schedule.py — PlateReadSchedule: 7–74 | Küçük crop kotası ve küçülen araçta erken ikinci kare; toplam kotalar korunur. | İki seçenek de varsayılan kapalı; özgün örnekleme aynen korunur. | 4 yeni bütçe/zamanlama testi geçti; video regresyonları nedeniyle seçenekler kapalı | feat(plate): add bounded opt-in small and departing sampling |
| 04/07 | cezai/core/pipeline.py — VideoPipeline: 133–356 | Finally içinde OCR worker kapatma; süreklilikle bağlı, isteğe bağlı geç plaka callback. | Varsayılan callback None; ceza üretimi, ölçüm, Observer bildirimi değişmez. | 564/564 tam paket içinde ilgili normalizasyon/backend/pipeline regresyonları geçti | feat(pipeline): support guarded late plate enrichment and OCR cleanup |
| 07 | cezai/core/late_plate.py — LatePlateLinker: 8–69 | Yalnız tek bağlı ihlalin boş plakasını compare-and-set ile doldur; yetkiyi aynı işlemde denetle. | Şema/ceza/kanıt değişikliği ve yeni kayıt yok; paylaşılan araç satırı reddedilir. | 22 izole DB testi + gerçek video/sentetik ihlal bağlantısı başarılı | feat(plate): safely link confirmed late plates to committed events |
| 04 | tools/paddle_cpu/setup_worker.py — main: 17–51 | 64 sabit/hashi belirtilmiş paket, dört model dosyası, çevrimdışı yeni harici ortam. | Mevcut .venv veya hedef ortamın üzerine kurmaz; uygulama başlangıcında çalışmaz. | Temiz CPU kurulum başarılı; hash-lock offline dry-run başarılı | build(ocr): document reproducible hash-locked CPU worker setup |


| Destek dosyası | Satır kapsamı | İçerik |
| --- | --- | --- |
| tests/test_ocr_integration.py | 1–219 | Regresyon testleri |
| tests/test_late_plate.py | 1–145 | Regresyon testleri |
| tests/test_plate_optimization.py | 1–277 | Regresyon testleri |
| tools/paddle_cpu/requirements.lock | 1–65 | Sabit bağımlılıklar / model hashleri / kurulum ve seçim sözleşmesi |
| tools/paddle_cpu/model-manifest.json | 1–26 | Sabit bağımlılıklar / model hashleri / kurulum ve seçim sözleşmesi |
| tools/paddle_cpu/README.md | 1–70 | Sabit bağımlılıklar / model hashleri / kurulum ve seçim sözleşmesi |


Testler: `tests/test_ocr_integration.py` yabancı/pozitif onarımlar,81il kodu,iki kare oyu,NaN/∞ confidence,motor seçimi,offline başlangıç,PID/protokol/timeout/kapatma; `tests/test_plate_optimization.py` erken/küçük bütçe sınırları; `tests/test_late_plate.py` izolasyon,kimlik/alan/izin uyuşmazlığı,idempotence,paylaşılan satır ve takip kopması. Final tüm test sonucu: **564test, 0hata/başarısızlık** (`tests-final.xml`, `tests-final.log`). Başlangıçtaki413testin tamamı ayrıca bu geliştirmede değişikliklerden sonra413/413 geçmiştir (`tests-existing.xml`). Önceden var olan testler silinmedi veya gevşetilmedi. Önerilen test commit mesajı: `test(plate): cover foreign repairs OCR isolation sampling and late-link safety` — commit yapılmadı.

Başarısız/terkedilen denemeler:

- İlk O→0-only normalizasyon adayı doğru `D6PJ213→06 PJ 213` onarımını kaybetti. Audit bunu gösterdi; D için de native rakam+harf sınırına dayalı genel onarım ve test eklendi. Son audit'te doğru eski örnek kaybı yok.
- Windows venv `python.exe` yönlendiricisinin PID'si ilk kaynak ölçümünde gerçek worker yerine4MiB/0CPU gösteriyordu. Gerçek worker PID'si artık hazır cevabından alınır ve process ağacına aidiyeti doğrulanır; ilk `baseline-cpu-paddle` worker RAM/CPU değerleri geçersizdir ve yeni performans tablosuna alınmadı. Timeout/close testleri gerçek native PID'nin de kapanmasını denetler.
- İlk hash-lock dry-run'ında setuptools bağımlılığı eksikti;64paketlik tamamlanmış lock ile yeniden doğrulama geçti. Başarısız log silinmedi.
- Ham/padded/height-rule evrensel üstün diye sunulmaz. Küçük/erken deneyler, belirsiz onaylar ve çözülmeyen51BP402 açıkça raporlandı. Varsayılanlara uygulanmadı.
- Sıralı FPS ölçümlerindeki büyük fark motor hızlanması sanılmadı; eşzamanlı Forza GPU yükü saptandı ve sınırlama olarak kaydedildi.

## 10. Dosya bütünlüğü ve Git durumu

Başlangıç yedekleri `before/`, ilk hash'ler `initial-hashes.csv`, özgün Git farkı `existing-changes.patch`, son hash'ler `final-hashes.csv`, fark hükmü `integrity-final.json`. Başlangıçta Git zaten kirliydi; Observer/speed/video_reader/database/report kaynaklarındaki önceden mevcut değişiklikler bu göreve mal edilmez.

Başlangıçta mevcut olup sonradan değişen dosyalar:

| Başlangıçta mevcut olup bu görevde değişen dosya |
| --- |
| cezai\core\pipeline.py |
| cezai\vision\plate_reader.py |
| cezai\vision\plate_schedule.py |
| tests\test_plate_optimization.py |


Yeni dosyalar (sonradan kullanıcı tarafından eklenen video ayrıca belirtilir):

| Eklenen dosya / kullanıcı videosu |
| --- |
| cezai\core\late_plate.py |
| cezai\vision\ocr_strategies.py |
| cezai\vision\paddle_worker.py |
| docs\FINAL_PLATE_INTEGRATION_REPORT.md |
| tests\test_late_plate.py |
| tests\test_ocr_integration.py |
| tools\paddle_cpu\model-manifest.json |
| tools\paddle_cpu\README.md |
| tools\paddle_cpu\requirements.lock |
| tools\paddle_cpu\setup_worker.py |
| videos\turkish-rear-test.mp4 |


Başlangıç 169 / bitiş 180 envanter dosyası. `.venv`: 38532→38532 dosya, **0ad/sayım/boyut/mtime farkı**. Bu metadata denetimidir; tüm venv dosyaları için başlangıç SHA karşılaştırması diye sunulmaz. Kaynaklar ve model/video dosyaları için mevcut başlangıç SHA-256 karşılaştırılmıştır; izinli dört mevcut dosya dışındaki başlangıçta hash alınabilen dosyalar değişmemiştir. YOLO ağırlıkları değişmedi.

Yeni arka video SHA-256: `B7B1FBAD2E10084A448BCDC53C9D7D3E6F68FCCEDED84DDD4A322446C7B764D2`; eklenirken kaydedilen hash ile aynıdır. `videos/*.mp4` Git ignore kapsamındadır; arka videonun status'ta görünmemesi yok sayıldığı anlamına gelmez.

**DB hash sınırı:** gerçek `cezai.db` başlangıçta kilitli olduğundan ilk SHA alınamamıştı. Bu yüzden DB'nin byte düzeyinde değişmediği iddia edilemez; testlerin yazmaları yalnız açıkça enjekte edilen izole DB'leredir. Gerçek DB'ye deneysel yazma çağrısı yapılmadı. Eksik başlangıç hash'i raporda gizlenmedi.

Branch `feature/frontend-oop`, staged fark `boş`. Commit/staging/push/merge yapılmadı. Üretim varsayılanı EasyOCR; Paddle'a geçiş kullanıcının son onayını bekler.
