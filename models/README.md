# Modeller

- `plate_best.pt` – YOLOv8n plaka tespit modeli (`notebooks/train_plate_model.ipynb` ile eğitildi).
  `cezai/vision/plate_reader.py` varsayılan olarak bu yolu kullanır.
- `plate_best.pt` mevcut takip edilen ekip ağırlığıdır; `.gitignore` bunu takipten çıkarmaz.
- `yolov8n.pt` (araç tespiti) ayrıca `models/` altına hazırlanmalıdır; takip edilmez.
  Standart uygulama başlangıç kontrolü eksik dosyada açık hata verir, analiz sırasında indirmeye güvenmez.
  Resmî Ultralytics hazırlık adımı ve EasyOCR cache bilgisi ana README içindedir.
