# Plaka Veri Seti (Ahmet Kıymık)

## Kaynaklar
| Kaynak | Açıklama | Lisans |
|---|---|---|
| [Turkish Number Plates](https://universe.roboflow.com/plakatanima-vnt3k/turkish-number-plates) (Roboflow Universe, plakatanima) | Etiketli Türk plaka görüntüleri, 1 sınıf | CC BY 4.0 |
| Kendi test videolarımız | `tools/extract_vehicles.py` ile çıkarılan araç kırpıntıları, Roboflow Annotate ile etiketlendi | – |

CC BY 4.0 gereği kaynak raporda belirtilmelidir.

## Format
YOLOv8 (Ultralytics) formatı, tek sınıf: `license_plate`

```
dataset/
├── videos/          # kesilmiş test klipleri (git'e eklenmez)
├── vehicle_crops/   # videolardan çıkarılan araç görüntüleri (git'e eklenmez)
├── frames/          # tam kareler, isteğe bağlı (git'e eklenmez)
└── README.md
```
Eğitim verisi Roboflow'da tutulur ve Colab'da indirilir (`notebooks/train_plate_model.ipynb`),
repo büyümesin diye görüntüler git'e eklenmez.

## Adımlar
1. **Veri toplama:** `python tools/extract_vehicles.py <video> --start 10 --end 40 --every 10`
2. **Etiketleme:** Roboflow'da projeyi fork et → `vehicle_crops/` yükle → plakaları kutula → yeni sürüm oluştur
   (Resize 640, brightness ±25%, blur 1px, rotation ±10°)
3. **Eğitim:** `notebooks/train_plate_model.ipynb` Colab'da (T4 GPU) çalıştır → `plate_best.pt`
4. **Test:** `python tools/demo_plate_reader.py dataset/videos/<klip>.mp4`

## Sonuçlar
| Metrik | Değer |
|---|---|
| Eğitim / doğrulama / test görüntü sayısı | _doldurulacak_ |
| mAP50 | _doldurulacak_ |
| mAP50-95 | _doldurulacak_ |
| OCR ile geçerli plaka okuma oranı | _doldurulacak_ |
