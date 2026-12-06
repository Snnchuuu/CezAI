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
| Veri seti | Turkish Number Plates **v2** (2.246 özgün görüntü, artırma ile 5.484) |
| Eğitim / doğrulama / test görüntü sayısı | 4.857 / 419 / 208 |
| Model | YOLOv8n, 60 epoch, 640 px, Colab T4 GPU (~65 dk) |
| Precision | 0,970 |
| Recall | 0,966 |
| mAP50 | 0,976 |
| mAP50-95 | 0,838 |
| Tespit süresi | 2,5 ms / görüntü (T4) |
| OCR testi (12 rastgele test görüntüsü) | 8 geçerli, 2 yabancı plaka doğru reddedildi, 0 yanlış plaka |

**Not:** İlk OCR testinde plakanın solundaki mavi TR şeridi bir karakter olarak okunup
"38 PD 369" yerine "73 BPD 369" (geçerli görünen ama yanlış) plaka üretildi. `normalize_plate`
artık ilk karakter atılmış hali de dener; iki farklı plaka eşit olasıysa "Okunamadı" döner.
Başına fazladan karakter eklenmiş 20.000 simüle okumada yanlış plaka oranı %38 → %0,
doğru okuma %0 → %44 oldu.
