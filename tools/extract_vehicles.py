"""Görev 1 - Test videoları & veri toplama aracı.

Bir otoyol videosundan:
  1) istenen aralığı test klibi olarak keser  -> dataset/videos/
  2) her N karede bir araçları (YOLOv8n, COCO) bulup kırpar -> dataset/vehicle_crops/
  3) isteğe bağlı tam kareleri kaydeder (etiketleme için) -> dataset/frames/

Kırpılan araç görüntüleri Roboflow'a yüklenip plaka etiketlenir; tam kareler de
test için kullanılabilir.

Örnek:
    python tools/extract_vehicles.py video.mp4 --start 10 --end 40 --every 10
    python tools/extract_vehicles.py video.mp4 --no-clip --save-frames

Not: Bu script cezai paketini import etmez (veritabanı bağımlılığı olmadan çalışır).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def main() -> None:
    parser = argparse.ArgumentParser(description="CezAI test klibi ve araç kırpıntısı çıkarıcı")
    parser.add_argument("video", help="Kaynak video (.mp4/.avi)")
    parser.add_argument("--out", default="dataset", help="Çıktı klasörü (varsayılan: dataset)")
    parser.add_argument("--start", type=float, default=0.0, help="Başlangıç saniyesi")
    parser.add_argument("--end", type=float, default=None, help="Bitiş saniyesi (varsayılan: video sonu)")
    parser.add_argument("--every", type=int, default=10, help="Kaç karede bir araç kırpılsın")
    parser.add_argument("--conf", type=float, default=0.5, help="YOLO güven eşiği")
    parser.add_argument("--min-width", type=int, default=120,
                        help="Bundan dar araçları atla (plakası okunamayacak kadar küçük)")
    parser.add_argument("--no-clip", action="store_true", help="Test klibi kaydetme")
    parser.add_argument("--save-frames", action="store_true", help="Tam kareleri de kaydet")
    parser.add_argument("--model", default="yolov8n.pt")
    args = parser.parse_args()

    from ultralytics import YOLO  # ağır import, --help hızlı açılsın diye burada

    src = Path(args.video)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"Video açılamadı: {src}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start_f = int(args.start * fps)
    end_f = min(total, int(args.end * fps)) if args.end else total
    print(f"{src.name}: {w}x{h} @ {fps:.1f} FPS, kareler {start_f}-{end_f}")

    out = Path(args.out)
    crops_dir = out / "vehicle_crops"
    frames_dir = out / "frames"
    crops_dir.mkdir(parents=True, exist_ok=True)
    if args.save_frames:
        frames_dir.mkdir(parents=True, exist_ok=True)

    writer = None
    if not args.no_clip:
        (out / "videos").mkdir(parents=True, exist_ok=True)
        clip_path = out / "videos" / f"{src.stem}_{int(args.start)}-{int(end_f / fps)}s.mp4"
        writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    model = YOLO(args.model)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    n_crops = 0
    for idx in range(start_f, end_f):
        ok, frame = cap.read()
        if not ok:
            break
        if writer is not None:
            writer.write(frame)
        if (idx - start_f) % args.every:
            continue

        if args.save_frames:
            cv2.imwrite(str(frames_dir / f"{src.stem}_f{idx:06d}.jpg"), frame)

        result = model.predict(frame, classes=list(VEHICLE_CLASSES), conf=args.conf, verbose=False)[0]
        for j, (box, cls) in enumerate(zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist())):
            x1, y1, x2, y2 = map(int, box)
            if x2 - x1 < args.min_width:
                continue
            crop = frame[max(0, y1):y2, max(0, x1):x2]
            name = f"{src.stem}_f{idx:06d}_{j}_{VEHICLE_CLASSES[int(cls)]}.jpg"
            cv2.imwrite(str(crops_dir / name), crop)
            n_crops += 1

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Test klibi: {clip_path}")
    print(f"{n_crops} araç kırpıntısı -> {crops_dir}")


if __name__ == "__main__":
    main()
