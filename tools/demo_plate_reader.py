"""Görev 4 - plaka okuyucuyu bir video üzerinde uçtan uca dener.

VehicleTracker (Sinan) + PlateReader (Ahmet) birlikte çalışır; her araç için
okunan plakayı ekrana yazar ve isteğe bağlı olarak işaretlenmiş videoyu kaydeder.

    python tools/demo_plate_reader.py dataset/videos/test.mp4
    python tools/demo_plate_reader.py test.mp4 --save out.mp4 --max-frames 600
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cezai.vision.plate_reader import PlateReader  # noqa: E402
from cezai.vision.tracker import VehicleTracker  # noqa: E402
from cezai.vision.video_reader import VideoReader  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--model", default="models/plate_best.pt")
    parser.add_argument("--save", default=None, help="İşaretlenmiş videoyu kaydet")
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    tracker = VehicleTracker()
    plates = PlateReader(model_path=args.model)

    with VideoReader(args.video) as video:
        print(video)
        writer = None
        if args.save:
            writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                     video.fps, (video.width, video.height))
        printed: dict[int, str] = {}
        for idx, frame in video.read_frames(max_frames=args.max_frames):
            tracks = tracker.track(frame)
            annotated = tracker.draw_tracks(frame, tracks, draw_trails=False)
            for t in tracks:
                plate = plates.update(t.track_id, frame, t.bbox, idx)
                if plate and printed.get(t.track_id) != plate:
                    printed[t.track_id] = plate
                    print(f"kare {idx:5d}  #{t.track_id:<4} {t.class_name:<10} {plate}")
                x1, _, _, y2 = map(int, t.bbox)
                cv2.putText(annotated, PlateReader.label(plate), (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if writer is not None:
                writer.write(annotated)
        if writer is not None:
            writer.release()

    read = sum(1 for p in printed.values() if p)
    seen = len(tracker.tracks_history)
    print(f"\n{seen} araç izlendi, {read} plakası okundu.")


if __name__ == "__main__":
    main()
