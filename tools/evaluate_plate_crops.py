"""Evaluate OCR variants on an external visually reviewed JSON manifest.

Each item has path, frame, track, expected (compact text or null), reliable.
Labels are evaluation data only; this tool never alters application sources.
"""

import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics")
    import cv2
    import easyocr
    import numpy as np
    import torch
    from cezai.vision.plate_reader import PlateReader, normalize_plate
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    ocr = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), download_enabled=False)

    def perspective(gray):
        # Only a visible enclosing plate border supplies a defensible homography.
        edges = cv2.Canny(gray, 60, 180)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        h, w = gray.shape
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
            corners = cv2.approxPolyDP(contour, .02 * cv2.arcLength(contour, True), True)
            if len(corners) != 4 or not cv2.isContourConvex(corners) or cv2.contourArea(corners) < h*w*.65:
                continue
            points = corners.reshape(4, 2).astype(np.float32)
            sums, diffs = points.sum(axis=1), np.diff(points, axis=1).ravel()
            ordered = np.array([points[sums.argmin()], points[diffs.argmin()],
                                points[sums.argmax()], points[diffs.argmax()]], np.float32)
            if len(np.unique(ordered, axis=0)) != 4:
                continue
            target = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], np.float32)
            return cv2.warpPerspective(gray, cv2.getPerspectiveTransform(ordered, target), (w, h))
        return None

    results = []
    for sample in json.loads(args.manifest.read_text(encoding="utf-8-sig")):
        image = cv2.imread(sample["path"])
        if image is None:
            raise ValueError(f"Cannot read {sample['path']}")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        up = cv2.resize(gray, None, fx=60/gray.shape[0], fy=60/gray.shape[0], interpolation=cv2.INTER_CUBIC)
        rectify = perspective(gray)
        variants = {"clahe": PlateReader._preprocess(image), "bicubic": up,
            "otsu": cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
            "adaptive": cv2.adaptiveThreshold(up, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 9),
            "padding": cv2.copyMakeBorder(up, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=255),
            "perspective": PlateReader._preprocess(rectify) if rectify is not None else None}
        for variant, processed in variants.items():
            if processed is None:
                results.append(dict(**sample, variant=variant, applicable=False))
                continue
            items = ocr.readtext(processed, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", detail=1)
            items.sort(key=lambda x: x[0][0][0])
            # Preserve separate tokens and their coordinates for segment-merge review.
            raw = "".join(t for _, t, _ in items)
            confidence = float(np.mean([c for _, _, c in items])) if items else 0.
            normalized = normalize_plate(raw)
            compact = (normalized or "").replace(" ", "")
            accepted = normalized is not None and confidence >= .30
            labeled = sample["reliable"] and sample["expected"] is not None
            results.append(dict(**sample, variant=variant, applicable=True, raw=raw,
                normalized=normalized, confidence=confidence, accepted=accepted,
                exact=(compact == sample["expected"]) if labeled else None,
                accepted_wrong=(accepted and compact != sample["expected"]) if labeled else None,
                items=[dict(text=t, confidence=float(c), box=np.asarray(b).tolist()) for b, t, c in items]))
        print(sample["frame"], sample["track"], flush=True)
    (output / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {}
    for variant in variants:
        rows = [r for r in results if r["variant"] == variant and r.get("applicable")]
        summary[variant] = dict(applicable=len(rows), reliable=sum(r["exact"] is not None for r in rows),
            exact=sum(r["exact"] is True for r in rows),
            accepted_exact=sum(r["exact"] is True and r["accepted"] for r in rows),
            accepted_wrong=sum(r["accepted_wrong"] is True for r in rows))
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
