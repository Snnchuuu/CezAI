"""Offline, observer-free plate benchmark; writes only to --output.

Use --code-root to compare a preserved checkout with the working sources.
Never calls the UI preparation service or opens the application's database.
"""

import argparse
import ctypes
import gc
import json
import os
from pathlib import Path
import sys
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--videos", nargs="+", default=["turkish-test.mp4", "vehicles.mp4", "vehicles-2.mp4"])
    args = parser.parse_args()
    root, assets, output = (p.resolve() for p in (args.code_root, args.assets_root, args.output))
    output.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    # Relative database defaults, if imported, must resolve outside the project.
    os.chdir(output)
    import cv2
    import numpy as np
    import torch
    from cezai.core.pipeline import VideoPipeline
    from cezai.vision.detector import VehicleDetector
    from cezai.vision.plate_reader import PlateReader, normalize_plate
    from cezai.vision.tracker import VehicleTracker

    cv2.setNumThreads(2)
    torch.set_num_threads(4)

    def memory():
        if os.name != "nt":
            return None
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
                (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize",
                "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        handle = ctypes.windll.kernel32.GetCurrentProcess
        handle.restype = ctypes.c_void_p
        get = ctypes.windll.psapi.GetProcessMemoryInfo
        get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        if not get(handle(), ctypes.byref(c), c.cb):
            return None
        return {"rss_mib": c.WorkingSetSize / 2**20, "process_peak_rss_mib": c.PeakWorkingSetSize / 2**20}

    class OutsideView:
        def transform_point(self, point):
            return point
        def is_inside_target_area(self, point):
            return False

    class Measurements:
        def clear_track(self, track_id):
            pass

    summaries = []
    for video in args.videos:
        destination = output / Path(video).stem
        destination.mkdir(exist_ok=True)
        events = (destination / "events.jsonl").open("w", encoding="utf-8")
        def emit(row):
            events.write(json.dumps(row, ensure_ascii=False) + "\n")

        counts = dict(plate_detection_attempts=0, plate_boxes=0, ocr_calls=0,
                      raw_ocr_calls=0, raw_ocr_segments=0, format_candidates=0, accepted_readings=0)
        context = {"frame": -1, "track": -1}
        initialization = perf_counter()
        plates = PlateReader(str(assets / "models/plate_best.pt"), download_enabled=False)
        tracker = VehicleTracker(VehicleDetector(str(assets / "models/yolov8n.pt")))
        inner_update, inner_detect, inner_text, inner_ocr = plates.update, plates.detect_plate, plates.read_text, plates.ocr

        class OCR:
            def readtext(self, *a, **kw):
                result = inner_ocr.readtext(*a, **kw)
                counts["ocr_calls"] += 1
                counts["raw_ocr_calls"] += bool(result)
                counts["raw_ocr_segments"] += len(result)
                emit(dict(kind="ocr", **context, items=[dict(text=t, confidence=float(c),
                          box=np.asarray(b).tolist()) for b, t, c in result]))
                return result
        plates.ocr = OCR()

        def update(tid, frame, box, index):
            context.update(frame=index, track=tid)
            return inner_update(tid, frame, box, index)

        def detect(crop):
            counts["plate_detection_attempts"] += 1
            box = inner_detect(crop)
            counts["plate_boxes"] += box is not None
            emit(dict(kind="detection", **context, box=box, crop_size=list(crop.shape[:2])))
            return box

        def read_text(crop):
            result = inner_text(crop)
            counts["format_candidates"] += normalize_plate(result.raw_text) is not None
            counts["accepted_readings"] += result.is_valid
            emit(dict(kind="reading", **context, size=list(crop.shape[:2]), raw=result.raw_text,
                      confidence=result.confidence, valid=result.is_valid, text=result.text))
            if result.is_valid:
                cv2.imwrite(str(destination / f"accepted_f{context['frame']}_t{context['track']}.png"), crop)
            return result

        plates.update, plates.detect_plate, plates.read_text = update, detect, read_text
        pipeline = VideoPipeline(str(assets / "videos" / video), video_id=1,
            view_transformer=OutsideView(), speed_limits={"car": 120, "truck": 90, "bus": 100, "motorcycle": 100},
            tracker_factory=lambda: tracker, plate_reader_factory=lambda: plates,
            measurement_factory=lambda *a: Measurements(), require_confirmed_plate=True)
        init_seconds = perf_counter() - initialization
        seen, confirmed = set(), {}
        frames, observations, sampled_peak = 0, 0, 0
        source_fps = None
        start = perf_counter()
        for result in pipeline.run():
            frames += 1
            source_fps = result.source_fps
            observations += len(result.vehicles)
            for v in result.vehicles:
                seen.add(v.track_id)
                if v.license_plate:
                    if v.track_id not in confirmed:
                        confirmed[v.track_id] = dict(text=v.license_plate, frame=result.frame_idx)
                        cv2.imwrite(str(destination / f"confirmed_f{result.frame_idx}_t{v.track_id}.jpg"), result.frame)
                    emit(dict(kind="confirmed", frame=result.frame_idx, track=v.track_id, text=v.license_plate))
            if frames % 120 == 0:
                usage = memory()
                if usage:
                    sampled_peak = max(sampled_peak, usage["rss_mib"])
                print(video, frames, counts, flush=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
        summary = dict(video=video, frames=frames, track_ids=len(seen), observations=observations,
            **counts, confirmed=confirmed, confirmed_track_ids=len(confirmed), analysis_seconds=elapsed,
            analysis_fps=frames / elapsed, initialization_seconds=init_seconds, memory=memory(),
            sampled_peak_rss_mib=sampled_peak, device=plates.device,
            source_fps=source_fps, smart_scheduling=getattr(plates, "smart_scheduling", False),
            plate_confidence=plates.confidence_threshold, ocr_confidence=plates.min_ocr_confidence,
            min_votes=plates.min_votes, torch_threads=torch.get_num_threads(), opencv_threads=cv2.getNumThreads(),
            cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if torch.cuda.is_available() else None)
        (destination / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        summaries.append(summary)
        events.close()
        print("DONE", json.dumps(summary, ensure_ascii=False), flush=True)
        del pipeline, tracker, plates, inner_update, inner_detect, inner_text, inner_ocr
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    (output / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
