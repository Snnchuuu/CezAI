"""Synchronous, single-use video sessions; no GUI or implicit database writes.

SpeedEstimator reports freshness directly; invalid/stale values are display-only.
Use a fresh pipeline (and fresh component factories) for each video session.
"""

from collections.abc import Callable, Iterator, Mapping #importing necessary abstract base classes to define the interface
from dataclasses import dataclass #importing dataClass to create necessary data structures
from datetime import datetime #importing datetime to handle time-related operations
from functools import lru_cache #importing lru_cache to cache the results of expensive function calls and reuse them when the same inputs occur again
import math #importing math to use some specific mathematical functions
import os   #importing os to handle operating system related operations
from pathlib import Path    #importing Path from pathlib to handle filesystem paths in an object-oriented way
from time import perf_counter   #importing perf_counter to measure the performance of code execution
from typing import Protocol #importing Protocol from typing to define structural subtyping for classes

import cv2  #importing OpenCV library for computer vision tasks
import numpy as np  #importing NumPy library for numerical operations and array manipulations
from PIL import Image, ImageDraw, ImageFont #importing Python Imaging Library (PIL) modules for image processing and drawing text on images

"""
Importing various modules from the cezai core, vision and penalty packages to handle vehicle detection, tracking, speed estimation, license plate reading, and penalty calculation. 
These modules provide the necessary functionality to process video frames, detect vehicles, estimate their speed, read license plates, 
and determine if any violations have occurred based on predefined speed limits.
"""
from cezai.core.interfaces import IViolationSubject
from cezai.core.observers import ViolationEvent, ViolationSubject
from cezai.core.plate_history import PlateHistory
from cezai.core.vehicle_factory import VehicleFactory
from cezai.core.vehicles import Vehicle
from cezai.penalty.strategies import HighwayPenaltyStrategy
from cezai.vision.detector import VehicleDetector
from cezai.vision.homography import ViewTransformer
from cezai.vision.plate_reader import PlateReader
from cezai.vision.speed_estimator import SpeedEstimator, SpeedMeasurement
from cezai.vision.tracker import VehicleTracker
from cezai.vision.video_reader import VideoReader


class MeasurementSource(Protocol):
    """Future estimator adapter contract; validity must be established upstream."""

    def update(self, track_id: int, point: tuple[float, float], frame_idx: int) -> SpeedMeasurement: ...
    def clear_track(self, track_id: int) -> None: ...


class LegacySpeedAdapter:
    """Deprecated compatibility seam; not used by the default pipeline.

    Kept fail-closed for callers/tests from the previous integration stage.
    """

    def __init__(self, estimator: SpeedEstimator) -> None:
        self.estimator = estimator

    def update(self, track_id: int, point: tuple[float, float], frame_idx: int) -> SpeedMeasurement:
        value = self.estimator.update(track_id, point, frame_idx)
        display = self.estimator.get_speed(track_id)
        return SpeedMeasurement(
            display, False, False,
            "insufficient_or_invalid" if value is None else "freshness_unverified",
        )

    def clear_track(self, track_id: int) -> None:
        self.estimator.clear_track(track_id)


@dataclass(frozen=True)
class VehicleObservation:
    """VehicleObservation is a snapshot of a vehicle's state in one frame, for reporting and annotation."""
    track_id: int
    vehicle_type: str
    license_plate: str | None
    speed_limit: float
    measurement: SpeedMeasurement
    inside_measurement_area: bool | None = None
    penalizable: bool = False
    normalized_bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class FrameResult:
    """FrameResult is a snapshot of the pipeline's state after processing one frame."""
    frame_idx: int
    video_time_seconds: float
    frame: np.ndarray
    vehicles: tuple[VehicleObservation, ...]
    violations: tuple[ViolationEvent, ...]
    source_fps: float | None = None
    processed_frames: int = 0
    analysis_seconds: float = 0.0
    normalized_roi: tuple = ()


@lru_cache(maxsize=8)
def _evidence_font(size):
    """Load a TrueType font for evidence banners, or fall back to the default PIL font."""
    for path in (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/arial.ttf",
                 Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                 Path("/System/Library/Fonts/Supplemental/Arial.ttf")):
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _marked_evidence(frame, track, speed, limit):
    """Mark only this event's track, in original pixels, on an owned BGR copy."""
    output = frame.copy()   #Creade a copy of the original frame to avoid modifying it directly. Used to protect the original frame form being altered.
    height, width = output.shape[:2]
    x1, y1, x2, y2 = track.bbox # unpacking the bounding box coordinates of the detected vehicle from the track object.
    x1, x2 = (max(0, min(width - 1, int(x))) for x in (x1, x2))
    y1, y2 = (max(0, min(height - 1, int(y))) for y in (y1, y2))
    thickness = max(2, round(min(width, height) / 360))
    cv2.rectangle(output, (x1, y1), (x2, y2), (0, 0, 255), thickness)
    names = {"car": "Otomobil", "truck": "Kamyon", "bus": "Otobüs", "motorcycle": "Motosiklet"}
    lines = (f"Takip ID: {track.track_id} | {names.get(track.class_name, track.class_name)}",
             f"Hız: {speed:.2f} km/sa | Limit: {limit:g} km/sa")
    lines = tuple(line.replace(".", ",") for line in lines)
    font = _evidence_font(max(12, round(min(width, height) / 60)))
    line_height = font.getbbox("AgİıÜü")[3] + 8
    label_width = min(width, int(max(font.getlength(line) for line in lines)) + 16)
    label_height = min(height, line_height * len(lines) + 8)
    left = min(x1, width - label_width)
    top = y1 - label_height - thickness if y1 >= label_height + thickness else min(y2 + thickness, height - label_height)
    # Render only the small banner with Pillow: OpenCV's Hershey fonts omit Turkish glyphs.
    banner = Image.new("RGB", (label_width, label_height), (145, 0, 0))
    draw = ImageDraw.Draw(banner)
    for i, line in enumerate(lines):
        draw.text((8, 4 + i * line_height), line, font=font, fill=(255, 255, 255))
    output[top:top + label_height, left:left + label_width] = np.asarray(banner)[:, :, ::-1]
    return output


def _new_tracker() -> VehicleTracker:
    # A new detector/model is required too: tracker.reset() only clears trails.
    return VehicleTracker(detector=VehicleDetector())


def _new_measurements(view: ViewTransformer, fps: float) -> SpeedEstimator:
    return SpeedEstimator(view, fps)


class VideoPipeline:
    """One video, one iteration, fail-fast notifications with no automatic retry.

    Factories MUST return new stateful components for each pipeline instance.
    video_id must identify an existing video when DatabaseLoggingObserver is used.
    evidence_writer(event, frame_idx, video_time_seconds) must save the snapshot
    successfully and return its path, or raise. No writer means no saved image.
    """

    def __init__(   
        self,
        video_path: str,
        *,
        video_id: int | None,
        view_transformer: ViewTransformer,
        speed_limits: Mapping[str, float],
        subject: IViolationSubject | None = None,
        strategy: HighwayPenaltyStrategy | None = None,
        evidence_writer: Callable[[ViolationEvent, int, float], str] | None = None,
        reader_factory: Callable = VideoReader,
        tracker_factory: Callable = _new_tracker,
        plate_reader_factory: Callable = PlateReader,
        measurement_factory: Callable = _new_measurements,
        clock: Callable[[], datetime] = datetime.now,
        annotate_frames: bool = False,
        require_confirmed_plate: bool = False,
        backfill_late_plate: bool = False,
        preview_only: bool = False,
        plate_history_grace_frames: int | None = None,
    ) -> None:
        self.preview_only = preview_only
        if preview_only:
            if video_id is not None or subject is not None or evidence_writer is not None:
                raise ValueError("Preview must not have recording targets.")
        elif isinstance(video_id, bool) or not isinstance(video_id, int):
            raise TypeError("video_id must be an integer.")
        elif video_id <= 0:
            raise ValueError("video_id must be positive.")
        # Validate configuration before opening videos or loading models.
        self.speed_limits = dict(speed_limits)
        for name, limit in self.speed_limits.items():
            VehicleFactory.create_vehicle(name, 0, limit)
        if not self.speed_limits:
            raise ValueError("At least one speed limit is required.")
        self.video_path, self.video_id = video_path, video_id
        self.view = view_transformer
        self.subject = subject if subject is not None else ViolationSubject()
        self.strategy = strategy if strategy is not None else HighwayPenaltyStrategy()
        self.evidence_writer, self.clock = evidence_writer, clock
        self.reader_factory, self.tracker_factory = reader_factory, tracker_factory
        self.plate_reader_factory = plate_reader_factory
        self.measurement_factory = measurement_factory
        self._started = False
        self.annotate_frames = annotate_frames
        self.require_confirmed_plate = require_confirmed_plate
        self.backfill_late_plate = backfill_late_plate
        if plate_history_grace_frames is not None and (
                isinstance(plate_history_grace_frames, bool)
                or not isinstance(plate_history_grace_frames, int) or plate_history_grace_frames < 0):
            raise ValueError("plate_history_grace_frames must be a nonnegative integer or None.")
        self.plate_history_grace_frames = plate_history_grace_frames

    def run(self, *, should_stop: Callable[[], bool] | None = None) -> Iterator[FrameResult]:
        """Iterate within contextlib.closing() if the consumer may break early.

        Stop is cooperative between frames. All state is local to this run.
        Errors propagate unchanged; cleanup failures become exception notes when
        another error is already active. No delivery success is inferred from
        earlier observers, and a failed session cannot be restarted.
        """
        if self._started:
            raise RuntimeError("A video pipeline session can only run once.")
        self._started = True
        reader = None
        plates = None
        primary_error = None
        try:
            reader = self.reader_factory(self.video_path)
            if not math.isfinite(reader.fps) or reader.fps <= 0:
                raise ValueError("Video FPS must be finite and positive.")
            tracker = self.tracker_factory()
            plates = None if self.preview_only else self.plate_reader_factory()
            # FIX-PLATE-02: plate continuity is independent of speed freshness.
            if isinstance(plates, PlateReader):
                plates.reset()
            grace = self.plate_history_grace_frames
            history = PlateHistory(max(1, min(30, round(reader.fps / 2))) if grace is None else grace)
            measurements = self.measurement_factory(self.view, reader.fps)
            vehicles: dict[int, Vehicle] = {}
            last_display: dict[int, float] = {}
            notified: set[int] = set()
            # Tracks vehicles whose violation fired while distant (plate=None) so their
            # DB record can be backfilled once confirmed without losing track continuity.
            notified_without_plate: set[int] = set()
            previous_ids: set[int] = set()
            last_frame_idx = -1
            frames = iter(reader.read_frames())
            processed_frames = 0
            raw_source_points = tuple(getattr(self.view, "source_points", ()))
            norm_source_points = None
            last_frame_shape = None
            # Models/readers are ready. Throughput includes subsequent consumer backpressure,
            # but never model construction and never derives counts from sparse frame indices.
            analysis_started = perf_counter()
            while should_stop is None or not should_stop():
                try:
                    frame_idx, frame = next(frames)
                except StopIteration:
                    break
                if frame_idx <= last_frame_idx:
                    raise ValueError("Frame indices must be strictly increasing.")
                last_frame_idx = frame_idx
                frame_h, frame_w = frame.shape[:2]
                inv_w, inv_h = 1.0 / frame_w, 1.0 / frame_h
                if last_frame_shape != (frame_h, frame_w):
                    last_frame_shape = (frame_h, frame_w)
                    norm_source_points = tuple(
                        (float(x) * inv_w, float(y) * inv_h) for x, y in raw_source_points
                    )
                video_time = frame_idx / reader.fps
                tracks = tracker.track(frame)
                current_ids = {track.track_id for track in tracks}
                if len(current_ids) != len(tracks):
                    raise ValueError("Duplicate track_id in one frame.")
                for lost_id in previous_ids - current_ids:
                    measurements.clear_track(lost_id)
                    vehicles.pop(lost_id, None)
                    last_display.pop(lost_id, None)
                for expired_id in history.expire(frame_idx, current_ids):
                    notified_without_plate.discard(expired_id)
                    if plates is not None:
                        plates.clear_track(expired_id)
                observations, events = [], []
                for track in tracks:
                    if plates is not None and history.observe(track.track_id, track.bbox, frame_idx):
                        notified_without_plate.discard(track.track_id)
                        plates.clear_track(track.track_id)
                    limit = self.speed_limits[track.class_name]
                    vehicle = vehicles.get(track.track_id)
                    if vehicle is None or vehicle.vehicle_type != track.class_name:
                        if vehicle is not None:
                            notified_without_plate.discard(track.track_id)
                            measurements.clear_track(track.track_id)
                            last_display.pop(track.track_id, None)
                        vehicle = VehicleFactory.create_vehicle(track.class_name, track.track_id, limit)
                        vehicles[track.track_id] = vehicle
                    vehicle.speed_limit = limit
                    vehicle.license_plate = (None if self.preview_only else
                                             plates.update(track.track_id, frame, track.bbox, frame_idx))
                    # Persistence may opt into confirmed OCR only; legacy behavior stays.
                    if not self.preview_only and self.require_confirmed_plate and not plates.is_confirmed(track.track_id):
                        vehicle.license_plate = None
                    # If track continuity is intact and plate confirms later (opt-in), notify
                    # observers so the existing empty plate_number record can be backfilled.
                    if self.backfill_late_plate and vehicle.license_plate and track.track_id in notified_without_plate:
                        notified_without_plate.discard(track.track_id)
                        notify_plate = getattr(self.subject, "notify_plate_confirmed", None)
                        if callable(notify_plate):
                            notify_plate(self.video_id, track.track_id, vehicle.license_plate)
                    point = self.view.transform_point(track.bottom_center)
                    inside = all(math.isfinite(v) for v in point) and self.view.is_inside_target_area(point)
                    if inside:
                        # Use native freshness metadata; retain the injected source seam.
                        if isinstance(measurements, SpeedEstimator):
                            measurement = measurements.update_measurement(track.track_id, track.bottom_center, frame_idx)
                        else:
                            measurement = measurements.update(track.track_id, track.bottom_center, frame_idx)
                    else:
                        measurements.clear_track(track.track_id)
                        measurement = SpeedMeasurement(last_display.get(track.track_id),
                                                       False, False, "outside_measurement_area")
                    if measurement.display_speed is not None:
                        if math.isfinite(measurement.display_speed) and measurement.display_speed >= 0:
                            vehicle.speed = measurement.display_speed
                            last_display[track.track_id] = vehicle.speed
                        else:
                            measurement = SpeedMeasurement(None, False, False, "invalid_speed")
                    limit = vehicle.get_speed_limit()
                    result = None
                    if not self.preview_only and measurement.penalty_eligible:
                        result = self.strategy.calculate_details(vehicle.speed, limit)
                    penalizable = result is not None and result.is_penalizable
                    bx1, by1, bx2, by2 = track.bbox
                    observations.append(VehicleObservation(
                        vehicle.track_id, vehicle.vehicle_type, vehicle.license_plate,
                        limit, measurement, inside, penalizable,
                        (float(bx1) * inv_w, float(by1) * inv_h,
                         float(bx2) * inv_w, float(by2) * inv_h),
                    ))
                    if not penalizable or track.track_id in notified:
                        continue
                    event = ViolationEvent(
                        track_id=vehicle.track_id, vehicle_type=vehicle.vehicle_type,
                        speed=vehicle.speed, speed_limit=limit,
                        fine_amount=result.fine_amount, penalty_points=result.penalty_points,
                        video_id=self.video_id,
                        license_plate=vehicle.license_plate,
                        evidence_frame=_marked_evidence(frame, track, vehicle.speed, limit),
                        timestamp=self.clock(),
                    )
                    if self.evidence_writer is not None:
                        path = self.evidence_writer(event, frame_idx, video_time)
                        if not isinstance(path, str) or not path:
                            raise ValueError("evidence_writer must return a non-empty saved image path.")
                        event.evidence_frame_path = path
                    # This marks an attempted notification, not a committed DB row.
                    notified.add(track.track_id)
                    if not vehicle.license_plate:
                        notified_without_plate.add(track.track_id)
                    self.subject.notify(event)
                    events.append(event)
                previous_ids = current_ids
                output = tracker.draw_tracks(frame, tracks) if self.annotate_frames else frame
                processed_frames += 1
                yield FrameResult(frame_idx, video_time, output, tuple(observations), tuple(events),
                                  reader.fps, processed_frames, perf_counter() - analysis_started,
                                  norm_source_points)
        except BaseException as error:
            primary_error = error
            raise
        finally:
            cleanup_errors = []
            if isinstance(plates, PlateReader):
                try:
                    plates.reset()
                except BaseException as error:
                    cleanup_errors.append(("Plate state cleanup", error))
            if reader is not None:
                try:
                    reader.release()
                except BaseException as cleanup_error:
                    cleanup_errors.append(("Video reader cleanup", cleanup_error))
            if cleanup_errors:
                # GeneratorExit is suppressed by close(); surface cleanup failure.
                failure = (primary_error if primary_error is not None
                           and not isinstance(primary_error, GeneratorExit) else cleanup_errors[0][1])
                for name, error in cleanup_errors:
                    if error is not failure:
                        failure.add_note(f"{name} also failed: {error!r}")
                if failure is not primary_error:
                    raise failure
