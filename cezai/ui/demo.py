"""Explicit synthetic demo. Does not open selected videos, models or a database."""

import time

import cv2
import numpy as np

from cezai.core.observers import ViolationEvent, ViolationSubject
from cezai.core.pipeline import FrameResult, SpeedMeasurement, VehicleObservation
from cezai.penalty.strategies import HighwayPenaltyStrategy


class DemoPipeline:
    def __init__(self, frame_count: int = 600, frame_interval: float = .04) -> None:
        self.subject = ViolationSubject()
        self.frame_count = frame_count
        self.frame_interval = frame_interval

    def run(self, *, should_stop):
        strategy = HighwayPenaltyStrategy()
        for index in range(self.frame_count):
            if should_stop():
                return
            frame = np.full((360, 640, 3), (27, 23, 18), np.uint8)
            cv2.fillPoly(frame, [np.array([(145, 0), (495, 0), (615, 360), (25, 360)])], (49, 46, 42))
            for x in (250, 390):
                for y in range(-40, 400, 75):
                    offset = (index * 3) % 75
                    cv2.line(frame, (x, y + offset), (x, y + offset + 30), (119, 113, 99), 2)
            observations = []
            for track_id, x, speed in ((1, 200, 86), (2, 330, 134), (3, 460, 93)):
                y = 70 + ((index * (track_id + 1) + track_id * 55) % 230)
                stale = track_id == 3 and index % 70 > 40
                color = (97, 105, 139) if stale else ((93, 194, 133) if speed < 100 else (95, 90, 240))
                cv2.rectangle(frame, (x - 25, y - 25), (x + 25, y + 12), color, 2)
                cv2.putText(frame, f"DEMO #{track_id} | {speed}", (x - 48, y - 34),
                            cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
                observations.append(VehicleObservation(
                    track_id, "car", None, 100,
                    SpeedMeasurement(speed, not stale, not stale, "demo_stale" if stale else "demo_measured"),
                ))
            cv2.putText(frame, "SENTETIK DEMO - GERCEK VIDEO DEGIL", (18, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (226, 183, 127), 1, cv2.LINE_AA)
            if index == 12:
                result = strategy.calculate_details(134, 100)
                # No video_id or DB observer: this is explicitly synthetic data.
                self.subject.notify(ViolationEvent(
                    2, "car", 134, 100, result.fine_amount,
                    penalty_points=result.penalty_points, evidence_frame=frame.copy(),
                ))
            yield FrameResult(index, index * self.frame_interval, frame, tuple(observations), ())
            time.sleep(self.frame_interval)
