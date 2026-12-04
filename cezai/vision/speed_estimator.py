"""Speed estimator modeule for CezAI project.
This module provides the `SpeedEstimator` class for estimating the speed of vehicles based on their detected positions in consecutive frames.
"""
from collections import deque   #Double ended queue to store the last N positions of detected vehicles if u reach the maxlen, it will automatically remove the oldest position when a new one is added
from typing import Optional #Import Optional for type hinting
import math #Import math for mathematical operations
from cezai.vision.homography import ViewTransformer #ViewTransformer class to transform pixel coordinates to real-world coordinates
from cezai.core.exceptions import CalibrationError  #

class SpeedEstimator:
    """Speed Estimator for vehicles based on their detected positions in consecutive frames."""

    def __init__(
            self,
            view_transformer: ViewTransformer,
            fps: float,
            window_size: int = 10,
            min_frames: int = 5,
            smoothing_window: int = 5,
            max_realistic_speed: float = 300.0  # Maximum realistic speed in km/h
    ):

        if(fps <= 0):
            raise CalibrationError("FPS must be a positive value.")

        if window_size < 2 or not 1 <= min_frames <= window_size:
            raise ValueError("Window size must be at least 2 and min_frames must be less than or equal to window_size.")

        if smoothing_window < 1:
            raise ValueError("Smoothing window must be at least 1.")
        
        self.view_transformer = view_transformer
        self.fps = fps
        self.window_size = window_size
        self.min_frames = min_frames
        self.smoothing_window = smoothing_window
        self.max_realistic_speed = max_realistic_speed

        # Store the last N bottom center points of detected vehicles for speed estimation 
        self._position_history: dict[int, deque[tuple[int, float, float]]] = {}
        self._speed_history: dict[int, deque[float]] = {}
        self._last_speeds: dict[int, float] = {}

    def update(self, track_id: int, pixel_point: tuple[float, float], frame_idx: int) -> Optional[float]:
        x_m, y_m = self.view_transformer.transform_point(pixel_point)

        if not self.view_transformer.is_inside_target_area((x_m, y_m)):
            return None

        if (track_id not in self._position_history):
            self._position_history[track_id] = deque(maxlen=self.window_size)   #If the track_id is not in the position history, create a new deque for it with a maximum length of window_size so that it will automatically remove the oldest position when a new one is added

        history = self._position_history[track_id]  #History of positions for the given track_id
        history.append((frame_idx, x_m, y_m))   #Append the current position to the history of positions for the given track_id

        if(len(history) < self.min_frames):
            return None

        f0, x0, y0 = history[0]
        f1, x1, y1 = history[-1]
        elapsed_time = (f1 - f0) / self.fps #Elapsed time in seconds between the first and last frames in the history of positions for the given track_id
        if elapsed_time <= 0:
            return None

        distance_m = math.hypot(x1 - x0, y1 - y0)  #Calculate the distance in meters between the first and last positions in the history of positions for the given track_id
        raw_speed = (distance_m / elapsed_time) * 3.6  #Convert the speed from m/s to km/h

        if(raw_speed > self.max_realistic_speed):
            return self._last_speeds.get(track_id)  #Return the last estimated speed for the given track_id if the raw speed is greater than the maximum realistic speed

        
        if track_id not in self._speed_history:
            self._speed_history[track_id] = deque(maxlen=self.smoothing_window)

        speed_history = self._speed_history[track_id]
        speed_history.append(raw_speed)
        smoothed = sum(speed_history) / len(speed_history)
        self._last_speeds[track_id] = smoothed  #Smoothing the speed by averaging the last N speeds for the given track_id
        return smoothed

    
    def get_speed(self, track_id: int) -> Optional[float]:
        """Get the last estimated speed for a given vehicle ID."""
        return self._last_speeds.get(track_id)

    
    def clear_track(self, track_id: int) -> None:
        self._position_history.pop(track_id, None)
        self._speed_history.pop(track_id, None)
        self._last_speeds.pop(track_id, None)

    def reset(self) -> None:
        self._position_history.clear()
        self._speed_history.clear()
        self._last_speeds.clear()

        #ALLAHIM BİTTİİİİİİİ