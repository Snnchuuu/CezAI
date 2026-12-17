"""Tracker module for tracking detected vehicles across video frames.

This module provides the `VehicleTracker` class for tracking vehicles across video frames using the SORT (Simple Online and Realtime Tracking) algorithm. It maintains a list of active tracks and updates them based on new detections, allowing for consistent identification of vehicles over time.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np
import cv2

from cezai.vision.detector import VehicleDetector  # Importing the Detection class for representing individual detections

@dataclass
class TrackedVehicle:
    """Represents a tracked vehicle with its ID, bounding box, and other relevant information."""
    track_id: int  # Unique identifier for the tracked vehicle
    bbox: tuple[float, float, float, float]  # Bounding box coordinates [x1, y1, x2, y2]
    confidence: float  # Confidence score of the detection
    class_id: int  # Class ID of the detected object
    class_name: str  # Class name of the detected object


    @property
    def bottom_center(self) -> tuple[float, float]:
        """Returns the bottom center point of the bounding box."""
        x1, _, x2, y2 = self.bbox   # _ is used to ignore the y1 value since it's not needed for calculating the bottom center.
        return float((x1 + x2) / 2.0), float(y2)



class VehicleTracker:
    """Vehicle Tracker using the configured Ultralytics tracker for tracking vehicles across video frames."""

    def __init__(
            self,
            detector: Optional[VehicleDetector] = None,  # Optional VehicleDetector instance for detecting vehicles in frames
            tracker_type: str = "bytetrack.yaml",  # Type of tracker to use (e.g., "bytetrack", "sort")
            trail_length: int = 30  # Length of the trail to keep for each tracked vehicle
    ):
        self.detector = detector if detector is not None else VehicleDetector()  # Use the provided detector or create a new one if None
        self.tracker_type = tracker_type  # Store the tracker type
        self.trail_length = trail_length  # Store the trail length

        self.tracks_history : dict[int, list[tuple[int, int]]] = {}  # Dictionary to store the history of tracks for each vehicle (track_id: list of (x, y) positions)

    def track(self, frame: np.ndarray) -> list[TrackedVehicle]:
        """Tracks vehicles in the given frame.

        Args:
            frame (np.ndarray): The input video frame in which to track vehicles.

        Returns:
            list[TrackedVehicle]: A list of tracked vehicles with their IDs, bounding boxes, and other relevant information.
        """
        results = self.detector.model.track(    # Using the YOLO model's track method to perform tracking on the input frame.
            source=frame,
            persist=True,
            conf=self.detector.confidence_threshold,
            classes=list(self.detector.TARGET_CLASSES.keys()),
            device=self.detector.device,
            tracker=self.tracker_type,
            verbose=False,
        )
        if not results: #If no results are returned from the tracking process, return an empty list of tracked vehicles. !!!IMPORTANT!!!
            return []

        boxes = results[0].boxes
        if boxes is None or boxes.id is None:   #If the boxes attribute of the results is None or if the id attribute of the boxes is None, it indicates that no valid tracking information is available. In this case, return an empty list of tracked vehicles.
            return []

        tracks: list[TrackedVehicle] = []   # List to store the tracked vehicles for the current frame
        for box, track_id_tensor, confidence_tensor, class_id_tensor in zip(    # Iterate over the detected boxes, track IDs, confidence scores, and class IDs to create TrackedVehicle instances for each tracked vehicle in the current frame.
            boxes.xyxy, boxes.id, boxes.conf, boxes.cls
        ):
            track_id = int(track_id_tensor)
            class_id = int(class_id_tensor)
            x1, y1, x2, y2 = map(int, box.tolist())
            track = TrackedVehicle( # Create a new TrackedVehicle instance for the current tracked vehicle.
                track_id=track_id,
                bbox=(x1, y1, x2, y2),
                confidence=float(confidence_tensor),
                class_id=class_id,
                class_name=self.detector.TARGET_CLASSES.get(class_id, "vehicle")    #Written like this to avoid future additions of new classes to the TARGET_CLASSES dictionary. If the class_id is not found in the dictionary, it defaults to "vehicle".
            )
            tracks.append(track)

            if self.trail_length <= 0:
                continue
            history = self.tracks_history.setdefault(track_id, [])
            history.append(tuple(map(int, track.bottom_center)))
            if len(history) > self.trail_length:
                history.pop(0)

        return tracks

    def draw_tracks(    #Draws tracked vehicle boxes, labels, anchor points, and optional trails on the given frame.
        self,
        frame: np.ndarray,
        tracks: list[TrackedVehicle],
        draw_trails: bool = True,
    ) -> np.ndarray:
        """Draw tracked vehicle boxes, labels, anchor points, and optional trails."""
        annotated_frame = frame.copy()

        for track in tracks:
            x1, y1, x2, y2 = map(int, track.bbox)
            # Get the color for the class or default to white if the class is not found in the CLASS_COLORS dictionary.
            color = self.detector.CLASS_COLORS.get(
                track.class_name, (255, 255, 255)   #Get the color for the class or default to white if the class is not found in the CLASS_COLORS dictionary.
            )
            bottom_center = tuple(map(int, track.bottom_center))

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)    #Draw the bounding box for the tracked vehicle on the annotated frame using the specified color and thickness of 2 pixels.
            label = (
                f"#{track.track_id} {track.class_name} "
                f"({track.confidence:.2f})"
            )
            cv2.putText(    #Draw the label with the track ID, class name, and confidence score above the bounding box on the annotated frame using the specified font, size, color, and thickness.
                annotated_frame,
                label,
                (x1, max(y1 - 10, 15)), # Ensure the label is drawn above the bounding box, but not too close to the top of the frame.
                cv2.FONT_HERSHEY_SIMPLEX,   #Use the Hershey Simplex font for the label text.
                0.5,
                color,
                1,
            )
            cv2.circle(annotated_frame, bottom_center, 4, color, -1)

            if draw_trails:
                history = self.tracks_history.get(track.track_id, [])
                if len(history) > 1:
                    points = np.array(history, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(
                        annotated_frame, [points], False, color, 2
                    )

        return annotated_frame

    def reset(self) -> None:    #Resets the tracker by clearing the stored track trails, which is useful when starting a new video or when you want to clear the tracking history.
        """Clear stored track trails, for example when starting a new video."""
        self.tracks_history.clear()


#En zoru buydu beynim acıyo.