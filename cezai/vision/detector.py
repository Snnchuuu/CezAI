"""CezAI Vision Detector module.

Uses YOLOv8 to detect vehicles (car, motorcycle, bus, truck) with high accuracy and speed.
(only these 4 classes are detected, other COCO classes are ignored)
This module provides the `VehicleDetector` class for vehicle detection and the `Detection` dataclass to represent individual detections with bounding boxes, confidence scores, and class information.
"""

from dataclasses import dataclass
from typing import Optional, List, Tuple
import numpy as np
import cv2

@dataclass(slots=True)  #using slots=True to optimize memory usage and attribute access for the Detection class
class Detection:
    """Represents a single detection with bounding box, confidence score, and class information."""
    bbox: Tuple[int, int, int, int]  # Bounding box coordinates [x1, y1, x2, y2]
    confidence: float  # Confidence score of the detection
    class_id: int  # Class ID of the detected object
    class_name: str  # Class name of the detected object

    @property
    def bottom_center(self) -> Tuple[float, float]:
        """Returns the bottom center point of the bounding box."""
        x1, _, x2, y2 = self.bbox
        return float((x1 + x2) / 2.0), float(y2)

class VehicleDetector:
    """Vehicle Detector using YOLOv8 for detecting vehicles (car, motorcycle, bus, truck)."""

    TARGET_CLASSES = {
        2: "car",   #2 because in COCO dataset, class 2 corresponds to "car"
        3: "motorcycle",   #3 because in COCO dataset, class 3 corresponds to "motorcycle"
        5: "bus",   #5 because in COCO dataset, class 5 corresponds to "bus"
        7: "truck"   #7 because in COCO dataset, class 7 corresponds to "truck"
    }


    CLASS_COLORS = {
        "car": (0, 255, 0),          # Green for cars
        "motorcycle": (255, 0, 0),   # Blue for motorcycles
        "bus": (0, 0, 255),          # Red for buses
        "truck": (255, 255, 0)       # Cyan for trucks
    }

    def __init__(
            self,
            model_name: str = "yolov8n.pt",
            confidence_threshold: float = 0.40, # Confidence threshold for filtering detections
            device: Optional[str] = None  # Device to run the model on (e.g., 'cpu', 'cuda:0'). If None, it will automatically select the best available device.
    ):
        # Keep the login screen independent of model initialization.
        import torch
        from ultralytics import YOLO

        self.model = YOLO(model_name)
        self.confidence_threshold = confidence_threshold

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model.to(self.device)
        self._target_class_ids = list(self.TARGET_CLASSES.keys())   # Get the list of target class IDs
        self._use_half = str(self.device).startswith("cuda")    # Use FP16 on CUDA for faster inference if the device is CUDA

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Detects vehicles in the given frame.

        Args:
            frame (np.ndarray): The input image/frame in which to detect vehicles."""

        results = self.model.predict(   #Predict vehicles in the given frame using the YOLO model
            source=frame,  # The input image/frame
            classes = self._target_class_ids,  # Only detect the target vehicle classes
            conf = self.confidence_threshold,  # Confidence threshold for filtering detections
            device = self.device,  # Device to run the model on
            verbose = False  # Disable verbose output
        )
        

        detections : list[Detection] = []  # List to store the detected vehicles
        if not results or len(results) == 0:
            return detections  # Return an empty list if no results are found

        first_result = results[0]  # Get the first result (assuming only one image is processed at a time)
        boxes = first_result.boxes
        if boxes is None or len(boxes) == 0:
            return detections  # Return an empty list if no boxes are found in the result

        # Transfer tensors to CPU once instead of per-detection sync
        xyxy_list = (boxes.xyxy.cpu().tolist() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy.tolist())
        conf_list = (boxes.conf.cpu().tolist() if hasattr(boxes.conf, "cpu") else boxes.conf.tolist())
        cls_list = (boxes.cls.cpu().tolist() if hasattr(boxes.cls, "cpu") else boxes.cls.tolist())
        target_classes = self.TARGET_CLASSES

        for coords, conf, raw_cls in zip(xyxy_list, conf_list, cls_list):
            cls_id = int(raw_cls)
            cls_name = target_classes.get(cls_id)
            if cls_name is not None:
                x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
                detections.append(
                    Detection(
                        bbox=(x1, y1, x2, y2),
                        confidence=float(conf),
                        class_id=cls_id,
                        class_name=cls_name,
                    )
                )
        return detections  # Return the list of detected vehicles

    def draw_detections(
            self,
            frame: np.ndarray,
            detections: List[Detection],
            draw_anchor: bool = True, # Whether to draw the anchor point (bottom center of the bounding box)

    ) -> np.ndarray:
        """Draws the detected vehicles on the given frame.

        Args:
            frame (np.ndarray): The input image/frame on which to draw the detections.
            detections (List[Detection]): The list of detected vehicles to draw.
            draw_anchor (bool): Whether to draw the anchor point (bottom center of the bounding box).

        Returns:
            np.ndarray: The image/frame with the drawn detections.
        """
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox  # Get the bounding box coordinates
            class_name = detection.class_name  # Get the class name for the detection
            confidence = detection.confidence  # Get the confidence score for the detection

            color = self.CLASS_COLORS.get(class_name, (255, 255, 255))  # Get the color for the class or default to white

            # Draw the bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw the label with class name and confidence score
            label = f"{class_name}: {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_ymin = max(y1 - label_size[1], 0)
            cv2.rectangle(frame, (x1, label_ymin), (x1 + label_size[0], label_ymin + label_size[1]), color, cv2.FILLED)
            cv2.putText(frame, label, (x1, label_ymin + label_size[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

            if draw_anchor:
                # Draw the anchor point (bottom center of the bounding box)
                bottom_center_x, bottom_center_y = map(int, detection.bottom_center)
                cv2.circle(frame, (bottom_center_x, bottom_center_y), 5, color, -1)

        return frame
                




#But im proud of u lil Sinan.