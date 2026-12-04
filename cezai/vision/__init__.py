from cezai.vision.video_reader import VideoReader  # Importing the VideoReader class for reading video files and extracting frames.
from cezai.vision.detector import VehicleDetector, Detection  # Importing the Detector class for detecting vehicles in video frames.
from cezai.vision.tracker import VehicleTracker, TrackedVehicle  # Importing the Tracker class for tracking detected vehicles across video frames.
from cezai.vision.homography import ViewTransformer  # Importing the ViewTransformer class for performing homography transformations on points in video frames.
from cezai.vision.speed_estimator import SpeedEstimator  # Importing the SpeedEstimator class for estimating the speed of detected vehicles based on their positions in consecutive frames.

__all__ = ["VideoReader", "VehicleDetector", "Detection", "VehicleTracker", "TrackedVehicle", "ViewTransformer", "SpeedEstimator"]  # Specifies the public API of the module, indicating that the VideoReader and Detector classes are intended to be accessible when the module is imported.

#kinda chic.