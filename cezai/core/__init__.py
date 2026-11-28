#Importing custom exception classes from the exceptions module in the cezai.core package. These exceptions are used to handle specific error scenarios in the CezAI library.
from cezai.core.exceptions import (
    CezAIException, #Base exception class for CezAI, used for consistent error handling and reporting.
    VideoReadError, #Occurs when a video file cannot be read or is corrupted.
    CalibrationError, #Occurs when there is an error in the homography or camera calibration process.
    DetectionError, #Occurs when there is an error in the object detection or tracking process.
)

__all__ = ["CezAIException", "VideoReadError", "CalibrationError", "DetectionError",] 
"""Specifies the public API of the module, indicating which classes are intended to be accessible when the module is imported."""
