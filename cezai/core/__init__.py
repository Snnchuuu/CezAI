#Importing custom exception classes from the exceptions module in the cezai.core package. These exceptions are used to handle specific error scenarios in the CezAI library.
from cezai.core.exceptions import (
    CezAIException, #Base exception class for CezAI, used for consistent error handling and reporting.
    VideoReadError, #Occurs when a video file cannot be read or is corrupted.
    CalibrationError, #Occurs when there is an error in the homography or camera calibration process.
    DetectionError, #Occurs when there is an error in the object detection or tracking process.
)

from cezai.core.interfaces import (
    IViolationObserver, #Interface for implementing the observer design pattern, allowing objects to be notified of violations in the system.
    IViolationSubject, #Interface for implementing the subject in the observer design pattern, allowing objects to notify observers of violations.
    IPenaltyStrategy, #Interface for implementing different penalty strategies, allowing for flexible handling of violations and penalties in the system.
    IVehicle #Interface for implementing different vehicle types, allowing for flexible handling of various vehicle-related operations and behaviors in the system.
)

__all__ = ["CezAIException", "VideoReadError", "CalibrationError", "DetectionError", "IViolationObserver", "IViolationSubject", "IPenaltyStrategy", "IVehicle"] 
"""Specifies the public API of the module, indicating which classes are intended to be accessible when the module is imported.
"""
