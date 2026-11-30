#Hello! It looks like you are surfing around the CezAI codebase. This file defines custom exception classes that are used throughout the CezAI library to handle specific error scenarios. 
#Each exception class inherits from a base exception class, `CezAIException`, which allows for consistent error handling and reporting.

"""Custom exception classes for CezAI Project."""

class CezAIException(Exception):
    """Base exception class for CezAI."""
    pass

class VideoReadError(CezAIException):
    """Exception raised for errors in video reading."""
    pass

class CalibrationError(CezAIException):
    """Exception raised for errors in calibration."""
    pass

class DetectionError(CezAIException):
    """Exception raised for errors in detection."""
    pass