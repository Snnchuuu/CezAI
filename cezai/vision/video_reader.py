#Video reading module for CezAI

"""It uses OpenCV to read video files and return frames as numpy arrays.
It supports reading videos from local files, URLs, and camera streams. The module provides a simple interface to read frames in a loop and handle video properties such as frame rate and resolution.
It also provides the metadata of FPS, frame count, and duration of the video. The module is designed to be efficient and easy to use for video processing tasks."""

from pathlib import Path #Importing Path from pathlib to handle file paths
from typing import Generator, Optional  #Importing Generator and Optional from typing for type hinting
import cv2  #Importing OpenCV for video reading and processing
import numpy as np  #Importing numpy for array manipulation

from cezai.core.exceptions import VideoReadError  #Importing custom exception class for error handling


class VideoReader:
    """A class to read video files and return frames as numpy arrays."""

    def __init__(self, video_path: str):
        self.source_path = Path(video_path)
        if not self.source_path.exists():
            raise VideoReadError(f"Video file not found: {self.source_path}")

        self._cap = cv2.VideoCapture(str(self.source_path))
        if not self._cap.isOpened():
            # Preview initialization failures must release the acquired capture.
            self._cap.release()
            raise VideoReadError(f"Failed to open video file with opencv: {self.source_path}")

        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        if self._fps <= 0 or np.isnan(self._fps):
            self._cap.release()
            raise VideoReadError(f"Invalid FPS value: {self._fps} for video file: {self.source_path}")

        self._frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._duration = self._frame_count / self._fps if self._fps > 0 else 0.0


    @property
    def fps(self) -> float:
        """Returns the frames per second (FPS) of the video."""
        return self._fps

    @property
    def frame_count(self) -> int:
        """Returns the total number of frames in the video."""
        return self._frame_count

    @property
    def width(self) -> int:
        """Returns the width of the video frames."""
        return self._width

    @property
    def height(self) -> int:
        """Returns the height of the video frames."""
        return self._height

    @property
    def duration(self) -> float:
        """Returns the duration of the video in seconds."""
        return self._duration


    def read_frames(
        self,
        start_frame: int = 0,
        max_frames: Optional[int] = None,
    ) -> Generator[tuple[int, np.ndarray], None, None]:

        # Convert start_frame to int and validate it
        if start_frame < 0 or (self._frame_count > 0 and start_frame >= self._frame_count):
            raise IndexError(f"Invalid start frame: {start_frame} (Total: {self._frame_count})")

        # Set the video capture to the specified start frame (Important it could result in some error if the frame index is out of bounds)
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        current_idx = start_frame
        frames_yielded = 0

        while self._cap.isOpened():
            if max_frames is not None and frames_yielded >= max_frames:
                break

            ret, frame = self._cap.read()
            if not ret or frame is None:
                break

            yield current_idx, frame
            current_idx += 1
            frames_yielded += 1
            
    def get_frame(self, frame_idx: int) -> np.ndarray:
        """Returns a single frame at the specified index."""
        if frame_idx < 0 or (self._frame_count > 0 and frame_idx >= self._frame_count):
            raise IndexError(f"Invalid frame index: {frame_idx} (Total: {self._frame_count})")

        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = self._cap.read()
        if not ret or frame is None:
            raise VideoReadError(f"{frame_idx}. Frame could not be read.")
        return frame

    def release(self) -> None:
        """VideoCapture object is released to free up resources."""
        if self._cap is not None and self._cap.isOpened():
            self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def __repr__(self) -> str:
        return (
            f"VideoReader(file='{self.source_path.name}', "
            f"resolution={self.width}x{self.height}, "
            f"fps={self.fps:.2f}, total_frames={self.frame_count})"
        )
            
        

        

#Uykum geldi kodu yazıp mantığı kurup anlayana kadar ruhum karardı.
