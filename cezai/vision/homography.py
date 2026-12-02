"""Homography module for CezAI project.
This module provides functionalities to compute homography matrices and perform perspective transformations on images.
It is essential for tasks such as lane detection, object tracking, and other computer vision applications where
perspective correction is required.
"""

import numpy as np
import cv2
from cezai.core.exceptions import CalibrationError

class ViewTransformer:
    def __init__(
        self,
        source_points,
        target_width_m: float,
        target_length_m: float,
    ):
        self.source_points = np.asarray(source_points, dtype=np.float32)
        self.target_width_m = target_width_m
        self.target_length_m = target_length_m


        if(self.source_points.shape != (4, 2)):
            raise CalibrationError("Source points must be a 4x2 array representing the four corners of the source quadrilateral.")
        if not np.isfinite(self.source_points).all():
            raise CalibrationError("Source points must contain only finite values.")
        if (
            not np.isfinite(self.target_width_m)
            or not np.isfinite(self.target_length_m)
            or self.target_width_m <= 0
            or self.target_length_m <= 0
        ):
            raise CalibrationError("Target width and length must be finite positive values.")

        points = self.source_points.astype(np.float64)
        edges = np.roll(points, -1, axis=0) - points
        next_edges = np.roll(edges, -1, axis=0)
        cross_products = edges[:, 0] * next_edges[:, 1] - edges[:, 1] * next_edges[:, 0]
        if not (np.all(cross_products > 0) or np.all(cross_products < 0)):
            raise CalibrationError("Source points must define a non-degenerate quadrilateral in perimeter order.")

        target_points = np.array(
            [
                [0, 0],
                [self.target_width_m, 0],
                [self.target_width_m, self.target_length_m],
                [0, self.target_length_m],
            ],
            dtype=np.float32,
        )

        self.matrix = cv2.getPerspectiveTransform(self.source_points, target_points)

        if not np.isfinite(self.matrix).all() or np.linalg.slogdet(self.matrix)[0] == 0:
            raise CalibrationError("Computed homography matrix is non-finite or singular.")

    def transform_point(self, point: tuple[float, float]) -> tuple[float, float]:
        """Converts a point from the source image to the target perspective using the computed homography matrix."""
        # OpenCV rules require the input points to be in a specific shape for perspective transformation. The input point is reshaped into a 3D array with shape (1, 1, 2) to meet this requirement.
        point_array = np.asarray(point, dtype=np.float32)
        if point_array.shape != (2,) or not np.isfinite(point_array).all():
            raise ValueError("Point must contain exactly two finite coordinates.")
        pts = point_array.reshape(1, 1, 2)

        # Performs the perspective transformation using the computed homography matrix. The output is a transformed point in the target perspective.
        out = cv2.perspectiveTransform(pts, self.matrix)

        # Returns the transformed point as a tuple of floats. The output point is extracted from the resulting array and converted to a tuple for easy use in further processing.
        return (float(out[0, 0, 0]), float(out[0, 0, 1]))

    def transform_points(self, points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Converts a list of points from the source image to the target perspective using the computed homography matrix."""
        # OpenCV rules require the input points to be in a specific shape for perspective transformation. The input points are reshaped into a 3D array with shape (N, 1, 2) to meet this requirement.
        point_array = np.asarray(points, dtype=np.float32)
        if point_array.shape in ((0,), (0, 2)):
            return []
        if point_array.ndim != 2 or point_array.shape[1] != 2:
            raise ValueError("Points must be an Nx2 array.")
        if not np.isfinite(point_array).all():
            raise ValueError("Points must contain only finite coordinates.")
        pts = point_array.reshape(-1, 1, 2)

        # Performs the perspective transformation using the computed homography matrix. The output is a list of transformed points in the target perspective.
        out = cv2.perspectiveTransform(pts, self.matrix)

        # Returns the transformed points as a list of tuples of floats. The output points are extracted from the resulting array and converted to a list of tuples for easy use in further processing.
        return [(float(pt[0]), float(pt[1])) for pt in out.reshape(-1, 2)]

    def is_inside_target_area(self, point: tuple[float, float]) -> bool:
        """Checks if a point is inside the target area defined by the target width and length."""
        x, y = point
        return 0 <= x <= self.target_width_m and 0 <= y <= self.target_length_m

    def draw_target_area(self, frame: np.ndarray, color: tuple[int, int, int] = (0, 255, 255), thickness: int = 2) -> np.ndarray:
        """Draws the target area on the given frame for visualization purposes."""

        output = frame.copy()   #Use a copy of the input frame to avoid modifying the original frame directly. Güzel dokunuş hee

        # Define the corners of the target area in the target perspective.
        target_corners = np.array(
            [
                [0, 0],
                [self.target_width_m, 0],
                [self.target_width_m, self.target_length_m],
                [0, self.target_length_m],
            ],
            dtype=np.float32,
        )

        # Transform the target corners back to the source perspective using the inverse of the homography matrix.
        inverse_matrix = np.linalg.inv(self.matrix)
        source_corners = cv2.perspectiveTransform(target_corners.reshape(-1, 1, 2), inverse_matrix).reshape(-1, 2)

        # Draw lines connecting the transformed corners on the frame to visualize the target area.
        for i in range(4):
            start_point = tuple(map(int, source_corners[i]))
            end_point = tuple(map(int, source_corners[(i + 1) % 4]))
            cv2.line(output, start_point, end_point, color, thickness)

        return output


        