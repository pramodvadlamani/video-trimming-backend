"""
Motion Detector
Detects motion in video using background subtraction (MOG2).
"""

from pathlib import Path
from typing import Optional, Tuple, Generator
import cv2
import numpy as np
from loguru import logger

from .video_metadata import VideoMetadata


class MotionDetector:
    """
    Detects motion in video using background subtraction.

    Uses OpenCV's MOG2 (Mixture of Gaussians) algorithm for
    efficient CPU-based motion detection without requiring ML models.
    """

    def __init__(self, config: dict):
        """
        Initialize MotionDetector.

        Args:
            config: Configuration dictionary with motion_detection settings
        """
        self.config = config
        self.algorithm = config['motion_detection']['algorithm']
        self.sensitivity = config['motion_detection']['sensitivity']
        self.min_motion_duration = config['motion_detection']['min_motion_duration_sec']

        # Initialize background subtractor
        if self.algorithm == 'MOG2':
            # MOG2 parameters optimized for laptop CPU
            self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=500,  # Number of frames for learning
                varThreshold=16,  # Threshold for detection (lower = more sensitive)
                detectShadows=False  # Disable shadow detection for speed
            )
        elif self.algorithm == 'KNN':
            self.bg_subtractor = cv2.createBackgroundSubtractorKNN(
                history=500,
                dist2Threshold=400.0,
                detectShadows=False
            )
        else:
            raise ValueError(f"Unsupported algorithm: {self.algorithm}")

        logger.info(f"Motion detector initialized with {self.algorithm} algorithm")

    def detect_motion_in_frame(
        self,
        frame: np.ndarray,
        min_area: int = 500
    ) -> Tuple[bool, float, np.ndarray]:
        """
        Detect motion in a single frame.

        Args:
            frame: Input frame (grayscale or color)
            min_area: Minimum area for motion detection (pixels)

        Returns:
            Tuple of (motion_detected, motion_percentage, foreground_mask)
        """
        # Apply background subtraction
        fg_mask = self.bg_subtractor.apply(frame)

        # Apply threshold to reduce noise
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        # Morphological operations to reduce noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

        # Calculate motion percentage
        motion_pixels = cv2.countNonZero(fg_mask)
        total_pixels = fg_mask.shape[0] * fg_mask.shape[1]
        motion_percentage = (motion_pixels / total_pixels) * 100.0

        # Check if motion exceeds threshold
        motion_detected = motion_percentage > (self.sensitivity * 0.5)

        return motion_detected, motion_percentage, fg_mask

    def analyze_motion_intensity(
        self,
        fg_mask: np.ndarray,
        prev_frame: Optional[np.ndarray] = None,
        curr_frame: Optional[np.ndarray] = None
    ) -> float:
        """
        Calculate motion intensity score (0-100).

        Considers:
        - Amount of motion (percentage of frame)
        - Speed of motion (if previous frame available)

        Args:
            fg_mask: Foreground mask from background subtraction
            prev_frame: Previous frame (optional, for speed calculation)
            curr_frame: Current frame (optional, for speed calculation)

        Returns:
            Motion intensity score (0-100)
        """
        # Calculate motion area percentage
        motion_pixels = cv2.countNonZero(fg_mask)
        total_pixels = fg_mask.shape[0] * fg_mask.shape[1]
        motion_percentage = (motion_pixels / total_pixels) * 100.0

        # Base score from motion percentage (0-50 points)
        area_score = min(50, motion_percentage * 10)

        # Calculate speed component if frames available
        speed_score = 0
        if prev_frame is not None and curr_frame is not None:
            try:
                # Calculate optical flow magnitude for speed
                flow = cv2.calcOpticalFlowFarneback(
                    prev_frame, curr_frame,
                    None,
                    0.5, 3, 15, 3, 5, 1.2, 0
                )
                magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
                avg_speed = np.mean(magnitude)

                # Speed score (0-50 points)
                speed_score = min(50, avg_speed * 5)
            except:
                # If optical flow fails, use area score only
                pass

        # Combine scores
        intensity_score = area_score + speed_score

        return min(100, intensity_score)

    def process_video_for_motion(
        self,
        frames: Generator[Tuple[int, float, np.ndarray], None, None]
    ) -> Generator[Tuple[int, float, bool, float, float], None, None]:
        """
        Process video frames and detect motion.

        Args:
            frames: Generator of (frame_number, timestamp, frame) tuples

        Yields:
            Tuple of (frame_number, timestamp, motion_detected,
                     motion_percentage, intensity_score)
        """
        prev_frame = None
        frame_count = 0

        for frame_num, timestamp, frame in frames:
            # Ensure frame is grayscale
            if len(frame.shape) == 3:
                gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray_frame = frame

            # Detect motion
            motion_detected, motion_percentage, fg_mask = self.detect_motion_in_frame(
                gray_frame
            )

            # Calculate intensity
            intensity_score = self.analyze_motion_intensity(
                fg_mask,
                prev_frame,
                gray_frame
            )

            yield (
                frame_num,
                timestamp,
                motion_detected,
                motion_percentage,
                intensity_score
            )

            prev_frame = gray_frame
            frame_count += 1

            if frame_count % 100 == 0:
                logger.debug(f"Processed {frame_count} frames for motion detection")

        logger.info(f"Motion detection complete: {frame_count} frames processed")

    def reset(self):
        """Reset background subtractor (for processing new video)."""
        if self.algorithm == 'MOG2':
            self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=500,
                varThreshold=16,
                detectShadows=False
            )
        elif self.algorithm == 'KNN':
            self.bg_subtractor = cv2.createBackgroundSubtractorKNN(
                history=500,
                dist2Threshold=400.0,
                detectShadows=False
            )

        logger.debug("Motion detector reset")
