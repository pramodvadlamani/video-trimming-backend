"""
Video Loader
Handles loading and validating video files.
"""

from pathlib import Path
from typing import Optional
import cv2
from loguru import logger

from .video_metadata import VideoMetadata, extract_video_metadata


class VideoLoader:
    """
    Loads and validates video files for processing.

    This class provides a high-level interface for opening video files,
    extracting metadata, and validating them against configuration constraints.
    """

    def __init__(self, config: dict):
        """
        Initialize VideoLoader.

        Args:
            config: Configuration dictionary with input settings
        """
        self.config = config
        self.supported_formats = config['input']['supported_formats']
        self.max_file_size_gb = config['input']['max_file_size_gb']
        self.current_video: Optional[cv2.VideoCapture] = None
        self.metadata: Optional[VideoMetadata] = None

    def load(self, video_path: Path) -> VideoMetadata:
        """
        Load and validate a video file.

        Args:
            video_path: Path to video file

        Returns:
            VideoMetadata object

        Raises:
            FileNotFoundError: If video doesn't exist
            ValueError: If video is invalid or doesn't meet constraints
        """
        logger.info(f"Loading video: {video_path}")

        # Validate file exists
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        if not video_path.is_file():
            raise ValueError(f"Path is not a file: {video_path}")

        # Validate file extension
        file_extension = video_path.suffix.lower().strip('.')
        if file_extension not in self.supported_formats:
            raise ValueError(
                f"Unsupported video format: {file_extension}. "
                f"Supported formats: {', '.join(self.supported_formats)}"
            )

        # Extract metadata
        try:
            self.metadata = extract_video_metadata(video_path)
        except Exception as e:
            raise ValueError(f"Failed to extract video metadata: {e}")

        # Validate file size
        if self.metadata.file_size_gb > self.max_file_size_gb:
            raise ValueError(
                f"Video file too large: {self.metadata.file_size_gb:.2f} GB "
                f"(max: {self.max_file_size_gb} GB)"
            )

        # Validate video has frames
        if self.metadata.total_frames == 0:
            raise ValueError("Video has no frames")

        # Validate FPS is reasonable
        if self.metadata.fps <= 0:
            raise ValueError(f"Invalid FPS: {self.metadata.fps}")

        logger.info(f"Video loaded successfully:")
        logger.info(f"  Resolution: {self.metadata.width}x{self.metadata.height}")
        logger.info(f"  FPS: {self.metadata.fps:.2f}")
        logger.info(f"  Duration: {self.metadata.duration_minutes:.2f} minutes")
        logger.info(f"  Total frames: {self.metadata.total_frames}")
        logger.info(f"  Size: {self.metadata.file_size_mb:.2f} MB")

        return self.metadata

    def open_video(self, video_path: Path) -> cv2.VideoCapture:
        """
        Open video file for frame-by-frame reading.

        Args:
            video_path: Path to video file

        Returns:
            OpenCV VideoCapture object

        Raises:
            ValueError: If video cannot be opened
        """
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")

        self.current_video = cap
        return cap

    def close_video(self):
        """Close currently open video."""
        if self.current_video is not None:
            self.current_video.release()
            self.current_video = None
            logger.debug("Video closed")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - ensures video is closed."""
        self.close_video()
