"""
Frame Extractor
Efficiently extracts and samples frames from video files.
"""

from pathlib import Path
from typing import Generator, Optional, Tuple
import cv2
import numpy as np
from loguru import logger

from .video_metadata import VideoMetadata


class FrameExtractor:
    """
    Extracts frames from video files at configurable sampling rates.

    This class provides memory-efficient frame extraction using generators
    and supports various sampling strategies for optimal performance.
    """

    def __init__(self, config: dict):
        """
        Initialize FrameExtractor.

        Args:
            config: Configuration dictionary with preprocessing settings
        """
        self.config = config
        self.sampling_fps = config['preprocessing']['frame_sampling_fps']
        self.resize_resolution = config['preprocessing'].get('resize_resolution', None)
        self.grayscale = config['preprocessing'].get('grayscale_motion_detection', False)

    def extract_frames(
        self,
        video_path: Path,
        metadata: VideoMetadata,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> Generator[Tuple[int, float, np.ndarray], None, None]:
        """
        Extract frames from video at configured sampling rate.

        Args:
            video_path: Path to video file
            metadata: Video metadata
            start_time: Start time in seconds (None = start of video)
            end_time: End time in seconds (None = end of video)

        Yields:
            Tuple of (frame_number, timestamp_seconds, frame_array)

        Raises:
            ValueError: If video cannot be opened
        """
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        try:
            # Calculate frame sampling interval
            video_fps = metadata.fps
            frame_interval = max(1, int(video_fps / self.sampling_fps))

            logger.debug(
                f"Frame extraction: video_fps={video_fps:.2f}, "
                f"sampling_fps={self.sampling_fps}, interval={frame_interval}"
            )

            # Set start position if specified
            if start_time is not None:
                start_frame = int(start_time * video_fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            frame_count = 0
            frames_extracted = 0

            while True:
                ret, frame = cap.read()

                if not ret:
                    break

                current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                # Calculate timestamp from frame number and FPS (more reliable than CAP_PROP_POS_MSEC)
                current_time = current_frame / video_fps

                # Check if we've reached end time
                if end_time is not None and current_time > end_time:
                    break

                # Sample frames at the specified interval
                if frame_count % frame_interval == 0:
                    # Process frame (resize, grayscale if configured)
                    processed_frame = self._process_frame(frame)

                    yield (current_frame, current_time, processed_frame)
                    frames_extracted += 1

                frame_count += 1

            logger.debug(
                f"Extracted {frames_extracted} frames from {frame_count} total frames"
            )

        finally:
            cap.release()

    def extract_specific_frames(
        self,
        video_path: Path,
        frame_numbers: list[int],
    ) -> Generator[Tuple[int, np.ndarray], None, None]:
        """
        Extract specific frames by frame number.

        Args:
            video_path: Path to video file
            frame_numbers: List of frame numbers to extract

        Yields:
            Tuple of (frame_number, frame_array)

        Raises:
            ValueError: If video cannot be opened
        """
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        try:
            sorted_frames = sorted(frame_numbers)

            for frame_num in sorted_frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()

                if ret:
                    processed_frame = self._process_frame(frame)
                    yield (frame_num, processed_frame)
                else:
                    logger.warning(f"Could not read frame {frame_num}")

        finally:
            cap.release()

    def extract_frame_at_time(
        self,
        video_path: Path,
        timestamp: float,
    ) -> Optional[np.ndarray]:
        """
        Extract a single frame at a specific timestamp.

        Args:
            video_path: Path to video file
            timestamp: Time in seconds

        Returns:
            Frame array or None if extraction failed

        Raises:
            ValueError: If video cannot be opened
        """
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        try:
            # Set position to timestamp
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
            ret, frame = cap.read()

            if ret:
                return self._process_frame(frame)
            else:
                logger.warning(f"Could not extract frame at time {timestamp}s")
                return None

        finally:
            cap.release()

    def extract_frames_batch(
        self,
        video_path: Path,
        metadata: VideoMetadata,
        batch_size: int = 100,
    ) -> Generator[list[Tuple[int, float, np.ndarray]], None, None]:
        """
        Extract frames in batches for efficient processing.

        Args:
            video_path: Path to video file
            metadata: Video metadata
            batch_size: Number of frames per batch

        Yields:
            List of (frame_number, timestamp, frame_array) tuples

        Raises:
            ValueError: If video cannot be opened
        """
        batch = []

        for frame_data in self.extract_frames(video_path, metadata):
            batch.append(frame_data)

            if len(batch) >= batch_size:
                yield batch
                batch = []

        # Yield remaining frames
        if batch:
            yield batch

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Process frame according to configuration (resize, grayscale).

        Args:
            frame: Input frame array

        Returns:
            Processed frame array
        """
        processed = frame

        # Resize if configured
        if self.resize_resolution is not None:
            width, height = self.resize_resolution
            processed = cv2.resize(processed, (width, height))

        # Convert to grayscale if configured (for motion detection)
        if self.grayscale:
            processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)

        return processed

    def get_frame_count(self, metadata: VideoMetadata) -> int:
        """
        Calculate expected number of frames that will be extracted.

        Args:
            metadata: Video metadata

        Returns:
            Estimated number of frames
        """
        video_fps = metadata.fps
        frame_interval = max(1, int(video_fps / self.sampling_fps))
        expected_frames = metadata.total_frames // frame_interval

        return expected_frames
