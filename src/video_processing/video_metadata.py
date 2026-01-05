"""
Video Metadata Extraction
Extracts and stores metadata from video files.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
from datetime import datetime
import cv2


@dataclass
class VideoMetadata:
    """Container for video metadata."""

    file_path: Path
    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float
    codec: str
    file_size_bytes: int
    creation_time: Optional[datetime] = None

    @property
    def resolution(self) -> Tuple[int, int]:
        """Get video resolution as (width, height)."""
        return (self.width, self.height)

    @property
    def duration_minutes(self) -> float:
        """Get duration in minutes."""
        return self.duration_seconds / 60.0

    @property
    def file_size_mb(self) -> float:
        """Get file size in megabytes."""
        return self.file_size_bytes / (1024 * 1024)

    @property
    def file_size_gb(self) -> float:
        """Get file size in gigabytes."""
        return self.file_size_bytes / (1024 * 1024 * 1024)

    def __str__(self) -> str:
        """String representation of metadata."""
        return (
            f"VideoMetadata(\n"
            f"  file: {self.file_path.name}\n"
            f"  resolution: {self.width}x{self.height}\n"
            f"  fps: {self.fps:.2f}\n"
            f"  duration: {self.duration_minutes:.2f} min ({self.total_frames} frames)\n"
            f"  codec: {self.codec}\n"
            f"  size: {self.file_size_mb:.2f} MB\n"
            f")"
        )


def extract_video_metadata(video_path: Path) -> VideoMetadata:
    """
    Extract metadata from a video file.

    Args:
        video_path: Path to video file

    Returns:
        VideoMetadata object with extracted information

    Raises:
        FileNotFoundError: If video file doesn't exist
        ValueError: If video file cannot be opened or is invalid
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if not video_path.is_file():
        raise ValueError(f"Path is not a file: {video_path}")

    # Open video file
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    try:
        # Extract basic properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Calculate duration
        if fps > 0:
            duration_seconds = total_frames / fps
        else:
            duration_seconds = 0.0

        # Get codec information (as FourCC code)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])

        # Get file size
        file_size_bytes = video_path.stat().st_size

        # Try to get creation time from file system
        try:
            creation_timestamp = video_path.stat().st_birthtime
            creation_time = datetime.fromtimestamp(creation_timestamp)
        except (AttributeError, OSError):
            # st_birthtime not available on all systems
            try:
                creation_timestamp = video_path.stat().st_mtime
                creation_time = datetime.fromtimestamp(creation_timestamp)
            except:
                creation_time = None

        return VideoMetadata(
            file_path=video_path,
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            duration_seconds=duration_seconds,
            codec=codec,
            file_size_bytes=file_size_bytes,
            creation_time=creation_time,
        )

    finally:
        cap.release()
