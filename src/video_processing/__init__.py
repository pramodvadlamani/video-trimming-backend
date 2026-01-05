"""
Video Processing Module
Handles video loading, frame extraction, metadata parsing, and motion detection.
"""

from .video_metadata import VideoMetadata, extract_video_metadata
from .video_loader import VideoLoader
from .frame_extractor import FrameExtractor
from .time_parser import TimeParser, TimeCategory
from .motion_detector import MotionDetector
from .motion_event import MotionEvent, MotionTimeline, MotionIntensity
from .motion_analyzer import MotionAnalyzer

__all__ = [
    'VideoMetadata',
    'extract_video_metadata',
    'VideoLoader',
    'FrameExtractor',
    'TimeParser',
    'TimeCategory',
    'MotionDetector',
    'MotionEvent',
    'MotionTimeline',
    'MotionIntensity',
    'MotionAnalyzer',
]
