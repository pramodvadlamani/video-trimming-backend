"""
Motion Analyzer
Analyzes video frames for motion and generates motion timeline.
"""

from pathlib import Path
from typing import List, Tuple
import numpy as np
from loguru import logger

from .video_metadata import VideoMetadata
from .frame_extractor import FrameExtractor
from .motion_detector import MotionDetector
from .motion_event import MotionEvent, MotionTimeline, MotionIntensity


class MotionAnalyzer:
    """
    Analyzes video for motion and generates timeline of motion events.

    Combines frame extraction, motion detection, and temporal analysis
    to identify significant motion events in video footage.
    """

    def __init__(self, config: dict):
        """
        Initialize MotionAnalyzer.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.frame_extractor = FrameExtractor(config)
        self.motion_detector = MotionDetector(config)
        self.timeline = MotionTimeline(config)

    def analyze_video(
        self,
        video_path: Path,
        metadata: VideoMetadata
    ) -> MotionTimeline:
        """
        Analyze video for motion and generate timeline.

        Args:
            video_path: Path to video file
            metadata: Video metadata

        Returns:
            MotionTimeline with detected motion events
        """
        logger.info("Starting motion analysis...")

        # Extract frames
        frames = self.frame_extractor.extract_frames(video_path, metadata)

        # Process frames for motion detection
        motion_results = self.motion_detector.process_video_for_motion(frames)

        # Build motion events from frame-by-frame results
        events = self._build_motion_events(motion_results)

        logger.info(f"Initial motion detection found {len(events)} raw events")

        # Add events to timeline
        self.timeline = MotionTimeline(self.config)
        for event in events:
            self.timeline.add_event(event)

        # Apply temporal smoothing
        self._apply_temporal_smoothing()

        logger.info("Motion analysis complete")
        logger.info(str(self.timeline))

        return self.timeline

    def _build_motion_events(
        self,
        motion_results: List[Tuple[int, float, bool, float, float]]
    ) -> List[MotionEvent]:
        """
        Build motion events from frame-by-frame motion detection results.

        Groups consecutive frames with motion into events.

        Args:
            motion_results: Generator of motion detection results

        Returns:
            List of MotionEvent objects
        """
        events = []
        current_event_data = None

        for frame_num, timestamp, motion_detected, motion_pct, intensity_score in motion_results:
            if motion_detected:
                if current_event_data is None:
                    # Start new event
                    current_event_data = {
                        'start_frame': frame_num,
                        'start_time': timestamp,
                        'frames': [],
                        'motion_percentages': [],
                        'intensity_scores': []
                    }

                # Add frame data to current event
                current_event_data['frames'].append(frame_num)
                current_event_data['motion_percentages'].append(motion_pct)
                current_event_data['intensity_scores'].append(intensity_score)
                current_event_data['end_frame'] = frame_num
                current_event_data['end_time'] = timestamp

            else:
                # No motion detected
                if current_event_data is not None:
                    # End current event
                    event = self._create_motion_event(current_event_data)
                    if event is not None:
                        events.append(event)
                    current_event_data = None

        # Handle final event if video ends with motion
        if current_event_data is not None:
            event = self._create_motion_event(current_event_data)
            if event is not None:
                events.append(event)

        return events

    def _create_motion_event(self, event_data: dict) -> MotionEvent:
        """
        Create MotionEvent from accumulated event data.

        Args:
            event_data: Dictionary with event frame data

        Returns:
            MotionEvent object or None if invalid
        """
        if not event_data['frames']:
            return None

        # Calculate statistics
        motion_percentages = event_data['motion_percentages']
        intensity_scores = event_data['intensity_scores']

        avg_motion = np.mean(motion_percentages)
        max_motion = np.max(motion_percentages)
        avg_intensity = np.mean(intensity_scores)
        max_intensity = np.max(intensity_scores)

        # Categorize intensity
        if avg_intensity >= 90:
            intensity_cat = MotionIntensity.VERY_HIGH
        elif avg_intensity >= 70:
            intensity_cat = MotionIntensity.HIGH
        elif avg_intensity >= 50:
            intensity_cat = MotionIntensity.MEDIUM
        elif avg_intensity >= 30:
            intensity_cat = MotionIntensity.LOW
        else:
            intensity_cat = MotionIntensity.VERY_LOW

        return MotionEvent(
            start_frame=event_data['start_frame'],
            end_frame=event_data['end_frame'],
            start_time=event_data['start_time'],
            end_time=event_data['end_time'],
            avg_motion_percentage=avg_motion,
            max_motion_percentage=max_motion,
            avg_intensity_score=avg_intensity,
            max_intensity_score=max_intensity,
            frame_count=len(event_data['frames']),
            intensity_category=intensity_cat
        )

    def _apply_temporal_smoothing(self):
        """
        Apply temporal smoothing to motion timeline.

        Merges nearby events and filters short events.
        """
        logger.info("Applying temporal smoothing...")

        # Merge overlapping/nearby events
        self.timeline.merge_overlapping_events()

        # Filter out very short events (noise)
        self.timeline.filter_short_events()

        logger.info(f"After smoothing: {len(self.timeline)} events remain")

    def get_timeline(self) -> MotionTimeline:
        """Get the motion timeline."""
        return self.timeline

    def reset(self):
        """Reset analyzer for processing new video."""
        self.motion_detector.reset()
        self.timeline = MotionTimeline(self.config)
        logger.debug("Motion analyzer reset")
