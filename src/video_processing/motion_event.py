"""
Motion Event and Timeline
Data structures for storing and managing motion detection results.
"""

from dataclasses import dataclass, field
from typing import List, Optional
from enum import Enum
import numpy as np
from loguru import logger


class MotionIntensity(Enum):
    """Motion intensity categories."""

    VERY_LOW = "very_low"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    VERY_HIGH = "very_high"


@dataclass
class MotionEvent:
    """
    Represents a detected motion event.

    A motion event is a continuous period where motion was detected,
    with associated intensity scores and timing information.
    """

    start_frame: int
    end_frame: int
    start_time: float  # seconds
    end_time: float  # seconds
    avg_motion_percentage: float  # 0-100
    max_motion_percentage: float  # 0-100
    avg_intensity_score: float  # 0-100
    max_intensity_score: float  # 0-100
    frame_count: int
    intensity_category: MotionIntensity

    @property
    def duration(self) -> float:
        """Get event duration in seconds."""
        return self.end_time - self.start_time

    @property
    def motion_score(self) -> float:
        """
        Calculate overall motion score (0-100) for this event.

        Combines average intensity and duration.
        """
        # Base score from average intensity (70% weight)
        intensity_component = self.avg_intensity_score * 0.7

        # Duration bonus (30% weight, capped at 30 points)
        # Longer events = more important
        duration_bonus = min(30, self.duration * 3)

        return min(100, intensity_component + duration_bonus)

    def overlaps_with(self, other: 'MotionEvent', tolerance_sec: float = 0.5) -> bool:
        """
        Check if this event overlaps with another event.

        Args:
            other: Another MotionEvent
            tolerance_sec: Time tolerance for considering events as overlapping

        Returns:
            True if events overlap
        """
        return (
            (self.start_time - tolerance_sec) <= other.end_time and
            (self.end_time + tolerance_sec) >= other.start_time
        )

    def merge_with(self, other: 'MotionEvent') -> 'MotionEvent':
        """
        Merge this event with another overlapping event.

        Args:
            other: Another MotionEvent to merge with

        Returns:
            New merged MotionEvent
        """
        # Calculate weighted averages based on frame counts
        total_frames = self.frame_count + other.frame_count

        avg_motion = (
            (self.avg_motion_percentage * self.frame_count +
             other.avg_motion_percentage * other.frame_count) / total_frames
        )

        avg_intensity = (
            (self.avg_intensity_score * self.frame_count +
             other.avg_intensity_score * other.frame_count) / total_frames
        )

        # Determine intensity category from merged average
        intensity_cat = self._categorize_intensity(avg_intensity)

        return MotionEvent(
            start_frame=min(self.start_frame, other.start_frame),
            end_frame=max(self.end_frame, other.end_frame),
            start_time=min(self.start_time, other.start_time),
            end_time=max(self.end_time, other.end_time),
            avg_motion_percentage=avg_motion,
            max_motion_percentage=max(self.max_motion_percentage, other.max_motion_percentage),
            avg_intensity_score=avg_intensity,
            max_intensity_score=max(self.max_intensity_score, other.max_intensity_score),
            frame_count=total_frames,
            intensity_category=intensity_cat
        )

    @staticmethod
    def _categorize_intensity(score: float) -> MotionIntensity:
        """Categorize intensity score into category."""
        if score >= 90:
            return MotionIntensity.VERY_HIGH
        elif score >= 70:
            return MotionIntensity.HIGH
        elif score >= 50:
            return MotionIntensity.MEDIUM
        elif score >= 30:
            return MotionIntensity.LOW
        else:
            return MotionIntensity.VERY_LOW

    def __str__(self) -> str:
        """String representation."""
        return (
            f"MotionEvent({self.start_time:.2f}s - {self.end_time:.2f}s, "
            f"duration={self.duration:.2f}s, intensity={self.intensity_category.value}, "
            f"score={self.motion_score:.1f})"
        )


class MotionTimeline:
    """
    Timeline of motion events detected in a video.

    Manages a collection of motion events with support for
    merging, filtering, and analysis.
    """

    def __init__(self, config: dict):
        """
        Initialize MotionTimeline.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.events: List[MotionEvent] = []
        self.merge_window = config['motion_detection']['merge_window_sec']
        self.min_duration = config['motion_detection']['min_motion_duration_sec']

    def add_event(self, event: MotionEvent):
        """
        Add a motion event to the timeline.

        Args:
            event: MotionEvent to add
        """
        self.events.append(event)

    def merge_overlapping_events(self):
        """
        Merge overlapping or nearby motion events.

        Events within merge_window seconds of each other are combined.
        """
        if not self.events:
            return

        # Sort events by start time
        self.events.sort(key=lambda e: e.start_time)

        merged_events = []
        current_event = self.events[0]

        for next_event in self.events[1:]:
            if current_event.overlaps_with(next_event, self.merge_window):
                # Merge events
                current_event = current_event.merge_with(next_event)
            else:
                # No overlap, save current and move to next
                merged_events.append(current_event)
                current_event = next_event

        # Add the last event
        merged_events.append(current_event)

        original_count = len(self.events)
        self.events = merged_events

        logger.info(
            f"Merged {original_count} events into {len(self.events)} events "
            f"(merge window: {self.merge_window}s)"
        )

    def filter_short_events(self):
        """Remove events shorter than minimum duration."""
        original_count = len(self.events)

        self.events = [
            event for event in self.events
            if event.duration >= self.min_duration
        ]

        filtered_count = original_count - len(self.events)

        if filtered_count > 0:
            logger.info(
                f"Filtered {filtered_count} short events "
                f"(min duration: {self.min_duration}s)"
            )

    def get_top_events(self, n: int = 10) -> List[MotionEvent]:
        """
        Get top N events by motion score.

        Args:
            n: Number of events to return

        Returns:
            List of top N motion events
        """
        sorted_events = sorted(self.events, key=lambda e: e.motion_score, reverse=True)
        return sorted_events[:n]

    def get_events_by_intensity(
        self,
        min_intensity: MotionIntensity = MotionIntensity.MEDIUM
    ) -> List[MotionEvent]:
        """
        Get events with minimum intensity level.

        Args:
            min_intensity: Minimum intensity category

        Returns:
            List of events meeting intensity threshold
        """
        intensity_order = [
            MotionIntensity.VERY_LOW,
            MotionIntensity.LOW,
            MotionIntensity.MEDIUM,
            MotionIntensity.HIGH,
            MotionIntensity.VERY_HIGH
        ]

        min_index = intensity_order.index(min_intensity)

        return [
            event for event in self.events
            if intensity_order.index(event.intensity_category) >= min_index
        ]

    def get_statistics(self) -> dict:
        """
        Get timeline statistics.

        Returns:
            Dictionary with timeline statistics
        """
        if not self.events:
            return {
                'total_events': 0,
                'total_motion_time': 0.0,
                'avg_event_duration': 0.0,
                'avg_intensity_score': 0.0,
                'intensity_breakdown': {}
            }

        total_motion_time = sum(event.duration for event in self.events)
        avg_duration = total_motion_time / len(self.events)
        avg_intensity = np.mean([event.avg_intensity_score for event in self.events])

        # Count events by intensity
        intensity_counts = {}
        for intensity in MotionIntensity:
            count = sum(1 for e in self.events if e.intensity_category == intensity)
            intensity_counts[intensity.value] = count

        return {
            'total_events': len(self.events),
            'total_motion_time': total_motion_time,
            'avg_event_duration': avg_duration,
            'avg_intensity_score': avg_intensity,
            'intensity_breakdown': intensity_counts
        }

    def __len__(self) -> int:
        """Get number of events in timeline."""
        return len(self.events)

    def __iter__(self):
        """Iterate over events."""
        return iter(self.events)

    def __str__(self) -> str:
        """String representation."""
        stats = self.get_statistics()
        return (
            f"MotionTimeline(\n"
            f"  total_events: {stats['total_events']}\n"
            f"  total_motion_time: {stats['total_motion_time']:.2f}s\n"
            f"  avg_event_duration: {stats['avg_event_duration']:.2f}s\n"
            f"  avg_intensity_score: {stats['avg_intensity_score']:.1f}\n"
            f")"
        )
