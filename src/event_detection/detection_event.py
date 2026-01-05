"""
Detection Event
Combines motion detection and ML detection results into unified events.
"""

from dataclasses import dataclass
from typing import Optional
from datetime import datetime

from .event_classifier import EventType


@dataclass
class DetectionEvent:
    """
    Represents a detected event combining motion and ML detection.

    This is the main event structure used for scoring and clip extraction.
    """

    # Timing
    start_frame: int
    end_frame: int
    start_time: float  # seconds
    end_time: float  # seconds
    timestamp: Optional[datetime] = None  # Actual datetime if available

    # Event Classification
    event_type: EventType = EventType.NORMAL_TRAFFIC
    event_type_confidence: float = 0.5  # 0-1
    event_type_score: float = 50.0  # Base score from config (0-100)

    # Motion Data
    motion_intensity: float = 0.0  # 0-100
    motion_score: float = 0.0  # 0-100 (from motion intensity)
    motion_percentage: float = 0.0  # Percentage of frame with motion

    # People Detection
    avg_people_count: float = 0.0
    max_people_count: int = 0
    people_score: float = 0.0  # 0-100

    # Duration
    duration_seconds: float = 0.0
    duration_score: float = 0.0  # 0-100

    # ML Confidence
    ml_confidence: float = 0.0  # 0-1
    confidence_score: float = 0.0  # 0-100

    # Time Factor
    time_category: str = "regular_hours"
    time_bonus: int = 0  # Bonus points

    # Final Score (calculated)
    final_score: float = 0.0  # 0-100
    priority_category: str = "medium"  # critical/high/medium/low/minimal

    # Metadata
    frame_count: int = 0
    notes: str = ""

    @property
    def duration(self) -> float:
        """Get event duration in seconds."""
        return self.end_time - self.start_time

    @property
    def clip_id(self) -> str:
        """Generate a unique clip ID."""
        return f"{self.start_frame:06d}"

    def __str__(self) -> str:
        """String representation."""
        return (
            f"DetectionEvent({self.start_time:.2f}s-{self.end_time:.2f}s, "
            f"{self.event_type.value}, score={self.final_score:.1f}, "
            f"priority={self.priority_category})"
        )


class DetectionEventBuilder:
    """
    Builder for creating DetectionEvent from various inputs.
    """

    def __init__(self):
        self.event = DetectionEvent(
            start_frame=0,
            end_frame=0,
            start_time=0.0,
            end_time=0.0
        )

    def with_timing(
        self,
        start_frame: int,
        end_frame: int,
        start_time: float,
        end_time: float,
        timestamp: Optional[datetime] = None
    ) -> 'DetectionEventBuilder':
        """Set timing information."""
        self.event.start_frame = start_frame
        self.event.end_frame = end_frame
        self.event.start_time = start_time
        self.event.end_time = end_time
        self.event.timestamp = timestamp
        self.event.duration_seconds = end_time - start_time
        self.event.frame_count = end_frame - start_frame
        return self

    def with_event_classification(
        self,
        event_type: EventType,
        confidence: float,
        base_score: float
    ) -> 'DetectionEventBuilder':
        """Set event classification."""
        self.event.event_type = event_type
        self.event.event_type_confidence = confidence
        self.event.event_type_score = base_score
        return self

    def with_motion_data(
        self,
        intensity: float,
        percentage: float,
        motion_score: float
    ) -> 'DetectionEventBuilder':
        """Set motion detection data."""
        self.event.motion_intensity = intensity
        self.event.motion_percentage = percentage
        self.event.motion_score = motion_score
        return self

    def with_people_data(
        self,
        avg_count: float,
        max_count: int,
        people_score: float
    ) -> 'DetectionEventBuilder':
        """Set people detection data."""
        self.event.avg_people_count = avg_count
        self.event.max_people_count = max_count
        self.event.people_score = people_score
        return self

    def with_duration_score(self, score: float) -> 'DetectionEventBuilder':
        """Set duration score."""
        self.event.duration_score = score
        return self

    def with_ml_confidence(
        self,
        confidence: float,
        score: float
    ) -> 'DetectionEventBuilder':
        """Set ML confidence."""
        self.event.ml_confidence = confidence
        self.event.confidence_score = score
        return self

    def with_time_factor(
        self,
        category: str,
        bonus: int
    ) -> 'DetectionEventBuilder':
        """Set time-of-day factor."""
        self.event.time_category = category
        self.event.time_bonus = bonus
        return self

    def with_notes(self, notes: str) -> 'DetectionEventBuilder':
        """Set notes."""
        self.event.notes = notes
        return self

    def build(self) -> DetectionEvent:
        """Build and return the DetectionEvent."""
        return self.event
