"""
Scoring Engine
Calculates weighted final scores for events based on multiple parameters.
"""

from typing import List, Tuple
from loguru import logger

from ..event_detection.detection_event import DetectionEvent


class ScoringEngine:
    """
    Calculates weighted importance scores for events.

    Combines 6 scoring parameters with configurable weights:
    1. Event Type Score (40%)
    2. Motion Intensity (15%)
    3. Duration (10%)
    4. People Count (15%)
    5. ML Confidence (10%)
    6. Time of Day (10%)

    Final score: 0-100
    """

    def __init__(self, config: dict):
        """
        Initialize ScoringEngine.

        Args:
            config: Configuration dictionary with scoring settings
        """
        self.config = config
        self.weights = config['scoring']['weights']
        self.priority_thresholds = config['scoring']['priority_thresholds']

        # Validate weights
        self._validate_weights()

        logger.info("Scoring engine initialized with configured weights")
        logger.debug(f"Weights: {self.weights}")

    def _validate_weights(self):
        """Validate that weights sum to approximately 1.0."""
        total_weight = sum(self.weights.values())

        if abs(total_weight - 1.0) > 0.01:
            logger.warning(
                f"Scoring weights sum to {total_weight:.3f}, not 1.0. "
                f"Scores may be outside 0-100 range."
            )

    def calculate_final_score(self, event: DetectionEvent) -> float:
        """
        Calculate weighted final score for an event.

        Args:
            event: DetectionEvent with all scoring parameters

        Returns:
            Final score (0-100)
        """
        # Get weights
        w_event = self.weights['event_type']
        w_motion = self.weights['motion_intensity']
        w_duration = self.weights['duration']
        w_people = self.weights['people_count']
        w_confidence = self.weights['ml_confidence']
        w_time = self.weights['time_of_day']

        # Calculate weighted components
        event_component = event.event_type_score * w_event
        motion_component = event.motion_score * w_motion
        duration_component = event.duration_score * w_duration
        people_component = event.people_score * w_people
        confidence_component = event.confidence_score * w_confidence

        # Time component: scale time_bonus (0-20) to 0-100, then apply weight
        time_score = min(100, event.time_bonus * 5)  # 20 * 5 = 100 max
        time_component = time_score * w_time

        # Sum all components
        final_score = (
            event_component +
            motion_component +
            duration_component +
            people_component +
            confidence_component +
            time_component
        )

        # Normalize to 0-100 range
        final_score = max(0, min(100, final_score))

        logger.debug(
            f"Score calculation: event={event_component:.1f}, "
            f"motion={motion_component:.1f}, duration={duration_component:.1f}, "
            f"people={people_component:.1f}, confidence={confidence_component:.1f}, "
            f"time={time_component:.1f} → final={final_score:.1f}"
        )

        return final_score

    def classify_priority(self, score: float) -> str:
        """
        Classify event priority based on final score.

        Args:
            score: Final score (0-100)

        Returns:
            Priority category: 'critical', 'high', 'medium', 'low', or 'minimal'
        """
        if score >= self.priority_thresholds['critical']:
            return 'critical'
        elif score >= self.priority_thresholds['high']:
            return 'high'
        elif score >= self.priority_thresholds['medium']:
            return 'medium'
        elif score >= self.priority_thresholds['low']:
            return 'low'
        else:
            return 'minimal'

    def score_event(self, event: DetectionEvent) -> DetectionEvent:
        """
        Calculate final score and priority for an event.

        Updates the event object in-place with final_score and priority_category.

        Args:
            event: DetectionEvent to score

        Returns:
            Same event object with scores calculated
        """
        # Calculate final score
        final_score = self.calculate_final_score(event)
        event.final_score = final_score

        # Classify priority
        priority = self.classify_priority(final_score)
        event.priority_category = priority

        logger.debug(
            f"Event scored: {event.event_type.value} → "
            f"score={final_score:.1f}, priority={priority}"
        )

        return event

    def score_events(self, events: List[DetectionEvent]) -> List[DetectionEvent]:
        """
        Score multiple events.

        Args:
            events: List of DetectionEvent objects

        Returns:
            Same list with all events scored
        """
        logger.info(f"Scoring {len(events)} events...")

        for event in events:
            self.score_event(event)

        # Log summary
        priority_counts = {}
        for event in events:
            priority_counts[event.priority_category] = \
                priority_counts.get(event.priority_category, 0) + 1

        logger.info(f"Scoring complete. Priority breakdown: {priority_counts}")

        return events

    def get_score_breakdown(self, event: DetectionEvent) -> dict:
        """
        Get detailed score breakdown for an event.

        Args:
            event: DetectionEvent

        Returns:
            Dictionary with score components
        """
        w_event = self.weights['event_type']
        w_motion = self.weights['motion_intensity']
        w_duration = self.weights['duration']
        w_people = self.weights['people_count']
        w_confidence = self.weights['ml_confidence']
        w_time = self.weights['time_of_day']

        time_score = min(100, event.time_bonus * 5)

        return {
            'event_type': {
                'raw_score': event.event_type_score,
                'weight': w_event,
                'weighted_score': event.event_type_score * w_event
            },
            'motion_intensity': {
                'raw_score': event.motion_score,
                'weight': w_motion,
                'weighted_score': event.motion_score * w_motion
            },
            'duration': {
                'raw_score': event.duration_score,
                'weight': w_duration,
                'weighted_score': event.duration_score * w_duration
            },
            'people_count': {
                'raw_score': event.people_score,
                'weight': w_people,
                'weighted_score': event.people_score * w_people
            },
            'ml_confidence': {
                'raw_score': event.confidence_score,
                'weight': w_confidence,
                'weighted_score': event.confidence_score * w_confidence
            },
            'time_of_day': {
                'raw_score': time_score,
                'weight': w_time,
                'weighted_score': time_score * w_time,
                'bonus': event.time_bonus
            },
            'final_score': event.final_score,
            'priority': event.priority_category
        }

    def sort_events_by_score(
        self,
        events: List[DetectionEvent],
        descending: bool = True
    ) -> List[DetectionEvent]:
        """
        Sort events by final score.

        Args:
            events: List of DetectionEvent objects
            descending: If True, sort highest to lowest (default)

        Returns:
            Sorted list of events
        """
        return sorted(
            events,
            key=lambda e: e.final_score,
            reverse=descending
        )

    def filter_events_by_score(
        self,
        events: List[DetectionEvent],
        min_score: float = 0.0,
        max_score: float = 100.0
    ) -> List[DetectionEvent]:
        """
        Filter events by score range.

        Args:
            events: List of DetectionEvent objects
            min_score: Minimum score threshold
            max_score: Maximum score threshold

        Returns:
            Filtered list of events
        """
        return [
            event for event in events
            if min_score <= event.final_score <= max_score
        ]

    def filter_events_by_priority(
        self,
        events: List[DetectionEvent],
        priorities: List[str]
    ) -> List[DetectionEvent]:
        """
        Filter events by priority categories.

        Args:
            events: List of DetectionEvent objects
            priorities: List of priority categories to include
                       e.g., ['critical', 'high']

        Returns:
            Filtered list of events
        """
        return [
            event for event in events
            if event.priority_category in priorities
        ]

    def get_statistics(self, events: List[DetectionEvent]) -> dict:
        """
        Get scoring statistics for a list of events.

        Args:
            events: List of DetectionEvent objects

        Returns:
            Dictionary with statistics
        """
        if not events:
            return {
                'total_events': 0,
                'avg_score': 0.0,
                'min_score': 0.0,
                'max_score': 0.0,
                'priority_breakdown': {}
            }

        scores = [e.final_score for e in events]

        priority_counts = {}
        for priority in ['critical', 'high', 'medium', 'low', 'minimal']:
            count = sum(1 for e in events if e.priority_category == priority)
            if count > 0:
                priority_counts[priority] = count

        return {
            'total_events': len(events),
            'avg_score': sum(scores) / len(scores),
            'min_score': min(scores),
            'max_score': max(scores),
            'priority_breakdown': priority_counts
        }
