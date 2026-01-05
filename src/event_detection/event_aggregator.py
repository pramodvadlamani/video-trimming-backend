"""
Event Aggregator
Aggregates, deduplicates, and filters detection events.
"""

from typing import List, Optional
from loguru import logger

from .detection_event import DetectionEvent
from ..scoring.scoring_engine import ScoringEngine


class EventAggregator:
    """
    Aggregates and filters detection events.

    Handles:
    - Event deduplication (merging overlapping/nearby events)
    - Score-based filtering
    - Max clips limit enforcement
    - Final event list preparation
    """

    def __init__(self, config: dict, scoring_engine: ScoringEngine):
        """
        Initialize EventAggregator.

        Args:
            config: Configuration dictionary
            scoring_engine: ScoringEngine instance for scoring
        """
        self.config = config
        self.scoring_engine = scoring_engine

        self.deduplication_window = config['event_detection']['deduplication_window_sec']
        self.min_event_score = config['event_detection']['min_event_score']
        self.max_clips = config['event_detection']['max_clips']

        logger.info(
            f"Event aggregator initialized: "
            f"dedup_window={self.deduplication_window}s, "
            f"min_score={self.min_event_score}, "
            f"max_clips={self.max_clips}"
        )

    def aggregate_events(self, events: List[DetectionEvent]) -> List[DetectionEvent]:
        """
        Aggregate events: score, deduplicate, filter, and limit.

        Args:
            events: List of raw DetectionEvent objects

        Returns:
            Processed list of events ready for clip extraction
        """
        logger.info(f"Aggregating {len(events)} events...")

        if not events:
            logger.warning("No events to aggregate")
            return []

        # Step 0: Filter by enabled event types
        logger.info("Step 1/5: Filtering by enabled event types...")
        enabled_events = self._filter_disabled_event_types(events)

        # Step 1: Score all events
        logger.info("Step 2/5: Scoring events...")
        scored_events = self.scoring_engine.score_events(enabled_events)

        # Step 2: Filter by minimum score
        logger.info("Step 3/5: Filtering by minimum score...")
        filtered_events = self._filter_by_score(scored_events)

        # Step 3: Deduplicate overlapping events
        logger.info("Step 4/5: Deduplicating events...")
        deduped_events = self._deduplicate_events(filtered_events)

        # Step 4: Apply max clips limit
        logger.info("Step 5/5: Applying max clips limit...")
        final_events = self._apply_max_clips_limit(deduped_events)

        logger.info(f"Aggregation complete: {len(final_events)} final events")

        return final_events

    def _filter_disabled_event_types(self, events: List[DetectionEvent]) -> List[DetectionEvent]:
        """
        Filter out events whose types are not enabled in config.

        Args:
            events: List of detection events

        Returns:
            Filtered list with only enabled event types
        """
        from .event_classifier import EventClassifier

        classifier = EventClassifier(self.config)
        original_count = len(events)

        enabled_events = []
        for event in events:
            # Check if event type has a configured score (not default 50)
            base_score = classifier.get_event_base_score(event.event_type)

            # If score is exactly 50.0, it's likely using the default (disabled)
            # But also check if it's actually in the config
            event_map = {
                'loitering': ('security', 'loitering'),
                'dwell_time': ('customer_activity', 'dwell_time'),
                'browsing': ('customer_activity', 'browsing'),
                'entry_exit': ('customer_activity', 'entry_exit'),
                'cleaning': ('routine', 'cleaning'),
                'walkthrough': ('routine', 'walkthrough'),
            }

            # Get the config path for this event type
            event_name = event.event_type.value.lower()
            is_enabled = False

            # Check all categories in config
            for category in ['security', 'crowd', 'customer_service', 'operational', 'customer_activity', 'routine']:
                if category in self.config['event_types']:
                    if event_name in self.config['event_types'][category]:
                        is_enabled = True
                        break

            if is_enabled:
                enabled_events.append(event)
            else:
                logger.debug(f"Filtered out disabled event type: {event.event_type.value}")

        filtered_count = original_count - len(enabled_events)

        if filtered_count > 0:
            logger.info(f"Filtered {filtered_count} events with disabled event types")

        return enabled_events

    def _filter_by_score(self, events: List[DetectionEvent]) -> List[DetectionEvent]:
        """
        Filter events by minimum score threshold.

        Args:
            events: List of scored events

        Returns:
            Filtered list of events
        """
        original_count = len(events)

        filtered = [
            event for event in events
            if event.final_score >= self.min_event_score
        ]

        filtered_count = original_count - len(filtered)

        if filtered_count > 0:
            logger.info(
                f"Filtered {filtered_count} events below min score "
                f"({self.min_event_score})"
            )

        return filtered

    def _deduplicate_events(self, events: List[DetectionEvent]) -> List[DetectionEvent]:
        """
        Deduplicate overlapping or nearby events.

        When events overlap or are very close in time, keep the one
        with the higher score.

        Args:
            events: List of events

        Returns:
            Deduplicated list of events
        """
        if len(events) <= 1:
            return events

        # Sort by start time
        sorted_events = sorted(events, key=lambda e: e.start_time)

        deduped = []
        i = 0

        while i < len(sorted_events):
            current_event = sorted_events[i]
            overlapping_events = [current_event]

            # Find all events that overlap with current
            j = i + 1
            while j < len(sorted_events):
                next_event = sorted_events[j]

                if self._events_overlap(current_event, next_event):
                    overlapping_events.append(next_event)
                    j += 1
                else:
                    break

            # Keep the highest scoring event from overlapping group
            best_event = max(overlapping_events, key=lambda e: e.final_score)
            deduped.append(best_event)

            # Skip all overlapping events
            i = j

        removed_count = len(events) - len(deduped)

        if removed_count > 0:
            logger.info(
                f"Deduplicated {removed_count} overlapping events "
                f"(window: {self.deduplication_window}s)"
            )

        return deduped

    def _events_overlap(
        self,
        event1: DetectionEvent,
        event2: DetectionEvent
    ) -> bool:
        """
        Check if two events overlap or are within deduplication window.

        Args:
            event1: First event
            event2: Second event

        Returns:
            True if events overlap
        """
        # Check if events overlap with tolerance window
        return (
            (event1.start_time - self.deduplication_window) <= event2.end_time and
            (event1.end_time + self.deduplication_window) >= event2.start_time
        )

    def _apply_max_clips_limit(
        self,
        events: List[DetectionEvent]
    ) -> List[DetectionEvent]:
        """
        Limit number of events to max_clips.

        Keeps highest scoring events if limit is exceeded.

        Args:
            events: List of events

        Returns:
            Limited list of events
        """
        if len(events) <= self.max_clips:
            return events

        # Sort by score (descending) and take top N
        sorted_by_score = sorted(
            events,
            key=lambda e: e.final_score,
            reverse=True
        )

        limited_events = sorted_by_score[:self.max_clips]

        # Re-sort by time for output
        limited_events.sort(key=lambda e: e.start_time)

        logger.info(
            f"Limited events to top {self.max_clips} "
            f"(removed {len(events) - self.max_clips} lower-scoring events)"
        )

        return limited_events

    def get_aggregation_summary(self, events: List[DetectionEvent]) -> dict:
        """
        Get summary statistics for aggregated events.

        Args:
            events: List of aggregated events

        Returns:
            Dictionary with summary statistics
        """
        if not events:
            return {
                'total_events': 0,
                'priority_breakdown': {},
                'score_stats': {},
                'event_type_breakdown': {}
            }

        # Get scoring statistics
        score_stats = self.scoring_engine.get_statistics(events)

        # Count event types
        event_type_counts = {}
        for event in events:
            event_type = event.event_type.value
            event_type_counts[event_type] = event_type_counts.get(event_type, 0) + 1

        # Sort event types by count
        top_event_types = sorted(
            event_type_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )[:5]  # Top 5

        return {
            'total_events': len(events),
            'priority_breakdown': score_stats['priority_breakdown'],
            'score_stats': {
                'avg_score': score_stats['avg_score'],
                'min_score': score_stats['min_score'],
                'max_score': score_stats['max_score']
            },
            'top_event_types': dict(top_event_types)
        }

    def prepare_for_extraction(
        self,
        events: List[DetectionEvent]
    ) -> List[DetectionEvent]:
        """
        Final preparation of events for clip extraction.

        Sorts events by priority (critical first) then by score.

        Args:
            events: List of aggregated events

        Returns:
            Sorted list ready for extraction
        """
        # Define priority order
        priority_order = {
            'critical': 0,
            'high': 1,
            'medium': 2,
            'low': 3,
            'minimal': 4
        }

        # Sort by priority (primary) and score (secondary)
        sorted_events = sorted(
            events,
            key=lambda e: (
                priority_order.get(e.priority_category, 99),
                -e.final_score  # Negative for descending order
            )
        )

        logger.info(
            f"Prepared {len(sorted_events)} events for extraction "
            f"(sorted by priority and score)"
        )

        return sorted_events

    def create_extraction_plan(
        self,
        events: List[DetectionEvent]
    ) -> dict:
        """
        Create a plan for video clip extraction.

        Args:
            events: List of final events

        Returns:
            Dictionary with extraction plan
        """
        plan = {
            'total_clips': len(events),
            'estimated_output_duration': len(events) * 15,  # seconds
            'clips': []
        }

        for i, event in enumerate(events, 1):
            clip_info = {
                'clip_id': i,
                'start_time': event.start_time,
                'end_time': event.end_time,
                'duration': event.duration_seconds,
                'event_type': event.event_type.value,
                'priority': event.priority_category,
                'score': event.final_score,
                'notes': event.notes
            }
            plan['clips'].append(clip_info)

        return plan
