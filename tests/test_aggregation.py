"""
Tests for event aggregation (Phase 5).
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from src.event_detection import (
    DetectionEvent,
    DetectionEventBuilder,
    EventType,
    EventAggregator
)
from src.scoring import ScoringEngine


def load_config():
    """Load configuration."""
    config_path = Path(__file__).parent.parent / 'configs' / 'config.yaml'
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_test_event(
    start_time: float,
    end_time: float,
    score: float,
    event_type: EventType = EventType.BROWSING
) -> DetectionEvent:
    """Create a test event with specific timing and score."""

    builder = DetectionEventBuilder()

    event = (builder
        .with_timing(
            start_frame=int(start_time * 30),
            end_frame=int(end_time * 30),
            start_time=start_time,
            end_time=end_time
        )
        .with_event_classification(
            event_type=event_type,
            confidence=0.7,
            base_score=score
        )
        .with_motion_data(
            intensity=score,
            percentage=15.0,
            motion_score=score
        )
        .with_people_data(
            avg_count=2.0,
            max_count=2,
            people_score=score
        )
        .with_duration_score(score)
        .with_ml_confidence(
            confidence=0.7,
            score=score
        )
        .with_time_factor(
            category="regular_hours",
            bonus=0
        )
        .build()
    )

    # Manually set final score for testing
    event.final_score = score
    event.priority_category = 'medium'

    return event


def test_score_filtering():
    """Test filtering by minimum score."""
    print("\n" + "="*60)
    print("Testing Score Filtering")
    print("="*60)

    config = load_config()
    scoring_engine = ScoringEngine(config)
    aggregator = EventAggregator(config, scoring_engine)

    try:
        # Create events with different scores
        events = [
            create_test_event(0, 10, 85),   # Above threshold
            create_test_event(15, 25, 75),  # Above threshold
            create_test_event(30, 40, 25),  # Below threshold (min=30)
            create_test_event(45, 55, 35),  # Above threshold
            create_test_event(60, 70, 15),  # Below threshold
        ]

        print(f"\nOriginal events: {len(events)}")
        for i, event in enumerate(events, 1):
            print(f"  Event {i}: score={event.final_score}")

        # Filter by score
        filtered = aggregator._filter_by_score(events)

        print(f"\nFiltered events (min_score={aggregator.min_event_score}): {len(filtered)}")
        for i, event in enumerate(filtered, 1):
            print(f"  Event {i}: score={event.final_score}")

        # Verify correct number filtered
        assert len(filtered) == 3, f"Expected 3 events, got {len(filtered)}"

        print("\n✓ Score filtering test successful!")
        return True

    except Exception as e:
        print(f"\n✗ Error in score filtering: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_event_deduplication():
    """Test event deduplication."""
    print("\n" + "="*60)
    print("Testing Event Deduplication")
    print("="*60)

    config = load_config()
    scoring_engine = ScoringEngine(config)
    aggregator = EventAggregator(config, scoring_engine)

    try:
        # Create overlapping events (dedup window is 10s)
        events = [
            create_test_event(0, 15, 80),    # Event 1
            create_test_event(12, 20, 85),   # Overlaps with Event 1, higher score - KEEP
            create_test_event(40, 50, 70),   # Event 2 (separate, >10s gap)
            create_test_event(48, 55, 65),   # Overlaps with Event 2, lower score
            create_test_event(80, 90, 90),   # Event 3 (separate, >10s gap) - KEEP
        ]

        print(f"\nOriginal events: {len(events)}")
        for i, event in enumerate(events, 1):
            print(f"  Event {i}: {event.start_time}s-{event.end_time}s, score={event.final_score}")

        # Deduplicate
        deduped = aggregator._deduplicate_events(events)

        print(f"\nDeduplicated events: {len(deduped)}")
        for i, event in enumerate(deduped, 1):
            print(f"  Event {i}: {event.start_time}s-{event.end_time}s, score={event.final_score}")

        # Verify correct deduplication
        # Should keep: Event with score 85 (from group 1), Event with score 70 (from group 2), Event with score 90 (separate)
        assert len(deduped) == 3, f"Expected 3 events, got {len(deduped)}"

        # Verify kept highest scoring events from each group
        scores = [e.final_score for e in deduped]
        assert 85 in scores, "Should keep event with score 85"
        assert 70 in scores, "Should keep event with score 70"
        assert 90 in scores, "Should keep event with score 90"

        print("\n✓ Event deduplication test successful!")
        return True

    except Exception as e:
        print(f"\n✗ Error in deduplication: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_max_clips_limit():
    """Test max clips limit enforcement."""
    print("\n" + "="*60)
    print("Testing Max Clips Limit")
    print("="*60)

    config = load_config()
    scoring_engine = ScoringEngine(config)
    aggregator = EventAggregator(config, scoring_engine)

    try:
        # Create more events than max_clips (config has max_clips=100)
        # For testing, let's create 10 events and modify config
        aggregator.max_clips = 5  # Override for testing

        events = [
            create_test_event(0, 10, 90),
            create_test_event(15, 25, 85),
            create_test_event(30, 40, 80),
            create_test_event(45, 55, 75),
            create_test_event(60, 70, 70),
            create_test_event(75, 85, 65),
            create_test_event(90, 100, 60),
            create_test_event(105, 115, 55),
            create_test_event(120, 130, 50),
            create_test_event(135, 145, 45),
        ]

        print(f"\nOriginal events: {len(events)}")
        for i, event in enumerate(events, 1):
            print(f"  Event {i}: score={event.final_score}")

        # Apply limit
        limited = aggregator._apply_max_clips_limit(events)

        print(f"\nLimited events (max={aggregator.max_clips}): {len(limited)}")
        for i, event in enumerate(limited, 1):
            print(f"  Event {i}: score={event.final_score}")

        # Verify correct number and kept highest scores
        assert len(limited) == 5, f"Expected 5 events, got {len(limited)}"

        expected_scores = [90, 85, 80, 75, 70]
        actual_scores = sorted([e.final_score for e in limited], reverse=True)
        assert actual_scores == expected_scores, f"Expected top 5 scores, got {actual_scores}"

        print("\n✓ Max clips limit test successful!")
        return True

    except Exception as e:
        print(f"\n✗ Error in max clips limit: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_full_aggregation():
    """Test full aggregation pipeline."""
    print("\n" + "="*60)
    print("Testing Full Aggregation Pipeline")
    print("="*60)

    config = load_config()
    scoring_engine = ScoringEngine(config)
    aggregator = EventAggregator(config, scoring_engine)

    # Override for testing
    aggregator.max_clips = 5
    aggregator.min_event_score = 40

    try:
        # Create mix of events: overlapping, low score, high score
        events = [
            create_test_event(0, 15, 85),    # Keep
            create_test_event(10, 20, 90),   # Overlaps with above, higher - KEEP
            create_test_event(25, 35, 25),   # Low score - filter out
            create_test_event(40, 50, 80),   # Keep
            create_test_event(45, 55, 75),   # Overlaps with above, lower
            create_test_event(60, 70, 70),   # Keep
            create_test_event(75, 85, 65),   # Keep
            create_test_event(90, 100, 60),  # Keep
            create_test_event(105, 115, 55), # Would be 6th, limit is 5
            create_test_event(120, 130, 35), # Low score - filter out
        ]

        print(f"\nOriginal events: {len(events)}")

        # Run full aggregation
        final_events = aggregator.aggregate_events(events)

        print(f"\nFinal aggregated events: {len(final_events)}")
        for i, event in enumerate(final_events, 1):
            print(f"  Event {i}: {event.start_time}s-{event.end_time}s, "
                  f"score={event.final_score}, priority={event.priority_category}")

        # Get summary
        summary = aggregator.get_aggregation_summary(final_events)
        print("\nAggregation Summary:")
        print(f"  Total events: {summary['total_events']}")
        print(f"  Score stats: {summary['score_stats']}")
        print(f"  Priority breakdown: {summary['priority_breakdown']}")

        # Verify results
        assert len(final_events) <= 5, f"Should be max 5 events, got {len(final_events)}"
        assert all(e.final_score >= 40 for e in final_events), "All events should be above min score"

        print("\n✓ Full aggregation test successful!")
        return True

    except Exception as e:
        print(f"\n✗ Error in full aggregation: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_extraction_preparation():
    """Test preparation for extraction."""
    print("\n" + "="*60)
    print("Testing Extraction Preparation")
    print("="*60)

    config = load_config()
    scoring_engine = ScoringEngine(config)
    aggregator = EventAggregator(config, scoring_engine)

    try:
        # Create events with different priorities
        events = [
            create_test_event(0, 10, 88),   # Critical
            create_test_event(15, 25, 72),  # High
            create_test_event(30, 40, 55),  # Medium
            create_test_event(45, 55, 35),  # Low
        ]

        # Set priorities
        events[0].priority_category = 'critical'
        events[1].priority_category = 'high'
        events[2].priority_category = 'medium'
        events[3].priority_category = 'low'

        print("\nOriginal events:")
        for event in events:
            print(f"  {event.start_time}s: priority={event.priority_category}, score={event.final_score}")

        # Prepare for extraction
        prepared = aggregator.prepare_for_extraction(events)

        print("\nPrepared events (sorted by priority and score):")
        for i, event in enumerate(prepared, 1):
            print(f"  {i}. {event.start_time}s: priority={event.priority_category}, score={event.final_score}")

        # Verify sorting: critical first, then high, medium, low
        priorities = [e.priority_category for e in prepared]
        assert priorities == ['critical', 'high', 'medium', 'low'], f"Wrong sort order: {priorities}"

        # Create extraction plan
        plan = aggregator.create_extraction_plan(prepared)

        print("\nExtraction Plan:")
        print(f"  Total clips: {plan['total_clips']}")
        print(f"  Estimated output duration: {plan['estimated_output_duration']}s")
        print(f"  Clips:")
        for clip in plan['clips']:
            print(f"    {clip['clip_id']}: {clip['start_time']:.1f}s-{clip['end_time']:.1f}s, "
                  f"{clip['priority']}, score={clip['score']:.1f}")

        print("\n✓ Extraction preparation test successful!")
        return True

    except Exception as e:
        print(f"\n✗ Error in extraction preparation: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main test function."""
    print("="*60)
    print("Event Aggregation - Phase 5 Tests")
    print("="*60)

    # Run all tests
    results = {
        'Score Filtering': test_score_filtering(),
        'Event Deduplication': test_event_deduplication(),
        'Max Clips Limit': test_max_clips_limit(),
        'Full Aggregation': test_full_aggregation(),
        'Extraction Preparation': test_extraction_preparation(),
    }

    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)

    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {status}: {test_name}")

    passed_count = sum(1 for v in results.values() if v)
    total_count = len(results)

    print("\n" + "="*60)
    if passed_count == total_count:
        print("✅ All tests passed!")
    else:
        print(f"⚠ {passed_count}/{total_count} tests passed")
    print("="*60)


if __name__ == "__main__":
    main()
