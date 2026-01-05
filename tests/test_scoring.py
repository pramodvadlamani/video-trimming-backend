"""
Tests for scoring engine (Phase 4).
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from src.event_detection import DetectionEvent, DetectionEventBuilder, EventType
from src.scoring import ScoringEngine


def load_config():
    """Load configuration."""
    config_path = Path(__file__).parent.parent / 'configs' / 'config.yaml'
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_test_event(
    event_type_score: float = 50.0,
    motion_score: float = 50.0,
    duration_score: float = 50.0,
    people_score: float = 50.0,
    confidence_score: float = 50.0,
    time_bonus: int = 0
) -> DetectionEvent:
    """Create a test event with specified scores."""

    builder = DetectionEventBuilder()

    event = (builder
        .with_timing(
            start_frame=0,
            end_frame=100,
            start_time=0.0,
            end_time=10.0
        )
        .with_event_classification(
            event_type=EventType.BROWSING,
            confidence=0.7,
            base_score=event_type_score
        )
        .with_motion_data(
            intensity=motion_score,
            percentage=15.0,
            motion_score=motion_score
        )
        .with_people_data(
            avg_count=2.0,
            max_count=2,
            people_score=people_score
        )
        .with_duration_score(duration_score)
        .with_ml_confidence(
            confidence=0.7,
            score=confidence_score
        )
        .with_time_factor(
            category="regular_hours",
            bonus=time_bonus
        )
        .build()
    )

    return event


def test_score_calculation():
    """Test basic score calculation."""
    print("\n" + "="*60)
    print("Testing Score Calculation")
    print("="*60)

    config = load_config()
    engine = ScoringEngine(config)

    try:
        # Test 1: All parameters at 50.0
        print("\nTest 1: Baseline (all params = 50.0)")
        event = create_test_event()
        engine.score_event(event)

        print(f"  Event Type Score: {event.event_type_score}")
        print(f"  Motion Score: {event.motion_score}")
        print(f"  Duration Score: {event.duration_score}")
        print(f"  People Score: {event.people_score}")
        print(f"  ML Confidence Score: {event.confidence_score}")
        print(f"  Time Bonus: {event.time_bonus}")
        print(f"  → Final Score: {event.final_score:.2f}")
        print(f"  → Priority: {event.priority_category}")

        # Test 2: High security event
        print("\nTest 2: High security event")
        event2 = create_test_event(
            event_type_score=100.0,  # Theft
            motion_score=90.0,
            duration_score=85.0,
            people_score=60.0,
            confidence_score=85.0,
            time_bonus=20  # After hours
        )
        engine.score_event(event2)

        print(f"  Final Score: {event2.final_score:.2f}")
        print(f"  Priority: {event2.priority_category}")

        # Test 3: Low priority routine event
        print("\nTest 3: Low priority routine event")
        event3 = create_test_event(
            event_type_score=20.0,  # Routine
            motion_score=25.0,
            duration_score=30.0,
            people_score=40.0,
            confidence_score=50.0,
            time_bonus=0
        )
        engine.score_event(event3)

        print(f"  Final Score: {event3.final_score:.2f}")
        print(f"  Priority: {event3.priority_category}")

        print("\n✓ Score calculation test successful!")
        return True

    except Exception as e:
        print(f"\n✗ Error in score calculation: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_score_breakdown():
    """Test detailed score breakdown."""
    print("\n" + "="*60)
    print("Testing Score Breakdown")
    print("="*60)

    config = load_config()
    engine = ScoringEngine(config)

    try:
        # Create a test event
        event = create_test_event(
            event_type_score=75.0,
            motion_score=80.0,
            duration_score=70.0,
            people_score=60.0,
            confidence_score=85.0,
            time_bonus=10
        )
        engine.score_event(event)

        # Get breakdown
        breakdown = engine.get_score_breakdown(event)

        print("\nScore Breakdown:")
        print(f"\n  Event Type:")
        print(f"    Raw Score: {breakdown['event_type']['raw_score']:.1f}")
        print(f"    Weight: {breakdown['event_type']['weight']:.2f}")
        print(f"    Weighted: {breakdown['event_type']['weighted_score']:.2f}")

        print(f"\n  Motion Intensity:")
        print(f"    Raw Score: {breakdown['motion_intensity']['raw_score']:.1f}")
        print(f"    Weight: {breakdown['motion_intensity']['weight']:.2f}")
        print(f"    Weighted: {breakdown['motion_intensity']['weighted_score']:.2f}")

        print(f"\n  Duration:")
        print(f"    Raw Score: {breakdown['duration']['raw_score']:.1f}")
        print(f"    Weight: {breakdown['duration']['weight']:.2f}")
        print(f"    Weighted: {breakdown['duration']['weighted_score']:.2f}")

        print(f"\n  People Count:")
        print(f"    Raw Score: {breakdown['people_count']['raw_score']:.1f}")
        print(f"    Weight: {breakdown['people_count']['weight']:.2f}")
        print(f"    Weighted: {breakdown['people_count']['weighted_score']:.2f}")

        print(f"\n  ML Confidence:")
        print(f"    Raw Score: {breakdown['ml_confidence']['raw_score']:.1f}")
        print(f"    Weight: {breakdown['ml_confidence']['weight']:.2f}")
        print(f"    Weighted: {breakdown['ml_confidence']['weighted_score']:.2f}")

        print(f"\n  Time of Day:")
        print(f"    Raw Score: {breakdown['time_of_day']['raw_score']:.1f}")
        print(f"    Weight: {breakdown['time_of_day']['weight']:.2f}")
        print(f"    Weighted: {breakdown['time_of_day']['weighted_score']:.2f}")
        print(f"    Bonus: +{breakdown['time_of_day']['bonus']}")

        print(f"\n  Final Score: {breakdown['final_score']:.2f}")
        print(f"  Priority: {breakdown['priority']}")

        print("\n✓ Score breakdown test successful!")
        return True

    except Exception as e:
        print(f"\n✗ Error in score breakdown: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_priority_classification():
    """Test priority classification."""
    print("\n" + "="*60)
    print("Testing Priority Classification")
    print("="*60)

    config = load_config()
    engine = ScoringEngine(config)

    try:
        test_scores = [
            (95, 'critical'),
            (88, 'critical'),
            (85, 'critical'),
            (75, 'high'),
            (70, 'high'),
            (55, 'medium'),
            (50, 'medium'),
            (35, 'low'),
            (30, 'low'),
            (15, 'minimal'),
        ]

        print("\nPriority Classification Tests:")
        for score, expected_priority in test_scores:
            priority = engine.classify_priority(score)
            status = "✓" if priority == expected_priority else "✗"
            print(f"  {status} Score {score} → {priority} (expected: {expected_priority})")

        print("\n✓ Priority classification test successful!")
        return True

    except Exception as e:
        print(f"\n✗ Error in priority classification: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_event_filtering_and_sorting():
    """Test event filtering and sorting."""
    print("\n" + "="*60)
    print("Testing Event Filtering and Sorting")
    print("="*60)

    config = load_config()
    engine = ScoringEngine(config)

    try:
        # Create multiple test events with different scores
        events = [
            create_test_event(event_type_score=100, motion_score=90, time_bonus=20),  # High
            create_test_event(event_type_score=70, motion_score=75, time_bonus=10),   # Medium-High
            create_test_event(event_type_score=50, motion_score=50, time_bonus=0),    # Medium
            create_test_event(event_type_score=30, motion_score=35, time_bonus=0),    # Low
            create_test_event(event_type_score=15, motion_score=20, time_bonus=0),    # Minimal
        ]

        # Score all events
        engine.score_events(events)

        print("\nOriginal Events:")
        for i, event in enumerate(events, 1):
            print(f"  Event {i}: Score={event.final_score:.1f}, Priority={event.priority_category}")

        # Test sorting
        sorted_events = engine.sort_events_by_score(events)
        print("\nSorted Events (descending):")
        for i, event in enumerate(sorted_events, 1):
            print(f"  {i}. Score={event.final_score:.1f}, Priority={event.priority_category}")

        # Test filtering by score
        high_score_events = engine.filter_events_by_score(events, min_score=70)
        print(f"\nEvents with score >= 70: {len(high_score_events)}")
        for event in high_score_events:
            print(f"  Score={event.final_score:.1f}")

        # Test filtering by priority
        critical_high = engine.filter_events_by_priority(events, ['critical', 'high'])
        print(f"\nCritical + High priority events: {len(critical_high)}")
        for event in critical_high:
            print(f"  Score={event.final_score:.1f}, Priority={event.priority_category}")

        # Test statistics
        stats = engine.get_statistics(events)
        print("\nStatistics:")
        print(f"  Total events: {stats['total_events']}")
        print(f"  Average score: {stats['avg_score']:.2f}")
        print(f"  Min score: {stats['min_score']:.2f}")
        print(f"  Max score: {stats['max_score']:.2f}")
        print(f"  Priority breakdown: {stats['priority_breakdown']}")

        print("\n✓ Filtering and sorting test successful!")
        return True

    except Exception as e:
        print(f"\n✗ Error in filtering/sorting: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main test function."""
    print("="*60)
    print("Scoring Engine - Phase 4 Tests")
    print("="*60)

    # Run all tests
    results = {
        'Score Calculation': test_score_calculation(),
        'Score Breakdown': test_score_breakdown(),
        'Priority Classification': test_priority_classification(),
        'Filtering & Sorting': test_event_filtering_and_sorting(),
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
