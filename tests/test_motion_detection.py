"""
Tests for motion detection modules.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from src.video_processing import (
    VideoLoader,
    MotionAnalyzer,
    MotionIntensity
)


def load_config():
    """Load configuration."""
    config_path = Path(__file__).parent.parent / 'configs' / 'config.yaml'
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def test_motion_analysis(video_path: Path):
    """Test motion analysis on video."""
    print("\n" + "="*60)
    print("Testing Motion Analysis")
    print("="*60)

    config = load_config()

    try:
        # Load video
        loader = VideoLoader(config)
        metadata = loader.load(video_path)

        print(f"\n✓ Video loaded: {metadata.duration_minutes:.2f} minutes")

        # Analyze motion
        analyzer = MotionAnalyzer(config)
        timeline = analyzer.analyze_video(video_path, metadata)

        print(f"\n✓ Motion analysis complete!")
        print(f"\n{timeline}")

        # Show statistics
        stats = timeline.get_statistics()
        print("\nMotion Statistics:")
        print(f"  Total events: {stats['total_events']}")
        print(f"  Total motion time: {stats['total_motion_time']:.2f}s")
        print(f"  Average event duration: {stats['avg_event_duration']:.2f}s")
        print(f"  Average intensity score: {stats['avg_intensity_score']:.1f}")

        print("\nIntensity Breakdown:")
        for intensity, count in stats['intensity_breakdown'].items():
            if count > 0:
                print(f"  {intensity}: {count} events")

        # Show top 5 events
        if len(timeline) > 0:
            print("\nTop 5 Motion Events:")
            top_events = timeline.get_top_events(5)
            for i, event in enumerate(top_events, 1):
                print(f"  {i}. {event}")

        return timeline

    except Exception as e:
        print(f"\n✗ Error in motion analysis: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_motion_filtering(timeline):
    """Test motion event filtering."""
    print("\n" + "="*60)
    print("Testing Motion Filtering")
    print("="*60)

    if timeline is None or len(timeline) == 0:
        print("\n⚠ No motion events to filter")
        return False

    try:
        # Get high-intensity events
        high_intensity_events = timeline.get_events_by_intensity(MotionIntensity.HIGH)
        print(f"\nHigh-intensity events: {len(high_intensity_events)}")

        # Get medium-intensity events
        medium_intensity_events = timeline.get_events_by_intensity(MotionIntensity.MEDIUM)
        print(f"Medium+ intensity events: {len(medium_intensity_events)}")

        # Show details of high-intensity events
        if high_intensity_events:
            print("\nHigh-Intensity Motion Events:")
            for event in high_intensity_events:
                print(f"  {event}")

        print("\n✓ Motion filtering successful!")
        return True

    except Exception as e:
        print(f"\n✗ Error in motion filtering: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_motion_event_merging():
    """Test motion event merging logic."""
    print("\n" + "="*60)
    print("Testing Motion Event Merging")
    print("="*60)

    try:
        from src.video_processing import MotionEvent, MotionIntensity

        # Create two overlapping events
        event1 = MotionEvent(
            start_frame=10,
            end_frame=50,
            start_time=1.0,
            end_time=3.0,
            avg_motion_percentage=15.0,
            max_motion_percentage=25.0,
            avg_intensity_score=60.0,
            max_intensity_score=80.0,
            frame_count=40,
            intensity_category=MotionIntensity.MEDIUM
        )

        event2 = MotionEvent(
            start_frame=45,
            end_frame=80,
            start_time=2.8,
            end_time=5.0,
            avg_motion_percentage=20.0,
            max_motion_percentage=35.0,
            avg_intensity_score=70.0,
            max_intensity_score=90.0,
            frame_count=35,
            intensity_category=MotionIntensity.HIGH
        )

        print(f"\nEvent 1: {event1}")
        print(f"Event 2: {event2}")

        # Test overlap detection
        overlaps = event1.overlaps_with(event2, tolerance_sec=0.5)
        print(f"\nEvents overlap: {overlaps}")

        if overlaps:
            # Merge events
            merged = event1.merge_with(event2)
            print(f"\nMerged event: {merged}")
            print(f"  Duration: {merged.duration:.2f}s")
            print(f"  Avg intensity: {merged.avg_intensity_score:.1f}")
            print(f"  Motion score: {merged.motion_score:.1f}")

        print("\n✓ Event merging test successful!")
        return True

    except Exception as e:
        print(f"\n✗ Error in event merging test: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main test function."""
    print("="*60)
    print("Motion Detection Module - Phase 2 Tests")
    print("="*60)

    # Check if video path provided
    if len(sys.argv) < 2:
        print("\nUsage: python tests/test_motion_detection.py <video_path>")
        print("\nNo video file provided.")
        print("Testing with synthetic data only...")

        # Run merging test without video
        results = {
            'Event Merging': test_motion_event_merging(),
        }
    else:
        video_path = Path(sys.argv[1])

        if not video_path.exists():
            print(f"\n✗ Video file not found: {video_path}")
            return

        # Run all tests
        results = {
            'Event Merging': False,
            'Motion Analysis': False,
            'Motion Filtering': False,
        }

        # Test 1: Event merging
        results['Event Merging'] = test_motion_event_merging()

        # Test 2: Motion analysis on video
        timeline = test_motion_analysis(video_path)
        results['Motion Analysis'] = timeline is not None

        if timeline:
            # Test 3: Motion filtering
            results['Motion Filtering'] = test_motion_filtering(timeline)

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
