"""
Tests for clip extraction (Phase 6).
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from src.video_processing import VideoLoader
from src.event_detection import DetectionEvent, DetectionEventBuilder, EventType
from src.snippet_extraction import ClipExtractor


def load_config():
    """Load configuration."""
    config_path = Path(__file__).parent.parent / 'configs' / 'config.yaml'
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_test_event() -> DetectionEvent:
    """Create a test event for clip extraction."""
    builder = DetectionEventBuilder()

    event = (builder
        .with_timing(
            start_frame=30,
            end_frame=150,
            start_time=1.0,
            end_time=5.0
        )
        .with_event_classification(
            event_type=EventType.BROWSING,
            confidence=0.7,
            base_score=70.0
        )
        .with_motion_data(
            intensity=75.0,
            percentage=15.0,
            motion_score=75.0
        )
        .with_people_data(
            avg_count=2.0,
            max_count=2,
            people_score=60.0
        )
        .with_duration_score(70.0)
        .with_ml_confidence(
            confidence=0.7,
            score=70.0
        )
        .with_time_factor(
            category="Peak Hours",
            bonus=10
        )
        .with_notes("Test browsing event")
        .build()
    )

    event.final_score = 72.5
    event.priority_category = 'high'

    return event


def test_clip_extraction(video_path: Path):
    """Test extracting a clip from video."""
    print("\n" + "="*60)
    print("Testing Clip Extraction")
    print("="*60)

    config = load_config()

    try:
        # Load video
        loader = VideoLoader(config)
        metadata = loader.load(video_path)

        print(f"\n✓ Video loaded: {metadata.duration_seconds:.2f} seconds")

        # Create clip extractor
        extractor = ClipExtractor(config)

        # Create test event
        event = create_test_event()
        print(f"\nTest event: {event.start_time}s-{event.end_time}s")

        # Create temporary output directory
        output_dir = Path(__file__).parent.parent / "test_data" / "test_output"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Extract clip
        print("\nExtracting clip...")
        clips = extractor.extract_clips(video_path, metadata, [event], output_dir)

        if clips:
            clip_path = clips[0]
            print(f"\n✓ Clip extracted: {clip_path.name}")
            print(f"  File size: {clip_path.stat().st_size / 1024:.1f} KB")
            print(f"  Location: {clip_path}")

            # Generate thumbnail
            print("\nGenerating thumbnail...")
            thumbnails = extractor.generate_thumbnails_for_clips(clips, output_dir)

            if thumbnails:
                thumbnail_path = thumbnails[0]
                print(f"\n✓ Thumbnail generated: {thumbnail_path.name}")
                print(f"  File size: {thumbnail_path.stat().st_size / 1024:.1f} KB")
                print(f"  Location: {thumbnail_path}")

            print("\n✓ Clip extraction test successful!")
            return True
        else:
            print("\n✗ No clips extracted")
            return False

    except Exception as e:
        print(f"\n✗ Error in clip extraction: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_clip_timing():
    """Test clip timing calculation."""
    print("\n" + "="*60)
    print("Testing Clip Timing Calculation")
    print("="*60)

    config = load_config()
    extractor = ClipExtractor(config)

    try:
        # Test case 1: Normal event in middle of video
        event1 = DetectionEvent(
            start_frame=300,
            end_frame=450,
            start_time=10.0,
            end_time=15.0,
            duration_seconds=5.0
        )

        start, end = extractor._calculate_clip_timing(event1, video_duration=100.0)
        print(f"\nTest 1 (middle of video):")
        print(f"  Event: 10s-15s")
        print(f"  Clip: {start:.1f}s-{end:.1f}s (duration: {end-start:.1f}s)")

        # Test case 2: Event near start of video
        event2 = DetectionEvent(
            start_frame=30,
            end_frame=60,
            start_time=1.0,
            end_time=2.0,
            duration_seconds=1.0
        )

        start, end = extractor._calculate_clip_timing(event2, video_duration=100.0)
        print(f"\nTest 2 (near start):")
        print(f"  Event: 1s-2s")
        print(f"  Clip: {start:.1f}s-{end:.1f}s (duration: {end-start:.1f}s)")

        # Test case 3: Event near end of video
        event3 = DetectionEvent(
            start_frame=2850,
            end_frame=2970,
            start_time=95.0,
            end_time=99.0,
            duration_seconds=4.0
        )

        start, end = extractor._calculate_clip_timing(event3, video_duration=100.0)
        print(f"\nTest 3 (near end):")
        print(f"  Event: 95s-99s")
        print(f"  Clip: {start:.1f}s-{end:.1f}s (duration: {end-start:.1f}s)")

        print("\n✓ Clip timing test successful!")
        return True

    except Exception as e:
        print(f"\n✗ Error in clip timing: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_filename_generation():
    """Test clip filename generation."""
    print("\n" + "="*60)
    print("Testing Filename Generation")
    print("="*60)

    config = load_config()
    extractor = ClipExtractor(config)

    try:
        from datetime import datetime

        # Create test event with timestamp
        event = create_test_event()
        event.timestamp = datetime(2023, 12, 15, 14, 30, 22)

        # Generate filename
        filename = extractor._generate_filename(1, event)

        print(f"\nGenerated filename: {filename}")
        print(f"  Format: {{id}}_{{timestamp}}_{{event}}_{{priority}}.mp4")

        # Verify format
        assert filename.startswith("001_"), "Should start with clip ID"
        assert ".mp4" in filename, "Should have .mp4 extension"

        print("\n✓ Filename generation test successful!")
        return True

    except Exception as e:
        print(f"\n✗ Error in filename generation: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main test function."""
    print("="*60)
    print("Clip Extraction - Phase 6 Tests")
    print("="*60)

    # Check if video path provided
    if len(sys.argv) < 2:
        print("\nUsage: python tests/test_clip_extraction.py <video_path>")
        print("\nRunning basic tests only (no video)...")

        results = {
            'Clip Timing': test_clip_timing(),
            'Filename Generation': test_filename_generation(),
        }
    else:
        video_path = Path(sys.argv[1])

        if not video_path.exists():
            print(f"\n✗ Video file not found: {video_path}")
            return

        # Run all tests
        results = {
            'Clip Timing': test_clip_timing(),
            'Filename Generation': test_filename_generation(),
            'Clip Extraction': test_clip_extraction(video_path),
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
