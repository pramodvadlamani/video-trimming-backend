"""
Tests for event detection modules (Phase 3).
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from src.video_processing import VideoLoader
from src.ml_models import ObjectDetector
from src.event_detection import EventDetector, EventClassifier, EventType


def load_config():
    """Load configuration."""
    config_path = Path(__file__).parent.parent / 'configs' / 'config.yaml'
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def test_object_detection(video_path: Path):
    """Test object detection on video frames."""
    print("\n" + "="*60)
    print("Testing Object Detection (YOLOv8)")
    print("="*60)

    config = load_config()

    try:
        # Load video
        loader = VideoLoader(config)
        metadata = loader.load(video_path)

        # Initialize object detector
        detector = ObjectDetector(config)

        # Extract and test on a few frames
        from src.video_processing import FrameExtractor
        extractor = FrameExtractor(config)

        frames_data = list(extractor.extract_frames(video_path, metadata))

        if not frames_data:
            print("\n⚠ No frames to test")
            return False

        # Test on first 5 frames
        print(f"\nTesting on first 5 frames...")
        for i, (frame_num, timestamp, frame) in enumerate(frames_data[:5]):
            # Need color frame for YOLO
            if len(frame.shape) == 2:
                print(f"\n  Frame {i+1}: Skipped (grayscale)")
                continue

            people_count = detector.count_people(frame)
            print(f"  Frame {i+1} (t={timestamp:.2f}s): {people_count} people detected")

        print("\n✓ Object detection test successful!")
        return True

    except Exception as e:
        print(f"\n✗ Error in object detection: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_event_classification():
    """Test event classification logic."""
    print("\n" + "="*60)
    print("Testing Event Classification")
    print("="*60)

    config = load_config()

    try:
        classifier = EventClassifier(config)

        # Test various scenarios
        test_cases = [
            {
                'name': 'Single person browsing',
                'people': 1,
                'motion': 60,
                'duration': 10
            },
            {
                'name': 'Crowd formation',
                'people': 8,
                'motion': 70,
                'duration': 15
            },
            {
                'name': 'Empty store',
                'people': 0,
                'motion': 20,
                'duration': 30
            },
            {
                'name': 'Queue forming',
                'people': 4,
                'motion': 30,
                'duration': 20
            },
            {
                'name': 'Loitering',
                'people': 1,
                'motion': 20,
                'duration': 65
            }
        ]

        print("\nClassification Test Cases:")
        for case in test_cases:
            event_type, confidence = classifier.classify_event(
                people_count=case['people'],
                motion_intensity=case['motion'],
                duration=case['duration']
            )

            event_name = classifier.get_event_category_name(event_type)
            base_score = classifier.get_event_base_score(event_type)

            print(f"\n  {case['name']}:")
            print(f"    People: {case['people']}, Motion: {case['motion']}, Duration: {case['duration']}s")
            print(f"    → Classified as: {event_name}")
            print(f"    → Confidence: {confidence:.2f}")
            print(f"    → Base Score: {base_score}")

        print("\n✓ Event classification test successful!")
        return True

    except Exception as e:
        print(f"\n✗ Error in event classification: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_full_event_detection(video_path: Path):
    """Test full event detection pipeline."""
    print("\n" + "="*60)
    print("Testing Full Event Detection Pipeline")
    print("="*60)

    config = load_config()

    try:
        # Load video
        loader = VideoLoader(config)
        metadata = loader.load(video_path)

        print(f"\n✓ Video loaded: {metadata.duration_minutes:.2f} minutes")

        # Initialize event detector
        detector = EventDetector(config)

        # Detect events
        print("\nRunning full event detection...")
        events = detector.detect_events(video_path, metadata)

        print(f"\n✓ Event detection complete!")
        print(f"\nTotal events detected: {len(events)}")

        if events:
            print("\nDetected Events:")
            for i, event in enumerate(events, 1):
                print(f"\n  Event {i}:")
                print(f"    Time: {event.start_time:.2f}s - {event.end_time:.2f}s")
                print(f"    Duration: {event.duration:.2f}s")
                print(f"    Type: {event.notes}")
                print(f"    People: avg={event.avg_people_count:.1f}, max={event.max_people_count}")
                print(f"    Motion Intensity: {event.motion_intensity:.1f}")
                print(f"    Time Category: {event.time_category}")
                print(f"    Event Type Score: {event.event_type_score:.1f}")
                print(f"    Motion Score: {event.motion_score:.1f}")
                print(f"    People Score: {event.people_score:.1f}")
                print(f"    Duration Score: {event.duration_score:.1f}")
                print(f"    ML Confidence: {event.confidence_score:.1f}")
                print(f"    Time Bonus: +{event.time_bonus}")

        return True

    except Exception as e:
        print(f"\n✗ Error in full event detection: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main test function."""
    print("="*60)
    print("Event Detection Module - Phase 3 Tests")
    print("="*60)

    # Check if video path provided
    if len(sys.argv) < 2:
        print("\nUsage: python tests/test_event_detection.py <video_path>")
        print("\nNo video file provided.")
        print("Testing classification logic only...")

        # Run classification test without video
        results = {
            'Event Classification': test_event_classification(),
        }
    else:
        video_path = Path(sys.argv[1])

        if not video_path.exists():
            print(f"\n✗ Video file not found: {video_path}")
            return

        # Run all tests
        results = {
            'Event Classification': False,
            'Object Detection': False,
            'Full Event Detection': False,
        }

        # Test 1: Event classification
        results['Event Classification'] = test_event_classification()

        # Test 2: Object detection
        results['Object Detection'] = test_object_detection(video_path)

        # Test 3: Full event detection pipeline
        results['Full Event Detection'] = test_full_event_detection(video_path)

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
