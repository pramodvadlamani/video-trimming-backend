"""
Tests for video processing modules.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from src.video_processing import (
    VideoLoader,
    FrameExtractor,
    TimeParser,
    extract_video_metadata
)


def load_config():
    """Load configuration."""
    config_path = Path(__file__).parent.parent / 'configs' / 'config.yaml'
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def test_video_loader(video_path: Path):
    """Test VideoLoader functionality."""
    print("\n" + "="*60)
    print("Testing VideoLoader")
    print("="*60)

    config = load_config()
    loader = VideoLoader(config)

    try:
        metadata = loader.load(video_path)
        print("\n✓ Video loaded successfully!")
        print(f"\n{metadata}")
        return metadata
    except Exception as e:
        print(f"\n✗ Error loading video: {e}")
        return None


def test_frame_extraction(video_path: Path, metadata):
    """Test FrameExtractor functionality."""
    print("\n" + "="*60)
    print("Testing FrameExtractor")
    print("="*60)

    config = load_config()
    extractor = FrameExtractor(config)

    try:
        # Calculate expected frame count
        expected_frames = extractor.get_frame_count(metadata)
        print(f"\nExpected frames to extract: {expected_frames}")

        # Extract first 10 frames as a test
        print("\nExtracting first 10 frames...")
        frame_count = 0

        for frame_num, timestamp, frame in extractor.extract_frames(video_path, metadata):
            frame_count += 1
            print(f"  Frame {frame_num}: timestamp={timestamp:.2f}s, shape={frame.shape}")

            if frame_count >= 10:
                break

        print(f"\n✓ Successfully extracted {frame_count} frames!")
        return True

    except Exception as e:
        print(f"\n✗ Error extracting frames: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_time_parser(video_path: Path, metadata):
    """Test TimeParser functionality."""
    print("\n" + "="*60)
    print("Testing TimeParser")
    print("="*60)

    config = load_config()
    parser = TimeParser(config)

    try:
        # Parse timestamp from video
        timestamp = parser.parse_timestamp_from_video(
            video_path,
            metadata.creation_time
        )

        if timestamp:
            print(f"\nVideo timestamp: {timestamp}")

            # Categorize time
            category, bonus = parser.categorize_time(timestamp)
            category_name = parser.get_time_category_name(category)

            print(f"Time category: {category_name}")
            print(f"Bonus score: +{bonus} points")
            print("\n✓ Time parsing successful!")
        else:
            print("\n⚠ Could not extract timestamp from video")
            print("(This is okay - will use current time as fallback)")

        return True

    except Exception as e:
        print(f"\n✗ Error parsing time: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main test function."""
    print("="*60)
    print("Video Processing Module - Phase 1 Tests")
    print("="*60)

    # Check if video path provided
    if len(sys.argv) < 2:
        print("\nUsage: python tests/test_video_processing.py <video_path>")
        print("\nNo video file provided. Tests require a sample video.")
        print("Example: python tests/test_video_processing.py sample.mp4")
        return

    video_path = Path(sys.argv[1])

    if not video_path.exists():
        print(f"\n✗ Video file not found: {video_path}")
        return

    # Run tests
    results = {
        'VideoLoader': False,
        'FrameExtractor': False,
        'TimeParser': False,
    }

    # Test 1: VideoLoader
    metadata = test_video_loader(video_path)
    results['VideoLoader'] = metadata is not None

    if metadata:
        # Test 2: FrameExtractor
        results['FrameExtractor'] = test_frame_extraction(video_path, metadata)

        # Test 3: TimeParser
        results['TimeParser'] = test_time_parser(video_path, metadata)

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
