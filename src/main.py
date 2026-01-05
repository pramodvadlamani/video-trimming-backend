#!/usr/bin/env python3
"""
Video Trimming Backend - Main Entry Point
Command-line interface for processing CCTV footage and extracting important events.

Usage:
    python src/main.py --input <video_path> --output <output_folder>
"""

import argparse
import sys
from pathlib import Path
from typing import Optional
import yaml
from loguru import logger


def setup_logging(verbose: bool = False, log_file: Optional[Path] = None):
    """Configure logging."""
    logger.remove()  # Remove default handler

    # Console handler
    log_level = "DEBUG" if verbose else "INFO"
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level=log_level,
        colorize=True,
    )

    # File handler
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            log_file,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
            level="DEBUG",
            rotation="10 MB",
        )


def load_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Configuration loaded from {config_path}")
        return config
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        sys.exit(1)


def validate_input(input_path: Path, config: dict) -> bool:
    """Validate input video file."""
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        return False

    if not input_path.is_file():
        logger.error(f"Input path is not a file: {input_path}")
        return False

    # Check file extension
    supported_formats = config['input']['supported_formats']
    if input_path.suffix.lower().strip('.') not in supported_formats:
        logger.error(f"Unsupported format: {input_path.suffix}")
        logger.error(f"Supported formats: {', '.join(supported_formats)}")
        return False

    # Check file size
    size_gb = input_path.stat().st_size / (1024**3)
    max_size_gb = config['input']['max_file_size_gb']

    if size_gb > max_size_gb:
        logger.error(f"File too large: {size_gb:.2f} GB (max: {max_size_gb} GB)")
        return False

    logger.info(f"Input file validated: {input_path} ({size_gb:.2f} GB)")
    return True


def process_video(
    input_path: Path,
    output_path: Path,
    config: dict,
    min_score: Optional[float] = None,
    max_clips: Optional[int] = None
):
    """
    Main video processing pipeline.

    Orchestrates all components:
    1. Video loading and preprocessing
    2. Motion detection
    3. ML-based event detection
    4. Scoring engine
    5. Event aggregation
    6. Snippet extraction
    7. CSV generation
    """
    logger.info("="*60)
    logger.info("Starting video processing pipeline")
    logger.info("="*60)
    logger.info(f"Input: {input_path}")
    logger.info(f"Output: {output_path}")

    # Import all components
    from .video_processing import VideoLoader
    from .event_detection import EventDetector, EventAggregator
    from .scoring import ScoringEngine
    from .snippet_extraction import ClipExtractor
    from .output_management import CSVGenerator

    try:
        # Phase 1: Load video
        logger.info("\n[1/7] Loading video...")
        loader = VideoLoader(config)
        metadata = loader.load(input_path)

        # Phase 2-3: Detect events (motion + ML)
        logger.info("\n[2/7] Detecting events...")
        detector = EventDetector(config)
        events = detector.detect_events(input_path, metadata)

        if not events:
            logger.warning("No events detected in video")
            return False

        logger.info(f"Detected {len(events)} events")

        # Phase 4-5: Score and aggregate events
        logger.info("\n[3/7] Scoring and aggregating events...")
        scoring_engine = ScoringEngine(config)
        aggregator = EventAggregator(config, scoring_engine)

        # Apply CLI overrides
        if min_score is not None:
            aggregator.min_event_score = min_score
        if max_clips is not None:
            aggregator.max_clips = max_clips

        final_events = aggregator.aggregate_events(events)

        if not final_events:
            logger.warning("No events remaining after aggregation")
            return False

        logger.info(f"Final event count: {len(final_events)}")

        # Get aggregation summary
        summary = aggregator.get_aggregation_summary(final_events)
        logger.info(f"Priority breakdown: {summary['priority_breakdown']}")
        logger.info(f"Average score: {summary['score_stats']['avg_score']:.2f}")

        # Prepare events for extraction
        logger.info("\n[4/7] Preparing events for extraction...")
        prepared_events = aggregator.prepare_for_extraction(final_events)

        # Phase 6: Extract clips
        logger.info("\n[5/7] Extracting video clips...")
        extractor = ClipExtractor(config)
        clips = extractor.extract_clips(input_path, metadata, prepared_events, output_path)

        if not clips:
            logger.error("Failed to extract clips")
            return False

        logger.info(f"Extracted {len(clips)} clips")

        # Generate thumbnails if configured
        if config['output']['generate_thumbnails']:
            logger.info("\n[6/7] Generating thumbnails...")
            thumbnails = extractor.generate_thumbnails_for_clips(clips, output_path)
            logger.info(f"Generated {len(thumbnails)} thumbnails")

        # Phase 7: Generate CSV and summary
        logger.info("\n[7/7] Generating CSV and summary files...")
        csv_generator = CSVGenerator(config)
        outputs = csv_generator.generate_all_outputs(
            prepared_events,
            clips,
            input_path,
            metadata.duration_minutes,
            output_path
        )

        logger.info(f"Generated outputs:")
        logger.info(f"  - Clips manifest: {outputs['clips_manifest'].name}")
        logger.info(f"  - Summary CSV: {outputs['summary_csv'].name}")
        logger.info(f"  - Summary text: {outputs['summary_text'].name}")

        return True

    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        logger.exception("Full traceback:")
        return False


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Video Trimming Backend - Process CCTV footage and extract important events",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python src/main.py --input video.mp4 --output ./output

  # Custom configuration
  python src/main.py --input video.mp4 --output ./output --config custom.yaml

  # Filter by minimum score
  python src/main.py --input video.mp4 --output ./output --min-score 60

  # Limit number of clips
  python src/main.py --input video.mp4 --output ./output --max-clips 50

  # Verbose logging
  python src/main.py --input video.mp4 --output ./output --verbose
        """
    )

    # Required arguments
    parser.add_argument(
        '--input', '-i',
        type=Path,
        required=True,
        help='Path to input video file'
    )

    parser.add_argument(
        '--output', '-o',
        type=Path,
        required=True,
        help='Path to output directory'
    )

    # Optional arguments
    parser.add_argument(
        '--config', '-c',
        type=Path,
        default=Path(__file__).parent.parent / 'configs' / 'config.yaml',
        help='Path to configuration file (default: configs/config.yaml)'
    )

    parser.add_argument(
        '--min-score',
        type=float,
        default=None,
        help='Minimum score threshold for clips (0-100)'
    )

    parser.add_argument(
        '--max-clips',
        type=int,
        default=None,
        help='Maximum number of clips to generate'
    )

    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging (DEBUG level)'
    )

    parser.add_argument(
        '--log-file',
        type=Path,
        default=None,
        help='Path to log file (default: logs/processing_<timestamp>.log)'
    )

    args = parser.parse_args()

    # Setup logging
    if args.log_file is None:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.log_file = Path(__file__).parent.parent / 'logs' / f'processing_{timestamp}.log'

    setup_logging(verbose=args.verbose, log_file=args.log_file)

    # Print header
    logger.info("="*60)
    logger.info("Video Trimming Backend")
    logger.info("="*60)

    # Load configuration
    config = load_config(args.config)

    # Validate input
    if not validate_input(args.input, config):
        sys.exit(1)

    # Create output directory
    args.output.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory created: {args.output}")

    # Apply CLI overrides to config
    if args.min_score is not None:
        config['event_detection']['min_event_score'] = args.min_score
        logger.info(f"Min score override: {args.min_score}")

    if args.max_clips is not None:
        config['event_detection']['max_clips'] = args.max_clips
        logger.info(f"Max clips override: {args.max_clips}")

    # Process video
    try:
        success = process_video(
            input_path=args.input,
            output_path=args.output,
            config=config,
            min_score=args.min_score,
            max_clips=args.max_clips
        )

        if success:
            logger.info("="*60)
            logger.success("✓ Processing completed successfully!")
            logger.info("="*60)
            logger.info(f"Output location: {args.output}")
            logger.info(f"Log file: {args.log_file}")
            sys.exit(0)
        else:
            logger.error("="*60)
            logger.error("✗ Processing failed")
            logger.error("="*60)
            sys.exit(1)

    except KeyboardInterrupt:
        logger.warning("\nProcessing interrupted by user")
        sys.exit(130)

    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
