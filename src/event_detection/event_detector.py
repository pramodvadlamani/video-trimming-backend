"""
Event Detector
Integrates motion detection, object detection, and event classification.
"""

from pathlib import Path
from typing import List, Optional
from datetime import datetime
import numpy as np
from loguru import logger

from ..video_processing import (
    VideoMetadata,
    FrameExtractor,
    MotionAnalyzer,
    MotionTimeline,
    TimeParser
)
from ..ml_models.object_detector import ObjectDetector, PeopleCounter
from .event_classifier import EventClassifier, EventType
from .detection_event import DetectionEvent, DetectionEventBuilder


class EventDetector:
    """
    Main event detection pipeline.

    Combines:
    1. Motion detection (Phase 2)
    2. Object detection (YOLOv8)
    3. Event classification

    To create comprehensive detection events.
    """

    def __init__(self, config: dict):
        """
        Initialize EventDetector.

        Args:
            config: Configuration dictionary
        """
        self.config = config

        # Initialize components
        self.frame_extractor = FrameExtractor(config)
        self.motion_analyzer = MotionAnalyzer(config)
        self.object_detector = ObjectDetector(config)
        self.event_classifier = EventClassifier(config)
        self.time_parser = TimeParser(config)

        self.people_counter = PeopleCounter(smoothing_window=5)

        logger.info("Event detector initialized with all components")

    def detect_events(
        self,
        video_path: Path,
        metadata: VideoMetadata
    ) -> List[DetectionEvent]:
        """
        Detect all events in a video.

        Args:
            video_path: Path to video file
            metadata: Video metadata

        Returns:
            List of DetectionEvent objects
        """
        logger.info("Starting comprehensive event detection...")

        # Step 1: Run motion analysis to find motion events
        logger.info("Step 1/3: Analyzing motion...")
        motion_timeline = self.motion_analyzer.analyze_video(video_path, metadata)

        if len(motion_timeline) == 0:
            logger.warning("No motion events detected in video")
            return []

        logger.info(f"Found {len(motion_timeline)} motion events")

        # Step 2: Run ML detection on motion event regions
        logger.info("Step 2/3: Running ML detection on motion events...")
        detection_events = self._analyze_motion_events(
            video_path,
            metadata,
            motion_timeline
        )

        # Step 3: Apply time-based adjustments
        logger.info("Step 3/3: Applying time-based adjustments...")
        self._apply_time_adjustments(detection_events, video_path, metadata)

        logger.info(f"Event detection complete: {len(detection_events)} events")

        return detection_events

    def _analyze_motion_events(
        self,
        video_path: Path,
        metadata: VideoMetadata,
        motion_timeline: MotionTimeline
    ) -> List[DetectionEvent]:
        """
        Analyze motion events with ML detection.

        Args:
            video_path: Path to video
            metadata: Video metadata
            motion_timeline: Timeline of motion events

        Returns:
            List of DetectionEvent objects
        """
        detection_events = []

        for motion_event in motion_timeline:
            logger.debug(f"Analyzing motion event: {motion_event}")

            # Extract frames from this motion event
            frames_data = list(self.frame_extractor.extract_frames(
                video_path,
                metadata,
                start_time=motion_event.start_time,
                end_time=motion_event.end_time
            ))

            if not frames_data:
                logger.warning(f"No frames extracted for motion event at {motion_event.start_time}s")
                continue

            # Run ML detection on frames
            people_counts = []
            frame_count = 0
            grayscale_frame_count = 0

            for frame_num, timestamp, frame in frames_data:
                frame_count += 1

                # Detect people (frame needs to be in color for YOLO)
                if len(frame.shape) == 2:  # Grayscale
                    # Skip ML detection if frame is grayscale
                    # (this happens when grayscale_motion_detection is enabled)
                    grayscale_frame_count += 1
                    people_count = 0
                    logger.debug(f"Frame {frame_num}: Grayscale detected, skipping people detection")
                else:
                    people_count = self.object_detector.count_people(frame)
                    logger.debug(f"Frame {frame_num}: Color frame, detected {people_count} people (shape: {frame.shape})")

                people_counts.append(people_count)
                self.people_counter.add_count(people_count)

            # Calculate people statistics
            if people_counts:
                avg_people = np.mean(people_counts)
                max_people = int(np.max(people_counts))
            else:
                avg_people = 0.0
                max_people = 0

            # Log summary for this event
            logger.info(
                f"Motion event at {motion_event.start_time:.1f}s: "
                f"Analyzed {frame_count} frames ({grayscale_frame_count} grayscale), "
                f"avg_people={avg_people:.1f}, max_people={max_people}"
            )

            # Classify event based on patterns
            event_type, confidence = self.event_classifier.classify_event(
                people_count=max_people,
                motion_intensity=motion_event.avg_intensity_score,
                duration=motion_event.duration,
                people_count_history=people_counts
            )

            # Get base score for this event type
            base_score = self.event_classifier.get_event_base_score(event_type)

            # Build detection event
            detection_event = self._build_detection_event(
                motion_event=motion_event,
                event_type=event_type,
                event_confidence=confidence,
                event_base_score=base_score,
                avg_people=avg_people,
                max_people=max_people
            )

            detection_events.append(detection_event)

            logger.debug(f"Created {detection_event}")

        return detection_events

    def _build_detection_event(
        self,
        motion_event,
        event_type: EventType,
        event_confidence: float,
        event_base_score: float,
        avg_people: float,
        max_people: int
    ) -> DetectionEvent:
        """Build a DetectionEvent from components."""

        # Calculate people score
        people_score = self.object_detector.get_people_count_score(max_people)

        # Calculate duration score
        duration_score = self._calculate_duration_score(motion_event.duration)

        # Calculate ML confidence score
        confidence_score = event_confidence * 100.0

        # Build event using builder pattern
        builder = DetectionEventBuilder()

        event = (builder
            .with_timing(
                start_frame=motion_event.start_frame,
                end_frame=motion_event.end_frame,
                start_time=motion_event.start_time,
                end_time=motion_event.end_time
            )
            .with_event_classification(
                event_type=event_type,
                confidence=event_confidence,
                base_score=event_base_score
            )
            .with_motion_data(
                intensity=motion_event.avg_intensity_score,
                percentage=motion_event.avg_motion_percentage,
                motion_score=motion_event.motion_score
            )
            .with_people_data(
                avg_count=avg_people,
                max_count=max_people,
                people_score=people_score
            )
            .with_duration_score(duration_score)
            .with_ml_confidence(
                confidence=event_confidence,
                score=confidence_score
            )
            .build()
        )

        # Generate notes
        event_name = self.event_classifier.get_event_category_name(event_type)
        notes = f"{event_name}"
        if max_people > 0:
            notes += f", {max_people} people"
        event.notes = notes

        return event

    def _calculate_duration_score(self, duration: float) -> float:
        """
        Calculate duration score (0-100).

        Args:
            duration: Duration in seconds

        Returns:
            Score from 0-100
        """
        if duration >= 60:
            return 100  # Extended (>60s)
        elif duration >= 30:
            return 85  # Long (30-60s)
        elif duration >= 15:
            return 70  # Medium (15-30s)
        elif duration >= 5:
            return 50  # Short (5-15s)
        else:
            return 30  # Very short (<5s)

    def _apply_time_adjustments(
        self,
        events: List[DetectionEvent],
        video_path: Path,
        metadata: VideoMetadata
    ):
        """
        Apply time-of-day adjustments to events.

        Args:
            events: List of detection events (modified in-place)
            video_path: Path to video
            metadata: Video metadata
        """
        # Parse timestamp from video
        timestamp = self.time_parser.parse_timestamp_from_video(
            video_path,
            metadata.creation_time
        )

        if timestamp is None:
            # Use current time as fallback
            timestamp = datetime.now()
            logger.warning("Could not parse video timestamp, using current time")

        # Apply time category and bonus to each event
        for event in events:
            # Calculate event's actual timestamp
            event_timestamp = timestamp  # Could add offset for event.start_time if needed

            time_category, time_bonus = self.time_parser.categorize_time(event_timestamp)
            category_name = self.time_parser.get_time_category_name(time_category)

            event.timestamp = event_timestamp
            event.time_category = category_name
            event.time_bonus = time_bonus

            logger.debug(
                f"Event at {event.start_time:.1f}s: time_category={category_name}, "
                f"bonus={time_bonus}"
            )

    def reset(self):
        """Reset detector for processing new video."""
        self.motion_analyzer.reset()
        self.people_counter.reset()
        logger.debug("Event detector reset")
