"""
Clip Extractor
Extracts video clips using FFmpeg based on detected events.
"""

from pathlib import Path
from typing import List, Optional
import subprocess
import cv2
from loguru import logger

from ..event_detection.detection_event import DetectionEvent
from ..video_processing.video_metadata import VideoMetadata


class ClipExtractor:
    """
    Extracts video clips from source video using FFmpeg.

    Creates 15-second clips centered around detected events
    with configurable context windows.
    """

    def __init__(self, config: dict):
        """
        Initialize ClipExtractor.

        Args:
            config: Configuration dictionary with snippet_extraction settings
        """
        self.config = config
        self.clip_duration = config['snippet_extraction']['duration_sec']
        self.context_before = config['snippet_extraction']['context_before_sec']
        self.context_after = config['snippet_extraction']['context_after_sec']
        self.output_format = config['snippet_extraction']['output_format']
        self.encoding = config['snippet_extraction']['encoding']
        self.include_score_in_filename = config['snippet_extraction']['include_score_in_filename']

        logger.info(
            f"Clip extractor initialized: duration={self.clip_duration}s, "
            f"context=({self.context_before}s before, {self.context_after}s after)"
        )

    def extract_clips(
        self,
        video_path: Path,
        metadata: VideoMetadata,
        events: List[DetectionEvent],
        output_dir: Path
    ) -> List[Path]:
        """
        Extract clips for all events.

        Args:
            video_path: Path to source video
            metadata: Video metadata
            events: List of detection events
            output_dir: Output directory for clips

        Returns:
            List of paths to extracted clip files
        """
        logger.info(f"Extracting {len(events)} clips from {video_path.name}...")

        # Create clips directory
        clips_dir = output_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)

        extracted_clips = []
        clip_counter = 1

        for event_idx, event in enumerate(events, 1):
            event_duration = event.end_time - event.start_time

            if event_duration >= 15:
                # Long event: extract two 10-second clips (start and end)
                logger.info(f"Extracting clips for event {event_idx}/{len(events)}: {event.event_type.value} (long event: {event_duration:.1f}s)")

                # Clip 1: First 10 seconds from event start
                start_clip_start = max(0, event.start_time)
                start_clip_end = min(metadata.duration_seconds, event.start_time + 10)

                filename_start = self._generate_filename(clip_counter, event, suffix="start")
                output_path_start = clips_dir / filename_start

                success_start = self._extract_clip_ffmpeg(
                    video_path,
                    output_path_start,
                    start_clip_start,
                    start_clip_end - start_clip_start
                )

                if success_start:
                    extracted_clips.append(output_path_start)
                    logger.debug(f"Start clip extracted: {filename_start}")
                    clip_counter += 1

                # Clip 2: Last 10 seconds from event end
                end_clip_start = max(0, event.end_time - 10)
                end_clip_end = min(metadata.duration_seconds, event.end_time)

                filename_end = self._generate_filename(clip_counter, event, suffix="end")
                output_path_end = clips_dir / filename_end

                success_end = self._extract_clip_ffmpeg(
                    video_path,
                    output_path_end,
                    end_clip_start,
                    end_clip_end - end_clip_start
                )

                if success_end:
                    extracted_clips.append(output_path_end)
                    logger.debug(f"End clip extracted: {filename_end}")
                    clip_counter += 1

            else:
                # Short event: extract single clip with context
                logger.info(f"Extracting clip {clip_counter} for event {event_idx}/{len(events)}: {event.event_type.value}")

                # Calculate clip timing
                start_time, end_time = self._calculate_clip_timing(
                    event,
                    metadata.duration_seconds
                )

                # Generate filename
                filename = self._generate_filename(clip_counter, event)
                output_path = clips_dir / filename

                # Extract clip using FFmpeg
                success = self._extract_clip_ffmpeg(
                    video_path,
                    output_path,
                    start_time,
                    end_time - start_time
                )

                if success:
                    extracted_clips.append(output_path)
                    logger.debug(f"Clip extracted: {filename}")
                    clip_counter += 1
                else:
                    logger.warning(f"Failed to extract clip for event {event_idx}")

        logger.info(f"Clip extraction complete: {len(extracted_clips)} clips extracted from {len(events)} events")

        return extracted_clips

    def _calculate_clip_timing(
        self,
        event: DetectionEvent,
        video_duration: float
    ) -> tuple[float, float]:
        """
        Calculate start and end times for clip extraction.

        Extracts clips with maximum duration of clip_duration (15s default).
        For short events: adds context before/after to reach clip_duration.
        For long events: extracts clip_duration from the event start.

        Args:
            event: Detection event
            video_duration: Total video duration in seconds

        Returns:
            Tuple of (start_time, end_time) in seconds
        """
        event_duration = event.end_time - event.start_time

        if event_duration >= self.clip_duration:
            # Event is longer than clip duration - extract from event start
            desired_start = event.start_time - self.context_before
            desired_end = desired_start + self.clip_duration
        else:
            # Event is shorter - add context to reach clip_duration
            desired_start = event.start_time - self.context_before
            desired_end = event.end_time + self.context_after

            # Ensure we reach clip_duration
            current_duration = desired_end - desired_start
            if current_duration < self.clip_duration:
                extension_needed = self.clip_duration - current_duration
                desired_start -= extension_needed / 2
                desired_end += extension_needed / 2

        # Clamp to video boundaries
        start_time = max(0, desired_start)
        end_time = min(video_duration, desired_end)

        # Ensure we don't exceed clip_duration
        actual_duration = end_time - start_time
        if actual_duration > self.clip_duration:
            # Trim to clip_duration
            end_time = start_time + self.clip_duration

        # If at start boundary, try to extend end to reach clip_duration
        if start_time == 0 and end_time < video_duration:
            end_time = min(video_duration, start_time + self.clip_duration)

        # If at end boundary, try to extend start to reach clip_duration
        if end_time == video_duration and start_time > 0:
            start_time = max(0, end_time - self.clip_duration)

        logger.debug(
            f"Clip timing: event={event.start_time:.1f}s-{event.end_time:.1f}s (event_dur={event_duration:.1f}s), "
            f"clip={start_time:.1f}s-{end_time:.1f}s (clip_dur={(end_time-start_time):.1f}s)"
        )

        return start_time, end_time

    def _generate_filename(self, clip_id: int, event: DetectionEvent, suffix: str = None) -> str:
        """
        Generate filename for clip.

        Format: {id}_{timestamp}_{event_type}_{priority}_{suffix}.mp4
        Example: 001_20231215_143022_theft_critical_start.mp4

        Args:
            clip_id: Sequential clip ID
            event: Detection event
            suffix: Optional suffix (e.g., "start", "end") for long events

        Returns:
            Filename string
        """
        # Format clip ID with leading zeros
        id_str = f"{clip_id:03d}"

        # Format timestamp if available
        if event.timestamp:
            timestamp_str = event.timestamp.strftime("%Y%m%d_%H%M%S")
        else:
            # Use event time in video
            timestamp_str = f"t{int(event.start_time):06d}"

        # Clean event type name
        event_type_str = event.event_type.value.replace('_', '-')

        # Priority
        priority_str = event.priority_category

        # Build filename
        parts = [id_str, timestamp_str, event_type_str, priority_str]

        # Add score if configured
        if self.include_score_in_filename:
            score_str = f"s{int(event.final_score)}"
            parts.append(score_str)

        # Add suffix if provided (for long events)
        if suffix:
            parts.append(suffix)

        filename = "_".join(parts) + f".{self.output_format}"

        return filename

    def _extract_clip_ffmpeg(
        self,
        input_path: Path,
        output_path: Path,
        start_time: float,
        duration: float
    ) -> bool:
        """
        Extract clip using FFmpeg.

        Args:
            input_path: Source video path
            output_path: Output clip path
            start_time: Start time in seconds
            duration: Clip duration in seconds

        Returns:
            True if successful, False otherwise
        """
        try:
            # Build FFmpeg command
            # Using -ss AFTER -i for accurate seeking (important for ASF and other formats)
            cmd = [
                'ffmpeg',
                '-i', str(input_path),   # Input file
                '-ss', str(start_time),  # Seek to start (accurate seeking)
                '-t', str(duration),     # Duration
                '-c:v', self.encoding['codec'],  # Video codec
                '-crf', str(self.encoding['quality']),  # Quality (lower = better)
                '-preset', self.encoding['preset'],  # Encoding speed
                '-c:a', 'copy',  # Copy audio without re-encoding
                '-y',  # Overwrite output file
                str(output_path)
            ]

            # Run FFmpeg
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300  # 5 minute timeout
            )

            if result.returncode != 0:
                logger.error(f"FFmpeg error: {result.stderr}")
                return False

            # Verify output file exists and has content
            if output_path.exists() and output_path.stat().st_size > 0:
                return True
            else:
                logger.error(f"Output file not created or empty: {output_path}")
                return False

        except subprocess.TimeoutExpired:
            logger.error(f"FFmpeg timeout extracting clip at {start_time}s")
            return False
        except Exception as e:
            logger.error(f"Error extracting clip: {e}")
            return False

    def generate_thumbnail(
        self,
        clip_path: Path,
        output_path: Path,
        timestamp: Optional[float] = None
    ) -> bool:
        """
        Generate thumbnail from clip.

        Args:
            clip_path: Path to video clip
            output_path: Path for thumbnail image
            timestamp: Time in clip to extract frame (default: middle)

        Returns:
            True if successful, False otherwise
        """
        try:
            cap = cv2.VideoCapture(str(clip_path))

            if not cap.isOpened():
                logger.error(f"Cannot open clip for thumbnail: {clip_path}")
                return False

            # Get clip properties
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)

            # Determine which frame to extract
            if timestamp is not None:
                frame_num = int(timestamp * fps)
            else:
                # Use middle frame
                frame_num = total_frames // 2

            # Seek to frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()

            if not ret:
                logger.error(f"Failed to read frame for thumbnail")
                cap.release()
                return False

            # Resize to configured thumbnail size
            thumbnail_size = self.config['output']['thumbnail_size']
            thumbnail = cv2.resize(frame, tuple(thumbnail_size))

            # Save thumbnail
            cv2.imwrite(str(output_path), thumbnail)

            cap.release()

            logger.debug(f"Thumbnail generated: {output_path.name}")
            return True

        except Exception as e:
            logger.error(f"Error generating thumbnail: {e}")
            return False

    def generate_thumbnails_for_clips(
        self,
        clips: List[Path],
        output_dir: Path
    ) -> List[Path]:
        """
        Generate thumbnails for all clips.

        Args:
            clips: List of clip paths
            output_dir: Output directory

        Returns:
            List of thumbnail paths
        """
        logger.info(f"Generating thumbnails for {len(clips)} clips...")

        thumbnails_dir = output_dir / "thumbnails"
        thumbnails_dir.mkdir(parents=True, exist_ok=True)

        thumbnail_paths = []

        for clip_path in clips:
            # Generate thumbnail filename
            thumbnail_name = clip_path.stem + "_thumbnail.jpg"
            thumbnail_path = thumbnails_dir / thumbnail_name

            # Generate thumbnail
            if self.generate_thumbnail(clip_path, thumbnail_path):
                thumbnail_paths.append(thumbnail_path)

        logger.info(f"Thumbnail generation complete: {len(thumbnail_paths)}/{len(clips)}")

        return thumbnail_paths
