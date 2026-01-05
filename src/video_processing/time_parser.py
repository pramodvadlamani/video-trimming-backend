"""
Time Parser
Extracts and categorizes timestamps for time-of-day scoring.
"""

from datetime import datetime, time
from enum import Enum
from typing import Optional, Tuple
from pathlib import Path


class TimeCategory(Enum):
    """Time of day categories for scoring."""

    AFTER_HOURS = "after_hours"  # Store closed
    OVERNIGHT = "overnight"  # Late night
    OPENING_CLOSING = "opening_closing"  # Opening/closing hours
    PEAK_HOURS = "peak_hours"  # Lunch, evening rush
    REGULAR_HOURS = "regular_hours"  # Normal business hours


class TimeParser:
    """
    Parses and categorizes timestamps for time-based scoring.

    Extracts timestamps from video metadata or filenames and categorizes
    them into time periods for importance scoring adjustments.
    """

    def __init__(self, config: dict):
        """
        Initialize TimeParser.

        Args:
            config: Configuration dictionary
        """
        self.config = config

        # Define time ranges (can be made configurable)
        # Store hours: 8 AM - 10 PM (example for retail)
        self.store_open_time = time(8, 0)  # 8:00 AM
        self.store_close_time = time(22, 0)  # 10:00 PM

        # Opening window: 7:30 AM - 8:30 AM
        self.opening_start = time(7, 30)
        self.opening_end = time(8, 30)

        # Closing window: 9:30 PM - 10:30 PM
        self.closing_start = time(21, 30)
        self.closing_end = time(22, 30)

        # Peak hours
        self.lunch_rush_start = time(11, 30)
        self.lunch_rush_end = time(13, 30)
        self.evening_rush_start = time(17, 0)
        self.evening_rush_end = time(19, 0)

        # Overnight hours: 10 PM - 6 AM
        self.overnight_start = time(22, 0)
        self.overnight_end = time(6, 0)

    def parse_timestamp_from_video(
        self,
        video_path: Path,
        creation_time: Optional[datetime] = None,
    ) -> Optional[datetime]:
        """
        Parse timestamp from video file.

        Attempts to extract timestamp from:
        1. Video file metadata (creation_time parameter)
        2. Filename pattern (e.g., "store_20231215_143022.mp4")
        3. File system metadata

        Args:
            video_path: Path to video file
            creation_time: Optional pre-extracted creation time

        Returns:
            datetime object or None if no timestamp found
        """
        # First try provided creation time
        if creation_time is not None:
            return creation_time

        # Try to parse from filename
        filename_timestamp = self._parse_filename_timestamp(video_path.name)
        if filename_timestamp is not None:
            return filename_timestamp

        # Fall back to file system metadata
        try:
            # Try birth time (creation time)
            timestamp = video_path.stat().st_birthtime
            return datetime.fromtimestamp(timestamp)
        except AttributeError:
            # Fall back to modification time
            try:
                timestamp = video_path.stat().st_mtime
                return datetime.fromtimestamp(timestamp)
            except:
                return None

    def _parse_filename_timestamp(self, filename: str) -> Optional[datetime]:
        """
        Parse timestamp from filename.

        Supports patterns like:
        - store_20231215_143022.mp4 -> 2023-12-15 14:30:22
        - CCTV_2023-12-15_14-30-22.mp4 -> 2023-12-15 14:30:22
        - 20231215143022.mp4 -> 2023-12-15 14:30:22

        Args:
            filename: Video filename

        Returns:
            datetime object or None if parsing fails
        """
        import re

        # Pattern: YYYYMMDD_HHMMSS
        pattern1 = r'(\d{8})_(\d{6})'
        match = re.search(pattern1, filename)
        if match:
            date_str, time_str = match.groups()
            try:
                return datetime.strptime(f"{date_str}{time_str}", "%Y%m%d%H%M%S")
            except:
                pass

        # Pattern: YYYY-MM-DD_HH-MM-SS
        pattern2 = r'(\d{4})-(\d{2})-(\d{2})[_-](\d{2})-(\d{2})-(\d{2})'
        match = re.search(pattern2, filename)
        if match:
            y, m, d, h, mn, s = match.groups()
            try:
                return datetime(int(y), int(m), int(d), int(h), int(mn), int(s))
            except:
                pass

        # Pattern: YYYYMMDDHHMMSS
        pattern3 = r'(\d{14})'
        match = re.search(pattern3, filename)
        if match:
            datetime_str = match.group(1)
            try:
                return datetime.strptime(datetime_str, "%Y%m%d%H%M%S")
            except:
                pass

        return None

    def categorize_time(self, timestamp: datetime) -> Tuple[TimeCategory, int]:
        """
        Categorize timestamp into time period and get bonus score.

        Args:
            timestamp: datetime object

        Returns:
            Tuple of (TimeCategory, bonus_score)
        """
        time_of_day = timestamp.time()

        # Check overnight (highest priority for security)
        if self._is_overnight(time_of_day):
            bonus = self.config['scoring']['time_bonuses']['overnight']
            return (TimeCategory.OVERNIGHT, bonus)

        # Check after hours (store closed but not overnight)
        if not self._is_store_open(time_of_day):
            bonus = self.config['scoring']['time_bonuses']['after_hours']
            return (TimeCategory.AFTER_HOURS, bonus)

        # Check opening/closing window
        if self._is_opening_closing(time_of_day):
            bonus = self.config['scoring']['time_bonuses']['opening_closing']
            return (TimeCategory.OPENING_CLOSING, bonus)

        # Check peak hours (lunch or evening rush)
        if self._is_peak_hours(time_of_day):
            bonus = self.config['scoring']['time_bonuses']['peak_hours']
            return (TimeCategory.PEAK_HOURS, bonus)

        # Regular business hours
        bonus = self.config['scoring']['time_bonuses']['regular_hours']
        return (TimeCategory.REGULAR_HOURS, bonus)

    def _is_overnight(self, time_of_day: time) -> bool:
        """Check if time is during overnight period (10 PM - 6 AM)."""
        return time_of_day >= self.overnight_start or time_of_day < self.overnight_end

    def _is_store_open(self, time_of_day: time) -> bool:
        """Check if store is open."""
        return self.store_open_time <= time_of_day <= self.store_close_time

    def _is_opening_closing(self, time_of_day: time) -> bool:
        """Check if time is during opening or closing window."""
        is_opening = self.opening_start <= time_of_day <= self.opening_end
        is_closing = self.closing_start <= time_of_day <= self.closing_end
        return is_opening or is_closing

    def _is_peak_hours(self, time_of_day: time) -> bool:
        """Check if time is during peak hours (lunch or evening rush)."""
        is_lunch_rush = self.lunch_rush_start <= time_of_day <= self.lunch_rush_end
        is_evening_rush = self.evening_rush_start <= time_of_day <= self.evening_rush_end
        return is_lunch_rush or is_evening_rush

    def get_time_category_name(self, category: TimeCategory) -> str:
        """Get human-readable name for time category."""
        names = {
            TimeCategory.AFTER_HOURS: "After Hours",
            TimeCategory.OVERNIGHT: "Overnight",
            TimeCategory.OPENING_CLOSING: "Opening/Closing",
            TimeCategory.PEAK_HOURS: "Peak Hours",
            TimeCategory.REGULAR_HOURS: "Regular Hours",
        }
        return names.get(category, "Unknown")
