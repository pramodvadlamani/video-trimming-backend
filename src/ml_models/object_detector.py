"""
Object Detector
Uses YOLOv8-nano for person detection and counting (CPU-optimized).
"""

from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
from loguru import logger

try:
    from ultralytics import YOLO
except ImportError:
    logger.error("ultralytics not installed. Run: pip install ultralytics")
    YOLO = None


class Detection:
    """Represents a single object detection."""

    def __init__(
        self,
        class_id: int,
        class_name: str,
        confidence: float,
        bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    ):
        self.class_id = class_id
        self.class_name = class_name
        self.confidence = confidence
        self.bbox = bbox

    @property
    def area(self) -> float:
        """Calculate bounding box area."""
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)

    @property
    def center(self) -> Tuple[float, float]:
        """Get center point of bounding box."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def __str__(self) -> str:
        return f"Detection({self.class_name}, conf={self.confidence:.2f})"


class ObjectDetector:
    """
    Detects objects (primarily people) in video frames using YOLOv8.

    Optimized for CPU inference on laptop hardware.
    """

    def __init__(self, config: dict):
        """
        Initialize ObjectDetector.

        Args:
            config: Configuration dictionary with ml_models settings
        """
        if YOLO is None:
            raise RuntimeError("YOLO not available. Install ultralytics package.")

        self.config = config
        self.model_path = Path(config['ml_models']['object_detection']['model_path'])
        self.confidence_threshold = config['ml_models']['object_detection']['confidence_threshold']
        self.device = config['ml_models']['object_detection']['device']
        self.input_size = config['ml_models']['object_detection']['input_size']

        # Load model
        self._load_model()

        logger.info(
            f"Object detector initialized: {self.model_path.name}, "
            f"device={self.device}, conf={self.confidence_threshold}"
        )

    def _load_model(self):
        """Load YOLOv8 model."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}. "
                f"Run: python scripts/setup_models.py"
            )

        try:
            self.model = YOLO(str(self.model_path))
            logger.info(f"YOLOv8 model loaded from {self.model_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")

    def detect_objects(
        self,
        frame: np.ndarray,
        classes: Optional[List[int]] = None
    ) -> List[Detection]:
        """
        Detect objects in a frame.

        Args:
            frame: Input frame (BGR or RGB)
            classes: List of class IDs to detect (None = all classes)

        Returns:
            List of Detection objects
        """
        # Run inference
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            imgsz=self.input_size,
            device=self.device,
            classes=classes,
            verbose=False
        )

        # Parse detections
        detections = []

        for result in results:
            boxes = result.boxes

            for i in range(len(boxes)):
                # Get detection info
                bbox = boxes.xyxy[i].cpu().numpy()  # x1, y1, x2, y2
                confidence = float(boxes.conf[i].cpu().numpy())
                class_id = int(boxes.cls[i].cpu().numpy())
                class_name = result.names[class_id]

                detection = Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=tuple(bbox)
                )

                detections.append(detection)

        return detections

    def detect_people(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect people in a frame.

        Args:
            frame: Input frame

        Returns:
            List of person detections
        """
        # COCO class ID for person is 0
        return self.detect_objects(frame, classes=[0])

    def count_people(self, frame: np.ndarray) -> int:
        """
        Count number of people in a frame.

        Args:
            frame: Input frame

        Returns:
            Number of people detected
        """
        people = self.detect_people(frame)
        return len(people)

    def detect_batch(
        self,
        frames: List[np.ndarray],
        classes: Optional[List[int]] = None
    ) -> List[List[Detection]]:
        """
        Detect objects in a batch of frames.

        Args:
            frames: List of input frames
            classes: List of class IDs to detect

        Returns:
            List of detection lists (one per frame)
        """
        # Run batch inference
        results = self.model(
            frames,
            conf=self.confidence_threshold,
            imgsz=self.input_size,
            device=self.device,
            classes=classes,
            verbose=False
        )

        # Parse all results
        all_detections = []

        for result in results:
            frame_detections = []
            boxes = result.boxes

            for i in range(len(boxes)):
                bbox = boxes.xyxy[i].cpu().numpy()
                confidence = float(boxes.conf[i].cpu().numpy())
                class_id = int(boxes.cls[i].cpu().numpy())
                class_name = result.names[class_id]

                detection = Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=tuple(bbox)
                )

                frame_detections.append(detection)

            all_detections.append(frame_detections)

        return all_detections

    def get_people_count_score(self, people_count: int) -> float:
        """
        Convert people count to scoring parameter (0-100).

        Args:
            people_count: Number of people detected

        Returns:
            Score from 0-100
        """
        if people_count == 0:
            return 20  # Low score for empty frame
        elif people_count == 1:
            return 40  # Single person
        elif people_count == 2:
            return 60  # Pair
        elif people_count <= 5:
            return 75  # Small group
        else:
            return 100  # Large group (6+)


class PeopleCounter:
    """
    Tracks people count across frames with temporal smoothing.
    """

    def __init__(self, smoothing_window: int = 5):
        """
        Initialize PeopleCounter.

        Args:
            smoothing_window: Number of frames to average over
        """
        self.smoothing_window = smoothing_window
        self.count_history = []

    def add_count(self, count: int):
        """Add a count to the history."""
        self.count_history.append(count)

        # Keep only recent history
        if len(self.count_history) > self.smoothing_window:
            self.count_history.pop(0)

    def get_smoothed_count(self) -> float:
        """Get smoothed people count (average over window)."""
        if not self.count_history:
            return 0.0

        return sum(self.count_history) / len(self.count_history)

    def get_current_count(self) -> int:
        """Get most recent count."""
        if not self.count_history:
            return 0

        return self.count_history[-1]

    def reset(self):
        """Reset counter."""
        self.count_history = []
