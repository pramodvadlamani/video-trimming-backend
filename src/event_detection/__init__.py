"""
Event Detection Module
Handles event classification and detection using motion and ML models.
"""

from .event_classifier import EventClassifier, EventType
from .detection_event import DetectionEvent, DetectionEventBuilder
from .event_detector import EventDetector
from .event_aggregator import EventAggregator

__all__ = [
    'EventClassifier',
    'EventType',
    'DetectionEvent',
    'DetectionEventBuilder',
    'EventDetector',
    'EventAggregator',
]
