"""
ML Models Module
Handles ML inference for object detection and activity recognition.
"""

from .object_detector import ObjectDetector, Detection, PeopleCounter

__all__ = [
    'ObjectDetector',
    'Detection',
    'PeopleCounter',
]
