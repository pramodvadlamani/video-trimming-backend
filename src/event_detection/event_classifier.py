"""
Event Classifier
Maps detection patterns to retail event taxonomy.
"""

from typing import List, Tuple, Optional
from enum import Enum
from loguru import logger


class EventType(Enum):
    """Retail event types from taxonomy."""

    # Security Events
    THEFT = "theft"
    AGGRESSIVE_BEHAVIOR = "aggressive_behavior"
    SLIP_FALL = "slip_fall"
    VANDALISM = "vandalism"
    UNAUTHORIZED_ACCESS = "unauthorized_access"
    LOITERING = "loitering"

    # Crowd Events
    CROWD_FORMATION = "crowd_formation"
    HIGH_TRAFFIC = "high_traffic"
    RUSH_HOUR = "rush_hour"
    EMPTY_STORE = "empty_store"

    # Customer Service Events
    ASSISTANCE_REQUEST = "assistance_request"
    QUEUE_FORMATION = "queue_formation"
    CHECKOUT = "checkout"
    STAFF_INTERACTION = "staff_interaction"
    RETURN_EXCHANGE = "return_exchange"

    # Operational Events
    SPILL_CLEANUP = "spill_cleanup"
    EQUIPMENT_ISSUE = "equipment_issue"
    DELIVERY = "delivery"
    RESTOCKING = "restocking"
    STORE_OPENING_CLOSING = "store_opening_closing"

    # Customer Activity
    ABANDONED_CART = "abandoned_cart"
    PRODUCT_COMPARISON = "product_comparison"
    DWELL_TIME = "dwell_time"
    BROWSING = "browsing"
    ENTRY_EXIT = "entry_exit"

    # Routine Events
    CLEANING = "cleaning"
    WALKTHROUGH = "walkthrough"
    NORMAL_TRAFFIC = "normal_traffic"


class EventClassifier:
    """
    Classifies video events based on motion and detection patterns.

    For MVP, uses simple heuristics based on:
    - People count
    - Motion intensity
    - Duration
    - Time of day

    Future: Can be extended with action recognition models.
    """

    def __init__(self, config: dict):
        """
        Initialize EventClassifier.

        Args:
            config: Configuration dictionary with event_types
        """
        self.config = config
        self.event_scores = config['event_types']

    def classify_event(
        self,
        people_count: int,
        motion_intensity: float,
        duration: float,
        people_count_history: Optional[List[int]] = None
    ) -> Tuple[EventType, float]:
        """
        Classify an event based on detection patterns.

        Args:
            people_count: Number of people detected
            motion_intensity: Motion intensity score (0-100)
            duration: Event duration in seconds
            people_count_history: History of people counts (for trends)

        Returns:
            Tuple of (EventType, confidence_score)
        """
        # Simple heuristic-based classification for MVP
        # Future: Replace with action recognition model

        # No people + high motion = potential security event
        if people_count == 0 and motion_intensity > 70:
            return self._classify_no_people_high_motion(duration)

        # No people + low motion = empty store or routine
        if people_count == 0:
            return (EventType.EMPTY_STORE, 0.7)

        # Many people (6+) = crowd event
        if people_count >= 6:
            return self._classify_crowd_event(people_count, motion_intensity)

        # Medium group (3-5 people) = customer service or activity
        if 3 <= people_count <= 5:
            return self._classify_group_event(motion_intensity, duration)

        # Pair (2 people) = interaction or browsing
        if people_count == 2:
            return self._classify_pair_event(motion_intensity, duration)

        # Single person = individual activity
        if people_count == 1:
            return self._classify_single_person(motion_intensity, duration)

        # Fallback
        return (EventType.NORMAL_TRAFFIC, 0.5)

    def _classify_no_people_high_motion(
        self,
        duration: float
    ) -> Tuple[EventType, float]:
        """Classify events with no people but high motion."""
        # Could be equipment issue, door opening, or security concern
        if duration > 5:
            # Sustained motion without people = suspicious
            return (EventType.UNAUTHORIZED_ACCESS, 0.6)
        else:
            # Brief motion = could be automated door, equipment
            return (EventType.EQUIPMENT_ISSUE, 0.5)

    def _classify_crowd_event(
        self,
        people_count: int,
        motion_intensity: float
    ) -> Tuple[EventType, float]:
        """Classify events with crowds (6+ people)."""
        if people_count >= 10:
            # Very large crowd
            if motion_intensity > 70:
                return (EventType.RUSH_HOUR, 0.8)
            else:
                return (EventType.QUEUE_FORMATION, 0.7)
        else:
            # Medium crowd (6-9 people)
            if motion_intensity > 60:
                return (EventType.HIGH_TRAFFIC, 0.75)
            else:
                return (EventType.CROWD_FORMATION, 0.7)

    def _classify_group_event(
        self,
        motion_intensity: float,
        duration: float
    ) -> Tuple[EventType, float]:
        """Classify events with 3-5 people."""
        if motion_intensity < 40 and duration > 10:
            # Low motion, long duration = queue or waiting
            return (EventType.QUEUE_FORMATION, 0.7)
        elif motion_intensity > 60:
            # High motion = active browsing or service
            return (EventType.BROWSING, 0.65)
        else:
            # Medium activity
            return (EventType.STAFF_INTERACTION, 0.6)

    def _classify_pair_event(
        self,
        motion_intensity: float,
        duration: float
    ) -> Tuple[EventType, float]:
        """Classify events with 2 people."""
        if duration > 15 and motion_intensity < 50:
            # Long duration, low motion = customer service interaction
            return (EventType.STAFF_INTERACTION, 0.65)
        elif motion_intensity > 60:
            # Active = browsing together
            return (EventType.BROWSING, 0.6)
        else:
            # Could be checkout
            return (EventType.CHECKOUT, 0.55)

    def _classify_single_person(
        self,
        motion_intensity: float,
        duration: float
    ) -> Tuple[EventType, float]:
        """Classify events with single person."""
        if duration > 20 and motion_intensity < 30:
            # Long stationary = loitering or dwell time
            if duration > 60:
                return (EventType.LOITERING, 0.65)
            else:
                return (EventType.DWELL_TIME, 0.6)
        elif duration < 5:
            # Brief = entry/exit
            return (EventType.ENTRY_EXIT, 0.7)
        elif motion_intensity > 60:
            # Active movement = browsing
            return (EventType.BROWSING, 0.65)
        else:
            # Medium activity = product comparison or browsing
            return (EventType.PRODUCT_COMPARISON, 0.6)

    def get_event_base_score(self, event_type: EventType) -> float:
        """
        Get base score for event type from configuration.

        Args:
            event_type: Event type

        Returns:
            Base score (0-100)
        """
        # Map event type to config categories
        event_map = {
            # Security
            EventType.THEFT: ('security', 'theft'),
            EventType.AGGRESSIVE_BEHAVIOR: ('security', 'aggressive_behavior'),
            EventType.SLIP_FALL: ('security', 'slip_fall'),
            EventType.VANDALISM: ('security', 'vandalism'),
            EventType.UNAUTHORIZED_ACCESS: ('security', 'unauthorized_access'),
            EventType.LOITERING: ('security', 'loitering'),

            # Crowd
            EventType.CROWD_FORMATION: ('crowd', 'crowd_formation'),
            EventType.HIGH_TRAFFIC: ('crowd', 'high_traffic'),
            EventType.RUSH_HOUR: ('crowd', 'rush_hour'),
            EventType.EMPTY_STORE: ('crowd', 'empty_store'),

            # Customer Service
            EventType.ASSISTANCE_REQUEST: ('customer_service', 'assistance_request'),
            EventType.QUEUE_FORMATION: ('customer_service', 'queue_formation'),
            EventType.CHECKOUT: ('customer_service', 'checkout'),
            EventType.STAFF_INTERACTION: ('customer_service', 'staff_interaction'),
            EventType.RETURN_EXCHANGE: ('customer_service', 'return_exchange'),

            # Operational
            EventType.SPILL_CLEANUP: ('operational', 'spill_cleanup'),
            EventType.EQUIPMENT_ISSUE: ('operational', 'equipment_issue'),
            EventType.DELIVERY: ('operational', 'delivery'),
            EventType.RESTOCKING: ('operational', 'restocking'),
            EventType.STORE_OPENING_CLOSING: ('operational', 'store_opening_closing'),

            # Customer Activity
            EventType.ABANDONED_CART: ('customer_activity', 'abandoned_cart'),
            EventType.PRODUCT_COMPARISON: ('customer_activity', 'product_comparison'),
            EventType.DWELL_TIME: ('customer_activity', 'dwell_time'),
            EventType.BROWSING: ('customer_activity', 'browsing'),
            EventType.ENTRY_EXIT: ('customer_activity', 'entry_exit'),

            # Routine
            EventType.CLEANING: ('routine', 'cleaning'),
            EventType.WALKTHROUGH: ('routine', 'walkthrough'),
            EventType.NORMAL_TRAFFIC: ('routine', 'normal_traffic'),
        }

        if event_type not in event_map:
            logger.warning(f"Unknown event type: {event_type}")
            return 50.0  # Default score

        category, event_key = event_map[event_type]

        try:
            score = self.event_scores[category][event_key]
            return float(score)
        except KeyError:
            logger.warning(f"Score not found for {event_type}")
            return 50.0

    def get_event_category_name(self, event_type: EventType) -> str:
        """Get human-readable event category name."""
        category_map = {
            EventType.THEFT: "Theft/Shoplifting",
            EventType.AGGRESSIVE_BEHAVIOR: "Aggressive Behavior",
            EventType.SLIP_FALL: "Slip/Fall Incident",
            EventType.VANDALISM: "Vandalism",
            EventType.UNAUTHORIZED_ACCESS: "Unauthorized Access",
            EventType.LOITERING: "Loitering",
            EventType.CROWD_FORMATION: "Crowd Formation",
            EventType.HIGH_TRAFFIC: "High Traffic",
            EventType.RUSH_HOUR: "Rush Hour",
            EventType.EMPTY_STORE: "Empty Store",
            EventType.ASSISTANCE_REQUEST: "Customer Assistance",
            EventType.QUEUE_FORMATION: "Queue Formation",
            EventType.CHECKOUT: "Checkout Activity",
            EventType.STAFF_INTERACTION: "Staff Interaction",
            EventType.RETURN_EXCHANGE: "Return/Exchange",
            EventType.SPILL_CLEANUP: "Spill/Cleanup",
            EventType.EQUIPMENT_ISSUE: "Equipment Issue",
            EventType.DELIVERY: "Delivery/Receiving",
            EventType.RESTOCKING: "Restocking",
            EventType.STORE_OPENING_CLOSING: "Store Opening/Closing",
            EventType.ABANDONED_CART: "Abandoned Cart",
            EventType.PRODUCT_COMPARISON: "Product Comparison",
            EventType.DWELL_TIME: "Dwell Time",
            EventType.BROWSING: "Customer Browsing",
            EventType.ENTRY_EXIT: "Customer Entry/Exit",
            EventType.CLEANING: "Cleaning",
            EventType.WALKTHROUGH: "Store Walkthrough",
            EventType.NORMAL_TRAFFIC: "Normal Traffic",
        }

        return category_map.get(event_type, event_type.value.replace('_', ' ').title())
