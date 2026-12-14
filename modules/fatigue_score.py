"""
Fatigue score calculation and monitoring
"""
import config
import logging
from collections import deque

logger = logging.getLogger(__name__)


class FatigueScoreCalculator:
    """Calculates driver fatigue score based on multiple factors"""
    
    def __init__(self):
        """Initialize fatigue score calculator"""
        self.fatigue_score = 0.0
        self.score_history = []
        self.fatigue_level = "ALERT"
        self.alert_triggered = False
        self.last_alert_time = 0
        self.instantaneous_score = 0.0
        history_frames = max(
            30,
            int(getattr(config, "FATIGUE_HISTORY_SECONDS", 10) * max(1, config.CAMERA_FPS))
        )
        self._drowsy_history = deque(maxlen=history_frames)
        self._yawn_history = deque(maxlen=history_frames)
        self._head_tilt_history = deque(maxlen=history_frames)
        self._head_turn_history = deque(maxlen=history_frames)
        self._phone_history = deque(maxlen=history_frames)
        self._stress_history = deque(maxlen=history_frames)

    @staticmethod
    def _history_ratio(history):
        """Return the fraction of truthy values in a recent history window."""
        if not history:
            return 0.0
        return float(sum(history)) / float(len(history))

    @staticmethod
    def _stress_value(stress_level):
        """Map categorical stress labels to a normalized score."""
        return {
            "low": 0.0,
            "medium": 0.5,
            "high": 1.0,
        }.get(stress_level, 0.0)

    def _append_recent_state(self, fatigue_inputs):
        """Track recent fatigue signals so the score reflects persistence."""
        self._drowsy_history.append(bool(fatigue_inputs.get('drowsiness', False)))
        self._yawn_history.append(bool(fatigue_inputs.get('yawning', False)))
        self._head_tilt_history.append(bool(fatigue_inputs.get('head_tilt', False)))
        self._head_turn_history.append(bool(fatigue_inputs.get('head_turn', False)))
        self._phone_history.append(bool(fatigue_inputs.get('phone_detected', False)))
        self._stress_history.append(self._stress_value(fatigue_inputs.get('stress_level', 'low')))

    def calculate_score(self, fatigue_inputs):
        """
        Calculate fatigue score from sustained recent behavior instead of
        treating each frame like a brand-new event.
        
        Args:
            fatigue_inputs: Dictionary with:
                - drowsiness (bool)
                - yawning (bool)
                - head_tilt (bool)
                - head_turn (bool)
                - phone_detected (bool)
                - stress_level (str: 'low', 'medium', 'high')
                - eye_closure_duration (float): Seconds of eye closure
                - blink_rate (float): Blinks per minute
                - yawn_frequency (float): Yawns per 5 minutes
                - phone_usage_pct (float): Recent phone-detected frame percentage
                - monitoring_seconds (float): Seconds monitored so far
        
        Returns:
            Fatigue score (0-100)
        """
        self._append_recent_state(fatigue_inputs)

        drowsy_ratio = self._history_ratio(self._drowsy_history)
        yawn_ratio = self._history_ratio(self._yawn_history)
        head_tilt_ratio = self._history_ratio(self._head_tilt_history)
        head_turn_ratio = self._history_ratio(self._head_turn_history)
        phone_ratio = self._history_ratio(self._phone_history)
        stress_avg = self._history_ratio(self._stress_history)

        drowsiness = bool(fatigue_inputs.get('drowsiness', False))
        eye_closure = float(fatigue_inputs.get('eye_closure_duration', 0.0) or 0.0)
        blink_rate = float(fatigue_inputs.get('blink_rate', 0.0) or 0.0)
        yawn_frequency = float(fatigue_inputs.get('yawn_frequency', 0.0) or 0.0)
        phone_usage_pct = float(fatigue_inputs.get('phone_usage_pct', 0.0) or 0.0)
        monitoring_seconds = float(fatigue_inputs.get('monitoring_seconds', 0.0) or 0.0)

        target_score = 0.0

        if drowsiness:
            target_score += 24.0
        target_score += min(24.0, drowsy_ratio * 30.0)

        if eye_closure > 0:
            eye_scale = eye_closure / max(0.1, float(config.EYE_CLOSURE_DURATION))
            target_score += min(24.0, eye_scale * 12.0)

        target_score += min(12.0, yawn_ratio * 14.0)
        if yawn_frequency > 0:
            yawn_scale = yawn_frequency / max(1.0, float(config.YAWN_FREQUENCY_THRESHOLD))
            target_score += min(10.0, yawn_scale * 10.0)

        target_score += min(8.0, head_tilt_ratio * 10.0)
        target_score += min(10.0, head_turn_ratio * 12.0)

        phone_score = min(12.0, max(phone_ratio * 12.0, max(0.0, phone_usage_pct) * 0.12))
        if fatigue_inputs.get('phone_detected', False):
            phone_score += 4.0
        target_score += min(16.0, phone_score)

        target_score += min(10.0, stress_avg * 10.0)

        if monitoring_seconds >= float(getattr(config, "FATIGUE_BLINK_GRACE_SECONDS", 20)):
            if 0 < blink_rate < 8:
                target_score += min(8.0, (8.0 - blink_rate) * 1.1)
            elif blink_rate > 28:
                target_score += min(6.0, (blink_rate - 28.0) * 0.45)

        self.instantaneous_score = min(config.FATIGUE_SCORE_MAX, max(0.0, target_score))

        rise_alpha = float(getattr(config, "FATIGUE_RISE_ALPHA", 0.28))
        fall_alpha = float(getattr(config, "FATIGUE_FALL_ALPHA", 0.16))
        alpha = rise_alpha if self.instantaneous_score >= self.fatigue_score else fall_alpha
        self.fatigue_score = (
            (1.0 - alpha) * self.fatigue_score
        ) + (alpha * self.instantaneous_score)

        self.fatigue_score = min(config.FATIGUE_SCORE_MAX, max(0.0, self.fatigue_score))
        
        # Update fatigue level
        self.update_fatigue_level()
        
        # Store in history
        rounded_score = int(round(self.fatigue_score))
        self.score_history.append(rounded_score)
        if len(self.score_history) > 3600:  # Keep 2 minutes at 30fps
            self.score_history.pop(0)
        
        return rounded_score
    
    def update_fatigue_level(self):
        """Update fatigue level based on score"""
        for level, (min_score, max_score) in config.FATIGUE_LEVELS.items():
            rounded_score = int(round(self.fatigue_score))
            if min_score <= rounded_score < max_score:
                self.fatigue_level = level
                break
        else:
            self.fatigue_level = "CRITICAL"
    
    def get_fatigue_level(self):
        """Get current fatigue level"""
        return self.fatigue_level
    
    def should_trigger_alert(self):
        """Determine if alert should be triggered"""
        return self.fatigue_score >= config.EMERGENCY_THRESHOLD
    
    def get_score_trend(self, window=30):
        """
        Get score trend
        
        Args:
            window (int): Number of frames to analyze
        
        Returns:
            'increasing', 'decreasing', or 'stable'
        """
        if len(self.score_history) < window:
            return 'stable'
        
        recent = self.score_history[-window:]
        first_half = sum(recent[:window//2]) / (window//2)
        second_half = sum(recent[window//2:]) / (window - window//2)
        
        diff = second_half - first_half
        
        if diff > 2:
            return 'increasing'
        elif diff < -2:
            return 'decreasing'
        else:
            return 'stable'
    
    def get_average_score(self, window=30):
        """Get average fatigue score over window"""
        if len(self.score_history) == 0:
            return 0
        
        window = min(window, len(self.score_history))
        return sum(self.score_history[-window:]) / window
    
    def reset(self):
        """Reset fatigue score"""
        self.fatigue_score = 0
        self.instantaneous_score = 0.0
        self.fatigue_level = "ALERT"
        self.alert_triggered = False
        self.score_history = []
        self._drowsy_history.clear()
        self._yawn_history.clear()
        self._head_tilt_history.clear()
        self._head_turn_history.clear()
        self._phone_history.clear()
        self._stress_history.clear()


class FatigueAlertManager:
    """Manages alert triggering and cooldown"""
    
    def __init__(self):
        """Initialize alert manager"""
        self.alert_cooldowns = {}
        self.active_alerts = set()

    @staticmethod
    def _get_cooldown_seconds(alert_type):
        """Return the configured cooldown for each alert type."""
        if alert_type in {"phone", "phone_continuous"}:
            return getattr(config, "PHONE_ALERT_COOLDOWN", config.ALERT_COOLDOWN_DURATION)
        return config.ALERT_COOLDOWN_DURATION
    
    def should_alert(self, alert_type, current_time):
        """
        Check if alert should be triggered
        
        Args:
            alert_type (str): Type of alert
            current_time (float): Current time
        
        Returns:
            True if alert should trigger
        """
        if alert_type not in self.alert_cooldowns:
            self.alert_cooldowns[alert_type] = 0
        
        cooldown_seconds = self._get_cooldown_seconds(alert_type)
        if current_time - self.alert_cooldowns[alert_type] >= cooldown_seconds:
            self.alert_cooldowns[alert_type] = current_time
            return True
        
        return False
    
    def add_active_alert(self, alert_type):
        """Add active alert"""
        self.active_alerts.add(alert_type)
    
    def remove_active_alert(self, alert_type):
        """Remove active alert"""
        self.active_alerts.discard(alert_type)
    
    def get_active_alerts(self):
        """Get all active alerts"""
        return list(self.active_alerts)
    
    def clear_alerts(self):
        """Clear all alerts"""
        self.active_alerts.clear()
