"""
Alarm and alert system
"""
import threading
import time
import config
import logging
import winsound

logger = logging.getLogger(__name__)


class AlarmSystem:
    """Manages alarm sounds and alerts"""
    
    def __init__(self):
        """Initialize alarm system"""
        self.alarm_thread = None
        self.is_alarm_playing = False
        self.alarm_stop_event = threading.Event()
    
    def play_alarm(self, duration_ms=None):
        """
        Play alarm sound
        
        Args:
            duration_ms (int): Alarm duration in milliseconds
        """
        if self.is_alarm_playing:
            return
        
        if duration_ms is None:
            duration_ms = config.ALARM_DURATION
        
        self.alarm_stop_event.clear()
        self.is_alarm_playing = True
        
        # Try to play using winsound
        try:
            winsound.Beep(1000, duration_ms)  # 1000 Hz for 3 seconds
        except Exception as e:
            logger.error(f"Error playing system beep: {e}")
            # Fallback: try to use playsound
            try:
                from playsound import playsound as ps
                ps(config.ALARM_SOUND_PATH)
            except Exception as e2:
                logger.error(f"Error playing alarm sound file: {e2}")
        
        self.is_alarm_playing = False
    
    def play_alarm_async(self, duration_ms=None):
        """
        Play alarm in background thread
        
        Args:
            duration_ms (int): Alarm duration in milliseconds
        """
        if self.is_alarm_playing:
            return
        
        self.alarm_thread = threading.Thread(
            target=self.play_alarm,
            args=(duration_ms,),
            daemon=True
        )
        self.alarm_thread.start()
    
    def stop_alarm(self):
        """Stop alarm"""
        self.alarm_stop_event.set()
        self.is_alarm_playing = False
    
    def play_warning(self):
        """Play warning sound"""
        try:
            from playsound import playsound as ps
            ps(config.WARNING_SOUND_PATH)
        except Exception as e:
            logger.debug(f"Could not play warning sound: {e}")
            # Fallback to beep
            try:
                winsound.Beep(800, 500)
            except Exception as e2:
                logger.error(f"Error playing warning: {e2}")


class VisualAlert:
    """Manages visual alerts on screen"""
    
    def __init__(self):
        """Initialize visual alert"""
        self.alert_message = ""
        self.alert_type = None
        self.alert_time = 0
        self.alert_duration = 0
    
    def trigger_alert(self, message, alert_type="warning", duration=3000):
        """
        Trigger visual alert
        
        Args:
            message (str): Alert message
            alert_type (str): Type of alert
            duration (int): Duration in milliseconds
        """
        self.alert_message = message
        self.alert_type = alert_type
        self.alert_time = time.time()
        self.alert_duration = duration / 1000.0
    
    def is_active(self):
        """Check if alert is currently active"""
        elapsed = time.time() - self.alert_time
        return elapsed < self.alert_duration
    
    def get_alert_message(self):
        """Get alert message"""
        if self.is_active():
            return self.alert_message
        return ""
    
    def get_alert_type(self):
        """Get alert type"""
        if self.is_active():
            return self.alert_type
        return None
    
    def get_alert_color(self):
        """Get alert color for display"""
        alert_colors = {
            "info": (0, 255, 255),      # Yellow
            "warning": (0, 165, 255),   # Orange
            "danger": (0, 0, 255),      # Red
            "critical": (0, 0, 255)     # Red
        }
        return alert_colors.get(self.alert_type, (255, 255, 255))


class AlertQueue:
    """Queue for managing multiple alerts"""
    
    def __init__(self, max_alerts=5):
        """Initialize alert queue"""
        self.alerts = []
        self.max_alerts = max_alerts
    
    def add_alert(self, alert_message, alert_type="info", priority=0):
        """
        Add alert to queue
        
        Args:
            alert_message (str): Alert message
            alert_type (str): Type of alert
            priority (int): Alert priority (higher = more important)
        """
        alert = {
            "message": alert_message,
            "type": alert_type,
            "priority": priority,
            "timestamp": time.time()
        }
        
        self.alerts.append(alert)
        self.alerts.sort(key=lambda x: x['priority'], reverse=True)
        
        if len(self.alerts) > self.max_alerts:
            self.alerts.pop()
    
    def get_alerts(self):
        """Get all current alerts"""
        current_time = time.time()
        # Remove alerts older than 5 seconds
        self.alerts = [a for a in self.alerts if current_time - a['timestamp'] < 5]
        return self.alerts
    
    def clear_alerts(self):
        """Clear all alerts"""
        self.alerts = []
