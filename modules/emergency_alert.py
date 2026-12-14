"""
Emergency alert system
"""
import time
import config
import logging

logger = logging.getLogger(__name__)


class EmergencyAlertSystem:
    """Handles emergency situations and critical alerts"""
    
    def __init__(self):
        """Initialize emergency alert system"""
        self.emergency_triggered = False
        self.emergency_start_time = 0
        self.unresponsive_counter = 0
        self.critical_alert_count = 0
        self.emergency_history = []
    
    def check_emergency(self, fatigue_score, is_driver_responsive):
        """
        Check if emergency should be triggered
        
        Args:
            fatigue_score (int): Current fatigue score
            is_driver_responsive (bool): Whether driver responds to alerts
        
        Returns:
            True if emergency condition detected
        """
        # Check fatigue threshold
        if fatigue_score >= config.EMERGENCY_THRESHOLD:
            self.critical_alert_count += 1
            
            if self.critical_alert_count >= 3:  # Multiple critical readings
                if not self.emergency_triggered:
                    self.trigger_emergency()
                return True
        else:
            self.critical_alert_count = 0
            if self.emergency_triggered:
                self.clear_emergency()
        
        # Check unresponsiveness
        if not is_driver_responsive:
            self.unresponsive_counter += 1
            
            if self.unresponsive_counter >= (config.EMERGENCY_UNRESPONSIVE_DURATION * 30):  # 30fps
                if not self.emergency_triggered:
                    self.trigger_emergency("unresponsive")
                return True
        else:
            self.unresponsive_counter = 0
        
        return self.emergency_triggered
    
    def trigger_emergency(self, reason="critical_fatigue"):
        """
        Trigger emergency alert
        
        Args:
            reason (str): Reason for emergency
        """
        if self.emergency_triggered:
            return
        
        self.emergency_triggered = True
        self.emergency_start_time = time.time()
        
        self.emergency_history.append({
            "timestamp": time.time(),
            "reason": reason,
            "duration": 0
        })
        
        logger.critical(f"EMERGENCY TRIGGERED: {reason}")
        
        # Log to file
        from modules.utils import log_event
        log_event("alert", {
            "alert_type": "EMERGENCY",
            "reason": reason,
            "level": "CRITICAL"
        })
    
    def clear_emergency(self):
        """Clear emergency state"""
        if self.emergency_triggered and self.emergency_history:
            duration = time.time() - self.emergency_start_time
            self.emergency_history[-1]["duration"] = duration
            logger.info(f"Emergency cleared after {duration:.1f} seconds")
        
        self.emergency_triggered = False
        self.unresponsive_counter = 0
        self.critical_alert_count = 0
    
    def is_emergency(self):
        """Check if emergency is active"""
        return self.emergency_triggered
    
    def get_emergency_duration(self):
        """Get duration of current emergency"""
        if self.emergency_triggered:
            return time.time() - self.emergency_start_time
        return 0
    
    def get_emergency_message(self):
        """Get emergency alert message"""
        if not self.emergency_triggered:
            return None
        
        duration = self.get_emergency_duration()
        
        return {
            "title": "CRITICAL EMERGENCY",
            "message": f"PULL OVER IMMEDIATELY! Driver critical fatigue detected.",
            "duration": duration,
            "severity": "CRITICAL"
        }
    
    def send_sms_alert(self, phone_number, message):
        """
        Send SMS alert (placeholder for SMS service integration)
        
        Args:
            phone_number (str): Emergency contact number
            message (str): Alert message
        """
        if not config.EMERGENCY_SMS_ENABLED:
            logger.info("SMS alerts disabled in config")
            return False
        
        try:
            # Placeholder for SMS service
            logger.info(f"SMS sent to {phone_number}: {message}")
            return True
        except Exception as e:
            logger.error(f"Error sending SMS: {e}")
            return False
    
    def send_gps_location(self):
        """
        Send GPS location to emergency contact (placeholder)
        
        Returns:
            GPS coordinates or None
        """
        if not config.EMERGENCY_GPS_ENABLED:
            logger.info("GPS alerts disabled in config")
            return None
        
        try:
            # Placeholder for GPS service
            logger.info("GPS location sent to emergency contact")
            return {"lat": 0, "lon": 0}  # Placeholder
        except Exception as e:
            logger.error(f"Error getting GPS location: {e}")
            return None
    
    def get_emergency_history(self):
        """Get history of emergencies"""
        return self.emergency_history


class SafetyValidator:
    """Validates driver safety status"""
    
    @staticmethod
    def is_driver_safe(fatigue_score, eye_open, phone_detected):
        """
        Check if driver conditions are safe
        
        Args:
            fatigue_score (int): Fatigue score 0-100
            eye_open (bool): Whether eyes are open
            phone_detected (bool): Whether phone is detected
        
        Returns:
            True if conditions are safe
        """
        if fatigue_score > 60:
            return False
        
        if not eye_open:
            return False
        
        if phone_detected:
            return False
        
        return True
    
    @staticmethod
    def get_safety_score(fatigue_score, drowsy, yawning, phone_detected, stress):
        """
        Calculate overall safety score
        
        Args:
            fatigue_score (int): Fatigue score
            drowsy (bool): Drowsy status
            yawning (bool): Yawning status
            phone_detected (bool): Phone detection
            stress (str): Stress level
        
        Returns:
            Safety score 0-100
        """
        score = 100
        
        # Deduct points for factors
        score -= fatigue_score * 0.5
        score -= 20 if drowsy else 0
        score -= 15 if yawning else 0
        score -= 25 if phone_detected else 0
        score -= 10 if stress == "high" else (5 if stress == "medium" else 0)
        
        return max(0, min(100, int(score)))
