"""
Voice assistant for audio alerts
"""
import os
import sys
import subprocess
import threading
import queue
import config
import logging
import types

try:
    import pyttsx3
except ModuleNotFoundError:
    pyttsx3 = None

logger = logging.getLogger(__name__)


class VoiceAssistant:
    """Text-to-speech voice assistant"""

    @staticmethod
    def _prepare_comtypes_cache():
        """Point comtypes code generation to a writable project-local cache."""
        cache_dir = os.path.join(config.PROJECT_ROOT, "data", "comtypes_cache")
        os.makedirs(cache_dir, exist_ok=True)

        try:
            import comtypes

            try:
                import comtypes.gen
                comtypes.gen.__path__ = [cache_dir]
            except Exception:
                module = types.ModuleType("comtypes.gen")
                module.__path__ = [cache_dir]
                sys.modules["comtypes.gen"] = module
                comtypes.gen = module

            logger.info(f"Configured comtypes cache directory: {cache_dir}")
        except Exception as e:
            logger.debug(f"Could not prepare comtypes cache directory: {e}")
    
    def __init__(self):
        """Initialize voice assistant"""
        self.backend = "disabled"
        self.speech_queue = queue.Queue()
        self.is_speaking = False
        self.speaker_thread = None
        self.stop_speaking = False

        try:
            if pyttsx3 is None:
                raise ModuleNotFoundError("pyttsx3 is not installed")

            self._prepare_comtypes_cache()
            self.engine = pyttsx3.init()
            self.engine.setProperty('rate', config.VOICE_SPEED)
            self.engine.setProperty('volume', config.VOICE_VOLUME)
            self.is_ready = True
            self.backend = "pyttsx3"
            logger.info("Voice assistant initialized")
        except Exception as e:
            self.engine = None
            logger.warning(f"pyttsx3 is unavailable, trying PowerShell speech fallback: {e}")
            self.is_ready = self._initialize_powershell_fallback()

    def _initialize_powershell_fallback(self):
        """Use Windows System.Speech when pyttsx3/SAPI5 is unavailable."""
        try:
            command = (
                "Add-Type -AssemblyName System.Speech; "
                "$null = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "Write-Output 'ready'"
            )
            result = subprocess.run(
                ["powershell", "-NoProfile", "-Command", command],
                capture_output=True,
                text=True,
                timeout=10,
                check=True
            )
            if "ready" in result.stdout:
                self.backend = "powershell"
                logger.info("Voice assistant initialized with PowerShell speech fallback")
                return True
        except Exception as e:
            logger.error(f"Failed to initialize PowerShell speech fallback: {e}")

        self.backend = "disabled"
        return False

    @staticmethod
    def _escape_powershell_text(text):
        """Escape text for safe embedding inside a PowerShell single-quoted string."""
        return text.replace("'", "''")
    
    def speak(self, text):
        """
        Speak text
        
        Args:
            text (str): Text to speak
        """
        if not self.is_ready or self.engine is None:
            if self.backend == "powershell":
                self._speak_with_powershell(text)
                return

            logger.warning("Voice assistant not ready")
            return

        try:
            self.engine.say(text)
            self.engine.runAndWait()
        except Exception as e:
            logger.error(f"Error speaking: {e}")

    def _speak_with_powershell(self, text):
        """Speak text using Windows System.Speech through PowerShell."""
        escaped_text = self._escape_powershell_text(text)
        command = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Rate = {max(-10, min(10, int((config.VOICE_SPEED - 150) / 15)))}; "
            f"$s.Volume = {max(0, min(100, int(config.VOICE_VOLUME * 100)))}; "
            f"$s.Speak('{escaped_text}')"
        )

        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", command],
                capture_output=True,
                text=True,
                timeout=30,
                check=True
            )
        except Exception as e:
            logger.error(f"PowerShell speech failed: {e}")
    
    def speak_async(self, text):
        """
        Speak text asynchronously
        
        Args:
            text (str): Text to speak
        """
        self.speech_queue.put(text)
        
        if self.speaker_thread is None or not self.speaker_thread.is_alive():
            self.speaker_thread = threading.Thread(target=self._speech_worker, daemon=True)
            self.speaker_thread.start()
    
    def _speech_worker(self):
        """Worker thread for async speech"""
        while True:
            try:
                text = self.speech_queue.get(timeout=1)
                if text is None:
                    break
                
                self.is_speaking = True
                self.speak(text)
                self.is_speaking = False
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error in speech worker: {e}")
                self.is_speaking = False
    
    def get_alert_voice(self, alert_type):
        """
        Get voice message for alert type
        
        Args:
            alert_type (str): Type of alert
        
        Returns:
            Voice message string
        """
        return config.VOICE_ALERTS.get(alert_type, "Alert triggered.")
    
    def alert_drowsiness(self):
        """Alert for drowsiness"""
        message = self.get_alert_voice("drowsiness")
        self.speak_async(message)
    
    def alert_yawning(self):
        """Alert for yawning"""
        message = self.get_alert_voice("yawning")
        self.speak_async(message)
    
    def alert_phone_usage(self):
        """Alert for phone usage"""
        message = self.get_alert_voice("phone")
        self.speak_async(message)
    
    def alert_stress(self):
        """Alert for high stress"""
        message = self.get_alert_voice("stress")
        self.speak_async(message)
    
    def alert_critical(self):
        """Critical alert"""
        message = self.get_alert_voice("critical")
        self.speak_async(message)
    
    def say_safe(self):
        """Announce safe condition"""
        message = self.get_alert_voice("safe")
        self.speak_async(message)
    
    def speak_number(self, number):
        """Speak a number"""
        text = f"Fatigue score is {int(number)}"
        self.speak_async(text)
    
    def stop(self):
        """Stop voice assistant"""
        self.stop_speaking = True
        if self.engine:
            try:
                self.engine.stop()
            except Exception as e:
                logger.error(f"Error stopping engine: {e}")
        
        self.speech_queue.put(None)
    
    def shutdown(self):
        """Shutdown voice assistant"""
        self.stop()
        if self.engine:
            try:
                self.engine.startLoop(False)
                self.engine.endLoop()
            except Exception as e:
                logger.debug(f"Error in engine shutdown: {e}")
        
        logger.info("Voice assistant shut down")


class VoiceAlertManager:
    """Manages voice alerts with cooldown"""
    
    def __init__(self):
        """Initialize voice alert manager"""
        self.voice_assistant = VoiceAssistant()
        self.alert_cooldowns = {}
        self.last_feedback = None
        self.last_feedback_type = None
        self.last_feedback_time = 0.0

    @staticmethod
    def _clamp_percent(value):
        """Clamp arbitrary numeric values to a voice-friendly percentage."""
        return max(0, min(100, int(round(float(value)))))

    def build_alert_message(self, alert_type, context=None):
        """Build a spoken message that matches the current readings."""
        context = context or {}

        if alert_type == "critical":
            fatigue_score = self._clamp_percent(context.get("fatigue_score", 0))
            return f"Critical fatigue detected. Fatigue score is {fatigue_score}. Pull over immediately."

        if alert_type == "drowsiness":
            alertness = self._clamp_percent(context.get("alertness", 0))
            fatigue_score = self._clamp_percent(context.get("fatigue_score", 0))
            return (
                f"Drowsiness detected. Alertness is {alertness} percent and fatigue score is "
                f"{fatigue_score}. Please stay alert."
            )

        if alert_type == "phone":
            if context.get("continuous") or float(context.get("phone_usage_pct", 0.0) or 0.0) >= 45.0:
                return "Stop using phone immediately. Keep your eyes on the road."
            return "Stop using phone. Keep your eyes on the road."

        if alert_type == "stress":
            emotion = str(context.get("emotion", "neutral")).replace("_", " ")
            confidence = self._clamp_percent(float(context.get("emotion_confidence", 0.0)) * 100.0)
            return f"High stress detected. Current emotion appears {emotion} at {confidence} percent confidence."

        if alert_type == "yawning":
            fatigue_score = self._clamp_percent(context.get("fatigue_score", 0))
            return f"Yawning detected. Fatigue score is now {fatigue_score}. Take a break if needed."

        return config.VOICE_ALERTS.get(alert_type, "Alert triggered.")
    
    def trigger_alert_voice(self, alert_type, force=False, context=None, message=None):
        """
        Trigger voice alert
        
        Args:
            alert_type (str): Type of alert
            force (bool): Force alert without cooldown
        """
        import time

        if not config.VOICE_ENABLED:
            return None

        allowed_alert_types = set(getattr(config, "VOICE_FEEDBACK_ALERT_TYPES", {"drowsiness", "phone"}))
        if alert_type not in allowed_alert_types:
            return None

        spoken_message = message or self.build_alert_message(alert_type, context=context)
        current_time = time.time()
        
        # Check cooldown
        if not force:
            if alert_type in self.alert_cooldowns:
                cooldown = getattr(config, "VOICE_FEEDBACK_COOLDOWN", config.ALERT_COOLDOWN_DURATION)
                if current_time - self.alert_cooldowns[alert_type] < cooldown:
                    if self.last_feedback == spoken_message and self.last_feedback_type == alert_type:
                        return None
        
        # Trigger alert
        self.voice_assistant.speak_async(spoken_message)
        
        # Update cooldown
        self.alert_cooldowns[alert_type] = current_time
        self.last_feedback = spoken_message
        self.last_feedback_type = alert_type
        self.last_feedback_time = current_time
        return spoken_message

    def get_last_feedback(self):
        """Return the most recent spoken voice feedback."""
        return self.last_feedback
    
    def shutdown(self):
        """Shutdown voice alerts"""
        self.voice_assistant.shutdown()
