"""
AI Driver Safety System modules package.

The package intentionally avoids eager submodule imports so optional
dependencies do not break unrelated imports at startup.
"""

__version__ = "1.0.0"
__author__ = "AI Safety Team"

__all__ = [
    "CameraHandler",
    "FaceDetector",
    "EyeDetector",
    "YawnDetector",
    "HeadTracker",
    "FatigueScoreCalculator",
    "AlarmSystem",
    "VoiceAssistant",
    "PhoneDetector",
    "EmotionDetector",
    "EmergencyAlertSystem",
]
