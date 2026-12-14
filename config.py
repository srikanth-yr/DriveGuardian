"""
Configuration file for AI Driver Safety System
"""
import os
from datetime import datetime

# ==================== SYSTEM CONFIG ====================
DEBUG_MODE = True
LOG_LEVEL = "INFO"
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ==================== CAMERA CONFIG ====================
CAMERA_ID = 0  # Default webcam
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
FRAME_SKIP = 1  # Process every nth frame

# ==================== MODEL PATHS ====================
FACE_LANDMARK_MODEL = os.path.join(PROJECT_ROOT, "models", "shape_predictor_68_face_landmarks.dat")
YOLO_MODEL = os.path.join(PROJECT_ROOT, "models", "yolov8n.pt")
EMOTION_MODEL = os.path.join(PROJECT_ROOT, "models", "emotion_model.h5")

# ==================== EYE DETECTION CONFIG ====================
EYE_ASPECT_RATIO_THRESHOLD = 0.2
EYE_ASPECT_RATIO_FRAMES = 30  # Number of consecutive frames to trigger drowsiness
EYE_CLOSURE_DURATION = 2.0  # Seconds
BLINK_THRESHOLD_FRAMES = 5  # Minimum frames for blink detection
EYE_SMOOTHING_FACTOR = 0.35
EYE_BASELINE_FRAMES = 90
EYE_CLOSED_RATIO_FACTOR = 0.75
MIN_EYE_THRESHOLD = 0.16
MAX_EYE_THRESHOLD = 0.28

# ==================== YAWNING CONFIG ====================
MOUTH_ASPECT_RATIO_THRESHOLD = 0.6
YAWN_DURATION_FRAMES = 15
YAWN_FREQUENCY_THRESHOLD = 3  # Yawns per 5 minutes
MOUTH_SMOOTHING_FACTOR = 0.30
MOUTH_BASELINE_FRAMES = 90
MOUTH_YAWN_RATIO_FACTOR = 1.9
MAX_MOUTH_THRESHOLD = 0.9

# ==================== HEAD TRACKING CONFIG ====================
HEAD_TILT_THRESHOLD = 25  # Degrees
HEAD_TURN_THRESHOLD = 40  # Degrees
LOOKING_AWAY_DURATION = 3.0  # Seconds

# ==================== FATIGUE SCORE CONFIG ====================
FATIGUE_SCORE_MAX = 100
DROWSINESS_INCREMENT = 5
YAWNING_INCREMENT = 3
HEAD_TILT_INCREMENT = 2
PHONE_DETECTION_INCREMENT = 8
STRESS_INCREMENT = 4
FATIGUE_DECREMENT = 1  # Per second of alertness
FATIGUE_HISTORY_SECONDS = 10
FATIGUE_RISE_ALPHA = 0.28
FATIGUE_FALL_ALPHA = 0.16
FATIGUE_BLINK_GRACE_SECONDS = 20

# Fatigue level thresholds
FATIGUE_LEVELS = {
    "ALERT": (0, 25),
    "TIRED": (25, 50),
    "DROWSY": (50, 75),
    "CRITICAL": (75, 100)
}

# ==================== EMOTION DETECTION CONFIG ====================
EMOTION_THRESHOLD = 0.6
EMOTIONS_TO_DETECT = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
STRESS_EMOTIONS = ["angry", "fear", "sad"]
EMOTION_DEEPFACE_ENABLED = True
EMOTION_ANALYZE_INTERVAL_FRAMES = 12
EMOTION_FACE_MARGIN_RATIO = 0.18
EMOTION_MAX_FACE_SIZE = 320
EMOTION_RESULT_TTL_SECONDS = 3.0
EMOTION_HISTORY_LENGTH = 30
EMOTION_SMOOTHING_ALPHA = 0.35
EMOTION_MIN_CONFIDENCE = 0.34
STRESS_HIGH_EMOTIONS = ["angry", "fear"]
STRESS_MEDIUM_EMOTIONS = ["sad", "disgust", "surprise"]
STRESS_HIGH_CONFIDENCE = 0.62
STRESS_MEDIUM_CONFIDENCE = 0.46
STRESS_HISTORY_LENGTH = 30
STRESS_HIGH_RATIO = 0.55
STRESS_MEDIUM_RATIO = 0.28

# ==================== PHONE DETECTION CONFIG ====================
PHONE_CONFIDENCE_THRESHOLD = 0.30
PHONE_DETECTION_FRAMES = 2
PHONE_ALERT_COOLDOWN = 5  # Seconds
PHONE_DETECTION_INTERVAL_FRAMES = 3
PHONE_ACTIVE_DETECTION_INTERVAL_FRAMES = 2
PHONE_ADAPTIVE_THROTTLE = True
PHONE_TARGET_MIN_FPS = 18
PHONE_MAX_ADAPTIVE_INTERVAL_FRAMES = 4

# --- Multi-scale inference ---
PHONE_PRIMARY_IMGSZ = 416         # Primary YOLO input resolution
PHONE_SECONDARY_IMGSZ = 320       # Secondary pass for nearby / small phones
PHONE_DRIVER_CROP_IMGSZ = 512     # Focused driver-zone pass for hand-held phones
PHONE_ENABLE_DRIVER_CROP_YOLO = False
PHONE_ENABLE_FACE_CONTEXT_YOLO = False
PHONE_ENABLE_SECONDARY_PASS = False

# --- Temporal smoothing ---
PHONE_EMA_ALPHA = 0.48            # Exponential moving average weight (0-1, higher = more reactive)
PHONE_HISTORY_LENGTH = 12         # Sliding window length in frames

# --- Hysteresis thresholds (reduces flicker) ---
PHONE_HYSTERESIS_ON = 0.28        # Weighted-window score to START detection
PHONE_HYSTERESIS_OFF = 0.14       # Weighted-window score to STOP detection

# --- Fast lock-on for strong hits ---
PHONE_IMMEDIATE_PRIMARY_CONF = 0.42
PHONE_IMMEDIATE_SECONDARY_CONF = 0.50

# --- IoU tracking ---
PHONE_IOU_TRACK_THRESH = 0.30     # IoU threshold for temporal bbox tracking

# --- Expanded class detection ---
PHONE_DETECT_REMOTE_CLASS = True
PHONE_REMOTE_CONF_PENALTY = 0.15

# --- Spatial ROI filtering ---
PHONE_ROI_TOP_FRACTION = 0.12
PHONE_MIN_BOX_AREA_FRAC = 0.0005
PHONE_MAX_BOX_AREA_FRAC = 0.35
PHONE_DRIVER_CROP_X_MARGIN = 0.16
PHONE_DRIVER_CROP_TOP = 0.10
PHONE_DRIVER_CROP_BOTTOM = 1.00
PHONE_FACE_CONTEXT_IMGSZ = 512
PHONE_FACE_CONTEXT_X_PADDING = 0.90
PHONE_FACE_CONTEXT_TOP_PADDING = 0.35
PHONE_FACE_CONTEXT_BOTTOM_EXTEND = 2.60
PHONE_HEURISTIC_MAX_WIDTH = 320
PHONE_HEURISTIC_MIN_CONFIDENCE = 0.34
PHONE_HEURISTIC_MIN_SATURATION = 55
PHONE_HEURISTIC_DARK_VALUE_MAX = 95
PHONE_HEURISTIC_MIN_EDGE_DENSITY = 0.03
PHONE_HEURISTIC_MAX_SKIN_RATIO = 0.45

# --- Preprocessing ---
PHONE_LOW_LIGHT_ENHANCE = True
PHONE_LOW_LIGHT_THRESHOLD = 80

# --- Continuous usage escalation ---
PHONE_CONTINUOUS_USAGE_FRAMES = 90  # Frames (~3s @30fps) to trigger continuous-usage warning

# ==================== ALARM CONFIG ====================
ALARM_SOUND_PATH = os.path.join(PROJECT_ROOT, "sounds", "alarm.wav")
WARNING_SOUND_PATH = os.path.join(PROJECT_ROOT, "sounds", "warning.wav")
ALARM_DURATION = 3000  # Milliseconds

# ==================== VOICE ALERT CONFIG ====================
VOICE_ENABLED = True
VOICE_SPEED = 150  # Words per minute
VOICE_VOLUME = 1.0
VOICE_FEEDBACK_COOLDOWN = 6  # Seconds between repeated spoken alerts
VOICE_DROWSINESS_MAX_ALERTNESS = 35
VOICE_MIN_EYE_CLOSURE_SECONDS = 1.0
VOICE_STRESS_MIN_CONFIDENCE = 0.55
VOICE_PHONE_MIN_CONFIDENCE = 0.30
VOICE_FEEDBACK_ALERT_TYPES = {"drowsiness", "phone"}

VOICE_ALERTS = {
    "drowsiness": "Drowsiness detected. Please stay alert.",
    "yawning": "Yawning detected. Take a break if needed.",
    "phone": "Stop using phone. Keep your eyes on the road.",
    "stress": "High stress detected. Please calm down.",
    "critical": "Critical fatigue level. Pull over immediately.",
    "safe": "Good condition. Stay safe."
}

# ==================== EMERGENCY ALERT CONFIG ====================
EMERGENCY_THRESHOLD = 80  # Fatigue score threshold
EMERGENCY_UNRESPONSIVE_DURATION = 10  # Seconds
EMERGENCY_SMS_ENABLED = False  # For future SMS integration
EMERGENCY_GPS_ENABLED = False  # For future GPS integration

# ==================== LOGGING CONFIG ====================
LOG_DIR = os.path.join(PROJECT_ROOT, "data", "logs")
SCREENSHOT_DIR = os.path.join(PROJECT_ROOT, "data", "screenshots")
RECORDING_DIR = os.path.join(PROJECT_ROOT, "data", "recordings")

# Log file names
FATIGUE_LOG_FILE = os.path.join(LOG_DIR, f"fatigue_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
ALERT_LOG_FILE = os.path.join(LOG_DIR, f"alert_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
EMOTION_LOG_FILE = os.path.join(LOG_DIR, f"emotion_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
PHONE_DETECTION_LOG_FILE = os.path.join(LOG_DIR, f"phone_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")

# ==================== FLASK CONFIG ====================
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
FLASK_DEBUG = True
SECRET_KEY = "driver-safety-system-secret-key-2024"

# ==================== RECORDING CONFIG ====================
RECORD_VIDEO = False
RECORD_FPS = 20
RECORD_CODEC = "mp4v"

# ==================== UI CONFIG ====================
DISPLAY_METRICS = True
DISPLAY_FPS = True
DISPLAY_FATIGUE_SCORE = True
WINDOW_NAME = "AI Driver Safety Monitoring System"

# ==================== PROCESSING THRESHOLDS ====================
CONFIDENCE_THRESHOLD = 0.6
MIN_FACE_SIZE = (50, 50)  # Minimum face detection size
FACE_DETECTION_CONFIDENCE = 0.65
FACE_TRACKING_CONFIDENCE = 0.65
LANDMARK_SMOOTHING_FACTOR = 0.45

# ==================== ALERT COOLDOWN ====================
ALERT_COOLDOWN_DURATION = 5  # Seconds between alerts for same type

# ==================== PERFORMANCE CONFIG ====================
USE_GPU = True  # Use CUDA if available
NUM_THREADS = 4
BATCH_SIZE = 1

# Create necessary directories if they don't exist
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(SCREENSHOT_DIR, exist_ok=True)
os.makedirs(RECORDING_DIR, exist_ok=True)
os.makedirs(os.path.join(PROJECT_ROOT, "outputs", "screenshots"), exist_ok=True)
os.makedirs(os.path.join(PROJECT_ROOT, "outputs", "reports"), exist_ok=True)
os.makedirs(os.path.join(PROJECT_ROOT, "outputs", "graphs"), exist_ok=True)
