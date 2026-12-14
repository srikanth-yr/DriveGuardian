"""
Utility functions for the AI Driver Safety System
"""
import os
import csv
import cv2
import numpy as np
from datetime import datetime
import config
import logging

# Setup logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_timestamp():
    """Get current timestamp"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_timestamp_filename():
    """Get timestamp for filename"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir_exists(directory):
    """Ensure directory exists"""
    os.makedirs(directory, exist_ok=True)


def log_to_csv(file_path, data):
    """
    Log data to CSV file
    
    Args:
        file_path (str): Path to CSV file
        data (dict): Data to log
    """
    ensure_dir_exists(os.path.dirname(file_path))
    
    try:
        file_exists = os.path.isfile(file_path)
        with open(file_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=data.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(data)
    except Exception as e:
        logger.error(f"Error logging to CSV: {e}")


def save_screenshot(frame, alert_type="general"):
    """
    Save screenshot to file
    
    Args:
        frame: OpenCV frame
        alert_type (str): Type of alert
    """
    try:
        timestamp = get_timestamp_filename()
        filename = f"{alert_type}_{timestamp}.jpg"
        filepath = os.path.join(config.SCREENSHOT_DIR, filename)
        cv2.imwrite(filepath, frame)
        logger.info(f"Screenshot saved: {filepath}")
        return filepath
    except Exception as e:
        logger.error(f"Error saving screenshot: {e}")
        return None


def draw_text(frame, text, position, font_size=0.7, color=(0, 255, 0), thickness=2):
    """
    Draw text on frame
    
    Args:
        frame: OpenCV frame
        text (str): Text to draw
        position (tuple): (x, y) position
        font_size (float): Font size
        color (tuple): BGR color
        thickness (int): Text thickness
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, text, position, font, font_size, color, thickness)


def draw_box(frame, x, y, w, h, color=(0, 255, 0), thickness=2):
    """
    Draw bounding box on frame
    
    Args:
        frame: OpenCV frame
        x, y: Top-left corner
        w, h: Width and height
        color (tuple): BGR color
        thickness (int): Box thickness
    """
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)


def draw_circle(frame, center, radius, color=(0, 255, 0), thickness=-1):
    """
    Draw circle on frame
    
    Args:
        frame: OpenCV frame
        center (tuple): (x, y) center
        radius (int): Circle radius
        color (tuple): BGR color
        thickness (int): -1 for filled
    """
    cv2.circle(frame, center, radius, color, thickness)


def resize_frame(frame, width=None, height=None):
    """
    Resize frame maintaining aspect ratio
    
    Args:
        frame: OpenCV frame
        width (int): Target width
        height (int): Target height
    
    Returns:
        Resized frame
    """
    (h, w) = frame.shape[:2]
    
    if width is None and height is None:
        return frame
    
    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))
    
    return cv2.resize(frame, dim, interpolation=cv2.INTER_AREA)


def calculate_distance(point1, point2):
    """Calculate Euclidean distance between two points"""
    return np.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)


def calculate_angle(point1, point2, point3):
    """
    Calculate angle between three points
    
    Args:
        point1, point2, point3: Points in (x, y) format
    
    Returns:
        Angle in degrees
    """
    a = np.array(point1)
    b = np.array(point2)
    c = np.array(point3)
    
    ba = a - b
    bc = c - b
    
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return np.degrees(angle)


def get_fps(frame_count, start_time):
    """Calculate FPS"""
    elapsed_time = datetime.now() - start_time
    if elapsed_time.total_seconds() > 0:
        return frame_count / elapsed_time.total_seconds()
    return 0


def create_dashboard_data():
    """Create initial dashboard data structure"""
    return {
        "timestamp": get_timestamp(),
        "fatigue_score": 0,
        "drowsiness": False,
        "yawning": False,
        "head_tilt": False,
        "phone_detected": False,
        "emotion": "neutral",
        "stress_level": "low",
        "alertness": 100,
        "blink_rate": 0,
        "alert_type": None,
        "fatigue_level": "ALERT"
    }


def convert_frame_to_base64(frame):
    """Convert OpenCV frame to base64 for web transmission"""
    import base64
    _, buffer = cv2.imencode('.jpg', frame)
    return base64.b64encode(buffer).decode()


def get_emotion_color(emotion):
    """Get color based on emotion for visualization"""
    emotion_colors = {
        "angry": (0, 0, 255),      # Red
        "disgust": (255, 0, 0),    # Blue
        "fear": (255, 127, 0),     # Cyan
        "happy": (0, 255, 0),      # Green
        "neutral": (0, 255, 255),  # Yellow
        "sad": (255, 0, 255),      # Magenta
        "surprise": (127, 255, 0)  # Lime
    }
    return emotion_colors.get(emotion, (255, 255, 255))


def get_fatigue_color(fatigue_score):
    """Get color based on fatigue score"""
    if fatigue_score < 25:
        return (0, 255, 0)  # Green - Alert
    elif fatigue_score < 50:
        return (0, 255, 255)  # Yellow - Tired
    elif fatigue_score < 75:
        return (0, 165, 255)  # Orange - Drowsy
    else:
        return (0, 0, 255)  # Red - Critical


def get_fatigue_label(fatigue_score):
    """Get fatigue level label"""
    if fatigue_score < 25:
        return "ALERT"
    elif fatigue_score < 50:
        return "TIRED"
    elif fatigue_score < 75:
        return "DROWSY"
    else:
        return "CRITICAL"


def log_event(event_type, details):
    """
    Log event to appropriate CSV file
    
    Args:
        event_type (str): Type of event (fatigue, alert, emotion, phone)
        details (dict): Event details
    """
    details["timestamp"] = get_timestamp()
    
    if event_type == "fatigue":
        log_to_csv(config.FATIGUE_LOG_FILE, details)
    elif event_type == "alert":
        log_to_csv(config.ALERT_LOG_FILE, details)
    elif event_type == "emotion":
        log_to_csv(config.EMOTION_LOG_FILE, details)
    elif event_type == "phone":
        log_to_csv(config.PHONE_DETECTION_LOG_FILE, details)


def normalize_landmarks(landmarks, face_rect):
    """
    Normalize landmarks relative to face bounding box
    
    Args:
        landmarks: Dlib landmarks object
        face_rect: Dlib rectangle object
    
    Returns:
        Normalized landmarks as numpy array
    """
    normalized = []
    width = face_rect.right() - face_rect.left()
    height = face_rect.bottom() - face_rect.top()
    
    for point in landmarks.parts():
        x = (point.x - face_rect.left()) / width
        y = (point.y - face_rect.top()) / height
        normalized.append([x, y])
    
    return np.array(normalized)


def apply_gaussian_blur(frame, kernel_size=5):
    """Apply Gaussian blur to frame"""
    return cv2.GaussianBlur(frame, (kernel_size, kernel_size), 0)


def apply_contrast_enhancement(frame, alpha=1.2, beta=30):
    """Apply contrast enhancement to frame"""
    return cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)
