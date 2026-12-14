"""
Yawn detection using Mouth Aspect Ratio
"""
import numpy as np
import config
import logging
from modules.utils import calculate_distance
from modules.calibration import get_calibrated_value, load_calibration_profile

logger = logging.getLogger(__name__)

# Mouth landmark indices
MOUTH_INNER = [60, 61, 62, 63, 64, 65, 66, 67]
MOUTH_OUTER = [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59]


class YawnDetector:
    """Detects yawning using Mouth Aspect Ratio"""
    
    def __init__(self):
        """Initialize yawn detector"""
        calibration = load_calibration_profile()
        self.mouth_aspect_ratio = 0
        self.yawn_counter = 0
        self.yawn_frames = 0
        self.total_yawns = 0
        self.yawn_detected = False
        self.smoothed_mouth_aspect_ratio = 0
        self.mouth_threshold = float(get_calibrated_value(
            calibration,
            "mouth_threshold",
            config.MOUTH_ASPECT_RATIO_THRESHOLD
        ))
        self.closed_mouth_reference = get_calibrated_value(calibration, "closed_mouth_reference", None)
        self.mouth_reference_samples = []
    
    def calculate_mouth_aspect_ratio(self, mouth_landmarks):
        """
        Calculate mouth aspect ratio
        
        Args:
            mouth_landmarks: Numpy array of mouth landmark points
        
        Returns:
            Mouth aspect ratio (float)
        """
        if mouth_landmarks is None or len(mouth_landmarks) < 4:
            return 0

        if len(mouth_landmarks) >= 8:
            # Inner mouth landmarks:
            # [left, upper-left, upper-center, upper-right, right, lower-right, lower-center, lower-left]
            A = calculate_distance(mouth_landmarks[1], mouth_landmarks[7])
            B = calculate_distance(mouth_landmarks[2], mouth_landmarks[6])
            C = calculate_distance(mouth_landmarks[3], mouth_landmarks[5])
            D = calculate_distance(mouth_landmarks[0], mouth_landmarks[4])
        else:
            A = calculate_distance(mouth_landmarks[1], mouth_landmarks[-1])
            B = calculate_distance(mouth_landmarks[2], mouth_landmarks[-2])
            C = calculate_distance(mouth_landmarks[3], mouth_landmarks[-3])
            D = calculate_distance(mouth_landmarks[0], mouth_landmarks[len(mouth_landmarks) // 2])
        
        # Mouth aspect ratio
        mar = (A + B + C) / (3.0 * D + 1e-6)
        return mar

    def _smooth_mar(self, mar):
        """Reduce MAR jitter for more stable yawn detection."""
        if self.smoothed_mouth_aspect_ratio == 0:
            self.smoothed_mouth_aspect_ratio = mar
        else:
            alpha = config.MOUTH_SMOOTHING_FACTOR
            self.smoothed_mouth_aspect_ratio = (
                (1.0 - alpha) * self.smoothed_mouth_aspect_ratio
            ) + (alpha * mar)

        self.mouth_aspect_ratio = self.smoothed_mouth_aspect_ratio
        return self.smoothed_mouth_aspect_ratio

    def _update_mouth_reference(self, mar):
        """Adapt the yawn threshold to the user's natural mouth posture."""
        if mar <= 0:
            return

        if len(self.mouth_reference_samples) < config.MOUTH_BASELINE_FRAMES:
            if mar < self.mouth_threshold * 0.85:
                self.mouth_reference_samples.append(mar)
        elif self.closed_mouth_reference is not None and mar < self.mouth_threshold * 0.80:
            self.closed_mouth_reference = (0.98 * self.closed_mouth_reference) + (0.02 * mar)

        if self.mouth_reference_samples:
            self.closed_mouth_reference = float(np.median(self.mouth_reference_samples))
            self.mouth_threshold = float(np.clip(
                max(
                    config.MOUTH_ASPECT_RATIO_THRESHOLD,
                    self.closed_mouth_reference * config.MOUTH_YAWN_RATIO_FACTOR
                ),
                config.MOUTH_ASPECT_RATIO_THRESHOLD,
                config.MAX_MOUTH_THRESHOLD
            ))

    def process_mouth(self, mouth_landmarks):
        """Update yawn state using calibrated MAR values."""
        mar = self.calculate_mouth_aspect_ratio(mouth_landmarks)
        smoothed_mar = self._smooth_mar(mar)
        self._update_mouth_reference(smoothed_mar)
        yawn_detected = self.detect_yawn(smoothed_mar, threshold=self.mouth_threshold)

        return {
            "mar": smoothed_mar,
            "yawn_detected": yawn_detected,
            "threshold": self.mouth_threshold
        }
    
    def detect_yawn(self, mar, threshold=None):
        """
        Detect yawn based on mouth aspect ratio
        
        Args:
            mar (float): Mouth aspect ratio
        
        Returns:
            True if yawn detected
        """
        if threshold is None:
            threshold = self.mouth_threshold

        if mar > threshold:
            self.yawn_counter += 1
        else:
            if self.yawn_counter >= config.YAWN_DURATION_FRAMES:
                self.yawn_frames += 1
                self.total_yawns += 1
                self.yawn_detected = True
                self.yawn_counter = 0
                return True
            self.yawn_counter = 0
            self.yawn_detected = False
        
        return False
    
    def get_yawn_frequency(self, total_frames, fps):
        """
        Calculate yawn frequency (yawns per 5 minutes)
        
        Args:
            total_frames (int): Total frames processed
            fps (int): Frames per second
        
        Returns:
            Yawn frequency (yawns per 5 minutes)
        """
        if fps <= 0 or total_frames <= 0:
            return 0
        
        minutes = total_frames / (fps * 60)
        if minutes > 0:
            return (self.total_yawns / minutes) * 5
        return 0
    
    def is_mouth_open(self, mar, threshold=None):
        """
        Check if mouth is open
        
        Args:
            mar (float): Mouth aspect ratio
            threshold (float): Custom threshold
        
        Returns:
            True if mouth is open
        """
        if threshold is None:
            threshold = self.mouth_threshold * 0.8
        
        return mar > threshold
    
    def reset(self):
        """Reset all counters"""
        self.yawn_counter = 0
        self.yawn_frames = 0
        self.total_yawns = 0
        self.yawn_detected = False
        self.mouth_aspect_ratio = 0
        self.smoothed_mouth_aspect_ratio = 0
        self.mouth_threshold = config.MOUTH_ASPECT_RATIO_THRESHOLD
        self.closed_mouth_reference = None
        self.mouth_reference_samples = []


class MouthAnalyzer:
    """Analyzes mouth region for detailed information"""
    
    @staticmethod
    def extract_mouth_region(frame, landmarks, mouth_indices):
        """
        Extract mouth region from frame
        
        Args:
            frame: OpenCV frame
            landmarks: Numpy array of face landmarks
            mouth_indices: List of landmark indices for mouth
        
        Returns:
            Tuple of (mouth_region, region_coords)
        """
        if landmarks is None:
            return None, None
        
        mouth_points = landmarks[mouth_indices]
        x = mouth_points[:, 0]
        y = mouth_points[:, 1]
        
        x_min, x_max = x.min(), x.max()
        y_min, y_max = y.min(), y.max()
        
        # Add padding
        padding = 10
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(frame.shape[1], x_max + padding)
        y_max = min(frame.shape[0], y_max + padding)
        
        mouth_region = frame[y_min:y_max, x_min:x_max]
        
        return mouth_region, (x_min, y_min, x_max, y_max)
    
    @staticmethod
    def calculate_mouth_width_height(mouth_landmarks):
        """
        Calculate width and height of mouth
        
        Args:
            mouth_landmarks: Numpy array of mouth landmarks
        
        Returns:
            Tuple of (width, height)
        """
        if mouth_landmarks is None or len(mouth_landmarks) < 2:
            return 0, 0
        
        x = mouth_landmarks[:, 0]
        y = mouth_landmarks[:, 1]
        
        width = x.max() - x.min()
        height = y.max() - y.min()
        
        return width, height
    
    @staticmethod
    def calculate_mouth_opening_percentage(mar, max_mar=2.0):
        """
        Calculate mouth opening as percentage
        
        Args:
            mar (float): Mouth aspect ratio
            max_mar (float): Maximum MAR value for 100%
        
        Returns:
            Opening percentage (0-100)
        """
        percentage = min(100, (mar / max_mar) * 100)
        return max(0, percentage)
