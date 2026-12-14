"""
Eye detection and blink detection using Eye Aspect Ratio
"""
import cv2
import numpy as np
import config
import logging
from modules.utils import calculate_distance
from modules.calibration import get_calibrated_value, load_calibration_profile

logger = logging.getLogger(__name__)

# Landmark indices for left and right eyes
LEFT_EYE = [36, 37, 38, 39, 40, 41]
RIGHT_EYE = [42, 43, 44, 45, 46, 47]


class EyeDetector:
    """Detects eye blinks and drowsiness using Eye Aspect Ratio"""
    
    def __init__(self):
        """Initialize eye detector"""
        calibration = load_calibration_profile()
        self.blink_counter = 0
        self.blink_frames = 0
        self.blink_rate = 0
        self.total_blinks = 0
        self.drowsy_frames = 0
        self.is_drowsy = False
        self.eye_aspect_ratio = 0
        self.smoothed_eye_aspect_ratio = 0
        self.eye_threshold = float(get_calibrated_value(
            calibration,
            "eye_threshold",
            config.EYE_ASPECT_RATIO_THRESHOLD
        ))
        self.open_eye_reference = get_calibrated_value(calibration, "open_eye_reference", None)
        self.eye_reference_samples = []
    
    def calculate_eye_aspect_ratio(self, eye_landmarks):
        """
        Calculate eye aspect ratio for given eye landmarks
        
        Args:
            eye_landmarks: Numpy array of 6 eye landmark points
        
        Returns:
            Eye aspect ratio (float)
        """
        # Compute distances between points
        # Eye landmarks order: inner corner, upper1, upper2, outer corner, lower2, lower1
        
        # Vertical distances
        A = calculate_distance(eye_landmarks[1], eye_landmarks[5])
        B = calculate_distance(eye_landmarks[2], eye_landmarks[4])
        
        # Horizontal distance
        C = calculate_distance(eye_landmarks[0], eye_landmarks[3])
        
        # Eye aspect ratio
        ear = (A + B) / (2.0 * C + 1e-6)
        
        return ear

    def _smooth_ear(self, ear):
        """Reduce frame-to-frame EAR jitter."""
        if self.smoothed_eye_aspect_ratio == 0:
            self.smoothed_eye_aspect_ratio = ear
        else:
            alpha = config.EYE_SMOOTHING_FACTOR
            self.smoothed_eye_aspect_ratio = (
                (1.0 - alpha) * self.smoothed_eye_aspect_ratio
            ) + (alpha * ear)

        self.eye_aspect_ratio = self.smoothed_eye_aspect_ratio
        return self.smoothed_eye_aspect_ratio

    def _update_eye_reference(self, ear):
        """Adapt the closed-eye threshold to the current driver's baseline."""
        if ear <= 0:
            return

        if len(self.eye_reference_samples) < config.EYE_BASELINE_FRAMES:
            if ear > self.eye_threshold * 1.05:
                self.eye_reference_samples.append(ear)
        elif self.open_eye_reference is not None and ear > self.eye_threshold * 1.10:
            self.open_eye_reference = (0.98 * self.open_eye_reference) + (0.02 * ear)

        if self.eye_reference_samples:
            self.open_eye_reference = float(np.median(self.eye_reference_samples))
            self.eye_threshold = float(np.clip(
                self.open_eye_reference * config.EYE_CLOSED_RATIO_FACTOR,
                config.MIN_EYE_THRESHOLD,
                config.MAX_EYE_THRESHOLD
            ))

    def process_eyes(self, left_ear, right_ear):
        """Update blink and drowsiness state using calibrated EAR values."""
        avg_ear = (left_ear + right_ear) / 2.0
        smoothed_ear = self._smooth_ear(avg_ear)
        self._update_eye_reference(smoothed_ear)
        blink_detected = self.detect_blink(smoothed_ear, threshold=self.eye_threshold)
        drowsy = self.detect_drowsiness(smoothed_ear, threshold=self.eye_threshold)

        return {
            "avg_ear": smoothed_ear,
            "blink_detected": blink_detected,
            "drowsy": drowsy,
            "threshold": self.eye_threshold
        }
    
    def detect_blink(self, ear, threshold=None):
        """
        Detect eye blink
        
        Args:
            ear (float): Eye aspect ratio
        
        Returns:
            True if blink detected
        """
        if threshold is None:
            threshold = self.eye_threshold

        if ear < threshold:
            self.blink_counter += 1
        else:
            if self.blink_counter >= config.BLINK_THRESHOLD_FRAMES:
                self.blink_frames += 1
                self.total_blinks += 1
                self.blink_counter = 0
                return True
            self.blink_counter = 0
        
        return False
    
    def detect_drowsiness(self, left_ear, right_ear=None, threshold=None):
        """
        Detect drowsiness based on eye aspect ratio
        
        Args:
            left_ear (float): Left eye aspect ratio
            right_ear (float): Right eye aspect ratio
        
        Returns:
            True if drowsy
        """
        if right_ear is None:
            avg_ear = left_ear
        else:
            avg_ear = (left_ear + right_ear) / 2.0

        if threshold is None:
            threshold = self.eye_threshold
        
        if avg_ear < threshold:
            self.drowsy_frames += 1
        else:
            self.drowsy_frames = max(0, self.drowsy_frames - 1)
        
        # Check if drowsy frames exceed threshold
        if self.drowsy_frames >= config.EYE_ASPECT_RATIO_FRAMES:
            self.is_drowsy = True
            return True
        else:
            self.is_drowsy = False
            return False
    
    def reset_drowsy_counter(self):
        """Reset drowsy counter when eyes open"""
        self.drowsy_frames = 0
        self.is_drowsy = False
    
    def get_blink_rate(self, total_frames, fps):
        """
        Calculate blink rate (blinks per minute)
        
        Args:
            total_frames (int): Total frames processed
            fps (int): Frames per second
        
        Returns:
            Blink rate (blinks per minute)
        """
        if fps <= 0 or total_frames <= 0:
            return 0
        
        minutes = total_frames / (fps * 60)
        if minutes > 0:
            return self.total_blinks / minutes
        return 0
    
    def get_alertness(self, max_drowsy_frames=config.EYE_ASPECT_RATIO_FRAMES):
        """
        Calculate alertness percentage
        
        Args:
            max_drowsy_frames (int): Maximum drowsy frames threshold
        
        Returns:
            Alertness percentage (0-100)
        """
        alertness = max(0, 100 - (self.drowsy_frames / max_drowsy_frames * 100))
        return int(alertness)
    
    def reset(self):
        """Reset all counters"""
        self.blink_counter = 0
        self.blink_frames = 0
        self.drowsy_frames = 0
        self.is_drowsy = False
        self.total_blinks = 0
        self.smoothed_eye_aspect_ratio = 0
        self.eye_threshold = config.EYE_ASPECT_RATIO_THRESHOLD
        self.open_eye_reference = None
        self.eye_reference_samples = []


class EyeRegionAnalyzer:
    """Analyzes eye regions for detailed information"""
    
    @staticmethod
    def extract_eye_region(frame, landmarks, eye_indices):
        """
        Extract eye region from frame
        
        Args:
            frame: OpenCV frame
            landmarks: Numpy array of face landmarks
            eye_indices: List of landmark indices for eye
        
        Returns:
            Tuple of (eye_region, region_coords)
        """
        if landmarks is None:
            return None, None
        
        eye_points = landmarks[eye_indices]
        x = eye_points[:, 0]
        y = eye_points[:, 1]
        
        x_min, x_max = x.min(), x.max()
        y_min, y_max = y.min(), y.max()
        
        # Add padding
        padding = 10
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(frame.shape[1], x_max + padding)
        y_max = min(frame.shape[0], y_max + padding)
        
        eye_region = frame[y_min:y_max, x_min:x_max]
        
        return eye_region, (x_min, y_min, x_max, y_max)
    
    @staticmethod
    def is_eye_open(eye_region, threshold=30):
        """
        Determine if eye is open based on eye region
        
        Args:
            eye_region: Eye region from frame
            threshold (int): Pixel intensity threshold
        
        Returns:
            True if eye appears open
        """
        if eye_region is None or eye_region.size == 0:
            return False
        
        gray = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
        
        # Count dark pixels (pupil/iris area)
        dark_pixels = np.sum(thresh == 255)
        total_pixels = thresh.shape[0] * thresh.shape[1]
        
        dark_ratio = dark_pixels / (total_pixels + 1e-6)
        
        return dark_ratio > 0.01  # Threshold for eye open
    
    @staticmethod
    def detect_eye_gaze_direction(eye_region):
        """
        Detect eye gaze direction
        
        Args:
            eye_region: Eye region from frame
        
        Returns:
            Direction string ('left', 'right', 'center')
        """
        if eye_region is None or eye_region.size == 0:
            return 'center'
        
        gray = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY_INV)
        
        h, w = thresh.shape
        left_half = thresh[:, :w//2].sum()
        right_half = thresh[:, w//2:].sum()
        
        if left_half > right_half * 1.2:
            return 'left'
        elif right_half > left_half * 1.2:
            return 'right'
        else:
            return 'center'
    
    @staticmethod
    def calculate_pupil_center(eye_region):
        """
        Calculate pupil center coordinates
        
        Args:
            eye_region: Eye region from frame
        
        Returns:
            Tuple of (x, y) coordinates or None
        """
        if eye_region is None or eye_region.size == 0:
            return None
        
        gray = cv2.cvtColor(eye_region, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY_INV)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) > 0:
            # Find largest contour (pupil)
            cnt = max(contours, key=cv2.contourArea)
            M = cv2.moments(cnt)
            
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                return (cx, cy)
        
        return None
