"""
Head tracking and pose estimation
"""
import cv2
import numpy as np
import config
import logging
from modules.utils import calculate_angle, calculate_distance
from modules.calibration import get_calibrated_value, load_calibration_profile

logger = logging.getLogger(__name__)

# Landmark indices for head pose estimation
NOSE = 30
LEFT_EYE_CENTER = 36
RIGHT_EYE_CENTER = 45
LEFT_MOUTH_CORNER = 48
RIGHT_MOUTH_CORNER = 54
CHIN = 8


class HeadTracker:
    """Tracks head position and detects abnormal head tilt/nodding"""
    
    def __init__(self):
        """Initialize head tracker"""
        calibration = load_calibration_profile()
        self.head_position = None
        self.head_tilt = 0
        self.head_turn = 0
        self.nodding_counter = 0
        self.looking_away_counter = 0
        self.is_looking_away = False
        self.tilt_detected = False
        self.nod_detected = False
        self.prev_y = None
        self.head_tilt_threshold = float(get_calibrated_value(
            calibration,
            "head_tilt_threshold",
            config.HEAD_TILT_THRESHOLD
        ))
        self.head_turn_threshold = float(get_calibrated_value(
            calibration,
            "head_turn_threshold",
            config.HEAD_TURN_THRESHOLD
        ))
    
    def estimate_head_pose(self, landmarks, frame_shape):
        """
        Estimate head pose angles
        
        Args:
            landmarks: Numpy array of landmarks
            frame_shape: Shape of frame
        
        Returns:
            Dictionary with yaw, pitch, roll angles
        """
        if landmarks is None or len(landmarks) < 68:
            return None
        
        # 3D model points
        model_points = np.array([
            (0.0, 0.0, 0.0),           # Nose tip
            (0.0, -330.0, -65.0),      # Chin
            (-225.0, 170.0, -135.0),   # Left eye
            (225.0, 170.0, -135.0),    # Right eye
            (-150.0, -150.0, -125.0),  # Left mouth corner
            (150.0, -150.0, -125.0)    # Right mouth corner
        ], dtype=np.float32)
        
        # 2D image points
        image_points = np.array([
            landmarks[NOSE],
            landmarks[CHIN],
            landmarks[LEFT_EYE_CENTER],
            landmarks[RIGHT_EYE_CENTER],
            landmarks[LEFT_MOUTH_CORNER],
            landmarks[RIGHT_MOUTH_CORNER]
        ], dtype=np.float32)
        
        # Camera matrix
        focal_length = frame_shape[1]
        center = (frame_shape[1] / 2, frame_shape[0] / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float32)
        
        dist_coeffs = np.zeros((4, 1))
        
        try:
            success, rotation_vec, translation_vec = cv2.solvePnP(
                model_points, image_points, camera_matrix, dist_coeffs
            )
            
            if success:
                rotation_mat, _ = cv2.Rodrigues(rotation_vec)
                euler_angles = self._rotation_matrix_to_euler_angles(rotation_mat)
                
                return {
                    "yaw": euler_angles[0],
                    "pitch": euler_angles[1],
                    "roll": euler_angles[2]
                }
        except Exception as e:
            logger.debug(f"Error in head pose estimation: {e}")
        
        return None
    
    @staticmethod
    def _rotation_matrix_to_euler_angles(rotation_matrix):
        """Convert rotation matrix to Euler angles"""
        sy = np.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
        
        singular = sy < 1e-6
        
        if not singular:
            x = np.arctan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
            y = np.arctan2(-rotation_matrix[2, 0], sy)
            z = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
        else:
            x = np.arctan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
            y = np.arctan2(-rotation_matrix[2, 0], sy)
            z = 0
        
        return np.array([np.degrees(x), np.degrees(y), np.degrees(z)])
    
    def detect_head_tilt(self, head_pose):
        """
        Detect abnormal head tilt
        
        Args:
            head_pose: Dictionary with yaw, pitch, roll
        
        Returns:
            True if head tilt detected
        """
        if head_pose is None:
            return False
        
        roll = abs(head_pose['roll'])
        
        if roll > self.head_tilt_threshold:
            self.tilt_detected = True
            self.head_tilt = roll
            return True
        else:
            self.tilt_detected = False
            self.head_tilt = roll
            return False
    
    def detect_head_turn(self, head_pose):
        """
        Detect head turning away
        
        Args:
            head_pose: Dictionary with yaw, pitch, roll
        
        Returns:
            True if head turn detected
        """
        if head_pose is None:
            return False
        
        yaw = abs(head_pose['yaw'])
        
        if yaw > self.head_turn_threshold:
            self.looking_away_counter += 1
            
            if self.looking_away_counter > 30:  # ~1 second at 30fps
                self.is_looking_away = True
                return True
        else:
            self.looking_away_counter = max(0, self.looking_away_counter - 1)
            self.is_looking_away = False
        
        self.head_turn = yaw
        return False
    
    def detect_nodding(self, landmarks):
        """
        Detect head nodding
        
        Args:
            landmarks: Numpy array of landmarks
        
        Returns:
            True if nodding detected
        """
        if landmarks is None or len(landmarks) < 68:
            return False
        
        # Get nose tip y-coordinate
        nose_y = landmarks[NOSE][1]
        
        if self.prev_y is not None:
            y_diff = abs(nose_y - self.prev_y)
            
            # Large downward movement
            if nose_y > self.prev_y and y_diff > 20:
                self.nodding_counter += 1
            elif nose_y < self.prev_y and self.nodding_counter > 0:
                self.nodding_counter -= 1
            
            if self.nodding_counter > 15:  # Detect nod
                self.nod_detected = True
                self.nodding_counter = 0
                self.prev_y = nose_y
                return True
        
        self.prev_y = nose_y
        self.nod_detected = False
        return False
    
    def is_looking_straight(self, head_pose, yaw_threshold=15):
        """
        Check if driver is looking straight
        
        Args:
            head_pose: Dictionary with head pose angles
            yaw_threshold: Maximum yaw angle
        
        Returns:
            True if looking straight
        """
        if head_pose is None:
            return False
        
        yaw = abs(head_pose['yaw'])
        return yaw < yaw_threshold
    
    def get_head_position_category(self, head_pose):
        """
        Get head position category
        
        Args:
            head_pose: Dictionary with head pose angles
        
        Returns:
            Position string ('forward', 'left', 'right', 'up', 'down')
        """
        if head_pose is None:
            return 'unknown'
        
        yaw = head_pose['yaw']
        pitch = head_pose['pitch']
        
        if abs(yaw) < 15 and abs(pitch) < 15:
            return 'forward'
        elif yaw < -15:
            return 'left'
        elif yaw > 15:
            return 'right'
        elif pitch < -15:
            return 'up'
        else:
            return 'down'
    
    def reset(self):
        """Reset all counters"""
        self.nodding_counter = 0
        self.looking_away_counter = 0
        self.is_looking_away = False
        self.tilt_detected = False
        self.nod_detected = False
        self.prev_y = None
