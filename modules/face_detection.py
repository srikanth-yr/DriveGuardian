"""
Face detection and landmark extraction using MediaPipe
"""
import os
import importlib
import cv2
import numpy as np
import config
import logging

matplotlib_cache_dir = os.path.join(config.PROJECT_ROOT, "data", "matplotlib")
os.makedirs(matplotlib_cache_dir, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", matplotlib_cache_dir)

logger = logging.getLogger(__name__)

_MEDIAPIPE_SENTINEL = object()
_mediapipe_module = _MEDIAPIPE_SENTINEL


MEDIAPIPE_68_MAP = {
    "jaw": [234, 93, 132, 58, 172, 136, 150, 149, 152, 377, 400, 378, 379, 365, 397, 288, 361],
    "left_brow": [70, 63, 105, 66, 107],
    "right_brow": [336, 296, 334, 293, 300],
    "nose": [168, 197, 195, 5, 4, 45, 220, 275, 440],
    "left_eye": [33, 160, 158, 133, 153, 144],
    "right_eye": [362, 385, 387, 263, 373, 380],
    "mouth_outer": [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91],
    "mouth_inner": [78, 81, 13, 311, 308, 402, 14, 178],
}


class FaceDetector:
    """Detects faces and extracts facial landmarks using MediaPipe"""
    
    def __init__(self, landmark_model_path=config.FACE_LANDMARK_MODEL):
        """
        Initialize face detector
        
        Args:
            landmark_model_path (str): Path to dlib landmark model (unused, for compatibility)
        """
        self.mp_face_detection = None
        self.mp_face_mesh = None
        self.face_detector = None
        self.face_mesh = None
        self.use_mediapipe = False
        self.previous_face = None
        self.previous_landmarks = None

        self._initialize_mediapipe()
        
        # Haar cascade fallback
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        if self.use_mediapipe:
            logger.info("Face detection initialized with MediaPipe solutions API")
        else:
            logger.warning(
                "MediaPipe solutions API is unavailable in the installed package; "
                "using Haar cascade detection with approximate landmarks."
            )

    def _initialize_mediapipe(self):
        """Initialize MediaPipe when the classic solutions API is available."""
        try:
            mp = self._load_mediapipe()
            if mp is None:
                logger.warning("MediaPipe is not installed; falling back to Haar cascade detection.")
                return

            mp_solutions = getattr(mp, "solutions", None)
            if mp_solutions is None:
                return

            self.mp_face_detection = mp_solutions.face_detection
            self.face_detector = self.mp_face_detection.FaceDetection(
                model_selection=1,  # 1 for full range, 0 for short range
                min_detection_confidence=config.FACE_DETECTION_CONFIDENCE
            )

            self.mp_face_mesh = mp_solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=10,
                refine_landmarks=True,
                min_detection_confidence=config.FACE_DETECTION_CONFIDENCE,
                min_tracking_confidence=config.FACE_TRACKING_CONFIDENCE
            )
            self.use_mediapipe = True
        except Exception as e:
            logger.warning(f"MediaPipe initialization failed, falling back to Haar cascade: {e}")
            self.mp_face_detection = None
            self.mp_face_mesh = None
            self.face_detector = None
            self.face_mesh = None
            self.use_mediapipe = False

    @staticmethod
    def _load_mediapipe():
        """Import MediaPipe lazily so optional dependency issues don't crash startup."""
        global _mediapipe_module

        if _mediapipe_module is _MEDIAPIPE_SENTINEL:
            try:
                _mediapipe_module = importlib.import_module("mediapipe")
            except BaseException as e:
                logger.warning(f"MediaPipe import failed, using fallback detection: {e}")
                _mediapipe_module = None

        return _mediapipe_module
    
    def detect_faces_mediapipe(self, frame):
        """
        Detect faces using MediaPipe
        
        Args:
            frame: OpenCV frame
        
        Returns:
            List of bounding boxes (x, y, w, h)
        """
        if not self.use_mediapipe or self.face_detector is None:
            faces = self.detect_faces_haar(frame)
            return [tuple(map(int, face)) for face in faces]

        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_detector.process(rgb_frame)
            
            faces = []
            if results.detections:
                h, w, c = frame.shape
                for detection in results.detections:
                    bbox = detection.location_data.relative_bounding_box
                    x = max(0, int(bbox.xmin * w))
                    y = max(0, int(bbox.ymin * h))
                    width = max(1, int(bbox.width * w))
                    height = max(1, int(bbox.height * h))
                    width = min(width, w - x)
                    height = min(height, h - y)
                    faces.append((x, y, width, height))

            if faces:
                faces.sort(key=lambda face_box: face_box[2] * face_box[3], reverse=True)
                faces[0] = self._smooth_face_box(faces[0])
            
            return faces
        except Exception as e:
            logger.debug(f"MediaPipe detection error: {e}")
            return []
    
    def detect_faces_haar(self, frame):
        """
        Detect faces using Haar Cascade
        
        Args:
            frame: OpenCV frame
        
        Returns:
            List of face rectangles (x, y, w, h)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=config.MIN_FACE_SIZE
        )
        return faces
    
    def detect_faces(self, frame, method='mediapipe'):
        """
        Detect faces
        
        Args:
            frame: OpenCV frame
            method (str): 'mediapipe' or 'haar'
        
        Returns:
            List of face rectangles
        """
        if method == 'mediapipe':
            return self.detect_faces_mediapipe(frame)
        else:
            return self.detect_faces_haar(frame)

    def _smooth_face_box(self, face_box):
        """Reduce bounding-box jitter across frames."""
        if self.previous_face is None:
            self.previous_face = tuple(map(int, face_box))
            return self.previous_face

        previous = np.array(self.previous_face, dtype=np.float32)
        current = np.array(face_box, dtype=np.float32)
        alpha = config.LANDMARK_SMOOTHING_FACTOR
        smoothed = (previous * alpha) + (current * (1.0 - alpha))
        self.previous_face = tuple(smoothed.astype(np.int32).tolist())
        return self.previous_face

    def _smooth_landmarks(self, landmarks):
        """Apply temporal smoothing to landmark coordinates."""
        if landmarks is None:
            return None

        if self.previous_landmarks is None or self.previous_landmarks.shape != landmarks.shape:
            self.previous_landmarks = landmarks.astype(np.float32)
            return landmarks

        alpha = config.LANDMARK_SMOOTHING_FACTOR
        current = landmarks.astype(np.float32)
        self.previous_landmarks = (self.previous_landmarks * alpha) + (current * (1.0 - alpha))
        return self.previous_landmarks.astype(np.int32)
    
    def get_landmarks(self, frame, face=None):
        """
        Get facial landmarks for a face
        
        Args:
            frame: OpenCV frame
            face: Face bounding box (unused, detects all faces)
        
        Returns:
            List of 68-point landmarks (mapped from MediaPipe 468 points) or None
        """
        if not self.use_mediapipe or self.face_mesh is None:
            if face is None:
                faces = self.detect_faces_haar(frame)
                if len(faces) == 0:
                    return None
                face = tuple(map(int, faces[0]))
            return self._approximate_landmarks_from_face(face)

        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_frame)
            
            if results.multi_face_landmarks:
                # Get first face landmarks
                landmarks_3d = results.multi_face_landmarks[0].landmark
                h, w, c = frame.shape
                
                # Convert to 2D points
                landmarks_2d = np.array([
                    [int(lm.x * w), int(lm.y * h)] for lm in landmarks_3d
                ], dtype=np.int32)
                
                landmarks_68 = self._smooth_landmarks(self._map_468_to_68(landmarks_2d))
                return landmarks_68
            
            return None
        except Exception as e:
            logger.debug(f"Error getting landmarks: {e}")
            return None

    @staticmethod
    def _point(face, px, py):
        """Create an integer point from face-relative coordinates."""
        x, y, w, h = face
        return [int(x + w * px), int(y + h * py)]

    def _approximate_landmarks_from_face(self, face):
        """
        Build a coarse 68-point face layout from a bounding box.

        This is a degraded fallback for environments where the project's
        expected MediaPipe solutions API is unavailable.
        """
        x, y, w, h = map(int, face)
        landmarks = np.zeros((68, 2), dtype=np.int32)

        jaw = [
            (0.06, 0.82), (0.10, 0.88), (0.15, 0.93), (0.22, 0.97), (0.30, 1.00),
            (0.38, 1.02), (0.45, 1.04), (0.50, 1.05), (0.55, 1.04), (0.62, 1.02),
            (0.70, 1.00), (0.78, 0.97), (0.85, 0.93), (0.90, 0.88), (0.94, 0.82),
            (0.97, 0.74), (0.99, 0.66)
        ]
        left_brow = [(0.22, 0.30), (0.28, 0.27), (0.34, 0.25), (0.40, 0.26), (0.45, 0.29)]
        right_brow = [(0.55, 0.29), (0.60, 0.26), (0.66, 0.25), (0.72, 0.27), (0.78, 0.30)]
        nose = [
            (0.50, 0.35), (0.50, 0.42), (0.50, 0.49), (0.50, 0.56),
            (0.42, 0.60), (0.46, 0.62), (0.50, 0.63), (0.54, 0.62), (0.58, 0.60)
        ]
        left_eye = [(0.28, 0.42), (0.32, 0.39), (0.38, 0.39), (0.42, 0.42), (0.38, 0.45), (0.32, 0.45)]
        right_eye = [(0.58, 0.42), (0.62, 0.39), (0.68, 0.39), (0.72, 0.42), (0.68, 0.45), (0.62, 0.45)]
        mouth_outer = [
            (0.32, 0.75), (0.38, 0.72), (0.44, 0.70), (0.50, 0.69),
            (0.56, 0.70), (0.62, 0.72), (0.68, 0.75), (0.62, 0.79),
            (0.56, 0.82), (0.50, 0.83), (0.44, 0.82), (0.38, 0.79)
        ]
        mouth_inner = [
            (0.40, 0.75), (0.45, 0.73), (0.50, 0.73), (0.55, 0.73),
            (0.60, 0.75), (0.55, 0.78), (0.50, 0.79), (0.45, 0.78)
        ]

        sections = [
            (0, jaw),
            (17, left_brow),
            (22, right_brow),
            (27, nose),
            (36, left_eye),
            (42, right_eye),
            (48, mouth_outer),
            (60, mouth_inner),
        ]

        for start, points in sections:
            for offset, point in enumerate(points):
                landmarks[start + offset] = self._point((x, y, w, h), point[0], point[1])

        return landmarks
    
    @staticmethod
    def _map_468_to_68(landmarks_468):
        """
        Map MediaPipe 468 landmarks to dlib-style 68 landmarks
        
        Args:
            landmarks_468: Array of 468 MediaPipe landmarks
        
        Returns:
            Array of 68 landmarks in dlib format
        """
        landmarks_68 = np.zeros((68, 2), dtype=np.int32)

        sections = [
            (0, MEDIAPIPE_68_MAP["jaw"]),
            (17, MEDIAPIPE_68_MAP["left_brow"]),
            (22, MEDIAPIPE_68_MAP["right_brow"]),
            (27, MEDIAPIPE_68_MAP["nose"]),
            (36, MEDIAPIPE_68_MAP["left_eye"]),
            (42, MEDIAPIPE_68_MAP["right_eye"]),
            (48, MEDIAPIPE_68_MAP["mouth_outer"]),
            (60, MEDIAPIPE_68_MAP["mouth_inner"]),
        ]

        for start, indices in sections:
            for offset, index in enumerate(indices):
                if index < len(landmarks_468):
                    landmarks_68[start + offset] = landmarks_468[index]
                else:
                    landmarks_68[start + offset] = landmarks_468[0]
        
        return landmarks_68
    
    @staticmethod
    def get_eye_region(landmarks, eye_points):
        """
        Get eye region from landmarks
        
        Args:
            landmarks: Numpy array of landmarks
            eye_points: List of landmark indices for eye
        
        Returns:
            Eye region coordinates
        """
        if landmarks is None:
            return None
        
        points = landmarks[eye_points]
        x = points[:, 0]
        y = points[:, 1]
        return (x.min(), y.min(), x.max(), y.max())
    
    @staticmethod
    def get_mouth_region(landmarks, mouth_points):
        """
        Get mouth region from landmarks
        
        Args:
            landmarks: Numpy array of landmarks
            mouth_points: List of landmark indices for mouth
        
        Returns:
            Mouth region coordinates
        """
        if landmarks is None:
            return None
        
        points = landmarks[mouth_points]
        x = points[:, 0]
        y = points[:, 1]
        return (x.min(), y.min(), x.max(), y.max())
    
    @staticmethod
    def draw_landmarks(frame, landmarks, color=(0, 255, 0), thickness=2):
        """
        Draw landmarks on frame
        
        Args:
            frame: OpenCV frame
            landmarks: Numpy array of landmarks
            color (tuple): BGR color
            thickness (int): Point thickness
        """
        if landmarks is None:
            return
        
        for point in landmarks:
            cv2.circle(frame, tuple(point), thickness, color, -1)
    
    @staticmethod
    def draw_face_box(frame, face, color=(0, 255, 0), thickness=2):
        """
        Draw face bounding box
        
        Args:
            frame: OpenCV frame
            face: Tuple of (x, y, w, h) or dlib rectangle
            color (tuple): BGR color
            thickness (int): Box thickness
        """
        try:
            if isinstance(face, tuple) and len(face) == 4:
                # MediaPipe format (x, y, w, h)
                x, y, w, h = face
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
            else:
                # Fallback for other formats
                cv2.rectangle(frame, (face[0], face[1]), (face[2], face[3]), color, thickness)
        except Exception as e:
            logger.debug(f"Error drawing face box: {e}")
    
    def estimate_head_pose(self, landmarks, frame_shape):
        """
        Estimate head pose angles
        
        Args:
            landmarks: Numpy array of landmarks
            frame_shape: Shape of frame (height, width)
        
        Returns:
            Dictionary with yaw, pitch, roll angles
        """
        if landmarks is None:
            return None
        
        # 3D model points of face
        model_points = np.array([
            (0.0, 0.0, 0.0),           # Nose tip
            (0.0, -330.0, -65.0),      # Chin
            (-225.0, 170.0, -135.0),   # Left eye left corner
            (225.0, 170.0, -135.0),    # Right eye right corner
            (-150.0, -150.0, -125.0),  # Left mouth corner
            (150.0, -150.0, -125.0)    # Right mouth corner
        ])
        
        # 2D image points
        image_points = np.array([
            landmarks[30],    # Nose tip
            landmarks[8],     # Chin
            landmarks[36],    # Left eye left corner
            landmarks[45],    # Right eye right corner
            landmarks[48],    # Left mouth corner
            landmarks[54]     # Right mouth corner
        ], dtype=np.float32)
        
        # Camera matrix (simple assumption)
        focal_length = frame_shape[1]
        center = (frame_shape[1] / 2, frame_shape[0] / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float32)
        
        dist_coeffs = np.zeros((4, 1))
        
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
    
    def detect_and_extract(self, frame):
        """
        Detect faces and extract landmarks
        
        Args:
            frame: OpenCV frame
        
        Returns:
            List of tuples (face_rectangle, landmarks)
        """
        results = []
        faces = self.detect_faces_mediapipe(frame)

        if not self.use_mediapipe or self.face_mesh is None:
            for face in faces:
                results.append((face, self._approximate_landmarks_from_face(face)))
            return results

        # Get all landmarks once
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mesh_results = self.face_mesh.process(rgb_frame)

        for i, face in enumerate(faces):
            landmarks = None
            if mesh_results.multi_face_landmarks and i < len(mesh_results.multi_face_landmarks):
                landmarks_3d = mesh_results.multi_face_landmarks[i].landmark
                h, w, c = frame.shape
                landmarks_2d = np.array([
                    [int(lm.x * w), int(lm.y * h)] for lm in landmarks_3d
                ], dtype=np.int32)
                landmarks = self._smooth_landmarks(self._map_468_to_68(landmarks_2d))

            results.append((face, landmarks))
        
        return results
