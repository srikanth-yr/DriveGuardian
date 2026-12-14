"""
Camera module for capturing and processing video frames
"""
import cv2
import numpy as np
import threading
import queue
import config
import logging

logger = logging.getLogger(__name__)


class CameraHandler:
    """Handles camera capture and frame processing"""
    
    def __init__(self, camera_id=0, width=640, height=480, fps=30):
        """
        Initialize camera handler
        
        Args:
            camera_id (int): Camera device ID
            width (int): Frame width
            height (int): Frame height
            fps (int): Frames per second
        """
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.fps = fps
        self.cap = None
        self.frame_queue = queue.Queue(maxsize=1)
        self.is_running = False
        self.thread = None
        
    def initialize(self):
        """Initialize camera"""
        try:
            self.cap = cv2.VideoCapture(self.camera_id)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            if not self.cap.isOpened():
                logger.error("Failed to open camera")
                return False
            
            logger.info(f"Camera initialized: {self.width}x{self.height} @ {self.fps}fps")
            return True
        except Exception as e:
            logger.error(f"Error initializing camera: {e}")
            return False
    
    def start(self):
        """Start camera capture thread"""
        if self.cap is None:
            if not self.initialize():
                return False
        
        self.is_running = True
        self.thread = threading.Thread(target=self._capture_frames, daemon=True)
        self.thread.start()
        logger.info("Camera capture started")
        return True
    
    def _capture_frames(self):
        """Capture frames in separate thread"""
        while self.is_running:
            ret, frame = self.cap.read()
            if not ret:
                logger.warning("Failed to read frame")
                continue
            
            frame = cv2.flip(frame, 1)  # Flip horizontally for selfie view
            
            try:
                self.frame_queue.put(frame, block=False)
            except queue.Full:
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass

                try:
                    self.frame_queue.put(frame, block=False)
                except queue.Full:
                    pass
    
    def get_frame(self, timeout=None):
        """
        Get latest frame
        
        Args:
            timeout (float): Queue timeout in seconds
        
        Returns:
            Frame or None
        """
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def release(self):
        """Release camera and stop capture"""
        self.is_running = False
        if self.thread:
            self.thread.join(timeout=2)
        if self.cap:
            self.cap.release()
        logger.info("Camera released")
    
    def get_camera_info(self):
        """Get camera properties"""
        if self.cap is None:
            return None
        
        return {
            "width": int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": self.cap.get(cv2.CAP_PROP_FPS),
            "frame_count": int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        }
    
    def set_camera_property(self, prop_id, value):
        """Set camera property"""
        if self.cap:
            self.cap.set(prop_id, value)
