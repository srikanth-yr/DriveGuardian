"""
AI Driver Safety and Drowsiness Monitoring System
Main execution file

This system monitors driver safety using:
- Eye blink and drowsiness detection
- Yawning detection
- Head tilt tracking
- Phone detection
- Emotion/stress detection
- Fatigue scoring
- Real-time alerts and voice warnings
- Web dashboard
"""

import cv2
import sys
import threading
import time
import config
import logging
from datetime import datetime

# Import modules
from modules.camera import CameraHandler
from modules.face_detection import FaceDetector
from modules.eye_detection import EyeDetector, LEFT_EYE, RIGHT_EYE, EyeRegionAnalyzer
from modules.yawn_detection import YawnDetector, MOUTH_INNER, MouthAnalyzer
from modules.head_tracking import HeadTracker
from modules.fatigue_score import FatigueScoreCalculator, FatigueAlertManager
from modules.alarm_system import AlarmSystem, VisualAlert, AlertQueue
from modules.voice_assistant import VoiceAlertManager
from modules.phone_detection import PhoneDetector, PhoneUsageAnalyzer
from modules.emotion_detection import EmotionDetector
from modules.emergency_alert import EmergencyAlertSystem, SafetyValidator
from modules.utils import (
    get_timestamp, ensure_dir_exists, log_event, draw_text, 
    draw_box, get_fatigue_color, get_fatigue_label, save_screenshot
)

# Setup logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DriverSafetyMonitoringSystem:
    """Main driver safety monitoring system"""
    
    def __init__(
        self,
        show_window=True,
        start_dashboard=True,
        frame_callback=None,
        data_callback=None,
        status_callback=None
    ):
        """Initialize the system"""
        logger.info("Initializing Driver Safety Monitoring System...")

        self.show_window = show_window
        self.start_dashboard = start_dashboard
        self.frame_callback = frame_callback
        self.data_callback = data_callback
        self.status_callback = status_callback
        self.latest_runtime_data = {}
        self._cleaned_up = False
        
        # Initialize components
        self.camera = CameraHandler(
            config.CAMERA_ID,
            config.CAMERA_WIDTH,
            config.CAMERA_HEIGHT,
            config.CAMERA_FPS
        )
        
        self.face_detector = FaceDetector()
        self.eye_detector = EyeDetector()
        self.yawn_detector = YawnDetector()
        self.head_tracker = HeadTracker()
        self.fatigue_calculator = FatigueScoreCalculator()
        self.alert_manager = FatigueAlertManager()
        self.alarm_system = AlarmSystem()
        self.voice_assistant = VoiceAlertManager()
        self.phone_detector = PhoneDetector()
        self.phone_analyzer = PhoneUsageAnalyzer()
        self.emotion_detector = EmotionDetector()
        self.emergency_system = EmergencyAlertSystem()
        self.visual_alert = VisualAlert()
        self.alert_queue = AlertQueue()
        
        # Session variables
        self.frame_count = 0
        self.start_time = datetime.now()
        self.is_running = False
        self.display_fps = True
        self.display_metrics = True
        self.last_spoken_feedback = None
        self._last_phone_detection_frame = -1
        self._last_render_fps_time = time.time()
        self._last_render_fps_frame = 0
        self._measured_fps = 0.0
        
        # Flask app thread
        self.flask_thread = None
        
        logger.info("System initialization complete")
        self._emit_status("System initialized")

    def _emit_status(self, message):
        """Send a lightweight status update to optional UI listeners."""
        if self.status_callback is None:
            return

        try:
            self.status_callback(message)
        except Exception as e:
            logger.debug(f"Status callback failed: {e}")

    def _emit_frame(self, frame):
        """Publish the latest processed frame to optional UI listeners."""
        if self.frame_callback is None or frame is None:
            return

        try:
            self.frame_callback(frame.copy())
        except Exception as e:
            logger.debug(f"Frame callback failed: {e}")

    def _emit_data(self, data):
        """Publish runtime metrics to optional UI listeners."""
        if self.data_callback is None or data is None:
            return

        try:
            self.data_callback(dict(data))
        except Exception as e:
            logger.debug(f"Data callback failed: {e}")

    def get_dashboard_url(self):
        """Return the browser-friendly dashboard URL."""
        host = config.FLASK_HOST
        if host in ("0.0.0.0", "::", ""):
            host = "127.0.0.1"
        return f"http://{host}:{config.FLASK_PORT}"

    def stop(self):
        """Request a graceful shutdown of the monitoring loop."""
        logger.info("Stop requested")
        self.is_running = False
        self._emit_status("Stopping...")

    def _build_runtime_data(
        self,
        fatigue_score=0,
        emotion="neutral",
        stress_level="low",
        head_pose=None,
        phone_detected=False,
        emotion_confidence=0.0,
        phone_confidence=0.0,
        eye_closure_duration=0.0,
        head_tilt_detected=False,
        head_turn_detected=False,
        dominant_alert=None,
        voice_feedback=None
    ):
        """Build the runtime payload shared with the dashboard and desktop UI."""
        head_pose = head_pose or {}
        active_alert_type = dominant_alert["type"] if dominant_alert else self.visual_alert.get_alert_type()
        return {
            "fatigue_score": fatigue_score,
            "drowsiness": self.eye_detector.is_drowsy,
            "yawning": self.yawn_detector.yawn_detected,
            "head_tilt": head_tilt_detected or self.head_tracker.tilt_detected,
            "head_turn": head_turn_detected,
            "phone_detected": phone_detected,
            "phone_confidence": phone_confidence,
            "emotion": emotion,
            "emotion_confidence": emotion_confidence,
            "stress_level": stress_level,
            "alertness": self.eye_detector.get_alertness(),
            "blink_rate": self.eye_detector.get_blink_rate(self.frame_count, config.CAMERA_FPS),
            "alert_type": active_alert_type,
            "fatigue_level": self.fatigue_calculator.get_fatigue_level(),
            "yaw": head_pose.get("yaw", 0),
            "pitch": head_pose.get("pitch", 0),
            "roll": head_pose.get("roll", 0),
            "eye_aspect_ratio": self.eye_detector.eye_aspect_ratio,
            "eye_closure_duration": eye_closure_duration,
            "mouth_aspect_ratio": self.yawn_detector.mouth_aspect_ratio,
            "yawn_frequency": self.yawn_detector.get_yawn_frequency(self.frame_count, config.CAMERA_FPS),
            "total_blinks": self.eye_detector.total_blinks,
            "total_yawns": self.yawn_detector.total_yawns,
            "voice_feedback": voice_feedback
        }

    @staticmethod
    def _create_alert_candidate(
        alert_type,
        banner,
        visual_type,
        priority,
        context=None,
        sound=None,
        duration=3000,
        force_voice=False
    ):
        """Create one alert candidate for unified UI and voice selection."""
        return {
            "type": alert_type,
            "banner": banner,
            "visual_type": visual_type,
            "priority": priority,
            "context": context or {},
            "sound": sound,
            "duration": duration,
            "force_voice": force_voice,
        }

    def _apply_alert_outputs(self, alert_candidates):
        """Speak and display the highest-priority alert from the current frame."""
        if not alert_candidates:
            return None, None

        dominant_alert = max(alert_candidates, key=lambda alert: alert["priority"])

        if dominant_alert.get("sound") == "alarm":
            self.alarm_system.play_alarm_async(config.ALARM_DURATION)
        elif dominant_alert.get("sound") == "warning":
            self.alarm_system.play_warning()

        spoken_feedback = None
        voice_alert_types = set(getattr(config, "VOICE_FEEDBACK_ALERT_TYPES", {"drowsiness", "phone"}))
        if dominant_alert["type"] in voice_alert_types:
            spoken_feedback = self.voice_assistant.trigger_alert_voice(
                dominant_alert["type"],
                force=dominant_alert.get("force_voice", False),
                context=dominant_alert.get("context")
            )

        self.visual_alert.trigger_alert(
            dominant_alert["banner"],
            dominant_alert["visual_type"],
            dominant_alert.get("duration", 3000)
        )

        if spoken_feedback:
            self.last_spoken_feedback = spoken_feedback

        return dominant_alert, spoken_feedback

    def _get_phone_detection_interval(self):
        """Return a phone-detection interval that adapts when FPS drops."""
        inactive_interval = max(1, int(getattr(config, "PHONE_DETECTION_INTERVAL_FRAMES", 3)))
        active_interval = max(1, int(getattr(config, "PHONE_ACTIVE_DETECTION_INTERVAL_FRAMES", 2)))
        base_interval = active_interval if self.phone_detector.is_phone_detected() else inactive_interval

        if not getattr(config, "PHONE_ADAPTIVE_THROTTLE", True):
            return base_interval

        measured_fps = float(getattr(self, "_measured_fps", 0.0))
        target_fps = max(1.0, float(getattr(config, "PHONE_TARGET_MIN_FPS", 18)))
        max_interval = max(base_interval, int(getattr(config, "PHONE_MAX_ADAPTIVE_INTERVAL_FRAMES", 4)))

        if measured_fps <= 1.0 or measured_fps >= target_fps:
            return base_interval

        pressure = target_fps / max(1.0, measured_fps)
        return min(max_interval, max(base_interval, int(round(base_interval * pressure))))

    def _update_measured_fps(self):
        """Refresh the displayed FPS estimate at a stable cadence."""
        now = time.time()
        elapsed = now - self._last_render_fps_time
        if elapsed >= 0.5:
            frames_since = self.frame_count - self._last_render_fps_frame
            self._measured_fps = frames_since / elapsed if elapsed > 0 else 0.0
            self._last_render_fps_time = now
            self._last_render_fps_frame = self.frame_count
    
    def start(self):
        """Start the monitoring system"""
        logger.info("Starting monitoring system...")
        self._emit_status("Starting monitoring...")
        
        # Initialize camera
        if not self.camera.initialize():
            logger.error("Failed to initialize camera")
            self._emit_status("Camera initialization failed")
            return False
        
        # Start camera capture
        if not self.camera.start():
            logger.error("Failed to start camera")
            self._emit_status("Camera start failed")
            return False

        if not self.phone_detector.has_detection_backend():
            model_path = getattr(config, "YOLO_MODEL", "models/yolov8n.pt")
            reason = getattr(self.phone_detector, "load_error", None)
            logger.warning(f"Phone detection disabled until YOLO model is added at {model_path}")
            if reason:
                self._emit_status(f"Phone detection disabled: {reason}")
            else:
                self._emit_status(f"Phone detection disabled: add {model_path}")
        elif not getattr(self.phone_detector, "is_loaded", False):
            reason = getattr(self.phone_detector, "load_error", "YOLO unavailable")
            logger.warning(f"Phone detector running in fallback mode only: {reason}")
            self._emit_status(f"Phone detector fallback mode: {reason}")
        
        # Start Flask dashboard in background
        if self.start_dashboard:
            self.start_flask_dashboard()
        
        self.is_running = True
        logger.info("Monitoring system started")
        self._emit_status("Monitoring active")
        return True
    
    def start_flask_dashboard(self):
        """Start Flask dashboard in background thread"""
        try:
            from dashboard.app import app, set_current_frame, update_dashboard_data
            
            def run_flask():
                app.run(host=config.FLASK_HOST, port=config.FLASK_PORT, debug=False)
            
            self.flask_thread = threading.Thread(target=run_flask, daemon=True)
            self.flask_thread.start()
            logger.info(f"Flask dashboard started on {self.get_dashboard_url()}")
            self._emit_status(f"Dashboard ready at {self.get_dashboard_url()}")
        except Exception as e:
            logger.error(f"Failed to start Flask dashboard: {e}")
            self._emit_status("Dashboard startup failed")
    
    def process_frame(self, frame):
        """
        Process a single frame
        
        Args:
            frame: OpenCV frame from camera
        
        Returns:
            Processed frame for display
        """
        self._update_measured_fps()

        # Detect faces
        faces = self.face_detector.detect_faces(frame)
        primary_face = faces[0] if len(faces) > 0 else None

        # Phone detection is the heaviest part of the pipeline, so throttle it slightly.
        phone_interval = self._get_phone_detection_interval()
        should_run_phone_detection = (
            self._last_phone_detection_frame < 0
            or (self.frame_count - self._last_phone_detection_frame) >= phone_interval
        )

        if should_run_phone_detection:
            phone_detected = self.phone_detector.detect_phone(frame, driver_bbox=primary_face)
            self._last_phone_detection_frame = self.frame_count
        else:
            phone_detected = self.phone_detector.is_phone_detected()

        self.phone_analyzer.update(phone_detected)
        phone_confidence = self.phone_detector.get_phone_confidence()

        if len(faces) == 0:
            draw_text(frame, "No face detected", (50, 50), color=(0, 0, 255))
            self._draw_phone_bbox(frame)
            self.latest_runtime_data = self._build_runtime_data(
                phone_detected=phone_detected,
                phone_confidence=phone_confidence,
            )
            return frame
        
        # Process first face detected
        face = primary_face
        landmarks = self.face_detector.get_landmarks(frame, face)
        
        if landmarks is None:
            draw_text(frame, "Cannot extract landmarks", (50, 50), color=(0, 0, 255))
            self._draw_phone_bbox(frame)
            self.latest_runtime_data = self._build_runtime_data(
                phone_detected=phone_detected,
                phone_confidence=phone_confidence,
            )
            return frame
        
        # Draw face box
        self.face_detector.draw_face_box(frame, face)
        
        # ==================== EYE DETECTION ====================
        left_eye = landmarks[LEFT_EYE]
        right_eye = landmarks[RIGHT_EYE]
        
        left_ear = self.eye_detector.calculate_eye_aspect_ratio(left_eye)
        right_ear = self.eye_detector.calculate_eye_aspect_ratio(right_eye)
        
        eye_metrics = self.eye_detector.process_eyes(left_ear, right_ear)
        
        # ==================== YAWN DETECTION ====================
        mouth_landmarks = landmarks[MOUTH_INNER]
        mouth_metrics = self.yawn_detector.process_mouth(mouth_landmarks)
        
        # ==================== HEAD TRACKING ====================
        head_pose = self.head_tracker.estimate_head_pose(landmarks, frame.shape)
        head_tilt_detected = False
        head_turn_detected = False
        
        if head_pose:
            head_tilt_detected = self.head_tracker.detect_head_tilt(head_pose)
            head_turn_detected = self.head_tracker.detect_head_turn(head_pose)
            self.head_tracker.detect_nodding(landmarks)
        
        # ==================== EMOTION DETECTION ====================
        emotion_info = self.emotion_detector.detect_emotion(frame, face, landmarks)
        emotion = emotion_info['emotion']
        stress_level = emotion_info['stress_level']
        emotion_confidence = self.emotion_detector.get_emotion_confidence()
        alertness = self.eye_detector.get_alertness()
        eye_closure_duration = self.eye_detector.drowsy_frames / max(1, config.CAMERA_FPS)

        # ==================== FATIGUE SCORE CALCULATION ====================
        fatigue_inputs = {
            'drowsiness': self.eye_detector.is_drowsy,
            'yawning': self.yawn_detector.yawn_detected,
            'head_tilt': head_tilt_detected,
            'head_turn': head_turn_detected,
            'phone_detected': phone_detected,
            'phone_usage_pct': self.phone_analyzer.get_phone_usage_percentage(),
            'stress_level': stress_level,
            'eye_closure_duration': eye_closure_duration,
            'blink_rate': self.eye_detector.get_blink_rate(self.frame_count, config.CAMERA_FPS),
            'yawn_frequency': self.yawn_detector.get_yawn_frequency(self.frame_count, config.CAMERA_FPS),
            'monitoring_seconds': self.frame_count / max(1, config.CAMERA_FPS),
        }
        
        fatigue_score = self.fatigue_calculator.calculate_score(fatigue_inputs)
        
        # ==================== EMERGENCY ALERTS ====================
        is_driver_responsive = not self.eye_detector.is_drowsy
        self.emergency_system.check_emergency(fatigue_score, is_driver_responsive)
        
        # ==================== TRIGGER ALERTS ====================
        current_time = time.time()
        alert_candidates = []

        if (
            self.eye_detector.is_drowsy
            and alertness <= config.VOICE_DROWSINESS_MAX_ALERTNESS
            and eye_closure_duration >= config.VOICE_MIN_EYE_CLOSURE_SECONDS
            and self.alert_manager.should_alert('drowsiness', current_time)
        ):
            logger.warning("Drowsiness detected!")
            alert_candidates.append(self._create_alert_candidate(
                "drowsiness",
                "WARNING: DROWSINESS DETECTED",
                "warning",
                80,
                context={
                    "fatigue_score": fatigue_score,
                    "alertness": alertness,
                    "eye_closure_duration": eye_closure_duration,
                },
                sound="alarm",
                duration=4000
            ))
            self.alert_queue.add_alert("Drowsiness detected", "warning", 10)
            log_event('alert', {'type': 'drowsiness', 'fatigue_score': fatigue_score})
        
        if self.yawn_detector.yawn_detected and self.alert_manager.should_alert('yawning', current_time):
            logger.warning("Yawning detected!")
            alert_candidates.append(self._create_alert_candidate(
                "yawning",
                "INFO: YAWNING DETECTED",
                "info",
                40,
                context={
                    "fatigue_score": fatigue_score,
                    "mouth_aspect_ratio": self.yawn_detector.mouth_aspect_ratio,
                    "yawn_frequency": self.yawn_detector.get_yawn_frequency(self.frame_count, config.CAMERA_FPS),
                },
                duration=2500
            ))
            self.alert_queue.add_alert("Yawning detected", "info", 5)
        
        if (
            phone_detected
            and phone_confidence >= min(config.VOICE_PHONE_MIN_CONFIDENCE, config.PHONE_CONFIDENCE_THRESHOLD)
            and self.alert_manager.should_alert('phone', current_time)
        ):
            logger.warning("Phone detected!")
            alert_candidates.append(self._create_alert_candidate(
                "phone",
                "WARNING: PHONE USAGE DETECTED",
                "warning",
                70,
                context={
                    "fatigue_score": fatigue_score,
                    "phone_confidence": phone_confidence,
                    "phone_usage_pct": self.phone_analyzer.get_phone_usage_percentage(),
                },
                sound="warning",
                duration=3500
            ))
            self.alert_queue.add_alert("Phone usage detected", "warning", 10)
            log_event('alert', {'type': 'phone_detection', 'confidence': self.phone_detector.phone_confidence})

        # Escalated alert for continuous phone usage
        continuous_frames = getattr(config, 'PHONE_CONTINUOUS_USAGE_FRAMES', 90)
        if (
            self.phone_analyzer.is_continuous_phone_usage(continuous_frames)
            and self.alert_manager.should_alert('phone_continuous', current_time)
        ):
            logger.warning("Continuous phone usage detected — escalating!")
            alert_candidates.append(self._create_alert_candidate(
                "phone",
                "DANGER: PUT YOUR PHONE DOWN NOW",
                "critical",
                85,
                context={
                    "fatigue_score": fatigue_score,
                    "phone_confidence": phone_confidence,
                    "phone_usage_pct": self.phone_analyzer.get_phone_usage_percentage(),
                    "continuous": True,
                },
                sound="alarm",
                duration=4500,
                force_voice=True
            ))
            self.alert_queue.add_alert("Continuous phone usage — put it down!", "critical", 15)
            log_event('alert', {
                'type': 'phone_continuous',
                'confidence': phone_confidence,
                'usage_pct': self.phone_analyzer.get_phone_usage_percentage()
            })
        
        if (
            stress_level == "high"
            and emotion_confidence >= config.VOICE_STRESS_MIN_CONFIDENCE
            and self.alert_manager.should_alert('stress', current_time)
        ):
            alert_candidates.append(self._create_alert_candidate(
                "stress",
                "INFO: HIGH STRESS DETECTED",
                "info",
                50,
                context={
                    "emotion": emotion,
                    "emotion_confidence": emotion_confidence,
                    "fatigue_score": fatigue_score,
                },
                duration=2500
            ))
            self.alert_queue.add_alert(f"High stress detected ({stress_level})", "info", 5)
            log_event('emotion', {'emotion': emotion, 'stress_level': stress_level})
        
        if self.emergency_system.is_emergency():
            alert_candidates.append(self._create_alert_candidate(
                "critical",
                "EMERGENCY - PULL OVER NOW",
                "critical",
                100,
                context={
                    "fatigue_score": fatigue_score,
                },
                sound="alarm",
                duration=5000,
                force_voice=True
            ))
            log_event('alert', {'type': 'EMERGENCY', 'fatigue_score': fatigue_score})

        dominant_alert, spoken_feedback = self._apply_alert_outputs(alert_candidates)
        
        # ==================== DRAW ON FRAME ====================
        self._draw_metrics(frame, fatigue_score, emotion, stress_level)
        self._draw_landmarks(frame, landmarks)
        self._draw_head_pose(frame, head_pose)
        self._draw_phone_bbox(frame)
        self._draw_alerts(frame)
        
        # ==================== LOG FATIGUE DATA ====================
        if self.frame_count % 30 == 0:  # Log every second
            log_event('fatigue', {
                'fatigue_score': fatigue_score,
                'drowsy': self.eye_detector.is_drowsy,
                'yawning': self.yawn_detector.yawn_detected,
                'phone_detected': phone_detected,
                'phone_usage_pct': self.phone_analyzer.get_phone_usage_percentage(),
                'emotion': emotion,
                'stress_level': stress_level
            })

        self.latest_runtime_data = self._build_runtime_data(
            fatigue_score=fatigue_score,
            emotion=emotion,
            stress_level=stress_level,
            head_pose=head_pose,
            phone_detected=phone_detected,
            emotion_confidence=emotion_confidence,
            phone_confidence=phone_confidence,
            eye_closure_duration=eye_closure_duration,
            head_tilt_detected=head_tilt_detected,
            head_turn_detected=head_turn_detected,
            dominant_alert=dominant_alert,
            voice_feedback=spoken_feedback
        )
        
        return frame
    
    def _draw_metrics(self, frame, fatigue_score, emotion, stress_level):
        """Draw metrics on frame"""
        height, width = frame.shape[:2]
        
        # Fatigue score box
        color = get_fatigue_color(fatigue_score)
        draw_text(frame, f"Fatigue Score: {fatigue_score}", (20, 40), color=color)
        draw_text(frame, f"Status: {self.fatigue_calculator.get_fatigue_level()}", (20, 70), color=color)
        
        # Alertness
        alertness = self.eye_detector.get_alertness()
        draw_text(frame, f"Alertness: {alertness}%", (20, 100))
        
        # Eye metrics
        draw_text(frame, f"EAR: {self.eye_detector.eye_aspect_ratio:.2f}", (20, 130))
        draw_text(frame, f"Blink Rate: {self.eye_detector.get_blink_rate(self.frame_count, config.CAMERA_FPS):.0f}/min", (20, 160))
        
        # Mouth metrics
        draw_text(frame, f"MAR: {self.yawn_detector.mouth_aspect_ratio:.2f}", (20, 190))
        
        # Emotion
        draw_text(frame, f"Emotion: {emotion}", (20, 220))
        draw_text(frame, f"Stress: {stress_level}", (20, 250), color=(0, 0, 255) if stress_level == 'high' else (0, 255, 0))
        
        # Phone detection
        if self.phone_detector.is_phone_detected():
            phone_conf_display = self.phone_detector.get_phone_confidence()
            usage_pct = self.phone_analyzer.get_phone_usage_percentage()
            draw_text(frame, f"PHONE DETECTED ({phone_conf_display:.0%})", (width - 350, 40), color=(0, 0, 255))
            if usage_pct > 0:
                draw_text(frame, f"Phone usage: {usage_pct:.0f}%", (width - 350, 70), color=(0, 100, 255))
        
        # FPS
        if self.display_fps:
            draw_text(frame, f"FPS: {self._measured_fps:.1f}", (width - 150, 40))
    
    def _draw_landmarks(self, frame, landmarks):
        """Draw facial landmarks"""
        if landmarks is None:
            return
        
        # Draw all landmarks
        for i, landmark in enumerate(landmarks):
            cv2.circle(frame, tuple(landmark), 2, (0, 255, 0), -1)
            
            # Draw special landmarks
            if i == 30:  # Nose
                cv2.circle(frame, tuple(landmark), 4, (0, 0, 255), -1)
    
    def _draw_head_pose(self, frame, head_pose):
        """Draw head pose information"""
        if head_pose is None:
            return
        
        draw_text(frame, f"Yaw: {head_pose['yaw']:.1f}°", (frame.shape[1] - 250, 100))
        draw_text(frame, f"Pitch: {head_pose['pitch']:.1f}°", (frame.shape[1] - 250, 130))
        draw_text(frame, f"Roll: {head_pose['roll']:.1f}°", (frame.shape[1] - 250, 160))
    
    def _draw_phone_bbox(self, frame):
        """Draw phone detection bounding box"""
        bbox = self.phone_detector.get_phone_bbox()
        if bbox:
            x1, y1, x2, y2 = bbox
            draw_box(frame, x1, y1, x2 - x1, y2 - y1, color=(0, 0, 255), thickness=3)
            draw_text(frame, "PHONE", (x1, y1 - 10), color=(0, 0, 255))
    
    def _draw_alerts(self, frame):
        """Draw visual alerts"""
        alert_msg = self.visual_alert.get_alert_message()
        if alert_msg:
            color = self.visual_alert.get_alert_color()
            h, w = frame.shape[:2]
            # Draw alert banner
            cv2.rectangle(frame, (0, h - 60), (w, h), color, -1)
            draw_text(frame, alert_msg, (20, h - 20), color=(255, 255, 255), font_size=1.2)
    
    def run(self):
        """Main execution loop"""
        if not self.start():
            logger.error("Failed to start system")
            self._emit_status("Failed to start")
            return
        
        try:
            logger.info("Starting main monitoring loop...")
            logger.info(f"Open dashboard at {self.get_dashboard_url()}")
            
            while self.is_running:
                frame = self.camera.get_frame(timeout=1)
                
                if frame is None:
                    continue
                
                self.frame_count += 1
                
                # Process frame
                processed_frame = self.process_frame(frame.copy())
                
                # Update Flask dashboard
                try:
                    from dashboard.app import set_current_frame, update_dashboard_data
                    set_current_frame(processed_frame)
                    update_dashboard_data(self.latest_runtime_data)
                except Exception:
                    pass

                self._emit_frame(processed_frame)
                self._emit_data(self.latest_runtime_data)
                
                if self.show_window:
                    # Display frame
                    cv2.imshow(config.WINDOW_NAME, processed_frame)
                    
                    # Handle key press
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        logger.info("Quit signal received")
                        self.is_running = False
                    elif key == ord('s'):
                        save_screenshot(processed_frame, "manual")
                    elif key == ord('p'):
                        cv2.waitKey(0)  # Pause
        
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
            self._emit_status("Interrupted")
        except Exception as e:
            logger.error(f"Error in main loop: {e}", exc_info=True)
            self._emit_status(f"Error: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Cleanup resources"""
        if self._cleaned_up:
            return

        self._cleaned_up = True
        logger.info("Cleaning up...")
        
        self.is_running = False
        
        # Stop camera
        if self.camera:
            self.camera.release()
        
        # Stop voice assistant
        if self.voice_assistant:
            self.voice_assistant.shutdown()

        # Stop emotion worker
        if self.emotion_detector and hasattr(self.emotion_detector, "shutdown"):
            self.emotion_detector.shutdown()
        
        # Stop alarm
        if self.alarm_system:
            self.alarm_system.stop_alarm()
        
        # Close windows
        if self.show_window:
            cv2.destroyAllWindows()
        
        logger.info("System shutdown complete")
        self._emit_status("System stopped")


def main():
    """Main entry point"""
    logger.info("AI Driver Safety Monitoring System Starting...")
    logger.info(f"Config: FPS={config.CAMERA_FPS}, Width={config.CAMERA_WIDTH}, Height={config.CAMERA_HEIGHT}")
    
    system = DriverSafetyMonitoringSystem()
    system.run()


if __name__ == "__main__":
    main()
