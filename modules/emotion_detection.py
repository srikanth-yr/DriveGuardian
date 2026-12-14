"""
Emotion detection using a DeepFace helper worker plus landmark fallback.
"""
import base64
import json
import logging
import os
import subprocess
import threading
import time

import cv2
import numpy as np

import config

logger = logging.getLogger(__name__)


class EmotionDetector:
    """Detect emotions from facial expressions."""

    def __init__(self):
        """Initialize emotion detector."""
        self.current_emotion = "neutral"
        self.emotion_confidence = 0.0
        self.emotion_history = []
        self.stress_history = []
        self.stress_level = "low"
        self.frame_index = 0
        self.last_deepface_result = None
        self.last_deepface_time = 0.0
        self.deepface_busy = False
        self.deepface_enabled = False
        self.worker_failed = False
        self.worker_lock = threading.Lock()
        self.deepface_process = None

        self.smoothed_scores = {
            "neutral": 1.0,
            "happy": 0.0,
            "sad": 0.0,
            "angry": 0.0,
            "disgust": 0.0,
            "surprise": 0.0,
            "fear": 0.0,
        }

        self.worker_python = os.path.join(config.PROJECT_ROOT, ".emotion_env", "Scripts", "python.exe")
        self.worker_script = os.path.join(config.PROJECT_ROOT, "emotion_worker.py")

        if config.EMOTION_DEEPFACE_ENABLED:
            self._start_worker()

    def _start_worker(self):
        """Start the external DeepFace helper process if available."""
        if not os.path.exists(self.worker_python):
            logger.warning("DeepFace helper environment not found, using landmark emotion fallback")
            return

        if not os.path.exists(self.worker_script):
            logger.warning("DeepFace helper script not found, using landmark emotion fallback")
            return

        env = os.environ.copy()
        env["DEEPFACE_HOME"] = config.PROJECT_ROOT
        env["PYTHONIOENCODING"] = "utf-8"

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        try:
            self.deepface_process = subprocess.Popen(
                [self.worker_python, "-u", self.worker_script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                cwd=config.PROJECT_ROOT,
                env=env,
                creationflags=creationflags
            )
            self.deepface_enabled = True
            logger.info("DeepFace worker started for emotion detection")
            threading.Thread(target=self._warm_up_worker, daemon=True).start()
        except Exception as e:
            logger.warning(f"Could not start DeepFace worker: {e}")
            self.deepface_process = None
            self.deepface_enabled = False

    def detect_emotion(self, frame, face_bbox=None, landmarks=None):
        """
        Detect emotion in the current frame.

        Args:
            frame: OpenCV frame
            face_bbox: Face bounding box (x, y, w, h) or None
            landmarks: 68-point facial landmarks or None

        Returns:
            Dictionary with emotion info
        """
        self.frame_index += 1

        result = None
        if self.deepface_enabled and not self.worker_failed and face_bbox is not None:
            self._schedule_deepface_request(frame, face_bbox)
            cached = self._get_cached_deepface_result()
            if cached is not None:
                result = cached

        if result is None:
            result = self._detect_with_landmarks(landmarks, face_bbox)

        raw_scores = self._normalize_emotion_scores(result.get("emotions", {}))
        self._update_smoothed_scores(raw_scores)

        smoothed = dict(self.smoothed_scores)
        detected_emotion = max(smoothed, key=smoothed.get)
        total_score = max(1e-6, sum(smoothed.values()))
        detected_confidence = smoothed[detected_emotion] / total_score

        if detected_emotion != "neutral" and detected_confidence < float(getattr(config, "EMOTION_MIN_CONFIDENCE", 0.34)):
            detected_emotion = "neutral"

        self.emotion_history.append(detected_emotion)
        history_length = max(5, int(getattr(config, "EMOTION_HISTORY_LENGTH", 30)))
        if len(self.emotion_history) > history_length:
            self.emotion_history.pop(0)

        if self.emotion_history:
            emotion_counts = {}
            for emotion in self.emotion_history:
                emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
            self.current_emotion = max(emotion_counts, key=emotion_counts.get)
        else:
            self.current_emotion = detected_emotion

        self.emotion_confidence = smoothed.get(self.current_emotion, 0.0) / total_score
        self._update_stress_level()
        result["emotion"] = self.current_emotion
        result["confidence"] = self.emotion_confidence
        result["stress_level"] = self.stress_level
        result["emotions"] = dict(self.smoothed_scores)
        return result

    def _get_cached_deepface_result(self):
        """Return the latest worker result if it is still fresh."""
        if self.last_deepface_result is None:
            return None

        if time.time() - self.last_deepface_time > config.EMOTION_RESULT_TTL_SECONDS:
            return None

        result = dict(self.last_deepface_result)
        result["source"] = "deepface"
        return result

    def _warm_up_worker(self):
        """Load the DeepFace model in the helper process ahead of first real use."""
        try:
            face_crop = np.full((224, 224, 3), 128, dtype=np.uint8)
            success, buffer = cv2.imencode(".jpg", face_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not success:
                return

            payload = {
                "image_b64": base64.b64encode(buffer.tobytes()).decode("ascii")
            }

            with self.worker_lock:
                if self.deepface_process is None or self.deepface_process.stdin is None or self.deepface_process.stdout is None:
                    return
                self.deepface_process.stdin.write(json.dumps(payload) + "\n")
                self.deepface_process.stdin.flush()
                _ = self.deepface_process.stdout.readline()
        except Exception as e:
            logger.debug(f"DeepFace warm-up failed: {e}")

    def _schedule_deepface_request(self, frame, face_bbox):
        """Submit a new crop to the worker at a limited rate."""
        if self.deepface_busy:
            return

        if self.frame_index % max(1, config.EMOTION_ANALYZE_INTERVAL_FRAMES) != 0:
            return

        face_crop = self._extract_face(frame, face_bbox, margin_ratio=config.EMOTION_FACE_MARGIN_RATIO)
        if face_crop is None or face_crop.size == 0:
            return

        self.deepface_busy = True
        worker_thread = threading.Thread(
            target=self._request_deepface_result,
            args=(face_crop,),
            daemon=True
        )
        worker_thread.start()

    def _request_deepface_result(self, face_crop):
        """Send one face crop to the worker and cache the result."""
        try:
            success, buffer = cv2.imencode(".jpg", face_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not success:
                return

            payload = {
                "image_b64": base64.b64encode(buffer.tobytes()).decode("ascii")
            }

            with self.worker_lock:
                if self.deepface_process is None or self.deepface_process.stdin is None or self.deepface_process.stdout is None:
                    self.worker_failed = True
                    return

                self.deepface_process.stdin.write(json.dumps(payload) + "\n")
                self.deepface_process.stdin.flush()
                response_line = self.deepface_process.stdout.readline()

            if not response_line:
                self.worker_failed = True
                self._log_worker_error()
                return

            response = json.loads(response_line)
            if response.get("status") == "ok":
                emotions = response.get("emotions", {})
                if emotions:
                    self.last_deepface_result = {
                        "emotion": response.get("emotion", "neutral"),
                        "confidence": float(response.get("confidence", 0.0)),
                        "emotions": {key: float(value) for key, value in emotions.items()}
                    }
                    self.last_deepface_time = time.time()
            else:
                logger.debug(f"DeepFace worker returned error: {response.get('error')}")
        except Exception as e:
            logger.debug(f"DeepFace worker request failed: {e}")
        finally:
            self.deepface_busy = False

    def _log_worker_error(self):
        """Read one line from stderr when the worker fails."""
        try:
            if self.deepface_process and self.deepface_process.stderr:
                error_line = self.deepface_process.stderr.readline().strip()
                if error_line:
                    logger.warning(f"DeepFace worker error: {error_line}")
        except Exception:
            pass

    def _detect_with_landmarks(self, landmarks, face_bbox):
        """Infer expression from facial landmarks."""
        if landmarks is None or face_bbox is None:
            return {
                "emotion": "neutral",
                "confidence": 0.0,
                "emotions": {"neutral": 1.0},
                "source": "fallback"
            }

        x, y, w, h = face_bbox
        face_w = max(float(w), 1.0)
        face_h = max(float(h), 1.0)

        left_eye = landmarks[36:42]
        right_eye = landmarks[42:48]

        eye_open = (self._eye_aspect_ratio(left_eye) + self._eye_aspect_ratio(right_eye)) / 2.0
        mouth_open = (
            self._distance(landmarks[62], landmarks[66]) +
            self._distance(landmarks[63], landmarks[65])
        ) / (2.0 * face_h)
        mouth_width = self._distance(landmarks[48], landmarks[54]) / face_w

        upper_lip_y = np.mean([landmarks[50][1], landmarks[51][1], landmarks[52][1]])
        lower_lip_y = np.mean([landmarks[56][1], landmarks[57][1], landmarks[58][1]])
        mouth_center_y = (upper_lip_y + lower_lip_y) / 2.0
        corner_mean_y = (landmarks[48][1] + landmarks[54][1]) / 2.0
        smile_curve = (mouth_center_y - corner_mean_y) / face_h

        brow_eye_distance = (
            np.mean(left_eye[:, 1]) - np.mean(landmarks[17:22, 1]) +
            np.mean(right_eye[:, 1]) - np.mean(landmarks[22:27, 1])
        ) / (2.0 * face_h)

        inner_brow_raise = (
            (np.mean(left_eye[:, 1]) - landmarks[21][1]) +
            (np.mean(right_eye[:, 1]) - landmarks[22][1])
        ) / (2.0 * face_h)

        scores = {
            "neutral": 0.35,
            "happy": 0.0,
            "sad": 0.0,
            "angry": 0.0,
            "disgust": 0.0,
            "surprise": 0.0,
            "fear": 0.0,
        }

        scores["happy"] += max(0.0, smile_curve) * 12.0
        scores["happy"] += max(0.0, mouth_width - 0.34) * 6.0
        scores["happy"] += max(0.0, mouth_open - 0.03) * 3.0

        scores["surprise"] += max(0.0, mouth_open - 0.045) * 20.0
        scores["surprise"] += max(0.0, eye_open - 0.30) * 10.0
        scores["surprise"] += max(0.0, brow_eye_distance - 0.09) * 10.0

        scores["angry"] += max(0.0, 0.08 - brow_eye_distance) * 16.0
        scores["angry"] += max(0.0, 0.065 - inner_brow_raise) * 10.0
        scores["angry"] += max(0.0, -smile_curve) * 3.0

        scores["sad"] += max(0.0, -smile_curve) * 8.0
        scores["sad"] += max(0.0, inner_brow_raise - 0.085) * 6.0
        scores["sad"] += max(0.0, 0.27 - eye_open) * 4.0

        scores["fear"] += max(0.0, mouth_open - 0.03) * 8.0
        scores["fear"] += max(0.0, eye_open - 0.305) * 10.0
        scores["fear"] += max(0.0, inner_brow_raise - 0.075) * 6.0
        scores["fear"] += max(0.0, -smile_curve) * 2.0

        if max(scores.values()) < 0.55:
            scores["neutral"] += 0.6

        total_score = max(1e-6, sum(scores.values()))
        dominant = max(scores, key=scores.get)
        confidence = scores[dominant] / total_score

        return {
            "emotion": dominant,
            "confidence": confidence,
            "emotions": scores,
            "features": {
                "eye_open": eye_open,
                "mouth_open": mouth_open,
                "mouth_width": mouth_width,
                "smile_curve": smile_curve,
                "brow_eye_distance": brow_eye_distance,
                "inner_brow_raise": inner_brow_raise
            },
            "source": "landmarks"
        }

    def _normalize_emotion_scores(self, scores):
        """Normalize raw emotion scores into the supported emotion set."""
        supported = set(self.smoothed_scores)
        normalized = {emotion: 0.0 for emotion in supported}

        for emotion, value in (scores or {}).items():
            key = str(emotion).lower()
            if key in supported:
                normalized[key] = max(0.0, float(value))

        total = sum(normalized.values())
        if total <= 1e-6:
            normalized["neutral"] = 1.0
            return normalized

        return {emotion: value / total for emotion, value in normalized.items()}

    def _update_smoothed_scores(self, new_scores):
        """Smooth noisy frame-by-frame emotion scores."""
        alpha = float(getattr(config, "EMOTION_SMOOTHING_ALPHA", 0.35))
        all_keys = set(self.smoothed_scores) | set(new_scores)
        for key in all_keys:
            previous = self.smoothed_scores.get(key, 0.0)
            current = float(new_scores.get(key, 0.0))
            self.smoothed_scores[key] = (1.0 - alpha) * previous + alpha * current

    @staticmethod
    def _extract_face(frame, face_bbox, margin_ratio=0.15):
        """Crop the detected face region safely with extra context."""
        if face_bbox is None:
            return None

        x, y, w, h = face_bbox
        margin_x = int(w * margin_ratio)
        margin_y = int(h * margin_ratio)

        x1 = max(0, int(x - margin_x))
        y1 = max(0, int(y - margin_y))
        x2 = min(frame.shape[1], int(x + w + margin_x))
        y2 = min(frame.shape[0], int(y + h + margin_y))
        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return None

        if max(crop.shape[:2]) > config.EMOTION_MAX_FACE_SIZE:
            scale = config.EMOTION_MAX_FACE_SIZE / max(crop.shape[:2])
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        return crop

    @staticmethod
    def _distance(point_a, point_b):
        """Return Euclidean distance between two points."""
        return float(np.linalg.norm(np.array(point_a, dtype=np.float32) - np.array(point_b, dtype=np.float32)))

    def _eye_aspect_ratio(self, eye_landmarks):
        """Compute eye openness from six eye landmarks."""
        vertical_1 = self._distance(eye_landmarks[1], eye_landmarks[5])
        vertical_2 = self._distance(eye_landmarks[2], eye_landmarks[4])
        horizontal = self._distance(eye_landmarks[0], eye_landmarks[3])
        return (vertical_1 + vertical_2) / (2.0 * horizontal + 1e-6)

    def _update_stress_level(self):
        """Update stress level based on current stable emotion."""
        high_emotions = set(getattr(config, "STRESS_HIGH_EMOTIONS", ["angry", "fear"]))
        medium_emotions = set(getattr(config, "STRESS_MEDIUM_EMOTIONS", ["sad", "disgust", "surprise"]))
        high_confidence = float(getattr(config, "STRESS_HIGH_CONFIDENCE", 0.62))
        medium_confidence = float(getattr(config, "STRESS_MEDIUM_CONFIDENCE", 0.46))

        stress_signal = 0.0
        if self.current_emotion in high_emotions and self.emotion_confidence >= high_confidence:
            stress_signal = 1.0
        elif (
            self.current_emotion in high_emotions | medium_emotions
            and self.emotion_confidence >= medium_confidence
        ):
            stress_signal = 0.5

        self.stress_history.append(stress_signal)
        history_length = max(5, int(getattr(config, "STRESS_HISTORY_LENGTH", 30)))
        if len(self.stress_history) > history_length:
            self.stress_history.pop(0)

        stress_average = sum(self.stress_history) / max(1, len(self.stress_history))
        if stress_average >= float(getattr(config, "STRESS_HIGH_RATIO", 0.55)):
            self.stress_level = "high"
        elif stress_average >= float(getattr(config, "STRESS_MEDIUM_RATIO", 0.28)):
            self.stress_level = "medium"
        else:
            self.stress_level = "low"

    def get_emotion(self):
        """Get current emotion."""
        return self.current_emotion

    def get_stress_level(self):
        """Get stress level."""
        return self.stress_level

    def get_emotion_confidence(self):
        """Get emotion confidence."""
        return self.emotion_confidence

    def is_stressed(self):
        """Check if driver is stressed."""
        return self.stress_level in ["medium", "high"]

    def shutdown(self):
        """Stop the external worker if it was started."""
        try:
            if self.deepface_process and self.deepface_process.poll() is None:
                self.deepface_process.terminate()
        except Exception:
            pass

    def reset(self):
        """Reset emotion detector."""
        self.current_emotion = "neutral"
        self.emotion_confidence = 0.0
        self.emotion_history = []
        self.stress_history = []
        self.stress_level = "low"
        self.frame_index = 0
        self.last_deepface_result = None
        self.last_deepface_time = 0.0
        self.deepface_busy = False
        for key in self.smoothed_scores:
            self.smoothed_scores[key] = 0.0
        self.smoothed_scores["neutral"] = 1.0


class EmotionAnalyzer:
    """Analyzes emotion patterns over time."""

    def __init__(self):
        """Initialize emotion analyzer."""
        self.emotion_timeline = []
        self.stress_timeline = []

    def add_emotion_sample(self, emotion, stress_level):
        """Add emotion sample to timeline."""
        self.emotion_timeline.append(emotion)
        self.stress_timeline.append(stress_level)

        if len(self.emotion_timeline) > 600:
            self.emotion_timeline.pop(0)
            self.stress_timeline.pop(0)

    def get_dominant_emotion(self):
        """Get most common emotion in timeline."""
        if not self.emotion_timeline:
            return "neutral"

        emotion_count = {}
        for emotion in self.emotion_timeline:
            emotion_count[emotion] = emotion_count.get(emotion, 0) + 1

        return max(emotion_count, key=emotion_count.get)

    def get_stress_percentage(self):
        """Get percentage of high stress frames."""
        if not self.stress_timeline:
            return 0

        high_stress_count = sum(1 for stress in self.stress_timeline if stress == "high")
        return (high_stress_count / len(self.stress_timeline)) * 100

    def get_emotion_distribution(self):
        """Get distribution of emotions."""
        emotion_count = {}
        for emotion in self.emotion_timeline:
            emotion_count[emotion] = emotion_count.get(emotion, 0) + 1

        total = len(self.emotion_timeline)
        if total == 0:
            return {}

        return {key: (value / total) * 100 for key, value in emotion_count.items()}

    def clear_timeline(self):
        """Clear emotion timeline."""
        self.emotion_timeline = []
        self.stress_timeline = []
