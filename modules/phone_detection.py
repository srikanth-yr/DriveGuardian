"""
Phone detection using YOLOv8 — high-accuracy edition.

Accuracy improvements over the baseline implementation:
  1. Multi-scale inference (two YOLO passes at different resolutions)
  2. Expanded COCO class matching (cell_phone=67 + remote=65)
  3. Confidence-weighted sliding window instead of naive frame counter
  4. Exponential moving average (EMA) smoothing of confidence
  5. Hysteresis thresholding (harder to trigger, easier to hold)
  6. Spatial ROI filtering — focus on the driver zone
  7. CLAHE histogram equalization for low-light robustness
  8. IoU-based temporal tracking across frames
  9. Multi-detection fusion across scales
 10. Adaptive confirmation — high-confidence hits confirm faster

Public API is unchanged — drop-in replacement.
"""

import config
import logging
import cv2
import numpy as np
import os
from collections import deque

logger = logging.getLogger(__name__)

# COCO class IDs that represent phone-like objects
_PHONE_CLASS_IDS = {67}       # cell phone
_PHONE_LIKE_CLASS_IDS = {65}  # remote — frequently confused with phones by YOLO
_ALL_PHONE_LIKE = _PHONE_CLASS_IDS | _PHONE_LIKE_CLASS_IDS

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compute_iou(box_a, box_b):
    """Compute intersection-over-union between two (x1, y1, x2, y2) boxes."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _clahe_preprocess(frame):
    """Apply CLAHE contrast enhancement for improved detection in low light."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)
    enhanced = cv2.merge([l_channel, a_channel, b_channel])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def _is_low_light(frame, threshold=None):
    """Return True if the frame average brightness is below *threshold*."""
    if threshold is None:
        threshold = getattr(config, 'PHONE_LOW_LIGHT_THRESHOLD', 80)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray)) < threshold


def _clip_box_to_frame(bbox, frame_shape):
    """Clamp a bbox to image boundaries."""
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(width - 1, int(x1)))
    y1 = max(0, min(height - 1, int(y1)))
    x2 = max(0, min(width, int(x2)))
    y2 = max(0, min(height, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _expand_box(face_box, frame_shape, x_padding, top_padding, bottom_extend):
    """Expand a face box downward to include the likely phone-use region."""
    x, y, w, h = map(int, face_box)
    x1 = x - int(w * x_padding)
    x2 = x + w + int(w * x_padding)
    y1 = y - int(h * top_padding)
    y2 = y + h + int(h * bottom_extend)
    return _clip_box_to_frame((x1, y1, x2, y2), frame_shape)


def _overlap_ratio(a1, a2, b1, b2):
    """Return the normalized overlap ratio between two 1D spans."""
    overlap = max(0, min(a2, b2) - max(a1, b1))
    span = max(1, min(a2 - a1, b2 - b1))
    return overlap / span


class PhoneDetector:
    """Detects mobile phone usage using YOLOv8 with multi-scale inference,
    temporal tracking, confidence smoothing, and adaptive hysteresis."""

    # -- Tuning knobs — all read from config.py for central control --
    @staticmethod
    def _cfg(name, default):
        return getattr(config, name, default)

    def __init__(self, model_path=config.YOLO_MODEL):
        """
        Initialize phone detector

        Args:
            model_path (str): Path to YOLOv8 model
        """
        self.load_error = None
        self.model_path = model_path
        self.heuristic_enabled = True

        if not os.path.exists(model_path):
            self.load_error = f"model file not found at {model_path}"
            logger.warning(
                f"YOLOv8 model not found at {model_path}. "
                "Phone detection will stay disabled until the model is added locally."
            )
            self.model = None
            self.is_loaded = False
        else:
            self._load_model(model_path)

        self.phone_detected = False
        self.phone_confidence = 0
        self.detection_frames = 0
        self.phone_bbox = None

        # --- Enhanced state ---
        self._ema_confidence = 0.0
        hist_len = self._cfg('PHONE_HISTORY_LENGTH', 30)
        self._history = deque(maxlen=hist_len)
        self._last_bbox = None                             # for IoU tracking
        self._consecutive_misses = 0

    def _load_model(self, model_path):
        """Load a local YOLO model without triggering network downloads."""
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            self.is_loaded = True
            self.load_error = None
            logger.info("YOLOv8 model loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load YOLOv8 model: {e}")
            self.model = None
            self.is_loaded = False
            self.load_error = str(e)

    def has_detection_backend(self):
        """Return True when either YOLO or the local heuristic fallback is available."""
        return bool(self.is_loaded or self.heuristic_enabled)

    # -----------------------------------------------------------------
    # Core detection
    # -----------------------------------------------------------------

    def _run_inference(self, frame, imgsz, roi_top_fraction=None):
        """Run a single YOLO forward pass and return filtered detections.

        Returns a list of dicts: {conf, bbox, class_id, is_primary}
        """
        results = self.model(frame, imgsz=imgsz, classes=sorted(_ALL_PHONE_LIKE), verbose=False)
        detections = []
        frame_h, frame_w = frame.shape[:2]
        frame_area = frame_h * frame_w

        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                continue
            for det in result.boxes.data:
                x1, y1, x2, y2, conf, cls_id = det
                cls_id = int(cls_id)
                conf = float(conf)

                is_primary = cls_id in _PHONE_CLASS_IDS
                detect_remote = self._cfg('PHONE_DETECT_REMOTE_CLASS', True)
                is_secondary = detect_remote and (cls_id in _PHONE_LIKE_CLASS_IDS)

                if not (is_primary or is_secondary):
                    continue

                # Apply penalty for secondary (remote) class
                effective_conf = conf
                if is_secondary:
                    penalty = self._cfg('PHONE_REMOTE_CONF_PENALTY', 0.15)
                    effective_conf = max(0.0, conf - penalty)

                # --- Spatial filters ---
                bx1, by1, bx2, by2 = int(x1), int(y1), int(x2), int(y2)
                box_area = max(0, bx2 - bx1) * max(0, by2 - by1)

                # Ignore detections in the very top of frame (sky / rear-view mirror)
                roi_top = self._cfg('PHONE_ROI_TOP_FRACTION', 0.20) if roi_top_fraction is None else roi_top_fraction
                if by2 < frame_h * roi_top:
                    continue

                # Reject impossibly small or large boxes
                area_frac = box_area / frame_area if frame_area > 0 else 0
                min_area = self._cfg('PHONE_MIN_BOX_AREA_FRAC', 0.0005)
                max_area = self._cfg('PHONE_MAX_BOX_AREA_FRAC', 0.35)
                if area_frac < min_area or area_frac > max_area:
                    continue

                # Minimum effective confidence gate (low — temporal logic does the real filtering)
                if effective_conf < config.PHONE_CONFIDENCE_THRESHOLD * 0.6:
                    continue

                detections.append({
                    "conf": effective_conf,
                    "bbox": (bx1, by1, bx2, by2),
                    "class_id": cls_id,
                    "is_primary": is_primary,
                })

        return detections

    def _best_detection(self, detections):
        """Pick the single best detection from a list, preferring primary class."""
        if not detections:
            return None
        # Sort: primary class first, then by confidence descending
        detections.sort(key=lambda d: (d["is_primary"], d["conf"]), reverse=True)
        return detections[0]

    def _fuse_scales(self, dets_primary, dets_secondary):
        """Merge detections from two scales, de-duplicating by IoU."""
        all_dets = list(dets_primary)
        for det in dets_secondary:
            duplicate = False
            for existing in all_dets:
                if _compute_iou(det["bbox"], existing["bbox"]) > 0.45:
                    # keep the higher-confidence one
                    if det["conf"] > existing["conf"]:
                        existing.update(det)
                    duplicate = True
                    break
            if not duplicate:
                all_dets.append(det)
        return all_dets

    def _get_driver_crop(self, frame):
        """Return a centered crop around the driver hand / torso zone."""
        frame_h, frame_w = frame.shape[:2]
        x_margin = float(self._cfg('PHONE_DRIVER_CROP_X_MARGIN', 0.16))
        top_frac = float(self._cfg('PHONE_DRIVER_CROP_TOP', 0.10))
        bottom_frac = float(self._cfg('PHONE_DRIVER_CROP_BOTTOM', 1.00))

        x1 = int(frame_w * x_margin)
        x2 = int(frame_w * (1.0 - x_margin))
        y1 = int(frame_h * top_frac)
        y2 = int(frame_h * bottom_frac)
        crop_box = _clip_box_to_frame((x1, y1, x2, y2), frame.shape)
        if crop_box is None:
            return None, None

        cx1, cy1, cx2, cy2 = crop_box
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return None, None
        return crop, crop_box

    def _get_face_context_crop(self, frame, face_box):
        """Return a crop around the face that extends toward the phone-use area."""
        if face_box is None:
            return None, None

        crop_box = _expand_box(
            face_box,
            frame.shape,
            float(self._cfg('PHONE_FACE_CONTEXT_X_PADDING', 0.90)),
            float(self._cfg('PHONE_FACE_CONTEXT_TOP_PADDING', 0.35)),
            float(self._cfg('PHONE_FACE_CONTEXT_BOTTOM_EXTEND', 2.60)),
        )
        if crop_box is None:
            return None, None

        x1, y1, x2, y2 = crop_box
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None, None
        return crop, crop_box

    def _resize_face_crop_for_heuristic(self, crop):
        """Downscale the heuristic crop to keep CPU work bounded."""
        max_width = int(self._cfg('PHONE_HEURISTIC_MAX_WIDTH', 320))
        crop_h, crop_w = crop.shape[:2]
        if max_width <= 0 or crop_w <= max_width:
            return crop, 1.0

        scale = max_width / float(crop_w)
        resized = cv2.resize(
            crop,
            (max(1, int(crop_w * scale)), max(1, int(crop_h * scale))),
            interpolation=cv2.INTER_AREA
        )
        return resized, scale

    def _detect_phone_near_face_heuristic(self, frame, face_box):
        """Fallback detector for partially visible phones pressed near the ear."""
        face_crop, face_crop_box = self._get_face_context_crop(frame, face_box)
        if face_crop is None or face_crop_box is None:
            return None

        face_crop, scale = self._resize_face_crop_for_heuristic(face_crop)

        crop_h, crop_w = face_crop.shape[:2]
        if crop_h < 40 or crop_w < 40:
            return None

        fx, fy, fw, fh = map(int, face_box)
        cx1, cy1, _, _ = face_crop_box
        local_face = (
            int((fx - cx1) * scale),
            int((fy - cy1) * scale),
            max(1, int(fw * scale)),
            max(1, int(fh * scale))
        )
        lfx, lfy, lfw, lfh = local_face

        hsv = cv2.cvtColor(face_crop, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        sat_mask = hsv[:, :, 1] >= int(self._cfg('PHONE_HEURISTIC_MIN_SATURATION', 55))
        dark_mask = hsv[:, :, 2] <= int(self._cfg('PHONE_HEURISTIC_DARK_VALUE_MAX', 95))
        edge_mask = cv2.Canny(gray, 70, 150) > 0

        candidate_mask = np.logical_or(sat_mask, dark_mask).astype(np.uint8) * 255
        candidate_mask = cv2.GaussianBlur(candidate_mask, (5, 5), 0)
        candidate_mask = cv2.threshold(candidate_mask, 60, 255, cv2.THRESH_BINARY)[1]
        candidate_mask = cv2.morphologyEx(candidate_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)

        contours, _ = cv2.findContours(candidate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_candidate = None
        best_score = 0.0

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < crop_w * crop_h * 0.0025 or area > crop_w * crop_h * 0.15:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            if w < max(8, int(lfw * 0.08)) or h < max(20, int(lfh * 0.20)):
                continue

            aspect_ratio = w / float(max(1, h))
            if aspect_ratio < 0.18 or aspect_ratio > 1.25:
                continue

            vertical_overlap = _overlap_ratio(y, y + h, lfy, lfy + int(lfh * 0.95))
            if vertical_overlap < 0.30:
                continue

            left_gap = abs((x + w) - lfx)
            right_gap = abs(x - (lfx + lfw))
            side_gap = min(left_gap, right_gap)
            if side_gap > int(lfw * 0.85):
                continue

            # The phone should sit near one side of the face, not across the middle.
            bbox_center_x = x + (w / 2.0)
            left_side_band = lfx - (0.55 * lfw) <= bbox_center_x <= lfx + (0.25 * lfw)
            right_side_band = lfx + (0.75 * lfw) <= bbox_center_x <= lfx + (1.55 * lfw)
            if not (left_side_band or right_side_band):
                continue

            edge_density = float(np.mean(edge_mask[y:y + h, x:x + w]))
            if edge_density < float(self._cfg('PHONE_HEURISTIC_MIN_EDGE_DENSITY', 0.03)):
                continue

            skin_mask = (
                (hsv[:, :, 0] >= 0) & (hsv[:, :, 0] <= 25) &
                (hsv[:, :, 1] >= 25) & (hsv[:, :, 1] <= 180) &
                (hsv[:, :, 2] >= 50)
            )
            skin_ratio = float(np.mean(skin_mask[y:y + h, x:x + w]))
            if skin_ratio > float(self._cfg('PHONE_HEURISTIC_MAX_SKIN_RATIO', 0.45)):
                continue

            saturation_score = float(np.mean(hsv[y:y + h, x:x + w, 1])) / 255.0
            area_score = min(1.0, area / max(1.0, lfw * lfh * 0.20))
            proximity_score = max(0.0, 1.0 - (side_gap / float(max(1, lfw))))
            candidate_score = (
                0.34
                + (0.16 * min(1.0, edge_density * 6.0))
                + (0.12 * min(1.0, saturation_score * 1.5))
                + (0.10 * area_score)
                + (0.10 * proximity_score)
            )

            if candidate_score > best_score:
                best_score = candidate_score
                best_candidate = (x, y, x + w, y + h)

        if best_candidate is None:
            return None

        conf_threshold = float(self._cfg('PHONE_HEURISTIC_MIN_CONFIDENCE', 0.34))
        if best_score < conf_threshold:
            return None

        bbox = _clip_box_to_frame(
            (
                cx1 + int(best_candidate[0] / max(scale, 1e-6)),
                cy1 + int(best_candidate[1] / max(scale, 1e-6)),
                cx1 + int(best_candidate[2] / max(scale, 1e-6)),
                cy1 + int(best_candidate[3] / max(scale, 1e-6)),
            ),
            frame.shape
        )
        if bbox is None:
            return None

        return {
            "conf": min(0.75, best_score),
            "bbox": bbox,
            "class_id": 67,
            "is_primary": True,
        }

    def _offset_detections(self, detections, crop_box, frame_shape):
        """Map crop-relative detections back to full-frame coordinates."""
        if not detections or crop_box is None:
            return detections

        offset_x, offset_y = crop_box[0], crop_box[1]
        mapped = []
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            bbox = _clip_box_to_frame(
                (x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y),
                frame_shape
            )
            if bbox is None:
                continue
            remapped = dict(det)
            remapped["bbox"] = bbox
            mapped.append(remapped)
        return mapped

    def _is_immediate_hit(self, detection):
        """Return True when a single detection is strong enough to lock immediately."""
        if detection is None:
            return False

        if detection["is_primary"]:
            return detection["conf"] >= float(self._cfg('PHONE_IMMEDIATE_PRIMARY_CONF', 0.52))
        return detection["conf"] >= float(self._cfg('PHONE_IMMEDIATE_SECONDARY_CONF', 0.62))

    def detect_phone(self, frame, driver_bbox=None):
        """
        Detect phone in frame

        Args:
            frame: OpenCV frame

        Returns:
            True if phone detected
        """
        try:
            # --- Preprocessing: enhance if low-light ---
            work_frame = frame
            if self._cfg('PHONE_LOW_LIGHT_ENHANCE', True) and _is_low_light(frame):
                work_frame = _clahe_preprocess(frame)

            all_dets = []

            if self.is_loaded and self.model is not None:
                # --- Multi-scale inference ---
                primary_sz = self._cfg('PHONE_PRIMARY_IMGSZ', 640)
                secondary_sz = self._cfg('PHONE_SECONDARY_IMGSZ', 416)
                dets_primary = self._run_inference(work_frame, primary_sz)
                all_dets = list(dets_primary)

                # Focused pass: phones near the driver's torso/hands are often too small
                # in the full frame but become much clearer inside a centered crop.
                driver_crop, crop_box = self._get_driver_crop(work_frame)
                if driver_crop is not None and self._cfg('PHONE_ENABLE_DRIVER_CROP_YOLO', False):
                    crop_sz = self._cfg('PHONE_DRIVER_CROP_IMGSZ', 768)
                    crop_dets = self._run_inference(driver_crop, crop_sz)
                    crop_dets = self._offset_detections(crop_dets, crop_box, work_frame.shape)
                    all_dets = self._fuse_scales(all_dets, crop_dets)

                face_crop, face_crop_box = self._get_face_context_crop(work_frame, driver_bbox)
                if face_crop is not None and self._cfg('PHONE_ENABLE_FACE_CONTEXT_YOLO', False):
                    face_crop_sz = self._cfg('PHONE_FACE_CONTEXT_IMGSZ', 960)
                    face_crop_dets = self._run_inference(face_crop, face_crop_sz, roi_top_fraction=0.0)
                    face_crop_dets = self._offset_detections(face_crop_dets, face_crop_box, work_frame.shape)
                    all_dets = self._fuse_scales(all_dets, face_crop_dets)

            heuristic_detection = self._detect_phone_near_face_heuristic(work_frame, driver_bbox)
            if heuristic_detection is not None:
                all_dets = self._fuse_scales(all_dets, [heuristic_detection])

            # Only run second scale if primary didn't produce a strong hit
            best_primary = self._best_detection(all_dets)
            strong_primary = (
                best_primary is not None
                and (
                    best_primary["is_primary"]
                    or best_primary["conf"] >= config.PHONE_CONFIDENCE_THRESHOLD
                )
            )

            if (
                self.is_loaded
                and self.model is not None
                and self._cfg('PHONE_ENABLE_SECONDARY_PASS', False)
                and not strong_primary
            ):
                dets_secondary = self._run_inference(work_frame, secondary_sz)
                all_dets = self._fuse_scales(all_dets, dets_secondary)

            best = self._best_detection(all_dets)

            # --- Temporal tracking with IoU continuity ---
            frame_conf = 0.0
            frame_bbox = None

            if best is not None:
                frame_conf = best["conf"]
                frame_bbox = best["bbox"]
                self.phone_bbox = frame_bbox

                # Boost confidence when detection is spatially consistent
                if self._last_bbox is not None:
                    iou_thresh = self._cfg('PHONE_IOU_TRACK_THRESH', 0.30)
                    iou = _compute_iou(frame_bbox, self._last_bbox)
                    if iou >= iou_thresh:
                        # Consistent location — small confidence boost (capped at 1.0)
                        frame_conf = min(1.0, frame_conf + 0.05)

            # --- EMA smoothing ---
            ema_alpha = self._cfg('PHONE_EMA_ALPHA', 0.35)
            self._ema_confidence = (
                ema_alpha * frame_conf
                + (1 - ema_alpha) * self._ema_confidence
            )

            # --- Sliding window with confidence weights ---
            self._history.append(frame_conf)

            if len(self._history) > 0:
                # Weighted average: recent frames count more
                weights = np.linspace(0.5, 1.0, len(self._history))
                window_score = float(np.average(list(self._history), weights=weights))
            else:
                window_score = 0.0

            # --- Hysteresis decision ---
            hyst_on = self._cfg('PHONE_HYSTERESIS_ON', 0.55)
            hyst_off = self._cfg('PHONE_HYSTERESIS_OFF', 0.25)
            immediate_hit = self._is_immediate_hit(best)

            if self.phone_detected:
                # Already detecting — use lower threshold to maintain (reduces flicker)
                if window_score < hyst_off and self._ema_confidence < hyst_off:
                    self._consecutive_misses += 1
                    # Require several consecutive low frames before releasing
                    if self._consecutive_misses >= config.PHONE_DETECTION_FRAMES:
                        self.phone_detected = False
                        self.phone_bbox = None
                        self.phone_confidence = 0
                        self.detection_frames = 0
                else:
                    self._consecutive_misses = 0
                    self.phone_confidence = max(self._ema_confidence, window_score)
                    if frame_bbox is not None:
                        self.phone_bbox = frame_bbox
            else:
                # Strong single-frame hits should not wait behind temporal smoothing.
                if immediate_hit:
                    self.phone_detected = True
                    self.phone_confidence = max(frame_conf, self._ema_confidence, window_score)
                    self.phone_bbox = frame_bbox
                    self.detection_frames = config.PHONE_DETECTION_FRAMES
                    self._consecutive_misses = 0
                # Not currently detecting — use higher threshold to trigger
                elif window_score >= hyst_on or self._ema_confidence >= hyst_on:
                    self.detection_frames += 1
                    # Adaptive confirmation: very high confidence confirms faster
                    required_frames = config.PHONE_DETECTION_FRAMES
                    if frame_conf >= config.PHONE_CONFIDENCE_THRESHOLD or self._ema_confidence >= config.PHONE_CONFIDENCE_THRESHOLD * 1.2:
                        required_frames = max(2, required_frames // 2)

                    if self.detection_frames >= required_frames:
                        self.phone_detected = True
                        self.phone_confidence = max(frame_conf, self._ema_confidence, window_score)
                        self.phone_bbox = frame_bbox
                        self._consecutive_misses = 0
                else:
                    # Decay detection_frames slowly to allow brief gaps
                    self.detection_frames = max(0, self.detection_frames - 1)

            # Update tracking state
            if frame_bbox is not None:
                self._last_bbox = frame_bbox

            return self.phone_detected

        except Exception as e:
            logger.debug(f"Error in phone detection: {e}")
            return False

    def is_phone_detected(self):
        """Check if phone is currently detected"""
        return self.phone_detected

    def get_phone_confidence(self):
        """Get phone detection confidence"""
        return self.phone_confidence

    def get_phone_bbox(self):
        """Get phone bounding box"""
        return self.phone_bbox

    def reset_detection(self):
        """Reset detection counter"""
        self.detection_frames = 0
        self.phone_detected = False
        self.phone_confidence = 0
        self.phone_bbox = None
        self._ema_confidence = 0.0
        self._history.clear()
        self._last_bbox = None
        self._consecutive_misses = 0


class PhoneUsageAnalyzer:
    """Analyzes phone usage patterns"""

    def __init__(self):
        """Initialize phone usage analyzer"""
        self.usage_history = []
        self.total_phone_detections = 0
        self.consecutive_detections = 0

    def update(self, phone_detected):
        """
        Update phone usage status

        Args:
            phone_detected (bool): Whether phone is detected
        """
        self.usage_history.append(phone_detected)

        if phone_detected:
            self.consecutive_detections += 1
            self.total_phone_detections += 1
        else:
            self.consecutive_detections = 0

        # Keep history of last 300 frames (~10 seconds at 30fps)
        if len(self.usage_history) > 300:
            self.usage_history.pop(0)

    def get_phone_usage_percentage(self):
        """Get percentage of frames with phone detected"""
        if len(self.usage_history) == 0:
            return 0

        phone_frames = sum(self.usage_history)
        return (phone_frames / len(self.usage_history)) * 100

    def is_continuous_phone_usage(self, duration_frames=60):
        """
        Check if phone is used continuously

        Args:
            duration_frames (int): Frames to check

        Returns:
            True if phone used continuously
        """
        return self.consecutive_detections >= duration_frames

    def get_total_detections(self):
        """Get total phone detections"""
        return self.total_phone_detections
