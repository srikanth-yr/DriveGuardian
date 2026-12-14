"""
Create a personalized calibration profile from one or more sample videos.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import config
from modules.calibration import CALIBRATION_PROFILE_PATH, save_calibration_profile
from modules.face_detection import FaceDetector
from modules.head_tracking import HeadTracker
from modules.yawn_detection import MOUTH_INNER
from modules.eye_detection import LEFT_EYE, RIGHT_EYE


def percentile_value(values, value, fallback):
    """Return a rounded percentile value or the fallback."""
    if not values:
        return fallback
    return round(float(np.percentile(np.array(values, dtype=np.float32), value)), 4)


def collect_metrics(video_path, face_detector, head_tracker):
    """Collect EAR, MAR, and pose metrics from a single video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    ears = []
    mars = []
    yaws = []
    rolls = []
    pitches = []
    frames = 0
    faces_seen = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            frames += 1
            faces = face_detector.detect_faces(frame)
            if not faces:
                continue

            face = faces[0]
            landmarks = face_detector.get_landmarks(frame, face)
            if landmarks is None or len(landmarks) < 68:
                continue

            faces_seen += 1

            left_eye = landmarks[LEFT_EYE]
            right_eye = landmarks[RIGHT_EYE]
            mouth = landmarks[MOUTH_INNER]

            def distance(a, b):
                return float(np.linalg.norm(np.array(a, dtype=np.float32) - np.array(b, dtype=np.float32)))

            left_ear = (distance(left_eye[1], left_eye[5]) + distance(left_eye[2], left_eye[4])) / (
                2.0 * distance(left_eye[0], left_eye[3]) + 1e-6
            )
            right_ear = (distance(right_eye[1], right_eye[5]) + distance(right_eye[2], right_eye[4])) / (
                2.0 * distance(right_eye[0], right_eye[3]) + 1e-6
            )
            ear = (left_ear + right_ear) / 2.0
            mar = (
                distance(mouth[1], mouth[7]) +
                distance(mouth[2], mouth[6]) +
                distance(mouth[3], mouth[5])
            ) / (3.0 * distance(mouth[0], mouth[4]) + 1e-6)

            ears.append(ear)
            mars.append(mar)

            head_pose = head_tracker.estimate_head_pose(landmarks, frame.shape)
            if head_pose:
                yaws.append(abs(float(head_pose["yaw"])))
                rolls.append(abs(float(head_pose["roll"])))
                pitches.append(abs(float(head_pose["pitch"])))
    finally:
        cap.release()

    return {
        "video": str(video_path),
        "frames": frames,
        "faces_seen": faces_seen,
        "ear_values": ears,
        "mar_values": mars,
        "yaw_values": yaws,
        "roll_values": rolls,
        "pitch_values": pitches,
    }


def build_profile(metrics):
    """Build a calibration profile from aggregated metrics."""
    ears = metrics["ear_values"]
    mars = metrics["mar_values"]
    yaws = metrics["yaw_values"]
    rolls = metrics["roll_values"]

    open_eye_reference = percentile_value(ears, 75, config.EYE_ASPECT_RATIO_THRESHOLD / config.EYE_CLOSED_RATIO_FACTOR)
    eye_threshold = round(float(np.clip(
        open_eye_reference * config.EYE_CLOSED_RATIO_FACTOR,
        config.MIN_EYE_THRESHOLD,
        config.MAX_EYE_THRESHOLD
    )), 4)

    closed_mouth_reference = percentile_value(mars, 20, config.MOUTH_ASPECT_RATIO_THRESHOLD / config.MOUTH_YAWN_RATIO_FACTOR)
    mouth_threshold = round(float(np.clip(
        max(config.MOUTH_ASPECT_RATIO_THRESHOLD, closed_mouth_reference * config.MOUTH_YAWN_RATIO_FACTOR),
        config.MOUTH_ASPECT_RATIO_THRESHOLD,
        config.MAX_MOUTH_THRESHOLD
    )), 4)

    head_turn_threshold = round(float(max(config.HEAD_TURN_THRESHOLD, percentile_value(yaws, 95, config.HEAD_TURN_THRESHOLD) * 1.12)), 2)
    head_tilt_threshold = round(float(max(config.HEAD_TILT_THRESHOLD, percentile_value(rolls, 95, config.HEAD_TILT_THRESHOLD) * 1.10)), 2)

    return {
        "generated_from_frames": metrics["frames"],
        "generated_from_faces": metrics["faces_seen"],
        "eye_threshold": eye_threshold,
        "open_eye_reference": open_eye_reference,
        "mouth_threshold": mouth_threshold,
        "closed_mouth_reference": closed_mouth_reference,
        "head_turn_threshold": head_turn_threshold,
        "head_tilt_threshold": head_tilt_threshold,
    }


def main():
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Tune driver-monitoring thresholds from sample videos.")
    parser.add_argument("videos", nargs="+", help="One or more sample videos from your real camera setup.")
    parser.add_argument("--print-only", action="store_true", help="Print the profile without saving it.")
    args = parser.parse_args()

    video_paths = [Path(video).resolve() for video in args.videos]

    face_detector = FaceDetector()
    head_tracker = HeadTracker()

    aggregate = {
        "frames": 0,
        "faces_seen": 0,
        "ear_values": [],
        "mar_values": [],
        "yaw_values": [],
        "roll_values": [],
        "pitch_values": [],
        "videos": [],
    }

    for video_path in video_paths:
        metrics = collect_metrics(video_path, face_detector, head_tracker)
        aggregate["videos"].append(metrics["video"])
        aggregate["frames"] += metrics["frames"]
        aggregate["faces_seen"] += metrics["faces_seen"]
        aggregate["ear_values"].extend(metrics["ear_values"])
        aggregate["mar_values"].extend(metrics["mar_values"])
        aggregate["yaw_values"].extend(metrics["yaw_values"])
        aggregate["roll_values"].extend(metrics["roll_values"])
        aggregate["pitch_values"].extend(metrics["pitch_values"])

    profile = build_profile(aggregate)
    profile["videos"] = aggregate["videos"]

    print(json.dumps(profile, indent=2))

    if not args.print_only:
        saved_path = save_calibration_profile(profile)
        print(f"\nSaved calibration profile to: {saved_path}")
    else:
        print(f"\nProfile not saved. Default save path would be: {CALIBRATION_PROFILE_PATH}")


if __name__ == "__main__":
    main()
