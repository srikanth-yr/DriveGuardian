"""
DeepFace helper worker for emotion analysis.
"""
import base64
import json
import os
import sys

import cv2
import numpy as np


def main():
    """Run a simple stdin/stdout JSON worker."""
    project_root = os.path.dirname(os.path.abspath(__file__))
    os.environ.setdefault("DEEPFACE_HOME", project_root)

    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    from deepface import DeepFace

    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue

        try:
            payload = json.loads(raw_line)
            image_bytes = base64.b64decode(payload["image_b64"])
            image_array = np.frombuffer(image_bytes, dtype=np.uint8)
            frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

            result = DeepFace.analyze(
                img_path=frame,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend="skip",
                silent=True
            )

            if isinstance(result, list):
                result = result[0]

            emotions = result.get("emotion", {})
            if emotions:
                dominant_emotion = max(emotions, key=emotions.get)
                confidence = float(emotions[dominant_emotion]) / 100.0
            else:
                dominant_emotion = "neutral"
                confidence = 0.0

            response = {
                "status": "ok",
                "emotion": dominant_emotion,
                "confidence": confidence,
                "emotions": {key: float(value) / 100.0 for key, value in emotions.items()}
            }
        except Exception as exc:
            response = {
                "status": "error",
                "error": str(exc)
            }

        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
