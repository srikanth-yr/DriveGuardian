"""
Helpers for loading and saving personalized calibration values.
"""
import json
import os
from typing import Any

import config


CALIBRATION_PROFILE_PATH = os.path.join(config.PROJECT_ROOT, "data", "calibration_profile.json")


def load_calibration_profile() -> dict[str, Any]:
    """Load the saved calibration profile if it exists."""
    if not os.path.exists(CALIBRATION_PROFILE_PATH):
        return {}

    try:
        with open(CALIBRATION_PROFILE_PATH, "r", encoding="utf-8") as handle:
            data = json.load(handle)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_calibration_profile(profile: dict[str, Any]) -> str:
    """Persist the calibration profile to disk."""
    os.makedirs(os.path.dirname(CALIBRATION_PROFILE_PATH), exist_ok=True)
    with open(CALIBRATION_PROFILE_PATH, "w", encoding="utf-8") as handle:
        json.dump(profile, handle, indent=2, sort_keys=True)
    return CALIBRATION_PROFILE_PATH


def get_calibrated_value(profile: dict[str, Any], key: str, default: Any) -> Any:
    """Return a profile value when available, otherwise the default."""
    return profile.get(key, default)
