"""
Flask dashboard application for Driver Safety Monitoring
"""
from flask import Flask, render_template, request, jsonify, Response
from flask_cors import CORS
import config
import logging
import json
from datetime import datetime
import base64
import cv2
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote_plus, urlencode
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

app = Flask(
    __name__,
    template_folder=str(TEMPLATES_DIR),
    static_folder=str(STATIC_DIR),
    static_url_path="/static"
)
app.config['SECRET_KEY'] = config.SECRET_KEY
CORS(app)

# Store current monitoring data
dashboard_data = {
    "timestamp": datetime.now().isoformat(),
    "fatigue_score": 0,
    "drowsiness": False,
    "yawning": False,
    "head_tilt": False,
    "head_turn": False,
    "phone_detected": False,
    "phone_confidence": 0.0,
    "emotion": "neutral",
    "emotion_confidence": 0.0,
    "stress_level": "low",
    "alertness": 100,
    "blink_rate": 0,
    "alert_type": None,
    "fatigue_level": "ALERT",
    "yaw": 0,
    "pitch": 0,
    "roll": 0,
    "eye_aspect_ratio": 0,
    "mouth_aspect_ratio": 0,
    "voice_feedback": None
}

current_frame = None
recording_active = False
NAVIGATION_TIMEOUT_SECONDS = 12


def _fetch_json(url):
    """Fetch JSON from a public navigation service."""
    request_obj = Request(
        url,
        headers={
            "User-Agent": "AI-Driver-Safety-System/1.0 local dashboard navigation"
        }
    )
    with urlopen(request_obj, timeout=NAVIGATION_TIMEOUT_SECONDS) as response:
        return json.loads(response.read().decode("utf-8"))


def _geocode_destination(destination):
    params = urlencode({
        "q": destination,
        "format": "json",
        "limit": 1
    })
    results = _fetch_json(f"https://nominatim.openstreetmap.org/search?{params}")
    if not results:
        raise ValueError("Destination not found")

    first_result = results[0]
    return {
        "lat": float(first_result["lat"]),
        "lng": float(first_result["lon"]),
        "label": first_result.get("display_name", destination)
    }


def _format_distance(meters):
    meters = float(meters or 0)
    if meters >= 1000:
        return f"{meters / 1000:.1f} kilometers"
    return f"{int(round(meters))} meters"


def _format_direction(modifier):
    if not modifier:
        return ""
    return str(modifier).replace("slight ", "slight ").replace("sharp ", "sharp ")


def _format_step_instruction(step, destination_label):
    maneuver = step.get("maneuver", {})
    maneuver_type = maneuver.get("type", "continue")
    modifier = _format_direction(maneuver.get("modifier"))
    road_name = step.get("name") or "the road"
    distance_text = _format_distance(step.get("distance", 0))

    if maneuver_type == "depart":
        return f"Start on {road_name}. Continue for {distance_text}."
    if maneuver_type == "arrive":
        return f"You have arrived near {destination_label}."
    if maneuver_type == "turn":
        return f"Turn {modifier} onto {road_name}. Continue for {distance_text}."
    if maneuver_type == "continue":
        return f"Continue on {road_name} for {distance_text}."
    if maneuver_type == "roundabout":
        exit_number = maneuver.get("exit")
        if exit_number:
            return f"At the roundabout, take exit {exit_number} onto {road_name}."
        return f"Enter the roundabout and continue onto {road_name}."
    if maneuver_type in {"merge", "fork", "on ramp", "off ramp"}:
        direction = f" {modifier}" if modifier else ""
        return f"{maneuver_type.title()}{direction} onto {road_name}. Continue for {distance_text}."

    direction = f" {modifier}" if modifier else ""
    return f"{maneuver_type.replace('_', ' ').title()}{direction} on {road_name}. Continue for {distance_text}."


def _build_navigation_steps(route, destination_label):
    steps = []
    for leg in route.get("legs", []):
        for step in leg.get("steps", []):
            maneuver = step.get("maneuver", {})
            location = maneuver.get("location") or [None, None]
            step_payload = {
                "instruction": _format_step_instruction(step, destination_label),
                "distance_meters": float(step.get("distance", 0)),
                "duration_seconds": float(step.get("duration", 0)),
                "maneuver_type": maneuver.get("type"),
                "modifier": maneuver.get("modifier"),
                "road_name": step.get("name") or "",
                "location": None
            }
            if location[0] is not None and location[1] is not None:
                step_payload["location"] = {
                    "lat": float(location[1]),
                    "lng": float(location[0])
                }
            steps.append(step_payload)
    return steps


@app.route('/')
def index():
    """Render dashboard home page"""
    return render_template('index.html')


@app.route('/dashboard')
def dashboard():
    """Render full dashboard page"""
    return render_template('dashboard.html')


@app.route('/api/data')
def get_data():
    """Get current monitoring data"""
    global dashboard_data
    return jsonify(dashboard_data)


@app.route('/api/data', methods=['POST'])
def update_data():
    """Update monitoring data from monitoring system"""
    global dashboard_data
    
    try:
        data = request.get_json()
        dashboard_data.update(data)
        dashboard_data['timestamp'] = datetime.now().isoformat()
        return jsonify({"status": "success"}), 200
    except Exception as e:
        logger.error(f"Error updating data: {e}")
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route('/api/video_feed')
def video_feed():
    """Stream video feed"""
    global current_frame
    
    def generate():
        while True:
            if current_frame is not None:
                _, buffer = cv2.imencode('.jpg', current_frame)
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n'
                       b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n\r\n' +
                       frame_bytes + b'\r\n')
            else:
                # Send blank frame
                blank = cv2.imread('static/images/blank.jpg')
                if blank is not None:
                    _, buffer = cv2.imencode('.jpg', blank)
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n'
                           b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n\r\n' +
                           frame_bytes + b'\r\n')
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/alerts', methods=['GET'])
def get_alerts():
    """Get current active alerts"""
    alerts = []
    
    if dashboard_data.get('alert_type'):
        alert_type = str(dashboard_data['alert_type'])
        alerts.append({
            "type": alert_type,
            "message": f"{alert_type} detected",
            "severity": "danger" if alert_type.lower() == "critical" else "warning"
        })
    
    return jsonify(alerts)


@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    """Get monitoring statistics"""
    stats = {
        "total_session_time": 0,
        "total_alerts": 0,
        "average_fatigue_score": 0,
        "critical_moments": 0,
        "drowsy_time_percentage": 0
    }
    return jsonify(stats)


@app.route('/api/logs', methods=['GET'])
def get_logs():
    """Get monitoring logs"""
    import csv
    import os
    
    logs = []
    
    try:
        if os.path.exists(config.FATIGUE_LOG_FILE):
            with open(config.FATIGUE_LOG_FILE, 'r') as f:
                reader = csv.DictReader(f)
                logs = list(reader)[-50:]  # Last 50 entries
    except Exception as e:
        logger.error(f"Error reading logs: {e}")
    
    return jsonify(logs)


@app.route('/api/export', methods=['GET'])
def export_data():
    """Export monitoring data"""
    from datetime import datetime
    
    filename = f"driver_safety_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    
    export_data = {
        "timestamp": datetime.now().isoformat(),
        "current_status": dashboard_data,
        "export_note": "Driver Safety Monitoring System Report"
    }
    
    return jsonify(export_data)


@app.route('/api/recording', methods=['POST'])
def toggle_recording():
    """Toggle video recording"""
    global recording_active
    
    action = request.json.get('action', 'toggle')
    
    if action == 'start':
        recording_active = True
    elif action == 'stop':
        recording_active = False
    else:
        recording_active = not recording_active
    
    return jsonify({"recording": recording_active})


@app.route('/api/screenshot', methods=['POST'])
def take_screenshot():
    """Take screenshot"""
    global current_frame
    
    if current_frame is not None:
        from modules.utils import save_screenshot
        filepath = save_screenshot(current_frame, "dashboard")
        return jsonify({"success": True, "filepath": filepath}), 200
    
    return jsonify({"success": False, "message": "No frame available"}), 400


@app.route('/api/navigation/route', methods=['POST'])
def navigation_route():
    """Create a turn-by-turn driving route from current browser location."""
    try:
        payload = request.get_json(silent=True) or {}
        destination = str(payload.get("destination", "")).strip()
        current_location = payload.get("current_location") or {}

        if not destination:
            return jsonify({"success": False, "message": "Destination is required"}), 400

        try:
            current_lat = float(current_location.get("lat"))
            current_lng = float(current_location.get("lng"))
        except (TypeError, ValueError):
            return jsonify({"success": False, "message": "Current location is required"}), 400

        destination_location = _geocode_destination(destination)
        coordinates = (
            f"{current_lng},{current_lat};"
            f"{destination_location['lng']},{destination_location['lat']}"
        )
        route_params = urlencode({
            "overview": "full",
            "steps": "true",
            "geometries": "geojson"
        })
        route_data = _fetch_json(
            f"https://router.project-osrm.org/route/v1/driving/{coordinates}?{route_params}"
        )

        if route_data.get("code") != "Ok" or not route_data.get("routes"):
            return jsonify({
                "success": False,
                "message": route_data.get("message", "Route could not be created")
            }), 502

        route = route_data["routes"][0]
        steps = _build_navigation_steps(route, destination_location["label"])
        maps_url = (
            "https://www.google.com/maps/dir/?api=1"
            f"&destination={quote_plus(destination)}"
            "&travelmode=driving"
        )

        return jsonify({
            "success": True,
            "destination": destination_location,
            "origin": {"lat": current_lat, "lng": current_lng},
            "distance_meters": float(route.get("distance", 0)),
            "duration_seconds": float(route.get("duration", 0)),
            "steps": steps,
            "maps_url": maps_url
        })
    except ValueError as e:
        return jsonify({"success": False, "message": str(e)}), 404
    except HTTPError as e:
        logger.error(f"Navigation service HTTP error: {e}")
        return jsonify({"success": False, "message": "Navigation service returned an error"}), 502
    except URLError as e:
        logger.error(f"Navigation service unavailable: {e}")
        return jsonify({"success": False, "message": "Navigation service is unavailable"}), 502
    except Exception as e:
        logger.error(f"Navigation route failed: {e}", exc_info=True)
        return jsonify({"success": False, "message": "Navigation route failed"}), 500


@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    })


def set_current_frame(frame):
    """Set current frame for streaming"""
    global current_frame
    current_frame = frame.copy() if frame is not None else None


def update_dashboard_data(data):
    """Update dashboard data"""
    global dashboard_data
    dashboard_data.update(data)
    dashboard_data['timestamp'] = datetime.now().isoformat()


if __name__ == '__main__':
    app.run(host=config.FLASK_HOST, port=config.FLASK_PORT, debug=config.FLASK_DEBUG)
