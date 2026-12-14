# 🚀 Quick Start Guide

## AI Driver Safety and Drowsiness Monitoring System

Get up and running in 5 minutes!

---

## Prerequisites

✅ **Windows 10+, macOS, or Linux**
✅ **Python 3.8+**
✅ **Webcam**
✅ **Internet connection** (for first-time downloads)

---

## ⚡ Quick Start (Recommended)

### 1️⃣ Run the Startup Script

**Windows:**
```bash
run.bat
```

**Linux/macOS:**
```bash
chmod +x run.sh
./run.sh
```

This will:
- ✓ Check Python installation
- ✓ Install all dependencies
- ✓ Create necessary directories
- ✓ Start the system
- ✓ Open dashboard automatically

---

## 📥 Manual Installation (If Script Fails)

### Step 1: Install Python Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Download Face Landmark Model
```bash
# Download from GitHub:
# https://github.com/davisking/dlib-models/blob/master/shape_predictor_68_face_landmarks.dat.bz2

# Extract and place in:
# AI_Driver_Safety_System/models/shape_predictor_68_face_landmarks.dat
```

### Step 3: Run Setup Script
```bash
python setup.py
```

### Step 4: Start the System
```bash
python desktop_app.py
```

---

## 🌐 Access Dashboard

Once the system is running:

1. **Open your browser**
2. **Go to:** `http://localhost:5000`
3. **You'll see:**
   - Live camera feed
   - Real-time metrics
   - Fatigue score
   - Alert notifications
   - Control buttons

---

## 🎮 Quick Controls

### Keyboard Shortcuts (During Video)
| Key | Action |
|-----|--------|
| **Q** | Quit application |
| **S** | Take screenshot |
| **P** | Pause/Resume video |
| **ESC** | Emergency stop |

### Dashboard Controls
- **🔴 Start Recording** - Record video session
- **📷 Screenshot** - Capture current frame
- **📊 Export Report** - Download data as JSON
- **⏸ Pause** - Pause monitoring

---

## 🔧 Configuration (Optional)

Edit `config.py` to customize:

### Change Camera ID
```python
CAMERA_ID = 0  # Try 1, 2, 3... if not detecting
```

### Adjust Drowsiness Sensitivity
```python
EYE_ASPECT_RATIO_THRESHOLD = 0.2  # Lower = more sensitive
EYE_ASPECT_RATIO_FRAMES = 30  # Frames before triggering alert
```

### Change Dashboard Port
```python
FLASK_PORT = 5000  # Use different port if needed
```

### Disable Voice Alerts
```python
VOICE_ENABLED = False
```

### Adjust Fatigue Scoring
```python
DROWSINESS_INCREMENT = 5  # Points added per drowsy detection
PHONE_DETECTION_INCREMENT = 8  # Points for phone usage
EMERGENCY_THRESHOLD = 80  # Score to trigger emergency
```

---

## 📊 Dashboard Features

### Metrics Display
- **Fatigue Score** - 0-100 (higher = more fatigued)
- **Alertness** - 0-100% (higher = more alert)
- **Eye Aspect Ratio** - Eye closure metric
- **Mouth Aspect Ratio** - Yawn detection
- **Blink Rate** - Blinks per minute
- **Emotion** - Current emotion
- **Stress Level** - Stress indicator
- **Head Pose** - Yaw, Pitch, Roll angles

### Real-time Charts
- 📈 **Fatigue Score Trend** - Last 2 minutes
- 🥧 **Emotion Distribution** - Pie chart

### Alerts Section
- 🚨 **Active Alerts** - Current warnings
- 📋 **Alert History** - Recent alerts log

### Data Export
- 📥 **Export as JSON** - Full session data
- 📷 **Screenshots** - Save video frames
- 📹 **Record Video** - Save session recording

---

## 🆘 Troubleshooting

### ❌ Camera Not Detected
```python
# Try different camera ID in config.py
CAMERA_ID = 1  # Instead of 0
```

### ❌ Python Modules Not Found
```bash
# Reinstall requirements
pip install --upgrade -r requirements.txt
```

### ❌ Face Not Detected
- ✓ Ensure good lighting
- ✓ Face should be clearly visible
- ✓ 30-60 cm from camera
- ✓ Face should be front-facing

### ❌ Dashboard Not Loading
```bash
# Check if port is in use
# Change FLASK_PORT in config.py to 5001, 5002, etc.
```

### ❌ Voice Not Working
- ✓ Check system volume
- ✓ Try disabling: `VOICE_ENABLED = False` in config.py
- ✓ Check audio device: `System Preferences > Sound`

### ❌ Slow Performance
```python
# In config.py
CAMERA_WIDTH = 480  # Lower resolution
CAMERA_HEIGHT = 360
FRAME_SKIP = 2  # Skip frames
```

---

## 📱 Mobile Phone Detection

If phone detection is not working:

1. Make sure YOLO model downloads:
   ```bash
   python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
   ```

2. Adjust sensitivity in `config.py`:
   ```python
   PHONE_CONFIDENCE_THRESHOLD = 0.5  # Lower = more sensitive
   ```

---

## 📝 Logging & Data

All data is automatically logged:

- **Fatigue Logs** → `data/logs/fatigue_log_*.csv`
- **Alert Logs** → `data/logs/alert_log_*.csv`
- **Emotion Logs** → `data/logs/emotion_log_*.csv`
- **Screenshots** → `data/screenshots/`

Access logs from dashboard or directly from files.

---

## 🎯 System Features Summary

| Feature | Status | Notes |
|---------|--------|-------|
| Eye Blink Detection | ✅ | Real-time EAR calculation |
| Drowsiness Alert | ✅ | Audio + Voice + Visual |
| Yawning Detection | ✅ | MAR-based |
| Head Tilt Tracking | ✅ | 3D pose estimation |
| Phone Detection | ✅ | YOLOv8 based |
| Emotion Detection | ✅ | Facial expression analysis |
| Fatigue Scoring | ✅ | 0-100 scale |
| Voice Assistant | ✅ | Text-to-speech alerts |
| Web Dashboard | ✅ | Real-time monitoring |
| Data Logging | ✅ | CSV + JSON export |
| Emergency Alerts | ✅ | Critical threshold |

---

## 🔐 Privacy & Safety

- ✅ All processing done locally
- ✅ No data uploaded to cloud (by default)
- ✅ Webcam access only when running
- ✅ No personal data stored
- ✅ Full control over data export

---

## 📚 Next Steps

1. **Explore Dashboard** - Check all metrics and features
2. **Read Full README** - Detailed documentation
3. **Customize Config** - Adjust thresholds for your needs
4. **Download Models** - Get better accuracy (optional)
5. **Test Features** - Try different scenarios:
   - Close eyes to test drowsiness
   - Look away to test head tracking
   - Hold phone for phone detection
   - Make different facial expressions for emotions

---

## 🐛 Report Issues

If you encounter problems:

1. Check **Troubleshooting** section above
2. Review **data/logs/** for error messages
3. Check console output for error details
4. Ensure all dependencies installed: `pip list | grep -E "opencv|dlib|torch"`

---

## 🎓 Learning Resources

### Understanding the Algorithms
- **Eye Aspect Ratio (EAR)** - For blink detection
- **Mouth Aspect Ratio (MAR)** - For yawn detection
- **Face Landmarks** - 68-point facial mesh (Dlib)
- **Head Pose Estimation** - 3D angle calculations
- **Object Detection** - YOLO for phone detection
- **Emotion Recognition** - CNN-based classification

### Configuration Parameters
- See `config.py` for detailed comments
- All thresholds are adjustable
- Customize for your specific use case

---

## ✅ Verification Checklist

Before you start driving with the system:

- [ ] System runs without errors
- [ ] Camera feed displays correctly
- [ ] Dashboard loads on browser
- [ ] Face is detected
- [ ] Voice alerts work
- [ ] Alerts trigger appropriately
- [ ] Data logging works
- [ ] All metrics display correctly

---

## 🎉 You're All Set!

Your AI Driver Safety System is ready to use!

### Remember:
⚠️ This system is designed to **assist**, not replace, your attention while driving.

**Always prioritize:**
- Keeping eyes on the road
- Following traffic laws
- Taking regular breaks
- Maintaining vehicle

---

## 📞 Need Help?

- 📖 See `README.md` for detailed documentation
- 🔧 Check `config.py` for all configuration options
- 📋 Review log files in `data/logs/` for errors
- 🐍 Ensure Python 3.8+ is installed correctly

---

**Happy and Safe Driving! 🚗✨**
