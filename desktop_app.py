"""
Windows desktop launcher for the AI Driver Safety System.
"""

import os
import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from urllib.parse import quote_plus
import webbrowser

import cv2
from PIL import Image, ImageTk

import config


class DriverSafetyDesktopApp:
    """Desktop controller for the monitoring system."""

    PERFORMANCE_PRESETS = {
        "Balanced": {
            "EMOTION_ANALYZE_INTERVAL_FRAMES": 12,
            "PHONE_DETECTION_INTERVAL_FRAMES": 3,
            "PHONE_ACTIVE_DETECTION_INTERVAL_FRAMES": 2,
            "PHONE_ADAPTIVE_THROTTLE": True,
            "PHONE_TARGET_MIN_FPS": 16,
            "PHONE_MAX_ADAPTIVE_INTERVAL_FRAMES": 5,
            "PHONE_PRIMARY_IMGSZ": 416,
            "PHONE_SECONDARY_IMGSZ": 320,
            "PHONE_DRIVER_CROP_IMGSZ": 512,
            "PHONE_ENABLE_DRIVER_CROP_YOLO": False,
            "PHONE_ENABLE_FACE_CONTEXT_YOLO": False,
            "PHONE_ENABLE_SECONDARY_PASS": False,
            "PHONE_FACE_CONTEXT_IMGSZ": 512,
            "PHONE_HEURISTIC_MAX_WIDTH": 320,
        },
        "High Accuracy": {
            "EMOTION_ANALYZE_INTERVAL_FRAMES": 10,
            "PHONE_DETECTION_INTERVAL_FRAMES": 2,
            "PHONE_ACTIVE_DETECTION_INTERVAL_FRAMES": 2,
            "PHONE_ADAPTIVE_THROTTLE": True,
            "PHONE_TARGET_MIN_FPS": 18,
            "PHONE_MAX_ADAPTIVE_INTERVAL_FRAMES": 4,
            "PHONE_PRIMARY_IMGSZ": 512,
            "PHONE_SECONDARY_IMGSZ": 384,
            "PHONE_DRIVER_CROP_IMGSZ": 512,
            "PHONE_ENABLE_DRIVER_CROP_YOLO": True,
            "PHONE_ENABLE_FACE_CONTEXT_YOLO": False,
            "PHONE_ENABLE_SECONDARY_PASS": True,
            "PHONE_FACE_CONTEXT_IMGSZ": 640,
            "PHONE_HEURISTIC_MAX_WIDTH": 360,
        },
    }

    def __init__(self, root):
        self.root = root
        self.root.title("Driver Safety Control Center")
        self.root.geometry("1320x820")
        self.root.minsize(1120, 720)
        self.root.configure(bg="#dfe9f1")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.system = None
        self.monitor_thread = None
        self.latest_frame = None
        self.preview_image = None
        self.closing = False
        self.monitoring_class = None
        self.save_screenshot_func = None
        self.navigation_voice = None

        self.frame_queue = queue.Queue(maxsize=1)
        self.data_queue = queue.Queue(maxsize=5)
        self.status_queue = queue.Queue(maxsize=10)

        self.status_var = tk.StringVar(value="Ready")
        self.dashboard_var = tk.StringVar(value="Dashboard: not started")
        self.fatigue_var = tk.StringVar(value="0")
        self.state_var = tk.StringVar(value="ALERT")
        self.emotion_var = tk.StringVar(value="neutral")
        self.stress_var = tk.StringVar(value="low")
        self.alertness_var = tk.StringVar(value="100%")
        self.blink_var = tk.StringVar(value="0/min")
        self.eye_var = tk.StringVar(value="0.00")
        self.mouth_var = tk.StringVar(value="0.00")
        self.phone_var = tk.StringVar(value="No")
        self.phone_conf_var = tk.StringVar(value="0%")
        self.alert_var = tk.StringVar(value="None")
        self.feedback_var = tk.StringVar(value="Monitoring idle")
        self.head_turn_var = tk.StringVar(value="No")
        self.phone_engine_var = tk.StringVar(value="Phone Detector: waiting to start")
        self.voice_engine_var = tk.StringVar(value="Voice Alerts: waiting to start")
        self.performance_mode_var = tk.StringVar(value="Balanced")
        self.performance_status_var = tk.StringVar(value="Performance Mode: Balanced")
        self.destination_var = tk.StringVar()
        self.navigation_status_var = tk.StringVar(value="Navigation: no route active")

        self._build_ui()
        self._apply_performance_mode(self.performance_mode_var.get())
        self._poll_queues()

    def _configure_styles(self):
        """Configure a slightly richer ttk theme for the desktop shell."""
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure("App.TFrame", background="#dfe9f1")
        style.configure("Card.TFrame", background="#ffffff")
        style.configure("Card.TLabelframe", background="#ffffff", borderwidth=0)
        style.configure("Card.TLabelframe.Label", background="#ffffff", foreground="#173042", font=("Segoe UI Semibold", 11))
        style.configure("Headline.TLabel", background="#dfe9f1", foreground="#173042", font=("Segoe UI Semibold", 22))
        style.configure("Subhead.TLabel", background="#dfe9f1", foreground="#5e7285", font=("Segoe UI", 10))
        style.configure("Body.TLabel", background="#ffffff", foreground="#244155", font=("Segoe UI", 10))
        style.configure("Value.TLabel", background="#ffffff", foreground="#12344d", font=("Segoe UI Semibold", 10))
        style.configure("MetricRow.TFrame", background="#f7fafc")
        style.configure("MetricName.TLabel", background="#f7fafc", foreground="#5b7083", font=("Segoe UI", 9))
        style.configure("MetricValue.TLabel", background="#f7fafc", foreground="#12344d", font=("Segoe UI Semibold", 11))
        style.configure("Primary.TButton", font=("Segoe UI Semibold", 10))
        style.configure("Secondary.TButton", font=("Segoe UI Semibold", 10))
        style.configure("Mode.TLabel", background="#dfe9f1", foreground="#5e7285", font=("Segoe UI", 9))
        return style

    def _ensure_runtime_imports(self):
        """Import heavy runtime dependencies only when needed."""
        if self.monitoring_class is not None and self.save_screenshot_func is not None:
            return True

        try:
            from main import DriverSafetyMonitoringSystem
            from modules.utils import save_screenshot
            self.monitoring_class = DriverSafetyMonitoringSystem
            self.save_screenshot_func = save_screenshot
            return True
        except ModuleNotFoundError as e:
            messagebox.showerror(
                "Missing Dependency",
                f"Python could not import a required package: {e.name}\n\n"
                "Install the project requirements for this Python interpreter, then try again.\n"
                "Recommended command:\n"
                "python -m pip install -r requirements.txt"
            )
            self.status_var.set(f"Missing dependency: {e.name}")
            return False
        except Exception as e:
            messagebox.showerror("Startup Error", str(e))
            self.status_var.set("Startup failed")
            return False

    def _build_ui(self):
        """Create the desktop layout."""
        self._configure_styles()

        container = ttk.Frame(self.root, padding=20, style="App.TFrame")
        container.pack(fill="both", expand=True)
        container.columnconfigure(0, weight=5)
        container.columnconfigure(1, weight=2)
        container.rowconfigure(1, weight=1)

        header = ttk.Frame(container, style="App.TFrame")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 16))
        header.columnconfigure(0, weight=1)

        title = ttk.Label(
            header,
            text="Driver Safety Control Center",
            style="Headline.TLabel"
        )
        title.grid(row=0, column=0, sticky="w")

        subtitle = ttk.Label(
            header,
            text="Run the full driver-safety system here with live preview, phone detection, and spoken warnings.",
            style="Subhead.TLabel"
        )
        subtitle.grid(row=1, column=0, sticky="w", pady=(4, 0))

        controls = ttk.Frame(header, style="App.TFrame")
        controls.grid(row=0, column=1, rowspan=2, sticky="e")

        self.start_button = ttk.Button(
            controls,
            text="Start Monitoring",
            command=self.start_monitoring,
            style="Primary.TButton"
        )
        self.start_button.grid(row=0, column=0, padx=(0, 8))

        self.stop_button = ttk.Button(
            controls,
            text="Stop",
            command=self.stop_monitoring,
            state="disabled",
            style="Secondary.TButton"
        )
        self.stop_button.grid(row=0, column=1, padx=(0, 8))

        self.snapshot_button = ttk.Button(
            controls,
            text="Save Snapshot",
            command=self.save_snapshot,
            state="disabled",
            style="Secondary.TButton"
        )
        self.snapshot_button.grid(row=0, column=2, padx=(0, 8))

        self.dashboard_button = ttk.Button(
            controls,
            text="Open Dashboard",
            command=self.open_dashboard,
            style="Secondary.TButton"
        )
        self.dashboard_button.grid(row=0, column=3)

        ttk.Label(
            controls,
            text="Mode",
            style="Mode.TLabel"
        ).grid(row=1, column=0, sticky="e", padx=(0, 6), pady=(8, 0))

        self.performance_combo = ttk.Combobox(
            controls,
            textvariable=self.performance_mode_var,
            values=list(self.PERFORMANCE_PRESETS.keys()),
            state="readonly",
            width=16
        )
        self.performance_combo.grid(row=1, column=1, columnspan=2, sticky="ew", pady=(8, 0))
        self.performance_combo.bind("<<ComboboxSelected>>", self._on_performance_mode_changed)

        preview_card = ttk.LabelFrame(container, text="Live Preview", padding=14, style="Card.TLabelframe")
        preview_card.grid(row=1, column=0, sticky="nsew", padx=(0, 14))
        preview_card.columnconfigure(0, weight=1)
        preview_card.rowconfigure(0, weight=1)

        self.preview_label = tk.Label(
            preview_card,
            text="Start monitoring to see the live camera feed here.",
            bg="#0d1720",
            fg="#f4f8fc",
            font=("Segoe UI", 12),
            relief="flat",
            bd=0
        )
        self.preview_label.grid(row=0, column=0, sticky="nsew")

        sidebar = ttk.Frame(container, style="App.TFrame")
        sidebar.grid(row=1, column=1, sticky="nsew")
        sidebar.columnconfigure(0, weight=1)
        sidebar.rowconfigure(2, weight=1)

        status_card = ttk.LabelFrame(sidebar, text="System Status", padding=14, style="Card.TLabelframe")
        status_card.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        status_card.columnconfigure(0, weight=1)

        ttk.Label(
            status_card,
            textvariable=self.status_var,
            style="Value.TLabel",
            wraplength=300
        ).grid(row=0, column=0, sticky="w")

        ttk.Label(
            status_card,
            textvariable=self.dashboard_var,
            style="Body.TLabel",
            wraplength=300
        ).grid(row=1, column=0, sticky="w", pady=(8, 0))

        ttk.Label(
            status_card,
            textvariable=self.feedback_var,
            style="Body.TLabel",
            wraplength=300
        ).grid(row=2, column=0, sticky="w", pady=(10, 0))

        ttk.Label(
            status_card,
            textvariable=self.phone_engine_var,
            style="Body.TLabel",
            wraplength=300
        ).grid(row=3, column=0, sticky="w", pady=(10, 0))

        ttk.Label(
            status_card,
            textvariable=self.voice_engine_var,
            style="Body.TLabel",
            wraplength=300
        ).grid(row=4, column=0, sticky="w", pady=(6, 0))

        ttk.Label(
            status_card,
            textvariable=self.performance_status_var,
            style="Body.TLabel",
            wraplength=300
        ).grid(row=5, column=0, sticky="w", pady=(6, 0))

        navigation_card = ttk.LabelFrame(sidebar, text="Navigation", padding=14, style="Card.TLabelframe")
        navigation_card.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        navigation_card.columnconfigure(0, weight=1)

        ttk.Label(
            navigation_card,
            text="Destination",
            style="Body.TLabel"
        ).grid(row=0, column=0, columnspan=2, sticky="w")

        destination_entry = ttk.Entry(
            navigation_card,
            textvariable=self.destination_var,
            font=("Segoe UI", 10)
        )
        destination_entry.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        destination_entry.bind("<Return>", lambda _event: self.open_navigation_route())

        ttk.Button(
            navigation_card,
            text="Open Route",
            command=self.open_navigation_route,
            style="Primary.TButton"
        ).grid(row=2, column=0, sticky="ew", pady=(10, 0), padx=(0, 6))

        ttk.Button(
            navigation_card,
            text="Voice Guide",
            command=self.speak_navigation_guidance,
            style="Secondary.TButton"
        ).grid(row=2, column=1, sticky="ew", pady=(10, 0))

        ttk.Label(
            navigation_card,
            textvariable=self.navigation_status_var,
            style="Body.TLabel",
            wraplength=300
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(10, 0))

        metrics_card = ttk.LabelFrame(sidebar, text="Live Metrics", padding=14, style="Card.TLabelframe")
        metrics_card.grid(row=2, column=0, sticky="nsew")
        metrics_card.columnconfigure(0, weight=1)
        metrics_card.rowconfigure(0, weight=1)

        metric_rows = [
            ("Fatigue Score", self.fatigue_var),
            ("State", self.state_var),
            ("Emotion", self.emotion_var),
            ("Stress", self.stress_var),
            ("Alertness", self.alertness_var),
            ("Blink Rate", self.blink_var),
            ("Eye Ratio", self.eye_var),
            ("Mouth Ratio", self.mouth_var),
            ("Phone Detected", self.phone_var),
            ("Phone Confidence", self.phone_conf_var),
            ("Looking Away", self.head_turn_var),
            ("Active Alert", self.alert_var),
        ]

        metrics_content = self._create_scrollable_metrics_area(metrics_card)

        for row_index, (label_text, variable) in enumerate(metric_rows):
            self._add_metric_row(metrics_content, row_index, label_text, variable)

    def _create_scrollable_metrics_area(self, parent):
        """Create a scrollable metrics body that stays usable on small screens."""
        canvas = tk.Canvas(
            parent,
            bg="#ffffff",
            highlightthickness=0,
            borderwidth=0
        )
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        content = ttk.Frame(canvas, style="Card.TFrame")
        content_window = canvas.create_window((0, 0), window=content, anchor="nw")

        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns", padx=(8, 0))

        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        content.columnconfigure(0, weight=1)

        def update_scroll_region(_event=None):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def update_content_width(event):
            canvas.itemconfigure(content_window, width=event.width)

        content.bind("<Configure>", update_scroll_region)
        canvas.bind("<Configure>", update_content_width)
        canvas.bind("<Enter>", self._bind_metrics_mousewheel)
        canvas.bind("<Leave>", self._unbind_metrics_mousewheel)

        self.metrics_canvas = canvas
        return content

    def _bind_metrics_mousewheel(self, _event=None):
        self.root.bind_all("<MouseWheel>", self._on_metrics_mousewheel)
        self.root.bind_all("<Button-4>", self._on_metrics_mousewheel)
        self.root.bind_all("<Button-5>", self._on_metrics_mousewheel)

    def _unbind_metrics_mousewheel(self, _event=None):
        self.root.unbind_all("<MouseWheel>")
        self.root.unbind_all("<Button-4>")
        self.root.unbind_all("<Button-5>")

    def _on_metrics_mousewheel(self, event):
        if not hasattr(self, "metrics_canvas"):
            return

        if getattr(event, "num", None) == 4:
            self.metrics_canvas.yview_scroll(-1, "units")
        elif getattr(event, "num", None) == 5:
            self.metrics_canvas.yview_scroll(1, "units")
        else:
            self.metrics_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _add_metric_row(self, parent, row_index, label_text, variable):
        row = ttk.Frame(parent, padding=(12, 10), style="MetricRow.TFrame")
        row.grid(row=row_index, column=0, sticky="ew", pady=(0, 8))
        row.columnconfigure(0, weight=1)
        row.columnconfigure(1, weight=1)

        ttk.Label(row, text=label_text, style="MetricName.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(row, textvariable=variable, style="MetricValue.TLabel").grid(
            row=0, column=1, sticky="e"
        )

    def _get_navigation_destination(self):
        return self.destination_var.get().strip()

    def _build_navigation_url(self, destination):
        encoded_destination = quote_plus(destination)
        return (
            "https://www.google.com/maps/dir/?api=1"
            f"&destination={encoded_destination}"
            "&travelmode=driving"
        )

    def open_navigation_route(self):
        destination = self._get_navigation_destination()
        if not destination:
            self.navigation_status_var.set("Navigation: enter a destination")
            messagebox.showinfo("Destination Required", "Enter a destination before opening navigation.")
            return

        webbrowser.open(self._build_navigation_url(destination))
        self.navigation_status_var.set(f"Navigation: route opened to {destination}")
        self._speak_navigation_message(
            f"Navigation started to {destination}. Allow location access in Maps for directions from your current location."
        )

    def speak_navigation_guidance(self):
        destination = self._get_navigation_destination()
        if not destination:
            self.navigation_status_var.set("Navigation: enter a destination")
            messagebox.showinfo("Destination Required", "Enter a destination before starting voice guidance.")
            return

        self.navigation_status_var.set(f"Navigation: voice guidance for {destination}")
        self._speak_navigation_message(
            f"Continue following the route to {destination}. Keep your eyes on the road and follow the map directions."
        )

    def _get_navigation_voice(self):
        if self.navigation_voice is not None:
            return self.navigation_voice

        try:
            from modules.voice_assistant import VoiceAssistant
            self.navigation_voice = VoiceAssistant()
        except Exception as e:
            self.navigation_status_var.set(f"Navigation voice unavailable: {e}")
            self.navigation_voice = None

        return self.navigation_voice

    def _speak_navigation_message(self, message):
        voice = self._get_navigation_voice()
        if voice is None:
            return

        voice.speak_async(message)

    def _put_latest(self, target_queue, item):
        """Drop stale queue items and keep only the newest payload."""
        while True:
            try:
                target_queue.get_nowait()
            except queue.Empty:
                break

        try:
            target_queue.put_nowait(item)
        except queue.Full:
            pass

    def _on_frame(self, frame):
        self._put_latest(self.frame_queue, frame)

    def _on_data(self, data):
        self._put_latest(self.data_queue, data)

    def _on_status(self, message):
        self._put_latest(self.status_queue, message)

    def _apply_performance_mode(self, mode_name):
        """Apply the selected performance preset to the shared config module."""
        preset = self.PERFORMANCE_PRESETS.get(mode_name, self.PERFORMANCE_PRESETS["Balanced"])
        for setting_name, setting_value in preset.items():
            setattr(config, setting_name, setting_value)

        self.performance_status_var.set(f"Performance Mode: {mode_name}")

    def _on_performance_mode_changed(self, _event=None):
        """Handle desktop performance-mode changes."""
        selected_mode = self.performance_mode_var.get()
        self._apply_performance_mode(selected_mode)

        if self.system is not None and self.monitor_thread and self.monitor_thread.is_alive():
            self.feedback_var.set(
                f"{selected_mode} mode applied. Balanced is smoother; High Accuracy checks the phone more often."
            )
            self.status_var.set(f"Performance mode updated: {selected_mode}")

    def _update_runtime_capabilities(self):
        """Reflect phone-detection and voice backends in the desktop status panel."""
        if self.system is None:
            self.phone_engine_var.set("Phone Detector: not initialized")
            self.voice_engine_var.set("Voice Alerts: not initialized")
            return

        phone_detector = getattr(self.system, "phone_detector", None)
        voice_manager = getattr(self.system, "voice_assistant", None)
        voice_assistant = getattr(voice_manager, "voice_assistant", None)

        if phone_detector is not None and getattr(phone_detector, "is_loaded", False):
            model_name = os.path.basename(getattr(config, "YOLO_MODEL", "YOLO"))
            self.phone_engine_var.set(
                f"Phone Detector: active ({model_name} + near-face fallback)"
            )
        elif phone_detector is not None and getattr(phone_detector, "heuristic_enabled", False):
            load_error = getattr(phone_detector, "load_error", "YOLO unavailable")
            self.phone_engine_var.set(
                f"Phone Detector: active (fallback mode only; {load_error})"
            )
        else:
            load_error = getattr(phone_detector, "load_error", None) if phone_detector is not None else None
            model_path = getattr(phone_detector, "model_path", getattr(config, "YOLO_MODEL", "models/yolov8n.pt"))
            if load_error:
                self.phone_engine_var.set(f"Phone Detector: unavailable ({load_error})")
            else:
                self.phone_engine_var.set(f"Phone Detector: unavailable ({model_path})")

        if voice_assistant is not None and getattr(voice_assistant, "is_ready", False):
            backend = getattr(voice_assistant, "backend", "voice")
            self.voice_engine_var.set(
                f"Voice Alerts: active via {backend}. Phone warning says stop using phone."
            )
        else:
            self.voice_engine_var.set("Voice Alerts: unavailable")

    def _reset_runtime_display(self):
        """Reset UI state when monitoring is stopped or closed."""
        self.fatigue_var.set("0")
        self.state_var.set("ALERT")
        self.emotion_var.set("neutral")
        self.stress_var.set("low")
        self.alertness_var.set("100%")
        self.blink_var.set("0/min")
        self.eye_var.set("0.00")
        self.mouth_var.set("0.00")
        self.phone_var.set("No")
        self.phone_conf_var.set("0%")
        self.alert_var.set("None")
        self.feedback_var.set("Monitoring idle")
        self.head_turn_var.set("No")
        self.phone_engine_var.set("Phone Detector: waiting to start")
        self.voice_engine_var.set("Voice Alerts: waiting to start")
        self.performance_status_var.set(f"Performance Mode: {self.performance_mode_var.get()}")

    def start_monitoring(self):
        """Launch the monitoring engine in a background thread."""
        if self.monitor_thread and self.monitor_thread.is_alive():
            return

        if not self._ensure_runtime_imports():
            return

        self._apply_performance_mode(self.performance_mode_var.get())

        self.status_var.set("Starting monitoring...")
        self.dashboard_var.set("Dashboard: starting...")
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.snapshot_button.config(state="normal")

        self.system = self.monitoring_class(
            show_window=False,
            start_dashboard=True,
            frame_callback=self._on_frame,
            data_callback=self._on_data,
            status_callback=self._on_status
        )
        self._update_runtime_capabilities()
        self.feedback_var.set(
            f"Monitoring active in {self.performance_mode_var.get()} mode. "
            "Show the phone clearly near your ear or hand."
        )
        self.monitor_thread = threading.Thread(target=self.system.run, daemon=True)
        self.monitor_thread.start()

    def stop_monitoring(self):
        """Request shutdown of the monitoring engine."""
        if self.system:
            self.system.stop()
        self.status_var.set("Stopping monitoring...")
        self.feedback_var.set("Stopping monitoring...")

    def open_dashboard(self):
        """Open the Flask dashboard in the default browser."""
        url = "http://127.0.0.1:5000"
        if self.system:
            url = self.system.get_dashboard_url()
        webbrowser.open(url)

    def save_snapshot(self):
        """Save the latest preview frame to disk."""
        if self.latest_frame is None:
            messagebox.showinfo("No Frame", "Start monitoring before saving a snapshot.")
            return

        path = self.save_screenshot_func(self.latest_frame, "desktop_app")
        messagebox.showinfo("Snapshot Saved", f"Snapshot saved to:\n{path}")

    def _render_frame(self, frame):
        """Convert an OpenCV frame into a Tk image preview."""
        self.latest_frame = frame.copy()

        preview_width = max(self.preview_label.winfo_width(), 720)
        preview_height = max(self.preview_label.winfo_height(), 480)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_height, frame_width = rgb_frame.shape[:2]
        scale = min(preview_width / max(1, frame_width), preview_height / max(1, frame_height))
        resized_width = max(1, int(frame_width * scale))
        resized_height = max(1, int(frame_height * scale))
        resized = cv2.resize(rgb_frame, (resized_width, resized_height))

        canvas = Image.new("RGB", (preview_width, preview_height), color="#0d1720")
        image = Image.fromarray(resized)
        offset_x = (preview_width - resized_width) // 2
        offset_y = (preview_height - resized_height) // 2
        canvas.paste(image, (offset_x, offset_y))
        self.preview_image = ImageTk.PhotoImage(image=canvas)
        self.preview_label.configure(image=self.preview_image, text="")

    def _update_metrics(self, data):
        """Refresh sidebar metric labels."""
        self.fatigue_var.set(str(data.get("fatigue_score", 0)))
        self.state_var.set(str(data.get("fatigue_level", "ALERT")))
        self.emotion_var.set(str(data.get("emotion", "neutral")))
        self.stress_var.set(str(data.get("stress_level", "low")))
        self.alertness_var.set(f"{int(data.get('alertness', 0))}%")
        self.blink_var.set(f"{float(data.get('blink_rate', 0)):.0f}/min")
        self.eye_var.set(f"{float(data.get('eye_aspect_ratio', 0)):.2f}")
        self.mouth_var.set(f"{float(data.get('mouth_aspect_ratio', 0)):.2f}")
        self.phone_var.set("Yes" if data.get("phone_detected") else "No")
        self.phone_conf_var.set(f"{float(data.get('phone_confidence', 0)):.0%}")
        self.head_turn_var.set("Yes" if data.get("head_turn") else "No")
        self.alert_var.set(str(data.get("alert_type") or "None"))
        self.feedback_var.set(str(data.get("voice_feedback") or "Monitoring active"))

    def _poll_queues(self):
        """Poll background-thread updates and refresh the UI."""
        latest_frame = None
        latest_data = None
        latest_status = None

        while not self.frame_queue.empty():
            try:
                latest_frame = self.frame_queue.get_nowait()
            except queue.Empty:
                break

        while not self.data_queue.empty():
            try:
                latest_data = self.data_queue.get_nowait()
            except queue.Empty:
                break

        while not self.status_queue.empty():
            try:
                latest_status = self.status_queue.get_nowait()
            except queue.Empty:
                break

        if latest_frame is not None:
            self._render_frame(latest_frame)

        if latest_data is not None:
            self._update_metrics(latest_data)

        if latest_status is not None:
            self.status_var.set(latest_status)
            if "Dashboard ready at " in latest_status:
                dashboard_url = latest_status.split("Dashboard ready at ", 1)[1]
                self.dashboard_var.set(f"Dashboard: {dashboard_url}")
            elif latest_status == "System stopped":
                self._reset_runtime_display()

            if self.system is not None:
                self._update_runtime_capabilities()

        if self.monitor_thread and not self.monitor_thread.is_alive() and not self.closing:
            self.start_button.config(state="normal")
            self.stop_button.config(state="disabled")
            self.snapshot_button.config(state="disabled")
            if self.system is not None:
                self.system = None

        self.root.after(50, self._poll_queues)

    def on_close(self):
        """Gracefully close the desktop app."""
        if self.closing:
            return

        self.closing = True
        self.start_button.config(state="disabled")
        self.stop_button.config(state="disabled")
        self.snapshot_button.config(state="disabled")
        self.status_var.set("Closing application...")
        self.feedback_var.set("Closing application...")

        if self.system:
            self.system.stop()

        self._finish_close(attempt=0)

    def _shutdown_navigation_voice(self):
        if self.navigation_voice is None:
            return

        try:
            self.navigation_voice.shutdown()
        except Exception:
            pass

        self.navigation_voice = None

    def _finish_close(self, attempt):
        """Wait briefly for cleanup, then destroy the window."""
        if not self.monitor_thread or not self.monitor_thread.is_alive() or attempt >= 15:
            self._shutdown_navigation_voice()
            self.root.destroy()
            return

        self.root.after(150, lambda: self._finish_close(attempt + 1))


def main():
    """Launch the desktop application."""
    root = tk.Tk()
    app = DriverSafetyDesktopApp(root)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        app.on_close()

        # Pump Tk events briefly so queued shutdown callbacks can finish.
        deadline = time.time() + 2.5
        while time.time() < deadline:
            try:
                root.update()
            except tk.TclError:
                break

            if not app.monitor_thread or not app.monitor_thread.is_alive():
                break

            time.sleep(0.05)

        try:
            if root.winfo_exists():
                root.destroy()
        except tk.TclError:
            pass


if __name__ == "__main__":
    main()
