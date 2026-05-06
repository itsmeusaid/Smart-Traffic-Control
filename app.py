"""
Smart Traffic Dashboard — COLOR-BASED Vehicle Detection + ESP32
================================================================
Detects toy vehicles by COLOR instead of YOLO (which can't see toys).
  • Red vehicles   → EMERGENCY
  • Orange vehicles → EMERGENCY
  • Other colored vehicles (blue, green, white, yellow, etc.) → Normal car
  
This is MUCH faster than YOLO = near-zero latency.

ESP32 Wiring:
  NS Green → D18   |   NS Blue (Stop) → D19
  EW Green → D21   |   EW Blue (Stop) → D22
"""

import cv2
import numpy as np
import time
import threading
import queue
import base64
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO

# ─── Serial Import ────────────────────────────────────────────────────────────
try:
    import serial
    import serial.tools.list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False
    print("[WARN] pyserial not installed → pip install pyserial")

# ─── App Setup ────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["SECRET_KEY"] = "smart-traffic-2025"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# ─── Color Detection Config (HSV Ranges) ─────────────────────────────────────
# These ranges detect your toy cars. Adjust if needed.
# ┌─────────────────────────────────────────────────────────────────────┐
# │  ONLY detect the 4 toy car colors. White/yellow/grass REMOVED     │
# │  to eliminate road markings, lane lines, and grass false positives │
# └─────────────────────────────────────────────────────────────────────┘
COLOR_RANGES = {
    # RED vehicle (emergency) — red wraps in HSV so 2 ranges
    "red_low":  {"lower": np.array([0,   150, 100]), "upper": np.array([8,   255, 255])},
    "red_high": {"lower": np.array([165, 150, 100]), "upper": np.array([180, 255, 255])},
    # ORANGE vehicle (emergency) — tight range to avoid wood/dirt
    "orange":   {"lower": np.array([8,   150, 120]), "upper": np.array([22,  255, 255])},
    # BLUE vehicle (normal) — your blue truck
    "blue":     {"lower": np.array([100, 120, 80]),  "upper": np.array([130, 255, 255])},
    # GREEN vehicle (normal) — VERY tight + high saturation to skip grass
    "green":    {"lower": np.array([45,  150, 100]), "upper": np.array([75,  255, 255])},
}

# Area filters (pixels²) — tuned for toy cars on model road
MIN_VEHICLE_AREA = 2000   # bigger default to skip small noise
MAX_VEHICLE_AREA = 60000

# Shape filters to reject road markings, lines, and irregular blobs
MIN_ASPECT_RATIO = 0.3    # width/height — rejects very thin vertical strips
MAX_ASPECT_RATIO = 3.5    # rejects very thin horizontal lines (road markings)
MIN_SOLIDITY = 0.45       # contour area / convex hull area — rejects hollow/jagged shapes
MIN_EXTENT = 0.25         # contour area / bounding rect area — rejects sparse shapes

EMERGENCY_COLORS = {"red_low", "red_high", "orange"}

# ─── Global State ─────────────────────────────────────────────────────────────
state = {
    "stream_url": "",
    "running": False,
    "lane_counts":     {"Lane 1": 0, "Lane 2": 0, "Lane 3": 0, "Lane 4": 0},
    "lane_emergency":  {"Lane 1": False, "Lane 2": False, "Lane 3": False, "Lane 4": False},
    "lane_vehicles":   {"Lane 1": [], "Lane 2": [], "Lane 3": [], "Lane 4": []},
    "signal_ns": "RED",
    "signal_ew": "RED",
    "lane_signal":     {"Lane 1": "RED", "Lane 2": "RED", "Lane 3": "RED", "Lane 4": "RED"},
    "mode": "auto",
    "ns_green_time": 10,
    "ew_green_time": 10,
    "cycle_phase": "NS",
    "phase_start": 0,
    "min_green": 5,
    "max_green": 30,
    "base_green": 10,
    "per_car_bonus": 2.0,
    "emg_clear_time": 8,    # seconds full green for emergency to clear
    # ── Internal emergency tracking (don't touch) ──
    "_ns_emg_seen": 0,      # timestamp when NS emergency first detected
    "_ew_emg_seen": 0,      # timestamp when EW emergency first detected
    "_dual_phase": "",       # "NS_FIRST" or "EW_FIRST" during dual emergency
    "_dual_started": 0,     # timestamp when dual sequence started
    "_single_emg_lock": "", # prevents timer reset spam during single emergency
    "_dual_reason": "",     # why a side was chosen first (for dashboard display)
    "esp32_connected": False,
    "esp32_port": "COM5",
    "esp32_baud": 115200,
    "last_hw_command": "",
    "min_area": MIN_VEHICLE_AREA,
    "detection_mode": "color",  # "color" or "yolo"
}


# ══════════════════════════════════════════════════════════════════════════════
# THREADED FRAME GRABBER (Eliminates IP Webcam Latency)
# ══════════════════════════════════════════════════════════════════════════════
class FrameGrabber:
    """
    Continuously grabs frames in a background thread.
    Always returns the LATEST frame, discarding old ones.
    This eliminates the IP webcam buffer lag.
    """
    def __init__(self):
        self.cap = None
        self.frame = None
        self.ret = False
        self.running = False
        self._lock = threading.Lock()
        self._thread = None

    def start(self, url):
        self.stop()
        self.cap = cv2.VideoCapture(url)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Try to set lower resolution for speed
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.running = True
        self._thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._thread.start()
        return self.cap.isOpened()

    def stop(self):
        self.running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)
        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.cap = None
        self.frame = None

    def _grab_loop(self):
        while self.running:
            if self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    with self._lock:
                        self.ret = True
                        self.frame = frame
                else:
                    # Reconnect
                    time.sleep(0.5)
                    if self.cap:
                        self.cap.release()
                    self.cap = cv2.VideoCapture(state["stream_url"])
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            else:
                time.sleep(0.1)

    def read(self):
        with self._lock:
            return self.ret, self.frame.copy() if self.frame is not None else None


grabber = FrameGrabber()


# ══════════════════════════════════════════════════════════════════════════════
# COLOR-BASED VEHICLE DETECTION
# ══════════════════════════════════════════════════════════════════════════════
def detect_vehicles_by_color(frame, cx, cy):
    """
    Detect toy vehicles by their color using HSV color space.
    Returns lane_counts, lane_emergency, lane_vehicles, and annotated frame.
    """
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Blur to reduce noise from camera/lighting
    hsv = cv2.GaussianBlur(hsv, (9, 9), 0)

    lane_counts = {"Lane 1": 0, "Lane 2": 0, "Lane 3": 0, "Lane 4": 0}
    lane_emergency = {"Lane 1": False, "Lane 2": False, "Lane 3": False, "Lane 4": False}
    lane_vehicles = {"Lane 1": [], "Lane 2": [], "Lane 3": [], "Lane 4": []}

    annotated = frame.copy()
    min_area = state["min_area"]

    # Track already-counted centroids to avoid double-counting overlapping colors
    counted_centers = []

    for color_name, hsv_range in COLOR_RANGES.items():
        mask = cv2.inRange(hsv, hsv_range["lower"], hsv_range["upper"])

        # For red: combine both ranges
        if color_name == "red_high":
            red_low_mask = cv2.inRange(hsv, COLOR_RANGES["red_low"]["lower"], COLOR_RANGES["red_low"]["upper"])
            mask = cv2.bitwise_or(red_low_mask, mask)
        elif color_name == "red_low":
            continue  # Skip, handled in red_high

        # Morphology to clean noise — bigger kernel for model roads
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > MAX_VEHICLE_AREA:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)

            # ── Shape Filters (reject lines, markings, grass patches) ──
            aspect = bw / max(bh, 1)
            if aspect < MIN_ASPECT_RATIO or aspect > MAX_ASPECT_RATIO:
                continue  # Too thin → road line or strip

            extent = area / max(bw * bh, 1)
            if extent < MIN_EXTENT:
                continue  # Too sparse → not a solid object

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            solidity = area / max(hull_area, 1)
            if solidity < MIN_SOLIDITY:
                continue  # Too jagged/hollow → not a vehicle
            det_cx = x + bw // 2
            det_cy = y + bh // 2

            # Check if we already counted a vehicle near this center
            duplicate = False
            for (px, py) in counted_centers:
                if abs(det_cx - px) < 60 and abs(det_cy - py) < 60:
                    duplicate = True
                    break
            if duplicate:
                continue

            counted_centers.append((det_cx, det_cy))

            # Determine lane
            if det_cx < cx and det_cy < cy:
                lane = "Lane 1"
            elif det_cx >= cx and det_cy < cy:
                lane = "Lane 2"
            elif det_cx < cx and det_cy >= cy:
                lane = "Lane 3"
            else:
                lane = "Lane 4"

            is_emergency = color_name in EMERGENCY_COLORS or color_name == "red_high"

            lane_counts[lane] += 1
            if is_emergency:
                lane_emergency[lane] = True

            # Clean color label
            display_color = color_name.replace("_high", "").replace("_low", "")
            vtype = "EMERGENCY" if is_emergency else "car"
            lane_vehicles[lane].append({"color": display_color, "type": vtype})

            # ── Draw on annotated frame ──
            if is_emergency:
                box_color = (0, 0, 255)  # Red box for emergency
                label = f"EMERGENCY ({display_color})"
            else:
                box_color = (0, 255, 0)  # Green box for normal
                label = f"Vehicle ({display_color})"

            cv2.rectangle(annotated, (x, y), (x + bw, y + bh), box_color, 2)
            # Label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x, y - th - 8), (x + tw + 4, y), box_color, -1)
            cv2.putText(annotated, label, (x + 2, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return lane_counts, lane_emergency, lane_vehicles, annotated


# ══════════════════════════════════════════════════════════════════════════════
# ESP32 SERIAL (Non-Blocking)
# ══════════════════════════════════════════════════════════════════════════════
class ESP32Serial:
    def __init__(self):
        self.ser = None
        self.connected = False
        self.cmd_queue = queue.Queue(maxsize=32)
        self.last_sent = ""
        self._thread = None
        self._stop_event = threading.Event()

    @staticmethod
    def list_ports():
        if not SERIAL_AVAILABLE:
            return []
        return [{"port": p.device, "desc": p.description} for p in serial.tools.list_ports.comports()]

    def connect(self, port, baud=115200):
        if not SERIAL_AVAILABLE:
            return False, "pyserial not installed"
        available = [p.device for p in serial.tools.list_ports.comports()]
        if port not in available:
            return False, f"Port {port} not found. Available: {', '.join(available) or 'None'}"
        try:
            if self.connected:
                self.disconnect()
            self.ser = serial.Serial(port=port, baudrate=baud, timeout=1, write_timeout=1)
            time.sleep(2)
            if self.ser.in_waiting:
                self.ser.read(self.ser.in_waiting)
            self.connected = True
            state["esp32_connected"] = True
            state["esp32_port"] = port
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._writer_loop, daemon=True)
            self._thread.start()
            return True, f"Connected to {port}"
        except serial.SerialException as e:
            err = str(e)
            if "Access is denied" in err or "PermissionError" in err:
                return False, f"Port {port} busy — close Arduino Serial Monitor first"
            return False, f"Serial error: {err}"
        except Exception as e:
            return False, str(e)

    def disconnect(self):
        self._stop_event.set()
        self.connected = False
        state["esp32_connected"] = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)
        if self.ser and self.ser.is_open:
            try:
                self.ser.write(b"ALL_STOP\n")
                time.sleep(0.1)
                self.ser.close()
            except Exception:
                pass

    def send(self, command):
        if not self.connected or command == self.last_sent:
            return
        self.last_sent = command
        try:
            self.cmd_queue.put_nowait(command)
        except queue.Full:
            pass

    def _writer_loop(self):
        while not self._stop_event.is_set():
            try:
                cmd = self.cmd_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                if self.ser and self.ser.is_open:
                    self.ser.write(f"{cmd}\n".encode("utf-8"))
                    self.ser.flush()
                    state["last_hw_command"] = cmd
                    if self.ser.in_waiting:
                        self.ser.readline()
            except serial.SerialException:
                self.connected = False
                state["esp32_connected"] = False
                break
            except Exception:
                pass


esp32 = ESP32Serial()


# ─── Signal Logic ─────────────────────────────────────────────────────────────
def _push_hw():
    if state["signal_ns"] == "GREEN":
        esp32.send("NS_GREEN")
    elif state["signal_ew"] == "GREEN":
        esp32.send("EW_GREEN")
    else:
        esp32.send("ALL_STOP")


def compute_signals():
    """
    Priority Chain:
      1. Manual Override
      2. Single Emergency  → immediate GREEN for that group
      3. DUAL Emergency    → Sequential clearing:
           - First detected gets FULL green (8s) to clear intersection
           - Then second gets FULL green (8s)
           - If both arrive same time → higher density goes first
           - NO rapid switching — one side clears completely, then the other
      4. Normal            → density-based green timing
    """
    lc = state["lane_counts"]
    le = state["lane_emergency"]
    ns_count = lc["Lane 2"] + lc["Lane 4"]
    ew_count = lc["Lane 1"] + lc["Lane 3"]
    ns_emg = le["Lane 2"] or le["Lane 4"]
    ew_emg = le["Lane 1"] or le["Lane 3"]
    now = time.time()
    emg_time = state["emg_clear_time"]  # 8 seconds per side

    # ── Track first-seen time for each emergency ──
    if ns_emg and state["_ns_emg_seen"] == 0:
        state["_ns_emg_seen"] = now
    if not ns_emg:
        state["_ns_emg_seen"] = 0

    if ew_emg and state["_ew_emg_seen"] == 0:
        state["_ew_emg_seen"] = now
    if not ew_emg:
        state["_ew_emg_seen"] = 0

    # Reset dual lock when no emergency remains
    if not ns_emg and not ew_emg:
        state["_dual_phase"] = ""
        state["_dual_started"] = 0

    # ── 1. Manual Override ──
    if state["mode"] == "manual_ns":
        state["signal_ns"], state["signal_ew"] = "GREEN", "RED"
        _update_lane_signals(); _push_hw(); return
    if state["mode"] == "manual_ew":
        state["signal_ns"], state["signal_ew"] = "RED", "GREEN"
        _update_lane_signals(); _push_hw(); return

    # ── 2. Single Emergency ──
    if ns_emg and not ew_emg:
        state["signal_ns"], state["signal_ew"] = "GREEN", "RED"
        state["cycle_phase"] = "NS"
        state["ns_green_time"] = emg_time
        state["ew_green_time"] = emg_time
        # Only reset timer once when emergency first detected
        if state.get("_single_emg_lock") != "NS":
            state["phase_start"] = now
            state["_single_emg_lock"] = "NS"
        _update_lane_signals(); _push_hw(); return

    if ew_emg and not ns_emg:
        state["signal_ns"], state["signal_ew"] = "RED", "GREEN"
        state["cycle_phase"] = "EW"
        state["ns_green_time"] = emg_time
        state["ew_green_time"] = emg_time
        if state.get("_single_emg_lock") != "EW":
            state["phase_start"] = now
            state["_single_emg_lock"] = "EW"
        _update_lane_signals(); _push_hw(); return

    # Clear single lock when not in single emergency
    state["_single_emg_lock"] = ""

    # ── 3. DUAL Emergency — Sequential Clearing ──
    if ns_emg and ew_emg:
        state["ns_green_time"] = emg_time
        state["ew_green_time"] = emg_time

        # Decide who goes FIRST (only once when dual starts)
        if state["_dual_phase"] == "":
            ns_seen = state["_ns_emg_seen"]
            ew_seen = state["_ew_emg_seen"]

            # ─────────────────────────────────────────────────────
            # DECISION LOGIC (Density-first, FCFS tiebreaker):
            #
            # 1. If one side has significantly more congestion
            #    (3+ more cars), that side goes first — ambulance
            #    stuck in bigger jam needs to be freed first.
            #
            # 2. If density is similar (within 2 cars), use FCFS —
            #    whichever emergency was detected first goes first.
            #
            # 3. If both same density AND same time → NS default.
            # ─────────────────────────────────────────────────────
            density_diff = ns_count - ew_count
            DENSITY_THRESHOLD = 3  # cars difference to override FCFS

            if density_diff >= DENSITY_THRESHOLD:
                # NS has way more traffic → clear NS first
                state["_dual_phase"] = "NS_FIRST"
                state["_dual_reason"] = f"NS has more congestion ({ns_count} vs {ew_count})"
            elif density_diff <= -DENSITY_THRESHOLD:
                # EW has way more traffic → clear EW first
                state["_dual_phase"] = "EW_FIRST"
                state["_dual_reason"] = f"EW has more congestion ({ew_count} vs {ns_count})"
            elif ns_seen < ew_seen and ns_seen > 0:
                # Similar density → NS detected first
                state["_dual_phase"] = "NS_FIRST"
                state["_dual_reason"] = "NS emergency detected first (FCFS)"
            elif ew_seen < ns_seen and ew_seen > 0:
                # Similar density → EW detected first
                state["_dual_phase"] = "EW_FIRST"
                state["_dual_reason"] = "EW emergency detected first (FCFS)"
            else:
                # Exact same time, similar density → higher density wins
                if ns_count >= ew_count:
                    state["_dual_phase"] = "NS_FIRST"
                    state["_dual_reason"] = f"Tiebreaker: NS density ({ns_count} >= {ew_count})"
                else:
                    state["_dual_phase"] = "EW_FIRST"
                    state["_dual_reason"] = f"Tiebreaker: EW density ({ew_count} > {ns_count})"

            state["_dual_started"] = now
            state["phase_start"] = now
            print(f"[DUAL EMG] Decision: {state['_dual_phase']} — {state['_dual_reason']}")

        elapsed = now - state["_dual_started"]

        if state["_dual_phase"] == "NS_FIRST":
            if elapsed < emg_time:
                # Phase 1: NS gets full green
                state["signal_ns"], state["signal_ew"] = "GREEN", "RED"
                state["cycle_phase"] = "NS"
                remaining = emg_time - elapsed
            else:
                # Phase 2: EW gets full green
                state["signal_ns"], state["signal_ew"] = "RED", "GREEN"
                state["cycle_phase"] = "EW"
                if elapsed < emg_time + 0.1:
                    state["phase_start"] = now  # Reset timer display for phase 2
                remaining = max(0, (emg_time * 2) - elapsed)

        else:  # EW_FIRST
            if elapsed < emg_time:
                # Phase 1: EW gets full green
                state["signal_ns"], state["signal_ew"] = "RED", "GREEN"
                state["cycle_phase"] = "EW"
                remaining = emg_time - elapsed
            else:
                # Phase 2: NS gets full green
                state["signal_ns"], state["signal_ew"] = "GREEN", "RED"
                state["cycle_phase"] = "NS"
                if elapsed < emg_time + 0.1:
                    state["phase_start"] = now
                remaining = max(0, (emg_time * 2) - elapsed)

        # After both sides cleared (2x emg_time), reset
        if elapsed >= emg_time * 2:
            state["_dual_phase"] = ""
            state["_dual_started"] = 0
            state["phase_start"] = now

        _update_lane_signals(); _push_hw(); return

    # ── 4. Normal — Density-Based Timing ──
    ns_time = min(state["max_green"], max(state["min_green"],
                  state["base_green"] + ns_count * state["per_car_bonus"]))
    ew_time = min(state["max_green"], max(state["min_green"],
                  state["base_green"] + ew_count * state["per_car_bonus"]))
    state["ns_green_time"] = round(ns_time, 1)
    state["ew_green_time"] = round(ew_time, 1)

    elapsed = now - state["phase_start"]

    if state["cycle_phase"] == "NS":
        if elapsed < ns_time:
            state["signal_ns"], state["signal_ew"] = "GREEN", "RED"
        else:
            state["cycle_phase"], state["phase_start"] = "EW", now
            state["signal_ns"], state["signal_ew"] = "RED", "GREEN"
    else:
        if elapsed < ew_time:
            state["signal_ns"], state["signal_ew"] = "RED", "GREEN"
        else:
            state["cycle_phase"], state["phase_start"] = "NS", now
            state["signal_ns"], state["signal_ew"] = "GREEN", "RED"

    _update_lane_signals()
    _push_hw()


def _update_lane_signals():
    """Update individual lane signal status based on group signals."""
    state["lane_signal"]["Lane 1"] = state["signal_ew"]  # EW group
    state["lane_signal"]["Lane 2"] = state["signal_ns"]  # NS group
    state["lane_signal"]["Lane 3"] = state["signal_ew"]  # EW group
    state["lane_signal"]["Lane 4"] = state["signal_ns"]  # NS group


# ─── Processing Thread ────────────────────────────────────────────────────────
def process_stream():
    frame_count = 0

    while state["running"]:
        try:
            ret, frame = grabber.read()
            if not ret or frame is None:
                time.sleep(0.1)
                continue

            frame_count += 1
            if frame_count % 2 != 0:  # Process every 2nd frame (fast enough with color detection)
                continue

            h, w = frame.shape[:2]
            cx, cy = w // 2, h // 2

            # ── Color-Based Detection ──
            lc, le, lv, annotated = detect_vehicles_by_color(frame, cx, cy)

            # Draw lane dividers
            cv2.line(annotated, (cx, 0), (cx, h), (255, 255, 255), 2)
            cv2.line(annotated, (0, cy), (w, cy), (255, 255, 255), 2)

            # Lane labels with signal status
            ns_sig = state["signal_ns"]
            ew_sig = state["signal_ew"]

            def sig_color(sig):
                return (0, 255, 0) if sig == "GREEN" else (0, 0, 255)

            cv2.putText(annotated, f"L1 [EW] {ew_sig}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, sig_color(ew_sig), 2)
            cv2.putText(annotated, f"L2 [NS] {ns_sig}", (cx + 10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, sig_color(ns_sig), 2)
            cv2.putText(annotated, f"L3 [EW] {ew_sig}", (10, cy + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, sig_color(ew_sig), 2)
            cv2.putText(annotated, f"L4 [NS] {ns_sig}", (cx + 10, cy + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, sig_color(ns_sig), 2)

            # Vehicle count overlay per lane
            for i, (lane, count) in enumerate(lc.items()):
                positions = [(10, 55), (cx+10, 55), (10, cy+50), (cx+10, cy+50)]
                pos = positions[i]
                emg_txt = " [EMG!]" if le[lane] else ""
                cv2.putText(annotated, f"Cars: {count}{emg_txt}", pos,
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            state["lane_counts"] = lc
            state["lane_emergency"] = le
            state["lane_vehicles"] = lv

            compute_signals()

            # Encode frame
            _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 65])
            b64 = base64.b64encode(buf).decode("utf-8")

            elapsed = time.time() - state["phase_start"]
            phase_time = state["ns_green_time"] if state["cycle_phase"] == "NS" else state["ew_green_time"]
            remaining = max(0, phase_time - elapsed)

            socketio.emit("update", {
                "frame": b64,
                "lane_counts": lc,
                "lane_emergency": le,
                "lane_vehicles": lv,
                "lane_signal": state["lane_signal"],
                "signal_ns": state["signal_ns"],
                "signal_ew": state["signal_ew"],
                "ns_green_time": state["ns_green_time"],
                "ew_green_time": state["ew_green_time"],
                "cycle_phase": state["cycle_phase"],
                "remaining": round(remaining, 1),
                "mode": state["mode"],
                "dual_emergency": state["_dual_phase"] != "",
                "dual_phase": state["_dual_phase"],
                "dual_reason": state["_dual_reason"],
                "esp32_connected": state["esp32_connected"],
                "last_hw_command": state["last_hw_command"],
            })

        except Exception as e:
            print(f"[ERR] {e}")
            time.sleep(0.1)

        time.sleep(0.05)  # ~20 fps


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/connect", methods=["POST"])
def connect_stream():
    url = (request.json or {}).get("url", "").strip()
    if not url:
        return jsonify({"ok": False, "error": "Empty URL"}), 400

    state["stream_url"] = url
    state["running"] = False
    time.sleep(0.3)

    ok = grabber.start(url)
    if not ok:
        return jsonify({"ok": False, "error": "Cannot open stream — check URL and IP Webcam app"}), 400

    state["running"] = True
    state["phase_start"] = time.time()
    threading.Thread(target=process_stream, daemon=True).start()
    return jsonify({"ok": True})


@app.route("/api/disconnect", methods=["POST"])
def disconnect_stream():
    state["running"] = False
    time.sleep(0.3)
    grabber.stop()
    return jsonify({"ok": True})


@app.route("/api/override", methods=["POST"])
def override_route():
    mode = (request.json or {}).get("mode", "auto")
    if mode in ("auto", "manual_ns", "manual_ew"):
        state["mode"] = mode
        if mode == "auto":
            state["phase_start"] = time.time()
    return jsonify({"ok": True, "mode": state["mode"]})


@app.route("/api/settings", methods=["POST"])
def update_settings():
    """Adjust detection sensitivity from dashboard."""
    data = request.json or {}
    if "min_area" in data:
        state["min_area"] = max(100, min(10000, int(data["min_area"])))
    return jsonify({"ok": True, "min_area": state["min_area"]})


# ── ESP32 Routes ──────────────────────────────────────────────────────────────
@app.route("/api/esp32/ports", methods=["GET"])
def esp32_ports():
    return jsonify({"ports": ESP32Serial.list_ports()})

@app.route("/api/esp32/connect", methods=["POST"])
def esp32_connect():
    data = request.json or {}
    port = data.get("port", state["esp32_port"])
    ok, msg = esp32.connect(port, data.get("baud", state["esp32_baud"]))
    return jsonify({"ok": ok, "message": msg, "port": port})

@app.route("/api/esp32/disconnect", methods=["POST"])
def esp32_disconnect():
    esp32.disconnect()
    return jsonify({"ok": True})


# ─── Entry ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  STMS — Smart Traffic Management System")
    print("  Detection: COLOR-BASED (optimized for toy vehicles)")
    print("  Emergency: Red & Orange vehicles")
    print("=" * 60)

    ports = ESP32Serial.list_ports()
    if ports:
        print(f"\n  Available COM ports:")
        for p in ports:
            print(f"    {p['port']} — {p['desc']}")
    else:
        print("\n  No COM ports found")

    ok, msg = esp32.connect(state["esp32_port"], state["esp32_baud"])
    print(f"  ESP32: {msg}\n")

    try:
        socketio.run(app, host="0.0.0.0", port=5000, debug=False)
    finally:
        esp32.disconnect()
        grabber.stop()