"""
Smart Traffic Dashboard — 2 Signal Group Controller + ESP32 Hardware
=====================================================================
"""

import cv2
import time
import threading
import queue
import base64
from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO
from ultralytics import YOLO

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

model = YOLO("yolov8n.pt")

state = {
    "stream_url": "",
    "running": False,
    "lane_counts": {"Lane 1": 0, "Lane 2": 0, "Lane 3": 0, "Lane 4": 0},
    "lane_emergency": {"Lane 1": False, "Lane 2": False, "Lane 3": False, "Lane 4": False},
    "signal_ns": "RED",
    "signal_ew": "RED",
    "mode": "auto",
    "ns_green_time": 10,
    "ew_green_time": 10,
    "cycle_phase": "NS",
    "phase_start": 0,
    "min_green": 5,
    "max_green": 30,
    "base_green": 10,
    "per_car_bonus": 1.5,
    "esp32_connected": False,
    "esp32_port": "COM5",
    "esp32_baud": 115200,
    "last_hw_command": "",
}

cap_lock = threading.Lock()
cap = None

EMERGENCY_CLASSES = {5, 7}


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
        """List all available COM ports."""
        if not SERIAL_AVAILABLE:
            return []
        ports = serial.tools.list_ports.comports()
        return [{"port": p.device, "desc": p.description, "hwid": p.hwid} for p in ports]

    def connect(self, port, baud=115200):
        if not SERIAL_AVAILABLE:
            return False, "pyserial not installed. Run: pip install pyserial"

        # Check if port exists
        available = [p.device for p in serial.tools.list_ports.comports()]
        if port not in available:
            avail_str = ", ".join(available) if available else "None found"
            return False, f"Port {port} not found. Available ports: {avail_str}"

        try:
            # Disconnect existing connection first
            if self.connected:
                self.disconnect()

            self.ser = serial.Serial(
                port=port,
                baudrate=baud,
                timeout=1,
                write_timeout=1,
            )
            time.sleep(2)  # ESP32 resets on connect

            # Flush boot messages
            if self.ser.in_waiting:
                boot = self.ser.read(self.ser.in_waiting).decode("utf-8", errors="ignore")
                print(f"[ESP32] Boot: {boot.strip()}")

            self.connected = True
            state["esp32_connected"] = True
            state["esp32_port"] = port
            print(f"[ESP32] Connected on {port}")

            self._stop_event.clear()
            self._thread = threading.Thread(target=self._writer_loop, daemon=True)
            self._thread.start()

            return True, f"Connected to {port}"

        except serial.SerialException as e:
            err = str(e)
            if "Access is denied" in err or "PermissionError" in err:
                return False, f"Port {port} is busy. Close Arduino Serial Monitor first, then retry."
            elif "FileNotFoundError" in err:
                return False, f"Port {port} not found. Check USB cable."
            else:
                return False, f"Serial error: {err}"
        except Exception as e:
            return False, f"Unexpected error: {str(e)}"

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
        print("[ESP32] Disconnected.")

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
                    # Read ACK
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
def get_lane(cx, cy, mid_x, mid_y):
    if cx < mid_x and cy < mid_y:
        return "Lane 1"
    elif cx >= mid_x and cy < mid_y:
        return "Lane 2"
    elif cx < mid_x and cy >= mid_y:
        return "Lane 3"
    else:
        return "Lane 4"


def _push_hw():
    if state["signal_ns"] == "GREEN":
        esp32.send("NS_GREEN")
    elif state["signal_ew"] == "GREEN":
        esp32.send("EW_GREEN")
    else:
        esp32.send("ALL_STOP")


def compute_signals():
    lc = state["lane_counts"]
    le = state["lane_emergency"]
    ns_count = lc["Lane 2"] + lc["Lane 4"]
    ew_count = lc["Lane 1"] + lc["Lane 3"]
    ns_emg = le["Lane 2"] or le["Lane 4"]
    ew_emg = le["Lane 1"] or le["Lane 3"]

    if state["mode"] == "manual_ns":
        state["signal_ns"], state["signal_ew"] = "GREEN", "RED"
        _push_hw(); return
    if state["mode"] == "manual_ew":
        state["signal_ns"], state["signal_ew"] = "RED", "GREEN"
        _push_hw(); return

    if ns_emg and not ew_emg:
        state["signal_ns"], state["signal_ew"] = "GREEN", "RED"
        state["cycle_phase"], state["phase_start"] = "NS", time.time()
        _push_hw(); return
    if ew_emg and not ns_emg:
        state["signal_ns"], state["signal_ew"] = "RED", "GREEN"
        state["cycle_phase"], state["phase_start"] = "EW", time.time()
        _push_hw(); return
    if ns_emg and ew_emg:
        if ns_count >= ew_count:
            state["signal_ns"], state["signal_ew"] = "GREEN", "RED"
        else:
            state["signal_ns"], state["signal_ew"] = "RED", "GREEN"
        _push_hw(); return

    ns_time = min(state["max_green"], max(state["min_green"],
                  state["base_green"] + ns_count * state["per_car_bonus"]))
    ew_time = min(state["max_green"], max(state["min_green"],
                  state["base_green"] + ew_count * state["per_car_bonus"]))
    state["ns_green_time"] = round(ns_time, 1)
    state["ew_green_time"] = round(ew_time, 1)

    elapsed = time.time() - state["phase_start"]

    if state["cycle_phase"] == "NS":
        if elapsed < ns_time:
            state["signal_ns"], state["signal_ew"] = "GREEN", "RED"
        else:
            state["cycle_phase"], state["phase_start"] = "EW", time.time()
            state["signal_ns"], state["signal_ew"] = "RED", "GREEN"
    else:
        if elapsed < ew_time:
            state["signal_ns"], state["signal_ew"] = "RED", "GREEN"
        else:
            state["cycle_phase"], state["phase_start"] = "NS", time.time()
            state["signal_ns"], state["signal_ew"] = "GREEN", "RED"

    _push_hw()


# ─── Video Thread ─────────────────────────────────────────────────────────────
def process_stream():
    global cap
    frame_count = 0

    while state["running"]:
        try:
            with cap_lock:
                if cap is None or not cap.isOpened():
                    time.sleep(0.5); continue
                ret, frame = cap.read()

            if not ret:
                with cap_lock:
                    if cap: cap.release()
                    cap = cv2.VideoCapture(state["stream_url"])
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                time.sleep(0.3); continue

            frame_count += 1
            if frame_count % 3 != 0:
                continue

            h, w, _ = frame.shape
            cx, cy = w // 2, h // 2

            results = model(frame, imgsz=320, classes=[2, 5, 7], conf=0.15, verbose=False)

            lc = {"Lane 1": 0, "Lane 2": 0, "Lane 3": 0, "Lane 4": 0}
            le = {"Lane 1": False, "Lane 2": False, "Lane 3": False, "Lane 4": False}

            if results and results[0].boxes:
                for box in results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    lane = get_lane((x1+x2)/2, (y1+y2)/2, cx, cy)
                    lc[lane] += 1
                    if int(box.cls[0]) in EMERGENCY_CLASSES:
                        le[lane] = True
                annotated = results[0].plot()
            else:
                annotated = frame.copy()

            cv2.line(annotated, (cx, 0), (cx, h), (255, 255, 255), 2)
            cv2.line(annotated, (0, cy), (w, cy), (255, 255, 255), 2)
            cv2.putText(annotated, "L1 (EW)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
            cv2.putText(annotated, "L2 (NS)", (cx+10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
            cv2.putText(annotated, "L3 (EW)", (10, cy+25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
            cv2.putText(annotated, "L4 (NS)", (cx+10, cy+25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

            state["lane_counts"] = lc
            state["lane_emergency"] = le
            compute_signals()

            _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
            b64 = base64.b64encode(buf).decode("utf-8")

            elapsed = time.time() - state["phase_start"]
            phase_time = state["ns_green_time"] if state["cycle_phase"] == "NS" else state["ew_green_time"]
            remaining = max(0, phase_time - elapsed)

            socketio.emit("update", {
                "frame": b64,
                "lane_counts": lc,
                "lane_emergency": le,
                "signal_ns": state["signal_ns"],
                "signal_ew": state["signal_ew"],
                "ns_green_time": state["ns_green_time"],
                "ew_green_time": state["ew_green_time"],
                "cycle_phase": state["cycle_phase"],
                "remaining": round(remaining, 1),
                "mode": state["mode"],
                "esp32_connected": state["esp32_connected"],
                "last_hw_command": state["last_hw_command"],
            })
        except Exception:
            time.sleep(0.2)
        time.sleep(0.03)


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/connect", methods=["POST"])
def connect_stream():
    global cap
    url = (request.json or {}).get("url", "").strip()
    if not url:
        return jsonify({"ok": False, "error": "Empty URL"}), 400

    state["stream_url"] = url
    state["running"] = False
    time.sleep(0.5)

    with cap_lock:
        if cap: cap.release()
        cap = cv2.VideoCapture(url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        return jsonify({"ok": False, "error": "Cannot open stream"}), 400

    state["running"] = True
    state["phase_start"] = time.time()
    threading.Thread(target=process_stream, daemon=True).start()
    return jsonify({"ok": True})


@app.route("/api/disconnect", methods=["POST"])
def disconnect_stream():
    global cap
    state["running"] = False
    time.sleep(0.3)
    with cap_lock:
        if cap: cap.release(); cap = None
    return jsonify({"ok": True})


@app.route("/api/override", methods=["POST"])
def override_route():
    mode = (request.json or {}).get("mode", "auto")
    if mode in ("auto", "manual_ns", "manual_ew"):
        state["mode"] = mode
        if mode == "auto":
            state["phase_start"] = time.time()
    return jsonify({"ok": True, "mode": state["mode"]})


# ── ESP32 Routes ──────────────────────────────────────────────────────────────
@app.route("/api/esp32/ports", methods=["GET"])
def esp32_ports():
    """List available COM ports — helps user find correct port."""
    ports = ESP32Serial.list_ports()
    return jsonify({"ports": ports})


@app.route("/api/esp32/connect", methods=["POST"])
def esp32_connect():
    data = request.json or {}
    port = data.get("port", state["esp32_port"])
    baud = data.get("baud", state["esp32_baud"])
    ok, msg = esp32.connect(port, baud)
    return jsonify({"ok": ok, "message": msg, "port": port})


@app.route("/api/esp32/disconnect", methods=["POST"])
def esp32_disconnect():
    esp32.disconnect()
    return jsonify({"ok": True})


# ─── Entry ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("[INIT] Available COM ports:")
    for p in ESP32Serial.list_ports():
        print(f"       {p['port']} — {p['desc']}")
    print()

    # Try auto-connect (won't crash if fails)
    ok, msg = esp32.connect(state["esp32_port"], state["esp32_baud"])
    print(f"[INIT] ESP32: {msg}")

    try:
        socketio.run(app, host="0.0.0.0", port=5000, debug=False)
    finally:
        esp32.disconnect()