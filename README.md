# AI-Powered Smart Traffic Management System (STMS)

This project is an intelligent traffic control system that uses **Computer Vision** to detect vehicle density and prioritize emergency vehicles in real-time. It integrates a web-based dashboard with physical **ESP32 hardware** to simulate a smart city intersection[cite: 1, 2, 4].

---

## 🚀 Key Features

*   **Real-Time Vehicle Detection:** Utilizes **YOLOv8** (You Only Look Once) for high-speed object detection of cars, trucks, and buses[cite: 3].
*   **Color-Based Emergency Detection:** Specialized logic to identify toy emergency vehicles (Red/Orange) with near-zero latency[cite: 2].
*   **Adaptive Signal Timing:** Automatically calculates Green light duration based on the number of vehicles in each lane[cite: 2, 3].
*   **Hardware Integration:** Communicates via Serial to an **ESP32 microcontroller** to control physical LEDs representing traffic signals[cite: 4].
*   **Interactive Dashboard:** A modern UI built with **Flask** and **SocketIO** for real-time monitoring and manual override[cite: 2, 5].

---

## 🛠️ Tech Stack

*   **AI/ML:** Python, YOLOv8, OpenCV
*   **Backend:** Flask, Flask-SocketIO, PySerial[cite: 2, 3]
*   **Frontend:** HTML5, CSS3 (Modern Glassmorphic UI), JavaScript[cite: 5]
*   **Hardware:** ESP32, C++ (Arduino IDE)[cite: 4]

---

## 📂 Project Structure & Files to Keep

Based on your current directory, ensure you keep the following[cite: 1]:

*   **app.py / test_ai.py:** The main processing logic and web server[cite: 2, 3].
*   **yolov8n.pt:** The trained weights for vehicle detection[cite: 3].
*   **esp32_traffic/:** Contains the `.ino` code for the microcontroller[cite: 4].
*   **templates/:** Contains the dashboard UI (`index.html`)[cite: 5].
*   **requirements.txt:** (Create this) Run `pip freeze > requirements.txt` so you can reinstall your environment later.
*   **IGNORE:** The `venv/` folder (it is large and can be recreated)[cite: 1].

---

## 🚦 How it Works

1.  **Input:** The system grabs a live stream from an IP camera or webcam[cite: 2].
2.  **Detection:** YOLOv8 counts cars in 4 defined quadrants (Lanes 1-4)[cite: 3].
3.  **Logic:**
    *   If an emergency vehicle is detected, that lane gets an immediate **GREEN** signal[cite: 2].
    *   If two emergencies occur, it clears them sequentially based on density[cite: 2].
4.  **Action:** The calculated signal state is sent to the ESP32 to update physical lights[cite: 4].