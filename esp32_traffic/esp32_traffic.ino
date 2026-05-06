// ─── Pin Definitions ─────────────────────────────────────────────────────────
#define NS_GREEN_PIN  18
#define NS_BLUE_PIN   19   // STOP indicator
#define EW_GREEN_PIN  21
#define EW_BLUE_PIN   22   // STOP indicator

// ─── State Tracking ──────────────────────────────────────────────────────────
String inputBuffer = "";
String currentState = "";

// ─── Startup Blink (Hardware Self-Test) ──────────────────────────────────────
void startupBlink() {
  for (int i = 0; i < 3; i++) {
    digitalWrite(NS_GREEN_PIN, HIGH);
    digitalWrite(NS_BLUE_PIN, HIGH);
    digitalWrite(EW_GREEN_PIN, HIGH);
    digitalWrite(EW_BLUE_PIN, HIGH);
    delay(150);
    digitalWrite(NS_GREEN_PIN, LOW);
    digitalWrite(NS_BLUE_PIN, LOW);
    digitalWrite(EW_GREEN_PIN, LOW);
    digitalWrite(EW_BLUE_PIN, LOW);
    delay(150);
  }
}

// ─── Signal Setters ──────────────────────────────────────────────────────────
void setNS_Green() {
  // NS → GREEN (go),  EW → BLUE (stop)
  digitalWrite(NS_GREEN_PIN, HIGH);
  digitalWrite(NS_BLUE_PIN,  LOW);
  digitalWrite(EW_GREEN_PIN, LOW);
  digitalWrite(EW_BLUE_PIN,  HIGH);
}

void setEW_Green() {
  // EW → GREEN (go),  NS → BLUE (stop)
  digitalWrite(NS_GREEN_PIN, LOW);
  digitalWrite(NS_BLUE_PIN,  HIGH);
  digitalWrite(EW_GREEN_PIN, HIGH);
  digitalWrite(EW_BLUE_PIN,  LOW);
}

void setAllStop() {
  // Default safe state: both groups STOP
  digitalWrite(NS_GREEN_PIN, LOW);
  digitalWrite(NS_BLUE_PIN,  HIGH);
  digitalWrite(EW_GREEN_PIN, LOW);
  digitalWrite(EW_BLUE_PIN,  HIGH);
}

// ─── Setup ───────────────────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);

  pinMode(NS_GREEN_PIN, OUTPUT);
  pinMode(NS_BLUE_PIN,  OUTPUT);
  pinMode(EW_GREEN_PIN, OUTPUT);
  pinMode(EW_BLUE_PIN,  OUTPUT);

  // Self-test blink
  startupBlink();

  // Default: all STOP
  setAllStop();
  currentState = "ALL_STOP";

  Serial.println("ESP32_TRAFFIC_READY");
}

// ─── Main Loop ───────────────────────────────────────────────────────────────
void loop() {
  while (Serial.available() > 0) {
    char c = Serial.read();

    if (c == '\n' || c == '\r') {
      inputBuffer.trim();

      if (inputBuffer.length() > 0) {
        processCommand(inputBuffer);
        inputBuffer = "";
      }
    } else {
      inputBuffer += c;

      // Safety: prevent buffer overflow from garbage data
      if (inputBuffer.length() > 32) {
        inputBuffer = "";
      }
    }
  }
}

// ─── Command Processor ───────────────────────────────────────────────────────
void processCommand(String cmd) {
  // Only act if state actually changed (avoid redundant pin writes)
  if (cmd == "NS_GREEN" && currentState != "NS_GREEN") {
    setNS_Green();
    currentState = "NS_GREEN";
    Serial.println("ACK:NS_GREEN");
  }
  else if (cmd == "EW_GREEN" && currentState != "EW_GREEN") {
    setEW_Green();
    currentState = "EW_GREEN";
    Serial.println("ACK:EW_GREEN");
  }
  else if (cmd == "ALL_STOP" && currentState != "ALL_STOP") {
    setAllStop();
    currentState = "ALL_STOP";
    Serial.println("ACK:ALL_STOP");
  }
  else if (cmd == "PING") {
    // Health check from Flask
    Serial.println("PONG");
  }
  // Ignore unknown or duplicate commands silently
}
