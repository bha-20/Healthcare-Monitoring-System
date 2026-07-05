/*
  ESP32 Health Monitor Firmware (WiFi + BP + MAX30102)
  -----------------------------------------------------
  This sketch extends the original button/UART-based firmware with WiFi command control.

  ### Supported remote commands (HTTP + raw TCP)
  - MEASURE_TEMP       : Trigger MAX30102 temperature-only mode
  - MEASURE_TEMP_SPO2  : Trigger MAX30102 temperature + SpO2 mode
  - MEASURE_BP_TEMP    : Trigger BP sequence first, then MAX30102 temperature mode

  ### Gesture v2.0 mapping (8 symptoms -> 3 command types)
  - Fever         -> MEASURE_TEMP
  - Cough         -> MEASURE_TEMP_SPO2
  - Runny Nose    -> MEASURE_TEMP
  - Headache      -> MEASURE_BP_TEMP
  - Eye Irritation-> MEASURE_TEMP
  - Chest Pain    -> MEASURE_TEMP_SPO2
  - Stomach Ache  -> MEASURE_TEMP
  - Throat Pain   -> MEASURE_TEMP

  ### Optional extended protocol (backward compatible)
  - MEASURE_TEMP:FEVER
  - MEASURE_TEMP_SPO2:CHEST_PAIN
  - MEASURE_BP_TEMP:HEADACHE

  ### Network behavior
  - Raw TCP: connect to ESP32_IP:ESP32_PORT and send a command line, e.g. "MEASURE_TEMP\n"
  - HTTP:
      POST /command with JSON body: {"command":"MEASURE_TEMP"}
      GET  /?command=MEASURE_TEMP (fallback style)

  ### Upload/configure steps
  1) Select board: ESP32 Dev Module (or your ESP32 target board)
  2) Update WIFI_SSID / WIFI_PASSWORD below
  3) Verify library dependencies are installed:
     - LiquidCrystal_I2C
     - DFRobot_MAX30102
  4) Upload via Arduino IDE
  5) Open Serial Monitor @115200 to observe connection and command logs
*/

#include <HardwareSerial.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include "DFRobot_MAX30102.h"
#include <WiFi.h>

// ==============================
// WiFi Configuration (EDIT THIS)
// ==============================
#define WIFI_SSID "YOUR_WIFI_SSID"
#define WIFI_PASSWORD "YOUR_WIFI_PASSWORD"
#define ESP32_SERVER_PORT 5000

// Define the UART pins for Serial2
#define RXD2 16
#define TXD2 17

// Define pins for Button 1 and BP Power Control
#define BUTTON1_PIN 23
#define BP_POWER1_PIN 13

// Define pins for Button 2 and BP Output Control (Pin 27)
#define BUTTON2_PIN 19
#define OUTPUT2_PIN 27

// LCD (20x4 I2C)
LiquidCrystal_I2C lcd(0x27, 20, 4);

// UART2 object for BP Sensor
HardwareSerial BPSensor(2);

// MAX30102 Sensor Object
DFRobot_MAX30102 particleSensor;

// WiFi server for both HTTP and raw TCP client handling
WiFiServer wifiServer(ESP32_SERVER_PORT);

// String to hold incoming BP UART lines
String incomingLine = "";

// Parsed BP data
int sysValue = 0;
int diaValue = 0;
int bpPulseValue = 0;

// MAX30102 data
float temperature = 0;
int32_t SPO2 = 0;
int8_t SPO2Valid = 0;
int32_t heartRate = 0;
int8_t heartRateValid = 0;
int fingerDetected = 0;

// Timing & debounce
bool skipNextSys = false;
bool skipNextDia = false;
bool skipNextPulse = false;

const unsigned long debounceDelay = 50;
const unsigned long PULSE_DURATION = 1000;

// Flow states for original + WiFi-driven logic
enum SystemMode { MODE_BP, MODE_MAX30102_WAIT, MODE_MAX30102_ACTIVE };
SystemMode currentMode = MODE_BP;
unsigned long bpDisplayTimer = 0;

// Which MAX30102 readout style should be shown after transition
enum MaxDisplayMode { MAX_SHOW_FULL, MAX_SHOW_TEMP_ONLY, MAX_SHOW_TEMP_SPO2 };
MaxDisplayMode maxDisplayMode = MAX_SHOW_FULL;
MaxDisplayMode pendingAfterBPMode = MAX_SHOW_FULL;

// Track trigger source for clarity/debug
enum TriggerSource { TRIGGER_BUTTON, TRIGGER_WIFI };
TriggerSource activeTriggerSource = TRIGGER_BUTTON;

// Optional enhanced protocol context from commands like:
//   MEASURE_TEMP:FEVER
//   MEASURE_TEMP_SPO2:CHEST_PAIN
// If symptom is omitted, firmware remains backward compatible.
String activeWiFiSymptom = "";

// LCD/serial refresh timer for MAX30102
unsigned long lastDisplayUpdateTimer = 0;

// WiFi connection re-check timer
unsigned long lastWiFiCheckTimer = 0;

// Button states
int button1State = HIGH;
int lastButton1State = HIGH;
unsigned long lastDebounceTime1 = 0;
bool isPulsing1 = false;
unsigned long pulseStartTime1 = 0;

int button2State = HIGH;
int lastButton2State = HIGH;
unsigned long lastDebounceTime2 = 0;
bool isPulsing2 = false;
unsigned long pulseStartTime2 = 0;

// Automatic double pulse state
int autoSequenceState = 0;
unsigned long autoSequenceTimer = 0;

// --------------------------
// Utility helper declarations
// --------------------------
void drawWiFiStatusOnRow0();
void displayBPScreen();
void resetToBPMode();
void parseDataLine(String line);
void connectWiFiWithLCD();
void ensureWiFiConnection();
void handleWiFiClients();
String extractCommandFromHttp(const String &request);
String parseCommandFromBody(const String &body);
String parseCommandFromPath(const String &path);
String urlDecode(const String &src);
String normalizeCommand(String cmd);
void splitCommandAndSymptom(const String &rawCommand, String &baseCommand, String &symptom);
String sanitizeSymptom(const String &symptomRaw);
String compactForLcd(String text, uint8_t maxLen);
uint8_t calculateMeasurementProgress();
String handleCommand(String cmd);
void showWiFiCommandMessage(const String &command, const String &symptom);
void showMaxPrompt();
void safeOverrideCurrentFlow();
void startBPPowerPulse();
void sendHttpResponse(WiFiClient &client, int statusCode, const String &body);

void setup() {
  Serial.begin(115200);

  // Initialize UART2 for BP sensor
  BPSensor.begin(115200, SERIAL_8N1, RXD2, TXD2);

  pinMode(BUTTON1_PIN, INPUT_PULLUP);
  pinMode(BP_POWER1_PIN, OUTPUT);
  digitalWrite(BP_POWER1_PIN, LOW);

  pinMode(BUTTON2_PIN, INPUT_PULLUP);
  pinMode(OUTPUT2_PIN, OUTPUT);
  digitalWrite(OUTPUT2_PIN, LOW);

  // Initialize LCD
  lcd.begin();
  lcd.backlight();

  // WiFi connect + status screen
  connectWiFiWithLCD();

  // Start WiFi server
  wifiServer.begin();
  wifiServer.setNoDelay(true);

  // Initialize MAX30102
  while (!particleSensor.begin()) {
    Serial.println("MAX30102 not found");
    lcd.clear();
    lcd.setCursor(0, 0);
    lcd.print("MAX30102 Not Found!");
    lcd.setCursor(0, 1);
    lcd.print("Check wiring...");
    drawWiFiStatusOnRow0();
    delay(1000);
  }

  particleSensor.sensorConfiguration(50, SAMPLEAVG_4, MODE_MULTILED, SAMPLERATE_100, PULSEWIDTH_411, ADCRANGE_16384);

  displayBPScreen();
  Serial.println("System initialized. Waiting for BP data / WiFi commands...");
}

void loop() {
  // 1) Always handle incoming WiFi requests first (command can override ongoing flow)
  handleWiFiClients();

  // 2) Maintain WiFi connectivity in background
  ensureWiFiConnection();

  // 3) Core sensor flow
  if (currentMode == MODE_BP) {
    while (BPSensor.available()) {
      char c = BPSensor.read();
      if (c == '\n') {
        parseDataLine(incomingLine);
        incomingLine = "";
      } else if (c != '\r') {
        incomingLine += c;
      }
    }
  }
  else if (currentMode == MODE_MAX30102_WAIT) {
    if (millis() - bpDisplayTimer > 5000) {
      currentMode = MODE_MAX30102_ACTIVE;
      showMaxPrompt();
      Serial.println("Switched to MAX30102 mode. Waiting for finger...");
    }
  }
  else if (currentMode == MODE_MAX30102_ACTIVE) {
    temperature = particleSensor.readTemperatureC();
    fingerDetected = particleSensor.getIR();
    particleSensor.heartrateAndOxygenSaturation(&SPO2, &SPO2Valid, &heartRate, &heartRateValid);

    if (millis() - lastDisplayUpdateTimer >= 500) {
      lastDisplayUpdateTimer = millis();

      // Debug print
      Serial.print("IR: "); Serial.print(fingerDetected);
      if (fingerDetected > 30000) {
        Serial.print(" | Temp: "); Serial.print(temperature, 1);
        Serial.print(" C | HR: "); Serial.print(heartRate);
        Serial.print(" (Val:"); Serial.print(heartRateValid);
        Serial.print(") | SpO2: "); Serial.print(SPO2);
        Serial.print(" (Val:"); Serial.print(SPO2Valid);
        Serial.println(")");
      } else {
        Serial.println(" (NO FINGER)");
      }

      // LCD update according to selected display mode
      if (fingerDetected < 30000) {
        lcd.setCursor(0, 0); lcd.print("Waiting Finger...  ");
        drawWiFiStatusOnRow0();
        lcd.setCursor(0, 1); lcd.print("Place on MAX30102  ");
        lcd.setCursor(0, 2); lcd.print("Progress:   0%     ");
        if (activeWiFiSymptom.length() > 0) {
          lcd.setCursor(0, 3); lcd.print("Sym:"); lcd.print(compactForLcd(activeWiFiSymptom, 16)); lcd.print(" ");
        } else {
          lcd.setCursor(0, 3); lcd.print("Source: WiFi/Button");
        }
      } else {
        uint8_t progress = calculateMeasurementProgress();

        if (maxDisplayMode == MAX_SHOW_TEMP_ONLY) {
          lcd.setCursor(0, 0); lcd.print("Measuring Temp...  ");
          drawWiFiStatusOnRow0();
          lcd.setCursor(0, 1); lcd.print("Temp: "); lcd.print(temperature, 1); lcd.print(" C     ");
          if (activeWiFiSymptom.length() > 0) {
            lcd.setCursor(0, 2); lcd.print("Sym:"); lcd.print(compactForLcd(activeWiFiSymptom, 16)); lcd.print(" ");
          } else {
            lcd.setCursor(0, 2); lcd.print("SpO2: N/A          ");
          }
          lcd.setCursor(0, 3); lcd.print("Progress: "); lcd.print(progress); lcd.print("%   ");
        }
        else if (maxDisplayMode == MAX_SHOW_TEMP_SPO2) {
          lcd.setCursor(0, 0); lcd.print("Temp + SpO2 Mode   ");
          drawWiFiStatusOnRow0();
          lcd.setCursor(0, 1); lcd.print("Temp: "); lcd.print(temperature, 1); lcd.print(" C     ");
          lcd.setCursor(0, 2); lcd.print("SpO2: ");
          if (SPO2Valid && SPO2 > 80 && SPO2 <= 100) {
            lcd.print(SPO2); lcd.print("%      ");
          } else {
            lcd.print("Calc...     ");
          }
          lcd.setCursor(0, 3); lcd.print("Progress: "); lcd.print(progress); lcd.print("%   ");
        }
        else {
          // Original full display mode + explicit progress indicator
          lcd.setCursor(0, 0); lcd.print("Reading Health Data");
          drawWiFiStatusOnRow0();

          lcd.setCursor(0, 1); lcd.print("Temp: "); lcd.print(temperature, 1); lcd.print(" C     ");

          lcd.setCursor(0, 2); lcd.print("SpO2: ");
          if (SPO2Valid && SPO2 > 80 && SPO2 <= 100) {
            lcd.print(SPO2); lcd.print("%   ");
          } else {
            lcd.print("Calc... ");
          }

          lcd.setCursor(0, 3); lcd.print("HR:");
          if (heartRateValid && heartRate > 0 && heartRate < 150) {
            lcd.print(heartRate);
          } else {
            lcd.print("--");
          }
          lcd.print(" bpm P:");
          lcd.print(progress);
          lcd.print("%   ");
        }
      }
    }
  }

  // 4) Auto double pulse sequence (preserved from original logic)
  if (autoSequenceState > 0) {
    if (millis() - autoSequenceTimer >= PULSE_DURATION) {
      autoSequenceTimer = millis();
      switch (autoSequenceState) {
        case 1:
          digitalWrite(OUTPUT2_PIN, LOW);
          autoSequenceState = 2;
          break;
        case 2:
          digitalWrite(OUTPUT2_PIN, HIGH);
          autoSequenceState = 3;
          break;
        case 3:
          digitalWrite(OUTPUT2_PIN, LOW);
          autoSequenceState = 0;
          break;
      }
    }
  }

  // 5) Manual button 1 handling (preserved backup control)
  int reading1 = digitalRead(BUTTON1_PIN);
  if (reading1 != lastButton1State) lastDebounceTime1 = millis();
  if ((millis() - lastDebounceTime1) > debounceDelay) {
    if (reading1 != button1State) {
      button1State = reading1;
      if (button1State == LOW && !isPulsing1) {
        activeTriggerSource = TRIGGER_BUTTON;
        activeWiFiSymptom = "";
        pendingAfterBPMode = MAX_SHOW_FULL;
        startBPPowerPulse();
        resetToBPMode();
      }
    }
  }
  lastButton1State = reading1;

  if (isPulsing1 && (millis() - pulseStartTime1 >= PULSE_DURATION)) {
    digitalWrite(BP_POWER1_PIN, LOW);
    isPulsing1 = false;
  }

  // 6) Manual button 2 handling (preserved backup control)
  int reading2 = digitalRead(BUTTON2_PIN);
  if (reading2 != lastButton2State) lastDebounceTime2 = millis();
  if ((millis() - lastDebounceTime2) > debounceDelay) {
    if (reading2 != button2State) {
      button2State = reading2;
      if (button2State == LOW && !isPulsing2 && autoSequenceState == 0) {
        activeTriggerSource = TRIGGER_BUTTON;
        activeWiFiSymptom = "";
        digitalWrite(OUTPUT2_PIN, HIGH);
        isPulsing2 = true;
        pulseStartTime2 = millis();
        resetToBPMode();
      }
    }
  }
  lastButton2State = reading2;

  if (isPulsing2 && (millis() - pulseStartTime2 >= PULSE_DURATION)) {
    digitalWrite(OUTPUT2_PIN, LOW);
    isPulsing2 = false;
  }
}

// --------------------------
// WiFi + command integrations
// --------------------------

void connectWiFiWithLCD() {
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print("Connecting WiFi...");
  lcd.setCursor(0, 1);
  lcd.print("SSID:");
  lcd.setCursor(5, 1);
  lcd.print(WIFI_SSID);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < 15000) {
    delay(300);
    Serial.print('.');
  }
  Serial.println();

  lcd.clear();
  if (WiFi.status() == WL_CONNECTED) {
    lcd.setCursor(0, 0);
    lcd.print("WiFi Connected");
    lcd.setCursor(0, 1);
    lcd.print("IP:");
    lcd.setCursor(4, 1);
    lcd.print(WiFi.localIP());
    lcd.setCursor(0, 2);
    lcd.print("Port:");
    lcd.setCursor(6, 2);
    lcd.print(ESP32_SERVER_PORT);
    Serial.print("WiFi connected. IP: ");
    Serial.println(WiFi.localIP());
  } else {
    lcd.setCursor(0, 0);
    lcd.print("WiFi Not Connected");
    lcd.setCursor(0, 1);
    lcd.print("Will retry in loop");
    Serial.println("WiFi connection timeout. Will retry in loop.");
  }
  delay(1500);
}

void ensureWiFiConnection() {
  if (millis() - lastWiFiCheckTimer < 5000) return;
  lastWiFiCheckTimer = millis();

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi disconnected. Reconnecting...");
    WiFi.disconnect();
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  }
}

void drawWiFiStatusOnRow0() {
  lcd.setCursor(14, 0);
  if (WiFi.status() == WL_CONNECTED) {
    lcd.print("W:ON ");
  } else {
    lcd.print("W:OFF");
  }
}

void handleWiFiClients() {
  WiFiClient client = wifiServer.available();
  if (!client) return;

  unsigned long start = millis();
  String request = "";

  while (client.connected() && millis() - start < 500) {
    while (client.available()) {
      char c = (char)client.read();
      request += c;
      start = millis();
    }
    delay(2);
  }

  request.trim();
  if (request.length() == 0) {
    client.stop();
    return;
  }

  bool isHttp = request.startsWith("GET ") || request.startsWith("POST ") || request.indexOf("HTTP/1.") != -1;

  String command = "";
  if (isHttp) {
    command = extractCommandFromHttp(request);
  } else {
    int nl = request.indexOf('\n');
    command = (nl == -1) ? request : request.substring(0, nl);
  }

  command = normalizeCommand(command);
  String result = handleCommand(command);

  if (isHttp) {
    int statusCode = result.startsWith("ACK") ? 200 : 400;
    sendHttpResponse(client, statusCode, result);
  } else {
    client.println(result);
  }

  client.stop();
}

void sendHttpResponse(WiFiClient &client, int statusCode, const String &body) {
  String statusText = (statusCode == 200) ? "OK" : "Bad Request";
  client.print("HTTP/1.1 ");
  client.print(statusCode);
  client.print(' ');
  client.println(statusText);
  client.println("Content-Type: text/plain");
  client.println("Connection: close");
  client.print("Content-Length: ");
  client.println(body.length());
  client.println();
  client.print(body);
}

String extractCommandFromHttp(const String &request) {
  // First line: METHOD /path HTTP/1.1
  int firstLineEnd = request.indexOf("\r\n");
  String firstLine = (firstLineEnd == -1) ? request : request.substring(0, firstLineEnd);

  // Extract path from first line
  String path = "";
  int p1 = firstLine.indexOf(' ');
  int p2 = firstLine.indexOf(' ', p1 + 1);
  if (p1 != -1 && p2 != -1) {
    path = firstLine.substring(p1 + 1, p2);
  }

  // Body (after header separator)
  String body = "";
  int bodyStart = request.indexOf("\r\n\r\n");
  if (bodyStart != -1) {
    body = request.substring(bodyStart + 4);
    body.trim();
  }

  // Prefer JSON/plain body command for POST, fallback to path query
  String bodyCmd = parseCommandFromBody(body);
  if (bodyCmd.length() > 0) return bodyCmd;

  return parseCommandFromPath(path);
}

String parseCommandFromBody(const String &body) {
  if (body.length() == 0) return "";

  // JSON styles:
  //   {"command":"MEASURE_TEMP"}
  //   {"command":"MEASURE_TEMP:FEVER"}
  //   {"cmd":"MEASURE_TEMP"}
  int keyPos = body.indexOf("\"command\"");
  if (keyPos == -1) keyPos = body.indexOf("\"cmd\"");

  if (keyPos != -1) {
    int colon = body.indexOf(':', keyPos);
    int q1 = body.indexOf('"', colon + 1);
    int q2 = body.indexOf('"', q1 + 1);
    if (colon != -1 && q1 != -1 && q2 != -1 && q2 > q1) {
      return body.substring(q1 + 1, q2);
    }
  }

  // Non-JSON fallback: treat body itself as command
  return body;
}

String parseCommandFromPath(const String &path) {
  // Accept:
  //   /?command=MEASURE_TEMP
  //   /?command=MEASURE_TEMP:FEVER
  //   /?cmd=MEASURE_TEMP
  //   /command/MEASURE_TEMP (optional convenience)
  if (path.length() == 0) return "";

  int qPos = path.indexOf('?');
  if (qPos != -1) {
    String query = path.substring(qPos + 1);
    int commandPos = query.indexOf("command=");
    if (commandPos == -1) commandPos = query.indexOf("cmd=");

    if (commandPos != -1) {
      int valueStart = query.indexOf('=', commandPos);
      if (valueStart != -1) {
        int ampPos = query.indexOf('&', valueStart + 1);
        String value = (ampPos == -1) ? query.substring(valueStart + 1) : query.substring(valueStart + 1, ampPos);
        return urlDecode(value);
      }
    }
  }

  String prefix = "/command/";
  if (path.startsWith(prefix) && path.length() > prefix.length()) {
    return urlDecode(path.substring(prefix.length()));
  }

  return "";
}

String urlDecode(const String &src) {
  String out = "";
  for (size_t i = 0; i < src.length(); i++) {
    char c = src.charAt(i);
    if (c == '+') {
      out += ' ';
    } else if (c == '%' && i + 2 < src.length()) {
      char h1 = src.charAt(i + 1);
      char h2 = src.charAt(i + 2);
      int hi = isxdigit(h1) ? strtol(String(h1).c_str(), NULL, 16) : -1;
      int lo = isxdigit(h2) ? strtol(String(h2).c_str(), NULL, 16) : -1;
      if (hi >= 0 && lo >= 0) {
        out += (char)((hi << 4) | lo);
        i += 2;
      } else {
        out += c;
      }
    } else {
      out += c;
    }
  }
  return out;
}

String normalizeCommand(String cmd) {
  cmd.trim();
  cmd.toUpperCase();
  return cmd;
}

String sanitizeSymptom(const String &symptomRaw) {
  String cleaned = normalizeCommand(symptomRaw);
  cleaned.replace("_", " ");
  cleaned.replace("-", " ");

  // Collapse repeated spaces for cleaner LCD display.
  while (cleaned.indexOf("  ") != -1) {
    cleaned.replace("  ", " ");
  }
  cleaned.trim();
  return cleaned;
}

void splitCommandAndSymptom(const String &rawCommand, String &baseCommand, String &symptom) {
  String normalized = normalizeCommand(rawCommand);
  int separator = normalized.indexOf(':');

  if (separator == -1) {
    baseCommand = normalized;
    symptom = "";
    return;
  }

  baseCommand = normalized.substring(0, separator);
  symptom = sanitizeSymptom(normalized.substring(separator + 1));
}

String compactForLcd(String text, uint8_t maxLen) {
  text.trim();
  if (text.length() <= maxLen) return text;
  if (maxLen <= 1) return text.substring(0, maxLen);
  return text.substring(0, maxLen - 1) + "~";
}

uint8_t calculateMeasurementProgress() {
  if (fingerDetected < 30000) return 0;

  bool tempReady = (temperature > 20.0f && temperature < 45.0f);
  bool spo2Ready = (SPO2Valid && SPO2 > 80 && SPO2 <= 100);
  bool hrReady = (heartRateValid && heartRate > 0 && heartRate < 150);

  uint8_t progress = 30;  // finger detected

  if (maxDisplayMode == MAX_SHOW_TEMP_ONLY) {
    if (tempReady) progress = 100;
    else progress = 70;
  } else if (maxDisplayMode == MAX_SHOW_TEMP_SPO2) {
    if (tempReady) progress += 30;
    if (spo2Ready) progress += 40;
  } else {
    if (tempReady) progress += 20;
    if (spo2Ready) progress += 25;
    if (hrReady) progress += 25;
  }

  if (progress > 100) progress = 100;
  return progress;
}

String handleCommand(String cmd) {
  if (cmd.length() == 0) {
    return "ERR:EMPTY_COMMAND";
  }

  String baseCommand = "";
  String symptom = "";
  splitCommandAndSymptom(cmd, baseCommand, symptom);

  Serial.print("WiFi command received: ");
  Serial.println(cmd);
  Serial.print("Parsed command: ");
  Serial.print(baseCommand);
  Serial.print(" | Symptom: ");
  Serial.println(symptom.length() > 0 ? symptom : "(none)");

  // Gesture v2.0 remote mapping reference (handled by Python app, documented here for firmware clarity):
  // FEVER, RUNNY NOSE, EYE IRRITATION, STOMACH ACHE, THROAT PAIN -> MEASURE_TEMP
  // COUGH, CHEST PAIN                                          -> MEASURE_TEMP_SPO2
  // HEADACHE                                                   -> MEASURE_BP_TEMP

  if (baseCommand == "MEASURE_TEMP") {
    safeOverrideCurrentFlow();
    activeTriggerSource = TRIGGER_WIFI;
    activeWiFiSymptom = symptom;
    maxDisplayMode = MAX_SHOW_TEMP_ONLY;
    showWiFiCommandMessage(baseCommand, activeWiFiSymptom);
    showMaxPrompt();
    currentMode = MODE_MAX30102_ACTIVE;
    if (activeWiFiSymptom.length() > 0) return "ACK:MEASURE_TEMP:" + activeWiFiSymptom;
    return "ACK:MEASURE_TEMP";
  }

  if (baseCommand == "MEASURE_TEMP_SPO2") {
    safeOverrideCurrentFlow();
    activeTriggerSource = TRIGGER_WIFI;
    activeWiFiSymptom = symptom;
    maxDisplayMode = MAX_SHOW_TEMP_SPO2;
    showWiFiCommandMessage(baseCommand, activeWiFiSymptom);
    showMaxPrompt();
    currentMode = MODE_MAX30102_ACTIVE;
    if (activeWiFiSymptom.length() > 0) return "ACK:MEASURE_TEMP_SPO2:" + activeWiFiSymptom;
    return "ACK:MEASURE_TEMP_SPO2";
  }

  if (baseCommand == "MEASURE_BP_TEMP") {
    safeOverrideCurrentFlow();
    activeTriggerSource = TRIGGER_WIFI;
    activeWiFiSymptom = symptom;
    pendingAfterBPMode = MAX_SHOW_TEMP_ONLY;
    showWiFiCommandMessage(baseCommand, activeWiFiSymptom);
    resetToBPMode();
    startBPPowerPulse();
    if (activeWiFiSymptom.length() > 0) return "ACK:MEASURE_BP_TEMP:" + activeWiFiSymptom;
    return "ACK:MEASURE_BP_TEMP";
  }

  // malformed / unknown command
  return "ERR:UNKNOWN_COMMAND";
}

void safeOverrideCurrentFlow() {
  // Safely stop active pulses and auto sequence before switching to a new command-driven flow
  autoSequenceState = 0;

  digitalWrite(BP_POWER1_PIN, LOW);
  isPulsing1 = false;

  digitalWrite(OUTPUT2_PIN, LOW);
  isPulsing2 = false;

  skipNextSys = false;
  skipNextDia = false;
  skipNextPulse = false;
}

void showWiFiCommandMessage(const String &command, const String &symptom) {
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print("WiFi Command Recvd ");

  lcd.setCursor(0, 1);
  lcd.print("Cmd:");
  lcd.print(compactForLcd(command, 16));
  lcd.print(" ");

  lcd.setCursor(0, 2);
  if (symptom.length() > 0) {
    lcd.print("Sym:");
    lcd.print(compactForLcd(symptom, 16));
    lcd.print(" ");
  } else {
    lcd.print("Sym: (not provided) ");
  }

  lcd.setCursor(0, 3);
  if (WiFi.status() == WL_CONNECTED) {
    lcd.print("Source: WiFi (W:ON) ");
  } else {
    lcd.print("Source:WiFi (W:OFF)");
  }
  delay(1400);
}

void showMaxPrompt() {
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print("Place Finger On    ");
  drawWiFiStatusOnRow0();
  lcd.setCursor(0, 1);
  lcd.print("MAX30102 Sensor    ");

  if (maxDisplayMode == MAX_SHOW_TEMP_ONLY) {
    lcd.setCursor(0, 2);
    lcd.print("Mode: Temp only    ");
  } else if (maxDisplayMode == MAX_SHOW_TEMP_SPO2) {
    lcd.setCursor(0, 2);
    lcd.print("Mode: Temp + SpO2  ");
  } else {
    lcd.setCursor(0, 2);
    lcd.print("Mode: Full Readout ");
  }

  lcd.setCursor(0, 3);
  if (activeWiFiSymptom.length() > 0) {
    lcd.print("Sym:");
    lcd.print(compactForLcd(activeWiFiSymptom, 16));
    lcd.print(" ");
  } else {
    lcd.print("Awaiting readings  ");
  }
}

void startBPPowerPulse() {
  digitalWrite(BP_POWER1_PIN, HIGH);
  isPulsing1 = true;
  pulseStartTime1 = millis();
}

// --------------------------
// Original flow helper methods
// --------------------------

void resetToBPMode() {
  currentMode = MODE_BP;
  displayBPScreen();
}

void displayBPScreen() {
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print("Blood Pressure Mon.");
  drawWiFiStatusOnRow0();
  lcd.setCursor(0, 1);
  lcd.print("SYS  : -- mmHg");
  lcd.setCursor(0, 2);
  lcd.print("DIA  : -- mmHg");
  lcd.setCursor(0, 3);
  lcd.print("PULSE: -- bpm");
}

void parseDataLine(String line) {
  if (line.indexOf("v_bv_bv_bdecode ok : 1") != -1) {
    if (autoSequenceState == 0) {
      digitalWrite(OUTPUT2_PIN, HIGH);
      autoSequenceState = 1;
      autoSequenceTimer = millis();
      skipNextSys = true;
      skipNextDia = true;
      skipNextPulse = true;
    }
  }
  else if (line.indexOf("sys =") != -1) {
    if (skipNextSys) {
      skipNextSys = false;
    } else {
      sysValue = line.substring(line.indexOf("=") + 1).toInt();
      lcd.setCursor(7, 1);
      lcd.print(sysValue);
      lcd.print("   ");
    }
  }
  else if (line.indexOf("dia =") != -1) {
    if (skipNextDia) {
      skipNextDia = false;
    } else {
      diaValue = line.substring(line.indexOf("=") + 1).toInt();
      lcd.setCursor(7, 2);
      lcd.print(diaValue);
      lcd.print("   ");
    }
  }
  else if (line.indexOf("pulse =") != -1) {
    if (skipNextPulse) {
      skipNextPulse = false;
    } else {
      bpPulseValue = line.substring(line.indexOf("=") + 1).toInt();
      lcd.setCursor(7, 3);
      lcd.print(bpPulseValue);
      lcd.print("   ");

      // Pulse is the last valid BP data line; transition to MAX mode after delay
      currentMode = MODE_MAX30102_WAIT;
      maxDisplayMode = pendingAfterBPMode;
      if (activeTriggerSource == TRIGGER_BUTTON) {
        // For manual button flows, keep original full display behavior.
        maxDisplayMode = MAX_SHOW_FULL;
      }
      bpDisplayTimer = millis();
    }
  }
}
