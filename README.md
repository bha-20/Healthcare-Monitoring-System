# Sign Language Health Gesture Recognition System (v2.0)

Improved real-time sign-language health gesture system with:
- 8-gesture dataset training
- stronger feature engineering (landmarks + velocity + acceleration + orientation)
- stricter runtime filtering to reduce false positives
- upgraded GUI with confidence/stability feedback and safer command dispatch

---

## v2.0 Version Notes (May 2026)

### ✅ Dataset extraction + validation
- Source ZIP: `/home/ubuntu/Uploads/Sign language datasets.zip`
- Extracted to: `/home/ubuntu/sign_language_health_system/data/raw_dataset`
- Validation report: `data/dataset_validation_report.json`
- Detected 8 folders total.
- Corrupted videos: **0**
- Structure check findings:
  - `4.Headache` has **7** videos (expected 6)
  - `8.Throat pain` has **5** videos (expected 6)

### ✅ Model training improvements
- Added engineered features per frame:
  - normalized landmark coordinates
  - landmark velocity
  - landmark acceleration
  - hand orientation vectors (palm forward/side/normal)
  - motion statistics
- Data augmentation:
  - mirroring
  - slight rotations (-12°, +12°)
  - slight scaling (0.95x, 1.05x)
- Trained + compared:
  - Random Forest
  - XGBoost
- Best model auto-selected and saved in `models/gesture_classifier.joblib`

### ✅ Training results
- Best model: **XGBoost**
- Accuracy: **0.9975**
- Samples: **16,140**
- Features: **202**
- Full metrics: `models/training_metrics.json`
- Confusion matrix image: `models/confusion_matrix.png`
- Confusion matrix CSV: `models/confusion_matrix.csv`

### ✅ Critical false-positive reductions in runtime
- Confidence threshold raised to **0.85**
- Temporal stability required for **2.5 seconds**
- Motion filter rejects predictions while hand is moving
- Hand presence/clarity filter rejects unclear or partial poses
- Prediction smoothing via voting buffer of **30** frames
- Explicit `NO_GESTURE` state for low confidence / motion / unclear hand

### ✅ GUI improvements
- Large bold gesture display with color state
- Confidence progress bar
- Stability indicator with confirmation countdown
- Manual **Send to ESP32** control
- Auto-send enable/disable option
- Adjustable auto-send delay slider (0–5s)
- Color-coded status:
  - Red = no gesture / failed
  - Yellow = detecting
  - Green = confirmed/sent
- Command history with last 5 commands + timestamps

### ✅ Updated symptom mapping (8 gestures)
- `fever` → Temperature → `MEASURE_TEMP`
- `cough` → SpO2 + Temperature → `MEASURE_TEMP_SPO2`
- `runny_nose` → Temperature → `MEASURE_TEMP`
- `headache` → Blood Pressure + Temperature → `MEASURE_BP_TEMP`
- `eye_irritation` → Temperature → `MEASURE_TEMP`
- `chest_pain` → SpO2 + Temperature → `MEASURE_TEMP_SPO2`
- `stomach_ache` → Temperature → `MEASURE_TEMP`
- `throat_pain` → Temperature → `MEASURE_TEMP`

---

## Project Structure

- `train_model.py` - dataset validation + feature extraction + model training/comparison
- `app.py` - real-time GUI app with stabilized prediction logic
- `gesture_utils.py` - MediaPipe extraction + feature engineering + augmentation
- `wifi_client.py` - ESP32 communication (auto/http/tcp)
- `config.py` - centralized labels, mappings, thresholds, runtime tuning
- `models/` - trained model + metrics + confusion matrix artifacts
- `data/` - extracted dataset + validation report

---

## Setup

```bash
cd /home/ubuntu/sign_language_health_system
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Train / Retrain Model

```bash
cd /home/ubuntu/sign_language_health_system
source .venv/bin/activate
python train_model.py
```

Outputs:
- `models/gesture_classifier.joblib`
- `models/training_metrics.json`
- `models/confusion_matrix.png`
- `models/confusion_matrix.csv`

## Run Real-Time App

```bash
cd /home/ubuntu/sign_language_health_system
source .venv/bin/activate
python app.py
```

---

## ESP32 Communication Notes

Supported protocols:
- `auto`: try HTTP first, then TCP
- `http`: `POST /command` JSON `{ "command": "..." }` (with GET fallback)
- `tcp`: sends plain text command with newline

---

## Testing / Validation Performed

- Code compile check:
  - `python -m py_compile app.py train_model.py gesture_utils.py config.py wifi_client.py`
- Runtime compatibility check:
  - model inference verified on extracted video frames
  - blank frame test confirms no hand detection path
- Training metrics + confusion matrix generated and saved

---

## Notes

- Webcam access must be available on the machine where `app.py` runs.
- Current model quality is high on this dataset, but real-world usage should continue gathering more diverse users/lighting/backgrounds for robustness.
