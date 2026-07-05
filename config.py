"""Configuration constants for the sign language health system."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "gesture_classifier.joblib"
METRICS_PATH = MODEL_DIR / "training_metrics.json"
CONFUSION_MATRIX_PATH = MODEL_DIR / "confusion_matrix.png"
CONFUSION_MATRIX_CSV_PATH = MODEL_DIR / "confusion_matrix.csv"

UPLOADS_DIR = Path("/home/ubuntu/Uploads")
DATASET_ZIP_PATH = UPLOADS_DIR / "Sign language datasets.zip"
DATASET_DIR = PROJECT_ROOT / "data" / "raw_dataset"
DATASET_VALIDATION_REPORT_PATH = PROJECT_ROOT / "data" / "dataset_validation_report.json"

# Canonical gesture labels used across training + runtime + GUI
GESTURE_LABELS = [
    "fever",
    "cough",
    "runny_nose",
    "headache",
    "eye_irritation",
    "chest_pain",
    "stomach_ache",
    "throat_pain",
]

# Folder names present in the uploaded dataset zip
DATASET_FOLDER_TO_LABEL = {
    "1.Fever": "fever",
    "2.Cough": "cough",
    "3.Runny Nose": "runny_nose",
    "4.Headache": "headache",
    "5.Eye irritation": "eye_irritation",
    "6.Chest Pain": "chest_pain",
    "7.Stomachace": "stomach_ache",
    "8.Throat pain": "throat_pain",
}

SYMPTOM_TO_PARAMETERS = {
    "fever": "Temperature",
    "cough": "SpO2 + Temperature",
    "runny_nose": "Temperature",
    "headache": "Blood Pressure + Temperature",
    "eye_irritation": "Temperature",
    "chest_pain": "Blood Pressure + SpO2 + Temperature",
    "stomach_ache": "Temperature",
    "throat_pain": "Temperature",
}

SYMPTOM_TO_COMMAND = {
    "fever": "MEASURE_TEMP",
    "cough": "MEASURE_TEMP_SPO2",
    "runny_nose": "MEASURE_TEMP",
    "headache": "MEASURE_BP_TEMP",
    "eye_irritation": "MEASURE_TEMP",
    "chest_pain": "MEASURE_BP_SPO2_TEMP",
    "stomach_ache": "MEASURE_TEMP",
    "throat_pain": "MEASURE_TEMP",
}

DEFAULT_COMMAND = "MEASURE_TEMP"
NO_GESTURE_TEXT = "NO_GESTURE"
UNKNOWN_GESTURE_TEXT = NO_GESTURE_TEXT

# Runtime detection thresholds
MIN_CONFIDENCE_THRESHOLD = 0.85
MOTION_SPEED_THRESHOLD = 0.055
HAND_CLARITY_THRESHOLD = 0.12
SMOOTHING_WINDOW_SIZE = 30
TEMPORAL_STABILITY_SECONDS = 2.5
DEFAULT_AUTO_SEND_DELAY_SEC = 1.5
