"""Train improved gesture classifier from uploaded sign-language dataset videos."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from config import (
    CONFUSION_MATRIX_CSV_PATH,
    CONFUSION_MATRIX_PATH,
    DATASET_DIR,
    DATASET_FOLDER_TO_LABEL,
    DATASET_VALIDATION_REPORT_PATH,
    DATASET_ZIP_PATH,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    SYMPTOM_TO_COMMAND,
    SYMPTOM_TO_PARAMETERS,
)
from gesture_utils import HandLandmarkExtractor


def ensure_dataset_extracted() -> None:
    if DATASET_DIR.exists() and any(DATASET_DIR.iterdir()):
        return

    if not DATASET_ZIP_PATH.exists():
        raise FileNotFoundError(f"Dataset zip not found: {DATASET_ZIP_PATH}")

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DATASET_ZIP_PATH, "r") as zf:
        zf.extractall(DATASET_DIR)


def validate_dataset_structure(expected_per_class: int = 6) -> Dict:
    ensure_dataset_extracted()

    validation = {
        "dataset_root": str(DATASET_DIR),
        "expected_folders": sorted(DATASET_FOLDER_TO_LABEL.keys()),
        "expected_per_class": expected_per_class,
        "folders": {},
        "issues": [],
        "corrupted_videos": [],
    }

    for folder_name, label in DATASET_FOLDER_TO_LABEL.items():
        folder_path = DATASET_DIR / folder_name
        if not folder_path.exists():
            validation["issues"].append(f"Missing folder: {folder_name}")
            validation["folders"][folder_name] = {
                "label": label,
                "video_count": 0,
                "videos": [],
            }
            continue

        videos = sorted([p for p in folder_path.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"])
        validation["folders"][folder_name] = {
            "label": label,
            "video_count": len(videos),
            "videos": [v.name for v in videos],
        }
        if len(videos) != expected_per_class:
            validation["issues"].append(
                f"Folder {folder_name} has {len(videos)} videos (expected {expected_per_class})"
            )

        for video_path in videos:
            import cv2

            cap = cv2.VideoCapture(str(video_path))
            ok, frame = cap.read()
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if (not ok) or frame is None or frame_count <= 0:
                validation["corrupted_videos"].append(str(video_path))

    DATASET_VALIDATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATASET_VALIDATION_REPORT_PATH.write_text(json.dumps(validation, indent=2), encoding="utf-8")
    return validation


def collect_dataset() -> Tuple[np.ndarray, np.ndarray, Dict]:
    extractor = HandLandmarkExtractor(max_num_hands=1, min_detection_confidence=0.6, min_tracking_confidence=0.6)

    X: List[np.ndarray] = []
    y: List[str] = []
    extraction_stats: Dict = {}

    try:
        for folder_name, label in DATASET_FOLDER_TO_LABEL.items():
            folder_path = DATASET_DIR / folder_name
            if not folder_path.exists():
                extraction_stats[folder_name] = {
                    "label": label,
                    "videos_found": 0,
                    "frames_total": 0,
                    "frames_with_hands": 0,
                    "samples_added": 0,
                    "augmentation_samples": 0,
                }
                continue

            videos = sorted([p for p in folder_path.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"])

            folder_frames_total = 0
            folder_frames_with_hands = 0
            folder_samples_added = 0
            folder_augmented = 0

            for video_path in videos:
                # Use frame_skip=2 for faster training while preserving temporal diversity.
                result = extractor.extract_from_video(str(video_path), frame_skip=2, augment=True)
                folder_frames_total += result.frames_total
                folder_frames_with_hands += result.frames_with_hands
                folder_samples_added += len(result.features)
                folder_augmented += result.augmentation_samples

                if len(result.features) > 0:
                    X.extend(result.features)
                    y.extend([label] * len(result.features))

            extraction_stats[folder_name] = {
                "label": label,
                "videos_found": len(videos),
                "frames_total": folder_frames_total,
                "frames_with_hands": folder_frames_with_hands,
                "samples_added": folder_samples_added,
                "augmentation_samples": folder_augmented,
            }
    finally:
        extractor.close()

    if not X:
        raise RuntimeError("No training samples were generated from dataset")

    return np.array(X, dtype=np.float32), np.array(y), extraction_stats


def evaluate_predictions(y_test: np.ndarray, y_pred: np.ndarray, classes: List[str]) -> Dict:
    acc = float(accuracy_score(y_test, y_pred))
    report = classification_report(y_test, y_pred, labels=classes, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=classes)

    return {
        "accuracy": acc,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix_artifacts(cm: np.ndarray, labels: List[str]) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # CSV output
    header = ",".join(["label"] + labels)
    lines = [header]
    for label, row in zip(labels, cm):
        lines.append(",".join([label] + [str(int(v)) for v in row]))
    CONFUSION_MATRIX_CSV_PATH.write_text("\n".join(lines), encoding="utf-8")

    # PNG plot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix (Best Model)",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PATH, dpi=160)
    plt.close(fig)


def train_and_save_model() -> None:
    print("[INFO] Validating and collecting training data...")
    validation = validate_dataset_structure(expected_per_class=6)
    X, y, extraction_stats = collect_dataset()

    print(f"[INFO] Dataset shape: X={X.shape}, y={y.shape}")

    classes = sorted(set(y.tolist()))
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model_results: Dict[str, Dict] = {}
    trained_models: Dict[str, object] = {}

    rf_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=500,
                    random_state=42,
                    class_weight="balanced",
                    min_samples_leaf=1,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    print("[INFO] Training RandomForest...")
    rf_pipeline.fit(X_train, y_train)
    y_pred_rf = rf_pipeline.predict(X_test)
    model_results["random_forest"] = evaluate_predictions(y_test, y_pred_rf, classes)
    trained_models["random_forest"] = rf_pipeline

    try:
        from xgboost import XGBClassifier

        print("[INFO] Training XGBoost...")
        encoder = LabelEncoder()
        y_train_enc = encoder.fit_transform(y_train)
        y_test_enc = encoder.transform(y_test)

        xgb_pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "xgb",
                    XGBClassifier(
                        n_estimators=450,
                        max_depth=7,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        objective="multi:softprob",
                        eval_metric="mlogloss",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

        xgb_pipeline.fit(X_train, y_train_enc)
        y_pred_enc = xgb_pipeline.predict(X_test)
        y_pred_xgb = encoder.inverse_transform(y_pred_enc.astype(int))

        model_results["xgboost"] = evaluate_predictions(y_test, y_pred_xgb, classes)
        trained_models["xgboost"] = {
            "pipeline": xgb_pipeline,
            "label_encoder": encoder,
        }
    except Exception as exc:
        model_results["xgboost"] = {
            "accuracy": 0.0,
            "classification_report": {},
            "confusion_matrix": [],
            "error": f"XGBoost training unavailable: {exc}",
        }

    best_model_name = max(model_results.keys(), key=lambda name: model_results[name].get("accuracy", 0.0))

    if best_model_name == "xgboost" and isinstance(trained_models.get("xgboost"), dict):
        model_payload_model = trained_models["xgboost"]["pipeline"]
        label_encoder = trained_models["xgboost"]["label_encoder"]
    else:
        model_payload_model = trained_models["random_forest"]
        label_encoder = None

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_payload = {
        "model": model_payload_model,
        "label_encoder": label_encoder,
        "selected_model": best_model_name,
        "classes": classes,
        "feature_version": "v2_landmarks_velocity_acc_orientation",
        "symptom_to_parameters": SYMPTOM_TO_PARAMETERS,
        "symptom_to_command": SYMPTOM_TO_COMMAND,
    }
    joblib.dump(model_payload, MODEL_PATH)

    best_cm = np.array(model_results[best_model_name].get("confusion_matrix", []), dtype=int)
    if best_cm.size > 0:
        save_confusion_matrix_artifacts(best_cm, classes)

    metrics_payload = {
        "trained_at": datetime.utcnow().isoformat() + "Z",
        "best_model": best_model_name,
        "accuracy": model_results[best_model_name].get("accuracy", 0.0),
        "num_samples": int(len(X)),
        "num_features": int(X.shape[1]),
        "classes": classes,
        "class_distribution": {label: int((y == label).sum()) for label in classes},
        "dataset_validation": validation,
        "extraction_stats": extraction_stats,
        "model_comparison": model_results,
        "best_model_report": model_results[best_model_name].get("classification_report", {}),
        "confusion_matrix_path": str(CONFUSION_MATRIX_PATH),
        "confusion_matrix_csv_path": str(CONFUSION_MATRIX_CSV_PATH),
        "model_path": str(MODEL_PATH),
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"[INFO] Best model: {best_model_name}")
    print(f"[INFO] Best accuracy: {metrics_payload['accuracy']:.4f}")
    print(f"[INFO] Model saved to: {MODEL_PATH}")
    print(f"[INFO] Metrics saved to: {METRICS_PATH}")


if __name__ == "__main__":
    train_and_save_model()
