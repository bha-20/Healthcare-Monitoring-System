"""Real-time sign language health gesture recognition GUI (improved runtime stability)."""

from __future__ import annotations

import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2
import joblib
import mediapipe as mp
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import messagebox, ttk

from config import (
    DEFAULT_AUTO_SEND_DELAY_SEC,
    DEFAULT_COMMAND,
    HAND_CLARITY_THRESHOLD,
    MIN_CONFIDENCE_THRESHOLD,
    MODEL_PATH,
    MOTION_SPEED_THRESHOLD,
    NO_GESTURE_TEXT,
    SMOOTHING_WINDOW_SIZE,
    SYMPTOM_TO_COMMAND,
    SYMPTOM_TO_PARAMETERS,
    TEMPORAL_STABILITY_SECONDS,
)
from gesture_utils import HandLandmarkExtractor
from wifi_client import ESP32Client


class GestureRecognitionApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Sign Language Health Gesture Recognition - v2")
        self.root.geometry("1380x860")

        (
            self.model,
            self.label_encoder,
            self.model_symptom_to_command,
            self.model_symptom_to_params,
            self.selected_model_name,
        ) = self._load_model(MODEL_PATH)

        self.symptom_to_command = {**SYMPTOM_TO_COMMAND, **self.model_symptom_to_command}
        self.symptom_to_params = {**SYMPTOM_TO_PARAMETERS, **self.model_symptom_to_params}

        self.extractor = HandLandmarkExtractor(max_num_hands=1, min_detection_confidence=0.75, min_tracking_confidence=0.75)
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_hands = mp.solutions.hands

        self.capture = cv2.VideoCapture(0)
        self.esp_client = ESP32Client()

        self.prediction_buffer = deque(maxlen=SMOOTHING_WINDOW_SIZE)
        self.command_history = deque(maxlen=5)

        self.current_symptom = NO_GESTURE_TEXT
        self.current_confidence = 0.0
        self.current_reason = "No hand detected"

        self.prev_coords = None
        self.prev_velocity = None

        self.candidate_label: Optional[str] = None
        self.candidate_start_ts = 0.0
        self.confirmed_label: Optional[str] = None
        self.confirmed_since_ts = 0.0

        self.last_command_sent = ""
        self.last_auto_send_ts = 0.0

        self.auto_send_var = tk.BooleanVar(value=False)
        self.auto_send_delay_var = tk.DoubleVar(value=DEFAULT_AUTO_SEND_DELAY_SEC)

        self._build_ui()
        self._set_status("NO_GESTURE", "No hand detected", "red")
        self._update_frame()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    @staticmethod
    def _load_model(model_path: Path):
        if not model_path.exists():
            raise FileNotFoundError(f"Trained model not found at {model_path}. Run train_model.py first.")

        payload = joblib.load(model_path)
        return (
            payload["model"],
            payload.get("label_encoder"),
            payload.get("symptom_to_command", {}),
            payload.get("symptom_to_parameters", {}),
            payload.get("selected_model", "random_forest"),
        )

    def _build_ui(self):
        main = ttk.Frame(self.root, padding=10)
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main)
        left.pack(side="left", fill="both", expand=True)

        right = ttk.Frame(main, width=460)
        right.pack(side="right", fill="y")

        self.video_label = ttk.Label(left)
        self.video_label.pack(fill="both", expand=True)

        title = ttk.Label(right, text="Health Gesture Control Panel", font=("Arial", 18, "bold"))
        title.pack(anchor="w", pady=(0, 10))

        self.model_var = tk.StringVar(value=f"Model: {self.selected_model_name}")
        ttk.Label(right, textvariable=self.model_var, font=("Arial", 11, "italic"), foreground="#4b5563").pack(anchor="w")

        self.gesture_var = tk.StringVar(value=f"Gesture: {NO_GESTURE_TEXT}")
        self.conf_var = tk.StringVar(value="Confidence: 0.00")
        self.params_var = tk.StringVar(value="Measure: -")
        self.command_var = tk.StringVar(value="Command: -")
        self.stability_var = tk.StringVar(value="Stability: waiting")
        self.conn_var = tk.StringVar(value="ESP32: Disconnected")

        self.gesture_big_label = tk.Label(
            right,
            textvariable=self.gesture_var,
            font=("Arial", 32, "bold"),
            bg="#fee2e2",
            fg="#7f1d1d",
            padx=12,
            pady=10,
        )
        self.gesture_big_label.pack(fill="x", pady=8)

        ttk.Label(right, textvariable=self.conf_var, font=("Arial", 14, "bold")).pack(anchor="w", pady=2)
        self.conf_progress = ttk.Progressbar(right, orient="horizontal", mode="determinate", maximum=100)
        self.conf_progress.pack(fill="x", pady=(0, 6))

        ttk.Label(right, textvariable=self.stability_var, font=("Arial", 12)).pack(anchor="w", pady=2)
        ttk.Label(right, textvariable=self.params_var, font=("Arial", 13)).pack(anchor="w", pady=2)
        ttk.Label(right, textvariable=self.command_var, font=("Arial", 13)).pack(anchor="w", pady=2)

        self.status_label = tk.Label(
            right,
            text="Status: NO_GESTURE",
            font=("Arial", 13, "bold"),
            bg="#fee2e2",
            fg="#7f1d1d",
            padx=10,
            pady=8,
        )
        self.status_label.pack(fill="x", pady=(10, 6))

        ttk.Label(right, textvariable=self.conn_var, font=("Arial", 12, "bold")).pack(anchor="w", pady=(0, 8))

        ip_frame = ttk.LabelFrame(right, text="ESP32 Configuration", padding=10)
        ip_frame.pack(fill="x", pady=6)

        ttk.Label(ip_frame, text="IP Address:").grid(row=0, column=0, sticky="w")
        self.ip_var = tk.StringVar(value="192.168.4.1")
        ttk.Entry(ip_frame, textvariable=self.ip_var, width=20).grid(row=0, column=1, sticky="ew", padx=6)

        ttk.Label(ip_frame, text="Port:").grid(row=1, column=0, sticky="w")
        self.port_var = tk.StringVar(value="80")
        ttk.Entry(ip_frame, textvariable=self.port_var, width=20).grid(row=1, column=1, sticky="ew", padx=6)

        ttk.Label(ip_frame, text="Protocol:").grid(row=2, column=0, sticky="w")
        self.protocol_var = tk.StringVar(value="auto")
        proto_box = ttk.Combobox(ip_frame, textvariable=self.protocol_var, values=["auto", "http", "tcp"], state="readonly", width=17)
        proto_box.grid(row=2, column=1, sticky="ew", padx=6)

        ip_frame.columnconfigure(1, weight=1)

        btn_frame = ttk.Frame(right)
        btn_frame.pack(fill="x", pady=6)

        ttk.Button(btn_frame, text="Connect", command=self.connect_esp32).pack(side="left", expand=True, fill="x", padx=3)
        ttk.Button(btn_frame, text="Disconnect", command=self.disconnect_esp32).pack(side="left", expand=True, fill="x", padx=3)

        action_frame = ttk.LabelFrame(right, text="Command Dispatch", padding=10)
        action_frame.pack(fill="x", pady=6)

        ttk.Checkbutton(action_frame, text="Enable Auto-Send", variable=self.auto_send_var).pack(anchor="w", pady=2)
        ttk.Label(action_frame, text="Auto-Send Delay (seconds)").pack(anchor="w")
        ttk.Scale(action_frame, from_=0.0, to=5.0, orient="horizontal", variable=self.auto_send_delay_var).pack(fill="x", pady=4)
        self.auto_send_delay_label = ttk.Label(action_frame, text=f"Current delay: {self.auto_send_delay_var.get():.1f}s")
        self.auto_send_delay_label.pack(anchor="w", pady=(0, 4))
        ttk.Button(action_frame, text="Send to ESP32", command=self.send_manual_command).pack(fill="x", pady=4)

        history_frame = ttk.LabelFrame(right, text="Last 5 Commands", padding=10)
        history_frame.pack(fill="both", expand=False, pady=6)
        self.history_list = tk.Listbox(history_frame, height=5)
        self.history_list.pack(fill="x")

    def _set_status(self, state: str, reason: str, color: str):
        self.current_reason = reason
        color_map = {
            "red": ("#fee2e2", "#7f1d1d"),
            "yellow": ("#fef3c7", "#78350f"),
            "green": ("#dcfce7", "#14532d"),
        }
        bg, fg = color_map.get(color, ("#e5e7eb", "#1f2937"))
        self.status_label.configure(text=f"Status: {state} | {reason}", bg=bg, fg=fg)
        self.gesture_big_label.configure(bg=bg, fg=fg)

    def _record_command_history(self, command: str, trigger_source: str, ok: bool):
        ts = datetime.now().strftime("%H:%M:%S")
        status = "OK" if ok else "FAIL"
        entry = f"[{ts}] ({trigger_source}) {command} -> {status}"
        self.command_history.appendleft(entry)

        self.history_list.delete(0, tk.END)
        for item in self.command_history:
            self.history_list.insert(tk.END, item)

    def connect_esp32(self):
        host = self.ip_var.get().strip()
        try:
            port = int(self.port_var.get().strip())
        except ValueError:
            messagebox.showerror("Invalid Port", "Port must be an integer")
            return

        protocol = self.protocol_var.get().strip().lower()
        self.esp_client.configure(host=host, port=port, protocol=protocol)
        ok, msg = self.esp_client.connect()

        self.conn_var.set(f"ESP32: {'Connected' if ok else 'Disconnected'}")
        if ok:
            self._set_status("CONNECTED", msg, "green")
        else:
            self._set_status("CONNECTION_FAILED", msg, "red")

    def disconnect_esp32(self):
        ok, msg = self.esp_client.disconnect()
        self.conn_var.set("ESP32: Disconnected")
        self._set_status("DISCONNECTED", msg if ok else "Disconnect failed", "red")

    def send_manual_command(self):
        if self.current_symptom == NO_GESTURE_TEXT:
            self._set_status("NO_GESTURE", "No confirmed gesture to send", "red")
            return
        command = self.symptom_to_command.get(self.current_symptom, DEFAULT_COMMAND)
        self._send_command(command, trigger_source="manual")

    def _predict_raw(self, frame_bgr: np.ndarray):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.extractor.hands.process(frame_rgb)

        if not result.multi_hand_landmarks:
            self.prev_coords = None
            self.prev_velocity = None
            return None, None, None, 0.0, 0.0

        hand_landmarks = result.multi_hand_landmarks[0]
        engineered = self.extractor.feature_from_hand_landmarks(
            hand_landmarks,
            prev_coords=self.prev_coords,
            prev_velocity=self.prev_velocity,
        )
        self.prev_coords = engineered.coords
        self.prev_velocity = engineered.velocity

        feat = engineered.feature_vector.reshape(1, -1)

        if self.label_encoder is not None:
            proba = self.model.predict_proba(feat)[0]
            top_idx = int(np.argmax(proba))
            pred_encoded = np.array([top_idx], dtype=np.int64)
            pred = str(self.label_encoder.inverse_transform(pred_encoded)[0])
            conf = float(proba[top_idx])
        else:
            proba = self.model.predict_proba(feat)[0]
            top_idx = int(np.argmax(proba))
            pred = str(self.model.classes_[top_idx])
            conf = float(proba[top_idx])

        return pred, conf, hand_landmarks, engineered.motion_speed, engineered.clarity_score

    def _update_detection_state(self, pred: Optional[str], conf: float, motion_speed: float, clarity_score: float):
        now = time.time()

        if pred is None:
            self.prediction_buffer.clear()
            self.candidate_label = None
            self.current_symptom = NO_GESTURE_TEXT
            self.current_confidence = 0.0
            self.confirmed_label = None
            self._set_status("NO_GESTURE", "No hand detected", "red")
            self.stability_var.set("Stability: waiting for hand")
            return

        if clarity_score < HAND_CLARITY_THRESHOLD:
            self.prediction_buffer.clear()
            self.candidate_label = None
            self.current_symptom = NO_GESTURE_TEXT
            self.current_confidence = conf
            self.confirmed_label = None
            self._set_status("NO_GESTURE", "Hand unclear/partial - rejected", "red")
            self.stability_var.set("Stability: hand clarity too low")
            return

        if motion_speed > MOTION_SPEED_THRESHOLD:
            self.prediction_buffer.clear()
            self.candidate_label = None
            self.current_symptom = NO_GESTURE_TEXT
            self.current_confidence = conf
            self.confirmed_label = None
            self._set_status("NO_GESTURE", "Hand moving - waiting to stabilize", "yellow")
            self.stability_var.set(f"Stability: motion too high ({motion_speed:.3f})")
            return

        if conf < MIN_CONFIDENCE_THRESHOLD:
            self.prediction_buffer.clear()
            self.candidate_label = None
            self.current_symptom = NO_GESTURE_TEXT
            self.current_confidence = conf
            self.confirmed_label = None
            self._set_status("NO_GESTURE", "Confidence below 85%", "red")
            self.stability_var.set(f"Stability: low confidence ({conf:.2f})")
            return

        self.prediction_buffer.append((pred, conf, now))
        labels = [p[0] for p in self.prediction_buffer]
        counts = Counter(labels)
        dominant_label, dominant_count = counts.most_common(1)[0]
        dominant_ratio = dominant_count / max(len(labels), 1)

        # Temporal consistency tracking (2-3s hold)
        if self.candidate_label != dominant_label:
            self.candidate_label = dominant_label
            self.candidate_start_ts = now

        hold_time = now - self.candidate_start_ts
        countdown_left = max(TEMPORAL_STABILITY_SECONDS - hold_time, 0.0)

        if dominant_ratio >= 0.75 and hold_time >= TEMPORAL_STABILITY_SECONDS:
            self.current_symptom = dominant_label
            self.current_confidence = float(np.mean([c for p, c, _ in self.prediction_buffer if p == dominant_label]))
            self.confirmed_label = dominant_label
            self.confirmed_since_ts = now
            self._set_status("CONFIRMED", "Gesture locked and ready", "green")
            self.stability_var.set(f"Stability: confirmed (held {hold_time:.1f}s)")
        else:
            self.current_symptom = NO_GESTURE_TEXT
            self.current_confidence = conf
            self.confirmed_label = None
            self._set_status("DETECTING", f"Hold still {countdown_left:.1f}s", "yellow")
            self.stability_var.set(
                f"Stability: {dominant_label} ratio {dominant_ratio:.2f}, confirm in {countdown_left:.1f}s"
            )

    def _send_command(self, command: str, trigger_source: str = "auto"):
        result = self.esp_client.send_command(command)
        if result.ok:
            suffix = f" | Response: {result.response_text}" if result.response_text else ""
            self._set_status("SENT", f"[{trigger_source}] {result.message}{suffix}", "green")
            self.last_command_sent = command
        else:
            self._set_status("SEND_FAILED", f"[{trigger_source}] {result.message}", "red")
            if "Not connected" in result.message:
                self.conn_var.set("ESP32: Disconnected")

        self._record_command_history(command, trigger_source, result.ok)

    def _maybe_auto_send(self):
        self.auto_send_delay_label.configure(text=f"Current delay: {self.auto_send_delay_var.get():.1f}s")

        if not self.auto_send_var.get():
            return
        if not self.esp_client.connected:
            return
        if self.current_symptom == NO_GESTURE_TEXT:
            return

        command = self.symptom_to_command.get(self.current_symptom, DEFAULT_COMMAND)
        now = time.time()
        delay = float(self.auto_send_delay_var.get())

        if self.confirmed_since_ts <= 0:
            return
        if (now - self.confirmed_since_ts) < delay:
            return

        if command == self.last_command_sent and (now - self.last_auto_send_ts) < max(delay, 1.0):
            return

        self._send_command(command, trigger_source="auto")
        self.last_auto_send_ts = now

    def _update_frame(self):
        ok, frame = self.capture.read()
        if ok:
            frame = cv2.flip(frame, 1)
            pred, conf, hand_landmarks, motion_speed, clarity_score = self._predict_raw(frame)
            self._update_detection_state(pred, conf, motion_speed, clarity_score)

            if hand_landmarks is not None:
                self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

            display_symptom = self.current_symptom
            params = self.symptom_to_params.get(display_symptom, "-")
            command = self.symptom_to_command.get(display_symptom, "-")

            self.gesture_var.set(f"Gesture: {display_symptom}")
            self.conf_var.set(f"Confidence: {self.current_confidence:.2f}")
            self.conf_progress["value"] = max(min(self.current_confidence * 100.0, 100.0), 0.0)
            self.params_var.set(f"Measure: {params}")
            self.command_var.set(f"Command: {command}")

            cv2.putText(frame, f"Gesture: {display_symptom}", (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 220, 20), 2)
            cv2.putText(frame, f"Conf: {self.current_confidence:.2f}", (10, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 230, 50), 2)
            cv2.putText(frame, f"Motion: {motion_speed:.3f}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 180, 80), 2)
            cv2.putText(frame, f"Clarity: {clarity_score:.3f}", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (200, 180, 255), 2)

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

            self._maybe_auto_send()

        self.root.after(15, self._update_frame)

    def on_close(self):
        try:
            self.capture.release()
        except Exception:
            pass
        self.extractor.close()
        self.esp_client.disconnect()
        self.root.destroy()


def main():
    root = tk.Tk()
    GestureRecognitionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
