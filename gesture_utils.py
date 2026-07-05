"""Utilities for MediaPipe landmark extraction and engineered gesture features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import cv2
import mediapipe as mp
import numpy as np


@dataclass
class FrameFeature:
    feature_vector: np.ndarray
    coords: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    motion_speed: float
    clarity_score: float
    edge_presence_score: float


@dataclass
class LandmarkExtractionResult:
    features: List[np.ndarray]
    frames_total: int
    frames_with_hands: int
    augmentation_samples: int


class HandLandmarkExtractor:
    """Extracts normalized hand landmarks and temporal engineered features."""

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    @staticmethod
    def _raw_coords(hand_landmarks) -> np.ndarray:
        return np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark], dtype=np.float32)

    @staticmethod
    def _normalize_coords(coords: np.ndarray) -> np.ndarray:
        normalized = coords.copy()

        # Translation invariance: center at wrist (landmark 0)
        wrist = normalized[0].copy()
        normalized = normalized - wrist

        # Scale invariance: normalize by max wrist-relative 2D distance
        scale = float(np.max(np.linalg.norm(normalized[:, :2], axis=1)))
        if scale < 1e-6:
            scale = 1.0
        normalized = normalized / scale
        return normalized.astype(np.float32)

    @staticmethod
    def _compute_hand_quality(raw_coords: np.ndarray) -> Dict[str, float]:
        xy = raw_coords[:, :2]
        min_xy = np.min(xy, axis=0)
        max_xy = np.max(xy, axis=0)
        spread = float(np.max(np.linalg.norm(xy - np.mean(xy, axis=0), axis=1)))
        bbox_area = float(max(max_xy[0] - min_xy[0], 0.0) * max(max_xy[1] - min_xy[1], 0.0))

        edge_margin = 0.03
        near_edge = (
            (xy[:, 0] < edge_margin)
            | (xy[:, 0] > 1.0 - edge_margin)
            | (xy[:, 1] < edge_margin)
            | (xy[:, 1] > 1.0 - edge_margin)
        )
        edge_presence_score = float(1.0 - np.mean(near_edge.astype(np.float32)))

        clarity_score = float((0.7 * spread + 0.3 * np.sqrt(max(bbox_area, 0.0))) * edge_presence_score)
        return {
            "clarity_score": clarity_score,
            "edge_presence_score": edge_presence_score,
        }

    @staticmethod
    def _compute_orientation_features(coords: np.ndarray) -> np.ndarray:
        wrist = coords[0]
        middle_mcp = coords[9]
        index_mcp = coords[5]
        pinky_mcp = coords[17]

        palm_forward = middle_mcp - wrist
        palm_side = pinky_mcp - index_mcp
        palm_normal = np.cross(palm_forward, palm_side)

        def safe_norm(v):
            n = np.linalg.norm(v)
            if n < 1e-6:
                return v
            return v / n

        palm_forward = safe_norm(palm_forward)
        palm_side = safe_norm(palm_side)
        palm_normal = safe_norm(palm_normal)

        return np.concatenate([palm_forward, palm_side, palm_normal]).astype(np.float32)

    @staticmethod
    def _compose_feature_vector(coords: np.ndarray, velocity: np.ndarray, acceleration: np.ndarray) -> np.ndarray:
        orientation = HandLandmarkExtractor._compute_orientation_features(coords)
        motion_stats = np.array(
            [
                float(np.mean(np.linalg.norm(velocity[:, :2], axis=1))),
                float(np.max(np.linalg.norm(velocity[:, :2], axis=1))),
                float(np.mean(np.linalg.norm(acceleration[:, :2], axis=1))),
                float(np.max(np.linalg.norm(acceleration[:, :2], axis=1))),
            ],
            dtype=np.float32,
        )

        return np.concatenate(
            [coords.flatten(), velocity.flatten(), acceleration.flatten(), orientation, motion_stats]
        ).astype(np.float32)

    def feature_from_hand_landmarks(
        self,
        hand_landmarks,
        prev_coords: Optional[np.ndarray] = None,
        prev_velocity: Optional[np.ndarray] = None,
    ) -> FrameFeature:
        raw_coords = self._raw_coords(hand_landmarks)
        coords = self._normalize_coords(raw_coords)

        if prev_coords is None:
            velocity = np.zeros_like(coords, dtype=np.float32)
        else:
            velocity = (coords - prev_coords).astype(np.float32)

        if prev_velocity is None:
            acceleration = np.zeros_like(coords, dtype=np.float32)
        else:
            acceleration = (velocity - prev_velocity).astype(np.float32)

        quality = self._compute_hand_quality(raw_coords)

        feature_vector = self._compose_feature_vector(coords, velocity, acceleration)
        motion_speed = float(np.mean(np.linalg.norm(velocity[:, :2], axis=1)))

        return FrameFeature(
            feature_vector=feature_vector,
            coords=coords,
            velocity=velocity,
            acceleration=acceleration,
            motion_speed=motion_speed,
            clarity_score=quality["clarity_score"],
            edge_presence_score=quality["edge_presence_score"],
        )

    def extract_from_frame(
        self,
        frame_bgr: np.ndarray,
        prev_coords: Optional[np.ndarray] = None,
        prev_velocity: Optional[np.ndarray] = None,
    ) -> Optional[FrameFeature]:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.hands.process(frame_rgb)
        if not result.multi_hand_landmarks:
            return None

        hand_landmarks = result.multi_hand_landmarks[0]
        return self.feature_from_hand_landmarks(
            hand_landmarks=hand_landmarks,
            prev_coords=prev_coords,
            prev_velocity=prev_velocity,
        )

    @staticmethod
    def _rotate_coords(coords: np.ndarray, angle_deg: float) -> np.ndarray:
        angle_rad = np.deg2rad(angle_deg)
        rot = np.array(
            [[np.cos(angle_rad), -np.sin(angle_rad)], [np.sin(angle_rad), np.cos(angle_rad)]],
            dtype=np.float32,
        )
        rotated = coords.copy()
        rotated[:, :2] = rotated[:, :2] @ rot.T
        return rotated

    @staticmethod
    def _scale_coords(coords: np.ndarray, scale: float) -> np.ndarray:
        scaled = coords.copy()
        scaled[:, :3] *= scale
        return scaled

    def augment_feature_set(self, coords: np.ndarray, velocity: np.ndarray, acceleration: np.ndarray) -> List[np.ndarray]:
        augmented = []

        variants = [
            (coords, velocity, acceleration),
            (self._rotate_coords(coords, -12), self._rotate_coords(velocity, -12), self._rotate_coords(acceleration, -12)),
            (self._rotate_coords(coords, 12), self._rotate_coords(velocity, 12), self._rotate_coords(acceleration, 12)),
            (self._scale_coords(coords, 0.95), self._scale_coords(velocity, 0.95), self._scale_coords(acceleration, 0.95)),
            (self._scale_coords(coords, 1.05), self._scale_coords(velocity, 1.05), self._scale_coords(acceleration, 1.05)),
        ]

        # Mirroring variant
        mirrored_coords = coords.copy()
        mirrored_coords[:, 0] *= -1.0
        mirrored_vel = velocity.copy()
        mirrored_vel[:, 0] *= -1.0
        mirrored_acc = acceleration.copy()
        mirrored_acc[:, 0] *= -1.0
        variants.append((mirrored_coords, mirrored_vel, mirrored_acc))

        for c, v, a in variants:
            augmented.append(self._compose_feature_vector(c, v, a))

        return augmented

    def extract_from_video(self, video_path: str, frame_skip: int = 1, augment: bool = True) -> LandmarkExtractionResult:
        cap = cv2.VideoCapture(video_path)
        features: List[np.ndarray] = []
        frames_total = 0
        frames_with_hands = 0
        augmentation_samples = 0

        prev_coords = None
        prev_velocity = None

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            frames_total += 1
            if frame_skip > 1 and (frames_total % frame_skip != 0):
                continue

            frame_feature = self.extract_from_frame(frame, prev_coords=prev_coords, prev_velocity=prev_velocity)
            if frame_feature is None:
                continue

            frames_with_hands += 1
            prev_coords = frame_feature.coords
            prev_velocity = frame_feature.velocity

            if augment:
                aug_vectors = self.augment_feature_set(
                    frame_feature.coords,
                    frame_feature.velocity,
                    frame_feature.acceleration,
                )
                features.extend(aug_vectors)
                augmentation_samples += max(len(aug_vectors) - 1, 0)
            else:
                features.append(frame_feature.feature_vector)

        cap.release()
        return LandmarkExtractionResult(
            features=features,
            frames_total=frames_total,
            frames_with_hands=frames_with_hands,
            augmentation_samples=augmentation_samples,
        )

    def close(self):
        self.hands.close()
