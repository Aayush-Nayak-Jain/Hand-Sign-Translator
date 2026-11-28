"""Hand tracking module using MediaPipe and OpenCV.

Provides real-time hand detection, 21-landmark extraction, coordinate
normalization, and visualization for sign language translation.
"""

from __future__ import annotations

import os
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Default model download URL for MediaPipe Hand Landmarker
DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# 21 Hand landmark connections (Mediapipe standard)
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index finger
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle finger
    (9, 10), (10, 11), (11, 12),
    # Ring finger
    (13, 14), (14, 15), (15, 16),
    # Pinky finger
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm connections
    (5, 9), (9, 13), (13, 17),
]


@dataclass
class HandDetection:
    """Represents a detected hand and its landmarks."""

    index: int
    handedness: str  # "Left" or "Right"
    score: float
    landmarks_norm: List[Tuple[float, float, float]]  # Normalized (x, y, z)
    landmarks_px: List[Tuple[int, int, int]]  # Pixel coordinates (x, y, z)
    bounding_box: Tuple[int, int, int, int]  # (xmin, ymin, width, height)


class HandTracker:
    """MediaPipe-based hand tracker for gesture and sign language recognition."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        num_hands: int = 2,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        """Initialize the hand tracker.

        Args:
            model_path: Path to hand_landmarker.task model file. If None or not found,
                it resolves from models/ directory or downloads automatically.
            num_hands: Maximum number of hands to detect (default 2).
            min_hand_detection_confidence: Detection confidence threshold.
            min_hand_presence_confidence: Presence confidence threshold.
            min_tracking_confidence: Tracking confidence threshold.
        """
        self.num_hands = num_hands
        self.min_detection_confidence = min_hand_detection_confidence
        self.min_presence_confidence = min_hand_presence_confidence
        self.min_tracking_confidence = min_tracking_confidence

        self.model_path = self._resolve_model_path(model_path)
        self._init_detector()

    def _resolve_model_path(self, model_path: Optional[Union[str, Path]]) -> Path:
        """Resolve model path, downloading if necessary."""
        if model_path is not None:
            resolved = Path(model_path)
            if resolved.exists():
                return resolved

        # Default paths to check
        candidates = [
            Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task",
            Path("models/hand_landmarker.task"),
            Path("hand_landmarker.task"),
        ]

        for p in candidates:
            if p.exists():
                return p

        # If not found, download to the models directory
        target = candidates[0]
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Model not found. Downloading hand_landmarker.task from Google to {target}...")
        urllib.request.urlretrieve(DEFAULT_MODEL_URL, target)
        print("Download complete.")
        return target

    def _init_detector(self) -> None:
        """Initialize the MediaPipe HandLandmarker detector."""
        base_options = python.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=self.num_hands,
            min_hand_detection_confidence=self.min_detection_confidence,
            min_hand_presence_confidence=self.min_presence_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def detect(self, frame: np.ndarray) -> vision.HandLandmarkerResult:
        """Perform hand landmark detection on an OpenCV BGR frame.

        Args:
            frame: BGR image from OpenCV (H, W, 3).

        Returns:
            HandLandmarkerResult containing detected hand landmarks.
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        return self.detector.detect(mp_image)

    def get_detected_hands(
        self, frame: np.ndarray, result: vision.HandLandmarkerResult
    ) -> List[HandDetection]:
        """Parse detection results into structured HandDetection objects.

        Args:
            frame: OpenCV image used for pixel coordinate scaling.
            result: Result from `detect()`.

        Returns:
            List of HandDetection objects.
        """
        hands: List[HandDetection] = []
        if not result or not result.hand_landmarks:
            return hands

        h, w = frame.shape[:2]

        for i, landmarks in enumerate(result.hand_landmarks):
            # Handedness label and confidence
            handedness = "Hand"
            score = 1.0
            if result.handedness and i < len(result.handedness):
                first_cat = result.handedness[i][0]
                handedness = first_cat.category_name
                score = first_cat.score

            norm_coords: List[Tuple[float, float, float]] = []
            px_coords: List[Tuple[int, int, int]] = []
            xs: List[int] = []
            ys: List[int] = []

            for lm in landmarks:
                norm_coords.append((lm.x, lm.y, lm.z))
                px_x = int(lm.x * w)
                px_y = int(lm.y * h)
                px_z = int(lm.z * w)
                px_coords.append((px_x, px_y, px_z))
                xs.append(px_x)
                ys.append(px_y)

            # Compute bounding box
            xmin, xmax = max(0, min(xs)), min(w, max(xs))
            ymin, ymax = max(0, min(ys)), min(h, max(ys))
            bbox = (xmin, ymin, xmax - xmin, ymax - ymin)

            hands.append(
                HandDetection(
                    index=i,
                    handedness=handedness,
                    score=score,
                    landmarks_norm=norm_coords,
                    landmarks_px=px_coords,
                    bounding_box=bbox,
                )
            )

        return hands

    def extract_features(
        self,
        hand_landmarks: List[Any],
        normalize_to_wrist: bool = True,
    ) -> np.ndarray:
        """Extract a 1D feature vector (63 dimensions) from 21 hand landmarks.

        Args:
            hand_landmarks: List of landmarks for a single hand (21 landmarks).
            normalize_to_wrist: If True, subtract the wrist (landmark 0) coordinate
                from all points so the feature vector is invariant to hand screen position.

        Returns:
            1D numpy array of shape (63,) containing [dx0, dy0, dz0, ..., dx20, dy20, dz20].
        """
        # Accept either list of tuples or list of NormalizedLandmark
        coords = []
        for lm in hand_landmarks:
            if hasattr(lm, "x"):
                coords.append([lm.x, lm.y, lm.z])
            else:
                coords.append([lm[0], lm[1], lm[2]])

        arr = np.array(coords, dtype=np.float32)  # Shape (21, 3)

        if normalize_to_wrist and len(arr) > 0:
            wrist = arr[0].copy()
            arr = arr - wrist

            # Normalize by max distance to make scale-invariant
            max_val = np.max(np.abs(arr))
            if max_val > 1e-6:
                arr = arr / max_val

        return arr.flatten()

    def draw_landmarks(
        self,
        frame: np.ndarray,
        result: vision.HandLandmarkerResult,
        draw_bounding_box: bool = True,
        draw_info: bool = True,
    ) -> np.ndarray:
        """Draw landmarks, connections, and annotations on the frame.

        Args:
            frame: OpenCV BGR frame.
            result: Result from `detect()`.
            draw_bounding_box: Whether to draw bounding box around detected hands.
            draw_info: Whether to draw handedness and score label.

        Returns:
            Annotated frame.
        """
        annotated = frame.copy()
        hands = self.get_detected_hands(frame, result)

        for hand in hands:
            # Draw connections (lines)
            for start_idx, end_idx in HAND_CONNECTIONS:
                if start_idx < len(hand.landmarks_px) and end_idx < len(hand.landmarks_px):
                    pt1 = (hand.landmarks_px[start_idx][0], hand.landmarks_px[start_idx][1])
                    pt2 = (hand.landmarks_px[end_idx][0], hand.landmarks_px[end_idx][1])
                    cv2.line(annotated, pt1, pt2, (0, 230, 115), 2, cv2.LINE_AA)

            # Draw landmark points (circles)
            for idx, pt in enumerate(hand.landmarks_px):
                # Highlight fingertips (landmarks 4, 8, 12, 16, 20) with distinct color
                is_tip = idx in (4, 8, 12, 16, 20)
                color = (0, 140, 255) if is_tip else (255, 200, 0)
                radius = 6 if is_tip else 4
                cv2.circle(annotated, (pt[0], pt[1]), radius, color, -1, cv2.LINE_AA)
                cv2.circle(annotated, (pt[0], pt[1]), radius + 1, (255, 255, 255), 1, cv2.LINE_AA)

            # Draw bounding box and label
            if draw_bounding_box:
                x, y, w, h = hand.bounding_box
                cv2.rectangle(
                    annotated,
                    (max(0, x - 10), max(0, y - 10)),
                    (min(frame.shape[1], x + w + 10), min(frame.shape[0], y + h + 10)),
                    (255, 120, 0),
                    2,
                )

            if draw_info:
                x, y, _, _ = hand.bounding_box
                label = f"{hand.handedness} ({hand.score * 100:.1f}%)"
                cv2.putText(
                    annotated,
                    label,
                    (max(10, x - 10), max(25, y - 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        return annotated

    def process_frame(
        self, frame: np.ndarray, draw: bool = True
    ) -> Tuple[np.ndarray, vision.HandLandmarkerResult, List[HandDetection]]:
        """Convenience method to detect, parse, and optionally annotate a frame.

        Args:
            frame: OpenCV BGR frame.
            draw: Whether to draw landmarks on the returned frame.

        Returns:
            Tuple of (output_frame, result, hand_detections).
        """
        result = self.detect(frame)
        hands = self.get_detected_hands(frame, result)
        output_frame = self.draw_landmarks(frame, result) if draw else frame
        return output_frame, result, hands


def run_live_prototype(camera_id: int = 0, width: int = 1280, height: int = 720) -> None:
    """Run live webcam hand tracking prototype (Phase 1 deliverable).

    Args:
        camera_id: Webcam index (default 0).
        width: Capture frame width.
        height: Capture frame height.
    """
    print("=" * 60)
    print("Sign Language Translator - Phase 1: Live Hand Tracking")
    print("=" * 60)
    print(f"Opening camera {camera_id}...")

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"Error: Unable to open camera {camera_id}.")
        print("Tip: If you do not have a physical webcam connected, run the test script:")
        print("     python -m pytest tests/test_hand_tracking.py")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    tracker = HandTracker()
    print("MediaPipe HandTracker initialized.")
    print("Press 'q' or ESC in the video window to quit.")

    prev_time = time.time()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame from webcam.")
            break

        # Flip horizontally for natural selfie view
        frame = cv2.flip(frame, 1)

        # Process frame
        annotated, _, hands = tracker.process_frame(frame, draw=True)

        # Compute FPS
        curr_time = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(1e-5, (curr_time - prev_time)))
        prev_time = curr_time

        # Draw UI overlay
        cv2.putText(
            annotated,
            f"FPS: {fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            f"Hands Detected: {len(hands)}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            "Sign Language Translator | Phase 1 Prototype",
            (20, annotated.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow("Sign Language Translator - Live Hand Detection", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Live hand tracking session terminated.")


if __name__ == "__main__":
    cam_index = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 0
    run_live_prototype(camera_id=cam_index)
