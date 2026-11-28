"""Real-time sign language recognition inference engine.

Loads trained TensorFlow/Keras ASL classifier, performs live gesture prediction on
MediaPipe hand landmarks, and applies confidence filtering and temporal smoothing.
"""

from __future__ import annotations

import collections
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple, Union

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import tensorflow as tf

from src.hand_tracking import HandDetection, HandTracker


@dataclass
class SignPrediction:
    """Detailed prediction result for a detected hand."""

    hand_index: int
    raw_letter: str
    raw_confidence: float
    smoothed_letter: str
    smoothed_confidence: float
    is_confident: bool
    probabilities: np.ndarray
    hand: HandDetection


class PredictionSmoother:
    """Temporal smoothing filter using moving average probability distribution."""

    def __init__(self, window_size: int = 10, confidence_threshold: float = 0.60):
        """Initialize the smoother.

        Args:
            window_size: Number of recent frames to average over.
            confidence_threshold: Minimum probability required for a confident prediction.
        """
        self.window_size = max(1, window_size)
        self.confidence_threshold = confidence_threshold
        self.history: Deque[np.ndarray] = collections.deque(maxlen=self.window_size)

    def add_prediction(self, probabilities: np.ndarray) -> Tuple[int, float, bool]:
        """Add a new probability distribution vector and get smoothed prediction.

        Args:
            probabilities: 1D array of class probabilities (length 26).

        Returns:
            Tuple of (predicted_class_index, smoothed_confidence, is_confident).
        """
        self.history.append(probabilities)

        # Average probabilities across the sliding window
        avg_probs = np.mean(self.history, axis=0)
        best_idx = int(np.argmax(avg_probs))
        confidence = float(avg_probs[best_idx])
        is_confident = confidence >= self.confidence_threshold

        return best_idx, confidence, is_confident

    def reset(self) -> None:
        """Clear the history buffer."""
        self.history.clear()


class TextAccumulator:
    """Debounces and accumulates stable recognized letters into words/sentences."""

    def __init__(
        self,
        stability_threshold_frames: int = 12,
        cooldown_frames: int = 15,
    ):
        """Initialize the text accumulator.

        Args:
            stability_threshold_frames: Number of consecutive frames a letter must be held.
            cooldown_frames: Cooldown frames after adding a character before accepting the same.
        """
        self.stability_threshold = stability_threshold_frames
        self.cooldown_frames = cooldown_frames

        self.current_candidate: Optional[str] = None
        self.consecutive_count: int = 0
        self.cooldown: int = 0
        self.accumulated_text: str = ""

    def update(self, letter: Optional[str], is_confident: bool) -> Optional[str]:
        """Update with the current frame's prediction.

        Args:
            letter: Recognized character (e.g. "A") or None if no hand/low confidence.
            is_confident: Whether the prediction passed confidence threshold.

        Returns:
            Newly committed character if one was just committed, else None.
        """
        if self.cooldown > 0:
            self.cooldown -= 1

        if not is_confident or letter is None:
            self.consecutive_count = max(0, self.consecutive_count - 1)
            return None

        if letter == self.current_candidate:
            self.consecutive_count += 1
        else:
            self.current_candidate = letter
            self.consecutive_count = 1

        # Check if held long enough
        if self.consecutive_count >= self.stability_threshold and self.cooldown == 0:
            self.accumulated_text += letter
            self.cooldown = self.cooldown_frames
            self.consecutive_count = 0
            return letter

        return None

    def add_space(self) -> None:
        """Append space."""
        if not self.accumulated_text.endswith(" ") and len(self.accumulated_text) > 0:
            self.accumulated_text += " "

    def backspace(self) -> None:
        """Delete last character."""
        if len(self.accumulated_text) > 0:
            self.accumulated_text = self.accumulated_text[:-1]

    def clear(self) -> None:
        """Clear all accumulated text."""
        self.accumulated_text = ""
        self.consecutive_count = 0
        self.current_candidate = None


class SignPredictor:
    """Inference engine for real-time sign language alphabet recognition."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        classes_path: Optional[Union[str, Path]] = None,
        confidence_threshold: float = 0.60,
        smoothing_window: int = 10,
        tracker: Optional[HandTracker] = None,
    ):
        """Initialize the real-time predictor.

        Args:
            model_path: Path to trained Keras/H5 model file.
            classes_path: Path to classes.json metadata file.
            confidence_threshold: Minimum confidence score to accept prediction (default 0.60).
            smoothing_window: Moving average smoothing window size (default 10).
            tracker: Optional pre-initialized HandTracker instance.
        """
        self.confidence_threshold = confidence_threshold
        self.smoothing_window = smoothing_window

        # Hand tracking pipeline
        self.tracker = tracker or HandTracker()

        # Load trained classifier and classes
        self.model, self.classes = self._load_model_and_classes(model_path, classes_path)
        self.num_classes = len(self.classes)

        # Smoothers per hand index
        self.smoothers: Dict[int, PredictionSmoother] = {}
        self.accumulator = TextAccumulator()

    def _load_model_and_classes(
        self,
        model_path: Optional[Union[str, Path]],
        classes_path: Optional[Union[str, Path]],
    ) -> Tuple[tf.keras.Model, List[str]]:
        """Load the trained TensorFlow/Keras model and class names."""
        models_dir = PROJECT_ROOT / "models"

        # Resolve model file
        candidate_models = []
        if model_path:
            candidate_models.append(Path(model_path))
        candidate_models.extend(
            [
                models_dir / "asl_classifier.keras",
                models_dir / "asl_classifier.h5",
                Path("models/asl_classifier.keras"),
                Path("models/asl_classifier.h5"),
            ]
        )

        loaded_model = None
        for p in candidate_models:
            if p.exists():
                try:
                    loaded_model = tf.keras.models.load_model(str(p))
                    print(f"Loaded ASL classifier model from: {p}")
                    break
                except Exception as e:
                    print(f"Failed to load candidate {p}: {e}")

        if loaded_model is None:
            raise FileNotFoundError(
                "Trained model not found! Please run 'python -m src.train_model' first to train the classifier."
            )

        # Resolve classes file
        candidate_classes = []
        if classes_path:
            candidate_classes.append(Path(classes_path))
        candidate_classes.extend(
            [
                models_dir / "classes.json",
                PROJECT_ROOT / "data" / "processed" / "classes.json",
                Path("models/classes.json"),
            ]
        )

        classes: List[str] = [chr(i) for i in range(ord("A"), ord("Z") + 1)]
        for p in candidate_classes:
            if p.exists():
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                        if "classes" in meta:
                            classes = [str(c) for c in meta["classes"]]
                            print(f"Loaded {len(classes)} classes from {p}")
                            break
                except Exception as e:
                    print(f"Warning reading {p}: {e}")

        return loaded_model, classes

    def predict_features(
        self,
        features_63: np.ndarray,
        hand_index: int = 0,
    ) -> Tuple[str, float, str, float, bool, np.ndarray]:
        """Predict sign letter from 63D normalized feature vector.

        Returns:
            Tuple of (raw_letter, raw_confidence, smoothed_letter, smoothed_confidence, is_confident, probs).
        """
        # Ensure 2D batch shape (1, 63)
        if features_63.ndim == 1:
            features_63 = np.expand_dims(features_63, axis=0)

        probs = self.model.predict(features_63, verbose=0)[0]
        raw_idx = int(np.argmax(probs))
        raw_confidence = float(probs[raw_idx])
        raw_letter = self.classes[raw_idx] if raw_idx < len(self.classes) else "?"

        # Apply temporal smoothing
        if hand_index not in self.smoothers:
            self.smoothers[hand_index] = PredictionSmoother(
                window_size=self.smoothing_window,
                confidence_threshold=self.confidence_threshold,
            )

        smoother = self.smoothers[hand_index]
        smooth_idx, smooth_conf, is_confident = smoother.add_prediction(probs)
        smoothed_letter = self.classes[smooth_idx] if smooth_idx < len(self.classes) else "?"

        return (
            raw_letter,
            raw_confidence,
            smoothed_letter,
            smooth_conf,
            is_confident,
            probs,
        )

    def process_frame(
        self,
        frame: np.ndarray,
        draw: bool = True,
    ) -> Tuple[np.ndarray, List[SignPrediction]]:
        """Process a video frame, detect hands, and predict signs.

        Args:
            frame: OpenCV BGR frame.
            draw: Whether to render visualizations on the returned frame.

        Returns:
            Tuple of (output_frame, list_of_predictions).
        """
        annotated_frame, result, hands = self.tracker.process_frame(frame, draw=False)
        predictions: List[SignPrediction] = []

        active_indices = set()
        best_candidate: Optional[str] = None
        best_confident = False

        for hand in hands:
            active_indices.add(hand.index)
            features = self.tracker.extract_features(hand.landmarks_norm, normalize_to_wrist=True)

            (
                raw_letter,
                raw_conf,
                smooth_letter,
                smooth_conf,
                is_confident,
                probs,
            ) = self.predict_features(features, hand_index=hand.index)

            pred = SignPrediction(
                hand_index=hand.index,
                raw_letter=raw_letter,
                raw_confidence=raw_conf,
                smoothed_letter=smooth_letter,
                smoothed_confidence=smooth_conf,
                is_confident=is_confident,
                probabilities=probs,
                hand=hand,
            )
            predictions.append(pred)

            if is_confident and (best_candidate is None or smooth_conf > 0.5):
                best_candidate = smooth_letter
                best_confident = True

        # Clean up stale smoother buffers for hands that left the frame
        for idx in list(self.smoothers.keys()):
            if idx not in active_indices:
                del self.smoothers[idx]

        # Update text accumulator
        self.accumulator.update(best_candidate, best_confident)

        # Draw overlays if requested
        if draw:
            annotated_frame = self.draw_predictions(annotated_frame, result, predictions)

        return annotated_frame, predictions

    def draw_predictions(
        self,
        frame: np.ndarray,
        detection_result: Any,
        predictions: List[SignPrediction],
    ) -> np.ndarray:
        """Render high-contrast prediction overlays on video frame."""
        annotated = self.tracker.draw_landmarks(
            frame, detection_result, draw_bounding_box=False, draw_info=False
        )
        h, w = annotated.shape[:2]

        for pred in predictions:
            hand = pred.hand
            x, y, bw, bh = hand.bounding_box

            # Box color: Green if confident, Amber/Orange if uncertain
            box_color = (0, 230, 115) if pred.is_confident else (0, 165, 255)
            pt1 = (max(0, x - 12), max(0, y - 12))
            pt2 = (min(w, x + bw + 12), min(h, y + bh + 12))
            cv2.rectangle(annotated, pt1, pt2, box_color, 2)

            # Display prediction badge above bounding box
            badge_text = f"{pred.smoothed_letter} ({pred.smoothed_confidence * 100:.0f}%)"
            badge_y = max(35, y - 20)
            badge_x = max(10, x - 10)

            # Badge background
            (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
            cv2.rectangle(
                annotated,
                (badge_x, badge_y - th - 6),
                (badge_x + tw + 10, badge_y + 6),
                (30, 30, 30),
                -1,
            )
            cv2.putText(
                annotated,
                badge_text,
                (badge_x + 5, badge_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                box_color,
                2,
                cv2.LINE_AA,
            )

        # Bottom Bar: Accumulated Translated Text Banner
        banner_h = 70
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, h - banner_h), (w, h), (20, 20, 25), -1)
        cv2.addWeighted(overlay, 0.85, annotated, 0.15, 0, annotated)

        # Text display
        text_content = self.accumulator.accumulated_text
        display_str = f"Text: {text_content[-35:]}" if text_content else "Text: (hold sign to type)"
        cv2.putText(
            annotated,
            display_str,
            (20, h - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        return annotated


def run_live_translator(
    camera_id: int = 0,
    confidence_threshold: float = 0.60,
    smoothing_window: int = 10,
    width: int = 1280,
    height: int = 720,
) -> None:
    """Run real-time sign language to text translator application.

    Args:
        camera_id: Camera index (default 0).
        confidence_threshold: Confidence threshold for recognition (default 0.60).
        smoothing_window: Temporal smoothing window length (default 10).
        width: Video capture width.
        height: Video capture height.
    """
    print("=" * 65)
    print("Sign Language Translator - Phase 3: Real-Time Recognition")
    print("=" * 65)
    print(f"Opening camera {camera_id}...")

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"Error: Unable to open camera {camera_id}.")
        print("Tip: Run unit tests to verify inference without a physical camera:")
        print("     pytest tests/test_predict.py -v")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    predictor = SignPredictor(
        confidence_threshold=confidence_threshold,
        smoothing_window=smoothing_window,
    )
    print("Inference Engine ready.")
    print("Controls:")
    print("  [SPACE]      Add space to text")
    print("  [BACKSPACE]  Delete last character")
    print("  [c]          Clear text")
    print("  [q] / [ESC]  Quit")

    prev_time = time.time()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture webcam frame.")
            break

        # Mirror horizontally for natural selfie view
        frame = cv2.flip(frame, 1)

        # Inference & annotation
        annotated, preds = predictor.process_frame(frame, draw=True)

        # FPS calculation
        curr_time = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(1e-5, (curr_time - prev_time)))
        prev_time = curr_time

        # Header HUD
        cv2.putText(
            annotated,
            f"FPS: {fps:.1f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        status_txt = f"Confidence Filter: {int(confidence_threshold * 100)}% | Smoothing: {smoothing_window}f"
        cv2.putText(
            annotated,
            status_txt,
            (120, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow("Sign Language Translator - Real-Time Recognition", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break
        elif key == 32:  # SPACE
            predictor.accumulator.add_space()
        elif key == 8:  # BACKSPACE
            predictor.accumulator.backspace()
        elif key == ord("c") or key == ord("C"):
            predictor.accumulator.clear()

    cap.release()
    cv2.destroyAllWindows()
    print("Translator closed.")


if __name__ == "__main__":
    cam = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 0
    run_live_translator(camera_id=cam)
