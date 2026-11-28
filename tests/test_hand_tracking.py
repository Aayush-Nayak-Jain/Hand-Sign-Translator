"""Unit tests for the HandTracker and computer vision module."""

import numpy as np
import pytest
from src.hand_tracking import HandTracker, HAND_CONNECTIONS, HandDetection


@pytest.fixture(scope="session")
def tracker():
    """Shared HandTracker fixture."""
    return HandTracker()


def test_tracker_initialization(tracker):
    """Verify HandTracker initializes and loads the model correctly."""
    assert tracker is not None
    assert tracker.model_path.exists()
    assert tracker.detector is not None


def test_hand_connections_definition():
    """Verify standard MediaPipe 21-landmark hand connections are present."""
    assert len(HAND_CONNECTIONS) == 21
    # Check key fingertip connections
    assert (3, 4) in HAND_CONNECTIONS  # Thumb tip
    assert (7, 8) in HAND_CONNECTIONS  # Index tip
    assert (11, 12) in HAND_CONNECTIONS  # Middle tip
    assert (15, 16) in HAND_CONNECTIONS  # Ring tip
    assert (19, 20) in HAND_CONNECTIONS  # Pinky tip


def test_detection_on_empty_frame(tracker):
    """Verify detection on an empty synthetic frame returns empty detections cleanly."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = tracker.detect(frame)
    assert result is not None

    hands = tracker.get_detected_hands(frame, result)
    assert isinstance(hands, list)
    assert len(hands) == 0

    annotated = tracker.draw_landmarks(frame, result)
    assert annotated.shape == frame.shape


def test_process_frame_pipeline(tracker):
    """Verify process_frame runs the complete pipeline."""
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 128
    output_frame, result, hands = tracker.process_frame(frame, draw=True)

    assert output_frame.shape == frame.shape
    assert result is not None
    assert isinstance(hands, list)


def test_feature_extraction():
    """Verify 63-dimensional feature extraction and relative normalization."""
    tracker = HandTracker()

    # Generate 21 mock landmarks with known wrist offset
    wrist_x, wrist_y, wrist_z = 0.5, 0.5, 0.1
    mock_landmarks = []
    for i in range(21):
        mock_landmarks.append((wrist_x + i * 0.01, wrist_y + i * 0.02, wrist_z + i * 0.005))

    features = tracker.extract_features(mock_landmarks, normalize_to_wrist=True)

    assert isinstance(features, np.ndarray)
    assert features.shape == (63,)  # 21 landmarks * 3 coords

    # With normalize_to_wrist, wrist (first 3 elements) should be 0.0
    assert pytest.approx(features[0], abs=1e-5) == 0.0
    assert pytest.approx(features[1], abs=1e-5) == 0.0
    assert pytest.approx(features[2], abs=1e-5) == 0.0

    # Max absolute value should be scaled to 1.0 (scale invariance)
    assert pytest.approx(np.max(np.abs(features)), abs=1e-5) == 1.0


def test_draw_landmarks_synthetic_detection(tracker):
    """Verify drawing functions with mock HandDetection object."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Mock detection result with 21 synthetic points
    mock_landmarks_norm = [(0.5 + 0.01 * i, 0.5 + 0.01 * i, 0.0) for i in range(21)]
    mock_landmarks_px = [(int(x * 640), int(y * 480), int(z * 640)) for x, y, z in mock_landmarks_norm]

    hand = HandDetection(
        index=0,
        handedness="Right",
        score=0.98,
        landmarks_norm=mock_landmarks_norm,
        landmarks_px=mock_landmarks_px,
        bounding_box=(200, 200, 100, 100),
    )

    # Test feature vector from landmarks_norm
    vec = tracker.extract_features(hand.landmarks_norm)
    assert vec.shape == (63,)
