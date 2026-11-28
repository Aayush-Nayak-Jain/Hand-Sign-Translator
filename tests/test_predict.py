"""Unit and integration tests for real-time sign language prediction and inference."""

import numpy as np
import pytest
from src.predict import PredictionSmoother, TextAccumulator, SignPredictor


def test_prediction_smoother_averaging():
    """Verify temporal smoothing averages sliding window probabilities."""
    smoother = PredictionSmoother(window_size=3, confidence_threshold=0.5)

    # Distribution skewed to class 0
    p1 = np.zeros(26)
    p1[0] = 0.9
    p1[1] = 0.1

    # Distribution skewed to class 1
    p2 = np.zeros(26)
    p2[1] = 0.8
    p2[0] = 0.2

    # Distribution skewed to class 0 again
    p3 = np.zeros(26)
    p3[0] = 0.8
    p3[1] = 0.2

    smoother.add_prediction(p1)
    smoother.add_prediction(p2)
    best_idx, conf, is_confident = smoother.add_prediction(p3)

    # Mean of class 0 is (0.9 + 0.2 + 0.8) / 3 = 0.633
    # Mean of class 1 is (0.1 + 0.8 + 0.2) / 3 = 0.366
    assert best_idx == 0
    assert conf > 0.6
    assert is_confident is True


def test_confidence_filtering():
    """Verify low confidence predictions are flagged."""
    smoother = PredictionSmoother(window_size=5, confidence_threshold=0.75)

    # Uniform distribution (confidence ~ 1/26 ≈ 0.038)
    uniform_p = np.ones(26) / 26.0
    _, conf, is_confident = smoother.add_prediction(uniform_p)

    assert conf < 0.1
    assert is_confident is False


def test_text_accumulator_actions():
    """Verify TextAccumulator stability threshold, space, backspace, and clear."""
    acc = TextAccumulator(stability_threshold_frames=3, cooldown_frames=3)

    # Frame 1: "A"
    res1 = acc.update("A", is_confident=True)
    assert res1 is None
    assert acc.accumulated_text == ""

    # Frame 2: "A"
    res2 = acc.update("A", is_confident=True)
    assert res2 is None

    # Frame 3: "A" (meets stability threshold)
    res3 = acc.update("A", is_confident=True)
    assert res3 == "A"
    assert acc.accumulated_text == "A"

    # Frame 4: cooldown in effect, does not duplicate
    res4 = acc.update("A", is_confident=True)
    assert res4 is None
    assert acc.accumulated_text == "A"

    # Test space
    acc.add_space()
    assert acc.accumulated_text == "A "

    # Test backspace
    acc.backspace()
    assert acc.accumulated_text == "A"

    # Test clear
    acc.clear()
    assert acc.accumulated_text == ""


def test_sign_predictor_feature_inference():
    """Verify SignPredictor loads model and performs inference on 63D features."""
    predictor = SignPredictor(confidence_threshold=0.5, smoothing_window=5)

    assert predictor.model is not None
    assert len(predictor.classes) == 26

    # Test dummy 63D feature
    dummy_feat = np.zeros(63, dtype=np.float32)
    (
        raw_letter,
        raw_conf,
        smooth_letter,
        smooth_conf,
        is_confident,
        probs,
    ) = predictor.predict_features(dummy_feat)

    assert len(probs) == 26
    assert raw_letter in predictor.classes
    assert smooth_letter in predictor.classes
    assert 0.0 <= raw_conf <= 1.0
    assert 0.0 <= smooth_conf <= 1.0


def test_sign_predictor_process_empty_frame():
    """Verify SignPredictor handles image frames without detected hands."""
    predictor = SignPredictor()
    empty_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    annotated, predictions = predictor.process_frame(empty_frame, draw=True)

    assert annotated.shape == empty_frame.shape
    assert isinstance(predictions, list)
    assert len(predictions) == 0
