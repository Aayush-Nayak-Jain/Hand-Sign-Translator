"""End-to-end integration tests verifying the full 5-week pipeline."""

from pathlib import Path
import numpy as np
import pytest
from src.hand_tracking import HandTracker
from src.predict import SignPredictor
from src.text_to_sign import TextToSignTranslator
from src.app import load_model_metadata


def test_end_to_end_pipeline():
    """Verify end-to-end pipeline: HandTracker -> SignPredictor -> TextToSignTranslator."""
    # 1. Initialize tracker
    tracker = HandTracker()
    assert tracker is not None

    # 2. Initialize predictor
    predictor = SignPredictor(tracker=tracker)
    assert predictor.model is not None
    assert len(predictor.classes) == 26

    # 3. Simulate hand features
    features = np.zeros(63, dtype=np.float32)
    (
        raw_letter,
        raw_conf,
        smooth_letter,
        smooth_conf,
        is_confident,
        _,
    ) = predictor.predict_features(features)

    assert raw_letter in predictor.classes
    assert smooth_letter in predictor.classes

    # 4. Reverse translate predicted letter into sign card
    translator = TextToSignTranslator()
    cards = translator.translate_to_sign_cards(smooth_letter)
    assert len(cards) == 1
    assert cards[0].character == smooth_letter
    assert cards[0].image.shape[2] == 3


def test_app_metadata_loading():
    """Verify Streamlit app metadata loads valid training statistics."""
    meta = load_model_metadata()
    assert isinstance(meta, dict)
    assert "classes" in meta
    assert len(meta["classes"]) == 26
    assert meta.get("num_classes") == 26
    assert "test_accuracy" in meta
