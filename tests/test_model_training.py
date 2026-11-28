"""Tests for ASL dataset generation, preprocessing, and TensorFlow model training."""

from pathlib import Path
import numpy as np
import pytest
import tensorflow as tf
from src.dataset import (
    ALPHABET,
    generate_canonical_landmarks,
    generate_asl_dataset,
    apply_augmentation,
)
from src.train_model import build_classifier_model, prepare_data_splits


def test_alphabet_classes_definition():
    """Verify all 26 uppercase English letters are defined."""
    assert len(ALPHABET) == 26
    assert ALPHABET[0] == "A"
    assert ALPHABET[-1] == "Z"


def test_canonical_landmark_generation():
    """Verify canonical landmark generation produces (21, 3) arrays."""
    for letter in ["A", "B", "C", "L", "V", "Y", "Z"]:
        pts = generate_canonical_landmarks(letter)
        assert pts.shape == (21, 3)
        assert not np.isnan(pts).any()
        # Wrist at origin
        assert np.allclose(pts[0], [0, 0, 0])


def test_augmentation_pipeline():
    """Verify augmentation outputs 63-dimensional normalized feature vectors."""
    canonical = generate_canonical_landmarks("A")
    feat = apply_augmentation(canonical)

    assert isinstance(feat, np.ndarray)
    assert feat.shape == (63,)
    assert not np.isnan(feat).any()
    # First 3 coordinates should be zero (wrist relative)
    assert pytest.approx(feat[0], abs=1e-5) == 0.0
    assert pytest.approx(feat[1], abs=1e-5) == 0.0
    assert pytest.approx(feat[2], abs=1e-5) == 0.0


def test_generate_asl_dataset_mini():
    """Verify dataset generation on small sample size."""
    samples_per_class = 5
    X, y, classes = generate_asl_dataset(samples_per_class=samples_per_class, seed=123)

    expected_total = 26 * samples_per_class
    assert X.shape == (expected_total, 63)
    assert y.shape == (expected_total,)
    assert len(classes) == 26
    assert np.min(y) == 0
    assert np.max(y) == 25


def test_classifier_model_architecture():
    """Verify model output shape and softmax properties."""
    model = build_classifier_model(input_dim=63, num_classes=26)
    assert model is not None

    # Dummy input
    dummy_input = np.random.randn(4, 63).astype(np.float32)
    preds = model.predict(dummy_input, verbose=0)

    assert preds.shape == (4, 26)
    # Check probabilities sum to 1
    assert np.allclose(np.sum(preds, axis=1), 1.0, atol=1e-4)


def test_quick_training_loop(tmp_path):
    """Verify model trains and saves successfully."""
    # Fast mini dataset
    X, y, _ = generate_asl_dataset(samples_per_class=10, seed=42)
    X_train, y_train, X_val, y_val, X_test, y_test = prepare_data_splits(X, y)

    model = build_classifier_model(input_dim=63, num_classes=26)
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=3,
        batch_size=16,
        verbose=0,
    )

    assert "loss" in history.history
    assert len(history.history["loss"]) == 3

    # Test saving
    save_path = tmp_path / "test_model.keras"
    model.save(save_path)
    assert save_path.exists()

    # Test loading
    loaded = tf.keras.models.load_model(save_path)
    test_preds = loaded.predict(X_test[:2], verbose=0)
    assert test_preds.shape == (2, 26)
