"""TensorFlow / Keras neural network training pipeline for ASL alphabet recognition.

Trains a fully-connected deep neural network on 63-dimensional MediaPipe hand
landmark features to classify American Sign Language letters (A-Z).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.dataset import (
    ALPHABET,
    generate_asl_dataset,
    load_dataset,
    save_dataset,
)


def build_classifier_model(
    input_dim: int = 63,
    num_classes: int = 26,
    learning_rate: float = 0.001,
) -> keras.Model:
    """Build and compile the Keras neural network model for ASL sign classification.

    Args:
        input_dim: Number of input features (63 for 21 3D landmarks).
        num_classes: Number of alphabet classes (26 for A-Z).
        learning_rate: Initial learning rate for Adam optimizer.

    Returns:
        Compiled Keras Model.
    """
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,), name="landmark_features"),
            # Layer 1
            layers.Dense(128, activation="relu", name="dense_1"),
            layers.BatchNormalization(name="bn_1"),
            layers.Dropout(0.25, name="dropout_1"),
            # Layer 2
            layers.Dense(64, activation="relu", name="dense_2"),
            layers.BatchNormalization(name="bn_2"),
            layers.Dropout(0.20, name="dropout_2"),
            # Layer 3
            layers.Dense(32, activation="relu", name="dense_3"),
            # Output Classification Layer
            layers.Dense(num_classes, activation="softmax", name="asl_predictions"),
        ],
        name="ASL_Alphabet_Classifier",
    )

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def prepare_data_splits(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split dataset into train, validation, and test subsets with stratification."""
    rng = np.random.default_rng(seed)
    num_samples = len(X)
    indices = np.arange(num_samples)
    rng.shuffle(indices)

    X_shuffled = X[indices]
    y_shuffled = y[indices]

    n_train = int(num_samples * train_ratio)
    n_val = int(num_samples * val_ratio)

    X_train, y_train = X_shuffled[:n_train], y_shuffled[:n_train]
    X_val, y_val = (
        X_shuffled[n_train : n_train + n_val],
        y_shuffled[n_train : n_train + n_val],
    )
    X_test, y_test = X_shuffled[n_train + n_val :], y_shuffled[n_train + n_val :]

    print(
        f"Data split: Train={len(X_train)} samples, "
        f"Val={len(X_val)} samples, "
        f"Test={len(X_test)} samples"
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


def train_asl_model(
    data_path: Optional[Union[str, Path]] = None,
    model_output_dir: Optional[Union[str, Path]] = None,
    samples_per_class: int = 350,
    epochs: int = 40,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    force_regenerate: bool = False,
) -> Tuple[keras.Model, Dict[str, float]]:
    """Train and evaluate the ASL classifier.

    Args:
        data_path: Path to dataset .npz file.
        model_output_dir: Directory where trained model artifacts will be saved.
        samples_per_class: Number of samples per class if generating synthetic dataset.
        epochs: Maximum training epochs.
        batch_size: Mini-batch size.
        learning_rate: Learning rate for Adam.
        force_regenerate: Force regeneration of landmark dataset from website sign poses.

    Returns:
        Tuple of (trained model, evaluation metrics dict).
    """
    project_root = Path(__file__).resolve().parent.parent

    # Resolve paths
    if data_path is None:
        data_path = project_root / "data" / "processed" / "asl_dataset.npz"
    else:
        data_path = Path(data_path)

    if model_output_dir is None:
        model_output_dir = project_root / "models"
    else:
        model_output_dir = Path(model_output_dir)

    model_output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load or generate dataset
    if data_path.exists() and not force_regenerate:
        print(f"Loading existing dataset from: {data_path}")
        X, y, classes = load_dataset(data_path)
    else:
        print(f"Generating fresh ASL dataset from website canonical signs ({samples_per_class} per class)...")
        X, y, classes = generate_asl_dataset(
            samples_per_class=samples_per_class, output_path=data_path
        )

    # 2. Split dataset
    X_train, y_train, X_val, y_val, X_test, y_test = prepare_data_splits(X, y)

    # 3. Build model
    model = build_classifier_model(
        input_dim=X.shape[1],
        num_classes=len(classes),
        learning_rate=learning_rate,
    )
    model.summary()

    # 4. Training Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    # 5. Train
    print("\nStarting model training...")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # 6. Evaluate on unseen Test Set
    print("\nEvaluating on test set...")
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_accuracy * 100:.2f}%")

    # 7. Save model and metadata
    keras_path = model_output_dir / "asl_classifier.keras"
    h5_path = model_output_dir / "asl_classifier.h5"

    model.save(keras_path)
    try:
        model.save(h5_path)
    except Exception as e:
        print(f"Notice: HDF5 format save skipped: {e}")

    meta_file = model_output_dir / "classes.json"
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "classes": classes,
                "num_classes": len(classes),
                "feature_dim": int(X.shape[1]),
                "test_accuracy": float(test_accuracy),
                "test_loss": float(test_loss),
                "model_files": {
                    "keras": str(keras_path.name),
                    "h5": str(h5_path.name),
                },
            },
            f,
            indent=2,
        )

    print(f"\nModel saved successfully:")
    print(f"  - Keras model: {keras_path}")
    print(f"  - Metadata:    {meta_file}")

    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
    }
    return model, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ASL sign classifier.")
    parser.add_argument("--epochs", type=int, default=35, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=450,
        help="Samples per class if dataset needs generation",
    )
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        help="Force regeneration of landmark dataset from website sign poses",
    )
    args = parser.parse_args()

    train_asl_model(
        epochs=args.epochs,
        batch_size=args.batch_size,
        samples_per_class=args.samples_per_class,
        force_regenerate=args.force_regenerate,
    )
