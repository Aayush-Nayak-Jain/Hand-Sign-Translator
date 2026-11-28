"""ASL alphabet dataset generator, extractor, and preprocessor.

Generates and manages 63-dimensional normalized hand landmark features (21 landmarks x 3)
for American Sign Language (ASL) alphabet letters A through Z. Supports synthetic anatomical
landmark generation with augmentation, batch image feature extraction via MediaPipe,
and saving/loading standardized datasets.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

# ASL 26 alphabet classes
ALPHABET = [chr(i) for i in range(ord("A"), ord("Z") + 1)]
CLASS_TO_INDEX: Dict[str, int] = {letter: idx for idx, letter in enumerate(ALPHABET)}
INDEX_TO_CLASS: Dict[int, str] = {idx: letter for idx, letter in enumerate(ALPHABET)}


# Base anatomical template for hand joints (Wrist at origin (0, 0, 0))
# Canonical relative positions of MCP joints from wrist in MediaPipe image frame (-Y is UP)
MCP_BASES = {
    "thumb": np.array([-0.08, -0.06, 0.0], dtype=np.float32),
    "index": np.array([-0.04, -0.20, 0.0], dtype=np.float32),
    "middle": np.array([0.00, -0.22, 0.0], dtype=np.float32),
    "ring": np.array([0.04, -0.20, 0.0], dtype=np.float32),
    "pinky": np.array([0.08, -0.17, 0.0], dtype=np.float32),
}

# Approximate bone segment lengths (MCP->PIP, PIP->DIP, DIP->Tip)
SEGMENT_LENGTHS = {
    "thumb": [0.06, 0.05, 0.04],
    "index": [0.07, 0.05, 0.04],
    "middle": [0.08, 0.06, 0.04],
    "ring": [0.07, 0.05, 0.04],
    "pinky": [0.05, 0.04, 0.03],
}

# Sign specifications for each letter (Finger extension states:
# 1.0 = fully extended upright, 0.0 = fully curled down, 0.5 = curved/half-curled, -0.2 = tucked)
# [thumb_ext, index_ext, middle_ext, ring_ext, pinky_ext] + special flags
SIGN_CONFIGS: Dict[str, Dict[str, Union[List[float], str]]] = {
    "A": {"extensions": [1.0, 0.0, 0.0, 0.0, 0.0], "thumb_pos": "upright_alongside"},
    "B": {"extensions": [0.0, 1.0, 1.0, 1.0, 1.0], "thumb_pos": "tucked_across_palm"},
    "C": {"extensions": [0.6, 0.6, 0.6, 0.6, 0.6], "thumb_pos": "curved_opposing"},
    "D": {"extensions": [0.0, 1.0, 0.0, 0.0, 0.0], "thumb_pos": "touching_middle"},
    "E": {"extensions": [0.0, 0.0, 0.0, 0.0, 0.0], "thumb_pos": "curled_under_fingers"},
    "F": {"extensions": [0.2, 0.2, 1.0, 1.0, 1.0], "thumb_pos": "touching_index"},
    "G": {"extensions": [0.8, 0.8, 0.0, 0.0, 0.0], "orientation": "horizontal_side"},
    "H": {"extensions": [0.0, 0.9, 0.9, 0.0, 0.0], "orientation": "horizontal_side"},
    "I": {"extensions": [0.0, 0.0, 0.0, 0.0, 1.0], "thumb_pos": "tucked_across_fingers"},
    "J": {"extensions": [0.0, 0.0, 0.0, 0.0, 1.0], "orientation": "pinky_curved"},
    "K": {"extensions": [0.5, 1.0, 0.8, 0.0, 0.0], "orientation": "k_spread"},
    "L": {"extensions": [1.0, 1.0, 0.0, 0.0, 0.0], "thumb_pos": "extended_perpendicular"},
    "M": {"extensions": [-0.1, 0.0, 0.0, 0.0, 0.0], "thumb_pos": "under_three_fingers"},
    "N": {"extensions": [-0.1, 0.0, 0.0, 0.0, 0.0], "thumb_pos": "under_two_fingers"},
    "O": {"extensions": [0.3, 0.3, 0.3, 0.3, 0.3], "thumb_pos": "tips_together_circle"},
    "P": {"extensions": [0.5, 1.0, 0.8, 0.0, 0.0], "orientation": "pointing_down"},
    "Q": {"extensions": [0.8, 0.8, 0.0, 0.0, 0.0], "orientation": "pointing_down"},
    "R": {"extensions": [0.0, 1.0, 1.0, 0.0, 0.0], "orientation": "crossed_index_middle"},
    "S": {"extensions": [0.1, 0.0, 0.0, 0.0, 0.0], "thumb_pos": "fist_thumb_front"},
    "T": {"extensions": [-0.1, 0.0, 0.0, 0.0, 0.0], "thumb_pos": "under_one_finger"},
    "U": {"extensions": [0.0, 1.0, 1.0, 0.0, 0.0], "orientation": "together_upright"},
    "V": {"extensions": [0.0, 1.0, 1.0, 0.0, 0.0], "orientation": "v_spread"},
    "W": {"extensions": [0.0, 1.0, 1.0, 1.0, 0.0], "orientation": "w_spread"},
    "X": {"extensions": [0.0, 0.4, 0.0, 0.0, 0.0], "orientation": "index_hook"},
    "Y": {"extensions": [1.0, 0.0, 0.0, 0.0, 1.0], "thumb_pos": "extended_outward"},
    "Z": {"extensions": [0.0, 1.0, 0.0, 0.0, 0.0], "orientation": "index_pointing_forward"},
}


def _build_finger(
    base: np.ndarray,
    lengths: List[float],
    extension: float,
    spread_angle: float = 0.0,
    curved: bool = False,
) -> List[np.ndarray]:
    """Generate 3 joint positions (PIP, DIP, Tip) for a finger given extension level."""
    # extension in [0, 1] determines curling angle around x/z axes
    # extension 1.0 -> straight up (angle = 0)
    # extension 0.0 -> curled back down (angle = pi * 0.9)
    curl_angle = (1.0 - extension) * np.pi * 0.9

    points = []
    current_pos = base.copy()

    # Direction vectors in MediaPipe image coordinate frame (-Y is UP)
    dir_up = np.array([0.0, -1.0, 0.0])
    dir_in = np.array([0.0, 0.0, 1.0])  # curl toward palm / camera
    dir_spread = np.array([np.sin(spread_angle), 0.0, 0.0])

    for i, length in enumerate(lengths):
        seg_angle = curl_angle * (0.33 * (i + 1))
        # Vector interpolated between upward (-Y) and inward (+Z)
        vec = (
            np.cos(seg_angle) * dir_up
            + np.sin(seg_angle) * dir_in
            + (1.0 - seg_angle / np.pi) * dir_spread
        )
        vec = vec / (np.linalg.norm(vec) + 1e-6)
        current_pos = current_pos + vec * length
        points.append(current_pos.copy())

    return points


def generate_canonical_landmarks(letter: str) -> np.ndarray:
    """Generate the 21 canonical 3D landmarks for a given ASL alphabet letter in MediaPipe coordinates."""
    cfg = SIGN_CONFIGS.get(letter.upper(), SIGN_CONFIGS["A"])
    exts: List[float] = cfg["extensions"]  # type: ignore

    # 21 points array
    landmarks = np.zeros((21, 3), dtype=np.float32)

    # 0: Wrist
    landmarks[0] = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    # Finger MCP bases
    landmarks[1] = MCP_BASES["thumb"] * 0.5  # CMC
    landmarks[2] = MCP_BASES["thumb"]  # MCP
    landmarks[5] = MCP_BASES["index"]
    landmarks[9] = MCP_BASES["middle"]
    landmarks[13] = MCP_BASES["ring"]
    landmarks[17] = MCP_BASES["pinky"]

    # Generate Thumb joints (3: IP, 4: Tip)
    thumb_ext = exts[0]
    thumb_dir = np.array([-0.1, -0.1, 0.0]) if thumb_ext > 0.5 else np.array([0.02, -0.05, 0.02])
    thumb_pos = cfg.get("thumb_pos", "")
    if thumb_pos == "extended_perpendicular":
        thumb_dir = np.array([-0.18, 0.0, 0.0])
    elif thumb_pos == "extended_outward":
        thumb_dir = np.array([-0.16, -0.05, 0.0])
    elif thumb_pos == "upright_alongside":
        thumb_dir = np.array([-0.04, -0.13, 0.01])
    elif thumb_pos == "tucked_across_palm":
        thumb_dir = np.array([0.05, -0.02, 0.02])
    elif thumb_pos == "fist_thumb_front":
        thumb_dir = np.array([0.05, -0.08, 0.05])
    elif thumb_pos == "tucked_across_fingers":
        thumb_dir = np.array([0.06, -0.06, 0.04])
    elif thumb_pos == "curled_under_fingers":
        thumb_dir = np.array([0.03, -0.02, 0.01])
    elif thumb_pos == "under_three_fingers":
        thumb_dir = np.array([0.08, -0.09, 0.04])
    elif thumb_pos == "under_two_fingers":
        thumb_dir = np.array([0.04, -0.10, 0.04])
    elif thumb_pos == "under_one_finger":
        thumb_dir = np.array([0.00, -0.11, 0.04])
    elif thumb_pos == "tips_together_circle":
        thumb_dir = np.array([0.02, -0.11, 0.04])
    elif thumb_pos == "touching_index":
        thumb_dir = np.array([-0.01, -0.12, 0.03])
    elif thumb_pos == "touching_middle":
        thumb_dir = np.array([0.02, -0.11, 0.03])
    elif thumb_pos == "curved_opposing":
        thumb_dir = np.array([-0.08, -0.08, 0.04])

    landmarks[3] = landmarks[2] + thumb_dir * 0.5
    landmarks[4] = landmarks[2] + thumb_dir

    # Finger Spreads
    index_spread = 0.0
    mid_spread = 0.0
    ring_spread = 0.0
    pinky_spread = 0.18 if exts[4] > 0.5 else 0.0

    orient = cfg.get("orientation", "")
    if orient in ("v_spread",):
        index_spread = -0.20
        mid_spread = 0.20
    elif orient == "together_upright":
        index_spread = -0.02
        mid_spread = 0.02
    elif orient == "w_spread":
        index_spread = -0.22
        mid_spread = 0.0
        ring_spread = 0.22
    elif orient == "crossed_index_middle":
        index_spread = 0.08
        mid_spread = -0.08
    elif orient == "k_spread":
        index_spread = -0.08
        mid_spread = 0.16

    # Generate Index (6: PIP, 7: DIP, 8: Tip)
    idx_pts = _build_finger(landmarks[5], SEGMENT_LENGTHS["index"], exts[1], spread_angle=index_spread)
    landmarks[6], landmarks[7], landmarks[8] = idx_pts

    # Generate Middle (10: PIP, 11: DIP, 12: Tip)
    mid_pts = _build_finger(landmarks[9], SEGMENT_LENGTHS["middle"], exts[2], spread_angle=mid_spread)
    landmarks[10], landmarks[11], landmarks[12] = mid_pts

    # Generate Ring (14: PIP, 15: DIP, 16: Tip)
    ring_pts = _build_finger(landmarks[13], SEGMENT_LENGTHS["ring"], exts[3], spread_angle=ring_spread)
    landmarks[14], landmarks[15], landmarks[16] = ring_pts

    # Generate Pinky (18: PIP, 19: DIP, 20: Tip)
    pinky_pts = _build_finger(landmarks[17], SEGMENT_LENGTHS["pinky"], exts[4], spread_angle=pinky_spread)
    landmarks[18], landmarks[19], landmarks[20] = pinky_pts

    # Global rotation adjustments based on orientation flag
    if orient == "pointing_down":
        # Invert Y so fingers point downward (+Y)
        landmarks[:, 1] = -landmarks[:, 1]
    elif orient == "horizontal_side":
        # Rotate 90 degrees around Z: -Y becomes +X
        x = landmarks[:, 0].copy()
        y = landmarks[:, 1].copy()
        landmarks[:, 0] = -y
        landmarks[:, 1] = x

    return landmarks


def apply_augmentation(
    landmarks_21x3: np.ndarray,
    rotation_range_deg: float = 14.0,
    scale_range: Tuple[float, float] = (0.85, 1.15),
    noise_std: float = 0.012,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply realistic 3D geometric augmentation to hand landmarks."""
    if rng is None:
        rng = np.random.default_rng()

    pts = landmarks_21x3.copy()

    # 1. 3D Random Euler rotation
    angles = np.radians(rng.uniform(-rotation_range_deg, rotation_range_deg, size=3))
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)

    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    R = Rz @ Ry @ Rx

    pts = (R @ pts.T).T

    # 2. Random horizontal flip (50% chance) for left/right hand and mirror invariance
    if rng.random() < 0.5:
        pts[:, 0] = -pts[:, 0]

    # 3. Scale jitter
    scale = rng.uniform(scale_range[0], scale_range[1])
    pts = pts * scale

    # 4. Gaussian landmark noise
    noise = rng.normal(0.0, noise_std, size=pts.shape).astype(np.float32)
    pts = pts + noise

    # 5. Normalize relative to wrist (point 0)
    wrist = pts[0].copy()
    pts = pts - wrist
    max_d = np.max(np.abs(pts))
    if max_d > 1e-6:
        pts = pts / max_d

    return pts.flatten()


def generate_asl_dataset(
    samples_per_class: int = 350,
    seed: int = 42,
    output_path: Optional[Union[str, Path]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Generate synthetic ASL alphabet landmark dataset.

    Args:
        samples_per_class: Number of augmented samples to generate per letter (A-Z).
        seed: Random seed for reproducibility.
        output_path: Optional path to save .npz file (e.g. data/processed/asl_dataset.npz).

    Returns:
        Tuple of (X features array of shape (N, 63), y labels array of shape (N,), classes list).
    """
    rng = np.random.default_rng(seed)
    X_list = []
    y_list = []

    print(f"Generating ASL dataset: {samples_per_class} samples for each of the 26 letters...")

    for label_idx, letter in enumerate(ALPHABET):
        canonical = generate_canonical_landmarks(letter)
        for _ in range(samples_per_class):
            feat = apply_augmentation(canonical, rng=rng)
            X_list.append(feat)
            y_list.append(label_idx)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)

    # Shuffle dataset
    indices = np.arange(len(X))
    rng.shuffle(indices)
    X = X[indices]
    y = y[indices]

    if output_path is not None:
        save_dataset(X, y, ALPHABET, output_path)

    print(f"Generated dataset shape: X={X.shape}, y={y.shape} ({len(ALPHABET)} classes)")
    return X, y, ALPHABET


def save_dataset(
    X: np.ndarray,
    y: np.ndarray,
    classes: List[str],
    output_path: Union[str, Path],
) -> Path:
    """Save dataset as .npz archive along with metadata JSON."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(out_file, X=X, y=y, classes=classes)

    # Save classes metadata
    meta_path = out_file.parent / "classes.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_classes": len(classes),
                "classes": classes,
                "feature_dim": X.shape[1] if len(X.shape) > 1 else 63,
                "total_samples": int(X.shape[0]),
            },
            f,
            indent=2,
        )

    print(f"Dataset saved to: {out_file}")
    print(f"Classes metadata saved to: {meta_path}")
    return out_file


def load_dataset(dataset_path: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load dataset from .npz file."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path}")

    data = np.load(path)
    X = data["X"]
    y = data["y"]
    classes = [str(c) for c in data["classes"]]
    return X, y, classes


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parent.parent / "data" / "processed" / "asl_dataset.npz"
    generate_asl_dataset(samples_per_class=350, output_path=default_out)
