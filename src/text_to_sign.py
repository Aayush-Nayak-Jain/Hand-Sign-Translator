"""Text-to-Sign Language Reverse Translation Module.

Converts typed English text into sequential sign language alphabet images.
Generates and caches offline visual sign cards for all 26 ASL alphabet letters
(A-Z) and spaces, and provides sequential image translation, filmstrips, and animations.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from src.dataset import ALPHABET, generate_canonical_landmarks
from src.hand_tracking import HAND_CONNECTIONS


@dataclass
class SignCard:
    """Represents a translated sign image card."""

    character: str
    image: np.ndarray
    image_path: Path
    description: str


class TextToSignTranslator:
    """Translates text strings into American Sign Language image sequences."""

    def __init__(
        self,
        signs_dir: Optional[Union[str, Path]] = None,
        card_size: Tuple[int, int] = (250, 250),
    ):
        """Initialize the translator and prepare offline sign library.

        Args:
            signs_dir: Directory where sign image assets are stored.
            card_size: Dimensions (width, height) of generated sign cards.
        """
        if signs_dir is None:
            self.signs_dir = PROJECT_ROOT / "data" / "signs"
        else:
            self.signs_dir = Path(signs_dir)

        self.card_size = card_size
        self.signs_dir.mkdir(parents=True, exist_ok=True)

        # Cache of loaded card images
        self._cards: Dict[str, SignCard] = {}
        self._ensure_sign_library()

    def _ensure_sign_library(self, force: bool = False) -> None:
        """Verify that all A-Z sign cards exist; generate any missing or refreshed cards."""
        for letter in ALPHABET:
            img_path = self.signs_dir / f"{letter}.png"
            if force or not img_path.exists():
                self._generate_sign_card(letter, img_path)
            self._load_card(letter, img_path)

        # Space card
        space_path = self.signs_dir / "SPACE.png"
        if force or not space_path.exists():
            self._generate_space_card(space_path)
        self._load_card(" ", space_path)

    def regenerate_all_cards(self) -> None:
        """Force regeneration of all 26 sign cards and space card."""
        self._ensure_sign_library(force=True)

    def _generate_sign_card(self, letter: str, output_path: Path) -> None:
        """Render a high-contrast visual sign card from canonical skeleton."""
        w, h = self.card_size
        img = np.zeros((h, w, 3), dtype=np.uint8)

        # Background gradient (dark modern theme)
        for y in range(h):
            val = int(24 + 18 * (y / h))
            img[y, :] = (val, val, val + 4)

        # Get canonical 3D skeleton points
        pts = generate_canonical_landmarks(letter)

        # Map 3D points to 2D canvas with padding
        # Points range roughly x: [-0.15, 0.20], y: [-0.05, 0.40]
        # Invert y because canvas (0, 0) is top-left
        xs = pts[:, 0]
        ys = pts[:, 1]

        # Normalize to center of the lower half of card
        x_min, x_max = np.min(xs), np.max(xs)
        y_min, y_max = np.min(ys), np.max(ys)

        span_x = max(1e-4, x_max - x_min)
        span_y = max(1e-4, y_max - y_min)
        max_span = max(span_x, span_y)

        draw_w = w * 0.65
        draw_h = h * 0.60
        scale = min(draw_w / max_span, draw_h / max_span)

        cx = w / 2.0
        cy = h * 0.62

        px_pts = []
        for x, y, _ in pts:
            px = int(cx + (x - (x_min + x_max) / 2.0) * scale)
            py = int(cy + (y - (y_min + y_max) / 2.0) * scale)
            px_pts.append((px, py))

        # Draw bone connections
        for s, e in HAND_CONNECTIONS:
            pt1 = px_pts[s]
            pt2 = px_pts[e]
            cv2.line(img, pt1, pt2, (0, 220, 130), 3, cv2.LINE_AA)

        # Draw joint nodes
        for idx, (px, py) in enumerate(px_pts):
            is_tip = idx in (4, 8, 12, 16, 20)
            color = (0, 140, 255) if is_tip else (255, 210, 0)
            radius = 6 if is_tip else 4
            cv2.circle(img, (px, py), radius, color, -1, cv2.LINE_AA)
            cv2.circle(img, (px, py), radius + 1, (255, 255, 255), 1, cv2.LINE_AA)

        # Header Badge with Letter
        cv2.rectangle(img, (15, 12), (w - 15, 52), (40, 40, 48), -1)
        cv2.rectangle(img, (15, 12), (w - 15, 52), (0, 210, 130), 1)

        label = f"Sign: {letter}"
        cv2.putText(
            img,
            label,
            (w // 2 - 45, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imwrite(str(output_path), img)

    def _generate_space_card(self, output_path: Path) -> None:
        """Render a card representing space / pause."""
        w, h = self.card_size
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:] = (30, 30, 35)

        cv2.rectangle(img, (20, 20), (w - 20, h - 20), (70, 70, 80), 2)
        cv2.putText(
            img,
            "[ SPACE ]",
            (w // 2 - 60, h // 2 + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (180, 180, 180),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(output_path), img)

    def _load_card(self, char: str, path: Path) -> None:
        """Load image card into cache."""
        img = cv2.imread(str(path))
        if img is not None:
            self._cards[char] = SignCard(
                character=char,
                image=img,
                image_path=path,
                description=f"ASL sign for '{char}'",
            )

    def parse_text(self, text: str) -> List[str]:
        """Sanitize and tokenize text string into supported sign characters.

        Filters out unsupported symbols and converts alphabets to uppercase.
        """
        parsed: List[str] = []
        for ch in text.upper():
            if ch in ALPHABET or ch == " ":
                parsed.append(ch)
        return parsed

    def translate_to_sign_cards(self, text: str) -> List[SignCard]:
        """Convert input text into ordered list of SignCards."""
        chars = self.parse_text(text)
        cards: List[SignCard] = []

        for ch in chars:
            if ch in self._cards:
                cards.append(self._cards[ch])
            elif ch == " " and " " in self._cards:
                cards.append(self._cards[" "])

        return cards

    def create_sign_strip(
        self,
        text: str,
        max_cards_per_row: int = 6,
    ) -> np.ndarray:
        """Generate a combined composite filmstrip image showing the signs.

        Args:
            text: Input string (e.g. "HELLO").
            max_cards_per_row: Max number of cards arranged horizontally before wrapping.

        Returns:
            OpenCV image showing all sign cards tiled cleanly.
        """
        cards = self.translate_to_sign_cards(text)
        if not cards:
            blank = np.zeros((self.card_size[1], self.card_size[0], 3), dtype=np.uint8)
            cv2.putText(
                blank,
                "No Text",
                (40, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (150, 150, 150),
                2,
            )
            return blank

        cw, ch = self.card_size
        num_cards = len(cards)
        rows = int(np.ceil(num_cards / max_cards_per_row))
        cols = min(num_cards, max_cards_per_row)

        margin = 10
        total_w = cols * cw + (cols + 1) * margin
        total_h = rows * ch + (rows + 1) * margin

        canvas = np.ones((total_h, total_w, 3), dtype=np.uint8) * 20

        for i, card in enumerate(cards):
            r = i // max_cards_per_row
            c = i % max_cards_per_row

            x = margin + c * (cw + margin)
            y = margin + r * (ch + margin)

            canvas[y : y + ch, x : x + cw] = card.image

        return canvas


def run_cli_demo(text: str = "ASL") -> None:
    """CLI demo translating sample text to signs and displaying the strip."""
    translator = TextToSignTranslator()
    strip = translator.create_sign_strip(text)
    print(f"Generated sign sequence for: '{text}' ({len(translator.translate_to_sign_cards(text))} cards)")

    cv2.imshow(f"Text to Sign: {text}", strip)
    print("Press any key in the window to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "HELLO"
    run_cli_demo(query)
