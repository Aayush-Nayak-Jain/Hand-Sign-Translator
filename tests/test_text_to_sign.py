"""Unit tests for the Text-to-Sign language translation module."""

from pathlib import Path
import numpy as np
import pytest
from src.text_to_sign import TextToSignTranslator, SignCard
from src.dataset import ALPHABET


@pytest.fixture(scope="session")
def translator(tmp_path_factory):
    """Shared TextToSignTranslator fixture with temporary directory."""
    temp_dir = tmp_path_factory.mktemp("test_signs")
    return TextToSignTranslator(signs_dir=temp_dir, card_size=(160, 160))


def test_sign_library_generation(translator):
    """Verify all 26 alphabet cards + space card are created and cached."""
    for letter in ALPHABET:
        assert letter in translator._cards
        card = translator._cards[letter]
        assert isinstance(card, SignCard)
        assert card.character == letter
        assert card.image.shape == (160, 160, 3)

    assert " " in translator._cards
    assert translator._cards[" "].image.shape == (160, 160, 3)


def test_text_parsing(translator):
    """Verify text sanitization and parsing."""
    # Lowercase conversion
    assert translator.parse_text("hello") == ["H", "E", "L", "L", "O"]

    # Space preservation
    assert translator.parse_text("a b") == ["A", " ", "B"]

    # Punctuation & number filtering
    assert translator.parse_text("Hi! #123") == ["H", "I", " "]


def test_translate_to_sign_cards(translator):
    """Verify conversion of string to ordered list of SignCards."""
    cards = translator.translate_to_sign_cards("CAT")
    assert len(cards) == 3
    assert [c.character for c in cards] == ["C", "A", "T"]

    # Empty string returns empty list
    empty_cards = translator.translate_to_sign_cards("!@#$")
    assert len(empty_cards) == 0


def test_create_sign_strip(translator):
    """Verify composite sign filmstrip image creation."""
    strip = translator.create_sign_strip("ASL", max_cards_per_row=3)
    assert isinstance(strip, np.ndarray)
    assert strip.ndim == 3
    assert strip.shape[2] == 3
    # Width should comfortably contain 3 cards + margins
    assert strip.shape[1] > 160 * 3
