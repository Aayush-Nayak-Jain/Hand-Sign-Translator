"""
Tests for standalone application runner (run_app.py).
"""

import sys
import pytest
from unittest.mock import patch, MagicMock
import run_app


def test_python_version_check():
    # Should not raise exception
    run_app.check_python_version()


def test_check_dependencies():
    with patch("builtins.__import__") as mock_import:
        mock_import.return_value = MagicMock()
        assert run_app.check_dependencies() is True


def test_check_dependencies_missing():
    def _mock_import(name, *args, **kwargs):
        if name == "cv2":
            raise ImportError("No module named cv2")
        return MagicMock()

    with patch("builtins.__import__", side_effect=_mock_import):
        assert run_app.check_dependencies() is False


def test_check_and_prepare_assets():
    # Should execute check on existing assets without errors
    run_app.check_and_prepare_assets()


def test_is_port_in_use_check():
    # Verifies function completes without exception
    res = run_app.is_port_in_use("127.0.0.1", 59999)
    assert isinstance(res, bool)
