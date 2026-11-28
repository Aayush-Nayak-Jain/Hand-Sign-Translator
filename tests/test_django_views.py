"""Tests for the Django frontend views and REST API endpoints."""

import json
import os
import pytest
from django.test import Client

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "web_project.settings")

import django
django.setup()


@pytest.fixture
def client():
    """Django test client fixture."""
    return Client()


def test_hero_page_view(client):
    """Verify Slide 1: Home renders with banner, steps, and tagline footer."""
    response = client.get("/")
    assert response.status_code == 200
    content = response.content.decode("utf-8")

    # Verify Hero elements
    assert "Real-Time Sign Language Translation" in content
    assert "How to Use the Application" in content
    assert "Select Mode" in content
    assert "Position Hand" in content
    assert "Perform Sign" in content
    assert "Manage Sentence" in content

    # Verify Tagline Footer
    assert "Bridging communication barriers through offline computer vision" in content


def test_translate_into_sign_page(client):
    """Verify Slide 2: Translate into Sign renders."""
    response = client.get("/translate-into-sign/")
    assert response.status_code == 200
    content = response.content.decode("utf-8")
    assert "Translate English into Sign Language" in content
    assert "Generate Signs" in content


def test_translate_into_text_page(client):
    """Verify Slide 3: Translate into Text renders."""
    response = client.get("/translate-into-text/")
    assert response.status_code == 200
    content = response.content.decode("utf-8")
    assert "Translate Sign Language into Text" in content
    assert "Start Live Camera" in content
    assert "Translated Sentence" in content


def test_api_text_to_sign(client):
    """Verify Text-to-Sign API converts string into sign cards and composite strip."""
    response = client.post(
        "/api/text-to-sign/",
        data=json.dumps({"text": "ASL"}),
        content_type="application/json",
    )
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert len(data["cards"]) == 3
    assert data["cards"][0]["character"] == "A"
    assert data["cards"][1]["character"] == "S"
    assert data["cards"][2]["character"] == "L"
    assert "data:image/png;base64," in data["strip_image"]


def test_api_predict_actions(client):
    """Verify text accumulator control actions over API."""
    # Space action
    res_space = client.post(
        "/api/predict-frame/",
        data=json.dumps({"action": "space"}),
        content_type="application/json",
    )
    assert res_space.status_code == 200

    # Clear action
    res_clear = client.post(
        "/api/predict-frame/",
        data=json.dumps({"action": "clear"}),
        content_type="application/json",
    )
    assert res_clear.status_code == 200
    assert res_clear.json()["accumulated_text"] == ""
