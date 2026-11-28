"""Tests for Translation History functionality for authenticated users."""

import json
import os
import pytest

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "web_project.settings")
import django
django.setup()

from django.contrib.auth.models import User
from django.test import Client
from translator_app.models import TranslationHistory


@pytest.fixture
def client():
    """Django test client fixture."""
    return Client()


@pytest.fixture
def user():
    """Create test user fixture."""
    username = "historytester"
    User.objects.filter(username=username).delete()
    return User.objects.create_user(username=username, password="HistoryPassword123")


def test_history_page_requires_login(client):
    """Verify unauthenticated requests to /history/ redirect to login."""
    response = client.get("/history/")
    assert response.status_code == 302
    assert "/login/" in response.url


def test_authenticated_user_can_access_history(client, user):
    """Verify authenticated user can view the history page."""
    client.force_login(user)
    response = client.get("/history/")
    assert response.status_code == 200
    content = response.content.decode("utf-8")
    assert "Translation History" in content
    assert "Total Translations" in content


def test_api_text_to_sign_auto_saves_history_for_authenticated_user(client, user):
    """Verify text translation automatically writes to TranslationHistory for logged in users."""
    client.force_login(user)
    TranslationHistory.objects.filter(user=user).delete()

    response = client.post(
        "/api/text-to-sign/",
        data=json.dumps({"text": "HELLO"}),
        content_type="application/json",
    )
    assert response.status_code == 200

    # Verify history entry created
    records = TranslationHistory.objects.filter(user=user)
    assert records.count() == 1
    assert records.first().content == "HELLO"
    assert records.first().mode == "text_to_sign"


def test_api_save_history_endpoint(client, user):
    """Verify api_save_history endpoint records sign-to-text translations."""
    client.force_login(user)
    TranslationHistory.objects.filter(user=user).delete()

    response = client.post(
        "/api/save-history/",
        data=json.dumps({"content": "SIGN LANGUAGE", "mode": "sign_to_text"}),
        content_type="application/json",
    )
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True

    record = TranslationHistory.objects.get(id=data["id"])
    assert record.user == user
    assert record.content == "SIGN LANGUAGE"
    assert record.mode == "sign_to_text"


def test_delete_history_item(client, user):
    """Verify user can delete an item from their history."""
    client.force_login(user)
    record = TranslationHistory.objects.create(
        user=user,
        mode="text_to_sign",
        content="TO DELETE",
    )

    delete_res = client.get(f"/history/delete/{record.id}/", follow=True)
    assert delete_res.status_code == 200
    assert not TranslationHistory.objects.filter(id=record.id).exists()


def test_clear_all_history(client, user):
    """Verify clearing all history wipes all user records."""
    client.force_login(user)
    TranslationHistory.objects.create(user=user, mode="text_to_sign", content="1")
    TranslationHistory.objects.create(user=user, mode="sign_to_text", content="2")

    assert TranslationHistory.objects.filter(user=user).count() == 2

    clear_res = client.get("/history/clear/", follow=True)
    assert clear_res.status_code == 200
    assert TranslationHistory.objects.filter(user=user).count() == 0
