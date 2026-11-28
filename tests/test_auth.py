"""Tests for User Registration, Login, and Logout functionality."""

import os
import pytest

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "web_project.settings")
import django
django.setup()

from django.contrib.auth.models import User
from django.test import Client


@pytest.fixture
def client():
    """Django test client."""
    return Client()


@pytest.mark.django_db
def test_register_page_render(client):
    """Verify registration page loads correctly."""
    response = client.get("/register/")
    assert response.status_code == 200
    content = response.content.decode("utf-8")
    assert "Create Account" in content
    assert "Username" in content
    assert "Password" in content


@pytest.mark.django_db
def test_login_page_render(client):
    """Verify login page loads correctly."""
    response = client.get("/login/")
    assert response.status_code == 200
    content = response.content.decode("utf-8")
    assert "Welcome Back" in content
    assert "Sign In" in content


@pytest.mark.django_db
def test_successful_user_registration(client):
    """Verify user registration creates account and logs in."""
    username = "testsigner"
    password = "SafePassword123"
    User.objects.filter(username=username).delete()

    response = client.post(
        "/register/",
        {
            "username": username,
            "email": "test@example.com",
            "password": password,
            "confirm_password": password,
        },
        follow=True,
    )
    assert response.status_code == 200
    assert User.objects.filter(username=username).exists()

    # User should now be authenticated in the response
    assert response.wsgi_request.user.is_authenticated
    assert response.wsgi_request.user.username == username
    assert username in response.content.decode("utf-8")


@pytest.mark.django_db
def test_registration_password_mismatch(client):
    """Verify registration fails when passwords don't match."""
    response = client.post(
        "/register/",
        {
            "username": "mismatchuser",
            "password": "Password1",
            "confirm_password": "Password2",
        },
    )
    assert response.status_code == 200
    assert not User.objects.filter(username="mismatchuser").exists()
    assert "Passwords do not match." in response.content.decode("utf-8")


@pytest.mark.django_db
def test_user_login_and_logout(client):
    """Verify valid login and subsequent logout."""
    username = "activeuser"
    password = "GoodPassword456"
    User.objects.filter(username=username).delete()
    User.objects.create_user(username=username, password=password)

    # Login
    login_res = client.post(
        "/login/",
        {"username": username, "password": password},
        follow=True,
    )
    assert login_res.status_code == 200
    assert login_res.wsgi_request.user.is_authenticated
    assert username in login_res.content.decode("utf-8")

    # Logout
    logout_res = client.get("/logout/", follow=True)
    assert logout_res.status_code == 200
    assert not logout_res.wsgi_request.user.is_authenticated
