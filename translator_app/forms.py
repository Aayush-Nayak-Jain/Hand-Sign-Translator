"""Authentication forms for SignBridge application."""

from django import forms
from django.contrib.auth.models import User
from django.core.exceptions import ValidationError


class RegisterForm(forms.Form):
    """User registration form."""

    username = forms.CharField(
        max_length=150,
        required=True,
        widget=forms.TextInput(
            attrs={
                "class": "text-input",
                "placeholder": "Enter a unique username",
                "autocomplete": "username",
            }
        ),
    )
    email = forms.EmailField(
        required=False,
        widget=forms.EmailInput(
            attrs={
                "class": "text-input",
                "placeholder": "you@example.com (optional)",
                "autocomplete": "email",
            }
        ),
    )
    password = forms.CharField(
        required=True,
        min_length=6,
        widget=forms.PasswordInput(
            attrs={
                "class": "text-input",
                "placeholder": "Choose a strong password (min 6 chars)",
                "autocomplete": "new-password",
            }
        ),
    )
    confirm_password = forms.CharField(
        required=True,
        widget=forms.PasswordInput(
            attrs={
                "class": "text-input",
                "placeholder": "Confirm your password",
                "autocomplete": "new-password",
            }
        ),
    )

    def clean_username(self):
        username = self.cleaned_data["username"].strip()
        if User.objects.filter(username__iexact=username).exists():
            raise ValidationError("This username is already taken. Please choose another.")
        return username

    def clean(self):
        cleaned_data = super().clean()
        p1 = cleaned_data.get("password")
        p2 = cleaned_data.get("confirm_password")
        if p1 and p2 and p1 != p2:
            self.add_error("confirm_password", "Passwords do not match.")
        return cleaned_data


class LoginForm(forms.Form):
    """User login form."""

    username = forms.CharField(
        max_length=150,
        required=True,
        widget=forms.TextInput(
            attrs={
                "class": "text-input",
                "placeholder": "Username",
                "autocomplete": "username",
            }
        ),
    )
    password = forms.CharField(
        required=True,
        widget=forms.PasswordInput(
            attrs={
                "class": "text-input",
                "placeholder": "Password",
                "autocomplete": "current-password",
            }
        ),
    )
