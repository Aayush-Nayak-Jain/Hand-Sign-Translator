from django.db import models
from django.contrib.auth.models import User


class TranslationHistory(models.Model):
    """Stores translation history records for authenticated users."""

    MODE_CHOICES = [
        ("text_to_sign", "Text → Sign Language"),
        ("sign_to_text", "Sign Language → Text"),
    ]

    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name="translation_history",
    )
    mode = models.CharField(
        max_length=20,
        choices=MODE_CHOICES,
        default="text_to_sign",
    )
    content = models.TextField(help_text="Translated text content")
    character_count = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "Translation History"
        verbose_name_plural = "Translation Histories"

    def __str__(self):
        snippet = (self.content[:30] + "...") if len(self.content) > 30 else self.content
        return f"{self.user.username} ({self.get_mode_display()}): {snippet}"
