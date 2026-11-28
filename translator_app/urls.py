"""URL routing for translator_app."""

from django.urls import path
from translator_app import views

app_name = "translator_app"

urlpatterns = [
    # 3 Slides
    path("", views.hero_view, name="hero"),
    path("translate-into-sign/", views.translate_into_sign_view, name="translate_into_sign"),
    path("translate-into-text/", views.translate_into_text_view, name="translate_into_text"),

    # User Authentication
    path("register/", views.register_view, name="register"),
    path("login/", views.login_view, name="login"),
    path("logout/", views.logout_view, name="logout"),

    # Translation History
    path("history/", views.history_view, name="history"),
    path("history/delete/<int:item_id>/", views.api_delete_history, name="api_delete_history"),
    path("history/clear/", views.api_clear_all_history, name="api_clear_all_history"),
    path("api/save-history/", views.api_save_history, name="api_save_history"),

    # Sign image assets
    path("signs/<str:filename>", views.serve_sign_image, name="serve_sign_image"),

    # REST APIs
    path("api/text-to-sign/", views.api_text_to_sign, name="api_text_to_sign"),
    path("api/predict-frame/", views.api_predict_frame, name="api_predict_frame"),
    path("api/predict-image/", views.api_predict_image, name="api_predict_image"),
]
