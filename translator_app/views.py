"""Django Views for Sign Language Translator.

Handles pages for the 3 slides:
  1. Home (Overview, banner, how-to steps, quick launches, and reference)
  2. Translate into Sign (Text to sign language cards and composite filmstrips)
  3. Translate into Text (Real-time live webcam gesture recognition and transcript typing)

Along with lightweight REST APIs for webcam frames, text translation, and photo upload.
"""

from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path
from typing import Optional

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.http import Http404, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.csrf import csrf_exempt

from src.dataset import ALPHABET
from src.predict import SignPredictor
from src.text_to_sign import TextToSignTranslator
from translator_app.forms import LoginForm, RegisterForm
from translator_app.models import TranslationHistory

# Global cached singletons for fast inference
_PREDICTOR: Optional[SignPredictor] = None
_TRANSLATOR: Optional[TextToSignTranslator] = None


def get_predictor() -> SignPredictor:
    """Get or initialize singleton SignPredictor."""
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = SignPredictor(confidence_threshold=0.60, smoothing_window=10)
    return _PREDICTOR


def get_translator() -> TextToSignTranslator:
    """Get or initialize singleton TextToSignTranslator."""
    global _TRANSLATOR
    if _TRANSLATOR is None:
        _TRANSLATOR = TextToSignTranslator()
    return _TRANSLATOR


def hero_view(request):
    """Slide 1: Home."""
    translator = get_translator()
    glossary = []
    for letter in ALPHABET:
        glossary.append({
            "letter": letter,
            "url": f"/signs/{letter}.png",
        })
    return render(request, "translator/hero.html", {
        "active_tab": "hero",
        "alphabet_glossary": glossary,
    })


def translate_into_sign_view(request):
    """Slide 2: Translate into Sign."""
    initial_text = request.GET.get("text", "HELLO")
    return render(request, "translator/translate_sign.html", {
        "active_tab": "sign",
        "initial_text": initial_text,
    })


def translate_into_text_view(request):
    """Slide 3: Translate into Text."""
    return render(request, "translator/translate_text.html", {
        "active_tab": "text",
    })


def register_view(request):
    """User registration view."""
    if request.user.is_authenticated:
        return redirect("translator_app:hero")

    if request.method == "POST":
        form = RegisterForm(request.POST)
        if form.is_valid():
            username = form.cleaned_data["username"]
            email = form.cleaned_data.get("email", "")
            password = form.cleaned_data["password"]
            user = User.objects.create_user(username=username, email=email, password=password)
            login(request, user)
            messages.success(request, f"Welcome to SignBridge, {username}! Your account has been created.")
            return redirect("translator_app:hero")
    else:
        form = RegisterForm()

    return render(request, "translator/register.html", {"form": form, "active_tab": "register"})


def login_view(request):
    """User login view."""
    if request.user.is_authenticated:
        return redirect("translator_app:hero")

    error_msg = None
    if request.method == "POST":
        form = LoginForm(request.POST)
        if form.is_valid():
            username = form.cleaned_data["username"]
            password = form.cleaned_data["password"]
            user = authenticate(request, username=username, password=password)
            if user is not None:
                login(request, user)
                next_url = request.GET.get("next")
                if next_url:
                    return redirect(next_url)
                messages.success(request, f"Welcome back, {username}!")
                return redirect("translator_app:hero")
            else:
                error_msg = "Invalid username or password. Please try again."
    else:
        form = LoginForm()

    return render(request, "translator/login.html", {"form": form, "error_msg": error_msg, "active_tab": "login"})


def logout_view(request):
    """User logout view."""
    logout(request)
    messages.info(request, "You have been logged out.")
    return redirect("translator_app:hero")


@login_required(login_url="translator_app:login")
def history_view(request):
    """Display translation history for the authenticated user."""
    records = TranslationHistory.objects.filter(user=request.user)
    sign_count = records.filter(mode="text_to_sign").count()
    text_count = records.filter(mode="sign_to_text").count()

    return render(
        request,
        "translator/history.html",
        {
            "records": records,
            "total_count": records.count(),
            "sign_count": sign_count,
            "text_count": text_count,
            "active_tab": "history",
        },
    )


@csrf_exempt
def api_save_history(request):
    """API: Save a translation to user history."""
    if not request.user.is_authenticated:
        return JsonResponse({"success": False, "error": "Authentication required"}, status=401)

    if request.method != "POST":
        return JsonResponse({"success": False, "error": "POST required"}, status=405)

    try:
        body = json.loads(request.body.decode("utf-8"))
        content = body.get("content", "").strip()
        mode = body.get("mode", "sign_to_text")

        if not content:
            return JsonResponse({"success": False, "error": "Content cannot be empty"}, status=400)

        record = TranslationHistory.objects.create(
            user=request.user,
            mode=mode,
            content=content,
            character_count=len(content),
        )
        return JsonResponse({"success": True, "id": record.id})
    except Exception as e:
        return JsonResponse({"success": False, "error": str(e)}, status=400)


@login_required(login_url="translator_app:login")
def api_delete_history(request, item_id: int):
    """Delete a specific history entry."""
    record = get_object_or_404(TranslationHistory, id=item_id, user=request.user)
    record.delete()
    messages.success(request, "History item deleted.")
    return redirect("translator_app:history")


@login_required(login_url="translator_app:login")
def api_clear_all_history(request):
    """Clear all translation history entries for the current user."""
    TranslationHistory.objects.filter(user=request.user).delete()
    messages.success(request, "All translation history has been cleared.")
    return redirect("translator_app:history")


def serve_sign_image(request, filename: str):
    """Serve sign image card from data/signs directory."""
    translator = get_translator()
    img_path = translator.signs_dir / filename
    if not img_path.exists():
        raise Http404("Sign image not found")

    with open(img_path, "rb") as f:
        return HttpResponse(f.read(), content_type="image/png")


@csrf_exempt
def api_text_to_sign(request):
    """API: Convert text to sign cards and composite strip."""
    text = ""
    if request.method == "POST":
        try:
            body = json.loads(request.body.decode("utf-8"))
            text = body.get("text", "")
        except Exception:
            text = request.POST.get("text", "")
    else:
        text = request.GET.get("text", "")

    translator = get_translator()
    cards = translator.translate_to_sign_cards(text)

    cards_data = []
    for card in cards:
        cards_data.append({
            "character": card.character,
            "url": f"/signs/{card.image_path.name}",
            "description": card.description,
        })

    # Generate composite strip as base64 data URL
    strip_img = translator.create_sign_strip(text, max_cards_per_row=6)
    is_ok, buffer = cv2.imencode(".png", strip_img)
    strip_b64 = ""
    if is_ok:
        strip_b64 = f"data:image/png;base64,{base64.b64encode(buffer).decode('utf-8')}"

    # Auto-save translation history for authenticated users
    if request.user.is_authenticated and text.strip() and cards_data:
        try:
            TranslationHistory.objects.create(
                user=request.user,
                mode="text_to_sign",
                content=text.strip(),
                character_count=len(cards_data),
            )
        except Exception as e:
            print(f"Warning saving history: {e}")

    return JsonResponse({
        "success": True,
        "input_text": text,
        "cards": cards_data,
        "strip_image": strip_b64,
        "total_signs": len(cards_data),
    })


@csrf_exempt
def api_predict_frame(request):
    """API: Process webcam video frame and return recognition result."""
    if request.method != "POST":
        return JsonResponse({"success": False, "error": "POST required"}, status=405)

    predictor = get_predictor()

    try:
        data = json.loads(request.body.decode("utf-8"))
    except Exception as e:
        return JsonResponse({"success": False, "error": f"Invalid JSON: {e}"}, status=400)

    # Handle control actions
    action = data.get("action")
    if action == "space":
        predictor.accumulator.add_space()
        return JsonResponse({"success": True, "accumulated_text": predictor.accumulator.accumulated_text})
    elif action == "backspace":
        predictor.accumulator.backspace()
        return JsonResponse({"success": True, "accumulated_text": predictor.accumulator.accumulated_text})
    elif action == "clear":
        predictor.accumulator.clear()
        return JsonResponse({"success": True, "accumulated_text": predictor.accumulator.accumulated_text})

    image_b64 = data.get("image")
    if not image_b64:
        return JsonResponse({"success": False, "error": "No image data"}, status=400)

    # Strip data URL prefix if present
    if "base64," in image_b64:
        image_b64 = image_b64.split("base64,")[1]

    try:
        img_bytes = base64.b64decode(image_b64)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return JsonResponse({"success": False, "error": "Decode failed"}, status=400)
    except Exception as e:
        return JsonResponse({"success": False, "error": f"Decoding error: {e}"}, status=400)

    # Run inference
    annotated, predictions = predictor.process_frame(frame, draw=False)

    top_pred = predictions[0] if predictions else None

    # Encode annotated frame if requested
    include_annotated = data.get("include_annotated", False)
    annotated_b64 = ""
    if include_annotated and predictions:
        annotated_frame = predictor.draw_predictions(frame, None, predictions)
        is_ok, buffer = cv2.imencode(".jpg", annotated_frame)
        if is_ok:
            annotated_b64 = f"data:image/jpeg;base64,{base64.b64encode(buffer).decode('utf-8')}"

    response = {
        "success": True,
        "hands_detected": len(predictions),
        "accumulated_text": predictor.accumulator.accumulated_text,
        "annotated_image": annotated_b64,
        "frame_width": int(frame.shape[1]),
        "frame_height": int(frame.shape[0]),
    }

    if top_pred:
        landmarks_list = [
            [float(pt[0]), float(pt[1]), float(pt[2])]
            for pt in top_pred.hand.landmarks_norm
        ]
        response.update({
            "letter": top_pred.smoothed_letter,
            "raw_letter": top_pred.raw_letter,
            "confidence": float(top_pred.smoothed_confidence),
            "is_confident": bool(top_pred.is_confident),
            "handedness": top_pred.hand.handedness,
            "bounding_box": list(top_pred.hand.bounding_box),
            "landmarks": landmarks_list,
        })
    else:
        response.update({
            "letter": None,
            "confidence": 0.0,
            "is_confident": False,
            "handedness": None,
            "landmarks": [],
        })

    return JsonResponse(response)


@csrf_exempt
def api_predict_image(request):
    """API: Predict sign from uploaded static photo."""
    if request.method != "POST" or "image_file" not in request.FILES:
        return JsonResponse({"success": False, "error": "Image file required"}, status=400)

    predictor = get_predictor()
    upload = request.FILES["image_file"]

    try:
        file_bytes = upload.read()
        np_arr = np.frombuffer(file_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return JsonResponse({"success": False, "error": "Invalid image file"}, status=400)
    except Exception as e:
        return JsonResponse({"success": False, "error": str(e)}, status=400)

    annotated, predictions = predictor.process_frame(frame, draw=True)

    is_ok, buffer = cv2.imencode(".jpg", annotated)
    annotated_b64 = f"data:image/jpeg;base64,{base64.b64encode(buffer).decode('utf-8')}" if is_ok else ""

    top_pred = predictions[0] if predictions else None

    return JsonResponse({
        "success": True,
        "hands_detected": len(predictions),
        "letter": top_pred.smoothed_letter if top_pred else None,
        "confidence": float(top_pred.smoothed_confidence) if top_pred else 0.0,
        "is_confident": bool(top_pred.is_confident) if top_pred else False,
        "annotated_image": annotated_b64,
    })
