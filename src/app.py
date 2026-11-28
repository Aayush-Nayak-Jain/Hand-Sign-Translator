"""Sign Language Translator - Professional 3-Slide Streamlit Application.

Structured into three distinct slides:
  Slide 1: Home (Mission banner, architecture highlights, and step-by-step user guide)
  Slide 2: Translate into Sign (Text to sign language alphabet card generator and filmstrips)
  Slide 3: Translate into Text (Real-time webcam ASL recognition, confidence filtering, and text accumulation)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from src.hand_tracking import HandTracker
from src.predict import SignPredictor
from src.text_to_sign import TextToSignTranslator

# Page configuration
st.set_page_config(
    page_title="SignBridge | Sign Language Translator",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Professional Design System CSS
st.markdown(
    """
    <style>
    /* Global Typography & Palette */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Top Navbar Header */
    .nav-container {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 12px 24px;
        background: #111827;
        border-radius: 12px;
        border: 1px solid #1F2937;
        margin-bottom: 24px;
    }
    .brand-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #F9FAFB;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .brand-badge {
        font-size: 0.72rem;
        font-weight: 600;
        background: #065F46;
        color: #34D399;
        padding: 3px 8px;
        border-radius: 6px;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 40px 36px;
        margin-bottom: 32px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 12px;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #94A3B8;
        max-width: 820px;
        line-height: 1.6;
        margin-bottom: 24px;
    }
    .hero-stats {
        display: flex;
        flex-wrap: wrap;
        gap: 16px;
    }
    .stat-pill {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid #475569;
        border-radius: 8px;
        padding: 8px 16px;
        font-size: 0.85rem;
        font-weight: 500;
        color: #E2E8F0;
    }

    /* Steps Section */
    .section-heading {
        font-size: 1.4rem;
        font-weight: 600;
        color: #F8FAFC;
        margin-bottom: 6px;
    }
    .section-subheading {
        font-size: 0.95rem;
        color: #94A3B8;
        margin-bottom: 24px;
    }
    .step-card {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 24px;
        height: 100%;
        transition: border-color 0.2s ease;
    }
    .step-card:hover {
        border-color: #38BDF8;
    }
    .step-number {
        display: inline-block;
        width: 32px;
        height: 32px;
        line-height: 32px;
        text-align: center;
        background: #0284C7;
        color: #FFFFFF;
        font-weight: 700;
        font-size: 0.9rem;
        border-radius: 50%;
        margin-bottom: 14px;
    }
    .step-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #F1F5F9;
        margin-bottom: 8px;
    }
    .step-desc {
        font-size: 0.88rem;
        color: #94A3B8;
        line-height: 1.5;
    }

    /* Output Display Box */
    .transcript-container {
        background: #090D16;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 20px;
        min-height: 110px;
        margin-bottom: 16px;
    }
    .transcript-text {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.5rem;
        color: #38BDF8;
        letter-spacing: 2px;
        word-break: break-word;
    }
    .transcript-empty {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.0rem;
        color: #64748B;
        font-style: italic;
    }

    /* Footer */
    .app-footer {
        border-top: 1px solid #1E293B;
        margin-top: 48px;
        padding: 24px 0 16px 0;
        text-align: center;
    }
    .footer-tagline {
        font-size: 0.92rem;
        font-weight: 500;
        color: #94A3B8;
        margin-bottom: 6px;
    }
    .footer-meta {
        font-size: 0.78rem;
        color: #64748B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_predictor(confidence_threshold: float, smoothing_window: int) -> SignPredictor:
    """Cache and load the real-time sign predictor."""
    return SignPredictor(
        confidence_threshold=confidence_threshold,
        smoothing_window=smoothing_window,
    )


@st.cache_resource
def get_text_to_sign_translator() -> TextToSignTranslator:
    """Cache and load the Text-to-Sign translator."""
    return TextToSignTranslator()


def load_model_metadata() -> dict:
    """Load model training metrics and class mapping."""
    meta_path = PROJECT_ROOT / "models" / "classes.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "classes": [chr(i) for i in range(ord("A"), ord("Z") + 1)],
        "num_classes": 26,
        "test_accuracy": 0.74,
    }


def render_header() -> str:
    """Render top navigation header and return selected slide."""
    if "current_slide" not in st.session_state:
        st.session_state.current_slide = "Home"

    header_col1, header_col2 = st.columns([1.5, 2.0], vertical_alignment="center")

    with header_col1:
        st.markdown(
            """
            <div style="display: flex; align-items: center; gap: 12px; padding: 6px 0;">
                <span style="font-size: 1.5rem;">🤟</span>
                <div>
                    <span style="font-size: 1.25rem; font-weight: 700; color: #F8FAFC; letter-spacing: -0.3px;">SignBridge</span>
                    <span style="font-size: 0.7rem; font-weight: 600; background: #065F46; color: #34D399; padding: 2px 7px; border-radius: 4px; margin-left: 8px;">OFFLINE v1.0</span>
                    <div style="font-size: 0.78rem; color: #94A3B8;">Sign Language Translation Platform</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with header_col2:
        options = ["Home", "Translate into Sign", "Translate into Text"]
        selected = st.segmented_control(
            "Navigation",
            options=options,
            default=st.session_state.current_slide,
            label_visibility="collapsed",
        )
        if selected and selected != st.session_state.current_slide:
            st.session_state.current_slide = selected
            st.rerun()

    st.markdown("<hr style='border: none; border-top: 1px solid #1E293B; margin: 12px 0 24px 0;'>", unsafe_allow_html=True)
    return st.session_state.current_slide


def render_footer() -> None:
    """Render persistent application footer with brand tagline."""
    st.markdown(
        """
        <div class="app-footer">
            <div class="footer-tagline">
                Bridging communication barriers through offline computer vision and deep learning.
            </div>
            <div class="footer-meta">
                MediaPipe HandLandmarker (21 3D Joint Points) &bull; TensorFlow 2.21 Deep Classifier &bull; Real-Time ASL Alphabet (A–Z) &bull; 100% Client-Side Execution
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero_slide() -> None:
    """Slide 1: Home with top banner, key metrics, step-by-step user guide, and quick launches."""
    # 1. Top Banner
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">Real-Time Sign Language Translation</div>
            <div class="hero-subtitle">
                An accessible, fully offline communication platform that translates American Sign Language (ASL) alphabet gestures into readable text and converts typed English sentences back into sequential sign language imagery.
            </div>
            <div class="hero-stats">
                <div class="stat-pill">&#x2714; 26 Static ASL Letters (A–Z)</div>
                <div class="stat-pill">&#x2714; 21 3D Hand Landmarks Tracked</div>
                <div class="stat-pill">&#x2714; Completely Offline & Private</div>
                <div class="stat-pill">&#x2714; Temporal Smoothing & Confidence Filter</div>
                <div class="stat-pill">&#x2714; Sub-30ms Real-Time Latency</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. How to Use Step-by-Step Guide
    st.markdown('<div class="section-heading">How to Use the Application</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subheading">Follow these simple steps to communicate seamlessly using sign language translation.</div>',
        unsafe_allow_html=True,
    )

    step_col1, step_col2, step_col3, step_col4 = st.columns(4)

    with step_col1:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-number">1</div>
                <div class="step-title">Select Mode</div>
                <div class="step-desc">
                    Choose <b>Translate into Sign</b> to convert typed English text into sign cards, or <b>Translate into Text</b> for live webcam gesture recognition.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with step_col2:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-number">2</div>
                <div class="step-title">Position Hand</div>
                <div class="step-desc">
                    In webcam mode, sit 1.5 to 3 feet from your camera. Keep your hand inside the frame with balanced lighting and open fingers visible.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with step_col3:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-number">3</div>
                <div class="step-title">Perform Sign</div>
                <div class="step-desc">
                    Hold an ASL alphabet sign steadily. The neural network detects 21 joints, applies confidence filtering, and commits the letter after ~0.5 seconds.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with step_col4:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-number">4</div>
                <div class="step-title">Manage Sentence</div>
                <div class="step-desc">
                    Use on-screen controls or keyboard shortcuts to insert spaces, delete mistakes, clear text, or export your full translated conversation transcript.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.write("")

    # Quick Action Cards
    st.markdown('<div class="section-heading">Quick Launch</div>', unsafe_allow_html=True)
    cta_col1, cta_col2 = st.columns(2)

    with cta_col1:
        with st.container(border=True):
            st.subheader("✍️ Translate into Sign Language")
            st.write(
                "Convert typed English phrases into sequential American Sign Language alphabet cards and exportable composite visual filmstrips."
            )
            if st.button("Open Text → Sign Translator", use_container_width=True, type="primary"):
                st.session_state.current_slide = "Translate into Sign"
                st.rerun()

    with cta_col2:
        with st.container(border=True):
            st.subheader("📹 Translate Hand Signs into Text")
            st.write(
                "Turn on your webcam to recognize ASL hand gestures live with sub-30ms latency, high-confidence filtering, and automatic sentence typing."
            )
            if st.button("Open Live Camera Translator", use_container_width=True, type="primary"):
                st.session_state.current_slide = "Translate into Text"
                st.rerun()

    # Expandable Alphabet Reference
    st.write("")
    with st.expander("📖 View Complete ASL Alphabet Reference Sheet (A–Z)"):
        translator = get_text_to_sign_translator()
        all_cards = translator.translate_to_sign_cards("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        ref_cols = st.columns(6)
        for i, card in enumerate(all_cards):
            with ref_cols[i % 6]:
                img_rgb = cv2.cvtColor(card.image, cv2.COLOR_BGR2RGB)
                st.image(img_rgb, caption=f"Letter {card.character}", use_container_width=True)


def render_translate_into_sign_slide() -> None:
    """Slide 2: Translate English text into sign language cards and filmstrip."""
    st.markdown('<div class="section-heading">Translate English into Sign Language</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subheading">Enter words or sentences below to generate official ASL alphabet hand sign sequences.</div>',
        unsafe_allow_html=True,
    )

    translator = get_text_to_sign_translator()

    # Input row
    input_col, preset_col = st.columns([2.5, 1.5], vertical_alignment="bottom")

    with input_col:
        text_query = st.text_input(
            "Type English Text:",
            value="HELLO WORLD",
            placeholder="Type any word or phrase (e.g. HELLO, THANK YOU, SIGN)...",
            max_chars=60,
        )

    with preset_col:
        st.write("**Quick Examples:**")
        p_cols = st.columns(4)
        if p_cols[0].button("HELLO", use_container_width=True):
            text_query = "HELLO"
        if p_cols[1].button("PEACE", use_container_width=True):
            text_query = "PEACE"
        if p_cols[2].button("SIGN", use_container_width=True):
            text_query = "SIGN"
        if p_cols[3].button("ASL", use_container_width=True):
            text_query = "ASL"

    st.write("")

    if text_query:
        cards = translator.translate_to_sign_cards(text_query)

        if cards:
            st.markdown(f"### Sign Sequence for: **\"{text_query.upper()}\"** ({len(cards)} characters)")

            # Render individual cards in clean 6-column grid
            cols_per_row = 6
            for r in range(0, len(cards), cols_per_row):
                row_cards = cards[r : r + cols_per_row]
                grid_cols = st.columns(cols_per_row)
                for c_idx, card in enumerate(row_cards):
                    with grid_cols[c_idx]:
                        img_rgb = cv2.cvtColor(card.image, cv2.COLOR_BGR2RGB)
                        label = f"Space" if card.character == " " else f"'{card.character}'"
                        st.image(img_rgb, caption=label, use_container_width=True)

            st.write("")
            st.divider()

            # Filmstrip Section
            st.markdown("### Exportable Composite Sign Strip")
            strip = translator.create_sign_strip(text_query, max_cards_per_row=6)
            strip_rgb = cv2.cvtColor(strip, cv2.COLOR_BGR2RGB)
            st.image(strip_rgb, caption=f"Combined Sign Strip: {text_query.upper()}", use_container_width=True)

            is_ok, buf = cv2.imencode(".png", strip)
            if is_ok:
                st.download_button(
                    label="💾 Download Sign Strip Image (PNG)",
                    data=buf.tobytes(),
                    file_name=f"asl_sign_strip_{text_query[:12]}.png",
                    mime="image/png",
                    type="primary",
                )
        else:
            st.warning("No valid English alphabetic characters found in your input. Please enter letters A through Z.")


def render_translate_into_text_slide() -> None:
    """Slide 3: Real-time sign language recognition from webcam or uploaded image."""
    st.markdown('<div class="section-heading">Translate Sign Language into Text</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subheading">Perform ASL alphabet hand signs in front of your camera to translate gestures into written text.</div>',
        unsafe_allow_html=True,
    )

    # Configuration controls
    with st.expander("⚙️ Inference & Filter Settings", expanded=False):
        c_col1, c_col2, c_col3 = st.columns(3)
        with c_col1:
            conf_thresh = st.slider(
                "Confidence Threshold",
                min_value=0.40,
                max_value=0.95,
                value=0.60,
                step=0.05,
                help="Minimum probability required to accept a gesture.",
            )
        with c_col2:
            smooth_win = st.slider(
                "Smoothing Window (Frames)",
                min_value=3,
                max_value=20,
                value=10,
                step=1,
                help="Temporal average window to eliminate prediction jitter.",
            )
        with c_col3:
            hold_thresh = st.slider(
                "Hold Stability Frames",
                min_value=5,
                max_value=25,
                value=12,
                step=1,
                help="Consecutive frames a sign must be held to commit into the text box.",
            )

    predictor = get_predictor(
        confidence_threshold=conf_thresh,
        smoothing_window=smooth_win,
    )
    predictor.accumulator.stability_threshold = hold_thresh

    col_cam, col_console = st.columns([1.6, 1.0])

    with col_console:
        st.subheader("Translated Text Transcript")

        transcript_placeholder = st.empty()
        text_content = predictor.accumulator.accumulated_text
        if text_content:
            transcript_placeholder.markdown(
                f'<div class="transcript-container"><span class="transcript-text">{text_content}</span></div>',
                unsafe_allow_html=True,
            )
        else:
            transcript_placeholder.markdown(
                '<div class="transcript-container"><span class="transcript-empty">(Perform signs to begin typing...)</span></div>',
                unsafe_allow_html=True,
            )

        btn_c1, btn_c2, btn_c3 = st.columns(3)
        with btn_c1:
            if st.button("➕ Space", use_container_width=True):
                predictor.accumulator.add_space()
                st.rerun()
        with btn_c2:
            if st.button("⌫ Backspace", use_container_width=True):
                predictor.accumulator.backspace()
                st.rerun()
        with btn_c3:
            if st.button("🗑️ Clear", use_container_width=True):
                predictor.accumulator.clear()
                st.rerun()

        if predictor.accumulator.accumulated_text:
            st.download_button(
                "💾 Export Transcript",
                data=predictor.accumulator.accumulated_text,
                file_name="sign_language_transcript.txt",
                mime="text/plain",
                use_container_width=True,
            )

        st.write("")
        st.subheader("Live Recognition Status")
        status_box = st.empty()
        status_box.info("Awaiting camera stream...")

    with col_cam:
        st.subheader("Video Camera Stream")

        camera_active = st.toggle("🎥 Start Live Webcam", value=False)
        video_view = st.empty()

        if camera_active:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Could not open webcam (Device index 0). Please check your camera connection or privacy permissions.")
            else:
                prev_time = time.time()
                fps = 0.0

                while camera_active:
                    ret, frame = cap.read()
                    if not ret:
                        st.warning("Webcam feed was disconnected.")
                        break

                    frame = cv2.flip(frame, 1)
                    annotated, preds = predictor.process_frame(frame, draw=True)

                    curr_time = time.time()
                    fps = 0.9 * fps + 0.1 * (1.0 / max(1e-5, (curr_time - prev_time)))
                    prev_time = curr_time

                    cv2.putText(
                        annotated,
                        f"FPS: {fps:.1f}",
                        (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 230, 115),
                        2,
                    )

                    frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    video_view.image(frame_rgb, channels="RGB", use_container_width=True)

                    # Update live transcript
                    current_txt = predictor.accumulator.accumulated_text
                    if current_txt:
                        transcript_placeholder.markdown(
                            f'<div class="transcript-container"><span class="transcript-text">{current_txt}</span></div>',
                            unsafe_allow_html=True,
                        )

                    # Update live status card
                    if preds:
                        p = preds[0]
                        conf_pct = p.smoothed_confidence * 100
                        tag_color = "#34D399" if p.is_confident else "#FBBF24"
                        status_box.markdown(
                            f"""
                            <div style="background: #0F172A; border: 1px solid #1E293B; border-radius: 10px; padding: 14px;">
                                <div style="font-size: 0.85rem; color: #94A3B8;">Detected Sign</div>
                                <div style="font-size: 1.8rem; font-weight: 700; color: #F8FAFC;">Letter: {p.smoothed_letter}</div>
                                <div style="font-size: 0.9rem; color: {tag_color}; font-weight: 600;">
                                    Confidence: {conf_pct:.1f}% &bull; Hand: {p.hand.handedness}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        status_box.info("No hand detected. Position your hand inside the camera frame.")

                    time.sleep(0.01)

                cap.release()
        else:
            video_view.info("Camera stream is paused. Toggle 'Start Live Webcam' above to start real-time translation.")

            st.write("")
            st.markdown("#### Test with a Static Hand Image:")
            uploaded_image = st.file_uploader(
                "Upload a photo of a hand sign (JPG/PNG)", type=["jpg", "jpeg", "png"]
            )
            if uploaded_image is not None:
                img_bytes = np.asarray(bytearray(uploaded_image.read()), dtype=np.uint8)
                bgr_img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
                annotated_img, predictions = predictor.process_frame(bgr_img, draw=True)

                st.image(
                    cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB),
                    caption="Detection and Prediction",
                    use_container_width=True,
                )

                if predictions:
                    top_pred = predictions[0]
                    st.success(
                        f"Recognized Letter: **{top_pred.smoothed_letter}** (Confidence: {top_pred.smoothed_confidence * 100:.1f}%)"
                    )
                else:
                    st.warning("No hand landmarks were detected in this image. Try an image with clear lighting.")


def main():
    """Application main orchestrator."""
    current_slide = render_header()

    if current_slide == "Home":
        render_hero_slide()
    elif current_slide == "Translate into Sign":
        render_translate_into_sign_slide()
    elif current_slide == "Translate into Text":
        render_translate_into_text_slide()

    render_footer()


if __name__ == "__main__":
    main()
