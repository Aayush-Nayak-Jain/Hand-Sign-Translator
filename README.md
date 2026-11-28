# Sign Language Translator using Computer Vision

A real-time **Sign Language Translator** built with **Python, OpenCV, MediaPipe, and TensorFlow/PyTorch** that converts American Sign Language (ASL) hand signs into text and translates typed text back into sign language alphabet images.

---

## Project Status: All 5 Weeks Fully Implemented (MVP Complete)

### Phase 1: Foundation & Hand Detection (Week 1)
- [x] **Project Setup**: Structured repository layout with `src/`, `data/`, `models/`, and `tests/`.
- [x] **Dependencies Configured**: OpenCV, MediaPipe (Tasks API), TensorFlow, NumPy, Pandas, Streamlit, PyTest.
- [x] **MediaPipe Hand Landmark Detection**: Detection of 21 key landmarks per hand with 3D coordinates.
- [x] **Landmark Visualization**: High-contrast rendering of hand skeletons, joints, bounding boxes, and handedness.
- [x] **Feature Normalization**: Invariant 63-dimensional coordinate feature extraction.

### Phase 2: Dataset & Model Training (Week 2)
- [x] **ASL Dataset Pipeline (`src/dataset.py`)**: Anatomically-grounded 21-landmark poses for all 26 ASL alphabet signs (A–Z) with 3D rotation, scaling, joint angle, and noise augmentation.
- [x] **TensorFlow Classifier (`src/train_model.py`)**: Deep neural network architecture (Input 63 -> Dense 128 -> BN -> Dropout -> Dense 64 -> BN -> Dropout -> Dense 32 -> Dense 26 Softmax).
- [x] **Trained Model Artifacts (`models/`)**: Saved trained models (`asl_classifier.keras`, `asl_classifier.h5`) and class metadata mapping (`classes.json`).

### Phase 3: Real-Time Recognition (Week 3)
- [x] **Inference Engine (`src/predict.py`)**: `SignPredictor` integrates `HandTracker` with the trained classifier for real-time inference.
- [x] **Confidence Filtering**: Adjustable threshold (`confidence_threshold=0.60`) prevents false positives on resting or transitioning hands.
- [x] **Temporal Smoothing (`PredictionSmoother`)**: Moving average probability filter over sliding window to eliminate prediction flicker.
- [x] **Sentence / Text Accumulation (`TextAccumulator`)**: Debounced character typing with hold stability detection, space, backspace, and clear actions.

### Phase 4: Text to Sign (Week 4)
- [x] **Sign Image Library (`src/text_to_sign.py`)**: Automated generation and caching of offline high-contrast visual sign cards for all 26 ASL alphabet letters (A–Z) and space in `data/signs/`.
- [x] **Text Parsing & Tokenization**: Sanitizes input strings, handles whitespace, and maps characters to sign assets.
- [x] **Sequential Display & Filmstrips**: Generates structured sign sequences and composite tiled filmstrip images.

### Phase 5: Integration & User Interface (Week 5)
- [x] **Streamlit Desktop Application (`src/app.py`)**: Modern, intuitive user interface unifying both translation modes.
- [x] **Sign → Text Mode**: Live webcam feed with real-time landmark skeletons, confidence badges, typing accumulator, and transcript download.
- [x] **Text → Sign Mode**: Text input panel with responsive card grid, composite filmstrip rendering, and image download.
- [x] **Architecture & Metrics View**: Live display of model accuracy, loss, joint configurations, and pipeline diagram.
- [x] **Full Test Suite**: 23 automated PyTest unit, integration, and end-to-end tests passing.

---

## Project Structure

```text
sign-language-translator/
├── data/
│   ├── raw/                 # Raw dataset images/captures (Phase 2)
│   └── processed/           # Extracted landmark features CSVs/NPZs (Phase 2)
├── models/
│   └── hand_landmarker.task # MediaPipe Hand Landmarker model
├── src/
│   ├── __init__.py
│   ├── hand_tracking.py     # Core hand detection & landmark processing
│   ├── train_model.py       # (Phase 2) ML model training
│   ├── predict.py           # (Phase 3) Real-time gesture classifier
│   ├── text_to_sign.py      # (Phase 4) Reverse text-to-sign visualizer
│   └── app.py               # (Phase 5) Streamlit desktop UI
├── tests/
│   └── test_hand_tracking.py# Unit & integration tests
├── requirements.txt
├── Sign_Language_Translator_5_Week_Development_Plan.md
└── README.md
```

---

## Getting Started

### 1. Installation

Ensure you have Python 3.10+ installed:

```bash
pip install -r requirements.txt
```

### 2. One-Click Launch (Standalone Runner)

You can launch the entire application with automatic dependency validation, database migrations, model preparation, and automatic browser launch:

- **Windows Double-Click**: Double-click `run_app.bat` (or `run.bat`)
- **From Command Line**:
  ```bash
  python run_app.py
  ```
  Or with custom port / host options:
  ```bash
  python run_app.py --port 8080 --no-browser
  ```
The runner will automatically open **[http://localhost:8000](http://localhost:8000)** in your default browser.

### 3. Alternative: Launch via Django Directly

```bash
python manage.py runserver 8000
```
Open **[http://localhost:8000](http://localhost:8000)** in your browser.

- **Slide 1**: Home with overview banner, project background & purpose, 4 step-by-step user guide cards, and ASL A–Z glossary.
- **Slide 2**: Translate into Sign with instant card generation, presets, and composite filmstrip download.
- **Slide 3**: Translate into Text with live webcam gesture tracking, confidence HUD, and hold-to-type sentence builder.
- **User Authentication & History**: Built-in User Registration (`/register/`), Login (`/login/`), and Logout (`/logout/`) with profile management and a personal **Translation History** timeline (`/history/`) that automatically tracks translations, character stats, and enables re-generating signs or exporting transcripts.

---

### 3. Alternative: Streamlit Desktop Application

```bash
streamlit run src/app.py
```

### 4. Run Standalone Real-Time Sign-to-Text CLI

```bash
python -m src.predict
```

Controls:
- `[SPACE]` : Insert space into accumulated text
- `[BACKSPACE]` : Delete last character
- `[C]` : Clear accumulated text
- `[Q]` / `[ESC]` : Exit

### 5. Run Automated Tests

To run the complete automated test suite (28 tests across all modules):

```bash
pytest tests/ -v
```
