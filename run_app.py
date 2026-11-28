"""
Sign Language Translator - Standalone Application Runner
Starts the Django web application, ensures migrations and assets are ready,
and automatically opens the application in your default browser.
"""

import os
import sys
import time
import socket
import argparse
import threading
import webbrowser
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

BANNER = r"""
===========================================================================
        ASL SIGN LANGUAGE TRANSLATOR - OFFLINE SYSTEM
   Bridging communication barriers through offline computer vision & AI
===========================================================================
"""

REQUIRED_PACKAGES = [
    ("django", "django"),
    ("cv2", "opencv-python"),
    ("mediapipe", "mediapipe"),
    ("tensorflow", "tensorflow"),
    ("numpy", "numpy"),
]


def print_banner():
    print(BANNER)


def check_python_version():
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 10):
        print(f"[!] Warning: Python 3.10+ recommended. Current: {major}.{minor}")
    else:
        print(f"[✓] Python environment: Python {major}.{minor}.{sys.version_info[2]}")


def check_dependencies():
    print("[*] Checking required dependencies...")
    missing = []
    for module_name, pip_name in REQUIRED_PACKAGES:
        try:
            __import__(module_name)
            print(f"    [✓] {pip_name} is installed.")
        except ImportError:
            print(f"    [✗] {pip_name} is MISSING.")
            missing.append(pip_name)

    if missing:
        print("\n[!] Missing dependencies detected:")
        print(f"    Please run: pip install {' '.join(missing)}")
        print("    or: pip install -r requirements.txt\n")
        return False
    return True


def check_and_prepare_assets():
    print("[*] Checking assets and trained models...")

    # 1. MediaPipe task model
    task_model = os.path.join(PROJECT_ROOT, "models", "hand_landmarker.task")
    if os.path.exists(task_model):
        print(f"    [✓] MediaPipe Hand Landmarker: {os.path.relpath(task_model, PROJECT_ROOT)}")
    else:
        print(f"    [!] Warning: {os.path.relpath(task_model, PROJECT_ROOT)} not found!")

    # 2. ASL Classifier Model
    keras_model = os.path.join(PROJECT_ROOT, "models", "asl_classifier.keras")
    h5_model = os.path.join(PROJECT_ROOT, "models", "asl_classifier.h5")
    if os.path.exists(keras_model) or os.path.exists(h5_model):
        found = keras_model if os.path.exists(keras_model) else h5_model
        print(f"    [✓] ASL Classifier Model: {os.path.relpath(found, PROJECT_ROOT)}")
    else:
        print("    [*] Classifier model not found. Training model now...")
        try:
            from src.train_model import train_asl_classifier
            train_asl_classifier(epochs=15, batch_size=64)
            print("    [✓] Model trained successfully.")
        except Exception as e:
            print(f"    [!] Error training model: {e}")

    # 3. Sign Cards
    signs_dir = os.path.join(PROJECT_ROOT, "data", "signs")
    if os.path.exists(signs_dir) and len(os.listdir(signs_dir)) >= 26:
        print(f"    [✓] Sign cards: {len(os.listdir(signs_dir))} assets in data/signs/")
    else:
        print("    [*] Generating sign cards library...")
        try:
            from src.text_to_sign import ensure_sign_library
            ensure_sign_library()
            print("    [✓] Sign cards generated successfully.")
        except Exception as e:
            print(f"    [!] Error generating sign library: {e}")


def run_migrations():
    print("[*] Checking database migrations...")
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "web_project.settings")
    try:
        import django
        from django.core.management import call_command
        django.setup()
        call_command("migrate", interactive=False, verbosity=0)
        print("    [✓] Database migrations up to date (db.sqlite3).")
    except Exception as e:
        print(f"    [!] Migration warning: {e}")


def is_port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host if host != "0.0.0.0" else "127.0.0.1", port)) == 0


def open_browser(url: str, delay_seconds: float = 1.5):
    def _open():
        time.sleep(delay_seconds)
        print(f"\n[*] Opening application in default browser: {url}")
        webbrowser.open(url)

    thread = threading.Thread(target=_open, daemon=True)
    thread.start()


def main():
    parser = argparse.ArgumentParser(description="Sign Language Translator Application Runner")
    parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port number (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser")
    args = parser.parse_args()

    print_banner()
    check_python_version()

    if not check_dependencies():
        input("\nPress Enter to exit...")
        sys.exit(1)

    check_and_prepare_assets()
    run_migrations()

    host = args.host
    port = args.port

    # If port is in use, inform user
    if is_port_in_use(host, port):
        print(f"\n[!] Notice: Port {port} appears to already be in use.")
        print(f"    If another instance is running, you can access it at http://{host}:{port}/")
        print("    Or specify a different port with: python run_app.py --port 8080\n")

    app_url = f"http://{host}:{port}/"
    print("\n" + "=" * 75)
    print(f"  Starting Django Web Server at: {app_url}")
    print("  Pages available:")
    print(f"    1. Hero Page:            {app_url}")
    print(f"    2. Translate into Sign:  {app_url}translate-into-sign/")
    print(f"    3. Translate into Text:  {app_url}translate-into-text/")
    print(f"    4. History:              {app_url}history/")
    print("  Press Ctrl+C to stop the server.")
    print("=" * 75 + "\n")

    if not args.no_browser:
        open_browser(app_url, delay_seconds=1.8)

    cmd = [sys.executable, os.path.join(PROJECT_ROOT, "manage.py"), "runserver", f"{host}:{port}"]
    try:
        subprocess.run(cmd, cwd=PROJECT_ROOT)
    except KeyboardInterrupt:
        print("\n\n[*] Server stopped by user. Goodbye!")


if __name__ == "__main__":
    main()
