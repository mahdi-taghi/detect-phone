#!/usr/bin/env python3
"""دانلود مدل‌های MediaPipe Tasks."""

import urllib.request
from pathlib import Path

MODELS = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    ),
}


def main():
    models_dir = Path(__file__).parent / "models"
    models_dir.mkdir(exist_ok=True)

    for name, url in MODELS.items():
        dest = models_dir / name
        if dest.exists():
            print(f"Already exists: {dest}")
            continue
        print(f"Downloading {name}...")
        urllib.request.urlretrieve(url, dest)
        print(f"Saved to {dest}")


if __name__ == "__main__":
    main()
