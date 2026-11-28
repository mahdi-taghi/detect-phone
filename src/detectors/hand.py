import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarksConnections

import config
from src.utils.geometry import BoundingBox

_HAND_CONNECTIONS = [
    (conn.start, conn.end) for conn in HandLandmarksConnections.HAND_CONNECTIONS
]

# رنگ‌های اسکلت دست (BGR)
_LANDMARK_COLOR = (0, 255, 140)
_CONNECTION_COLOR = (255, 180, 80)


class HandDetector:
    def __init__(self):
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=config.HAND_MODEL),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=config.HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=config.HAND_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.HAND_TRACKING_CONFIDENCE,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_landmarks = None

    def close(self):
        self._landmarker.close()

    def held_phones(self, rgb_frame, phones: list[BoundingBox]) -> list[BoundingBox]:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        self._last_landmarks = self._landmarker.detect(mp_image).hand_landmarks
        h, w = rgb_frame.shape[:2]
        points = [(int(p.x * w), int(p.y * h)) for hand in self._last_landmarks for p in hand]
        return [phone for phone in phones if any(phone.contains(x, y) for x, y in points)]

    def draw(self, frame) -> None:
        landmarks_list = self._last_landmarks
        if not landmarks_list:
            return

        h, w = frame.shape[:2]
        for hand_landmarks in landmarks_list:
            points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
            for a, b in _HAND_CONNECTIONS:
                cv2.line(frame, points[a], points[b], _CONNECTION_COLOR, 2, cv2.LINE_AA)
            for pt in points:
                cv2.circle(frame, pt, 3, _LANDMARK_COLOR, -1, cv2.LINE_AA)
