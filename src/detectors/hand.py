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

    def detect_phone_in_hand(self, rgb_frame, phones: list[BoundingBox]) -> bool:
        self._last_landmarks = None
        if not phones:
            # هنوز landmarkها را برای رسم ذخیره می‌کنیم
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            results = self._landmarker.detect(mp_image)
            self._last_landmarks = results.hand_landmarks or None
            return False

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self._landmarker.detect(mp_image)
        if not results.hand_landmarks:
            return False

        self._last_landmarks = results.hand_landmarks
        h, w, _ = rgb_frame.shape

        for hand_landmarks in results.hand_landmarks:
            for point in hand_landmarks:
                px, py = int(point.x * w), int(point.y * h)
                for phone in phones:
                    if phone.contains(px, py):
                        return True

        return False

    def draw(self, frame, rgb_frame=None) -> None:
        """رسم اسکلت دست از آخرین تشخیص (بدون inference دوباره)."""
        landmarks_list = self._last_landmarks
        if landmarks_list is None and rgb_frame is not None:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            results = self._landmarker.detect(mp_image)
            landmarks_list = results.hand_landmarks or None

        if not landmarks_list:
            return

        h, w = frame.shape[:2]
        for hand_landmarks in landmarks_list:
            points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
            for a, b in _HAND_CONNECTIONS:
                cv2.line(frame, points[a], points[b], _CONNECTION_COLOR, 2, cv2.LINE_AA)
            for pt in points:
                cv2.circle(frame, pt, 3, _LANDMARK_COLOR, -1, cv2.LINE_AA)
