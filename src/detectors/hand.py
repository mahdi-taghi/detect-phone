import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarksConnections, drawing_styles, drawing_utils

import config
from src.utils.geometry import BoundingBox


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

    def detect_phone_in_hand(self, rgb_frame, phones: list[BoundingBox]) -> bool:
        if not phones:
            return False

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self._landmarker.detect(mp_image)
        if not results.hand_landmarks:
            return False

        h, w, _ = rgb_frame.shape

        for hand_landmarks in results.hand_landmarks:
            for point in hand_landmarks:
                px, py = int(point.x * w), int(point.y * h)
                for phone in phones:
                    if phone.contains(px, py):
                        return True

        return False

    def draw(self, frame, rgb_frame) -> None:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self._landmarker.detect(mp_image)
        if not results.hand_landmarks:
            return

        for hand_landmarks in results.hand_landmarks:
            drawing_utils.draw_landmarks(
                frame,
                hand_landmarks,
                HandLandmarksConnections.HAND_CONNECTIONS,
                drawing_styles.get_default_hand_landmarks_style(),
                drawing_styles.get_default_hand_connections_style(),
            )
