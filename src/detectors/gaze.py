import math

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import FaceLandmarksConnections

import config
from src.utils.geometry import BoundingBox


class GazeDetector:
    """تشخیص نگاه به پایین و نگاه به سمت گوشی با MediaPipe Face Landmarker."""

    NOSE_TIP = 1
    LEFT_EYE_TOP = 159
    LEFT_EYE_BOTTOM = 145
    RIGHT_EYE_TOP = 386
    RIGHT_EYE_BOTTOM = 374
    LEFT_EYE_OUTER = 33
    RIGHT_EYE_OUTER = 263
    CHIN = 152
    FOREHEAD = 10

    def __init__(self):
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=config.FACE_MODEL),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=config.FACE_DETECTION_CONFIDENCE,
            min_face_presence_confidence=config.FACE_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.FACE_TRACKING_CONFIDENCE,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def analyze(
        self, rgb_frame, phones: list[BoundingBox], frame_w: int, frame_h: int
    ) -> tuple[bool, bool]:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self._landmarker.detect(mp_image)
        if not results.face_landmarks:
            return False, False

        landmarks = results.face_landmarks[0]
        matrices = results.facial_transformation_matrixes or []

        head_down = self._is_head_looking_down(landmarks, matrices)
        gaze_down = self._is_gaze_looking_down(landmarks)
        looking_down = head_down or gaze_down
        looking_at_phone = self._is_looking_at_phone(
            landmarks, phones, frame_w, frame_h, looking_down
        )

        return looking_down, looking_at_phone

    def _is_head_looking_down(self, landmarks, matrices) -> bool:
        pitch_down = self._pitch_looking_down(matrices)
        if pitch_down is not None:
            return pitch_down

        nose = landmarks[self.NOSE_TIP]
        left_eye = landmarks[self.LEFT_EYE_OUTER]
        right_eye = landmarks[self.RIGHT_EYE_OUTER]
        chin = landmarks[self.CHIN]
        forehead = landmarks[self.FOREHEAD]

        eye_y = (left_eye.y + right_eye.y) / 2
        face_height = chin.y - forehead.y
        if face_height <= 0:
            return False

        # وقتی سر پایین می‌آید بینی نسبت به وسط چشم‌ها پایین‌تر می‌شود.
        nose_offset = (nose.y - eye_y) / face_height
        return nose_offset > config.HEAD_DOWN_RATIO_THRESHOLD

    @staticmethod
    def _pitch_looking_down(matrices) -> bool | None:
        if not matrices:
            return None

        # ماتریس ۴×۴ تبدیل صورت؛ با تغییر pitch به پایین، عنصر [1][2] منفی می‌شود.
        matrix = matrices[0]
        try:
            pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(matrix[1][2])))))
        except (IndexError, TypeError, ValueError):
            return None

        return pitch < -config.HEAD_PITCH_DOWN_THRESHOLD

    def _is_gaze_looking_down(self, landmarks) -> bool:
        left_iris_x, left_iris_y = self._iris_center(
            landmarks, FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS
        )
        right_iris_x, right_iris_y = self._iris_center(
            landmarks, FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS
        )

        left_ratio = self._iris_vertical_ratio(
            left_iris_y,
            landmarks[self.LEFT_EYE_TOP].y,
            landmarks[self.LEFT_EYE_BOTTOM].y,
        )
        right_ratio = self._iris_vertical_ratio(
            right_iris_y,
            landmarks[self.RIGHT_EYE_TOP].y,
            landmarks[self.RIGHT_EYE_BOTTOM].y,
        )
        avg_ratio = (left_ratio + right_ratio) / 2
        return avg_ratio > config.GAZE_DOWN_THRESHOLD

    @staticmethod
    def _iris_center(landmarks, connections) -> tuple[float, float]:
        indices = {c.start for c in connections} | {c.end for c in connections}
        xs = [landmarks[i].x for i in indices]
        ys = [landmarks[i].y for i in indices]
        return sum(xs) / len(xs), sum(ys) / len(ys)

    @staticmethod
    def _iris_vertical_ratio(iris_y: float, eye_top_y: float, eye_bottom_y: float) -> float:
        eye_height = eye_bottom_y - eye_top_y
        if eye_height <= 0:
            return 0.5
        return (iris_y - eye_top_y) / eye_height

    def _is_looking_at_phone(
        self,
        landmarks,
        phones: list[BoundingBox],
        frame_w: int,
        frame_h: int,
        looking_down: bool,
    ) -> bool:
        if not phones:
            return False

        nose = landmarks[self.NOSE_TIP]
        left_eye = landmarks[self.LEFT_EYE_OUTER]
        right_eye = landmarks[self.RIGHT_EYE_OUTER]
        face_cx = (left_eye.x + right_eye.x) / 2
        eye_y = (left_eye.y + right_eye.y) / 2

        for phone in phones:
            phone_cx = (phone.x1 + phone.x2) / (2 * frame_w)
            phone_cy = (phone.y1 + phone.y2) / (2 * frame_h)

            # گوشی باید زیر سطح چشم باشد (موقعیت معمول هنگام نگاه کردن).
            if phone_cy <= eye_y:
                continue

            horizontal_align = abs(phone_cx - face_cx) < config.PHONE_FACE_HORIZONTAL_THRESHOLD
            vertical_gap = phone_cy - nose.y
            phone_in_front = vertical_gap > -0.05

            # یا سر/چشم پایین است، یا گوشی جلوی صورت و هم‌تراز افقی است.
            if horizontal_align and (looking_down or phone_in_front):
                return True

        return False
