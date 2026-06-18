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

    def __init__(self):
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=config.FACE_MODEL),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=config.FACE_DETECTION_CONFIDENCE,
            min_face_presence_confidence=config.FACE_DETECTION_CONFIDENCE,
            min_tracking_confidence=config.FACE_TRACKING_CONFIDENCE,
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
        head_down = self._is_head_looking_down(landmarks)
        gaze_down = self._is_gaze_looking_down(landmarks)
        looking_down = head_down or gaze_down
        looking_at_phone = self._is_looking_at_phone(
            landmarks, phones, frame_w, frame_h, looking_down
        )

        return looking_down, looking_at_phone

    def _is_head_looking_down(self, landmarks) -> bool:
        nose = landmarks[self.NOSE_TIP]
        left_eye = landmarks[self.LEFT_EYE_OUTER]
        right_eye = landmarks[self.RIGHT_EYE_OUTER]
        chin = landmarks[self.CHIN]

        eye_y = (left_eye.y + right_eye.y) / 2
        nose_to_eye = nose.y - eye_y
        nose_to_chin = chin.y - nose.y

        if nose_to_chin <= 0:
            return False

        return (nose_to_eye / nose_to_chin) > config.HEAD_DOWN_RATIO_THRESHOLD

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
        if not phones or not looking_down:
            return False

        nose = landmarks[self.NOSE_TIP]
        left_iris_x, left_iris_y = self._iris_center(
            landmarks, FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS
        )
        right_iris_x, right_iris_y = self._iris_center(
            landmarks, FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS
        )
        gaze_x = (left_iris_x + right_iris_x) / 2
        gaze_y = (left_iris_y + right_iris_y) / 2

        for phone in phones:
            phone_cx = (phone.x1 + phone.x2) / (2 * frame_w)
            phone_cy = (phone.y1 + phone.y2) / (2 * frame_h)

            if phone_cy <= nose.y:
                continue

            horizontal_align = abs(gaze_x - phone_cx) < 0.25
            vertical_align = gaze_y < nose.y + 0.15

            if horizontal_align and vertical_align:
                return True

        return looking_down and bool(phones)
