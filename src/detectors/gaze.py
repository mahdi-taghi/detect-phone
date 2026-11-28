import math
from dataclasses import dataclass

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import FaceLandmarksConnections

import config
from src.utils.drawing import (
    draw_dashed_line,
    draw_dashed_polyline,
    fill_poly_alpha,
)
from src.utils.geometry import BoundingBox


@dataclass
class GazeAnalysis:
    looking_down: bool = False
    target: BoundingBox | None = None
    landmarks: object | None = None
    pitch_deg: float | None = None
    iris_ratio: float | None = None

    @property
    def looking_at_phone(self) -> bool:
        return self.target is not None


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

    # رنگ‌های ماسک (BGR)
    MESH_COLOR = (55, 110, 95)
    OVAL_COLOR = (0, 255, 200)
    EYE_COLOR = (255, 200, 80)
    LIP_COLOR = (180, 100, 255)
    IRIS_COLOR = (0, 220, 255)
    NOSE_COLOR = (120, 180, 255)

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

    def close(self):
        self._landmarker.close()

    def analyze(
        self, rgb_frame, phones: list[BoundingBox], frame_w: int, frame_h: int
    ) -> GazeAnalysis:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self._landmarker.detect(mp_image)
        if not results.face_landmarks:
            return GazeAnalysis()

        landmarks = results.face_landmarks[0]
        matrices = results.facial_transformation_matrixes or []

        pitch_deg = self._extract_pitch(matrices)
        iris_ratio = self._average_iris_ratio(landmarks)

        head_down = self._is_head_looking_down(landmarks, matrices)
        gaze_down = iris_ratio > config.GAZE_DOWN_THRESHOLD if iris_ratio is not None else False
        looking_down = head_down or gaze_down
        target = self._gaze_target(
            landmarks, phones, frame_w, frame_h, looking_down
        )

        return GazeAnalysis(
            looking_down=looking_down,
            target=target,
            landmarks=landmarks,
            pitch_deg=pitch_deg,
            iris_ratio=iris_ratio,
        )

    def draw(
        self,
        frame,
        landmarks,
        status_color: tuple[int, int, int] | None = None,
    ) -> None:
        """رسم ماسک خط‌دار صورت + اجزای تشخیص‌داده‌شده برای ارائه."""
        if landmarks is None:
            return

        h, w = frame.shape[:2]
        oval_color = status_color or self.OVAL_COLOR

        # پر کردن خیلی ملایم داخل بیضی صورت
        oval_pts = self._connection_points(
            landmarks, FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL, w, h, ordered=True
        )
        if oval_pts:
            fill_poly_alpha(frame, oval_pts, oval_color, alpha=0.10)

        # مش نازک تسلیشن (حالت ماسک شبکه‌ای — solid برای سرعت)
        self._draw_connections(
            frame,
            landmarks,
            FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
            w,
            h,
            self.MESH_COLOR,
            thickness=1,
            dashed=False,
        )

        # کانتور صورت — خط‌چین ضخیم‌تر (ماسک اصلی)
        draw_dashed_polyline(
            frame,
            oval_pts,
            oval_color,
            thickness=2,
            dash_length=10,
            gap_length=6,
            closed=True,
        )

        # چشم‌ها — خط‌چین روی اتصالات MediaPipe
        for eye_conn in (
            FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE,
            FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE,
        ):
            self._draw_connections(
                frame, landmarks, eye_conn, w, h, self.EYE_COLOR, thickness=2, dashed=True,
                dash_length=5, gap_length=3,
            )

        # ابروها
        for brow_conn in (
            FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYEBROW,
            FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYEBROW,
        ):
            self._draw_connections(
                frame, landmarks, brow_conn, w, h, self.EYE_COLOR, thickness=1, dashed=False
            )

        # لب‌ها
        self._draw_connections(
            frame,
            landmarks,
            FaceLandmarksConnections.FACE_LANDMARKS_LIPS,
            w,
            h,
            self.LIP_COLOR,
            thickness=2,
            dashed=True,
            dash_length=5,
            gap_length=3,
        )

        # بینی
        self._draw_connections(
            frame,
            landmarks,
            FaceLandmarksConnections.FACE_LANDMARKS_NOSE,
            w,
            h,
            self.NOSE_COLOR,
            thickness=1,
            dashed=False,
        )

        # مردمک‌ها
        for iris_conn in (
            FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS,
            FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS,
        ):
            cx, cy = self._iris_center(landmarks, iris_conn)
            px, py = int(cx * w), int(cy * h)
            cv2.circle(frame, (px, py), 4, self.IRIS_COLOR, -1, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 7, self.IRIS_COLOR, 1, cv2.LINE_AA)

        # برچسب نقاط کلیدی برای ارائه
        self._draw_landmark_labels(frame, landmarks, w, h)

    def _draw_landmark_labels(self, frame, landmarks, w: int, h: int) -> None:
        labels = {
            self.NOSE_TIP: "Nose",
            self.FOREHEAD: "Forehead",
            self.CHIN: "Chin",
            self.LEFT_EYE_OUTER: "L-Eye",
            self.RIGHT_EYE_OUTER: "R-Eye",
        }
        for idx, name in labels.items():
            lm = landmarks[idx]
            px, py = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(
                frame,
                name,
                (px + 6, py - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )

    def _draw_connections(
        self,
        frame,
        landmarks,
        connections,
        w: int,
        h: int,
        color: tuple[int, int, int],
        thickness: int = 1,
        dashed: bool = False,
        dash_length: int = 6,
        gap_length: int = 4,
    ) -> None:
        for conn in connections:
            a = landmarks[conn.start]
            b = landmarks[conn.end]
            pt1 = (int(a.x * w), int(a.y * h))
            pt2 = (int(b.x * w), int(b.y * h))
            if dashed:
                draw_dashed_line(frame, pt1, pt2, color, thickness, dash_length, gap_length)
            else:
                cv2.line(frame, pt1, pt2, color, thickness, cv2.LINE_AA)

    @staticmethod
    def _connection_points(
        landmarks, connections, w: int, h: int, ordered: bool = False
    ) -> list[tuple[int, int]]:
        """استخراج نقاط یک اتصال؛ برای کانتورهای بسته، ترتیب نزدیک به مسیر را حفظ می‌کند."""
        if not ordered:
            indices = sorted({c.start for c in connections} | {c.end for c in connections})
            return [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in indices]

        # ساخت مسیر از یال‌ها برای ترتیب درست پلی‌لاین
        adj: dict[int, list[int]] = {}
        for c in connections:
            adj.setdefault(c.start, []).append(c.end)
            adj.setdefault(c.end, []).append(c.start)

        if not adj:
            return []

        start = next(iter(adj))
        path = [start]
        prev = None
        current = start
        while True:
            neighbors = [n for n in adj[current] if n != prev]
            if not neighbors:
                break
            nxt = neighbors[0]
            if nxt == start:
                break
            path.append(nxt)
            prev, current = current, nxt
            if len(path) > len(adj) + 2:
                break

        return [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in path]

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

        nose_offset = (nose.y - eye_y) / face_height
        return nose_offset > config.HEAD_DOWN_RATIO_THRESHOLD

    @staticmethod
    def _extract_pitch(matrices) -> float | None:
        if not matrices:
            return None
        matrix = matrices[0]
        try:
            return math.degrees(math.asin(max(-1.0, min(1.0, float(matrix[1][2])))))
        except (IndexError, TypeError, ValueError):
            return None

    @staticmethod
    def _pitch_looking_down(matrices) -> bool | None:
        if not matrices:
            return None
        matrix = matrices[0]
        try:
            pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(matrix[1][2])))))
        except (IndexError, TypeError, ValueError):
            return None
        return pitch < -config.HEAD_PITCH_DOWN_THRESHOLD

    def _average_iris_ratio(self, landmarks) -> float | None:
        try:
            left_iris_x, left_iris_y = self._iris_center(
                landmarks, FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS
            )
            right_iris_x, right_iris_y = self._iris_center(
                landmarks, FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS
            )
        except (IndexError, ZeroDivisionError):
            return None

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
        return (left_ratio + right_ratio) / 2

    def _is_gaze_looking_down(self, landmarks) -> bool:
        ratio = self._average_iris_ratio(landmarks)
        if ratio is None:
            return False
        return ratio > config.GAZE_DOWN_THRESHOLD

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

    def _gaze_target(
        self,
        landmarks,
        phones: list[BoundingBox],
        frame_w: int,
        frame_h: int,
        looking_down: bool,
    ) -> BoundingBox | None:
        if not phones or not looking_down:
            return None

        nose = landmarks[self.NOSE_TIP]
        left_eye = landmarks[self.LEFT_EYE_OUTER]
        right_eye = landmarks[self.RIGHT_EYE_OUTER]
        face_cx = (left_eye.x + right_eye.x) / 2
        eye_y = (left_eye.y + right_eye.y) / 2

        for phone in phones:
            phone_cx = (phone.x1 + phone.x2) / (2 * frame_w)
            phone_cy = (phone.y1 + phone.y2) / (2 * frame_h)

            if phone_cy <= eye_y:
                continue

            horizontal_align = abs(phone_cx - face_cx) < config.PHONE_FACE_HORIZONTAL_THRESHOLD
            vertical_gap = phone_cy - nose.y
            phone_in_front = vertical_gap > -0.05

            if horizontal_align and phone_in_front:
                return phone

        return None
