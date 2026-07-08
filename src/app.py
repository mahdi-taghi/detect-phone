import time

import cv2

import config
from src.detectors.gaze import GazeDetector
from src.detectors.hand import HandDetector
from src.detectors.phone import PhoneDetector
from src.logic.status import StatusEvaluator, UserStatus
from src.utils.drawing import draw_chip, draw_dashed_line, draw_panel, put_text


class PhoneMonitorApp:
    def __init__(self):
        self._cap = cv2.VideoCapture(config.CAMERA_INDEX)
        self._phone_detector = PhoneDetector()
        self._hand_detector = HandDetector()
        self._gaze_detector = GazeDetector()
        self._prev_time = time.perf_counter()
        self._fps = 0.0

    def run(self) -> None:
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera index {config.CAMERA_INDEX}. "
                "Check CAMERA_INDEX in config.py and grant camera permission."
            )

        print("Monitor started. Press 'q' to quit.")

        while self._cap.isOpened():
            ret, frame = self._cap.read()
            if not ret:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, _ = frame.shape

            phones = self._phone_detector.detect(frame)
            PhoneDetector.draw(frame, phones)

            phone_in_hand = self._hand_detector.detect_phone_in_hand(rgb_frame, phones)
            self._hand_detector.draw(frame, rgb_frame)

            gaze = self._gaze_detector.analyze(rgb_frame, phones, w, h)
            result = StatusEvaluator.evaluate(phone_in_hand, gaze.looking_at_phone)

            # ماسک صورت — رنگ بر اساس وضعیت
            self._gaze_detector.draw(frame, gaze.landmarks, status_color=result.color)

            # خط نگاه از چشم به گوشی (وقتی at phone)
            if gaze.looking_at_phone and gaze.landmarks and phones:
                self._draw_gaze_ray(frame, gaze.landmarks, phones[0], w, h, result.color)

            self._update_fps()
            self._draw_hud(frame, result, gaze)

            cv2.imshow(config.WINDOW_TITLE, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        self._cleanup()

    def _update_fps(self) -> None:
        now = time.perf_counter()
        dt = now - self._prev_time
        self._prev_time = now
        if dt > 0:
            instant = 1.0 / dt
            self._fps = self._fps * 0.85 + instant * 0.15 if self._fps else instant

    @staticmethod
    def _draw_gaze_ray(frame, landmarks, phone, w: int, h: int, color) -> None:
        left = landmarks[GazeDetector.LEFT_EYE_OUTER]
        right = landmarks[GazeDetector.RIGHT_EYE_OUTER]
        eye_x = int(((left.x + right.x) / 2) * w)
        eye_y = int(((left.y + right.y) / 2) * h)
        phone_cx, phone_cy = phone.center

        draw_dashed_line(frame, (eye_x, eye_y), (phone_cx, phone_cy), color, 2, 8, 6)
        cv2.circle(frame, (eye_x, eye_y), 5, color, -1, cv2.LINE_AA)
        cv2.circle(frame, (phone_cx, phone_cy), 6, color, 2, cv2.LINE_AA)

    def _draw_hud(self, frame, result, gaze) -> None:
        h, w = frame.shape[:2]

        # پنل سمت چپ
        panel_w, panel_h = min(460, w - 20), 168
        draw_panel(
            frame, 12, 12, panel_w, panel_h, fill=(10, 12, 18), alpha=0.78, border_color=result.color
        )

        # عنوان پروژه
        put_text(frame, "PHONE-IN-HAND MONITOR", (28, 40), (200, 210, 230), 0.55, 1)

        # بنر وضعیت
        if result.status == UserStatus.USING_PHONE:
            status_label = "ALERT: USING PHONE"
        elif result.status == UserStatus.PHONE_IN_HAND:
            status_label = "PHONE DETECTED IN HAND"
        else:
            status_label = "STATUS: WORKING"

        put_text(frame, status_label, (28, 72), result.color, 0.72, 2)

        # چیپ‌های وضعیت
        chip_y = 90
        x = 28
        x += draw_chip(frame, x, chip_y, "Phone in hand", result.phone_in_hand, (0, 165, 255)) + 8
        x += draw_chip(frame, x, chip_y, "Looking down", gaze.looking_down, (0, 200, 255)) + 8
        draw_chip(frame, x, chip_y, "At phone", result.looking_at_phone, (0, 0, 255))

        # متریک‌های صورت
        metrics = []
        face_on = "Face: LOCKED" if gaze.landmarks is not None else "Face: searching..."
        metrics.append(face_on)
        if gaze.pitch_deg is not None:
            metrics.append(f"Pitch: {gaze.pitch_deg:+.1f} deg")
        if gaze.iris_ratio is not None:
            metrics.append(f"Iris: {gaze.iris_ratio:.2f}")
        put_text(frame, "  |  ".join(metrics), (28, 150), (180, 190, 210), 0.45, 1)

        # پنل راست — راهنما
        legend_w, legend_h = 210, 130
        lx = w - legend_w - 12
        draw_panel(
            frame, lx, 12, legend_w, legend_h, fill=(10, 12, 18), alpha=0.72, border_color=(70, 80, 100)
        )
        put_text(frame, "FACE MASK LEGEND", (lx + 14, 38), (200, 210, 230), 0.45, 1)

        legend_items = [
            ((0, 255, 200), "Face oval"),
            ((255, 200, 80), "Eyes / brows"),
            ((180, 100, 255), "Lips"),
            ((0, 220, 255), "Iris"),
            ((80, 200, 180), "Mesh"),
        ]
        for i, (color, label) in enumerate(legend_items):
            yy = 55 + i * 16
            cv2.line(frame, (lx + 16, yy - 4), (lx + 36, yy - 4), color, 2, cv2.LINE_AA)
            put_text(frame, label, (lx + 44, yy), (200, 205, 215), 0.38, 1)

        # FPS گوشه پایین
        put_text(frame, f"{self._fps:.0f} FPS", (w - 90, h - 18), (160, 170, 185), 0.5, 1)
        put_text(frame, "Press Q to quit", (16, h - 18), (120, 130, 145), 0.45, 1)

    def _cleanup(self) -> None:
        self._cap.release()
        cv2.destroyAllWindows()
