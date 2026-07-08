import cv2

import config
from src.detectors.gaze import GazeDetector
from src.detectors.hand import HandDetector
from src.detectors.phone import PhoneDetector
from src.logic.status import StatusEvaluator


class PhoneMonitorApp:
    def __init__(self):
        self._cap = cv2.VideoCapture(config.CAMERA_INDEX)
        self._phone_detector = PhoneDetector()
        self._hand_detector = HandDetector()
        self._gaze_detector = GazeDetector()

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

            looking_down, looking_at_phone = self._gaze_detector.analyze(
                rgb_frame, phones, w, h
            )
            result = StatusEvaluator.evaluate(phone_in_hand, looking_at_phone)

            self._draw_hud(frame, result, looking_down)

            cv2.imshow(config.WINDOW_TITLE, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        self._cleanup()

    @staticmethod
    def _draw_hud(frame, result, looking_down: bool = False) -> None:
        cv2.rectangle(frame, (0, 0), (520, 110), (0, 0, 0), -1)
        cv2.putText(
            frame,
            f"Status: {result.status.value}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            result.color,
            2,
        )
        cv2.putText(
            frame,
            f"Phone in hand: {'Yes' if result.phone_in_hand else 'No'}",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )
        cv2.putText(
            frame,
            f"Looking down: {'Yes' if looking_down else 'No'} | "
            f"At phone: {'Yes' if result.looking_at_phone else 'No'}",
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )

    def _cleanup(self) -> None:
        self._cap.release()
        cv2.destroyAllWindows()
