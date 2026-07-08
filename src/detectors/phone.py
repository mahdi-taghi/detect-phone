import cv2
from ultralytics import YOLO

import config
from src.utils.geometry import BoundingBox


class PhoneDetector:
    def __init__(self):
        self.model = YOLO(config.YOLO_MODEL)

    def detect(self, frame) -> list[BoundingBox]:
        results = self.model(frame, classes=[config.PHONE_CLASS_ID], verbose=False)
        phones: list[BoundingBox] = []

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            phones.append(BoundingBox(x1, y1, x2, y2))

        return phones

    @staticmethod
    def draw(frame, phones: list[BoundingBox]) -> None:
        color = (255, 90, 40)
        for phone in phones:
            # قاب گوشی با گوشه‌های برجسته (سبک HUD)
            x1, y1, x2, y2 = phone.x1, phone.y1, phone.x2, phone.y2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
            corner = max(12, min(x2 - x1, y2 - y1) // 5)
            for (cx, cy, dx, dy) in (
                (x1, y1, 1, 1),
                (x2, y1, -1, 1),
                (x1, y2, 1, -1),
                (x2, y2, -1, -1),
            ):
                cv2.line(frame, (cx, cy), (cx + dx * corner, cy), color, 2, cv2.LINE_AA)
                cv2.line(frame, (cx, cy), (cx, cy + dy * corner), color, 2, cv2.LINE_AA)
            cv2.putText(
                frame,
                "PHONE",
                (x1, max(16, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
