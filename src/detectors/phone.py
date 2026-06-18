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
        for phone in phones:
            cv2.rectangle(frame, (phone.x1, phone.y1), (phone.x2, phone.y2), (255, 0, 0), 2)
            cv2.putText(
                frame,
                "Phone",
                (phone.x1, phone.y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                2,
            )
