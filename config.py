# تنظیمات پروژه
CAMERA_INDEX = 1
YOLO_MODEL = "yolov8n.pt"
HAND_MODEL = "models/hand_landmarker.task"
FACE_MODEL = "models/face_landmarker.task"
PHONE_CLASS_ID = 67  # cell phone در دیتاست COCO

HAND_DETECTION_CONFIDENCE = 0.5
HAND_TRACKING_CONFIDENCE = 0.5
FACE_DETECTION_CONFIDENCE = 0.5
FACE_TRACKING_CONFIDENCE = 0.5

# آستانه نسبت بینی به چشم برای تشخیص سر به پایین
HEAD_DOWN_RATIO_THRESHOLD = 0.8

# آستانه موقعیت مردمک در چشم (بالای ۰.۵۵ = نگاه به پایین)
GAZE_DOWN_THRESHOLD = 0.55

WINDOW_TITLE = "Phone-in-Hand Monitor"
