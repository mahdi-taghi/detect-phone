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

# آستانه جابجایی بینی نسبت به ارتفاع صورت برای تشخیص سر به پایین
HEAD_DOWN_RATIO_THRESHOLD = 0.12

# آستانه pitch سر به درجه (منفی‌تر = سر پایین‌تر)
HEAD_PITCH_DOWN_THRESHOLD = 8.0

# آستانه موقعیت مردمک در چشم (بالای ۰.۵ = نگاه به پایین)
GAZE_DOWN_THRESHOLD = 0.50

# حداکثر فاصله افقی نرمال‌شده بین مرکز صورت و گوشی
PHONE_FACE_HORIZONTAL_THRESHOLD = 0.35

WINDOW_TITLE = "Phone-in-Hand Monitor"
