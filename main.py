import cv2
from ultralytics import YOLO

# بارگذاری مدل سبک YOLOv8
model = YOLO('yolov8n.pt') 

# روشن کردن وب‌کم (عدد 0 معمولاً وب‌کم پیش‌فرض است)
cap = cv2.VideoCapture(1)

# آیدی کلاس گوشی موبایل در دیتاست COCO عدد 67 است
PHONE_CLASS_ID = 67 

phone_time_frames = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # پردازش تصویر و تشخیص فقط گوشی موبایل
    results = model(frame, classes=[PHONE_CLASS_ID], verbose=False)
    
    # رسم کادر دور گوشی‌های تشخیص داده شده
    annotated_frame = results[0].plot()
    
    # بررسی اینکه آیا گوشی در تصویر وجود دارد یا خیر
    if len(results[0].boxes) > 0:
        phone_time_frames += 1
        cv2.putText(annotated_frame, "Phone Detected!", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
    cv2.imshow('Employee Monitor Demo', annotated_frame)
    
    # خروج با زدن دکمه q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

