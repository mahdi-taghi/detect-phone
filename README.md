# Phone-in-Hand Monitor

سیستم تشخیص استفاده از گوشی موبایل با وب‌کم. سه حالت را تشخیص می‌دهد:

| وضعیت | توضیح |
|--------|--------|
| **Working** | گوشی در دست نیست |
| **Phone in hand** | گوشی در دست است ولی نگاه به آن نیست |
| **WARNING: Using Phone!** | گوشی در دست است و چشم به آن نگاه می‌کند |

## ساختار پروژه

```
phone-in-hand/
├── main.py              # نقطه ورود
├── config.py            # تنظیمات (دوربین، آستانه‌ها)
├── requirements.txt
├── src/
│   ├── app.py           # حلقه اصلی برنامه
│   ├── detectors/
│   │   ├── phone.py     # تشخیص گوشی (YOLOv8)
│   │   ├── hand.py      # تشخیص دست و تماس با گوشی (MediaPipe)
│   │   └── gaze.py      # تشخیص نگاه به گوشی (Face Mesh + Iris)
│   ├── logic/
│   │   └── status.py    # تصمیم‌گیری وضعیت نهایی
│   └── utils/
│       └── geometry.py  # BoundingBox و هندسه
```

## نصب

```bash
pip install -r requirements.txt
```

## اجرا

```bash
python main.py
```

برای خروج `q` را بزنید.

## تنظیمات

در `config.py`:

- `CAMERA_INDEX` — شماره وب‌کم (۰ یا ۱)
- `HEAD_DOWN_RATIO_THRESHOLD` — حساسیت تشخیص سر به پایین (نسبت هندسی صورت)
- `HEAD_PITCH_DOWN_THRESHOLD` — حساسیت pitch سر (درجه)
- `GAZE_DOWN_THRESHOLD` — حساسیت تشخیص نگاه چشم به پایین
- `PHONE_FACE_HORIZONTAL_THRESHOLD` — حداکثر فاصله افقی صورت و گوشی

## تکنولوژی‌ها

- **YOLOv8** — تشخیص گوشی موبایل
- **MediaPipe Hands** — تشخیص دست و تماس با گوشی
- **MediaPipe Face Mesh** — تشخیص جهت سر و مردمک چشم
