# Phone-in-Hand Monitor

A local webcam demo that estimates when someone is holding and looking toward a phone. YOLOv8 locates phones, MediaPipe tracks hands and facial landmarks, and OpenCV draws the result on the live frame.

| On-screen state | What triggered it |
| --- | --- |
| No phone in hand | No detected phone box contains a hand landmark. |
| Phone detected in hand | A hand overlaps a phone, but the gaze rule does not match that phone. |
| Likely looking at phone | The held phone is below the eyes and horizontally aligned with the face, with a downward head or iris cue. |

The demo is designed for one person in view. Overlap is a proxy for holding an object, and the gaze estimate depends on camera angle, lighting and occlusion. It does not measure attention or productivity.

## Run locally

Use Python 3.12, a desktop display and a webcam. In a terminal:

```bash
git clone https://github.com/mahdi-taghi/detect-phone.git
cd detect-phone
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_models.py
python main.py
```

On Windows, activate the environment with `.venv\Scripts\activate`. Grant camera access to your terminal if prompted. The default camera is device 0. Use `python main.py --camera 1` to select another device. Press **Q** in the video window to exit.

The setup script downloads three model files from Ultralytics and Google and checks their SHA-256 digests. The application processes frames locally and does not save images or video. Model files are cached in `models/`.

## Try the three states

Sit facing the camera with your face and hands in view. Start with the phone out of frame, then hold it below your face while looking forward. Finally, tilt your head and look down at the phone. The overlay shows the hand landmarks, phone box and gaze cues so you can see why the label changed.

If the labels are too sensitive for your camera angle, adjust the pitch, iris and alignment thresholds in [config.py](config.py).

## Tests

```bash
python -m unittest discover -s tests -v
```

These tests use synthetic landmarks and a simulated camera failure. They cover status transitions, phone selection and resource cleanup. They can run without a webcam or downloaded weights.

The phone detector uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics). Hand and face landmarks come from [MediaPipe](https://github.com/google-ai-edge/mediapipe).
