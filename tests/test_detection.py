import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.app import PhoneMonitorApp
from src.detectors.gaze import GazeDetector
from src.detectors.hand import HandDetector
from src.logic.status import StatusEvaluator, UserStatus
from src.utils.geometry import BoundingBox


class DetectionTests(unittest.TestCase):
    def test_status_requires_hand_and_gaze(self):
        for hand, gaze, expected in (
            (False, False, UserStatus.NO_PHONE),
            (False, True, UserStatus.NO_PHONE),
            (True, False, UserStatus.PHONE_IN_HAND),
            (True, True, UserStatus.USING_PHONE),
        ):
            with self.subTest(hand=hand, gaze=gaze):
                self.assertEqual(StatusEvaluator.evaluate(hand, gaze).status, expected)

    def test_gaze_target_requires_downward_cue_and_alignment(self):
        gaze = GazeDetector.__new__(GazeDetector)
        face = [SimpleNamespace(x=0.5, y=0.4)] * 478
        side_phone = BoundingBox(0, 60, 10, 90)
        front_phone = BoundingBox(45, 60, 55, 90)
        phones = [side_phone, front_phone]
        self.assertIsNone(gaze._gaze_target(face, phones, 100, 100, False))
        self.assertIs(gaze._gaze_target(face, phones, 100, 100, True), front_phone)

    def test_hand_filters_candidates_for_gaze(self):
        detector = HandDetector.__new__(HandDetector)
        detector._landmarker = Mock()
        detector._landmarker.detect.return_value.hand_landmarks = [[SimpleNamespace(x=0.2, y=0.2)]]
        held = BoundingBox(10, 10, 30, 30)
        other = BoundingBox(40, 40, 65, 65)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        self.assertEqual(detector.held_phones(frame, [other, held]), [held])
        detector._landmarker.detect.assert_called_once()

    def test_face_overlay_draws_landmarks(self):
        gaze = GazeDetector.__new__(GazeDetector)
        landmarks = [
            SimpleNamespace(x=0.2 + (i % 20) * 0.02, y=0.2 + (i // 20) * 0.02)
            for i in range(478)
        ]
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        gaze.draw(frame, landmarks)
        self.assertTrue(frame.any())

    def test_unavailable_camera_is_released(self):
        with patch("src.app.Path.is_file", return_value=True), patch("src.app.cv2.VideoCapture") as capture:
            capture.return_value.isOpened.return_value = False
            with self.assertRaisesRegex(RuntimeError, "Cannot open camera 2"):
                PhoneMonitorApp().run(2)
            capture.return_value.release.assert_called_once()
