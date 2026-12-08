"""Test real temporal/guard/observation math without camera or detector inference.

When CV/pandas packages are absent, only their unused I/O boundaries are stubbed.
These checks do not claim to test the trained classifier or real detections.
"""
import importlib
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from src.ml.bundle import ModelBundle
from src.ml.runtime import Observation

ROOT = Path(__file__).resolve().parents[1]


class OriginalRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules_before = set(sys.modules)
        modules = {}
        if importlib.util.find_spec("cv2") is None:
            cv = types.ModuleType("cv2")
            cv.COLOR_RGB2BGR, cv.COLOR_BGR2RGB = 1, 2
            cv.cvtColor = lambda frame, code: frame[:, :, ::-1].copy()
            modules["cv2"] = cv
        if importlib.util.find_spec("pandas") is None:
            pd = types.ModuleType("pandas")
            pd.DataFrame = object
            modules["pandas"] = pd
        with patch.dict(sys.modules, modules):
            cls.module = importlib.import_module("src.ml.dms_runtime")
            cls.features = importlib.import_module("ml_lab.features")
            cls.obs_module = importlib.import_module("ml_lab.v2_observation")

    @classmethod
    def tearDownClass(cls):
        for name in set(sys.modules) - cls.modules_before:
            if name.startswith("ml_lab") or name == "src.ml.dms_runtime":
                sys.modules.pop(name, None)

    def setUp(self):
        self.bundle = ModelBundle.read(ROOT / "models/active")
        self.observer = Mock()
        self.observer.history = []
        self.observer.observe.return_value = {
            "feature_schema_version": self.bundle.schema_version,
            "fields": {
                "hand_present": 0, "hand_count": 0, "hand_presence_2s": 0,
                "hand_detection_valid": 1, "phone_present": 0,
                "phone_confidence": float("nan"), "phone_detection_valid": 1,
                "phone_observation_age_s": 0, "hand_face_distance": float("nan"),
                "hand_phone_distance": float("nan"), "phone_face_distance": float("nan"),
                "phone_ear_distance": float("nan"), "phone_interaction_candidate": 0,
                "phone_interaction_duration_2s": 0,
            },
        }
        self.runtime = self.module.DMSRuntime(self.bundle, {}, observer=self.observer)
        self.runtime.set_active_user(types.SimpleNamespace(user_id=7, ear_threshold=0.21))
        self.rgb = np.zeros((48, 64, 3), dtype=np.uint8)
        landmark = types.SimpleNamespace(x=0.5, y=0.5)
        self.face_result = types.SimpleNamespace(multi_face_landmarks=[
            types.SimpleNamespace(landmark=[landmark] * 478)])
        self.raw = {"ear_mean": 0.28, "mar": 0.02, "pitch": 0., "yaw": 0., "roll": 0.,
                    "pose_valid": 1, "iris_left_x": 0.5, "iris_right_x": 0.5}

    def feed(self, timestamp):
        return self.runtime.extract(Observation(timestamp, self.rgb, self.face_result, []))

    def test_shared_production_calibration_recovers_training_baseline(self):
        self.assertAlmostEqual(self.runtime.calibration.ear_baseline, 0.28)
        self.assertEqual(self.runtime.calibration.production_user_id, 7)

    def test_real_temporal_builder_emits_exact_model_feature_order(self):
        samples = []
        with patch.object(self.module, "extract_landmark_features", return_value=self.raw):
            for i in range(25):
                samples.append(self.feed(100 + i * 0.1))
        ready = [sample for sample in samples if sample.status == "READY"]
        self.assertTrue(ready)
        self.assertEqual(tuple(ready[-1].values), self.bundle.feature_order)
        self.assertEqual(len(ready[-1].values), 58)
        self.assertAlmostEqual(ready[-1].values["ear_normalized_current"], 1.)
        self.assertAlmostEqual(ready[-1].values["ear_mean_10s"], 0.28)
        self.assertEqual(ready[-1].values["perclos_2s"], 0.)
        self.assertTrue(any(sample.status == "NO_UPDATE" for sample in samples))
        self.assertLess(len(ready), len(samples))

    def test_invalid_face_interrupts_cached_decision_immediately(self):
        self.face_result.multi_face_landmarks = []
        sample = self.feed(100.)
        self.assertEqual(sample.status, "MONITORING_UNAVAILABLE")
        self.assertEqual(sample.reason, "NO_FACE")

    def test_unavailable_phone_observation_is_not_zero_filled(self):
        self.observer.observe.return_value["fields"]["phone_detection_valid"] = 0
        with patch.object(self.module, "extract_landmark_features", return_value=self.raw):
            sample = self.feed(100.)
        self.assertEqual(sample.status, "UNCERTAIN")
        self.assertEqual(sample.reason, "PHONE_OBSERVATION_UNAVAILABLE")
        self.assertFalse(sample.values)

    def test_new_user_resets_history_and_changes_baseline(self):
        with patch.object(self.module, "extract_landmark_features", return_value=self.raw):
            self.feed(100.)
        self.runtime.set_active_user(types.SimpleNamespace(user_id=8, ear_threshold=0.24))
        self.assertFalse(self.runtime.builder.window)
        self.assertAlmostEqual(self.runtime.builder.baseline, 0.32)
        self.assertIsNone(self.observer.last_phone_t)

    def test_generic_baseline_requires_explicit_choice(self):
        self.runtime.set_active_user(None)
        sample = self.feed(100.)
        self.assertEqual(sample.status, "NEED_DATA")
        self.assertEqual(sample.reason, "USER_CALIBRATION_REQUIRED")

    def test_original_behavior_guard_requires_distinct_evidence_span(self):
        guard = self.runtime.guard
        fields = {"face_valid": 1, "window_valid": 1, "measurement_valid_current": 1,
                  "hand_detection_valid": 1, "phone_detection_valid": 1,
                  "ear_normalized_current": 0.5, "closure_s": 1., "mar_current": 0.02,
                  "perclos_2s": 0.4}
        probabilities = {"DROWSY": 0.8, "NORMAL": 0.2}
        self.assertEqual(guard.update(1., probabilities, fields)[0], "UNCERTAIN")
        self.assertEqual(guard.update(1.5, probabilities, fields)[0], "DROWSY")

    def test_hand_presence_is_weighted_by_elapsed_time(self):
        mp = types.ModuleType("mediapipe")
        hands = Mock()
        point = types.SimpleNamespace(x=0.1, y=0.1, z=0.)
        present = types.SimpleNamespace(multi_hand_landmarks=[types.SimpleNamespace(landmark=[point] * 21)],
                                        multi_handedness=[])
        absent = types.SimpleNamespace(multi_hand_landmarks=[], multi_handedness=[])
        hands.process.side_effect = [absent, present, absent]
        with patch.dict(sys.modules, {"mediapipe": mp}):
            observer = self.obs_module.HandPhoneObserver(hand_factory=lambda: hands, phone_factory=Mock)
        with patch.object(self.obs_module, "detect_phones", return_value=[]):
            observer.observe(self.rgb, 0.)
            observer.observe(self.rgb, 0.2)
            row = observer.observe(self.rgb, 1.2)
        self.assertAlmostEqual(row["fields"]["hand_presence_2s"], 1. / 1.2)
        self.assertEqual(row["fields"]["hand_present"], 0)
        observer.close()


if __name__ == "__main__":
    unittest.main()
