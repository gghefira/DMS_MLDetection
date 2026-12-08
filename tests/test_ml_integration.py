"""Contract and application-boundary checks; no hardware or external API calls."""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src.ml.bundle import ModelBundle, ModelContractError, Prediction, Predictor
from src.ml.bootstrap import build_detector
from src.ml.detector import DetectionResult, MLDetector
from src.ml.install import install_bundle
from src.ml.runtime import FeatureSample, Observation, RuntimeDecision, load_runtime


def write_bundle(root, run_id="run-1", model_bytes=b"fixture-not-executable"):
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "kind": "DMS_MODEL_BUNDLE", "run_id": run_id,
        "feature_schema_version": "test-schema", "feature_order": ["ear", "mar"],
        "classes": ["NORMAL", "DROWSY"],
    }
    report = {"run_id": run_id, "feature_schema_version": "test-schema",
              "features": ["ear", "mar"], "face_extractor_version": "test-face",
              "temporal_version": "test-temporal",
              "model_sha256": hashlib.sha256(model_bytes).hexdigest()}
    report_bytes = json.dumps(report).encode()
    manifest["files_sha256"] = {"model.joblib": report["model_sha256"],
                                 "report.json": hashlib.sha256(report_bytes).hexdigest()}
    (root / "model.joblib").write_bytes(model_bytes)
    (root / "report.json").write_bytes(report_bytes)
    (root / "export.json").write_text(json.dumps(manifest))
    return ModelBundle.read(root)


class FakeEstimator:
    n_features_in_ = 2
    feature_names_in_ = ["ear", "mar"]
    # Deliberately different from manifest order.
    classes_ = ["DROWSY", "NORMAL"]

    def predict_proba(self, frame):
        self.frame = frame
        return [[0.8, 0.2]]


class FakeRuntime:
    feature_schema_version = "test-schema"
    face_extractor_version = "test-face"
    temporal_version = "test-temporal"

    def __init__(self):
        self.reset = Mock()
        self.close = Mock()
        self.set_active_user = Mock()
        self.status = "READY"
        self.label = "DROWSY"

    def extract(self, observation):
        return FeatureSample(observation.timestamp, {"ear": 0.1, "mar": 0.2}, self.status)

    def decide(self, *, prediction, sample):
        return RuntimeDecision(self.label)


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.bundle = write_bundle(self.root / "source")

    def tearDown(self):
        self.temporary.cleanup()

    def test_supplied_export_integrity(self):
        active = Path(__file__).resolve().parents[1] / "models" / "active"
        bundle = ModelBundle.read(active)
        self.assertEqual(len(bundle.feature_order), 58)
        self.assertEqual(bundle.manifest["parameters"]["algorithm"], "extra_trees")

    def test_replacing_only_weights_is_rejected(self):
        (self.bundle.directory / "model.joblib").write_bytes(b"new-weights")
        with self.assertRaisesRegex(ModelContractError, "SHA-256"):
            ModelBundle.read(self.bundle.directory)

    def test_installer_preserves_previous_package_and_uses_new_metadata(self):
        active = self.root / "active"
        write_bundle(active, "previous")
        backup = install_bundle(self.bundle.directory, active)
        self.assertEqual(ModelBundle.read(active).run_id, "run-1")
        self.assertEqual(ModelBundle.read(backup).run_id, "previous")

    def test_invalid_update_does_not_touch_active_model(self):
        active = self.root / "active"
        write_bundle(active, "previous")
        (self.bundle.directory / "report.json").write_text("{}")
        with self.assertRaises(ModelContractError):
            install_bundle(self.bundle.directory, active)
        self.assertEqual(ModelBundle.read(active).run_id, "previous")

    def test_loader_supports_exported_dictionary_pipeline(self):
        artifact = {"pipeline": FakeEstimator(), "run_id": self.bundle.run_id,
                    "features": list(self.bundle.feature_order),
                    "feature_schema_version": self.bundle.schema_version}
        fake_joblib = types.SimpleNamespace(load=Mock(return_value=artifact))
        with patch.object(ModelBundle, "environment_errors", return_value=[]):
            with patch.dict(sys.modules, {"joblib": fake_joblib}):
                predictor = self.bundle.load_predictor()
        self.assertEqual(predictor.classes, ("DROWSY", "NORMAL"))

    def test_feature_and_probability_class_order_are_independent(self):
        estimator = FakeEstimator()
        predictor = Predictor(self.bundle, estimator)
        pandas = types.SimpleNamespace(DataFrame=lambda data, columns: (data, columns))
        with patch.dict(sys.modules, {"pandas": pandas}):
            result = predictor.predict({"mar": 0.7, "ear": 0.1})
        self.assertEqual(estimator.frame, ([[0.1, 0.7]], ("ear", "mar")))
        self.assertEqual(result.label, "DROWSY")
        self.assertAlmostEqual(result.margin, 0.6)

    def test_missing_feature_is_not_fabricated(self):
        predictor = Predictor(self.bundle, FakeEstimator())
        with self.assertRaisesRegex(ModelContractError, "missing"):
            predictor.ordered_values({"ear": 0.1})

    def test_explicit_nan_reaches_imputer_but_infinity_is_rejected(self):
        predictor = Predictor(self.bundle, FakeEstimator())
        self.assertTrue(math.isnan(predictor.ordered_values({"ear": float("nan"), "mar": 0})[0]))
        with self.assertRaises(ModelContractError):
            predictor.ordered_values({"ear": float("inf"), "mar": 0})

    def test_named_feature_order_mismatch_is_rejected(self):
        estimator = FakeEstimator()
        estimator.feature_names_in_ = ["mar", "ear"]
        with self.assertRaisesRegex(ModelContractError, "order"):
            Predictor(self.bundle, estimator)

    def test_probability_validation(self):
        estimator = FakeEstimator()
        estimator.predict_proba = lambda frame: [[float("nan"), 1.0]]
        predictor = Predictor(self.bundle, estimator)
        with patch.dict(sys.modules, {"pandas": types.SimpleNamespace(DataFrame=Mock())}):
            with self.assertRaisesRegex(ModelContractError, "probabilities"):
                predictor.predict({"ear": 0, "mar": 0})

    def test_runtime_extractor_version_mismatch_is_rejected(self):
        runtime = FakeRuntime()
        runtime.face_extractor_version = "different-formula"
        module = types.SimpleNamespace(create_runtime=lambda **kwargs: runtime)
        with patch.dict(sys.modules, {"test_runtime": module}):
            with self.assertRaisesRegex(ModelContractError, "face_extractor_version"):
                load_runtime("test_runtime:create_runtime", self.bundle, {})
        runtime.close.assert_called_once()

    def test_runtime_is_required(self):
        with self.assertRaisesRegex(ModelContractError, "runtime is not configured"):
            load_runtime(None, self.bundle, {})

    def test_incomplete_runtime_blocks_backend_before_model_deserialization(self):
        config = {"ml": {"backend": "ml", "model_dir": str(self.bundle.directory)}}
        with patch.dict("os.environ", {}, clear=True):
            with patch.object(ModelBundle, "load_predictor") as load:
                with self.assertRaisesRegex(ModelContractError, "runtime is not configured"):
                    build_detector(config)
                load.assert_not_called()

    def test_legacy_mode_is_an_explicit_choice(self):
        with patch.dict("os.environ", {"DS_DETECTION_BACKEND": "threshold"}):
            self.assertIsNone(build_detector({"ml": {"backend": "ml"}}))


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.runtime = FakeRuntime()
        self.logger = Mock()
        self.predictor = Mock()
        self.predictor.bundle.run_id = "model-1"
        self.predictor.predict.return_value = Prediction("DROWSY", 0.8, 0.6, {"DROWSY": 0.8, "NORMAL": 0.2})
        self.detector = MLDetector(self.predictor, self.runtime, self.logger)

    def observation(self, timestamp=1.0):
        return Observation(timestamp, None, None, [])

    def test_risk_event_is_emitted_once_and_ends_with_elapsed_duration(self):
        self.detector.step(self.observation(1.0))
        self.detector.step(self.observation(1.1))
        self.assertEqual(self.logger.log_event.call_count, 1)
        self.runtime.label = "NORMAL"
        self.predictor.predict.return_value = Prediction("NORMAL", 0.9, 0.8, {"NORMAL": 0.9, "DROWSY": 0.1})
        self.detector.step(self.observation(1.4))
        calls = self.logger.log_event.call_args_list
        self.assertEqual(calls[1].args[1], "DROWSY_END")
        self.assertAlmostEqual(calls[1].args[2], 0.4)
        self.assertIn("model-1", calls[0].kwargs["alert_detail"])

    def test_need_data_is_preserved_and_inference_is_skipped(self):
        self.runtime.status = "NEED_DATA"
        result = self.detector.step(self.observation())
        self.assertEqual(result.label, "NEED_DATA")
        self.predictor.predict.assert_not_called()
        self.logger.log_event.assert_not_called()

    def test_uncertain_does_not_trigger_risk_or_normal(self):
        self.runtime.label = "UNCERTAIN"
        result = self.detector.step(self.observation())
        self.assertFalse(result.is_drowsy)
        self.assertFalse(result.is_distracted)
        self.assertEqual(result.label, "UNCERTAIN")
        self.logger.log_event.assert_not_called()

    def test_inference_failure_is_monitoring_unavailable(self):
        self.predictor.predict.side_effect = ValueError("bad input")
        with self.assertLogs("src.ml.detector", level="ERROR"):
            result = self.detector.step(self.observation())
        self.assertEqual(result.label, "MONITORING_UNAVAILABLE")
        self.logger.log_event.assert_not_called()

    def test_guard_cannot_invent_a_different_behavior(self):
        self.runtime.label = "NORMAL"
        with self.assertLogs("src.ml.detector", level="ERROR"):
            result = self.detector.step(self.observation())
        self.assertEqual(result.label, "MONITORING_UNAVAILABLE")

    def test_gap_and_user_change_reset_temporal_state(self):
        self.detector.step(self.observation(1.0))
        self.detector.step(self.observation(3.0))
        self.runtime.reset.assert_called_once()
        user = types.SimpleNamespace(user_id=5)
        self.detector.set_active_user(user)
        self.assertEqual(self.runtime.reset.call_count, 2)
        self.runtime.set_active_user.assert_called_once_with(user)
        self.assertIsNone(self.detector._last_ts)

    def test_cached_features_with_old_timestamp_are_rejected(self):
        self.runtime.extract = lambda observation: FeatureSample(observation.timestamp - 1, {"ear": 0, "mar": 0})
        with self.assertLogs("src.ml.detector", level="ERROR"):
            result = self.detector.step(self.observation())
        self.assertEqual(result.label, "MONITORING_UNAVAILABLE")
        self.predictor.predict.assert_not_called()

    def test_close_is_idempotent(self):
        self.detector.close()
        self.detector.close()
        self.runtime.close.assert_called_once()

    def test_duplicate_timestamp_cannot_confirm_a_new_sample(self):
        self.detector.step(self.observation(1.0))
        with self.assertLogs("src.ml.detector", level="ERROR"):
            result = self.detector.step(self.observation(1.0))
        self.assertEqual(result.label, "MONITORING_UNAVAILABLE")
        self.assertEqual(self.predictor.predict.call_count, 1)

    def test_between_emissions_does_not_cast_a_new_prediction_vote(self):
        first = self.detector.step(self.observation(1.0))
        self.runtime.status = "NO_UPDATE"
        held = self.detector.step(self.observation(1.2))
        self.assertEqual(held.label, first.label)
        self.assertEqual(self.predictor.predict.call_count, 1)
        self.assertEqual(self.logger.log_event.call_count, 1)

    def test_cached_risk_expires_even_if_camera_frames_keep_arriving(self):
        self.detector.step(self.observation(1.0))
        self.runtime.status = "NO_UPDATE"
        for t in (1.2, 1.4, 1.6):
            self.detector.step(self.observation(t))
        result = self.detector.step(self.observation(1.8))
        self.assertEqual(result.label, "UNCERTAIN")
        self.assertFalse(result.is_drowsy)
        self.assertEqual(self.predictor.predict.call_count, 1)

    def test_invalid_measurement_cannot_revive_cached_risk(self):
        self.detector.step(self.observation(1.0))
        self.runtime.status = "UNCERTAIN"
        self.detector.step(self.observation(1.1))
        self.runtime.status = "NO_UPDATE"
        result = self.detector.step(self.observation(1.2))
        self.assertEqual(result.label, "UNCERTAIN")

    def test_warmup_status_is_held_between_emissions(self):
        self.runtime.status = "NEED_DATA"
        self.detector.step(self.observation(1.0))
        self.runtime.status = "NO_UPDATE"
        result = self.detector.step(self.observation(1.1))
        self.assertEqual(result.label, "NEED_DATA")


class ApplicationBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Replace only dependency surfaces; execute the real DetectionLoop methods.
        dependencies = {
            "src.calibration.main_calibrator": ["EARCalibrator"],
            "src.status.distraction.detector": ["DistractionDetector"],
            "src.status.drowsiness.detector": ["DrowsinessDetector"],
            "src.status.expression": ["MouthExpressionClassifier"],
            "src.mediapipe.hand": ["HandsModel"],
            "src.mediapipe.head_pose": ["HeadPoseEstimator"],
            "src.mediapipe.face_mesh": ["FaceMeshModel"],
            "src.utils.ui.visualization": ["Visualizer"],
            "src.infrastructure.hardware.buzzer": ["Buzzer"],
        }
        modules = {"cv2": types.ModuleType("cv2")}
        for name, exports in dependencies.items():
            module = types.ModuleType(name)
            for attr in exports:
                setattr(module, attr, Mock())
            modules[name] = module
        with patch.dict(sys.modules, modules):
            cls.loop_class = importlib.import_module("src.app.detection_loop").DetectionLoop

    def make_loop(self):
        loop = self.loop_class.__new__(self.loop_class)
        loop.ml_detector = Mock()
        loop.ml_detector.step.return_value = DetectionResult("UNCERTAIN")
        loop.ml_detector.metrics = {}
        loop._ml_next_buzz_at = 0
        loop.user = None
        loop.buzzer = Mock()
        loop.visualizer = Mock()
        loop._buzz_drowsy = Mock()
        loop._buzz_distraction = Mock()
        return loop

    def test_uncertain_stops_buzzer_and_reaches_hud_unchanged(self):
        loop = self.make_loop()
        loop._run_ml_detection(None, None, None, [], None, 10)
        loop.buzzer.off.assert_called_once()
        loop._buzz_drowsy.assert_not_called()
        loop._buzz_distraction.assert_not_called()
        self.assertEqual(loop.visualizer.draw_detection_hud.call_args.args[2], "UNCERTAIN")

    def test_no_face_still_reaches_ml_runtime(self):
        loop = self.make_loop()
        loop.frame_processor = Mock()
        loop.frame_processor.extract.return_value = None
        loop.current_mode = "DETECTING"
        loop._no_face_frames = 0
        loop._lost_face_frames_threshold = 15
        loop.distraction_detector = None
        loop.detection(None, None, None, [], 10)
        loop.ml_detector.step.assert_called_once()

    def test_capture_timestamp_is_preserved_through_processing(self):
        loop = self.make_loop()
        loop._run_ml_detection(None, None, None, [], None, 10, timestamp=12.5)
        self.assertEqual(loop.ml_detector.step.call_args.args[0].timestamp, 12.5)

    def test_ml_mode_bypasses_legacy_decision_aggregator(self):
        loop = self.make_loop()
        features = types.SimpleNamespace(avg_ear=0.2, mar=0.1, pitch=0, yaw=0, roll=0)
        loop.frame_processor = Mock()
        loop.frame_processor.extract.return_value = features
        loop.distraction_detector = None
        loop.current_mode = "DETECTING"
        loop._run_detectors = Mock(side_effect=AssertionError("Legacy detector was called"))
        loop.detection(None, None, types.SimpleNamespace(multi_face_landmarks=[object()]), [], 10)
        loop.ml_detector.step.assert_called_once()
        loop._run_detectors.assert_not_called()
        loop.frame_processor.extract.assert_not_called()


if __name__ == "__main__":
    unittest.main()
