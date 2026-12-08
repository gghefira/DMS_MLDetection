"""Adapter for the supplied dms-ml-feature-schema-v7 runtime.

Feature math and behavior confirmation are executed by the original ml_lab
modules. No training videos, annotation registry, or production DB are read.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from ml_lab.calibration import EARCalibration, GENERIC_EAR_BASELINE, GENERIC_EAR_THRESHOLD
from ml_lab.features import EXTRACTOR_VERSION, TEMPORAL_VERSION, TemporalFeatureBuilder, extract_landmark_features
from ml_lab.prediction_state import stabilize
from ml_lab.v2_behavior_guard import behavior_guard
from ml_lab.v2_observation import HandPhoneObserver, V2_SCHEMA, assemble_v2_feature_row
from src.calibration.ratios import baseline_from_calibrated_threshold
from src.ml.bundle import ModelContractError
from src.ml.runtime import FeatureSample, RuntimeDecision

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSETS = PROJECT_ROOT / "models/assets/drowsyMLv2"


class DMSRuntime:
    feature_schema_version = V2_SCHEMA
    face_extractor_version = EXTRACTOR_VERSION
    temporal_version = TEMPORAL_VERSION

    def __init__(self, bundle, config, *, observer=None):
        self.bundle = bundle
        if (bundle.schema_version != V2_SCHEMA
                or bundle.report.get("face_extractor_version") != EXTRACTOR_VERSION
                or bundle.report.get("temporal_version") != TEMPORAL_VERSION):
            raise ModelContractError("This runtime does not support the model's extractor/schema version")
        assets = Path(config.get("assets_dir", DEFAULT_ASSETS))
        self.assets = assets if assets.is_absolute() else PROJECT_ROOT / assets
        manifest = json.loads((self.assets / "manifest.json").read_text(encoding="utf-8"))
        schema = json.loads((self.assets / "feature_schema.json").read_text(encoding="utf-8"))
        if (tuple(schema["full_feature_order"]) != bundle.feature_order
                or schema["feature_schema_version"] != V2_SCHEMA):
            raise ModelContractError("Runtime feature order differs from model export")
        self.base_features = schema["base_feature_order"]
        path = self.assets / "efficientdet_lite0_int8.tflite"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["object_detector_sha256"]:
            raise ModelContractError("Phone detector checksum mismatch")
        self.thresholds = bundle.report["decision_policy"]["thresholds"]
        guard_config = self.thresholds.get("behavior_guard")
        if guard_config and guard_config.get("version") != "evidence-v1":
            raise ModelContractError("Unsupported behavior guard version")
        self.guard = behavior_guard(self.thresholds, "ml_only")
        self.first_dt = float(config.get("initial_frame_dt_sec", 1.0 / 30.0))
        if not math.isfinite(self.first_dt) or not 0 < self.first_dt <= 0.5:
            raise ModelContractError("initial_frame_dt_sec must be in (0, 0.5]")
        self.allow_generic = bool(config.get("allow_generic_calibration", False))
        self.calibration = EARCalibration(None, None, GENERIC_EAR_BASELINE, GENERIC_EAR_THRESHOLD,
                                          "FALLBACK_GENERIC", "generic_threshold")
        self.calibrated = self.allow_generic
        self.observer = observer if observer is not None else HandPhoneObserver(
            model_path=path, phone_interval_s=float(manifest["phone_interval_s"]),
            cache_ttl_s=float(manifest["phone_cache_ttl_s"]), verify_phone_crop=False,
        )
        if getattr(self.observer, "detector", None) is None or getattr(self.observer, "hands", None) is None:
            self.observer.close()
            raise ModelContractError("Hand/phone detector unavailable: " + str(
                getattr(self.observer, "phone_model_error", None) or
                getattr(self.observer, "hand_model_error", None)))
        self.reset()

    def reset(self):
        calibration = self.calibration
        self.builder = TemporalFeatureBuilder(
            calibration.ear_threshold, calibration.ear_baseline,
            calibration.status, calibration.source, calibration.production_user_id,
        )
        self.origin = None
        self.previous_time = None
        self.frame_index = 0
        self.metrics = {}
        self.candidates = deque(
            maxlen=max(1, int(self.thresholds.get("stabilization_frames", 3))))
        if self.guard:
            self.guard.reset()
        # Preserve loaded resources, discard all observations from the previous stream.
        self.observer.last_phone_t = None
        self.observer.last_phones = []
        self.observer.last_phone_valid = False
        self.observer.last_crop_confirmed = None
        self.observer.last_handheld_phone = None
        self.observer.last_t = None
        self.observer.history.clear()

    def set_active_user(self, profile):
        if profile is None:
            self.calibration = EARCalibration(None, None, GENERIC_EAR_BASELINE, GENERIC_EAR_THRESHOLD,
                                              "FALLBACK_GENERIC", "generic_threshold")
            self.calibrated = self.allow_generic
        else:
            threshold = float(profile.ear_threshold)
            baseline = baseline_from_calibrated_threshold(threshold)
            self.calibration = EARCalibration(str(profile.user_id), profile.user_id, baseline, threshold,
                                              "PERSONAL", "production.users.ear_threshold")
            self.calibrated = True
        self.reset()

    def _not_ready(self, timestamp, label, reason):
        if self.guard:
            self.guard.reset(reason)
        self.candidates.clear()
        return FeatureSample(timestamp, status=label, reason=reason)

    def extract(self, observation):
        ts = observation.timestamp
        if not self.calibrated:
            return self._not_ready(ts, "NEED_DATA", "USER_CALIBRATION_REQUIRED")
        if self.origin is None:
            self.origin = ts
        t = ts - self.origin
        dt = self.first_dt if self.previous_time is None else min(0.5, t - self.previous_time)
        self.previous_time = t
        rgb = observation.frame_rgb
        height, width = rgb.shape[:2]
        faces = getattr(observation.face_result, "multi_face_landmarks", None)
        normalized = []
        raw = {"face_valid": 0, "pose_valid": 0}
        if faces:
            normalized = [[float(p.x), float(p.y)] for p in faces[0].landmark]
            pixels = np.asarray(normalized, dtype=np.float64) * [width, height]
            raw.update(face_valid=1, **extract_landmark_features(
                pixels, width, height, ear_baseline=self.calibration.ear_baseline))
        self.metrics.update(ear=raw.get("ear_mean"), mar=raw.get("mar"),
                            pitch=raw.get("pitch"), yaw=raw.get("yaw"), roll=raw.get("roll"))
        observed = self.observer.observe(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), t, normalized)
        row = self.builder.step(t, dt, raw, frame_id=self.frame_index)
        self.frame_index += 1
        if row:
            self.metrics.update(perclos=row["perclos_10s"], blink_count=row["blink_count_10s"])
        if not raw["face_valid"]:
            return self._not_ready(ts, "MONITORING_UNAVAILABLE", "NO_FACE")
        if not np.isfinite([raw.get("ear_mean", np.nan), raw.get("mar", np.nan)]).all():
            return self._not_ready(ts, "UNCERTAIN", "INVALID_MEASUREMENT")
        if observed["fields"]["hand_detection_valid"] != 1:
            return self._not_ready(ts, "UNCERTAIN", "HAND_OBSERVATION_UNAVAILABLE")
        if observed["fields"]["phone_detection_valid"] != 1:
            return self._not_ready(ts, "UNCERTAIN", "PHONE_OBSERVATION_UNAVAILABLE")
        if not row:
            # Only an emitted temporal row is a new classifier update.
            return FeatureSample(ts, status="NO_UPDATE", reason="BETWEEN_TEMPORAL_EMISSIONS")
        if row["window_valid"] != 1:
            return self._not_ready(ts, "NEED_DATA", "WINDOW_NOT_READY")
        combined = assemble_v2_feature_row(row, observed, self.base_features)
        values = combined["features"]
        return FeatureSample(ts, {name: values[name] for name in self.bundle.feature_order})

    def decide(self, *, prediction, sample):
        if self.guard:
            label, _, _, reason = self.guard.update(sample.timestamp, prediction.probabilities, sample.values)
        else:
            label, _, _ = stabilize(
                prediction.probabilities, self.candidates,
                float(self.thresholds.get("min_confidence", 0.55)),
                float(self.thresholds.get("min_margin", 0.10)), self.candidates.maxlen,
            )
            reason = "ACCEPTED" if label == prediction.label else "STABILIZING"
        return RuntimeDecision(label, reason)

    def close(self):
        self.observer.close()


def create_runtime(*, bundle, config):
    return DMSRuntime(bundle, config)
