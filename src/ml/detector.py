"""Coordinate ML predictions, original runtime decisions, and event episodes."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from src.ml.bundle import ModelContractError, Prediction
from src.ml.runtime import FeatureSample, Observation, RuntimeDecision, UNAVAILABLE_LABELS

log = logging.getLogger(__name__)
RISK_LABELS = frozenset({"DROWSY", "YAWN", "DISTRACTION_PHONE", "DISTRACTION_LOOKING_AWAY"})
COLORS = {"NORMAL": (0, 255, 0), "DROWSY": (0, 0, 255), "YAWN": (0, 255, 255),
          "DISTRACTION_PHONE": (0, 0, 255), "DISTRACTION_LOOKING_AWAY": (0, 165, 255)}


@dataclass(frozen=True)
class DetectionResult:
    label: str
    reason: str = ""
    prediction: Prediction | None = None

    @property
    def color(self):
        return COLORS.get(self.label, (128, 128, 128))

    @property
    def is_drowsy(self):
        return self.label == "DROWSY"

    @property
    def is_distracted(self):
        return self.label.startswith("DISTRACTION_")


class MLDetector:
    def __init__(self, predictor, runtime, logger=None, max_gap_sec=0.75):
        self.predictor = predictor
        self.runtime = runtime
        self.logger = logger
        self.max_gap_sec = float(max_gap_sec)
        if not math.isfinite(self.max_gap_sec) or self.max_gap_sec <= 0:
            raise ModelContractError("ML maximum observation gap must be positive")
        self.user = None
        self._last_ts = None
        self._episode_label = None
        self._episode_start = None
        self._episode_confidence = 0.0
        self._closed = False
        self._last_error = None
        self._last_result = DetectionResult("NEED_DATA", "Waiting for observations")
        self._last_prediction_ts = None

    @property
    def metrics(self):
        return getattr(self.runtime, "metrics", {})

    def step(self, observation: Observation) -> DetectionResult:
        try:
            ts = float(observation.timestamp)
            if not math.isfinite(ts):
                raise ModelContractError("Observation timestamp must be finite")
            if self._last_ts is not None:
                if ts <= self._last_ts:
                    self.runtime.reset()
                    raise ModelContractError("Observation timestamps must increase")
                if ts - self._last_ts > self.max_gap_sec:
                    self._end_episode(self._last_ts)
                    self.runtime.reset()
            self._last_ts = ts
            sample = self.runtime.extract(observation)
            if not isinstance(sample, FeatureSample) or sample.timestamp != ts:
                raise ModelContractError("Runtime must return a fresh FeatureSample for this observation")
            if sample.status == "NO_UPDATE":
                fresh = (self._last_prediction_ts is not None
                         and ts - self._last_prediction_ts <= self.max_gap_sec)
                unavailable = self._last_result.label in UNAVAILABLE_LABELS
                result = self._last_result if fresh or unavailable else DetectionResult("UNCERTAIN", "Waiting for a fresh prediction")
            elif sample.status != "READY":
                if sample.status not in UNAVAILABLE_LABELS:
                    raise ModelContractError(f"Unsupported feature status: {sample.status}")
                result = DetectionResult(sample.status, sample.reason)
                self._last_prediction_ts = None
            else:
                prediction = self.predictor.predict(sample.values)
                decision = self.runtime.decide(prediction=prediction, sample=sample)
                if not isinstance(decision, RuntimeDecision):
                    raise ModelContractError("Runtime must return RuntimeDecision")
                # Support rules may defer a prediction, never invent a behavior class.
                if decision.label != prediction.label and decision.label not in UNAVAILABLE_LABELS:
                    raise ModelContractError("Decision policy may confirm or defer the ML class only")
                result = DetectionResult(decision.label, decision.reason, prediction)
                self._last_prediction_ts = ts
            self._last_error = None
        except Exception as exc:
            if str(exc) != self._last_error:
                log.exception("ML monitoring unavailable: %s", exc)
                self._last_error = str(exc)
            self.runtime.reset()
            self._last_prediction_ts = None
            result = DetectionResult("MONITORING_UNAVAILABLE", "ML input or runtime unavailable")
        self._last_result = result
        if result.label != self._episode_label:
            self._end_episode(self._last_ts)
            if result.label in RISK_LABELS:
                self._episode_label = result.label
                self._episode_start = self._last_ts
                self._episode_confidence = result.prediction.confidence
                self._log_event(result.label, 0.0, observation.frame_rgb)
        return result

    def _log_event(self, event_type, duration, frame=None):
        if self.logger is None or self._episode_label is None:
            return
        label = self._episode_label
        detail = f"ML {label}; model={self.predictor.bundle.run_id}"
        self.logger.log_event(
            getattr(self.user, "user_id", 0), event_type, duration,
            self._episode_confidence, frame,
            alert_category="Distraction" if label.startswith("DISTRACTION_") else "Drowsiness",
            alert_detail=detail, severity="Low" if label == "YAWN" else "Medium",
        )

    def _end_episode(self, timestamp):
        if self._episode_label is not None:
            duration = max(0.0, float(timestamp or 0) - float(self._episode_start or 0))
            self._log_event(self._episode_label + "_END", duration)
        self._episode_label = None
        self._episode_start = None

    def set_active_user(self, profile):
        self._end_episode(self._last_ts)
        self._last_ts = None
        self._last_prediction_ts = None
        self._last_result = DetectionResult("NEED_DATA", "User changed")
        self.runtime.reset()
        self.user = profile
        self.runtime.set_active_user(profile)

    def invalidate(self):
        self._end_episode(self._last_ts)
        self._last_ts = None
        self._last_prediction_ts = None
        self._last_result = DetectionResult("MONITORING_UNAVAILABLE", "Observations interrupted")
        self.runtime.reset()

    def close(self):
        if not self._closed:
            self._closed = True
            try:
                self._end_episode(self._last_ts)
            finally:
                self.runtime.close()
