"""Causal evidence gate shared by live and video inference for opt-in models."""
from __future__ import annotations

from math import isfinite


class BehaviorGuard:
    def __init__(self, config):
        self.config = dict(config)
        self.max_gap_s = float(config.get('max_gap_s', .75))
        self.last_time = None
        self.reset()

    def reset(self, reason='INVALID_MEASUREMENT'):
        self.candidate = None
        self.started_at = None
        self.updates = 0
        self.last_time = None
        self.last_state = 'UNCERTAIN'
        self.last_reason = reason

    @staticmethod
    def number(fields, name):
        try:
            value = float(fields.get(name))
            return value if isfinite(value) else None
        except (TypeError, ValueError):
            return None

    def update(self, time_s, probabilities, fields):
        time_s = float(time_s)
        if not isfinite(time_s) or (self.last_time is not None and time_s <= self.last_time):
            self.reset('INVALID_TIMESTAMP')
            return 'UNCERTAIN', None, None, self.last_reason
        if self.last_time is not None and time_s - self.last_time > self.max_gap_s:
            self.reset('PREDICTION_STALE')
        self.last_time = time_s
        reason = None
        if self.number(fields, 'face_valid') != 1:
            reason = 'NO_FACE'
        elif self.number(fields, 'window_valid') != 1:
            reason = 'WINDOW_NOT_READY'
        elif any(self.number(fields,k) != 1 for k in ('measurement_valid_current','hand_detection_valid','phone_detection_valid')):
            reason = 'INVALID_MEASUREMENT'
        if reason:
            self.reset(reason)
            state = 'MONITORING_UNAVAILABLE' if reason == 'NO_FACE' else 'NEED_DATA' if reason == 'WINDOW_NOT_READY' else 'UNCERTAIN'
            self.last_state = state
            return state, None, None, reason
        if (not probabilities or any(not isfinite(v) or not 0 <= v <= 1 for v in probabilities.values())):
            self.reset('INVALID_PROBABILITIES')
            return 'UNCERTAIN', None, None, self.last_reason
        ranked = sorted(probabilities.items(),key=lambda x:x[1],reverse=True)
        label, confidence = ranked[0]
        margin = confidence - (ranked[1][1] if len(ranked)>1 else 0)
        risk = label in ('DROWSY','DISTRACTION_LOOKING_AWAY')
        min_conf = self.config['risk_min_confidence'] if risk else self.config['min_confidence']
        min_margin = self.config['risk_min_margin'] if risk else self.config['min_margin']
        if label == 'NORMAL':
            min_conf = self.config.get('normal_min_confidence',min_conf)
            min_margin = self.config.get('normal_min_margin',min_margin)
        ear = self.number(fields,'ear_normalized_current')
        closure = self.number(fields,'closure_s')
        mouth = self.number(fields,'mar_current')
        perclos = self.number(fields,'perclos_2s')
        closure_supported = closure is not None and closure >= self.config['min_closure_s']
        history_supported = perclos is not None and self.config.get('min_perclos_2s',1.1) <= perclos <= 1
        eyes_closed = (ear is not None and 0 <= ear <= .75 and closure is not None
                       and (closure_supported or history_supported) and mouth is not None and 0 <= mouth < .1)
        if confidence < min_conf:
            reason = 'LOW_CONFIDENCE'
        elif margin < min_margin:
            reason = 'LOW_MARGIN'
        elif label == 'DROWSY' and not eyes_closed:
            reason = 'EYE_CLOSURE_NOT_CONFIRMED'
        elif label == 'DISTRACTION_LOOKING_AWAY':
            yaw = self.number(fields,'yaw_current')
            if self.number(fields,'pose_valid_current') != 1 or yaw is None:
                reason = 'POSE_UNAVAILABLE'
            elif abs(yaw) < self.config['min_abs_yaw_deg']:
                reason = 'HEAD_POSE_NOT_AWAY'
        elif label == 'NORMAL' and eyes_closed and closure >= 1.:
            reason = 'NORMAL_CONFLICTS_WITH_CLOSED_EYES'
        if reason:
            self.candidate = None; self.started_at = None; self.updates = 0
            self.last_state = 'UNCERTAIN'; self.last_reason = reason
            return self.last_state, float(confidence), float(margin), reason
        if self.candidate != label:
            self.candidate = label; self.started_at = time_s; self.updates = 1
        else:
            self.updates += 1
        span = self.config['risk_min_span_s'] if risk else self.config['min_span_s']
        updates = 2
        if label == 'NORMAL' and self.config.get('normal_immediate',False):
            span = 0.; updates = 1
        ready = self.updates >= updates and time_s - self.started_at + 1e-9 >= span
        # A continuous closure is already measured over multiple source frames.
        # Allow it to corroborate a fresh DROWSY prediction without waiting for
        # another sparse RF update. Never infer DROWSY from geometry alone.
        measured_closure = (label == 'DROWSY' and self.config.get('confirmed_closure_s') is not None
            and closure is not None and closure >= self.config['confirmed_closure_s']
            and ear is not None and 0 <= ear <= .5)
        ready = ready or measured_closure
        self.last_state = label if ready else 'UNCERTAIN'
        self.last_reason = 'MEASURED_CLOSURE_CONFIRMED' if measured_closure else 'ACCEPTED' if ready else 'STABILIZING_EVIDENCE'
        return self.last_state, float(confidence), float(margin), self.last_reason


def behavior_guard(thresholds, mode):
    config = thresholds.get('behavior_guard')
    return BehaviorGuard(config) if mode == 'ml_only' and config and config.get('version') == 'evidence-v1' else None
