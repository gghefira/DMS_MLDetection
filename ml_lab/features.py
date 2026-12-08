"""MediaPipe Face Mesh 478 landmark, EAR, MAR, iris, head pose, temporal causal features.

Seluruh analisis offline. Tidak memakai kamera / DB production / FaceNet.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .calibration import (
    EARCalibration, GENERIC_EAR_BASELINE, GENERIC_EAR_THRESHOLD,
    get_driver_calibration,
)
from .storage import CACHE, get_video, initialize

EXTRACTOR_VERSION = 'face478-ear-mar-iris-relative-ypr-personal-ear-pnp-fallback-v5'
# The pose solver has changed. Version its raw and temporal caches so existing
# training snapshots and saved model replays remain untouched.
RAW_FEATURE_SCHEMA_VERSION = 'dms-ml-feature-schema-v5-personal-ear'
TEMPORAL_VERSION = 'causal-10s-plus-short-mar-ear-v7'
FEATURE_SCHEMA_VERSION = 'dms-ml-feature-schema-v6-short-mar-ear'
MAR_OPEN_THRESHOLD = 0.10  # Geometric lip gap / mouth width; not a YAWN classifier.
CALIBRATION_METADATA_COLUMNS = {
    'ear_baseline', 'ear_threshold', 'calibration_status',
    'calibration_source', 'production_user_id', 'feature_schema_version',
}
LEFT_EYE = (263, 387, 385, 362, 380, 373)
RIGHT_EYE = (33, 160, 158, 133, 153, 144)


def lateral_pose_magnitude(rows: pd.DataFrame) -> pd.DataFrame:
    """Share evidence for a sideways turn or tilt to either side of the camera."""
    columns = ['yaw_current', 'yaw_mean_10s', 'roll_current', 'roll_mean_10s']
    result = rows.copy()
    result[columns] = result[columns].abs()
    return result


def _distance(pts, a, b):
    return float(np.linalg.norm(pts[a] - pts[b]))


def eye_aspect_ratio(pts, ids):
    a, b, c, d, e, f = ids
    den = 2.0 * _distance(pts, a, d)
    return (_distance(pts, b, f) + _distance(pts, c, e)) / den if den > 1e-6 else float('nan')


def _iris_x(pts, iris, corner1, corner2):
    if len(pts) <= iris:
        return float('nan')
    axis = pts[corner2] - pts[corner1]
    den = np.dot(axis, axis)
    return float(np.dot(pts[iris] - pts[corner1], axis) / den) if den > 1e-9 else float('nan')


def circular_mean_deg(values):
    """Circular mean in degrees, avoiding false zero means across +/-180."""
    angles = np.deg2rad(np.asarray(values, dtype=float))
    angles = angles[np.isfinite(angles)]
    if not len(angles):
        return float('nan')
    mean = np.arctan2(np.sin(angles).mean(), np.cos(angles).mean())
    return float(np.rad2deg(mean))


def circular_std_deg(values):
    """Circular standard deviation in degrees."""
    angles = np.deg2rad(np.asarray(values, dtype=float))
    angles = angles[np.isfinite(angles)]
    if not len(angles):
        return float('nan')
    resultant = np.hypot(np.sin(angles).mean(), np.cos(angles).mean())
    if resultant <= 1e-12:
        return 180.0
    return float(np.rad2deg(np.sqrt(max(0.0, -2.0 * np.log(min(1.0, resultant))))))


def head_pose_detailed(pts, width, height):
    """Head-relative pose and quality diagnostics; never returns a stale pose.

    MediaPipe face coordinates are upside-down/reversed relative to OpenCV camera
    axes. Remove that fixed neutral orientation before decomposing the rotation,
    so a forward-facing synthetic face is approximately (0, 0, 0).
    """
    ids = [1, 152, 33, 263, 61, 291]
    model = np.array([(0, 0, 0), (0, -63.6, -12.5), (-43.3, 32.7, -26),
                      (43.3, 32.7, -26), (-28.9, -28.9, -24.1), (28.9, -28.9, -24.1)], dtype=np.float64)
    invalid = [float('nan')] * 4
    diagnostic = {'pose_solver': None, 'pose_failure_reason': None,
                  'pose_primary_reprojection_px': float('nan'),
                  'pose_reprojection_limit_px': float('nan')}
    points = np.asarray(pts, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) <= max(ids)
            or not np.isfinite(points[ids]).all() or width <= 0 or height <= 0):
        diagnostic['pose_failure_reason'] = 'INVALID_LANDMARK_GEOMETRY'
        return invalid, 0, diagnostic
    image = np.array(points[ids], dtype=np.float64)
    face_span = float(np.linalg.norm(image[2] - image[3]))
    if not np.isfinite(face_span) or face_span <= 1e-6:
        diagnostic['pose_failure_reason'] = 'INVALID_EYE_SPAN'
        return invalid, 0, diagnostic
    # Keep the camera approximation used by the trained feature pipeline.
    camera = np.array([[width, 0, width/2], [0, width, height/2], [0, 0, 1]], dtype=np.float64)
    max_error = max(4.0, face_span * 0.20)
    diagnostic['pose_reprojection_limit_px'] = max_error
    distortion = np.zeros((4, 1))

    def candidate(flag, *, guess=None):
        try:
            options = {'flags': flag}
            if guess is not None:
                options.update(rvec=guess[0], tvec=guess[1], useExtrinsicGuess=True)
            success, rvec, tvec = cv2.solvePnP(model, image, camera, distortion, **options)
            if not success:
                return None, 'PNP_SOLVE_FAILED'
            projected, _ = cv2.projectPoints(model, rvec, tvec, camera, distortion)
            err = float(np.linalg.norm(projected.reshape(-1, 2) - image, axis=1).mean())
            depth = float(tvec.reshape(-1)[2])
            if not np.isfinite([err, depth]).all():
                return None, 'NONFINITE_PNP_RESULT'
            return (rvec, tvec, err, depth), None
        except (cv2.error, ValueError):
            return None, 'PNP_EXCEPTION'

    primary, primary_error = candidate(cv2.SOLVEPNP_ITERATIVE)
    if primary is not None:
        diagnostic['pose_primary_reprojection_px'] = primary[2]
    selected = primary if primary is not None and primary[2] <= max_error else None
    if selected is not None:
        diagnostic['pose_solver'] = 'ITERATIVE'
    else:
        # Iterative PnP can converge to a high-error behind-camera branch on
        # profile faces. EPNP supplies an independent positive-depth seed.
        fallback, fallback_error = candidate(cv2.SOLVEPNP_EPNP)
        if fallback is not None and fallback[3] > 0:
            refined, _ = candidate(cv2.SOLVEPNP_ITERATIVE, guess=fallback[:2])
            if refined is not None and refined[3] > 0 and refined[2] < fallback[2]:
                fallback = refined
            if fallback[2] <= max_error:
                selected = fallback
                diagnostic['pose_solver'] = 'EPNP_FALLBACK'
        if selected is None:
            diagnostic['pose_failure_reason'] = (
                'REPROJECTION_EXCEEDED_LIMIT' if primary is not None else
                primary_error or fallback_error or 'PNP_UNAVAILABLE')
            return invalid, 0, diagnostic
    try:
        rvec, _, err, _ = selected
        neutral = np.diag([1.0, -1.0, -1.0])
        rot, _ = cv2.Rodrigues(rvec)
        relative = rot @ neutral.T
        pitch = np.arctan2(relative[2, 1], relative[2, 2])
        yaw = np.arctan2(-relative[2, 0], np.hypot(relative[0, 0], relative[1, 0]))
        roll = np.arctan2(relative[1, 0], relative[0, 0])
        angles = np.rad2deg([pitch, yaw, roll])
        if not np.isfinite(angles).all():
            diagnostic['pose_failure_reason'] = 'NONFINITE_POSE_ANGLES'
            return invalid, 0, diagnostic
        return [float(angles[0]), float(angles[1]), float(angles[2]), err], 1, diagnostic
    except (cv2.error, ValueError):
        diagnostic['pose_failure_reason'] = 'POSE_DECOMPOSITION_FAILED'
        return invalid, 0, diagnostic


def head_pose(pts, width, height):
    """Compatibility wrapper for existing callers and the 58-feature schema."""
    pose, valid, _ = head_pose_detailed(pts, width, height)
    return pose, valid


def extract_landmark_features(pts, width, height, ear_baseline=GENERIC_EAR_BASELINE):
    """Shared raw-frame preprocessing for saved video and webcam inference."""
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 468:
        raise ValueError('Face Mesh harus memiliki minimal 468 landmark 2D.')
    left = eye_aspect_ratio(pts, LEFT_EYE)
    right = eye_aspect_ratio(pts, RIGHT_EYE)
    mouth_width = _distance(pts, 61, 291)
    mar = _distance(pts, 13, 14) / mouth_width if mouth_width > 1e-6 else float('nan')
    pose, pose_valid, pose_diagnostic = head_pose_detailed(pts, width, height)
    ear_values = np.asarray([left, right], dtype=float)
    ear_mean = float(np.nanmean(ear_values)) if np.isfinite(ear_values).any() else float('nan')
    try:
        baseline = float(ear_baseline)
    except (TypeError, ValueError):
        baseline = GENERIC_EAR_BASELINE
    normalized = ear_mean / baseline if np.isfinite(ear_mean) and np.isfinite(baseline) and baseline > 1e-6 else float('nan')
    return {
        'ear_left': left,
        'ear_right': right,
        'ear_mean': ear_mean,
        'ear_normalized': normalized,
        'mar': mar,
        'pitch': pose[0],
        'yaw': pose[1],
        'roll': pose[2],
        'pose_reprojection_px': pose[3],
        'pose_valid': int(pose_valid),
        **pose_diagnostic,
        'iris_left_x': _iris_x(pts, 473, 362, 263),
        'iris_right_x': _iris_x(pts, 468, 33, 133),
        'iris_available': int(len(pts) >= 478),
    }


def extract_video(video_id: str, force: bool = False,
                  calibration: EARCalibration | None = None):
    initialize()
    video = get_video(video_id)
    if calibration is None:
        from . import storage
        calibration = get_driver_calibration(storage.ROOT.parent, video.get('driver_id'))
    calibration_key = {
        'driver_id': calibration.driver_id,
        'production_user_id': calibration.production_user_id,
        'ear_baseline': calibration.ear_baseline,
        'ear_threshold': calibration.ear_threshold,
        'status': calibration.status,
        'source': calibration.source,
    }
    version_tag = hashlib.sha256(
        json.dumps([EXTRACTOR_VERSION, calibration_key], sort_keys=True).encode()
    ).hexdigest()[:10]
    path = CACHE / f'{video_id}_landmarks_{version_tag}.csv.gz'
    meta_path = CACHE / f'{video_id}_landmarks_{version_tag}.meta.json'
    key = {'sha256': video['sha256'], 'version': EXTRACTOR_VERSION,
           'feature_schema_version': RAW_FEATURE_SCHEMA_VERSION,
           'fps': video['fps'], 'calibration': calibration_key}
    if not force and path.is_file() and meta_path.is_file():
        if json.loads(meta_path.read_text(encoding='utf-8')) == key:
            print(f'[CACHE HIT] Landmark {video_id}')
            return path
    try:
        import mediapipe as mp
        mesh_api = mp.solutions.face_mesh
    except (ImportError, AttributeError) as e:
        raise RuntimeError('MediaPipe FaceMesh (mp.solutions.face_mesh) belum tersedia. Gunakan Python 3.11 dan requirements.txt.') from e
    cap = cv2.VideoCapture(video['path'])
    if not cap.isOpened():
        raise RuntimeError(f'Gagal membuka video: {video["path"]}')
    fps = float(video['fps'])
    rows = []
    try:
        with mesh_api.FaceMesh(static_image_mode=False, max_num_faces=1,
                               refine_landmarks=True, min_detection_confidence=0.5,
                               min_tracking_confidence=0.5) as model:
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                result = model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                row = {'frame_id': idx, 'time_s': idx/fps, 'face_valid': 0,
                       'ear_left': np.nan, 'ear_right': np.nan, 'ear_mean': np.nan,
                       'ear_normalized': np.nan,
                       'ear_baseline': calibration.ear_baseline,
                       'ear_threshold': calibration.ear_threshold,
                       'calibration_status': calibration.status,
                       'calibration_source': calibration.source,
                       'production_user_id': calibration.production_user_id,
                       'feature_schema_version': RAW_FEATURE_SCHEMA_VERSION,
                       'mar': np.nan, 'pitch': np.nan, 'yaw': np.nan, 'roll': np.nan,
                       'pose_reprojection_px': np.nan, 'pose_valid': 0,
                       'iris_left_x': np.nan, 'iris_right_x': np.nan, 'iris_available': 0}
                if result.multi_face_landmarks:
                    landmarks = result.multi_face_landmarks[0].landmark
                    pts = np.array([(p.x*w, p.y*h) for p in landmarks], dtype=np.float64)
                    row.update(face_valid=1, **extract_landmark_features(
                        pts, w, h, ear_baseline=calibration.ear_baseline))
                rows.append(row)
                idx += 1
                if idx % 500 == 0:
                    print(f'  Ekstraksi {video_id}: {idx} frame ...', flush=True)
    finally:
        cap.release()
    if not rows:
        raise ValueError('Video tidak menghasilkan frame yang terbaca')
    df = pd.DataFrame(rows)
    tmp = path.with_suffix(path.suffix+'.tmp')
    df.to_csv(tmp, index=False, compression='gzip')
    tmp.replace(path)
    meta_path.write_text(json.dumps(key, indent=2), encoding='utf-8')
    print(f'[OK] {len(df)} frame diekstraksi → {path}')
    return path


def _mean(values):
    values = np.asarray(values, dtype=float)
    vals = values[np.isfinite(values)]
    return float(vals.mean()) if len(vals) else np.nan


def _std(values):
    values = np.asarray(values, dtype=float)
    vals = values[np.isfinite(values)]
    return float(vals.std()) if len(vals) else np.nan


class TemporalFeatureBuilder:
    """Shared causal features for video timestamps and live monotonic timestamps.

    ``dt`` is elapsed sample time (capped at 0.5 s); a larger gap breaks eye and
    mouth streaks. Statistics use all available history up to each horizon,
    with explicit age/valid-ratio fields. Only the 10 s readiness gate needs
    2 s of history; a short event does not need to fill a 10 s window.
    """

    def __init__(self, ear_threshold: float, ear_baseline: float,
                 calibration_status: str='FALLBACK_GENERIC',
                 calibration_source: str='generic_threshold',
                 production_user_id: int | None=None):
        self.threshold = float(ear_threshold)
        self.baseline = float(ear_baseline)
        if not (0.01 < self.threshold < 0.6 and 0.06 < self.baseline < 0.60):
            raise ValueError('EAR threshold/baseline tidak valid')
        self.calibration_status = calibration_status
        self.calibration_source = calibration_source
        self.production_user_id = production_user_id
        self.window: deque[dict] = deque()
        self.blinks: deque[float] = deque()
        self.previous_time: float | None = None
        self.last_emit = -1.0
        self.closed_start: float | None = None
        self.mouth_open_start: float | None = None
        self.was_closed = False

    def step(self, t: float, dt: float, raw: dict, frame_id: int | None=None) -> dict:
        t, dt = float(t), float(dt)
        if not np.isfinite(t) or not np.isfinite(dt) or t < 0 or dt <= 0:
            raise ValueError('Timestamp/dt fitur temporal tidak valid')
        if self.previous_time is not None:
            if t <= self.previous_time:
                raise ValueError('Timestamp frame harus naik')
            if t - self.previous_time > 0.5:
                self.closed_start = None
                self.mouth_open_start = None
                self.was_closed = False
        self.previous_time = t
        dt = min(0.5, dt)
        ear = float(raw.get('ear_mean', np.nan))
        mar = float(raw.get('mar', np.nan))
        valid = bool(raw.get('face_valid')) and np.isfinite(ear)
        mar_valid = valid and np.isfinite(mar)
        pose = [float(raw.get(key, np.nan)) for key in ('pitch', 'yaw', 'roll')]
        pose_valid = valid and bool(raw.get('pose_valid', np.isfinite(pose).all())) and np.isfinite(pose).all()

        closed = valid and ear < self.threshold
        if closed and not self.was_closed:
            self.closed_start = t
        if not closed and self.was_closed and self.closed_start is not None:
            duration = t - self.closed_start
            if 0.05 <= duration <= 0.5:
                self.blinks.append(t)
            self.closed_start = None
        self.was_closed = closed
        closure_s = t - self.closed_start + dt if closed and self.closed_start is not None else 0.0
        opened = mar_valid and mar >= MAR_OPEN_THRESHOLD
        if opened and self.mouth_open_start is None:
            self.mouth_open_start = t
        if not opened:
            self.mouth_open_start = None
        mouth_open_s = t - self.mouth_open_start + dt if opened else 0.0
        sample = {
            'time': t, 'dt': dt, 'valid': valid, 'mar_valid': mar_valid,
            'sustained_closed': bool(closed and closure_s >= 0.15),
            'mouth_open': opened, 'ear': ear,
            'ear_normalized': ear / self.baseline if valid else np.nan,
            'mar': mar, 'pitch': pose[0] if pose_valid else np.nan,
            'yaw': pose[1] if pose_valid else np.nan,
            'roll': pose[2] if pose_valid else np.nan,
            'iris_left': float(raw.get('iris_left_x', np.nan)),
            'iris_right': float(raw.get('iris_right_x', np.nan)),
        }
        self.window.append(sample)
        while self.window and self.window[0]['time'] <= t - 10.0:
            self.window.popleft()
        while self.blinks and self.blinks[0] <= t - 10.0:
            self.blinks.popleft()
        if self.last_emit >= 0 and t - self.last_emit < 0.5 - 0.25*dt:
            return {}
        self.last_emit = t

        long = [item for item in self.window if item['valid']]
        short_2s = [item for item in self.window if item['time'] > t - 2.0]
        short_05s = [item for item in short_2s if item['time'] > t - 0.5]
        # Span starts at the first sample actually present in each horizon.
        # This exposes incomplete history after a long camera/network gap.
        age_10s = min(10.0, t - self.window[0]['time'] + self.window[0]['dt'])
        age_2s = min(2.0, t - short_2s[0]['time'] + short_2s[0]['dt'])
        age_05s = min(0.5, t - short_05s[0]['time'] + short_05s[0]['dt'])
        valid_time_10s = sum(item['dt'] for item in long)
        ratio_10s = min(1.0, valid_time_10s / age_10s) if age_10s else 0.0
        eligible = age_10s >= 2.0 and ratio_10s >= 0.60

        def values(items, key):
            return [item[key] for item in items]

        def ratio(items, age, condition):
            return min(1.0, sum(item['dt'] for item in items if condition(item)) / age) if age else 0.0

        def perclos(items):
            valid_items = [item for item in items if item['valid']]
            weight = sum(item['dt'] for item in valid_items)
            return (sum(item['dt'] for item in valid_items if item['sustained_closed']) / weight
                    if weight else np.nan)

        mouths_05s = [item for item in short_05s if item['mar_valid']]
        mouths_2s = [item for item in short_2s if item['mar_valid']]
        mouth_time_2s = sum(item['dt'] for item in mouths_2s)
        ears_2s = [item for item in short_2s if item['valid']]
        result = {
            'time_s': t, 'window_start_s': float(self.window[0]['time']),
            'valid_ratio_10s': ratio_10s, 'window_valid': int(eligible),
            'ear_current': ear if valid else np.nan,
            'ear_mean_10s': _mean(values(long, 'ear')),
            'ear_std_10s': _std(values(long, 'ear')),
            'ear_min_10s': min(values(long, 'ear')) if long else np.nan,
            'ear_mean_2s': _mean(values(ears_2s, 'ear')),
            'ear_min_2s': min(values(ears_2s, 'ear')) if ears_2s else np.nan,
            'ear_normalized_current': sample['ear_normalized'],
            'ear_normalized_mean_10s': _mean(values(long, 'ear_normalized')),
            'ear_normalized_std_10s': _std(values(long, 'ear_normalized')),
            'ear_normalized_min_10s': (min(values(long, 'ear_normalized')) if long else np.nan),
            'ear_baseline': self.baseline, 'ear_threshold': self.threshold,
            'calibration_status': self.calibration_status,
            'calibration_source': self.calibration_source,
            'production_user_id': self.production_user_id,
            'feature_schema_version': FEATURE_SCHEMA_VERSION,
            'mar_current': mar if mar_valid else np.nan,
            'measurement_valid_current': int(valid and mar_valid),
            'mar_mean_0p5s': _mean(values(mouths_05s, 'mar')),
            'mar_max_0p5s': max(values(mouths_05s, 'mar')) if mouths_05s else np.nan,
            'mar_mean_2s': _mean(values(mouths_2s, 'mar')),
            'mar_max_2s': max(values(mouths_2s, 'mar')) if mouths_2s else np.nan,
            'mar_std_2s': _std(values(mouths_2s, 'mar')),
            'mar_history_0p5s': age_05s, 'mar_history_2s': age_2s,
            'mar_valid_ratio_0p5s': ratio(short_05s, age_05s, lambda item: item['mar_valid']),
            'mar_valid_ratio_2s': ratio(short_2s, age_2s, lambda item: item['mar_valid']),
            'mar_open_duration_s': mouth_open_s,
            'mar_open_fraction_2s': (sum(item['dt'] for item in mouths_2s if item['mouth_open'])
                                     / mouth_time_2s if mouth_time_2s else np.nan),
            'mar_mean_10s': _mean(values(long, 'mar')),
            'mar_std_10s': _std(values(long, 'mar')),
            'pitch_current': pose[0] if pose_valid else np.nan,
            'yaw_current': pose[1] if pose_valid else np.nan,
            'roll_current': pose[2] if pose_valid else np.nan,
            'pose_valid_current': int(pose_valid),
            # Diagnostic metadata; excluded from the fixed model feature order.
            'pose_solver': raw.get('pose_solver'),
            'pose_failure_reason': raw.get('pose_failure_reason'),
            'pose_reprojection_px': raw.get('pose_reprojection_px', np.nan),
            'pose_primary_reprojection_px': raw.get('pose_primary_reprojection_px', np.nan),
            'pose_reprojection_limit_px': raw.get('pose_reprojection_limit_px', np.nan),
            'pitch_mean_10s': circular_mean_deg(values(long, 'pitch')),
            'pitch_std_10s': circular_std_deg(values(long, 'pitch')),
            'yaw_mean_10s': circular_mean_deg(values(long, 'yaw')),
            'yaw_std_10s': circular_std_deg(values(long, 'yaw')),
            'roll_mean_10s': circular_mean_deg(values(long, 'roll')),
            'roll_std_10s': circular_std_deg(values(long, 'roll')),
            'iris_left_mean_10s': _mean(values(long, 'iris_left')),
            'iris_right_mean_10s': _mean(values(long, 'iris_right')),
            'perclos_10s': perclos(long) if eligible else np.nan,
            'perclos_2s': perclos(short_2s) if age_2s >= 0.5 else np.nan,
            'closure_s': closure_s,
            'blink_count_10s': len(self.blinks), 'face_valid': int(valid),
        }
        if frame_id is not None:
            result['frame_id'] = int(frame_id)
        return result


def build_temporal(df: pd.DataFrame, fps: float, ear_threshold: float=GENERIC_EAR_THRESHOLD,
                   ear_baseline: float=GENERIC_EAR_BASELINE,
                   calibration_status: str='FALLBACK_GENERIC',
                   calibration_source: str='generic_threshold',
                   production_user_id: int | None=None):
    """Emit shared causal features at ~0.5 s using saved frame timestamps.

    Registered constant-FPS video currently records ``time_s = frame_id/fps``;
    ``dt`` uses adjacent timestamps, not the number of emitted feature rows.
    """
    if fps <= 0:
        raise ValueError('FPS tidak valid')
    builder = TemporalFeatureBuilder(ear_threshold, ear_baseline,
                                     calibration_status, calibration_source,
                                     production_user_id)
    result = []
    previous_time = None
    for row in df.itertuples(index=False):
        t = float(row.time_s)
        dt = 1.0/fps if previous_time is None else min(0.5, t - previous_time)
        previous_time = t
        features = builder.step(t, dt, row._asdict(), frame_id=int(row.frame_id))
        if features:
            result.append(features)
    return pd.DataFrame(result)


def temporal_path(video_id: str, threshold: float, baseline: float=GENERIC_EAR_BASELINE,
                  calibration_status: str='FALLBACK_GENERIC', production_user_id: int | None=None):
    key = (f'{FEATURE_SCHEMA_VERSION}|{TEMPORAL_VERSION}|{EXTRACTOR_VERSION}|'
           f'{threshold:.9f}|{baseline:.9f}|'
           f'{calibration_status}|{production_user_id}')
    h = hashlib.sha256(key.encode()).hexdigest()[:10]
    return CACHE / f'{video_id}_temporal_{h}.csv.gz'


def temporal_for_video(video_id: str, threshold: float=GENERIC_EAR_THRESHOLD, force: bool=False,
                       calibration: EARCalibration | None=None):
    video = get_video(video_id)
    if calibration is None:
        from . import storage
        calibration = get_driver_calibration(
            storage.ROOT.parent, video.get('driver_id'), fallback_threshold=threshold)
    raw_path = extract_video(video_id, force=force, calibration=calibration)
    path = temporal_path(video_id, calibration.ear_threshold, calibration.ear_baseline,
                         calibration.status, calibration.production_user_id)
    if not force and path.exists() and path.stat().st_mtime >= raw_path.stat().st_mtime:
        print(f'[CACHE HIT] Temporal {video_id}')
        return path
    data = pd.read_csv(raw_path)
    temporal = build_temporal(
        data, fps=float(video['fps']), ear_threshold=calibration.ear_threshold,
        ear_baseline=calibration.ear_baseline, calibration_status=calibration.status,
        calibration_source=calibration.source,
        production_user_id=calibration.production_user_id,
    )
    if len(temporal) == 0:
        raise ValueError('Tidak ada fitur temporal')
    tmp = path.with_suffix(path.suffix+'.tmp')
    temporal.to_csv(tmp, compression='gzip', index=False)
    tmp.replace(path)
    print(f'[OK] {len(temporal)} temporal windows → {path}')
    return path
