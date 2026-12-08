"""Hand/phone observations shared by webcam and saved-video replay.

The trained v2 classifier consumes the 14 feature fields. Coordinates are
normalized to the decoded frame; missing geometry is NaN, never zero evidence.
"""
from __future__ import annotations

import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .features import FEATURE_SCHEMA_VERSION as V1_SCHEMA

V2_SCHEMA = "dms-ml-feature-schema-v7-hand-phone-timeweighted"
V2_FIELDS = (
    "hand_present", "hand_count", "hand_presence_2s", "hand_detection_valid",
    "phone_present", "phone_confidence", "phone_detection_valid",
    "phone_observation_age_s", "hand_face_distance", "hand_phone_distance", "phone_face_distance",
    "phone_ear_distance", "phone_interaction_candidate",
    "phone_interaction_duration_2s",
)
MODEL_PATH = Path(__file__).resolve().parent / "model_versions" / "drowsyMLv2" / "efficientdet_lite0_int8.tflite"


def v2_feature_names(v1_features: list[str]) -> list[str]:
    """Explicit extension; never pass this ordered list to a v1 artifact."""
    return list(v1_features) + list(V2_FIELDS)


def assemble_v2_feature_row(v1_row: dict | None, observation: dict,
                            v1_features: list[str]) -> dict | None:
    """Combine same-frame v1 temporal features with current v2 observations.

    The caller must supply a v1 row emitted for the exact observation frame.
    Returning None marks insufficient base history; no sparse approximation is
    substituted for the existing 10-second/short-window feature builder.
    """
    if v1_row is None:
        return None
    if (v1_row.get("feature_schema_version") != V1_SCHEMA
            or observation.get("feature_schema_version") != V2_SCHEMA):
        raise ValueError("V1/V2 feature schema mismatch")
    if not all(name in v1_row for name in v1_features):
        raise ValueError("V1 temporal row missing required features")
    fields = observation.get("fields") or {}
    if not all(name in fields for name in V2_FIELDS):
        raise ValueError("V2 observation missing required features")
    return {"feature_schema_version": V2_SCHEMA,
            "features": {**{name: v1_row[name] for name in v1_features},
                         **{name: fields[name] for name in V2_FIELDS}}}


def _point_box_distance(point: tuple[float, float], box: list[float]) -> float:
    x, y = point
    return math.hypot(max(box[0] - x, 0, x - box[2]), max(box[1] - y, 0, y - box[3]))


def phone_box_aspect_ratio(phones: list[dict], width: int, height: int) -> float:
    """Pixel aspect of the box used by the existing geometry calculation."""
    if not phones or width <= 0 or height <= 0:
        return math.nan
    box = max(phones, key=lambda item: item['confidence'])['box']
    box_height = (box[3] - box[1]) * height
    return ((box[2] - box[0]) * width / box_height
            if box_height > 0 else math.nan)


def create_phone_detector(model_path: Path = MODEL_PATH):
    import mediapipe as mp

    if not model_path.is_file():
        raise FileNotFoundError(f"Phone detector model missing: {model_path}")
    options = mp.tasks.vision.ObjectDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        score_threshold=.25,
        category_allowlist=["cell phone"],
    )
    return mp.tasks.vision.ObjectDetector.create_from_options(options)


def detect_phones(detector, rgb: np.ndarray) -> list[dict]:
    import mediapipe as mp

    height, width = rgb.shape[:2]
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                      data=np.ascontiguousarray(rgb)))
    phones = []
    for detection in result.detections:
        category = detection.categories[0] if detection.categories else None
        if not category or category.category_name != "cell phone":
            continue
        b = detection.bounding_box
        box = [max(0., b.origin_x / width), max(0., b.origin_y / height),
               min(1., (b.origin_x + b.width) / width),
               min(1., (b.origin_y + b.height) / height)]
        if box[2] > box[0] and box[3] > box[1]:
            phones.append({"box": box, "confidence": float(category.score)})
    return phones


def _context_crop_bounds(x0, y0, x1, y1, width, height):
    """A square with twice the longest side of the pixel box, clipped to the image."""
    radius = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (max(0, int(cx - radius)), max(0, int(cy - radius)),
            min(width, math.ceil(cx + radius)), min(height, math.ceil(cy + radius)))


def corroborate_phone_crop(detector, rgb: np.ndarray, phones: list[dict]) -> bool:
    """Run the same cell-phone classifier at a second scale on the selected object."""
    if not phones:
        return False
    height, width = rgb.shape[:2]
    box = max(phones, key=lambda item: item['confidence'])['box']
    x0, y0, x1, y1 = (box[0] * width, box[1] * height, box[2] * width, box[3] * height)
    left, top, right, bottom = _context_crop_bounds(x0, y0, x1, y1, width, height)
    if right <= left or bottom <= top:
        return False
    crop = rgb[top:bottom, left:right]
    for phone in detect_phones(detector, crop):
        u0, v0, u1, v1 = phone['box']
        a, b = left + u0 * (right - left), top + v0 * (bottom - top)
        c, d = left + u1 * (right - left), top + v1 * (bottom - top)
        overlap = max(0., min(x1, c) - max(x0, a)) * max(0., min(y1, d) - max(y0, b))
        union = (x1 - x0) * (y1 - y0) + (c - a) * (d - b) - overlap
        if union > 0 and overlap / union >= .30:
            return True
    return False


def hand_touches_box(hands, box) -> bool:
    return any(box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]
               for hand in hands for point in hand['landmarks'])


def find_handheld_phone(detector, rgb: np.ndarray, hands: list[dict]) -> dict | None:
    """Look for a small/occluded phone only around hands missed by the global pass."""
    height, width = rgb.shape[:2]
    candidates = []
    for hand in hands:
        points = np.asarray(hand['landmarks'], dtype=float)
        if not points.size or not np.isfinite(points[:, :2]).all():
            continue
        pixels = points[:, :2] * [width, height]
        x0, y0 = pixels.min(axis=0)
        x1, y1 = pixels.max(axis=0)
        left, top, right, bottom = _context_crop_bounds(x0, y0, x1, y1, width, height)
        if right <= left or bottom <= top:
            continue
        for item in detect_phones(detector, rgb[top:bottom, left:right]):
            a, b, c, d = item['box']
            box = [(left + a * (right - left)) / width, (top + b * (bottom - top)) / height,
                   (left + c * (right - left)) / width, (top + d * (bottom - top)) / height]
            if hand_touches_box([hand], box):
                candidates.append({'box': box, 'confidence': item['confidence']})
    if candidates and corroborate_phone_crop(detector, rgb, candidates):
        return max(candidates, key=lambda item: item['confidence'])
    return None


def geometry(hands: list[dict], phones: list[dict], face_points: list[list[float]],
             face_valid: bool) -> dict:
    """Distances are fractions of image diagonal; candidate is an unvalidated cue."""
    empty = {"hand_face_distance": math.nan, "hand_phone_distance": math.nan, "phone_face_distance": math.nan,
             "phone_ear_distance": math.nan, "phone_interaction_candidate": 0}
    if not face_valid or len(face_points) <= 454:
        return empty
    face = np.asarray(face_points, dtype=float)
    if not np.isfinite(face).all():
        return empty
    face_center = tuple(face[1, :2])
    ears = [tuple(face[234, :2]), tuple(face[454, :2])]
    scale = math.sqrt(2.0)
    hand_points = [tuple(p[:2]) for h in hands for p in h["landmarks"]]
    hand_face_distance = (min(math.dist(p, face_center) for p in hand_points) / scale
                          if hand_points else math.nan)
    if not phones:
        return {**empty, "hand_face_distance": hand_face_distance}
    box = max(phones, key=lambda p: p["confidence"])["box"]
    center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    face_distance = math.dist(center, face_center) / scale
    ear_distance = min(math.dist(center, ear) for ear in ears) / scale
    hand_distance = (min(_point_box_distance(p, box) for p in hand_points) / scale
                     if hand_points else math.nan)
    # These bounds only nominate frames for human review; they do not generate
    # PHONE predictions or alerts. A holder phone without a hand is excluded.
    candidate = bool(hand_points and hand_distance <= .085
                     and (face_distance <= .42 or ear_distance <= .28))
    return {"hand_face_distance": hand_face_distance,
            "hand_phone_distance": hand_distance, "phone_face_distance": face_distance,
            "phone_ear_distance": ear_distance,
            "phone_interaction_candidate": int(candidate)}


class HandPhoneObserver:
    """One sequential stream. Phone runs at most every 0.5 s; cache expires at 0.75 s."""

    def __init__(self, hand_factory=None, phone_factory=None, model_path: Path = MODEL_PATH,
                 phone_interval_s: float = .5, cache_ttl_s: float = .75,
                 verify_phone_crop: bool = False):
        import mediapipe as mp

        self.hand_model_error = None
        try:
            self.hands = (hand_factory() if hand_factory else mp.solutions.hands.Hands(
                static_image_mode=False, max_num_hands=2,
                min_detection_confidence=.5, min_tracking_confidence=.5))
        except RuntimeError as exc:
            self.hands = None
            self.hand_model_error = str(exc)
        self.phone_interval_s = phone_interval_s
        self.cache_ttl_s = cache_ttl_s
        self.verify_phone_crop = verify_phone_crop
        self.last_crop_confirmed: bool | None = None
        self.last_handheld_phone: dict | None = None
        self.phone_model_error = None
        if phone_factory:
            self.detector = phone_factory()
        else:
            try:
                self.detector = create_phone_detector(model_path)
            except (OSError, RuntimeError, ValueError) as exc:
                self.detector = None
                self.phone_model_error = str(exc)
        self.last_phone_t: float | None = None
        self.last_phones: list[dict] = []
        self.last_phone_valid = False
        self.history: deque[tuple[float, int, int]] = deque()
        self.last_t: float | None = None

    def observe(self, frame_bgr: np.ndarray, time_s: float,
                face_points: list[list[float]] | None = None) -> dict:
        started = time.perf_counter()
        if self.last_t is not None and time_s < self.last_t:
            raise ValueError("Frame timestamp moved backward; create a new observer per stream")
        self.last_t = time_s
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        hand_result = self.hands.process(rgb) if self.hands is not None else None
        hands = []
        for index, item in enumerate((hand_result.multi_hand_landmarks or []) if hand_result else []):
            side = "UNKNOWN"
            if hand_result.multi_handedness and index < len(hand_result.multi_handedness):
                side = hand_result.multi_handedness[index].classification[0].label
            hands.append({"side": side,
                          "landmarks": [[float(p.x), float(p.y), float(p.z)] for p in item.landmark]})
        phone_ran = False
        if self.detector is not None and (self.last_phone_t is None
                                          or time_s - self.last_phone_t >= self.phone_interval_s):
            phone_ran = True
            self.last_phone_t = time_s
            self.last_crop_confirmed = None
            self.last_handheld_phone = None
            try:
                self.last_phones = detect_phones(self.detector, rgb)
                self.last_phone_valid = True
                self.phone_model_error = None
            except (RuntimeError, ValueError) as exc:
                self.last_phones = []
                self.last_phone_valid = False
                self.phone_model_error = str(exc)
            if self.verify_phone_crop and self.last_phone_valid:
                try:
                    if self.last_phones:
                        self.last_crop_confirmed = corroborate_phone_crop(self.detector, rgb, self.last_phones)
                    elif hands and face_points:
                        self.last_handheld_phone = find_handheld_phone(self.detector, rgb, hands)
                except (RuntimeError, ValueError) as exc:
                    self.phone_model_error = f"Phone crop verification failed: {exc}"
        age = time_s - self.last_phone_t if self.last_phone_t is not None else math.nan
        cache_fresh = self.last_phone_valid and age <= self.cache_ttl_s
        phones = self.last_phones if cache_fresh else []
        handheld_phone = (self.last_handheld_phone if cache_fresh and face_points and self.last_handheld_phone
                          and hand_touches_box(hands, self.last_handheld_phone['box']) else None)
        face = face_points or []
        geo = geometry(hands, phones, face, bool(face))
        self.history.append((time_s, int(bool(hands)), geo["phone_interaction_candidate"]))
        while len(self.history) > 1 and self.history[1][0] <= time_s - 2.0:
            self.history.popleft()
        duration = hand_duration = observed_duration = 0.0
        for (start, hand, candidate), (end, _, _) in zip(self.history, list(self.history)[1:]):
            delta = max(0.0, end - max(start, time_s - 2.0))
            observed_duration += delta
            hand_duration += delta * hand
            duration += delta * candidate
        hand_ratio = (hand_duration / observed_duration if observed_duration > 0
                      else float(bool(hands)))
        fields = {"hand_present": int(bool(hands)), "hand_count": len(hands),
                  "hand_presence_2s": hand_ratio,
                  "hand_detection_valid": int(self.hands is not None),
                  "phone_present": int(bool(phones)),
                  "phone_confidence": max((p["confidence"] for p in phones), default=math.nan),
                  "phone_detection_valid": int(cache_fresh),
                  "phone_observation_age_s": age if self.last_phone_t is not None else math.nan,
                  **geo, "phone_interaction_duration_2s": duration}
        interaction_status = ("UNAVAILABLE_FACE" if not face else
                              "UNAVAILABLE_DETECTOR" if not cache_fresh else
                              "CANDIDATE" if geo["phone_interaction_candidate"] else
                              "PHONE_UNASSOCIATED" if phones else
                              "OBJECT_NOT_OBSERVED_HAND_NEAR_FACE"
                              if math.isfinite(geo["hand_face_distance"])
                              and geo["hand_face_distance"] <= .25 else
                              "NO_OBJECT_OBSERVED")
        return {"feature_schema_version": V2_SCHEMA, "base_feature_schema_version": V1_SCHEMA,
                "time_s": time_s, "hands": hands, "phones": phones,
                "phone_box_aspect_ratio": phone_box_aspect_ratio(phones, width, height),
                "phone_box_count": len(phones),
                "phone_crop_confirmed": self.last_crop_confirmed if phones else None,
                "hand_crop_phone_confirmed": handheld_phone is not None,
                "hand_crop_phone": handheld_phone,
                "fields": fields, "phone_detector_ran": phone_ran,
                "phone_status": ("UNAVAILABLE" if self.detector is None or not cache_fresh else
                                 "DETECTED" if phones else "NOT_DETECTED"),
                "interaction_status": interaction_status,
                "phone_model_error": self.phone_model_error,
                "hand_model_error": self.hand_model_error,
                "processing_latency_ms": (time.perf_counter() - started) * 1000.0}

    def close(self) -> None:
        if self.hands is not None:
            self.hands.close()
        if self.detector is not None:
            self.detector.close()
