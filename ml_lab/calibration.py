"""Read-only bridge from DMS production EAR profiles into the ML workspace.

The production calibrator stores only ``users.ear_threshold``. That value is
the open-eye baseline multiplied by the production calibration ratio (0.75),
so the baseline can be recovered exactly without using a testing video.
Driver identity must be mapped explicitly in ``driver_calibration_map.csv``.
"""
from __future__ import annotations

import csv
import math
import os
import sqlite3
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration.ratios import (  # noqa: E402
    EAR_CALIBRATION_BOUNDS,
    EAR_CALIBRATION_THRESHOLD_RATIO,
    baseline_from_calibrated_threshold,
)

GENERIC_EAR_THRESHOLD = 0.21
GENERIC_EAR_BASELINE = GENERIC_EAR_THRESHOLD / EAR_CALIBRATION_THRESHOLD_RATIO
MAPPING_FILENAME = "driver_calibration_map.csv"


@dataclass(frozen=True)
class EARCalibration:
    driver_id: str | None
    production_user_id: int | None
    ear_baseline: float
    ear_threshold: float
    status: str
    source: str
    profile_created_at: str | None = None
    reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_valid_baseline(value: float) -> bool:
    return math.isfinite(value) and EAR_CALIBRATION_BOUNDS[0] < value < EAR_CALIBRATION_BOUNDS[1]


def _fallback(driver_id: str | None, threshold: float | None, reason: str) -> EARCalibration:
    generic_threshold = GENERIC_EAR_THRESHOLD
    if threshold is not None:
        try:
            candidate = float(threshold)
            baseline = candidate / EAR_CALIBRATION_THRESHOLD_RATIO
            if math.isfinite(candidate) and 0.01 < candidate < 0.6 and _is_valid_baseline(baseline):
                generic_threshold = candidate
        except (TypeError, ValueError, ZeroDivisionError):
            pass
    baseline = generic_threshold / EAR_CALIBRATION_THRESHOLD_RATIO
    return EARCalibration(
        driver_id=str(driver_id) if driver_id else None,
        production_user_id=None,
        ear_baseline=baseline,
        ear_threshold=generic_threshold,
        status="FALLBACK_GENERIC",
        source="generic_threshold",
        reason=reason,
    )


def _read_mapping(path: Path) -> dict[str, int]:
    if not path.is_file():
        return {}
    mapping: dict[str, int] = {}
    seen_users: set[int] = set()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"driver_id", "production_user_id"}.issubset(reader.fieldnames):
            raise ValueError("Mapping kalibrasi harus memiliki kolom driver_id,production_user_id")
        for row in reader:
            driver_id = str(row.get("driver_id") or "").strip()
            user_value = str(row.get("production_user_id") or "").strip()
            if not driver_id and not user_value:
                continue
            if not driver_id or not user_value:
                raise ValueError("Baris mapping kalibrasi tidak lengkap")
            if not driver_id.replace("_", "").replace("-", "").replace(".", "").isalnum():
                raise ValueError(f"driver_id mapping tidak valid: {driver_id}")
            try:
                user_id = int(user_value)
            except ValueError as exc:
                raise ValueError(f"production_user_id harus integer: {user_value}") from exc
            if user_id <= 0 or driver_id in mapping or user_id in seen_users:
                raise ValueError("Mapping driver/user duplikat atau user_id tidak valid")
            mapping[driver_id] = user_id
            seen_users.add(user_id)
    return mapping


def _production_db_path(root: Path) -> Path:
    configured = os.environ.get("CC_DB_PATH")
    if configured:
        path = Path(configured).expanduser()
        if path.is_absolute():
            return path.resolve()
        candidates = (Path.cwd() / path, root.parent / path)
        return next((candidate.resolve() for candidate in candidates if candidate.is_file()), candidates[0].resolve())
    return (root.parent / "data" / "cc.db").resolve()


def _read_user_profile(db_path: Path, user_id: int) -> tuple[float, str | None] | None:
    if not db_path.is_file():
        return None
    uri = f"{db_path.as_uri()}?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True, timeout=2.0) as connection:
            columns = {row[1] for row in connection.execute("PRAGMA table_info(users)")}
            required = {"user_id", "ear_threshold"}
            if not required.issubset(columns):
                return None
            has_created = "created_at" in columns
            sql = "SELECT ear_threshold, created_at FROM users WHERE user_id=?" if has_created else \
                  "SELECT ear_threshold, NULL FROM users WHERE user_id=?"
            row = connection.execute(sql, (int(user_id),)).fetchone()
            if row is None:
                return None
            threshold = float(row[0])
            if not math.isfinite(threshold):
                return None
            return threshold, str(row[1]) if row[1] is not None else None
    except (OSError, sqlite3.Error, TypeError, ValueError):
        return None


def get_driver_calibration(
    root: str | Path,
    driver_id: str | None,
    fallback_threshold: float | None = None,
) -> EARCalibration:
    """Return a mapped production baseline or an explicit generic fallback.

    This function never reads video pixels and opens the production database in
    read-only mode. An unmapped driver never borrows another user's profile.
    """
    workspace_root = Path(root).expanduser().resolve()
    driver = str(driver_id).strip() if driver_id is not None else ""
    if not driver:
        return _fallback(None, fallback_threshold, "Driver belum dipilih.")
    mapping_path = workspace_root / "ml_lab" / MAPPING_FILENAME
    try:
        mapping = _read_mapping(mapping_path)
    except (OSError, ValueError) as exc:
        return _fallback(driver, fallback_threshold, f"Mapping kalibrasi tidak valid: {exc}")
    user_id = mapping.get(driver)
    if user_id is None:
        return _fallback(
            driver, fallback_threshold,
            f"Mapping belum terverifikasi; isi ml_lab/{MAPPING_FILENAME} setelah mencocokkan driver dan user production.",
        )
    profile = _read_user_profile(_production_db_path(workspace_root), user_id)
    if profile is None:
        return _fallback(driver, fallback_threshold, f"Profil production user_id {user_id} tidak tersedia.")
    threshold, created_at = profile
    try:
        baseline = baseline_from_calibrated_threshold(threshold)
    except (TypeError, ValueError, ZeroDivisionError):
        return _fallback(driver, fallback_threshold, f"EAR threshold production user_id {user_id} tidak valid.")
    return EARCalibration(
        driver_id=driver,
        production_user_id=user_id,
        ear_baseline=baseline,
        ear_threshold=threshold,
        status="PERSONAL",
        source="production.users.ear_threshold",
        profile_created_at=created_at,
    )
