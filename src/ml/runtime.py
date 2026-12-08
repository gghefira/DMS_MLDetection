"""Explicit boundary for the training project's feature extractor and decision policy.

No approximate implementation of the exported feature schema is substituted here.
"""
from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from src.ml.bundle import ModelBundle, ModelContractError, Prediction


UNAVAILABLE_LABELS = frozenset({"NEED_DATA", "MONITORING_UNAVAILABLE", "UNCERTAIN"})


@dataclass(frozen=True)
class Observation:
    timestamp: float  # monotonic seconds; same clock for windows, gaps, and decisions
    frame_rgb: Any
    face_result: Any
    hands: Any
    legacy_features: Any = None  # HUD information; never assumed training-compatible


@dataclass(frozen=True)
class FeatureSample:
    timestamp: float
    values: Mapping[str, float] = field(default_factory=dict)
    status: str = "READY"
    reason: str = ""


@dataclass(frozen=True)
class RuntimeDecision:
    label: str
    reason: str = ""


class FeatureRuntime(Protocol):
    """Factory receives bundle/config. Runtime owns exact extraction, calibration and guard.

    extract() must record invalid/missing observations as well as valid frames.
    Return NO_UPDATE between temporal emissions; a cached prediction expires
    after the configured gap and never supplies a new stabilization vote.
    Hand freshness and phone inference are owned by this runtime: cached legacy
    hands alone do not establish a fresh hand/phone observation.
    """
    feature_schema_version: str
    face_extractor_version: str
    temporal_version: str

    def extract(self, observation: Observation) -> FeatureSample: ...
    def decide(self, *, prediction: Prediction, sample: FeatureSample) -> RuntimeDecision: ...
    def set_active_user(self, profile: Any) -> None: ...
    def reset(self) -> None: ...
    def close(self) -> None: ...


def runtime_errors(bundle: ModelBundle, runtime: Any) -> list[str]:
    errors = []
    for attr, expected in (
        ("feature_schema_version", bundle.schema_version),
        ("face_extractor_version", bundle.report.get("face_extractor_version")),
        ("temporal_version", bundle.report.get("temporal_version")),
    ):
        if not expected or getattr(runtime, attr, None) != expected:
            errors.append(f"Runtime {attr} must match the export: {expected}")
    for method in ("extract", "decide", "set_active_user", "reset", "close"):
        if not callable(getattr(runtime, method, None)):
            errors.append(f"Runtime must implement {method}()")
    return errors


def load_runtime(factory_path: str | None, bundle: ModelBundle, config: Mapping) -> FeatureRuntime:
    if not factory_path or ":" not in factory_path:
        raise ModelContractError(
            "ML runtime is not configured. Set ml.runtime_factory to module:create_runtime "
            "after supplying the original DMS feature extractor, calibration, phone assets "
            "and decision policy. The 58 feature formulas cannot be inferred from export.json."
        )
    try:
        module_name, factory_name = factory_path.split(":", 1)
        factory = getattr(importlib.import_module(module_name), factory_name)
        runtime = factory(bundle=bundle, config=dict(config))
    except Exception as exc:
        raise ModelContractError(f"Cannot initialize feature runtime {factory_path}: {exc}") from exc
    errors = runtime_errors(bundle, runtime)
    if errors:
        close = getattr(runtime, "close", None)
        if callable(close):
            close()
        raise ModelContractError("; ".join(errors))
    return runtime
