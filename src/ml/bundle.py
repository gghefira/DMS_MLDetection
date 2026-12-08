"""Validate a complete export before deserializing its trusted joblib artifact."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


BEHAVIOR_LABELS = frozenset({
    "NORMAL", "YAWN", "DROWSY", "DISTRACTION_PHONE", "DISTRACTION_LOOKING_AWAY",
})


class ModelContractError(ValueError):
    """A model, runtime, or observation does not satisfy the declared contract."""


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    margin: float
    probabilities: Mapping[str, float]


@dataclass(frozen=True)
class ModelBundle:
    directory: Path
    manifest: dict
    report: dict
    model_path: Path

    @property
    def feature_order(self) -> tuple[str, ...]:
        return tuple(self.manifest["feature_order"])

    @property
    def classes(self) -> tuple[str, ...]:
        return tuple(self.manifest["classes"])

    @property
    def run_id(self) -> str:
        return self.manifest["run_id"]

    @property
    def schema_version(self) -> str:
        return self.manifest["feature_schema_version"]

    @classmethod
    def read(cls, directory: str | Path) -> "ModelBundle":
        root = Path(directory).resolve()
        try:
            manifest = json.loads((root / "export.json").read_text(encoding="utf-8"))
            if not isinstance(manifest, dict) or manifest.get("kind") != "DMS_MODEL_BUNDLE":
                raise ModelContractError("export.json must describe a DMS_MODEL_BUNDLE")
            for key in ("run_id", "feature_schema_version"):
                if not isinstance(manifest.get(key), str) or not manifest[key].strip():
                    raise ModelContractError(f"Missing {key} in export.json")
            for key in ("feature_order", "classes"):
                values = manifest.get(key)
                if (not isinstance(values, list) or not values
                        or not all(isinstance(v, str) and v for v in values)
                        or len(values) != len(set(values))):
                    raise ModelContractError(f"{key} must contain unique nonempty names")
            if not set(manifest["classes"]) <= BEHAVIOR_LABELS:
                raise ModelContractError("Model contains classes unsupported by the application")
            hashes = manifest.get("files_sha256")
            if not isinstance(hashes, dict) or "report.json" not in hashes:
                raise ModelContractError("files_sha256 must include report.json and a joblib file")
            model_names = [name for name in hashes if name.endswith(".joblib")]
            if len(model_names) != 1:
                raise ModelContractError("Bundle must declare exactly one .joblib artifact")
            for name, expected in hashes.items():
                path = (root / name).resolve()
                if Path(name).name != name or path.parent != root:
                    raise ModelContractError("Bundle files must be directly inside the model folder")
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
                if actual != expected:
                    raise ModelContractError(f"SHA-256 mismatch: {name}")
            report = json.loads((root / "report.json").read_text(encoding="utf-8"))
            for key in ("run_id", "feature_schema_version"):
                if report.get(key) != manifest[key]:
                    raise ModelContractError(f"report.json and export.json disagree on {key}")
            if report.get("features") != manifest["feature_order"]:
                raise ModelContractError("Report feature order differs from export.json")
            if report.get("model_sha256") != hashes[model_names[0]]:
                raise ModelContractError("Report model checksum differs from export.json")
            return cls(root, manifest, report, root / model_names[0])
        except (OSError, json.JSONDecodeError, TypeError, AttributeError) as exc:
            raise ModelContractError(f"Cannot read model bundle at {root}: {exc}") from exc

    def environment_errors(self) -> list[str]:
        errors = []
        versions = self.manifest.get("software_versions_at_training", {})
        python_version = versions.get("python")
        if python_version and tuple(python_version.split(".")[:2]) != tuple(map(str, sys.version_info[:2])):
            errors.append(f"Python {python_version} was used for this export; use the same major/minor version")
        for package in ("scikit-learn", "numpy", "pandas", "mediapipe", "joblib"):
            try:
                installed = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                errors.append(f"Missing dependency: {package}")
                continue
            if package in versions and installed != versions[package]:
                errors.append(f"{package}: expected {versions[package]}, found {installed}")
        return errors

    def load_predictor(self) -> "Predictor":
        errors = self.environment_errors()
        if errors:
            raise ModelContractError("Runtime dependencies do not match the export: " + "; ".join(errors))
        try:
            import joblib
            artifact = joblib.load(self.model_path)
        except Exception as exc:
            raise ModelContractError(
                "Cannot load model. Install its training runtime, including custom transformers "
                f"such as ml_lab.features, before loading this export: {exc}"
            ) from exc
        if isinstance(artifact, dict):
            for key, expected in (("run_id", self.run_id), ("feature_schema_version", self.schema_version),
                                  ("features", list(self.feature_order))):
                if artifact.get(key) != expected:
                    raise ModelContractError(f"Joblib metadata differs from export.json: {key}")
            estimator = artifact.get("pipeline")
        else:
            estimator = artifact
        return Predictor(self, estimator)


class Predictor:
    def __init__(self, bundle: ModelBundle, estimator: Any):
        self.bundle = bundle
        self.estimator = estimator
        if not callable(getattr(estimator, "predict_proba", None)):
            raise ModelContractError("Artifact must provide a fitted predict_proba pipeline")
        if getattr(estimator, "n_features_in_", None) != len(bundle.feature_order):
            raise ModelContractError("Pipeline input size differs from export.json")
        names = getattr(estimator, "feature_names_in_", None)
        if names is not None and tuple(names) != bundle.feature_order:
            raise ModelContractError("Pipeline feature names/order differ from export.json")
        self.classes = tuple(str(v) for v in estimator.classes_)
        if len(self.classes) != len(set(self.classes)) or set(self.classes) != set(bundle.classes):
            raise ModelContractError("Pipeline classes differ from export.json")

    def ordered_values(self, features: Mapping[str, float]) -> list[float]:
        expected = set(self.bundle.feature_order)
        if set(features) != expected:
            missing, extra = expected - set(features), set(features) - expected
            raise ModelContractError(f"Feature mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
        try:
            values = [float(features[name]) for name in self.bundle.feature_order]
        except (TypeError, ValueError) as exc:
            raise ModelContractError("Feature values must be numeric; explicit NaN is allowed for the imputer") from exc
        if any(math.isinf(v) for v in values):
            raise ModelContractError("Infinite feature values are invalid")
        return values

    def predict(self, features: Mapping[str, float]) -> Prediction:
        import pandas as pd
        # Preserve names for the artifact's own FunctionTransformer and imputer.
        frame = pd.DataFrame([self.ordered_values(features)], columns=self.bundle.feature_order)
        rows = self.estimator.predict_proba(frame)
        if len(rows) != 1 or len(rows[0]) != len(self.classes):
            raise ModelContractError("Invalid predict_proba output shape")
        probabilities = dict(zip(self.classes, map(float, rows[0])))
        if (any(not math.isfinite(v) or not 0 <= v <= 1 for v in probabilities.values())
                or not math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-5)):
            raise ModelContractError("Invalid class probabilities")
        ranked = sorted(probabilities, key=probabilities.get, reverse=True)
        confidence = probabilities[ranked[0]]
        runner_up = probabilities[ranked[1]] if len(ranked) > 1 else 0.0
        return Prediction(ranked[0], confidence, confidence - runner_up, probabilities)
