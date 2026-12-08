from __future__ import annotations

import os
from pathlib import Path

from src.ml.bundle import ModelBundle, ModelContractError
from src.ml.detector import MLDetector
from src.ml.runtime import load_runtime

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_detector(config: dict):
    settings = config.get("ml", {})
    backend = os.getenv("DS_DETECTION_BACKEND", settings.get("backend", "threshold"))
    if backend == "threshold":
        return None
    if backend != "ml":
        raise ModelContractError("Detection backend must be ml or threshold")
    directory = Path(os.getenv("DS_MODEL_DIR", settings.get("model_dir", "models/active")))
    bundle = ModelBundle.read(directory if directory.is_absolute() else PROJECT_ROOT / directory)
    # Check the runtime before hardware opens or joblib attempts custom imports.
    factory = os.getenv("DS_ML_RUNTIME_FACTORY", settings.get("runtime_factory"))
    runtime = load_runtime(factory, bundle, settings.get("runtime_options", {}))
    try:
        predictor = bundle.load_predictor()
        guard = bundle.report.get("decision_policy", {}).get("thresholds", {}).get("behavior_guard", {})
        return MLDetector(predictor, runtime, max_gap_sec=guard.get("max_gap_s", 0.75))
    except Exception:
        runtime.close()
        raise
