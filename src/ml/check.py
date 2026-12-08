"""Read-only preflight; never opens a camera, database, buzzer, or remote logger."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from src.ml.bootstrap import PROJECT_ROOT
from src.ml.bundle import ModelBundle, ModelContractError
from src.ml.runtime import load_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(PROJECT_ROOT / "models/active"))
    parser.add_argument("--metadata-only", action="store_true", help="Verify package/checksums without loading dependencies")
    parser.add_argument("--runtime-factory", help="Training runtime adapter as module:create_runtime")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config/detector_config.yaml"),
                        help="Application YAML for runtime_factory/runtime_options")
    args = parser.parse_args()
    try:
        bundle = ModelBundle.read(args.model_dir)
        output = {"run_id": bundle.run_id, "schema": bundle.schema_version,
                  "features": len(bundle.feature_order), "classes": bundle.classes,
                  "checksums": "verified", "inference_tested": False}
        errors = []
        if not args.metadata_only:
            errors.extend(bundle.environment_errors())
            settings = {}
            config_loaded = True
            if args.config:
                try:
                    import yaml
                    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
                    settings = config.get("ml", {})
                except Exception as exc:
                    config_loaded = False
                    errors.append(f"Cannot read runtime config (requires PyYAML): {exc}")
            factory = args.runtime_factory or os.getenv("DS_ML_RUNTIME_FACTORY") or settings.get("runtime_factory")
            if not factory and config_loaded:
                errors.append("Original DMS runtime adapter is required; provide --runtime-factory module:create_runtime")
            if not errors:
                runtime = load_runtime(factory, bundle, settings.get("runtime_options", {}))
                try:
                    bundle.load_predictor()
                    output["model_load"] = "passed"
                finally:
                    runtime.close()
        output["blockers"] = errors
        output["status"] = "metadata_verified" if args.metadata_only else ("blocked" if errors else "load_verified")
        print(json.dumps(output, indent=2))
        return 1 if errors else 0
    except ModelContractError as exc:
        print(f"Preflight failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
