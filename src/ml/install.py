"""Install a validated local model export as models/active while the app is stopped."""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

from src.ml.bootstrap import PROJECT_ROOT
from src.ml.bundle import ModelBundle, ModelContractError


def install_bundle(source: str | Path, destination: str | Path) -> Path | None:
    bundle = ModelBundle.read(source)
    target = Path(destination).resolve()
    if bundle.directory == target:
        raise ModelContractError("Source must be a separate export folder")
    if bundle.directory in target.parents or target in bundle.directory.parents:
        raise ModelContractError("Source and active model folders must not contain each other")
    target.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    with tempfile.TemporaryDirectory(prefix=".model-stage-", dir=target.parent) as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        for name in ("export.json", *bundle.manifest["files_sha256"]):
            shutil.copy2(bundle.directory / name, stage / name)
        ModelBundle.read(stage)  # detect incomplete/concurrently modified source copies
        if target.exists():
            backup = target.with_name("previous-" + uuid.uuid4().hex[:12])
            target.rename(backup)
        try:
            stage.rename(target)
        except OSError:
            if backup is not None:
                backup.rename(target)
            raise
    return backup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Extracted export folder containing export.json")
    parser.add_argument("--destination", default=str(PROJECT_ROOT / "models/active"))
    args = parser.parse_args()
    try:
        backup = install_bundle(args.source, args.destination)
        print(f"Installed bundle at {Path(args.destination).resolve()}")
        if backup:
            print(f"Previous bundle preserved at {backup}")
        print("Run python3 -m src.ml.check before restarting the application.")
        return 0
    except (ModelContractError, OSError) as exc:
        print(f"Installation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
