import logging
import cv2
import yaml
import os
from pathlib import Path

from src.infrastructure.hardware.camera import Camera
from src.face_recognition.user_manager import UserManager
from src.logging.remote_logger import RemoteLogWorker
from src.logging.system_logger import SystemLogger
from src.infrastructure.data.database import UnifiedDatabase
from src.infrastructure.data.repository import UnifiedRepository
from src.app.detection_loop import DetectionLoop
from src.ml.bootstrap import PROJECT_ROOT, build_detector

log = logging.getLogger(__name__)

class DrowsinessSystem:
    CONFIG_PATH = str(PROJECT_ROOT / "config" / "detector_config.yaml")
    DB_PATH = os.getenv("CC_DB_PATH", str(PROJECT_ROOT / "data" / "cc.db"))

    def __init__(self):
        self._ensure_paths()
        self.config = self._load_config()
        sys_cfg = self.config.get('system', {})
        self.vin = sys_cfg.get('vin', os.getenv('DS_VIN', 'VIN-0001'))
        self.fps = float(sys_cfg.get('target_fps', 30.0))

    def run(self):
        try:
            # Fail on an incomplete ML runtime before opening hardware or remote workers.
            self.ml_detector = build_detector(self.config)
            self._init_resources()
            if self.ml_detector is not None:
                self.ml_detector.logger = self.system_logger
            log.info(f"System Ready. VIN: {self.vin}")
            print("\n>>> PRESS 'Q' TO EXIT <<<\n")

            DetectionLoop(
                camera=self.camera,
                user_manager=self.user_manager,
                system_logger=self.system_logger,
                vehicle_vin=self.vin,
                fps=self.fps,
                detector_config_path=self.CONFIG_PATH,
                ml_detector=self.ml_detector,
            ).run()

        except KeyboardInterrupt:
            log.info("User requested shutdown.")
        except Exception as e:
            log.error(f"Fatal: {e}", exc_info=True)
            raise
        finally:
            self._cleanup()

    def _init_resources(self):
        # 1. Unified Database & Repository
        self.db = UnifiedDatabase(self.DB_PATH)
        self.repo = UnifiedRepository(self.db)

        # 2. Services
        self.user_manager = UserManager(database_file=self.DB_PATH)
        self.remote_worker = RemoteLogWorker(self.DB_PATH, os.getenv("DS_REMOTE_URL"), True)
        self.system_logger = SystemLogger(self.remote_worker, self.repo, self.vin)

        # 3. Hardware
        self.camera = Camera(source='auto', resolution=(640, 480))
        if not self.camera.ready:
            raise RuntimeError("Camera failed to open")

    def _cleanup(self):
        log.info("Shutting down...")
        if getattr(self, 'ml_detector', None) is not None:
            try:
                self.ml_detector.close()
            except Exception:
                log.exception("Failed to close ML runtime")
        if hasattr(self, 'remote_worker') and self.remote_worker: self.remote_worker.close()
        if hasattr(self, 'db') and self.db: self.db.close()
        if hasattr(self, 'camera') and self.camera: self.camera.release()
        cv2.destroyAllWindows()

    def _ensure_paths(self):
        (PROJECT_ROOT / "data").mkdir(exist_ok=True)
        (PROJECT_ROOT / "logs").mkdir(exist_ok=True)

    def _load_config(self):
        if Path(self.CONFIG_PATH).exists():
            with open(self.CONFIG_PATH) as f:
                return yaml.safe_load(f)
        return {}
