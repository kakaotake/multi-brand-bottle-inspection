"""Brand recognition and conservative bottle inspection."""
import os
from pathlib import Path

# Keep library settings writable in local, Kaggle and restricted deployments.
if "YOLO_CONFIG_DIR" not in os.environ:
    _cache = Path(__file__).resolve().parents[1] / ".cache"
    _cache.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(_cache)
