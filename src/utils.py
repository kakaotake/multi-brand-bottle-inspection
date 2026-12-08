from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
BRANDS = ("lavie", "coca", "ron88", "other_brand")
DEFECTS = ("loose_cap", "no_cap", "label_defect", "underfilled", "contamination")
SPLITS = ("train", "valid", "test")


def resolve(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def read_yaml(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8-sig") as f:
        return yaml.safe_load(f) or {}


def load_config(path: str | Path = "configs/app.yaml") -> dict:
    return read_yaml(resolve(path))


def save_json(path: str | Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choose_device(device="auto"):
    if device != "auto":
        return device
    import torch
    return 0 if torch.cuda.is_available() else "cpu"


def ordered_names(config: dict) -> list[str]:
    names = config["names"]
    if isinstance(names, list):
        result = names
    else:
        ids = sorted(int(k) for k in names)
        if ids != list(range(len(ids))):
            raise ValueError("Class IDs must be contiguous from zero")
        result = [names.get(i, names.get(str(i))) for i in ids]
    if config.get("nc", len(result)) != len(result):
        raise ValueError("nc does not match names")
    return result
