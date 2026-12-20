"""Convert datasets/<split>_degraded_v2 into the same layout as datasets/prepared_v1.

The images are written by src.data_preparation.prepare_datasets, so folder names, the 224x224
classifier PNGs, data.yaml and both manifests follow the format that train/evaluate already read.
"""
import argparse
import hashlib
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
import yaml
from PIL import Image

from src.data_audit import load_manifest, parse_boxes
from src.data_preparation import prepare_datasets
from src.utils import BRANDS, SPLITS, load_config, resolve, sha256

EXTRA = ["group", "type", "level", "source_image"]


def audit_row(root: Path, folder: str, split: str, item, source) -> dict:
    """Same columns as results/resplit/manifest.csv, plus the degradation columns."""
    image, label = f"{folder}/{item.image}", f"{folder}/{item.label}"
    brand_path = root / folder / item.group / "brands" / f"{Path(item.image).stem}.txt"
    brand = brand_path.read_text(encoding="utf-8").strip()
    boxes, errors = parse_boxes(root / label)
    if errors or brand != item.brand or brand not in BRANDS or len(boxes) != item.box_count:
        raise ValueError(f"Annotation differs from its manifest: {image}")
    if source.split != split or source.brand != brand:
        raise ValueError(f"Source frame belongs to another split or brand: {image}")
    with Image.open(root / image) as im:
        rgb = np.asarray(im.convert("RGB"))
        phash = str(imagehash.phash(im))
    gray = cv2.cvtColor(cv2.resize(rgb, (128, 128)), cv2.COLOR_RGB2GRAY)
    review = bool(source.review_missing)
    return {"image": image, "label": label, "split": split, "brand": brand, "review_missing": review,
            "box_count": len(boxes), "label_valid": True, "brand_valid": True, "image_valid": True,
            "sha256": sha256(root / image),
            "pixel_sha256": hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest(),
            "phash": phash, "source_id": source.source_id, "width": rgb.shape[1], "height": rgb.shape[0],
            "brightness": float(gray.mean()), "blur": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "duplicate_group": source.duplicate_group, "leakage_keep": True, "representative": True,
            "brand_eligible": True, "defect_positive_eligible": not review and len(boxes) > 0,
            "original_split": source.original_split, "label_sha256": sha256(root / label),
            "brand_sha256": sha256(brand_path), "group": item.group, "type": item.type,
            "level": item.level, "source_image": item.source_image}


def build_manifest(root: Path, split_dir: Path, version: str, workers: int) -> pd.DataFrame:
    sources = {row.image: row for row in load_manifest(split_dir).itertuples()}
    jobs = []
    for split in SPLITS:
        folder = f"{split}_degraded_{version}"
        items = pd.read_csv(root / folder / "manifest.csv", keep_default_na=False)
        jobs += [(root, folder, split, item, sources[item.source_image]) for item in items.itertuples()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame(list(pool.map(lambda job: audit_row(*job), jobs)))


def prepare_degraded(root, split_dir, destination, coverage, version="v2", workers=8):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f"Destination exists; choose a new versioned directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(root, Path(split_dir), version, workers)
    # Built next to the source folders first: prepare_datasets refuses to write inside its own source root.
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".prepare_degraded_") as work:
        audit, output = Path(work) / "audit", Path(work) / "output"
        audit.mkdir()
        manifest.to_csv(audit / "manifest.csv", index=False)
        report = prepare_datasets(root, audit, output, coverage)
        # Without "path", Ultralytics resolves the folders from data.yaml itself, so any clone works.
        config_path = output / "detection" / "data.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        config.pop("path")
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        shutil.move(output, destination)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="datasets", help="Folder holding <split>_degraded_<version>")
    parser.add_argument("--version", default="v2")
    parser.add_argument("--split-dir", default="results/resplit")
    parser.add_argument("--output", default="datasets/prepared_degraded_v2")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print(prepare_degraded(resolve(args.root), resolve(args.split_dir), resolve(args.output),
                           resolve(load_config()["coverage"]), args.version, args.workers))


if __name__ == "__main__":
    main()
