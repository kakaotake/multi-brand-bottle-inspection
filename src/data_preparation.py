from __future__ import annotations

import shutil
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import pandas as pd
import yaml

from src.data_audit import load_manifest, parse_boxes
from src.image_processor import square_pad
from src.utils import BRANDS, DEFECTS, SPLITS, read_yaml, save_json, sha256


def coverage_for(config: dict, brand: str) -> set[str]:
    entry = config.get("brands", {}).get(brand, {})
    return set(entry.get("complete_defects", [])) if entry.get("evidence", "").strip() else set()


def eligible_detection(df: pd.DataFrame, coverage: dict) -> pd.DataFrame:
    verified = set()
    for brand, entry in coverage.get("brands", {}).items():
        if entry.get("evidence", "").strip():
            verified.update((brand, p) for p in entry.get("verified_negative_images", []))
    # Review-list exclusion is absolute; removal requires an explicit new audit/review release.
    good = (df.brand_eligible & df.image_valid & df.label_valid & ~df.review_missing)
    negative_verified = pd.Series([(b, p) in verified for b, p in zip(df.brand, df.image)], index=df.index)
    return df[good & ((df.box_count > 0) | negative_verified)].copy()


def _new_destination(destination: Path, source: Path):
    destination = destination.resolve()
    if destination == source or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("Derived datasets must be outside and separate from source data")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Destination is not empty; choose a new versioned directory: {destination}")
    destination.mkdir(parents=True, exist_ok=True)


def prepare_datasets(root, audit_dir, destination, coverage_path):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    _new_destination(destination, root)
    coverage = read_yaml(coverage_path)
    df = load_manifest(audit_dir)
    selected = eligible_detection(df, coverage)
    def check_source(row):
        if sha256(root / row.image) != row.sha256:
            raise ValueError(f"Source image changed since audit: {row.image}")
        for attr, hash_attr in (("label", "label_sha256"),):
            if hasattr(row, hash_attr) and getattr(row, hash_attr) and sha256(root/getattr(row, attr)) != getattr(row, hash_attr):
                raise ValueError(f"Source annotation changed since audit: {row.label}")
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(check_source, df[df.brand_eligible].itertuples()))
    # Classification is square-letterboxed offline, preserving the entire bottle.
    for split in SPLITS:
        target_split = "val" if split == "valid" else split
        for brand in BRANDS:
            (destination / "classification" / target_split / brand).mkdir(parents=True, exist_ok=True)
        for kind in ("images", "labels"):
            (destination / "detection" / target_split / kind).mkdir(parents=True, exist_ok=True)
    def prepare_brand(row):
        split = "val" if row.split == "valid" else row.split
        image = cv2.imdecode(__import__("numpy").fromfile(root / row.image, dtype="uint8"), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Image became unreadable: {row.image}; rerun audit")
        out = destination / "classification" / split / row.brand / (Path(row.image).stem + ".png")
        ok, encoded = cv2.imencode(".png", square_pad(image, 224))
        if not ok:
            raise IOError(f"Could not encode {row.image}")
        encoded.tofile(out)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(prepare_brand, df[df.brand_eligible].itertuples()))
    def prepare_defect(row):
        split = "val" if row.split == "valid" else row.split
        shutil.copy2(root / row.image, destination / "detection" / split / "images" / Path(row.image).name)
        shutil.copy2(root / row.label, destination / "detection" / split / "labels" / Path(row.label).name)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(prepare_defect, selected.itertuples()))
    detection_yaml = {"path": str(destination / "detection"), "train": "train/images", "val": "val/images",
                      "test": "test/images", "names": dict(enumerate(DEFECTS)), "nc": len(DEFECTS)}
    (destination / "detection" / "data.yaml").write_text(yaml.safe_dump(detection_yaml, sort_keys=False), encoding="utf-8")
    df[df.brand_eligible].to_csv(destination / "brand_manifest.csv", index=False)
    selected.to_csv(destination / "defect_manifest.csv", index=False)
    report = {"classification": df[df.brand_eligible].groupby(["split", "brand"]).size().to_dict(),
              "detection": selected.groupby(["split", "brand"]).size().to_dict()}
    report = {k: {"/".join(pair): int(n) for pair, n in v.items()} for k, v in report.items()}
    report["note"] = "Positive-only/partial annotation training is exploratory; strict evaluation requires coverage evidence."
    split_report = Path(audit_dir) / "split_summary.json"
    if split_report.is_file():
        split_info = json.loads(split_report.read_text(encoding="utf-8"))
        report["split_quality"] = {k: split_info.get(k) for k in ("confirmed_pairs_across_new_splits", "unverified_phash_candidates_across_new_splits")}
        report["split_quality"]["manifest_sha256"] = sha256(Path(audit_dir)/"manifest.csv")
    save_json(destination / "preparation_report.json", report)
    return report


def build_detection_subset(root, df, destination, classes=DEFECTS):
    """Filter/remap labels into a separate derived dataset for fair common-class evaluation."""
    root, destination = Path(root).resolve(), Path(destination).resolve()
    _new_destination(destination, root)
    mapping = {DEFECTS.index(name): i for i, name in enumerate(classes)}
    for split in SPLITS:
        out_split = "val" if split == "valid" else split
        for kind in ("images", "labels"):
            (destination / out_split / kind).mkdir(parents=True, exist_ok=True)
    for row in df.itertuples():
        split = "val" if row.split == "valid" else row.split
        shutil.copy2(root / row.image, destination / split / "images" / Path(row.image).name)
        boxes, errors = parse_boxes(root / row.label)
        if errors:
            raise ValueError(f"Invalid labels in subset: {row.label}")
        lines = [f'{mapping[c]} {x:.8f} {y:.8f} {w:.8f} {h:.8f}' for c, x, y, w, h in boxes if c in mapping]
        (destination / split / "labels" / Path(row.label).name).write_text("\n".join(lines), encoding="utf-8")
    config = {"path": str(destination), "train": "train/images", "val": "val/images", "test": "test/images",
              "names": dict(enumerate(classes)), "nc": len(classes)}
    (destination / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    df.to_csv(destination / "manifest.csv", index=False)
    return destination / "data.yaml"


def oversample_training(dataset: Path, manifest: pd.DataFrame, strategy="brand", seed=42):
    """Make a reproducible train-only list with repeats; original pixels/labels stay intact."""
    train = manifest[manifest.split == "train"].copy()
    if train.empty:
        raise ValueError("No training images")
    if strategy == "brand":
        maximum = train.groupby("brand").size().max()
        balanced = pd.concat([g.sample(n=int(maximum), replace=True, random_state=seed) for _, g in train.groupby("brand")])
    elif strategy == "defect":
        # Weight each image by its rarest annotated class; cap repeats to limit overfitting.
        classes = []
        for row in train.itertuples():
            boxes, _ = parse_boxes(dataset / "train" / "labels" / Path(row.label).name)
            classes.append({b[0] for b in boxes})
        counts = {c: sum(c in s for s in classes) for c in range(len(DEFECTS))}
        maximum = max(counts.values(), default=1)
        repeats = [min(5, max(1, round(max((maximum / counts[c] for c in s), default=1)))) for s in classes]
        balanced = train.loc[train.index.repeat(repeats)]
    else:
        raise ValueError("strategy must be brand or defect")
    paths = [str((dataset / "train" / "images" / Path(p).name).resolve()) for p in balanced.image]
    out = dataset / f"balanced_{strategy}_train.txt"
    out.write_text("\n".join(paths), encoding="utf-8")
    return out


def validate_existing_prepared(destination, split_dir, coverage_path):
    """Reuse a prepared version only when sample membership, labels and splits match."""
    destination, split_dir = Path(destination), Path(split_dir)
    expected = load_manifest(split_dir)
    coverage = read_yaml(coverage_path)
    for name, wanted in (("brand", expected[expected.brand_eligible]), ("defect", eligible_detection(expected, coverage))):
        actual = pd.read_csv(destination/f"{name}_manifest.csv", keep_default_na=False)
        columns = ["image", "split", "brand", "sha256"]
        if name == "defect" and "label_sha256" in wanted and "label_sha256" in actual:
            columns.append("label_sha256")
        try:
            pd.testing.assert_frame_equal(wanted[columns].sort_values("image").reset_index(drop=True),
                                          actual[columns].sort_values("image").reset_index(drop=True), check_dtype=False)
        except AssertionError as exc:
            raise ValueError("Existing prepared dataset differs from the current split/coverage. Choose a new PREPARED_ROOT.") from exc
    report = json.loads((destination/"preparation_report.json").read_text(encoding="utf-8"))
    split_info = json.loads((split_dir/"split_summary.json").read_text(encoding="utf-8"))
    report["split_quality"] = {k: split_info.get(k) for k in ("confirmed_pairs_across_new_splits", "unverified_phash_candidates_across_new_splits")}
    report["split_quality"]["manifest_sha256"] = sha256(split_dir/"manifest.csv")
    save_json(destination/"preparation_report.json",report)
    return report
