"""Read-only audit of the supplied dataset; never infer clean labels from emptiness."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import hashlib
import re

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from src.utils import BRANDS, DEFECTS, SPLITS, ordered_names, read_yaml, save_json, sha256

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def source_layout(root: Path) -> dict:
    detection = read_yaml(root / "data.yaml")
    brands = read_yaml(root / "brands.yaml")
    if ordered_names(detection) != list(DEFECTS) or ordered_names(brands) != list(BRANDS):
        raise ValueError("Actual YAML class mappings differ from the project's standardized classes")
    result = {}
    for split in SPLITS:
        key = "val" if split == "valid" else split
        images = (root / detection[key]).resolve()
        brand_dir = (root / brands[key]).resolve()
        if not images.is_relative_to(root) or not brand_dir.is_relative_to(root):
            raise ValueError("Source paths must stay inside data_root")
        result[split] = {"images": images, "labels": images.parent / "labels", "brands": brand_dir}
        for path in result[split].values():
            if not path.is_dir():
                raise FileNotFoundError(f"Missing dataset directory: {path}")
    return result


def parse_boxes(path: Path, nc=5):
    boxes, errors = [], []
    if not path.is_file():
        return [], ["missing_label"]
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            parts = [float(x) for x in line.split()]
            if len(parts) != 5 or not np.isfinite(parts).all():
                raise ValueError("expected five finite numbers")
            cls, x, y, w, h = parts
            if cls != int(cls) or not 0 <= cls < nc:
                raise ValueError("invalid class ID")
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError("invalid normalized coordinates")
            eps = 1e-5
            if x - w/2 < -eps or y - h/2 < -eps or x + w/2 > 1+eps or y + h/2 > 1+eps:
                raise ValueError("box outside image")
            boxes.append((int(cls), x, y, w, h))
        except (ValueError, OverflowError) as e:
            errors.append(f"line {line_no}: {e}")
    return boxes, errors


class BKTree:
    """Hamming-distance index for perceptual duplicate candidates."""
    def __init__(self):
        self.root = None

    def add(self, value, index):
        if self.root is None:
            self.root = [value, [index], {}]
            return
        node = self.root
        while True:
            distance = (value ^ node[0]).bit_count()
            if distance == 0:
                node[1].append(index)
                return
            if distance not in node[2]:
                node[2][distance] = [value, [index], {}]
                return
            node = node[2][distance]

    def query(self, value, radius):
        todo = [self.root] if self.root else []
        while todo:
            val, indices, children = todo.pop()
            distance = (value ^ val).bit_count()
            if distance <= radius:
                for idx in indices:
                    yield idx, distance
            todo.extend(n for d, n in children.items() if distance-radius <= d <= distance+radius)


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while x != self.parent[x]:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        self.parent[self.find(y)] = self.find(x)


def audit_dataset(root: str | Path, output: str | Path, phash_radius=4, verify_near=True) -> dict:
    root, output = Path(root).resolve(), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    layout = source_layout(root)
    review_file = root / "review_missing_annotations.txt"
    if not review_file.is_file():
        raise FileNotFoundError("Required review_missing_annotations.txt is missing")
    review = {s.strip().replace("\\", "/") for s in review_file.read_text(encoding="utf-8-sig").splitlines()
              if s.strip() and not s.lstrip().startswith("#")}
    rows, box_rows, issues = [], [], []
    for split, paths in layout.items():
        images = sorted(p for p in paths["images"].iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        stems = set()
        for path in images:
            rel = path.relative_to(root).as_posix()
            if path.stem in stems:
                issues.append({"image": rel, "issue": "duplicate_stem"})
            stems.add(path.stem)
            label_path, brand_path = paths["labels"] / f"{path.stem}.txt", paths["brands"] / f"{path.stem}.txt"
            brand = brand_path.read_text(encoding="utf-8-sig").strip() if brand_path.is_file() else ""
            boxes, errors = parse_boxes(label_path)
            if brand not in BRANDS:
                errors.append("missing_or_invalid_brand")
            row = {"image": rel, "label": label_path.relative_to(root).as_posix(), "split": split,
                   "brand": brand, "review_missing": rel in review, "box_count": len(boxes),
                   "label_valid": not errors, "brand_valid": brand in BRANDS,
                   "image_valid": False, "sha256": sha256(path), "pixel_sha256": "", "phash": "",
                   "label_sha256": sha256(label_path) if label_path.is_file() else "",
                   "brand_sha256": sha256(brand_path) if brand_path.is_file() else "",
                   "source_id": re.sub(r"\.rf\.[^.]+$", "", path.stem),
                   "width": 0, "height": 0, "brightness": 0.0, "blur": 0.0}
            try:
                with Image.open(path) as im:
                    # Do not rotate original detection images: boxes refer to stored pixels.
                    rgb = np.asarray(im.convert("RGB"))
                    row.update(image_valid=True, width=im.width, height=im.height,
                               phash=str(imagehash.phash(im)),
                               pixel_sha256=hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest())
                    thumb = cv2.resize(rgb, (128, 128))
                    gray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY)
                    row.update(brightness=float(gray.mean()), blur=float(cv2.Laplacian(gray, cv2.CV_64F).var()))
                    if im.getexif().get(274, 1) != 1:
                        errors.append("nontrivial_exif_orientation_review_required")
                        row["image_valid"] = False
            except (OSError, ValueError, Image.DecompressionBombError) as e:
                errors.append(f"corrupt_image: {e}")
            for message in errors:
                issues.append({"image": rel, "issue": message})
            for cls, x, y, w, h in boxes:
                box_rows.append({"image": rel, "split": split, "brand": brand, "class_id": cls,
                                 "defect": DEFECTS[cls], "x": x, "y": y, "w": w, "h": h})
            rows.append(row)
        print(f"Audited {split}: {len(images)} images", flush=True)
        for kind in ("labels", "brands"):
            for orphan in paths[kind].glob("*.txt"):
                if orphan.stem not in stems:
                    issues.append({"image": orphan.relative_to(root).as_posix(), "issue": f"orphan_{kind}"})
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("Dataset contains no supported images")
    unknown_review = sorted(review - set(df.image))
    issues.extend({"image": p, "issue": "review_entry_image_not_found"} for p in unknown_review)
    uf, tree, pairs = UnionFind(len(rows)), BKTree(), []
    indices = {col: {} for col in ("sha256", "pixel_sha256", "source_id")}
    for i, row in enumerate(rows):
        for col, seen in indices.items():
            value = row[col]
            if not value:
                continue
            if value in seen:
                j = seen[value]
                uf.union(i, j)
                pairs.append({"a": rows[j]["image"], "b": row["image"], "kind": col,
                              "distance": 0, "cross_split": rows[j]["split"] != row["split"]})
            else:
                seen[value] = i
        if row["phash"]:
            value = int(row["phash"], 16)
            for j, distance in tree.query(value, phash_radius):
                uf.union(i, j)
                pairs.append({"a": rows[j]["image"], "b": row["image"], "kind": "phash_candidate",
                              "distance": distance, "cross_split": rows[j]["split"] != row["split"]})
            tree.add(value, i)
    print(f"Duplicate search: {len(pairs)} candidate pairs", flush=True)
    df["duplicate_group"] = [uf.find(i) for i in range(len(rows))]
    # Preserve held-out data: priority test > validation > train, fixed before any modeling.
    priority = {"train": 0, "valid": 1, "test": 2}
    keep_split = df.groupby("duplicate_group").split.agg(lambda s: max(s, key=priority.get)).to_dict()
    df["leakage_keep"] = [r.split == keep_split[r.duplicate_group] for r in df.itertuples()]
    # One representative per group inside each retained split, deterministic path ordering.
    df["representative"] = ~df.duplicated(["duplicate_group", "split"])
    df["brand_eligible"] = df.image_valid & df.brand_valid & df.leakage_keep & df.representative
    df["defect_positive_eligible"] = (df.brand_eligible & df.label_valid & ~df.review_missing & (df.box_count > 0))
    df.to_csv(output / "manifest.csv", index=False)
    boxes = pd.DataFrame(box_rows, columns=["image", "split", "brand", "class_id", "defect", "x", "y", "w", "h"])
    boxes.to_csv(output / "boxes.csv", index=False)
    pd.DataFrame(issues, columns=["image", "issue"]).to_csv(output / "issues.csv", index=False)
    pair_df = pd.DataFrame(pairs, columns=["a", "b", "kind", "distance", "cross_split"])
    pair_df.to_csv(output / "duplicate_candidates.csv.gz", index=False, compression="gzip")
    brand_stats = pd.crosstab(df.split, df.brand).reindex(SPLITS, fill_value=0)
    brand_stats.to_csv(output / "brand_counts.csv")
    boxes.groupby(["split", "brand", "defect"]).size().rename("boxes").to_csv(output / "defect_box_counts.csv")
    boxes.drop_duplicates(["image", "defect"]).groupby(["split", "brand", "defect"]).size().rename("images").to_csv(output / "defect_image_counts.csv")
    df.groupby("brand")[["width", "height", "brightness", "blur", "box_count"]].agg(["mean", "std", "min", "max"]).to_csv(output / "source_comparison.csv")
    expected = {"lavie": 3333, "coca": 863, "ron88": 1400, "other_brand": 100}
    actual = {str(k): int(v) for k, v in df.brand.value_counts().items()}
    summary = {"total_images": len(df), "expected_total": 5696, "brand_counts": actual,
               "matches_provided_statistics": actual == expected and len(df) == 5696,
               "split_counts": {str(k): int(v) for k, v in df.split.value_counts().items()},
               "review_list_count": len(review), "review_missing_images": len(unknown_review),
               "empty_labels": int((df.box_count == 0).sum()), "issues": len(issues),
               "duplicate_candidate_pairs": len(pairs),
               "cross_split_candidate_pairs": int(pair_df.cross_split.sum()) if len(pair_df) else 0,
               "brand_eligible": int(df.brand_eligible.sum()),
               "defect_positive_eligible": int(df.defect_positive_eligible.sum()),
               "phash_radius": phash_radius,
               "source_fingerprint": hashlib.sha256("".join(df.image + df.sha256 + df.label_sha256 + df.brand_sha256).encode()).hexdigest(),
               "config_sha256": {name: sha256(root/name) for name in ("data.yaml", "brands.yaml", "review_missing_annotations.txt")},
               "warnings": ["pHash matches are candidates, not proven duplicates. Conservative grouping may remove distinct similar bottles.",
                            "Source families (.rf variants) are grouped to prevent pre-augmented siblings crossing splits.",
                            "Positive boxes do not establish exhaustive annotation. Empty labels are not verified negatives.",
                            "Original test lacks ron88 and other_brand; report unsupported test classes explicitly."]}
    save_json(output / "summary.json", summary)
    if verify_near:
        from src.duplicate_review import refine_duplicate_groups
        summary = refine_duplicate_groups(root, output)
    return summary


def load_manifest(audit_dir: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(audit_dir) / "manifest.csv", keep_default_na=False)


def read_duplicate_candidates(audit_dir):
    directory = Path(audit_dir)
    compressed = directory/"duplicate_candidates.csv.gz"
    return pd.read_csv(compressed if compressed.is_file() else directory/"duplicate_candidates.csv")
