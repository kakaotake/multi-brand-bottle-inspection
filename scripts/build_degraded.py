"""Create extra low-quality images for one split in five groups. Does not run or evaluate the project's models.

    python -m scripts.build_degraded --data-root ../data
    # No original data on this machine: vn-product-qc plus Roboflow exports of coca-cola-bottle (v9 originals, v14 at 640 px)
    python -m scripts.build_degraded --qc-root ../vn-product-qc --coca-root datasets/coca_roboflow

Every output keeps the split of its source frame, so nothing leaks between train, validation and test.
Test: every source gets all five groups. Train/valid: one group per source, to stay near a 1:1 ratio with clean images.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.degradation import GROUPS, LEVELS, MAX_GT_COVER, degrade
from src.utils import BRANDS, DEFECTS, SPLITS, resolve, save_json, sha256

RON_CLASSES = {2: 3, 3: 1, 4: 0, 5: 4, 6: 2}          # vn-product-qc/data/raw/ron88 -> project IDs (0/1 are bottles)
LAVIE_CLASSES = {1: 0, 2: 2, 3: 1, 4: 3}              # vn-product-qc/data/raw/defect -> project IDs (0 is bottle)
COCO_BOTTLE = 39


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return image


def write_jpeg(path, image, quality=95):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError(f"Cannot encode {path}")
    data.tofile(path)


def read_labels(path):
    return [(int(v[0]), *map(float, v[1:5])) for v in (line.split() for line in path.read_text(encoding="utf-8-sig").splitlines()) if v]


def pixel_boxes(labels, w, h):
    return [((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h) for _, x, y, bw, bh in labels]


def source_id(name):
    return re.sub(r"\.rf\..*$", "", Path(name).name)


def from_data_root(row, root):
    path = root / row["image"]
    if not path.is_file():
        return None
    if sha256(path) != row["sha256"]:
        raise ValueError(f"Image differs from the audited manifest: {row['image']}")
    return {"path": path, "labels": read_labels(root / row["label"]), "bottle": None, "exact": True}


def from_ron88(row, qc):
    name = Path(row["image"]).name.removeprefix("ron88_")
    for part in ("train", "val"):
        path = qc / "data/raw/ron88/images" / part / name
        if path.is_file() and sha256(path) == row["sha256"]:
            raw = read_labels(qc / "data/raw/ron88/labels" / part / f"{path.stem}.txt")
            labels = [(RON_CLASSES[c], *rest) for c, *rest in raw if c in RON_CLASSES]
            bottles = [tuple(rest) for c, *rest in raw if c not in RON_CLASSES]
            return {"path": path, "labels": labels, "bottle": max(bottles, key=lambda b: b[2] * b[3], default=None), "exact": True}
    return None


def strip_letterbox(image, labels):
    """640x640 Roboflow export of a 720x1280 frame: remove the 140 px side bars and remap boxes."""
    if image.shape[:2] != (640, 640):
        raise ValueError("Unexpected La Vie export size")
    return image[:, 140:500].copy(), [(c, (x * 640 - 140) / 360, y, bw * 640 / 360, bh) for c, x, y, bw, bh in labels]


def phash(image):
    import imagehash
    from PIL import Image
    return imagehash.phash(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))


def from_lavie(row, variants, truth):
    """Pick the export closest to the original frame: least rotated/flipped and most similar in brightness."""
    import imagehash
    best = None
    for path in variants.get(source_id(row["image"]).removeprefix("lavie_"), []):
        raw = read_labels(path.parent.parent / "labels" / f"{path.stem}.txt")
        full = read_image(path)
        image, labels = strip_letterbox(full, [(LAVIE_CLASSES[c], *r) for c, *r in raw if c in LAVIE_CLASSES])
        if sorted(b[0] for b in labels) != sorted(t[0] for t in truth):
            continue
        if not all(0 <= x - w / 2 and x + w / 2 <= 1 for _, x, _, w, _ in labels):
            continue
        corners = lambda boxes: sorted((c, x - w / 2, y - h / 2, x + w / 2, y + h / 2) for c, x, y, w, h in boxes)
        box_error = max((abs(a - b) for p, q in zip(corners(truth), corners(labels)) for a, b in zip(p[1:], q[1:])), default=0.)
        if not truth:                                      # no box to compare: reject flipped copies by appearance
            box_error = (imagehash.hex_to_hash(row["phash"]) - phash(image)) / 200
        side = max(float(full[:, 100:138].std()), float(full[:, 502:540].std())) / 255   # content there means rotation
        score = box_error + side + abs(float(image.mean()) - float(row["brightness"])) / 255
        if box_error <= .04 and side <= .02 and (best is None or score < best["score"]):
            best = {"path": path, "labels": labels, "bottle": None, "exact": False, "score": score, "crop": True}
    return best


def from_coca(row, variants, truth):
    """Original file when an export still has it, otherwise the unflipped 640 px copy. Boxes are the audited ones."""
    import imagehash
    paths = variants.get(source_id(row["image"]).removeprefix("coca_"), [])
    w, h = int(row["width"]), int(row["height"])
    labels = list(truth)
    if len(labels) != int(row["box_count"]):
        raise ValueError(f"Audited boxes are incomplete: {row['image']}")
    for path in paths:
        if sha256(path) == row["sha256"]:
            return {"path": path, "labels": labels, "bottle": None, "exact": True}
    wanted, best = imagehash.hex_to_hash(row["phash"]), None
    for path in paths:
        image = read_image(path)
        same_shape = abs(image.shape[1] / image.shape[0] - w / h) < .01
        distance = wanted - phash(image)
        if same_shape and distance <= 6 and (best is None or distance < best["score"]):
            best = {"path": path, "labels": labels, "bottle": None, "exact": False, "score": distance}
    return best


def load_source(item):
    image = read_image(item["path"])
    return image[:, 140:500].copy() if item.get("crop") else image


def stratified(items, limit):
    """Round-robin over (first defect, recording) so a cap does not favour one video or one class."""
    if not limit or len(items) <= limit:
        return items
    buckets = defaultdict(list)
    for item in sorted(items, key=lambda i: (i.get("score", 0), i["source"])):
        buckets[(item["labels"][0][0] if item["labels"] else -1, item["source"].split("_mp4")[0])].append(item)
    by_class = defaultdict(list)
    for (cls, _), bucket in sorted(buckets.items()):
        by_class[cls].append(bucket)
    queues = []
    for group in by_class.values():
        depth = max(map(len, group))
        queues.append([b[i] for i in range(depth) for b in group if i < len(b)])
    picked = [q[i] for i in range(max(map(len, queues))) for q in queues if i < len(q)]
    return picked[:limit]


def locate_bottles(items, weights):
    """A generic COCO detector is used only to know WHERE to draw; it creates no label."""
    missing = [i for i in items if i["bottle"] is None]
    if not missing:
        return
    from ultralytics import YOLO
    model = YOLO(str(weights))
    for item in missing:
        result = model.predict(load_source(item), conf=.05, classes=[COCO_BOTTLE], verbose=False)[0]
        found = list(zip(result.boxes.conf.tolist(), result.boxes.xywhn.tolist()))
        centers = [(x, y) for _, x, y, _, _ in item["labels"]]
        good = [(c, b) for c, b in found if all(abs(x - b[0]) <= b[2] / 2 + .02 and abs(y - b[1]) <= b[3] / 2 + .04 for x, y in centers)]
        if good:
            item["bottle"], item["bottle_source"] = tuple(max(good)[1]), "coco_detector"
        else:
            x = float(np.mean([c[0] for c in centers])) if centers else .5
            h, w = load_source(item).shape[:2]
            item["bottle"], item["bottle_source"] = (x, .5, min(.4, .7 * h / w * .35), .7), "estimated"


def contact_sheet(rows, output, path):
    """One row per group, one column per type x level."""
    tile, lines = 340, []
    for group in GROUPS:
        cells = []
        for kind in GROUPS[group][1]:
            for level in LEVELS:
                pool = [r for r in rows if (r["group"], r["type"], r["level"]) == (group, kind, level)]
                if not pool:
                    cells.append(np.full((tile + 24, round(tile * 9 / 16) + 4, 3), 255, np.uint8))
                    continue
                row = pool[(level * 5 + 3) % len(pool)]
                image = read_image(output / row["image"])
                h, w = image.shape[:2]
                for _, x, y, bw, bh in read_labels(output / row["label"]):
                    cv2.rectangle(image, (round((x - bw / 2) * w), round((y - bh / 2) * h)),
                                  (round((x + bw / 2) * w), round((y + bh / 2) * h)), (0, 255, 0), max(1, h // 320))
                scale = tile / h                           # keep full height, crop landscape frames around the bottle
                image = cv2.resize(image, (round(w * scale), tile), interpolation=cv2.INTER_AREA)
                width = round(tile * 9 / 16)
                left = int(np.clip(row["bottle_xywhn"][0] * image.shape[1] - width / 2, 0, max(0, image.shape[1] - width)))
                cell = image[:, left:left + width]
                cell = cv2.copyMakeBorder(cell, 22, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                cv2.putText(cell, f"{kind} L{level}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 1, cv2.LINE_AA)
                cells.append(cell)
        lines.append(np.hstack(cells))
    write_jpeg(path, np.vstack(lines), 90)


def build(sources, output, seed, workers, groups_per_image):
    jobs = []
    for group_no, (group, (_, kinds)) in enumerate(GROUPS.items()):
        for folder in ("images", "labels", "brands"):
            (output / group / folder).mkdir(parents=True, exist_ok=True)
        for i, item in enumerate(sources):
            if groups_per_image == 1 and i % len(GROUPS) != group_no:
                continue
            # 3 types x 3 levels, evenly spread over each brand
            cell = (i // len(GROUPS) if groups_per_image == 1 else i + group_no * 2) % 9
            jobs.append((group_no, group, kinds[cell % 3], LEVELS[cell // 3], i, item))

    def run(job):
        group_no, group, kind, level, i, item = job
        image = load_source(item)
        h, w = image.shape[:2]
        bottle = pixel_boxes([(0, *item["bottle"])], w, h)[0]
        out, info = degrade(image, group, kind, level, [seed, group_no, i], bottle, pixel_boxes(item["labels"], w, h))
        stem = f"{item['brand']}_{i:04d}_{kind}_l{level}"
        image_path, label_path = f"{group}/images/{stem}.jpg", f"{group}/labels/{stem}.txt"
        write_jpeg(output / image_path, out)
        (output / label_path).write_text("".join(f"{c} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}\n" for c, x, y, bw, bh in item["labels"]), encoding="utf-8")
        (output / group / "brands" / f"{stem}.txt").write_text(item["brand"] + "\n", encoding="utf-8")
        return {"image": image_path, "label": label_path, "brand": item["brand"], "group": group, "type": kind, "level": level,
                "defects": "|".join(DEFECTS[b[0]] for b in item["labels"]), "box_count": len(item["labels"]),
                # Empty labels are unverified in this project, so such images are for brand tests only.
                "detection_eligible": bool(item["labels"]), "width": w, "height": h,
                "bottle_cover": round(info["bottle_cover"], 4), "max_defect_cover": round(info["max_defect_cover"], 4),
                "params": json.dumps(info["params"]), "source_image": item["source"], "source_exact_copy": item["exact"],
                "bottle_box_source": item.get("bottle_source", "annotation"), "bottle_xywhn": item["bottle"]}

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(run, jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--groups-per-image", type=int, choices=(1, 5), help="Default: 5 for test, 1 for train/valid")
    parser.add_argument("--data-root", help="Original dataset (all brands)")
    parser.add_argument("--qc-root", help="vn-product-qc folder, used for test frames that --data-root does not provide")
    parser.add_argument("--coca-root", help="Folder with one or more extracted Roboflow exports of coca-cola-bottle")
    parser.add_argument("--manifest", default="results/resplit/manifest.csv")
    parser.add_argument("--output", help="Default: datasets/<split>_degraded_v2")
    parser.add_argument("--max-per-brand", type=int, help="0 = every available frame. Default: 150 for test, 0 for train/valid")
    parser.add_argument("--bottle-weights", default="yolo11n.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if not (args.data_root or args.qc_root or args.coca_root):
        parser.error("give --data-root, --qc-root and/or --coca-root")
    is_test = args.split == "test"
    groups_per_image = args.groups_per_image or (5 if is_test else 1)
    limit = args.max_per_brand if args.max_per_brand is not None else (150 if is_test else 0)
    seed = args.seed + {"test": 0, "train": 1000, "valid": 2000}[args.split]   # marks must not repeat across splits
    output = resolve(args.output or f"datasets/{args.split}_degraded_v2")
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"Output is not empty, choose a new version: {output}")

    with resolve(args.manifest).open(encoding="utf-8") as f:
        wanted = [r for r in csv.DictReader(f) if r["split"] == args.split and r["brand_eligible"] == "True" and r["review_missing"] == "False"]
    frames = {}
    for row in wanted:                                     # one row per frame: prefer the native size over 640x640 augmented copies
        key = (row["brand"], source_id(row["image"]))
        if key not in frames or int(row["height"]) * int(row["width"]) > int(frames[key]["height"]) * int(frames[key]["width"]):
            frames[key] = row
    wanted = list(frames.values())
    data_root = resolve(args.data_root) if args.data_root else None
    qc = resolve(args.qc_root) if args.qc_root else None
    variants, coca, truth = defaultdict(list), defaultdict(list), defaultdict(list)
    if args.coca_root:
        for path in resolve(args.coca_root).glob("**/images/*.jpg"):
            coca[source_id(path.name)].append(path)
    if qc:
        for path in (qc / "data/raw/defect").glob("*/images/*.jpg"):
            variants[source_id(path.name)].append(path)
    with resolve("results/data_audit/boxes.csv").open(encoding="utf-8") as f:
        for box in csv.DictReader(f):
            truth[box["image"]].append((int(box["class_id"]), *(float(box[k]) for k in "xywh")))

    def find(row):
        item = from_data_root(row, data_root) if data_root else None
        if item is None and coca and row["brand"] == "coca":
            item = from_coca(row, coca, truth.get(row["image"], []))
        if item is None and qc:
            item = (from_lavie(row, variants, truth.get(row["image"], [])) if row["brand"] == "lavie"
                    else from_ron88(row, qc) if row["brand"] in ("ron88", "other_brand") else None)
        if item:
            if item["exact"] and len(item["labels"]) != int(row["box_count"]):
                raise ValueError(f"Label count differs from the manifest: {row['image']}")
            item.update(brand=row["brand"], source=row["image"])
        return item

    with ThreadPoolExecutor(args.workers) as pool:
        found = [i for i in pool.map(find, wanted) if i]
    sources = []
    for brand in BRANDS:
        mine = [i for i in found if i["brand"] == brand]
        print(f"{brand}: {len(mine)}/{sum(r['brand'] == brand for r in wanted)} {args.split} frames available")
        sources += stratified(mine, limit)
    if not sources:
        raise SystemExit("No source image found")
    locate_bottles(sources, args.bottle_weights)
    output.mkdir(parents=True, exist_ok=True)
    rows = build(sources, output, seed, args.workers, groups_per_image)

    with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "bottle_xywhn"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    for name in ("all", *GROUPS):
        chosen = [r for r in rows if r["detection_eligible"] and name in ("all", r["group"])]
        listing = f"{args.split}_{name}.txt"
        (output / listing).write_text("".join(f"./{r['image']}\n" for r in chosen), encoding="utf-8")
        if is_test:
            # No "path" key: Ultralytics then resolves from this file's folder on any machine. It also insists on
            # train/val keys; they repeat the test list and must never be used for training.
            config = {"train": listing, "val": listing, "test": listing, "nc": len(DEFECTS), "names": dict(enumerate(DEFECTS))}
            (output / f"data_{name}.yaml").write_text("# TEST ONLY - do not train on this set.\n" + yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    count = lambda *keys: {"/".join(map(str, k)): n for k, n in sorted(Counter(tuple(r[x] for x in keys) for r in rows).items())}
    save_json(output / "summary.json", {
        "purpose": f"Additional low-quality {args.split} images; synthetic degradations of {args.split}-split frames; no model was evaluated",
        "split": args.split, "groups_per_image": groups_per_image, "seed": seed, "images": len(rows), "source_images": len(sources), "max_defect_cover_allowed": MAX_GT_COVER,
        "source_images_by_brand": dict(Counter(i["brand"] for i in sources)),
        "byte_exact_source_images_by_brand": dict(Counter(i["brand"] for i in sources if i["exact"])),
        "missing_brands": [b for b in BRANDS if not any(i["brand"] == b for i in sources)],
        "by_group": count("group"), "by_group_type": count("group", "type"), "by_group_level": count("group", "level"),
        "by_group_brand": count("group", "brand"),
        "defect_boxes": dict(Counter(d for r in rows for d in r["defects"].split("|") if d)),
        "detection_eligible_images": sum(r["detection_eligible"] for r in rows),
        "bottle_box_source": dict(Counter(i.get("bottle_source", "annotation") for i in sources))})
    contact_sheet(rows, output, output / "preview.jpg")
    print(f"{len(rows)} images -> {output}")


if __name__ == "__main__":
    main()
