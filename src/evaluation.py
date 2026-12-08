from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

from src.data_audit import parse_boxes
from src.data_preparation import coverage_for, build_detection_subset
from src.image_processor import square_pad
from src.utils import BRANDS, DEFECTS, choose_device, save_json, sha256, read_yaml, resolve


def classification_predictions(weights, dataset, split="val", device="auto", imgsz=224):
    from ultralytics import YOLO
    model, device = YOLO(str(weights)), choose_device(device)
    directory = Path(dataset) / split
    rows = []
    for brand_dir in sorted(p for p in directory.iterdir() if p.is_dir()):
        for image in sorted(brand_dir.iterdir()):
            if image.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            result = model.predict(str(image), imgsz=imgsz, device=device, verbose=False)[0]
            probs = result.probs.data.detach().cpu().numpy()
            index = int(probs.argmax())
            rows.append({"image": str(image), "true": brand_dir.name, "pred": result.names[index],
                         "confidence": float(probs[index]), **{f"p_{result.names[i]}": float(p) for i, p in enumerate(probs)}})
    if not rows:
        raise ValueError(f"No evaluation images in {directory}")
    frame = pd.DataFrame(rows)
    frame.attrs.update(weights_sha256=sha256(weights), split=split)
    return frame


def evaluate_brand(predictions, output, threshold, labels=BRANDS):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    y, pred = predictions.true, predictions.pred
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=list(labels), average="macro", zero_division=0)
    _, _, weighted, _ = precision_recall_fscore_support(y, pred, labels=list(labels), average="weighted", zero_division=0)
    accepted = predictions.confidence >= threshold
    summary = {"accuracy": float(accuracy_score(y, pred)), "precision_macro": float(p), "recall_macro": float(r),
               "f1_macro": float(f), "f1_weighted": float(weighted), "threshold": float(threshold),
               "accepted_coverage": float(accepted.mean()),
               "accepted_accuracy": float((y[accepted] == pred[accepted]).mean()) if accepted.any() else None,
               "missing_true_classes": sorted(set(labels) - set(y)),
               "weights_sha256": predictions.attrs.get("weights_sha256"),
               "split": predictions.attrs.get("split"),
               "report": classification_report(y, pred, labels=list(labels), output_dict=True, zero_division=0)}
    predictions.to_csv(output / "predictions.csv", index=False)
    predictions[y != pred].to_csv(output / "errors.csv", index=False)
    cm = confusion_matrix(y, pred, labels=list(labels))
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(output / "confusion_matrix.csv")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(xticks_rotation=30)
    plt.savefig(output / "confusion_matrix.png", bbox_inches="tight")
    plt.close()
    save_json(output / "metrics.json", summary)
    return summary


def select_brand_threshold(validation, min_precision=.95, min_accepted=5, unknown_validation=None):
    """Use ONLY validation. Known data alone measures selective prediction, not OOD ability."""
    rows = []
    for threshold in np.linspace(.25, 1.0, 151):
        accepted = validation.confidence >= threshold
        precision = float((validation.true[accepted] == validation.pred[accepted]).mean()) if accepted.any() else 0.
        row = {"threshold": float(threshold), "accepted": int(accepted.sum()), "precision": precision,
               "coverage": float(accepted.mean())}
        if unknown_validation is not None:
            row["unknown_recall"] = float((unknown_validation.confidence < threshold).mean())
        rows.append(row)
    candidates = [r for r in rows if r["precision"] >= min_precision and r["accepted"] >= min_accepted]
    if not candidates:
        raise ValueError("Validation cannot meet selective precision requirement; no calibrated threshold produced")
    # With actual unknown validation, maximize balanced known coverage/unknown rejection.
    best = max(candidates, key=lambda r: (r["coverage"] + r.get("unknown_recall", 0), -r["threshold"]))
    return best, pd.DataFrame(rows)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0])*max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0])*max(0, b[3]-b[1])
    return inter / max(area_a + area_b - inter, 1e-12)


def match_boxes(truth, predictions, threshold=.5, iou_threshold=.5, nc=5):
    """Greedy confidence-ordered, class-aware one-to-one matching for operational P/R/F1."""
    tp, fp, fn = np.zeros(nc, int), np.zeros(nc, int), np.zeros(nc, int)
    used = set()
    for pred in sorted((p for p in predictions if p["confidence"] >= threshold), key=lambda p: -p["confidence"]):
        cls = pred["class_id"]
        candidates = [(iou(pred["bbox"], gt["bbox"]), idx) for idx, gt in enumerate(truth)
                      if idx not in used and gt["class_id"] == cls]
        overlap, idx = max(candidates, default=(0., -1))
        if overlap >= iou_threshold and idx >= 0:
            tp[cls] += 1
            used.add(idx)
        else:
            fp[cls] += 1
    for idx, gt in enumerate(truth):
        if idx not in used:
            fn[gt["class_id"]] += 1
    return tp, fp, fn


def detection_records(weights, root, manifest, split="valid", device="auto"):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    records = []
    root = Path(root)
    for row in manifest[manifest.split == split].itertuples():
        image = cv2.imdecode(np.fromfile(root / row.image, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable image {row.image}")
        h, w = image.shape[:2]
        boxes, errors = parse_boxes(root / row.label)
        if errors:
            raise ValueError(errors)
        gt = [{"class_id": c, "bbox": [(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h]} for c, x, y, bw, bh in boxes]
        output = model.predict(image, conf=.001, device=choose_device(device), verbose=False)[0]
        pred = [{"class_id": int(b.cls.item()), "confidence": float(b.conf.item()),
                 "bbox": b.xyxy[0].detach().cpu().tolist()} for b in output.boxes]
        records.append({"image": row.image, "brand": row.brand, "truth": gt, "predictions": pred})
    return records


def operating_metrics(records, threshold=.5, classes=DEFECTS):
    tp, fp, fn = np.zeros(len(classes), int), np.zeros(len(classes), int), np.zeros(len(classes), int)
    errors = []
    for row in records:
        a, b, c = match_boxes(row["truth"], row["predictions"], threshold, nc=len(classes))
        tp += a; fp += b; fn += c
        if b.sum() or c.sum():
            errors.append({"image": row["image"], "brand": row["brand"], "fp": int(b.sum()), "fn": int(c.sum())})
    precision = tp / np.maximum(tp+fp, 1)
    recall = tp / np.maximum(tp+fn, 1)
    f1 = 2*precision*recall / np.maximum(precision+recall, 1e-12)
    table = pd.DataFrame({"class": classes, "tp": tp, "fp": fp, "fn": fn, "support": tp+fn,
                          "precision": precision, "recall": recall, "f1": f1})
    return table, pd.DataFrame(errors, columns=["image", "brand", "fp", "fn"])


def select_defect_threshold(records, split="valid"):
    if split != "valid":
        raise ValueError("Threshold selection is only allowed on validation")
    if not records:
        raise ValueError("No validation detection records")
    rows = []
    for threshold in np.linspace(.1, .9, 33):
        table, _ = operating_metrics(records, float(threshold))
        present = table.support > 0
        if not present.any():
            raise ValueError("Validation has no ground-truth boxes")
        rows.append({"threshold": float(threshold), "macro_f1": float(table.loc[present, "f1"].mean())})
    best = max(rows, key=lambda r: (r["macro_f1"], -r["threshold"]))
    return best, pd.DataFrame(rows)


def evaluate_detection(weights, root, manifest, coverage, output, split="test", threshold=.5,
                       provisional=False, device="auto"):
    from ultralytics import YOLO
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    selected = manifest[manifest.split == split].copy()
    available = sorted(selected.brand.unique())
    complete = [b for b in available if coverage_for(coverage, b) == set(DEFECTS)]
    if not provisional:
        selected = selected[selected.brand.isin(complete)]
    if selected.empty:
        result = {"status": "blocked", "reason": "No fully annotated brands for all five classes in requested split",
                  "split": split, "available_brands": available, "complete_brands": complete}
        save_json(output / "status.json", result)
        return result
    data_yaml = build_detection_subset(root, selected, output / "dataset")
    model = YOLO(str(weights))
    result = model.val(data=str(data_yaml), split="val" if split == "valid" else split,
                       conf=.001, device=choose_device(device), plots=True, project=str(output), name="yolo_metrics")
    # mAP integrates scores; operational threshold metrics are reported separately.
    metrics = {k: float(v) for k, v in result.results_dict.items()}
    records = detection_records(weights, root, selected, split, device)
    table, errors = operating_metrics(records, threshold)
    table.to_csv(output / "per_class_operating_metrics.csv", index=False)
    errors.to_csv(output / "errors.csv", index=False)
    save_json(output / "records.json", records)
    per_ap = [{"class": DEFECTS[int(cls)], "mAP50": float(result.box.ap50[i]), "mAP50_95": float(result.box.ap[i])}
              for i, cls in enumerate(result.box.ap_class_index)]
    pd.DataFrame(per_ap).to_csv(output / "per_class_ap.csv", index=False)
    per_brand = []
    for brand in sorted(selected.brand.unique()):
        brand_records = [r for r in records if r["brand"] == brand]
        t, _ = operating_metrics(brand_records, threshold)
        t.insert(0, "brand", brand)
        per_brand.append(t)
        # Brand-specific AP/PR/confusion matrices, with the same frozen threshold policy.
        byaml = build_detection_subset(root, selected[selected.brand == brand], output / f"dataset_{brand}")
        bm = model.val(data=str(byaml), split="val" if split == "valid" else split, conf=.001,
                       device=choose_device(device), plots=True, project=str(output), name=f"yolo_{brand}")
        save_json(output / f"ap_{brand}.json", {k: float(v) for k, v in bm.results_dict.items()})
    pd.concat(per_brand).to_csv(output / "per_brand_operating_metrics.csv", index=False)
    metrics.update(status="provisional_partial_annotations" if provisional else "complete_annotation_evaluation",
                   weights_sha256=sha256(weights),
                   split=split, threshold=threshold, images=len(selected), brands=sorted(selected.brand.unique()),
                   annotation_warning="Partial labels can bias FP/FN and AP" if provisional else "")
    save_json(output / "metrics.json", metrics)
    return metrics


def calibrate(weights_brand, weights_defect, classification_dir, root, manifest, coverage, output, device="auto", provisional=False):
    """Produces operational artifact only when full-label validation evidence exists."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    val = classification_predictions(weights_brand, classification_dir, "val", device)
    brand_best, curve = select_brand_threshold(val)
    curve.to_csv(output / "brand_threshold_search.csv", index=False)
    val.to_csv(output / "brand_validation_predictions.csv", index=False)
    preparation = Path(classification_dir).parent / "preparation_report.json"
    split_quality = json.loads(preparation.read_text(encoding="utf-8")).get("split_quality", {}) if preparation.is_file() else {}
    split_review = read_yaml(resolve("configs/split_review.yaml"))
    split_verified = bool(split_quality and (split_quality.get("unverified_phash_candidates_across_new_splits") == 0 or
        (split_review.get("evidence", "").strip() and split_review.get("manifest_sha256") == split_quality.get("manifest_sha256"))))
    if not split_verified and not provisional:
        status = {"calibrated": False, "source_split": "valid", "brand_threshold": brand_best["threshold"],
                  "note": "Review unresolved near-duplicate/session leakage before operational calibration.", "split_quality": split_quality}
        save_json(output / "calibration.json", status)
        return status
    valid = manifest[(manifest.split == "valid") & manifest.brand.map(lambda b: coverage_for(coverage, b) == set(DEFECTS))]
    incomplete = valid.empty
    if incomplete and provisional:
        valid = manifest[manifest.split == "valid"]
    if valid.empty:
        status = {"calibrated": False, "source_split": "valid", "brand_threshold": brand_best["threshold"],
                  "note": "No fully verified detection validation brands; operational calibration blocked."}
        save_json(output / "calibration.json", status)
        return status
    records = detection_records(weights_defect, root, valid, "valid", device)
    present_classes = {g["class_id"] for r in records for g in r["truth"]}
    if present_classes != set(range(len(DEFECTS))):
        status = {"calibrated": False, "source_split": "valid", "brand_threshold": brand_best["threshold"],
                  "missing_defect_classes": [DEFECTS[i] for i in sorted(set(range(len(DEFECTS)))-present_classes)],
                  "note": "Validation has no examples for some defect classes; cannot calibrate five-class inspection."}
        save_json(output / "calibration.json", status)
        return status
    defect_best, curve = select_defect_threshold(records)
    curve.to_csv(output / "defect_threshold_search.csv", index=False)
    artifact = {"calibrated": not incomplete and split_verified, "provisional": incomplete or not split_verified, "source_split": "valid", "brand_threshold": brand_best["threshold"],
                "defect_threshold": defect_best["threshold"], "review_threshold": .1,
                "brand_sha256": sha256(weights_brand), "defect_sha256": sha256(weights_defect),
                "brand_selection": brand_best, "defect_selection": defect_best,
                "unknown_evaluation": "Not established by known-only validation; use leave-one-brand-out experiment.",
                "annotation_validated_brands": [] if incomplete else sorted(valid.brand.unique()),
                "split_verified": split_verified,
                "note": "Exploratory threshold; incomplete annotation or unresolved split similarity; cannot enable PASS" if incomplete or not split_verified else "Validation calibration with complete annotation and split review evidence"}
    save_json(output / "calibration.json", artifact)
    return artifact


def unknown_metrics(known, unknown, threshold):
    if len(known) == 0 or len(unknown) == 0:
        raise ValueError("Both known and unknown evaluation sets are required")
    labels = np.r_[np.zeros(len(known)), np.ones(len(unknown))]
    scores = 1 - np.r_[known.confidence.to_numpy(), unknown.confidence.to_numpy()]
    return {"auroc_unknown": float(roc_auc_score(labels, scores)),
            "unknown_rejection_recall": float((unknown.confidence < threshold).mean()),
            "known_acceptance_rate": float((known.confidence >= threshold).mean()),
            "unknown_false_acceptance_rate": float((unknown.confidence >= threshold).mean()),
            "threshold": float(threshold)}


def benchmark_pipeline(pipeline, images, options, warmup=2):
    if not images:
        raise ValueError("No benchmark images")
    for i in range(warmup):
        pipeline.inspect(images[i % len(images)], **options)
    latencies, full_latencies = [], []
    for image in images:
        start = time.perf_counter()
        result = pipeline.inspect(image, **options)
        elapsed = (time.perf_counter()-start)*1000
        latencies.append(elapsed)
        if result.get("models_executed"): full_latencies.append(elapsed)
    return {"samples": len(images), "warmup": warmup, "mean_ms": float(np.mean(latencies)),
            "p50_ms": float(np.percentile(latencies, 50)), "p95_ms": float(np.percentile(latencies, 95)),
            "full_model_calls": len(full_latencies), "quality_or_scope_skips": len(latencies)-len(full_latencies),
            "mean_full_model_pipeline_ms": float(np.mean(full_latencies)) if full_latencies else None,
            "serial_fps": 1000/float(np.mean(latencies)), "includes": "quality+brand+defects+decision; excludes IO/render"}
