from __future__ import annotations

import itertools
import shutil
from pathlib import Path

import pandas as pd

from src.data_preparation import build_detection_subset, coverage_for, oversample_training
from src.evaluation import (classification_predictions, evaluate_brand, unknown_metrics,
                            select_brand_threshold, detection_records, operating_metrics,
                            select_defect_threshold)
from src.utils import BRANDS, DEFECTS, choose_device, read_yaml, save_json

MAIN_BRANDS = ("lavie", "coca", "ron88")


def experiment_plan(coverage):
    plans = []
    for source, target in itertools.product(MAIN_BRANDS, repeat=2):
        plans.append({"name": f"single_{source}_to_{target}", "train_brands": [source],
                      "target_brand": target, "augmentation": True, "balance": None})
    for target in MAIN_BRANDS:
        plans.append({"name": f"two_to_{target}", "train_brands": [b for b in MAIN_BRANDS if b != target],
                      "target_brand": target, "augmentation": True, "balance": None})
        for augmentation, balance, suffix in ((True, None, "baseline"), (False, None, "no_aug"),
                                              (True, "brand", "balanced_brand"), (True, "defect", "balanced_defect")):
            plans.append({"name": f"multi_{suffix}_to_{target}", "train_brands": list(MAIN_BRANDS),
                          "target_brand": target, "augmentation": augmentation, "balance": balance})
    for plan in plans:
        involved = set(plan["train_brands"]) | {plan["target_brand"]}
        common = set(DEFECTS)
        for brand in involved:
            common &= coverage_for(coverage, brand)
        # Fix a common class set over ALL three main brands for comparable single/multi results.
        all_common = set.intersection(*(coverage_for(coverage, b) for b in MAIN_BRANDS))
        plan["pairwise_compatible_classes"] = [d for d in DEFECTS if d in common]
        plan["classes"] = [d for d in DEFECTS if d in all_common]
        plan["status"] = "ready" if plan["classes"] else "blocked_missing_coverage_evidence"
    return plans


def run_cross_brand(root, manifest, coverage, output, epochs=None, device="auto", seeds=(42,)):
    from ultralytics import YOLO
    from src.training import train_model
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plans = experiment_plan(coverage)
    save_json(output / "plan.json", plans)
    reports = []
    for plan, seed in itertools.product(plans, seeds):
        report = dict(plan, seed=seed)
        if plan["status"] != "ready":
            reports.append(report)
            continue
        destination = output / f'{plan["name"]}_seed{seed}'
        selected = manifest[((manifest.split.isin(["train", "valid"])) & manifest.brand.isin(plan["train_brands"])) |
                            ((manifest.split == "test") & (manifest.brand == plan["target_brand"]))].copy()
        if any((selected.split == split).sum() == 0 for split in ("train", "valid", "test")):
            report["status"] = "blocked_empty_split"
            reports.append(report)
            continue
        yaml_path = build_detection_subset(root, selected, destination / "dataset", plan["classes"])
        if plan["balance"]:
            train_list = oversample_training(yaml_path.parent, selected, plan["balance"], seed)
            import yaml
            config = read_yaml(yaml_path)
            config["train"] = str(train_list)
            yaml_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        best = train_model("defect", yaml_path, name=destination.name, epochs=epochs,
                           augmentation=plan["augmentation"], device=device, promote=False,
                           project=str(output / "training"), seed=seed)
        local = selected.copy()
        for split in ("train", "valid", "test"):
            mask = local.split == split
            folder = "val" if split == "valid" else split
            local.loc[mask, "image"] = local.loc[mask, "image"].map(lambda p: f"{folder}/images/{Path(p).name}")
            local.loc[mask, "label"] = local.loc[mask, "label"].map(lambda p: f"{folder}/labels/{Path(p).name}")
        validation = detection_records(best, yaml_path.parent, local, "valid", device)
        threshold, curve = select_defect_threshold(validation)
        curve.to_csv(destination / "threshold_search_validation.csv", index=False)
        metrics = YOLO(str(best)).val(data=str(yaml_path), split="test", conf=.001,
                                      device=choose_device(device), plots=True, project=str(destination), name="evaluation")
        test_records = detection_records(best, yaml_path.parent, local, "test", device)
        table, errors = operating_metrics(test_records, threshold["threshold"], plan["classes"])
        table.to_csv(destination / "per_class_operating_metrics.csv", index=False)
        errors.to_csv(destination / "errors.csv", index=False)
        report.update(status="completed", threshold=threshold["threshold"],
                      **{k: float(v) for k, v in metrics.results_dict.items()})
        save_json(destination / "report.json", report)
        reports.append(report)
        pd.DataFrame(reports).to_csv(output / "comparison.csv", index=False)
    pd.DataFrame(reports).to_csv(output / "comparison.csv", index=False)
    return pd.DataFrame(reports)


def run_unknown_experiments(classification_dir, output, epochs=None, device="auto"):
    """Four leave-one-brand-out studies; main 4-class model remains separate."""
    from src.training import train_model
    source, output = Path(classification_dir), Path(output)
    reports = []
    for heldout in BRANDS:
        destination = output / f"holdout_{heldout}"
        dataset = destination / "dataset"
        if dataset.exists():
            raise FileExistsError(f"Use a fresh experiment output directory: {dataset}")
        for split in ("train", "val", "test"):
            for brand in BRANDS:
                target_split = ("ood_" + split) if brand == heldout else split
                origin = source / split / brand
                if origin.is_dir():
                    shutil.copytree(origin, dataset / target_split / brand)
        known = [b for b in BRANDS if b != heldout]
        best = train_model("brand", dataset, name=f"holdout_{heldout}", epochs=epochs,
                           device=device, promote=False, project=str(output / "training"))
        known_val = classification_predictions(best, dataset, "val", device)
        unknown_val = classification_predictions(best, dataset, "ood_val", device)
        selection, curve = select_brand_threshold(known_val, min_precision=.9, unknown_validation=unknown_val)
        curve.to_csv(destination / "validation_threshold_search.csv", index=False)
        known_test = classification_predictions(best, dataset, "test", device)
        unknown_test = classification_predictions(best, dataset, "ood_test", device)
        evaluate_brand(known_test, destination / "known_test", selection["threshold"], known)
        unknown_test.to_csv(destination / "unknown_test_predictions.csv", index=False)
        report = {"heldout_brand": heldout, "protocol": "leave_one_brand_out_proxy_not_external_OOD",
                  **unknown_metrics(known_test, unknown_test, selection["threshold"])}
        save_json(destination / "unknown_metrics.json", report)
        reports.append(report)
    frame = pd.DataFrame(reports)
    frame.to_csv(output / "unknown_comparison.csv", index=False)
    return frame
