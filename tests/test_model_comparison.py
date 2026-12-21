import json

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from src.model_comparison import (build_torchvision, sample_fraction, check_prepared, classification_metrics,
                                  classification_training_data, collect, degraded_subset,
                                  detection_eval_sets, detection_training_data, expand_plan, mcnemar,
                                  summarise, trainer_args)

TRAINING = {"brand": {"imgsz": 224}, "defect": {"imgsz": 640},
            "safe_augmentation": {"hsv_v": 0.1, "fliplr": 0.0, "mosaic": 0.0}}


def plan():
    return {"seeds": [1, 2], "defaults": {"epochs": 60, "lr0": 0.001, "degraded_ratio": 0.0},
            "studies": {"det": {"task": "defect", "model": "yolo11n.pt",
                                "runs": [{"name": "baseline"}, {"name": "flip", "fliplr": 0.5, "lr0": 0.002}]},
                        "cls": {"task": "brand", "runs": [{"name": "resnet", "model": "torchvision:resnet18"}]}}}


def test_plan_layers_and_seeds():
    runs = expand_plan(plan(), TRAINING)
    assert [r["run_id"] for r in runs] == ["det/baseline_seed1", "det/baseline_seed2", "det/flip_seed1",
                                           "det/flip_seed2", "cls/resnet_seed1", "cls/resnet_seed2"]
    flip = runs[2]
    assert (flip["fliplr"], flip["lr0"], flip["epochs"], flip["imgsz"], flip["model"]) == (0.5, 0.002, 60, 640, "yolo11n.pt")
    assert runs[4]["imgsz"] == 224 and runs[0]["fliplr"] == 0.0
    args = trainer_args(flip)
    assert "degraded_ratio" not in args and "run_id" not in args and args["mosaic"] == 0.0


def test_plan_selection_errors():
    assert [r["run_id"] for r in expand_plan(plan(), TRAINING, ["det"], ["flip"], [7])] == ["det/flip_seed7"]
    with pytest.raises(ValueError, match="Unknown studies"):
        expand_plan(plan(), TRAINING, ["nope"])
    with pytest.raises(ValueError, match="not found"):
        expand_plan(plan(), TRAINING, ["det"], ["resnet"])
    broken = plan()
    broken["studies"]["det"]["runs"].append({"name": "flip"})
    with pytest.raises(ValueError, match="duplicate"):
        expand_plan(broken, TRAINING)


def test_degraded_subset_is_fixed_and_capped():
    frame = pd.DataFrame({"image": [f"d/{i}.jpg" for i in range(10)], "source_image": [f"s{i // 2}" for i in range(10)]})
    picked = degraded_subset(frame, n_clean=4, ratio=0.5, seed=0)
    assert len(picked) == 2 and picked.source_image.is_unique
    assert picked.equals(degraded_subset(frame, 4, 0.5, 0))
    assert len(degraded_subset(frame, 100, 1.0, 0)) == 5  # only 5 source frames exist
    assert degraded_subset(frame, 4, 0.0, 0).empty
    with pytest.raises(ValueError):
        degraded_subset(frame, 4, -1, 0)


def make_prepared(root, degraded=False):
    """Tiny prepared_v1-style folder: two brands, one image per split and brand."""
    det_rows, cls_rows = [], []
    for split, folder in (("train", "train"), ("valid", "val"), ("test", "test")):
        for k, brand in enumerate(("coca", "lavie")):
            for level in ((1, 2) if degraded else (None,)):
                stem = f"{brand}_{split}_{level}" if degraded else f"{brand}_{split}"
                image = np.full((40, 20, 3), 40 * k, np.uint8)
                for kind in ("images", "labels"):
                    (root / "detection" / folder / kind).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(root / "detection" / folder / "images" / f"{stem}.jpg"), image)
                (root / "detection" / folder / "labels" / f"{stem}.txt").write_text("1 0.5 0.2 0.2 0.1\n")
                (root / "classification" / folder / brand).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(root / "classification" / folder / brand / f"{stem}.png"), image)
                row = {"image": f"x/images/{stem}.jpg", "split": split, "brand": brand}
                if degraded:
                    row.update(group="lighting", level=level, source_image=f"{split}/{brand}/{level}")
                det_rows.append(row)
                cls_rows.append(row)
    pd.DataFrame(det_rows).to_csv(root / "defect_manifest.csv", index=False)
    pd.DataFrame(cls_rows).to_csv(root / "brand_manifest.csv", index=False)
    return root


def test_detection_data_lists(tmp_path):
    clean, bad = make_prepared(tmp_path / "clean"), make_prepared(tmp_path / "bad", degraded=True)
    data, counts = detection_training_data(clean, bad, 1.0, 0, tmp_path / "work")
    assert detection_training_data(clean, bad, 0, 0, tmp_path / "work", 0.5)[1] == {"train_clean": 1, "train_degraded": 0}
    assert counts == {"train_clean": 2, "train_degraded": 2}
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    train = (data.parent / "train.txt").read_text(encoding="utf-8").split()
    assert len(train) == 4 and all("/images/" in p.replace("\\", "/") for p in train)
    assert config["val"].replace("\\", "/").endswith("clean/detection/val/images") and config["nc"] == 5
    sets = detection_eval_sets(clean, bad, tmp_path / "work")
    assert set(sets) == {"clean_val", "clean", "clean_coca", "clean_lavie", "degraded", "lighting",
                         "lighting_l1", "lighting_l2"}
    assert sets["lighting_l2"][1] == {"set": "lighting_l2", "images": 2, "source": "degraded", "group": "lighting", "level": 2}
    listing = yaml.safe_load(sets["degraded"][0].read_text(encoding="utf-8"))["test"]
    assert len(open(listing, encoding="utf-8").read().split()) == 4


def test_classification_mix_uses_links(tmp_path):
    clean, bad = make_prepared(tmp_path / "clean"), make_prepared(tmp_path / "bad", degraded=True)
    assert classification_training_data(clean, bad, 0, 0, tmp_path / "work")[0] == clean / "classification"
    folder, counts = classification_training_data(clean, bad, 0.5, 0, tmp_path / "work")
    assert counts == {"train_clean": 2, "train_degraded": 1}
    assert len(list((folder / "train").glob("*/*.png"))) == 3 and len(list((folder / "test").glob("*/*.png"))) == 2
    # Rebuilding with another ratio must not keep the earlier images.
    folder, counts = classification_training_data(clean, bad, 1.0, 0, tmp_path / "work")
    assert len(list((tmp_path / "work").glob("classification_mix1_fraction1/train/*/*.png"))) == 4
    folder, counts = classification_training_data(clean, bad, 0, 0, tmp_path / "work", fraction=0.5)
    assert counts == {"train_clean": 1, "train_degraded": 0} and len(list((folder / "val").glob("*/*.png"))) == 2


def test_fraction_is_random_not_first_files():
    items = [f"{brand}_{i}" for brand in ("coca", "lavie", "ron88") for i in range(100)]
    picked = sample_fraction(items, 0.1, 0)
    assert len(picked) == 30 and picked == sorted(picked, key=items.index)
    assert {p.split("_")[0] for p in picked} == {"coca", "lavie", "ron88"}
    assert sample_fraction(items, 1.0, 0) == items


def test_classification_metrics_by_set():
    rows = [("clean", None, None, "coca", "coca"), ("clean", None, None, "lavie", "lavie"),
            ("degraded", "lighting", 1, "coca", "coca"), ("degraded", "lighting", 3, "coca", "lavie"),
            ("degraded", "lighting", 3, "lavie", "lavie")]
    frame = pd.DataFrame(rows, columns=["source", "group", "level", "true", "pred"])
    result = {r["set"]: r for r in classification_metrics(frame)}
    assert set(result) == {"clean", "degraded", "lighting", "lighting_l1", "lighting_l3"}
    assert result["clean"]["accuracy"] == 1.0 and result["lighting_l3"]["accuracy"] == 0.5
    assert result["lighting_l3"]["recall_coca"] == 0.0 and result["lighting_l3"]["recall_lavie"] == 1.0


def test_lfs_pointer_is_reported(tmp_path):
    for name in ("brand_manifest.csv", "defect_manifest.csv"):
        (tmp_path / name).write_text("version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 1\n")
    with pytest.raises(RuntimeError, match="git lfs pull"):
        check_prepared(tmp_path, "Clean")
    with pytest.raises(FileNotFoundError):
        check_prepared(tmp_path / "missing", "Clean")


@pytest.mark.parametrize("arch", ["resnet18", "mobilenet_v3_small", "vit_b_16"])
def test_torchvision_head_has_one_output_per_brand(arch):
    import torch
    net = build_torchvision(arch, 4, pretrained=False).eval()
    with torch.no_grad():
        assert net(torch.zeros(1, 3, 224, 224)).shape == (1, 4)


def test_mcnemar_counts():
    truth = pd.DataFrame({"image": list("abcd"), "true": ["x"] * 4})
    a, b = truth.assign(pred=["x", "x", "y", "y"]), truth.assign(pred=["x", "y", "x", "x"])
    result = mcnemar(a, b)
    assert (result["only_baseline_right"], result["only_candidate_right"], result["images"]) == (1, 2, 4)
    assert result["p_value"] == pytest.approx(1.0)


def test_report_from_finished_runs(tmp_path):
    for seed, score in ((1, 0.8), (2, 0.6)):
        for name, shift in (("baseline", 0.0), ("bigger", 0.1)):
            run = {"study": "det", "task": "defect", "name": name, "model": "m.pt", "seed": seed}
            metrics = [{"set": s, "source": "x", "images": 3, "map50_95": score + shift - d}
                       for s, d in (("clean_val", 0), ("clean", 0), ("degraded", 0.2), ("lighting", 0.2),
                                    ("lighting_l1", 0.1), ("lighting_l3", 0.3))]
            report = {"run": run, "fraction": 1.0, "best_epoch": 3, "epochs_run": 5, "train_seconds": 60,
                      "data": {"train_degraded": 0}, "metrics": metrics,
                      "efficiency": {"params_m": 2.6, "gflops": 6.5, "latency_ms": 9.0}}
            folder = tmp_path / "runs" / "det" / f"{name}_seed{seed}"
            folder.mkdir(parents=True)
            (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
    frame = collect(tmp_path)
    assert len(frame) == 24
    text = summarise(frame, tmp_path).read_text(encoding="utf-8")
    assert "| bigger | 0.800 ± 0.141 | 0.800 ± 0.141 | 0.600 ± 0.141 | 25.0% |" in text
    summary = pd.read_csv(tmp_path / "summary.csv")
    assert summary[(summary.name == "baseline") & (summary.set == "clean")]["mean"].item() == pytest.approx(0.7)
    assert (tmp_path / "det_heatmap.png").is_file()
