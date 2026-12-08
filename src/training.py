"""Real Ultralytics training, with geometry-preserving augmentations."""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from torchvision import transforms as T
from ultralytics import YOLO
from ultralytics.models.yolo.classify import ClassificationTrainer
from ultralytics.models.yolo.detect import DetectionTrainer

from src.utils import choose_device, read_yaml, resolve, save_json, seed_everything, sha256, ordered_names
from src.data_preparation import coverage_for


class FullBottleClassificationTrainer(ClassificationTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        operations = [T.Resize((self.args.imgsz, self.args.imgsz))]
        if mode == "train":
            operations.append(T.ColorJitter(brightness=self.args.hsv_v, saturation=self.args.hsv_s))
        operations.append(T.ToTensor())
        dataset.torch_transforms = T.Compose(operations)
        return dataset


def remove_optional_augmentations(transform):
    if hasattr(transform, "transforms"):
        transform.transforms = [x for x in transform.transforms if x.__class__.__name__ != "Albumentations"]
        for child in transform.transforms:
            remove_optional_augmentations(child)


class SafeDetectionTrainer(DetectionTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        # Kaggle may have albumentations installed: disable implicit blur/CLAHE defaults.
        remove_optional_augmentations(dataset.transforms)
        return dataset


def train_model(task, dataset, name=None, augmentation=True, epochs=None, device=None,
                promote=True, config_path="configs/training.yaml", project="results/training", seed=None, allow_partial=False):
    config = read_yaml(resolve(config_path))
    seed = config["seed"] if seed is None else seed
    seed_everything(seed)
    if task not in ("brand", "defect"):
        raise ValueError("task must be brand or defect")
    dataset = Path(dataset).resolve()
    if not dataset.exists():
        raise FileNotFoundError(f"Prepare the derived dataset first: {dataset}")
    data_arg = dataset if task == "brand" else (dataset / "data.yaml" if dataset.is_dir() else dataset)
    if task == "defect":
        classes = set(ordered_names(read_yaml(data_arg)))
        candidates = [data_arg.parent.parent/"defect_manifest.csv", data_arg.parent/"manifest.csv"]
        manifest_path = next((p for p in candidates if p.is_file()), None)
        if manifest_path is None:
            raise ValueError("Missing provenance manifest; create derived data with the provided preparation script")
        manifest = pd.read_csv(manifest_path)
        annotation_coverage = read_yaml(resolve("configs/annotation_coverage.yaml"))
        incomplete = [b for b in manifest.brand.unique() if not classes.issubset(coverage_for(annotation_coverage,b))]
        if incomplete and not allow_partial:
            raise ValueError(f"Annotation completeness unverified for {incomplete}. For exploratory training only, explicitly set allow_partial=True / --allow-partial-labels.")
        if incomplete:
            print(f"EXPLORATORY PARTIAL-LABEL TRAINING: {incomplete}; cannot establish exhaustive defect inspection.",flush=True)
    model = YOLO(config[task]["model"])
    args = dict(data=str(data_arg), epochs=epochs or config["epochs"], patience=config["patience"],
                batch=config["batch"], workers=config["workers"], seed=seed, deterministic=True,
                device=choose_device(device or config["device"]), imgsz=config[task]["imgsz"],
                project=str(resolve(project)), name=name or f"{task}_baseline", exist_ok=False,
                plots=True, pretrained=True, optimizer="AdamW", lr0=.001)
    args.update(config["safe_augmentation"])
    args.update(cutmix=0., bgr=0.)
    if not augmentation:
        args.update(hsv_h=0., hsv_s=0., hsv_v=0.)
    trainer = FullBottleClassificationTrainer if task == "brand" else SafeDetectionTrainer
    model.train(trainer=trainer, **args)
    best = Path(model.trainer.best)
    if not best.is_file():
        raise RuntimeError("Training did not produce best.pt")
    metadata = {"task": task, "weights_sha256": sha256(best), "dataset": str(data_arg), "seed": seed,
                "augmentation": augmentation, "args": args, "ultralytics_version": __import__("ultralytics").__version__}
    save_json(best.parent.parent / "experiment.json", metadata)
    if promote:
        target = resolve(f"models/{task}_model/best.pt")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, target)
        save_json(target.with_suffix(".json"), metadata)
    return best


def plot_training_history(csv_path, output=None):
    import matplotlib.pyplot as plt
    frame = pd.read_csv(csv_path)
    frame.columns = frame.columns.str.strip()
    columns = [c for c in frame if "loss" in c]
    if not columns:
        raise ValueError("No loss columns in training results.csv")
    ax = frame.plot(x="epoch", y=columns, figsize=(11, 5), grid=True)
    ax.set(xlabel="Epoch", ylabel="Loss", title="Training and validation losses")
    if output:
        plt.savefig(output, bbox_inches="tight")
    return ax
