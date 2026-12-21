"""Compare detector and classifier networks and settings on the same data, over several seeds.

Every run trains on the clean training split (optionally plus degraded images), picks its best
epoch on the clean validation split, and is then measured on the clean test split and on every
group and level of the degraded test split. Nothing here promotes weights into models/.
"""
from __future__ import annotations

import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data_preparation import coverage_for
from src.utils import BRANDS, DEFECTS, choose_device, read_yaml, save_json, seed_everything, sha256

# Plan keys that describe a run rather than being passed to the trainer.
META_KEYS = {"name", "model", "task", "study", "seed", "run_id", "degraded_ratio"}
TORCHVISION_KEYS = {"epochs", "patience", "batch", "workers", "optimizer", "lr0", "imgsz", "hsv_s", "hsv_v"}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DONE = "report.json"


# ---------------------------------------------------------------- plan

def expand_plan(plan: dict, training: dict, studies=None, names=None, seeds=None) -> list[dict]:
    """One dict per (study, entry, seed); later layers override earlier ones."""
    known = set(plan["studies"])
    unknown = set(studies or ()) - known
    if unknown:
        raise ValueError(f"Unknown studies {sorted(unknown)}; the plan has {sorted(known)}")
    runs, selected_names = [], set()
    for study, spec in plan["studies"].items():
        if studies and study not in studies:
            continue
        task = spec["task"]
        if task not in ("brand", "defect"):
            raise ValueError(f"{study}: task must be brand or defect")
        shared = {k: v for k, v in spec.items() if k not in ("task", "runs")}
        seen = set()
        for entry in spec["runs"]:
            name = entry["name"]
            if name in seen:
                raise ValueError(f"{study}: duplicate run name {name}")
            seen.add(name)
            if names and name not in names:
                continue
            selected_names.add(name)
            settings = {**plan.get("defaults", {}), "imgsz": training[task]["imgsz"],
                        **training["safe_augmentation"], "cutmix": 0.0, "bgr": 0.0, **shared, **entry}
            if "model" not in settings:
                raise ValueError(f"{study}/{name}: no model given")
            for seed in seeds or plan["seeds"]:
                runs.append({**settings, "study": study, "task": task, "seed": int(seed),
                             "run_id": f"{study}/{name}_seed{seed}"})
    missing = set(names or ()) - selected_names
    if missing:
        raise ValueError(f"Run names not found in the selected studies: {sorted(missing)}")
    return runs


def trainer_args(run: dict) -> dict:
    return {k: v for k, v in run.items() if k not in META_KEYS}


def is_torchvision(model: str) -> bool:
    return str(model).startswith("torchvision:")


def check_prepared(root: Path, label: str) -> Path:
    """A prepared dataset folder that holds real files, not Git LFS pointers."""
    root = Path(root)
    for name in ("brand_manifest.csv", "defect_manifest.csv"):
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"{label} dataset is missing {path}")
        if path.read_bytes()[:40].startswith(b"version https://git-lfs"):
            raise RuntimeError(f"{label} dataset holds Git LFS pointers only. Download it first:\n"
                               f"    git lfs pull --include \"{root.as_posix()}/**\"")
    return root


def check_partial_labels(clean: Path, coverage: dict, allow_partial: bool):
    brands = pd.read_csv(clean / "defect_manifest.csv", keep_default_na=False).brand.unique()
    incomplete = [b for b in brands if not set(DEFECTS).issubset(coverage_for(coverage, b))]
    if incomplete and not allow_partial:
        raise ValueError(f"Annotation completeness unverified for {incomplete}. For exploratory comparison "
                         "only, pass --allow-partial-labels; all runs share the same labels.")
    return incomplete


# ---------------------------------------------------------------- data

def degraded_subset(frame: pd.DataFrame, n_clean: int, ratio: float, seed: int) -> pd.DataFrame:
    """ratio degraded images per clean one, capped by what exists; one image per source frame."""
    if ratio < 0:
        raise ValueError("degraded_ratio must not be negative")
    frame = frame.drop_duplicates("source_image")
    count = min(len(frame), int(round(ratio * n_clean)))
    return frame.sample(n=count, random_state=seed).sort_values("image") if count else frame.iloc[:0]


def _write_list(path: Path, images) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(str(Path(p).resolve()) for p in images) + "\n", encoding="utf-8")
    return path


def _detection_yaml(path: Path, train, val, test) -> Path:
    config = {"train": str(train), "val": str(val), "test": str(test),
              "names": dict(enumerate(DEFECTS)), "nc": len(DEFECTS)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def _images(folder: Path, suffixes=(".jpg", ".jpeg", ".png")):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in suffixes)


def sample_fraction(items: list, fraction: float, seed: int) -> list:
    """A random share of the training items, in their original order. Ultralytics' own `fraction`
    keeps the first files by name, which would be a single brand here."""
    if fraction >= 1:
        return list(items)
    keep = np.random.default_rng(seed).permutation(len(items))[:max(1, int(len(items) * fraction))]
    return [items[i] for i in sorted(keep)]


def detection_training_data(clean: Path, degraded: Path, ratio: float, mix_seed: int, work: Path,
                            fraction: float = 1.0) -> tuple[Path, dict]:
    """data.yaml: clean train (+ degraded subset) for training, clean val for model selection."""
    folder = work / f"detection_mix{ratio:g}_fraction{fraction:g}"
    clean_train = sample_fraction(_images(clean / "detection/train/images"), fraction, mix_seed)
    extra = []
    if ratio:
        manifest = pd.read_csv(degraded / "defect_manifest.csv", keep_default_na=False)
        chosen = degraded_subset(manifest[manifest.split == "train"], len(clean_train), ratio, mix_seed)
        extra = [degraded / "detection/train/images" / Path(p).name for p in chosen.image]
    train = _write_list(folder / "train.txt", clean_train + extra)
    data = _detection_yaml(folder / "data.yaml", train, clean / "detection/val/images", clean / "detection/test/images")
    return data, {"train_clean": len(clean_train), "train_degraded": len(extra)}


def classification_training_data(clean: Path, degraded: Path, ratio: float, mix_seed: int, work: Path,
                                 fraction: float = 1.0) -> tuple[Path, dict]:
    """Folder-per-brand dataset; the clean folder is used as is when nothing is added or left out."""
    source = clean / "classification"
    train = sample_fraction(sorted((source / "train").glob("*/*.png")), fraction, mix_seed)
    if not ratio and fraction >= 1:
        return source, {"train_clean": len(train), "train_degraded": 0}
    folder = work / f"classification_mix{ratio:g}_fraction{fraction:g}"
    if folder.exists():
        shutil.rmtree(folder)  # always rebuilt from the plan: a stale mix must not leak in
    manifest = pd.read_csv(degraded / "brand_manifest.csv", keep_default_na=False)
    chosen = degraded_subset(manifest[manifest.split == "train"], len(train), ratio, mix_seed)
    clean_train = len(train)
    links = [(p, folder / "train" / p.parent.name / p.name) for p in train]
    links += [(p, folder / split / p.parent.name / p.name)
              for split in ("val", "test") for p in sorted((source / split).glob("*/*.png"))]
    links += [(degraded / "classification/train" / r.brand / (Path(r.image).stem + ".png"),
               folder / "train" / r.brand / (Path(r.image).stem + ".png")) for r in chosen.itertuples()]
    for src, dst in links:
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            dst.hardlink_to(src)
        except OSError:
            shutil.copy2(src, dst)
    return folder, {"train_clean": clean_train, "train_degraded": len(chosen)}


def detection_eval_sets(clean: Path, degraded: Path, work: Path) -> dict:
    """Name -> (data.yaml, description). Clean val, clean test overall and per brand, degraded test
    overall, per group and per group and level."""
    folder = work / "detection_eval"
    sets = {}

    def add(name, images, **meta):
        if not images:
            return
        listing = _write_list(folder / f"{name}.txt", images)
        # Ultralytics wants train and val keys even for a test-only run.
        sets[name] = (_detection_yaml(folder / f"{name}.yaml", listing, listing, listing),
                      {"set": name, "images": len(images), **meta})

    add("clean_val", _images(clean / "detection/val/images"), source="clean_val")
    add("clean", _images(clean / "detection/test/images"), source="clean")
    manifest = pd.read_csv(clean / "defect_manifest.csv", keep_default_na=False)
    for brand, rows in manifest[manifest.split == "test"].groupby("brand"):
        add(f"clean_{brand}", [clean / "detection/test/images" / Path(p).name for p in rows.image],
            source="clean", brand=brand)
    manifest = pd.read_csv(degraded / "defect_manifest.csv", keep_default_na=False)
    test = manifest[manifest.split == "test"]

    def path(rows):
        return [degraded / "detection/test/images" / Path(p).name for p in rows.image]
    add("degraded", path(test), source="degraded")
    for group, rows in test.groupby("group"):
        add(group, path(rows), source="degraded", group=group)
        for level, part in rows.groupby("level"):
            add(f"{group}_l{level}", path(part), source="degraded", group=group, level=int(level))
    return sets


def classification_eval_items(clean: Path, degraded: Path) -> pd.DataFrame:
    rows = []
    for split, source in (("val", "clean_val"), ("test", "clean")):
        for path in sorted((clean / "classification" / split).glob("*/*.png")):
            rows.append({"image": str(path), "true": path.parent.name, "source": source})
    manifest = pd.read_csv(degraded / "brand_manifest.csv", keep_default_na=False)
    for r in manifest[manifest.split == "test"].itertuples():
        path = degraded / "classification/test" / r.brand / (Path(r.image).stem + ".png")
        rows.append({"image": str(path), "true": r.brand, "source": "degraded", "group": r.group, "level": int(r.level)})
    return pd.DataFrame(rows)


def classification_metrics(predictions: pd.DataFrame) -> list[dict]:
    """Accuracy, macro-F1 and per-brand recall for the same sets as the detector."""
    from sklearn.metrics import f1_score
    groups = [("clean_val", predictions.source == "clean_val", {"source": "clean_val"}),
              ("clean", predictions.source == "clean", {"source": "clean"}),
              ("degraded", predictions.source == "degraded", {"source": "degraded"})]
    degraded = predictions[predictions.source == "degraded"]
    for group in sorted(degraded.group.dropna().unique()):
        mask = (predictions.source == "degraded") & (predictions.group == group)
        groups.append((group, mask, {"source": "degraded", "group": group}))
        for level in sorted(predictions[mask].level.dropna().unique()):
            groups.append((f"{group}_l{int(level)}", mask & (predictions.level == level),
                           {"source": "degraded", "group": group, "level": int(level)}))
    rows = []
    for name, mask, meta in groups:
        part = predictions[mask]
        if part.empty:
            continue
        labels = [b for b in BRANDS if b in set(part.true)]
        row = {"set": name, "images": len(part), **meta, "accuracy": float((part.true == part.pred).mean()),
               "f1_macro": float(f1_score(part.true, part.pred, labels=labels, average="macro", zero_division=0))}
        for brand in labels:
            row[f"recall_{brand}"] = float((part[part.true == brand].pred == brand).mean())
        rows.append(row)
    return rows


# ---------------------------------------------------------------- Ultralytics

def ultralytics_class(model_name: str):
    from ultralytics import RTDETR, YOLO
    return RTDETR if "rtdetr" in Path(str(model_name)).name.lower() else YOLO


def ultralytics_trainer(task: str, model_name: str):
    from src.training import FullBottleClassificationTrainer, SafeDetectionTrainer, remove_optional_augmentations
    if task == "brand":
        return FullBottleClassificationTrainer
    if "rtdetr" not in Path(str(model_name)).name.lower():
        return SafeDetectionTrainer
    from ultralytics.models.rtdetr.train import RTDETRTrainer

    class SafeRTDETRTrainer(RTDETRTrainer):
        def build_dataset(self, img_path, mode="val", batch=None):
            dataset = super().build_dataset(img_path, mode, batch)
            remove_optional_augmentations(dataset.transforms)
            return dataset
    return SafeRTDETRTrainer


def train_ultralytics(run: dict, data: Path, run_dir: Path, pretrained_dir: Path, device) -> Path:
    weights = run_dir / "weights"
    trainer = ultralytics_trainer(run["task"], run["model"])
    model_class = ultralytics_class(run["model"])
    if (weights / "last.pt").is_file():
        print(f"Resuming {run['run_id']} from last.pt", flush=True)
        model = model_class(str(weights / "last.pt"))
        model.train(trainer=trainer, resume=True)
    else:
        pretrained_dir.mkdir(parents=True, exist_ok=True)
        model = model_class(str(pretrained_dir / run["model"]))  # downloaded there on first use
        model.train(trainer=trainer, data=str(data), project=str(run_dir.parent), name=run_dir.name, exist_ok=True,
                    seed=run["seed"], deterministic=True, device=device, plots=True, pretrained=True,
                    **trainer_args(run))
    best = weights / "best.pt"
    if not best.is_file():
        raise RuntimeError(f"Training did not produce {best}")
    return best


def evaluate_ultralytics_detector(weights: Path, model_name: str, sets: dict, run: dict, device, run_dir: Path) -> list[dict]:
    model = ultralytics_class(model_name)(str(weights))
    rows = []
    for name, (data, meta) in sets.items():
        # Ultralytics would otherwise start 8 loader processes per evaluation set (a lot of RAM on Windows).
        result = model.val(data=str(data), split="test", imgsz=run["imgsz"], batch=run["batch"], conf=0.001,
                           workers=run["workers"], device=device, plots=False, verbose=False,
                           project=str(run_dir / "eval"), name=name, exist_ok=True)
        row = {**meta, "precision": float(result.box.mp), "recall": float(result.box.mr),
               "map50": float(result.box.map50), "map50_95": float(result.box.map)}
        for i, cls in enumerate(result.box.ap_class_index):
            row[f"ap50_95_{DEFECTS[int(cls)]}"] = float(result.box.ap[i])
        rows.append(row)
    return rows


def predict_ultralytics_classifier(weights: Path, items: pd.DataFrame, imgsz: int, device, batch=64) -> pd.DataFrame:
    from ultralytics import YOLO
    model, preds, confidences = YOLO(str(weights)), [], []
    paths = list(items.image)
    for start in range(0, len(paths), batch):
        for result in model.predict(paths[start:start + batch], imgsz=imgsz, device=device, verbose=False):
            probs = result.probs.data.detach().cpu().numpy()
            preds.append(result.names[int(probs.argmax())])
            confidences.append(float(probs.max()))
    return items.assign(pred=preds, confidence=confidences)


# ---------------------------------------------------------------- torchvision

def build_torchvision(arch: str, classes: int, pretrained=True):
    import torch.nn as nn
    import torchvision
    weights = torchvision.models.get_model_weights(arch).DEFAULT if pretrained else None
    net = torchvision.models.get_model(arch, weights=weights)
    name = [n for n, m in net.named_modules() if isinstance(m, nn.Linear)][-1]
    *parents, leaf = name.split(".")
    owner = net
    for part in parents:
        owner = getattr(owner, part)
    old = getattr(owner, leaf)
    setattr(owner, leaf, nn.Linear(old.in_features, classes))
    return net


def torchvision_transforms(imgsz: int, train: bool, hsv_s=0.0, hsv_v=0.0):
    from torchvision import transforms as T
    steps = [T.Resize((imgsz, imgsz))]
    if train and (hsv_s or hsv_v):
        steps.append(T.ColorJitter(brightness=hsv_v, saturation=hsv_s))  # same jitter as the YOLO classifier
    return T.Compose(steps + [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def _seed_worker(worker_id):
    import random
    import torch
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def train_torchvision(run: dict, dataset: Path, run_dir: Path, device, pretrained=True) -> Path:
    """Fine-tune a torchvision network; best epoch by clean validation accuracy, then lower loss."""
    import torch
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder
    unsupported = {k: v for k, v in trainer_args(run).items() if k not in TORCHVISION_KEYS and v not in (0, 0.0, None, False)}
    if unsupported:
        raise ValueError(f"{run['run_id']}: torchvision runs do not support {sorted(unsupported)}")
    seed_everything(run["seed"])
    arch, imgsz = run["model"].split(":", 1)[1], run["imgsz"]
    train_set = ImageFolder(dataset / "train", torchvision_transforms(imgsz, True, run.get("hsv_s", 0), run.get("hsv_v", 0)))
    val_set = ImageFolder(dataset / "val", torchvision_transforms(imgsz, False))
    if train_set.classes != val_set.classes:
        raise ValueError("Train and val brand folders differ")
    generator = torch.Generator().manual_seed(run["seed"])
    loader = dict(batch_size=run["batch"], num_workers=run["workers"], worker_init_fn=_seed_worker,
                  persistent_workers=run["workers"] > 0, pin_memory=device != "cpu")
    train_loader = DataLoader(train_set, shuffle=True, generator=generator, **loader)
    val_loader = DataLoader(val_set, shuffle=False, **loader)
    device = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
    net = build_torchvision(arch, len(val_set.classes), pretrained).to(device)
    optimizer_class = torch.optim.SGD if run["optimizer"].upper() == "SGD" else torch.optim.AdamW
    extra = {"momentum": 0.9, "nesterov": True} if optimizer_class is torch.optim.SGD else {"weight_decay": 0.05}
    optimizer = optimizer_class(net.parameters(), lr=run["lr0"], **extra)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=run["epochs"], eta_min=run["lr0"] * 0.01)
    loss_fn = torch.nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    weights = run_dir / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    history, best_key, stale = [], None, 0
    for epoch in range(1, run["epochs"] + 1):
        start, net, total = time.time(), net.train(), 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(net(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += float(loss) * len(y)
        schedule.step()
        net.eval()
        correct, val_loss = 0, 0.0
        with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = net(x)
                val_loss += float(loss_fn(out.float(), y)) * len(y)
                correct += int((out.argmax(1) == y).sum())
        row = {"epoch": epoch, "time": round(time.time() - start, 3), "train/loss": total / len(train_loader.dataset),
               "val/loss": val_loss / len(val_set), "metrics/accuracy_top1": correct / len(val_set),
               "lr": optimizer.param_groups[0]["lr"]}
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "results.csv", index=False)
        key = (row["metrics/accuracy_top1"], -row["val/loss"])
        checkpoint = {"arch": arch, "names": val_set.classes, "imgsz": imgsz, "epoch": epoch, "state_dict": net.state_dict()}
        torch.save(checkpoint, weights / "last.pt")
        if best_key is None or key > best_key:
            best_key, stale = key, 0
            torch.save(checkpoint, weights / "best.pt")
        else:
            stale += 1
        print(f"{run['run_id']} epoch {epoch}: val acc {row['metrics/accuracy_top1']:.4f}, loss {row['val/loss']:.4f}", flush=True)
        if stale >= run["patience"]:
            break
    return weights / "best.pt"


def load_torchvision(weights: Path, device):
    import torch
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    net = build_torchvision(checkpoint["arch"], len(checkpoint["names"]), pretrained=False)
    net.load_state_dict(checkpoint["state_dict"])
    target = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
    return net.to(target).eval(), checkpoint, target


def predict_torchvision(weights: Path, items: pd.DataFrame, device, batch=64) -> pd.DataFrame:
    import torch
    from PIL import Image
    net, checkpoint, target = load_torchvision(weights, device)
    transform = torchvision_transforms(checkpoint["imgsz"], False)
    preds, confidences, paths = [], [], list(items.image)
    with torch.no_grad():
        for start in range(0, len(paths), batch):
            x = torch.stack([transform(Image.open(p).convert("RGB")) for p in paths[start:start + batch]]).to(target)
            probs = torch.softmax(net(x).float(), 1).cpu().numpy()
            preds += [checkpoint["names"][i] for i in probs.argmax(1)]
            confidences += probs.max(1).tolist()
    return items.assign(pred=preds, confidence=confidences)


# ---------------------------------------------------------------- cost

def efficiency(weights: Path, run: dict, device, sample_images, repeats=50, warmup=5) -> dict:
    """Parameters, GFLOPs for one image (torch FlopCounterMode, the same counter for every network)
    and median end-to-end time per image at batch 1 (preprocess, network, postprocess)."""
    import cv2
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    imgsz, images = run["imgsz"], [cv2.imread(str(p)) for p in sample_images]
    if is_torchvision(run["model"]):
        from PIL import Image
        net, checkpoint, target = load_torchvision(weights, device)
        transform = torchvision_transforms(imgsz, False)
        network = net

        def infer(image):
            x = transform(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(target)
            with torch.no_grad():
                return torch.softmax(net(x), 1).cpu()
    else:
        model = ultralytics_class(run["model"])(str(weights))
        network = model.model

        def infer(image):
            return model.predict(image, imgsz=imgsz, device=device, verbose=False)
    for image in images[:warmup]:
        infer(image)
    times = []
    for i in range(repeats):
        image = images[i % len(images)]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        infer(image)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    probe = copy.deepcopy(network).float().cpu().eval()
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        probe(torch.zeros(1, 3, imgsz, imgsz))
    return {"params_m": sum(p.numel() for p in probe.parameters()) / 1e6,
            "gflops": counter.get_total_flops() / 1e9, "latency_ms": float(np.median(times)),
            "latency_device": str(device), "weights_mb": weights.stat().st_size / 2**20}


# ---------------------------------------------------------------- one run

def best_epoch(run_dir: Path, task: str):
    path = run_dir / "results.csv"
    if not path.is_file():
        return None, None
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    if task == "defect":
        # Ultralytics fitness: 0.1 mAP50 + 0.9 mAP50-95.
        score = 0.1 * frame["metrics/mAP50(B)"] + 0.9 * frame["metrics/mAP50-95(B)"]
    else:
        score = frame["metrics/accuracy_top1"]
    return int(frame.epoch[score.idxmax()]), int(frame.epoch.max())


def run_one(run: dict, paths: dict, device="auto", fraction=1.0, epochs=None) -> dict:
    run = dict(run, epochs=epochs or run["epochs"])
    run_dir = paths["output"] / "runs" / run["run_id"]
    if (run_dir / DONE).is_file():
        print(f"Skip {run['run_id']}: already reported", flush=True)
        return json.loads((run_dir / DONE).read_text(encoding="utf-8"))
    device = choose_device(device)
    seed_everything(run["seed"])
    work, clean, degraded = paths["output"] / "data", paths["clean"], paths["degraded"]
    prepare = detection_training_data if run["task"] == "defect" else classification_training_data
    data, counts = prepare(clean, degraded, run.get("degraded_ratio", 0), paths["mix_seed"], work, fraction)
    start = time.time()
    if is_torchvision(run["model"]):
        if run["task"] != "brand":
            raise ValueError("torchvision models are only wired for the brand classifier")
        weights = train_torchvision(run, data, run_dir, device)
    else:
        weights = train_ultralytics(run, data, run_dir, paths["pretrained_dir"], device)
    train_seconds = time.time() - start
    if run["task"] == "defect":
        sets = detection_eval_sets(clean, degraded, work)
        metrics = evaluate_ultralytics_detector(weights, run["model"], sets, run, device, run_dir)
        samples = _images(clean / "detection/test/images")[:20]
    else:
        items = classification_eval_items(clean, degraded)
        if is_torchvision(run["model"]):
            predictions = predict_torchvision(weights, items, device)
        else:
            predictions = predict_ultralytics_classifier(weights, items, run["imgsz"], device)
        predictions.to_csv(run_dir / "predictions.csv", index=False)
        metrics = classification_metrics(predictions)
        samples = list(items[items.source == "clean"].image[:20])
    chosen, ran = best_epoch(run_dir, run["task"])
    report = {"run": run, "data": counts, "fraction": fraction, "best_epoch": chosen, "epochs_run": ran,
              "train_seconds": round(train_seconds, 1), "weights": str(weights), "weights_sha256": sha256(weights),
              "efficiency": efficiency(weights, run, device, samples), "metrics": metrics,
              "ultralytics_version": __import__("ultralytics").__version__}
    save_json(run_dir / DONE, report)
    return report


# ---------------------------------------------------------------- report

def collect(output: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((Path(output) / "runs").glob(f"*/*/{DONE}")):
        report = json.loads(path.read_text(encoding="utf-8"))
        run = report["run"]
        base = {"study": run["study"], "task": run["task"], "name": run["name"], "model": run["model"],
                "seed": run["seed"], "fraction": report["fraction"], "best_epoch": report["best_epoch"],
                "epochs_run": report["epochs_run"], "train_seconds": report["train_seconds"],
                "train_degraded": report["data"]["train_degraded"], **report["efficiency"]}
        rows += [{**base, **metric} for metric in report["metrics"]]
    return pd.DataFrame(rows)


def mcnemar(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Exact McNemar test on paired per-image correctness of two classifiers."""
    from scipy.stats import binomtest
    joined = a.merge(b, on=["image", "true"], suffixes=("_a", "_b"))
    right_a, right_b = joined.pred_a == joined.true, joined.pred_b == joined.true
    only_a, only_b = int((right_a & ~right_b).sum()), int((~right_a & right_b).sum())
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"images": len(joined), "only_baseline_right": only_a, "only_candidate_right": only_b, "p_value": float(p)}


def _fmt(mean, std):
    return "–" if pd.isna(mean) else (f"{mean:.3f}" if pd.isna(std) else f"{mean:.3f} ± {std:.3f}")


def summarise(frame: pd.DataFrame, output: Path) -> Path:
    """summary.csv (mean, std over seeds), a Markdown table per study, a heatmap per study."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "metrics_long.csv", index=False)
    lines = ["# So sánh model", "",
             "Mỗi ô: trung bình ± độ lệch chuẩn qua các seed. Chọn epoch theo validation sạch; test chỉ để báo cáo.",
             "Chênh lệch nhỏ hơn độ lệch chuẩn thì chưa đủ để kết luận model nào tốt hơn.", ""]
    summaries = []
    for study, part in frame.groupby("study", sort=False):
        task = part.task.iloc[0]
        metric = "map50_95" if task == "defect" else "f1_macro"
        stats = part.groupby(["name", "set"], sort=False)[metric].agg(["mean", "std", "count"]).reset_index()
        stats.insert(0, "study", study)
        stats.insert(3, "metric", metric)
        summaries.append(stats)
        cost = part.groupby("name", sort=False)[["params_m", "gflops", "latency_ms", "train_seconds"]].mean()
        wide = stats.pivot(index="name", columns="set", values="mean").reindex(cost.index)
        spread = stats.pivot(index="name", columns="set", values="std").reindex(cost.index)
        groups = [g for g in ("lighting", "resolution", "coloring", "drawing", "occlusion") if g in wide]
        lines += [f"## {study}", "", f"Chỉ số: `{metric}`. Seed: {part.seed.nunique()}; fraction: {part.fraction.iloc[0]}.", "",
                  "| Run | Val sạch | Test sạch | Test ảnh kém | Sụt | " + " | ".join(groups) +
                  " | Tham số (M) | GFLOPs | ms/ảnh | Train (phút) |",
                  "|---" * (9 + len(groups)) + "|"]
        for name in wide.index:
            clean = wide.at[name, "clean"] if "clean" in wide else np.nan
            bad = wide.at[name, "degraded"] if "degraded" in wide else np.nan
            drop = "–" if pd.isna(clean) or pd.isna(bad) or clean == 0 else f"{(clean - bad) / clean:.1%}"
            cells = [_fmt(wide.at[name, s], spread.at[name, s]) if s in wide else "–" for s in ("clean_val", "clean", "degraded")]
            cells += [drop] + [_fmt(wide.at[name, g], np.nan) for g in groups]
            c = cost.loc[name]
            cells += [f"{c.params_m:.1f}", f"{c.gflops:.1f}", f"{c.latency_ms:.1f}", f"{c.train_seconds / 60:.0f}"]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        if task == "brand":
            lines += _mcnemar_lines(output, part)
        figure = _heatmap(wide, metric, study, output)
        if figure:
            lines += ["", f"![{study}]({figure.name})"]
        lines.append("")
    pd.concat(summaries).to_csv(output / "summary.csv", index=False)
    report = output / "REPORT.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def _mcnemar_lines(output: Path, part: pd.DataFrame) -> list[str]:
    names = list(dict.fromkeys(part.name))
    seed = sorted(part.seed.unique())[0]
    base_name = "baseline" if "baseline" in names else names[0]

    def load(name):
        path = output / "runs" / part.study.iloc[0] / f"{name}_seed{seed}" / "predictions.csv"
        frame = pd.read_csv(path) if path.is_file() else None
        return None if frame is None else frame[frame.source == "degraded"]
    base = load(base_name)
    if base is None:
        return []
    lines = ["", f"McNemar trên test ảnh kém, seed {seed}, so với `{base_name}` (p < 0,05: khác biệt có ý nghĩa):", "",
             "| Run | Chỉ baseline đúng | Chỉ run này đúng | p |", "|---|---:|---:|---:|"]
    for name in names:
        other = load(name)
        if name == base_name or other is None:
            continue
        r = mcnemar(base, other)
        lines.append(f"| {name} | {r['only_baseline_right']} | {r['only_candidate_right']} | {r['p_value']:.3g} |")
    return lines


def _heatmap(wide: pd.DataFrame, metric: str, study: str, output: Path):
    """Mean score per run (rows) and test set (columns), one sequential hue."""
    order = ["clean"] + [f"{g}_l{l}" for g in ("lighting", "resolution", "coloring", "drawing", "occlusion") for l in (1, 2, 3)]
    columns = [c for c in order if c in wide.columns]
    if len(columns) < 2:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = wide[columns].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(columns), 1.2 + 0.42 * len(wide)))
    image = ax.imshow(data, cmap="Blues", vmin=np.nanmin(data), vmax=np.nanmax(data), aspect="auto")
    for (i, j), value in np.ndenumerate(data):
        if not np.isnan(value):
            dark = (value - np.nanmin(data)) / ((np.nanmax(data) - np.nanmin(data)) or 1) > 0.6
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7, color="white" if dark else "#191919")
    ax.set_xticks(range(len(columns)), [c.replace("_l", "\nl") for c in columns], fontsize=7)
    ax.set_yticks(range(len(wide)), wide.index, fontsize=8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"{study}: {metric}, clean test and degraded test by group and level", fontsize=9, loc="left")
    fig.colorbar(image, ax=ax, fraction=0.025, pad=0.01).outline.set_visible(False)
    path = output / f"{study}_heatmap.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path
