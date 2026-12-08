"""Recover real per-epoch logs embedded in the user's Ultralytics deployment checkpoints."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import os
import shutil

import pandas as pd
from src.utils import ROOT
from scripts.kaggle_visualize import read_history


def recover_checkpoint(checkpoint, output):
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/Ultralytics"))
    from ultralytics import YOLO
    model = YOLO(str(checkpoint))
    history = model.ckpt.get("train_results")
    if not isinstance(history, dict) or not history:
        raise ValueError(f"Checkpoint does not contain train_results: {checkpoint}")
    frame = pd.DataFrame(history)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "results.csv"
    if csv_path.exists():
        raise FileExistsError(f"Existing history preserved; choose another output directory: {csv_path}")
    frame.to_csv(csv_path, index=False, encoding="utf-8")
    task, restored = read_history(csv_path)
    assert len(restored) == len(frame)
    assert restored.epoch.tolist() == frame.epoch.tolist()
    pd.testing.assert_frame_equal(frame, pd.read_csv(csv_path), check_dtype=False, rtol=1e-12, atol=1e-12)
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
    provenance = {"source_checkpoint": str(checkpoint), "weights_sha256": digest,
                  "source_field": "train_results", "task": task, "epochs_recorded": len(restored),
                  "first_epoch": int(restored.epoch.iloc[0]), "last_epoch": int(restored.epoch.iloc[-1]),
                  "checkpoint_epoch_field": model.ckpt.get("epoch"),
                  "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                  "note": "Real stored per-epoch values exported from checkpoint; checkpoint unchanged. CSV serialization may differ from the original training CSV."}
    (output / "history_recovery.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata = checkpoint.with_suffix(".json")
    if metadata.is_file():
        record = json.loads(metadata.read_text(encoding="utf-8"))
        assert record["weights_sha256"] == digest
        shutil.copy2(metadata, output / "experiment.json")
    return provenance


def main():
    folders = []
    for task in ("brand", "defect"):
        target = ROOT / "results/training" / f"{task}_baseline"
        provenance = recover_checkpoint(ROOT / f"models/{task}_model/best.pt", target)
        folders.append(target)
        print(task, provenance["epochs_recorded"], "epochs recovered:", target / "results.csv")
    destination = ROOT.parent / "bottle-trained-models-history-recovered.zip"
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        for folder in folders:
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix in (".csv", ".json"):
                    archive.write(path, path.relative_to(ROOT).as_posix())
    print("History-only ZIP:", destination, destination.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
