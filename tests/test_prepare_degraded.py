import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.prepare_degraded import prepare_degraded
from src.utils import SPLITS


def make_sources(tmp_path, source_split=None):
    """One labelled and one unlabelled degraded image per split."""
    root, split_dir = tmp_path / "datasets", tmp_path / "resplit"
    split_dir.mkdir()
    sources = []
    for seed, split in enumerate(SPLITS):
        items = []
        for brand, label in (("coca", "1 0.5 0.2 0.2 0.1\n"), ("lavie", "")):
            folder, stem = root / f"{split}_degraded_v2", f"{brand}_0000_dark_l1"
            for kind in ("images", "labels", "brands"):
                (folder / "lighting" / kind).mkdir(parents=True, exist_ok=True)
            image = np.random.default_rng(seed).integers(0, 255, (80, 40, 3), dtype=np.uint8)
            cv2.imencode(".jpg", image)[1].tofile(folder / "lighting" / "images" / f"{stem}.jpg")
            (folder / "lighting" / "labels" / f"{stem}.txt").write_text(label, encoding="utf-8")
            (folder / "lighting" / "brands" / f"{stem}.txt").write_text(brand, encoding="utf-8")
            source = f"{split}/images/{brand}.jpg"
            items.append({"image": f"lighting/images/{stem}.jpg", "label": f"lighting/labels/{stem}.txt",
                          "brand": brand, "group": "lighting", "type": "dark", "level": 1,
                          "box_count": int(bool(label)), "source_image": source})
            sources.append({"image": source, "split": source_split or split, "brand": brand, "review_missing": False,
                            "source_id": f"{split}_{brand}", "duplicate_group": len(sources), "original_split": split})
        pd.DataFrame(items).to_csv(folder / "manifest.csv", index=False)
    pd.DataFrame(sources).to_csv(split_dir / "manifest.csv", index=False)
    coverage = tmp_path / "coverage.yaml"
    coverage.write_text("brands: {}\n", encoding="utf-8")
    return root, split_dir, coverage


def test_layout_matches_prepared_v1(tmp_path):
    root, split_dir, coverage = make_sources(tmp_path)
    output = root / "prepared_degraded_v2"
    prepare_degraded(root, split_dir, output, coverage, workers=2)
    for split in ("train", "val", "test"):
        for brand in ("coca", "lavie"):
            png = cv2.imread(str(output / "classification" / split / brand / f"{brand}_0000_dark_l1.png"))
            assert png.shape == (224, 224, 3)
        # An empty label is unverified, so that image must stay out of detection.
        assert [p.name for p in (output / "detection" / split / "images").iterdir()] == ["coca_0000_dark_l1.jpg"]
        label = output / "detection" / split / "labels" / "coca_0000_dark_l1.txt"
        assert label.read_text(encoding="utf-8") == "1 0.5 0.2 0.2 0.1\n"
    config = yaml.safe_load((output / "detection" / "data.yaml").read_text(encoding="utf-8"))
    assert "path" not in config and config["val"] == "val/images"
    assert len(pd.read_csv(output / "brand_manifest.csv")) == 6
    defects = pd.read_csv(output / "defect_manifest.csv")
    assert len(defects) == 3 and set(defects.group) == {"lighting"}
    assert not list(tmp_path.glob(".prepare_degraded_*"))
    with pytest.raises(FileExistsError):
        prepare_degraded(root, split_dir, output, coverage, workers=2)


def test_rejects_frame_from_another_split(tmp_path):
    root, split_dir, coverage = make_sources(tmp_path, source_split="train")
    with pytest.raises(ValueError, match="another split"):
        prepare_degraded(root, split_dir, root / "prepared_degraded_v2", coverage, workers=2)
    assert not (root / "prepared_degraded_v2").exists()
