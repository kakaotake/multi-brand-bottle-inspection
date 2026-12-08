import numpy as np
import pandas as pd
import pytest
from src.data_audit import BKTree, parse_boxes
from src.data_preparation import eligible_detection, build_detection_subset
from src.data_split import grouped_resplit
from src.utils import BRANDS, ordered_names


@pytest.mark.parametrize("line", ["0 .5 .5 .1 .1", "4 .2 .8 .1 .2"])
def test_valid_yolo_boxes(tmp_path, line):
    path = tmp_path / "labels.txt"
    path.write_text(line)
    boxes, errors = parse_boxes(path)
    assert len(boxes) == 1 and not errors


@pytest.mark.parametrize("line", ["5 .5 .5 .1 .1", "0.5 .5 .5 .1 .1", "0 .1 .1 .8 .8", "0 nan .5 .1 .1", "0 .5 .5 0 .1", "0 .5 .5 .1"])
def test_invalid_boxes_never_silently_corrected(tmp_path, line):
    path = tmp_path / "labels.txt"
    path.write_text(line)
    boxes, errors = parse_boxes(path)
    assert errors
    assert path.read_text() == line


def test_group_split_all_brands_without_leakage(tmp_path):
    rows = []
    for bi, brand in enumerate(BRANDS):
        for group in range(40):
            for variant in range(2):
                rows.append({"image": f"train/images/{brand}_{group}_{variant}.jpg", "label": "unused", "brand": brand,
                             "split": "train", "duplicate_group": bi*100+group, "image_valid": True, "brand_valid": True,
                             "label_valid": True, "review_missing": group==0, "box_count": 1,
                             "pixel_sha256": f"{bi}_{group}_{variant}", "sha256": f"{bi}_{group}_{variant}"})
    data = pd.DataFrame(rows)
    result, _ = grouped_resplit(data, tmp_path / "a")
    again, _ = grouped_resplit(data, tmp_path / "b")
    assert result.split.equals(again.split)
    assert result.groupby("duplicate_group").split.nunique().max() == 1
    counts = pd.crosstab(result.brand, result.split)
    assert (counts.train == 64).all() and (counts.valid == 8).all() and (counts.test == 8).all()
    assert not result.loc[result.review_missing, "defect_positive_eligible"].any()


def test_empty_label_not_automatically_negative():
    data = pd.DataFrame([{"image": "train/images/a.jpg", "brand": "lavie", "brand_eligible": True,
                          "image_valid": True, "label_valid": True, "review_missing": False, "box_count": 0},
                         {"image": "train/images/b.jpg", "brand": "lavie", "brand_eligible": True,
                          "image_valid": True, "label_valid": True, "review_missing": True, "box_count": 1}])
    assert eligible_detection(data, {}).empty
    coverage = {"brands": {"lavie": {"evidence": "reviewed", "verified_negative_images": ["train/images/a.jpg", "train/images/b.jpg"]}}}
    selected = eligible_detection(data, coverage)
    assert selected.image.tolist() == ["train/images/a.jpg"]


def test_bktree_matches_bruteforce():
    rng = np.random.default_rng(42)
    values = [int(v) for v in rng.integers(0, 65536, 100)]
    tree = BKTree()
    for i, v in enumerate(values): tree.add(v, i)
    for query in values[:20]:
        found = {i for i, _ in tree.query(query, 3)}
        assert found == {i for i,v in enumerate(values) if (v^query).bit_count()<=3}


def test_mapping_must_be_contiguous():
    with pytest.raises(ValueError): ordered_names({"names": {0:"a",2:"b"}})


def test_cannot_prepare_inside_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    with pytest.raises(ValueError): build_detection_subset(source, pd.DataFrame(), source / "derived")
