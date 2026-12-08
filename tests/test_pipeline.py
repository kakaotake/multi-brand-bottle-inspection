import copy
import numpy as np
import pytest
from src.inspection_pipeline import InspectionPipeline
from src.utils import DEFECTS, load_config


class BrandStub:
    fingerprint = "brand-test-fingerprint"
    name, conf = "lavie", .98

    def predict(self, image, threshold):
        return {"brand": self.name if self.conf >= threshold else "unknown", "top_brand": self.name,
                "confidence": self.conf, "known": self.conf >= threshold, "probabilities": {self.name: self.conf}}


class DefectStub:
    fingerprint = "defect-test-fingerprint"
    boxes = []

    def predict(self, image, threshold):
        return [b for b in self.boxes if b["confidence"] >= threshold]


@pytest.fixture
def pipeline():
    config = load_config()
    calibration = {"calibrated": True, "source_split": "valid", "brand_sha256": BrandStub.fingerprint,
                   "defect_sha256": DefectStub.fingerprint, "brand_threshold": .8, "defect_threshold": .5, "review_threshold": .2}
    coverage = {"brands": {b: {"complete_defects": list(DEFECTS), "evidence": "unit-test fixture"} for b in ("lavie", "other_brand")}}
    return InspectionPipeline(BrandStub(), DefectStub(), config, coverage, calibration)


@pytest.fixture
def image():
    return np.random.default_rng(42).integers(50, 205, (320, 320, 3), dtype=np.uint8)


def inspect(pipeline, image, **kwargs):
    return pipeline.inspect(image, single_product_confirmed=True, **kwargs)


def test_pass_requires_full_coverage_and_calibration(pipeline, image):
    assert inspect(pipeline, image)["inspection_status"] == "PASS"
    pipeline.coverage["brands"]["lavie"]["complete_defects"] = ["loose_cap"]
    assert inspect(pipeline, image)["inspection_status"] == "REVIEW"


def test_detection_fail_and_multiple_defects(pipeline, image):
    pipeline.defect_model.boxes = [{"name": name, "class_id": i, "confidence": .9, "bbox": [1, 1, 20, 20]}
                                    for i, name in enumerate(DEFECTS[:2])]
    result = inspect(pipeline, image)
    assert result["inspection_status"] == "FAIL"
    assert result["defect_count"] == 2


def test_weak_candidate_is_review(pipeline, image):
    pipeline.defect_model.boxes = [{"name": "no_cap", "class_id": 1, "confidence": .3, "bbox": [0,0,10,10]}]
    result = inspect(pipeline, image)
    assert result["inspection_status"] == "REVIEW"
    assert result["defect_count"] == 0 and len(result["candidates"]) == 1


def test_unknown_is_distinct_from_trained_other(pipeline, image):
    pipeline.brand_model.name = "other_brand"
    assert inspect(pipeline, image)["brand"] == "other_brand"
    assert inspect(pipeline, image)["inspection_status"] == "PASS"
    pipeline.brand_model.conf = .4
    assert inspect(pipeline, image)["brand"] == "unknown"
    assert inspect(pipeline, image)["inspection_status"] == "REVIEW"


@pytest.mark.parametrize("mutation", ["threshold", "fingerprint", "test_split", "not_calibrated", "no_evidence"])
def test_unverified_settings_cannot_pass(pipeline, image, mutation):
    if mutation == "threshold":
        assert inspect(pipeline, image, brand_threshold=.85)["inspection_status"] == "REVIEW"
        return
    if mutation == "fingerprint": pipeline.calibration["brand_sha256"] = "other"
    if mutation == "test_split": pipeline.calibration["source_split"] = "test"
    if mutation == "not_calibrated": pipeline.calibration["calibrated"] = False
    if mutation == "no_evidence": pipeline.coverage["brands"]["lavie"]["evidence"] = ""
    assert inspect(pipeline, image)["inspection_status"] == "REVIEW"


def test_quality_and_product_scope(pipeline, image):
    assert inspect(pipeline, np.zeros_like(image))["inspection_status"] == "REVIEW"
    assert pipeline.inspect(image)["inspection_status"] == "REVIEW"
    with pytest.raises(ValueError): inspect(pipeline, image, defect_threshold=.1, review_threshold=.5)
