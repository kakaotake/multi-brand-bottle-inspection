from pathlib import Path
import pandas as pd
import pytest
from src.review_tools import summarize_annotation_review,validate_decisions
from src.utils import DEFECTS,sha256


def fixture_manifest(tmp_path):
    rows=[]
    for name,count in [("one",1),("two",0)]:
        image=f"train/images/{name}.jpg"
        label=f"train/labels/{name}.txt"
        (tmp_path/image).parent.mkdir(parents=True,exist_ok=True)
        (tmp_path/label).parent.mkdir(parents=True,exist_ok=True)
        (tmp_path/image).write_bytes(b"unit-test hash fixture; not a dataset image")
        (tmp_path/label).write_text("1 .5 .5 .1 .1" if count else "")
        rows.append({"image":image,"label":label,"brand":"lavie","box_count":count,"image_valid":True,
                     "brand_valid":True,"label_valid":True,"review_missing":False,"sha256":sha256(tmp_path/image),
                     "label_sha256":sha256(tmp_path/label)})
    return pd.DataFrame(rows)


def complete_records(manifest):
    return {r.image:{"image_sha256":r.sha256,"label_sha256":r.label_sha256,"reviewer":"unit-test reviewer",
                     "reviewed_at":"2026-12-08T00:00:00+00:00","classes":{c:"complete" for c in DEFECTS}}
            for r in manifest.itertuples()}


def test_pending_reviews_never_enable_coverage_or_negatives(tmp_path):
    manifest=fixture_manifest(tmp_path)
    boxes=pd.DataFrame([{"image":manifest.iloc[0].image,"brand":"lavie","defect":"no_cap"}])
    matrix,proposal=summarize_annotation_review(manifest,boxes,{},"none")
    assert not matrix.eligible_for_proposal.any()
    assert proposal["brands"]["lavie"]["complete_defects"]==[]
    assert proposal["brands"]["lavie"]["verified_negative_images"]==[]
    assert proposal["brands"]["lavie"]["evidence"]==""


def test_only_human_reviewed_supported_classes_are_proposed(tmp_path):
    manifest=fixture_manifest(tmp_path)
    boxes=pd.DataFrame([{"image":manifest.iloc[0].image,"brand":"lavie","defect":"no_cap"}])
    records=complete_records(manifest)
    _,proposal=summarize_annotation_review(manifest,boxes,records,"fixture ledger hash")
    assert proposal["brands"]["lavie"]["complete_defects"]==["no_cap"]
    assert proposal["brands"]["lavie"]["verified_negative_images"]==[manifest.iloc[1].image]
    manifest.loc[1,"review_missing"]=True
    _,proposal=summarize_annotation_review(manifest,boxes,records,"fixture ledger hash")
    assert proposal["brands"]["lavie"]["verified_negative_images"]==[]


def test_review_evidence_bound_to_exact_manifest_and_source_bytes(tmp_path):
    manifest=fixture_manifest(tmp_path)
    document={"scope_manifest_sha256":"fixture-split-hash","decisions":complete_records(manifest)}
    assert len(validate_decisions(document,manifest,"fixture-split-hash",tmp_path))==2
    with pytest.raises(ValueError,match="different split"):
        validate_decisions(document,manifest,"new-split",tmp_path)
    (tmp_path/manifest.iloc[0].label).write_text("0 .5 .5 .2 .2")
    with pytest.raises(ValueError,match="Source files changed"):
        validate_decisions(document,manifest,"fixture-split-hash",tmp_path)


def test_uncertain_review_does_not_attest_completeness(tmp_path):
    manifest=fixture_manifest(tmp_path)
    records=complete_records(manifest)
    records[manifest.iloc[1].image]["classes"]["no_cap"]="uncertain"
    boxes=pd.DataFrame([{"image":manifest.iloc[0].image,"brand":"lavie","defect":"no_cap"}])
    _,proposal=summarize_annotation_review(manifest,boxes,records,"fixture ledger hash")
    assert proposal["brands"]["lavie"]["complete_defects"]==[]
    assert proposal["brands"]["lavie"]["verified_negative_images"]==[]
