import pandas as pd
import pytest
from src.evaluation import match_boxes, operating_metrics, select_brand_threshold, select_defect_threshold, unknown_metrics


def test_detection_matching_counts_duplicates_and_wrong_classes():
    truth = [{"class_id":0,"bbox":[0,0,10,10]},{"class_id":1,"bbox":[20,20,30,30]}]
    predictions = [{"class_id":0,"bbox":[0,0,10,10],"confidence":.9},
                   {"class_id":0,"bbox":[0,0,10,10],"confidence":.8},
                   {"class_id":2,"bbox":[20,20,30,30],"confidence":.7}]
    tp, fp, fn = match_boxes(truth,predictions)
    assert tp.tolist()==[1,0,0,0,0]
    assert fp.tolist()==[1,0,1,0,0]
    assert fn.tolist()==[0,1,0,0,0]


def test_selective_threshold_and_no_fabrication():
    data=pd.DataFrame({"true":["a"]*10+["b"]*2,"pred":["a"]*12,"confidence":[.95]*10+[.5]*2})
    best, curve=select_brand_threshold(data)
    assert .5 < best["threshold"] <= .95
    assert best["precision"]==1
    with pytest.raises(ValueError): select_brand_threshold(data.iloc[:2])
    with pytest.raises(ValueError): select_defect_threshold([],split="test")


def test_unknown_metrics():
    known=pd.DataFrame({"confidence":[.9,.95]})
    unknown=pd.DataFrame({"confidence":[.3,.4]})
    result=unknown_metrics(known,unknown,.8)
    assert result["auroc_unknown"]==1
    assert result["unknown_rejection_recall"]==1


def test_cross_brand_needs_evidence_and_common_class_scope():
    from src.experiments import experiment_plan
    assert all(p["status"].startswith("blocked") for p in experiment_plan({}))
    coverage={"brands": {b:{"complete_defects":["no_cap","underfilled"],"evidence":"fixture"}
                         for b in ("lavie","coca","ron88")}}
    plans=experiment_plan(coverage)
    assert len(plans)==24
    assert all(p["classes"]==["no_cap","underfilled"] for p in plans)


def test_calibration_blocks_unreviewed_split_before_detector(tmp_path,monkeypatch):
    import src.evaluation as evaluation
    val=pd.DataFrame({"true":["lavie"]*10,"pred":["lavie"]*10,"confidence":[.98]*10})
    monkeypatch.setattr(evaluation,"classification_predictions",lambda *args,**kwargs:val)
    def forbidden(*args,**kwargs): raise AssertionError("Detector must not run before split review")
    monkeypatch.setattr(evaluation,"detection_records",forbidden)
    artifact=evaluation.calibrate("absent_brand.pt","absent_defect.pt",tmp_path/"classification",tmp_path,
                                  pd.DataFrame(columns=["split","brand"]),{},tmp_path/"calibration")
    assert artifact["calibrated"] is False
    assert "near-duplicate" in artifact["note"]
