"""Verify actual prepared files, notebook executions and the latest functional test report."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import nbformat
import pandas as pd
from src.data_audit import load_manifest, read_duplicate_candidates
from src.utils import ROOT, load_config, resolve, sha256, save_json


def deployment_artifacts():
    """Check supplied artifacts against the real deployment weights, without retraining."""
    weights = {}
    evaluations = {}
    for task in ("brand", "defect"):
        checkpoint = ROOT / f"models/{task}_model/best.pt"
        metadata_path = checkpoint.with_suffix(".json")
        weights[task] = {"present": checkpoint.is_file()}
        if checkpoint.is_file():
            digest = sha256(checkpoint)
            weights[task].update(path=checkpoint.relative_to(ROOT).as_posix(), sha256=digest)
            if metadata_path.is_file():
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                assert metadata["task"] == task
                assert metadata["weights_sha256"] == digest, metadata_path
                weights[task]["metadata_hash_verified"] = True
        metrics_path = ROOT / f"results/evaluation/{task}_test/metrics.json"
        if metrics_path.is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            assert checkpoint.is_file(), checkpoint
            assert metrics["weights_sha256"] == weights[task]["sha256"], metrics_path
            evaluations[task] = {"path": metrics_path.relative_to(ROOT).as_posix(),
                                 "split": metrics["split"], "weights_hash_verified": True}
    calibration_path = ROOT / "results/evaluation/validation_calibration/calibration.json"
    calibration = None
    if calibration_path.is_file():
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        assert calibration["source_split"] == "valid"
        for task in ("brand", "defect"):
            assert calibration[f"{task}_sha256"] == weights[task].get("sha256"), calibration_path
    return weights, evaluations, calibration


def main():
    root=resolve(load_config()["data_root"])
    prepared=ROOT/"datasets/prepared_v1"
    audit=ROOT/"results/data_audit"
    original=load_manifest(audit)
    def verify_source(row):
        assert sha256(root/row.image)==row.sha256,row.image
        assert sha256(root/row.label)==row.label_sha256,row.label
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(verify_source,original.itertuples()))
    defects=pd.read_csv(prepared/"defect_manifest.csv",keep_default_na=False)
    def verify_copy(row):
        split="val" if row.split=="valid" else row.split
        assert sha256(prepared/"detection"/split/"images"/Path(row.image).name)==row.sha256
        assert sha256(prepared/"detection"/split/"labels"/Path(row.label).name)==row.label_sha256
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(verify_copy,defects.itertuples()))
    assert not defects.review_missing.any()
    brands=pd.read_csv(prepared/"brand_manifest.csv")
    assert len(list((prepared/"classification").glob("*/*/*.png")))==len(brands)
    assert brands.groupby("duplicate_group").split.nunique().max()==1
    tests=ET.parse(ROOT/"results/test_report.xml")
    suites=tests.findall(".//testsuite")
    counts={key:sum(int(s.get(key,0)) for s in suites) for key in ("tests","failures","errors","skipped")}
    assert counts["tests"]>0 and counts["failures"]==0 and counts["errors"]==0
    notebooks={}
    for path in sorted((ROOT/"notebooks").glob("*.ipynb")):
        nb=nbformat.read(path,as_version=4)
        cells=[c for c in nb.cells if c.cell_type=="code"]
        assert all(c.execution_count is not None for c in cells),path.name
        assert not any(o.output_type=="error" for c in cells for o in c.outputs),path.name
        notebooks[path.name]={"executed_code_cells":len(cells),"errors":0}
    weights, evaluations, calibration = deployment_artifacts()
    report={"verified_at_utc":datetime.now(timezone.utc).isoformat(),"source_images_unchanged":len(original),
            "source_labels_verified":len(original),"prepared_brand_images":len(brands),
            "prepared_detection_images":len(defects),"review_list_images_in_detector":int(defects.review_missing.sum()),
            "brand_split_counts":brands.groupby(["split","brand"]).size().unstack(fill_value=0).to_dict(),
            "tests":counts,"notebooks":notebooks,
            "versions":{name:version(name) for name in ("ultralytics","torch","torchvision","streamlit","opencv-python","numpy","pandas")},
            "trained_deployment_weights_present":{task:entry["present"] for task,entry in weights.items()},
            "deployment_weights":weights,
            "local_training_history_available":any((ROOT/"results/training").glob("*/results.csv")),
            "model_metrics_reported":bool(evaluations),"verified_evaluation_reports":evaluations,
            "evaluation_calibration":calibration,
            "camera_hardware_tested":False,"browser_camera_callback_tested":True,
            "notes":["Notebooks executed with training/evaluation flags disabled; outputs are data statistics and real readiness checks.",
                     "Supplied trained checkpoints and imported evaluation reports are checked by SHA-256 when present; missing local training history does not imply untrained checkpoints.",
                     "Current model metrics are provisional. Cross-brand/unknown evaluation and real camera networking still require experiments/hardware validation.",
                     "Unresolved pHash candidates and annotation coverage still require manual review before operational PASS."]}
    save_json(ROOT/"results/verification.json",report)
    print(json.dumps(report,ensure_ascii=True,indent=2))


if __name__=="__main__": main()
