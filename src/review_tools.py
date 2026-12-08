"""Prepare human review evidence without modifying source data or activating calibration."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import yaml

from src.data_audit import load_manifest,read_duplicate_candidates
from src.utils import BRANDS,DEFECTS,sha256,save_json

REVIEW_STATES=("pending","complete","missing","uncertain")


def validate_decisions(document,manifest,manifest_hash,data_root):
    if document.get("scope_manifest_sha256")!=manifest_hash:
        raise ValueError("Review belongs to a different split manifest; do not reuse stale evidence")
    lookup=manifest.set_index("image")
    decisions=document.get("decisions",{})
    if not isinstance(decisions,dict): raise ValueError("decisions must be an image-keyed object")
    for image,record in decisions.items():
        if image not in lookup.index: raise ValueError(f"Unknown review image: {image}")
        row=lookup.loc[image]
        for field in ("image_sha256","label_sha256"):
            expected=row["sha256" if field=="image_sha256" else field]
            if record.get(field)!=expected: raise ValueError(f"Stale review hash: {image}")
        if not record.get("reviewer","").strip(): raise ValueError("A reviewer name is required")
        datetime.fromisoformat(record["reviewed_at"].replace("Z","+00:00"))
        statuses=record.get("classes",{})
        if set(statuses)-set(DEFECTS) or any(s not in REVIEW_STATES for s in statuses.values()):
            raise ValueError(f"Invalid per-class review status: {image}")
        if sha256(Path(data_root)/image)!=row.sha256 or sha256(Path(data_root)/row.label)!=row.label_sha256:
            raise ValueError(f"Source files changed after the review snapshot: {image}")
    return decisions


def summarize_annotation_review(manifest,boxes,decisions,evidence_reference):
    rows=[]
    proposed={"brands":{}}
    scope=manifest[manifest.image_valid & manifest.brand_valid & manifest.label_valid & ~manifest.review_missing]
    for brand in BRANDS:
        images=scope[scope.brand==brand]
        complete=[]
        for defect in DEFECTS:
            states=[decisions.get(image,{}).get("classes",{}).get(defect,"pending") for image in images.image]
            positive_images=boxes[(boxes.brand==brand)&(boxes.defect==defect)&boxes.image.isin(images.image)].image.nunique()
            all_reviewed=bool(states) and all(state=="complete" for state in states)
            # Annotation absence cannot establish that a model handles that defect on the brand.
            supported=all_reviewed and positive_images>0
            if supported: complete.append(defect)
            rows.append({"brand":brand,"defect":defect,"scope_images":len(images),"annotated_positive_images":int(positive_images),
                         **{state:states.count(state) for state in REVIEW_STATES},"eligible_for_proposal":supported})
        negatives=[row.image for row in images.itertuples() if row.box_count==0 and
                   all(decisions.get(row.image,{}).get("classes",{}).get(name)=="complete" for name in DEFECTS)]
        proposed["brands"][brand]={"complete_defects":complete,"verified_negative_images":negatives,
                                   "evidence":f"Manual per-image review: {evidence_reference}; scope={len(images)} images; positive class support checked" if complete or negatives else ""}
    return pd.DataFrame(rows),proposed


def build_review_pack(data_root,audit_dir,split_dir,output,decisions_path=None,pair_limit=200):
    data_root,audit_dir,split_dir,output=map(lambda p:Path(p).resolve(),(data_root,audit_dir,split_dir,output))
    if output==data_root or output.is_relative_to(data_root) or data_root.is_relative_to(output):
        raise ValueError("Review output must be separate from original data")
    manifest_path=split_dir/"manifest.csv"
    manifest=load_manifest(split_dir)
    boxes=pd.read_csv(audit_dir/"boxes.csv")
    scope_hash=sha256(manifest_path)
    output.mkdir(parents=True,exist_ok=True)
    document=json.loads(Path(decisions_path).read_text(encoding="utf-8")) if decisions_path else {"decisions":{}}
    decisions=validate_decisions(document,manifest,scope_hash,data_root) if decisions_path else {}
    ledger_hash=sha256(decisions_path) if decisions_path else "no completed review ledger"
    matrix,proposed=summarize_annotation_review(manifest,boxes,decisions,ledger_hash)
    matrix.to_csv(output/"annotation_review_summary.csv",index=False,encoding="utf-8-sig")
    (output/"annotation_coverage.proposed.yaml").write_text(yaml.safe_dump(proposed,sort_keys=False,allow_unicode=True),encoding="utf-8")
    queue=manifest[["image","label","brand","split","box_count","review_missing","sha256","label_sha256"]].copy()
    for name in DEFECTS:
        queue[name]=queue.image.map(lambda p:decisions.get(p,{}).get("classes",{}).get(name,"pending"))
    queue["reviewer"]=queue.image.map(lambda p:decisions.get(p,{}).get("reviewer",""))
    queue["notes"]=queue.image.map(lambda p:decisions.get(p,{}).get("notes",""))
    queue.to_csv(output/"annotation_review_queue.csv",index=False,encoding="utf-8-sig")
    queue[queue.box_count==0].to_csv(output/"empty_annotation_queue.csv",index=False,encoding="utf-8-sig")
    sessions=manifest.groupby(["brand","source_id"],as_index=False).agg(images=("image","size"),split_count=("split","nunique"))
    sessions["capture_group"]=""
    sessions["evidence"]=""
    sessions.to_csv(output/"capture_groups_to_review.csv",index=False,encoding="utf-8-sig")
    groups=[{"image":image,"capture_group":record.get("capture_group",""),"reviewer":record["reviewer"],
             "reviewed_at":record["reviewed_at"]} for image,record in decisions.items() if record.get("capture_group","").strip()]
    pd.DataFrame(groups,columns=["image","capture_group","reviewer","reviewed_at"]).to_csv(output/"capture_groups_from_decisions.csv",index=False,encoding="utf-8-sig")
    pairs=read_duplicate_candidates(audit_dir)
    split_lookup=manifest.set_index("image").split
    a,b=pairs.a.map(split_lookup),pairs.b.map(split_lookup)
    confirmed=pairs.get("confirmed_for_grouping",pd.Series(True,index=pairs.index))
    cross=pairs[(a!=b)&a.isin(["train","valid","test"])&b.isin(["train","valid","test"])&~confirmed].copy()
    cross["new_split_a"]=cross.a.map(split_lookup)
    cross["new_split_b"]=cross.b.map(split_lookup)
    cross.to_csv(output/"cross_split_candidates.csv.gz",index=False,compression="gzip")
    box_map={name:[[int(r.class_id),float(r.x),float(r.y),float(r.w),float(r.h)] for r in frame.itertuples()]
             for name,frame in boxes.groupby("image")}
    def image_url(image):
        source=(data_root/image).resolve()
        if not source.is_relative_to(data_root): raise ValueError("Image path escaped data root")
        return quote(Path(os.path.relpath(source,output)).as_posix(),safe="/.")
    image_rows=[{"image":r.image,"brand":r.brand,"split":r.split,"review_missing":bool(r.review_missing),
                 "box_count":int(r.box_count),"image_sha256":r.sha256,"label_sha256":r.label_sha256,
                 "src":image_url(r.image),"boxes":box_map.get(r.image,[])} for r in manifest.itertuples()]
    samples=cross.head(pair_limit)
    pair_rows=[{"a":r.a,"b":r.b,"src_a":image_url(r.a),"src_b":image_url(r.b),"distance":int(r.distance)} for r in samples.itertuples()]
    payload={"scope_manifest_sha256":scope_hash,"classes":list(DEFECTS),"images":image_rows,
             "pairs":pair_rows,"total_cross_split_candidates":len(cross),"decisions":decisions}
    template=Path(__file__).resolve().parents[1]/"assets/review.html"
    html=template.read_text(encoding="utf-8").replace("__REVIEW_DATA__",json.dumps(payload,ensure_ascii=False).replace("<","\\u003c"))
    (output/"review.html").write_text(html,encoding="utf-8")
    summary={"source_images":len(manifest),"empty_annotations":int((manifest.box_count==0).sum()),
             "review_list_exclusions":int(manifest.review_missing.sum()),"human_review_records":len(decisions),
             "unresolved_cross_split_candidate_pairs":len(cross),"pair_gallery_sample_size":len(samples),
             "scope_manifest_sha256":scope_hash,"active_configs_changed":False,"source_files_changed":False}
    save_json(output/"review_pack_summary.json",summary)
    return summary
