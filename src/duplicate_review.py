"""Verify pHash candidates before grouping visually similar but distinct products."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from src.data_audit import UnionFind, read_duplicate_candidates
from src.utils import save_json


def structural_similarity(a, b):
    x, y = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mx, my = cv2.GaussianBlur(x, (11,11), 1.5), cv2.GaussianBlur(y, (11,11), 1.5)
    vx = cv2.GaussianBlur(x*x, (11,11), 1.5)-mx*mx
    vy = cv2.GaussianBlur(y*y, (11,11), 1.5)-my*my
    covariance = cv2.GaussianBlur(x*y, (11,11), 1.5)-mx*my
    score = ((2*mx*my+6.5025)*(2*covariance+58.5225))/((mx*mx+my*my+6.5025)*(vx+vy+58.5225))
    return float(score[5:-5,5:-5].mean())


def refine_duplicate_groups(root, audit_dir, max_rmse=3., min_ssim=.995, workers=8):
    root, audit_dir = Path(root), Path(audit_dir)
    df = pd.read_csv(audit_dir/"manifest.csv", keep_default_na=False)
    pairs = read_duplicate_candidates(audit_dir)
    paths = df.image.tolist()
    def thumbnail(path):
        try:
            with Image.open(root/path) as image:
                return np.asarray(image.convert("RGB").resize((64,64)), dtype=np.uint8)
        except (OSError, ValueError):
            return np.zeros((64,64,3), np.uint8)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        thumbs = np.stack(list(pool.map(thumbnail, paths)))
    lookup = {p:i for i,p in enumerate(paths)}
    uf = UnionFind(len(df))
    confirmed = np.ones(len(pairs), dtype=bool)
    rmse_values, ssim_values = np.full(len(pairs), np.nan), np.full(len(pairs), np.nan)
    near = pairs[pairs.kind=="phash_candidate"]
    confirmed[near.index] = False
    for path, group in near.groupby("a", sort=False):
        a = lookup[path]
        for start in range(0,len(group),256):
            chunk = group.iloc[start:start+256]
            other = np.array([lookup[p] for p in chunk.b])
            diff = thumbs[other].astype(np.float32)-thumbs[a].astype(np.float32)
            rmse = np.sqrt(np.mean(diff*diff, axis=(1,2,3)))
            rmse_values[chunk.index] = rmse
            for index, b, error in zip(chunk.index, other, rmse):
                if error <= max_rmse:
                    score = structural_similarity(thumbs[a], thumbs[b])
                    ssim_values[index] = score
                    if score >= min_ssim: confirmed[index] = True
    pairs["confirmed_for_grouping"] = confirmed
    pairs["pixel_rmse_64"] = rmse_values
    pairs["ssim_64"] = ssim_values
    for row in pairs[pairs.confirmed_for_grouping].itertuples():
        uf.union(lookup[row.a], lookup[row.b])
    df["duplicate_group"] = [uf.find(i) for i in range(len(df))]
    priority = {"train":0,"valid":1,"test":2}
    keep = df.groupby("duplicate_group").split.agg(lambda s:max(s,key=priority.get)).to_dict()
    df["leakage_keep"] = [r.split==keep[r.duplicate_group] for r in df.itertuples()]
    df["representative"] = ~df.duplicated(["duplicate_group","split"])
    df["brand_eligible"] = df.image_valid & df.brand_valid & df.leakage_keep & df.representative
    df["defect_positive_eligible"] = df.brand_eligible & df.label_valid & ~df.review_missing & (df.box_count>0)
    df.to_csv(audit_dir/"manifest.csv",index=False)
    pairs.to_csv(audit_dir/"duplicate_candidates.csv.gz",index=False,compression="gzip")
    import json
    summary = json.loads((audit_dir/"summary.json").read_text(encoding="utf-8"))
    summary.update(duplicate_verification={"max_rgb_rmse_64":max_rmse,"min_local_ssim_64":min_ssim,
        "confirmed_phash_pairs":int(confirmed[near.index].sum()),
        "unverified_phash_candidates":int((~confirmed[near.index]).sum()),
        "note":"Candidate pairs failing strict image similarity are retained for manual review, not merged automatically. Residual similarity across splits must be reported."},
        brand_eligible=int(df.brand_eligible.sum()),defect_positive_eligible=int(df.defect_positive_eligible.sum()))
    save_json(audit_dir/"summary.json",summary)
    print(summary["duplicate_verification"],flush=True)
    return summary
