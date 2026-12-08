"""Seeded brand-stratified group split; no source file is moved or rewritten."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.utils import BRANDS, SPLITS, save_json


def grouped_resplit(manifest: pd.DataFrame, output: str | Path, seed=42, ratios=(.8, .1, .1), candidate_pairs=None):
    if len(ratios) != 3 or not np.isclose(sum(ratios), 1) or min(ratios) <= 0:
        raise ValueError("Ratios must be three positive numbers summing to one")
    df = manifest.copy()
    df["original_split"] = df["split"]
    valid = df.image_valid & df.brand_valid
    # A perceptual group spanning different brand labels needs human review.
    conflicts = df[valid].groupby("duplicate_group").brand.nunique()
    conflict_groups = set(conflicts[conflicts > 1].index)
    valid &= ~df.duplicate_group.isin(conflict_groups)
    rng = np.random.default_rng(seed)
    assignment, details = {}, {}
    for brand in BRANDS:
        groups = df[valid & (df.brand == brand)].groupby("duplicate_group").size()
        if len(groups) < 3:
            raise ValueError(f"{brand}: only {len(groups)} independent groups; cannot provide three leakage-free splits. Review duplicate candidates.")
        ids, sizes = groups.index.to_numpy(), groups.to_numpy()
        target = np.asarray(ratios) * sizes.sum()
        best, best_cost = None, float("inf")
        for trial in range(200):
            # Largest first with seeded tie-breaking; occasional random ordering escapes local minima.
            order = np.lexsort((rng.random(len(ids)), -sizes)) if trial < 150 else rng.permutation(len(ids))
            counts, n_groups = np.zeros(3), np.zeros(3, dtype=int)
            choices = {}
            for step, index in enumerate(order):
                empty = np.flatnonzero(n_groups == 0)
                options = empty if len(order) - step == len(empty) else range(3)
                scores = []
                for slot in options:
                    proposal = counts.copy()
                    proposal[slot] += sizes[index]
                    # Absolute count error yields ratio fidelity without splitting a group.
                    scores.append((float(np.square(proposal-target).sum()), int(slot)))
                _, slot = min(scores)
                choices[int(ids[index])] = SPLITS[slot]
                counts[slot] += sizes[index]
                n_groups[slot] += 1
            cost = float(np.abs(counts-target).sum())
            if cost < best_cost:
                best, best_cost = choices, cost
        assignment.update(best)
        actual = {s: int(sum(n for gid, n in groups.items() if best[int(gid)] == s)) for s in SPLITS}
        details[brand] = {"target_counts": dict(zip(SPLITS, target.tolist())), "actual_counts": actual,
                          "independent_groups": len(groups), "absolute_count_deviation": best_cost}
    df["split"] = df.duplicate_group.map(assignment).fillna("excluded")
    df["leakage_keep"] = valid & df.split.isin(SPLITS)
    # Keep distinct variants in the same split, deduplicate byte/pixel-identical images.
    exact_key = df.pixel_sha256.where(df.pixel_sha256 != "", df.sha256)
    df["representative"] = ~exact_key.duplicated()
    df["brand_eligible"] = df.leakage_keep & df.representative
    df["defect_positive_eligible"] = df.brand_eligible & df.label_valid & ~df.review_missing & (df.box_count > 0)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    df.to_csv(output / "manifest.csv", index=False)
    summary = {"seed": seed, "ratios": list(ratios), "brands": details,
               "conflicting_groups_excluded": sorted(int(g) for g in conflict_groups),
               "assigned_image_counts": df[df.leakage_keep].groupby(["split", "brand"]).size().unstack(fill_value=0).to_dict(),
               "unique_image_counts": df[df.brand_eligible].groupby(["split", "brand"]).size().unstack(fill_value=0).to_dict(),
               "note": "Ratios are approximate at indivisible group level; exact/pixel duplicates removed from model datasets. Original labels/files untouched."}
    if candidate_pairs is not None:
        pair_splits = df.set_index("image").split
        a, b = candidate_pairs.a.map(pair_splits), candidate_pairs.b.map(pair_splits)
        cross = (a != b) & a.isin(SPLITS) & b.isin(SPLITS)
        confirmed = candidate_pairs.get("confirmed_for_grouping", pd.Series(True, index=candidate_pairs.index))
        summary["confirmed_pairs_across_new_splits"] = int((cross & confirmed).sum())
        summary["unverified_phash_candidates_across_new_splits"] = int((cross & ~confirmed).sum())
        if summary["confirmed_pairs_across_new_splits"]:
            raise AssertionError("Confirmed duplicate groups leaked across splits")
    save_json(output / "split_summary.json", summary)
    return df, summary
