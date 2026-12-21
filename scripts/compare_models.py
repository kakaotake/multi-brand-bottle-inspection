"""Train and compare detectors or brand classifiers from configs/experiments.yaml.

    python -m scripts.compare_models --list
    python -m scripts.compare_models --study detector_models --allow-partial-labels
    python -m scripts.compare_models --study classifier_models --run resnet50 --seeds 42
    python -m scripts.compare_models --report

Finished runs are skipped and an interrupted run resumes from last.pt, so the same command can be
repeated after a time-out. Weights stay under the output folder; models/ is never changed.
"""
import argparse
import traceback

import pandas as pd

from src.model_comparison import (check_partial_labels, check_prepared, collect, expand_plan, run_one, summarise)
from src.utils import read_yaml, resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", default="configs/experiments.yaml")
    parser.add_argument("--training-config", default="configs/training.yaml")
    parser.add_argument("--study", nargs="+", help="Studies to run (default: all)")
    parser.add_argument("--run", nargs="+", help="Run names inside the studies (default: all)")
    parser.add_argument("--seeds", nargs="+", type=int, help="Override the plan's seeds")
    parser.add_argument("--epochs", type=int, help="Override epochs, for example 1 for a smoke test")
    parser.add_argument("--batch", type=int, help="Override the batch size of every run (smaller GPUs)")
    parser.add_argument("--workers", type=int, help="Override data-loader workers (0 avoids extra processes)")
    parser.add_argument("--fraction", type=float, default=1.0, help="Train on this share of the training images (smoke tests only)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--clean", help="Override the clean prepared dataset")
    parser.add_argument("--degraded", help="Override the degraded prepared dataset")
    parser.add_argument("--output", help="Override the output folder")
    parser.add_argument("--allow-partial-labels", action="store_true",
                        help="Acknowledge that detector comparisons use incompletely verified labels")
    parser.add_argument("--keep-going", action="store_true", help="Log a failed run and continue with the next one")
    parser.add_argument("--list", action="store_true", help="Print the runs and stop")
    parser.add_argument("--report", action="store_true", help="Only rebuild the report from finished runs")
    args = parser.parse_args()
    if not 0 < args.fraction <= 1:
        parser.error("--fraction must be in (0, 1]")
    plan, training = read_yaml(resolve(args.plan)), read_yaml(resolve(args.training_config))
    paths = {"clean": resolve(args.clean or plan["clean"]), "degraded": resolve(args.degraded or plan["degraded"]),
             "output": resolve(args.output or plan["output"]), "pretrained_dir": resolve(plan["pretrained_dir"]),
             "mix_seed": int(plan.get("mix_seed", 0))}
    runs = expand_plan(plan, training, args.study, args.run, args.seeds)
    overrides = {k: v for k, v in (("batch", args.batch), ("workers", args.workers)) if v is not None}
    runs = [dict(r, **overrides) for r in runs]
    if args.list:
        columns = ["run_id", "task", "model", "imgsz", "batch", "epochs", "lr0", "optimizer", "degraded_ratio"]
        print(pd.DataFrame(runs)[columns].to_string(index=False))
        return
    if not args.report:
        check_prepared(paths["clean"], "Clean")
        check_prepared(paths["degraded"], "Degraded")
        if any(r["task"] == "defect" for r in runs):
            incomplete = check_partial_labels(paths["clean"], read_yaml(resolve("configs/annotation_coverage.yaml")),
                                              args.allow_partial_labels)
            if incomplete:
                print(f"EXPLORATORY: labels not verified complete for {incomplete}", flush=True)
        failed = []
        for number, run in enumerate(runs, 1):
            print(f"=== [{number}/{len(runs)}] {run['run_id']} ({run['model']})", flush=True)
            try:
                run_one(run, paths, args.device, args.fraction, args.epochs)
            except Exception:
                if not args.keep_going:
                    raise
                traceback.print_exc()
                failed.append(run["run_id"])
        if failed:
            print("Failed runs:", *failed, sep="\n  ")
    frame = collect(paths["output"])
    if frame.empty:
        print("No finished runs yet.")
        return
    print("Report:", summarise(frame, paths["output"]))


if __name__ == "__main__":
    main()
