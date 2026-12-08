import argparse
import pandas as pd
from src.experiments import experiment_plan, run_cross_brand, run_unknown_experiments
from src.utils import load_config, read_yaml, resolve, save_json

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["plan", "cross-brand", "unknown"], default="plan")
    parser.add_argument("--prepared", default="datasets/prepared_v1")
    parser.add_argument("--data-root", default=load_config()["data_root"])
    parser.add_argument("--output", default="results/experiments")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    args = parser.parse_args()
    output, prepared = resolve(args.output), resolve(args.prepared)
    coverage = read_yaml(resolve(load_config()["coverage"]))
    if args.mode == "plan":
        plans = experiment_plan(coverage)
        save_json(output / "plan.json", plans)
        print(pd.DataFrame(plans).to_string())
    elif args.mode == "cross-brand":
        manifest = pd.read_csv(prepared / "defect_manifest.csv", keep_default_na=False)
        print(run_cross_brand(resolve(args.data_root), manifest, coverage, output, args.epochs, args.device, args.seeds))
    else:
        print(run_unknown_experiments(prepared / "classification", output, args.epochs, args.device))

if __name__ == "__main__":
    main()
