import argparse
import pandas as pd
from src.data_audit import load_manifest, read_duplicate_candidates
from src.data_split import grouped_resplit
from src.data_preparation import prepare_datasets
from src.utils import load_config, resolve

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=load_config()["data_root"])
    parser.add_argument("--audit-dir", default="results/data_audit")
    parser.add_argument("--split-dir", default="results/resplit")
    parser.add_argument("--output", default="datasets/prepared_v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    pairs = read_duplicate_candidates(resolve(args.audit_dir))
    _, report = grouped_resplit(load_manifest(resolve(args.audit_dir)), resolve(args.split_dir), args.seed, candidate_pairs=pairs)
    print(report)
    print(prepare_datasets(resolve(args.data_root), resolve(args.split_dir), resolve(args.output), resolve(load_config()["coverage"])))

if __name__ == "__main__":
    main()
